"""Movie-name-only extraction with semantic localization and local stroke matting."""

from __future__ import annotations

import re
import time
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from poster_engine.io_utils import compute_sha256, read_image_rgb, write_image_rgb, write_image_rgba, write_json
from poster_engine.typography.hisam_backend import HiSAMTextSegmenter, _cosine_window_2d
from poster_engine.typography.matting_refiner import (
    bleed_foreground_colors_distance_transform, composite_rgba_on_backdrop,
)
from poster_engine.typography.title_locator import MovieTitleLocator, TitleRegion
from poster_engine.config import OCRConfig
from poster_engine.ocr import PosterOCREngine
from poster_engine.typography.classifier import _BILLING_KEYWORDS, _DIRECTOR_CAST_KEYWORDS, _PROMO_DATE_KEYWORDS
from poster_engine.typography.title_matting import TitleBoundaryMatter, MATTE_MODEL, MATTE_REVISION

_STUDIO_BRAND_KEYWORDS = re.compile(
    r"(STUDIOS?|MARVEL|PIXAR|LUCASFILM|DREAMWORKS|DISNEY|A24|LIONSGATE|SEARCHLIGHT|"
    r"ILLUMINATION|BLUMHOUSE|MGM|NEW\s*LINE|SONY|PRIME\s*VIDEO|APPLE\s*TV|HULU|"
    r"DC\s*COMICS|FOCUS\s*FEATURES|TRISTAR|ORION|20TH\s*CENTURY|TOHO|影业|出品|发行)",
    re.IGNORECASE,
)

_TAGLINE_SUBTITLE_KEYWORDS = re.compile(
    r"(FROM\s+THE\s+(DIRECTOR|CREATORS?|MAKERS?|STUDIO|PRODUCERS?)\s+OF|"
    r"INSPIRED\s+BY\s+(A\s+|THE\s+)?(TRUE|ACTUAL)|BASED\s+ON\s+(A\s+|THE\s+)?(TRUE|ACTUAL)|"
    r"A\s+TRUE\s+STORY|THE\s+(TRUE\s+)?STORY\s+OF\s+A\s+LIFETIME|A\s+LEGEND\s+COMES\s+TO\s+LIFE|"
    r"ONLY\s+IN\s+THEAT|COMING\s+TO\s+THEAT|THIS\s+(SUMMER|WINTER|FALL|SPRING|CHRISTMAS|HOLIDAY)|"
    r"WINNER\s+OF\s+\d+|OFFICIAL\s+SELECTION|ACADEMY\s+AWARD)",
    re.IGNORECASE,
)


def is_non_subtitle_text(text: str) -> bool:
    """Return True when a model-labeled subtitle is actually a credit, promo, or tagline."""
    return any(
        pattern.search(text)
        for pattern in (
            _BILLING_KEYWORDS,
            _DIRECTOR_CAST_KEYWORDS,
            _PROMO_DATE_KEYWORDS,
            _STUDIO_BRAND_KEYWORDS,
            _TAGLINE_SUBTITLE_KEYWORDS,
        )
    )


def filter_non_subtitle_regions(
    regions: list[TitleRegion],
) -> tuple[list[TitleRegion], list[TitleRegion]]:
    """Drop credit/tagline regions misclassified as subtitles while preserving valid titles."""
    kept: list[TitleRegion] = []
    dropped: list[TitleRegion] = []
    for region in regions:
        if region.role == "subtitle" and is_non_subtitle_text(region.text):
            dropped.append(region)
        else:
            kept.append(region)
    return kept, dropped


@dataclass(frozen=True)
class TitleProfile:
    name: str = "rtx3060_6gb_title_v1"
    device: str = "cuda"
    precision: str = "float16"
    tile_size: int = 1024
    tile_overlap: int = 192
    max_tiles: int = 12
    boundary_radius: int = 2


@dataclass
class TitleExtraction:
    regions: list[TitleRegion]
    layers: dict[str, np.ndarray]
    overlay: np.ndarray
    report: dict[str, Any]


def restore_flat_ink_support(rgb: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Recover connected flat-color strokes lost by local segmentation.

    Enabled only with a compact foreground color distribution and strong color
    separation from the background. Textured/metallic logos use the model mask.
    No closing/filling is used, so holes inside glyphs remain background.
    """
    seeds = probability >= 0.8
    background = probability <= 0.1
    if np.count_nonzero(seeds) < 16 or np.count_nonzero(background) < 16:
        return probability
    core = cv2.erode(seeds.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sample_mask = core if np.count_nonzero(core) >= 16 else seeds
    colors = rgb[sample_mask].astype(np.float32)
    if np.max(np.percentile(colors, 90, axis=0) - np.percentile(colors, 10, axis=0)) > 35:
        return probability
    ink = np.median(colors, axis=0)
    backdrop = np.median(rgb[background].astype(np.float32), axis=0)
    if np.linalg.norm(ink - backdrop) < 120:
        return probability
    color_mask = (np.linalg.norm(rgb.astype(np.float32) - ink, axis=2) <= 32).astype(np.uint8)
    count, labels = cv2.connectedComponents(color_mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[seeds & (color_mask > 0)])] = True
    keep[0] = False
    result = probability.copy()
    result[keep[labels]] = 1.0
    return result


def recover_outer_bevel_support(rgb: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Recover a distinct metallic/stroked outer bevel omitted by inner-face segmentation.

    Activates only when a continuous high-contrast rim (Lab Delta-E >= 35 across
    at least 55% of the perimeter and persisting out to d=2..4 px) surrounds
    thick display lettering. Flat or non-beveled titles return unchanged.
    """
    support = (probability >= 0.5).astype(np.uint8)
    if np.count_nonzero(support) < 64:
        return probability
    dt_in = cv2.distanceTransform(support, cv2.DIST_L2, 3)
    sw = float(np.percentile(dt_in[support > 0], 75))
    if sw < 5.0:
        return probability
    r_search = int(np.clip(round(sw * 0.8), 5, 14))
    dt_out = cv2.distanceTransform(1 - support, cv2.DIST_L2, 3)
    bg_ring = (dt_out >= r_search + 3) & (dt_out <= r_search + 18)
    if np.count_nonzero(bg_ring) < 64:
        return probability
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_f = bg_ring.astype(np.float32)
    sigma = max(8.0, r_search * 1.5)
    w_blur = cv2.GaussianBlur(bg_f, (0, 0), sigma)
    bg_lab = np.stack([
        cv2.GaussianBlur(lab[:, :, c] * bg_f, (0, 0), sigma) / np.maximum(w_blur, 1e-4)
        for c in range(3)
    ], axis=2)
    delta_e = np.linalg.norm(lab - bg_lab, axis=2)

    near = (dt_out >= 1.5) & (dt_out <= 5.5) & (w_blur > 0.05)
    if not np.any(near) or float(np.mean(delta_e[near] > 35.0)) < 0.55:
        return probability
    med_by_d: dict[int, float] = {}
    for d in range(2, r_search + 1):
        band = (dt_out >= d - 0.5) & (dt_out < d + 0.5) & (w_blur > 0.05)
        if np.any(band):
            med_by_d[d] = float(np.median(delta_e[band]))
    if not all(med_by_d.get(d, 0.0) >= 35.0 for d in (2, 3, 4)):
        return probability
    r_rim = max(d for d, v in med_by_d.items() if v >= 35.0)

    rim_bright = (dt_out > 0) & (dt_out <= r_rim + 1.5) & (delta_e >= 28.0) & (w_blur > 0.02)
    rim_dil = cv2.dilate(rim_bright.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    groove = (dt_out > 0) & (dt_out <= 4.0) & rim_dil
    union = (support > 0) | rim_bright | groove
    count, labels = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[support > 0])] = True
    keep[0] = False
    recovered = keep[labels] & (dt_out <= r_rim + 1.5)
    out = probability.copy()
    out[recovered & (out < 0.85)] = 0.85
    return out


def merge_tiled_logits(
    global_logits: np.ndarray, tile_logits: np.ndarray, tile_weight: np.ndarray
) -> np.ndarray:
    """Keep sharp native tile contours without letting context-poor tiles erase global strokes."""
    valid = tile_weight > 0
    merged = np.where(valid, tile_logits, global_logits)
    tile_near = cv2.dilate((merged >= 0.0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return np.where(valid & (~tile_near), np.maximum(merged, global_logits), merged)


def _guided_filter_gray(guide_gray: np.ndarray, src: np.ndarray, radius: int = 2, eps: float = 0.004) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter using OpenCV box filters."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide_gray, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    mean_ip = cv2.boxFilter(guide_gray * src, cv2.CV_32F, k)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide_gray * guide_gray, cv2.CV_32F, k)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * guide_gray + mean_b, 0.0, 1.0)


def refine_alpha_edges(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Snap neural alpha edges to the RGB glyph contour and suppress soft boundary jaggies.

    Operates strictly inside a narrow boundary band around existing alpha so solid
    interiors stay opaque (1.0), far background stays 0.0, and intentional brush
    edges present in the RGB image are faithfully preserved.
    """
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if not np.any(a > 0.02):
        return a
    solid = a >= 0.95
    deep_core = cv2.erode(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    support_dil = cv2.dilate((a > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near_edge = support_dil & (~deep_core)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    guided = _guided_filter_gray(gray, a, radius=2, eps=0.004)
    blended = np.where(near_edge, 0.70 * guided + 0.30 * a, a)
    blended[deep_core] = 1.0
    outer_guard = cv2.dilate((a > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    blended[~outer_guard] = 0.0
    lo, hi = 0.06, 0.94
    crisp = np.clip((blended - lo) / (hi - lo), 0.0, 1.0)
    return np.where(blended <= lo, 0.0, np.where(blended >= hi, 1.0, crisp)).astype(np.float32)


def build_component_exclusion_mask(
    probability: np.ndarray,
    rejected_boxes: list[tuple[int, int, int, int]],
    offset_xy: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Build a pixel mask for OCR-rejected credit/studio lines without clipping adjacent title glyphs.

    Uses connected components of the stroke probability map so that:
    - Glyphs mostly inside a rejected box (overlap >= 0.50) are removed in full.
    - Title glyphs merely grazed by a loose OCR box (overlap < 0.25) are protected.
    - A merged component touching a rejected line (0.25 <= overlap < 0.50) is cut at
      the true ink boundary of the rejected line's sibling glyphs rather than the
      loose padded OCR rectangle.
    """
    h, w = probability.shape
    if not rejected_boxes:
        return np.zeros((h, w), dtype=bool)
    ox, oy = offset_xy
    rel_boxes: list[tuple[int, int, int, int]] = []
    raw_excl = np.zeros((h, w), dtype=bool)
    for bx0, by0, bx1, by1 in rejected_boxes:
        rx0, ry0 = max(0, bx0 - ox), max(0, by0 - oy)
        rx1, ry1 = max(0, min(w, bx1 - ox)), max(0, min(h, by1 - oy))
        if rx0 < rx1 and ry0 < ry1:
            rel_boxes.append((rx0, ry0, rx1, ry1))
            raw_excl[ry0:ry1, rx0:rx1] = True
    if not rel_boxes:
        return raw_excl

    support = (probability >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    if count <= 1:
        return raw_excl

    remove_core = np.zeros((h, w), dtype=bool)
    protected = np.zeros((h, w), dtype=bool)
    ambiguous_ids: list[int] = []
    excluded_ids: list[int] = []

    for cid in range(1, count):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        comp = labels == cid
        ov = int(np.count_nonzero(comp & raw_excl))
        if ov == 0:
            protected |= comp
            continue
        frac = ov / area
        if frac >= 0.50:
            remove_core |= comp
            excluded_ids.append(cid)
        elif frac < 0.25:
            protected |= comp
        else:
            ambiguous_ids.append(cid)

    # For merged components (e.g. a credit glyph touching the top of a title letter by 1px),
    # clip each rejected box vertically to the actual ink span of its clearly-excluded siblings.
    if ambiguous_ids:
        tight_excl = np.zeros((h, w), dtype=bool)
        for rx0, ry0, rx1, ry1 in rel_boxes:
            sib_ys_top, sib_ys_bot = [], []
            for cid in excluded_ids:
                cx = stats[cid, cv2.CC_STAT_LEFT]
                cy = stats[cid, cv2.CC_STAT_TOP]
                cw = stats[cid, cv2.CC_STAT_WIDTH]
                ch = stats[cid, cv2.CC_STAT_HEIGHT]
                if max(cx, rx0) < min(cx + cw, rx1) and max(cy, ry0) < min(cy + ch, ry1):
                    sib_ys_top.append(cy)
                    sib_ys_bot.append(cy + ch)
            if sib_ys_top:
                ty0 = max(ry0, min(sib_ys_top))
                ty1 = min(ry1, max(sib_ys_bot))
                tight_excl[ty0:ty1, rx0:rx1] = True
            else:
                tight_excl[ry0:ry1, rx0:rx1] = True
        for cid in ambiguous_ids:
            comp = labels == cid
            remove_core |= comp & tight_excl
            protected |= comp & (~tight_excl)

    # Expand removal by 2px to also clear soft anti-aliased fringes of removed glyphs,
    # while never encroaching on protected title pixels (or their 1px edge).
    dil_remove = cv2.dilate(remove_core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    prot_guard = cv2.dilate(protected.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Also include empty background inside raw_excl (outside protected strokes) so
    # sub-threshold credit wisps are zeroed too.
    return (remove_core | ((dil_remove | raw_excl) & (~prot_guard)))


def prune_stray_alpha_components(alpha: np.ndarray) -> np.ndarray:
    """Remove border-clipped fragments and isolated out-of-band micro-debris.

    Preserves legitimate small glyph marks inside or adjacent to the main title
    letter band (such as the dot inside DUNE's 'E', periods, and dots on 'i'/'j').
    """
    h, _ = alpha.shape
    mask_u8 = (alpha > 0.05).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if count <= 2:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    total_area = int(np.sum(areas))
    max_area = int(np.max(areas))
    major_ids = [
        i for i in range(1, count)
        if stats[i, cv2.CC_STAT_AREA] >= max(64, int(0.015 * total_area), int(0.10 * max_area))
    ]
    if not major_ids:
        return alpha
    median_major = float(np.median([stats[i, cv2.CC_STAT_AREA] for i in major_ids]))
    main_y0 = min(int(stats[i, cv2.CC_STAT_TOP]) for i in major_ids)
    main_y1 = max(int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in major_ids)
    band_h = max(1, main_y1 - main_y0)
    major_mask = np.isin(labels, major_ids).astype(np.uint8)
    dist_to_major = cv2.distanceTransform(1 - major_mask, cv2.DIST_L2, 3)

    cleaned = alpha.copy()
    for i in range(1, count):
        if i in major_ids:
            continue
        _, y, _, ch, area = stats[i]
        if area >= 0.05 * median_major and area >= 0.02 * total_area:
            continue
        touches_tb = (y <= 1) or (y + ch >= h - 1)
        if touches_tb and ch < 0.25 * h and ch < 0.35 * band_h:
            cleaned[labels == i] = 0.0
            continue
        out_of_band = (y + ch < main_y0 - 4) or (y > main_y1 + 4)
        min_dist = float(np.min(dist_to_major[labels == i]))
        if out_of_band and min_dist > max(10.0, 0.12 * band_h):
            cleaned[labels == i] = 0.0
    return cleaned


def matte_title_crop(rgb: np.ndarray, probability: np.ndarray, radius: int = 2,
                     edge_alpha: np.ndarray | None = None) -> np.ndarray:
    """Separate stroke support from edge opacity; retain original RGB in solid cores.

    Only a narrow unknown band uses local foreground/background color projection.
    The inferred background is not exported or treated as scene reconstruction.
    """
    probability = restore_flat_ink_support(rgb, probability)
    support = (probability >= 0.5).astype(np.uint8)
    if not np.any(support):
        raise ValueError("已定位标题区域内未找到笔画，停止导出")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    inside = cv2.erode(support, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    outside = cv2.dilate(support, kernel) == 0
    unknown = (~inside) & (~outside)
    # Thin strokes need seeds as well; opaque seeds are selected by segmentation,
    # not by turning all network confidence values into fractional alpha.
    seeds = inside | ((probability >= 0.9) & (support > 0))
    if not np.any(seeds):
        seeds = support > 0
    foreground = bleed_foreground_colors_distance_transform(rgb, seeds, max(rgb.shape[:2]))
    hole = (~outside).astype(np.uint8) * 255
    background = cv2.inpaint(rgb, hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    image = rgb.astype(np.float32)
    delta = foreground - background
    denom = np.sum(delta * delta, axis=2)
    projected = np.sum((image - background) * delta, axis=2) / np.maximum(denom, 1.0)
    alpha = np.where(inside, 1.0, np.where(unknown, np.clip(projected, 0, 1), 0)).astype(np.float32)
    # Where colors are indistinguishable, color projection has no evidence.
    # Use binary stroke membership rather than amplify division noise.
    alpha = np.where(unknown & (denom < 64), support, alpha).astype(np.float32)
    alpha[seeds] = 1.0
    if edge_alpha is not None:
        alpha = np.clip(edge_alpha, 0, 1).astype(np.float32).copy()
        alpha[inside] = 1.0
        alpha = refine_alpha_edges(rgb, alpha)
        alpha = prune_stray_alpha_components(alpha)
        # Re-estimate local background outside the final refined alpha support.
        bg_hole = (alpha > 0.01).astype(np.uint8) * 255
        background = cv2.inpaint(rgb, bg_hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    alpha[alpha < 1 / 255] = 0
    a = alpha[:, :, None]
    # Bleed foreground color from eroded opaque ink so 1px outer rim pixels do not
    # carry background tint into semi-transparent edges; regularize low-alpha unmixing.
    opaque_fg = alpha >= 0.92
    eroded_fg = cv2.erode(opaque_fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fg_seed = eroded_fg if np.any(eroded_fg) else (opaque_fg if np.any(opaque_fg) else seeds)
    fg_prior = bleed_foreground_colors_distance_transform(rgb, fg_seed, 16)
    recovered = np.clip((image - (1 - a) * background) / np.maximum(a, 0.25), 0, 255)
    w_rec = np.clip((alpha - 0.30) / 0.55, 0.0, 1.0)[:, :, None]
    unmixed = w_rec * recovered + (1.0 - w_rec) * fg_prior
    foreground = np.where((alpha >= 0.96)[:, :, None], image, unmixed)
    if edge_alpha is not None and np.any(eroded_fg):
        # Decontaminate the outermost 1px opaque perimeter and any semi-transparent
        # edge pixel whose unmixed color is still pulled closer to background than
        # to the interior ink (eliminates cyan sky / green grass halos).
        edge_zone = (opaque_fg & (~eroded_fg)) | ((alpha > 0) & (alpha < 0.96))
        dist_to_bg = np.linalg.norm(foreground - background, axis=2)
        dist_to_fg = np.linalg.norm(foreground - fg_prior, axis=2)
        fg_bg_sep = np.linalg.norm(fg_prior - background, axis=2)
        contaminated_rim = edge_zone & (fg_bg_sep > 35.0) & (dist_to_bg < dist_to_fg * 1.15)
        foreground = np.where(contaminated_rim[:, :, None], fg_prior, foreground)
    # Bleed only fully transparent pixels. Never overwrite an existing soft edge.
    bled = bleed_foreground_colors_distance_transform(foreground, alpha > 0, 8)
    return np.concatenate([np.rint(bled).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)[:, :, None]], axis=2)


def classify_title_ocr_exclusions(
    role: str,
    target_text: str,
    region_box: tuple[int, int, int, int],
    ocr_items: list[tuple[str, tuple[int, int, int, int]]],
    image_shape: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], np.ndarray]:
    """Classify local OCR boxes as title-matching vs excluded studio/billing/credit lines."""
    normalize = lambda text: "".join(c for c in text.casefold() if c.isalnum())
    h, w = image_shape
    x0, y0, x1, y1 = region_box
    region_h = max(1, y1 - y0)
    target = normalize(target_text)
    target_words = {normalize(w) for w in target_text.split() if normalize(w)}
    covered_text = np.zeros(len(target), dtype=bool)
    rows: list[dict[str, Any]] = []
    matches: list[tuple[int, int, int, int]] = []
    label_excluded_boxes: list[tuple[int, int, int, int]] = []

    from difflib import SequenceMatcher

    for raw_text, box in ocr_items:
        text = normalize(raw_text)
        min_len = min(len(target), 4) if role == "subtitle" else 2
        belongs = bool(text) and (
            text == target
            or (len(text) >= min_len and text in target)
            or (role == "subtitle" and len(text) >= 2 and text in target_words)
        )
        matched_word_for_cov: Optional[str] = None
        if not belongs and len(text) >= 4 and len(target) >= 4:
            # Allow 1-char OCR misread on distressed/calligraphy fonts (e.g. "無限列車錫" vs "無限列車編", "attark" vs "attack")
            if SequenceMatcher(None, text, target).ratio() >= 0.75:
                belongs = True
                matched_word_for_cov = target
            else:
                for tw in target_words:
                    if len(tw) >= 4 and SequenceMatcher(None, text, tw).ratio() >= 0.78:
                        belongs = True
                        matched_word_for_cov = tw
                        break
        if belongs:
            if text in target:
                offset = target.index(text)
                covered_text[offset : offset + len(text)] = True
            elif matched_word_for_cov and matched_word_for_cov in target:
                offset = target.index(matched_word_for_cov)
                covered_text[offset : offset + len(matched_word_for_cov)] = True
        center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        inside_logo = x0 <= center_x < x1 and y0 <= center_y < y1
        non_title_label = any(
            pattern.search(raw_text)
            for pattern in (
                _BILLING_KEYWORDS,
                _DIRECTOR_CAST_KEYWORDS,
                _PROMO_DATE_KEYWORDS,
                _STUDIO_BRAND_KEYWORDS,
                _TAGLINE_SUBTITLE_KEYWORDS,
            )
        )
        exclude = not belongs and (role == "subtitle" or not inside_logo or non_title_label)
        rows.append({
            "text": raw_text,
            "bbox_xyxy": box,
            "matches_title_text": belongs,
            "excluded": exclude,
            "non_title_label": non_title_label,
        })
        if belongs:
            matches.append(box)
        elif non_title_label:
            label_excluded_boxes.append(box)

    # Propagate studio/credit exclusion along the same horizontal small-text line
    # (e.g. split logos like "MARVEL" + "LSTUDIOS" or "WALT" + "DISNEY").
    if role == "title" and label_excluded_boxes:
        for row in rows:
            if row["matches_title_text"] or row["excluded"]:
                continue
            bx0, by0, bx1, by1 = row["bbox_xyxy"]
            bh = max(1, by1 - by0)
            if bh > region_h * 0.35:
                continue
            bc_y = (by0 + by1) / 2
            for ex0, ey0, ex1, ey1 in label_excluded_boxes:
                eh = max(1, ey1 - ey0)
                ec_y = (ey0 + ey1) / 2
                h_gap = max(0, max(bx0 - ex1, ex0 - bx1))
                if abs(bc_y - ec_y) <= eh * 0.4 and 0.5 <= bh / eh <= 1.8 and h_gap <= eh * 1.5:
                    row["excluded"] = True
                    row["excluded_by_label_line"] = True
                    break

    # When OCR has already verified nearly the entire main title (e.g. arched
    # titles like THE GRAND BUDAPEST HOTEL), small unrelated readable text
    # trapped inside the arch's bounding rectangle (such as cast lists) is safe
    # to exclude as long as it does not overlap any verified title token.
    if role == "title" and matches and len(covered_text) > 0 and float(np.mean(covered_text)) >= 0.80:
        median_match_h = float(np.median([mb[3] - mb[1] for mb in matches]))
        for row in rows:
            if row["matches_title_text"] or row["excluded"]:
                continue
            text = normalize(row["text"])
            if len(text) < 4:
                continue
            bx0, by0, bx1, by1 = row["bbox_xyxy"]
            bh = max(1, by1 - by0)
            # Only treat overlap with a comparable-height match box as a collision;
            # arched/curved title boxes (>= 2.8x taller) have concave pockets that
            # enclose separate cast/credit lines underneath the arch.
            overlaps_same_scale_match = any(
                max(bx0, mx0) < min(bx1, mx1)
                and max(by0, my0) < min(by1, my1)
                and (my1 - my0) < bh * 2.8
                for mx0, my0, mx1, my1 in matches
            )
            if not overlaps_same_scale_match and bh <= median_match_h * 0.45 and bh <= region_h * 0.25:
                row["excluded"] = True
                row["excluded_as_interior_small_text"] = True

    rejected: list[tuple[int, int, int, int]] = []
    for row in rows:
        if not row["excluded"]:
            continue
        bx0, by0, bx1, by1 = row["bbox_xyxy"]
        # Expand excluded studio/credit boxes slightly to remove thin decorative
        # rules above/below badges (e.g. MARVEL STUDIOS), without encroaching on matches.
        if role == "title" and (row.get("non_title_label") or row.get("excluded_by_label_line")):
            pad_ex = max(4, round((by1 - by0) * 0.14))
            cand = (max(0, bx0 - pad_ex), max(0, by0 - pad_ex), min(w, bx1 + pad_ex), min(h, by1 + pad_ex))
            overlaps_match = any(
                max(cand[0], mx0) < min(cand[2], mx1) and max(cand[1], my0) < min(cand[3], my1)
                for mx0, my0, mx1, my1 in matches
            )
            rejected.append((bx0, by0, bx1, by1) if overlaps_match else cand)
        else:
            rejected.append((bx0, by0, bx1, by1))
        row.pop("non_title_label", None)
    for row in rows:
        row.pop("non_title_label", None)

    # Bridge horizontal runs of 2+ excluded OCR boxes lying outside the title's
    # vertical core (e.g. spaced taglines like "IT BEGINS" where thin 'I' letters
    # were skipped by OCR) so missed glyphs on the same excluded line are removed.
    if role == "title" and len(rejected) >= 2:
        protected = [r["bbox_xyxy"] for r in rows if not r["excluded"]]
        outside_excl = [
            b for b in rejected
            if ((b[1] + b[3]) / 2 < y0 or (b[1] + b[3]) / 2 >= y1)
        ]
        used = [False] * len(outside_excl)
        bridged: list[tuple[int, int, int, int]] = []
        for idx, b in enumerate(outside_excl):
            if used[idx]:
                continue
            used[idx] = True
            group = [b]
            bh = max(1, b[3] - b[1])
            bcy = (b[1] + b[3]) / 2
            for j in range(idx + 1, len(outside_excl)):
                if used[j]:
                    continue
                ob = outside_excl[j]
                oh = max(1, ob[3] - ob[1])
                ocy = (ob[1] + ob[3]) / 2
                if abs(ocy - bcy) <= max(bh, oh) * 0.45 and 0.45 <= bh / oh <= 2.2:
                    used[j] = True
                    group.append(ob)
            if len(group) >= 2:
                pad_h = max(4, round(bh * 0.15))
                span = (
                    max(0, min(g[0] for g in group) - pad_h),
                    max(0, min(g[1] for g in group) - 3),
                    min(w, max(g[2] for g in group) + pad_h),
                    min(h, max(g[3] for g in group) + 3),
                )
                # Clip the bridged strip so it never encroaches into the title's
                # core vertical span or any non-excluded OCR box.
                if span[3] > y0 and (span[1] + span[3]) / 2 < y0:
                    span = (span[0], span[1], span[2], min(span[3], y0))
                elif span[1] < y1 and (span[1] + span[3]) / 2 >= y1:
                    span = (span[0], max(span[1], y1), span[2], span[3])
                overlaps_prot = any(
                    max(span[0], px0) < min(span[2], px1) and max(span[1], py0) < min(span[3], py1)
                    for px0, py0, px1, py1 in protected
                )
                if span[0] < span[2] and span[1] < span[3] and not overlaps_prot:
                    bridged.append(span)
        rejected.extend(bridged)
    return rows, matches, rejected, covered_text


def detect_guided_box_nontitle_exclusions(
    role: str,
    region_box: tuple[int, int, int, int],
    ocr_items: list[tuple[str, tuple[int, int, int, int]]],
    image_shape: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """Identify billing/credit/date/studio OCR boxes inside a cloud-guided title box.

    Preserves the exact same "main title and visible subtitle only" boundary as
    `classify_title_ocr_exclusions` without requiring a known ground-truth title string.
    """
    h, w = image_shape
    x0, y0, x1, y1 = region_box
    region_h = max(1, y1 - y0)
    rows: list[dict[str, Any]] = []
    label_excluded_boxes: list[tuple[int, int, int, int]] = []

    for raw_text, box in ocr_items:
        bx0, by0, bx1, by1 = box
        bh = max(1, by1 - by0)
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        inside_box = x0 <= cx < x1 and y0 <= cy < y1
        non_title_label = any(
            pattern.search(raw_text)
            for pattern in (
                _BILLING_KEYWORDS,
                _DIRECTOR_CAST_KEYWORDS,
                _PROMO_DATE_KEYWORDS,
                _STUDIO_BRAND_KEYWORDS,
                _TAGLINE_SUBTITLE_KEYWORDS,
            )
        )
        # Exclude explicit billing/cast/date/studio labels AND tiny text sitting outside the box core
        is_tiny_outside = (not inside_box) and (bh <= region_h * 0.45)
        exclude = bool(non_title_label or is_tiny_outside)
        rows.append({
            "text": raw_text,
            "bbox_xyxy": box,
            "non_title_label": non_title_label,
            "excluded": exclude,
        })
        if non_title_label:
            label_excluded_boxes.append(box)

    # Propagate exclusion along the same horizontal small-text credit/studio line
    if label_excluded_boxes:
        for row in rows:
            if row["excluded"]:
                continue
            bx0, by0, bx1, by1 = row["bbox_xyxy"]
            bh = max(1, by1 - by0)
            if bh > region_h * 0.40:
                continue
            bc_y = (by0 + by1) / 2.0
            for ex0, ey0, ex1, ey1 in label_excluded_boxes:
                eh = max(1, ey1 - ey0)
                ec_y = (ey0 + ey1) / 2.0
                h_gap = max(0, max(bx0 - ex1, ex0 - bx1))
                if abs(bc_y - ec_y) <= eh * 0.45 and 0.5 <= bh / eh <= 1.8 and h_gap <= eh * 1.5:
                    row["excluded"] = True
                    row["excluded_by_label_line"] = True
                    break

    rejected: list[tuple[int, int, int, int]] = []
    for row in rows:
        if not row["excluded"]:
            continue
        bx0, by0, bx1, by1 = row["bbox_xyxy"]
        if role == "title" and (row.get("non_title_label") or row.get("excluded_by_label_line")):
            pad_ex = max(4, round((by1 - by0) * 0.14))
            rejected.append((max(0, bx0 - pad_ex), max(0, by0 - pad_ex), min(w, bx1 + pad_ex), min(h, by1 + pad_ex)))
        else:
            rejected.append((bx0, by0, bx1, by1))
        row.pop("non_title_label", None)
    for row in rows:
        row.pop("non_title_label", None)
    return rows, rejected


class MovieTitleEngine:
    def __init__(self) -> None:
        self.profile = TitleProfile()
        self.locator = MovieTitleLocator()
        self.segmenter = HiSAMTextSegmenter(device="cuda", auto_unload=False)
        self.ocr = PosterOCREngine()

    def _align_regions(self, rgb, regions):
        """OCR refines semantic boxes and removes nearby credit lines, not roles.

        Natural-language transcription matching is explicitly whitespace and
        punctuation insensitive. JSON keys and identifiers are never inferred.
        """
        h, w = rgb.shape[:2]
        regions, dropped_subs = filter_non_subtitle_regions(regions)
        dropped_sub_boxes = [r.bbox_xyxy for r in dropped_subs]
        aligned, exclusions, evidence = [], [], []
        if dropped_subs:
            evidence.append({
                "role": "dropped_non_subtitle",
                "regions": [{"text": r.text, "bbox_xyxy": list(r.bbox_xyxy)} for r in dropped_subs],
            })
        for region in regions:
            x0, y0, x1, y1 = region.bbox_xyxy
            pad = max(16, round((y1 - y0) * 0.35))
            cx0, cy0, cx1, cy1 = max(0, x0-pad), max(0, y0-pad), min(w, x1+pad), min(h, y1+pad)
            crop = rgb[cy0:cy1, cx0:cx1]
            # Limit detector aspect ratio without changing the source coordinate frame.
            ch, cw = crop.shape[:2]
            canvas = cv2.copyMakeBorder(crop, 0, max(0, cw//3-ch), 0, max(0, ch//3-cw), cv2.BORDER_REPLICATE)
            ocr = self.ocr.analyze(canvas, OCRConfig(max_input_side=960, det_limit_side_len=640,
                                                   enable_title_band_rescue=False))
            if ocr.error:
                raise RuntimeError(ocr.error)
            ocr_items: list[tuple[str, tuple[int, int, int, int]]] = []
            for item in ocr.boxes:
                bx0, by0, bx1, by1 = item["bbox_xyxy"]
                if bx0 >= cw or by0 >= ch or not item["recognition_ok"]:
                    continue
                box = (max(cx0, round(bx0+cx0)-2), max(cy0, round(by0+cy0)-2),
                       min(cx1, round(bx1+cx0)+2), min(cy1, round(by1+cy0)+2))
                ocr_items.append((item["text"], box))
            rows, matches, rejected, covered_text = classify_title_ocr_exclusions(
                region.role, region.text, (x0, y0, x1, y1), ocr_items, (h, w)
            )
            if region.role == "subtitle":
                # A broad visual-language box often includes the first billing
                # line. Require actual OCR evidence for the visible subtitle.
                if not matches or float(np.mean(covered_text)) < 0.4:
                    raise ValueError(f"副标题未获得局部文字核验：{region.text}；OCR 明细：{json.dumps(rows, ensure_ascii=False)}")
                # Tracked display fonts may split ENDGAME into an unreadable
                # END and readable GAME. Extend only along the verified subtitle
                # baseline inside its semantic box, never to a lower billing line.
                anchor_y = np.mean([(b[1]+b[3])/2 for b in matches])
                anchor_h = np.median([b[3]-b[1] for b in matches])
                retained = []
                for row in rows:
                    b = row["bbox_xyxy"]
                    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                    same_line = (x0 <= cx < x1 and y0 <= cy < y1
                                 and abs(cy-anchor_y) <= anchor_h*0.35
                                 and 0.5 <= (b[3]-b[1])/max(1,anchor_h) <= 1.6)
                    if row["excluded"] and same_line:
                        matches.append(b)
                        row["excluded"] = False
                        row["supported_by_subtitle_baseline"] = True
                    elif row["excluded"]:
                        retained.append(b)
                rejected = retained
                ocr_x0 = min(b[0] for b in matches)
                ocr_y0 = min(b[1] for b in matches)
                ocr_x1 = max(b[2] for b in matches)
                ocr_y1 = max(b[3] for b in matches)
                # Preserve trailing stylized/calligraphy glyphs inside the semantic subtitle
                # width (e.g. "無限列車編" where OCR box ended before "編") unless a rejected
                # credit box sits on that side.
                same_row_rej = [rb for rb in rejected if abs(((rb[1] + rb[3]) / 2) - anchor_y) <= anchor_h * 0.7]
                has_left_rej = any(rb[2] <= ocr_x0 + 8 for rb in same_row_rej)
                has_right_rej = any(rb[0] >= ocr_x1 - 8 for rb in same_row_rej)
                pad_x = max(6, round(anchor_h * 0.14))
                pad_y = max(3, round(anchor_h * 0.08))
                sub_x0 = ocr_x0 if has_left_rej else max(0, min(ocr_x0, x0) - pad_x)
                sub_x1 = ocr_x1 if has_right_rej else min(w, max(ocr_x1, x1) + pad_x)
                sub_y0 = max(0, min(ocr_y0, y0) - pad_y)
                sub_y1 = min(h, max(ocr_y1, y1) + pad_y)
                box = (sub_x0, sub_y0, sub_x1, sub_y1)
            else:
                # Keep logo flourishes beyond approximate semantic boundaries;
                # wide flat titles need proportional horizontal breathing room.
                margin_y = max(8, round((y1 - y0) * 0.15))
                margin_x = max(margin_y, round((x1 - x0) * 0.04))
                box = (max(0, x0 - margin_x), max(0, y0 - margin_y), min(w, x1 + margin_x), min(h, y1 + margin_y))
                if dropped_sub_boxes:
                    protected_boxes = [r["bbox_xyxy"] for r in rows if not r["excluded"]]
                    safe_dropped = []
                    for db in dropped_sub_boxes:
                        ix = max(0, min(db[2], x1) - max(db[0], x0))
                        iy = max(0, min(db[3], y1) - max(db[1], y0))
                        db_area = max(1, (db[2] - db[0]) * (db[3] - db[1]))
                        overlaps_protected = any(
                            max(db[0], mx0) < min(db[2], mx1) and max(db[1], my0) < min(db[3], my1)
                            for mx0, my0, mx1, my1 in protected_boxes
                        )
                        if not overlaps_protected and (ix * iy) / db_area < 0.35:
                            safe_dropped.append(db)
                    rejected = rejected + safe_dropped
            aligned.append(TitleRegion(region.role, region.text, box))
            exclusions.append(rejected)
            evidence.append({"role": region.role, "local_ocr": rows})
        return aligned, exclusions, evidence

    def _local_probability(self, rgb: np.ndarray, role: str, budget: int) -> tuple[np.ndarray, int]:
        h, w = rgb.shape[:2]
        # Large stylized/calligraphy subtitles (e.g. brush kanji) benefit from combining
        # TextSeg + HierText just like main titles so thick brush strokes are never dropped.
        dual_expert = role == "title" or h >= 56
        specialist = "textseg" if role == "title" else "hiertext"
        secondary = "hiertext" if role == "title" else "textseg"
        logits = self.segmenter._infer_single_crop_logits(rgb, specialist)
        if dual_expert:
            logits = np.maximum(logits, self.segmenter._infer_single_crop_logits(rgb, secondary))
        # Local crops already replace whole-poster inference. Only oversized
        # crops need native-resolution sliding windows, always sequential.
        if max(h, w) <= self.profile.tile_size * 1.5:
            return self.segmenter._sigmoid_np(logits), 0
        if budget <= 0:
            raise ValueError("标题高清分块预算已耗尽，未降级为低分辨率输出")
        size = self.profile.tile_size
        stride = size - self.profile.tile_overlap
        xs = list(range(0, max(1, w - size + 1), stride))
        ys = list(range(0, max(1, h - size + 1), stride))
        if xs[-1] != max(0, w - size):
            xs.append(max(0, w - size))
        if ys[-1] != max(0, h - size):
            ys.append(max(0, h - size))
        boxes = [(x, y, min(w, x + size), min(h, y + size)) for y in ys for x in xs]
        if len(boxes) > budget:
            raise ValueError("标题高清分块超过固定显存流程上限，未输出不完整标题")
        acc = np.zeros((h, w), np.float32)
        weight = np.zeros_like(acc)
        for x0, y0, x1, y1 in boxes:
            tile_logits = self.segmenter._infer_single_crop_logits(rgb[y0:y1, x0:x1], specialist)
            if dual_expert:
                tile_logits = np.maximum(tile_logits, self.segmenter._infer_single_crop_logits(
                    rgb[y0:y1, x0:x1], secondary))
            window = _cosine_window_2d(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += tile_logits * window
            weight[y0:y1, x0:x1] += window
        # Keep sharp native tile contours without letting context-poor tiles
        # erase letters/strokes that the full-title crop already detected.
        tile_logits = acc / np.maximum(weight, 1e-6)
        logits = merge_tiled_logits(logits, tile_logits, weight)
        return self.segmenter._sigmoid_np(logits), len(boxes)

    def _segment_and_matte_regions(
        self,
        rgb: np.ndarray,
        regions: list[TitleRegion],
        exclusions: list[list[tuple[int, int, int, int]]],
        *,
        semantic: dict,
        alignment: list[dict],
        started: float,
        skip_empty_regions: bool = False,
    ) -> TitleExtraction:
        h, w = rgb.shape[:2]
        patches = []
        used_tiles = 0
        try:
            torch.cuda.reset_peak_memory_stats()
            for region, rejected in zip(regions, exclusions):
                x0, y0, x1, y1 = region.bbox_xyxy
                # Supply visual context but clip extraction to the semantic box.
                pad = max(8, round((y1 - y0) * 0.3))
                cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
                crop = rgb[cy0:cy1, cx0:cx1]
                prob, count = self._local_probability(crop, region.role, self.profile.max_tiles - used_tiles)
                used_tiles += count
                probability = prob[y0-cy0:y1-cy0, x0-cx0:x1-cx0].copy()
                excl_mask = build_component_exclusion_mask(probability, rejected, offset_xy=(x0, y0))
                if region.role == "title":
                    for bx0, by0, bx1, by1 in [r.bbox_xyxy for r in regions if r.role == "subtitle"]:
                        excl_mask[max(0, by0 - y0) : max(0, min(y1, by1) - y0),
                                  max(0, bx0 - x0) : max(0, min(x1, bx1) - x0)] = True
                probability[excl_mask] = 0
                patches.append((region, probability, excl_mask))
            segment_peak = torch.cuda.max_memory_allocated() / 2**20
        finally:
            self.segmenter.unload()
        layers = {role: np.zeros((h, w, 4), np.uint8) for role in ("title", "subtitle")}
        matter = TitleBoundaryMatter()
        torch.cuda.reset_peak_memory_stats()
        try:
            for region, prob, excl_mask in patches:
                x0, y0, x1, y1 = region.bbox_xyxy
                crop = rgb[y0:y1, x0:x1]
                prob = restore_flat_ink_support(crop, prob)
                if region.role == "title":
                    prob = recover_outer_bevel_support(crop, prob)
                prob[excl_mask] = 0
                edge_alpha = matter.predict(crop, prob, bbox_xyxy=(x0, y0, x1, y1), full_rgb=rgb)
                edge_alpha[excl_mask] = 0
                try:
                    layers[region.role][y0:y1, x0:x1] = matte_title_crop(
                        crop, prob, self.profile.boundary_radius, edge_alpha=edge_alpha,
                    )
                except ValueError:
                    if not skip_empty_regions:
                        raise
            matte_peak = torch.cuda.max_memory_allocated()/2**20
        finally:
            matter.unload()
        # Subtitle ownership is explicit; soft fringes are not double composited.
        subtitle_pixels = layers["subtitle"][:, :, 3] > 0
        layers["title"][subtitle_pixels] = 0
        combined = layers["title"].copy()
        mask = layers["subtitle"][:, :, 3] > 0
        combined[mask] = layers["subtitle"][mask]
        layers["combined"] = combined
        overlay = rgb.copy()
        for region in regions:
            x0, y0, x1, y1 = region.bbox_xyxy
            color = (255, 86, 86) if region.role == "title" else (72, 202, 255)
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        return TitleExtraction(regions, layers, overlay, {
            "profile": asdict(self.profile), "semantic": semantic,
            "alignment": alignment,
            "matting": {"model_id": MATTE_MODEL, "revision": MATTE_REVISION,
                        "peak_vram_mb": round(matte_peak,2)},
            "segment_peak_vram_mb": round(segment_peak, 2), "tiles_evaluated": used_tiles,
            "total_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "scope": "movie_title_and_visible_subtitle_only",
            "quality_status": "automatic_output_requires_visual_inspection",
        })

    def extract(self, rgb: np.ndarray) -> TitleExtraction:
        started = time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("标题引擎要求 uint8 RGB 原图")
        if not torch.cuda.is_available():
            raise RuntimeError("固定配置要求 CUDA")
        if not self.segmenter.has_specialist("textseg") or not self.segmenter.has_specialist("hiertext") or not self.segmenter.is_available():
            raise FileNotFoundError("缺少 Hi-SAM 主干或 TextSeg/HierText 权重；不回退旧引擎")
        regions, semantic = self.locator.locate(rgb)
        return self.extract_from_located(rgb, regions, semantic, started=started)

    def extract_from_located(
        self,
        rgb: np.ndarray,
        regions: list[TitleRegion],
        semantic: dict[str, Any],
        *,
        started: Optional[float] = None,
    ) -> TitleExtraction:
        """Finish local OCR alignment, Hi-SAM segmentation, and ViTMatte using pre-located regions."""
        t0 = started if started is not None else time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("标题引擎要求 uint8 RGB 原图")
        if not torch.cuda.is_available():
            raise RuntimeError("固定配置要求 CUDA")
        if not self.segmenter.has_specialist("textseg") or not self.segmenter.has_specialist("hiertext") or not self.segmenter.is_available():
            raise FileNotFoundError("缺少 Hi-SAM 主干或 TextSeg/HierText 权重；不回退旧引擎")
        aligned_regions, exclusions, alignment = self._align_regions(rgb, regions)
        return self._segment_and_matte_regions(
            rgb, aligned_regions, exclusions, semantic=semantic, alignment=alignment, started=t0
        )

    def extract_from_guided_boxes(
        self,
        rgb: np.ndarray,
        *,
        title_boxes: list[tuple[int, int, int, int]],
        subtitle_boxes: Optional[list[tuple[int, int, int, int]]] = None,
        source_tag: str = "deepseek_vision_guided",
    ) -> TitleExtraction:
        """Run local Hi-SAM + alpha matting inside vision-audited guided boxes (never raw box masks)."""
        started = time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("标题引擎要求 uint8 RGB 原图")
        if not torch.cuda.is_available():
            raise RuntimeError("固定配置要求 CUDA")
        if not self.segmenter.has_specialist("textseg") or not self.segmenter.has_specialist("hiertext") or not self.segmenter.is_available():
            raise FileNotFoundError("缺少 Hi-SAM 主干或 TextSeg/HierText 权重；不回退旧引擎")

        h, w = rgb.shape[:2]
        regions: list[TitleRegion] = []

        def _pad_box(box: tuple[int, int, int, int], role: str) -> tuple[int, int, int, int]:
            x0, y0, x1, y1 = [int(v) for v in box]
            bw, bh = max(1, x1 - x0), max(1, y1 - y0)
            my = max(8, round(bh * (0.12 if role == "title" else 0.10)))
            mx = max(8, round(bw * 0.04))
            return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my))

        for b in title_boxes:
            pb = _pad_box(b, "title")
            if pb[2] > pb[0] and pb[3] > pb[1]:
                regions.append(TitleRegion("title", f"[{source_tag}:title]", pb))
        for b in (subtitle_boxes or []):
            pb = _pad_box(b, "subtitle")
            if pb[2] > pb[0] and pb[3] > pb[1]:
                regions.append(TitleRegion("subtitle", f"[{source_tag}:subtitle]", pb))
        if not regions:
            raise ValueError("视觉引导标题框为空，无法执行局部精抠")

        exclusions: list[list[tuple[int, int, int, int]]] = []
        alignment: list[dict[str, Any]] = []
        for region in regions:
            x0, y0, x1, y1 = region.bbox_xyxy
            pad = max(16, round((y1 - y0) * 0.35))
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
            crop = rgb[cy0:cy1, cx0:cx1]
            ch, cw = crop.shape[:2]
            rows: list[dict[str, Any]] = []
            rejected: list[tuple[int, int, int, int]] = []
            ocr_err: Optional[str] = None
            try:
                canvas = cv2.copyMakeBorder(
                    crop, 0, max(0, cw // 3 - ch), 0, max(0, ch // 3 - cw), cv2.BORDER_REPLICATE
                )
                ocr = self.ocr.analyze(
                    canvas,
                    OCRConfig(max_input_side=960, det_limit_side_len=640, enable_title_band_rescue=False),
                )
                if ocr.error:
                    ocr_err = str(ocr.error)
                else:
                    ocr_items: list[tuple[str, tuple[int, int, int, int]]] = []
                    for item in ocr.boxes:
                        bx0, by0, bx1, by1 = item["bbox_xyxy"]
                        if bx0 >= cw or by0 >= ch or not item["recognition_ok"]:
                            continue
                        box = (
                            max(cx0, round(bx0 + cx0) - 2),
                            max(cy0, round(by0 + cy0) - 2),
                            min(cx1, round(bx1 + cx0) + 2),
                            min(cy1, round(by1 + cy0) + 2),
                        )
                        ocr_items.append((item["text"], box))
                    rows, rejected = detect_guided_box_nontitle_exclusions(
                        region.role, (x0, y0, x1, y1), ocr_items, (h, w)
                    )
            except Exception as exc:
                ocr_err = f"{type(exc).__name__}: {exc}"
            exclusions.append(rejected)
            entry: dict[str, Any] = {
                "role": region.role,
                "guided_by": source_tag,
                "local_ocr": rows,
            }
            if ocr_err:
                entry["ocr_error"] = ocr_err
            alignment.append(entry)

        return self._segment_and_matte_regions(
            rgb,
            regions,
            exclusions,
            semantic={
                "source": source_tag,
                "title_boxes": [list(b) for b in title_boxes],
                "subtitle_boxes": [list(b) for b in (subtitle_boxes or [])],
            },
            alignment=alignment,
            started=started,
            skip_empty_regions=True,
        )

    @staticmethod
    def export(out_dir: Path, source: Path, result: TitleExtraction) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for role, layer in result.layers.items():
            name = f"{role}_rgba.png"
            write_image_rgba(out_dir / name, layer)
            files[role] = name
        write_image_rgb(out_dir / "located_titles.png", result.overlay)
        for backdrop in ("white", "black", "checker_dark"):
            write_image_rgb(out_dir / f"preview_{backdrop}.png",
                            composite_rgba_on_backdrop(result.layers["combined"], backdrop))
        x0 = max(0, min(r.bbox_xyxy[0] for r in result.regions) - 12)
        y0 = max(0, min(r.bbox_xyxy[1] for r in result.regions) - 12)
        x1 = min(result.overlay.shape[1], max(r.bbox_xyxy[2] for r in result.regions) + 12)
        y1 = min(result.overlay.shape[0], max(r.bbox_xyxy[3] for r in result.regions) + 12)
        original = read_image_rgb(source)[y0:y1, x0:x1]
        panel = np.concatenate([original] + [
            composite_rgba_on_backdrop(result.layers["combined"][y0:y1, x0:x1], backdrop)
            for backdrop in ("white", "black")
        ], axis=0)
        write_image_rgb(out_dir / "title_closeup.png", panel)
        manifest = out_dir / "title_manifest.json"
        write_json(manifest, {
            "version": "1.0.0", "engine": "MovieTitleEngine",
            "source_sha256": compute_sha256(source),
            "width": result.overlay.shape[1], "height": result.overlay.shape[0],
            "alpha_semantics": "straight_alpha", "coordinate_origin": "top_left",
            "regions": [asdict(r) for r in result.regions], "files": files, **result.report,
        })
        return manifest
