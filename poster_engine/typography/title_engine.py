"""Movie-name-only extraction with semantic localization and local stroke matting."""

from __future__ import annotations

import re
import time
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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
    alpha[alpha < 1 / 255] = 0
    a = alpha[:, :, None]
    # Bleed foreground color from final opaque ink (captures colored outlines
    # such as STAR WARS yellow rims rather than only inner letter fills), and
    # regularize low-alpha unmixing to prevent 20x noise speckles on textured backdrops.
    opaque_fg = alpha >= 0.90
    fg_prior = bleed_foreground_colors_distance_transform(
        rgb, opaque_fg if np.any(opaque_fg) else seeds, 16
    )
    recovered = np.clip((image - (1 - a) * background) / np.maximum(a, 0.20), 0, 255)
    w_rec = np.clip((alpha - 0.25) / 0.55, 0.0, 1.0)[:, :, None]
    unmixed = w_rec * recovered + (1.0 - w_rec) * fg_prior
    foreground = np.where((alpha >= 0.98)[:, :, None], image, unmixed)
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

    for raw_text, box in ocr_items:
        text = normalize(raw_text)
        min_len = min(len(target), 4) if role == "subtitle" else 2
        belongs = bool(text) and (
            text == target
            or (len(text) >= min_len and text in target)
            or (role == "subtitle" and len(text) >= 2 and text in target_words)
        )
        if belongs and text in target:
            offset = target.index(text)
            covered_text[offset : offset + len(text)] = True
        center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        inside_logo = x0 <= center_x < x1 and y0 <= center_y < y1
        non_title_label = any(
            pattern.search(raw_text)
            for pattern in (_BILLING_KEYWORDS, _DIRECTOR_CAST_KEYWORDS, _PROMO_DATE_KEYWORDS, _STUDIO_BRAND_KEYWORDS)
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
    return rows, matches, rejected, covered_text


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
                box = (min(b[0] for b in matches), min(b[1] for b in matches),
                       max(b[2] for b in matches), max(b[3] for b in matches))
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
        specialist = "textseg" if role == "title" else "hiertext"
        logits = self.segmenter._infer_single_crop_logits(rgb, specialist)
        if role == "title":
            # HierText can retain thin outlines omitted by the display-font
            # specialist. Both see only the semantically located title crop.
            logits = np.maximum(logits, self.segmenter._infer_single_crop_logits(rgb, "hiertext"))
        h, w = rgb.shape[:2]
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
            if role == "title":
                tile_logits = np.maximum(tile_logits, self.segmenter._infer_single_crop_logits(
                    rgb[y0:y1, x0:x1], "hiertext"))
            window = _cosine_window_2d(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += tile_logits * window
            weight[y0:y1, x0:x1] += window
        # Keep sharp native tile contours without letting context-poor tiles
        # erase letters/strokes that the full-title crop already detected.
        tile_logits = acc / np.maximum(weight, 1e-6)
        logits = merge_tiled_logits(logits, tile_logits, weight)
        return self.segmenter._sigmoid_np(logits), len(boxes)

    def extract(self, rgb: np.ndarray) -> TitleExtraction:
        started = time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("标题引擎要求 uint8 RGB 原图")
        if not torch.cuda.is_available():
            raise RuntimeError("固定配置要求 CUDA")
        if not self.segmenter.has_specialist("textseg") or not self.segmenter.has_specialist("hiertext") or not self.segmenter.is_available():
            raise FileNotFoundError("缺少 Hi-SAM 主干或 TextSeg/HierText 权重；不回退旧引擎")
        regions, semantic = self.locator.locate(rgb)
        regions, exclusions, alignment = self._align_regions(rgb, regions)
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
                if region.role == "title":
                    rejected = rejected + [r.bbox_xyxy for r in regions if r.role == "subtitle"]
                for bx0, by0, bx1, by1 in rejected:
                    probability[max(0,by0-y0):max(0,min(y1,by1)-y0),
                                max(0,bx0-x0):max(0,min(x1,bx1)-x0)] = 0
                patches.append((region, probability, rejected))
            segment_peak = torch.cuda.max_memory_allocated() / 2**20
        finally:
            self.segmenter.unload()
        layers = {role: np.zeros((h, w, 4), np.uint8) for role in ("title", "subtitle")}
        matter = TitleBoundaryMatter()
        torch.cuda.reset_peak_memory_stats()
        try:
            for region, prob, rejected in patches:
                x0, y0, x1, y1 = region.bbox_xyxy
                crop = rgb[y0:y1, x0:x1]
                prob = restore_flat_ink_support(crop, prob)
                if region.role == "title":
                    prob = recover_outer_bevel_support(crop, prob)
                for bx0, by0, bx1, by1 in rejected:
                    prob[max(0, by0 - y0) : max(0, min(y1, by1) - y0),
                         max(0, bx0 - x0) : max(0, min(x1, bx1) - x0)] = 0
                edge_alpha = matter.predict(crop, prob, bbox_xyxy=(x0, y0, x1, y1), full_rgb=rgb)
                for bx0, by0, bx1, by1 in rejected:
                    edge_alpha[max(0, by0 - y0) : max(0, min(y1, by1) - y0),
                               max(0, bx0 - x0) : max(0, min(x1, bx1) - x0)] = 0
                layers[region.role][y0:y1, x0:x1] = matte_title_crop(
                    crop, prob, self.profile.boundary_radius, edge_alpha=edge_alpha,
                )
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
