"""High-Quality Title & Poster Text Removal / Clean Scene Inpainting Engine.

Standalone, modular clean-scene reconstruction built to pair seamlessly with
`MovieTitleEngine` (or run end-to-end on raw posters):

1. Removal scopes:
   - `title_only`: removes only the extracted main title & subtitle layers.
   - `all_text`: removes main title & subtitle PLUS cast names, taglines, studio
     logos, release dates, and dense bottom billing blocks.
   - `non_title_only`: removes cast/taglines/credits while strictly protecting
     the extracted movie title & subtitle pixels.
2. Adaptive shadow & glow halo-aware title masking:
   - Estimates per-region stroke width via distance transform so thin subtitles
     stay compact while large metallic/drop-shadow display titles expand cleanly.
   - Detects dark drop shadows and color-matched outer glows in a local search
     ring against a spatially varying clean-background Lab estimate, strictly
     gated by 8-connectivity and area caps so nearby artwork/faces are safe.
3. Scale-aware non-title text masking:
   - Bridges horizontally aligned billing-block fragments on the same baseline.
   - Uses Hi-SAM HierText locally for large cast/tagline text (avoiding blocky
     rectangles over actors/scenery) and compact polygons for dense small credits.
4. Native-resolution contextual crop Big-LaMa inpainting:
   - Clusters nearby holes into generous context windows and runs Big-LaMa at
     1:1 native resolution (eliminating whole-poster downscale blur and fixing
     SimpleLama's modulo-8 right/bottom padding shift).
   - Splits oversized wide clusters (e.g. full-width billing blocks) into
     overlapping native-res tiles with cosine blending.
   - Applies subtle bounded film-grain matching and inward-feathered blending
     with a strict bit-for-bit non-mask immutability guarantee (`non_mask_max_diff == 0`).
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from poster_engine.config import OCRConfig
from poster_engine.depth.base import resolve_device
from poster_engine.io_utils import (
    compute_sha256,
    read_image_rgb,
    read_image_rgba,
    write_image_rgb,
    write_json,
    write_mask_uint8,
)
from poster_engine.layers.diagnostics import compute_ssim_rgb
from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.text_matting import LocalContrastTextAlphaMatter
from poster_engine.ocr import PosterOCREngine

RemovalScope = Literal["title_only", "all_text", "non_title_only"]

_BOXED_BADGE_KEYWORDS = re.compile(
    r"(MARVEL|NETFLIX|IMAX|HBOMAX|\bHBO\b|PG-?13|RATED|DOLBY|REALD|\b3D\b|DISNEY|PIXAR|\bA24\b)",
    re.IGNORECASE,
)


@dataclass
class CleanSceneConfig:
    """Configuration for standalone poster title/text removal & clean scene inpainting."""

    removal_scope: RemovalScope = "title_only"
    inpaint_backend: InpaintBackend = "lama"
    device: str = "auto"
    native_crop_inpaint: bool = True
    max_crop_side: int = 1280
    min_crop_context_px: int = 144
    tile_overlap_px: int = 256
    enable_shadow_halo_detection: bool = True
    halo_sensitivity: float = 1.0
    stroke_dilation_scale: float = 1.0
    enable_grain_matching: bool = True
    enable_billing_bridge: bool = True
    use_hisam_for_large_nontitle: bool = True
    ocr_preset: str = "ppocr_v6_det_v5_rec"
    auto_unload: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleanSceneResult:
    """Structured output of the clean-scene title/text removal module."""

    clean_scene_rgb: np.ndarray  # uint8 (H, W, 3)
    title_removal_mask: np.ndarray  # uint8 (H, W), 0 or 255
    extra_text_removal_mask: np.ndarray  # uint8 (H, W), 0 or 255
    final_removal_mask: np.ndarray  # uint8 (H, W), 0 or 255
    halo_extension_mask: np.ndarray  # uint8 (H, W), 0 or 255
    recomposited_rgb: np.ndarray  # uint8 (H, W, 3)
    mask_overlay_rgb: np.ndarray  # uint8 (H, W, 3)
    comparison_panel_rgb: np.ndarray  # uint8 (H_p, W_p, 3)
    closeup_panel_rgb: np.ndarray  # uint8 (H_c, W_c, 3)
    metrics: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


def _normalized_gaussian_interp(
    values: np.ndarray,
    valid_mask: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Smoothly extrapolate `values` from `valid_mask` via normalized Gaussian convolution."""
    w = valid_mask.astype(np.float32)
    ksize = max(3, int(round(sigma * 4.0)) | 1)
    w_blur = cv2.GaussianBlur(w, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    if values.ndim == 2:
        num = cv2.GaussianBlur(values.astype(np.float32) * w, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        return num / np.maximum(w_blur, 1e-5)
    out = np.empty_like(values, dtype=np.float32)
    for c in range(values.shape[2]):
        num = cv2.GaussianBlur(values[:, :, c].astype(np.float32) * w, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        out[:, :, c] = num / np.maximum(w_blur, 1e-5)
    return out


def _keep_connected_to_seed(candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Retain only 8-connected components of `candidate` that touch `seed`."""
    cand_u8 = candidate.astype(np.uint8)
    if not np.any(cand_u8):
        return np.zeros_like(candidate, dtype=bool)
    seed_touch = cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    num, labels = cv2.connectedComponents(cand_u8, connectivity=8)
    if num <= 1:
        return np.zeros_like(candidate, dtype=bool)
    touching_ids = np.unique(labels[seed_touch & (labels > 0)])
    if touching_ids.size == 0:
        return np.zeros_like(candidate, dtype=bool)
    return np.isin(labels, touching_ids)


def build_title_removal_mask(
    image_rgb: np.ndarray,
    title_alpha_01: np.ndarray,
    *,
    region_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    excluded_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    enable_shadow_halo_detection: bool = True,
    halo_sensitivity: float = 1.0,
    stroke_dilation_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a stroke-tight, shadow- and glow-aware removal mask from title alpha.

    Processes each title/subtitle region independently so thin subtitles get tight
    dilation while large display logos with drop shadows, VHS/optical bloom, or
    metallic glows get proportionally clean halo removal without damaging distant
    artwork or adjacent non-title text listed in `excluded_boxes`.
    """
    h, w = image_rgb.shape[:2]
    alpha = np.clip(np.asarray(title_alpha_01, dtype=np.float32), 0.0, 1.0)
    if alpha.shape[:2] != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    core_all = alpha >= 0.08
    if not np.any(core_all):
        zeros = np.zeros((h, w), dtype=np.uint8)
        return zeros, zeros.copy(), {"has_title_pixels": False, "regions_processed": 0}

    # Build strict keep-out mask for adjacent excluded non-title text (e.g. 'Disney' above 'BIG HERO 6',
    # 'SATOSHI KON'S' above 'PERFECT BLUE') so title_only mode never nibbles adjacent non-title text.
    excl_keepout = np.zeros((h, w), dtype=bool)
    if excluded_boxes:
        for eb in excluded_boxes:
            ex0 = max(0, int(eb[0]))
            ey0 = max(0, int(eb[1]))
            ex1 = min(w, int(eb[2]))
            ey1 = min(h, int(eb[3]))
            if ex1 > ex0 and ey1 > ey0:
                excl_keepout[ey0:ey1, ex0:ex1] = True
        excl_keepout &= ~core_all

    # Determine per-region bounding boxes (from manifest regions or connected clusters)
    boxes: list[tuple[int, int, int, int]] = []
    if region_boxes:
        for b in region_boxes:
            x0, y0, x1, y1 = [int(v) for v in b]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0 and np.any(core_all[y0:y1, x0:x1]):
                boxes.append((x0, y0, x1, y1))

    if not boxes:
        # Cluster nearby glyphs via moderate dilation so each line/logo gets its own stroke scale
        cl_r = max(8, min(32, int(round(min(h, w) * 0.015))))
        cl_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cl_r + 1, 2 * cl_r + 1))
        grouped = cv2.dilate(core_all.astype(np.uint8) * 255, cl_k)
        num, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        for cid in range(1, num):
            x, y, bw, bh, _ = stats[cid]
            boxes.append((int(x), int(y), int(x + bw), int(y + bh)))

    final_mask = np.zeros((h, w), dtype=np.uint8)
    halo_mask = np.zeros((h, w), dtype=np.uint8)
    region_reports: list[dict[str, Any]] = []

    for x0, y0, x1, y1 in boxes:
        reg_core = core_all[y0:y1, x0:x1]
        reg_alpha = alpha[y0:y1, x0:x1]
        if not np.any(reg_core):
            continue

        # Measure stroke half-width strictly on confident stroke interior
        solid = (reg_alpha >= 0.45).astype(np.uint8)
        if np.count_nonzero(solid) < 8:
            solid = reg_core.astype(np.uint8)
        dt = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
        pos_dt = dt[dt > 0]
        stroke_half_w = float(np.percentile(pos_dt, 82)) if pos_dt.size > 0 else 2.0
        stroke_half_w = max(1.2, min(stroke_half_w, 40.0))

        # Scale-adaptive base dilation (compact for subtitles, generous for big display logos)
        base_r = int(round((2.0 + 0.32 * stroke_half_w) * max(0.3, float(stroke_dilation_scale))))
        base_r = max(2, min(10, base_r))

        halo_r = 0
        if enable_shadow_halo_detection and halo_sensitivity > 0.0:
            halo_r = int(round((5.0 + 0.95 * stroke_half_w) * float(halo_sensitivity)))
            halo_r = max(5, min(24, halo_r))

        halo_rx = int(round(halo_r * 1.45)) if halo_r > 0 else 0
        bg_band = max(14, halo_r + 12)
        pad_x = base_r + halo_rx + bg_band + 8
        pad_y = base_r + halo_r + bg_band + 8
        px0, py0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        px1, py1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

        # Isolate this region's pixels inside padded patch (keep full alpha to avoid sampling other text as bg!)
        patch_rgb = image_rgb[py0:py1, px0:px1]
        patch_all_core = core_all[py0:py1, px0:px1]
        patch_excl = excl_keepout[py0:py1, px0:px1]
        patch_reg_core = np.zeros((py1 - py0, px1 - px0), dtype=bool)
        patch_reg_core[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = reg_core
        patch_reg_alpha = np.zeros((py1 - py0, px1 - px0), dtype=np.float32)
        patch_reg_alpha[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = reg_alpha

        # 1. Base stroke dilation (never encroaching into explicitly excluded adjacent non-title text!)
        k_base = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * base_r + 1, 2 * base_r + 1))
        base_dil = (cv2.dilate(patch_reg_core.astype(np.uint8), k_base) > 0) & (~patch_excl)
        base_dil |= patch_reg_core

        # Tiny sliver bridge (closes narrow shadow traps between adjacent strokes without filling big counter-spaces)
        sliver_r = max(1, min(6, int(round(stroke_half_w * 0.34))))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sliver_r + 1, 2 * sliver_r + 1))
        base_clean = (cv2.morphologyEx(base_dil.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0) & (~patch_excl)
        base_clean |= patch_reg_core

        added_halo = np.zeros_like(base_clean, dtype=bool)

        # 2. Drop-shadow, metallic bevel rim & optical/VHS outer-glow detection
        if enable_shadow_halo_detection and halo_r > 0:
            # Slightly wider horizontal search captures anamorphic flares & VHS/CRT horizontal scanline bloom
            k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_rx + 1, 2 * halo_r + 1))
            ring_outer = cv2.dilate(base_clean.astype(np.uint8), k_ring) > 0
            search_ring = ring_outer & (~base_clean) & (~patch_all_core) & (~patch_excl)

            k_bg_in = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * (halo_rx + 3) + 1, 2 * (halo_r + 3) + 1)
            )
            k_bg_out = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * (halo_rx + bg_band) + 1, 2 * (halo_r + bg_band) + 1)
            )
            all_excl = (cv2.dilate((patch_all_core | patch_excl).astype(np.uint8), k_bg_in) > 0)
            bg_ring = (cv2.dilate(base_clean.astype(np.uint8), k_bg_out) > 0) & (~all_excl)

            if np.count_nonzero(search_ring) >= 16 and np.count_nonzero(bg_ring) >= 32:
                lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

                # Outlier-trim bg_ring so nearby bright billing blocks or dark vignette frames
                # never bias the clean background estimate or hide smooth backdrops!
                raw_bg_l = lab[:, :, 0][bg_ring]
                med_l_raw = float(np.median(raw_bg_l))
                mad_l_raw = max(1.5, float(1.4826 * np.median(np.abs(raw_bg_l - med_l_raw))))
                bg_ring_clean = bg_ring & (np.abs(lab[:, :, 0] - med_l_raw) <= max(14.0, 2.8 * mad_l_raw))
                if np.count_nonzero(bg_ring_clean) < 32:
                    bg_ring_clean = bg_ring

                sigma = max(6.0, float(halo_rx) * 1.1)
                bg_est = _normalized_gaussian_interp(lab, bg_ring_clean, sigma=sigma)

                # Local background luminance & chroma variability (prevents false triggers on noisy dark foliage/rock)
                bg_l_vals = lab[:, :, 0][bg_ring_clean]
                bg_l_mad = float(1.4826 * np.median(np.abs(bg_l_vals - np.median(bg_l_vals))))
                bg_a_vals = lab[:, :, 1][bg_ring_clean]
                bg_b_vals = lab[:, :, 2][bg_ring_clean]
                bg_ab_mad = float(
                    1.4826 * np.median(np.hypot(bg_a_vals - np.median(bg_a_vals), bg_b_vals - np.median(bg_b_vals)))
                )
                is_smooth_bg = bg_l_mad <= 7.0 and bg_ab_mad <= 6.5
                sens = max(0.35, float(halo_sensitivity))

                # Criterion A: Drop shadow (darker than local bg estimate, neutral chroma shift)
                l_drop = bg_est[:, :, 0] - lab[:, :, 0]
                ab_shift = np.hypot(lab[:, :, 1] - bg_est[:, :, 1], lab[:, :, 2] - bg_est[:, :, 2])
                shadow_thresh = max(14.0, 11.0 + 0.85 * bg_l_mad) / sens
                shadow_cand = search_ring & (l_drop >= shadow_thresh) & (ab_shift <= 24.0)

                # Criterion B: Color-matched & smooth-background optical/VHS outer glow
                glow_cand = np.zeros_like(shadow_cand)
                solid_fg = patch_reg_alpha >= 0.60
                if np.count_nonzero(solid_fg) >= 16:
                    fg_med_lab = np.median(lab[solid_fg], axis=0)
                    fg_ab = lab[:, :, 1:3][solid_fg] - 128.0
                    fg_med_ab = np.median(fg_ab, axis=0)
                    fg_chroma = float(np.hypot(fg_med_ab[0], fg_med_ab[1]))
                    if fg_chroma >= 14.0:
                        fg_dir = fg_med_ab / max(fg_chroma, 1e-4)
                        delta_ab = lab[:, :, 1:3] - bg_est[:, :, 1:3]
                        proj_toward_fg = delta_ab[:, :, 0] * fg_dir[0] + delta_ab[:, :, 1] * fg_dir[1]
                        l_lift = lab[:, :, 0] - bg_est[:, :, 0]
                        glow_thresh = max(12.0, 9.0 + 0.5 * bg_l_mad) / sens
                        glow_cand = (
                            search_ring
                            & (proj_toward_fg >= glow_thresh)
                            & (l_lift >= -4.0)
                        )
                    else:
                        # Achromatic / bright optical or VHS bloom on darker/colored backgrounds
                        fg_med_l = float(fg_med_lab[0])
                        bg_med_l = float(np.median(bg_l_vals))
                        if fg_med_l - bg_med_l >= 38.0:
                            l_lift = lab[:, :, 0] - bg_est[:, :, 0]
                            if is_smooth_bg:
                                # On clean smooth posters (e.g. VHS scanline blur on blue backdrop),
                                # capture subtle bright/tinted optical bloom shifting toward the white title!
                                to_fg = fg_med_lab[None, None, :] - bg_est
                                to_fg_norm = np.maximum(np.linalg.norm(to_fg, axis=2), 1.0)
                                diff_bg = lab - bg_est
                                proj_fg = np.sum(diff_bg * to_fg, axis=2) / to_fg_norm
                                smooth_thresh = max(6.5, 4.0 + 1.25 * bg_l_mad) / sens
                                glow_cand = search_ring & (
                                    (proj_fg >= smooth_thresh) | (l_lift >= smooth_thresh)
                                )
                            else:
                                glow_thresh = max(18.0, 14.0 + 0.9 * bg_l_mad) / sens
                                glow_cand = search_ring & (l_lift >= glow_thresh) & (ab_shift <= 16.0)

                # Criterion C: High-contrast metallic/stroked bevel rim in immediate narrow collar of large logos
                bevel_cand = np.zeros_like(shadow_cand)
                if stroke_half_w >= 8.0:
                    collar_r = min(6, max(3, int(round(halo_r * 0.35))))
                    k_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
                    collar = (cv2.dilate(base_clean.astype(np.uint8), k_col) > 0) & search_ring
                    delta_e = np.sqrt(
                        (lab[:, :, 0] - bg_est[:, :, 0]) ** 2
                        + (lab[:, :, 1] - bg_est[:, :, 1]) ** 2
                        + (lab[:, :, 2] - bg_est[:, :, 2]) ** 2
                    )
                    bevel_thresh = max(28.0, 22.0 + 1.1 * bg_l_mad) / sens
                    bevel_cand = collar & (delta_e >= bevel_thresh)

                # Criterion D: Alternating scanline / VHS glitch streaks around titles on smooth backdrops
                scanline_cand = np.zeros_like(shadow_cand)
                if is_smooth_bg:
                    gray_p = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    dy_p = np.abs(cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
                    bg_dy_p90 = float(np.percentile(dy_p[bg_ring_clean], 90))
                    if bg_dy_p90 <= 4.5:
                        scan_thresh = max(5.2, bg_dy_p90 * 1.85) / sens
                        raw_scan = search_ring & (dy_p >= scan_thresh)
                        if np.any(raw_scan):
                            # Bridge 1px alternating dark/bright VHS scanline rows vertically & slightly horizontally
                            k_scan = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                            scanline_cand = (
                                (cv2.morphologyEx(raw_scan.astype(np.uint8), cv2.MORPH_CLOSE, k_scan) > 0)
                                & search_ring
                            )

                raw_halo = shadow_cand | glow_cand | bevel_cand | scanline_cand
                connected_halo = _keep_connected_to_seed(raw_halo, base_clean)

                # Smooth halo slightly and enforce conservative area cap (never swallow large dark clothing/cliffs)
                base_area = max(1, int(np.count_nonzero(base_clean)))
                if np.any(connected_halo):
                    k_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7 if is_smooth_bg else 5, 5))
                    connected_halo = (
                        (cv2.dilate(connected_halo.astype(np.uint8), k_h) > 0)
                        & ring_outer
                        & (~base_clean)
                        & (~patch_excl)
                    )
                    halo_area = int(np.count_nonzero(connected_halo))
                    cap_mult = 2.6 if is_smooth_bg else 1.35
                    max_allowed_halo = int(round(base_area * (cap_mult * sens)))
                    if halo_area > max_allowed_halo:
                        dist_from_base = cv2.distanceTransform((~base_clean).astype(np.uint8), cv2.DIST_L2, 5)
                        halo_dists = dist_from_base[connected_halo]
                        cutoff = float(np.percentile(halo_dists, 100.0 * max_allowed_halo / max(halo_area, 1)))
                        connected_halo = connected_halo & (dist_from_base <= cutoff)
                    added_halo = connected_halo

        reg_final = base_clean | added_halo
        final_mask[py0:py1, px0:px1] = np.where(reg_final, 255, final_mask[py0:py1, px0:px1])
        halo_mask[py0:py1, px0:px1] = np.where(added_halo, 255, halo_mask[py0:py1, px0:px1])
        region_reports.append({
            "bbox_xyxy": [x0, y0, x1, y1],
            "stroke_half_width_px": round(stroke_half_w, 2),
            "base_dilation_px": base_r,
            "halo_search_px": halo_r,
            "base_pixels": int(np.count_nonzero(base_clean)),
            "halo_added_pixels": int(np.count_nonzero(added_halo)),
        })

    # Halo diagnostic mask excludes any core pixels from overlapping regions
    halo_mask[core_all] = 0
    return final_mask, halo_mask, {
        "has_title_pixels": True,
        "regions_processed": len(region_reports),
        "total_title_mask_pixels": int(np.count_nonzero(final_mask)),
        "total_halo_added_pixels": int(np.count_nonzero(halo_mask)),
        "regions": region_reports,
    }


def bridge_billing_block_boxes(
    boxes: list[dict[str, Any]],
    h: int,
    w: int,
) -> list[list[list[float]]]:
    """Generate bridge polygons connecting horizontally aligned small credit/billing boxes.

    Prevents orphan un-detected ultra-condensed words (like 'OF', 'AND', ratings icons)
    inside movie billing blocks from surviving text removal.
    """
    small_items: list[tuple[float, float, float, float]] = []
    max_small_h = max(44.0, float(h) * 0.032)
    for item in boxes:
        bbox = item.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in bbox]
        bh = y1 - y0
        bw = x1 - x0
        if 3.0 <= bh <= max_small_h and bw >= 3.0:
            small_items.append((x0, y0, x1, y1))

    if len(small_items) < 2:
        return []

    small_items.sort(key=lambda b: (b[1], b[0]))
    bridges: list[list[list[float]]] = []
    n = len(small_items)
    for i in range(n):
        ax0, ay0, ax1, ay1 = small_items[i]
        ah = ay1 - ay0
        acy = 0.5 * (ay0 + ay1)
        best_j = -1
        best_gap = 1e9
        for j in range(n):
            if i == j:
                continue
            bx0, by0, bx1, by1 = small_items[j]
            gap = bx0 - ax1
            if gap <= 0.0:
                continue
            bh = by1 - by0
            bcy = 0.5 * (by0 + by1)
            avg_h = 0.5 * (ah + bh)
            if gap > avg_h * 3.0:
                continue
            if abs(acy - bcy) > avg_h * 0.45:
                continue
            if not (0.50 <= (bh / max(ah, 1.0)) <= 2.0):
                continue
            if gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j >= 0:
            bx0, by0, bx1, by1 = small_items[best_j]
            ty0 = max(0.0, min(ay0, by0))
            ty1 = min(float(h - 1), max(ay1, by1))
            tx0 = max(0.0, ax1 - 1.0)
            tx1 = min(float(w - 1), bx0 + 1.0)
            bridges.append([[tx0, ty0], [tx1, ty0], [tx1, ty1], [tx0, ty1]])
    return bridges


def build_nontitle_removal_mask(
    image_rgb: np.ndarray,
    *,
    title_alpha_01: Optional[np.ndarray] = None,
    title_removal_mask: Optional[np.ndarray] = None,
    excluded_title_neighbor_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    protect_title: bool = False,
    ocr_engine: Optional[PosterOCREngine] = None,
    ocr_preset: str = "ppocr_v6_det_v5_rec",
    enable_billing_bridge: bool = True,
    use_hisam_for_large_nontitle: bool = True,
    device: str = "auto",
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Detect and build a scale-aware removal mask for non-title poster text (cast/credits/taglines)."""
    t0 = time.perf_counter()
    h, w = image_rgb.shape[:2]
    engine = ocr_engine or PosterOCREngine()
    ocr_cfg = OCRConfig(
        enabled=True,
        ocr_preset=ocr_preset,
        max_input_side=1600,
        rec_score_threshold=0.25,
        enable_title_band_rescue=False,
    )
    ocr_res = engine.analyze(image_rgb, ocr_cfg)

    title_ref = np.zeros((h, w), dtype=bool)
    if title_removal_mask is not None and np.any(title_removal_mask > 0):
        title_ref |= title_removal_mask > 0
    if title_alpha_01 is not None and np.any(title_alpha_01 > 0.05):
        title_ref |= title_alpha_01 > 0.05

    kept_boxes: list[dict[str, Any]] = []
    skipped_title_boxes = 0
    for item in ocr_res.boxes:
        poly = item.get("polygon")
        bbox = item.get("bbox_xyxy")
        if not poly or len(poly) < 3 or not bbox:
            continue
        x0 = max(0, int(math.floor(bbox[0])))
        y0 = max(0, int(math.floor(bbox[1])))
        x1 = min(w, int(math.ceil(bbox[2])))
        y1 = min(h, int(math.ceil(bbox[3])))
        if x1 <= x0 or y1 <= y0:
            continue
        if np.any(title_ref):
            poly_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
            pts[:, 0] = np.clip(pts[:, 0] - x0, 0, x1 - x0 - 1)
            pts[:, 1] = np.clip(pts[:, 1] - y0, 0, y1 - y0 - 1)
            cv2.fillPoly(poly_m, [np.rint(pts).astype(np.int32)], 1)
            box_area = max(1, int(np.count_nonzero(poly_m)))
            overlap = int(np.count_nonzero((poly_m > 0) & title_ref[y0:y1, x0:x1]))
            if (overlap / float(box_area)) >= 0.42:
                skipped_title_boxes += 1
                continue
        kept_boxes.append(item)

    # Inject non-title boxes already verified by MovieTitleEngine's zoomed local OCR
    # (e.g. tiny stylized 'Disney' above 'BIG HERO 6' or 'SATOSHI KON'S' above 'PERFECT BLUE')
    if excluded_title_neighbor_boxes:
        for ex0, ey0, ex1, ey1 in excluded_title_neighbor_boxes:
            x0, y0 = max(0, int(ex0)), max(0, int(ey0))
            x1, y1 = min(w, int(ex1)), min(h, int(ey1))
            if x1 > x0 and y1 > y0:
                kept_boxes.append({
                    "text": "",
                    "bbox_xyxy": [x0, y0, x1, y1],
                    "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    "protected": True,
                    "source": "title_manifest_excluded",
                })

    if not kept_boxes:
        return np.zeros((h, w), dtype=np.uint8), [], {
            "ocr_total_boxes": len(ocr_res.boxes),
            "nontitle_boxes": 0,
            "skipped_title_boxes": skipped_title_boxes,
            "bridges_added": 0,
            "hisam_refined_boxes": 0,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    large_h_thresh = max(48.0, float(h) * 0.032)
    small_mask = np.zeros((h, w), dtype=np.uint8)
    large_boxes: list[dict[str, Any]] = []

    for item in kept_boxes:
        bbox = item["bbox_xyxy"]
        bh = float(bbox[3] - bbox[1])
        text_str = str(item.get("text", "") or "")
        if bh >= large_h_thresh:
            large_boxes.append(item)
        else:
            pts = np.asarray(item["polygon"], dtype=np.float32).reshape((-1, 2))
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            if _BOXED_BADGE_KEYWORDS.search(text_str):
                # Expand boxed studio/rating plaques (e.g. red MARVEL box, PG-13 frame) so outer plaque border is erased too
                pad_b = max(10, int(round(bh * 0.35)))
                bx0 = max(0, int(math.floor(bbox[0])) - pad_b)
                by0 = max(0, int(math.floor(bbox[1])) - pad_b)
                bx1 = min(w, int(math.ceil(bbox[2])) + pad_b)
                by1 = min(h, int(math.ceil(bbox[3])) + pad_b)
                small_mask[by0:by1, bx0:bx1] = 255
            else:
                cv2.fillPoly(small_mask, [np.rint(pts).astype(np.int32)], 255)

    bridges_added = 0
    if enable_billing_bridge:
        bridges = bridge_billing_block_boxes(kept_boxes, h, w)
        bridges_added = len(bridges)
        for bpoly in bridges:
            pts = np.rint(np.asarray(bpoly, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(small_mask, [pts], 255)

    # Compact dilation for dense small credits/billing lines (clears shadow & AA cleanly)
    extra_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(small_mask > 0):
        sm_r = max(3, min(6, int(round(min(h, w) * 0.0032))))
        k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sm_r + 1, 2 * sm_r + 1))
        extra_mask = cv2.bitwise_or(extra_mask, cv2.dilate(small_mask, k_sm))

    # Scale-aware local stroke segmentation for large non-title text + Hi-SAM complementary discovery
    hisam_refined = 0
    hisam_sameline_px = 0
    hisam_billing_px = 0
    hisam_error: Optional[str] = None
    hisam_seg = None
    if use_hisam_for_large_nontitle and torch.cuda.is_available() and device != "cpu":
        try:
            from poster_engine.typography.hisam_backend import HiSAMTextSegmenter

            seg = HiSAMTextSegmenter(device=device, auto_unload=False)
            if seg.is_available() and seg.has_specialist("hiertext"):
                hisam_seg = seg
        except Exception as exc:
            hisam_error = f"{type(exc).__name__}: {exc}"
            hisam_seg = None

    local_matter = LocalContrastTextAlphaMatter()
    try:
        for item in large_boxes:
            bbox = item["bbox_xyxy"]
            x0 = max(0, int(math.floor(bbox[0])))
            y0 = max(0, int(math.floor(bbox[1])))
            x1 = min(w, int(math.ceil(bbox[2])))
            y1 = min(h, int(math.ceil(bbox[3])))
            if x1 <= x0 or y1 <= y0:
                continue
            bw, bh = x1 - x0, y1 - y0
            pad = max(12, int(round(bh * 0.35)))
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
            crop = image_rgb[cy0:cy1, cx0:cx1]

            # Polygon gate (slightly expanded so strokes & flourishes stay inside OCR box)
            poly_gate = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
            pts = np.asarray(item["polygon"], dtype=np.float32).reshape((-1, 2))
            pts[:, 0] = np.clip(pts[:, 0] - cx0, 0, cx1 - cx0 - 1)
            pts[:, 1] = np.clip(pts[:, 1] - cy0, 0, cy1 - cy0 - 1)
            cv2.fillPoly(poly_gate, [np.rint(pts).astype(np.int32)], 255)
            gate_r = max(5, min(14, int(round(bh * 0.14))))
            k_gate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gate_r + 1, 2 * gate_r + 1))
            poly_gate_dil = cv2.dilate(poly_gate, k_gate) > 0

            stroke_prob: Optional[np.ndarray] = None
            if hisam_seg is not None:
                try:
                    logits = hisam_seg._infer_single_crop_logits(crop, "hiertext")
                    stroke_prob = hisam_seg._sigmoid_np(logits)
                    hisam_refined += 1
                except Exception:
                    stroke_prob = None

            if stroke_prob is None:
                rel_box = {
                    "bbox_xyxy": [x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0],
                    "polygon": pts.tolist(),
                    "protected": True,
                }
                stroke_prob = local_matter.matte_from_boxes(crop, [rel_box]).alpha

            gated_prob = np.where(poly_gate_dil, stroke_prob, 0.0).astype(np.float32)

            # Detect solid rectangular studio/badge plaques (e.g. white "MARVEL" inside a solid red box):
            # either known studio badge text or uniform flat interior plaque contrasting sharply with outer ring.
            is_boxed_plaque = bool(_BOXED_BADGE_KEYWORDS.search(str(item.get("text", "") or "")))
            if not is_boxed_plaque and np.count_nonzero(poly_gate > 0) >= 64:
                plaque_bg = (poly_gate > 0) & (gated_prob < 0.25)
                k_out_pl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                outer_pl = (cv2.dilate(poly_gate, k_out_pl) > 0) & (poly_gate == 0)
                if np.count_nonzero(plaque_bg) >= 32 and np.count_nonzero(outer_pl) >= 32:
                    crop_lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
                    in_lab = crop_lab[plaque_bg]
                    out_lab = crop_lab[outer_pl]
                    in_std = float(np.mean(np.std(in_lab, axis=0)))
                    med_delta_e = float(np.linalg.norm(np.median(in_lab, axis=0) - np.median(out_lab, axis=0)))
                    if in_std <= 14.0 and med_delta_e >= 30.0:
                        is_boxed_plaque = True

            # Horizontal coverage guard: if Hi-SAM misses faint/low-contrast letters inside a confirmed OCR box
            # (e.g. faint gray taglines over misty clouds), union with the compact OCR polygon so zero ghost letters remain.
            poly_cols = np.any(poly_gate > 0, axis=0)
            stroke_cols = np.any((gated_prob >= 0.28) & (poly_gate > 0), axis=0)
            col_coverage = float(np.count_nonzero(stroke_cols)) / max(1.0, float(np.count_nonzero(poly_cols)))

            if not is_boxed_plaque and np.count_nonzero(gated_prob >= 0.25) >= 12 and col_coverage >= 0.72:
                sub_mask, _, _ = build_title_removal_mask(
                    crop,
                    gated_prob,
                    enable_shadow_halo_detection=True,
                    halo_sensitivity=0.85,
                    stroke_dilation_scale=1.0,
                )
                extra_mask[cy0:cy1, cx0:cx1] = np.maximum(extra_mask[cy0:cy1, cx0:cx1], sub_mask)
            else:
                # Union stroke mask (if any) with compact dilated OCR polygon to remove boxed plaques / faint letters
                if is_boxed_plaque:
                    pad_pl = max(12, int(round(bh * 0.25)))
                    k_fb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_pl + 1, 2 * pad_pl + 1))
                else:
                    k_fb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                poly_fill = cv2.dilate(poly_gate, k_fb)
                if np.count_nonzero(gated_prob >= 0.25) >= 12:
                    sub_mask, _, _ = build_title_removal_mask(
                        crop,
                        gated_prob,
                        enable_shadow_halo_detection=False,
                        stroke_dilation_scale=1.0,
                    )
                    poly_fill = np.maximum(poly_fill, sub_mask)
                extra_mask[cy0:cy1, cx0:cx1] = np.maximum(extra_mask[cy0:cy1, cx0:cx1], poly_fill)

        # Complementary Hi-SAM discovery strictly gated by OCR context (zero false positives on faces/artwork):
        # 1) Same-line horizontal extension (catches spaced-out letters like 'I  T' next to 'BEGINS')
        # 2) Confirmed bottom billing-block zone (catches low-contrast dark-blue billing lines & bottom studio marks)
        if hisam_seg is not None and kept_boxes:
            try:
                g_logits = hisam_seg._infer_single_crop_logits(image_rgb, "hiertext")
                g_prob = hisam_seg._sigmoid_np(g_logits)
                if np.any(title_ref):
                    k_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    t_excl = cv2.dilate(title_ref.astype(np.uint8), k_t) > 0
                else:
                    t_excl = np.zeros((h, w), dtype=bool)

                # Gate 1: Same-line horizontal extension around OCR boxes
                line_corridor = np.zeros((h, w), dtype=np.uint8)
                for item in kept_boxes:
                    bx0, by0, bx1, by1 = [float(v) for v in item["bbox_xyxy"]]
                    bh = by1 - by0
                    if bh > h * 0.08 or bh < 6.0:
                        continue
                    ext_x = min(w * 0.28, bh * 5.5)
                    ext_y = bh * 0.28
                    rx0 = max(0, int(math.floor(bx0 - ext_x)))
                    ry0 = max(0, int(math.floor(by0 - ext_y)))
                    rx1 = min(w, int(math.ceil(bx1 + ext_x)))
                    ry1 = min(h, int(math.ceil(by1 + ext_y)))
                    line_corridor[ry0:ry1, rx0:rx1] = 255

                cand_line = ((g_prob >= 0.42) & (line_corridor > 0) & (~t_excl)).astype(np.uint8)
                if np.any(cand_line):
                    num_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(cand_line, connectivity=8)
                    accepted_line = np.zeros((h, w), dtype=np.uint8)
                    for cid in range(1, num_c):
                        ch = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
                        cw = int(stats_c[cid, cv2.CC_STAT_WIDTH])
                        area = int(stats_c[cid, cv2.CC_STAT_AREA])
                        if area >= 10 and 4 <= ch <= int(h * 0.085) and cw <= int(w * 0.35):
                            accepted_line[labels_c == cid] = 255
                    if np.any(accepted_line):
                        k_ext = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                        accepted_line = cv2.dilate(accepted_line, k_ext)
                        accepted_line[t_excl] = 0
                        hisam_sameline_px = int(np.count_nonzero((accepted_line > 0) & (extra_mask == 0)))
                        extra_mask = cv2.bitwise_or(extra_mask, accepted_line)

                # Gate 2: Confirmed bottom billing-block zone (zoomed Hi-SAM pass for tiny low-contrast credits)
                bottom_thresh_y = int(round(h * 0.74))
                bottom_small_ys: list[int] = []
                for item in kept_boxes:
                    bx0, by0, bx1, by1 = [float(v) for v in item["bbox_xyxy"]]
                    if by0 >= bottom_thresh_y and (by1 - by0) <= max(48.0, h * 0.045):
                        bottom_small_ys.append(int(math.floor(by0)))
                if len(bottom_small_ys) >= 2:
                    bill_y0 = max(bottom_thresh_y, min(bottom_small_ys) - 10)
                    # Zoomed Hi-SAM pass on bottom strip (or 2 horizontal tiles if very wide)
                    strip = image_rgb[bill_y0:h, :]
                    sh_s, sw_s = strip.shape[:2]
                    if sh_s >= 32:
                        if sw_s > 1100:
                            mid = sw_s // 2
                            ov = 96
                            l_prob = hisam_seg._sigmoid_np(hisam_seg._infer_single_crop_logits(strip[:, : mid + ov], "hiertext"))
                            r_prob = hisam_seg._sigmoid_np(hisam_seg._infer_single_crop_logits(strip[:, mid - ov :], "hiertext"))
                            b_prob = np.zeros((sh_s, sw_s), dtype=np.float32)
                            b_prob[:, : mid + ov] = np.maximum(b_prob[:, : mid + ov], l_prob)
                            b_prob[:, mid - ov :] = np.maximum(b_prob[:, mid - ov :], r_prob)
                        else:
                            b_prob = hisam_seg._sigmoid_np(hisam_seg._infer_single_crop_logits(strip, "hiertext"))
                        bill_hit = (b_prob >= 0.34).astype(np.uint8) * 255
                        # Remove tiny dust (<6 px) then dilate cleanly to merge tight low-contrast credit strokes
                        num_b, labels_b, stats_b, _ = cv2.connectedComponentsWithStats(bill_hit, connectivity=8)
                        clean_bill = np.zeros_like(bill_hit)
                        for cid in range(1, num_b):
                            if int(stats_b[cid, cv2.CC_STAT_AREA]) >= 6 and int(stats_b[cid, cv2.CC_STAT_HEIGHT]) <= int(h * 0.08):
                                clean_bill[labels_b == cid] = 255
                        if np.any(clean_bill):
                            k_bill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                            clean_bill = cv2.dilate(clean_bill, k_bill)
                            clean_bill[t_excl[bill_y0:h, :]] = 0
                            hisam_billing_px = int(
                                np.count_nonzero((clean_bill > 0) & (extra_mask[bill_y0:h, :] == 0))
                            )
                            extra_mask[bill_y0:h, :] = cv2.bitwise_or(extra_mask[bill_y0:h, :], clean_bill)
            except Exception as exc:
                hisam_error = f"{type(exc).__name__}: {exc}"
    finally:
        if hisam_seg is not None:
            hisam_seg.unload()

    # In `non_title_only` mode, never let non-title dilation touch the preserved title/subtitle!
    if protect_title and title_alpha_01 is not None and np.any(title_alpha_01 > 0.04):
        k_prot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        prot = cv2.dilate((title_alpha_01 > 0.04).astype(np.uint8), k_prot) > 0
        extra_mask[prot] = 0

    return extra_mask, kept_boxes, {
        "ocr_total_boxes": len(ocr_res.boxes),
        "nontitle_boxes": len(kept_boxes),
        "small_boxes": len(kept_boxes) - len(large_boxes),
        "large_boxes": len(large_boxes),
        "skipped_title_boxes": skipped_title_boxes,
        "bridges_added": bridges_added,
        "hisam_refined_boxes": hisam_refined,
        "hisam_sameline_added_pixels": hisam_sameline_px,
        "hisam_billing_added_pixels": hisam_billing_px,
        "hisam_error": hisam_error,
        "nontitle_mask_pixels": int(np.count_nonzero(extra_mask)),
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def cluster_mask_regions(
    mask_u8: np.ndarray,
    *,
    min_context_px: int = 144,
    max_crop_side: int = 1280,
) -> list[tuple[int, int, int, int]]:
    """Group removal mask pixels into contextual crop boxes for native-resolution inpainting."""
    h, w = mask_u8.shape[:2]
    if not np.any(mask_u8 > 0):
        return []

    merge_r = max(24, min(72, int(round(min(h, w) * 0.04))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_r + 1, 2 * merge_r + 1))
    grouped = cv2.dilate((mask_u8 > 0).astype(np.uint8) * 255, k)
    num, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    raw_crops: list[list[int]] = []
    for cid in range(1, num):
        x, y, bw, bh, _ = stats[cid]
        # Re-tighten to actual mask pixels inside the component box
        sub = mask_u8[y : y + bh, x : x + bw] > 0
        ys, xs = np.where(sub)
        if ys.size == 0:
            continue
        tx0, ty0 = int(x + xs.min()), int(y + ys.min())
        tx1, ty1 = int(x + xs.max() + 1), int(y + ys.max() + 1)
        tbw, tbh = tx1 - tx0, ty1 - ty0

        pad_x = max(min_context_px, int(round(tbw * 0.35)))
        pad_y = max(min_context_px, int(round(tbh * 0.55)))

        # Ensure generous minimum context window so LaMa FFC sees surrounding scene patterns
        cx0 = max(0, tx0 - pad_x)
        cy0 = max(0, ty0 - pad_y)
        cx1 = min(w, tx1 + pad_x)
        cy1 = min(h, ty1 + pad_y)

        min_win = min(384, min(h, w))
        if (cx1 - cx0) < min_win:
            extra = (min_win - (cx1 - cx0)) // 2 + 1
            cx0 = max(0, cx0 - extra)
            cx1 = min(w, cx0 + min_win)
            cx0 = max(0, cx1 - min_win)
        if (cy1 - cy0) < min_win:
            extra = (min_win - (cy1 - cy0)) // 2 + 1
            cy0 = max(0, cy0 - extra)
            cy1 = min(h, cy0 + min_win)
            cy0 = max(0, cy1 - min_win)

        raw_crops.append([cx0, cy0, cx1, cy1])

    # Merge overlapping crops whenever the union stays within max_crop_side
    merged = True
    while merged and len(raw_crops) > 1:
        merged = False
        out: list[list[int]] = []
        used = [False] * len(raw_crops)
        for i in range(len(raw_crops)):
            if used[i]:
                continue
            cur = list(raw_crops[i])
            used[i] = True
            for j in range(i + 1, len(raw_crops)):
                if used[j]:
                    continue
                b = raw_crops[j]
                ix0, iy0 = max(cur[0], b[0]), max(cur[1], b[1])
                ix1, iy1 = min(cur[2], b[2]), min(cur[3], b[3])
                if ix1 > ix0 and iy1 > iy0:
                    ux0, uy0 = min(cur[0], b[0]), min(cur[1], b[1])
                    ux1, uy1 = max(cur[2], b[2]), max(cur[3], b[3])
                    inter_a = (ix1 - ix0) * (iy1 - iy0)
                    min_a = min((cur[2] - cur[0]) * (cur[3] - cur[1]), (b[2] - b[0]) * (b[3] - b[1]))
                    if (ux1 - ux0) <= max_crop_side and (uy1 - uy0) <= max_crop_side and (inter_a / max(min_a, 1)) >= 0.20:
                        cur = [ux0, uy0, ux1, uy1]
                        used[j] = True
                        merged = True
            out.append(cur)
        raw_crops = out

    return [(c[0], c[1], c[2], c[3]) for c in raw_crops]


def match_local_film_grain(
    original_rgb: np.ndarray,
    inpainted_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    seed: int = 20261208,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Inject subtle, bounded luminance film grain inside smooth inpainted holes to match surroundings."""
    mask_bool = mask_u8 > 0
    if not np.any(mask_bool):
        return inpainted_rgb, {"applied": False, "reason": "empty_mask"}

    h, w = mask_u8.shape[:2]
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    border_ring = (cv2.dilate(mask_bool.astype(np.uint8), k_out) > 0) & (
        ~(cv2.dilate(mask_bool.astype(np.uint8), k_in) > 0)
    )
    inner_core = cv2.erode(mask_bool.astype(np.uint8), k_in) > 0

    if np.count_nonzero(border_ring) < 64 or np.count_nonzero(inner_core) < 32:
        return inpainted_rgb, {"applied": False, "reason": "insufficient_area"}

    orig_y = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inp_y = cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    orig_hp = orig_y - cv2.GaussianBlur(orig_y, (5, 5), sigmaX=1.1)
    inp_hp = inp_y - cv2.GaussianBlur(inp_y, (5, 5), sigmaX=1.1)

    b_vals = orig_hp[border_ring]
    i_vals = inp_hp[inner_core]
    border_std = float(1.4826 * np.median(np.abs(b_vals - np.median(b_vals))))
    inpaint_std = float(1.4826 * np.median(np.abs(i_vals - np.median(i_vals))))

    # Only match grain if border has real photographic grain and inpainted zone is clearly smoother
    if border_std < 1.8 or inpaint_std >= 0.78 * border_std:
        return inpainted_rgb, {
            "applied": False,
            "border_grain_std": round(border_std, 3),
            "inpaint_grain_std": round(inpaint_std, 3),
        }

    deficit = math.sqrt(max(0.0, border_std * border_std - inpaint_std * inpaint_std))
    inject_std = min(3.2, deficit * 0.65)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    # Band-limit slightly to mimic real photographic grain rather than pixel salt-and-pepper
    noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=0.6)
    noise = noise / max(float(np.std(noise)), 1e-4) * inject_std

    dist_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.where(mask_bool, np.clip(dist_in / 4.0, 0.0, 1.0), 0.0).astype(np.float32)

    out = inpainted_rgb.astype(np.float32) + (noise * weight)[:, :, None]
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out_u8[~mask_bool] = original_rgb[~mask_bool]
    return out_u8, {
        "applied": True,
        "border_grain_std": round(border_std, 3),
        "inpaint_grain_std": round(inpaint_std, 3),
        "injected_std": round(inject_std, 3),
    }


def _compute_seam_gradient_ratio(
    clean_rgb: np.ndarray,
    mask_u8: np.ndarray,
) -> float:
    """Measure gradient continuity across the removal mask border vs surrounding clean background."""
    mask_bool = mask_u8 > 0
    if not np.any(mask_bool):
        return 1.0
    gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    k3 = np.ones((3, 3), np.uint8)
    border = (cv2.dilate(mask_bool.astype(np.uint8), k3) > 0) ^ (
        cv2.erode(mask_bool.astype(np.uint8), k3) > 0
    )
    k_ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg_ring = (cv2.dilate(mask_bool.astype(np.uint8), k_ring_out) > 0) & (
        ~(cv2.dilate(mask_bool.astype(np.uint8), k_ring_in) > 0)
    )
    if np.count_nonzero(border) < 8 or np.count_nonzero(bg_ring) < 32:
        return 1.0
    border_grad = float(np.mean(gmag[border]))
    bg_grad = float(np.mean(gmag[bg_ring]))
    return round(border_grad / max(bg_grad, 1.0), 4)


def _composite_straight_alpha(bg_rgb: np.ndarray, fg_rgba: np.ndarray) -> np.ndarray:
    a = fg_rgba[:, :, 3:4].astype(np.float32) / 255.0
    comp = fg_rgba[:, :, :3].astype(np.float32) * a + bg_rgb.astype(np.float32) * (1.0 - a)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def _render_mask_overlay(
    image_rgb: np.ndarray,
    title_removal_mask: np.ndarray,
    halo_extension_mask: np.ndarray,
    extra_text_removal_mask: np.ndarray,
) -> np.ndarray:
    """Color-coded mask diagnostic overlay: red=title base, amber=detected shadow/glow halo, cyan=non-title text."""
    vis = image_rgb.astype(np.float32).copy()
    title_base = (title_removal_mask > 0) & (halo_extension_mask == 0)
    halo = halo_extension_mask > 0
    extra = (extra_text_removal_mask > 0) & (title_removal_mask == 0)

    def _tint(mask_b: np.ndarray, color_rgb: tuple[float, float, float], alpha: float) -> None:
        if np.any(mask_b):
            col = np.asarray(color_rgb, dtype=np.float32)
            vis[mask_b] = vis[mask_b] * (1.0 - alpha) + col * alpha

    _tint(extra, (56.0, 210.0, 255.0), 0.52)
    _tint(halo, (255.0, 176.0, 32.0), 0.58)
    _tint(title_base, (255.0, 68.0, 68.0), 0.55)
    return np.clip(np.rint(vis), 0, 255).astype(np.uint8)


def _label_panel(img: np.ndarray, label: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(26, min(44, int(round(h * 0.045))))
    cv2.rectangle(out, (0, 0), (min(w, max(220, len(label) * 12 + 24)), bar_h), (18, 18, 22), -1)
    cv2.putText(
        out,
        label,
        (10, int(bar_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, min(0.85, bar_h / 42.0)),
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return out


def _build_diagnostic_panels(
    original_rgb: np.ndarray,
    mask_overlay_rgb: np.ndarray,
    clean_scene_rgb: np.ndarray,
    recomposited_rgb: np.ndarray,
    focus_mask: np.ndarray,
    has_title_layer: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build full side-by-side comparison and zoomed closeup inspection panel."""
    h, w = original_rgb.shape[:2]
    # Full comparison: Original | Clean Scene (scaled cleanly to max 1080 height for fast viewing)
    scale = min(1.0, 1080.0 / float(max(h, w)))
    tw, th = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    orig_s = cv2.resize(original_rgb, (tw, th), interpolation=cv2.INTER_AREA) if scale < 1.0 else original_rgb
    clean_s = cv2.resize(clean_scene_rgb, (tw, th), interpolation=cv2.INTER_AREA) if scale < 1.0 else clean_scene_rgb
    sep = np.full((th, 4, 3), 24, dtype=np.uint8)
    comparison = np.concatenate(
        [_label_panel(orig_s, "Original"), sep, _label_panel(clean_s, "Clean Scene")],
        axis=1,
    )

    # Zoomed closeup around focus mask (preferring title mask if present)
    ys, xs = np.where(focus_mask > 0)
    if ys.size == 0:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        pad_x = max(36, int(round((xs.max() - xs.min()) * 0.12)))
        pad_y = max(36, int(round((ys.max() - ys.min()) * 0.22)))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(w, int(xs.max()) + 1 + pad_x)
        y1 = min(h, int(ys.max()) + 1 + pad_y)

    crops = [
        _label_panel(original_rgb[y0:y1, x0:x1], "1. Original"),
        _label_panel(mask_overlay_rgb[y0:y1, x0:x1], "2. Removal Mask (Red=Title Amber=Halo Cyan=Extra)"),
        _label_panel(clean_scene_rgb[y0:y1, x0:x1], "3. Clean Scene (Inpainted)"),
    ]
    if has_title_layer:
        crops.append(_label_panel(recomposited_rgb[y0:y1, x0:x1], "4. Recomposited (Clean + Title)"))

    h_sep = np.full((4, x1 - x0, 3), 28, dtype=np.uint8)
    stacked: list[np.ndarray] = []
    for idx, c in enumerate(crops):
        if idx > 0:
            stacked.append(h_sep)
        stacked.append(c)
    closeup = np.concatenate(stacked, axis=0)
    return comparison, closeup


def merge_title_extraction_with_rescue(
    local_res: Optional[Any],
    rescued_res: Any,
) -> tuple[Optional[Any], dict[str, Any]]:
    """Selectively accept rescued title/subtitle layers per role without regressing intact local layers.

    Rules:
    - Evaluates `title` and `subtitle` independently so fixing a missing/broken subtitle NEVER
      overwrites an already-complete local main title.
    - When `local_res` has no valid layer for a role (missing or below min coverage), accept the
      rescued layer if its coverage is within sane bounds (`[0.001, 0.45]` title, `[0.0005, 0.25]` subtitle).
    - When `local_res` ALREADY has a valid layer for a role, accept the rescued replacement ONLY if
      it preserves >=85% of the existing local strokes (with 1px edge tolerance) AND adds meaningful
      missing strokes (>=12% area gain) without blowing up into artwork/credits (bounded area ratio
      and role max coverage).
    - If no role improved reliably, keep `local_res` untouched.
    """
    from poster_engine.typography.title_engine import TitleExtraction

    role_bounds = {
        "title": (0.001, 0.45, 2.80),
        "subtitle": (0.0005, 0.25, 6.00),
    }

    accepted_roles: list[str] = []
    kept_local_roles: list[str] = []
    rejected_roles: dict[str, str] = {}

    if local_res is None:
        h, w = rescued_res.layers["combined"].shape[:2]
        final_layers: dict[str, np.ndarray] = {
            "title": np.zeros((h, w, 4), dtype=np.uint8),
            "subtitle": np.zeros((h, w, 4), dtype=np.uint8),
        }
        final_regions = []
        for role in ("title", "subtitle"):
            lo, hi, _ = role_bounds[role]
            r_layer = rescued_res.layers.get(role)
            if r_layer is None:
                continue
            r_cov = float(np.mean(r_layer[:, :, 3] > 24))
            if lo <= r_cov <= hi:
                final_layers[role] = r_layer.copy()
                final_regions.extend([r for r in rescued_res.regions if r.role == role])
                accepted_roles.append(role)
            elif r_cov > 0.0:
                rejected_roles[role] = f"out_of_bounds_cov_{r_cov:.4f}"

        if not accepted_roles:
            return None, {
                "accepted_roles": [],
                "kept_local_roles": [],
                "rejected_roles": rejected_roles,
                "rescued": False,
            }
        sub_px = final_layers["subtitle"][:, :, 3] > 0
        final_layers["title"][sub_px] = 0
        combined = final_layers["title"].copy()
        combined[sub_px] = final_layers["subtitle"][sub_px]
        final_layers["combined"] = combined
        merged_alignment = [
            a for a in rescued_res.report.get("alignment", []) if a.get("role") in accepted_roles
        ]
        merged = TitleExtraction(
            final_regions,
            final_layers,
            rescued_res.overlay.copy(),
            {
                **rescued_res.report,
                "alignment": merged_alignment,
                "rescue_merge": {
                    "accepted_roles": accepted_roles,
                    "kept_local_roles": [],
                    "rejected_roles": rejected_roles,
                },
            },
        )
        return merged, {
            "accepted_roles": accepted_roles,
            "kept_local_roles": [],
            "rejected_roles": rejected_roles,
            "rescued": True,
            "rescued_coverage": round(float(np.mean(combined[:, :, 3] > 24)), 5),
        }

    # Both local_res and rescued_res exist -> evaluate each role independently.
    h, w = local_res.layers["combined"].shape[:2]
    final_layers = {
        "title": local_res.layers["title"].copy(),
        "subtitle": local_res.layers["subtitle"].copy(),
    }
    final_regions = []
    k3 = np.ones((3, 3), dtype=np.uint8)

    for role in ("title", "subtitle"):
        lo, hi, max_ratio = role_bounds[role]
        loc_ly = local_res.layers.get(role)
        res_ly = rescued_res.layers.get(role)
        loc_bin = (loc_ly[:, :, 3] > 24) if loc_ly is not None else np.zeros((h, w), dtype=bool)
        res_bin = (res_ly[:, :, 3] > 24) if res_ly is not None else np.zeros((h, w), dtype=bool)
        loc_cov = float(np.mean(loc_bin))
        res_cov = float(np.mean(res_bin))
        loc_px = int(np.count_nonzero(loc_bin))
        res_px = int(np.count_nonzero(res_bin))

        if loc_cov < lo:
            if lo <= res_cov <= hi:
                final_layers[role] = res_ly.copy()
                final_regions.extend([r for r in rescued_res.regions if r.role == role])
                accepted_roles.append(role)
            else:
                if res_cov > 0.0:
                    rejected_roles[role] = f"missing_local_but_rescued_out_of_bounds_{res_cov:.4f}"
                final_regions.extend([r for r in local_res.regions if r.role == role])
        else:
            res_dil = cv2.dilate(res_bin.astype(np.uint8), k3) > 0
            preserved = float(np.count_nonzero(loc_bin & res_dil)) / float(max(1, loc_px))
            area_ratio = float(res_px) / float(max(1, loc_px))
            max_expand_cov = hi if role == "title" else min(hi, 0.12)
            if (
                lo <= res_cov <= max_expand_cov
                and preserved >= 0.85
                and 1.12 <= area_ratio <= max_ratio
            ):
                final_layers[role] = res_ly.copy()
                final_regions.extend([r for r in rescued_res.regions if r.role == role])
                accepted_roles.append(role)
            else:
                kept_local_roles.append(role)
                if res_px > 0:
                    rejected_roles[role] = f"kept_local(preserved={preserved:.2f},ratio={area_ratio:.2f})"
                final_regions.extend([r for r in local_res.regions if r.role == role])

    if not accepted_roles:
        return local_res, {
            "accepted_roles": [],
            "kept_local_roles": kept_local_roles,
            "rejected_roles": rejected_roles,
            "rescued": False,
        }

    sub_px = final_layers["subtitle"][:, :, 3] > 0
    final_layers["title"][sub_px] = 0
    combined = final_layers["title"].copy()
    combined[sub_px] = final_layers["subtitle"][sub_px]
    final_layers["combined"] = combined

    merged_alignment = [
        a for a in local_res.report.get("alignment", []) if a.get("role") not in accepted_roles
    ] + [
        a for a in rescued_res.report.get("alignment", []) if a.get("role") in accepted_roles
    ]
    merged = TitleExtraction(
        final_regions,
        final_layers,
        local_res.overlay.copy(),
        {
            **local_res.report,
            "alignment": merged_alignment,
            "rescue_merge": {
                "accepted_roles": accepted_roles,
                "kept_local_roles": kept_local_roles,
                "rejected_roles": rejected_roles,
            },
        },
    )
    return merged, {
        "accepted_roles": accepted_roles,
        "kept_local_roles": kept_local_roles,
        "rejected_roles": rejected_roles,
        "rescued": True,
        "rescued_coverage": round(float(np.mean(combined[:, :, 3] > 24)), 5),
    }


_LAMA_CPU_POOL: dict[str, Any] = {"inst": None}


class PosterCleanSceneEngine:
    """High-resolution local-crop poster title/text removal & clean scene reconstruction engine."""

    def __init__(self, device: str = "auto") -> None:
        self.device_pref = device
        self._lama = None
        self._lama_device: Optional[torch.device] = None
        self._ocr_engine: Optional[PosterOCREngine] = None

    def _get_ocr(self) -> PosterOCREngine:
        if self._ocr_engine is None:
            self._ocr_engine = PosterOCREngine()
        return self._ocr_engine

    def _load_lama(self, device_pref: str) -> torch.device:
        target = resolve_device(device_pref)
        if self._lama is not None and self._lama_device == target:
            return target
        self.unload_gpu_models()
        pooled = _LAMA_CPU_POOL.get("inst")
        if pooled is not None:
            try:
                if hasattr(pooled, "model"):
                    pooled.model.to(target)
                if hasattr(pooled, "device"):
                    pooled.device = target
                self._lama = pooled
                self._lama_device = target
                return target
            except Exception:
                _LAMA_CPU_POOL["inst"] = None
        from simple_lama_inpainting import SimpleLama

        inst = SimpleLama(device=target)
        _LAMA_CPU_POOL["inst"] = inst
        self._lama = inst
        self._lama_device = target
        return target

    def unload_gpu_models(self) -> None:
        if self._lama is not None:
            try:
                if hasattr(self._lama, "model"):
                    self._lama.model.to("cpu")
            except Exception:
                pass
        self._lama = None
        self._lama_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_lama_single(
        self,
        crop_rgb: np.ndarray,
        crop_mask_u8: np.ndarray,
        device_pref: str,
        max_side: int,
    ) -> tuple[np.ndarray, float]:
        """Run Big-LaMa on a single crop with exact modulo-8 padding crop-back."""
        ch, cw = crop_rgb.shape[:2]
        device = self._load_lama(device_pref)
        scale = min(1.0, float(max_side) / float(max(ch, cw)))
        if scale < 1.0:
            sw, sh = max(64, int(round(cw * scale))), max(64, int(round(ch * scale)))
            rgb_in = cv2.resize(crop_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            m_in = cv2.resize(crop_mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            sw, sh = cw, ch
            rgb_in, m_in = crop_rgb, crop_mask_u8

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        pil_out = self._lama(Image.fromarray(rgb_in, mode="RGB"), Image.fromarray(m_in, mode="L"))
        out_arr = np.asarray(pil_out.convert("RGB"), dtype=np.uint8)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_mb = 0.0

        # CRITICAL: SimpleLama pads right & bottom to a multiple of 8 without cropping back!
        out_arr = out_arr[:sh, :sw]
        if (sh, sw) != (ch, cw):
            out_arr = cv2.resize(out_arr, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
        return out_arr, peak_mb

    def _run_lama_crop_smart(
        self,
        crop_rgb: np.ndarray,
        crop_mask_u8: np.ndarray,
        cfg: CleanSceneConfig,
    ) -> tuple[np.ndarray, float, int]:
        """Inpaint a contextual crop at 1:1 native resolution, tiling oversized wide crops cleanly."""
        ch, cw = crop_rgb.shape[:2]
        max_side = int(cfg.max_crop_side)
        if max(ch, cw) <= max_side:
            out, peak = self._run_lama_single(crop_rgb, crop_mask_u8, cfg.device, max_side)
            return out, peak, 1

        # Check if individual mask components fit comfortably inside native-res tiles
        num, _, stats, _ = cv2.connectedComponentsWithStats((crop_mask_u8 > 0).astype(np.uint8), connectivity=8)
        max_comp_span = 0
        for cid in range(1, num):
            max_comp_span = max(max_comp_span, int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT]))

        overlap = max(128, min(int(cfg.tile_overlap_px), max_side // 3))
        if max_comp_span <= max_side - 192:
            # Native-resolution overlapping tile pass (preserves 100% sharpness on wide billing blocks!)
            stride = max(128, max_side - overlap)
            xs = list(range(0, max(1, cw - max_side + 1), stride))
            ys = list(range(0, max(1, ch - max_side + 1), stride))
            if xs[-1] != max(0, cw - max_side):
                xs.append(max(0, cw - max_side))
            if ys[-1] != max(0, ch - max_side):
                ys.append(max(0, ch - max_side))

            acc = np.zeros((ch, cw, 3), dtype=np.float32)
            w_acc = np.zeros((ch, cw, 1), dtype=np.float32)
            peak_all = 0.0
            tiles_run = 0
            for ty0 in ys:
                for tx0 in xs:
                    tx1 = min(cw, tx0 + max_side)
                    ty1 = min(ch, ty0 + max_side)
                    t_mask = crop_mask_u8[ty0:ty1, tx0:tx1]
                    if not np.any(t_mask > 0):
                        continue
                    t_out, peak = self._run_lama_single(
                        crop_rgb[ty0:ty1, tx0:tx1], t_mask, cfg.device, max_side
                    )
                    peak_all = max(peak_all, peak)
                    tiles_run += 1
                    th, tw = ty1 - ty0, tx1 - tx0
                    wy = np.hanning(th).astype(np.float32) if th > 2 else np.ones(th, np.float32)
                    wx = np.hanning(tw).astype(np.float32) if tw > 2 else np.ones(tw, np.float32)
                    win = np.maximum(np.outer(wy, wx), 1e-3)[:, :, None]
                    acc[ty0:ty1, tx0:tx1] += t_out.astype(np.float32) * win
                    w_acc[ty0:ty1, tx0:tx1] += win

            out = np.where(w_acc > 1e-4, acc / np.maximum(w_acc, 1e-4), crop_rgb.astype(np.float32))
            return np.clip(np.rint(out), 0, 255).astype(np.uint8), peak_all, tiles_run

        # Single contiguous hole exceeds max_side: use global downscale pass for unbroken structure
        out, peak = self._run_lama_single(crop_rgb, crop_mask_u8, cfg.device, max_side)
        return out, peak, 1

    def _inpaint_highres(
        self,
        image_rgb: np.ndarray,
        final_mask_u8: np.ndarray,
        cfg: CleanSceneConfig,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]
        mask_bool = final_mask_u8 > 0
        if not np.any(mask_bool):
            return image_rgb.copy(), {
                "backend": "noop_empty_mask",
                "crops_processed": 0,
                "tiles_evaluated": 0,
                "peak_vram_mb": 0.0,
                "inpaint_time_ms": 0.0,
                "non_mask_max_diff": 0,
            }

        if cfg.inpaint_backend == "opencv_fast":
            inp = PosterBackgroundInpainter(backend="opencv_fast", device="cpu", auto_unload=True)
            res = inp.inpaint(image_rgb, final_mask_u8)
            out_rgb = res.inpainted_rgb.copy()
            out_rgb[~mask_bool] = image_rgb[~mask_bool]
            return out_rgb, {
                "backend": "opencv_telea",
                "crops_processed": 1,
                "tiles_evaluated": 1,
                "peak_vram_mb": 0.0,
                "inpaint_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "non_mask_max_diff": 0,
            }

        # Neural Big-LaMa: native-res contextual crops or full-frame
        canvas = image_rgb.copy()
        peak_vram = 0.0
        crops_meta: list[dict[str, Any]] = []
        total_tiles = 0
        backend_used = "lama_native_crop"

        try:
            if cfg.native_crop_inpaint:
                crops = cluster_mask_regions(
                    final_mask_u8,
                    min_context_px=int(cfg.min_crop_context_px),
                    max_crop_side=int(cfg.max_crop_side),
                )
            else:
                crops = [(0, 0, w, h)]
                backend_used = "lama_full_frame"

            for cx0, cy0, cx1, cy1 in crops:
                crop_mask = final_mask_u8[cy0:cy1, cx0:cx1]
                if not np.any(crop_mask > 0):
                    continue
                crop_rgb = canvas[cy0:cy1, cx0:cx1]
                raw_out, peak, tiles = self._run_lama_crop_smart(crop_rgb, crop_mask, cfg)
                peak_vram = max(peak_vram, peak)
                total_tiles += tiles

                # Seamless inward-feathered blend inside crop_mask (never mutating mask == 0)
                cm_bool = crop_mask > 0
                dist_in = cv2.distanceTransform(cm_bool.astype(np.uint8), cv2.DIST_L2, 5)
                soft = np.where(cm_bool, np.clip(dist_in / 3.0, 0.0, 1.0), 0.0).astype(np.float32)[:, :, None]
                blended = raw_out.astype(np.float32) * soft + crop_rgb.astype(np.float32) * (1.0 - soft)
                blended_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
                blended_u8[~cm_bool] = crop_rgb[~cm_bool]
                canvas[cy0:cy1, cx0:cx1] = blended_u8

                crops_meta.append({
                    "bbox_xyxy": [cx0, cy0, cx1, cy1],
                    "width": cx1 - cx0,
                    "height": cy1 - cy0,
                    "tiles": tiles,
                    "hole_pixels": int(np.count_nonzero(cm_bool)),
                })
        except Exception as exc:
            # Explicit fallback to OpenCV Telea while preserving strict non-mask immutability
            inp = PosterBackgroundInpainter(backend="opencv_fast", device="cpu", auto_unload=True)
            res = inp.inpaint(image_rgb, final_mask_u8)
            canvas = res.inpainted_rgb.copy()
            backend_used = "opencv_telea_fallback"
            crops_meta.append({"fallback_error": f"{type(exc).__name__}: {exc}"})
        finally:
            if cfg.auto_unload:
                self.unload_gpu_models()

        # Optional local photographic film-grain matching
        grain_meta: dict[str, Any] = {"applied": False}
        if cfg.enable_grain_matching and backend_used.startswith("lama"):
            canvas, grain_meta = match_local_film_grain(image_rgb, canvas, final_mask_u8)

        # Final mathematical guarantee: 0 diff outside final_mask_u8
        canvas[~mask_bool] = image_rgb[~mask_bool]
        non_mask_max_diff = (
            int(np.max(np.abs(canvas[~mask_bool].astype(np.int16) - image_rgb[~mask_bool].astype(np.int16))))
            if np.any(~mask_bool)
            else 0
        )

        return canvas, {
            "backend": backend_used,
            "crops_processed": len(crops_meta),
            "tiles_evaluated": total_tiles,
            "crops": crops_meta,
            "peak_vram_mb": round(peak_vram, 2),
            "grain_matching": grain_meta,
            "inpaint_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "non_mask_max_diff": non_mask_max_diff,
        }

    def clean_from_title_layer(
        self,
        image_rgb: np.ndarray,
        title_rgba: Optional[np.ndarray],
        *,
        title_region_boxes: Optional[list[tuple[int, int, int, int]]] = None,
        excluded_neighbor_boxes: Optional[list[tuple[int, int, int, int]]] = None,
        cfg: Optional[CleanSceneConfig] = None,
    ) -> CleanSceneResult:
        """Remove title and/or non-title text from `image_rgb` using an already-extracted `title_rgba`."""
        started = time.perf_counter()
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("PosterCleanSceneEngine requires a uint8 RGB image")

        cfg = cfg or CleanSceneConfig(device=self.device_pref)
        h, w = image_rgb.shape[:2]

        title_alpha_01: Optional[np.ndarray] = None
        if title_rgba is not None:
            if title_rgba.ndim != 3 or title_rgba.shape[2] != 4:
                raise ValueError("title_rgba must be an (H, W, 4) RGBA array")
            if title_rgba.shape[:2] != (h, w):
                raise ValueError(
                    f"title_rgba shape {title_rgba.shape[:2]} does not match image shape {(h, w)}"
                )
            title_alpha_01 = title_rgba[:, :, 3].astype(np.float32) / 255.0

        # 1. Build shadow/glow-aware title removal mask
        if title_alpha_01 is not None and np.any(title_alpha_01 >= 0.08):
            title_mask, halo_mask, title_mask_meta = build_title_removal_mask(
                image_rgb,
                title_alpha_01,
                region_boxes=title_region_boxes,
                excluded_boxes=excluded_neighbor_boxes,
                enable_shadow_halo_detection=cfg.enable_shadow_halo_detection,
                halo_sensitivity=cfg.halo_sensitivity,
                stroke_dilation_scale=cfg.stroke_dilation_scale,
            )
        else:
            title_mask = np.zeros((h, w), dtype=np.uint8)
            halo_mask = np.zeros((h, w), dtype=np.uint8)
            title_mask_meta = {"has_title_pixels": False, "regions_processed": 0}

        # 2. Build non-title text removal mask when scope requests it
        extra_mask = np.zeros((h, w), dtype=np.uint8)
        extra_boxes: list[dict[str, Any]] = []
        extra_mask_meta: dict[str, Any] = {"skipped": True}
        if cfg.removal_scope in ("all_text", "non_title_only"):
            if cfg.use_hisam_for_large_nontitle:
                # Ensure Big-LaMa is unloaded before loading Hi-SAM ViT-L on 6 GB GPUs
                self.unload_gpu_models()
            extra_mask, extra_boxes, extra_mask_meta = build_nontitle_removal_mask(
                image_rgb,
                title_alpha_01=title_alpha_01,
                title_removal_mask=title_mask if cfg.removal_scope == "all_text" else None,
                excluded_title_neighbor_boxes=excluded_neighbor_boxes,
                protect_title=(cfg.removal_scope == "non_title_only"),
                ocr_engine=self._get_ocr(),
                ocr_preset=cfg.ocr_preset,
                enable_billing_bridge=cfg.enable_billing_bridge,
                use_hisam_for_large_nontitle=cfg.use_hisam_for_large_nontitle,
                device=cfg.device,
            )

        # 3. Combine masks according to requested scope
        if cfg.removal_scope == "title_only":
            final_mask = title_mask.copy()
            effective_title_mask = title_mask
            effective_halo_mask = halo_mask
            effective_extra_mask = np.zeros((h, w), dtype=np.uint8)
        elif cfg.removal_scope == "non_title_only":
            final_mask = extra_mask.copy()
            effective_title_mask = np.zeros((h, w), dtype=np.uint8)
            effective_halo_mask = np.zeros((h, w), dtype=np.uint8)
            effective_extra_mask = extra_mask
        else:  # all_text
            final_mask = cv2.bitwise_or(title_mask, extra_mask)
            effective_title_mask = title_mask
            effective_halo_mask = halo_mask
            effective_extra_mask = extra_mask

        # 4. High-resolution contextual crop Big-LaMa inpainting
        clean_rgb, inpaint_meta = self._inpaint_highres(image_rgb, final_mask, cfg)

        # 5. Recomposition & quality metrics
        has_title = title_rgba is not None and np.any(title_rgba[:, :, 3] > 0)
        if has_title and cfg.removal_scope != "non_title_only":
            recomp_rgb = _composite_straight_alpha(clean_rgb, title_rgba)  # type: ignore[arg-type]
        else:
            recomp_rgb = clean_rgb.copy()

        # Compute recomposition consistency (meaningful on title region and full image in title_only)
        diff_full = np.abs(recomp_rgb.astype(np.float32) - image_rgb.astype(np.float32))
        mse_full = float(np.mean(diff_full * diff_full))
        recomp_psnr = float(10.0 * math.log10((255.0 * 255.0) / max(mse_full, 1e-8)))
        recomp_ssim = float(compute_ssim_rgb(image_rgb, recomp_rgb))
        recomp_mae = float(np.mean(diff_full))

        title_bbox_mae = 0.0
        title_bbox_psnr = 99.0
        if np.any(effective_title_mask > 0):
            ys, xs = np.where(effective_title_mask > 0)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            tdiff = diff_full[y0:y1, x0:x1]
            title_bbox_mae = float(np.mean(tdiff))
            tmse = float(np.mean(tdiff * tdiff))
            title_bbox_psnr = float(10.0 * math.log10((255.0 * 255.0) / max(tmse, 1e-8)))

        seam_ratio = _compute_seam_gradient_ratio(clean_rgb, final_mask)
        mask_overlay = _render_mask_overlay(
            image_rgb, effective_title_mask, effective_halo_mask, effective_extra_mask
        )
        focus_mask = effective_title_mask if np.any(effective_title_mask > 0) else final_mask
        comparison_panel, closeup_panel = _build_diagnostic_panels(
            image_rgb,
            mask_overlay,
            clean_rgb,
            recomp_rgb,
            focus_mask,
            has_title_layer=(has_title and cfg.removal_scope != "non_title_only"),
        )

        total_ms = (time.perf_counter() - started) * 1000.0
        metrics = {
            "width": w,
            "height": h,
            "removal_scope": cfg.removal_scope,
            "hole_ratio_pct": round(float(np.mean(final_mask > 0)) * 100.0, 3),
            "title_mask_pixels": int(np.count_nonzero(effective_title_mask)),
            "halo_added_pixels": int(np.count_nonzero(effective_halo_mask)),
            "extra_text_pixels": int(np.count_nonzero(effective_extra_mask)),
            "final_mask_pixels": int(np.count_nonzero(final_mask)),
            "non_mask_max_diff": int(inpaint_meta.get("non_mask_max_diff", 0)),
            "non_mask_immutable": int(inpaint_meta.get("non_mask_max_diff", 0)) == 0,
            "recomp_psnr_db": round(recomp_psnr, 2),
            "recomp_ssim": round(recomp_ssim, 4),
            "recomp_full_mae": round(recomp_mae, 3),
            "recomp_title_bbox_mae": round(title_bbox_mae, 3),
            "recomp_title_bbox_psnr_db": round(title_bbox_psnr, 2),
            "seam_gradient_ratio": seam_ratio,
            "peak_vram_mb": float(inpaint_meta.get("peak_vram_mb", 0.0)),
            "total_time_ms": round(total_ms, 2),
        }
        report = {
            "engine": "PosterCleanSceneEngine",
            "version": "1.0.0",
            "config": cfg.to_dict(),
            "metrics": metrics,
            "title_mask_meta": title_mask_meta,
            "extra_mask_meta": extra_mask_meta,
            "inpaint_meta": inpaint_meta,
            "nontitle_ocr_boxes_count": len(extra_boxes),
        }
        return CleanSceneResult(
            clean_scene_rgb=clean_rgb,
            title_removal_mask=effective_title_mask,
            extra_text_removal_mask=effective_extra_mask,
            final_removal_mask=final_mask,
            halo_extension_mask=effective_halo_mask,
            recomposited_rgb=recomp_rgb,
            mask_overlay_rgb=mask_overlay,
            comparison_panel_rgb=comparison_panel,
            closeup_panel_rgb=closeup_panel,
            metrics=metrics,
            report=report,
        )

    def clean_from_title_dir(
        self,
        poster_path: Path,
        title_dir: Path,
        *,
        cfg: Optional[CleanSceneConfig] = None,
    ) -> CleanSceneResult:
        """Load an existing MovieTitleEngine output directory and generate the clean scene."""
        image_rgb = read_image_rgb(poster_path)
        combined_path = title_dir / "combined_rgba.png"
        if not combined_path.is_file():
            raise FileNotFoundError(f"未在标题目录中找到 combined_rgba.png: {combined_path}")
        title_rgba = read_image_rgba(combined_path)

        region_boxes: Optional[list[tuple[int, int, int, int]]] = None
        excluded_neighbor_boxes: Optional[list[tuple[int, int, int, int]]] = None
        manifest_path = title_dir / "title_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                raw_regions = manifest.get("regions", [])
                boxes = []
                for r in raw_regions:
                    b = r.get("bbox_xyxy")
                    if b and len(b) == 4:
                        boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                if boxes:
                    region_boxes = boxes
                excl_boxes = []
                for entry in manifest.get("alignment", []):
                    for row in entry.get("local_ocr", []):
                        if row.get("excluded") and row.get("bbox_xyxy") and len(row["bbox_xyxy"]) == 4:
                            eb = row["bbox_xyxy"]
                            excl_boxes.append((int(eb[0]), int(eb[1]), int(eb[2]), int(eb[3])))
                if excl_boxes:
                    excluded_neighbor_boxes = excl_boxes
            except Exception:
                region_boxes = None
                excluded_neighbor_boxes = None

        return self.clean_from_title_layer(
            image_rgb,
            title_rgba,
            title_region_boxes=region_boxes,
            excluded_neighbor_boxes=excluded_neighbor_boxes,
            cfg=cfg,
        )

    def clean_poster_end_to_end(
        self,
        image_rgb: np.ndarray,
        *,
        cfg: Optional[CleanSceneConfig] = None,
        title_engine: Optional[Any] = None,
    ) -> tuple[CleanSceneResult, Any]:
        """Run MovieTitleEngine first, then remove titles (and optional extra text) cleanly."""
        from poster_engine.typography.title_engine import MovieTitleEngine

        engine = title_engine or MovieTitleEngine()
        title_res = engine.extract(image_rgb)
        region_boxes = [tuple(int(v) for v in r.bbox_xyxy) for r in title_res.regions]
        excluded_boxes = [
            tuple(int(v) for v in row["bbox_xyxy"])
            for entry in title_res.report.get("alignment", [])
            for row in entry.get("local_ocr", [])
            if row.get("excluded") and row.get("bbox_xyxy") and len(row["bbox_xyxy"]) == 4
        ]
        clean_res = self.clean_from_title_layer(
            image_rgb,
            title_res.layers["combined"],
            title_region_boxes=region_boxes,
            excluded_neighbor_boxes=excluded_boxes or None,
            cfg=cfg,
        )
        return clean_res, title_res

    def clean_poster_with_title_audit(
        self,
        image_rgb: np.ndarray,
        *,
        cfg: Optional[CleanSceneConfig] = None,
        title_audit_cfg: Optional[Any] = None,
        task_id: Optional[str] = None,
        title_engine: Optional[Any] = None,
        title_auditor: Optional[Any] = None,
        vision_budget: Optional[Any] = None,
        prelocated: Optional[tuple[list[Any], dict[str, Any]]] = None,
        prelocated_error: Optional[str] = None,
    ) -> tuple[CleanSceneResult, Optional[Any], dict[str, Any]]:
        """Run MovieTitleEngine -> optional DeepSeek Vision title split audit & guided Hi-SAM rescue -> clean_scene.

        When local title extraction fails (e.g. stylized anime calligraphy) or fails visual completeness
        audit, DeepSeek Vision returns normalized title/subtitle boxes which ONLY guide local Hi-SAM +
        alpha matting (never pasted directly as masks). Rescued title/subtitle layers are accepted
        independently per role via `merge_title_extraction_with_rescue` so intact local layers are never
        regressed. Fails cleanly back to local behavior on any error.
        """
        from poster_engine.layers.vision_assist import DeepSeekVisionTitleAuditor, VisionAssistConfig
        from poster_engine.typography.title_engine import MovieTitleEngine

        h, w = image_rgb.shape[:2]
        engine = title_engine or MovieTitleEngine()
        title_res = None
        local_err: Optional[str] = prelocated_error
        if prelocated_error is None:
            try:
                if prelocated is not None:
                    title_res = engine.extract_from_located(image_rgb, prelocated[0], prelocated[1])
                else:
                    title_res = engine.extract(image_rgb)
            except Exception as exc:
                local_err = f"{type(exc).__name__}: {exc}"
                title_res = None

        audit_meta: dict[str, Any] = {"source": "skipped", "reason": "mode_off", "rescued": False}
        va_cfg = title_audit_cfg if title_audit_cfg is not None else VisionAssistConfig(mode="off")
        if getattr(va_cfg, "mode", "off") != "off":
            auditor = title_auditor or DeepSeekVisionTitleAuditor(va_cfg, budget=vision_budget)
            t_rgba = title_res.layers.get("title") if title_res is not None else None
            s_rgba = title_res.layers.get("subtitle") if title_res is not None else None
            dec = auditor.audit(
                image_rgb,
                title_rgba=t_rgba,
                subtitle_rgba=s_rgba,
                local_title_ok=title_res is not None,
                local_error=local_err,
                task_id=task_id,
            )
            audit_meta = {**dec.to_dict(), "local_error": local_err, "rescued": False}

            if not dec.title_split_ok and dec.has_rescue_boxes():
                try:
                    rescued_res = engine.extract_from_guided_boxes(
                        image_rgb,
                        title_boxes=dec.title_boxes_xyxy,
                        subtitle_boxes=dec.subtitle_boxes_xyxy,
                    )
                    merged_res, merge_info = merge_title_extraction_with_rescue(title_res, rescued_res)
                    audit_meta["rescue_merge"] = merge_info
                    if merge_info.get("rescued") and merged_res is not None:
                        title_res = merged_res
                        audit_meta["rescued"] = True
                        audit_meta["rescued_coverage"] = merge_info.get("rescued_coverage")
                    else:
                        audit_meta["rescue_rejected"] = merge_info.get("rejected_roles") or "no_reliable_improvement"
                except Exception as r_exc:
                    audit_meta["rescue_error"] = f"{type(r_exc).__name__}: {r_exc}"

        if title_res is not None:
            region_boxes = [tuple(int(v) for v in r.bbox_xyxy) for r in title_res.regions]
            excluded_boxes = [
                tuple(int(v) for v in row["bbox_xyxy"])
                for entry in title_res.report.get("alignment", [])
                for row in entry.get("local_ocr", [])
                if row.get("excluded") and row.get("bbox_xyxy") and len(row["bbox_xyxy"]) == 4
            ]
            clean_res = self.clean_from_title_layer(
                image_rgb,
                title_res.layers["combined"],
                title_region_boxes=region_boxes,
                excluded_neighbor_boxes=excluded_boxes or None,
                cfg=cfg,
            )
        else:
            # Safety guard: if neither local MovieTitleEngine nor optional title rescue
            # could extract a valid title layer, do NOT run `all_text` erasure on the
            # unextracted title — preserve the original poster artwork intact so the
            # movie title is never silently wiped off the card!
            from dataclasses import replace

            safe_cfg = replace(cfg, removal_scope="title_only") if cfg is not None else CleanSceneConfig(removal_scope="title_only")
            clean_res = self.clean_from_title_layer(
                image_rgb,
                np.zeros((h, w, 4), dtype=np.uint8),
                cfg=safe_cfg,
            )
            audit_meta["title_erasure_prevented"] = True

        clean_res.report["title_audit"] = audit_meta
        return clean_res, title_res, audit_meta

    @staticmethod
    def export(
        out_dir: Path,
        source_path: Path,
        result: CleanSceneResult,
        *,
        title_dir: Optional[Path] = None,
        include_diagnostics: bool = True,
    ) -> Path:
        """Export clean scene PNG, optional diagnostic panels, and structured manifest JSON."""
        out_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, Optional[str]] = {
            "clean_scene": "clean_scene.png",
            "removal_mask": "removal_mask.png",
        }
        write_image_rgb(out_dir / "clean_scene.png", result.clean_scene_rgb)
        write_mask_uint8(out_dir / "removal_mask.png", result.final_removal_mask)
        if include_diagnostics:
            diag_files = {
                "title_removal_mask": "title_removal_mask.png",
                "extra_text_removal_mask": "extra_text_removal_mask.png",
                "halo_extension_mask": "halo_extension_mask.png",
                "mask_overlay": "mask_overlay.png",
                "recomposited": "recomposited.png",
                "clean_comparison": "clean_comparison.png",
                "clean_closeup": "clean_closeup.png",
            }
            files.update(diag_files)
            write_mask_uint8(out_dir / diag_files["title_removal_mask"], result.title_removal_mask)
            write_mask_uint8(out_dir / diag_files["extra_text_removal_mask"], result.extra_text_removal_mask)
            write_mask_uint8(out_dir / diag_files["halo_extension_mask"], result.halo_extension_mask)
            write_image_rgb(out_dir / diag_files["mask_overlay"], result.mask_overlay_rgb)
            write_image_rgb(out_dir / diag_files["recomposited"], result.recomposited_rgb)
            write_image_rgb(out_dir / diag_files["clean_comparison"], result.comparison_panel_rgb)
            write_image_rgb(out_dir / diag_files["clean_closeup"], result.closeup_panel_rgb)

        manifest_path = out_dir / "clean_scene_manifest.json"
        payload = {
            "version": "1.0.0",
            "engine": "PosterCleanSceneEngine",
            "source_filename": source_path.name,
            "source_sha256": compute_sha256(source_path),
            "title_dir": str(title_dir) if title_dir is not None else None,
            "width": int(result.clean_scene_rgb.shape[1]),
            "height": int(result.clean_scene_rgb.shape[0]),
            "coordinate_origin": "top_left",
            "files": files,
            **result.report,
        }
        write_json(manifest_path, payload)
        return manifest_path


def find_existing_title_dir(
    source_path: Path,
    *,
    outputs_root: Optional[Path] = None,
    asset_id: Optional[str] = None,
) -> Optional[Path]:
    """Locate an existing MovieTitleEngine output directory matching `source_path`'s SHA-256."""
    from poster_engine.config import default_outputs_root

    root = outputs_root or default_outputs_root()
    if not root.is_dir():
        return None

    target_sha = compute_sha256(source_path)
    stems = []
    if asset_id:
        stems.append(asset_id)
    if source_path.stem not in stems:
        stems.append(source_path.stem)

    # Check newest / most curated validation folders first, then standard output folders
    search_bases = [
        root / "movie_titles",
        root / "title_validation" / "retest_edges",
        root / "title_validation" / "retest_phase2",
        root / "title_validation",
        root / "title_validation" / "generalization",
        root / "title_validation" / "remaining_20",
        root,
    ]
    candidates: list[Path] = []
    for base in search_bases:
        for s in stems:
            d = base / s
            if (d / "combined_rgba.png").is_file() and (d / "title_manifest.json").is_file():
                candidates.append(d)

    # Also check recent lab_exports directories for this asset
    lab_exp = root / "lab_exports"
    if lab_exp.is_dir():
        for s in stems:
            matches = sorted(lab_exp.glob(f"movie_titles_{s}_*"), reverse=True)
            for m in matches:
                if m.is_dir() and (m / "combined_rgba.png").is_file() and (m / "title_manifest.json").is_file():
                    candidates.append(m)

    verified: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        manifest_file = cand / "title_manifest.json"
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest.get("source_sha256") == target_sha:
                verified.append((manifest_file.stat().st_mtime, cand))
        except Exception:
            continue
    if not verified:
        return None
    verified.sort(key=lambda pair: pair[0], reverse=True)
    return verified[0][1]


def should_reuse_clean_scene_cache(
    clean_dir: Optional[Path],
    title_audit_mode: str,
) -> bool:
    """Decide whether an existing clean_scene cache directory can be reused under `title_audit_mode`.

    Unified across CLI (`run_anime_depth.py`), verification (`verify_anime_depth.py`), and Poster Lab (`app.py`):
    - `off`: always reuse existing clean_dir if present.
    - `per_image`: NEVER skip title audit; always rebuild/audit cleanly (still hits `title_audit_{task_id}.json` cache).
    - `cost_saver`: reuse existing clean_dir ONLY if its manifest links to an existing `title_rgba.png`.
    """
    if clean_dir is None:
        return False
    if title_audit_mode == "per_image":
        return False
    if title_audit_mode == "off":
        return True
    cm_path = clean_dir / "clean_scene_manifest.json"
    if not cm_path.is_file():
        return False
    try:
        td_str = json.loads(cm_path.read_text(encoding="utf-8")).get("title_dir")
        return bool(td_str and (Path(td_str) / "title_rgba.png").is_file())
    except Exception:
        return False

