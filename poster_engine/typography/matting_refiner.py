"""Sub-Pixel Typography Alpha Matte Refiner & Anti-Halo Color Decontamination.

Transforms continuous GPU Hi-SAM stroke probabilities into razor-sharp, halo-free
Straight-Alpha RGBA typography layers:
  1. Edge-Preserving 3-Channel Guided Alpha Refinement inside the narrow boundary trimap
     (snaps upsampled 1024px neural probabilities to sub-pixel native glyph edges without
     hollowing thick metallic/3D/textured letter interiors).
  2. Structural Speckle / False-Positive Guard (removes isolated sub-pixel noise while
     strictly preserving punctuation, diacritics, periods, and thin billing-block strokes).
  3. Stroke-Tight Mask-Bounded Background Recovery (Big-LaMa GPU) + Closed-Form Color
     Unmixing `F = (I - (1 - a) * B) / max(a, 0.25)`.
  4. Exact Nearest-Neighbor Outward Color Bleeding via OpenCV Distance Transform Labels
     so transparent edge pixels carry true ink RGB (ZERO dark/colored halo on white,
     black, checkerboard, or GPU bilinear texture sampling!).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter


@dataclass
class RefinedTypographyMatte:
    alpha: np.ndarray               # float32 (H, W) in [0, 1]
    rgba: np.ndarray                # uint8 (H, W, 4) Straight-Alpha decontaminated typography
    removal_mask: np.ndarray        # uint8 (H, W) 0/255 tight mask used for background recovery
    clean_bg_rgb: np.ndarray        # uint8 (H, W, 3) text-free background (0 diff outside removal_mask)
    metadata: dict[str, Any] = field(default_factory=dict)


def _guided_filter_rgb_to_1ch(
    guide_rgb01: np.ndarray,
    src_f32: np.ndarray,
    radius: int = 3,
    eps: float = 2e-3,
) -> np.ndarray:
    """Full 3-channel RGB Guided Filter (He et al. TPAMI 2013) for crisp color-edge alignment."""
    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)
    I_r = guide_rgb01[:, :, 0]
    I_g = guide_rgb01[:, :, 1]
    I_b = guide_rgb01[:, :, 2]
    p = src_f32

    bf = lambda m: cv2.boxFilter(m, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)

    mean_Ir, mean_Ig, mean_Ib = bf(I_r), bf(I_g), bf(I_b)
    mean_p = bf(p)

    cov_Irp = bf(I_r * p) - mean_Ir * mean_p
    cov_Igp = bf(I_g * p) - mean_Ig * mean_p
    cov_Ibp = bf(I_b * p) - mean_Ib * mean_p

    var_rr = bf(I_r * I_r) - mean_Ir * mean_Ir + eps
    var_rg = bf(I_r * I_g) - mean_Ir * mean_Ig
    var_rb = bf(I_r * I_b) - mean_Ir * mean_Ib
    var_gg = bf(I_g * I_g) - mean_Ig * mean_Ig + eps
    var_gb = bf(I_g * I_b) - mean_Ig * mean_Ib
    var_bb = bf(I_b * I_b) - mean_Ib * mean_Ib + eps

    # Analytic 3x3 symmetric positive-definite inverse (vectorized, ~15ms on 2000px image)
    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rb * var_rg - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg

    det = np.maximum(var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb, 1e-10)
    a_r = (inv_rr * cov_Irp + inv_rg * cov_Igp + inv_rb * cov_Ibp) / det
    a_g = (inv_rg * cov_Irp + inv_gg * cov_Igp + inv_gb * cov_Ibp) / det
    a_b = (inv_rb * cov_Irp + inv_gb * cov_Igp + inv_bb * cov_Ibp) / det

    b = mean_p - a_r * mean_Ir - a_g * mean_Ig - a_b * mean_Ib
    q = bf(a_r) * I_r + bf(a_g) * I_g + bf(a_b) * I_b + bf(b)
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def refine_stroke_alpha_edges(
    image_rgb: np.ndarray,
    raw_prob: np.ndarray,
    *,
    guided_radius: int = 2,
    guided_eps: float = 1.5e-3,
    low_cut: float = 0.16,
    high_cut: float = 0.80,
    min_component_px: int = 8,
    ocr_region_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Snap neural stroke probability edges to native sub-pixel glyph contours without hollowing interiors."""
    p = np.clip(raw_prob.astype(np.float32), 0.0, 1.0)
    if not np.any(p > low_cut):
        return np.zeros_like(p, dtype=np.float32)

    # Identify narrow boundary trimap band (only refine edges, lock solid cores >= 0.88 & clear bg <= 0.04)
    core_mask = p >= 0.86
    outer_support = cv2.dilate((p >= 0.20).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    guide = image_rgb.astype(np.float32) / 255.0
    guided = _guided_filter_rgb_to_1ch(guide, p, radius=guided_radius, eps=guided_eps)

    # Blend guided refinement strictly in transition/edge zone so thick metallic/textured interiors stay 100% solid
    edge_zone = outer_support & (~core_mask)
    refined = np.where(core_mask, np.maximum(p, guided), np.where(edge_zone, 0.65 * guided + 0.35 * p, 0.0))

    # Crisp anti-aliased ramp: cleanly separates strokes (1.0) from background (0.0) while preserving 1-2px AA
    span = max(0.25, high_cut - low_cut)
    alpha = np.clip((refined - low_cut) / span, 0.0, 1.0).astype(np.float32)

    # Remove tiny isolated dust specks outside OCR regions while preserving real punctuation & thin credits
    if min_component_px > 1:
        active = (alpha > 0.12).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
        if n_lbl > 1:
            keep = np.zeros(n_lbl, dtype=bool)
            has_ocr = ocr_region_mask is not None and np.any(ocr_region_mask > 0)
            for lbl in range(1, n_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area >= min_component_px:
                    keep[lbl] = True
                elif area >= 3 and has_ocr:
                    # Preserve tiny punctuation / dot over 'i' inside known OCR regions
                    x = int(stats[lbl, cv2.CC_STAT_LEFT])
                    y = int(stats[lbl, cv2.CC_STAT_TOP])
                    cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    if np.any(ocr_region_mask[y : y + ch, x : x + cw] > 0):
                        keep[lbl] = True
            alpha = np.where(keep[labels], alpha, 0.0).astype(np.float32)

    alpha = np.where(alpha < 0.04, 0.0, alpha).astype(np.float32)
    return alpha


def bleed_foreground_colors_distance_transform(
    fg_rgb: np.ndarray,
    valid_mask: np.ndarray,
    max_bleed_px: int = 8,
) -> np.ndarray:
    """Propagate exact nearest solid-stroke RGB into transparent pixels via Voronoi distance transform.

    Guarantees ZERO dark/colored background halo when RGBA is rendered with bilinear filtering
    or composited onto arbitrary light/dark backdrops.
    """
    if not np.any(valid_mask):
        return np.zeros_like(fg_rgb, dtype=np.float32)

    h, w = valid_mask.shape[:2]
    # distanceTransform computes distance to nearest ZERO pixel, so invert valid_mask
    inv = (~valid_mask).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    # Map each pixel label back to its nearest valid pixel coordinate
    valid_ys, valid_xs = np.where(valid_mask)
    # OpenCV labels zero-pixels sequentially 1..N in row-major order!
    n_valid = valid_ys.size
    out = fg_rgb.astype(np.float32).copy()
    bleed_zone = (~valid_mask) & (dist <= float(max_bleed_px))
    if np.any(bleed_zone):
        lbl_idx = np.clip(labels[bleed_zone] - 1, 0, n_valid - 1)
        out[bleed_zone] = fg_rgb[valid_ys[lbl_idx], valid_xs[lbl_idx]]
    far_bg = (~valid_mask) & (dist > float(max_bleed_px))
    if np.any(far_bg):
        out[far_bg] = 0.0
    return out


def build_stroke_removal_mask(
    alpha: np.ndarray,
    dilate_ratio: float = 0.0045,
) -> np.ndarray:
    """Compact stroke-tight dilation covering letter anti-aliasing & immediate drop-shadows."""
    h, w = alpha.shape[:2]
    rad = max(3, min(8, int(round(min(h, w) * dilate_ratio))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    return cv2.dilate((alpha > 0.10).astype(np.uint8) * 255, k)


def solve_decontaminated_typography_rgba(
    orig_rgb: np.ndarray,
    raw_prob: np.ndarray,
    *,
    ocr_region_mask: Optional[np.ndarray] = None,
    inpaint_backend: InpaintBackend = "lama",
    device: str = "auto",
    shared_inpainter: Optional[PosterBackgroundInpainter] = None,
    enable_bg_decontamination: bool = True,
    guided_radius: int = 2,
    low_cut: float = 0.16,
    high_cut: float = 0.80,
) -> RefinedTypographyMatte:
    """Produce final razor-sharp, color-decontaminated Straight-Alpha RGBA typography + clean bg."""
    t0 = time.perf_counter()
    h, w = orig_rgb.shape[:2]

    alpha = refine_stroke_alpha_edges(
        orig_rgb,
        raw_prob,
        guided_radius=guided_radius,
        low_cut=low_cut,
        high_cut=high_cut,
        ocr_region_mask=ocr_region_mask,
    )

    if not np.any(alpha > 0.08):
        zeros_u8 = np.zeros((h, w), dtype=np.uint8)
        return RefinedTypographyMatte(
            alpha=np.zeros((h, w), dtype=np.float32),
            rgba=np.zeros((h, w, 4), dtype=np.uint8),
            removal_mask=zeros_u8,
            clean_bg_rgb=orig_rgb.copy(),
            metadata={"has_text": False, "refine_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        )

    removal_mask = build_stroke_removal_mask(alpha)
    inp_meta: dict[str, Any] = {"backend": "none"}

    if enable_bg_decontamination:
        inpainter = shared_inpainter or PosterBackgroundInpainter(
            backend=inpaint_backend, device=device, auto_unload=False
        )
        owns_inpainter = shared_inpainter is None
        try:
            inp_res = inpainter.inpaint(orig_rgb, removal_mask)
            clean_bg = inp_res.inpainted_rgb
            inp_meta = inp_res.metadata
        finally:
            if owns_inpainter:
                inpainter.unload()
    else:
        # Fast local Navier-Stokes fallback when user disables GPU LaMa decontamination
        bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, removal_mask, 3, cv2.INPAINT_TELEA)
        clean_bg = np.where(removal_mask[:, :, None] > 0, cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB), orig_rgb)
        inp_meta = {"backend": "opencv_telea_fast"}

    # Closed-form foreground color unmixing on anti-aliased fringe (0 < alpha < 0.85)
    I = orig_rgb.astype(np.float32)
    B = clean_bg.astype(np.float32)
    denom = np.maximum(alpha, 0.25)[:, :, None]
    unmixed = np.clip((I - (1.0 - alpha[:, :, None]) * B) / denom, 0.0, 255.0)

    # Smooth transition to exact original pixel RGB inside solid stroke cores (alpha >= 0.82)
    t_solid = np.clip((alpha - 0.50) / 0.32, 0.0, 1.0)[:, :, None]
    fg_rgb = unmixed * (1.0 - t_solid) + I * t_solid

    # Exact Voronoi outward color bleeding into transparent fringe (zero dark/white halo!)
    solid_seed = alpha >= 0.28
    if not np.any(solid_seed):
        solid_seed = alpha >= 0.12
    fg_bled = bleed_foreground_colors_distance_transform(fg_rgb, solid_seed, max_bleed_px=8)

    fg_u8 = np.clip(np.rint(fg_bled), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    rgba = np.concatenate([fg_u8, a_u8[:, :, None]], axis=-1)

    # Edge sharpness metric: fraction of active pixels that are crisp (>0.85) vs fuzzy transition
    active_px = int(np.sum(alpha > 0.08))
    crisp_px = int(np.sum(alpha > 0.85))
    crisp_ratio = crisp_px / float(max(1, active_px))

    # Non-mask immutability audit on clean_bg
    outside = removal_mask == 0
    non_mask_max_diff = int(np.max(np.abs(clean_bg[outside].astype(np.int16) - orig_rgb[outside].astype(np.int16)))) if np.any(outside) else 0

    meta = {
        "has_text": True,
        "stroke_coverage_ratio": round(float(np.mean(alpha > 0.25)), 5),
        "removal_mask_ratio": round(float(np.mean(removal_mask > 0)), 5),
        "crisp_stroke_ratio": round(crisp_ratio, 4),
        "non_mask_max_diff": non_mask_max_diff,
        "non_mask_immutable": non_mask_max_diff == 0,
        "inpaint_meta": inp_meta,
        "refine_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return RefinedTypographyMatte(
        alpha=alpha,
        rgba=rgba,
        removal_mask=removal_mask,
        clean_bg_rgb=clean_bg,
        metadata=meta,
    )


def composite_rgba_on_backdrop(
    rgba: np.ndarray,
    mode: str = "checker_dark",
) -> np.ndarray:
    """Render Straight-Alpha RGBA typography onto studio backdrops for rigorous visual inspection."""
    h, w = rgba.shape[:2]
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)

    if mode == "black":
        bg = np.full((h, w, 3), 14.0, dtype=np.float32)
    elif mode == "white":
        bg = np.full((h, w, 3), 244.0, dtype=np.float32)
    elif mode == "checker_light":
        yy, xx = np.indices((h, w))
        g = (((yy // 16) + (xx // 16)) % 2).astype(np.float32)
        bg = np.repeat(np.where(g[:, :, None] > 0.5, 232.0, 206.0), 3, axis=2)
    else:  # checker_dark
        yy, xx = np.indices((h, w))
        g = (((yy // 16) + (xx // 16)) % 2).astype(np.float32)
        bg = np.repeat(np.where(g[:, :, None] > 0.5, 44.0, 26.0), 3, axis=2)

    comp = rgb * a + bg * (1.0 - a)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)
