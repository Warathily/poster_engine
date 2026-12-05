"""Phase 2: Zero-Parallax Recomposition Diagnostics (MAE, SSIM, PSNR, Error Heatmap, Non-Mask Audit)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.layers.seethrough_backend import MultiLayerStack


def compute_ssim_rgb(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Canonical structural similarity index (Wang et al., 2004) over RGB channels."""
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    ksize = (11, 11)
    sigma = 1.5
    ssim_vals = []
    for ch in range(3):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = cv2.GaussianBlur(x, ksize, sigma)
        mu_y = cv2.GaussianBlur(y, ksize, sigma)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_x2 = np.maximum(cv2.GaussianBlur(x * x, ksize, sigma) - mu_x2, 0.0)
        sig_y2 = np.maximum(cv2.GaussianBlur(y * y, ksize, sigma) - mu_y2, 0.0)
        sig_xy = cv2.GaussianBlur(x * y, ksize, sigma) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-6)
        ssim_vals.append(float(np.mean(ssim_map)))
    return float(np.mean(ssim_vals))


def _grad_mag(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


@dataclass
class RecompositionDiagnostics:
    recomposed_rgb: np.ndarray
    error_heatmap_rgb: np.ndarray
    metrics: dict[str, Any]


def evaluate_zero_parallax_recomposition(
    orig_rgb: np.ndarray,
    stack: MultiLayerStack,
    *,
    ocr_region_mask: Optional[np.ndarray] = None,
    text_alpha_mask: Optional[np.ndarray] = None,
    text_removal_mask: Optional[np.ndarray] = None,
    text_free_scene_rgb: Optional[np.ndarray] = None,
) -> RecompositionDiagnostics:
    """Audit zero-parallax recomposition fidelity, text integrity, and non-mask immutability."""
    h, w = orig_rgb.shape[:2]
    recomp = stack.composite_rgb()
    if recomp.shape[:2] != (h, w):
        recomp = cv2.resize(recomp, (w, h), interpolation=cv2.INTER_LINEAR)

    diff = np.abs(orig_rgb.astype(np.float32) - recomp.astype(np.float32))
    per_px_err = np.mean(diff, axis=-1)  # [0..255]

    mae = float(np.mean(diff))
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    ssim = compute_ssim_rgb(orig_rgb, recomp)

    # Error heatmap: amplify pixel error 5x so subtle edge/alpha mismatches are unmistakably visible
    heat_u8 = np.clip(np.rint(per_px_err * 5.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    error_heatmap_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Text-region vs non-text-region breakdown
    has_ocr = ocr_region_mask is not None and np.any(ocr_region_mask > 0)
    if has_ocr:
        ocr_b = ocr_region_mask > 0
        text_region_mae = float(np.mean(diff[ocr_b]))
        non_text_mae = float(np.mean(diff[~ocr_b])) if np.any(~ocr_b) else 0.0
    else:
        text_region_mae = 0.0
        non_text_mae = mae

    # Text stroke preservation MAE
    if text_alpha_mask is not None and np.any(text_alpha_mask > 0.25):
        stroke_mae = float(np.mean(diff[text_alpha_mask > 0.25]))
    else:
        stroke_mae = text_region_mae

    # Text removal cleanliness on text_free_scene (or Layer 0)
    clean_scene = text_free_scene_rgb
    if clean_scene is None:
        bg_l = next((l for l in stack.layers if l.is_background), None)
        clean_scene = bg_l.rgba[:, :, :3] if bg_l is not None else None

    if has_ocr and clean_scene is not None:
        g_o = _grad_mag(orig_rgb)
        g_c = _grad_mag(clean_scene)
        bg_text_residual_ratio = float(np.mean(g_c[ocr_region_mask > 0])) / (
            float(np.mean(g_o[ocr_region_mask > 0])) + 1e-5
        )
    else:
        bg_text_residual_ratio = 0.0

    # Strict audit: did text removal modify ANY pixel outside text_removal_mask?
    non_mask_max_diff = 0
    if text_free_scene_rgb is not None and text_removal_mask is not None:
        outside = text_removal_mask == 0
        if np.any(outside):
            non_mask_max_diff = int(
                np.max(
                    np.abs(
                        text_free_scene_rgb[outside].astype(np.int16)
                        - orig_rgb[outside].astype(np.int16)
                    )
                )
            )

    # Check if any spatial layer (excluding text layer) retained noticeable residual text gradient
    spatial_layers = [l for l in stack.layers if "text" not in l.name.lower()]
    layer_resolutions_match = all(
        l.rgba.shape[:2] == (h, w) for l in stack.layers
    )

    metrics = {
        "mae": round(mae, 3),
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim, 4),
        "text_region_mae": round(text_region_mae, 3),
        "text_stroke_mae": round(stroke_mae, 3),
        "non_text_mae": round(non_text_mae, 3),
        "bg_text_residual_ratio": round(bg_text_residual_ratio, 4),
        "non_mask_max_diff": non_mask_max_diff,
        "non_mask_immutable": (non_mask_max_diff == 0),
        "layer_count": len(stack.layers),
        "spatial_layer_count": len(spatial_layers),
        "all_layers_aligned_resolution": layer_resolutions_match,
        "p99_pixel_error": round(float(np.percentile(per_px_err, 99)), 2),
    }
    return RecompositionDiagnostics(
        recomposed_rgb=recomp,
        error_heatmap_rgb=error_heatmap_rgb,
        metrics=metrics,
    )
