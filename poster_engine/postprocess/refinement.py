"""Module 4: Poster-oriented Depth Post-Processing & Refinement.

Provides independently toggleable stages for ablation studies:
1. Direction unification & normalization (1.0 = near, 0.0 = far)
2. Robust percentile outlier clipping
3. Edge-aware guided smoothing (RGB-guided fast O(N) guided filter)
4. Subject contour preservation (sharp depth-edge retention)
5. Text-region rigid plane / foreground lift / displacement clamp protection
6. Feathered soft-mask blending at text boundaries
7. Depth strength shaping & automatic flat fallback detection
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.config import DepthPostprocessConfig
from poster_engine.depth.base import colorize_depth_closeness, raw_to_closeness_01


def _guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast O(N) exact guided filter (He et al., 2010) using OpenCV boxFilter."""
    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)
    I = guide.astype(np.float32)
    p = src.astype(np.float32)

    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)

    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    return (mean_a * I + mean_b).astype(np.float32)


def _compute_contour_preserve_weight(image_rgb: np.ndarray, closeness: np.ndarray) -> np.ndarray:
    """Compute [0, 1] edge weight where strong subject depth+color boundaries exist."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx_i = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy_i = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    edge_img = np.sqrt(gx_i * gx_i + gy_i * gy_i)
    p95_i = float(np.percentile(edge_img, 95)) + 1e-6
    edge_img = np.clip(edge_img / p95_i, 0.0, 1.0)

    gx_d = cv2.Scharr(closeness.astype(np.float32), cv2.CV_32F, 1, 0)
    gy_d = cv2.Scharr(closeness.astype(np.float32), cv2.CV_32F, 0, 1)
    edge_d = np.sqrt(gx_d * gx_d + gy_d * gy_d)
    p95_d = float(np.percentile(edge_d, 95)) + 1e-6
    edge_d = np.clip(edge_d / p95_d, 0.0, 1.0)

    # Co-located image edge & depth discontinuity -> likely true subject silhouette
    joint = np.sqrt(edge_img * edge_d)
    return cv2.GaussianBlur(joint.astype(np.float32), (5, 5), 1.0)


def _measure_text_depth_stats(closeness: np.ndarray, text_mask_hard: Optional[np.ndarray]) -> dict[str, float]:
    """Quantify depth variation inside detected text regions (lower std = more rigid text)."""
    if text_mask_hard is None or not np.any(text_mask_hard > 0):
        return {
            "text_components": 0,
            "mean_component_depth_std": 0.0,
            "max_component_depth_range": 0.0,
            "text_coverage_ratio": 0.0,
        }
    binary = (text_mask_hard > 0).astype(np.uint8)
    coverage = float(np.mean(binary))
    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
    stds: list[float] = []
    ranges: list[float] = []
    for lbl in range(1, num_labels):
        vals = closeness[labels == lbl]
        if vals.size < 4:
            continue
        stds.append(float(np.std(vals)))
        ranges.append(float(np.percentile(vals, 95) - np.percentile(vals, 5)))
    return {
        "text_components": len(stds),
        "mean_component_depth_std": round(float(np.mean(stds)), 6) if stds else 0.0,
        "max_component_depth_range": round(float(np.max(ranges)), 6) if ranges else 0.0,
        "text_coverage_ratio": round(coverage, 5),
    }


@dataclass
class RefinementResult:
    raw_closeness: np.ndarray       # float32 [0, 1], direction-unified without refinement
    refined_closeness: np.ndarray   # float32 [0, 1], post-processed closeness
    fallback_to_flat: bool
    fallback_reason: Optional[str]
    config_used: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def refined_visualization(self) -> np.ndarray:
        return colorize_depth_closeness(self.refined_closeness)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "fallback_to_flat": self.fallback_to_flat,
            "fallback_reason": self.fallback_reason,
            "config_used": self.config_used,
            "diagnostics": self.diagnostics,
        }


def refine_poster_depth(
    raw_depth: np.ndarray,
    near_is_larger: bool,
    image_rgb: np.ndarray,
    cfg: DepthPostprocessConfig,
    text_mask_hard: Optional[np.ndarray] = None,
    text_mask_soft: Optional[np.ndarray] = None,
) -> RefinementResult:
    """Run modular poster depth refinement with full ablation controls."""
    h, w = image_rgb.shape[:2]
    arr = np.asarray(raw_depth, dtype=np.float32)
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    finite_mask = np.isfinite(arr)
    valid_ratio = float(np.mean(finite_mask))
    finite_vals = arr[finite_mask]
    raw_dyn_range = (
        float(np.percentile(finite_vals, 98) - np.percentile(finite_vals, 2))
        if finite_vals.size > 10
        else 0.0
    )

    # Always keep direction-unified unrefined baseline for comparison/ablation
    raw_closeness = raw_to_closeness_01(
        arr,
        near_is_larger=near_is_larger,
        use_percentile=False,
    )

    text_coverage = (
        float(np.mean(text_mask_hard > 0))
        if text_mask_hard is not None and text_mask_hard.shape[:2] == (h, w)
        else 0.0
    )

    # Guardrail: flat fallback check
    fallback_reason: Optional[str] = None
    if cfg.force_flat_fallback:
        fallback_reason = "forced_by_config"
    elif cfg.enable_auto_flat_fallback:
        if valid_ratio < cfg.min_valid_pixel_ratio:
            fallback_reason = f"insufficient_valid_depth_pixels ({valid_ratio:.3f} < {cfg.min_valid_pixel_ratio})"
        elif raw_dyn_range < cfg.min_dynamic_range:
            fallback_reason = f"collapsed_depth_dynamic_range ({raw_dyn_range:.6g} < {cfg.min_dynamic_range})"
        elif text_coverage > cfg.max_text_coverage_fallback:
            fallback_reason = f"excessive_text_coverage ({text_coverage:.3f} > {cfg.max_text_coverage_fallback})"

    if fallback_reason is not None:
        flat = np.full((h, w), 0.5, dtype=np.float32)
        return RefinementResult(
            raw_closeness=raw_closeness,
            refined_closeness=flat,
            fallback_to_flat=True,
            fallback_reason=fallback_reason,
            config_used=asdict(cfg),
            diagnostics={
                "valid_pixel_ratio": round(valid_ratio, 5),
                "raw_dynamic_range_p98_p02": round(raw_dyn_range, 6),
                "text_stats_before": _measure_text_depth_stats(raw_closeness, text_mask_hard),
                "text_stats_after": _measure_text_depth_stats(flat, text_mask_hard),
            },
        )

    # Stage 1: Direction unification + optional percentile outlier clipping
    if cfg.enable_percentile_clip:
        work = raw_to_closeness_01(
            arr,
            near_is_larger=near_is_larger,
            low_percentile=cfg.clip_low_percentile,
            high_percentile=cfg.clip_high_percentile,
            use_percentile=True,
        )
    else:
        work = raw_closeness.copy()

    pre_smooth = work.copy()
    text_stats_before = _measure_text_depth_stats(work, text_mask_hard)

    # Stage 2: Edge-aware guided smoothing
    if cfg.enable_edge_aware_smooth:
        guide_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        radius = max(3, int(round(min(h, w) * cfg.guided_radius_ratio)))
        smoothed = _guided_filter_gray(guide_gray, work, radius=radius, eps=cfg.guided_eps)
        smoothed = np.clip(smoothed, 0.0, 1.0)

        # Stage 3: Subject contour preservation (retain sharp co-located image+depth silhouettes)
        if cfg.enable_subject_contour_preserve:
            contour_w = _compute_contour_preserve_weight(image_rgb, pre_smooth)
            keep = np.clip(contour_w * cfg.contour_edge_strength, 0.0, 0.85)
            work = (1.0 - keep) * smoothed + keep * pre_smooth
        else:
            work = smoothed
    elif cfg.enable_subject_contour_preserve:
        # Mild unsharp reinforcement at subject contours even if smoothing is off
        contour_w = _compute_contour_preserve_weight(image_rgb, work)
        blurred = cv2.GaussianBlur(work, (5, 5), 1.0)
        work = np.clip(work + contour_w * cfg.contour_edge_strength * (work - blurred), 0.0, 1.0)

    # Stage 4: Text-region rigid protection
    if cfg.enable_text_protection and text_mask_hard is not None and np.any(text_mask_hard > 0):
        binary = (text_mask_hard > 0).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        text_target = work.copy()
        global_fg_ref = float(np.percentile(work, 82.0))

        for lbl in range(1, num_labels):
            comp_mask = labels == lbl
            vals = work[comp_mask]
            if vals.size == 0:
                continue
            if cfg.text_strategy == "local_plane":
                plane_val = float(np.percentile(vals, cfg.text_plane_percentile)) + cfg.text_foreground_bias
                text_target[comp_mask] = np.clip(plane_val, 0.0, 1.0)
            elif cfg.text_strategy == "foreground_lift":
                plane_val = max(float(np.percentile(vals, 85.0)), global_fg_ref) + cfg.text_foreground_bias
                text_target[comp_mask] = np.clip(plane_val, 0.0, 1.0)
            elif cfg.text_strategy == "displacement_clamp":
                med = float(np.median(vals))
                half = max(0.0, float(cfg.text_max_internal_spread) * 0.5)
                text_target[comp_mask] = np.clip(vals, med - half, med + half)
            else:
                raise ValueError(f"Unknown text_strategy: {cfg.text_strategy}")

        # Stage 5: Soft feathered mask transition at protected boundaries
        if cfg.enable_soft_mask_blend and text_mask_soft is not None:
            # Propagate text_target slightly outward into the feather zone so blending is seamless
            dilate_r = max(5, int(round(min(h, w) * 0.018)))
            if dilate_r % 2 == 0:
                dilate_r += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r, dilate_r))
            # Weighted dilation: compute local text plane value smoothly into feather halo
            weighted_sum = cv2.dilate(text_target * binary.astype(np.float32), kernel)
            weight_mask = cv2.dilate(binary.astype(np.float32), kernel)
            propagated_target = np.where(weight_mask > 0, weighted_sum, work)

            alpha = np.clip(text_mask_soft.astype(np.float32) / 255.0, 0.0, 1.0)
            # Inside hard text core, enforce alpha = 1.0 so letters remain strictly rigid
            alpha = np.where(binary > 0, 1.0, alpha)
            work = alpha * propagated_target + (1.0 - alpha) * work
        else:
            work = np.where(binary > 0, text_target, work)

    # Stage 6: Depth strength scaling around focus plane 0.5
    if abs(cfg.depth_strength - 1.0) > 1e-6:
        work = 0.5 + (work - 0.5) * float(cfg.depth_strength)
    work = np.clip(work, 0.0, 1.0).astype(np.float32)

    text_stats_after = _measure_text_depth_stats(work, text_mask_hard)
    std_before = text_stats_before["mean_component_depth_std"]
    std_after = text_stats_after["mean_component_depth_std"]
    reduction_pct = (
        round((1.0 - std_after / std_before) * 100.0, 2) if std_before > 1e-8 else 0.0
    )

    return RefinementResult(
        raw_closeness=raw_closeness,
        refined_closeness=work,
        fallback_to_flat=False,
        fallback_reason=None,
        config_used=asdict(cfg),
        diagnostics={
            "valid_pixel_ratio": round(valid_ratio, 5),
            "raw_dynamic_range_p98_p02": round(raw_dyn_range, 6),
            "refined_min": round(float(np.min(work)), 5),
            "refined_max": round(float(np.max(work)), 5),
            "text_stats_before": text_stats_before,
            "text_stats_after": text_stats_after,
            "text_depth_std_reduction_pct": reduction_pct,
            "max_parallax_shift_ratio": cfg.max_parallax_shift_ratio,
        },
    )
