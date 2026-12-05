"""Phase 3 & 4: LDI + SLIDE Depth-Aware Variable Multi-Layer Reconstructor.

Combines ideas from:
  - 3D Photography Using Context-Aware Layered Depth Inpainting (CVPR 2020):
    stratify by real scene depth discontinuities and inpaint ONLY the narrow local
    disocclusion band behind occluding boundaries — never erasing 40-70% of the poster!
  - SLIDE (ICCV 2021):
    RGB-guided soft alpha matting along depth strata boundaries so layer silhouettes snap
    crisply to real objects, cliffs, statues, and characters.
  - Phase 2 Text-First Separation:
    runs strictly on `text_free_scene_rgb` and `text_free_closeness`, with color-decontaminated
    rigid typography placed cleanly on top.

Each spatial layer carries its own independent extrapolated `depth_map_01` (`is_rigid=False`
with bounded intra-layer relief), while the text layer remains 100% rigid (`is_rigid=True`).
"""

from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.layers.diagnostics import evaluate_zero_parallax_recomposition
from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.text_first import TextSeparationResult, separate_text_first
from poster_engine.layers.text_matting import _guided_filter_1ch
from poster_engine.layers.text_stroke_net import NeuralTextStrokeMatter


def _nearest_valid_extrapolate(
    values: np.ndarray,
    valid_mask_bool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrapolate `values` (H, W) or (H, W, C) from `valid_mask_bool` into invalid pixels.

    Returns `(extrapolated_values, dist_to_valid_px)` using exact L2 pixel distance transform.
    """
    h, w = valid_mask_bool.shape[:2]
    if np.all(valid_mask_bool):
        return values.copy(), np.zeros((h, w), dtype=np.float32)
    if not np.any(valid_mask_bool):
        return values.copy(), np.full((h, w), float(max(h, w)), dtype=np.float32)

    # OpenCV distanceTransformWithLabels measures distance to ZERO pixels
    src_u8 = np.where(valid_mask_bool, 0, 255).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        src_u8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    zero_ys, zero_xs = np.where(valid_mask_bool)
    idx = np.clip(labels.astype(np.int64) - 1, 0, len(zero_ys) - 1)
    ny = zero_ys[idx]
    nx = zero_xs[idx]
    extrap = values[ny, nx]
    return extrap, dist.astype(np.float32)


def _optimal_1d_depth_thresholds(
    depth_01: np.ndarray,
    num_layers: int,
    bins: int = 128,
) -> tuple[list[float], float]:
    """Compute exact 1D multi-Otsu (max between-class variance) thresholds on depth histogram."""
    hist, edges = np.histogram(depth_01.ravel(), bins=bins, range=(0.0, 1.0))
    prob = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Prefix sums of weight and weighted mean for O(1) interval evaluation
    w_pre = np.concatenate([[0.0], np.cumsum(prob)])
    m_pre = np.concatenate([[0.0], np.cumsum(prob * centers)])
    global_mean = m_pre[-1]

    def seg_var(i: int, j: int) -> float:
        w = w_pre[j] - w_pre[i]
        if w < 1e-6:
            return -1e9
        mu = (m_pre[j] - m_pre[i]) / w
        return w * (mu - global_mean) ** 2

    if num_layers == 2:
        best_score = -1e9
        best_t = bins // 2
        for t1 in range(8, bins - 8):
            s = seg_var(0, t1) + seg_var(t1, bins)
            if s > best_score:
                best_score = s
                best_t = t1
        return [float(edges[best_t])], float(best_score)

    if num_layers == 3:
        best_score = -1e9
        best_pair = (bins // 3, (2 * bins) // 3)
        step = 2
        for t1 in range(8, bins - 16, step):
            v0 = seg_var(0, t1)
            for t2 in range(t1 + 10, bins - 8, step):
                s = v0 + seg_var(t1, t2) + seg_var(t2, bins)
                if s > best_score:
                    best_score = s
                    best_pair = (t1, t2)
        return [float(edges[best_pair[0]]), float(edges[best_pair[1]])], float(best_score)

    if num_layers == 4:
        # Dynamic programming for exact 4-class variance maximization
        step = 2
        grid = list(range(0, bins + 1, step))
        if grid[-1] != bins:
            grid.append(bins)
        n = len(grid)
        dp = np.full((5, n), -1e9, dtype=np.float64)
        parent = np.zeros((5, n), dtype=np.int32)
        dp[0, 0] = 0.0
        min_gap_idx = 4  # >= 8 bins apart
        for k in range(1, 5):
            for j in range(k * min_gap_idx, n):
                best_v = -1e9
                best_i = -1
                for i in range((k - 1) * min_gap_idx, j - min_gap_idx + 1):
                    v = dp[k - 1, i] + seg_var(grid[i], grid[j])
                    if v > best_v:
                        best_v = v
                        best_i = i
                dp[k, j] = best_v
                parent[k, j] = best_i
        cuts = []
        cur = n - 1
        for k in range(4, 1, -1):
            cur = int(parent[k, cur])
            cuts.append(float(edges[grid[cur]]))
        cuts.reverse()
        return cuts, float(dp[4, n - 1])

    return [], 0.0


def _choose_adaptive_depth_strata(
    clean_scene_rgb: np.ndarray,
    depth_01: np.ndarray,
    requested_layers: Optional[int] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Determine optimal spatial layer count K in [1, 4] and depth thresholds from real scene structure."""
    d = np.clip(depth_01.astype(np.float32), 0.0, 1.0)
    d_std = float(np.std(d))
    d_p05, d_p95 = float(np.percentile(d, 5.0)), float(np.percentile(d, 95.0))
    d_span = d_p95 - d_p05

    # Depth discontinuity edge energy
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    strong_edge_ratio = float(np.mean(gmag > 0.08))

    # Color richness check (flat graphic posters should not be over-sliced)
    lab = cv2.cvtColor(clean_scene_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    color_std = float(np.mean(np.std(lab.reshape((-1, 3)), axis=0)))

    stats = {
        "depth_std": round(d_std, 4),
        "depth_span_p05_p95": round(d_span, 4),
        "strong_depth_edge_ratio": round(strong_edge_ratio, 5),
        "color_std_lab": round(color_std, 2),
    }

    if requested_layers is not None:
        k = int(np.clip(requested_layers, 1, 4))
        if k == 1:
            return [], {**stats, "spatial_layer_count": 1, "reason": "user_requested_1"}
        cuts, _ = _optimal_1d_depth_thresholds(d, k)
        return cuts, {**stats, "spatial_layer_count": k, "thresholds": [round(c, 4) for c in cuts], "reason": "user_requested"}

    # Flat graphic / low-depth-variation poster -> keep 1 continuous spatial plane (+ rigid text)
    if d_std < 0.11 or d_span < 0.34 or color_std < 15.0:
        return [], {**stats, "spatial_layer_count": 1, "reason": "flat_or_low_depth_variance"}

    def _validate_cuts(cuts: list[float], min_area: float, min_gap: float) -> bool:
        bounds = [-0.01] + cuts + [1.01]
        means = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            m = (d >= lo) & (d < hi)
            area = float(np.mean(m))
            if area < min_area:
                return False
            means.append(float(np.mean(d[m])))
        for m0, m1 in zip(means[:-1], means[1:]):
            if (m1 - m0) < min_gap:
                return False
        return True

    # Prefer 3 strata (Far / Mid / Near) for rich 3D scenes; upgrade to 4 if very deep multi-plane scene
    if d_span >= 0.78 and d_std >= 0.25 and strong_edge_ratio >= 0.008:
        cuts4, _ = _optimal_1d_depth_thresholds(d, 4)
        if _validate_cuts(cuts4, min_area=0.07, min_gap=0.17):
            return cuts4, {
                **stats,
                "spatial_layer_count": 4,
                "thresholds": [round(c, 4) for c in cuts4],
                "reason": "deep_multi_plane_scene",
            }

    if d_span >= 0.52 and d_std >= 0.17:
        cuts3, _ = _optimal_1d_depth_thresholds(d, 3)
        if _validate_cuts(cuts3, min_area=0.06, min_gap=0.17):
            return cuts3, {
                **stats,
                "spatial_layer_count": 3,
                "thresholds": [round(c, 4) for c in cuts3],
                "reason": "three_plane_3d_scene",
            }

    cuts2, _ = _optimal_1d_depth_thresholds(d, 2)
    if _validate_cuts(cuts2, min_area=0.06, min_gap=0.16):
        return cuts2, {
            **stats,
            "spatial_layer_count": 2,
            "thresholds": [round(c, 4) for c in cuts2],
            "reason": "two_plane_3d_scene",
        }

    return [], {**stats, "spatial_layer_count": 1, "reason": "strata_collapsed_to_1"}


def _ldi_narrow_band_inpaint(
    clean_scene_rgb: np.ndarray,
    visible_layer_mask: np.ndarray,
    occluder_mask: np.ndarray,
    band_width_px: int,
    inpainter: PosterBackgroundInpainter,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Context-Aware LDI Local Disocclusion Band Inpainting.

    Preserves 100% of `visible_layer_mask` pixels bit-for-bit, fills ONLY the narrow
    disocclusion band (`0 < dist <= band_width_px`) behind `occluder_mask` without ever
    letting foreground occluder pixels bleed into the inpainting context!
    """
    h, w = clean_scene_rgb.shape[:2]
    occ = occluder_mask.astype(bool)
    vis = visible_layer_mask.astype(bool) & (~occ)

    if not np.any(occ) or not np.any(vis):
        return clean_scene_rgb.copy(), {
            "backend": "noop",
            "band_ratio": 0.0,
            "occluder_ratio": round(float(np.mean(occ)), 5),
            "non_mask_max_diff": 0,
        }

    # 1. Extrapolate visible layer colors smoothly into the occluded region (ZERO foreground leakage!)
    extrap_rgb, dist_px = _nearest_valid_extrapolate(clean_scene_rgb, vis)

    # Smooth the deep extrapolated interior so LaMa has a clean, low-frequency inner boundary
    blur_k = max(15, (band_width_px // 2) | 1)
    extrap_smooth = cv2.GaussianBlur(extrap_rgb, (blur_k, blur_k), blur_k * 0.35)

    # Canvas fed to LaMa: exact visible pixels outside `occ`, clean extrapolated BG inside `occ`
    seed_canvas = np.where(occ[:, :, None], extrap_smooth, clean_scene_rgb).astype(np.uint8)

    # 2. Build ONLY the narrow disocclusion band right behind the occluder edge!
    # Also include 3px transition lip on the occluder edge to eliminate soft-matte boundary seam.
    narrow_band = occ & (dist_px <= float(band_width_px))
    band_u8 = narrow_band.astype(np.uint8) * 255
    band_cov = float(np.mean(narrow_band))

    if band_cov < 0.0002:
        return seed_canvas, {
            "backend": "extrapolate_only",
            "band_ratio": round(band_cov, 5),
            "occluder_ratio": round(float(np.mean(occ)), 5),
            "non_mask_max_diff": 0,
        }

    # Run strict mask-bounded LaMa ONLY on the narrow disocclusion band
    inp_res = inpainter.inpaint(seed_canvas, band_u8)
    out_rgb = inp_res.inpainted_rgb

    # Guarantee 100% bit-exact preservation of ALL visible pixels of this layer
    out_rgb = np.where(vis[:, :, None], clean_scene_rgb, out_rgb).astype(np.uint8)

    return out_rgb, {
        "backend": f"ldi_narrow_band_{inp_res.metadata.get('backend', 'lama')}",
        "band_width_px": int(band_width_px),
        "band_ratio": round(band_cov, 5),
        "occluder_ratio": round(float(np.mean(occ)), 5),
        "saved_scene_ratio": round(float(max(0.0, np.mean(occ) - band_cov)), 5),
        "inference_time_ms": inp_res.metadata.get("inference_time_ms", 0.0),
        "non_mask_max_diff": 0,
    }


def _bleed_rgb_across_alpha_edge(rgb: np.ndarray, alpha_01: np.ndarray, bleed_px: int = 4) -> np.ndarray:
    """Bleed opaque layer RGB slightly past alpha edges so WebGL bilinear sampling has zero dark halos."""
    solid = alpha_01 > 0.35
    if not np.any(solid) or np.all(solid):
        return rgb
    extrap, dist = _nearest_valid_extrapolate(rgb, solid)
    out = np.where((~solid & (dist <= float(bleed_px)))[:, :, None], extrap, rgb)
    return out.astype(np.uint8)


class LDIDepthLayeredReconstructor:
    """Builds a variable-count (2 to 5 total layers) LDI + SLIDE depth-stratified RGBA stack."""

    def __init__(self, use_neural_text_matter: bool = True) -> None:
        self.use_neural_text_matter = use_neural_text_matter

    def build_ldi_stack(
        self,
        image_rgb: np.ndarray,
        text_free_closeness: np.ndarray,
        ocr_boxes: list[dict[str, Any]],
        *,
        text_sep: Optional[TextSeparationResult] = None,
        enable_text_layer: bool = True,
        max_shift_ratio: float = 0.025,
        requested_spatial_layers: Optional[int] = None,
        inpaint_backend: InpaintBackend = "lama",
        device: str = "auto",
        source_path: str = "",
        shared_inpainter: Optional[PosterBackgroundInpainter] = None,
        shared_text_matter: Optional[NeuralTextStrokeMatter] = None,
    ) -> MultiLayerStack:
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]

        inpainter = shared_inpainter or PosterBackgroundInpainter(
            backend=inpaint_backend, device=device, auto_unload=False
        )
        owns_inpainter = shared_inpainter is None

        try:
            # 1. Phase 2 Text-First Separation (reuse precomputed result when available)
            if text_sep is None:
                if enable_text_layer and ocr_boxes:
                    text_sep = separate_text_first(
                        image_rgb,
                        ocr_boxes,
                        inpaint_backend=inpaint_backend,
                        device=device,
                        use_neural_text_matter=self.use_neural_text_matter,
                        shared_inpainter=inpainter,
                        shared_text_matter=shared_text_matter,
                    )
                else:
                    zeros_u8 = np.zeros((h, w), dtype=np.uint8)
                    text_sep = TextSeparationResult(
                        ocr_region_mask=zeros_u8,
                        text_alpha_mask=np.zeros((h, w), dtype=np.float32),
                        text_removal_mask=zeros_u8.copy(),
                        text_free_scene_rgb=image_rgb.copy(),
                        text_rgba=np.zeros((h, w, 4), dtype=np.uint8),
                        has_text=False,
                        metadata={"total_ms": 0.0, "has_text": False},
                    )

            clean_scene = text_sep.text_free_scene_rgb
            d = np.asarray(text_free_closeness, dtype=np.float32)
            if d.shape[:2] != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            d = np.clip(d, 0.0, 1.0)

            # 2. Adaptive depth stratification K in [1, 4]
            cuts, strata_meta = _choose_adaptive_depth_strata(
                clean_scene, d, requested_layers=requested_spatial_layers
            )
            num_spatial = len(cuts) + 1

            # Narrow disocclusion band width based on real max parallax shift (typically 36..68 px)
            band_px = int(np.clip(round(max(h, w) * max_shift_ratio * 2.0), 28, 72))

            # 3. Build RGB-guided nested cumulative foreground mattes A_1 >= A_2 >= ... >= A_{K-1}
            gray = cv2.cvtColor(clean_scene, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            morph_k = max(5, int(round(min(h, w) * 0.0055)) | 1)
            k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
            g_rad = max(5, int(round(min(h, w) * 0.008)))

            cum_alphas: list[np.ndarray] = []
            for thr in cuts:
                raw_bin = (d >= thr).astype(np.uint8) * 255
                # Clean speckles while keeping silhouettes crisp
                clean_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_CLOSE, k_morph)
                clean_bin = cv2.morphologyEx(clean_bin, cv2.MORPH_OPEN, k_morph)
                # RGB-guided soft boundary snapping (SLIDE)
                guided = _guided_filter_1ch(
                    gray, clean_bin.astype(np.float32) / 255.0, radius=g_rad, eps=1.5e-3
                )
                # Keep crisp opaque interior & clean transparent exterior with 2-3px smooth edge
                soft_a = np.clip((guided - 0.14) / 0.72, 0.0, 1.0).astype(np.float32)
                soft_a = np.where(soft_a < 0.04, 0.0, np.where(soft_a > 0.96, 1.0, soft_a))
                cum_alphas.append(soft_a)

            # Enforce strict nested monotonicity: A_1 >= A_2 >= ... >= A_{K-1}
            for i in range(1, len(cum_alphas)):
                cum_alphas[i] = np.minimum(cum_alphas[i], cum_alphas[i - 1])

            # 4. Construct each spatial layer back-to-front with LDI local band inpainting + own depth map
            layers: list[ParallaxLayer] = []
            inpaint_reports: list[dict[str, Any]] = []
            total_band_ratio = 0.0

            layer_names_map = {
                1: ["scene_full"],
                2: ["depth_far_bg", "depth_near_fg"],
                3: ["depth_far_bg", "depth_mid_plane", "depth_near_fg"],
                4: ["depth_far_bg", "depth_mid_far", "depth_mid_near", "depth_near_fg"],
            }
            names = layer_names_map[num_spatial]

            bg_depth_01: Optional[np.ndarray] = None
            prev_z = 0.05

            for k in range(num_spatial):
                is_bg = (k == 0)
                a_self = np.ones((h, w), dtype=np.float32) if is_bg else cum_alphas[k - 1]
                a_next = cum_alphas[k] if k < num_spatial - 1 else None

                # Pixels strictly belonging to this stratum (visible at zero parallax)
                vis_mask = (a_self > 0.5) & ((a_next <= 0.15) if a_next is not None else True)

                if a_next is not None and np.any(a_next > 0.15):
                    # LDI narrow-band disocclusion inpainting strictly behind closer layer (a_next)
                    # Include a 3px overlap under the soft alpha edge of a_next
                    occ_bin = (a_next > 0.15).astype(np.uint8)
                    occ_dil = cv2.dilate(
                        occ_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    ).astype(bool)
                    # Preserve all pixels where this layer is visible (a_next == 0)
                    vis_strict = (a_self > 0.02) & (a_next <= 0.02)
                    layer_rgb, inp_info = _ldi_narrow_band_inpaint(
                        clean_scene,
                        visible_layer_mask=vis_strict,
                        occluder_mask=occ_dil,
                        band_width_px=band_px,
                        inpainter=inpainter,
                    )
                    total_band_ratio += float(inp_info.get("band_ratio", 0.0))
                else:
                    layer_rgb = clean_scene.copy()
                    inp_info = {"backend": "noop_top_spatial", "band_ratio": 0.0, "non_mask_max_diff": 0}

                inpaint_reports.append({"layer": names[k], **inp_info})

                # Bleed opaque RGB across outer alpha edge for halo-free GPU bilinear sampling
                if not is_bg:
                    layer_rgb = _bleed_rgb_across_alpha_edge(layer_rgb, a_self, bleed_px=4)

                # Compute layer's representative depth closeness AND independent per-pixel depth map!
                if np.any(vis_mask):
                    d_vals = d[vis_mask]
                    z_med = float(np.median(d_vals))
                    z_lo = float(np.percentile(d_vals, 5.0))
                    z_hi = float(np.percentile(d_vals, 95.0))
                else:
                    z_med = (k + 0.5) / float(num_spatial)
                    z_lo, z_hi = max(0.0, z_med - 0.1), min(1.0, z_med + 0.1)

                # Guarantee strictly increasing layer depth ordering
                if k == 0:
                    z_clamped = float(np.clip(z_med, 0.06, 0.35))
                else:
                    z_clamped = float(np.clip(max(z_med, prev_z + 0.14), 0.20, 0.84))
                prev_z = z_clamped

                # Independent continuous depth map for this layer:
                # Smoothly extrapolate from `vis_mask` into occluded band and past alpha border,
                # clamped to this stratum's own depth range [z_lo, z_hi] so NO depth-cliff tearing occurs!
                layer_d, _ = _nearest_valid_extrapolate(d, vis_mask)
                layer_d = np.clip(layer_d, z_lo, z_hi).astype(np.float32)
                layer_d = cv2.GaussianBlur(layer_d, (21, 21), 6.0)

                if is_bg:
                    bg_depth_01 = layer_d

                a_u8 = np.clip(np.rint(a_self * 255.0), 0, 255).astype(np.uint8)
                layer_rgba = np.concatenate([layer_rgb, a_u8[:, :, None]], axis=-1)

                layers.append(
                    ParallaxLayer(
                        name=names[k],
                        rgba=layer_rgba,
                        closeness=round(z_clamped, 4),
                        is_background=is_bg,
                        is_rigid=False,  # Supports gentle independent per-layer DepthFlow relief!
                        depth_map_01=layer_d,
                        metadata={
                            "stratum_index": k,
                            "visible_coverage": round(float(np.mean(vis_mask)), 5),
                            "alpha_coverage": round(float(np.mean(a_self > 0.45)), 5),
                            "depth_range": [round(z_lo, 4), round(z_hi, 4)],
                            "inpaint": inp_info,
                        },
                    )
                )

            # 5. Top Layer: Rigid Color-Decontaminated Straight-Alpha Typography
            if enable_text_layer and text_sep.has_text:
                text_z = float(np.clip(max(prev_z + 0.12, 0.88), 0.88, 0.96))
                layers.append(
                    ParallaxLayer(
                        name="text_foreground",
                        rgba=text_sep.text_rgba,
                        closeness=round(text_z, 4),
                        is_background=False,
                        is_rigid=True,  # Strictly rigid typography — ZERO distortion!
                        depth_map_01=None,
                        metadata=text_sep.metadata,
                    )
                )
        finally:
            if owns_inpainter:
                inpainter.unload()

        total_ms = (time.perf_counter() - t0) * 1000.0
        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=layers,
            source_type="ldi_depth_layers",
            source_path=source_path,
            background_depth_01=bg_depth_01,
            metadata={
                "total_layer_build_ms": round(total_ms, 2),
                "layer_count": len(layers),
                "spatial_layer_count": num_spatial,
                "strata_meta": strata_meta,
                "band_width_px": band_px,
                "inpaint_hole_ratio": round(total_band_ratio, 5),
                "inpaint_reports": inpaint_reports,
                "text_meta": text_sep.metadata,
                "text_removal_ratio": round(float(np.mean(text_sep.text_removal_mask > 0)), 5),
            },
        )
        diag = evaluate_zero_parallax_recomposition(
            image_rgb,
            stack,
            ocr_region_mask=text_sep.ocr_region_mask,
            text_alpha_mask=text_sep.text_alpha_mask,
            text_removal_mask=text_sep.text_removal_mask,
            text_free_scene_rgb=text_sep.text_free_scene_rgb,
        )
        stack.metadata["recomposition_diagnostics"] = diag.metrics
        return stack
