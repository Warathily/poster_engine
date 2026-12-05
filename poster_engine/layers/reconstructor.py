"""Scheme 1 (v2 Optimized): General 3-Layer Rigid Poster Reconstructor.

Upgrades informed by 18-poster Dev visual & quantitative error analysis:
1. GPU-trained `TextStrokeNet` (with clean fallback to 3-channel CIELAB local contrast)
   for crisp, full-opacity pixel-level typography without background/clothing leakage.
2. Zero-Hole Text-Over-Subject Inpainting: keeps Layer 1 subject alpha 100% solid behind
   floating titles and runs Big-LaMa on Layer 1 RGB where text overlaps the subject —
   eliminating character-shaped holes punched through actors' clothes/bodies.
3. Smart BiRefNet Quality Validator + Depth-Stratified Foreground Fallback:
   - Rejects empty (<0.4%), clipped side-sliver (<4% hugging border), and whole-canvas
     graphic grabs (>76% touching borders).
   - For true 3D scenic/architectural posters (e.g. cave/hotel), extracts a clean
     RGB-guided depth-stratified foreground layer instead of leaving Layer 1 blank.
   - For flat graphic/typography posters, cleanly falls back to 2-layer [BG, Text].
"""

from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.layers.diagnostics import evaluate_zero_parallax_recomposition
from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.subject_seg import BiRefNetSubjectSegmenter
from poster_engine.layers.text_first import TextSeparationResult, separate_text_first
from poster_engine.layers.text_matting import LocalContrastTextAlphaMatter, _guided_filter_1ch
from poster_engine.layers.text_stroke_net import NeuralTextStrokeMatter


def _validate_birefnet_mask(subj_alpha: np.ndarray) -> tuple[bool, Optional[str]]:
    """Detect degenerate BiRefNet outputs (empty, clipped side sliver, whole-canvas grab)."""
    h, w = subj_alpha.shape[:2]
    fg = subj_alpha > 0.45
    cov = float(np.mean(fg))
    if cov < 0.004:
        return False, f"too_small ({cov:.4f})"
    if cov > 0.90:
        return False, f"whole_canvas ({cov:.4f})"

    # Measure border contact at 5% inset (handles scanned posters with thin white outer borders!)
    my, mx = max(1, int(round(h * 0.05))), max(1, int(round(w * 0.05)))
    top_t = float(np.mean(fg[my, mx:-mx]))
    bot_t = float(np.mean(fg[-my - 1, mx:-mx]))
    left_t = float(np.mean(fg[my:-my, mx]))
    right_t = float(np.mean(fg[my:-my, -mx - 1]))
    borders_heavy = sum(1 for v in (top_t, bot_t, left_t, right_t) if v > 0.55)

    # Graphic/collage posters where BiRefNet grabs the entire colored background + frame
    if cov > 0.74 and borders_heavy >= 3:
        return False, f"graphic_canvas_grab (cov={cov:.3f}, borders={borders_heavy})"

    # Tiny clipped fragment hugging only left/right edge (e.g. 2.6% left tower corner on Grand Budapest)
    fg_sum = float(np.sum(fg))
    if cov < 0.045 and fg_sum > 0:
        outer_w = max(1, int(round(w * 0.18)))
        outer_frac = float(np.sum(fg[:, :outer_w]) + np.sum(fg[:, -outer_w:])) / fg_sum
        if outer_frac > 0.72:
            return False, f"clipped_side_sliver (cov={cov:.3f}, outer_frac={outer_frac:.2f})"

    return True, None


def _build_depth_stratified_subject(
    image_rgb: np.ndarray,
    refined_closeness: np.ndarray,
    text_poly_mask: np.ndarray,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Extract a clean RGB-guided depth-foreground layer for 3D scenes when BiRefNet degenerates."""
    h, w = image_rgb.shape[:2]
    d = np.asarray(refined_closeness, dtype=np.float32)
    if d.shape[:2] != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # Check if poster actually has meaningful 3D scene depth (skip flat graphic/typography posters)
    bg_region = text_poly_mask == 0
    vals = d[bg_region] if np.any(bg_region) else d.ravel()
    d_std = float(np.std(vals))
    d_span = float(np.percentile(vals, 92) - np.percentile(vals, 8))

    # Color entropy check: flat solid-color graphic posters (like yellow The Shining) have low Lab std
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    color_std = float(np.mean(np.std(lab.reshape((-1, 3)), axis=0)))
    if d_std < 0.14 or d_span < 0.40 or color_std < 18.0:
        return None, {
            "backend": "skipped_flat_graphic",
            "depth_std": round(d_std, 4),
            "depth_span": round(d_span, 4),
            "color_std": round(color_std, 2),
        }

    # Select foreground depth tier (top ~35% closest pixels, excluding tiny noise)
    thresh = float(np.percentile(vals, 66.0))
    lo = max(0.0, thresh - 0.05)
    hi = min(1.0, thresh + 0.05)
    soft = np.clip((d - lo) / max(hi - lo, 1e-4), 0.0, 1.0).astype(np.float32)

    # Morphological cleanup + RGB Guided Filter snaps alpha cleanly to true building/cave edges
    bin_m = (soft > 0.5).astype(np.uint8) * 255
    k = max(5, int(round(min(h, w) * 0.008)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, kern)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, kern)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g_rad = max(6, int(round(min(h, w) * 0.01)))
    alpha = _guided_filter_1ch(gray, bin_m.astype(np.float32) / 255.0, radius=g_rad, eps=1e-3)
    alpha = np.clip((alpha - 0.15) / 0.70, 0.0, 1.0).astype(np.float32)

    cov = float(np.mean(alpha > 0.45))
    if not (0.04 <= cov <= 0.72):
        return None, {"backend": "depth_fallback_out_of_range", "coverage_ratio": round(cov, 4)}

    return alpha, {
        "backend": "depth_stratified_guided",
        "threshold": round(thresh, 4),
        "coverage_ratio": round(cov, 4),
        "depth_std": round(d_std, 4),
    }


def _build_text_polygon_mask(h: int, w: int, boxes: list[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for item in boxes:
        if not item.get("protected", True):
            continue
        poly = item.get("polygon")
        if not poly or len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
    return mask


class PosterMultiLayerReconstructor:
    def __init__(self, use_neural_text_matter: bool = True) -> None:
        self.use_neural_text_matter = use_neural_text_matter
        self.neural_text_matter = NeuralTextStrokeMatter(auto_unload=True)
        self.heuristic_text_matter = LocalContrastTextAlphaMatter()

    def build_3layer_stack(
        self,
        image_rgb: np.ndarray,
        refined_closeness: np.ndarray,
        ocr_boxes: list[dict[str, Any]],
        *,
        enable_subject_layer: bool = True,
        enable_text_layer: bool = True,
        inpaint_backend: InpaintBackend = "lama",
        device: str = "auto",
        source_path: str = "",
        precomputed_subject_alpha: Optional[np.ndarray] = None,
        precomputed_subject_meta: Optional[dict[str, Any]] = None,
        shared_inpainter: Optional[PosterBackgroundInpainter] = None,
        shared_text_matter: Optional[NeuralTextStrokeMatter] = None,
    ) -> MultiLayerStack:
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]

        # 1. Foreground salient subject alpha matte + quality validation
        if enable_subject_layer:
            if precomputed_subject_alpha is not None:
                subj_alpha = precomputed_subject_alpha.astype(np.float32).copy()
                subj_meta = dict(precomputed_subject_meta or {"backend": "birefnet_lite_cached"})
            else:
                seg = BiRefNetSubjectSegmenter(device=device, auto_unload=True)
                subj_alpha, subj_meta = seg.predict_alpha(image_rgb, refined_closeness)
            subj_alpha = np.where(subj_alpha < 0.08, 0.0, subj_alpha).astype(np.float32)

            valid_biref, reject_reason = _validate_birefnet_mask(subj_alpha)
            if valid_biref:
                use_subject = True
            else:
                subj_meta["birefnet_rejected_reason"] = reject_reason
                raw_text_poly = _build_text_polygon_mask(h, w, ocr_boxes)
                fb_alpha, fb_meta = _build_depth_stratified_subject(
                    image_rgb, refined_closeness, raw_text_poly
                )
                if fb_alpha is not None:
                    subj_alpha = fb_alpha
                    subj_meta = {**subj_meta, **fb_meta}
                    use_subject = True
                else:
                    subj_alpha = np.zeros((h, w), dtype=np.float32)
                    subj_meta = {**subj_meta, **fb_meta}
                    use_subject = False
        else:
            subj_alpha = np.zeros((h, w), dtype=np.float32)
            subj_meta = {"backend": "disabled"}
            use_subject = False

        # Filter ONLY tiny isolated recognition-failed boxes completely inside the subject silhouette
        # (Never drop recognized text OR rescued title letters aligned with a title band!)
        filtered_ocr_boxes: list[dict[str, Any]] = []
        skipped_on_subject = 0
        for item in ocr_boxes:
            is_rescued = item.get("failure_stage") == "rescued_spaced_title"
            if use_subject and (not item.get("recognition_ok", False)) and (not is_rescued):
                bbox = item.get("bbox_xyxy")
                if bbox and len(bbox) == 4:
                    bx0, by0, bx1, by1 = [int(round(v)) for v in bbox]
                    bx0, by0 = max(0, bx0), max(0, by0)
                    bx1, by1 = min(w, bx1), min(h, by1)
                    if bx1 > bx0 and by1 > by0:
                        box_area_ratio = ((bx1 - bx0) * (by1 - by0)) / float(h * w)
                        inside_subj = float(np.mean(subj_alpha[by0:by1, bx0:bx1] > 0.5))
                        if box_area_ratio < 0.008 and inside_subj > 0.75:
                            skipped_on_subject += 1
                            continue
            filtered_ocr_boxes.append(item)

        # 2. Pixel-level text stroke alpha matte (Layer 2) — prefer GPU-trained TextStrokeNet
        if enable_text_layer and filtered_ocr_boxes:
            if shared_text_matter is not None and shared_text_matter.is_available():
                text_res = shared_text_matter.matte_from_boxes(image_rgb, filtered_ocr_boxes)
            elif self.use_neural_text_matter and self.neural_text_matter.is_available():
                self.neural_text_matter.device_pref = device
                text_res = self.neural_text_matter.matte_from_boxes(image_rgb, filtered_ocr_boxes)
            else:
                text_res = self.heuristic_text_matter.matte_from_boxes(image_rgb, filtered_ocr_boxes)
            text_alpha = text_res.alpha
            text_meta = {**text_res.metadata, "skipped_subject_interior_boxes": skipped_on_subject}
        else:
            text_alpha = np.zeros((h, w), dtype=np.float32)
            text_meta = {
                "method": "disabled",
                "boxes_processed": 0,
                "stroke_coverage": 0.0,
                "skipped_subject_interior_boxes": skipped_on_subject,
            }

        text_poly_hole = _build_text_polygon_mask(h, w, filtered_ocr_boxes) if (enable_text_layer and filtered_ocr_boxes) else np.zeros((h, w), dtype=np.uint8)
        if np.any(text_alpha > 0.15):
            text_poly_hole |= (text_alpha > 0.15).astype(np.uint8) * 255

        # 3. Clean Inpainting for BOTH Layer 0 (Background) AND Layer 1 (Subject behind floating text!)
        dil_px = max(4, int(round(min(h, w) * 0.006)))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_px + 1, 2 * dil_px + 1))

        hole_bg = np.zeros((h, w), dtype=np.uint8)
        if use_subject:
            hole_bg |= (subj_alpha > 0.15).astype(np.uint8) * 255
        if np.any(text_poly_hole > 0):
            hole_bg |= text_poly_hole

        inpainter = shared_inpainter or PosterBackgroundInpainter(
            backend=inpaint_backend, device=device, auto_unload=False
        )
        owns_inpainter = shared_inpainter is None

        try:
            # 3A: Inpaint Layer 0 clean background
            if np.any(hole_bg > 0):
                hole_bg_dil = cv2.dilate(hole_bg, k_dil)
                inp_res = inpainter.inpaint(image_rgb, hole_bg_dil)
                bg_rgb = inp_res.inpainted_rgb
                inp_meta = inp_res.metadata
            else:
                bg_rgb = image_rgb.copy()
                inp_meta = {"backend": "noop", "inference_time_ms": 0.0}

            # 3B: Zero-Hole Fix — inpaint Layer 1 subject RGB where floating text overlaps subject!
            subj_rgb = image_rgb.copy()
            text_on_subj_inpainted = False
            if use_subject and np.any(text_poly_hole > 0):
                overlap = (text_poly_hole > 0) & (subj_alpha > 0.12)
                if float(np.mean(overlap)) > 0.0004:
                    # Dilate slightly so letter outlines/shadows on the actor's clothes vanish cleanly
                    k_ts = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    overlap_mask = cv2.dilate(overlap.astype(np.uint8) * 255, k_ts)
                    # Keep mask strictly inside subject so background doesn't bleed into the cutout
                    overlap_mask = np.where(subj_alpha > 0.05, overlap_mask, 0).astype(np.uint8)
                    subj_inp = inpainter.inpaint(image_rgb, overlap_mask)
                    subj_rgb = subj_inp.inpainted_rgb
                    text_on_subj_inpainted = True
        finally:
            if owns_inpainter:
                inpainter.unload()

        # 4. Compute clean per-layer closeness values from real depth map
        bg_mask = hole_bg == 0
        if np.any(bg_mask):
            bg_closeness = float(np.clip(np.percentile(refined_closeness[bg_mask], 30.0), 0.05, 0.35))
        else:
            bg_closeness = 0.15

        bg_depth_01 = refined_closeness.copy().astype(np.float32)
        if np.any(hole_bg > 0) and np.any(bg_mask):
            bg_depth_01[hole_bg > 0] = bg_closeness
        bg_depth_01 = cv2.GaussianBlur(bg_depth_01, (31, 31), 10.0)

        layers: list[ParallaxLayer] = []

        # Layer 0: Clean Inpainted Background
        bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        layers.append(
            ParallaxLayer(
                name="background_inpainted",
                rgba=bg_rgba,
                closeness=round(bg_closeness, 4),
                is_background=True,
                metadata=inp_meta,
            )
        )

        # Layer 1: Rigid Foreground Subject RGBA (with intact alpha & inpainted text-overlap!)
        if use_subject:
            subj_vals = refined_closeness[subj_alpha > 0.5]
            subj_z = float(np.median(subj_vals)) if subj_vals.size > 0 else 0.65
            subj_z = float(np.clip(max(subj_z, bg_closeness + 0.30), 0.50, 0.78))
            subj_a_u8 = np.clip(np.rint(subj_alpha * 255.0), 0, 255).astype(np.uint8)
            subj_rgba = np.concatenate([subj_rgb, subj_a_u8[:, :, None]], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="subject_foreground",
                    rgba=subj_rgba,
                    closeness=round(subj_z, 4),
                    is_background=False,
                    metadata={**subj_meta, "text_overlap_inpainted": text_on_subj_inpainted},
                )
            )
            top_base = subj_z
        else:
            top_base = max(bg_closeness + 0.25, 0.50)

        # Layer 2: Rigid Pixel-Level Text Stroke RGBA
        if enable_text_layer and np.any(text_alpha > 0.10):
            text_z = float(np.clip(max(top_base + 0.18, 0.88), 0.85, 0.96))
            text_a_u8 = np.clip(np.rint(text_alpha * 255.0), 0, 255).astype(np.uint8)
            text_rgba = np.concatenate([image_rgb, text_a_u8[:, :, None]], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="text_foreground",
                    rgba=text_rgba,
                    closeness=round(text_z, 4),
                    is_background=False,
                    metadata=text_meta,
                )
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=layers,
            source_type="general_3layer",
            source_path=source_path,
            background_depth_01=bg_depth_01,
            metadata={
                "total_layer_build_ms": round(total_ms, 2),
                "layer_count": len(layers),
                "subject_meta": subj_meta,
                "text_meta": text_meta,
                "inpaint_meta": inp_meta,
                "text_on_subject_inpainted": text_on_subj_inpainted,
            },
        )

    def build_text_first_3layer_stack(
        self,
        image_rgb: np.ndarray,
        text_free_closeness: np.ndarray,
        ocr_boxes: list[dict[str, Any]],
        *,
        text_sep: Optional[TextSeparationResult] = None,
        enable_subject_layer: bool = True,
        enable_text_layer: bool = True,
        inpaint_backend: InpaintBackend = "lama",
        device: str = "auto",
        source_path: str = "",
        precomputed_subject_alpha: Optional[np.ndarray] = None,
        precomputed_subject_meta: Optional[dict[str, Any]] = None,
        shared_inpainter: Optional[PosterBackgroundInpainter] = None,
        shared_text_matter: Optional[NeuralTextStrokeMatter] = None,
    ) -> MultiLayerStack:
        """Phase 2 Text-First 3-Layer Stack: strict causal ordering eliminating text leakage.

        Execution order:
          1. Separate typography first -> `ocr_region_mask`, `text_alpha_mask`,
             `text_removal_mask`, clean `text_free_scene_rgb`, and decontaminated Straight-Alpha `text_rgba`.
          2. Run BiRefNet (or RGB-guided depth fallback) STRICTLY on `text_free_scene_rgb`
             and `text_free_closeness` so ZERO text enters Layer 1 subject or depth!
          3. Inpaint Layer 0 subject hole on `text_free_scene_rgb` with strict non-mask immutability.
          4. Attach zero-parallax recomposition diagnostics (MAE, PSNR, SSIM, non-mask diff).
        """
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]

        inpainter = shared_inpainter or PosterBackgroundInpainter(
            backend=inpaint_backend, device=device, auto_unload=False
        )
        owns_inpainter = shared_inpainter is None

        try:
            # 1. Text-First Separation (reuses precomputed TextSeparationResult when provided)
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
            d_clean = np.asarray(text_free_closeness, dtype=np.float32)
            if d_clean.shape[:2] != (h, w):
                d_clean = cv2.resize(d_clean, (w, h), interpolation=cv2.INTER_LINEAR)

            # 2. Subject Segmentation STRICTLY on `text_free_scene_rgb` (no titles can leak into Layer 1!)
            if enable_subject_layer:
                if precomputed_subject_alpha is not None:
                    subj_alpha = precomputed_subject_alpha.astype(np.float32).copy()
                    subj_meta = dict(precomputed_subject_meta or {"backend": "birefnet_on_text_free_cached"})
                else:
                    seg = BiRefNetSubjectSegmenter(device=device, auto_unload=True)
                    subj_alpha, subj_meta = seg.predict_alpha(clean_scene, d_clean)
                subj_alpha = np.where(subj_alpha < 0.08, 0.0, subj_alpha).astype(np.float32)

                valid_biref, reject_reason = _validate_birefnet_mask(subj_alpha)
                if valid_biref:
                    use_subject = True
                else:
                    subj_meta["birefnet_rejected_reason"] = reject_reason
                    fb_alpha, fb_meta = _build_depth_stratified_subject(
                        clean_scene, d_clean, np.zeros((h, w), dtype=np.uint8)
                    )
                    if fb_alpha is not None:
                        subj_alpha = fb_alpha
                        subj_meta = {**subj_meta, **fb_meta}
                        use_subject = True
                    else:
                        subj_alpha = np.zeros((h, w), dtype=np.float32)
                        subj_meta = {**subj_meta, **fb_meta}
                        use_subject = False
            else:
                subj_alpha = np.zeros((h, w), dtype=np.float32)
                subj_meta = {"backend": "disabled"}
                use_subject = False

            # 3. Inpaint ONLY subject hole on `clean_scene` (non-hole background pixels stay bit-exact!)
            dil_px = max(4, int(round(min(h, w) * 0.0055)))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_px + 1, 2 * dil_px + 1))

            if use_subject and np.any(subj_alpha > 0.15):
                hole_bg = (subj_alpha > 0.15).astype(np.uint8) * 255
                hole_bg_dil = cv2.dilate(hole_bg, k_dil)
                inp_res = inpainter.inpaint(clean_scene, hole_bg_dil)
                bg_rgb = inp_res.inpainted_rgb
                inp_meta = inp_res.metadata
            else:
                hole_bg = np.zeros((h, w), dtype=np.uint8)
                bg_rgb = clean_scene.copy()
                inp_meta = {
                    "backend": "noop",
                    "inference_time_ms": 0.0,
                    "mask_coverage_ratio": 0.0,
                    "non_mask_max_diff": 0,
                }
        finally:
            if owns_inpainter:
                inpainter.unload()

        # 4. Depth assignment from clean (text-free) depth map
        bg_mask = hole_bg == 0
        if np.any(bg_mask):
            bg_closeness = float(np.clip(np.percentile(d_clean[bg_mask], 30.0), 0.05, 0.35))
        else:
            bg_closeness = 0.15

        bg_depth_01 = d_clean.copy().astype(np.float32)
        if np.any(hole_bg > 0) and np.any(bg_mask):
            bg_depth_01[hole_bg > 0] = bg_closeness
        bg_depth_01 = cv2.GaussianBlur(bg_depth_01, (31, 31), 10.0)

        layers: list[ParallaxLayer] = []

        # Layer 0: Clean background (text-free + subject-hole inpainted)
        bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        layers.append(
            ParallaxLayer(
                name="background_inpainted",
                rgba=bg_rgba,
                closeness=round(bg_closeness, 4),
                is_background=True,
                is_rigid=False,
                depth_map_01=bg_depth_01,
                metadata=inp_meta,
            )
        )

        # Layer 1: Clean subject cut from `text_free_scene_rgb` (zero text residue!)
        if use_subject:
            subj_vals = d_clean[subj_alpha > 0.5]
            subj_z = float(np.median(subj_vals)) if subj_vals.size > 0 else 0.65
            subj_z = float(np.clip(max(subj_z, bg_closeness + 0.30), 0.50, 0.78))
            subj_a_u8 = np.clip(np.rint(subj_alpha * 255.0), 0, 255).astype(np.uint8)
            subj_rgba = np.concatenate([clean_scene, subj_a_u8[:, :, None]], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="subject_foreground",
                    rgba=subj_rgba,
                    closeness=round(subj_z, 4),
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    metadata={**subj_meta, "input_source": "text_free_scene_rgb"},
                )
            )
            top_base = subj_z
        else:
            top_base = max(bg_closeness + 0.25, 0.50)

        # Layer 2: Color-decontaminated Straight-Alpha rigid typography layer
        if enable_text_layer and text_sep.has_text:
            text_z = float(np.clip(max(top_base + 0.18, 0.88), 0.85, 0.96))
            layers.append(
                ParallaxLayer(
                    name="text_foreground",
                    rgba=text_sep.text_rgba,
                    closeness=round(text_z, 4),
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    metadata=text_sep.metadata,
                )
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=layers,
            source_type="text_first_3layer",
            source_path=source_path,
            background_depth_01=bg_depth_01,
            metadata={
                "total_layer_build_ms": round(total_ms, 2),
                "layer_count": len(layers),
                "subject_meta": subj_meta,
                "text_meta": text_sep.metadata,
                "inpaint_meta": inp_meta,
                "inpaint_hole_ratio": round(float(np.mean(hole_bg > 0)), 5),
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
