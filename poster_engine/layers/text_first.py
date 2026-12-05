"""Phase 2: Unified Text-First Separation & Clean Text-Free Scene Builder.

Establishes a strict, consistent causal dependency between typography and 3D scene layers:
  Step 1: OCR + Spaced Title Rescue -> `ocr_region_mask` (uint8)
  Step 2: Pixel-level Stroke Extraction (TextStrokeNet + LAB ink fill) -> `text_alpha_mask` (float32)
  Step 3: Tight Stroke-Aware Removal Mask -> `text_removal_mask` (uint8)
          (avoids wiping intact scene details inside loose OCR rectangles!)
  Step 4: Strict Mask-Bounded Inpainting -> `text_free_scene_rgb`
          (pixels outside `text_removal_mask` are guaranteed bit-for-bit identical to original!)
  Step 5: Anti-Fringing Color Decontamination -> clean Straight-Alpha `text_rgba`
          `F = (I - (1 - alpha) * B_clean) / max(alpha, 0.25)` + edge color bleeding
  Step 6: Downstream Depth Estimation, Subject Segmentation & LDI Stratification all run on
          `text_free_scene_rgb` — eliminating text residue in spatial layers & depth maps!
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.text_matting import LocalContrastTextAlphaMatter
from poster_engine.layers.text_stroke_net import NeuralTextStrokeMatter


@dataclass
class TextSeparationResult:
    ocr_region_mask: np.ndarray      # uint8 (H, W), 0 or 255 (OCR polygons only)
    text_alpha_mask: np.ndarray      # float32 (H, W) in [0, 1] (pixel-level strokes)
    text_removal_mask: np.ndarray    # uint8 (H, W), 0 or 255 (tight mask sent to inpainting)
    text_free_scene_rgb: np.ndarray  # uint8 (H, W, 3) clean scene with text removed
    text_rgba: np.ndarray            # uint8 (H, W, 4) Straight-Alpha decontaminated text layer
    has_text: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def build_ocr_region_mask(h: int, w: int, ocr_boxes: list[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for item in ocr_boxes:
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


def build_tight_text_removal_mask(
    h: int,
    w: int,
    ocr_boxes: list[dict[str, Any]],
    ocr_region_mask: np.ndarray,
    text_alpha: np.ndarray,
) -> np.ndarray:
    """Build a stroke-tight removal mask that erases text cleanly without destroying surrounding scene.

    - For large display titles (box height >= 55px): dilates ONLY the actual `text_alpha` strokes
      by a compact radius (4-7px, covering drop shadows & anti-aliasing) bounded by slightly expanded
      OCR polygons — preserving background skies/canyons/boats inside letter counter-spaces!
    - For dense tiny billing-block lines (box height < 55px): uses the compact OCR polygon directly
      so tiny inter-character spaces don't leave ghost letter fragments for LaMa.
    """
    stroke_dil_px = max(4, min(9, int(round(min(h, w) * 0.0045))))
    k_stroke = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * stroke_dil_px + 1, 2 * stroke_dil_px + 1)
    )
    stroke_band = cv2.dilate((text_alpha > 0.10).astype(np.uint8) * 255, k_stroke)

    # Bound stroke dilation within slightly padded OCR region so it never escapes into non-text scene
    k_bound = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ocr_bound = cv2.dilate(ocr_region_mask, k_bound)
    removal = cv2.bitwise_and(stroke_band, ocr_bound)

    # For small dense credit lines (height < 55px), fill full compact polygon to prevent ghosting
    small_credit_mask = np.zeros((h, w), dtype=np.uint8)
    for item in ocr_boxes:
        if not item.get("protected", True):
            continue
        bbox = item.get("bbox_xyxy")
        poly = item.get("polygon")
        if not bbox or not poly or len(poly) < 3:
            continue
        bh = float(bbox[3] - bbox[1])
        if bh < max(48.0, h * 0.032):
            pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            cv2.fillPoly(small_credit_mask, [np.rint(pts).astype(np.int32)], 255)

    if np.any(small_credit_mask > 0):
        k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        removal = cv2.bitwise_or(removal, cv2.dilate(small_credit_mask, k_sm))

    return removal


def decontaminate_straight_alpha_text(
    orig_rgb: np.ndarray,
    clean_bg_rgb: np.ndarray,
    text_alpha: np.ndarray,
) -> np.ndarray:
    """Recover clean foreground text colors (Straight Alpha) without background color fringing.

    At anti-aliased edge pixels where I = a * F + (1 - a) * B:
      F = (I - (1 - a) * B) / a
    For transparent pixels (a == 0), bleed nearest opaque stroke colors outward by a few pixels
    so GPU linear filtering NEVER interpolates dark/unrelated background RGB into letter edges!
    """
    a = np.clip(text_alpha, 0.0, 1.0).astype(np.float32)
    I = orig_rgb.astype(np.float32)
    B = clean_bg_rgb.astype(np.float32)

    # Exact color unmixing on semi-transparent fringe (clamp denominator at 0.28 for noise stability)
    denom = np.maximum(a, 0.28)[:, :, None]
    unmixed = (I - (1.0 - a[:, :, None]) * B) / denom
    unmixed = np.clip(unmixed, 0.0, 255.0)

    # Smoothly transition to original RGB in solid interior (a >= 0.85)
    t_solid = np.clip((a - 0.55) / 0.30, 0.0, 1.0)[:, :, None]
    fg_rgb = unmixed * (1.0 - t_solid) + I * t_solid

    # Color bleeding into a == 0 border halo so linear sampling never picks black/bg fringe
    valid = a > 0.12
    if np.any(valid):
        # Fast 3-pixel morphological dilation of valid stroke colors into immediate transparent ring
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        w_sum = cv2.dilate(valid.astype(np.float32), k3)
        rgb_masked = fg_rgb * valid[:, :, None].astype(np.float32)
        rgb_dil = cv2.dilate(rgb_masked, k3)
        fg_rgb = np.where(valid[:, :, None], fg_rgb, np.where(w_sum[:, :, None] > 0.0, rgb_dil, 0.0))
    else:
        fg_rgb = np.zeros_like(I)

    fg_u8 = np.clip(np.rint(fg_rgb), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([fg_u8, a_u8[:, :, None]], axis=-1)


def separate_text_first(
    image_rgb: np.ndarray,
    ocr_boxes: list[dict[str, Any]],
    *,
    inpaint_backend: InpaintBackend = "lama",
    device: str = "auto",
    use_neural_text_matter: bool = True,
    shared_inpainter: Optional[PosterBackgroundInpainter] = None,
    shared_text_matter: Optional[NeuralTextStrokeMatter] = None,
) -> TextSeparationResult:
    """Run Phase 2 Text-First separation: produces 3 distinct masks + clean text_free_scene + clean text_rgba."""
    t0 = time.perf_counter()
    h, w = image_rgb.shape[:2]

    ocr_region_mask = build_ocr_region_mask(h, w, ocr_boxes)
    if not ocr_boxes or not np.any(ocr_region_mask > 0):
        zeros_u8 = np.zeros((h, w), dtype=np.uint8)
        zeros_f = np.zeros((h, w), dtype=np.float32)
        return TextSeparationResult(
            ocr_region_mask=zeros_u8,
            text_alpha_mask=zeros_f,
            text_removal_mask=zeros_u8.copy(),
            text_free_scene_rgb=image_rgb.copy(),
            text_rgba=np.zeros((h, w, 4), dtype=np.uint8),
            has_text=False,
            metadata={"total_ms": 0.0, "has_text": False},
        )

    # 1. Pixel-level text stroke alpha extraction
    if shared_text_matter is not None and shared_text_matter.is_available():
        matte_res = shared_text_matter.matte_from_boxes(image_rgb, ocr_boxes)
    elif use_neural_text_matter:
        nm = NeuralTextStrokeMatter(device=device, auto_unload=True)
        if nm.is_available():
            matte_res = nm.matte_from_boxes(image_rgb, ocr_boxes)
        else:
            matte_res = LocalContrastTextAlphaMatter().matte_from_boxes(image_rgb, ocr_boxes)
    else:
        matte_res = LocalContrastTextAlphaMatter().matte_from_boxes(image_rgb, ocr_boxes)

    text_alpha = matte_res.alpha.astype(np.float32)

    # 2. Stroke-tight text removal mask (preserves non-text scene pixels!)
    text_removal_mask = build_tight_text_removal_mask(
        h, w, ocr_boxes, ocr_region_mask, text_alpha
    )

    # 3. Clean text-free scene via strict mask-bounded inpainting (0 diff outside text_removal_mask!)
    inpainter = shared_inpainter or PosterBackgroundInpainter(
        backend=inpaint_backend, device=device, auto_unload=False
    )
    owns_inpainter = shared_inpainter is None
    try:
        inp_res = inpainter.inpaint(image_rgb, text_removal_mask)
        text_free_scene = inp_res.inpainted_rgb
        inp_meta = inp_res.metadata
    finally:
        if owns_inpainter:
            inpainter.unload()

    # 4. Color-decontaminated Straight Alpha text layer
    text_rgba = decontaminate_straight_alpha_text(image_rgb, text_free_scene, text_alpha)

    total_ms = (time.perf_counter() - t0) * 1000.0
    return TextSeparationResult(
        ocr_region_mask=ocr_region_mask,
        text_alpha_mask=text_alpha,
        text_removal_mask=text_removal_mask,
        text_free_scene_rgb=text_free_scene,
        text_rgba=text_rgba,
        has_text=bool(np.any(text_alpha > 0.10)),
        metadata={
            "total_ms": round(total_ms, 2),
            "ocr_region_coverage": round(float(np.mean(ocr_region_mask > 0)), 5),
            "text_alpha_coverage": round(float(np.mean(text_alpha > 0.25)), 5),
            "text_removal_coverage": round(float(np.mean(text_removal_mask > 0)), 5),
            "matte_meta": matte_res.metadata,
            "inpaint_meta": inp_meta,
        },
    )
