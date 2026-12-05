"""Region-level text protection mask generation & OCR visualization.

IMPORTANT SEMANTIC DISTINCTION (Phase 1 Protocol):
OCR polygons represent bounding regions around text lines/blocks — NOT pixel-accurate
character stroke masks. Therefore, masks produced here are explicitly labeled as
region-level protection masks (hard dilated polygon mask + Gaussian-feathered soft mask).
Pixel-accurate text Alpha Matting is reserved as a Phase 2 extension interface.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from poster_engine.config import OCRConfig


def build_text_protection_masks(
    image_shape: tuple[int, int],
    boxes: list[dict[str, Any]],
    cfg: OCRConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate (hard_mask_u8, soft_mask_u8, coverage_ratio) from OCR polygon detections.

    Both recognized and recognition-failed detected text boxes are protected because
    stylized movie titles frequently trigger detection even when recognition fails or
    returns low confidence.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    raw_mask = np.zeros((h, w), dtype=np.uint8)

    for item in boxes:
        poly = item.get("polygon")
        if not poly or len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        area = float(cv2.contourArea(pts))
        if area < cfg.min_box_area_px:
            continue
        cv2.fillPoly(raw_mask, [np.rint(pts).astype(np.int32)], 255)

    if not np.any(raw_mask > 0):
        empty = np.zeros((h, w), dtype=np.uint8)
        return empty, empty.copy(), 0.0

    # Dilate polygons slightly to cover ascenders/descenders/outlines/drop shadows
    dilate_px = max(cfg.mask_dilate_min_px, int(round(min(h, w) * cfg.mask_dilate_ratio)))
    k_dil = 2 * dilate_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
    hard_mask = cv2.dilate(raw_mask, kernel)

    # Feathered soft protection mask: core remains 255, outer ring smoothly decays to 0
    feather_px = max(cfg.mask_feather_min_px, int(round(min(h, w) * cfg.mask_feather_ratio)))
    k_blur = 2 * feather_px + 1
    # Dilate once more before Gaussian blur so the feather extends outward from the hard mask
    outer = cv2.dilate(
        hard_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, feather_px | 1), max(3, feather_px | 1))),
    )
    blurred = cv2.GaussianBlur(outer.astype(np.float32), (k_blur, k_blur), sigmaX=feather_px * 0.45)
    soft_mask = np.maximum(hard_mask.astype(np.float32), blurred)
    soft_mask_u8 = np.clip(np.rint(soft_mask), 0, 255).astype(np.uint8)

    coverage_ratio = float(np.mean(hard_mask > 0))
    return hard_mask, soft_mask_u8, coverage_ratio


def render_ocr_visualization(
    image_rgb: np.ndarray,
    boxes: list[dict[str, Any]],
    soft_mask_u8: np.ndarray,
) -> np.ndarray:
    """Draw OCR polygons, recognition status color coding, and soft mask overlay.

    Color coding:
    - Green: detected & recognized (score >= threshold)
    - Orange/Yellow: detected, but recognition failed or low-confidence (still protected)
    - Semi-transparent cyan tint: soft protection halo
    """
    vis = image_rgb.copy()
    h, w = vis.shape[:2]

    # Subtle cyan overlay showing region-level soft mask extent
    if soft_mask_u8 is not None and soft_mask_u8.shape[:2] == (h, w):
        alpha = (soft_mask_u8.astype(np.float32) / 255.0) * 0.25
        tint = np.zeros_like(vis, dtype=np.float32)
        tint[:, :, 1] = 210.0
        tint[:, :, 2] = 255.0
        vis = np.clip(
            vis.astype(np.float32) * (1.0 - alpha[:, :, None]) + tint * alpha[:, :, None],
            0,
            255,
        ).astype(np.uint8)

    thickness = max(2, int(round(min(h, w) / 450.0)))
    font_scale = max(0.45, min(h, w) / 1600.0)

    for idx, item in enumerate(boxes):
        poly = item.get("polygon")
        if not poly or len(poly) < 3:
            continue
        pts = np.rint(np.asarray(poly, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2))
        rec_ok = bool(item.get("recognition_ok", False))
        color = (50, 235, 120) if rec_ok else (255, 165, 30)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        # Draw compact ASCII label (box index + score + status) so OpenCV putText never garbles CJK
        x0 = int(np.min(pts[:, 0, 0]))
        y0 = max(18, int(np.min(pts[:, 0, 1])) - 4)
        score = float(item.get("score", 0.0))
        tag = f"#{idx + 1} {'OK' if rec_ok else 'REC_FAIL'} {score:.2f}"
        cv2.putText(
            vis,
            tag,
            (x0, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (10, 10, 10),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            tag,
            (x0, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return vis
