"""Pixel-level foreground text stroke extraction (TextAlphaMatter implementation).

Extracts crisp character strokes inside OCR-detected polygons using full 3-channel
CIELAB (L, a, b) distance against multi-cluster local background rings sampled strictly
outside all text polygons, refined with an edge-preserving guided filter.

Handles:
- Colored display titles on bright/colored skies (e.g. blue 'LIFE OF PI' on clouds)
- Titles crossing light/dark background gradients (e.g. 'INTERSTELLAR' on snow)
- Condensed thin billing-block credits on textured surfaces
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from poster_engine.extensions.interfaces import AlphaMatteResult, TextAlphaMatter


def _guided_filter_1ch(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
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
    return np.clip(mean_a * I + mean_b, 0.0, 1.0).astype(np.float32)


def _bg_ring_distance_lab(lab_crop: np.ndarray, bg_pixels: np.ndarray) -> np.ndarray:
    """Compute per-pixel minimum 3-channel CIELAB distance to up to 3 background clusters."""
    n = bg_pixels.shape[0]
    if n < 30:
        med = np.median(bg_pixels, axis=0)
        return np.linalg.norm(lab_crop - med[None, None, :], axis=-1)

    # Quantile-based 3-cluster split on luminance + chroma handles cloud/snow/sky gradients cleanly
    # without non-deterministic k-means randomness
    q1, q2 = np.percentile(bg_pixels[:, 0], [33.3, 66.7])
    groups = [
        bg_pixels[bg_pixels[:, 0] <= q1],
        bg_pixels[(bg_pixels[:, 0] > q1) & (bg_pixels[:, 0] <= q2)],
        bg_pixels[bg_pixels[:, 0] > q2],
    ]
    centers = [np.median(g, axis=0) for g in groups if g.shape[0] >= 8]
    if not centers:
        centers = [np.median(bg_pixels, axis=0)]

    dists = [np.linalg.norm(lab_crop - c[None, None, :], axis=-1) for c in centers]
    return np.min(np.stack(dists, axis=0), axis=0)


class LocalContrastTextAlphaMatter(TextAlphaMatter):
    """Full 3-channel CIELAB local-ring contrast + guided stroke extractor."""

    def __init__(self, pad_px: int = 3, ring_px: int = 10, min_delta_e: float = 10.0) -> None:
        self.pad_px = pad_px
        self.ring_px = ring_px
        self.min_delta_e = min_delta_e

    def matte_from_boxes(
        self,
        image_rgb: np.ndarray,
        ocr_boxes: list[dict[str, Any]],
    ) -> AlphaMatteResult:
        h, w = image_rgb.shape[:2]
        if not ocr_boxes:
            return AlphaMatteResult(
                alpha=np.zeros((h, w), dtype=np.float32),
                foreground_rgb=image_rgb.copy(),
                metadata={"method": "lab3_multicluster_guided", "boxes_processed": 0, "stroke_coverage": 0.0},
            )

        lab_full = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray_full = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # Build union mask of all OCR polygons so background rings exclude neighboring text lines
        all_poly_mask = np.zeros((h, w), dtype=np.uint8)
        valid_polys: list[np.ndarray] = []
        for item in ocr_boxes:
            if not item.get("protected", True):
                continue
            poly = item.get("polygon")
            if not poly or len(poly) < 3:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            if cv2.contourArea(pts) < 20.0:
                continue
            valid_polys.append(pts)
            cv2.fillPoly(all_poly_mask, [np.rint(pts).astype(np.int32)], 255)

        alpha_full = np.zeros((h, w), dtype=np.float32)
        pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.pad_px + 1, 2 * self.pad_px + 1))

        boxes_used = 0
        for pts in valid_polys:
            bx0, by0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            bx1, by1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            box_h = max(6.0, by1 - by0)
            ring_px = max(self.ring_px, min(28, int(round(box_h * 0.14))))
            ring_k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * (self.pad_px + ring_px) + 1, 2 * (self.pad_px + ring_px) + 1),
            )

            margin = self.pad_px + ring_px + 4
            x0 = max(0, int(np.floor(bx0)) - margin)
            y0 = max(0, int(np.floor(by0)) - margin)
            x1 = min(w, int(np.ceil(bx1)) + margin + 1)
            y1 = min(h, int(np.ceil(by1)) + margin + 1)
            ch, cw = y1 - y0, x1 - x0
            if ch < 6 or cw < 6:
                continue

            local_pts = pts.copy()
            local_pts[:, 0] -= x0
            local_pts[:, 1] -= y0

            poly_mask = np.zeros((ch, cw), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [np.rint(local_pts).astype(np.int32)], 255)
            inner_mask = cv2.dilate(poly_mask, pad_k)
            outer_dil = cv2.dilate(poly_mask, ring_k)

            other_text = all_poly_mask[y0:y1, x0:x1] > 0
            ring_mask = (outer_dil > 0) & (inner_mask == 0) & (~other_text)
            if np.sum(ring_mask) < 16:
                ring_mask = (outer_dil > 0) & (inner_mask == 0)
            if np.sum(ring_mask) < 8:
                continue

            lab_crop = lab_full[y0:y1, x0:x1]
            bg_pixels = lab_crop[ring_mask]
            ring_dist = _bg_ring_distance_lab(lab_crop, bg_pixels)
            ring_noise = float(np.percentile(ring_dist[ring_mask], 88))

            # For very wide boxes crossing horizontal color shifts (e.g. dark left -> bright snow right),
            # also compute per-column interpolated background from top+bottom ring strips in 3-channel LAB!
            dist = ring_dist
            if cw > 220 and ch < cw * 0.65:
                col_bg = np.zeros((cw, 3), dtype=np.float32)
                valid_cols = np.zeros(cw, dtype=bool)
                for col in range(cw):
                    rm_col = ring_mask[:, col]
                    if np.sum(rm_col) >= 4:
                        col_bg[col] = np.median(lab_crop[rm_col, col, :], axis=0)
                        valid_cols[col] = True
                if np.sum(valid_cols) >= cw * 0.5:
                    # Interpolate any missing columns smoothly
                    xs = np.arange(cw, dtype=np.float32)
                    for c_idx in range(3):
                        col_bg[:, c_idx] = np.interp(xs, xs[valid_cols], col_bg[valid_cols, c_idx])
                    # Smooth horizontally to ignore single-pixel speckles
                    col_bg_sm = cv2.GaussianBlur(col_bg[None, :, :], (31, 1), 8.0)[0]
                    col_dist = np.linalg.norm(lab_crop - col_bg_sm[None, :, :], axis=-1)
                    # Take minimum of global multi-cluster ring distance and local column-strip distance
                    dist = np.minimum(ring_dist, col_dist)
                    ring_noise = float(np.percentile(dist[ring_mask], 88))

            inner_bool = inner_mask > 0
            inner_dists = dist[inner_bool]
            if inner_dists.size < 8:
                continue

            # Otsu threshold in full 3-channel LAB distance space
            d_hi = max(float(np.percentile(inner_dists, 98.5)), self.min_delta_e * 1.5)
            d_u8 = np.clip((dist / max(d_hi, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
            otsu_t, _ = cv2.threshold(d_u8[inner_bool], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh_val = max(float(otsu_t) / 255.0 * d_hi, ring_noise * 1.12, self.min_delta_e)

            lo_ramp = max(ring_noise * 0.80, thresh_val * 0.55)
            hi_ramp = max(lo_ramp + 5.0, thresh_val * 1.15)
            soft = np.clip((dist - lo_ramp) / (hi_ramp - lo_ramp), 0.0, 1.0)
            soft = np.where(inner_bool, soft, 0.0).astype(np.float32)

            # Low-contrast rescue (thin credits or subtle watermark-style lettering)
            stroke_frac = float(np.mean(soft[inner_bool] > 0.35))
            if stroke_frac < 0.03:
                p68 = float(np.percentile(inner_dists, 68))
                p96 = max(p68 + 4.0, float(np.percentile(inner_dists, 96)))
                soft = np.clip((dist - p68) / (p96 - p68), 0.0, 1.0)
                soft = np.where(inner_bool, soft, 0.0).astype(np.float32)

            # Edge-preserving guided filter (radius=1 for thin credits, radius=2 for large titles)
            g_rad = 1 if box_h < 42 else 2
            refined = _guided_filter_1ch(gray_full[y0:y1, x0:x1], soft, radius=g_rad, eps=5e-4)
            edge_soft = cv2.GaussianBlur(inner_mask.astype(np.float32) / 255.0, (5, 5), 1.0)
            refined = np.clip(refined * edge_soft, 0.0, 1.0)

            alpha_full[y0:y1, x0:x1] = np.maximum(alpha_full[y0:y1, x0:x1], refined)
            boxes_used += 1

        alpha_full = np.where(alpha_full < 0.10, 0.0, alpha_full).astype(np.float32)
        return AlphaMatteResult(
            alpha=alpha_full,
            foreground_rgb=image_rgb.copy(),
            metadata={
                "method": "lab3_multicluster_colstrip_guided",
                "boxes_processed": boxes_used,
                "stroke_coverage": round(float(np.mean(alpha_full > 0.25)), 5),
            },
        )

    def matte(self, image_rgb: np.ndarray, text_region_mask: np.ndarray) -> AlphaMatteResult:
        contours, _ = cv2.findContours(
            (text_region_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = [
            {"polygon": c.reshape((-1, 2)).tolist(), "protected": True}
            for c in contours
            if len(c) >= 3
        ]
        return self.matte_from_boxes(image_rgb, boxes)
