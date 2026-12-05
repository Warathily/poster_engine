"""General Wide-Tracked / Spaced-Out Movie Title Band Rescue (v3 Refined).

Specifically targets display/headline lettering (height >= 2.2% of poster height) where
wide letter-spacing causes OCR to miss an isolated letter at the start/end of a title
(e.g. `D` in `D   A   R   K`, `J` in `J  I  M   C A R R E Y`, `U/E` in `D  U  N  E`)
while preventing false-positive starfield/spark rescues on tiny credit lines.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _estimate_anchor_stroke_lab(
    lab_full: np.ndarray,
    all_mask: np.ndarray,
    bbox: list[float],
) -> tuple[np.ndarray, float] | None:
    h, w = lab_full.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    bh, bw = y1 - y0, x1 - x0
    if bh < 16 or bw < 8:
        return None

    margin = max(6, min(24, int(round(bh * 0.22))))
    rx0, ry0 = max(0, x0 - margin), max(0, y0 - margin)
    rx1, ry1 = min(w, x1 + margin + 1), min(h, y1 + margin + 1)

    crop = lab_full[ry0:ry1, rx0:rx1]
    inner = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
    inner[y0 - ry0 : y1 - ry0 + 1, x0 - rx0 : x1 - rx0 + 1] = True
    other = all_mask[ry0:ry1, rx0:rx1] > 0
    ring = (~inner) & (~other)
    if np.sum(ring) < 12:
        ring = ~inner
    if np.sum(ring) < 8:
        return None

    bg_med = np.median(crop[ring], axis=0)
    dist = np.linalg.norm(crop - bg_med[None, None, :], axis=-1)
    inner_d = dist[inner]
    # Use top 3% highest-contrast pixels (p97) so ultra-thin wide-tracked letters (e.g. DARK's `A R`)
    # sample pure ink pixels without background forest/sky pollution!
    p97 = float(np.percentile(inner_d, 97))
    if p97 < 20.0:
        return None

    stroke_px = crop[inner & (dist >= p97)]
    if stroke_px.shape[0] < 6:
        return None
    return np.median(stroke_px, axis=0).astype(np.float32), p97


def rescue_spaced_title_letters(
    image_rgb: np.ndarray,
    boxes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Scan horizontal display-title bands to rescue isolated missed letters of the same title."""
    if not boxes:
        return boxes, 0

    h, w = image_rgb.shape[:2]
    lab_full = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    all_mask = np.zeros((h, w), dtype=np.uint8)
    for b in boxes:
        poly = b.get("polygon")
        if poly and len(poly) >= 3:
            pts = np.rint(np.asarray(poly, dtype=np.float32).reshape((-1, 2))).astype(np.int32)
            cv2.fillPoly(all_mask, [pts], 255)

    # Display/headline anchor threshold: >= 2.2% of poster height (skips tiny billing blocks/sparks!)
    min_anchor_h = max(24.0, h * 0.022)
    max_anchor_h = h * 0.25

    anchors: list[dict[str, Any]] = []
    for b in boxes:
        bbox = b.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = bbox
        bh = y1 - y0
        bw = x1 - x0
        if bh < min_anchor_h or bh > max_anchor_h or bw < bh * 0.22:
            continue
        text_clean = (b.get("text") or "").strip()
        if not b.get("recognition_ok", False) and len(text_clean) > 2:
            continue
        est = _estimate_anchor_stroke_lab(lab_full, all_mask, bbox)
        if est is None:
            continue
        stroke_lab, contrast = est
        anchors.append(
            {
                "bbox": bbox,
                "cy": 0.5 * (y0 + y1),
                "bh": bh,
                "stroke_lab": stroke_lab,
                "contrast": contrast,
                "text": text_clean,
            }
        )

    if not anchors:
        return boxes, 0

    # Group anchors into horizontal title bands (generous vertical overlap to handle tall boxes like DARK's `A R`)
    bands: list[list[dict[str, Any]]] = []
    for anc in sorted(anchors, key=lambda a: a["cy"]):
        placed = False
        for band in bands:
            b_cy = float(np.mean([a["cy"] for a in band]))
            b_bh = float(np.min([a["bh"] for a in band]))
            if abs(anc["cy"] - b_cy) <= 0.45 * max(b_bh, anc["bh"]):
                band.append(anc)
                placed = True
                break
        if not placed:
            bands.append([anc])

    rescued_boxes: list[dict[str, Any]] = []
    claimed = all_mask.copy()

    for band in bands:
        # Use the tightest single-letter/word height in the band (e.g. `K` in `D A R K`, not inflated `A R`!)
        ref_bh = float(np.min([a["bh"] for a in band]))
        b_y0 = min(a["bbox"][1] for a in band)
        b_y1 = max(a["bbox"][3] for a in band)
        b_x0 = min(a["bbox"][0] for a in band)
        b_x1 = max(a["bbox"][2] for a in band)

        # Dominant contrast & spacing check: avoid rescuing background texture next to
        # low-contrast or tightly-spaced single-box words (e.g. "TO LIFE" next to stone statues)
        band_contrast = float(np.median([a["contrast"] for a in band]))
        if band_contrast < 30.0:
            continue

        # Horizontal reach across the title row:
        # - Multi-box title rows (e.g. `A R` + `K` in `D A R K`, `IM` + `CARREY`) use wide reach.
        # - Single tightly-spaced multi-letter words only check immediately adjacent letters.
        if len(band) >= 2:
            reach = max(int(round(ref_bh * 4.5)), int(round(w * 0.28)))
        else:
            a0 = band[0]
            a_bw = a0["bbox"][2] - a0["bbox"][0]
            n_ch = max(1, len(a0["text"].replace(" ", "")))
            avg_char_stride = a_bw / float(n_ch)
            if n_ch >= 4 and avg_char_stride < 1.15 * a0["bh"]:
                reach = int(round(ref_bh * 1.05))
            else:
                reach = int(round(ref_bh * 3.0))

        sy0 = max(0, int(np.floor(b_y0 - 0.15 * ref_bh)))
        sy1 = min(h, int(np.ceil(b_y1 + 0.15 * ref_bh)))
        sx0 = max(0, int(np.floor(b_x0 - reach)))
        sx1 = min(w, int(np.ceil(b_x1 + reach)))
        if sy1 - sy0 < 16 or sx1 - sx0 < 16:
            continue

        # Dominant stroke color of tightest/highest-contrast anchors in this band
        band_stroke = np.median(np.stack([a["stroke_lab"] for a in band], axis=0), axis=0)
        band_lab = lab_full[sy0:sy1, sx0:sx1]

        d_stroke = np.linalg.norm(band_lab - band_stroke[None, None, :], axis=-1)
        k_bg = max(11, min(45, int(round(ref_bh * 0.45)) | 1))
        local_bg = cv2.GaussianBlur(band_lab, (k_bg, k_bg), sigmaX=k_bg * 0.35)
        d_local = np.linalg.norm(band_lab - local_bg, axis=-1)

        cand = (d_stroke <= 26.0) & (d_local >= 18.0) & (claimed[sy0:sy1, sx0:sx1] == 0)
        cand_u8 = cand.astype(np.uint8) * 255
        k_cl = max(3, min(7, int(round(ref_bh * 0.04)) | 1))
        cand_u8 = cv2.morphologyEx(
            cand_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))
        )

        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        for lbl in range(1, num_lbl):
            cx = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])

            # Must itself be display-letter sized and match ref_bh closely
            if ch < max(20, int(h * 0.020)):
                continue
            if not (0.55 * ref_bh <= ch <= 1.45 * ref_bh):
                continue
            if not (0.10 * ch <= cw <= 1.50 * ch):
                continue
            fill_ratio = area / float(max(1, cw * ch))
            if not (0.06 <= fill_ratio <= 0.68):
                continue

            gx0, gy0 = sx0 + cx, sy0 + cy
            gx1, gy1 = gx0 + cw, gy0 + ch
            comp_cy = 0.5 * (gy0 + gy1)

            # Must align vertically with at least one tight anchor in the band
            aligned_with_anchor = any(
                abs(comp_cy - a["cy"]) <= 0.32 * max(ch, a["bh"]) for a in band
            )
            if not aligned_with_anchor:
                continue

            min_horiz_gap = min(
                max(0.0, max(a["bbox"][0] - gx1, gx0 - a["bbox"][2])) for a in band
            )
            if min_horiz_gap > float(reach):
                continue

            # Verify strong contrast against immediate outer ring
            pad_r = max(5, int(round(ch * 0.14)))
            rx0, ry0 = max(0, gx0 - pad_r), max(0, gy0 - pad_r)
            rx1, ry1 = min(w, gx1 + pad_r), min(h, gy1 + pad_r)
            sub_lab = lab_full[ry0:ry1, rx0:rx1]
            sub_in = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
            sub_in[gy0 - ry0 : gy1 - ry0, gx0 - rx0 : gx1 - rx0] = True
            ring_px = sub_lab[~sub_in]
            if ring_px.shape[0] < 10:
                continue
            ring_bg = np.median(ring_px, axis=0)
            if float(np.linalg.norm(band_stroke - ring_bg)) < 26.0:
                continue

            # Accept rescued spaced title letter!
            pad_b = max(4, int(round(ch * 0.08)))
            px0, py0 = max(0, gx0 - pad_b), max(0, gy0 - pad_b)
            px1, py1 = min(w - 1, gx1 + pad_b), min(h - 1, gy1 + pad_b)
            poly = [[float(px0), float(py0)], [float(px1), float(py0)], [float(px1), float(py1)], [float(px0), float(py1)]]
            cv2.rectangle(claimed, (px0, py0), (px1, py1), 255, -1)

            rescued_boxes.append(
                {
                    "index": len(boxes) + len(rescued_boxes) + 1,
                    "polygon": poly,
                    "bbox_xyxy": [float(px0), float(py0), float(px1), float(py1)],
                    "area_px": round(float((px1 - px0) * (py1 - py0)), 1),
                    "text": "[RESCUED_TITLE_CHAR]",
                    "score": 0.0,
                    "detection_ok": True,
                    "recognition_ok": False,
                    "failure_stage": "rescued_spaced_title",
                    "protected": True,
                }
            )

    return boxes + rescued_boxes, len(rescued_boxes)
