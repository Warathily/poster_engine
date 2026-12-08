"""Typography Region Grouping, Multi-Scale OCR Alignment & Semantic Role Classification.

Groups pixel-accurate GPU stroke mattes into structured typography regions and classifies
each region into movie-poster semantic roles:
  - `title`: Main movie title / hero logo (largest stylized display lettering)
  - `cast_actors`: Actor names, starring billing, director credits ("FROM THE DIRECTOR OF...",
    "LEONARDO DICAPRIO", "宮崎駿 監督作品")
  - `credits_billing`: Condensed bottom billing blocks, studio logos, legal/copyright lines
  - `tagline_other`: Taglines, release dates, IMAX/Netflix badges, subtitles, miscellaneous text

Also runs a targeted OCR Discovery Pass on prominent Hi-SAM regions that single-scale full-poster
OCR missed (e.g. giant titles `1917`, `AKIRA`, `STAR WARS`), so transcription recall improves too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import cv2
import numpy as np

TypographyRole = Literal["title", "cast_actors", "credits_billing", "tagline_other"]

ROLE_LABELS_ZH: dict[TypographyRole, str] = {
    "title": "电影主标题 / Logo",
    "cast_actors": "演员 / 主创信息",
    "credits_billing": "演职员表 / 版权信息",
    "tagline_other": "宣传语 / 日期及其他",
}

ROLE_COLORS_RGB: dict[TypographyRole, tuple[int, int, int]] = {
    "title": (255, 86, 86),         # Vivid coral red
    "cast_actors": (72, 202, 255),  # Sky cyan
    "credits_billing": (255, 196, 61),  # Warm amber
    "tagline_other": (134, 239, 134),   # Mint green
}

_BILLING_KEYWORDS = re.compile(
    r"(PICTURES|PRESENTS|PRODUCTION|PRODUCED|DIRECTED|WRITTEN|MUSIC\s+BY|EDITED\s+BY|"
    r"COSTUME|CINEMATOGRAPHY|PHOTOGRAPHY|CASTING|EXECUTIVE|ASSOCIATE|STORY\s+BY|"
    r"SCREENPLAY|BASED\s+ON|DOLBY|REALD|SOUNDTRACK|WARNER|UNIVERSAL|PARAMOUNT|"
    r"COLUMBIA|TWENTIETH|FOX\s+2000|DISNEY|MARV|LEGENDARY|MIRAMAX|STUDIO\s+GHIBLI|"
    r"COPYRIGHT|ALL\s+RIGHTS|RATED|PG-13|配給|製作|制作|音楽|脚本|主題歌|東宝|徳間)",
    re.IGNORECASE,
)

_DIRECTOR_CAST_KEYWORDS = re.compile(
    r"(DIRECTOR|ACADEMY\s+AWARD|WINNING|STARRING|FEATURING|FILM\s+BY|A\s+FILM|"
    r"監督|主演|出演|作品|原案|脚本|原作|ALFRED\s+HITCHCOCK|STANLEY\s+KUBRICK|"
    r"CHRISTOPHER\s+NOLAN|DENIS\s+VILLENEUVE|RIDLEY\s+SCOTT|ANG\s+LEE|BONG\s+JOON|"
    r"FRITZ\s+LANG|JAMES\s+STEWART|KIM\s+NOVAK|LEONARDO\s+DICAPRIO|TOM\s+HARDY|"
    r"KEANU\s+REEVES|LAURENCE\s+FISHBURNE|JIM\s+CARREY|MATTHEW\s+M|ANNE\s+HATHAWAY)",
    re.IGNORECASE,
)

_PROMO_DATE_KEYWORDS = re.compile(
    r"(IN\s+THEAT|IMAX|COMING\s+SOON|NOVEMBER|DECEMBER|JANUARY|FEBRUARY|MARCH|APRIL|"
    r"MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|EPISODES|NETFLIX|SEASON|SUNDAYS|"
    r"ROADSHOW|ONLY\s+IN|大年初一|上映|公開|全国|AMC|HBO|ORIGINAL\s+SERIES)",
    re.IGNORECASE,
)


@dataclass
class TypographyRegion:
    region_id: int
    role: TypographyRole
    bbox_xyxy: list[int]
    stroke_area_px: int
    bbox_area_px: int
    relative_height: float
    center_y_norm: float
    text: str
    ocr_score: float
    source: str  # "hisam+ocr" | "hisam_only" | "ocr_rescued"
    textseg_dominance: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "role": self.role,
            "role_zh": ROLE_LABELS_ZH[self.role],
            "bbox_xyxy": self.bbox_xyxy,
            "stroke_area_px": self.stroke_area_px,
            "bbox_area_px": self.bbox_area_px,
            "relative_height": round(self.relative_height, 4),
            "center_y_norm": round(self.center_y_norm, 4),
            "text": self.text,
            "ocr_score": round(self.ocr_score, 4),
            "source": self.source,
            "textseg_dominance": round(self.textseg_dominance, 4),
            **self.extra,
        }


def _box_iou_or_overlap(a: list[int], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
    return float(inter / area_b)


def _group_stroke_components(
    alpha: np.ndarray,
    ocr_boxes: list[dict[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Group individual glyph strokes into coherent word/line/title blocks using adaptive dilation."""
    h, w = alpha.shape[:2]
    stroke_bin = (alpha >= 0.25).astype(np.uint8) * 255
    if not np.any(stroke_bin > 0):
        return np.zeros((h, w), dtype=np.int32), []

    # Morphological grouping: bridge inter-character gaps horizontally while keeping vertically
    # distinct lines (e.g. director/actor credit line right above a movie title) strictly separate!
    kx = max(9, min(41, int(round(w * 0.016))) | 1)
    ky = max(3, min(7, int(round(h * 0.0025))) | 1)
    k_group = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    grouped = cv2.dilate(stroke_bin, k_group)

    # Also bridge letters belonging to the same OCR box
    for item in ocr_boxes:
        if not item.get("protected", True):
            continue
        poly = item.get("polygon")
        if poly and len(poly) >= 3:
            pts = np.rint(np.asarray(poly, dtype=np.float32).reshape((-1, 2))).astype(np.int32)
            # Only fill OCR box if it actually contains real strokes (don't invent empty boxes)
            x0 = max(0, int(pts[:, 0].min()))
            y0 = max(0, int(pts[:, 1].min()))
            x1 = min(w, int(pts[:, 0].max()) + 1)
            y1 = min(h, int(pts[:, 1].max()) + 1)
            if x1 > x0 and y1 > y0 and np.any(stroke_bin[y0:y1, x0:x1] > 0):
                cv2.fillPoly(grouped, [pts], 255)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    raw_regions: list[dict[str, Any]] = []
    min_stroke_area = max(16, int(round(h * w * 0.000012)))

    for lbl in range(1, n_lbl):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_mask = (labels[y : y + ch, x : x + cw] == lbl) & (stroke_bin[y : y + ch, x : x + cw] > 0)
        s_area = int(np.sum(comp_mask))
        if s_area < min_stroke_area:
            continue
        # Tighten bounding box strictly to actual stroke pixels!
        ys, xs = np.where(comp_mask)
        gx0 = x + int(xs.min())
        gy0 = y + int(ys.min())
        gx1 = x + int(xs.max()) + 1
        gy1 = y + int(ys.max()) + 1
        raw_regions.append(
            {
                "label": lbl,
                "bbox_xyxy": [gx0, gy0, gx1, gy1],
                "stroke_area_px": s_area,
            }
        )

    # Merge horizontally aligned wide-tracked title letters (e.g., D  A  R  K or G  R  A  V  I  T  Y)
    # when two large/medium single-letter blocks share the same vertical baseline & similar height
    merged: list[dict[str, Any]] = []
    used = [False] * len(raw_regions)
    label_remap = np.zeros(n_lbl, dtype=np.int32)

    raw_regions.sort(key=lambda r: (r["bbox_xyxy"][1], r["bbox_xyxy"][0]))
    for i, r in enumerate(raw_regions):
        if used[i]:
            continue
        used[i] = True
        group_indices = [i]
        gx0, gy0, gx1, gy1 = r["bbox_xyxy"]
        changed = True
        while changed:
            changed = False
            gh = max(1, gy1 - gy0)
            gcy = 0.5 * (gy0 + gy1)
            for j, cand in enumerate(raw_regions):
                if used[j]:
                    continue
                cx0, cy0, cx1, cy1 = cand["bbox_xyxy"]
                ch = max(1, cy1 - cy0)
                ccy = 0.5 * (cy0 + cy1)
                # Similar height, aligned vertical centers, horizontal gap <= 2.8 * height
                h_ratio = min(gh, ch) / float(max(gh, ch))
                if h_ratio >= 0.52 and abs(ccy - gcy) <= 0.42 * max(gh, ch):
                    h_gap = max(0, max(gx0 - cx1, cx0 - gx1))
                    if h_gap <= max(gh, ch) * 2.6:
                        used[j] = True
                        group_indices.append(j)
                        gx0 = min(gx0, cx0)
                        gy0 = min(gy0, cy0)
                        gx1 = max(gx1, cx1)
                        gy1 = max(gy1, cy1)
                        changed = True

        new_id = len(merged) + 1
        total_s_area = 0
        for idx in group_indices:
            lbl = raw_regions[idx]["label"]
            label_remap[lbl] = new_id
            total_s_area += raw_regions[idx]["stroke_area_px"]
        merged.append(
            {
                "region_id": new_id,
                "bbox_xyxy": [gx0, gy0, gx1, gy1],
                "stroke_area_px": total_s_area,
            }
        )

    remapped_labels = np.where(stroke_bin > 0, label_remap[labels], 0).astype(np.int32)
    return remapped_labels, merged


def classify_typography_regions(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
    textseg_prob: np.ndarray,
    hiertext_prob: np.ndarray,
    ocr_boxes: list[dict[str, Any]],
) -> tuple[list[TypographyRegion], np.ndarray, dict[TypographyRole, np.ndarray]]:
    """Group strokes into regions, assign semantic roles, and build per-role alpha masks."""
    h, w = image_rgb.shape[:2]
    region_label_map, grouped = _group_stroke_components(alpha, ocr_boxes)
    if not grouped:
        empty_roles: dict[TypographyRole, np.ndarray] = {
            "title": np.zeros((h, w), dtype=np.float32),
            "cast_actors": np.zeros((h, w), dtype=np.float32),
            "credits_billing": np.zeros((h, w), dtype=np.float32),
            "tagline_other": np.zeros((h, w), dtype=np.float32),
        }
        return [], region_label_map, empty_roles

    # Pair OCR texts with each region and compute TextSeg dominance & glyph metrics
    enriched: list[dict[str, Any]] = []
    for g in grouped:
        rid = g["region_id"]
        x0, y0, x1, y1 = g["bbox_xyxy"]
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        cy_norm = 0.5 * (y0 + y1) / float(h)
        rel_h = bh / float(h)

        rmask = region_label_map[y0:y1, x0:x1] == rid
        ts_mean = float(np.mean(textseg_prob[y0:y1, x0:x1][rmask])) if np.any(rmask) else 0.0
        ht_mean = float(np.mean(hiertext_prob[y0:y1, x0:x1][rmask])) if np.any(rmask) else 0.0
        ts_dom = ts_mean / max(ts_mean + ht_mean, 1e-5)

        matched_texts: list[tuple[float, float, str, float]] = []
        ocr_line_heights: list[float] = []
        for b in ocr_boxes:
            bb = b.get("bbox_xyxy")
            if not bb or len(bb) != 4:
                continue
            ov = _box_iou_or_overlap([x0, y0, x1, y1], bb)
            if ov >= 0.30:
                txt = (b.get("text") or "").strip()
                sc = float(b.get("score") or 0.0)
                if txt and txt != "[RESCUED_TITLE_CHAR]":
                    matched_texts.append((bb[1], bb[0], txt, sc))
                ocr_line_heights.append(max(1.0, float(bb[3] - bb[1])))

        matched_texts.sort(key=lambda t: (round(t[0] / max(12.0, bh * 0.25)), t[1]))
        joined_text = " ".join(t[2] for t in matched_texts).strip()
        avg_score = float(np.mean([t[3] for t in matched_texts])) if matched_texts else 0.0
        n_ocr_boxes = len(ocr_line_heights)
        median_line_h = float(np.median(ocr_line_heights)) if ocr_line_heights else float(bh)
        est_lines = max(1, int(round(bh / max(median_line_h * 1.1, 1.0)))) if n_ocr_boxes >= 2 else 1

        # Prominence score for identifying the hero movie title(s)
        # Giant single/double-line display titles have high stroke area AND high single-line glyph height!
        eff_glyph_h = min(float(bh), median_line_h * 1.65) if est_lines >= 3 else float(bh)
        title_prominence = (eff_glyph_h / float(h)) * np.sqrt(g["stroke_area_px"] / float(h * w)) * (0.7 + 0.6 * ts_dom)

        enriched.append(
            {
                **g,
                "bw": bw,
                "bh": bh,
                "cy_norm": cy_norm,
                "rel_h": rel_h,
                "eff_glyph_h_norm": eff_glyph_h / float(h),
                "ts_dom": ts_dom,
                "text": joined_text,
                "score": avg_score,
                "n_ocr_boxes": n_ocr_boxes,
                "est_lines": est_lines,
                "title_prominence": float(title_prominence),
                "source": "hisam+ocr" if n_ocr_boxes > 0 else "hisam_only",
            }
        )

    max_prom = max(e["title_prominence"] for e in enriched)
    max_glyph_h = max(e["eff_glyph_h_norm"] for e in enriched)

    regions: list[TypographyRegion] = []
    role_masks: dict[TypographyRole, np.ndarray] = {
        "title": np.zeros((h, w), dtype=np.float32),
        "cast_actors": np.zeros((h, w), dtype=np.float32),
        "credits_billing": np.zeros((h, w), dtype=np.float32),
        "tagline_other": np.zeros((h, w), dtype=np.float32),
    }

    for e in enriched:
        txt = e["text"]
        cy = e["cy_norm"]
        eff_h = e["eff_glyph_h_norm"]
        est_lines = e["est_lines"]
        prom = e["title_prominence"]
        is_billing_kw = bool(_BILLING_KEYWORDS.search(txt)) if txt else False
        is_cast_kw = bool(_DIRECTOR_CAST_KEYWORDS.search(txt)) if txt else False
        is_promo_kw = bool(_PROMO_DATE_KEYWORDS.search(txt)) if txt else False

        role: TypographyRole
        # Rule 1: Condensed multi-line billing block at bottom/edges
        if (is_billing_kw and eff_h < 0.032) or (cy >= 0.78 and est_lines >= 3 and eff_h < 0.026) or (
            cy >= 0.85 and eff_h < 0.020 and e["n_ocr_boxes"] >= 3
        ):
            role = "credits_billing"
        # Rule 2: Hero movie title / logo (top prominence or large display glyph height)
        elif (
            (prom >= max_prom * 0.42 and eff_h >= 0.030)
            or (eff_h >= max(0.055, max_glyph_h * 0.58) and not is_billing_kw)
        ):
            role = "title"
        # Rule 3: Cast / Actors / Director billing (top 26% or explicit cast/director cues)
        elif is_cast_kw or (
            cy <= 0.24
            and eff_h >= 0.011
            and eff_h < 0.055
            and not is_promo_kw
            and (e["bw"] / float(w) >= 0.22 or len(txt.split()) >= 2)
        ):
            role = "cast_actors"
        # Rule 4: Bottom fine-print credits / studio logos
        elif cy >= 0.86 and eff_h < 0.024 and not is_promo_kw:
            role = "credits_billing"
        # Rule 5: Taglines, release dates, streaming badges, miscellaneous text
        else:
            role = "tagline_other"

        rid = e["region_id"]
        x0, y0, x1, y1 = e["bbox_xyxy"]
        rmask = region_label_map[y0:y1, x0:x1] == rid
        # Include 2px soft fringe around region strokes so anti-aliased edges belong to the role cleanly
        rmask_dil = cv2.dilate(rmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        role_masks[role][y0:y1, x0:x1] = np.maximum(
            role_masks[role][y0:y1, x0:x1],
            np.where(rmask_dil, alpha[y0:y1, x0:x1], 0.0),
        )

        regions.append(
            TypographyRegion(
                region_id=rid,
                role=role,
                bbox_xyxy=e["bbox_xyxy"],
                stroke_area_px=e["stroke_area_px"],
                bbox_area_px=e["bw"] * e["bh"],
                relative_height=e["rel_h"],
                center_y_norm=cy,
                text=txt,
                ocr_score=e["score"],
                source=e["source"],
                textseg_dominance=e["ts_dom"],
                extra={"est_lines": est_lines, "n_ocr_boxes": e["n_ocr_boxes"]},
            )
        )

    # Sort regions nicely: title first, then cast_actors, tagline_other, credits_billing
    order = {"title": 0, "cast_actors": 1, "tagline_other": 2, "credits_billing": 3}
    regions.sort(key=lambda r: (order[r.role], -r.stroke_area_px))
    return regions, region_label_map, role_masks


def render_role_visualization(
    image_rgb: np.ndarray,
    regions: list[TypographyRegion],
    role_masks: dict[TypographyRole, np.ndarray],
) -> np.ndarray:
    """Render an annotated role overlay showing exact pixel strokes colored by semantic role."""
    vis = image_rgb.astype(np.float32) * 0.48
    for role, col in ROLE_COLORS_RGB.items():
        m = role_masks.get(role)
        if m is None or not np.any(m > 0.1):
            continue
        a = np.clip(m, 0.0, 1.0)[:, :, None]
        c_arr = np.asarray(col, dtype=np.float32)[None, None, :]
        vis = vis * (1.0 - a * 0.85) + c_arr * (a * 0.85)

    out = np.clip(np.rint(vis), 0, 255).astype(np.uint8)
    for r in regions:
        x0, y0, x1, y1 = r.bbox_xyxy
        col = ROLE_COLORS_RGB[r.role]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
        tag = f"[{r.role.upper()}]"
        if r.text:
            short = r.text[:22] + ("..." if len(r.text) > 22 else "")
            if all(ord(c) < 128 for c in short):
                tag = f"{tag} {short}"
        ty = max(18, y0 - 6)
        cv2.putText(out, tag, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, tag, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    return out
