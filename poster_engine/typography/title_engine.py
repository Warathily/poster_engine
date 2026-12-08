"""Movie-name-only extraction with semantic localization and local stroke matting."""

from __future__ import annotations

import time
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from poster_engine.io_utils import compute_sha256, read_image_rgb, write_image_rgb, write_image_rgba, write_json
from poster_engine.typography.hisam_backend import HiSAMTextSegmenter, _cosine_window_2d
from poster_engine.typography.matting_refiner import (
    bleed_foreground_colors_distance_transform, composite_rgba_on_backdrop,
)
from poster_engine.typography.title_locator import MovieTitleLocator, TitleRegion
from poster_engine.config import OCRConfig
from poster_engine.ocr import PosterOCREngine
from poster_engine.typography.classifier import _BILLING_KEYWORDS, _DIRECTOR_CAST_KEYWORDS, _PROMO_DATE_KEYWORDS
from poster_engine.typography.title_matting import TitleBoundaryMatter, MATTE_MODEL, MATTE_REVISION


@dataclass(frozen=True)
class TitleProfile:
    name: str = "rtx3060_6gb_title_v1"
    device: str = "cuda"
    precision: str = "float16"
    tile_size: int = 1024
    tile_overlap: int = 192
    max_tiles: int = 12
    boundary_radius: int = 2


@dataclass
class TitleExtraction:
    regions: list[TitleRegion]
    layers: dict[str, np.ndarray]
    overlay: np.ndarray
    report: dict[str, Any]


def restore_flat_ink_support(rgb: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Recover connected flat-color strokes lost by local segmentation.

    Enabled only with a compact foreground color distribution and strong color
    separation from the background. Textured/metallic logos use the model mask.
    No closing/filling is used, so holes inside glyphs remain background.
    """
    seeds = probability >= 0.8
    background = probability <= 0.1
    if np.count_nonzero(seeds) < 16 or np.count_nonzero(background) < 16:
        return probability
    colors = rgb[seeds].astype(np.float32)
    if np.max(np.percentile(colors, 90, axis=0)-np.percentile(colors, 10, axis=0)) > 30:
        return probability
    ink = np.median(colors, axis=0)
    backdrop = np.median(rgb[background].astype(np.float32), axis=0)
    if np.linalg.norm(ink-backdrop) < 120:
        return probability
    color_mask = (np.linalg.norm(rgb.astype(np.float32)-ink, axis=2) <= 30).astype(np.uint8)
    count, labels = cv2.connectedComponents(color_mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[seeds & (color_mask > 0)])] = True
    keep[0] = False
    result = probability.copy()
    result[keep[labels]] = 1.0
    return result


def matte_title_crop(rgb: np.ndarray, probability: np.ndarray, radius: int = 2,
                     edge_alpha: np.ndarray | None = None) -> np.ndarray:
    """Separate stroke support from edge opacity; retain original RGB in solid cores.

    Only a narrow unknown band uses local foreground/background color projection.
    The inferred background is not exported or treated as scene reconstruction.
    """
    probability = restore_flat_ink_support(rgb, probability)
    support = (probability >= 0.5).astype(np.uint8)
    if not np.any(support):
        raise ValueError("已定位标题区域内未找到笔画，停止导出")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    inside = cv2.erode(support, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    outside = cv2.dilate(support, kernel) == 0
    unknown = (~inside) & (~outside)
    # Thin strokes need seeds as well; opaque seeds are selected by segmentation,
    # not by turning all network confidence values into fractional alpha.
    seeds = inside | ((probability >= 0.9) & (support > 0))
    if not np.any(seeds):
        seeds = support > 0
    foreground = bleed_foreground_colors_distance_transform(rgb, seeds, max(rgb.shape[:2]))
    hole = (~outside).astype(np.uint8) * 255
    background = cv2.inpaint(rgb, hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    image = rgb.astype(np.float32)
    delta = foreground - background
    denom = np.sum(delta * delta, axis=2)
    projected = np.sum((image - background) * delta, axis=2) / np.maximum(denom, 1.0)
    alpha = np.where(inside, 1.0, np.where(unknown, np.clip(projected, 0, 1), 0)).astype(np.float32)
    # Where colors are indistinguishable, color projection has no evidence.
    # Use binary stroke membership rather than amplify division noise.
    alpha = np.where(unknown & (denom < 64), support, alpha).astype(np.float32)
    alpha[seeds] = 1.0
    if edge_alpha is not None:
        alpha = np.clip(edge_alpha,0,1).astype(np.float32).copy()
        alpha[inside] = 1.0
    alpha[alpha < 1 / 255] = 0
    a = alpha[:, :, None]
    recovered = np.clip((image - (1 - a) * background) / np.maximum(a, 0.05), 0, 255)
    foreground = np.where((alpha >= 0.98)[:, :, None], image, recovered)
    # Bleed only fully transparent pixels. Never overwrite an existing soft edge.
    bled = bleed_foreground_colors_distance_transform(foreground, alpha > 0, 8)
    return np.concatenate([np.rint(bled).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)[:, :, None]], axis=2)


class MovieTitleEngine:
    def __init__(self) -> None:
        self.profile = TitleProfile()
        self.locator = MovieTitleLocator()
        self.segmenter = HiSAMTextSegmenter(device="cuda", auto_unload=False)
        self.ocr = PosterOCREngine()

    def _align_regions(self, rgb, regions):
        """OCR refines semantic boxes and removes nearby credit lines, not roles.

        Natural-language transcription matching is explicitly whitespace and
        punctuation insensitive. JSON keys and identifiers are never inferred.
        """
        normalize = lambda text: "".join(c for c in text.casefold() if c.isalnum())
        h, w = rgb.shape[:2]
        aligned, exclusions, evidence = [], [], []
        for region in regions:
            x0, y0, x1, y1 = region.bbox_xyxy
            pad = max(16, round((y1 - y0) * 0.35))
            cx0, cy0, cx1, cy1 = max(0, x0-pad), max(0, y0-pad), min(w, x1+pad), min(h, y1+pad)
            crop = rgb[cy0:cy1, cx0:cx1]
            # Limit detector aspect ratio without changing the source coordinate frame.
            ch, cw = crop.shape[:2]
            canvas = cv2.copyMakeBorder(crop, 0, max(0, cw//3-ch), 0, max(0, ch//3-cw), cv2.BORDER_REPLICATE)
            ocr = self.ocr.analyze(canvas, OCRConfig(max_input_side=960, det_limit_side_len=640,
                                                   enable_title_band_rescue=False))
            if ocr.error:
                raise RuntimeError(ocr.error)
            target = normalize(region.text)
            matches, rejected = [], []
            covered_text = np.zeros(len(target), dtype=bool)
            rows = []
            for item in ocr.boxes:
                bx0, by0, bx1, by1 = item["bbox_xyxy"]
                if bx0 >= cw or by0 >= ch or not item["recognition_ok"]:
                    continue
                box = (max(cx0, round(bx0+cx0)-2), max(cy0, round(by0+cy0)-2),
                       min(cx1, round(bx1+cx0)+2), min(cy1, round(by1+cy0)+2))
                text = normalize(item["text"])
                belongs = len(text) >= (4 if region.role == "subtitle" else 2) and text in target
                if belongs:
                    offset = target.index(text)
                    covered_text[offset:offset+len(text)] = True
                # Stylized logo transcription is often wrong even when the box
                # is correct. Never erase logo pixels merely because OCR disagrees.
                center_x, center_y = (box[0]+box[2])/2, (box[1]+box[3])/2
                inside_logo = x0 <= center_x < x1 and y0 <= center_y < y1
                non_title_label = any(pattern.search(item["text"]) for pattern in
                                      (_BILLING_KEYWORDS, _DIRECTOR_CAST_KEYWORDS, _PROMO_DATE_KEYWORDS))
                exclude = not belongs and (region.role == "subtitle" or not inside_logo or non_title_label)
                rows.append({"text": item["text"], "bbox_xyxy": box,
                             "matches_title_text": belongs, "excluded": exclude})
                if belongs:
                    matches.append(box)
                elif exclude:
                    rejected.append(box)
            if region.role == "subtitle":
                # A broad visual-language box often includes the first billing
                # line. Require actual OCR evidence for the visible subtitle.
                if not matches or float(np.mean(covered_text)) < 0.4:
                    raise ValueError(f"副标题未获得局部文字核验：{region.text}；OCR 明细：{json.dumps(rows, ensure_ascii=False)}")
                # Tracked display fonts may split ENDGAME into an unreadable
                # END and readable GAME. Extend only along the verified subtitle
                # baseline inside its semantic box, never to a lower billing line.
                anchor_y = np.mean([(b[1]+b[3])/2 for b in matches])
                anchor_h = np.median([b[3]-b[1] for b in matches])
                retained = []
                for row in rows:
                    b = row["bbox_xyxy"]
                    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                    same_line = (x0 <= cx < x1 and y0 <= cy < y1
                                 and abs(cy-anchor_y) <= anchor_h*0.35
                                 and 0.5 <= (b[3]-b[1])/max(1,anchor_h) <= 1.6)
                    if row["excluded"] and same_line:
                        matches.append(b)
                        row["excluded"] = False
                        row["supported_by_subtitle_baseline"] = True
                    elif row["excluded"]:
                        retained.append(b)
                rejected = retained
                box = (min(b[0] for b in matches), min(b[1] for b in matches),
                       max(b[2] for b in matches), max(b[3] for b in matches))
            else:
                # Keep logo flourishes beyond approximate semantic boundaries.
                margin = max(8, round((y1-y0) * 0.15))
                box = (max(0,x0-margin), max(0,y0-margin), min(w,x1+margin), min(h,y1+margin))
            aligned.append(TitleRegion(region.role, region.text, box))
            exclusions.append(rejected)
            evidence.append({"role": region.role, "local_ocr": rows})
        return aligned, exclusions, evidence

    def _local_probability(self, rgb: np.ndarray, role: str, budget: int) -> tuple[np.ndarray, int]:
        specialist = "textseg" if role == "title" else "hiertext"
        logits = self.segmenter._infer_single_crop_logits(rgb, specialist)
        if role == "title":
            # HierText can retain thin outlines omitted by the display-font
            # specialist. Both see only the semantically located title crop.
            logits = np.maximum(logits, self.segmenter._infer_single_crop_logits(rgb, "hiertext"))
        h, w = rgb.shape[:2]
        # Local crops already replace whole-poster inference. Only oversized
        # crops need native-resolution sliding windows, always sequential.
        if max(h, w) <= self.profile.tile_size * 1.5:
            return self.segmenter._sigmoid_np(logits), 0
        if budget <= 0:
            raise ValueError("标题高清分块预算已耗尽，未降级为低分辨率输出")
        size = self.profile.tile_size
        stride = size - self.profile.tile_overlap
        xs = list(range(0, max(1, w - size + 1), stride))
        ys = list(range(0, max(1, h - size + 1), stride))
        if xs[-1] != max(0, w - size):
            xs.append(max(0, w - size))
        if ys[-1] != max(0, h - size):
            ys.append(max(0, h - size))
        boxes = [(x, y, min(w, x + size), min(h, y + size)) for y in ys for x in xs]
        if len(boxes) > budget:
            raise ValueError("标题高清分块超过固定显存流程上限，未输出不完整标题")
        acc = np.zeros((h, w), np.float32)
        weight = np.zeros_like(acc)
        for x0, y0, x1, y1 in boxes:
            tile_logits = self.segmenter._infer_single_crop_logits(rgb[y0:y1, x0:x1], specialist)
            if role == "title":
                tile_logits = np.maximum(tile_logits, self.segmenter._infer_single_crop_logits(
                    rgb[y0:y1, x0:x1], "hiertext"))
            window = _cosine_window_2d(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += tile_logits * window
            weight[y0:y1, x0:x1] += window
        # Replace coarse masks where native detail is available; do not union
        # broad global halos back into sharp local contours.
        logits = np.where(weight > 0, acc / np.maximum(weight, 1e-6), logits)
        return self.segmenter._sigmoid_np(logits), len(boxes)

    def extract(self, rgb: np.ndarray) -> TitleExtraction:
        started = time.perf_counter()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("标题引擎要求 uint8 RGB 原图")
        if not torch.cuda.is_available():
            raise RuntimeError("固定配置要求 CUDA")
        if not self.segmenter.has_specialist("textseg") or not self.segmenter.has_specialist("hiertext") or not self.segmenter.is_available():
            raise FileNotFoundError("缺少 Hi-SAM 主干或 TextSeg/HierText 权重；不回退旧引擎")
        regions, semantic = self.locator.locate(rgb)
        regions, exclusions, alignment = self._align_regions(rgb, regions)
        h, w = rgb.shape[:2]
        patches = []
        used_tiles = 0
        try:
            torch.cuda.reset_peak_memory_stats()
            for region, rejected in zip(regions, exclusions):
                x0, y0, x1, y1 = region.bbox_xyxy
                # Supply visual context but clip extraction to the semantic box.
                pad = max(8, round((y1 - y0) * 0.3))
                cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
                crop = rgb[cy0:cy1, cx0:cx1]
                prob, count = self._local_probability(crop, region.role, self.profile.max_tiles - used_tiles)
                used_tiles += count
                probability = prob[y0-cy0:y1-cy0, x0-cx0:x1-cx0].copy()
                if region.role == "title":
                    rejected = rejected + [r.bbox_xyxy for r in regions if r.role == "subtitle"]
                for bx0, by0, bx1, by1 in rejected:
                    probability[max(0,by0-y0):max(0,min(y1,by1)-y0),
                                max(0,bx0-x0):max(0,min(x1,bx1)-x0)] = 0
                patches.append((region, probability, rejected))
            segment_peak = torch.cuda.max_memory_allocated() / 2**20
        finally:
            self.segmenter.unload()
        layers = {role: np.zeros((h, w, 4), np.uint8) for role in ("title", "subtitle")}
        matter = TitleBoundaryMatter()
        torch.cuda.reset_peak_memory_stats()
        try:
            for region, prob, rejected in patches:
                x0, y0, x1, y1 = region.bbox_xyxy
                crop = rgb[y0:y1, x0:x1]
                prob = restore_flat_ink_support(crop, prob)
                edge_alpha = matter.predict(crop, prob)
                for bx0,by0,bx1,by1 in rejected:
                    edge_alpha[max(0,by0-y0):max(0,min(y1,by1)-y0),
                               max(0,bx0-x0):max(0,min(x1,bx1)-x0)] = 0
                layers[region.role][y0:y1, x0:x1] = matte_title_crop(
                    crop, prob, self.profile.boundary_radius, edge_alpha=edge_alpha,
                )
            matte_peak = torch.cuda.max_memory_allocated()/2**20
        finally:
            matter.unload()
        # Subtitle ownership is explicit; soft fringes are not double composited.
        subtitle_pixels = layers["subtitle"][:, :, 3] > 0
        layers["title"][subtitle_pixels] = 0
        combined = layers["title"].copy()
        mask = layers["subtitle"][:, :, 3] > 0
        combined[mask] = layers["subtitle"][mask]
        layers["combined"] = combined
        overlay = rgb.copy()
        for region in regions:
            x0, y0, x1, y1 = region.bbox_xyxy
            color = (255, 86, 86) if region.role == "title" else (72, 202, 255)
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        return TitleExtraction(regions, layers, overlay, {
            "profile": asdict(self.profile), "semantic": semantic,
            "alignment": alignment,
            "matting": {"model_id": MATTE_MODEL, "revision": MATTE_REVISION,
                        "peak_vram_mb": round(matte_peak,2)},
            "segment_peak_vram_mb": round(segment_peak, 2), "tiles_evaluated": used_tiles,
            "total_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "scope": "movie_title_and_visible_subtitle_only",
            "quality_status": "automatic_output_requires_visual_inspection",
        })

    @staticmethod
    def export(out_dir: Path, source: Path, result: TitleExtraction) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for role, layer in result.layers.items():
            name = f"{role}_rgba.png"
            write_image_rgba(out_dir / name, layer)
            files[role] = name
        write_image_rgb(out_dir / "located_titles.png", result.overlay)
        for backdrop in ("white", "black", "checker_dark"):
            write_image_rgb(out_dir / f"preview_{backdrop}.png",
                            composite_rgba_on_backdrop(result.layers["combined"], backdrop))
        x0 = max(0, min(r.bbox_xyxy[0] for r in result.regions) - 12)
        y0 = max(0, min(r.bbox_xyxy[1] for r in result.regions) - 12)
        x1 = min(result.overlay.shape[1], max(r.bbox_xyxy[2] for r in result.regions) + 12)
        y1 = min(result.overlay.shape[0], max(r.bbox_xyxy[3] for r in result.regions) + 12)
        original = read_image_rgb(source)[y0:y1, x0:x1]
        panel = np.concatenate([original] + [
            composite_rgba_on_backdrop(result.layers["combined"][y0:y1, x0:x1], backdrop)
            for backdrop in ("white", "black")
        ], axis=0)
        write_image_rgb(out_dir / "title_closeup.png", panel)
        manifest = out_dir / "title_manifest.json"
        write_json(manifest, {
            "version": "1.0.0", "engine": "MovieTitleEngine",
            "source_sha256": compute_sha256(source),
            "width": result.overlay.shape[1], "height": result.overlay.shape[0],
            "alpha_semantics": "straight_alpha", "coordinate_origin": "top_left",
            "regions": [asdict(r) for r in result.regions], "files": files, **result.report,
        })
        return manifest
