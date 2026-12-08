"""General salient subject segmentation (BiRefNet_lite / depth fallback).

Extracts high-resolution foreground subject alpha mattes for both live-action and
animated movie posters, strictly unloading from GPU after inference to stay within
the RTX 3060 6 GB VRAM budget.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from poster_engine.depth.base import resolve_device
from poster_engine.extensions.interfaces import SAM2SubjectSegmenter, SubjectMaskResult


class BiRefNetSubjectSegmenter(SAM2SubjectSegmenter):
    """Salient foreground subject segmenter using ZhengPeng7/BiRefNet_lite (with depth fallback)."""

    model_id = "ZhengPeng7/BiRefNet_lite"

    def __init__(
        self,
        device: str = "auto",
        input_size: int = 1024,
        auto_unload: bool = True,
    ) -> None:
        self.device_pref = device
        self.input_size = int(input_size)
        self.auto_unload = auto_unload
        self._model = None
        self._device: Optional[torch.device] = None

    def _load(self) -> torch.device:
        target = resolve_device(self.device_pref)
        if self._model is not None and self._device == target:
            return target
        self.unload()
        from transformers import AutoModelForImageSegmentation

        model = AutoModelForImageSegmentation.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        model.eval()
        if target.type == "cuda":
            model = model.to(target)
        self._model = model
        self._device = target
        return target

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
        self._model = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _depth_fallback_alpha(
        image_rgb: np.ndarray, depth_closeness: Optional[np.ndarray]
    ) -> tuple[np.ndarray, dict]:
        h, w = image_rgb.shape[:2]
        if depth_closeness is None:
            return np.zeros((h, w), dtype=np.float32), {"backend": "empty_fallback"}
        d = np.asarray(depth_closeness, dtype=np.float32)
        if d.shape[:2] != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        # Keep top foreground salient depth region
        thresh = float(np.percentile(d, 68.0))
        lo = max(0.0, thresh - 0.06)
        hi = min(1.0, thresh + 0.06)
        alpha = np.clip((d - lo) / max(hi - lo, 1e-4), 0.0, 1.0).astype(np.float32)
        return alpha, {"backend": "depth_threshold_fallback", "threshold": round(thresh, 4)}

    def predict_alpha(
        self,
        image_rgb: np.ndarray,
        depth_closeness: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, dict]:
        """Return continuous float32 subject alpha matte (H, W) in [0, 1] and telemetry."""
        h, w = image_rgb.shape[:2]
        t0 = time.perf_counter()
        try:
            device = self._load()
            tf = transforms.Compose(
                [
                    transforms.Resize((self.input_size, self.input_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            pil_img = Image.fromarray(image_rgb, mode="RGB")
            x = tf(pil_img).unsqueeze(0).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        preds = self._model(x)
                else:
                    preds = self._model(x)
                out_t = preds[-1] if isinstance(preds, (list, tuple)) else preds
                prob = out_t.sigmoid().squeeze().float().cpu().numpy()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            else:
                peak_vram = 0.0

            alpha = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            alpha = np.clip(alpha, 0.0, 1.0)
            ms = (time.perf_counter() - t0) * 1000.0
            meta = {
                "backend": "birefnet_lite",
                "model_id": self.model_id,
                "device_used": str(device),
                "inference_time_ms": round(ms, 2),
                "peak_vram_mb": round(peak_vram, 2),
                "coverage_ratio": round(float(np.mean(alpha > 0.5)), 5),
            }
            return alpha, meta
        except Exception as exc:
            alpha, fb_meta = self._depth_fallback_alpha(image_rgb, depth_closeness)
            fb_meta["fallback_error"] = f"{type(exc).__name__}: {exc}"
            fb_meta["inference_time_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return alpha, fb_meta
        finally:
            if self.auto_unload:
                self.unload()

    def segment(
        self, image_rgb: np.ndarray, depth_closeness: np.ndarray | None = None
    ) -> SubjectMaskResult:
        alpha, meta = self.predict_alpha(image_rgb, depth_closeness)
        return SubjectMaskResult(
            instance_masks=[alpha > 0.5],
            scores=[1.0],
            metadata={**meta, "soft_alpha": alpha},
        )


@dataclass
class PersonInstance:
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    mask_prob: np.ndarray  # float32 (H, W) in [0, 1]


class PersonInstanceDetector:
    """COCO person instance detector (Mask R-CNN ResNet50-FPN v2) for subject completeness rescue.

    Runs sequentially before BiRefNet_lite (~635 MiB VRAM, <0.5s on RTX 3060) and unloads
    immediately so total VRAM stays strictly bounded.
    """

    def __init__(
        self,
        device: str = "auto",
        max_side: int = 1024,
        score_threshold: float = 0.40,
        auto_unload: bool = True,
    ) -> None:
        self.device_pref = device
        self.max_side = int(max_side)
        self.score_threshold = float(score_threshold)
        self.auto_unload = auto_unload
        self._model = None
        self._device: Optional[torch.device] = None

    def _load(self) -> torch.device:
        target = resolve_device(self.device_pref)
        if self._model is not None and self._device == target:
            return target
        self.unload()
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_V2_Weights,
            maskrcnn_resnet50_fpn_v2,
        )

        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn_v2(weights=weights).eval()
        if target.type == "cuda":
            model = model.to(target)
        self._model = model
        self._device = target
        return target

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
        self._model = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def detect_persons(self, image_rgb: np.ndarray) -> tuple[list[PersonInstance], dict[str, Any]]:
        h, w = image_rgb.shape[:2]
        t0 = time.perf_counter()
        try:
            device = self._load()
            scale = min(1.0, float(self.max_side) / float(max(h, w)))
            if scale < 1.0:
                sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
                small = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            else:
                small = image_rgb

            x = torch.from_numpy(small).permute(2, 0, 1).float().to(device) / 255.0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                out = self._model([x])[0]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            else:
                peak_mb = 0.0

            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            boxes = out["boxes"].detach().cpu().numpy() / scale
            masks = out["masks"].detach().cpu().numpy()[:, 0]

            min_area = max(400, int(round(h * w * 0.0018)))
            instances: list[PersonInstance] = []
            for lbl, sc, box, m in zip(labels, scores, boxes, masks):
                if int(lbl) != 1 or float(sc) < self.score_threshold:
                    continue
                m_full = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                if int(np.count_nonzero(m_full >= 0.45)) < min_area:
                    continue
                x0 = max(0, int(round(float(box[0]))))
                y0 = max(0, int(round(float(box[1]))))
                x1 = min(w, int(round(float(box[2]))))
                y1 = min(h, int(round(float(box[3]))))
                if x1 <= x0 or y1 <= y0:
                    continue
                instances.append(PersonInstance((x0, y0, x1, y1), float(sc), np.clip(m_full, 0.0, 1.0)))

            return instances, {
                "backend": "maskrcnn_resnet50_fpn_v2",
                "device_used": str(device),
                "persons_detected": len(instances),
                "peak_vram_mb": round(peak_mb, 2),
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return [], {
                "backend": "maskrcnn_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "persons_detected": 0,
                "peak_vram_mb": 0.0,
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            if self.auto_unload:
                self.unload()

    def detect_persons_in_regions(
        self,
        image_rgb: np.ndarray,
        regions_xyxy: list[tuple[int, int, int, int]],
        *,
        score_threshold: float = 0.25,
        pad_ratio: float = 0.25,
    ) -> tuple[list[PersonInstance], dict[str, Any]]:
        """Run zoomed local Mask R-CNN re-detection inside candidate regions missed globally."""
        h, w = image_rgb.shape[:2]
        if not regions_xyxy:
            return [], {"regions_checked": 0, "persons_found": 0, "peak_vram_mb": 0.0}

        t0 = time.perf_counter()
        peak_mb = 0.0
        found: list[PersonInstance] = []
        try:
            device = self._load()
            for rx0, ry0, rx1, ry1 in regions_xyxy:
                rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)
                px = max(32, int(round(max(rw, rh) * pad_ratio)))
                py = max(32, int(round(max(rw, rh) * pad_ratio)))
                cx0, cy0 = max(0, rx0 - px), max(0, ry0 - py)
                cx1, cy1 = min(w, rx1 + px), min(h, ry1 + py)
                crop = image_rgb[cy0:cy1, cx0:cx1]
                ch, cw = crop.shape[:2]
                if min(ch, cw) < 48:
                    continue

                scale = min(1.0, float(self.max_side) / float(max(ch, cw)))
                if scale < 1.0:
                    sw, sh = max(64, int(round(cw * scale))), max(64, int(round(ch * scale)))
                    small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
                else:
                    small = crop

                x = torch.from_numpy(small).permute(2, 0, 1).float().to(device) / 255.0
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                with torch.inference_mode():
                    out = self._model([x])[0]
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

                labels = out["labels"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
                boxes = out["boxes"].detach().cpu().numpy() / scale
                masks = out["masks"].detach().cpu().numpy()[:, 0]

                min_area = max(250, int(round(rw * rh * 0.04)))
                for lbl, sc, box, m in zip(labels, scores, boxes, masks):
                    if int(lbl) != 1 or float(sc) < float(score_threshold):
                        continue
                    bx0 = cx0 + max(0, int(round(float(box[0]))))
                    by0 = cy0 + max(0, int(round(float(box[1]))))
                    bx1 = cx0 + min(cw, int(round(float(box[2]))))
                    by1 = cy0 + min(ch, int(round(float(box[3]))))
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    # Must overlap the requested candidate region meaningfully
                    ix0, iy0 = max(bx0, rx0), max(by0, ry0)
                    ix1, iy1 = min(bx1, rx1), min(by1, ry1)
                    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                    if inter <= 0 or (float(inter) / float(max(1, rw * rh))) < 0.15:
                        continue

                    m_crop = cv2.resize(m.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)
                    if int(np.count_nonzero(m_crop >= 0.45)) < min_area:
                        continue
                    m_full = np.zeros((h, w), dtype=np.float32)
                    m_full[cy0:cy1, cx0:cx1] = np.clip(m_crop, 0.0, 1.0)
                    found.append(PersonInstance((bx0, by0, bx1, by1), float(sc), m_full))

            return found, {
                "regions_checked": len(regions_xyxy),
                "persons_found": len(found),
                "peak_vram_mb": round(peak_mb, 2),
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return [], {
                "regions_checked": len(regions_xyxy),
                "persons_found": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "peak_vram_mb": round(peak_mb, 2),
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            if self.auto_unload:
                self.unload()


def _taper_crop_alpha_borders(
    alpha_crop: np.ndarray,
    *,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    """Smoothly taper local rescue along interior crop edges so no rectangular seam appears."""
    ch, cw = alpha_crop.shape[:2]
    taper_x = max(12, min(36, int(round(cw * 0.06))))
    taper_y = max(12, min(36, int(round(ch * 0.06))))
    wx = np.ones((cw,), dtype=np.float32)
    wy = np.ones((ch,), dtype=np.float32)
    if cx0 > 0 and taper_x < cw:
        wx[:taper_x] = np.linspace(0.0, 1.0, taper_x, dtype=np.float32)
    if cx1 < canvas_w and taper_x < cw:
        wx[-taper_x:] = np.linspace(1.0, 0.0, taper_x, dtype=np.float32)
    if cy0 > 0 and taper_y < ch:
        wy[:taper_y] = np.linspace(0.0, 1.0, taper_y, dtype=np.float32)
    if cy1 < canvas_h and taper_y < ch:
        wy[-taper_y:] = np.linspace(1.0, 0.0, taper_y, dtype=np.float32)
    return (alpha_crop * (wy[:, None] * wx[None, :])).astype(np.float32)


def segment_missed_subject_regions(
    image_rgb: np.ndarray,
    subject_alpha: np.ndarray,
    regions_xyxy: list[tuple[int, int, int, int]],
    *,
    segmenter: BiRefNetSubjectSegmenter,
    pad_ratio: float = 0.28,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locally fine-segment missed candidate regions using zoomed BiRefNet (never uses raw boxes)."""
    h, w = image_rgb.shape[:2]
    merged = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0).copy()
    if not regions_xyxy:
        return merged, {"regions_checked": 0, "regions_accepted": 0, "regions_rejected": 0}

    prev_auto = segmenter.auto_unload
    segmenter.auto_unload = False
    accepted = 0
    rejected = 0
    details: list[dict[str, Any]] = []
    try:
        for rx0, ry0, rx1, ry1 in regions_xyxy:
            rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)
            px = max(32, int(round(max(rw, rh) * pad_ratio)))
            py = max(32, int(round(max(rw, rh) * pad_ratio)))
            cx0, cy0 = max(0, rx0 - px), max(0, ry0 - py)
            cx1, cy1 = min(w, rx1 + px), min(h, ry1 + py)
            crop = image_rgb[cy0:cy1, cx0:cx1]
            ch, cw = crop.shape[:2]
            if min(ch, cw) < 48:
                rejected += 1
                details.append({"region": [rx0, ry0, rx1, ry1], "status": "rejected_too_small"})
                continue

            loc_alpha, _ = segmenter.predict_alpha(crop)
            loc_bin = loc_alpha >= 0.35
            crop_cov = float(np.mean(loc_bin))
            # Check that segmentation actually landed inside the requested inner target box
            ix0, iy0 = max(0, rx0 - cx0), max(0, ry0 - cy0)
            ix1, iy1 = min(cw, rx1 - cx0), min(ch, ry1 - cy0)
            inner_mask = np.zeros((ch, cw), dtype=bool)
            inner_mask[iy0:iy1, ix0:ix1] = True
            inner_cov = float(np.mean(loc_bin[inner_mask])) if np.any(inner_mask) else 0.0

            if crop_cov < 0.03 or crop_cov > 0.90 or inner_cov < 0.08:
                rejected += 1
                details.append({
                    "region": [rx0, ry0, rx1, ry1],
                    "status": "rejected_sanity",
                    "crop_cov": round(crop_cov, 3),
                    "inner_cov": round(inner_cov, 3),
                })
                continue

            # Keep only connected components that intersect the requested target box
            num_c, labels_c = cv2.connectedComponents(loc_bin.astype(np.uint8), connectivity=8)
            touch_ids = np.unique(labels_c[inner_mask & (labels_c > 0)])
            if touch_ids.size == 0:
                rejected += 1
                details.append({"region": [rx0, ry0, rx1, ry1], "status": "rejected_no_inner_component"})
                continue

            keep = np.isin(labels_c, touch_ids)
            keep_dil = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            loc_clean = np.where(keep_dil, loc_alpha, 0.0).astype(np.float32)
            loc_clean = _taper_crop_alpha_borders(
                loc_clean, cx0=cx0, cy0=cy0, cx1=cx1, cy1=cy1, canvas_w=w, canvas_h=h
            )
            merged[cy0:cy1, cx0:cx1] = np.maximum(merged[cy0:cy1, cx0:cx1], loc_clean)
            accepted += 1
            details.append({
                "region": [rx0, ry0, rx1, ry1],
                "status": "accepted",
                "crop_cov": round(crop_cov, 3),
                "inner_cov": round(inner_cov, 3),
            })
    finally:
        segmenter.auto_unload = prev_auto

    return np.clip(merged, 0.0, 1.0).astype(np.float32), {
        "regions_checked": len(regions_xyxy),
        "regions_accepted": accepted,
        "regions_rejected": rejected,
        "details": details,
    }


def complete_subject_alpha_with_persons(
    image_rgb: np.ndarray,
    subject_alpha: np.ndarray,
    person_instances: list[PersonInstance],
    *,
    segmenter: Optional[BiRefNetSubjectSegmenter] = None,
    min_overlap: float = 0.12,
    complete_overlap: float = 0.88,
    max_local_crops: int = 4,
    forced_include_ids: Optional[set[int]] = None,
    forced_exclude_ids: Optional[set[int]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prevent decapitation / limb splitting by rescuing any partially-cut person instances.

    When a detected person overlaps `subject_alpha` partially (`min_overlap <= ov < complete_overlap`),
    OR is explicitly flagged in `forced_include_ids` (1-based indices), their intact person mask is
    unioned and (when `segmenter` is provided) zoomed local BiRefNet refines outstretched limbs.
    IDs in `forced_exclude_ids` are skipped from rescue (keeping background persons in background).
    """
    h, w = image_rgb.shape[:2]
    merged = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0).copy()
    if not person_instances:
        return merged, {"persons_checked": 0, "partially_cut_rescued": 0, "local_crops_run": 0}

    inc_ids = set(forced_include_ids or ())
    exc_ids = set(forced_exclude_ids or ()) - inc_ids
    base_bin = merged >= 0.45
    rescue_boxes: list[list[int]] = []
    rescued_details: list[dict[str, Any]] = []
    excluded_by_guidance = 0

    for idx_1based, inst in enumerate(person_instances, start=1):
        p_bin = inst.mask_prob >= 0.45
        p_area = int(np.count_nonzero(p_bin))
        if p_area <= 0:
            continue
        ov = float(np.count_nonzero(p_bin & base_bin)) / float(p_area)
        if idx_1based in exc_ids:
            excluded_by_guidance += 1
            continue
        forced_in = idx_1based in inc_ids and ov < complete_overlap
        if forced_in or (min_overlap <= ov < complete_overlap):
            # 1. Union soft instance mask immediately so torso/head are guaranteed in same layer
            soft_inst = np.clip((inst.mask_prob - 0.25) / 0.50, 0.0, 1.0).astype(np.float32)
            merged = np.maximum(merged, soft_inst)

            x0, y0, x1, y1 = inst.bbox_xyxy
            bw, bh = x1 - x0, y1 - y0
            ref_dim = float(max(bw, bh))
            # Check which sides face background vs already-segmented crowd neighbors:
            # pad generously OUTWARD toward background (for outstretched arms/weapons/gear),
            # and keep padding TIGHT inward so a neighboring hero's face does not dominate the crop.
            probe = max(24, int(round(ref_dim * 0.16)))
            left_fg = float(base_bin[y0:y1, max(0, x0 - probe) : x0].mean()) if x0 > 0 else 1.0
            right_fg = float(base_bin[y0:y1, x1 : min(w, x1 + probe)].mean()) if x1 < w else 1.0
            top_fg = float(base_bin[max(0, y0 - probe) : y0, x0:x1].mean()) if y0 > 0 else 1.0
            bot_fg = float(base_bin[y1 : min(h, y1 + probe), x0:x1].mean()) if y1 < h else 1.0

            pad_l = max(48, int(round(ref_dim * (0.65 if left_fg < 0.35 else 0.18))))
            pad_r = max(48, int(round(ref_dim * (0.65 if right_fg < 0.35 else 0.18))))
            pad_t = max(40, int(round(ref_dim * (0.42 if top_fg < 0.35 else 0.18))))
            pad_b = max(40, int(round(ref_dim * (0.38 if bot_fg < 0.35 else 0.18))))
            rescue_boxes.append([max(0, x0 - pad_l), max(0, y0 - pad_t), min(w, x1 + pad_r), min(h, y1 + pad_b)])
            rescued_details.append({
                "box_id": idx_1based,
                "bbox_xyxy": list(inst.bbox_xyxy),
                "score": round(inst.score, 3),
                "initial_overlap": round(ov, 3),
                "trigger": "guided_include" if forced_in and ov < min_overlap else "partial_overlap",
            })

    if not rescue_boxes:
        return merged, {
            "persons_checked": len(person_instances),
            "partially_cut_rescued": 0,
            "excluded_by_guidance": excluded_by_guidance,
            "local_crops_run": 0,
        }

    # Deduplicate only near-identical crops (IoU >= 0.55) instead of fusing adjacent
    # persons into a giant multi-person strip (which reduces zoom and misses limbs).
    def _box_iou(a: list[int], b: list[int]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if inter <= 0:
            return 0.0
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return float(inter) / float(area_a + area_b - inter)

    dedup_boxes: list[list[int]] = []
    for box in rescue_boxes:
        merged_into = False
        for i, existing in enumerate(dedup_boxes):
            if _box_iou(box, existing) >= 0.55:
                dedup_boxes[i] = [
                    min(existing[0], box[0]),
                    min(existing[1], box[1]),
                    max(existing[2], box[2]),
                    max(existing[3], box[3]),
                ]
                merged_into = True
                break
        if not merged_into:
            dedup_boxes.append(box)

    # Prioritize smaller / more severely cut persons first? Sort by lowest initial overlap
    # or keep all up to max_local_crops (typical ensemble has 1..4 partial persons).
    rescue_boxes = dedup_boxes[:max_local_crops]

    local_crops_run = 0
    if segmenter is not None:
        prev_auto = segmenter.auto_unload
        segmenter.auto_unload = False
        try:
            for cx0, cy0, cx1, cy1 in rescue_boxes:
                crop = image_rgb[cy0:cy1, cx0:cx1]
                if min(crop.shape[:2]) < 48:
                    continue
                loc_alpha, _ = segmenter.predict_alpha(crop)
                local_crops_run += 1

                # Keep ONLY connected components in loc_alpha that touch our already-known subject/person core
                # (prevents zoomed crop from pulling in unrelated background clouds/props)
                loc_bin = (loc_alpha >= 0.35).astype(np.uint8)
                seed_bin = (merged[cy0:cy1, cx0:cx1] >= 0.45).astype(np.uint8)
                seed_dil = cv2.dilate(seed_bin, np.ones((7, 7), np.uint8)) > 0
                num_c, labels_c = cv2.connectedComponents(loc_bin, connectivity=8)
                if num_c > 1:
                    touch_ids = np.unique(labels_c[seed_dil & (labels_c > 0)])
                    if touch_ids.size > 0:
                        keep = np.isin(labels_c, touch_ids)
                        # Soft feather keep mask by 3px so anti-aliased fingers/hair stay smooth
                        keep_dil = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        loc_clean = np.where(keep_dil, loc_alpha, 0.0).astype(np.float32)

                        loc_clean = _taper_crop_alpha_borders(
                            loc_clean, cx0=cx0, cy0=cy0, cx1=cx1, cy1=cy1, canvas_w=w, canvas_h=h
                        )

                        merged[cy0:cy1, cx0:cx1] = np.maximum(merged[cy0:cy1, cx0:cx1], loc_clean)
        finally:
            segmenter.auto_unload = prev_auto

    return np.clip(merged, 0.0, 1.0).astype(np.float32), {
        "persons_checked": len(person_instances),
        "partially_cut_rescued": len(rescued_details),
        "excluded_by_guidance": excluded_by_guidance,
        "local_crops_run": local_crops_run,
        "rescued_persons": rescued_details,
    }
