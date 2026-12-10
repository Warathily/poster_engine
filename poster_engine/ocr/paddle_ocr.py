"""Module 3: Multilingual Poster OCR Engine (PaddleOCR 3.8.0).

Supports Chinese, English, and Japanese posters via PaddleOCR's unified multilingual
PP-OCRv5 / PP-OCRv6 models on CPU (avoiding PyTorch/Paddle CUDA DLL conflicts and keeping
GPU VRAM free for depth estimation).

Explicitly preserves raw model outputs and distinguishes:
- Text detection failure (0 polygons detected or detector error)
- Text recognition failure (polygon detected, but text empty or confidence < threshold)
All detected polygons (including recognition-failed stylized titles) are included in the
region-level text protection mask.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

_GLOBAL_OCR_LOCK = threading.Lock()
_GLOBAL_OCR_CACHE: dict[tuple[Any, ...], Any] = {}
_GLOBAL_RAPID_GPU_POOL: dict[tuple[str, str], Any] = {}


def _rapid_gpu_preset_types(ocr_preset: str) -> tuple[str, str, str, str]:
    """Map PosterOCREngine preset to RapidOCR PP-OCRv5 PyTorch-CUDA (det_type, rec_type, det_name, rec_name)."""
    if ocr_preset == "ppocr_v5_mobile":
        return "mobile", "mobile", "PP-OCRv5_mobile_det_gpu", "PP-OCRv5_mobile_rec_gpu"
    if ocr_preset == "ppocr_v6_medium":
        return "server", "server", "PP-OCRv5_server_det_gpu", "PP-OCRv5_server_rec_gpu"
    return "server", "mobile", "PP-OCRv5_server_det_gpu", "PP-OCRv5_mobile_rec_gpu"


def _move_rapid_torch_models(engine: Any, device: Any) -> None:
    for attr in ("text_det", "text_rec", "text_cls"):
        sub = getattr(engine, attr, None)
        sess = getattr(sub, "session", None)
        pred = getattr(sess, "predictor", None)
        if pred is not None and hasattr(pred, "to"):
            pred.to(device)

import cv2
import numpy as np

from poster_engine.config import OCRConfig
from poster_engine.ocr.mask import build_text_protection_masks, render_ocr_visualization
from poster_engine.ocr.title_rescue import rescue_spaced_title_letters

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

OCR_PRESETS: dict[str, tuple[str, str]] = {
    "ppocr_v6_det_v5_rec": ("PP-OCRv6_medium_det", "PP-OCRv5_mobile_rec"),
    "ppocr_v5_mobile": ("PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"),
    "ppocr_v6_medium": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
}


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


@dataclass
class OCRResult:
    engine: str
    ocr_preset: str
    det_model: str
    rec_model: str
    inference_time_ms: float
    input_scale: float
    boxes: list[dict[str, Any]]
    raw_output: dict[str, Any]
    hard_mask: np.ndarray  # uint8 (H, W), 0 or 255
    soft_mask: np.ndarray  # uint8 (H, W), 0..255
    visualization: np.ndarray  # uint8 RGB (H, W, 3)
    detection_failed: bool
    detected_boxes: int
    recognized_boxes: int
    recognition_failed_boxes: int
    text_coverage_ratio: float
    error: Optional[str] = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "ocr_preset": self.ocr_preset,
            "det_model": self.det_model,
            "rec_model": self.rec_model,
            "mask_semantics": "region_polygon_soft_protection_not_pixel_alpha",
            "inference_time_ms": round(self.inference_time_ms, 2),
            "input_scale": round(self.input_scale, 4),
            "detection_failed": self.detection_failed,
            "detected_boxes": self.detected_boxes,
            "recognized_boxes": self.recognized_boxes,
            "recognition_failed_boxes": self.recognition_failed_boxes,
            "text_coverage_ratio": round(self.text_coverage_ratio, 5),
            "error": self.error,
            **self.extra_meta,
        }

    def raw_json_payload(self) -> dict[str, Any]:
        return {
            "summary": self.summary_dict(),
            "boxes": self.boxes,
            "raw_paddleocr_output": self.raw_output,
        }


class PosterOCREngine:
    """Lazy-loaded PaddleOCR 3.8.0 wrapper with CPU execution and coordinate alignment."""

    def __init__(self) -> None:
        self._ocr = None
        self._loaded_preset: Optional[str] = None

    def _ensure_loaded(self, cfg: OCRConfig) -> tuple[Any, str, str]:
        if cfg.ocr_preset not in OCR_PRESETS:
            raise ValueError(f"Unsupported ocr_preset: {cfg.ocr_preset}")
        det_name, rec_name = OCR_PRESETS[cfg.ocr_preset]
        if self._ocr is not None and self._loaded_preset == cfg.ocr_preset:
            return self._ocr, det_name, rec_name

        cache_key = (
            cfg.ocr_preset,
            bool(cfg.use_doc_orientation_classify),
            bool(cfg.use_doc_unwarping),
            bool(cfg.use_textline_orientation),
            int(cfg.det_limit_side_len),
            round(float(cfg.text_det_thresh), 4),
            round(float(cfg.text_det_box_thresh), 4),
            round(float(cfg.text_det_unclip_ratio), 4),
        )
        with _GLOBAL_OCR_LOCK:
            cached = _GLOBAL_OCR_CACHE.get(cache_key)
            if cached is not None:
                self._ocr = cached
                self._loaded_preset = cfg.ocr_preset
                return self._ocr, det_name, rec_name

            from paddleocr import PaddleOCR

            # enable_mkldnn=False avoids PaddlePaddle 3.3.1 Windows CPU oneDNN PIR NotImplementedError
            # text_rec_score_thresh=0.0 retains all detected boxes so recognition failures are tracked explicitly
            ocr_inst = PaddleOCR(
                text_detection_model_name=det_name,
                text_recognition_model_name=rec_name,
                use_doc_orientation_classify=cfg.use_doc_orientation_classify,
                use_doc_unwarping=cfg.use_doc_unwarping,
                use_textline_orientation=cfg.use_textline_orientation,
                text_det_limit_side_len=cfg.det_limit_side_len,
                text_det_thresh=cfg.text_det_thresh,
                text_det_box_thresh=cfg.text_det_box_thresh,
                text_det_unclip_ratio=cfg.text_det_unclip_ratio,
                text_rec_score_thresh=0.0,
                enable_mkldnn=False,
            )
            _GLOBAL_OCR_CACHE[cache_key] = ocr_inst
            self._ocr = ocr_inst
            self._loaded_preset = cfg.ocr_preset
            return self._ocr, det_name, rec_name

    def _try_analyze_rapid_gpu(
        self,
        bgr_in: np.ndarray,
        cfg: OCRConfig,
    ) -> Optional[tuple[list[Any], list[str], list[float], dict[str, Any], str, str, str, float]]:
        """Run PP-OCRv5 on CUDA via RapidOCR's native PyTorch backend, offloading to CPU RAM after each call."""
        backend_pref = os.environ.get("POSTER_OCR_BACKEND", "auto").strip().lower()
        if backend_pref in ("paddle", "paddle_cpu", "cpu"):
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
        except Exception:
            return None

        det_kind, rec_kind, det_label, rec_label = _rapid_gpu_preset_types(cfg.ocr_preset)
        det_mtype = ModelType.SERVER if det_kind == "server" else ModelType.MOBILE
        rec_mtype = ModelType.SERVER if rec_kind == "server" else ModelType.MOBILE
        # Cap server-det working side at 1280px on 6 GB GPUs (peak ~3.5 GB VRAM, ~0.3-2.5s vs ~100s CPU)
        eff_limit_side = min(int(cfg.det_limit_side_len), 1280) if det_kind == "server" else int(cfg.det_limit_side_len)
        pool_key = (det_kind, rec_kind)

        with _GLOBAL_OCR_LOCK:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            eng = _GLOBAL_RAPID_GPU_POOL.get(pool_key)
            if eng is None:
                params = {
                    "Det.engine_type": EngineType.TORCH,
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.model_type": det_mtype,
                    "Det.limit_side_len": eff_limit_side,
                    "Det.thresh": float(cfg.text_det_thresh),
                    "Det.box_thresh": float(cfg.text_det_box_thresh),
                    "Det.unclip_ratio": float(cfg.text_det_unclip_ratio),
                    "Rec.engine_type": EngineType.TORCH,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.model_type": rec_mtype,
                    "Rec.rec_batch_num": 16,
                    "Global.use_cls": False,
                    "Global.text_score": 0.0,
                    "EngineConfig.torch.use_cuda": True,
                }
                eng = RapidOCR(params=params)
                _GLOBAL_RAPID_GPU_POOL[pool_key] = eng

            # Update dynamic detector thresholds/scale on the cached engine
            text_det = getattr(eng, "text_det", None)
            if text_det is not None:
                text_det.limit_side_len = eff_limit_side
                text_det.preprocess_op = None
                post = getattr(text_det, "postprocess_op", None)
                if post is not None:
                    post.thresh = float(cfg.text_det_thresh)
                    post.box_thresh = float(cfg.text_det_box_thresh)
                    post.unclip_ratio = float(cfg.text_det_unclip_ratio)

            t0 = time.perf_counter()
            try:
                _move_rapid_torch_models(eng, torch.device("cuda:0"))
                with torch.no_grad():
                    res = eng(bgr_in, use_cls=False)
            finally:
                try:
                    _move_rapid_torch_models(eng, torch.device("cpu"))
                except Exception:
                    pass
                torch.cuda.empty_cache()
            infer_ms = (time.perf_counter() - t0) * 1000.0

        boxes_arr = getattr(res, "boxes", None)
        txts_raw = getattr(res, "txts", None) or ()
        scores_raw = getattr(res, "scores", None) or ()
        dt_polys: list[Any] = boxes_arr.tolist() if boxes_arr is not None and len(boxes_arr) > 0 else []
        rec_texts = [str(t) for t in txts_raw]
        rec_scores = [float(s) for s in scores_raw]
        raw_dict = {
            "backend": "rapidocr_torch_cuda",
            "det_limit_side_len": eff_limit_side,
            "dt_polys": dt_polys,
            "rec_texts": rec_texts,
            "rec_scores": rec_scores,
        }
        return dt_polys, rec_texts, rec_scores, raw_dict, "rapidocr_gpu", det_label, rec_label, infer_ms

    def analyze(self, image_rgb: np.ndarray, cfg: OCRConfig) -> OCRResult:
        h, w = image_rgb.shape[:2]
        if not cfg.enabled:
            empty = np.zeros((h, w), dtype=np.uint8)
            return OCRResult(
                engine="paddleocr",
                ocr_preset=cfg.ocr_preset,
                det_model="disabled",
                rec_model="disabled",
                inference_time_ms=0.0,
                input_scale=1.0,
                boxes=[],
                raw_output={},
                hard_mask=empty,
                soft_mask=empty.copy(),
                visualization=image_rgb.copy(),
                detection_failed=False,
                detected_boxes=0,
                recognized_boxes=0,
                recognition_failed_boxes=0,
                text_coverage_ratio=0.0,
                extra_meta={"disabled_by_config": True},
            )

        scale = min(1.0, float(cfg.max_input_side) / float(max(h, w)))
        if scale < 1.0:
            sw = max(32, int(round(w * scale)))
            sh = max(32, int(round(h * scale)))
            rgb_in = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = w, h
            rgb_in = image_rgb

        bgr_in = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2BGR)
        inv_sx = float(w) / float(sw)
        inv_sy = float(h) / float(sh)

        engine_name = "paddleocr"
        det_name, rec_name = OCR_PRESETS.get(cfg.ocr_preset, ("unknown", "unknown"))
        raw_dict: dict[str, Any] = {}
        dt_polys: list[Any] = []
        rec_polys: list[Any] = []
        rec_texts: list[str] = []
        rec_scores: list[float] = []
        infer_ms = 0.0

        gpu_out = None
        try:
            gpu_out = self._try_analyze_rapid_gpu(bgr_in, cfg)
        except Exception:
            gpu_out = None

        if gpu_out is not None:
            dt_polys, rec_texts, rec_scores, raw_dict, engine_name, det_name, rec_name, infer_ms = gpu_out
            rec_polys = dt_polys
        else:
            try:
                ocr, det_name, rec_name = self._ensure_loaded(cfg)
            except Exception as exc:
                empty = np.zeros((h, w), dtype=np.uint8)
                return OCRResult(
                    engine="paddleocr",
                    ocr_preset=cfg.ocr_preset,
                    det_model=det_name,
                    rec_model=rec_name,
                    inference_time_ms=0.0,
                    input_scale=1.0,
                    boxes=[],
                    raw_output={},
                    hard_mask=empty,
                    soft_mask=empty.copy(),
                    visualization=image_rgb.copy(),
                    detection_failed=True,
                    detected_boxes=0,
                    recognized_boxes=0,
                    recognition_failed_boxes=0,
                    text_coverage_ratio=0.0,
                    error=f"OCR initialization failed: {type(exc).__name__}: {exc}",
                )

            t0 = time.perf_counter()
            try:
                raw_items = list(ocr.predict(bgr_in))
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                empty = np.zeros((h, w), dtype=np.uint8)
                return OCRResult(
                    engine="paddleocr",
                    ocr_preset=cfg.ocr_preset,
                    det_model=det_name,
                    rec_model=rec_name,
                    inference_time_ms=ms,
                    input_scale=scale,
                    boxes=[],
                    raw_output={},
                    hard_mask=empty,
                    soft_mask=empty.copy(),
                    visualization=image_rgb.copy(),
                    detection_failed=True,
                    detected_boxes=0,
                    recognized_boxes=0,
                    recognition_failed_boxes=0,
                    text_coverage_ratio=0.0,
                    error=f"OCR inference failed: {type(exc).__name__}: {exc}",
                )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            if raw_items:
                r0 = raw_items[0]
                j = r0.json if hasattr(r0, "json") else dict(r0)
                inner = j.get("res", j) if isinstance(j, dict) else {}
                raw_dict = _to_serializable(inner)
                dt_polys = raw_dict.get("dt_polys") or []
                rec_polys = raw_dict.get("rec_polys") or []
                rec_texts = raw_dict.get("rec_texts") or []
                rec_scores = raw_dict.get("rec_scores") or []

        # Use dt_polys as ground truth of all detected regions; pair with rec_texts/rec_scores
        polys_source = rec_polys if len(rec_polys) == len(dt_polys) and len(rec_polys) > 0 else dt_polys
        n_det = len(polys_source)
        boxes: list[dict[str, Any]] = []
        n_rec_ok = 0
        n_rec_fail = 0

        for idx in range(n_det):
            poly_scaled = np.asarray(polys_source[idx], dtype=np.float32).reshape((-1, 2))
            poly_orig = np.stack(
                [
                    np.clip(poly_scaled[:, 0] * inv_sx, 0.0, float(w - 1)),
                    np.clip(poly_scaled[:, 1] * inv_sy, 0.0, float(h - 1)),
                ],
                axis=-1,
            )
            text = str(rec_texts[idx]) if idx < len(rec_texts) else ""
            score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
            area = float(cv2.contourArea(poly_orig))
            bbox = [
                round(float(np.min(poly_orig[:, 0])), 2),
                round(float(np.min(poly_orig[:, 1])), 2),
                round(float(np.max(poly_orig[:, 0])), 2),
                round(float(np.max(poly_orig[:, 1])), 2),
            ]
            rec_ok = bool(text.strip()) and (score >= cfg.rec_score_threshold)
            if rec_ok:
                n_rec_ok += 1
                failure_stage = None
            else:
                n_rec_fail += 1
                failure_stage = "recognition_empty" if not text.strip() else "recognition_low_confidence"

            boxes.append(
                {
                    "index": idx + 1,
                    "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in poly_orig],
                    "bbox_xyxy": bbox,
                    "area_px": round(area, 1),
                    "text": text,
                    "score": round(score, 4),
                    "detection_ok": True,
                    "recognition_ok": rec_ok,
                    "failure_stage": failure_stage,
                    "protected": area >= cfg.min_box_area_px,
                }
            )

        rescued_count = 0
        if cfg.enable_title_band_rescue and boxes:
            boxes, rescued_count = rescue_spaced_title_letters(image_rgb, boxes)
            n_det = len(boxes)
            n_rec_fail += rescued_count

        hard_mask, soft_mask, coverage = build_text_protection_masks((h, w), boxes, cfg)
        vis = render_ocr_visualization(image_rgb, boxes, soft_mask)

        return OCRResult(
            engine=engine_name,
            ocr_preset=cfg.ocr_preset,
            det_model=det_name,
            rec_model=rec_name,
            inference_time_ms=infer_ms,
            input_scale=scale,
            boxes=boxes,
            raw_output=raw_dict,
            hard_mask=hard_mask,
            soft_mask=soft_mask,
            visualization=vis,
            detection_failed=(n_det == 0),
            detected_boxes=n_det,
            recognized_boxes=n_rec_ok,
            recognition_failed_boxes=n_rec_fail,
            text_coverage_ratio=coverage,
            extra_meta={"rescued_title_boxes": rescued_count},
        )
