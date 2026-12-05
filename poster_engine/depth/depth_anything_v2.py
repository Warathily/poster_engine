"""Depth Anything V2 Small wrapper using official HuggingFace Transformers API.

Model: depth-anything/Depth-Anything-V2-Small-hf
Output type: Relative inverse depth (disparity); larger raw values = nearer to camera.
"""

from __future__ import annotations

import gc
import time
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from poster_engine.depth.base import BaseDepthEstimator, DepthResult


class DepthAnythingV2SmallEstimator(BaseDepthEstimator):
    model_key = "da2_small"
    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_type = "relative_disparity"
    near_is_larger = True
    is_metric = False

    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._device: Optional[torch.device] = None
        self._last_load_ms: float = 0.0

    def load(self, device: torch.device) -> float:
        if self._model is not None and self._device == device:
            return 0.0
        self.unload()
        t0 = time.perf_counter()
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self._model.to(device)
        self._model.eval()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self._device = device
        self._last_load_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_load_ms

    def predict(self, image_rgb: np.ndarray) -> DepthResult:
        if self._model is None or self._processor is None or self._device is None:
            raise RuntimeError("DepthAnythingV2SmallEstimator must be loaded before predict().")

        h, w = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb, mode="RGB")

        device = self._device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        inputs = self._processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self._model(**inputs)
            raw_native = outputs.predicted_depth.squeeze(0).detach().float().cpu().numpy()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            alloc_vram_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
        else:
            peak_vram_mb = 0.0
            alloc_vram_mb = 0.0

        infer_ms = (time.perf_counter() - t0) * 1000.0
        native_h, native_w = int(raw_native.shape[0]), int(raw_native.shape[1])

        if (native_h, native_w) != (h, w):
            raw_aligned = cv2.resize(raw_native, (w, h), interpolation=cv2.INTER_CUBIC).astype(
                np.float32
            )
        else:
            raw_aligned = raw_native.astype(np.float32)

        return DepthResult(
            model_key=self.model_key,
            model_id=self.model_id,
            device_used=str(device),
            depth_type=self.depth_type,
            near_is_larger=self.near_is_larger,
            is_metric=self.is_metric,
            raw_depth=raw_aligned,
            native_shape=(native_h, native_w),
            load_time_ms=self._last_load_ms,
            inference_time_ms=infer_ms,
            peak_vram_mb=peak_vram_mb,
            allocated_vram_mb=alloc_vram_mb,
        )

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
        self._model = None
        self._processor = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
