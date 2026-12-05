"""Depth Anything 3 Small wrapper using official ByteDance-Seed/depth-anything-3 API.

Model: depth-anything/DA3-SMALL
Output type: Relative positive distance depth; smaller positive raw values = nearer to camera
(confirmed in official depth_anything_3/utils/visualize.py via `1 / depth`).
"""

from __future__ import annotations

import gc
import time
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from poster_engine.depth.base import BaseDepthEstimator, DepthResult


class DepthAnything3SmallEstimator(BaseDepthEstimator):
    model_key = "da3_small"
    model_id = "depth-anything/DA3-SMALL"
    depth_type = "relative_distance_depth"
    near_is_larger = False
    is_metric = False

    def __init__(
        self,
        process_res: int = 504,
        process_res_method: str = "upper_bound_resize",
    ) -> None:
        self.process_res = process_res
        self.process_res_method = process_res_method
        self._model = None
        self._device: Optional[torch.device] = None
        self._last_load_ms: float = 0.0

    def load(self, device: torch.device) -> float:
        if self._model is not None and self._device == device:
            return 0.0
        self.unload()
        from depth_anything_3.api import DepthAnything3

        t0 = time.perf_counter()
        model = DepthAnything3.from_pretrained(self.model_id)
        model = model.to(device=device)
        model.eval()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self._model = model
        self._device = device
        self._last_load_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_load_ms

    def predict(self, image_rgb: np.ndarray) -> DepthResult:
        if self._model is None or self._device is None:
            raise RuntimeError("DepthAnything3SmallEstimator must be loaded before predict().")

        h, w = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb, mode="RGB")
        device = self._device

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        prediction = self._model.inference(
            [pil_img],
            process_res=self.process_res,
            process_res_method=self.process_res_method,
            export_dir=None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            alloc_vram_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
        else:
            peak_vram_mb = 0.0
            alloc_vram_mb = 0.0

        infer_ms = (time.perf_counter() - t0) * 1000.0

        raw_native = np.asarray(prediction.depth[0], dtype=np.float32)
        native_h, native_w = int(raw_native.shape[0]), int(raw_native.shape[1])

        if (native_h, native_w) != (h, w):
            raw_aligned = cv2.resize(raw_native, (w, h), interpolation=cv2.INTER_CUBIC).astype(
                np.float32
            )
        else:
            raw_aligned = raw_native.astype(np.float32)

        conf_aligned = None
        if getattr(prediction, "conf", None) is not None:
            conf_native = np.asarray(prediction.conf[0], dtype=np.float32)
            if conf_native.shape[:2] != (h, w):
                conf_aligned = cv2.resize(
                    conf_native, (w, h), interpolation=cv2.INTER_LINEAR
                ).astype(np.float32)
            else:
                conf_aligned = conf_native

        return DepthResult(
            model_key=self.model_key,
            model_id=self.model_id,
            device_used=str(device),
            depth_type=self.depth_type,
            near_is_larger=self.near_is_larger,
            is_metric=bool(getattr(prediction, "is_metric", 0)),
            raw_depth=raw_aligned,
            native_shape=(native_h, native_w),
            load_time_ms=self._last_load_ms,
            inference_time_ms=infer_ms,
            peak_vram_mb=peak_vram_mb,
            allocated_vram_mb=alloc_vram_mb,
            confidence=conf_aligned,
            extra_meta={
                "process_res": self.process_res,
                "process_res_method": self.process_res_method,
            },
        )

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
