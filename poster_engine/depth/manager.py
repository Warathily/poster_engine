"""Single-active-model GPU manager for Depth Estimation.

Guarantees at most one depth model is loaded on GPU at any time to stay safely within
RTX 3060 6 GB VRAM budget. Automatically unloads the previous model before switching.
"""

from __future__ import annotations

import gc
from typing import Optional

import numpy as np
import torch

from poster_engine.config import DepthConfig
from poster_engine.depth.base import BaseDepthEstimator, DepthResult, resolve_device
from poster_engine.depth.depth_anything_3 import DepthAnything3SmallEstimator
from poster_engine.depth.depth_anything_v2 import DepthAnythingV2SmallEstimator


class DepthModelManager:
    def __init__(self) -> None:
        self._active_key: Optional[str] = None
        self._active_device: Optional[torch.device] = None
        self._estimator: Optional[BaseDepthEstimator] = None

    @property
    def active_model_key(self) -> Optional[str]:
        return self._active_key

    def _create_estimator(self, cfg: DepthConfig) -> BaseDepthEstimator:
        if cfg.model_key == "da2_small":
            return DepthAnythingV2SmallEstimator()
        if cfg.model_key == "da3_small":
            return DepthAnything3SmallEstimator(
                process_res=cfg.da3_process_res,
                process_res_method=cfg.da3_process_res_method,
            )
        raise ValueError(f"Unsupported depth model_key: {cfg.model_key}")

    def ensure_loaded(self, cfg: DepthConfig) -> BaseDepthEstimator:
        target_device = resolve_device(cfg.device)
        if (
            self._estimator is not None
            and self._active_key == cfg.model_key
            and self._active_device == target_device
        ):
            return self._estimator

        # Always release any currently loaded model before loading another
        self.unload_all()

        est = self._create_estimator(cfg)
        try:
            est.load(target_device)
        except torch.cuda.OutOfMemoryError:
            est.unload()
            if target_device.type == "cuda" and cfg.device == "auto":
                fallback_device = torch.device("cpu")
                est = self._create_estimator(cfg)
                est.load(fallback_device)
                target_device = fallback_device
            else:
                raise

        self._estimator = est
        self._active_key = cfg.model_key
        self._active_device = target_device
        return est

    def predict(self, image_rgb: np.ndarray, cfg: DepthConfig) -> DepthResult:
        est = self.ensure_loaded(cfg)
        try:
            return est.predict(image_rgb)
        except torch.cuda.OutOfMemoryError:
            if self._active_device is not None and self._active_device.type == "cuda" and cfg.device == "auto":
                self.unload_all()
                cpu_cfg = DepthConfig(
                    model_key=cfg.model_key,
                    device="cpu",
                    da3_process_res=cfg.da3_process_res,
                    da3_process_res_method=cfg.da3_process_res_method,
                )
                est_cpu = self.ensure_loaded(cpu_cfg)
                res = est_cpu.predict(image_rgb)
                res.extra_meta["oom_fallback_to_cpu"] = True
                return res
            raise

    def unload_all(self) -> None:
        if self._estimator is not None:
            self._estimator.unload()
        self._estimator = None
        self._active_key = None
        self._active_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
