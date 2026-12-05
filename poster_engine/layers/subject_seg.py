"""General salient subject segmentation (BiRefNet_lite / depth fallback).

Extracts high-resolution foreground subject alpha mattes for both live-action and
animated movie posters, strictly unloading from GPU after inference to stay within
the RTX 3060 6 GB VRAM budget.
"""

from __future__ import annotations

import gc
import time
from typing import Optional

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
