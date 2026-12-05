"""Background disocclusion inpainting (LaMa TorchScript + fast OpenCV Telea fallback).

Cleanly fills holes left behind extracted foreground subjects (Layer 2) and foreground
text strokes (Layer 3) so Layer 1 serves as a clean, distortion-free backdrop during
multi-layer 2.5D parallax.
"""

from __future__ import annotations

import gc
import time
from typing import Literal, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from poster_engine.depth.base import resolve_device
from poster_engine.extensions.interfaces import InpaintResult, LaMaBackgroundInpainter

InpaintBackend = Literal["lama", "opencv_fast"]


class PosterBackgroundInpainter(LaMaBackgroundInpainter):
    def __init__(
        self,
        backend: InpaintBackend = "lama",
        device: str = "auto",
        max_lama_side: int = 1280,
        auto_unload: bool = True,
    ) -> None:
        self.backend = backend
        self.device_pref = device
        self.max_lama_side = int(max_lama_side)
        self.auto_unload = auto_unload
        self._lama = None
        self._device: Optional[torch.device] = None

    def _load_lama(self) -> torch.device:
        target = resolve_device(self.device_pref)
        if self._lama is not None and self._device == target:
            return target
        self.unload()
        from simple_lama_inpainting import SimpleLama

        self._lama = SimpleLama(device=target)
        self._device = target
        return target

    def unload(self) -> None:
        if self._lama is not None:
            try:
                if hasattr(self._lama, "model"):
                    self._lama.model.to("cpu")
            except Exception:
                pass
        self._lama = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _inpaint_opencv(image_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        # Downscale huge images for fast, smooth Telea fill, then blend back only inside hole
        scale = min(1.0, 960.0 / float(max(h, w)))
        if scale < 1.0:
            sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            rgb_s = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            m_s = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            filled_s = cv2.inpaint(
                cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR), m_s, inpaintRadius=7, flags=cv2.INPAINT_TELEA
            )
            filled = cv2.resize(
                cv2.cvtColor(filled_s, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_LINEAR
            )
        else:
            filled_bgr = cv2.inpaint(
                cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                mask_u8,
                inpaintRadius=7,
                flags=cv2.INPAINT_TELEA,
            )
            filled = cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB)
        # Preserve original pixels STRICTLY bit-for-bit outside mask_u8 (zero non-mask pollution)
        mask_bool = mask_u8 > 0
        dist_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 3)
        soft = np.clip(dist_in / 2.5, 0.0, 1.0)
        soft = np.where(mask_bool, soft, 0.0).astype(np.float32)[:, :, None]
        out = filled.astype(np.float32) * soft + image_rgb.astype(np.float32) * (1.0 - soft)
        out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        out_u8[~mask_bool] = image_rgb[~mask_bool]
        return out_u8

    def inpaint(self, image_rgb: np.ndarray, hole_mask: np.ndarray) -> InpaintResult:
        h, w = image_rgb.shape[:2]
        mask_u8 = np.where(hole_mask > 0, 255, 0).astype(np.uint8)
        if not np.any(mask_u8 > 0):
            return InpaintResult(
                inpainted_rgb=image_rgb.copy(),
                inpaint_mask=mask_u8,
                metadata={"backend": "noop_empty_mask", "inference_time_ms": 0.0},
            )

        t0 = time.perf_counter()
        if self.backend == "opencv_fast":
            res_rgb = self._inpaint_opencv(image_rgb, mask_u8)
            return InpaintResult(
                inpainted_rgb=res_rgb,
                inpaint_mask=mask_u8,
                metadata={
                    "backend": "opencv_telea",
                    "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "hole_ratio": round(float(np.mean(mask_u8 > 0)), 5),
                },
            )

        # Neural Big-LaMa inpainting with GPU/CPU + clean fallback
        try:
            device = self._load_lama()
            scale = min(1.0, float(self.max_lama_side) / float(max(h, w)))
            if scale < 1.0:
                sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
                rgb_in = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
                m_in = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            else:
                rgb_in, m_in = image_rgb, mask_u8

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            pil_out = self._lama(Image.fromarray(rgb_in, mode="RGB"), Image.fromarray(m_in, mode="L"))
            out_arr = np.asarray(pil_out.convert("RGB"), dtype=np.uint8)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            else:
                peak_vram = 0.0

            if out_arr.shape[:2] != (h, w):
                out_arr = cv2.resize(out_arr, (w, h), interpolation=cv2.INTER_CUBIC)

            # Strictly preserve original pixels outside hole_mask (0 pixel diff where mask_u8 == 0!)
            # Feather inward inside the mask boundary so transitions stay seamless without touching non-mask pixels.
            mask_bool = mask_u8 > 0
            dist_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 3)
            soft = np.clip(dist_in / 2.5, 0.0, 1.0)
            soft = np.where(mask_bool, soft, 0.0).astype(np.float32)[:, :, None]
            blended = out_arr.astype(np.float32) * soft + image_rgb.astype(np.float32) * (1.0 - soft)
            blended_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            blended_u8[~mask_bool] = image_rgb[~mask_bool]
            non_mask_max_diff = int(np.max(np.abs(blended_u8[~mask_bool].astype(np.int16) - image_rgb[~mask_bool].astype(np.int16)))) if np.any(~mask_bool) else 0

            return InpaintResult(
                inpainted_rgb=blended_u8,
                inpaint_mask=mask_u8,
                metadata={
                    "backend": "lama",
                    "device_used": str(device),
                    "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "peak_vram_mb": round(peak_vram, 2),
                    "hole_ratio": round(float(np.mean(mask_bool)), 5),
                    "non_mask_max_diff": non_mask_max_diff,
                },
            )
        except Exception as exc:
            res_rgb = self._inpaint_opencv(image_rgb, mask_u8)
            return InpaintResult(
                inpainted_rgb=res_rgb,
                inpaint_mask=mask_u8,
                metadata={
                    "backend": "opencv_telea_fallback",
                    "fallback_error": f"{type(exc).__name__}: {exc}",
                    "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "hole_ratio": round(float(np.mean(mask_u8 > 0)), 5),
                },
            )
        finally:
            if self.auto_unload:
                self.unload()
