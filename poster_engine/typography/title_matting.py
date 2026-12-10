"""Sequential CUDA ViTMatte refinement on title trimaps, not whole posters."""
from __future__ import annotations

import gc
import cv2
import numpy as np
import torch

from poster_engine.typography.hisam_backend import _cosine_window_2d

MATTE_MODEL = "hustvl/vitmatte-small-composition-1k"
MATTE_REVISION = "6a58ad7646403c1df626fbd746900aec7361ea1d"

_VITMATTE_CPU_POOL: dict[str, object] = {"model": None, "processor": None}


class TitleBoundaryMatter:
    def __init__(self):
        self.model = None
        self.processor = None

    def unload(self):
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(
        self,
        rgb: np.ndarray,
        probability: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int] | None = None,
        full_rgb: np.ndarray | None = None,
    ) -> np.ndarray:
        from transformers import VitMatteImageProcessor, VitMatteForImageMatting

        support = (probability >= 0.5).astype(np.uint8)
        if not np.any(support):
            return np.zeros(probability.shape, dtype=np.float32)
        dt = cv2.distanceTransform(support, cv2.DIST_L2, 3)
        sw = float(np.percentile(dt[support > 0], 75))
        erode_r = min(3, max(1, int(round(sw * 0.30))))
        dilate_r = min(6, max(2, int(round(sw * 0.45))))
        pad = max(24, dilate_r * 3 + 16)

        h, w = probability.shape
        if full_rgb is not None and bbox_xyxy is not None:
            H, W = full_rgb.shape[:2]
            x0, y0, x1, y1 = bbox_xyxy
            px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
            px1, py1 = min(W, x1 + pad), min(H, y1 + pad)
            padded_rgb = full_rgb[py0:py1, px0:px1]
            padded_prob = np.zeros((py1 - py0, px1 - px0), dtype=np.float32)
            ox, oy = x0 - px0, y0 - py0
            padded_prob[oy : oy + h, ox : ox + w] = probability
        else:
            padded_rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
            padded_prob = cv2.copyMakeBorder(probability, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
            ox, oy = pad, pad

        sup_p = (padded_prob >= 0.5).astype(np.uint8)
        if sw < 2.5:
            foreground = (padded_prob >= 0.92) & (sup_p > 0)
        else:
            ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
            foreground = (cv2.erode(sup_p, ek) > 0) | ((padded_prob >= 0.94) & (sup_p > 0))
        dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
        outer = cv2.dilate(sup_p, dk) > 0
        if not np.any(foreground) or not np.any(~outer):
            return np.clip(probability, 0.0, 1.0).astype(np.float32)
        trimap = np.where(foreground, 255, np.where(outer, 128, 0)).astype(np.uint8)

        if self.model is None:
            if _VITMATTE_CPU_POOL["model"] is not None and _VITMATTE_CPU_POOL["processor"] is not None:
                self.processor = _VITMATTE_CPU_POOL["processor"]
                self.model = _VITMATTE_CPU_POOL["model"].eval().to("cuda")
            else:
                self.processor = VitMatteImageProcessor.from_pretrained(MATTE_MODEL, revision=MATTE_REVISION)
                self.model = VitMatteForImageMatting.from_pretrained(
                    MATTE_MODEL, revision=MATTE_REVISION, dtype=torch.float16, use_kernels=False,
                ).eval().to("cuda")
                _VITMATTE_CPU_POOL["processor"] = self.processor
                _VITMATTE_CPU_POOL["model"] = self.model

        ph, pw = trimap.shape
        size, stride = 1024, 832
        xs = list(range(0, max(1, pw - size + 1), stride))
        ys = list(range(0, max(1, ph - size + 1), stride))
        if xs[-1] != max(0, pw - size):
            xs.append(max(0, pw - size))
        if ys[-1] != max(0, ph - size):
            ys.append(max(0, ph - size))
        accum = np.zeros((ph, pw), np.float32)
        weights = np.zeros_like(accum)
        for y in ys:
            for x in xs:
                tile = np.ascontiguousarray(padded_rgb[y : y + size, x : x + size])
                tri = np.ascontiguousarray(trimap[y : y + size, x : x + size])
                th, tw = tri.shape
                inputs = self.processor(images=tile, trimaps=tri, return_tensors="pt").to("cuda", torch.float16)
                with torch.inference_mode():
                    alpha = self.model(**inputs).alphas[0, 0, :th, :tw].float().cpu().numpy()
                win = _cosine_window_2d(th, tw)
                accum[y : y + th, x : x + tw] += alpha * win
                weights[y : y + th, x : x + tw] += win
        alpha = np.clip(accum / np.maximum(weights, 1e-6), 0.0, 1.0)
        alpha[foreground] = 1.0
        alpha[~outer] = 0.0
        alpha[alpha < 0.02] = 0.0
        alpha[alpha > 0.98] = 1.0
        return alpha[oy : oy + h, ox : ox + w]
