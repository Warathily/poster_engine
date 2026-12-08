"""Sequential CUDA ViTMatte refinement on title trimaps, not whole posters."""
from __future__ import annotations

import gc
import cv2
import numpy as np
import torch

from poster_engine.typography.hisam_backend import _cosine_window_2d

MATTE_MODEL = "hustvl/vitmatte-small-composition-1k"
MATTE_REVISION = "6a58ad7646403c1df626fbd746900aec7361ea1d"


class TitleBoundaryMatter:
    def __init__(self):
        self.model = None
        self.processor = None

    def unload(self):
        self.model = None
        self.processor = None
        gc.collect()
        torch.cuda.empty_cache()

    def predict(self, rgb: np.ndarray, probability: np.ndarray) -> np.ndarray:
        from transformers import VitMatteImageProcessor, VitMatteForImageMatting
        if self.model is None:
            self.processor = VitMatteImageProcessor.from_pretrained(MATTE_MODEL, revision=MATTE_REVISION)
            self.model = VitMatteForImageMatting.from_pretrained(
                MATTE_MODEL, revision=MATTE_REVISION, dtype=torch.float16, use_kernels=False,
            ).eval().to("cuda")
        support = (probability >= 0.5).astype(np.uint8)
        foreground = cv2.erode(support, np.ones((5,5),np.uint8)) > 0
        outer = cv2.dilate(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))) > 0
        trimap = np.where(foreground, 255, np.where(outer,128,0)).astype(np.uint8)
        h,w = probability.shape
        size,stride = 1024,832
        xs = list(range(0,max(1,w-size+1),stride))
        ys = list(range(0,max(1,h-size+1),stride))
        if xs[-1] != max(0,w-size): xs.append(max(0,w-size))
        if ys[-1] != max(0,h-size): ys.append(max(0,h-size))
        accum = np.zeros((h,w),np.float32)
        weights = np.zeros_like(accum)
        for y in ys:
            for x in xs:
                tile = rgb[y:y+size,x:x+size]
                tri = trimap[y:y+size,x:x+size]
                th,tw = tri.shape
                inputs = self.processor(images=tile, trimaps=tri, return_tensors="pt").to("cuda",torch.float16)
                with torch.inference_mode():
                    alpha = self.model(**inputs).alphas[0,0,:th,:tw].float().cpu().numpy()
                win = _cosine_window_2d(th,tw)
                accum[y:y+th,x:x+tw] += alpha * win
                weights[y:y+th,x:x+tw] += win
        alpha = np.clip(accum/np.maximum(weights,1e-6),0,1)
        alpha[foreground] = 1
        alpha[~outer] = 0
        alpha[alpha < 0.02] = 0
        alpha[alpha > 0.98] = 1
        return alpha
