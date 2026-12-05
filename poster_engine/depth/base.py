"""Base classes, unified DepthResult, depth visualization, and VRAM/timing helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
import torch


def resolve_device(preference: str = "auto") -> torch.device:
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def raw_to_closeness_01(
    raw_depth: np.ndarray,
    near_is_larger: bool,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
    use_percentile: bool = True,
) -> np.ndarray:
    """Convert raw model depth into normalized closeness in [0.0, 1.0] where 1.0 = near, 0.0 = far."""
    arr = np.asarray(raw_depth, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(arr.shape, 0.5, dtype=np.float32)

    if near_is_larger:
        # Disparity-like: larger = nearer
        work = np.where(finite, arr, float(np.median(arr[finite])))
    else:
        # Distance-like (e.g., DA3): smaller positive = nearer -> convert via 1 / max(d, eps)
        valid_pos = finite & (arr > 1e-6)
        if not np.any(valid_pos):
            return np.full(arr.shape, 0.5, dtype=np.float32)
        eps = max(float(np.percentile(arr[valid_pos], 0.5)) * 0.1, 1e-6)
        safe = np.where(valid_pos, arr, float(np.median(arr[valid_pos])))
        work = 1.0 / np.maximum(safe, eps)

    if use_percentile:
        lo = float(np.percentile(work, low_percentile))
        hi = float(np.percentile(work, high_percentile))
    else:
        lo = float(np.min(work))
        hi = float(np.max(work))

    if hi - lo < 1e-8:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    norm = (work - lo) / (hi - lo)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def colorize_depth_closeness(closeness_01: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Render closeness [0, 1] (1=near bright/warm, 0=far dark/cool) to uint8 RGB."""
    u8 = np.rint(np.clip(closeness_01, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@dataclass
class DepthResult:
    model_key: str
    model_id: str
    device_used: str
    depth_type: str  # e.g., "relative_disparity" or "relative_distance_depth"
    near_is_larger: bool
    is_metric: bool
    raw_depth: np.ndarray  # float32 (H, W) resized to match input image (H, W)
    native_shape: tuple[int, int]  # (H_native, W_native) produced by model before resize
    load_time_ms: float
    inference_time_ms: float
    peak_vram_mb: float
    allocated_vram_mb: float
    confidence: Optional[np.ndarray] = None  # float32 (H, W) if model provides confidence (DA3)
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def raw_closeness_01(self) -> np.ndarray:
        return raw_to_closeness_01(
            self.raw_depth,
            near_is_larger=self.near_is_larger,
            use_percentile=False,
        )

    def raw_visualization(self) -> np.ndarray:
        # Use 1-99 percentile for visual contrast while keeping raw_depth untouched
        vis_01 = raw_to_closeness_01(
            self.raw_depth,
            near_is_larger=self.near_is_larger,
            low_percentile=1.0,
            high_percentile=99.0,
            use_percentile=True,
        )
        return colorize_depth_closeness(vis_01)

    def metadata_dict(self) -> dict[str, Any]:
        finite = self.raw_depth[np.isfinite(self.raw_depth)]
        raw_min = float(np.min(finite)) if finite.size else None
        raw_max = float(np.max(finite)) if finite.size else None
        raw_p02 = float(np.percentile(finite, 2)) if finite.size else None
        raw_p98 = float(np.percentile(finite, 98)) if finite.size else None
        return {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "device_used": self.device_used,
            "depth_type": self.depth_type,
            "near_is_larger": self.near_is_larger,
            "is_metric": self.is_metric,
            "native_shape": list(self.native_shape),
            "aligned_shape": list(self.raw_depth.shape),
            "raw_min": raw_min,
            "raw_max": raw_max,
            "raw_p02": raw_p02,
            "raw_p98": raw_p98,
            "load_time_ms": round(self.load_time_ms, 2),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "allocated_vram_mb": round(self.allocated_vram_mb, 2),
            "has_confidence": self.confidence is not None,
            **self.extra_meta,
        }


class BaseDepthEstimator(ABC):
    model_key: str
    model_id: str
    depth_type: str
    near_is_larger: bool
    is_metric: bool

    @abstractmethod
    def load(self, device: torch.device) -> float:
        """Load model weights onto target device and return load time in ms."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, image_rgb: np.ndarray) -> DepthResult:
        """Run inference on uint8 RGB (H, W, 3) and return DepthResult aligned to (H, W)."""
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and free GPU memory."""
        raise NotImplementedError
