"""Section 6: Reserved abstract interfaces for future Poster Intelligence Engine phases.

Not required in Phase 1; provided as clean contracts so downstream modules can plug into
the asset bundle protocol without breaking v1.0 compatibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SubjectMaskResult:
    instance_masks: list[np.ndarray] = field(default_factory=list)  # list of bool (H, W)
    scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlphaMatteResult:
    alpha: np.ndarray  # float32 (H, W) in [0, 1]
    foreground_rgb: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InpaintResult:
    inpainted_rgb: np.ndarray  # uint8 (H, W, 3)
    inpaint_mask: np.ndarray  # uint8 (H, W)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LayerStackResult:
    layers_rgba: list[np.ndarray]  # ordered back-to-front
    layer_depths: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticAnalysisResult:
    poster_style: str  # e.g., scene, ensemble, typography, graphic, animation
    recommended_mode: str  # e.g., continuous_depth, multi_layer, flat_fallback
    notes: str = ""
    raw_response: dict[str, Any] = field(default_factory=dict)


class SAM2SubjectSegmenter(ABC):
    """Reserved interface for SAM 2 subject segmentation."""

    @abstractmethod
    def segment(self, image_rgb: np.ndarray, depth_closeness: np.ndarray | None = None) -> SubjectMaskResult:
        raise NotImplementedError


class TextAlphaMatter(ABC):
    """Reserved interface for pixel-accurate text stroke Alpha Matting."""

    @abstractmethod
    def matte(self, image_rgb: np.ndarray, text_region_mask: np.ndarray) -> AlphaMatteResult:
        raise NotImplementedError


class LaMaBackgroundInpainter(ABC):
    """Reserved interface for LaMa background disocclusion inpainting."""

    @abstractmethod
    def inpaint(self, image_rgb: np.ndarray, hole_mask: np.ndarray) -> InpaintResult:
        raise NotImplementedError


class MultiLayerReconstructor(ABC):
    """Reserved interface for RGBA multi-plane layer decomposition."""

    @abstractmethod
    def reconstruct(
        self,
        image_rgb: np.ndarray,
        depth_closeness: np.ndarray,
        subject_masks: SubjectMaskResult | None = None,
        inpainted_bg: InpaintResult | None = None,
    ) -> LayerStackResult:
        raise NotImplementedError


class SemanticPosterAnalyzer(ABC):
    """Reserved interface for DeepSeek / VLM semantic poster analysis."""

    @abstractmethod
    def analyze(self, image_rgb: np.ndarray, ocr_payload: dict[str, Any]) -> SemanticAnalysisResult:
        raise NotImplementedError


class AutoRenderStrategySelector(ABC):
    """Reserved interface for automatic render strategy selection."""

    @abstractmethod
    def select_strategy(
        self,
        depth_metrics: dict[str, Any],
        ocr_metrics: dict[str, Any],
        semantic: SemanticAnalysisResult | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError
