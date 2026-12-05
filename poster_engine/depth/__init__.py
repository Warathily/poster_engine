"""Depth estimation package: Depth Anything V2 Small & Depth Anything 3 Small."""

from poster_engine.depth.base import (
    BaseDepthEstimator,
    DepthResult,
    colorize_depth_closeness,
    raw_to_closeness_01,
    resolve_device,
)
from poster_engine.depth.manager import DepthModelManager

__all__ = [
    "BaseDepthEstimator",
    "DepthResult",
    "DepthModelManager",
    "colorize_depth_closeness",
    "raw_to_closeness_01",
    "resolve_device",
]
