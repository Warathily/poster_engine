"""Reserved extension interfaces for Phase 2+ modules."""

from poster_engine.extensions.interfaces import (
    AutoRenderStrategySelector,
    LaMaBackgroundInpainter,
    MultiLayerReconstructor,
    SAM2SubjectSegmenter,
    SemanticPosterAnalyzer,
    TextAlphaMatter,
)

__all__ = [
    "SAM2SubjectSegmenter",
    "TextAlphaMatter",
    "LaMaBackgroundInpainter",
    "MultiLayerReconstructor",
    "SemanticPosterAnalyzer",
    "AutoRenderStrategySelector",
]
