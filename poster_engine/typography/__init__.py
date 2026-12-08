"""Dedicated GPU-Powered Movie Poster Typography Matting Engine."""

from poster_engine.typography.classifier import (
    ROLE_COLORS_RGB,
    ROLE_LABELS_ZH,
    TypographyRegion,
    TypographyRole,
    classify_typography_regions,
    render_role_visualization,
)
from poster_engine.typography.engine import (
    PosterTypographyEngine,
    TypographyConfig,
    TypographyExtractionResult,
    TypographyQualityMode,
)
from poster_engine.typography.hisam_backend import (
    DEFAULT_HISAM_WEIGHTS_DIR,
    HiSAMMultiScaleOutput,
    HiSAMTextSegmenter,
)
from poster_engine.typography.matting_refiner import (
    RefinedTypographyMatte,
    composite_rgba_on_backdrop,
    refine_stroke_alpha_edges,
    solve_decontaminated_typography_rgba,
)

__all__ = [
    "DEFAULT_HISAM_WEIGHTS_DIR",
    "HiSAMMultiScaleOutput",
    "HiSAMTextSegmenter",
    "PosterTypographyEngine",
    "ROLE_COLORS_RGB",
    "ROLE_LABELS_ZH",
    "RefinedTypographyMatte",
    "TypographyConfig",
    "TypographyExtractionResult",
    "TypographyQualityMode",
    "TypographyRegion",
    "TypographyRole",
    "classify_typography_regions",
    "composite_rgba_on_backdrop",
    "refine_stroke_alpha_edges",
    "render_role_visualization",
    "solve_decontaminated_typography_rgba",
]
