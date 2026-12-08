"""Multi-layer RGBA decomposition package (V1 3-layer + V2 Text-First, LDI Depth-Aware, Qwen Guard, See-through PSD)."""

from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    CleanSceneResult,
    PosterCleanSceneEngine,
    RemovalScope,
    bridge_billing_block_boxes,
    build_nontitle_removal_mask,
    build_title_removal_mask,
    cluster_mask_regions,
    find_existing_title_dir,
    match_local_film_grain,
)
from poster_engine.layers.diagnostics import (
    RecompositionDiagnostics,
    compute_ssim_rgb,
    evaluate_zero_parallax_recomposition,
)
from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.ldi_reconstructor import LDIDepthLayeredReconstructor
from poster_engine.layers.mode_selector import (
    ModeDecision,
    RenderMode,
    ResolvedRenderMode,
    select_render_mode,
)
from poster_engine.layers.qwen_layered_adapter import QwenHardwareReport, QwenImageLayeredAdapter
from poster_engine.layers.reconstructor import PosterMultiLayerReconstructor
from poster_engine.layers.seethrough_backend import (
    DEFAULT_SEETHROUGH_ROOT,
    MultiLayerStack,
    ParallaxLayer,
    discover_local_seethrough_psds,
    load_seethrough_psd,
    run_seethrough_subprocess,
)
from poster_engine.layers.subject_seg import BiRefNetSubjectSegmenter
from poster_engine.layers.text_first import (
    TextSeparationResult,
    build_ocr_region_mask,
    build_tight_text_removal_mask,
    decontaminate_straight_alpha_text,
    separate_text_first,
)
from poster_engine.layers.text_matting import LocalContrastTextAlphaMatter
from poster_engine.layers.text_stroke_net import DEFAULT_TEXT_STROKE_WEIGHTS, NeuralTextStrokeMatter, TextStrokeNet

__all__ = [
    "CleanSceneConfig",
    "CleanSceneResult",
    "DEFAULT_SEETHROUGH_ROOT",
    "DEFAULT_TEXT_STROKE_WEIGHTS",
    "BiRefNetSubjectSegmenter",
    "InpaintBackend",
    "LDIDepthLayeredReconstructor",
    "LocalContrastTextAlphaMatter",
    "ModeDecision",
    "MultiLayerStack",
    "NeuralTextStrokeMatter",
    "ParallaxLayer",
    "PosterBackgroundInpainter",
    "PosterCleanSceneEngine",
    "PosterMultiLayerReconstructor",
    "QwenHardwareReport",
    "QwenImageLayeredAdapter",
    "RecompositionDiagnostics",
    "RemovalScope",
    "RenderMode",
    "ResolvedRenderMode",
    "TextSeparationResult",
    "TextStrokeNet",
    "bridge_billing_block_boxes",
    "build_nontitle_removal_mask",
    "build_ocr_region_mask",
    "build_tight_text_removal_mask",
    "build_title_removal_mask",
    "cluster_mask_regions",
    "compute_ssim_rgb",
    "decontaminate_straight_alpha_text",
    "discover_local_seethrough_psds",
    "evaluate_zero_parallax_recomposition",
    "find_existing_title_dir",
    "load_seethrough_psd",
    "match_local_film_grain",
    "run_seethrough_subprocess",
    "select_render_mode",
    "separate_text_first",
]
