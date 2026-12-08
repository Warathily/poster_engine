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
from poster_engine.layers.live_action_depth import (
    BokehShape,
    DepthModelChoice,
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    LiveActionDepthResult,
    SceneMode,
    build_floating_title_shadow_rgba,
    colorize_depth_closeness,
    estimate_auto_focus_depth,
    find_existing_clean_scene_dir,
    fuse_depth_with_subject,
    make_bokeh_kernel,
    normalize_raw_depth,
    render_layered_cinema_bokeh,
)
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
from poster_engine.layers.subject_seg import (
    BiRefNetSubjectSegmenter,
    PersonInstance,
    PersonInstanceDetector,
    complete_subject_alpha_with_persons,
)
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
    "BokehShape",
    "DepthModelChoice",
    "InpaintBackend",
    "LDIDepthLayeredReconstructor",
    "LiveActionDepthConfig",
    "LiveActionDepthEngine",
    "LiveActionDepthResult",
    "LocalContrastTextAlphaMatter",
    "ModeDecision",
    "MultiLayerStack",
    "NeuralTextStrokeMatter",
    "ParallaxLayer",
    "PersonInstance",
    "PersonInstanceDetector",
    "PosterBackgroundInpainter",
    "PosterCleanSceneEngine",
    "PosterMultiLayerReconstructor",
    "QwenHardwareReport",
    "QwenImageLayeredAdapter",
    "RecompositionDiagnostics",
    "RemovalScope",
    "RenderMode",
    "ResolvedRenderMode",
    "SceneMode",
    "TextSeparationResult",
    "TextStrokeNet",
    "bridge_billing_block_boxes",
    "build_floating_title_shadow_rgba",
    "build_nontitle_removal_mask",
    "build_ocr_region_mask",
    "build_tight_text_removal_mask",
    "build_title_removal_mask",
    "cluster_mask_regions",
    "colorize_depth_closeness",
    "complete_subject_alpha_with_persons",
    "compute_ssim_rgb",
    "decontaminate_straight_alpha_text",
    "discover_local_seethrough_psds",
    "estimate_auto_focus_depth",
    "evaluate_zero_parallax_recomposition",
    "find_existing_clean_scene_dir",
    "find_existing_title_dir",
    "fuse_depth_with_subject",
    "load_seethrough_psd",
    "make_bokeh_kernel",
    "match_local_film_grain",
    "normalize_raw_depth",
    "render_layered_cinema_bokeh",
    "run_seethrough_subprocess",
    "select_render_mode",
    "separate_text_first",
]
