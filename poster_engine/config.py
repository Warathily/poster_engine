"""Typed configuration dataclasses for all Poster Intelligence Engine modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

DepthModelKey = Literal["da2_small", "da3_small"]
DevicePreference = Literal["auto", "cuda", "cpu"]
TextDepthStrategy = Literal["local_plane", "foreground_lift", "displacement_clamp"]


@dataclass
class DepthConfig:
    model_key: DepthModelKey = "da2_small"
    device: DevicePreference = "auto"
    da3_process_res: int = 504
    da3_process_res_method: str = "upper_bound_resize"


@dataclass
class OCRConfig:
    enabled: bool = True
    # PaddleOCR 3.8.0 multilingual presets (natively support zh/en/ja):
    # - "ppocr_v6_det_v5_rec": PP-OCRv6_medium_det + PP-OCRv5_mobile_rec (best poster title recall + fast rec)
    # - "ppocr_v5_mobile": PP-OCRv5_mobile_det + PP-OCRv5_mobile_rec (fastest CPU)
    # - "ppocr_v6_medium": PP-OCRv6_medium_det + PP-OCRv6_medium_rec (highest recognition fidelity)
    ocr_preset: Literal["ppocr_v6_det_v5_rec", "ppocr_v5_mobile", "ppocr_v6_medium"] = "ppocr_v6_det_v5_rec"
    max_input_side: int = 960
    use_textline_orientation: bool = False
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    det_limit_side_len: int = 1280
    text_det_thresh: float = 0.22
    text_det_box_thresh: float = 0.35
    text_det_unclip_ratio: float = 1.7
    enable_title_band_rescue: bool = True
    rec_score_threshold: float = 0.50
    min_box_area_px: int = 36
    # Mask generation (explicitly polygon-region protection, NOT pixel-level alpha matting)
    mask_dilate_ratio: float = 0.008  # relative to min(H, W)
    mask_dilate_min_px: int = 6
    mask_feather_ratio: float = 0.012  # Gaussian feathering radius relative to min(H, W)
    mask_feather_min_px: int = 9


@dataclass
class DepthPostprocessConfig:
    # Master ablation switches (each stage can be toggled independently)
    enable_percentile_clip: bool = True
    clip_low_percentile: float = 2.0
    clip_high_percentile: float = 98.0

    enable_edge_aware_smooth: bool = True
    guided_radius_ratio: float = 0.012
    guided_eps: float = 1e-3

    enable_subject_contour_preserve: bool = True
    contour_edge_strength: float = 0.35

    enable_text_protection: bool = True
    text_strategy: TextDepthStrategy = "local_plane"
    # Percentile within each text region used to pick its rigid plane depth (higher -> closer)
    text_plane_percentile: float = 75.0
    # Optional foreground lift bias so text sits slightly in front of surrounding background
    text_foreground_bias: float = 0.04
    # Maximum allowed internal depth variation within a protected text region when clamping
    text_max_internal_spread: float = 0.02

    enable_soft_mask_blend: bool = True

    # Parallax & depth shaping
    depth_strength: float = 1.0  # [0.0, 2.0], scales depth around neutral plane 0.5
    max_parallax_shift_ratio: float = 0.025  # max shift as fraction of image width

    # Automatic flat fallback guards
    enable_auto_flat_fallback: bool = True
    min_valid_pixel_ratio: float = 0.85
    min_dynamic_range: float = 1e-4
    max_text_coverage_fallback: float = 0.72
    force_flat_fallback: bool = False


@dataclass
class ParallaxConfig:
    yaw_deg: float = 0.0    # horizontal viewing angle, typical range [-15, 15]
    pitch_deg: float = 0.0  # vertical viewing angle, typical range [-15, 15]
    max_shift_ratio: float = 0.025
    focus_depth: float = 0.5  # depth plane with zero displacement
    depth_strength: float = 1.0
    border_mode: Literal["replicate", "reflect"] = "replicate"


@dataclass
class PipelineConfig:
    depth: DepthConfig = field(default_factory=DepthConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    postprocess: DepthPostprocessConfig = field(default_factory=DepthPostprocessConfig)
    parallax: ParallaxConfig = field(default_factory=ParallaxConfig)
    save_multi_angle_preview: bool = True
    preview_angle_deg: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)


def default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_dataset_root() -> Path:
    return default_project_root() / "poster_dataset_download_kit" / "dataset"


def default_manifest_path() -> Path:
    return default_project_root() / "poster_dataset_download_kit" / "manifest.json"


def default_outputs_root() -> Path:
    return default_project_root() / "outputs"
