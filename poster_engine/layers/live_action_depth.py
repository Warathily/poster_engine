"""Track 1: Live-Action Cinema Depth & Optical Bokeh Engine.

Designed specifically for live-action movie posters consuming clean, text-free
scenes (`clean_scene.png` from `PosterCleanSceneEngine`) alongside crisp
Straight-Alpha typography layers (`title_rgba.png`, `subtitle_rgba.png` from
`MovieTitleEngine`).

Pipeline (strictly sequential single-model GPU residency for RTX 3060 6 GB):
  1. Continuous Geometry Depth: DA3-Small or DA2-Small on `clean_scene.png`
     -> normalized closeness in [0, 1] (zero typography leakage!).
  2. Subject-Guided Depth Refinement: BiRefNet_lite (with degeneracy validator)
     + RGB Guided Filter snaps depth discontinuities to real hair/clothing/object
     edges, stabilizes internal hero depth, and prevents depth halos.
  3. Subject-Aware LDI Continuous Stratification (2-4 spatial layers):
     - Cohesive hero posters keep the hero intact as a crisp foreground layer
       while stratifying the backdrop behind them.
     - Deep ensemble/scenic posters (e.g. Avengers pyramid, LOTR statues/cliffs)
       combine BiRefNet outer silhouette snapping with multi-Otsu depth strata.
     - Uses exact modulo-8 fixed Big-LaMa narrow-band disocclusion inpainting
       so visible pixels remain 100% bit-for-bit untouched.
     - Each spatial layer carries an extrapolated 16-bit depth map for subtle
       per-layer DepthFlow stereo relief.
  4. Linear-Light Layered Optical Cinema Bokeh:
     - Computes per-pixel physical Circle-of-Confusion `CoC(z)` around an
       auto-detected (or user-selected) focal plane `z_focus`.
     - Convolves each spatial layer independently in Linear RGB with circular or
       6-blade hexagonal aperture kernels + specular highlight bloom, then
       composites far-to-near in Premultiplied Alpha -> ZERO foreground color
       bleeding!
  5. Floating Rigid Typography + Optional Soft Drop Shadow:
     - Composites `subtitle_rgba` and `title_rgba` strictly rigid (`is_rigid=True`)
       and 100% razor-sharp on top, with an optional subtle floating shadow layer
       that shifts naturally in 2.5D WebGL parallax.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from poster_engine.config import DepthConfig
from poster_engine.depth.base import resolve_device
from poster_engine.depth.manager import DepthModelManager
from poster_engine.io_utils import (
    compute_sha256,
    read_image_rgb,
    read_image_rgba,
    write_depth_16bit_png,
    write_image_rgb,
    write_image_rgba,
    write_json,
    write_mask_uint8,
)
from poster_engine.layers.inpainting import InpaintBackend, PosterBackgroundInpainter
from poster_engine.layers.ldi_reconstructor import (
    _bleed_rgb_across_alpha_edge,
    _choose_adaptive_depth_strata,
    _nearest_valid_extrapolate,
)
from poster_engine.layers.reconstructor import _validate_birefnet_mask
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.subject_seg import (
    BiRefNetSubjectSegmenter,
    PersonInstance,
    PersonInstanceDetector,
    complete_subject_alpha_with_persons,
    segment_missed_subject_regions,
)
from poster_engine.layers.text_matting import _guided_filter_1ch
from poster_engine.layers.vision_assist import (
    DeepSeekVisionSubjectAuditor,
    VisionAssistBudget,
    VisionAssistConfig,
    VisionAssistMode,
)

DepthModelChoice = Literal["da3_small", "da2_small"]
BokehShape = Literal["disc", "hexagon"]
SceneMode = Literal["character", "scenic"]


@dataclass
class LiveActionDepthConfig:
    """Configuration for Track 1: Live-Action Cinema Depth & Optical Bokeh."""

    scene_mode: SceneMode = "character"  # "character" locks intact subject layer; "scenic" uses multi-Otsu strata
    depth_model: DepthModelChoice = "da3_small"
    device: str = "auto"
    da3_process_res: int = 504

    # Subject-guided depth refinement
    enable_subject_guidance: bool = True
    enable_person_completeness_guard: bool = True  # rescues partially-cut heads/torsos/arms via Mask R-CNN + zoomed BiRefNet
    vision_assist: VisionAssistConfig = field(default_factory=VisionAssistConfig)  # optional DeepSeek Vision audit (off by default)
    subject_depth_coherence: float = 0.42
    subject_depth_separation: float = 0.08

    # LDI continuous stratification & narrow-band disocclusion inpainting
    num_spatial_layers: int = 2  # used in scenic mode (0 = auto 2-4, 1..4 = manual); character mode uses 2 or safe 1
    max_shift_ratio: float = 0.012
    inpaint_backend: InpaintBackend = "lama"
    max_lama_side: int = 1280

    # Optical blur / Bokeh (artistic control parameter, not a physical lens f-stop)
    enable_optical_bokeh: bool = True
    aperture: float = 0.55  # artistic blur intensity: 0.0 = sharp, 0.55 = moderate, 1.0 = strong
    focus_depth: Optional[float] = None  # None = auto-focus on hero/foreground
    dof_deadzone: float = 0.065  # sharp tolerance around focal plane
    max_bokeh_radius_px: int = 22
    bokeh_highlight_boost: float = 0.35
    bokeh_shape: BokehShape = "disc"
    bokeh_bins: int = 7
    generate_rack_focus_panel: bool = False  # off by default in batch mode to save CPU/RAM/time

    # Floating rigid typography & subtle depth shadow
    enable_title_drop_shadow: bool = True
    title_shadow_opacity: float = 0.34
    title_shadow_blur_px: int = 12
    title_shadow_offset_px: tuple[int, int] = (0, 6)

    # Preview rendering
    generate_diagnostics: bool = True  # False skips unused CPU preview/parallax_grid renders for fast production export
    preview_yaw_deg: float = 10.0
    preview_pitch_deg: float = 0.0
    preview_max_dim: int = 960
    auto_unload: bool = True

    @classmethod
    def anti_tear_debug(cls, **overrides: Any) -> "LiveActionDepthConfig":
        """Conservative anti-tear debug baseline (small shift, intact locked subject, no bokeh/shadow)."""
        base = dict(
            scene_mode="character",
            depth_model="da3_small",
            device="cuda",
            da3_process_res=504,
            enable_subject_guidance=True,
            num_spatial_layers=2,
            max_shift_ratio=0.008,
            enable_optical_bokeh=False,
            enable_title_drop_shadow=False,
            generate_rack_focus_panel=False,
            auto_unload=True,
        )
        base.update(overrides)
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["title_shadow_offset_px"] = list(self.title_shadow_offset_px)
        d["vision_assist"] = self.vision_assist.to_dict()
        return d


@dataclass
class LiveActionDepthResult:
    """Complete artifacts from Track 1 Live-Action Cinema Depth Engine."""

    raw_depth: np.ndarray  # float32 (H, W)
    refined_closeness: np.ndarray  # float32 (H, W) in [0, 1] (1=near, 0=far)
    depth_vis_rgb: np.ndarray  # uint8 (H, W, 3) INFERNO colormap
    subject_alpha: Optional[np.ndarray]  # float32 (H, W) in [0, 1] or None
    sharp_stack: MultiLayerStack  # 2.5D multi-layer stack (sharp spatial layers + rigid titles)
    bokeh_stack: MultiLayerStack  # 2.5D multi-layer stack (layered bokeh spatial + sharp titles)
    dof_bokeh_rgb: np.ndarray  # uint8 (H, W, 3) 0-deg cinema optical DoF render
    rack_focus_panel_rgb: np.ndarray  # uint8 comparison: Sharp | Auto-Focus Bokeh | Deep-Focus Bokeh
    parallax_grid_rgb: np.ndarray  # uint8 Left (-yaw) | Center (0) | Right (+yaw) stereo grid
    focus_depth_used: float
    metrics: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


def normalize_raw_depth(
    raw_depth: np.ndarray,
    near_is_larger: bool,
    clip_low: float = 2.0,
    clip_high: float = 98.0,
) -> np.ndarray:
    """Convert raw depth output to balanced perceptual closeness in [0, 1] (1.0=near, 0.0=far).

    - Uses interior-cropped percentiles (4% margin on large posters) so physical poster
      scan borders never hijack the [0, 1] dynamic range.
    - Uses perceptual log-depth (`-log(d)`) for positive distance estimators (e.g. DA3)
      so a thin bottom ground/sand strip never hyperbolically crushes the hero & mid-scene
      into the bottom 30% of the depth scale.
    """
    d = np.asarray(raw_depth, dtype=np.float32)
    finite = np.isfinite(d)
    if not np.any(finite):
        return np.full(d.shape[:2], 0.5, dtype=np.float32)
    med = float(np.median(d[finite]))
    d = np.where(finite, d, med)
    if not near_is_larger:
        # Positive relative distance depth (e.g. DA3): perceptual -log(d) gives balanced f-stop spacing
        pos = np.maximum(d, 1e-4)
        d = -np.log(pos)

    h, w = d.shape[:2]
    if min(h, w) >= 64:
        my, mx = max(2, int(round(h * 0.04))), max(2, int(round(w * 0.04)))
        roi = d[my : h - my, mx : w - mx]
    else:
        roi = d

    lo = float(np.percentile(roi, clip_low))
    hi = float(np.percentile(roi, clip_high))
    if (hi - lo) < 1e-5:
        return np.full(d.shape[:2], 0.5, dtype=np.float32)
    return np.clip((d - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def colorize_depth_closeness(closeness_01: np.ndarray) -> np.ndarray:
    """Render normalized closeness [0, 1] with INFERNO colormap (bright yellow=near, dark purple=far)."""
    u8 = np.clip(np.rint(np.clip(closeness_01, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fuse_depth_with_subject(
    clean_scene_rgb: np.ndarray,
    closeness_01: np.ndarray,
    subject_alpha: Optional[np.ndarray],
    *,
    subject_depth_coherence: float = 0.42,
    subject_depth_separation: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Snap depth edges to RGB contours and coherently align validated foreground hero depth."""
    h, w = clean_scene_rgb.shape[:2]
    d = np.clip(np.asarray(closeness_01, dtype=np.float32), 0.0, 1.0)
    if d.shape[:2] != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(clean_scene_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g_rad = max(6, min(20, int(round(min(h, w) * 0.011))))
    d_guided = np.clip(_guided_filter_1ch(gray, d, radius=g_rad, eps=1.2e-3), 0.0, 1.0).astype(np.float32)

    meta: dict[str, Any] = {
        "guided_radius_px": g_rad,
        "subject_applied": False,
    }
    if subject_alpha is None:
        return d_guided, meta

    s = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0)
    if s.shape[:2] != (h, w):
        s = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)

    fg_mask = s >= 0.50
    bg_mask = s <= 0.10
    if np.count_nonzero(fg_mask) < 64 or np.count_nonzero(bg_mask) < 64:
        return d_guided, meta

    fg_vals = d_guided[fg_mask]
    z_subj_med = float(np.median(fg_vals))
    z_subj_p10 = float(np.percentile(fg_vals, 10.0))
    z_subj_p90 = float(np.percentile(fg_vals, 90.0))
    subj_span = z_subj_p90 - z_subj_p10

    # Measure background depth immediately surrounding the subject silhouette
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    bg_ring = (cv2.dilate(fg_mask.astype(np.uint8), k_ring) > 0) & bg_mask
    bg_vals = d_guided[bg_ring] if np.count_nonzero(bg_ring) >= 32 else d_guided[bg_mask]
    z_bg_p75 = float(np.percentile(bg_vals, 75.0))

    # Stabilize internal dark-clothing/hair holes inside a cohesive hero while keeping natural 3D relief
    coh = float(np.clip(subject_depth_coherence, 0.0, 0.85))
    if subj_span > 0.36:
        # Deep multi-hero ensemble (e.g. Avengers pyramid): apply lighter coherence so front/mid/back heroes keep hierarchy
        coh *= 0.45
    d_clamped_fg = np.clip(d_guided, max(0.0, z_subj_med - 0.16), min(1.0, z_subj_med + 0.16))
    d_fg = (1.0 - coh) * d_guided + coh * d_clamped_fg

    # Gently enforce positive foreground lead over adjacent backdrop (eliminates flat cutout ambiguity)
    sep = float(np.clip(subject_depth_separation, 0.0, 0.25))
    current_gap = z_subj_med - z_bg_p75
    lift = max(0.0, sep - max(0.0, current_gap))
    if lift > 0.0:
        d_fg = np.clip(d_fg + lift, 0.0, 1.0)
        d_bg = np.clip(d_guided - lift * 0.45, 0.0, 1.0)
    else:
        d_bg = d_guided

    # Blend along crisp BiRefNet soft alpha so foreground depth never spills over hair/shoulders!
    d_fused = np.clip(d_fg * s + d_bg * (1.0 - s), 0.0, 1.0).astype(np.float32)

    meta.update({
        "subject_applied": True,
        "subject_coverage": round(float(np.mean(fg_mask)), 4),
        "subject_median_z": round(z_subj_med, 4),
        "subject_internal_span": round(subj_span, 4),
        "bg_ring_p75_z": round(z_bg_p75, 4),
        "depth_lift_applied": round(lift, 4),
    })
    return d_fused, meta


def estimate_auto_focus_depth(
    refined_closeness: np.ndarray,
    subject_alpha: Optional[np.ndarray],
) -> tuple[float, str]:
    """Select the most natural cinema focal plane (hero face/upper-body or salient foreground)."""
    h, w = refined_closeness.shape[:2]
    if subject_alpha is not None:
        s = subject_alpha
        fg = s >= 0.55
        if np.count_nonzero(fg) >= 64:
            # Focus preferentially on upper 55% of the foreground subject (where faces/eyes live!)
            ys, _ = np.where(fg)
            y_cut = int(ys.min() + (ys.max() - ys.min()) * 0.55)
            upper_fg = fg.copy()
            upper_fg[y_cut + 1 :, :] = False
            vals = refined_closeness[upper_fg] if np.count_nonzero(upper_fg) >= 32 else refined_closeness[fg]
            # Upper-median (60th percentile) keeps frontmost hero crisp in multi-character ensembles
            z_focus = float(np.clip(np.percentile(vals, 62.0), 0.25, 0.92))
            return round(z_focus, 4), "subject_upper_focus"

    # Scenic/architectural poster fallback: focus on central mid-foreground plane
    cy0, cy1 = int(h * 0.20), int(h * 0.80)
    cx0, cx1 = int(w * 0.18), int(w * 0.82)
    roi = refined_closeness[cy0:cy1, cx0:cx1]
    z_focus = float(np.clip(np.percentile(roi, 68.0), 0.25, 0.88))
    return round(z_focus, 4), "center_foreground_focus"


def make_bokeh_kernel(radius_px: int, shape: BokehShape = "disc") -> np.ndarray:
    """Create a normalized anti-aliased circular disc or 6-blade hexagonal aperture kernel."""
    r = max(1, int(radius_px))
    k = 2 * r + 1
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    if shape == "hexagon":
        # Regular flat-top hexagon SDF (6-blade cinema iris)
        ax = np.abs(xx)
        ay = np.abs(yy)
        hex_dist = np.maximum(ay * 1.1547005, ax + ay * 0.57735027)
        kernel = np.clip(float(r) + 0.5 - hex_dist, 0.0, 1.0)
    else:
        dist = np.hypot(xx, yy)
        kernel = np.clip(float(r) + 0.5 - dist, 0.0, 1.0)
    s = float(kernel.sum())
    if s <= 1e-6:
        kernel[r, r] = 1.0
        return kernel.astype(np.float32)
    return (kernel / s).astype(np.float32)


def _bokeh_blur_single_layer(
    layer_rgba: np.ndarray,
    depth_map_01: np.ndarray,
    *,
    focus_depth: float,
    aperture: float,
    dof_deadzone: float,
    max_radius_px: int,
    highlight_boost: float,
    bokeh_shape: BokehShape,
    num_bins: int = 7,
    is_background: bool = False,
) -> np.ndarray:
    """Apply variable-radius Linear-Light disc/hexagon Bokeh to a single spatial layer.

    Operates in Premultiplied Linear RGB so specular highlights bloom into realistic
    circular bokeh discs without dark fringes or alpha haloing.
    """
    h, w = layer_rgba.shape[:2]
    ap = float(np.clip(aperture, 0.0, 1.5))
    if ap <= 1e-3 or max_radius_px < 1:
        return layer_rgba.copy()

    d = np.asarray(depth_map_01, dtype=np.float32)
    if d.shape[:2] != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # Physical Circle-of-Confusion radius per pixel with crisp focal dead-zone
    dist_z = np.abs(d - float(focus_depth))
    eff_z = np.maximum(0.0, dist_z - float(dof_deadzone)) / max(1e-3, 0.72 - float(dof_deadzone))
    # Gentle non-linear cinema falloff
    coc_px = np.clip((eff_z ** 1.05) * ap * float(max_radius_px), 0.0, float(max_radius_px))
    max_active_r = float(np.percentile(coc_px, 99.0))
    if max_active_r < 0.75:
        return layer_rgba.copy()

    # Convert Straight-Alpha sRGB -> Linear Light RGB
    rgb_s = layer_rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = (
        np.ones((h, w), dtype=np.float32)
        if is_background
        else (layer_rgba[:, :, 3].astype(np.float32) / 255.0)
    )
    rgb_lin = np.power(np.clip(rgb_s, 0.0, 1.0), 2.2)

    # Subtle highlight bokeh weighting in linear space (makes lights/stars/embers bloom cleanly)
    lum = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]
    hi_t = np.clip((lum - 0.45) / 0.55, 0.0, 1.0)
    spec_w = (1.0 + float(max(0.0, highlight_boost)) * 2.2 * (hi_t * hi_t)).astype(np.float32)
    pre_w = alpha * spec_w
    rgb_pre_w = rgb_lin * pre_w[:, :, None]

    # Build discrete aperture radius levels (r=0 sharp + logarithmically spaced bokeh radii)
    bins = max(3, min(10, int(num_bins)))
    radii = [0.0]
    for i in range(1, bins):
        frac = float(i) / float(bins - 1)
        r_val = max(1.0, round(float(max_radius_px) * (frac ** 1.35)))
        if r_val > radii[-1]:
            radii.append(r_val)
    n_levels = len(radii)

    # Filter at working resolution (for large >1400px posters, filter blurred bins at 0.5x for speed while keeping r=0 at full 1:1!)
    downscale_blur = max(h, w) > 1400
    if downscale_blur:
        bw, bh = max(64, w // 2), max(64, h // 2)
        rgb_pre_s = cv2.resize(rgb_pre_w, (bw, bh), interpolation=cv2.INTER_AREA)
        pre_w_s = cv2.resize(pre_w, (bw, bh), interpolation=cv2.INTER_AREA)
        alpha_s = cv2.resize(alpha, (bw, bh), interpolation=cv2.INTER_AREA)
    else:
        rgb_pre_s, pre_w_s, alpha_s = rgb_pre_w, pre_w, alpha

    # Accumulate smooth linear interpolation between adjacent radius bins
    out_rgb_lin = np.zeros((h, w, 3), dtype=np.float32)
    out_alpha = np.zeros((h, w), dtype=np.float32)

    level_rgb: list[np.ndarray] = [rgb_lin]
    level_a: list[np.ndarray] = [alpha]

    for r_val in radii[1:]:
        r_eff = max(1, int(round(r_val * (0.5 if downscale_blur else 1.0))))
        kern = make_bokeh_kernel(r_eff, shape=bokeh_shape)
        b_rgb_w = cv2.filter2D(rgb_pre_s, cv2.CV_32F, kern, borderType=cv2.BORDER_REPLICATE)
        b_w = cv2.filter2D(pre_w_s, cv2.CV_32F, kern, borderType=cv2.BORDER_REPLICATE)
        b_a = (
            np.ones_like(b_w)
            if is_background
            else cv2.filter2D(alpha_s, cv2.CV_32F, kern, borderType=cv2.BORDER_REPLICATE)
        )
        # Recover un-weighted linear RGB normalized by specular+alpha weight
        b_rgb = b_rgb_w / np.maximum(b_w[:, :, None], 1e-4)
        b_rgb = np.clip(b_rgb, 0.0, 1.0)
        b_a = np.clip(b_a, 0.0, 1.0)
        if downscale_blur:
            b_rgb = cv2.resize(b_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            b_a = cv2.resize(b_a, (w, h), interpolation=cv2.INTER_LINEAR)
        level_rgb.append(b_rgb)
        level_a.append(b_a)

    # Interpolate each pixel smoothly across adjacent bins
    for idx in range(n_levels - 1):
        r0, r1 = radii[idx], radii[idx + 1]
        if idx == n_levels - 2:
            m = coc_px >= r0
        else:
            m = (coc_px >= r0) & (coc_px < r1)
        if not np.any(m):
            continue
        t = np.clip((coc_px[m] - r0) / max(r1 - r0, 1e-4), 0.0, 1.0)
        t3 = t[:, None]
        out_rgb_lin[m] = level_rgb[idx][m] * (1.0 - t3) + level_rgb[idx + 1][m] * t3
        out_alpha[m] = level_a[idx][m] * (1.0 - t) + level_a[idx + 1][m] * t

    # Linear -> sRGB
    out_srgb = np.power(np.clip(out_rgb_lin, 0.0, 1.0), 1.0 / 2.2) * 255.0
    out_rgb_u8 = np.clip(np.rint(out_srgb), 0, 255).astype(np.uint8)
    out_a_u8 = (
        np.full((h, w), 255, dtype=np.uint8)
        if is_background
        else np.clip(np.rint(np.clip(out_alpha, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    )
    return np.concatenate([out_rgb_u8, out_a_u8[:, :, None]], axis=-1)


def render_layered_cinema_bokeh(
    sharp_stack: MultiLayerStack,
    *,
    focus_depth: float,
    aperture: float = 0.55,
    dof_deadzone: float = 0.065,
    max_bokeh_radius_px: int = 22,
    highlight_boost: float = 0.35,
    bokeh_shape: BokehShape = "disc",
    bokeh_bins: int = 7,
) -> tuple[MultiLayerStack, np.ndarray]:
    """Render an optical cinema Bokeh version of a MultiLayerStack with ZERO foreground color bleeding.

    Each spatial layer is blurred independently using its own depth map & disoccluded
    backdrop before far-to-near Premultiplied Alpha compositing; rigid typography &
    shadow layers remain 100% razor-sharp on top!
    """
    h, w = sharp_stack.canvas_height, sharp_stack.canvas_width
    scale_r = max(6, int(round(float(max_bokeh_radius_px) * (min(h, w) / 1000.0))))
    scale_r = min(44, scale_r)

    bokeh_layers: list[ParallaxLayer] = []
    canvas = np.zeros((h, w, 3), dtype=np.float32)

    for layer in sharp_stack.layers:
        if layer.is_rigid or layer.depth_map_01 is None:
            # Keep title, subtitle, and title drop shadow 100% razor-sharp!
            out_rgba = layer.rgba.copy()
        else:
            # Shape-locked character layers (`allow_depth_warp=False`) use a constant plane depth
            # so a person's face and shoulders blur uniformly without internal DoF seams.
            dof_depth = layer.depth_map_01
            if not layer.allow_depth_warp:
                dof_depth = np.full((h, w), float(layer.closeness), dtype=np.float32)

            out_rgba = _bokeh_blur_single_layer(
                layer.rgba,
                dof_depth,
                focus_depth=focus_depth,
                aperture=aperture,
                dof_deadzone=dof_deadzone,
                max_radius_px=scale_r,
                highlight_boost=highlight_boost,
                bokeh_shape=bokeh_shape,
                num_bins=bokeh_bins,
                is_background=layer.is_background,
            )

        bokeh_layers.append(
            ParallaxLayer(
                name=layer.name,
                rgba=out_rgba,
                closeness=layer.closeness,
                is_background=layer.is_background,
                is_rigid=layer.is_rigid,
                depth_map_01=layer.depth_map_01,
                allow_depth_warp=layer.allow_depth_warp,
                metadata={**layer.metadata, "bokeh_applied": not layer.is_rigid},
            )
        )

        # Far-to-near alpha composition (0-degree cinema optical DoF render)
        a = out_rgba[:, :, 3:4].astype(np.float32) / 255.0
        rgb_f = out_rgba[:, :, :3].astype(np.float32)
        if layer.is_background:
            canvas = rgb_f
        else:
            canvas = rgb_f * a + canvas * (1.0 - a)

    bokeh_stack = MultiLayerStack(
        canvas_width=w,
        canvas_height=h,
        layers=bokeh_layers,
        source_type="live_action_cinema_bokeh",
        source_path=sharp_stack.source_path,
        background_depth_01=sharp_stack.background_depth_01,
        metadata={
            **sharp_stack.metadata,
            "focus_depth": round(float(focus_depth), 4),
            "aperture": round(float(aperture), 3),
            "bokeh_shape": bokeh_shape,
            "effective_max_radius_px": scale_r,
        },
    )
    dof_rgb = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    return bokeh_stack, dof_rgb


def build_floating_title_shadow_rgba(
    title_rgba: Optional[np.ndarray],
    subtitle_rgba: Optional[np.ndarray],
    *,
    opacity: float = 0.34,
    blur_px: int = 12,
    offset_xy: tuple[int, int] = (0, 6),
) -> Optional[np.ndarray]:
    """Generate a soft dark drop shadow RGBA layer behind floating rigid typography."""
    alpha_sum: Optional[np.ndarray] = None
    for layer in (title_rgba, subtitle_rgba):
        if layer is not None and np.any(layer[:, :, 3] > 0):
            a = layer[:, :, 3].astype(np.float32) / 255.0
            alpha_sum = a if alpha_sum is None else np.maximum(alpha_sum, a)
    if alpha_sum is None:
        return None

    h, w = alpha_sum.shape[:2]
    dx, dy = int(offset_xy[0]), int(offset_xy[1])
    mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    shifted = cv2.warpAffine(alpha_sum, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    sigma = max(1.5, float(blur_px) * (min(h, w) / 1000.0))
    ksize = max(3, int(round(sigma * 4.0)) | 1)
    blurred = cv2.GaussianBlur(shifted, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    shadow_a = np.clip(np.rint(blurred * float(np.clip(opacity, 0.0, 0.85)) * 255.0), 0, 255).astype(np.uint8)
    if not np.any(shadow_a > 2):
        return None
    shadow_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    shadow_rgba[:, :, 3] = shadow_a
    return shadow_rgba


def _label_strip(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(28, min(44, int(round(h * 0.045))))
    font_scale = max(0.48, min(0.76, bar_h / 46.0))
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    box_w = min(w, tw + 24)
    cv2.rectangle(out, (0, 0), (box_w, bar_h), (16, 18, 22), -1)
    cv2.putText(
        out,
        text,
        (10, int(bar_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return out


class _ExactLamaInpainter:
    """Thin Big-LaMa wrapper with exact modulo-8 padding crop-back (zero 7px shift)."""

    def __init__(self, backend: InpaintBackend = "lama", device: str = "auto", max_side: int = 1280) -> None:
        self.backend = backend
        self.device_pref = device
        self.max_side = int(max_side)
        self._lama = None
        self._device: Optional[torch.device] = None

    def _load(self) -> torch.device:
        target = resolve_device(self.device_pref)
        if self._lama is not None and self._device == target:
            return target
        self.unload()
        from simple_lama_inpainting import SimpleLama

        self._lama = SimpleLama(device=target)
        self._device = target
        return target

    def unload(self) -> None:
        if self._lama is not None:
            try:
                if hasattr(self._lama, "model"):
                    self._lama.model.to("cpu")
            except Exception:
                pass
        self._lama = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def inpaint_band(self, seed_rgb: np.ndarray, mask_u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        h, w = seed_rgb.shape[:2]
        mask_bool = mask_u8 > 0
        if not np.any(mask_bool):
            return seed_rgb.copy(), {"backend": "noop", "peak_vram_mb": 0.0, "time_ms": 0.0}

        if self.backend == "opencv_fast":
            inp = PosterBackgroundInpainter(backend="opencv_fast", device="cpu", auto_unload=True)
            res = inp.inpaint(seed_rgb, mask_u8)
            out = res.inpainted_rgb.copy()
            out[~mask_bool] = seed_rgb[~mask_bool]
            return out, {
                "backend": "opencv_telea",
                "peak_vram_mb": 0.0,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        try:
            device = self._load()
            scale = min(1.0, float(self.max_side) / float(max(h, w)))
            if scale < 1.0:
                sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
                rgb_in = cv2.resize(seed_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
                m_in = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            else:
                sw, sh = w, h
                rgb_in, m_in = seed_rgb, mask_u8

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            pil_out = self._lama(Image.fromarray(rgb_in, mode="RGB"), Image.fromarray(m_in, mode="L"))
            out_arr = np.asarray(pil_out.convert("RGB"), dtype=np.uint8)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            else:
                peak_mb = 0.0

            # Exact crop-back removes SimpleLama right/bottom mod-8 padding!
            out_arr = out_arr[:sh, :sw]
            if (sh, sw) != (h, w):
                out_arr = cv2.resize(out_arr, (w, h), interpolation=cv2.INTER_LANCZOS4)

            dist_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
            soft = np.where(mask_bool, np.clip(dist_in / 3.0, 0.0, 1.0), 0.0).astype(np.float32)[:, :, None]
            blended = out_arr.astype(np.float32) * soft + seed_rgb.astype(np.float32) * (1.0 - soft)
            out_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            out_u8[~mask_bool] = seed_rgb[~mask_bool]
            return out_u8, {
                "backend": "lama_exact_mod8",
                "peak_vram_mb": round(peak_mb, 2),
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            inp = PosterBackgroundInpainter(backend="opencv_fast", device="cpu", auto_unload=True)
            res = inp.inpaint(seed_rgb, mask_u8)
            out = res.inpainted_rgb.copy()
            out[~mask_bool] = seed_rgb[~mask_bool]
            return out, {
                "backend": "opencv_telea_fallback",
                "fallback_error": f"{type(exc).__name__}: {exc}",
                "peak_vram_mb": 0.0,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }


def _narrow_band_disocclusion_inpaint(
    clean_scene_rgb: np.ndarray,
    visible_mask: np.ndarray,
    occluder_mask: np.ndarray,
    band_width_px: int,
    inpainter: _ExactLamaInpainter,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fill ONLY the narrow disocclusion band behind `occluder_mask` without foreground color bleeding."""
    occ = occluder_mask.astype(bool)
    vis = visible_mask.astype(bool) & (~occ)
    if not np.any(occ) or not np.any(vis):
        return clean_scene_rgb.copy(), {"backend": "noop", "band_ratio": 0.0, "peak_vram_mb": 0.0}

    extrap_rgb, dist_px = _nearest_valid_extrapolate(clean_scene_rgb, vis)
    blur_k = max(15, (band_width_px // 2) | 1)
    extrap_smooth = cv2.GaussianBlur(extrap_rgb, (blur_k, blur_k), blur_k * 0.35)
    seed_canvas = np.where(occ[:, :, None], extrap_smooth, clean_scene_rgb).astype(np.uint8)

    narrow_band = occ & (dist_px <= float(band_width_px))
    band_cov = float(np.mean(narrow_band))
    if band_cov < 0.0002:
        return seed_canvas, {"backend": "extrapolate_only", "band_ratio": round(band_cov, 5), "peak_vram_mb": 0.0}

    out_rgb, meta = inpainter.inpaint_band(seed_canvas, narrow_band.astype(np.uint8) * 255)
    out_rgb = np.where(vis[:, :, None], clean_scene_rgb, out_rgb).astype(np.uint8)
    return out_rgb, {
        **meta,
        "band_width_px": int(band_width_px),
        "band_ratio": round(band_cov, 5),
        "occluder_ratio": round(float(np.mean(occ)), 5),
    }


class LiveActionDepthEngine:
    """Track 1: Live-Action Cinema Depth Stratification + Linear-Light Bokeh Engine."""

    def __init__(self, device: str = "auto") -> None:
        self.device_pref = device
        self._depth_manager = DepthModelManager()

    def unload_gpu_models(self) -> None:
        self._depth_manager.unload_all()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_spatial_strata_alphas(
        self,
        clean_scene_rgb: np.ndarray,
        refined_closeness: np.ndarray,
        subject_alpha: Optional[np.ndarray],
        cfg: LiveActionDepthConfig,
    ) -> tuple[list[np.ndarray], list[str], dict[str, Any]]:
        """Build spatial layer alphas without ever slicing characters across depth thresholds.

        - `scene_mode == "character"` (default when `enable_subject_guidance=True`):
          - Valid `subject_alpha` -> locks the entire subject group into one intact `fg_subject`
            layer over `bg_scene` (`subject_locked_2plane`), preventing any cross-layer character tearing.
          - Invalid/missing `subject_alpha` -> degrades safely to `safe_single_plane` (`scene_plane`).
        - `scene_mode == "scenic"` (explicit landscape/architecture mode, or `enable_subject_guidance=False`):
          - Uses continuous multi-Otsu LDI stratification (1-4 strata) with RGB-guided edges.
        """
        h, w = clean_scene_rgb.shape[:2]
        d = refined_closeness

        if cfg.scene_mode == "character" and cfg.enable_subject_guidance:
            if subject_alpha is None:
                return (
                    [np.ones((h, w), dtype=np.float32)],
                    ["scene_plane"],
                    {
                        "strategy": "safe_single_plane",
                        "spatial_layer_count": 1,
                        "reason": "invalid_or_missing_subject_alpha",
                    },
                )
            return (
                [
                    np.ones((h, w), dtype=np.float32),
                    np.clip(subject_alpha, 0.0, 1.0).astype(np.float32),
                ],
                ["bg_scene", "fg_subject"],
                {
                    "strategy": "subject_locked_2plane",
                    "spatial_layer_count": 2,
                    "subject_coverage": round(float(np.mean(subject_alpha > 0.45)), 4),
                },
            )

        # Explicit scenic / architectural mode: continuous multi-Otsu LDI stratification
        gray = cv2.cvtColor(clean_scene_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g_rad = max(6, min(18, int(round(min(h, w) * 0.01))))
        k_m = max(5, int(round(min(h, w) * 0.006)) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m))

        req_k = None if int(cfg.num_spatial_layers) <= 0 else int(cfg.num_spatial_layers)
        cuts, strata_meta = _choose_adaptive_depth_strata(
            clean_scene_rgb,
            d,
            requested_layers=req_k,
        )
        num_spatial = len(cuts) + 1
        cum_alphas: list[np.ndarray] = [np.ones((h, w), dtype=np.float32)]
        for idx, thresh in enumerate(cuts):
            band = 0.04
            raw_soft = np.clip((d - (thresh - band)) / (2.0 * band), 0.0, 1.0)
            bin_m = (raw_soft > 0.5).astype(np.uint8) * 255
            bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, kern)
            bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, kern)
            guided = _guided_filter_1ch(gray, bin_m.astype(np.float32) / 255.0, radius=g_rad, eps=1.2e-3)
            a_soft = np.clip((guided - 0.14) / 0.72, 0.0, 1.0).astype(np.float32)
            if idx == 0 and subject_alpha is not None:
                a_soft = np.maximum(a_soft, np.clip(subject_alpha * 0.95, 0.0, 1.0))
            cum_alphas.append(a_soft)

        for k in range(len(cum_alphas) - 1, 0, -1):
            cum_alphas[k] = np.minimum(cum_alphas[k], cum_alphas[k - 1])

        name_presets = {
            1: ["scene_plane"],
            2: ["bg_far", "fg_near"],
            3: ["bg_far", "mid_scene", "fg_near"],
            4: ["bg_far", "mid_far", "mid_near", "fg_near"],
        }
        names = name_presets.get(num_spatial, [f"depth_layer_{i}" for i in range(num_spatial)])
        return cum_alphas, names, {"strategy": "multi_otsu_ldi", **strata_meta}

    def process_clean_scene(
        self,
        clean_scene_rgb: np.ndarray,
        *,
        title_rgba: Optional[np.ndarray] = None,
        subtitle_rgba: Optional[np.ndarray] = None,
        cfg: Optional[LiveActionDepthConfig] = None,
        source_path: Optional[str] = None,
        task_id: Optional[str] = None,
        vision_auditor: Optional[DeepSeekVisionSubjectAuditor] = None,
        vision_budget: Optional[VisionAssistBudget] = None,
        precomputed_raw_depth: Optional[np.ndarray] = None,
        precomputed_near_is_larger: bool = True,
        precomputed_subject_alpha: Optional[np.ndarray] = None,
        precomputed_person_instances: Optional[list[PersonInstance]] = None,
        local_segmenter: Optional[Any] = None,
    ) -> LiveActionDepthResult:
        """Build Track 1 live-action depth stack + optical Bokeh strictly from `clean_scene_rgb`."""
        started = time.perf_counter()
        if clean_scene_rgb.ndim != 3 or clean_scene_rgb.shape[2] != 3 or clean_scene_rgb.dtype != np.uint8:
            raise ValueError("LiveActionDepthEngine requires a uint8 RGB clean_scene image")

        cfg = cfg or LiveActionDepthConfig(device=self.device_pref)
        h, w = clean_scene_rgb.shape[:2]
        peak_vram_all = 0.0

        # 1. Depth Estimation on clean_scene_rgb (strictly text-free!)
        t_d = time.perf_counter()
        if precomputed_raw_depth is not None:
            raw_depth = np.asarray(precomputed_raw_depth, dtype=np.float32)
            near_is_larger = bool(precomputed_near_is_larger)
            depth_meta: dict[str, Any] = {"backend": "precomputed", "near_is_larger": near_is_larger}
        else:
            d_cfg = DepthConfig(
                model_key=cfg.depth_model,
                device=cfg.device,
                da3_process_res=int(cfg.da3_process_res),
            )
            d_res = self._depth_manager.predict(clean_scene_rgb, d_cfg)
            raw_depth = d_res.raw_depth
            near_is_larger = d_res.near_is_larger
            depth_meta = d_res.metadata_dict()
            peak_vram_all = max(peak_vram_all, float(d_res.peak_vram_mb))
            # Unload depth model BEFORE loading BiRefNet / Big-LaMa on 6 GB GPU
            self._depth_manager.unload_all()
        depth_ms = (time.perf_counter() - t_d) * 1000.0

        norm_closeness = normalize_raw_depth(raw_depth, near_is_larger=near_is_larger)

        # 2. Subject Segmentation on clean_scene_rgb
        # Flow: Local PersonInstanceDetector + Global BiRefNet -> [Optional DeepSeek Vision Audit]
        # -> [Local Re-detection & Zoomed Fine Segmentation on missed regions]
        # -> Person Completeness Rescue -> Validation with local fallback
        t_s = time.perf_counter()
        subject_alpha: Optional[np.ndarray] = None
        subject_meta: dict[str, Any] = {"enabled": cfg.enable_subject_guidance}
        if precomputed_subject_alpha is not None and precomputed_person_instances is None and cfg.vision_assist.mode == "off":
            cand_s = np.clip(np.asarray(precomputed_subject_alpha, dtype=np.float32), 0.0, 1.0)
            ok, reason = _validate_birefnet_mask(cand_s)
            subject_alpha = cand_s if ok else None
            subject_meta = {"backend": "precomputed", "valid": ok, "reject_reason": reason}
        elif cfg.enable_subject_guidance:
            # 2a. Local person instance detection FIRST (~642 MiB) and unload before loading BiRefNet_lite
            person_instances: list[PersonInstance] = []
            person_det_meta: dict[str, Any] = {"skipped": True}
            if precomputed_person_instances is not None:
                person_instances = list(precomputed_person_instances)
                person_det_meta = {"backend": "precomputed", "persons_detected": len(person_instances)}
            elif cfg.scene_mode == "character" and cfg.enable_person_completeness_guard:
                pdet = PersonInstanceDetector(device=cfg.device, max_side=1024, auto_unload=True)
                try:
                    person_instances, person_det_meta = pdet.detect_persons(clean_scene_rgb)
                    peak_vram_all = max(peak_vram_all, float(person_det_meta.get("peak_vram_mb", 0.0)))
                finally:
                    pdet.unload()

            # 2b. Global BiRefNet_lite segmentation (or precomputed subject alpha for offline tests)
            seg = (
                local_segmenter
                if local_segmenter is not None
                else BiRefNetSubjectSegmenter(device=cfg.device, input_size=1024, auto_unload=False)
            )
            try:
                if precomputed_subject_alpha is not None:
                    cand_s = np.clip(np.asarray(precomputed_subject_alpha, dtype=np.float32), 0.0, 1.0)
                    s_meta: dict[str, Any] = {"backend": "precomputed", "peak_vram_mb": 0.0}
                else:
                    cand_s, s_meta = seg.predict_alpha(clean_scene_rgb, depth_closeness=norm_closeness)
                    peak_vram_all = max(peak_vram_all, float(s_meta.get("peak_vram_mb", 0.0)))

                ok, reason = _validate_birefnet_mask(cand_s)
                cand_s_local_snapshot = cand_s.copy()
                ok_local_snapshot = ok

                # 2c..2e. Unified cloud-guided + local person-completeness modification stage.
                # Keep local snapshot before ANY cloud-guided edit; validate ONCE after all edits
                # complete so a failed missed-region edit reverts immediately even when person_instances is empty!
                vision_audit_meta: dict[str, Any] = {"source": "skipped", "reason": "mode_off"}
                missed_redet_meta: dict[str, Any] = {"skipped": True}
                missed_seg_meta: dict[str, Any] = {"skipped": True}
                rescue_meta: dict[str, Any] = {"skipped": True}
                forced_include_ids: set[int] = set()
                forced_exclude_ids: set[int] = set()
                modified_by_assist = False

                if cfg.scene_mode == "character" and cfg.vision_assist.mode != "off":
                    auditor = (
                        vision_auditor
                        if vision_auditor is not None
                        else DeepSeekVisionSubjectAuditor(cfg.vision_assist, budget=vision_budget)
                    )
                    audit_dec = auditor.audit(
                        clean_scene_rgb,
                        cand_s,
                        person_instances,
                        subject_valid=ok,
                        task_id=task_id,
                    )
                    vision_audit_meta = audit_dec.to_dict()
                    forced_include_ids = set(audit_dec.include_box_ids)
                    forced_exclude_ids = set(audit_dec.exclude_box_ids)

                    # 2d. Local targeted re-detection & fine segmentation for regions missed by Mask R-CNN
                    if audit_dec.missed_subject_boxes_xyxy:
                        unresolved_boxes: list[tuple[int, int, int, int]] = []
                        # Strict single-model 6 GB VRAM safety: unload BiRefNet before running local Mask R-CNN crops
                        if precomputed_person_instances is None and hasattr(seg, "unload"):
                            seg.unload()
                            pdet_loc = PersonInstanceDetector(device=cfg.device, max_side=1024, auto_unload=True)
                            try:
                                new_persons, missed_redet_meta = pdet_loc.detect_persons_in_regions(
                                    clean_scene_rgb,
                                    audit_dec.missed_subject_boxes_xyxy,
                                    score_threshold=0.25,
                                )
                                peak_vram_all = max(peak_vram_all, float(missed_redet_meta.get("peak_vram_mb", 0.0)))
                            finally:
                                pdet_loc.unload()
                        else:
                            new_persons = []
                            missed_redet_meta = {
                                "regions_checked": len(audit_dec.missed_subject_boxes_xyxy),
                                "persons_found": 0,
                                "skipped_precomputed": True,
                            }

                        # Register newly detected persons & mark them for completeness rescue
                        for np_inst in new_persons:
                            person_instances.append(np_inst)
                            forced_include_ids.add(len(person_instances))

                        # Any missed box NOT covered by a newly detected local person gets local zoomed BiRefNet
                        for rbox in audit_dec.missed_subject_boxes_xyxy:
                            rx0, ry0, rx1, ry1 = rbox
                            r_area = max(1, (rx1 - rx0) * (ry1 - ry0))
                            matched = False
                            for np_inst in new_persons:
                                bx0, by0, bx1, by1 = np_inst.bbox_xyxy
                                inter = max(0, min(rx1, bx1) - max(rx0, bx0)) * max(0, min(ry1, by1) - max(ry0, by0))
                                if (float(inter) / float(r_area)) >= 0.20:
                                    matched = True
                                    break
                            if not matched:
                                unresolved_boxes.append(rbox)

                        if unresolved_boxes:
                            cand_s, missed_seg_meta = segment_missed_subject_regions(
                                clean_scene_rgb,
                                cand_s,
                                unresolved_boxes,
                                segmenter=seg,
                            )
                            modified_by_assist = True

                # 2e. Existing local person-completeness rescue (with optional guided include/exclude)
                if (ok or forced_include_ids or modified_by_assist) and person_instances and cfg.enable_person_completeness_guard:
                    cand_s, rescue_meta = complete_subject_alpha_with_persons(
                        clean_scene_rgb,
                        cand_s,
                        person_instances,
                        segmenter=seg,
                        forced_include_ids=forced_include_ids or None,
                        forced_exclude_ids=forced_exclude_ids or None,
                    )
                    modified_by_assist = True

                # Unified post-modification validation & guaranteed fallback to local snapshot
                assist_reverted_reason: Optional[str] = None
                if modified_by_assist:
                    ok_post, reason_post = _validate_birefnet_mask(cand_s)
                    if ok_post:
                        ok, reason = True, None
                    elif ok_local_snapshot:
                        cand_s = cand_s_local_snapshot
                        ok, reason = True, None
                        assist_reverted_reason = reason_post
                        rescue_meta["reverted_to_local_snapshot"] = reason_post
                    else:
                        ok, reason = ok_post, f"post_rescue_{reason_post}"

                subject_alpha = cand_s if ok else None
                subject_meta = {
                    **s_meta,
                    "valid": ok,
                    "reject_reason": reason,
                    "vision_assist_reverted": bool(assist_reverted_reason),
                    "vision_assist_revert_reason": assist_reverted_reason,
                    "person_detector": person_det_meta,
                    "vision_assist": vision_audit_meta,
                    "missed_region_redetection": missed_redet_meta,
                    "missed_region_segmentation": missed_seg_meta,
                    "person_completeness_rescue": rescue_meta,
                }
            finally:
                if hasattr(seg, "unload"):
                    seg.unload()
        subject_ms = (time.perf_counter() - t_s) * 1000.0

        # 3. Subject-Guided Continuous Depth Refinement
        refined_closeness, fusion_meta = fuse_depth_with_subject(
            clean_scene_rgb,
            norm_closeness,
            subject_alpha,
            subject_depth_coherence=cfg.subject_depth_coherence,
            subject_depth_separation=cfg.subject_depth_separation,
        )
        depth_vis = colorize_depth_closeness(refined_closeness)

        # 4. Subject-Aware LDI Continuous Multi-Layer Construction + Exact Mod-8 Narrow-Band Inpainting
        t_l = time.perf_counter()
        cum_alphas, layer_names, strata_meta = self._build_spatial_strata_alphas(
            clean_scene_rgb, refined_closeness, subject_alpha, cfg
        )
        num_spatial = len(cum_alphas)
        band_px = max(24, min(96, int(round(float(cfg.max_shift_ratio) * float(max(h, w)) * 2.15))))
        inpainter = _ExactLamaInpainter(
            backend=cfg.inpaint_backend,
            device=cfg.device,
            max_side=int(cfg.max_lama_side),
        )
        layers: list[ParallaxLayer] = []
        inpaint_reports: list[dict[str, Any]] = []
        bg_depth_01: Optional[np.ndarray] = None
        prev_z = 0.0

        try:
            for k in range(num_spatial):
                is_bg = k == 0
                a_self = cum_alphas[k]
                a_next = cum_alphas[k + 1] if (k + 1) < num_spatial else None
                vis_mask = (a_self > 0.45) & (a_next <= 0.45 if a_next is not None else True)

                if a_next is not None and np.any(a_next > 0.05):
                    # Include faint hair/edge semi-transparent fringe (>0.05) + 5px outward margin
                    # so ZERO foreground hair/clothing pixels leak into background extrapolation/LaMa!
                    occ_bin = (a_next > 0.05).astype(np.uint8)
                    occ_dil = cv2.dilate(
                        occ_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    ).astype(bool)
                    vis_strict = (a_self > 0.02) & (~occ_dil)
                    layer_rgb, inp_info = _narrow_band_disocclusion_inpaint(
                        clean_scene_rgb,
                        visible_mask=vis_strict,
                        occluder_mask=occ_dil,
                        band_width_px=band_px,
                        inpainter=inpainter,
                    )
                    peak_vram_all = max(peak_vram_all, float(inp_info.get("peak_vram_mb", 0.0)))
                else:
                    layer_rgb = clean_scene_rgb.copy()
                    inp_info = {"backend": "noop_top_spatial", "band_ratio": 0.0, "peak_vram_mb": 0.0}
                inpaint_reports.append({"layer": layer_names[k], **inp_info})

                if not is_bg:
                    layer_rgb = _bleed_rgb_across_alpha_edge(layer_rgb, a_self, bleed_px=4)

                if np.any(vis_mask):
                    d_vals = refined_closeness[vis_mask]
                    z_med = float(np.median(d_vals))
                    z_lo = float(np.percentile(d_vals, 4.0))
                    z_hi = float(np.percentile(d_vals, 96.0))
                else:
                    z_med = (k + 0.5) / float(num_spatial)
                    z_lo, z_hi = max(0.0, z_med - 0.12), min(1.0, z_med + 0.12)

                if k == 0:
                    z_clamped = float(np.clip(z_med, 0.06, 0.36))
                else:
                    z_clamped = float(np.clip(max(z_med, prev_z + 0.15), 0.22, 0.84))
                prev_z = z_clamped

                # Independent extrapolated depth map per layer (prevents depth-cliff tearing!)
                layer_d, _ = _nearest_valid_extrapolate(refined_closeness, vis_mask)
                layer_d = np.clip(layer_d, z_lo, z_hi).astype(np.float32)
                layer_d = cv2.GaussianBlur(layer_d, (19, 19), 5.0)
                if is_bg:
                    bg_depth_01 = layer_d

                a_u8 = np.clip(np.rint(a_self * 255.0), 0, 255).astype(np.uint8)
                layer_rgba = np.concatenate([layer_rgb, a_u8[:, :, None]], axis=-1)
                # Lock character shape (no intra-layer pixel depth stretching) while keeping bokeh eligibility
                allow_warp = layer_names[k] != "fg_subject"
                layers.append(
                    ParallaxLayer(
                        name=layer_names[k],
                        rgba=layer_rgba,
                        closeness=round(z_clamped, 4),
                        is_background=is_bg,
                        is_rigid=False,
                        depth_map_01=layer_d,
                        allow_depth_warp=allow_warp,
                        metadata={
                            "stratum_index": k,
                            "visible_coverage": round(float(np.mean(vis_mask)), 5),
                            "alpha_coverage": round(float(np.mean(a_self > 0.45)), 5),
                            "depth_range": [round(z_lo, 4), round(z_hi, 4)],
                            "allow_depth_warp": allow_warp,
                            "inpaint": inp_info,
                        },
                    )
                )
        finally:
            if cfg.auto_unload:
                inpainter.unload()

        # 5. Optional Soft Drop Shadow + Rigid Floating Subtitle & Main Title Layers
        has_title = bool(title_rgba is not None and np.any(title_rgba[:, :, 3] > 0))
        has_subtitle = bool(subtitle_rgba is not None and np.any(subtitle_rgba[:, :, 3] > 0))
        if cfg.enable_title_drop_shadow and (has_title or has_subtitle):
            shadow_rgba = build_floating_title_shadow_rgba(
                title_rgba,
                subtitle_rgba,
                opacity=cfg.title_shadow_opacity,
                blur_px=cfg.title_shadow_blur_px,
                offset_xy=cfg.title_shadow_offset_px,
            )
            if shadow_rgba is not None:
                z_sh = float(np.clip(max(prev_z + 0.08, 0.84), 0.84, 0.89))
                layers.append(
                    ParallaxLayer(
                        name="title_drop_shadow",
                        rgba=shadow_rgba,
                        closeness=round(z_sh, 4),
                        is_background=False,
                        is_rigid=True,
                        depth_map_01=None,
                        allow_depth_warp=False,
                        metadata={"opacity": cfg.title_shadow_opacity, "blur_px": cfg.title_shadow_blur_px},
                    )
                )

        if has_subtitle and subtitle_rgba is not None:
            layers.append(
                ParallaxLayer(
                    name="subtitle_foreground",
                    rgba=subtitle_rgba.copy(),
                    closeness=0.91,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "subtitle"},
                )
            )
        if has_title and title_rgba is not None:
            layers.append(
                ParallaxLayer(
                    name="title_foreground",
                    rgba=title_rgba.copy(),
                    closeness=0.96,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "title"},
                )
            )

        layer_ms = (time.perf_counter() - t_l) * 1000.0
        sharp_stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=layers,
            source_type="live_action_depth_layers",
            source_path=source_path,
            background_depth_01=bg_depth_01,
            metadata={
                "track": "live_action_cinema",
                "spatial_layer_count": num_spatial,
                "total_layer_count": len(layers),
                "strata_meta": strata_meta,
                "band_width_px": band_px,
                "inpaint_reports": inpaint_reports,
            },
        )

        # 6. Cinema Linear-Light Layered Optical Bokeh (ZERO foreground color bleeding!)
        t_b = time.perf_counter()
        if cfg.focus_depth is not None:
            focus_z = float(np.clip(cfg.focus_depth, 0.0, 1.0))
            focus_mode = "user_specified"
        else:
            focus_z, focus_mode = estimate_auto_focus_depth(refined_closeness, subject_alpha)

        alt_bokeh_rgb: Optional[np.ndarray] = None
        alt_focus_z = focus_z
        if cfg.enable_optical_bokeh and cfg.aperture > 1e-3:
            bokeh_stack, dof_bokeh_rgb = render_layered_cinema_bokeh(
                sharp_stack,
                focus_depth=focus_z,
                aperture=cfg.aperture,
                dof_deadzone=cfg.dof_deadzone,
                max_bokeh_radius_px=cfg.max_bokeh_radius_px,
                highlight_boost=cfg.bokeh_highlight_boost,
                bokeh_shape=cfg.bokeh_shape,
                bokeh_bins=cfg.bokeh_bins,
            )
            if cfg.generate_rack_focus_panel:
                alt_focus_z = 0.14 if focus_z >= 0.45 else 0.80
                _, alt_bokeh_rgb = render_layered_cinema_bokeh(
                    sharp_stack,
                    focus_depth=alt_focus_z,
                    aperture=cfg.aperture,
                    dof_deadzone=cfg.dof_deadzone,
                    max_bokeh_radius_px=cfg.max_bokeh_radius_px,
                    highlight_boost=cfg.bokeh_highlight_boost,
                    bokeh_shape=cfg.bokeh_shape,
                    bokeh_bins=cfg.bokeh_bins,
                )
        else:
            bokeh_stack = sharp_stack
            dof_bokeh_rgb = sharp_stack.composite_rgb() if cfg.generate_diagnostics else clean_scene_rgb
        bokeh_ms = (time.perf_counter() - t_b) * 1000.0

        # 7. Build Visual Diagnostic Panels (skipped in compact production mode to save CPU & RAM)
        if cfg.generate_diagnostics:
            sharp_comp = sharp_stack.composite_rgb()
            p_max = max(256, int(cfg.preview_max_dim))
            scale_p = min(1.0, float(p_max) / float(max(h, w)))
            pw, ph = max(64, int(round(w * scale_p))), max(64, int(round(h * scale_p)))
            sep = np.full((ph, 4, 3), 24, dtype=np.uint8)

            def _rs(im: np.ndarray) -> np.ndarray:
                return cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA) if scale_p < 1.0 else im

            cur_lbl = (
                f"2. Layered Blur (Focus z={focus_z:.2f}, Blur={cfg.aperture:.2f})"
                if (cfg.enable_optical_bokeh and cfg.aperture > 1e-3)
                else "2. Sharp Output (Blur Off)"
            )
            panels = [
                _label_strip(_rs(sharp_comp), "1. Sharp Stack (All-in-Focus)"),
                sep,
                _label_strip(_rs(dof_bokeh_rgb), cur_lbl),
            ]
            if alt_bokeh_rgb is not None:
                panels.extend([sep, _label_strip(_rs(alt_bokeh_rgb), f"3. Alt Focus (z={alt_focus_z:.2f})")])
            rack_panel = np.concatenate(panels, axis=1)

            # Render 3-angle stereo parallax grid using target_stack
            from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view

            target_stack = bokeh_stack if cfg.enable_optical_bokeh else sharp_stack
            grid_dim = min(p_max, 840)
            p_left = render_multilayer_parallax_view(
                target_stack,
                yaw_deg=-abs(cfg.preview_yaw_deg),
                pitch_deg=cfg.preview_pitch_deg,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                preview_max_dim=grid_dim,
            )
            p_center = render_multilayer_parallax_view(
                target_stack,
                yaw_deg=0.0,
                pitch_deg=0.0,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                preview_max_dim=grid_dim,
            )
            p_right = render_multilayer_parallax_view(
                target_stack,
                yaw_deg=abs(cfg.preview_yaw_deg),
                pitch_deg=cfg.preview_pitch_deg,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                preview_max_dim=grid_dim,
            )
            gh = p_center.shape[0]
            gsep = np.full((gh, 4, 3), 24, dtype=np.uint8)
            parallax_grid = np.concatenate(
                [
                    _label_strip(p_left, f"Left (-{abs(cfg.preview_yaw_deg):.0f} deg)"),
                    gsep,
                    _label_strip(p_center, "Center (0 deg)"),
                    gsep,
                    _label_strip(p_right, f"Right (+{abs(cfg.preview_yaw_deg):.0f} deg)"),
                ],
                axis=1,
            )
        else:
            rack_panel = np.zeros((1, 1, 3), dtype=np.uint8)
            parallax_grid = np.zeros((1, 1, 3), dtype=np.uint8)

        total_ms = (time.perf_counter() - started) * 1000.0
        metrics = {
            "width": w,
            "height": h,
            "scene_mode": cfg.scene_mode,
            "depth_model": cfg.depth_model,
            "spatial_layer_count": num_spatial,
            "total_layer_count": len(layers),
            "strategy": strata_meta.get("strategy", "multi_otsu_ldi"),
            "subject_valid": subject_alpha is not None,
            "max_shift_ratio": float(cfg.max_shift_ratio),
            "focus_depth_used": round(focus_z, 4),
            "focus_mode": focus_mode,
            "aperture": round(float(cfg.aperture), 3),
            "bokeh_enabled": bool(cfg.enable_optical_bokeh and cfg.aperture > 1e-3),
            "bokeh_shape": cfg.bokeh_shape,
            "has_title_layer": has_title,
            "has_subtitle_layer": has_subtitle,
            "peak_vram_mb": round(peak_vram_all, 2),
            "depth_ms": round(depth_ms, 2),
            "subject_ms": round(subject_ms, 2),
            "layer_build_ms": round(layer_ms, 2),
            "bokeh_render_ms": round(bokeh_ms, 2),
            "total_time_ms": round(total_ms, 2),
        }
        report = {
            "engine": "LiveActionDepthEngine",
            "track": "live_action_cinema",
            "version": "1.1.0",
            "config": cfg.to_dict(),
            "metrics": metrics,
            "depth_meta": depth_meta,
            "subject_meta": subject_meta,
            "fusion_meta": fusion_meta,
            "strata_meta": strata_meta,
            "inpaint_reports": inpaint_reports,
            "layers": [
                {
                    "index": idx,
                    "name": ly.name,
                    "closeness": ly.closeness,
                    "is_background": ly.is_background,
                    "is_rigid": ly.is_rigid,
                    "allow_depth_warp": ly.allow_depth_warp,
                    "has_depth_map": ly.depth_map_01 is not None,
                    "active_ratio": round(float(np.mean(ly.rgba[:, :, 3] > 12)), 5),
                }
                for idx, ly in enumerate(layers)
            ],
        }
        return LiveActionDepthResult(
            raw_depth=raw_depth,
            refined_closeness=refined_closeness,
            depth_vis_rgb=depth_vis,
            subject_alpha=subject_alpha,
            sharp_stack=sharp_stack,
            bokeh_stack=bokeh_stack,
            dof_bokeh_rgb=dof_bokeh_rgb,
            rack_focus_panel_rgb=rack_panel,
            parallax_grid_rgb=parallax_grid,
            focus_depth_used=focus_z,
            metrics=metrics,
            report=report,
        )

    def process_from_dirs(
        self,
        clean_dir: Path,
        *,
        title_dir: Optional[Path] = None,
        cfg: Optional[LiveActionDepthConfig] = None,
        task_id: Optional[str] = None,
        vision_auditor: Optional[DeepSeekVisionSubjectAuditor] = None,
        vision_budget: Optional[VisionAssistBudget] = None,
    ) -> LiveActionDepthResult:
        """Load `clean_scene.png` (and optional `title_rgba.png` / `subtitle_rgba.png`) from directories."""
        clean_path = clean_dir / "clean_scene.png"
        if not clean_path.is_file():
            raise FileNotFoundError(f"未找到 clean_scene.png: {clean_path}")
        clean_rgb = read_image_rgb(clean_path)

        # Auto-discover linked title_dir from clean_scene_manifest.json if not provided
        resolved_title_dir = title_dir
        if resolved_title_dir is None:
            cm_path = clean_dir / "clean_scene_manifest.json"
            if cm_path.is_file():
                try:
                    cm = json.loads(cm_path.read_text(encoding="utf-8"))
                    td_str = cm.get("title_dir")
                    if td_str and Path(td_str).is_dir():
                        resolved_title_dir = Path(td_str)
                except Exception:
                    resolved_title_dir = None

        title_rgba = None
        subtitle_rgba = None
        if resolved_title_dir is not None:
            tp = resolved_title_dir / "title_rgba.png"
            sp = resolved_title_dir / "subtitle_rgba.png"
            cp = resolved_title_dir / "combined_rgba.png"
            if tp.is_file():
                title_rgba = read_image_rgba(tp)
            elif cp.is_file():
                title_rgba = read_image_rgba(cp)
            if sp.is_file():
                subtitle_rgba = read_image_rgba(sp)

        return self.process_clean_scene(
            clean_rgb,
            title_rgba=title_rgba,
            subtitle_rgba=subtitle_rgba,
            cfg=cfg,
            source_path=str(clean_path),
            task_id=task_id or clean_dir.name,
            vision_auditor=vision_auditor,
            vision_budget=vision_budget,
        )

    @staticmethod
    def export(
        out_dir: Path,
        result: LiveActionDepthResult,
        *,
        clean_scene_path: Optional[Path] = None,
        title_dir: Optional[Path] = None,
    ) -> Path:
        """Export standardized Live-Action Cinema Depth & Bokeh asset bundle."""
        out_dir.mkdir(parents=True, exist_ok=True)
        layers_dir = out_dir / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)
        bokeh_layers_dir = out_dir / "bokeh_layers"
        bokeh_layers_dir.mkdir(parents=True, exist_ok=True)

        write_depth_16bit_png(out_dir / "refined_depth_16bit.png", result.refined_closeness)
        write_image_rgb(out_dir / "depth_vis.png", result.depth_vis_rgb)
        if result.subject_alpha is not None:
            write_mask_uint8(
                out_dir / "subject_alpha.png",
                np.clip(np.rint(result.subject_alpha * 255.0), 0, 255).astype(np.uint8),
            )
        write_image_rgb(out_dir / "dof_bokeh.png", result.dof_bokeh_rgb)
        write_image_rgb(out_dir / "rack_focus_panel.png", result.rack_focus_panel_rgb)
        write_image_rgb(out_dir / "parallax_grid.png", result.parallax_grid_rgb)

        layer_entries = []
        for idx, ly in enumerate(result.sharp_stack.layers):
            rgba_rel = f"layers/{idx:02d}_{ly.name}.png"
            write_image_rgba(out_dir / rgba_rel, ly.rgba)
            depth_rel = None
            if ly.depth_map_01 is not None:
                depth_rel = f"layers/{idx:02d}_{ly.name}_depth16.png"
                write_depth_16bit_png(out_dir / depth_rel, ly.depth_map_01)
            layer_entries.append({
                "index": idx,
                "name": ly.name,
                "rgba_file": rgba_rel,
                "depth_16bit_file": depth_rel,
                "closeness": ly.closeness,
                "is_background": ly.is_background,
                "is_rigid": ly.is_rigid,
                "allow_depth_warp": ly.allow_depth_warp,
            })

        bokeh_layer_entries = []
        for idx, ly in enumerate(result.bokeh_stack.layers):
            rgba_rel = f"bokeh_layers/{idx:02d}_{ly.name}.png"
            write_image_rgba(out_dir / rgba_rel, ly.rgba)
            bokeh_layer_entries.append({
                "index": idx,
                "name": ly.name,
                "rgba_file": rgba_rel,
                "closeness": ly.closeness,
                "is_background": ly.is_background,
                "is_rigid": ly.is_rigid,
                "allow_depth_warp": ly.allow_depth_warp,
            })

        manifest_path = out_dir / "depth_scene_manifest.json"
        payload = {
            "version": "1.0.0",
            "track": "live_action_cinema",
            "engine": "LiveActionDepthEngine",
            "clean_scene_path": str(clean_scene_path) if clean_scene_path else None,
            "clean_scene_sha256": compute_sha256(clean_scene_path) if (clean_scene_path and clean_scene_path.is_file()) else None,
            "title_dir": str(title_dir) if title_dir else None,
            "width": int(result.refined_closeness.shape[1]),
            "height": int(result.refined_closeness.shape[0]),
            "depth_encoding": {"type": "uint16_normalized_closeness", "near": 65535, "far": 0},
            "files": {
                "refined_depth_16bit": "refined_depth_16bit.png",
                "depth_vis": "depth_vis.png",
                "subject_alpha": "subject_alpha.png" if result.subject_alpha is not None else None,
                "dof_bokeh": "dof_bokeh.png",
                "rack_focus_panel": "rack_focus_panel.png",
                "parallax_grid": "parallax_grid.png",
            },
            "sharp_layers": layer_entries,
            "bokeh_layers": bokeh_layer_entries,
            **result.report,
        }
        write_json(manifest_path, payload)
        return manifest_path


def find_existing_clean_scene_dir(
    asset_or_stem: str,
    *,
    preferred_scope: str = "all_text",
    outputs_root: Optional[Path] = None,
) -> Optional[Path]:
    """Find the freshest existing CleanScene output directory for `asset_or_stem`."""
    from poster_engine.config import default_outputs_root

    root = outputs_root or default_outputs_root()
    if not root.is_dir():
        return None

    scopes = [preferred_scope, "all_text", "title_only"]
    seen_s: list[str] = []
    for s in scopes:
        if s not in seen_s:
            seen_s.append(s)

    bases = [root / "clean_scenes", root / "clean_scene_validation"]
    verified: list[tuple[int, float, Path]] = []
    for prio, sc in enumerate(seen_s):
        for base in bases:
            cand = base / f"{asset_or_stem}_{sc}"
            mf = cand / "clean_scene_manifest.json"
            if (cand / "clean_scene.png").is_file() and mf.is_file():
                verified.append((prio, -mf.stat().st_mtime, cand))

    if not verified:
        return None
    verified.sort(key=lambda item: (item[0], item[1]))
    return verified[0][2]
