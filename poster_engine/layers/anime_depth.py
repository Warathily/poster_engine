"""Track 2: Anime Movie & TV Anime Multiplane Depth Stratification Engine.

Built specifically for 2D/2.5D anime key visuals, cel-shaded TV anime, Ghibli/Shinkai
painterly films, and flat-color graphic anime posters — decoupled from Track 1
live-action cinema depth (`live_action_depth.py`).

Core Multiplane Camera (Cel-Stand) Principles:
1. Consume clean_scene.png (text-removed) + independent rigid title_rgba / subtitle_rgba.
2. Classify backdrop style automatically (`graphic_flat` | `cel_multiplane` | `painterly_scenic`):
   - `graphic_flat` (e.g. white paper / solid flat color): locks `bg_scene` shape
     (`allow_depth_warp=False`) and uses clean boundary-color infill so LaMa never
     produces muddy gray smudges on pure white or flat graphic backgrounds.
   - `cel_multiplane` & `painterly_scenic`: uses heavily smoothed low-frequency
     depth on `bg_scene` so straight anime architectural lines never wobble, while
     applying strict `alpha > 0.05` + 11x11 dilated Big-LaMa narrow-band inpainting.
3. Rigid cel-card character layers (`allow_depth_warp=False`, `is_rigid=False`):
   - Never slice a single connected character by depth thresholds.
   - Preserve crisp ink line-art edges (`refine_anime_cel_alpha`) without muddy halos.
   - When multiple disconnected character/prop islands sit at clearly distinct depth
     planes (evaluated via combined DA3 depth + ground-y + scale), separate them cleanly
     into `mid_character` + `fg_character` rigid cel cards (`anime_cel_3plane`).
4. Optional standalone DeepSeek Vision audit (`domain="anime"`, off by default) catches
   missed characters/weapons/instruments and hands boxes strictly to local zoomed BiRefNet.
5. Single-model sequential load/unload for 6 GB VRAM safety (RTX 3060 Laptop).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Literal, Optional

import cv2
import numpy as np

from poster_engine.config import DepthConfig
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
from poster_engine.layers.inpainting import InpaintBackend
from poster_engine.layers.ldi_reconstructor import (
    _bleed_rgb_across_alpha_edge,
    _nearest_valid_extrapolate,
)
from poster_engine.layers.live_action_depth import (
    BokehShape,
    DepthModelChoice,
    _ExactLamaInpainter,
    _narrow_band_disocclusion_inpaint,
    build_floating_title_shadow_rgba,
    colorize_depth_closeness,
    estimate_auto_focus_depth,
    fuse_depth_with_subject,
    normalize_raw_depth,
    render_layered_cinema_bokeh,
)
from poster_engine.layers.reconstructor import _validate_birefnet_mask
from poster_engine.layers.seethrough_backend import (
    MultiLayerStack,
    ParallaxLayer,
    load_seethrough_psd,
)
from poster_engine.layers.subject_seg import (
    BiRefNetSubjectSegmenter,
    segment_missed_subject_regions,
)
from poster_engine.layers.vision_assist import (
    DeepSeekVisionSubjectAuditor,
    VisionAssistBudget,
    VisionAssistConfig,
)

AnimeBackdropStyle = Literal["auto", "graphic_flat", "cel_multiplane", "painterly_scenic"]


@dataclass
class AnimeDepthConfig:
    """Configuration for Track 2: Anime Movie & TV Anime Multiplane Depth Engine."""

    backdrop_style: AnimeBackdropStyle = "auto"  # auto-classifies graphic_flat / cel_multiplane / painterly_scenic
    depth_model: DepthModelChoice = "da3_small"
    device: str = "auto"
    da3_process_res: int = 504

    # Subject segmentation & cel-card multiplane splitting
    enable_subject_guidance: bool = True
    enable_multiplane_split: bool = True  # splits clearly separated disconnected character islands into mid + fg cel planes
    max_character_planes: int = 2  # 1 -> bg + fg (2 spatial layers); 2 -> bg + mid + fg (up to 3 spatial layers)
    min_plane_separation: float = 0.16  # minimum composite depth gap to promote disconnected islands to 2 cel planes
    cel_edge_tightness: float = 0.08  # trims weak alpha haze [0..0.08] for crisp ink outlines without jaggies
    vision_assist: VisionAssistConfig = field(
        default_factory=lambda: VisionAssistConfig(mode="off", domain="anime")
    )

    # Disocclusion inpainting & parallax shift
    max_shift_ratio: float = 0.010
    inpaint_backend: InpaintBackend = "lama"
    max_lama_side: int = 1280
    enable_bg_depth_warp: bool = False  # False by default for anime: prevents stretching background Titans/characters/architecture!
    bg_depth_smooth_sigma: float = 12.0  # used only when enable_bg_depth_warp=True on painterly scenic backdrops

    # Subtle background-only optical softness (anime defaults OFF / very gentle so line-art stays sharp)
    enable_background_blur: bool = False
    blur_intensity: float = 0.30  # artistic control [0.0..1.0], never labeled as physical lens f-stop
    focus_depth: Optional[float] = None
    dof_deadzone: float = 0.08
    max_blur_radius_px: int = 16
    blur_shape: BokehShape = "disc"
    blur_bins: int = 5

    # Floating rigid typography (supports Japanese vertical/artistic titles)
    enable_title_drop_shadow: bool = False
    title_shadow_opacity: float = 0.28
    title_shadow_blur_px: int = 10
    title_shadow_offset_px: tuple[int, int] = (0, 5)

    # Preview & VRAM discipline
    generate_diagnostics: bool = True  # False skips unused CPU preview/parallax_grid renders for fast production export
    preview_yaw_deg: float = 10.0
    preview_pitch_deg: float = 0.0
    preview_max_dim: int = 960
    auto_unload: bool = True

    @classmethod
    def anti_tear_debug(cls, **overrides: Any) -> "AnimeDepthConfig":
        """Conservative anti-tear anime cel-stand baseline (rigid cel cutouts, clean flat infill, blur off)."""
        base = dict(
            backdrop_style="auto",
            depth_model="da3_small",
            device="cuda",
            da3_process_res=504,
            enable_subject_guidance=True,
            enable_multiplane_split=True,
            max_character_planes=2,
            max_shift_ratio=0.009,
            enable_background_blur=False,
            enable_title_drop_shadow=False,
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
class AnimeDepthResult:
    """Complete artifacts from Track 2 Anime Multiplane Depth Engine."""

    raw_depth: np.ndarray  # float32 (H, W)
    refined_closeness: np.ndarray  # float32 (H, W) in [0, 1]
    depth_vis_rgb: np.ndarray  # uint8 (H, W, 3)
    subject_alpha: Optional[np.ndarray]  # float32 (H, W) in [0, 1] or None
    sharp_stack: MultiLayerStack
    bokeh_stack: MultiLayerStack
    dof_bokeh_rgb: np.ndarray
    rack_focus_panel_rgb: np.ndarray
    parallax_grid_rgb: np.ndarray
    focus_depth_used: float
    backdrop_style: str
    metrics: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


def classify_anime_backdrop(
    clean_scene_rgb: np.ndarray,
    subject_alpha: Optional[np.ndarray] = None,
) -> tuple[str, dict[str, Any]]:
    """Classify anime poster backdrop into `graphic_flat`, `cel_multiplane`, or `painterly_scenic`.

    Prevents continuous depth warping and LaMa smudging on white-paper / flat-color graphic
    posters (e.g. The First Slam Dunk, Cyberpunk: Edgerunners) while allowing gentle
    low-frequency sky/landscape relief on Shinkai/Ghibli painterly backdrops.
    """
    h, w = clean_scene_rgb.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small = cv2.resize(clean_scene_rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    if subject_alpha is not None:
        a_s = cv2.resize(
            np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        bg_mask = a_s < 0.25
    else:
        bg_mask = np.ones((sh, sw), dtype=bool)

    bg_ratio = float(np.mean(bg_mask))
    if bg_ratio < 0.06:
        bg_mask = np.ones((sh, sw), dtype=bool)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gmag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    bg_g = gmag[bg_mask]
    flat_ratio = float(np.mean(bg_g < 12.0))
    texture_energy = float(np.mean(bg_g))

    bg_px = small[bg_mask].astype(np.float32)
    c_min = bg_px.min(axis=1)
    c_max = bg_px.max(axis=1)
    near_white_ratio = float(np.mean((c_min >= 232.0) & ((c_max - c_min) <= 22.0)))
    near_black_ratio = float(np.mean(c_max <= 26.0))
    med_rgb = np.median(bg_px, axis=0)
    l1_to_med = np.mean(np.abs(bg_px - med_rgb[None, :]), axis=1)
    dominant_color_ratio = float(np.mean(l1_to_med <= 24.0))
    color_std = float(np.mean(np.std(bg_px, axis=0)))

    if (
        near_white_ratio >= 0.42
        or (dominant_color_ratio >= 0.56 and flat_ratio >= 0.70)
        or (near_black_ratio >= 0.65 and flat_ratio >= 0.78)
    ):
        style = "graphic_flat"
    elif flat_ratio >= 0.56 and texture_energy < 24.0:
        style = "cel_multiplane"
    else:
        style = "painterly_scenic"

    info = {
        "style": style,
        "bg_ratio": round(bg_ratio, 4),
        "flat_ratio": round(flat_ratio, 4),
        "texture_energy": round(texture_energy, 2),
        "near_white_ratio": round(near_white_ratio, 4),
        "near_black_ratio": round(near_black_ratio, 4),
        "dominant_color_ratio": round(dominant_color_ratio, 4),
        "color_std": round(color_std, 2),
    }
    return style, info


def refine_anime_cel_alpha(
    alpha_01: np.ndarray,
    *,
    edge_tightness: float = 0.08,
) -> np.ndarray:
    """Tighten soft semi-transparent haze on anime cutouts while keeping 1-2px anti-aliased ink edges."""
    a = np.clip(np.asarray(alpha_01, dtype=np.float32), 0.0, 1.0)
    t = float(np.clip(edge_tightness, 0.0, 0.25))
    if t <= 1e-4:
        return a
    # Gently suppress faint <t background mist and solidify >1-t interior cel fills
    tight = np.clip((a - t) / max(1e-4, 1.0 - 2.0 * t), 0.0, 1.0).astype(np.float32)
    return tight


def _inpaint_flat_graphic_backdrop(
    image_rgb: np.ndarray,
    *,
    visible_mask: np.ndarray,
    occluder_mask: np.ndarray,
    band_width_px: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Clean boundary-color diffusion infill for white-paper or flat-color graphic anime posters.

    Avoids LaMa generating gray/noisy photographic patches on clean white paper or solid cel fills.
    """
    t0 = time.perf_counter()
    h, w = image_rgb.shape[:2]
    band_px = max(16, int(band_width_px))
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    vis_u8 = visible_mask.astype(np.uint8)
    occ_u8 = occluder_mask.astype(np.uint8)
    dil_vis = cv2.dilate(vis_u8, k_band) > 0
    inpaint_band = (occ_u8 > 0) & dil_vis

    extrap, _ = _nearest_valid_extrapolate(image_rgb, visible_mask)
    if not np.any(inpaint_band):
        return extrap, {"backend": "flat_graphic_extrapolate", "band_ratio": 0.0, "peak_vram_mb": 0.0, "time_ms": 0.0}

    # OpenCV TELEA on downscaled working canvas keeps pure white / solid colors spotless
    scale = min(1.0, 1024.0 / float(max(h, w)))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small_rgb = cv2.resize(extrap, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = (cv2.resize(inpaint_band.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
    filled_s = cv2.inpaint(small_rgb, small_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    filled_s = cv2.GaussianBlur(filled_s, (5, 5), 1.2)
    filled = cv2.resize(filled_s, (w, h), interpolation=cv2.INTER_LINEAR)

    # Smooth transition across band boundary
    band_soft = cv2.GaussianBlur(inpaint_band.astype(np.float32), (9, 9), 2.2)[:, :, None]
    out = np.clip(np.rint(filled.astype(np.float32) * band_soft + extrap.astype(np.float32) * (1.0 - band_soft)), 0, 255).astype(np.uint8)
    out[visible_mask] = image_rgb[visible_mask]

    return out, {
        "backend": "flat_graphic_telea",
        "band_width_px": band_px,
        "band_ratio": round(float(np.mean(inpaint_band)), 5),
        "peak_vram_mb": 0.0,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def prune_distant_background_islands(
    subject_alpha: np.ndarray,
    refined_closeness: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Drop small disconnected islands that actually lie in the far background.

    Prevents saliency models (BiRefNet) from grabbing a distant background monster's
    head/face (e.g. Colossal Titan peeking over a far wall) onto the near foreground
    character plane while leaving its shoulders/body on `bg_scene`.
    """
    a = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0).copy()
    fg_bin = (a >= 0.45).astype(np.uint8)
    num_c, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_c <= 2:
        return a, {"pruned_count": 0}

    bg_mask = a < 0.20
    bg_p65 = float(np.percentile(refined_closeness[bg_mask], 65.0)) if np.any(bg_mask) else 0.30

    comps: list[dict[str, Any]] = []
    for cid in range(1, num_c):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        m = labels == cid
        med_d = float(np.median(refined_closeness[m]))
        comps.append({"cid": cid, "area": area, "med_d": med_d})

    if len(comps) <= 1:
        return a, {"pruned_count": 0}

    # Anchor on the largest/nearest primary foreground component
    primary = max(comps, key=lambda c: c["area"] * max(0.15, c["med_d"]))
    primary_area = primary["area"]
    primary_d = primary["med_d"]

    pruned_cids: list[int] = []
    for c in comps:
        if c["cid"] == primary["cid"]:
            continue
        is_smaller = c["area"] < int(round(primary_area * 0.45))
        much_farther_than_hero = (primary_d - c["med_d"]) >= 0.24
        at_background_depth = c["med_d"] <= max(bg_p65 + 0.04, 0.30)
        if is_smaller and much_farther_than_hero and at_background_depth:
            pruned_cids.append(c["cid"])

    if not pruned_cids:
        return a, {"pruned_count": 0, "bg_p65": round(bg_p65, 4), "primary_d": round(primary_d, 4)}

    # Zero out the pruned islands (plus a small 7px fringe halo) so they stay completely on bg_scene
    pruned_mask = np.isin(labels, pruned_cids).astype(np.uint8)
    pruned_dil = cv2.dilate(pruned_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    keep_mask = (fg_bin > 0) & (~(pruned_mask > 0))
    keep_dil = cv2.dilate(keep_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    drop_zone = pruned_dil & (~keep_dil)
    a[drop_zone] = 0.0
    return a, {
        "pruned_count": len(pruned_cids),
        "bg_p65": round(bg_p65, 4),
        "primary_d": round(primary_d, 4),
        "pruned_pixels": int(np.count_nonzero(drop_zone)),
    }


def build_anime_multiplane_strata(
    subject_alpha: Optional[np.ndarray],
    refined_closeness: np.ndarray,
    *,
    enable_multiplane_split: bool = True,
    max_character_planes: int = 2,
    min_plane_separation: float = 0.16,
) -> tuple[list[np.ndarray], list[str], dict[str, Any]]:
    """Build anti-tear anime cel-stand alpha stack without EVER slicing a connected character.

    Returns `(layer_alphas, layer_names, meta)`:
    - Invalid subject -> 1 plane `["scene_plane"]` (`safe_single_plane`)
    - Single connected subject (or small spread) -> 2 planes `["bg_scene", "fg_character"]` (`anime_cel_2plane`)
    - Multiple clearly separated disconnected islands -> 3 planes `["bg_scene", "mid_character", "fg_character"]`
      (`anime_cel_3plane`), where each island stays 100% intact on one rigid cel card.
    """
    h, w = refined_closeness.shape[:2]
    if subject_alpha is None:
        return (
            [np.ones((h, w), dtype=np.float32)],
            ["scene_plane"],
            {"strategy": "safe_single_plane", "spatial_layer_count": 1},
        )

    a = np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0)
    if not enable_multiplane_split or int(max_character_planes) <= 1:
        return (
            [np.ones((h, w), dtype=np.float32), a],
            ["bg_scene", "fg_character"],
            {"strategy": "anime_cel_2plane", "spatial_layer_count": 2, "component_count": 1},
        )

    fg_bin = (a >= 0.45).astype(np.uint8)
    num_c, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    canvas_area = float(h * w)
    min_major_px = max(200, int(round(canvas_area * 0.012)))

    majors: list[dict[str, Any]] = []
    minor_ids: list[int] = []
    for cid in range(1, num_c):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_major_px:
            minor_ids.append(cid)
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        mask_c = labels == cid
        med_d = float(np.median(refined_closeness[mask_c]))
        ground_y = float(y + bh) / float(max(h, 1))
        scale_norm = float(np.sqrt(float(area) / canvas_area))
        # Combined anime depth score: DA3 depth + perspective grounding + apparent scale
        score = 0.55 * med_d + 0.30 * ground_y + 0.15 * min(1.0, scale_norm * 2.0)
        majors.append({
            "cid": cid,
            "area": area,
            "bbox": [x, y, x + bw, y + bh],
            "median_depth": round(med_d, 4),
            "ground_y": round(ground_y, 4),
            "composite_closeness": round(score, 4),
        })

    if len(majors) < 2:
        return (
            [np.ones((h, w), dtype=np.float32), a],
            ["bg_scene", "fg_character"],
            {"strategy": "anime_cel_2plane", "spatial_layer_count": 2, "component_count": len(majors)},
        )

    majors.sort(key=lambda r: r["composite_closeness"])
    scores = [m["composite_closeness"] for m in majors]
    spread = scores[-1] - scores[0]
    if spread < float(min_plane_separation):
        return (
            [np.ones((h, w), dtype=np.float32), a],
            ["bg_scene", "fg_character"],
            {
                "strategy": "anime_cel_2plane",
                "spatial_layer_count": 2,
                "component_count": len(majors),
                "component_spread": round(spread, 4),
            },
        )

    # Split at the largest gap between sorted disconnected islands into mid_character vs fg_character
    gaps = [scores[i + 1] - scores[i] for i in range(len(scores) - 1)]
    split_idx = int(np.argmax(gaps)) + 1
    mid_cids = {m["cid"] for m in majors[:split_idx]}
    fg_cids = {m["cid"] for m in majors[split_idx:]}

    # Assign any tiny dust components to nearest major plane by depth
    split_thresh = 0.5 * (scores[split_idx - 1] + scores[split_idx])
    for mcid in minor_ids:
        mm = labels == mcid
        if float(np.median(refined_closeness[mm])) >= split_thresh:
            fg_cids.add(mcid)
        else:
            mid_cids.add(mcid)

    # Dilate each plane's ownership region slightly so anti-aliased fringes (0 < a < 0.45) stay intact
    mid_seed = np.isin(labels, list(mid_cids)).astype(np.uint8)
    fg_seed = np.isin(labels, list(fg_cids)).astype(np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mid_zone = cv2.dilate(mid_seed, kern) > 0
    fg_zone = cv2.dilate(fg_seed, kern) > 0
    # Resolve any tiny fringe overlap in favor of nearer fg_character
    mid_zone = mid_zone & (~fg_zone)

    mid_alpha = np.where(mid_zone, a, 0.0).astype(np.float32)
    fg_alpha = np.where(fg_zone, a, 0.0).astype(np.float32)

    return (
        [np.ones((h, w), dtype=np.float32), mid_alpha, fg_alpha],
        ["bg_scene", "mid_character", "fg_character"],
        {
            "strategy": "anime_cel_3plane",
            "spatial_layer_count": 3,
            "component_count": len(majors),
            "component_spread": round(spread, 4),
            "mid_components": [m for m in majors[:split_idx]],
            "fg_components": [m for m in majors[split_idx:]],
        },
    )


class AnimeDepthEngine:
    """Track 2: Anime Movie & TV Anime Multiplane Depth Stratification Engine."""

    def __init__(self, device: str = "auto") -> None:
        self.device_pref = device
        self._depth_manager = DepthModelManager()

    def unload_gpu_models(self) -> None:
        self._depth_manager.unload_all()

    def process_clean_scene(
        self,
        clean_scene_rgb: np.ndarray,
        *,
        title_rgba: Optional[np.ndarray] = None,
        subtitle_rgba: Optional[np.ndarray] = None,
        cfg: Optional[AnimeDepthConfig] = None,
        source_path: Optional[str] = None,
        task_id: Optional[str] = None,
        vision_auditor: Optional[DeepSeekVisionSubjectAuditor] = None,
        vision_budget: Optional[VisionAssistBudget] = None,
        precomputed_raw_depth: Optional[np.ndarray] = None,
        precomputed_near_is_larger: bool = True,
        precomputed_subject_alpha: Optional[np.ndarray] = None,
        local_segmenter: Optional[Any] = None,
    ) -> AnimeDepthResult:
        """Build Track 2 anime cel-stand multiplane stack strictly from `clean_scene_rgb`."""
        started = time.perf_counter()
        if clean_scene_rgb.ndim != 3 or clean_scene_rgb.shape[2] != 3 or clean_scene_rgb.dtype != np.uint8:
            raise ValueError("AnimeDepthEngine requires a uint8 RGB clean_scene image")

        cfg = cfg or AnimeDepthConfig(device=self.device_pref)
        h, w = clean_scene_rgb.shape[:2]
        peak_vram_all = 0.0

        # 1. Continuous Depth Estimation on clean_scene_rgb (used for ordering + smooth scenic bg relief)
        t_d = time.perf_counter()
        if precomputed_raw_depth is not None:
            raw_depth = np.asarray(precomputed_raw_depth, dtype=np.float32)
            near_is_larger = bool(precomputed_near_is_larger)
            depth_meta: dict[str, Any] = {"model_key": "precomputed", "peak_vram_mb": 0.0}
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
            self._depth_manager.unload_all()
        depth_ms = (time.perf_counter() - t_d) * 1000.0
        norm_closeness = normalize_raw_depth(raw_depth, near_is_larger=near_is_larger)

        # 2. Anime Crisp Foreground Segmentation + Optional DeepSeek Vision Audit (for missed anime chars/props)
        t_s = time.perf_counter()
        subject_alpha: Optional[np.ndarray] = None
        subject_meta: dict[str, Any] = {"enabled": cfg.enable_subject_guidance}
        if cfg.enable_subject_guidance:
            if precomputed_subject_alpha is not None and cfg.vision_assist.mode == "off":
                cand_s = refine_anime_cel_alpha(precomputed_subject_alpha, edge_tightness=cfg.cel_edge_tightness)
                ok, reason = _validate_birefnet_mask(cand_s)
                subject_alpha = cand_s if ok else None
                subject_meta = {"backend": "precomputed", "valid": ok, "reject_reason": reason}
            else:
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

                    cand_s = refine_anime_cel_alpha(cand_s, edge_tightness=cfg.cel_edge_tightness)
                    ok, reason = _validate_birefnet_mask(cand_s)
                    cand_s_snapshot = cand_s.copy()
                    ok_snapshot = ok

                    vision_audit_meta: dict[str, Any] = {"source": "skipped", "reason": "mode_off"}
                    missed_seg_meta: dict[str, Any] = {"skipped": True}
                    if cfg.vision_assist.mode != "off":
                        va_cfg = cfg.vision_assist
                        if va_cfg.domain != "anime":
                            va_cfg = VisionAssistConfig(**{**asdict(va_cfg), "domain": "anime"})
                        auditor = (
                            vision_auditor
                            if vision_auditor is not None
                            else DeepSeekVisionSubjectAuditor(va_cfg, budget=vision_budget)
                        )
                        audit_dec = auditor.audit(
                            clean_scene_rgb,
                            cand_s,
                            [],
                            subject_valid=ok,
                            task_id=task_id,
                        )
                        vision_audit_meta = audit_dec.to_dict()
                        if audit_dec.missed_subject_boxes_xyxy:
                            cand_s, missed_seg_meta = segment_missed_subject_regions(
                                clean_scene_rgb,
                                cand_s,
                                audit_dec.missed_subject_boxes_xyxy,
                                segmenter=seg,
                            )
                            cand_s = refine_anime_cel_alpha(cand_s, edge_tightness=cfg.cel_edge_tightness)
                            ok_post, reason_post = _validate_birefnet_mask(cand_s)
                            if ok_post:
                                ok, reason = True, None
                            elif ok_snapshot:
                                cand_s = cand_s_snapshot
                                ok, reason = True, None
                                missed_seg_meta["reverted_to_local_snapshot"] = reason_post
                            else:
                                ok, reason = ok_post, f"post_audit_{reason_post}"

                    subject_alpha = cand_s if ok else None
                    subject_meta = {
                        **s_meta,
                        "valid": ok,
                        "reject_reason": reason,
                        "vision_assist": vision_audit_meta,
                        "missed_region_segmentation": missed_seg_meta,
                    }
                finally:
                    if hasattr(seg, "unload"):
                        seg.unload()
        subject_ms = (time.perf_counter() - t_s) * 1000.0

        # 3. Auto-Classify Anime Backdrop Style (graphic_flat vs cel_multiplane vs painterly_scenic)
        detected_style, backdrop_info = classify_anime_backdrop(clean_scene_rgb, subject_alpha)
        resolved_style = detected_style if cfg.backdrop_style == "auto" else cfg.backdrop_style
        backdrop_info["resolved_style"] = resolved_style

        # 4. Prune stray distant-background saliency islands (e.g. far background Titan head)
        #    using raw normalized depth BEFORE depth fusion lifts them!
        bg_prune_meta: dict[str, Any] = {"pruned_count": 0}
        if subject_alpha is not None:
            subject_alpha, bg_prune_meta = prune_distant_background_islands(subject_alpha, norm_closeness)
            subject_meta["bg_island_prune"] = bg_prune_meta

        # 5. Subject-Guided Depth Refinement (used for plane closeness ordering & low-freq scenic bg relief)
        refined_closeness, fusion_meta = fuse_depth_with_subject(
            clean_scene_rgb,
            norm_closeness,
            subject_alpha,
            subject_depth_coherence=0.50,
            subject_depth_separation=0.10,
        )
        depth_vis = colorize_depth_closeness(refined_closeness)

        # 5. Multiplane Cel Stack Construction + Style-Aware Disocclusion Inpainting
        t_l = time.perf_counter()
        plane_alphas, layer_names, strata_meta = build_anime_multiplane_strata(
            subject_alpha,
            refined_closeness,
            enable_multiplane_split=cfg.enable_multiplane_split,
            max_character_planes=cfg.max_character_planes,
            min_plane_separation=cfg.min_plane_separation,
        )
        num_spatial = len(plane_alphas)
        band_px = max(24, min(96, int(round(float(cfg.max_shift_ratio) * float(max(h, w)) * 2.25))))

        inpainter = _ExactLamaInpainter(
            backend=cfg.inpaint_backend,
            device=cfg.device,
            max_side=int(cfg.max_lama_side),
        )
        layers: list[ParallaxLayer] = []
        inpaint_reports: list[dict[str, Any]] = []
        bg_depth_01: Optional[np.ndarray] = None
        prev_z = 0.0

        # Build union of all higher occluder planes for each lower layer
        try:
            for k in range(num_spatial):
                is_bg = k == 0
                a_self = plane_alphas[k]
                higher_occ = np.zeros((h, w), dtype=np.float32)
                for j in range(k + 1, num_spatial):
                    higher_occ = np.maximum(higher_occ, plane_alphas[j])
                vis_mask = (a_self > 0.45) & (higher_occ <= 0.45)

                if np.any(higher_occ > 0.05):
                    occ_bin = (higher_occ > 0.05).astype(np.uint8)
                    occ_dil = cv2.dilate(
                        occ_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    ).astype(bool)
                    vis_strict = (a_self > 0.02) & (~occ_dil)
                    if is_bg and resolved_style == "graphic_flat":
                        layer_rgb, inp_info = _inpaint_flat_graphic_backdrop(
                            clean_scene_rgb,
                            visible_mask=vis_strict,
                            occluder_mask=occ_dil,
                            band_width_px=band_px,
                        )
                    else:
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
                    inp_info = {"backend": "noop_top_cel", "band_ratio": 0.0, "peak_vram_mb": 0.0}
                inpaint_reports.append({"layer": layer_names[k], **inp_info})

                if not is_bg:
                    # Clean edge bleeding preserves crisp dark anime ink outlines during bilinear WebGL sampling
                    layer_rgb = _bleed_rgb_across_alpha_edge(layer_rgb, a_self, bleed_px=4)

                # Assign clean well-separated multiplane closeness values
                if np.any(vis_mask):
                    z_med = float(np.median(refined_closeness[vis_mask]))
                else:
                    z_med = (k + 0.5) / float(num_spatial)

                if is_bg:
                    z_clamped = float(np.clip(z_med, 0.08, 0.28))
                elif num_spatial == 3 and k == 1:
                    z_clamped = float(np.clip(max(z_med, prev_z + 0.22), 0.36, 0.58))
                else:
                    z_clamped = float(np.clip(max(z_med, prev_z + 0.24), 0.56, 0.84))
                prev_z = z_clamped

                # Graphic flat backdrops, ALL anime character cel cards, AND default anime backgrounds
                # lock shape (`allow_depth_warp=False`) so background characters/Titans/architecture never split!
                allow_warp = (
                    bool(cfg.enable_bg_depth_warp)
                    and is_bg
                    and resolved_style != "graphic_flat"
                    and num_spatial >= 2
                )
                if allow_warp:
                    layer_d, _ = _nearest_valid_extrapolate(refined_closeness, vis_mask)
                    z_lo = float(np.percentile(refined_closeness[vis_mask], 5.0)) if np.any(vis_mask) else 0.05
                    z_hi = float(np.percentile(refined_closeness[vis_mask], 95.0)) if np.any(vis_mask) else 0.45
                    layer_d = np.clip(layer_d, z_lo, z_hi).astype(np.float32)
                    ksize = int(max(15, round(cfg.bg_depth_smooth_sigma * 3.0))) | 1
                    layer_d = cv2.GaussianBlur(layer_d, (ksize, ksize), float(cfg.bg_depth_smooth_sigma))
                    bg_depth_01 = layer_d
                else:
                    layer_d = np.full((h, w), z_clamped, dtype=np.float32)

                a_u8 = np.clip(np.rint(a_self * 255.0), 0, 255).astype(np.uint8)
                layer_rgba = np.concatenate([layer_rgb, a_u8[:, :, None]], axis=-1)
                layers.append(
                    ParallaxLayer(
                        name=layer_names[k],
                        rgba=layer_rgba,
                        closeness=round(z_clamped, 4),
                        is_background=is_bg,
                        is_rigid=False,
                        depth_map_01=layer_d if allow_warp else None,
                        allow_depth_warp=allow_warp,
                        metadata={
                            "cel_plane_index": k,
                            "backdrop_style": resolved_style if is_bg else "rigid_cel_card",
                            "alpha_coverage": round(float(np.mean(a_self > 0.45)), 5),
                        },
                    )
                )
        finally:
            inpainter.unload()

        # 6. Independent Rigid Floating Main & Subtitle Layers (+ optional subtle drop shadow)
        has_title = title_rgba is not None and title_rgba.shape[:2] == (h, w) and bool(np.any(title_rgba[:, :, 3] > 12))
        has_subtitle = (
            subtitle_rgba is not None and subtitle_rgba.shape[:2] == (h, w) and bool(np.any(subtitle_rgba[:, :, 3] > 12))
        )
        if cfg.enable_title_drop_shadow and (has_title or has_subtitle):
            union_a = np.zeros((h, w), dtype=np.float32)
            if has_title and title_rgba is not None:
                union_a = np.maximum(union_a, title_rgba[:, :, 3].astype(np.float32) / 255.0)
            if has_subtitle and subtitle_rgba is not None:
                union_a = np.maximum(union_a, subtitle_rgba[:, :, 3].astype(np.float32) / 255.0)
            shadow_rgba = build_floating_title_shadow_rgba(
                union_a,
                opacity=cfg.title_shadow_opacity,
                blur_px=cfg.title_shadow_blur_px,
                offset_px=cfg.title_shadow_offset_px,
            )
            layers.append(
                ParallaxLayer(
                    name="title_depth_shadow",
                    rgba=shadow_rgba,
                    closeness=0.87,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "title_shadow"},
                )
            )
        if has_subtitle and subtitle_rgba is not None:
            # Lock subtitle to the same rigid closeness plane as main title when they form
            # a tight logo lockup (prevents subtitle drifting across main title strokes).
            sub_z = 0.91
            if has_title and title_rgba is not None:
                tys = np.where(title_rgba[:, :, 3] > 24)[0]
                sys_ = np.where(subtitle_rgba[:, :, 3] > 24)[0]
                if tys.size > 0 and sys_.size > 0:
                    t_h = max(1, int(tys.max() - tys.min()))
                    v_gap = max(0, int(sys_.min() - tys.max()), int(tys.min() - sys_.max()))
                    if v_gap <= int(round(t_h * 0.45)):
                        sub_z = 0.96
            layers.append(
                ParallaxLayer(
                    name="subtitle_foreground",
                    rgba=subtitle_rgba.copy(),
                    closeness=sub_z,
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
            source_type="anime_multiplane_layers",
            source_path=source_path or "",
            background_depth_01=bg_depth_01,
            metadata={
                "track": "anime_multiplane",
                "backdrop_style": resolved_style,
                "spatial_layer_count": num_spatial,
                "total_layer_count": len(layers),
                "strata_meta": strata_meta,
                "band_width_px": band_px,
                "inpaint_reports": inpaint_reports,
            },
        )

        # 7. Optional Gentle Background Softness (default OFF for sharp anime line-art)
        t_b = time.perf_counter()
        if cfg.focus_depth is not None:
            focus_z = float(np.clip(cfg.focus_depth, 0.0, 1.0))
            focus_mode = "user_specified"
        else:
            # Auto-focus directly on nearest foreground character cel plane
            fg_cels = [ly for ly in layers if (not ly.is_background and not ly.is_rigid)]
            if fg_cels:
                focus_z = float(fg_cels[-1].closeness)
                focus_mode = "fg_cel_plane"
            else:
                focus_z, focus_mode = estimate_auto_focus_depth(refined_closeness, subject_alpha)

        if cfg.enable_background_blur and cfg.blur_intensity > 1e-3:
            bokeh_stack, dof_bokeh_rgb = render_layered_cinema_bokeh(
                sharp_stack,
                focus_depth=focus_z,
                aperture=cfg.blur_intensity,
                dof_deadzone=cfg.dof_deadzone,
                max_bokeh_radius_px=cfg.max_blur_radius_px,
                highlight_boost=0.15,
                bokeh_shape=cfg.blur_shape,
                bokeh_bins=cfg.blur_bins,
            )
        else:
            bokeh_stack = sharp_stack
            dof_bokeh_rgb = sharp_stack.composite_rgb() if cfg.generate_diagnostics else clean_scene_rgb
        bokeh_ms = (time.perf_counter() - t_b) * 1000.0

        # 8. Visual Diagnostic Panels (skipped in compact production mode to save CPU & RAM)
        if cfg.generate_diagnostics:
            sharp_comp = sharp_stack.composite_rgb()
            p_max = max(256, int(cfg.preview_max_dim))
            scale_p = min(1.0, float(p_max) / float(max(h, w)))
            pw, ph = max(64, int(round(w * scale_p))), max(64, int(round(h * scale_p)))
            sep = np.full((ph, 4, 3), 24, dtype=np.uint8)

            def _rs(im: np.ndarray) -> np.ndarray:
                return cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA) if scale_p < 1.0 else im

            cur_lbl = (
                f"Anime Multiplane ({resolved_style}, Blur={cfg.blur_intensity:.2f})"
                if cfg.enable_background_blur
                else f"Anime Multiplane ({resolved_style}, Sharp Cel)"
            )
            rack_panel = np.concatenate(
                [
                    self._annotate(_rs(sharp_comp), f"Sharp Cel Stack ({num_spatial} planes)"),
                    sep,
                    self._annotate(_rs(dof_bokeh_rgb), cur_lbl),
                ],
                axis=1,
            )

            from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view

            yaw = float(cfg.preview_yaw_deg)
            pitch = float(cfg.preview_pitch_deg)
            left_v = render_multilayer_parallax_view(
                bokeh_stack, yaw_deg=-yaw, pitch_deg=pitch, max_shift_ratio=cfg.max_shift_ratio, preview_max_dim=p_max
            )
            mid_v = render_multilayer_parallax_view(
                bokeh_stack, yaw_deg=0.0, pitch_deg=0.0, max_shift_ratio=cfg.max_shift_ratio, preview_max_dim=p_max
            )
            right_v = render_multilayer_parallax_view(
                bokeh_stack, yaw_deg=+yaw, pitch_deg=pitch, max_shift_ratio=cfg.max_shift_ratio, preview_max_dim=p_max
            )
            p_sep = np.full((mid_v.shape[0], 4, 3), 24, dtype=np.uint8)
            parallax_grid = np.concatenate(
                [
                    self._annotate(left_v, f"Left (-{yaw:.0f} deg)"),
                    p_sep,
                    self._annotate(mid_v, "Center (0 deg)"),
                    p_sep,
                    self._annotate(right_v, f"Right (+{yaw:.0f} deg)"),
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
            "track": "anime_multiplane",
            "backdrop_style": resolved_style,
            "depth_model": cfg.depth_model,
            "spatial_layer_count": num_spatial,
            "total_layer_count": len(layers),
            "strategy": strata_meta.get("strategy", "anime_cel_2plane"),
            "subject_valid": subject_alpha is not None,
            "bg_allow_depth_warp": bool(layers[0].allow_depth_warp) if layers else False,
            "max_shift_ratio": round(float(cfg.max_shift_ratio), 4),
            "focus_depth_used": round(float(focus_z), 4),
            "focus_mode": focus_mode,
            "aperture": round(float(cfg.blur_intensity), 3),
            "bokeh_enabled": bool(cfg.enable_background_blur),
            "bokeh_shape": cfg.blur_shape,
            "has_title_layer": has_title,
            "has_subtitle_layer": has_subtitle,
            "peak_vram_mb": round(float(peak_vram_all), 2),
            "depth_ms": round(depth_ms, 2),
            "subject_ms": round(subject_ms, 2),
            "layer_build_ms": round(layer_ms, 2),
            "bokeh_render_ms": round(bokeh_ms, 2),
            "total_time_ms": round(total_ms, 2),
        }
        report = {
            "engine": "AnimeDepthEngine",
            "track": "anime_multiplane",
            "version": "1.0.0",
            "config": cfg.to_dict(),
            "metrics": metrics,
            "backdrop_info": backdrop_info,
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
        return AnimeDepthResult(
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
            backdrop_style=resolved_style,
            metrics=metrics,
            report=report,
        )

    def process_from_dirs(
        self,
        clean_dir: Path,
        *,
        title_dir: Optional[Path] = None,
        cfg: Optional[AnimeDepthConfig] = None,
        task_id: Optional[str] = None,
        vision_auditor: Optional[DeepSeekVisionSubjectAuditor] = None,
        vision_budget: Optional[VisionAssistBudget] = None,
    ) -> AnimeDepthResult:
        """Load `clean_scene.png` and linked `title_rgba.png` / `subtitle_rgba.png` from directories."""
        clean_path = clean_dir / "clean_scene.png"
        if not clean_path.is_file():
            raise FileNotFoundError(f"未找到 clean_scene.png: {clean_path}")
        clean_rgb = read_image_rgb(clean_path)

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
    def compose_seethrough_with_titles(
        psd_path: Path,
        *,
        title_dir: Optional[Path] = None,
        json_path: Optional[Path] = None,
    ) -> MultiLayerStack:
        """Mode B helper: load see-through-main layered PSD and overlay crisp MovieTitleEngine titles."""
        stack = load_seethrough_psd(psd_path, json_path=json_path, trim_transparent_margin=False, add_dark_backdrop=True)
        for ly in stack.layers:
            ly.allow_depth_warp = False
        if title_dir is not None and title_dir.is_dir():
            w, h = stack.canvas_width, stack.canvas_height
            for role, fname, z in (("subtitle", "subtitle_rgba.png", 0.92), ("title", "title_rgba.png", 0.97)):
                p = title_dir / fname
                if not p.is_file():
                    continue
                rgba = read_image_rgba(p)
                if rgba.shape[:2] != (h, w):
                    rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
                if np.any(rgba[:, :, 3] > 12):
                    stack.layers.append(
                        ParallaxLayer(
                            name=f"{role}_foreground",
                            rgba=rgba,
                            closeness=z,
                            is_background=False,
                            is_rigid=True,
                            depth_map_01=None,
                            allow_depth_warp=False,
                            metadata={"role": role},
                        )
                    )
        return stack

    @staticmethod
    def export(
        out_dir: Path,
        result: AnimeDepthResult,
        *,
        clean_scene_path: Optional[Path] = None,
        title_dir: Optional[Path] = None,
    ) -> Path:
        """Export standardized Track 2 Anime Multiplane Depth bundle (compatible with WebGL cache loader)."""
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
            "track": "anime_multiplane",
            "engine": "AnimeDepthEngine",
            "clean_scene_path": str(clean_scene_path) if clean_scene_path else None,
            "clean_scene_sha256": compute_sha256(clean_scene_path)
            if (clean_scene_path and clean_scene_path.is_file())
            else None,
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

    @staticmethod
    def _annotate(img: np.ndarray, label: str) -> np.ndarray:
        out = img.copy()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
        cv2.rectangle(out, (0, 0), (min(out.shape[1], tw + 18), th + 14), (18, 20, 26), -1)
        cv2.putText(out, label, (8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 245, 250), 1, cv2.LINE_AA)
        return out
