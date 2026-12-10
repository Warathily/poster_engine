"""Track 3: Graphic / Minimalist / Typography-Centric Safe Depth Engine.

Designed for flat graphic design, silkscreen/retro illustration, op-art geometric
patterns (e.g. Vertigo spirals, Moon concentric rings), photomosaics (Truman Show),
and typography-dominated minimalist posters (e.g. The Shining).

Core Anti-Distortion Principles:
1. Background is ALWAYS 100% locked (`allow_depth_warp=False`, `is_background=True`):
   - Flat solid fields, geometric spirals, concentric rings, and mosaic grids NEVER
     undergo continuous per-pixel depth warping (eliminating moire and bending).
2. Strict Graphic Emblem Cutout Guard (`enable_emblem_cutout=True`):
   - Runs BiRefNet_lite on `clean_scene.png` and accepts a lifted rigid emblem/subject
     layer ONLY if it passes strict graphic compactness & cleanliness gates:
       * Passes standard `_validate_birefnet_mask`
       * Compact foreground coverage (`0.03 <= coverage <= 0.44`)
       * Not fragmented across the whole canvas (compact island ratio)
       * Does not touch >= 3 canvas borders simultaneously
       * Clean scene is NOT pure flat monochrome/paper (e.g. solid yellow after title removal)
   - When accepted (`graphic_emblem_2plane`): lifts the intact rigid emblem
     (`allow_depth_warp=False`, `is_rigid=True`, `closeness=0.62`) and fills the occluded
     narrow band with clean flat-graphic TELEA diffusion (on uniform backdrops) or narrow-band
     Big-LaMa (on patterned/textured backdrops like Moon's concentric rings).
   - When rejected (`graphic_poster_locked`): stays cleanly as 1 locked background plane
     (`closeness=0.15`, `allow_depth_warp=False`) + floating embossed rigid typography!
3. Embossed Floating Typography:
   - Composites crisp Straight-Alpha `subtitle_rgba` and `title_rgba` strictly rigid on top
     (`closeness=0.90..0.96`, locked together at `0.96` if vertically tight), with an optional
     subtle floating drop shadow (`closeness=0.68`) that provides immediate tactile 2.5D
     trading-card relief even on single-plane graphic posters.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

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
from poster_engine.layers.anime_depth import _inpaint_flat_graphic_backdrop, refine_anime_cel_alpha
from poster_engine.layers.inpainting import InpaintBackend
from poster_engine.layers.ldi_reconstructor import _bleed_rgb_across_alpha_edge
from poster_engine.layers.live_action_depth import (
    _ExactLamaInpainter,
    _narrow_band_disocclusion_inpaint,
    build_floating_title_shadow_rgba,
    colorize_depth_closeness,
)
from poster_engine.layers.reconstructor import _validate_birefnet_mask
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.subject_seg import BiRefNetSubjectSegmenter


@dataclass
class GraphicFlatConfig:
    """Configuration for Track 3: Graphic / Minimalist / Typography-Centric Engine."""

    device: str = "auto"
    enable_emblem_cutout: bool = True
    min_emblem_coverage: float = 0.03
    max_emblem_coverage: float = 0.44
    max_border_touches: int = 2
    emblem_edge_tightness: float = 0.06

    # Parallax & disocclusion infill
    max_shift_ratio: float = 0.007
    inpaint_backend: InpaintBackend = "lama"
    max_lama_side: int = 1280

    # Floating embossed typography
    enable_title_drop_shadow: bool = True
    title_shadow_opacity: float = 0.24
    title_shadow_blur_px: int = 10
    title_shadow_offset_px: tuple[int, int] = (0, 5)

    # Preview & VRAM discipline
    generate_diagnostics: bool = True  # False skips unused CPU preview/parallax_grid renders for fast production export
    preview_yaw_deg: float = 10.0
    preview_pitch_deg: float = 0.0
    preview_max_dim: int = 960
    auto_unload: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["title_shadow_offset_px"] = list(self.title_shadow_offset_px)
        return d


@dataclass
class GraphicFlatResult:
    refined_closeness: np.ndarray  # float32 (H, W) in [0, 1]
    depth_vis_rgb: np.ndarray  # uint8 (H, W, 3)
    subject_alpha: Optional[np.ndarray]  # optional float32 (H, W) in [0, 1]
    sharp_stack: MultiLayerStack
    bokeh_stack: MultiLayerStack  # identical to sharp_stack (graphic posters remain razor sharp)
    dof_bokeh_rgb: np.ndarray  # uint8 (H, W, 3) zero-parallax composite
    rack_focus_panel_rgb: np.ndarray  # uint8 (H, W, 3) clean vs final comparison
    parallax_grid_rgb: np.ndarray  # uint8 (H, W, 3) left / center / right strip
    focus_depth_used: float
    graphic_mode: str  # "graphic_emblem_2plane" | "graphic_poster_locked"
    metrics: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


def analyze_graphic_backdrop(clean_scene_rgb: np.ndarray) -> dict[str, Any]:
    """Measure backdrop uniformity to choose spotless flat infill vs pattern-aware LaMa."""
    h, w = clean_scene_rgb.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small = cv2.resize(clean_scene_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gmag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    flat_ratio = float(np.mean(gmag < 10.0))
    strong_edge_ratio = float(np.mean(gmag > 55.0))

    px = small.reshape(-1, 3).astype(np.float32)
    med = np.median(px, axis=0)
    dom_ratio = float(np.mean(np.mean(np.abs(px - med[None, :]), axis=1) <= 24.0))

    is_nearly_blank = flat_ratio >= 0.84 and dom_ratio >= 0.72
    is_uniform_flat = flat_ratio >= 0.62 and dom_ratio >= 0.48 and strong_edge_ratio < 0.22
    return {
        "flat_ratio": round(flat_ratio, 4),
        "strong_edge_ratio": round(strong_edge_ratio, 4),
        "dominant_color_ratio": round(dom_ratio, 4),
        "is_nearly_blank": bool(is_nearly_blank),
        "is_uniform_flat": bool(is_uniform_flat),
    }


def validate_graphic_emblem_mask(
    alpha_01: np.ndarray,
    *,
    min_coverage: float = 0.03,
    max_coverage: float = 0.44,
    max_border_touches: int = 2,
) -> tuple[bool, str, dict[str, Any]]:
    """Strictly gate whether a BiRefNet mask is a clean, isolated graphic emblem/subject."""
    a = np.clip(np.asarray(alpha_01, dtype=np.float32), 0.0, 1.0)
    h, w = a.shape[:2]
    base_ok, base_reason = _validate_birefnet_mask(a)
    cov = float(np.mean(a > 0.5))
    info: dict[str, Any] = {
        "base_valid": bool(base_ok),
        "base_reason": base_reason,
        "coverage": round(cov, 5),
    }
    if not base_ok:
        return False, f"base_invalid:{base_reason}", info
    if cov < min_coverage:
        return False, "emblem_too_small", info
    if cov > max_coverage:
        return False, "emblem_too_large_for_graphic_poster", info

    fg_u8 = (a > 0.5).astype(np.uint8)
    m = max(2, int(round(min(h, w) * 0.015)))
    border_touches = int(
        (np.mean(fg_u8[:m, :]) > 0.08)
        + (np.mean(fg_u8[-m:, :]) > 0.08)
        + (np.mean(fg_u8[:, :m]) > 0.08)
        + (np.mean(fg_u8[:, -m:]) > 0.08)
    )
    info["border_touches"] = border_touches
    if border_touches > max_border_touches:
        return False, "emblem_touches_too_many_borders", info

    # Reject fragmented noise / photomosaic scatter: top 2 connected components must hold >= 78% area
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if n_cc <= 1:
        return False, "no_foreground_components", info
    areas = sorted((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)), reverse=True)
    total_fg = max(1, sum(areas))
    top2_share = float(sum(areas[:2])) / float(total_fg)
    info["component_count"] = int(n_cc - 1)
    info["top2_area_share"] = round(top2_share, 4)
    if top2_share < 0.78:
        return False, "emblem_fragmented", info

    # Reject mushy low-confidence uncertainty masks
    uncertain_ratio = float(np.mean((a > 0.15) & (a < 0.85)))
    fg_any = max(1e-4, float(np.mean(a > 0.15)))
    edge_softness = uncertain_ratio / fg_any
    info["edge_softness_ratio"] = round(edge_softness, 4)
    if edge_softness > 0.42:
        return False, "emblem_mask_too_uncertain", info

    return True, "clean_isolated_emblem", info


class GraphicFlatDepthEngine:
    """Track 3 safe multi-plane engine for minimalist / flat graphic / typography posters."""

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self._subject_seg: Optional[BiRefNetSubjectSegmenter] = None
        self._lama: Optional[_ExactLamaInpainter] = None

    def unload_gpu_models(self) -> None:
        if self._subject_seg is not None:
            self._subject_seg.unload()
            self._subject_seg = None
        if self._lama is not None:
            self._lama.unload()
            self._lama = None

    @staticmethod
    def _ensure_rgba_size(rgba: Optional[np.ndarray], h: int, w: int) -> Optional[np.ndarray]:
        if rgba is None:
            return None
        if rgba.shape[:2] != (h, w):
            return cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
        return rgba

    def process_clean_scene(
        self,
        clean_scene_rgb: np.ndarray,
        *,
        title_rgba: Optional[np.ndarray] = None,
        subtitle_rgba: Optional[np.ndarray] = None,
        cfg: Optional[GraphicFlatConfig] = None,
        source_path: str = "",
        precomputed_subject_alpha: Optional[np.ndarray] = None,
    ) -> GraphicFlatResult:
        """Build 100% distortion-free rigid graphic card layers + floating embossed typography."""
        from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view

        t_start = time.perf_counter()
        cfg = cfg or GraphicFlatConfig(device=self.device)
        dev = cfg.device if cfg.device != "auto" else self.device
        h, w = clean_scene_rgb.shape[:2]
        peak_vram_mb = 0.0

        title_rgba = self._ensure_rgba_size(title_rgba, h, w)
        subtitle_rgba = self._ensure_rgba_size(subtitle_rgba, h, w)
        has_title = title_rgba is not None and bool(np.any(title_rgba[:, :, 3] > 12))
        has_subtitle = subtitle_rgba is not None and bool(np.any(subtitle_rgba[:, :, 3] > 12))

        backdrop_stats = analyze_graphic_backdrop(clean_scene_rgb)

        # 1. Optional strict emblem/subject cutout (skipped on pure blank paper/monochrome scenes)
        subject_alpha: Optional[np.ndarray] = None
        emblem_valid = False
        emblem_reason = "emblem_cutout_disabled"
        emblem_info: dict[str, Any] = {}
        subject_meta: dict[str, Any] = {"enabled": bool(cfg.enable_emblem_cutout)}

        if cfg.enable_emblem_cutout and not backdrop_stats["is_nearly_blank"]:
            raw_alpha: Optional[np.ndarray] = None
            if precomputed_subject_alpha is not None:
                raw_alpha = np.clip(np.asarray(precomputed_subject_alpha, dtype=np.float32), 0.0, 1.0)
                if raw_alpha.shape[:2] != (h, w):
                    raw_alpha = cv2.resize(raw_alpha, (w, h), interpolation=cv2.INTER_LINEAR)
                subject_meta["source"] = "precomputed"
            else:
                try:
                    if self._subject_seg is None:
                        self._subject_seg = BiRefNetSubjectSegmenter(device=dev, input_size=1024, auto_unload=False)
                    raw_alpha, s_meta = self._subject_seg.predict_alpha(clean_scene_rgb)
                    peak_vram_mb = max(peak_vram_mb, float(s_meta.get("peak_vram_mb", 0.0)))
                    subject_meta.update(s_meta)
                except Exception as exc:
                    subject_meta["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    if cfg.auto_unload and self._subject_seg is not None:
                        self._subject_seg.unload()
                        self._subject_seg = None

            if raw_alpha is not None:
                raw_alpha = refine_anime_cel_alpha(raw_alpha, edge_tightness=cfg.emblem_edge_tightness)
                emblem_valid, emblem_reason, emblem_info = validate_graphic_emblem_mask(
                    raw_alpha,
                    min_coverage=cfg.min_emblem_coverage,
                    max_coverage=cfg.max_emblem_coverage,
                    max_border_touches=cfg.max_border_touches,
                )
                if emblem_valid:
                    subject_alpha = raw_alpha
        elif backdrop_stats["is_nearly_blank"]:
            emblem_reason = "skipped_nearly_blank_typography_backdrop"

        subject_meta["emblem_valid"] = emblem_valid
        subject_meta["emblem_reason"] = emblem_reason
        subject_meta["emblem_info"] = emblem_info

        # 2. Construct strictly locked spatial layers (allow_depth_warp=False ALWAYS)
        layers: list[ParallaxLayer] = []
        inpaint_reports: list[dict[str, Any]] = []
        closeness_map = np.full((h, w), 0.15, dtype=np.float32)

        if emblem_valid and subject_alpha is not None:
            graphic_mode = "graphic_emblem_2plane"
            band_px = max(18, int(round(max(h, w) * max(cfg.max_shift_ratio, 0.010) * 2.2)))
            occ_mask = subject_alpha > 0.05
            k_sep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            occ_dil = cv2.dilate(occ_mask.astype(np.uint8), k_sep) > 0
            vis_bg = ~occ_dil

            if backdrop_stats["is_uniform_flat"] or cfg.inpaint_backend != "lama":
                bg_rgb, inp_rep = _inpaint_flat_graphic_backdrop(
                    clean_scene_rgb,
                    visible_mask=vis_bg,
                    occluder_mask=occ_dil,
                    band_width_px=band_px,
                )
            else:
                try:
                    if self._lama is None:
                        self._lama = _ExactLamaInpainter(
                            backend=cfg.inpaint_backend,
                            device=dev,
                            max_side=cfg.max_lama_side,
                        )
                    bg_rgb, inp_rep = _narrow_band_disocclusion_inpaint(
                        clean_scene_rgb,
                        visible_mask=vis_bg,
                        occluder_mask=occ_dil,
                        band_width_px=band_px,
                        inpainter=self._lama,
                    )
                    peak_vram_mb = max(peak_vram_mb, float(inp_rep.get("peak_vram_mb", 0.0)))
                finally:
                    if cfg.auto_unload and self._lama is not None:
                        self._lama.unload()
                        self._lama = None
            inpaint_reports.append({"layer": "bg_scene", **inp_rep})

            bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="bg_scene",
                    rgba=bg_rgba,
                    closeness=0.15,
                    is_background=True,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "background", "track": "graphic_flat"},
                )
            )

            fg_rgb = _bleed_rgb_across_alpha_edge(clean_scene_rgb, subject_alpha)
            fg_a_u8 = np.clip(np.rint(subject_alpha * 255.0), 0, 255).astype(np.uint8)
            fg_rgba = np.concatenate([fg_rgb, fg_a_u8[:, :, None]], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="fg_emblem",
                    rgba=fg_rgba,
                    closeness=0.62,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "subject", "track": "graphic_flat"},
                )
            )
            closeness_map = np.where(subject_alpha > 0.35, 0.62, 0.15).astype(np.float32)
        else:
            graphic_mode = "graphic_poster_locked"
            bg_rgba = np.concatenate([clean_scene_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
            layers.append(
                ParallaxLayer(
                    name="bg_scene",
                    rgba=bg_rgba,
                    closeness=0.15,
                    is_background=True,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "background", "track": "graphic_flat"},
                )
            )

        # 3. Floating embossed rigid typography + optional subtle shadow
        if cfg.enable_title_drop_shadow and (has_title or has_subtitle):
            shadow_rgba = build_floating_title_shadow_rgba(
                title_rgba if has_title else None,
                subtitle_rgba if has_subtitle else None,
                opacity=cfg.title_shadow_opacity,
                blur_px=cfg.title_shadow_blur_px,
                offset_xy=cfg.title_shadow_offset_px,
            )
            if shadow_rgba is not None:
                layers.append(
                    ParallaxLayer(
                        name="title_shadow",
                        rgba=shadow_rgba,
                        closeness=0.68 if graphic_mode == "graphic_emblem_2plane" else 0.55,
                        is_background=False,
                        is_rigid=True,
                        depth_map_01=None,
                        allow_depth_warp=False,
                        metadata={"role": "title_shadow"},
                    )
                )

        # Lock vertically adjacent title + subtitle onto a single floating rigid plane
        sub_z = 0.90
        title_z = 0.96
        if has_title and has_subtitle and title_rgba is not None and subtitle_rgba is not None:
            t_ys = np.where(np.any(title_rgba[:, :, 3] > 20, axis=1))[0]
            s_ys = np.where(np.any(subtitle_rgba[:, :, 3] > 20, axis=1))[0]
            if t_ys.size > 0 and s_ys.size > 0:
                t_h = max(1, int(t_ys[-1] - t_ys[0] + 1))
                v_gap = max(0, max(int(s_ys[0]) - int(t_ys[-1]), int(t_ys[0]) - int(s_ys[-1])))
                if v_gap <= int(round(t_h * 0.45)):
                    sub_z = title_z

        if has_subtitle and subtitle_rgba is not None:
            layers.append(
                ParallaxLayer(
                    name="subtitle_foreground",
                    rgba=subtitle_rgba,
                    closeness=sub_z,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "subtitle"},
                )
            )
            closeness_map = np.where(subtitle_rgba[:, :, 3] > 20, sub_z, closeness_map).astype(np.float32)
        if has_title and title_rgba is not None:
            layers.append(
                ParallaxLayer(
                    name="title_foreground",
                    rgba=title_rgba,
                    closeness=title_z,
                    is_background=False,
                    is_rigid=True,
                    depth_map_01=None,
                    allow_depth_warp=False,
                    metadata={"role": "title"},
                )
            )
            closeness_map = np.where(title_rgba[:, :, 3] > 20, title_z, closeness_map).astype(np.float32)

        focus_z = 0.62 if graphic_mode == "graphic_emblem_2plane" else 0.15
        sharp_stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=layers,
            source_type=graphic_mode,
            source_path=source_path,
            background_depth_01=None,
            metadata={
                "track": "graphic_flat",
                "graphic_mode": graphic_mode,
                "backdrop_stats": backdrop_stats,
                "subject_meta": subject_meta,
            },
        )
        # Graphic posters stay razor-sharp (no artificial bokeh blur)
        bokeh_stack = sharp_stack
        if cfg.generate_diagnostics:
            composite_rgb = sharp_stack.composite_rgb()
            depth_vis = colorize_depth_closeness(closeness_map)

            # 4. Comparison & stereo strip previews
            pw = min(w, cfg.preview_max_dim)
            ph = max(64, int(round(h * (pw / float(w)))))
            left_p = cv2.resize(clean_scene_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
            right_p = cv2.resize(composite_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
            rack_panel = np.concatenate(
                [
                    self._annotate(left_p, "Clean Graphic Backdrop"),
                    self._annotate(right_p, f"Track 3 Rigid Card ({graphic_mode})"),
                ],
                axis=1,
            )

            p_left = render_multilayer_parallax_view(
                sharp_stack,
                yaw_deg=-cfg.preview_yaw_deg,
                pitch_deg=cfg.preview_pitch_deg,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                enable_per_layer_depth=False,
                preview_max_dim=cfg.preview_max_dim,
            )
            p_center = render_multilayer_parallax_view(
                sharp_stack,
                yaw_deg=0.0,
                pitch_deg=0.0,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                enable_per_layer_depth=False,
                preview_max_dim=cfg.preview_max_dim,
            )
            p_right = render_multilayer_parallax_view(
                sharp_stack,
                yaw_deg=cfg.preview_yaw_deg,
                pitch_deg=cfg.preview_pitch_deg,
                max_shift_ratio=cfg.max_shift_ratio,
                focus_depth=focus_z,
                enable_per_layer_depth=False,
                preview_max_dim=cfg.preview_max_dim,
            )
            parallax_grid = np.concatenate(
                [
                    self._annotate(p_left, f"Left ({-cfg.preview_yaw_deg:+.0f} deg)"),
                    self._annotate(p_center, "Center (0 deg)"),
                    self._annotate(p_right, f"Right ({+cfg.preview_yaw_deg:+.0f} deg)"),
                ],
                axis=1,
            )
        else:
            composite_rgb = clean_scene_rgb
            depth_vis = np.zeros((1, 1, 3), dtype=np.uint8)
            rack_panel = np.zeros((1, 1, 3), dtype=np.uint8)
            parallax_grid = np.zeros((1, 1, 3), dtype=np.uint8)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        n_spatial = 2 if graphic_mode == "graphic_emblem_2plane" else 1
        n_text = int(has_title) + int(has_subtitle)
        metrics = {
            "track": "graphic_flat",
            "graphic_mode": graphic_mode,
            "spatial_layers": n_spatial,
            "text_layers": n_text,
            "total_layers": len(layers),
            "all_layers_warp_locked": all(not ly.allow_depth_warp for ly in layers),
            "focus_depth": round(focus_z, 4),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "total_time_ms": total_ms,
        }
        report = {
            "config": cfg.to_dict(),
            "backdrop_stats": backdrop_stats,
            "subject_meta": subject_meta,
            "inpaint_reports": inpaint_reports,
            "metrics": metrics,
            "layers": [
                {
                    "index": idx,
                    "name": ly.name,
                    "closeness": ly.closeness,
                    "is_background": ly.is_background,
                    "is_rigid": ly.is_rigid,
                    "allow_depth_warp": ly.allow_depth_warp,
                    "has_depth_map": False,
                    "active_ratio": round(float(np.mean(ly.rgba[:, :, 3] > 12)), 5),
                }
                for idx, ly in enumerate(layers)
            ],
        }
        return GraphicFlatResult(
            refined_closeness=closeness_map,
            depth_vis_rgb=depth_vis,
            subject_alpha=subject_alpha,
            sharp_stack=sharp_stack,
            bokeh_stack=bokeh_stack,
            dof_bokeh_rgb=composite_rgb,
            rack_focus_panel_rgb=rack_panel,
            parallax_grid_rgb=parallax_grid,
            focus_depth_used=focus_z,
            graphic_mode=graphic_mode,
            metrics=metrics,
            report=report,
        )

    def process_from_dirs(
        self,
        clean_dir: Path,
        *,
        title_dir: Optional[Path] = None,
        cfg: Optional[GraphicFlatConfig] = None,
    ) -> GraphicFlatResult:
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
        )

    @staticmethod
    def export(
        out_dir: Path,
        result: GraphicFlatResult,
        *,
        clean_scene_path: Optional[Path] = None,
        title_dir: Optional[Path] = None,
    ) -> Path:
        """Export Track 3 Graphic Flat bundle (compatible with WebGL cache loader)."""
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
            entry = {
                "index": idx,
                "name": ly.name,
                "rgba_file": rgba_rel,
                "depth_16bit_file": None,
                "closeness": ly.closeness,
                "is_background": ly.is_background,
                "is_rigid": ly.is_rigid,
                "allow_depth_warp": ly.allow_depth_warp,
            }
            layer_entries.append(entry)

        bokeh_layer_entries = []
        for idx, ly in enumerate(result.bokeh_stack.layers):
            rgba_rel = f"bokeh_layers/{idx:02d}_{ly.name}.png"
            write_image_rgba(out_dir / rgba_rel, ly.rgba)
            bokeh_layer_entries.append(
                {
                    "index": idx,
                    "name": ly.name,
                    "rgba_file": rgba_rel,
                    "closeness": ly.closeness,
                    "is_background": ly.is_background,
                    "is_rigid": ly.is_rigid,
                    "allow_depth_warp": ly.allow_depth_warp,
                }
            )

        manifest_path = out_dir / "depth_scene_manifest.json"
        payload = {
            "version": "1.0.0",
            "track": "graphic_flat",
            "engine": "GraphicFlatDepthEngine",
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
