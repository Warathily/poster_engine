"""Unified End-to-End Trading Card Poster Pipeline (`UnifiedCardPipeline`).

Consolidates all four specialized engines behind ONE entry point:
  Stage 1: MovieTitleEngine (+ optional DeepSeek title audit & guided Hi-SAM rescue)
  Stage 2: PosterCleanSceneEngine (native 1:1 local Big-LaMa text removal)
  Stage 3: Automatic Track Router (`live_action` | `anime` | `graphic_flat`)
  Stage 4: Track Dispatch:
           - Track 1 -> `LiveActionDepthEngine` (character-locked or scenic multi-Otsu)
           - Track 2 -> `AnimeDepthEngine` (rigid multiplane cel cards + flat/scenic backdrop)
           - Track 3 -> `GraphicFlatDepthEngine` (zero-warp graphic backdrop + embossed typography)
  Stage 5: Standard Card Asset Bundle v2.1.0 Exporter (+ structural validator + optional ZIP)

Strictly enforces sequential single-model GPU load/unload for RTX 3060 6 GB safety and
reuses verified SHA-256 disk caches across title, clean-scene, and track-routing stages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Literal, Optional

import cv2
import numpy as np

from poster_engine.card_bundle import (
    CARD_BUNDLE_PROTOCOL_VERSION,
    CardAssetBundleExporter,
    validate_card_bundle,
)
from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import compute_sha256, read_image_rgb, read_image_rgba
from poster_engine.layers.anime_depth import (
    AnimeBackdropStyle,
    AnimeDepthConfig,
    AnimeDepthEngine,
)
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    RemovalScope,
    find_existing_title_dir,
    should_reuse_clean_scene_cache,
)
from poster_engine.layers.graphic_flat_depth import (
    GraphicFlatConfig,
    GraphicFlatDepthEngine,
)
from poster_engine.layers.live_action_depth import (
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    SceneMode,
    find_existing_clean_scene_dir,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack
from poster_engine.layers.track_router import (
    RequestedTrack,
    ResolvedTrack,
    RouterBackend,
    TrackRouteDecision,
    resolve_poster_track,
)
from poster_engine.layers.vision_assist import (
    DEFAULT_DEEPSEEK_VISION_MODEL,
    VisionAssistBudget,
    VisionAssistConfig,
    VisionAssistMode,
)


@dataclass
class UnifiedCardConfig:
    """Configuration for the unified end-to-end trading card parsing pipeline."""

    # Routing
    requested_track: RequestedTrack = "auto"  # "auto" | "live_action" | "anime" | "graphic_flat"
    router_backend: RouterBackend = "auto"  # "auto" | "qwen3_vl" | "heuristic" | "deepseek"

    # Stage 1 & 2: Title & Clean Scene
    removal_scope: RemovalScope = "all_text"
    reuse_caches: bool = True

    # Track-specific overrides ("auto" delegates to router recommendation)
    live_scene_mode: Literal["auto", "character", "scenic"] = "auto"
    live_scenic_layers: int = 3
    anime_backdrop_style: AnimeBackdropStyle = "auto"
    anime_max_char_planes: int = 2
    graphic_enable_emblem_cutout: bool = True

    # Shared rendering / anti-tear controls
    device: str = "auto"
    depth_model: Literal["da3_small", "da2_small"] = "da3_small"
    inpaint_backend: Literal["lama", "opencv_fast"] = "lama"
    max_shift_ratio: Optional[float] = None  # None = track-aware anti-tear default
    enable_bokeh: bool = False  # anti-tear sharp baseline by default
    bokeh_intensity: float = 0.45
    enable_title_shadow: Optional[bool] = None  # None = True on Track 3, False on Track 1/2
    auto_unload: bool = True

    # Optional DeepSeek cloud vision assist (strictly off by default)
    title_audit_mode: VisionAssistMode = "off"
    subject_vision_assist: VisionAssistMode = "off"
    vision_assist_model: str = DEFAULT_DEEPSEEK_VISION_MODEL
    vision_max_calls_per_image: int = 1
    vision_max_batch_calls: int = 20

    # Bundle export
    export_zip: bool = True
    validate_export: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnifiedCardResult:
    asset_id: str
    source_path: Path
    clean_dir: Path
    title_dir: Optional[Path]
    bundle_dir: Path
    manifest_path: Path
    zip_path: Optional[Path]
    route: TrackRouteDecision
    track_result: Any  # LiveActionDepthResult | AnimeDepthResult | GraphicFlatResult
    layer_stack: MultiLayerStack
    clean_scene_rgb: np.ndarray
    bundle_valid: bool
    validation_errors: list[str]
    manifest: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)


def _clean_dir_matches_source(clean_dir: Optional[Path], source_sha256: str) -> bool:
    if clean_dir is None or not (clean_dir / "clean_scene.png").is_file():
        return False
    mf = clean_dir / "clean_scene_manifest.json"
    if not mf.is_file():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        cached_sha = data.get("source_sha256")
        if cached_sha and cached_sha != source_sha256:
            return False
        return True
    except Exception:
        return False


def _resolve_linked_title_dir(clean_dir: Path, explicit_title_dir: Optional[Path]) -> Optional[Path]:
    if explicit_title_dir is not None and explicit_title_dir.is_dir():
        return explicit_title_dir
    mf = clean_dir / "clean_scene_manifest.json"
    if mf.is_file():
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            td = data.get("title_dir")
            if td and Path(td).is_dir():
                return Path(td)
        except Exception:
            pass
    extracted = clean_dir / "extracted_title"
    if extracted.is_dir():
        return extracted
    return None


def _load_optional_mask(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


class UnifiedCardPipeline:
    """Single-entry orchestrator converting any poster into a validated v2.1.0 Card Asset Bundle."""

    def __init__(self, device: str = "auto") -> None:
        self.device = device

    @staticmethod
    def resolve_input(input_ref: str | Path) -> tuple[Path, str]:
        """Resolve a local file path or exact dataset `asset_id` -> `(path, asset_id)`."""
        p = Path(input_ref)
        if p.is_file():
            return p, p.stem
        rec = PosterDataset().get_by_asset_id(str(input_ref))
        if rec is not None and rec.path.is_file():
            return rec.path, rec.asset_id
        raise FileNotFoundError(f"输入既不是有效文件路径，也不是测试集中的精确 asset_id: {input_ref}")

    def run(
        self,
        input_ref: str | Path,
        *,
        cfg: Optional[UnifiedCardConfig] = None,
        output_dir: Optional[Path] = None,
        clean_dir: Optional[Path] = None,
        title_dir: Optional[Path] = None,
        task_id: Optional[str] = None,
        vision_budget: Optional[VisionAssistBudget] = None,
        route_decision_override: Optional[TrackRouteDecision] = None,
    ) -> UnifiedCardResult:
        """Execute full unified pipeline and export a validated Protocol v2.1.0 Card Asset Bundle."""
        t_start = time.perf_counter()
        cfg = cfg or UnifiedCardConfig(device=self.device)
        dev = cfg.device if cfg.device != "auto" else self.device

        source_path, asset_id = self.resolve_input(input_ref)
        source_sha = compute_sha256(source_path)
        poster_rgb = read_image_rgb(source_path)
        shared_task_id = task_id or asset_id
        budget = vision_budget or VisionAssistBudget(
            max_calls=int(cfg.vision_max_batch_calls),
            max_calls_per_image=int(cfg.vision_max_calls_per_image),
        )
        peak_vram_mb = 0.0

        # --- Stage 1 & 2: Title Extraction + Clean Scene Inpainting (with SHA-256 verified cache reuse) ---
        resolved_clean_dir = clean_dir
        resolved_title_dir = title_dir
        clean_stage_source = "explicit_dir"

        if resolved_clean_dir is None:
            if cfg.reuse_caches:
                cand_clean = find_existing_clean_scene_dir(asset_id, preferred_scope=cfg.removal_scope)
                if (
                    cand_clean is not None
                    and _clean_dir_matches_source(cand_clean, source_sha)
                    and should_reuse_clean_scene_cache(cand_clean, cfg.title_audit_mode)
                ):
                    resolved_clean_dir = cand_clean
                    clean_stage_source = "cached_clean_scene"

        if resolved_clean_dir is None:
            if cfg.reuse_caches and resolved_title_dir is None:
                resolved_title_dir = find_existing_title_dir(source_path, asset_id=asset_id)

            cs_engine = PosterCleanSceneEngine(device=dev)
            cs_cfg = CleanSceneConfig(
                removal_scope=cfg.removal_scope,
                device=dev,
                auto_unload=cfg.auto_unload,
            )
            resolved_clean_dir = default_outputs_root() / "clean_scenes" / f"{asset_id}_{cfg.removal_scope}"
            try:
                if resolved_title_dir is not None and cfg.title_audit_mode != "per_image":
                    cs_res = cs_engine.clean_from_title_dir(source_path, resolved_title_dir, cfg=cs_cfg)
                    clean_stage_source = "computed_from_cached_title"
                else:
                    from poster_engine.typography.title_engine import MovieTitleEngine

                    ta_cfg = VisionAssistConfig(
                        mode=cfg.title_audit_mode,
                        domain="anime" if cfg.requested_track == "anime" else "live_action",
                        model=cfg.vision_assist_model,
                        max_batch_calls=int(cfg.vision_max_batch_calls),
                    )
                    cs_res, t_res, _ = cs_engine.clean_poster_with_title_audit(
                        poster_rgb,
                        cfg=cs_cfg,
                        title_audit_cfg=ta_cfg,
                        task_id=shared_task_id,
                        vision_budget=budget,
                    )
                    if t_res is not None:
                        resolved_title_dir = resolved_clean_dir / "extracted_title"
                        MovieTitleEngine.export(resolved_title_dir, source_path, t_res)
                    else:
                        resolved_title_dir = None
                    clean_stage_source = "computed_end_to_end"
                peak_vram_mb = max(peak_vram_mb, float(cs_res.metrics.get("peak_vram_mb", 0.0)))
                cs_engine.export(resolved_clean_dir, source_path, cs_res, title_dir=resolved_title_dir)
            finally:
                cs_engine.unload_gpu_models()

        resolved_title_dir = _resolve_linked_title_dir(resolved_clean_dir, resolved_title_dir)
        clean_scene_rgb = read_image_rgb(resolved_clean_dir / "clean_scene.png")
        text_removal_mask = _load_optional_mask(resolved_clean_dir / "removal_mask.png")

        # --- Stage 3: Automatic Track Routing ---
        if route_decision_override is not None:
            route = route_decision_override
        else:
            route = resolve_poster_track(
                poster_rgb,
                requested_track=cfg.requested_track,
                router_backend=cfg.router_backend,
                clean_scene_rgb=clean_scene_rgb,
                use_cache=cfg.reuse_caches,
                task_id=shared_task_id,
                vision_budget=budget,
            )
        peak_vram_mb = max(peak_vram_mb, float(route.peak_vram_mb))

        selected_track: ResolvedTrack = route.selected_track

        # --- Stage 4: Dispatch to Track 1 / Track 2 / Track 3 ---
        if selected_track == "live_action":
            resolved_scene_mode: SceneMode = (
                cfg.live_scene_mode if cfg.live_scene_mode != "auto" else route.live_scene_mode
            )
            shift = cfg.max_shift_ratio if cfg.max_shift_ratio is not None else (
                0.012 if resolved_scene_mode == "scenic" else 0.008
            )
            va_cfg = VisionAssistConfig(
                mode=cfg.subject_vision_assist,
                domain="live_action",
                model=cfg.vision_assist_model,
                max_batch_calls=int(cfg.vision_max_batch_calls),
            )
            t1_cfg = LiveActionDepthConfig(
                scene_mode=resolved_scene_mode,
                depth_model=cfg.depth_model,
                device=dev,
                enable_subject_guidance=True,
                enable_person_completeness_guard=(resolved_scene_mode == "character"),
                vision_assist=va_cfg,
                num_spatial_layers=int(cfg.live_scenic_layers if resolved_scene_mode == "scenic" else 2),
                max_shift_ratio=float(shift),
                inpaint_backend=cfg.inpaint_backend,
                enable_optical_bokeh=bool(cfg.enable_bokeh),
                aperture=float(cfg.bokeh_intensity),
                generate_rack_focus_panel=False,
                enable_title_drop_shadow=bool(cfg.enable_title_shadow)
                if cfg.enable_title_shadow is not None
                else False,
                auto_unload=cfg.auto_unload,
            )
            t1_engine = LiveActionDepthEngine(device=dev)
            try:
                track_res = t1_engine.process_from_dirs(
                    resolved_clean_dir,
                    title_dir=resolved_title_dir,
                    cfg=t1_cfg,
                    task_id=shared_task_id,
                    vision_budget=budget,
                )
            finally:
                t1_engine.unload_gpu_models()
            export_stack = track_res.bokeh_stack if cfg.enable_bokeh else track_res.sharp_stack

        elif selected_track == "anime":
            resolved_bstyle: AnimeBackdropStyle = (
                cfg.anime_backdrop_style if cfg.anime_backdrop_style != "auto" else route.anime_backdrop_style
            )
            shift = cfg.max_shift_ratio if cfg.max_shift_ratio is not None else 0.009
            va_cfg = VisionAssistConfig(
                mode=cfg.subject_vision_assist,
                domain="anime",
                model=cfg.vision_assist_model,
                max_batch_calls=int(cfg.vision_max_batch_calls),
            )
            t2_cfg = AnimeDepthConfig(
                backdrop_style=resolved_bstyle,
                depth_model=cfg.depth_model,
                device=dev,
                enable_subject_guidance=True,
                enable_multiplane_split=True,
                max_character_planes=int(cfg.anime_max_char_planes),
                vision_assist=va_cfg,
                max_shift_ratio=float(shift),
                inpaint_backend=cfg.inpaint_backend,
                enable_bg_depth_warp=False,
                enable_background_blur=bool(cfg.enable_bokeh),
                blur_intensity=float(min(0.45, cfg.bokeh_intensity)),
                enable_title_drop_shadow=bool(cfg.enable_title_shadow)
                if cfg.enable_title_shadow is not None
                else False,
                auto_unload=cfg.auto_unload,
            )
            t2_engine = AnimeDepthEngine(device=dev)
            try:
                track_res = t2_engine.process_from_dirs(
                    resolved_clean_dir,
                    title_dir=resolved_title_dir,
                    cfg=t2_cfg,
                    task_id=shared_task_id,
                    vision_budget=budget,
                )
            finally:
                t2_engine.unload_gpu_models()
            export_stack = track_res.bokeh_stack if cfg.enable_bokeh else track_res.sharp_stack

        else:
            # Track 3: Graphic Flat / Minimalist / Op-Art / Typography-Centric
            shift = cfg.max_shift_ratio if cfg.max_shift_ratio is not None else 0.007
            t3_cfg = GraphicFlatConfig(
                device=dev,
                enable_emblem_cutout=bool(cfg.graphic_enable_emblem_cutout),
                max_shift_ratio=float(shift),
                inpaint_backend=cfg.inpaint_backend,
                enable_title_drop_shadow=bool(cfg.enable_title_shadow)
                if cfg.enable_title_shadow is not None
                else True,
                auto_unload=cfg.auto_unload,
            )
            t3_engine = GraphicFlatDepthEngine(device=dev)
            try:
                track_res = t3_engine.process_from_dirs(
                    resolved_clean_dir,
                    title_dir=resolved_title_dir,
                    cfg=t3_cfg,
                )
            finally:
                t3_engine.unload_gpu_models()
            export_stack = track_res.sharp_stack

        peak_vram_mb = max(peak_vram_mb, float(track_res.metrics.get("peak_vram_mb", 0.0)))
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        # --- Stage 5: Export & Validate Standard Card Asset Bundle v2.1.0 ---
        bundle_dir = Path(output_dir) if output_dir is not None else (
            default_outputs_root() / "card_bundles" / asset_id
        )
        unified_metrics = {
            **track_res.metrics,
            "selected_track": selected_track,
            "route_source": route.source,
            "route_confidence": route.confidence,
            "pipeline_peak_vram_mb": round(peak_vram_mb, 2),
            "pipeline_total_time_ms": total_ms,
        }
        provenance = {
            "protocol_version": CARD_BUNDLE_PROTOCOL_VERSION,
            "clean_stage_source": clean_stage_source,
            "clean_dir": str(resolved_clean_dir),
            "title_dir": str(resolved_title_dir) if resolved_title_dir else None,
            "config": cfg.to_dict(),
            "vision_budget": budget.to_dict(),
            "track_report": track_res.report,
        }
        exported = CardAssetBundleExporter.export(
            bundle_dir,
            asset_id=asset_id,
            source_path=source_path,
            clean_scene_rgb=clean_scene_rgb,
            refined_closeness=track_res.refined_closeness,
            depth_vis_rgb=track_res.depth_vis_rgb,
            layer_stack=export_stack,
            parallax_grid_rgb=track_res.parallax_grid_rgb,
            dof_bokeh_rgb=track_res.dof_bokeh_rgb,
            routing_dict=route.to_dict(),
            track=selected_track,
            focus_depth=float(track_res.focus_depth_used),
            max_shift_ratio=float(shift),
            subject_alpha=track_res.subject_alpha,
            text_removal_mask=text_removal_mask,
            metrics=unified_metrics,
            provenance=provenance,
            pack_zip=bool(cfg.export_zip),
        )

        bundle_valid = True
        val_errors: list[str] = []
        if cfg.validate_export:
            bundle_valid, val_errors = validate_card_bundle(bundle_dir)

        return UnifiedCardResult(
            asset_id=asset_id,
            source_path=source_path,
            clean_dir=resolved_clean_dir,
            title_dir=resolved_title_dir,
            bundle_dir=bundle_dir,
            manifest_path=exported["manifest_path"],
            zip_path=exported["zip_path"],
            route=route,
            track_result=track_res,
            layer_stack=export_stack,
            clean_scene_rgb=clean_scene_rgb,
            bundle_valid=bundle_valid,
            validation_errors=val_errors,
            manifest=exported["manifest"],
            metrics=unified_metrics,
        )
