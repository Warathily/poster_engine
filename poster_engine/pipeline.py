"""End-to-end Poster Intelligence Engine Pipeline (single & batch + caching + asset export)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from poster_engine.config import (
    DepthConfig,
    DepthPostprocessConfig,
    OCRConfig,
    ParallaxConfig,
    PipelineConfig,
    default_outputs_root,
)
from poster_engine.dataset import PosterDataset, PosterRecord
from poster_engine.depth import DepthModelManager, DepthResult
from poster_engine.io_utils import read_image_rgb
from poster_engine.ocr import OCRResult, PosterOCREngine
from poster_engine.postprocess import (
    RefinementResult,
    refine_poster_depth,
    render_multi_angle_previews,
    render_parallax_view,
)
from poster_engine.protocol import AssetBundleWriter


@dataclass
class PipelineOutput:
    poster: PosterRecord
    image_rgb: np.ndarray
    depth_result: DepthResult
    ocr_result: OCRResult
    refinement_result: RefinementResult
    parallax_views: dict[str, np.ndarray]
    total_time_ms: float
    exported_files: Optional[dict[str, Path]] = None
    processing_report: Optional[dict[str, Any]] = None


class PosterIntelligencePipeline:
    """Orchestrates depth estimation, multilingual OCR, depth refinement, parallax & export.

    Maintains in-memory caches keyed by (poster_sha256, model/preset) so interactive
    Poster Lab parameter adjustments and A/B/C/D ablation runs avoid redundant inference.
    """

    def __init__(self) -> None:
        self.depth_manager = DepthModelManager()
        self.ocr_engine = PosterOCREngine()
        self._depth_cache: dict[tuple[str, str, int, str], DepthResult] = {}
        self._ocr_cache: dict[tuple[str, str, int, float], OCRResult] = {}

    def clear_caches(self) -> None:
        self._depth_cache.clear()
        self._ocr_cache.clear()

    def unload_models(self) -> None:
        self.depth_manager.unload_all()

    def run_depth(
        self,
        poster: PosterRecord,
        image_rgb: np.ndarray,
        cfg: DepthConfig,
        use_cache: bool = True,
    ) -> DepthResult:
        cache_key = (poster.sha256, cfg.model_key, cfg.da3_process_res, cfg.device)
        if use_cache and cache_key in self._depth_cache:
            return self._depth_cache[cache_key]
        res = self.depth_manager.predict(image_rgb, cfg)
        if use_cache:
            self._depth_cache[cache_key] = res
        return res

    def run_ocr(
        self,
        poster: PosterRecord,
        image_rgb: np.ndarray,
        cfg: OCRConfig,
        use_cache: bool = True,
    ) -> OCRResult:
        if not cfg.enabled:
            return self.ocr_engine.analyze(image_rgb, cfg)
        cache_key = (poster.sha256, cfg.ocr_preset, cfg.max_input_side, cfg.rec_score_threshold)
        if use_cache and cache_key in self._ocr_cache:
            return self._ocr_cache[cache_key]
        res = self.ocr_engine.analyze(image_rgb, cfg)
        if use_cache:
            self._ocr_cache[cache_key] = res
        return res

    def process_poster(
        self,
        poster: PosterRecord,
        cfg: PipelineConfig,
        *,
        export_dir: Optional[Path] = None,
        use_cache: bool = True,
        preview_max_dim: int = 960,
        layer_stack: Optional[Any] = None,
        text_separation: Optional[Any] = None,
        recomposition_diagnostics: Optional[Any] = None,
    ) -> PipelineOutput:
        if not poster.valid:
            raise ValueError(f"Poster is invalid: {poster.path} ({poster.error})")

        t_total = time.perf_counter()
        image_rgb = read_image_rgb(poster.path)

        # 1. Depth Estimation
        depth_res = self.run_depth(poster, image_rgb, cfg.depth, use_cache=use_cache)

        # 2. Multilingual OCR & Text Protection Mask
        ocr_res = self.run_ocr(poster, image_rgb, cfg.ocr, use_cache=use_cache)

        # 3. Depth Post-Processing & Text Protection
        t_ref = time.perf_counter()
        ref_res = refine_poster_depth(
            raw_depth=depth_res.raw_depth,
            near_is_larger=depth_res.near_is_larger,
            image_rgb=image_rgb,
            cfg=cfg.postprocess,
            text_mask_hard=ocr_res.hard_mask if cfg.ocr.enabled else None,
            text_mask_soft=ocr_res.soft_mask if cfg.ocr.enabled else None,
        )
        ref_ms = (time.perf_counter() - t_ref) * 1000.0

        # 4. Real Depth-Based Parallax Preview Rendering
        t_par = time.perf_counter()
        p_cfg = ParallaxConfig(
            yaw_deg=cfg.parallax.yaw_deg,
            pitch_deg=cfg.parallax.pitch_deg,
            max_shift_ratio=cfg.postprocess.max_parallax_shift_ratio,
            focus_depth=cfg.parallax.focus_depth,
            depth_strength=1.0,  # depth_strength already applied in refined_closeness
            border_mode=cfg.parallax.border_mode,
        )
        if cfg.save_multi_angle_preview:
            parallax_views = render_multi_angle_previews(
                image_rgb,
                ref_res.refined_closeness,
                p_cfg,
                angle_deg=cfg.preview_angle_deg,
                preview_max_dim=preview_max_dim,
            )
        else:
            parallax_views = {
                "current": render_parallax_view(
                    image_rgb,
                    ref_res.refined_closeness,
                    p_cfg,
                    preview_max_dim=preview_max_dim,
                )
            }
        par_ms = (time.perf_counter() - t_par) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        report = {
            "status": "ok",
            "source_poster": poster.to_dict(),
            "pipeline_config": cfg.to_dict(),
            "timings_ms": {
                "depth_load_ms": round(depth_res.load_time_ms, 2),
                "depth_inference_ms": round(depth_res.inference_time_ms, 2),
                "ocr_inference_ms": round(ocr_res.inference_time_ms, 2),
                "refinement_ms": round(ref_ms, 2),
                "parallax_render_ms": round(par_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "depth_metrics": depth_res.metadata_dict(),
            "ocr_metrics": ocr_res.summary_dict(),
            "refinement_metrics": ref_res.summary_dict(),
            "warnings": self._collect_warnings(depth_res, ocr_res, ref_res),
        }

        exported_files = None
        if export_dir is not None:
            writer = AssetBundleWriter(export_dir)
            exported_files = writer.write_bundle(
                poster=poster,
                raw_depth=depth_res.raw_depth,
                raw_depth_vis=depth_res.raw_visualization(),
                raw_depth_meta=depth_res.metadata_dict(),
                refined_closeness=ref_res.refined_closeness,
                refined_depth_vis=ref_res.refined_visualization(),
                refined_meta=ref_res.summary_dict(),
                ocr_raw_payload=ocr_res.raw_json_payload(),
                ocr_vis=ocr_res.visualization,
                text_mask_hard=ocr_res.hard_mask,
                text_mask_soft=ocr_res.soft_mask,
                ocr_summary=ocr_res.summary_dict(),
                parallax_views=parallax_views,
                parallax_meta={
                    "max_shift_ratio": cfg.postprocess.max_parallax_shift_ratio,
                    "depth_strength": cfg.postprocess.depth_strength,
                    "preview_angle_deg": cfg.preview_angle_deg,
                },
                processing_report=report,
                layer_stack=layer_stack,
                text_separation=text_separation,
                recomposition_diagnostics=recomposition_diagnostics,
            )

        return PipelineOutput(
            poster=poster,
            image_rgb=image_rgb,
            depth_result=depth_res,
            ocr_result=ocr_res,
            refinement_result=ref_res,
            parallax_views=parallax_views,
            total_time_ms=total_ms,
            exported_files=exported_files,
            processing_report=report,
        )

    @staticmethod
    def _collect_warnings(
        depth_res: DepthResult, ocr_res: OCRResult, ref_res: RefinementResult
    ) -> list[str]:
        warns: list[str] = []
        if depth_res.extra_meta.get("oom_fallback_to_cpu"):
            warns.append("GPU OOM occurred during depth inference; fell back to CPU.")
        if ocr_res.error:
            warns.append(f"OCR error: {ocr_res.error}")
        elif ocr_res.detection_failed:
            warns.append("OCR detected 0 text boxes (check stylized typography or low-contrast title).")
        if ocr_res.recognition_failed_boxes > 0:
            warns.append(
                f"OCR recognition failed/low-confidence on {ocr_res.recognition_failed_boxes}/"
                f"{ocr_res.detected_boxes} detected boxes; all detected polygons remain protected."
            )
        if ref_res.fallback_to_flat:
            warns.append(f"Depth fell back to flat plane: {ref_res.fallback_reason}")
        return warns

    def process_image_path(
        self,
        image_path: Path,
        cfg: PipelineConfig,
        *,
        export_dir: Optional[Path] = None,
        use_cache: bool = True,
    ) -> PipelineOutput:
        poster = PosterDataset.inspect_image(Path(image_path))
        return self.process_poster(poster, cfg, export_dir=export_dir, use_cache=use_cache)

    def process_batch(
        self,
        posters: list[PosterRecord],
        cfg: PipelineConfig,
        *,
        output_root: Optional[Path] = None,
        run_tag: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int, PosterRecord, str], None]] = None,
    ) -> list[dict[str, Any]]:
        out_root = Path(output_root) if output_root else (default_outputs_root() / "assets")
        tag = run_tag or f"{cfg.depth.model_key}_{'prot' if cfg.postprocess.enable_text_protection else 'raw'}"
        batch_records: list[dict[str, Any]] = []
        total = len(posters)
        for i, poster in enumerate(posters, start=1):
            bundle_dir = out_root / poster.asset_id / tag
            try:
                out = self.process_poster(poster, cfg, export_dir=bundle_dir, use_cache=True)
                rec = {
                    "asset_id": poster.asset_id,
                    "category": poster.category,
                    "status": "ok",
                    "bundle_dir": str(bundle_dir),
                    "timings_ms": out.processing_report["timings_ms"],
                    "peak_vram_mb": out.depth_result.peak_vram_mb,
                    "detected_boxes": out.ocr_result.detected_boxes,
                    "recognized_boxes": out.ocr_result.recognized_boxes,
                    "recognition_failed_boxes": out.ocr_result.recognition_failed_boxes,
                    "text_coverage_ratio": round(out.ocr_result.text_coverage_ratio, 5),
                    "text_depth_std_before": out.refinement_result.diagnostics.get(
                        "text_stats_before", {}
                    ).get("mean_component_depth_std"),
                    "text_depth_std_after": out.refinement_result.diagnostics.get(
                        "text_stats_after", {}
                    ).get("mean_component_depth_std"),
                    "text_depth_std_reduction_pct": out.refinement_result.diagnostics.get(
                        "text_depth_std_reduction_pct"
                    ),
                    "fallback_to_flat": out.refinement_result.fallback_to_flat,
                    "fallback_reason": out.refinement_result.fallback_reason,
                    "warnings": out.processing_report["warnings"],
                }
                if progress_cb:
                    progress_cb(i, total, poster, "ok")
            except Exception as exc:
                rec = {
                    "asset_id": poster.asset_id,
                    "category": poster.category,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if progress_cb:
                    progress_cb(i, total, poster, f"failed: {exc}")
            batch_records.append(rec)
        return batch_records
