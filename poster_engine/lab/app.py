"""Module 5 (V2): Poster Lab — Interactive Multi-Mode 2.5D Parallax & Diagnostics Lab.

Incrementally extends V1/V1.5 without removing any existing functionality:
- Mode 1 (`auto` / `ldi_depth_layers`): V2 Text-First + LDI/SLIDE Depth-Aware Variable Multi-Layer
  (2–5 RGBA layers, narrow-band disocclusion inpainting, per-layer 16-bit DepthFlow relief,
   rigid decontaminated typography).
- Mode 2 (`text_first_3layer`): V2 Text-First BiRefNet 3-Layer Rigid Stack (clean depth & subject
  computed strictly on `text_free_scene_rgb`, zero title leakage).
- Mode 3 (`single_pom`): Retained Single-Layer 16-bit DepthFlow 2-Stage POM baseline.
- Diagnostics Sub-Tab: Visualizes `text_free_scene`, the 3 separated text masks (`OCR Region`,
  `Text Alpha`, `Text Removal`), Zero-Parallax Recomposition, 5x Pixel Error Heatmap, MAE/SSIM/PSNR,
  and non-mask immutability audit (`non_mask_max_diff == 0`).
- Tab 2: Expanded side-by-side comparison (Raw POM / Refined POM / V1 Legacy 3-Layer /
  V2 Text-First 3-Layer / V2 LDI Depth-Aware).
- Tab 3: Retained See-through (SIGGRAPH 2026) Anime Multi-Layer PSD Lab.
- Tab 4: Retained 30-Poster Dataset Integrity Overview.
"""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import numpy as np

from poster_engine.card_bundle import load_card_bundle_as_stack
from poster_engine.card_pipeline import UnifiedCardConfig, UnifiedCardPipeline, UnifiedCardResult
from poster_engine.config import (
    DepthConfig,
    DepthPostprocessConfig,
    OCRConfig,
    ParallaxConfig,
    PipelineConfig,
    default_outputs_root,
)
from poster_engine.dataset import PosterDataset, PosterRecord
from poster_engine.lab.multilayer_webgl import build_multilayer_webgl_html
from poster_engine.lab.webgl_viewer import build_webgl_parallax_html
from poster_engine.layers import (
    AnimeDepthConfig,
    AnimeDepthEngine,
    AnimeDepthResult,
    CleanSceneConfig,
    DEFAULT_SEETHROUGH_ROOT,
    LDIDepthLayeredReconstructor,
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    LiveActionDepthResult,
    ModeDecision,
    MultiLayerStack,
    PosterBackgroundInpainter,
    PosterCleanSceneEngine,
    PosterMultiLayerReconstructor,
    QwenImageLayeredAdapter,
    RecompositionDiagnostics,
    TextSeparationResult,
    discover_local_seethrough_psds,
    evaluate_zero_parallax_recomposition,
    find_existing_clean_scene_dir,
    find_existing_title_dir,
    load_seethrough_psd,
    render_layered_cinema_bokeh,
    run_seethrough_subprocess,
    select_render_mode,
    separate_text_first,
)
from poster_engine.io_utils import read_image_rgb
from poster_engine.pipeline import PipelineOutput, PosterIntelligencePipeline
from poster_engine.postprocess import refine_poster_depth, render_parallax_view
from poster_engine.typography import (
    ROLE_LABELS_ZH,
    PosterTypographyEngine,
    TypographyConfig,
    TypographyExtractionResult,
    composite_rgba_on_backdrop,
)


def _rgba_on_checkerboard(rgba: np.ndarray, tile: int = 16) -> np.ndarray:
    """Composite an RGBA layer onto a dark studio checkerboard for clear UI inspection."""
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w))
    grid = (((yy // tile) + (xx // tile)) % 2).astype(np.float32)
    bg = np.where(grid[:, :, None] > 0.5, 42.0, 26.0)
    bg_rgb = np.repeat(bg, 3, axis=2)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    comp = rgba[:, :, :3].astype(np.float32) * a + bg_rgb * (1.0 - a)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def _gray_to_rgb(mask_u8: np.ndarray) -> np.ndarray:
    return np.stack([mask_u8, mask_u8, mask_u8], axis=-1)


class PosterLabController:
    def __init__(self, dataset_dir: Optional[Path] = None) -> None:
        self.dataset = PosterDataset(dataset_dir=dataset_dir)
        self.pipeline = PosterIntelligencePipeline()
        self.reconstructor = PosterMultiLayerReconstructor()
        self.ldi_reconstructor = LDIDepthLayeredReconstructor()
        self.typography_engine = PosterTypographyEngine(device="auto", keep_models_loaded=False)
        self.clean_scene_engine = PosterCleanSceneEngine(device="auto")
        self.live_depth_engine = LiveActionDepthEngine(device="auto")
        self.anime_depth_engine = AnimeDepthEngine(device="auto")
        self.card_pipeline = UnifiedCardPipeline(device="auto")
        self.qwen_report = QwenImageLayeredAdapter().check_hardware_support()

        self._text_sep_cache: dict[tuple, TextSeparationResult] = {}
        self._tf_depth_cache: dict[tuple, np.ndarray] = {}
        self._layer_cache: dict[tuple, MultiLayerStack] = {}

        self._last_output: Optional[PipelineOutput] = None
        self._last_cfg: Optional[PipelineConfig] = None
        self._last_stack: Optional[MultiLayerStack] = None
        self._last_text_sep: Optional[TextSeparationResult] = None
        self._last_diag: Optional[RecompositionDiagnostics] = None
        self._last_mode_decision: Optional[ModeDecision] = None
        self._last_render_mode: str = "ldi_depth_layers"
        self._last_seethrough_stack: Optional[MultiLayerStack] = None
        self._last_typo_result: Optional[TypographyExtractionResult] = None
        self._last_typo_poster: Optional[PosterRecord] = None
        self._last_typo_rgb: Optional[np.ndarray] = None
        self._last_title_sha: Optional[str] = None
        self._last_title_rgba: Optional[np.ndarray] = None
        self._last_title_boxes: Optional[list[tuple[int, int, int, int]]] = None
        self._last_title_excluded_boxes: Optional[list[tuple[int, int, int, int]]] = None
        self._last_title_dir: Optional[Path] = None
        self._last_clean_sha: Optional[str] = None
        self._last_clean_dir: Optional[Path] = None
        self._last_live_result: Optional[LiveActionDepthResult] = None
        self._last_live_asset_id: Optional[str] = None
        self._last_anime_result: Optional[AnimeDepthResult] = None
        self._last_anime_asset_id: Optional[str] = None
        self._last_card_result: Optional[UnifiedCardResult] = None

    def dataset_choices(self, category: str = "ALL") -> list[tuple[str, str]]:
        recs = self.dataset.valid_records
        if category and category != "ALL":
            recs = [r for r in recs if r.category == category]
        return [(r.display_label, r.asset_id) for r in recs]

    def seethrough_psd_choices(self) -> list[tuple[str, str]]:
        psds = discover_local_seethrough_psds(DEFAULT_SEETHROUGH_ROOT)
        return [(f"{p.parent.name} / {p.name}", str(p)) for p in psds]

    def _resolve_poster(
        self, uploaded_path: Optional[str], selected_asset_id: Optional[str]
    ) -> PosterRecord:
        if uploaded_path:
            p = Path(uploaded_path)
            if p.is_file():
                rec = PosterDataset.inspect_image(p)
                if not rec.valid:
                    raise gr.Error(f"上传图片无法解码: {rec.error}")
                return rec
        if selected_asset_id:
            rec = self.dataset.get_by_asset_id(selected_asset_id)
            if rec is not None and rec.valid:
                return rec
        if self.dataset.valid_records:
            return self.dataset.valid_records[0]
        raise gr.Error("请上传一张海报或选择测试集中的有效海报。")

    @staticmethod
    def _build_config(
        model_key: str,
        device: str,
        ocr_enabled: bool,
        ocr_preset: str,
        enable_clip: bool,
        enable_smooth: bool,
        enable_contour: bool,
        enable_text_prot: bool,
        text_strategy: str,
        enable_soft_blend: bool,
        force_flat: bool,
        depth_strength: float,
        max_shift_ratio: float,
        yaw_deg: float,
        pitch_deg: float,
    ) -> PipelineConfig:
        return PipelineConfig(
            depth=DepthConfig(model_key=model_key, device=device),  # type: ignore[arg-type]
            ocr=OCRConfig(enabled=ocr_enabled, ocr_preset=ocr_preset),  # type: ignore[arg-type]
            postprocess=DepthPostprocessConfig(
                enable_percentile_clip=enable_clip,
                enable_edge_aware_smooth=enable_smooth,
                enable_subject_contour_preserve=enable_contour,
                enable_text_protection=enable_text_prot,
                text_strategy=text_strategy,  # type: ignore[arg-type]
                enable_soft_mask_blend=enable_soft_blend,
                depth_strength=float(depth_strength),
                max_parallax_shift_ratio=float(max_shift_ratio),
                force_flat_fallback=force_flat,
            ),
            parallax=ParallaxConfig(
                yaw_deg=float(yaw_deg),
                pitch_deg=float(pitch_deg),
                max_shift_ratio=float(max_shift_ratio),
                depth_strength=1.0,
            ),
            save_multi_angle_preview=False,
        )

    @staticmethod
    def _format_ocr_rows(out: PipelineOutput) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for b in out.ocr_result.boxes:
            rows.append(
                [
                    b["index"],
                    b["text"],
                    b["score"],
                    "OK" if b["recognition_ok"] else (b["failure_stage"] or "REC_FAIL"),
                    "YES" if b["protected"] else "NO",
                    b["bbox_xyxy"],
                ]
            )
        return rows

    @staticmethod
    def _format_layer_rows(stack: MultiLayerStack) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for i, lyr in enumerate(stack.layers):
            cov = float(np.mean(lyr.rgba[:, :, 3] > 20)) * 100.0
            if lyr.is_background:
                kind = "Background (深度图)" if lyr.depth_map_01 is not None else "Background"
            elif lyr.is_rigid:
                kind = "Rigid Protection (刚性)"
            elif lyr.depth_map_01 is not None:
                kind = "Spatial + 独立深度"
            else:
                kind = "Foreground"
            rows.append([i, lyr.name, round(float(lyr.closeness), 3), kind, f"{cov:.1f}%"])
        return rows

    def _get_or_build_text_sep(
        self,
        out: PipelineOutput,
        enable_text: bool,
        inpaint_backend: str,
        device: str,
    ) -> TextSeparationResult:
        key = (
            out.poster.sha256,
            bool(enable_text),
            inpaint_backend,
            device,
            len(out.ocr_result.boxes),
        )
        if key in self._text_sep_cache:
            return self._text_sep_cache[key]
        h, w = out.image_rgb.shape[:2]
        if not enable_text or not out.ocr_result.boxes:
            zeros_u8 = np.zeros((h, w), dtype=np.uint8)
            sep = TextSeparationResult(
                ocr_region_mask=zeros_u8,
                text_alpha_mask=np.zeros((h, w), dtype=np.float32),
                text_removal_mask=zeros_u8.copy(),
                text_free_scene_rgb=out.image_rgb.copy(),
                text_rgba=np.zeros((h, w, 4), dtype=np.uint8),
                has_text=False,
                metadata={"total_ms": 0.0, "has_text": False, "inpaint_meta": {"non_mask_max_diff": 0}},
            )
        else:
            self.pipeline.unload_models()
            sep = separate_text_first(
                out.image_rgb,
                out.ocr_result.boxes,
                inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
                device=device,
                use_neural_text_matter=True,
            )
        self._text_sep_cache[key] = sep
        return sep

    def _get_or_build_text_free_depth(
        self,
        out: PipelineOutput,
        text_sep: TextSeparationResult,
        cfg: PipelineConfig,
    ) -> np.ndarray:
        if not text_sep.has_text:
            return out.refinement_result.refined_closeness
        key = (
            out.poster.sha256,
            cfg.depth.model_key,
            cfg.depth.da3_process_res,
            cfg.depth.device,
            int(np.sum(text_sep.text_removal_mask > 0)),
        )
        if key in self._tf_depth_cache:
            return self._tf_depth_cache[key]
        d_res = self.pipeline.depth_manager.predict(text_sep.text_free_scene_rgb, cfg.depth)
        ref = refine_poster_depth(
            d_res.raw_depth,
            d_res.near_is_larger,
            text_sep.text_free_scene_rgb,
            DepthPostprocessConfig(
                enable_percentile_clip=cfg.postprocess.enable_percentile_clip,
                enable_edge_aware_smooth=cfg.postprocess.enable_edge_aware_smooth,
                enable_subject_contour_preserve=cfg.postprocess.enable_subject_contour_preserve,
                enable_text_protection=False,
                depth_strength=1.0,
            ),
        )
        self._tf_depth_cache[key] = ref.refined_closeness
        return ref.refined_closeness

    def _get_or_build_stack(
        self,
        out: PipelineOutput,
        cfg: PipelineConfig,
        mode: str,
        enable_subject: bool,
        enable_text: bool,
        inpaint_backend: str,
        device: str,
        max_shift_ratio: float,
        requested_ldi_layers: int = 0,
    ) -> tuple[MultiLayerStack, Optional[TextSeparationResult]]:
        key = (
            out.poster.sha256,
            out.depth_result.model_key,
            mode,
            bool(enable_subject),
            bool(enable_text),
            inpaint_backend,
            device,
            round(float(max_shift_ratio), 3),
            int(requested_ldi_layers),
        )
        text_sep: Optional[TextSeparationResult] = None
        if mode in ("ldi_depth_layers", "text_first_3layer"):
            text_sep = self._get_or_build_text_sep(out, enable_text, inpaint_backend, device)
        if key in self._layer_cache:
            return self._layer_cache[key], text_sep

        if mode == "legacy_3layer":
            self.pipeline.unload_models()
            stack = self.reconstructor.build_3layer_stack(
                out.image_rgb,
                out.refinement_result.refined_closeness,
                out.ocr_result.boxes,
                enable_subject_layer=enable_subject,
                enable_text_layer=enable_text,
                inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
                device=device,
                source_path=str(out.poster.path),
            )
        elif mode == "text_first_3layer":
            assert text_sep is not None
            tf_depth = self._get_or_build_text_free_depth(out, text_sep, cfg)
            self.pipeline.unload_models()
            stack = self.reconstructor.build_text_first_3layer_stack(
                out.image_rgb,
                tf_depth,
                out.ocr_result.boxes,
                text_sep=text_sep,
                enable_subject_layer=enable_subject,
                enable_text_layer=enable_text,
                inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
                device=device,
                source_path=str(out.poster.path),
            )
        else:
            # ldi_depth_layers
            assert text_sep is not None
            tf_depth = self._get_or_build_text_free_depth(out, text_sep, cfg)
            self.pipeline.unload_models()
            req_k = None if int(requested_ldi_layers) <= 0 else int(requested_ldi_layers)
            stack = self.ldi_reconstructor.build_ldi_stack(
                out.image_rgb,
                tf_depth,
                out.ocr_result.boxes,
                text_sep=text_sep,
                enable_text_layer=enable_text,
                max_shift_ratio=max_shift_ratio,
                requested_spatial_layers=req_k,
                inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
                device=device,
                source_path=str(out.poster.path),
            )

        self._layer_cache[key] = stack
        return stack, text_sep

    def _format_metrics_md(
        self,
        out: PipelineOutput,
        stack: Optional[MultiLayerStack] = None,
        diag: Optional[RecompositionDiagnostics] = None,
        decision: Optional[ModeDecision] = None,
    ) -> str:
        t = out.processing_report["timings_ms"]
        d = out.depth_result.metadata_dict()
        o = out.ocr_result.summary_dict()
        rdiag = out.refinement_result.diagnostics
        tb = rdiag.get("text_stats_before", {})
        ta = rdiag.get("text_stats_after", {})
        warns = out.processing_report.get("warnings", [])
        warn_md = "\n".join(f"- ⚠️ {w}" for w in warns) if warns else "- 无警告"

        v2_md = ""
        if decision is not None:
            v2_md += (
                f"\n#### V2 多模式路由决策\n"
                f"- **请求模式**：`{decision.requested_mode}` → **实际执行**：`{decision.selected_mode}`（原因：`{decision.reason}`）\n"
            )
        if stack is not None:
            v2_md += (
                f"\n#### 多图层分解指标 (`{stack.source_type}`)\n"
                f"- **构层耗时**：`{stack.metadata.get('total_layer_build_ms', 0)} ms` | **总图层数**：`{len(stack.layers)}`\n"
                f"- **局部补全面积占比**：`{float(stack.metadata.get('inpaint_hole_ratio', 0.0) or 0.0)*100:.2f}%`\n"
            )
            if stack.metadata.get("strata_meta"):
                sm = stack.metadata["strata_meta"]
                v2_md += (
                    f"- **LDI 空间分层**：`{sm.get('spatial_layer_count')}` 空间层 "
                    f"（阈值 `{sm.get('thresholds', [])}`，依据 `{sm.get('reason')}`）\n"
                )
        if diag is not None:
            m = diag.metrics
            v2_md += (
                f"\n#### 零视差重合成诊断 (Zero-Parallax Audit)\n"
                f"- **PSNR**：`{m['psnr_db']} dB` | **SSIM**：`{m['ssim']}` | **全局 MAE**：`{m['mae']}` | **P99 误差**：`{m['p99_pixel_error']}`\n"
                f"- **文字区 MAE**：`{m['text_region_mae']}` | **文字笔画 MAE**：`{m['text_stroke_mae']}` | **非文字区 MAE**：`{m['non_text_mae']}`\n"
                f"- **非遮罩像素最大改动 (`non_mask_max_diff`)**：`{m['non_mask_max_diff']}`（零篡改验证：`{'PASS ✅' if m['non_mask_immutable'] else 'FAIL ❌'}`）\n"
            )

        q = self.qwen_report
        qwen_md = (
            f"\n#### 开源实验模型硬件自检 (`Qwen-Image-Layered`)\n"
            f"- **状态**：`{q.status}` — {q.reason}\n"
        )

        return (
            f"### 解析指标实测报告 (`{out.poster.asset_id}`)\n"
            f"- **分辨率**：`{out.poster.width}×{out.poster.height}` ({out.poster.image_format}, SHA-256: `{out.poster.sha256[:12]}...`)\n"
            f"- **深度模型**：`{d['model_key']}` (`{d['model_id']}`) | 设备：`{d['device_used']}` | 类型：`{d['depth_type']}` (`near_is_larger={d['near_is_larger']}`)\n"
            f"- **基础耗时**：深度推理 `{t['depth_inference_ms']} ms` | OCR `{t['ocr_inference_ms']} ms` | 后处理 `{t['refinement_ms']} ms`\n"
            f"- **深度峰值显存**：`{d['peak_vram_mb']} MB`\n"
            f"- **OCR 统计**：检出 `{o['detected_boxes']}` 框（成功识别 `{o['recognized_boxes']}` / 识别失败或低置信 `{o['recognition_failed_boxes']}`），区域覆盖率 `{o['text_coverage_ratio']*100:.2f}%`\n"
            f"- **单层文字深度保护**：文字区深度标准差 `{tb.get('mean_component_depth_std', 0):.4f}` → `{ta.get('mean_component_depth_std', 0):.4f}`（降幅 **{rdiag.get('text_depth_std_reduction_pct', 0)}%**）\n"
            f"- **平面降级**：`{out.refinement_result.fallback_to_flat}` ({out.refinement_result.fallback_reason or 'normal'})"
            f"{v2_md}{qwen_md}\n"
            f"\n#### 诊断与提醒\n{warn_md}"
        )

    def run_single(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        render_mode: str,
        ldi_layer_count: int,
        inpaint_backend: str,
        enable_subject_layer: bool,
        enable_text_layer: bool,
        model_key: str,
        device: str,
        ocr_enabled: bool,
        ocr_preset: str,
        enable_clip: bool,
        enable_smooth: bool,
        enable_contour: bool,
        enable_text_prot: bool,
        text_strategy: str,
        enable_soft_blend: bool,
        force_flat: bool,
        depth_strength: float,
        max_shift_ratio: float,
        yaw_deg: float,
        pitch_deg: float,
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        cfg = self._build_config(
            model_key,
            device,
            ocr_enabled,
            ocr_preset,
            enable_clip,
            enable_smooth,
            enable_contour,
            enable_text_prot,
            text_strategy,
            enable_soft_blend,
            force_flat,
            depth_strength,
            max_shift_ratio,
            yaw_deg,
            pitch_deg,
        )
        out = self.pipeline.process_poster(poster, cfg, export_dir=None, use_cache=True, preview_max_dim=960)
        self._last_output = out
        self._last_cfg = cfg

        stack: Optional[MultiLayerStack] = None
        text_sep: Optional[TextSeparationResult] = None
        diag: Optional[RecompositionDiagnostics] = None
        decision: Optional[ModeDecision] = None

        use_text = bool(enable_text_layer and ocr_enabled)

        if render_mode == "single_pom" or out.refinement_result.fallback_to_flat:
            decision = select_render_mode(
                "single_pom",
                depth_closeness=out.refinement_result.refined_closeness,
                fallback_to_flat=out.refinement_result.fallback_to_flat,
                has_text=use_text and bool(out.ocr_result.boxes),
            )
        elif render_mode == "auto":
            # Build LDI stack first (fast narrow-band inpaint), inspect real depth structure & diagnostics
            ldi_stack, text_sep = self._get_or_build_stack(
                out,
                cfg,
                "ldi_depth_layers",
                enable_subject_layer,
                use_text,
                inpaint_backend,
                device,
                max_shift_ratio,
                requested_ldi_layers=ldi_layer_count,
            )
            tf_depth = self._get_or_build_text_free_depth(out, text_sep, cfg) if text_sep else out.refinement_result.refined_closeness
            ldi_diag = evaluate_zero_parallax_recomposition(
                out.image_rgb,
                ldi_stack,
                ocr_region_mask=text_sep.ocr_region_mask if text_sep else None,
                text_alpha_mask=text_sep.text_alpha_mask if text_sep else None,
                text_removal_mask=text_sep.text_removal_mask if text_sep else None,
                text_free_scene_rgb=text_sep.text_free_scene_rgb if text_sep else None,
            )
            decision = select_render_mode(
                "auto",
                depth_closeness=tf_depth,
                fallback_to_flat=out.refinement_result.fallback_to_flat,
                ldi_diag=ldi_diag.metrics,
                ldi_spatial_layers=int(ldi_stack.metadata.get("spatial_layer_count", 1)),
                has_text=bool(text_sep and text_sep.has_text),
            )
            if decision.selected_mode == "ldi_depth_layers":
                stack = ldi_stack
                diag = ldi_diag
            elif decision.selected_mode == "text_first_3layer":
                stack, text_sep = self._get_or_build_stack(
                    out, cfg, "text_first_3layer", enable_subject_layer, use_text, inpaint_backend, device, max_shift_ratio
                )
        else:
            # Explicit `ldi_depth_layers` or `text_first_3layer`
            stack, text_sep = self._get_or_build_stack(
                out,
                cfg,
                render_mode,
                enable_subject_layer,
                use_text,
                inpaint_backend,
                device,
                max_shift_ratio,
                requested_ldi_layers=ldi_layer_count,
            )
            decision = select_render_mode(
                render_mode,  # type: ignore[arg-type]
                depth_closeness=out.refinement_result.refined_closeness,
                fallback_to_flat=out.refinement_result.fallback_to_flat,
                ldi_spatial_layers=int(stack.metadata.get("spatial_layer_count", len(stack.layers))),
                has_text=bool(text_sep and text_sep.has_text),
            )

        if stack is not None and diag is None:
            diag = evaluate_zero_parallax_recomposition(
                out.image_rgb,
                stack,
                ocr_region_mask=text_sep.ocr_region_mask if text_sep else None,
                text_alpha_mask=text_sep.text_alpha_mask if text_sep else None,
                text_removal_mask=text_sep.text_removal_mask if text_sep else None,
                text_free_scene_rgb=text_sep.text_free_scene_rgb if text_sep else None,
            )

        self._last_stack = stack
        self._last_text_sep = text_sep
        self._last_diag = diag
        self._last_mode_decision = decision
        self._last_render_mode = decision.selected_mode if decision else render_mode

        gallery_items: list[tuple[np.ndarray, str]] = []
        layer_rows: list[list[Any]] = []
        if stack is not None:
            webgl_html = build_multilayer_webgl_html(
                stack,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                depth_strength=depth_strength,
                max_shift_ratio=max_shift_ratio,
                title=f"{poster.asset_id} — {stack.source_type}",
                subtitle=f"{model_key} · {len(stack.layers)} layers · PSNR={diag.metrics['psnr_db'] if diag else '-'} dB",
            )
            layer_rows = self._format_layer_rows(stack)
            for idx, lyr in enumerate(stack.layers):
                vis = lyr.rgba[:, :, :3] if lyr.is_background else _rgba_on_checkerboard(lyr.rgba)
                tag = "Rigid" if lyr.is_rigid else ("DepthMap" if lyr.depth_map_01 is not None else "Alpha")
                gallery_items.append((vis, f"L{idx}: {lyr.name} (z={lyr.closeness:.2f}, {tag})"))
        else:
            webgl_html = build_webgl_parallax_html(
                out.image_rgb,
                out.refinement_result.refined_closeness,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                depth_strength=1.0,
                max_shift_ratio=max_shift_ratio,
                title=f"{poster.asset_id} — {model_key} (单层 DepthFlow POM)",
                subtitle=f"text_prot={'ON' if enable_text_prot else 'OFF'} | strategy={text_strategy}",
                fallback_notice=out.refinement_result.fallback_reason if out.refinement_result.fallback_to_flat else None,
            )

        # V2 Text-First & Zero-Parallax Diagnostics visual outputs
        tfs_vis = text_sep.text_free_scene_rgb if text_sep is not None else out.image_rgb
        ocr_reg_vis = _gray_to_rgb(text_sep.ocr_region_mask) if text_sep is not None else _gray_to_rgb(out.ocr_result.hard_mask)
        txt_alpha_vis = (
            _gray_to_rgb(np.clip(np.rint(text_sep.text_alpha_mask * 255.0), 0, 255).astype(np.uint8))
            if text_sep is not None
            else None
        )
        txt_rem_vis = _gray_to_rgb(text_sep.text_removal_mask) if text_sep is not None else None
        recomp_vis = diag.recomposed_rgb if diag is not None else out.image_rgb
        err_heat_vis = diag.error_heatmap_rgb if diag is not None else None
        txt_rgba_vis = _rgba_on_checkerboard(text_sep.text_rgba) if (text_sep is not None and text_sep.has_text) else None

        diag_md = ""
        if diag is not None:
            m = diag.metrics
            diag_md = (
                f"**零视差重合成实测**：`PSNR = {m['psnr_db']} dB` | `SSIM = {m['ssim']}` | "
                f"`全局 MAE = {m['mae']}` | `文字区 MAE = {m['text_region_mae']}` | "
                f"`笔画 MAE = {m['text_stroke_mae']}` | `非文字 MAE = {m['non_text_mae']}` | "
                f"`非遮罩最大改动 = {m['non_mask_max_diff']}` ({'零篡改 ✅' if m['non_mask_immutable'] else '异常 ❌'})"
            )
        else:
            diag_md = "当前为单层 POM 模式（未拆解多图层）。切换至 LDI 或文字优先模式可查看零视差重合成误差与三类独立文字遮罩。"

        cur_view = out.parallax_views.get("current")
        rendered_view = cur_view if cur_view is not None else out.image_rgb
        mask_rgb = _gray_to_rgb(out.ocr_result.soft_mask)

        return (
            webgl_html,
            gallery_items,
            layer_rows,
            tfs_vis,
            ocr_reg_vis,
            txt_alpha_vis,
            txt_rem_vis,
            recomp_vis,
            err_heat_vis,
            txt_rgba_vis,
            diag_md,
            rendered_view,
            out.image_rgb,
            out.depth_result.raw_visualization(),
            out.refinement_result.refined_visualization(),
            out.ocr_result.visualization,
            mask_rgb,
            self._format_ocr_rows(out),
            self._format_metrics_md(out, stack, diag, decision),
        )

    def rerender_angle(self, yaw_deg: float, pitch_deg: float, depth_strength: float, max_shift_ratio: float):
        if self._last_output is None:
            return None, ""
        out = self._last_output
        p_cfg = ParallaxConfig(
            yaw_deg=float(yaw_deg),
            pitch_deg=float(pitch_deg),
            max_shift_ratio=float(max_shift_ratio),
            depth_strength=1.0,
        )
        view = render_parallax_view(
            out.image_rgb,
            out.refinement_result.refined_closeness,
            p_cfg,
            preview_max_dim=960,
        )
        if self._last_stack is not None:
            webgl_html = build_multilayer_webgl_html(
                self._last_stack,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                depth_strength=depth_strength,
                max_shift_ratio=max_shift_ratio,
                title=f"{out.poster.asset_id} — {self._last_stack.source_type}",
            )
        else:
            webgl_html = build_webgl_parallax_html(
                out.image_rgb,
                out.refinement_result.refined_closeness,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                depth_strength=1.0,
                max_shift_ratio=max_shift_ratio,
                title=f"{out.poster.asset_id} — {out.depth_result.model_key}",
                fallback_notice=out.refinement_result.fallback_reason if out.refinement_result.fallback_to_flat else None,
            )
        return view, webgl_html

    def export_current_bundle(self):
        if self._last_output is None or self._last_cfg is None:
            raise gr.Error("请先点击「运行海报解析」，再导出标准化资源包。")
        out_prev = self._last_output
        cfg = self._last_cfg
        cfg.save_multi_angle_preview = True
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode_tag = self._last_stack.source_type if self._last_stack is not None else ("prot" if cfg.postprocess.enable_text_protection else "raw")
        tag = f"{cfg.depth.model_key}_{mode_tag}_{ts}"
        bundle_dir = default_outputs_root() / "assets" / out_prev.poster.asset_id / tag
        out = self.pipeline.process_poster(
            out_prev.poster,
            cfg,
            export_dir=bundle_dir,
            use_cache=True,
            preview_max_dim=960,
            layer_stack=self._last_stack,
            text_separation=self._last_text_sep,
            recomposition_diagnostics=self._last_diag,
        )
        zip_path = bundle_dir.parent / f"{out_prev.poster.asset_id}_{tag}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(bundle_dir.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(bundle_dir).as_posix())
        return (
            f"已按资源协议 v1.0.0（含 V2 多图层/独立深度图/三类文字遮罩/误差热力图扩展）导出至：`{bundle_dir}`（共 {len(out.exported_files or {})} 项文件）",
            str(zip_path),
        )

    def run_compare(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        preset_left: str,
        preset_right: str,
        yaw_deg: float,
        pitch_deg: float,
        max_shift_ratio: float,
        device: str,
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)

        def run_preset(preset: str):
            model = "da3_small" if "DA3" in preset else "da2_small"
            refined = ("Raw" not in preset)
            cfg = PipelineConfig(
                depth=DepthConfig(model_key=model, device=device),  # type: ignore[arg-type]
                ocr=OCRConfig(enabled=True, ocr_preset="ppocr_v6_det_v5_rec"),
                postprocess=DepthPostprocessConfig(
                    enable_percentile_clip=refined,
                    enable_edge_aware_smooth=refined,
                    enable_subject_contour_preserve=refined,
                    enable_text_protection=refined,
                    enable_soft_mask_blend=refined,
                    max_parallax_shift_ratio=float(max_shift_ratio),
                ),
                parallax=ParallaxConfig(
                    yaw_deg=float(yaw_deg),
                    pitch_deg=float(pitch_deg),
                    max_shift_ratio=float(max_shift_ratio),
                ),
                save_multi_angle_preview=False,
            )
            out = self.pipeline.process_poster(poster, cfg, use_cache=True, preview_max_dim=900)
            diag_m: Optional[dict[str, Any]] = None
            mode_label = "单层 DepthFlow POM"

            if "LDI" in preset:
                stack, tsep = self._get_or_build_stack(out, cfg, "ldi_depth_layers", True, True, "lama", device, max_shift_ratio)
                diag = evaluate_zero_parallax_recomposition(
                    out.image_rgb, stack,
                    ocr_region_mask=tsep.ocr_region_mask if tsep else None,
                    text_alpha_mask=tsep.text_alpha_mask if tsep else None,
                    text_removal_mask=tsep.text_removal_mask if tsep else None,
                    text_free_scene_rgb=tsep.text_free_scene_rgb if tsep else None,
                )
                diag_m = diag.metrics
                mode_label = f"LDI 深度感知 ({len(stack.layers)} 层)"
                html_view = build_multilayer_webgl_html(
                    stack, yaw_deg=yaw_deg, pitch_deg=pitch_deg, max_shift_ratio=max_shift_ratio,
                    title=preset, height_px=500, max_texture_dim=860,
                )
            elif "Text-First" in preset:
                stack, tsep = self._get_or_build_stack(out, cfg, "text_first_3layer", True, True, "lama", device, max_shift_ratio)
                diag = evaluate_zero_parallax_recomposition(
                    out.image_rgb, stack,
                    ocr_region_mask=tsep.ocr_region_mask if tsep else None,
                    text_alpha_mask=tsep.text_alpha_mask if tsep else None,
                    text_removal_mask=tsep.text_removal_mask if tsep else None,
                    text_free_scene_rgb=tsep.text_free_scene_rgb if tsep else None,
                )
                diag_m = diag.metrics
                mode_label = f"文字优先三层 ({len(stack.layers)} 层)"
                html_view = build_multilayer_webgl_html(
                    stack, yaw_deg=yaw_deg, pitch_deg=pitch_deg, max_shift_ratio=max_shift_ratio,
                    title=preset, height_px=500, max_texture_dim=860,
                )
            elif "3-Layer" in preset:
                stack, _ = self._get_or_build_stack(out, cfg, "legacy_3layer", True, True, "lama", device, max_shift_ratio)
                diag = evaluate_zero_parallax_recomposition(out.image_rgb, stack, ocr_region_mask=out.ocr_result.hard_mask)
                diag_m = diag.metrics
                mode_label = f"V1 原始三层 ({len(stack.layers)} 层)"
                html_view = build_multilayer_webgl_html(
                    stack, yaw_deg=yaw_deg, pitch_deg=pitch_deg, max_shift_ratio=max_shift_ratio,
                    title=preset, height_px=500, max_texture_dim=860,
                )
            else:
                html_view = build_webgl_parallax_html(
                    out.image_rgb, out.refinement_result.refined_closeness,
                    yaw_deg=yaw_deg, pitch_deg=pitch_deg, max_shift_ratio=max_shift_ratio,
                    title=preset, height_px=500, max_texture_dim=860,
                )
            return out, html_view, diag_m, mode_label

        out_l, html_l, diag_l, lbl_l = run_preset(preset_left)
        out_r, html_r, diag_r, lbl_r = run_preset(preset_right)

        def _fmt_d(d: Optional[dict[str, Any]], k: str) -> str:
            return f"`{d[k]}`" if d and k in d else "N/A"

        md = (
            f"### 对照摘要 (`{poster.asset_id}`)\n\n"
            f"| 指标 | 左侧 (`{preset_left}`) | 右侧 (`{preset_right}`) |\n"
            f"| --- | --- | --- |\n"
            f"| 渲染机制 | `{lbl_l}` | `{lbl_r}` |\n"
            f"| 零视差 PSNR (dB) ↑ | {_fmt_d(diag_l, 'psnr_db')} | {_fmt_d(diag_r, 'psnr_db')} |\n"
            f"| 零视差 SSIM ↑ | {_fmt_d(diag_l, 'ssim')} | {_fmt_d(diag_r, 'ssim')} |\n"
            f"| 全局 MAE ↓ | {_fmt_d(diag_l, 'mae')} | {_fmt_d(diag_r, 'mae')} |\n"
            f"| 文字区 MAE ↓ | {_fmt_d(diag_l, 'text_region_mae')} | {_fmt_d(diag_r, 'text_region_mae')} |\n"
            f"| 深度推理耗时 | `{out_l.depth_result.inference_time_ms:.1f} ms` | `{out_r.depth_result.inference_time_ms:.1f} ms` |\n"
        )
        return (
            html_l,
            html_r,
            out_l.refinement_result.refined_visualization(),
            out_r.refinement_result.refined_visualization(),
            out_l.parallax_views["current"],
            out_r.parallax_views["current"],
            md,
        )

    # ==================== Scheme 2: See-through PSD Tab ====================
    def load_seethrough_preview(
        self,
        local_psd_path: Optional[str],
        uploaded_psd_path: Optional[str],
        uploaded_json_path: Optional[str],
        trim_margin: bool,
        add_backdrop: bool,
        strength: float,
        max_shift: float,
    ):
        target_psd = uploaded_psd_path or local_psd_path
        if not target_psd or not Path(target_psd).is_file():
            raise gr.Error("请选择本机已有的 See-through PSD 或上传一个分层 .psd 文件。")
        json_p = Path(uploaded_json_path) if uploaded_json_path and Path(uploaded_json_path).is_file() else None
        stack = load_seethrough_psd(
            Path(target_psd),
            json_path=json_p,
            trim_transparent_margin=trim_margin,
            add_dark_backdrop=add_backdrop,
        )
        self._last_seethrough_stack = stack
        webgl_html = build_multilayer_webgl_html(
            stack,
            yaw_deg=6.0,
            pitch_deg=0.0,
            depth_strength=strength,
            max_shift_ratio=max_shift,
            title=f"See-through PSD — {Path(target_psd).name}",
            subtitle=f"{len(stack.layers)} layers · depth_json={'YES' if stack.metadata.get('has_depth_json') else 'NO'}",
            height_px=600,
            max_texture_dim=960,
            enable_bg_depth_warp=False,
        )
        comp = stack.composite_rgb()
        status = (
            f"### See-through 多层 PSD 已加载\n"
            f"- **文件**：`{target_psd}`\n"
            f"- **裁剪后画幅**：`{stack.canvas_width}×{stack.canvas_height}` | **图层总数**：`{len(stack.layers)}`\n"
            f"- **深度元数据 JSON**：`{stack.metadata.get('json_path') or '未找到（按 PSD 图层顺序分配深度）'}`\n"
        )
        return webgl_html, comp, stack.summary_rows(), status

    def run_seethrough_on_anime_poster(
        self,
        anime_asset_id: Optional[str],
        uploaded_anime_img: Optional[str],
        resolution: int,
        strength: float,
        max_shift: float,
    ):
        poster = self._resolve_poster(uploaded_anime_img, anime_asset_id)
        self.pipeline.unload_models()
        psd_path, json_path, log_text = run_seethrough_subprocess(
            poster.path,
            seethrough_root=DEFAULT_SEETHROUGH_ROOT,
            resolution=int(resolution),
        )
        stack = load_seethrough_psd(psd_path, json_path=json_path, trim_transparent_margin=True, add_dark_backdrop=True)
        self._last_seethrough_stack = stack
        webgl_html = build_multilayer_webgl_html(
            stack,
            yaw_deg=6.0,
            pitch_deg=0.0,
            depth_strength=strength,
            max_shift_ratio=max_shift,
            title=f"See-through 拆层完成 — {poster.asset_id}",
            subtitle=f"{len(stack.layers)} layers · {psd_path.name}",
            height_px=600,
            max_texture_dim=960,
            enable_bg_depth_warp=False,
        )
        status = (
            f"### See-through 子进程拆层完成 (`{poster.asset_id}`)\n"
            f"- **输出 PSD**：`{psd_path}` | **图层数**：`{len(stack.layers)}`\n"
            f"```text\n{log_text[-800:]}\n```"
        )
        return webgl_html, stack.composite_rgb(), stack.summary_rows(), status, gr.Dropdown(choices=self.seethrough_psd_choices(), value=str(psd_path))

    def run_movie_titles(self, uploaded_path, selected_asset_id):
        from poster_engine.typography.title_engine import MovieTitleEngine

        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        self.pipeline.unload_models()
        self.typography_engine.unload_gpu_models()
        engine = MovieTitleEngine()
        try:
            result = engine.extract(read_image_rgb(poster.path))
        except Exception as exc:
            raise gr.Error(f"主副标题提取未完成：{exc}") from exc
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = default_outputs_root() / "lab_exports" / f"movie_titles_{poster.asset_id}_{stamp}"
        engine.export(out_dir, poster.path, result)
        self._last_title_sha = poster.sha256
        self._last_title_rgba = result.layers["combined"].copy()
        self._last_title_boxes = [tuple(int(v) for v in r.bbox_xyxy) for r in result.regions]
        self._last_title_excluded_boxes = [
            tuple(int(v) for v in row["bbox_xyxy"])
            for entry in result.report.get("alignment", [])
            for row in entry.get("local_ocr", [])
            if row.get("excluded") and row.get("bbox_xyxy") and len(row["bbox_xyxy"]) == 4
        ] or None
        self._last_title_dir = out_dir
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in out_dir.iterdir():
                if path.is_file():
                    zf.write(path, arcname=path.name)
        rows = [["主标题" if r.role == "title" else "副标题", r.text, str(r.bbox_xyxy)] for r in result.regions]
        return (
            result.overlay,
            composite_rgba_on_backdrop(result.layers["combined"], "checker_dark"),
            composite_rgba_on_backdrop(result.layers["combined"], "white"),
            composite_rgba_on_backdrop(result.layers["combined"], "black"),
            [(composite_rgba_on_backdrop(result.layers[role], "checker_dark"), label)
             for role, label in (("title", "电影主标题"), ("subtitle", "电影副标题"))],
            rows, str(zip_path),
            f"提取完成，用时 {result.report['total_time_ms']/1000:.1f} 秒。请检查标题完整性和边缘；识别结果为模型判断。",
        )

    def run_clean_scene(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        removal_scope: str,
        inpaint_backend: str,
        reuse_title_cache: bool,
        enable_halo: bool,
        halo_sensitivity: float,
        dilation_scale: float,
        enable_grain: bool,
        enable_billing_bridge: bool,
        use_hisam_nontitle: bool,
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        self.pipeline.unload_models()
        self.typography_engine.unload_gpu_models()
        rgb = read_image_rgb(poster.path)

        cfg = CleanSceneConfig(
            removal_scope=removal_scope,  # type: ignore[arg-type]
            inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
            device="auto",
            native_crop_inpaint=True,
            enable_shadow_halo_detection=bool(enable_halo),
            halo_sensitivity=float(halo_sensitivity),
            stroke_dilation_scale=float(dilation_scale),
            enable_grain_matching=bool(enable_grain),
            enable_billing_bridge=bool(enable_billing_bridge),
            use_hisam_for_large_nontitle=bool(use_hisam_nontitle),
            auto_unload=True,
        )

        title_source_desc = ""
        used_title_dir: Optional[Path] = None
        try:
            if reuse_title_cache and self._last_title_sha == poster.sha256 and self._last_title_rgba is not None:
                result = self.clean_scene_engine.clean_from_title_layer(
                    rgb,
                    self._last_title_rgba,
                    title_region_boxes=self._last_title_boxes,
                    excluded_neighbor_boxes=self._last_title_excluded_boxes,
                    cfg=cfg,
                )
                used_title_dir = self._last_title_dir
                title_source_desc = "复用第 5 页签刚提取的主副标题层"
            else:
                cached_dir = (
                    find_existing_title_dir(poster.path, asset_id=poster.asset_id)
                    if reuse_title_cache
                    else None
                )
                if cached_dir is not None:
                    result = self.clean_scene_engine.clean_from_title_dir(poster.path, cached_dir, cfg=cfg)
                    used_title_dir = cached_dir
                    title_source_desc = f"复用同哈希标题缓存 (`{cached_dir.name}`)"
                else:
                    result, title_res = self.clean_scene_engine.clean_poster_end_to_end(rgb, cfg=cfg)
                    self._last_title_sha = poster.sha256
                    self._last_title_rgba = title_res.layers["combined"].copy()
                    self._last_title_boxes = [tuple(int(v) for v in r.bbox_xyxy) for r in title_res.regions]
                    title_source_desc = "现场运行 MovieTitleEngine 提取主副标题后执行去字修复"
        except Exception as exc:
            raise gr.Error(f"无字底图修复失败：{exc}") from exc

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = default_outputs_root() / "lab_exports" / f"clean_scene_{poster.asset_id}_{removal_scope}_{stamp}"
        self.clean_scene_engine.export(out_dir, poster.path, result, title_dir=used_title_dir)
        self._last_clean_sha = poster.sha256
        self._last_clean_dir = out_dir
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in out_dir.iterdir():
                if path.is_file():
                    zf.write(path, arcname=path.name)

        m = result.metrics
        inp = result.report.get("inpaint_meta", {})
        grain_info = inp.get("grain_matching", {})
        summary_md = (
            f"### 无字底图修复完成 — `{poster.asset_id}` ({m['width']}×{m['height']})\n"
            f"- **去字范围**：`{m['removal_scope']}` | **标题来源**：{title_source_desc}\n"
            f"- **补全后端**：`{inp.get('backend', 'lama')}` | **原生裁剪块数**：`{inp.get('crops_processed', 0)}` "
            f"（共 `{inp.get('tiles_evaluated', 0)}` 次推理）| **耗时**：`{m['total_time_ms']/1000:.2f} s` | "
            f"**峰值显存**：`{m['peak_vram_mb']:.1f} MiB`\n"
            f"- **掩码诊断**：总擦除面积 `{m['hole_ratio_pct']:.2f}%`（标题区 `{m['title_mask_pixels']:,} px`，"
            f"其中自动捕获阴影/发光光晕 `+{m['halo_added_pixels']:,} px`；非标题杂字 `{m['extra_text_pixels']:,} px`）\n"
            f"- **保真与接缝审计**：非遮罩像素最大偏差 **`{m['non_mask_max_diff']}`** "
            f"(`{'严格零篡改' if m['non_mask_immutable'] else '异常'}`) | "
            f"边界梯度连续比 `{m['seam_gradient_ratio']:.3f}` | "
            f"局部颗粒匹配 `{'已启用' if grain_info.get('applied') else '无需补噪'}`\n"
            f"- **标题重合成一致性（Clean + Title vs Original）**：PSNR `{m['recomp_psnr_db']:.2f} dB` | "
            f"SSIM `{m['recomp_ssim']:.4f}` | 标题框 MAE `{m['recomp_title_bbox_mae']:.3f}`"
        )
        return (
            result.clean_scene_rgb,
            result.comparison_panel_rgb,
            result.closeup_panel_rgb,
            result.mask_overlay_rgb,
            result.recomposited_rgb,
            str(zip_path),
            summary_md,
        )

    def run_live_action_depth(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        scene_mode: str,
        depth_model: str,
        num_layers: int,
        max_shift_ratio: float,
        enable_subject: bool,
        enable_bokeh: bool,
        aperture: float,
        auto_focus: bool,
        focus_depth: float,
        bokeh_shape: str,
        enable_title_shadow: bool,
        webgl_use_bokeh: bool,
        preferred_clean_scope: str,
        vision_assist_mode: str = "off",
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        self.pipeline.unload_models()
        self.typography_engine.unload_gpu_models()
        self.clean_scene_engine.unload_gpu_models()

        # Resolve clean_scene directory (prefer recent Tab 5.5 output -> disk cache -> run on the fly)
        clean_dir: Optional[Path] = None
        title_dir: Optional[Path] = None
        source_note = ""
        if self._last_clean_sha == poster.sha256 and self._last_clean_dir is not None and (self._last_clean_dir / "clean_scene.png").is_file():
            clean_dir = self._last_clean_dir
            source_note = f"复用 5.5 页签刚生成的无字底图 (`{clean_dir.name}`)"
        else:
            clean_dir = find_existing_clean_scene_dir(poster.asset_id, preferred_scope=preferred_clean_scope)
            if clean_dir is not None:
                source_note = f"复用已有无字底图缓存 (`{clean_dir.name}`)"
            else:
                # Generate clean_scene automatically (reusing title cache if available)
                title_dir = find_existing_title_dir(poster.path, asset_id=poster.asset_id)
                cs_cfg = CleanSceneConfig(removal_scope=preferred_clean_scope, device="auto", auto_unload=True)  # type: ignore[arg-type]
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                clean_dir = default_outputs_root() / "lab_exports" / f"clean_scene_{poster.asset_id}_{preferred_clean_scope}_{stamp}"
                if title_dir is not None:
                    cs_res = self.clean_scene_engine.clean_from_title_dir(poster.path, title_dir, cfg=cs_cfg)
                else:
                    from poster_engine.typography.title_engine import MovieTitleEngine

                    cs_res, t_res = self.clean_scene_engine.clean_poster_end_to_end(read_image_rgb(poster.path), cfg=cs_cfg)
                    title_dir = clean_dir / "extracted_title"
                    MovieTitleEngine.export(title_dir, poster.path, t_res)
                self.clean_scene_engine.export(clean_dir, poster.path, cs_res, title_dir=title_dir)
                self._last_clean_sha = poster.sha256
                self._last_clean_dir = clean_dir
                source_note = "自动串联完成去字底图后执行景深建层"

        from poster_engine.layers.vision_assist import VisionAssistConfig

        cfg = LiveActionDepthConfig(
            scene_mode=scene_mode,  # type: ignore[arg-type]
            depth_model=depth_model,  # type: ignore[arg-type]
            device="auto",
            enable_subject_guidance=bool(enable_subject),
            vision_assist=VisionAssistConfig(mode=vision_assist_mode),  # type: ignore[arg-type]
            num_spatial_layers=int(num_layers),
            max_shift_ratio=float(max_shift_ratio),
            enable_optical_bokeh=bool(enable_bokeh),
            aperture=float(aperture),
            focus_depth=None if auto_focus else float(focus_depth),
            bokeh_shape=bokeh_shape,  # type: ignore[arg-type]
            generate_rack_focus_panel=False,
            enable_title_drop_shadow=bool(enable_title_shadow),
            auto_unload=True,
        )
        try:
            res = self.live_depth_engine.process_from_dirs(
                clean_dir, title_dir=title_dir, cfg=cfg, task_id=poster.asset_id
            )
        except Exception as exc:
            raise gr.Error(f"真人影视景深构建失败：{exc}") from exc

        self._last_live_result = res
        self._last_live_asset_id = poster.asset_id

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = default_outputs_root() / "lab_exports" / f"live_depth_{poster.asset_id}_{stamp}"
        self.live_depth_engine.export(out_dir, res, clean_scene_path=clean_dir / "clean_scene.png", title_dir=title_dir)
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in out_dir.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_dir)))

        active_stack = res.bokeh_stack if (webgl_use_bokeh and enable_bokeh) else res.sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=cfg.max_shift_ratio,
            focus_depth=res.focus_depth_used,
            title=f"轨道 1 真人影视景深 — {poster.asset_id}",
            subtitle=f"{len(active_stack.layers)} layers · Focus z={res.focus_depth_used:.2f} · MaxShift={cfg.max_shift_ratio:.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "16bit深度变形" if ly.allow_depth_warp else "形状锁定(可虚化)"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        m = res.metrics
        summary_md = (
            f"### 真人影视景深完成 — `{poster.asset_id}` ({m['width']}×{m['height']})\n"
            f"- **底图来源**：{source_note} | **模式**：`{m['scene_mode']}` / `{m['strategy']}` | **深度模型**：`{m['depth_model']}`\n"
            f"- **图层结构**：`{m['spatial_layer_count']}` 场景层 → 共 **`{m['total_layer_count']}`** 层（主体整层保护 `{'已启用' if m['subject_valid'] else '安全降级'}`，最大位移 `{m['max_shift_ratio']:.3f}`）\n"
            f"- **分层虚化（艺术控制）**：`{'开启' if m['bokeh_enabled'] else '关闭'}` | 焦点 `z = {m['focus_depth_used']:.2f}` (`{m['focus_mode']}`) | 虚化强度 `{m['aperture']:.2f}` | 核形 `{m['bokeh_shape']}`\n"
            f"- **性能与显存**：总耗时 `{m['total_time_ms']/1000:.2f} s` | **峰值显存**：`{m['peak_vram_mb']:.1f} MiB`"
        )
        return (
            webgl_html,
            res.dof_bokeh_rgb,
            res.rack_focus_panel_rgb,
            res.parallax_grid_rgb,
            res.depth_vis_rgb,
            gallery,
            round(res.focus_depth_used, 2),
            str(zip_path),
            summary_md,
        )

    def rerender_live_bokeh(
        self,
        enable_bokeh: bool,
        aperture: float,
        focus_depth: float,
        bokeh_shape: str,
        max_shift_ratio: float,
        webgl_use_bokeh: bool,
    ):
        """Instant Bokeh / shift re-render from cached sharp_stack (<1s, zero GPU model reload!)."""
        if self._last_live_result is None:
            return gr.update(), gr.update(), gr.update()
        res = self._last_live_result
        if enable_bokeh and aperture > 1e-3:
            b_stack, dof_rgb = render_layered_cinema_bokeh(
                res.sharp_stack,
                focus_depth=float(focus_depth),
                aperture=float(aperture),
                bokeh_shape=bokeh_shape,  # type: ignore[arg-type]
            )
        else:
            b_stack = res.sharp_stack
            dof_rgb = res.sharp_stack.composite_rgb()

        active_stack = b_stack if (webgl_use_bokeh and enable_bokeh) else res.sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=float(max_shift_ratio),
            focus_depth=float(focus_depth),
            title=f"轨道 1 真人影视景深 — {self._last_live_asset_id or ''}",
            subtitle=f"{len(active_stack.layers)} layers · Focus z={float(focus_depth):.2f} · Blur={float(aperture):.2f} · MaxShift={float(max_shift_ratio):.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "16bit深度变形" if ly.allow_depth_warp else "形状锁定(可虚化)"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        return webgl_html, dof_rgb, gallery

    def live_depth_cached_choices(self) -> list[tuple[str, str]]:
        """Discover pre-generated Track 1 Live-Action Depth bundles for instant viewing."""
        root = default_outputs_root()
        choices: list[tuple[str, str]] = []
        seen: set[str] = set()
        for base in (
            root / "live_action_depth_vision_test",
            root / "live_action_depth_validation",
            root / "live_action_depth",
        ):
            if not base.is_dir():
                continue
            for sub in sorted(base.iterdir()):
                mf = sub / "depth_scene_manifest.json"
                if sub.is_dir() and mf.is_file() and str(sub.resolve()) not in seen:
                    seen.add(str(sub.resolve()))
                    choices.append((f"{sub.name} ({base.name})", str(sub)))
        return choices

    def load_cached_live_depth(self, cached_dir_str: Optional[str], webgl_use_bokeh: bool):
        """Instantly load an existing Track 1 depth & bokeh bundle into WebGL + panels (<0.5s)."""
        if not cached_dir_str:
            raise gr.Error("没有找到已产出的景深结果目录，请点击“生成真人影视景深分层与散景”。")
        bundle_dir = Path(cached_dir_str)
        mf_path = bundle_dir / "depth_scene_manifest.json"
        if not mf_path.is_file():
            raise gr.Error(f"未找到 depth_scene_manifest.json: {mf_path}")

        import json
        from poster_engine.io_utils import read_depth_16bit_png, read_image_rgba
        from poster_engine.layers.seethrough_backend import ParallaxLayer

        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        w, h = int(mf["width"]), int(mf["height"])
        m = mf.get("metrics", {})
        focus_z = float(m.get("focus_depth_used", 0.5))

        def _load_stack(entries: list[dict], source_type: str) -> MultiLayerStack:
            layers: list[ParallaxLayer] = []
            bg_d = None
            for item in entries:
                rgba = read_image_rgba(bundle_dir / item["rgba_file"])
                dmap = None
                if item.get("depth_16bit_file") and (bundle_dir / item["depth_16bit_file"]).is_file():
                    dmap = read_depth_16bit_png(bundle_dir / item["depth_16bit_file"])
                if item.get("is_background") and dmap is not None:
                    bg_d = dmap
                is_rig = bool(item.get("is_rigid", False))
                default_warp = (not is_rig) and (item.get("name") != "fg_subject")
                allow_warp = bool(item.get("allow_depth_warp", default_warp))
                layers.append(
                    ParallaxLayer(
                        name=item["name"],
                        rgba=rgba,
                        closeness=float(item["closeness"]),
                        is_background=bool(item.get("is_background", False)),
                        is_rigid=is_rig,
                        depth_map_01=dmap,
                        allow_depth_warp=allow_warp,
                    )
                )
            return MultiLayerStack(
                canvas_width=w,
                canvas_height=h,
                layers=layers,
                source_type=source_type,
                background_depth_01=bg_d,
            )

        sharp_stack = _load_stack(mf.get("sharp_layers", []), "live_action_depth_layers")
        bokeh_entries = mf.get("bokeh_layers", [])
        if bokeh_entries:
            # Copy per-layer depth maps & allow_depth_warp from sharp_layers so reloaded assets keep exact warp rules!
            for bi, be in enumerate(bokeh_entries):
                if bi < len(mf.get("sharp_layers", [])):
                    se = mf["sharp_layers"][bi]
                    be = {
                        **be,
                        "depth_16bit_file": se.get("depth_16bit_file"),
                        "is_background": se.get("is_background", False),
                        "allow_depth_warp": be.get("allow_depth_warp", se.get("allow_depth_warp", not se.get("is_rigid", False))),
                    }
                    bokeh_entries[bi] = be
            bokeh_stack = _load_stack(bokeh_entries, "live_action_cinema_bokeh")
        else:
            bokeh_stack = sharp_stack

        dof_rgb = read_image_rgb(bundle_dir / mf["files"]["dof_bokeh"])
        rack_rgb = read_image_rgb(bundle_dir / mf["files"]["rack_focus_panel"])
        parallax_rgb = read_image_rgb(bundle_dir / mf["files"]["parallax_grid"])
        depth_vis_rgb = read_image_rgb(bundle_dir / mf["files"]["depth_vis"])
        refined_d = read_depth_16bit_png(bundle_dir / mf["files"]["refined_depth_16bit"])
        saved_shift = float(m.get("max_shift_ratio", mf.get("config", {}).get("max_shift_ratio", 0.008)))

        # Cache so user can immediately drag Blur / Focus sliders for <1s live rerender!
        self._last_live_result = LiveActionDepthResult(
            raw_depth=refined_d,
            refined_closeness=refined_d,
            depth_vis_rgb=depth_vis_rgb,
            subject_alpha=None,
            sharp_stack=sharp_stack,
            bokeh_stack=bokeh_stack,
            dof_bokeh_rgb=dof_rgb,
            rack_focus_panel_rgb=rack_rgb,
            parallax_grid_rgb=parallax_rgb,
            focus_depth_used=focus_z,
            metrics=m,
            report=mf,
        )
        self._last_live_asset_id = bundle_dir.name

        active_stack = bokeh_stack if (webgl_use_bokeh and m.get("bokeh_enabled", True)) else sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=saved_shift,
            focus_depth=focus_z,
            title=f"轨道 1 真人影视景深（已加载实测结果）— {bundle_dir.name}",
            subtitle=f"{len(active_stack.layers)} layers · Focus z={focus_z:.2f} · MaxShift={saved_shift:.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "16bit深度变形" if ly.allow_depth_warp else "形状锁定(可虚化)"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        summary_md = (
            f"### 已秒开实测景深结果 — `{bundle_dir.name}` ({w}×{h})\n"
            f"- **目录**：`{bundle_dir}` | **策略**：`{m.get('strategy', '')}` | **图层**：`{len(active_stack.layers)}` 层 | **最大位移**：`{saved_shift:.3f}`\n"
            f"- **焦点**：`z = {focus_z:.2f}` | **虚化强度（艺术控制）**：`{m.get('aperture', 0.0)}` | **峰值显存**：`{m.get('peak_vram_mb', 0):.1f} MiB`\n"
            f"- 提示：移动右侧 WebGL 画布鼠标体验 2.5D 视差（人物层已锁形防撕裂），或调节下方**虚化强度/焦点/位移**点击“仅更新虚化/焦点/位移”实时预览！"
        )
        return webgl_html, dof_rgb, rack_rgb, parallax_rgb, depth_vis_rgb, gallery, round(focus_z, 2), round(saved_shift, 3), summary_md

    # -------------------- Track 2: Anime Multiplane Depth --------------------
    def anime_depth_cached_choices(self) -> list[tuple[str, str]]:
        """Discover pre-generated Track 2 Anime Multiplane Depth bundles for instant viewing."""
        root = default_outputs_root()
        choices: list[tuple[str, str]] = []
        seen: set[str] = set()
        for base in (root / "anime_depth_validation", root / "anime_depth"):
            if not base.is_dir():
                continue
            for sub in sorted(base.iterdir()):
                mf = sub / "depth_scene_manifest.json"
                if sub.is_dir() and mf.is_file() and str(sub.resolve()) not in seen:
                    seen.add(str(sub.resolve()))
                    choices.append((f"{sub.name} ({base.name})", str(sub)))
        return choices

    def load_cached_anime_depth(self, cached_dir_str: Optional[str], webgl_use_blur: bool):
        """Instantly load a pre-generated Track 2 Anime Multiplane bundle (<0.5s)."""
        if not cached_dir_str:
            raise gr.Error("没有找到已产出的动画景深结果目录，请点击“生成动画番剧景深分层与预览”。")
        bundle_dir = Path(cached_dir_str)
        mf_path = bundle_dir / "depth_scene_manifest.json"
        if not mf_path.is_file():
            raise gr.Error(f"未找到 depth_scene_manifest.json: {mf_path}")

        import json
        from poster_engine.io_utils import read_depth_16bit_png, read_image_rgba
        from poster_engine.layers.seethrough_backend import ParallaxLayer

        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        w, h = int(mf["width"]), int(mf["height"])
        m = mf.get("metrics", {})
        focus_z = float(m.get("focus_depth_used", 0.72))
        style = str(m.get("backdrop_style", "auto"))

        def _load_stack(entries: list[dict], source_type: str) -> MultiLayerStack:
            layers: list[ParallaxLayer] = []
            bg_d = None
            for item in entries:
                rgba = read_image_rgba(bundle_dir / item["rgba_file"])
                dmap = None
                if item.get("depth_16bit_file") and (bundle_dir / item["depth_16bit_file"]).is_file():
                    dmap = read_depth_16bit_png(bundle_dir / item["depth_16bit_file"])
                if item.get("is_background") and dmap is not None:
                    bg_d = dmap
                is_rig = bool(item.get("is_rigid", False))
                allow_warp = bool(item.get("allow_depth_warp", False))
                layers.append(
                    ParallaxLayer(
                        name=item["name"],
                        rgba=rgba,
                        closeness=float(item["closeness"]),
                        is_background=bool(item.get("is_background", False)),
                        is_rigid=is_rig,
                        depth_map_01=dmap,
                        allow_depth_warp=allow_warp,
                    )
                )
            return MultiLayerStack(w, h, layers, source_type, str(bundle_dir), bg_d)

        sharp_stack = _load_stack(mf["sharp_layers"], "anime_multiplane_layers")
        bokeh_stack = _load_stack(mf["bokeh_layers"], "anime_multiplane_blur") if mf.get("bokeh_layers") else sharp_stack
        dof_rgb = read_image_rgb(bundle_dir / mf["files"]["dof_bokeh"])
        rack_rgb = read_image_rgb(bundle_dir / mf["files"]["rack_focus_panel"])
        parallax_rgb = read_image_rgb(bundle_dir / mf["files"]["parallax_grid"])
        depth_vis_rgb = read_image_rgb(bundle_dir / mf["files"]["depth_vis"])
        refined_d = read_depth_16bit_png(bundle_dir / mf["files"]["refined_depth_16bit"])
        saved_shift = float(m.get("max_shift_ratio", mf.get("config", {}).get("max_shift_ratio", 0.009)))

        self._last_anime_result = AnimeDepthResult(
            raw_depth=refined_d,
            refined_closeness=refined_d,
            depth_vis_rgb=depth_vis_rgb,
            subject_alpha=None,
            sharp_stack=sharp_stack,
            bokeh_stack=bokeh_stack,
            dof_bokeh_rgb=dof_rgb,
            rack_focus_panel_rgb=rack_rgb,
            parallax_grid_rgb=parallax_rgb,
            focus_depth_used=focus_z,
            backdrop_style=style,
            metrics=m,
            report=mf,
        )
        self._last_anime_asset_id = bundle_dir.name

        active_stack = bokeh_stack if (webgl_use_blur and m.get("bokeh_enabled", False)) else sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=saved_shift,
            focus_depth=focus_z,
            title=f"轨道 2 动画赛璐璐景深（已加载实测结果）— {bundle_dir.name}",
            subtitle=f"{len(active_stack.layers)} layers · Style={style} · MaxShift={saved_shift:.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "平滑背景深度" if ly.allow_depth_warp else "刚性赛璐璐卡纸"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        summary_md = (
            f"### 已秒开动画番剧景深结果 — `{bundle_dir.name}` ({w}×{h})\n"
            f"- **背景风格**：`{style}` | **分层策略**：`{m.get('strategy', '')}` | **图层**：`{len(active_stack.layers)}` 层 | **背景变形**：`{'开启(低频平滑)' if m.get('bg_allow_depth_warp') else '锁定平面'}`\n"
            f"- **最大位移**：`{saved_shift:.3f}` | **焦点**：`z = {focus_z:.2f}` | **峰值显存**：`{m.get('peak_vram_mb', 0):.1f} MiB`"
        )
        return webgl_html, dof_rgb, rack_rgb, parallax_rgb, depth_vis_rgb, gallery, round(focus_z, 2), round(saved_shift, 3), summary_md

    def run_anime_depth(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        backdrop_style: str,
        enable_multiplane: bool,
        max_shift_ratio: float,
        enable_blur: bool,
        blur_intensity: float,
        enable_title_shadow: bool,
        webgl_use_blur: bool,
        vision_assist_mode: str = "off",
        title_audit_mode: str = "cost_saver",
    ):
        from poster_engine.layers.clean_scene import should_reuse_clean_scene_cache
        from poster_engine.layers.vision_assist import VisionAssistBudget, VisionAssistConfig

        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        self.pipeline.unload_models()
        self.typography_engine.unload_gpu_models()
        self.clean_scene_engine.unload_gpu_models()
        self.live_depth_engine.unload_gpu_models()

        # Shared cloud budget across title audit & subject audit (default <=1 call/poster, prioritizing title first)
        vision_budget = VisionAssistBudget(max_calls=20, max_calls_per_image=1)
        shared_task_id = poster.asset_id

        clean_dir = find_existing_clean_scene_dir(poster.asset_id, preferred_scope="all_text")
        title_dir = None
        if not should_reuse_clean_scene_cache(clean_dir, title_audit_mode):
            clean_dir = None
        if clean_dir is None:
            title_dir = find_existing_title_dir(poster.path, asset_id=poster.asset_id)
            cs_cfg = CleanSceneConfig(removal_scope="all_text", device="auto", auto_unload=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            clean_dir = default_outputs_root() / "lab_exports" / f"clean_scene_{poster.asset_id}_all_text_{stamp}"
            if title_dir is not None and title_audit_mode != "per_image":
                cs_res = self.clean_scene_engine.clean_from_title_dir(poster.path, title_dir, cfg=cs_cfg)
            else:
                from poster_engine.typography.title_engine import MovieTitleEngine

                rgb = read_image_rgb(poster.path)
                ta_cfg = VisionAssistConfig(mode=title_audit_mode, domain="anime")  # type: ignore[arg-type]
                cs_res, t_res, _ = self.clean_scene_engine.clean_poster_with_title_audit(
                    rgb,
                    cfg=cs_cfg,
                    title_audit_cfg=ta_cfg,
                    task_id=shared_task_id,
                    vision_budget=vision_budget,
                )
                if t_res is not None:
                    title_dir = clean_dir / "extracted_title"
                    MovieTitleEngine.export(title_dir, poster.path, t_res)
                else:
                    title_dir = None
            self.clean_scene_engine.export(clean_dir, poster.path, cs_res, title_dir=title_dir)
            self.clean_scene_engine.unload_gpu_models()

        cfg = AnimeDepthConfig.anti_tear_debug(
            backdrop_style=backdrop_style,  # type: ignore[arg-type]
            device="auto",
            enable_multiplane_split=bool(enable_multiplane),
            max_shift_ratio=float(max_shift_ratio),
            enable_background_blur=bool(enable_blur),
            blur_intensity=float(blur_intensity),
            enable_title_drop_shadow=bool(enable_title_shadow),
            vision_assist=VisionAssistConfig(mode=vision_assist_mode, domain="anime"),  # type: ignore[arg-type]
        )
        try:
            res = self.anime_depth_engine.process_from_dirs(
                clean_dir,
                title_dir=title_dir,
                cfg=cfg,
                task_id=shared_task_id,
                vision_budget=vision_budget,
            )
        except Exception as exc:
            raise gr.Error(f"动画番剧景深构建失败：{exc}") from exc

        self._last_anime_result = res
        self._last_anime_asset_id = poster.asset_id
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = default_outputs_root() / "lab_exports" / f"anime_depth_{poster.asset_id}_{stamp}"
        self.anime_depth_engine.export(out_dir, res, clean_scene_path=clean_dir / "clean_scene.png", title_dir=title_dir)
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in out_dir.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_dir)))

        active_stack = res.bokeh_stack if (webgl_use_blur and enable_blur) else res.sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=cfg.max_shift_ratio,
            focus_depth=res.focus_depth_used,
            title=f"轨道 2 动画赛璐璐景深 — {poster.asset_id}",
            subtitle=f"{len(active_stack.layers)} layers · Style={res.backdrop_style} · MaxShift={cfg.max_shift_ratio:.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "平滑背景深度" if ly.allow_depth_warp else "刚性赛璐璐卡纸"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        m = res.metrics
        vb = vision_budget.to_dict()
        budget_line = (
            f"\n- **云端视觉预算**：本次调用 `{vb['calls_used']}/{vb['max_calls']}` 次"
            f"（单图上限 `{vb['max_calls_per_image']}`，总 token `{vb['total_tokens']}`）"
            if vb["calls_used"] > 0
            else ""
        )
        summary_md = (
            f"### 动画番剧景深完成 — `{poster.asset_id}` ({m['width']}×{m['height']})\n"
            f"- **背景风格**：`{m['backdrop_style']}` | **策略**：`{m['strategy']}` | **图层**：`{m['total_layer_count']}` 层（背景变形 `{'低频平滑' if m['bg_allow_depth_warp'] else '锁定平面'}`）\n"
            f"- **耗时**：`{m['total_time_ms']/1000:.2f} s` | **峰值显存**：`{m['peak_vram_mb']:.1f} MiB`{budget_line}"
        )
        return (
            webgl_html,
            res.dof_bokeh_rgb,
            res.rack_focus_panel_rgb,
            res.parallax_grid_rgb,
            res.depth_vis_rgb,
            gallery,
            round(res.focus_depth_used, 2),
            str(zip_path),
            summary_md,
        )

    def rerender_anime_blur(
        self,
        enable_blur: bool,
        blur_intensity: float,
        focus_depth: float,
        max_shift_ratio: float,
        webgl_use_blur: bool,
    ):
        """Instant Track 2 blur/shift re-render from cached sharp cel stack (<1s)."""
        if self._last_anime_result is None:
            return gr.update(), gr.update(), gr.update()
        res = self._last_anime_result
        if enable_blur and blur_intensity > 1e-3:
            b_stack, dof_rgb = render_layered_cinema_bokeh(
                res.sharp_stack,
                focus_depth=float(focus_depth),
                aperture=float(blur_intensity),
                dof_deadzone=0.08,
                max_bokeh_radius_px=16,
                highlight_boost=0.15,
            )
        else:
            b_stack = res.sharp_stack
            dof_rgb = res.sharp_stack.composite_rgb()
        active_stack = b_stack if (webgl_use_blur and enable_blur) else res.sharp_stack
        webgl_html = build_multilayer_webgl_html(
            active_stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=float(max_shift_ratio),
            focus_depth=float(focus_depth),
            title=f"轨道 2 动画赛璐璐景深 — {self._last_anime_asset_id or ''}",
            subtitle=f"{len(active_stack.layers)} layers · Style={res.backdrop_style} · MaxShift={float(max_shift_ratio):.3f}",
            height_px=600,
            max_texture_dim=960,
        )
        def _layer_tag(ly):
            if ly.is_rigid:
                return "刚性文字"
            return "平滑背景深度" if ly.allow_depth_warp else "刚性赛璐璐卡纸"
        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_layer_tag(ly)})")
            for i, ly in enumerate(active_stack.layers)
        ]
        return webgl_html, dof_rgb, gallery

    # -------------------- Legacy full-typography comparison --------------------
    def run_typography_extraction(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        quality_mode: str,
        device: str,
        backdrop_mode: str,
        enable_tiling: bool,
        enable_bg_decontam: bool,
        enable_ocr_discovery: bool,
        guided_radius: int,
        low_cut: float,
        high_cut: float,
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        # Ensure depth/BiRefNet models are unloaded so RTX 3060 6 GB has full headroom for Hi-SAM ViT-L
        self.pipeline.unload_models()
        rgb = read_image_rgb(poster.path)

        cfg = TypographyConfig(
            quality_mode=quality_mode,  # type: ignore[arg-type]
            device=device,
            enable_ocr=True,
            enable_ocr_discovery=bool(enable_ocr_discovery),
            enable_tiling=bool(enable_tiling),
            max_tiles=10 if quality_mode == "ultra" else 6,
            enable_bg_decontamination=bool(enable_bg_decontam),
            inpaint_backend="lama",
            guided_radius=int(guided_radius),
            low_cut=float(low_cut),
            high_cut=float(high_cut),
        )
        res = self.typography_engine.extract(rgb, cfg)
        self._last_typo_result = res
        self._last_typo_poster = poster
        self._last_typo_rgb = rgb

        bd_map = {
            "深色透明棋盘格": "checker_dark",
            "纯白底衬（检查黑边/残影）": "white",
            "纯黑底衬（检查白边/漏色）": "black",
            "浅色透明棋盘格": "checker_light",
        }
        bd_key = bd_map.get(backdrop_mode, "checker_dark")
        main_preview = composite_rgba_on_backdrop(res.all_text_rgba, bd_key)
        white_preview = composite_rgba_on_backdrop(res.all_text_rgba, "white")
        dark_preview = composite_rgba_on_backdrop(res.all_text_rgba, "black")

        role_gallery = []
        for role_key in ("title", "cast_actors", "credits_billing", "tagline_other"):
            rgba = res.role_rgba[role_key]  # type: ignore[index]
            active_px = int(np.sum(rgba[:, :, 3] > 24))
            lbl = f"{ROLE_LABELS_ZH[role_key]} ({active_px:,} px)"  # type: ignore[index]
            role_gallery.append((composite_rgba_on_backdrop(rgba, bd_key), lbl))

        region_rows = [
            [
                r.region_id,
                ROLE_LABELS_ZH[r.role],
                r.text or "(艺术/图形标题，未转录)",
                f"{r.ocr_score:.2f}" if r.ocr_score > 0 else "—",
                f"{r.stroke_area_px:,}",
                r.source,
                str(r.bbox_xyxy),
            ]
            for r in res.regions
        ]

        m = res.metrics
        hm = m.get("hisam_meta", {})
        summary_md = (
            f"### 文字专精抠图实测结果 — `{poster.asset_id}` ({m['image_width']}×{m['image_height']})\n"
            f"- **后端模式**：`{quality_mode}` (`{hm.get('backend', 'hisam')}`) | **总耗时**：`{m['total_time_ms']:.0f} ms` | "
            f"**峰值显存**：`{m['peak_vram_mb']:.1f} MiB` | **高清分块数**：`{hm.get('tiles_evaluated', 0)}`\n"
            f"- **笔画完整度与清晰度**：覆盖率 `{m['stroke_coverage_pct']:.2f}%` | 边缘锐利度 (α>0.85) `{m['crisp_stroke_ratio']*100:.1f}%` | "
            f"OCR 框召回 `{m['ocr_box_recall']*100:.1f}%` | **Hi-SAM 新增发现占比 `+{m['hisam_discovery_gain_pct']:.1f}%`** | "
            f"CJK 兜底框 `{hm.get('cjk_ocr_rescued_boxes', 0)}`\n"
            f"- **去色溢与无损重建审计**：PSNR `{m['recomp_psnr_db']:.2f} dB` | SSIM `{m['recomp_ssim']:.4f}` | "
            f"文字笔画 MAE `{m['text_stroke_mae']:.3f}` | 非遮罩像素篡改 `{m['non_mask_max_diff']}` (`{'零篡改' if m['non_mask_immutable'] else '有偏差'}`)\n"
            f"- **语义分层统计**：共 `{len(res.regions)}` 个区域（主标题 `{m['title_region_count']}` / 演员主创 `{m['cast_region_count']}` / "
            f"演职员表 `{m['billing_region_count']}`）"
        )
        return (
            main_preview,
            res.role_visualization,
            role_gallery,
            rgb,
            white_preview,
            dark_preview,
            res.clean_bg_rgb,
            region_rows,
            summary_md,
        )

    def switch_typography_backdrop(self, backdrop_mode: str):
        if self._last_typo_result is None:
            return None, []
        res = self._last_typo_result
        bd_map = {
            "深色透明棋盘格": "checker_dark",
            "纯白底衬（检查黑边/残影）": "white",
            "纯黑底衬（检查白边/漏色）": "black",
            "浅色透明棋盘格": "checker_light",
        }
        bd_key = bd_map.get(backdrop_mode, "checker_dark")
        main_preview = composite_rgba_on_backdrop(res.all_text_rgba, bd_key)
        role_gallery = []
        for role_key in ("title", "cast_actors", "credits_billing", "tagline_other"):
            rgba = res.role_rgba[role_key]  # type: ignore[index]
            active_px = int(np.sum(rgba[:, :, 3] > 24))
            lbl = f"{ROLE_LABELS_ZH[role_key]} ({active_px:,} px)"  # type: ignore[index]
            role_gallery.append((composite_rgba_on_backdrop(rgba, bd_key), lbl))
        return main_preview, role_gallery

    def export_typography_zip(self):
        if self._last_typo_result is None or self._last_typo_poster is None or self._last_typo_rgb is None:
            raise gr.Error("请先运行一次文字专精抠图，再导出透明 PNG 资源包。")
        aid = self._last_typo_poster.asset_id
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = default_outputs_root() / "lab_exports" / f"typography_{aid}_{ts}"
        files = self.typography_engine.export_bundle(out_dir, aid, self._last_typo_rgb, self._last_typo_result)
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p_str in files.values():
                p = Path(p_str)
                if p.is_file():
                    zf.write(p, arcname=p.name)
        return f"已导出完整文字透明 PNG 资源包（共 {len(files)} 个文件）：`{zip_path}`", str(zip_path)

    # -------------------- Unified Card Pipeline (Tab 0) --------------------
    def list_cached_card_bundles(self) -> list[tuple[str, str]]:
        """Discover existing v2.1.0 Card Asset Bundles for instant zero-GPU preview."""
        import json

        root = default_outputs_root()
        choices: list[tuple[str, str]] = []
        for base in (root / "card_bundles", root / "unified_card_validation" / "bundles"):
            if not base.is_dir():
                continue
            for mf in sorted(base.glob("*/card_manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    m = json.loads(mf.read_text(encoding="utf-8"))
                    aid = m.get("asset_id") or mf.parent.name
                    trk = m.get("track", "?")
                    nl = len(m.get("layers", []))
                    tag = "验证集" if "validation" in str(base) else "已导出"
                    choices.append((f"[{tag}] {aid} · {trk} · {nl}层", str(mf.parent)))
                except Exception:
                    continue
        return choices

    def _format_card_bundle_outputs(
        self,
        bundle_dir: Path,
        zip_path: Optional[Path] = None,
    ):
        import cv2

        stack, manifest = load_card_bundle_as_stack(bundle_dir)
        w = int(manifest["source"]["width"])
        h = int(manifest["source"]["height"])
        track = manifest.get("track", "?")
        routing = manifest.get("routing") or {}
        defaults = manifest.get("card_render_defaults") or {}
        shift = float(defaults.get("recommended_max_shift_ratio", 0.008))
        focus_z = float(defaults.get("recommended_focus_depth", 0.5))

        webgl_html = build_multilayer_webgl_html(
            stack,
            yaw_deg=0.0,
            pitch_deg=0.0,
            depth_strength=1.0,
            max_shift_ratio=shift,
            focus_depth=focus_z,
            title=f"闪卡标准资源包 v{manifest.get('protocol_version', '2.1.0')} — {manifest.get('asset_id', bundle_dir.name)}",
            subtitle=f"Track={track} · {len(stack.layers)} layers · Foil={defaults.get('recommended_foil_mode', '-')}",
            height_px=600,
            max_texture_dim=960,
        )

        comp_rgb = read_image_rgb(bundle_dir / manifest["preview"]["card_composite"])
        parallax_rgb = read_image_rgb(bundle_dir / manifest["preview"]["parallax_grid"])
        depth_vis_rgb = read_image_rgb(bundle_dir / manifest["scene"]["depth_vis"])
        clean_rgb = read_image_rgb(bundle_dir / manifest["scene"]["clean_scene"])

        def _tag(ly):
            if ly.is_rigid:
                return "刚性锁形"
            return "深度起伏" if ly.allow_depth_warp else "锁形防撕裂"

        gallery = [
            (_rgba_on_checkerboard(ly.rgba), f"{i}: {ly.name} (z={ly.closeness:.2f}, {_tag(ly)})")
            for i, ly in enumerate(stack.layers)
        ]

        mask_gallery = []
        masks_meta = manifest.get("masks") or {}
        for key, label in (
            ("title_foil_mask", "标题烫金/浮雕遮罩 (title_foil_mask)"),
            ("subject_rim_mask", "主体全息轮廓边遮罩 (subject_rim_mask)"),
            ("text_removal_mask", "文字移除掩码 (text_removal_mask)"),
        ):
            rel = masks_meta.get(key)
            if rel and (bundle_dir / rel).is_file():
                from PIL import Image

                with Image.open(bundle_dir / rel) as mim:
                    m_u8 = np.asarray(mim.convert("L"), dtype=np.uint8)
                mask_gallery.append((_gray_to_rgb(m_u8), label))

        if zip_path is None:
            cand_zip = bundle_dir.parent / f"{bundle_dir.name}.zip"
            if cand_zip.is_file():
                zip_path = cand_zip

        metrics = manifest.get("metrics") or {}
        summary_md = (
            f"### 闪卡标准资源包 v{manifest.get('protocol_version', '2.1.0')} — `{manifest.get('asset_id')}` ({w}×{h})\n"
            f"- **自动路由结果**：`{track}` | **来源**：`{routing.get('source', '-')}` | **置信度**：`{routing.get('confidence', 0):.2f}` | **理由**：{routing.get('reason', '-')}\n"
            f"- **图层结构**：`{len(stack.layers)}` 层（其中 `{sum(1 for l in stack.layers if not l.allow_depth_warp)}` 层锁定防撕裂） | **推荐位移**：`{shift:.3f}` | **推荐烫金/镭射**：`{defaults.get('recommended_foil_mode', '-')}`\n"
            f"- **光学遮罩**：Foil=`{'有' if masks_meta.get('title_foil_mask') else '无'}` · Rim=`{'有' if masks_meta.get('subject_rim_mask') else '无'}` | **峰值显存**：`{metrics.get('pipeline_peak_vram_mb', metrics.get('peak_vram_mb', 0)):.1f} MiB` | **耗时**：`{metrics.get('pipeline_total_time_ms', metrics.get('total_time_ms', 0)) / 1000.0:.2f} s`\n"
            f"- **资源目录**：`{bundle_dir}`"
        )
        return (
            webgl_html,
            comp_rgb,
            clean_rgb,
            parallax_rgb,
            depth_vis_rgb,
            gallery,
            mask_gallery,
            str(zip_path) if zip_path and zip_path.is_file() else None,
            summary_md,
        )

    def load_cached_card_bundle(self, bundle_dir_str: Optional[str]):
        if not bundle_dir_str:
            raise gr.Error("当前没有已缓存的闪卡标准资源包，请先点击下方按钮一键生成。")
        bdir = Path(bundle_dir_str)
        if not (bdir / "card_manifest.json").is_file():
            raise gr.Error(f"无效的闪卡资源包目录: {bdir}")
        return self._format_card_bundle_outputs(bdir)

    def run_unified_card_pipeline(
        self,
        uploaded_path: Optional[str],
        selected_asset_id: Optional[str],
        requested_track: str,
        router_backend: str,
        removal_scope: str,
        live_scene_mode: str,
        enable_bokeh: bool,
        enable_emblem_cutout: bool,
        title_audit_mode: str,
        subject_vision_assist: str,
        reuse_caches: bool,
    ):
        poster = self._resolve_poster(uploaded_path, selected_asset_id)
        self.pipeline.unload_models()
        self.typography_engine.unload_gpu_models()
        self.clean_scene_engine.unload_gpu_models()
        self.live_depth_engine.unload_gpu_models()
        self.anime_depth_engine.unload_gpu_models()

        cfg = UnifiedCardConfig(
            requested_track=requested_track,  # type: ignore[arg-type]
            router_backend=router_backend,  # type: ignore[arg-type]
            removal_scope=removal_scope,  # type: ignore[arg-type]
            reuse_caches=bool(reuse_caches),
            live_scene_mode=live_scene_mode,  # type: ignore[arg-type]
            graphic_enable_emblem_cutout=bool(enable_emblem_cutout),
            device="auto",
            enable_bokeh=bool(enable_bokeh),
            title_audit_mode=title_audit_mode,  # type: ignore[arg-type]
            subject_vision_assist=subject_vision_assist,  # type: ignore[arg-type]
            export_zip=True,
            validate_export=True,
        )
        try:
            res = self.card_pipeline.run(poster.path if uploaded_path else poster.asset_id, cfg=cfg)
        except Exception as exc:
            raise gr.Error(f"统一闪卡管线运行失败：{exc}") from exc

        self._last_card_result = res
        return self._format_card_bundle_outputs(res.bundle_dir, zip_path=res.zip_path)


def create_poster_lab_app(dataset_dir: Optional[Path] = None) -> gr.Blocks:
    ctrl = PosterLabController(dataset_dir=dataset_dir)
    all_choices = ctrl.dataset_choices("ALL")
    # Default to 02_lotr_fellowship if present so user can immediately inspect the V2 Bad Case fix!
    default_aid = next((aid for _, aid in all_choices if "02_lotr" in aid), all_choices[0][1] if all_choices else None)
    cat_choices = ["ALL"] + ctrl.dataset.categories
    anime_choices = ctrl.dataset_choices("03_animation") or all_choices
    psd_choices = ctrl.seethrough_psd_choices()
    default_psd = psd_choices[0][1] if psd_choices else None
    cached_card_choices = ctrl.list_cached_card_bundles()
    default_card_bundle = cached_card_choices[0][1] if cached_card_choices else None

    with gr.Blocks(title="Poster Intelligence Engine V2 — Multi-Mode LDI & Text-First Lab") as demo:
        gr.Markdown(
            "# Poster Intelligence Engine V2 — 海报自动解析与多模式空间分层实验室\n"
            "支持 **统一三轨道自动路由 + 闪卡标准资源包 v2.1 导出（轨道 1 真人影视 / 轨道 2 动画番剧 / 轨道 3 平面图形兜底）**、"
            "**电影主副标题提取**、**原生 1:1 无字底图修复** 与 **WebGL 预乘 Alpha 防撕裂交互预览**。"
        )

        with gr.Tabs():
            with gr.Tab("0. 闪卡一键解析与标准包导出"):
                gr.Markdown(
                    "### 统一闪卡解析管线 (`UnifiedCardPipeline` + Protocol v2.1.0)\n"
                    "- **一键闭环**：输入任意海报 → 自动提取主副标题 → 原生 1:1 无字底图修复 → **自动路由（轨道 1 真人 / 轨道 2 动画 / 轨道 3 平面图形防变形兜底）** → 输出防撕裂多层 RGBA、16-bit 深度与**烫金/全息光学遮罩 (`title_foil_mask` / `subject_rim_mask`)** 并打包标准 `.zip` 资源包。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        card_cached_dd = gr.Dropdown(
                            label="秒开已生成的闪卡标准包（零显存直载）",
                            choices=cached_card_choices,
                            value=default_card_bundle,
                        )
                        card_load_btn = gr.Button("秒开已生成闪卡包")
                        gr.Markdown("---")
                        card_poster = gr.Dropdown(label="测试集海报（42 张跨 6 类）", choices=all_choices, value=default_aid)
                        card_upload = gr.Image(label="或上传任意海报", type="filepath", height=180)
                        card_track = gr.Radio(
                            label="轨道选择",
                            choices=[
                                ("自动识别路由 (推荐)", "auto"),
                                ("轨道 1：真人影视防撕裂", "live_action"),
                                ("轨道 2：动画番剧赛璐璐", "anime"),
                                ("轨道 3：平面图形/极简排版兜底", "graphic_flat"),
                            ],
                            value="auto",
                        )
                        card_router_backend = gr.Radio(
                            label="自动路由后端",
                            choices=[
                                ("本地 Qwen3-VL + 空白平面守卫 (推荐)", "auto"),
                                ("纯 CPU 启发式 (极速离线)", "heuristic"),
                                ("DeepSeek 云端视觉路由", "deepseek"),
                            ],
                            value="auto",
                        )
                        card_scope = gr.Radio(
                            label="无字底图去字范围",
                            choices=[("全去字 (all_text)", "all_text"), ("仅去主副标题 (title_only)", "title_only")],
                            value="all_text",
                        )
                        card_live_mode = gr.Radio(
                            label="轨道 1 细分策略",
                            choices=[("自动", "auto"), ("人物锁形", "character"), ("风景/建筑多层", "scenic")],
                            value="auto",
                        )
                        with gr.Row():
                            card_bokeh = gr.Checkbox(label="开启分层虚化", value=False)
                            card_emblem = gr.Checkbox(label="轨道 3 尝试提取独立图形主体", value=True)
                            card_reuse = gr.Checkbox(label="复用已验证缓存", value=True)
                        with gr.Accordion("可选 DeepSeek 云端视觉补查（默认关闭）", open=False):
                            card_title_audit = gr.Radio(
                                label="标题分割核查",
                                choices=[("关闭", "off"), ("省成本兜底", "cost_saver"), ("逐图核查", "per_image")],
                                value="off",
                            )
                            card_subj_assist = gr.Radio(
                                label="主体补查",
                                choices=[("关闭", "off"), ("省成本兜底", "cost_saver"), ("逐图核查", "per_image")],
                                value="off",
                            )
                        card_run_btn = gr.Button("一键生成闪卡标准资源包 (v2.1.0)", variant="primary")
                        card_status = gr.Markdown("选择海报后点击生成，或直接秒开已有闪卡标准包。")
                        card_zip_file = gr.File(label="下载标准闪卡资源包 (.zip)")
                    with gr.Column(scale=2):
                        card_webgl = gr.HTML(label="交互式 2.5D 防撕裂闪卡预览")
                        with gr.Tabs():
                            with gr.Tab("成片 & 无字底图"):
                                with gr.Row():
                                    card_comp_img = gr.Image(label="零视差重合成成片")
                                    card_clean_img = gr.Image(label="无字干净底图")
                            with gr.Tab("多角度立体视差 & 深度图"):
                                card_parallax_img = gr.Image(label="左 / 中 / 右多角度防撕裂核查")
                                card_depth_img = gr.Image(label="精修 16-bit 深度可视化")
                            with gr.Tab("拆解图层画廊"):
                                card_layers_gal = gr.Gallery(label="由远及近 RGBA 分层（含锁形标记）", columns=3)
                            with gr.Tab("烫金 / 全息光学遮罩"):
                                card_masks_gal = gr.Gallery(label="供实时渲染引擎消费的光学特效遮罩", columns=3)

                card_load_btn.click(
                    ctrl.load_cached_card_bundle,
                    inputs=[card_cached_dd],
                    outputs=[
                        card_webgl,
                        card_comp_img,
                        card_clean_img,
                        card_parallax_img,
                        card_depth_img,
                        card_layers_gal,
                        card_masks_gal,
                        card_zip_file,
                        card_status,
                    ],
                )
                card_run_btn.click(
                    ctrl.run_unified_card_pipeline,
                    inputs=[
                        card_upload,
                        card_poster,
                        card_track,
                        card_router_backend,
                        card_scope,
                        card_live_mode,
                        card_bokeh,
                        card_emblem,
                        card_title_audit,
                        card_subj_assist,
                        card_reuse,
                    ],
                    outputs=[
                        card_webgl,
                        card_comp_img,
                        card_clean_img,
                        card_parallax_img,
                        card_depth_img,
                        card_layers_gal,
                        card_masks_gal,
                        card_zip_file,
                        card_status,
                    ],
                    concurrency_limit=1,
                    concurrency_id="poster_gpu",
                )

            with gr.Tab("5. 电影主副标题"):
                gr.Markdown(
                    "### 自动提取电影主标题与副标题\n"
                    "从海报图像判断片名，保留可见的电影副标题，舍弃演员表、宣传语与上映信息。"
                    "固定使用本机 6 GB 显存配置，无需填写片名。首次运行需下载语义模型。"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        title_poster = gr.Dropdown(label="测试集海报", choices=all_choices, value=default_aid)
                        title_upload = gr.Image(label="或上传电影海报", type="filepath", height=220)
                        title_run = gr.Button("提取主标题与副标题", variant="primary")
                        title_status = gr.Markdown("选择海报后开始提取。")
                        title_download = gr.File(label="下载透明 PNG 图层与识别报告")
                    with gr.Column(scale=2):
                        with gr.Row():
                            title_overlay = gr.Image(label="识别区域（红：主标题；蓝：副标题）")
                            title_combined = gr.Image(label="合并标题 · 棋盘格检查")
                        with gr.Row():
                            title_white = gr.Image(label="浅色底检查")
                            title_black = gr.Image(label="深色底检查")
                        title_layers = gr.Gallery(label="独立主副标题图层", columns=2)
                        title_rows = gr.Dataframe(headers=["角色", "识别文字", "原图坐标"], interactive=False)
                title_run.click(
                    lambda: (None, None, None, None, [], [], None, "正在识别片名并提取图层，请稍候。"),
                    inputs=[], outputs=[title_overlay, title_combined, title_white, title_black,
                                       title_layers, title_rows, title_download, title_status],
                    queue=False,
                ).then(
                    ctrl.run_movie_titles, inputs=[title_upload, title_poster],
                    outputs=[title_overlay, title_combined, title_white, title_black,
                             title_layers, title_rows, title_download, title_status],
                    concurrency_limit=1, concurrency_id="poster_gpu",
                )

            with gr.Tab("5.5 无字底图修复（去标题/全去字）"):
                gr.Markdown(
                    "### 独立去标题 / 无字场景高质量修复模块 (`PosterCleanSceneEngine`)\n"
                    "- 自动衔接 `MovieTitleEngine` 标题透明层，支持 **仅去主副标题 (`title_only`)**、"
                    "**全去字 (`all_text`：主副标题 + 演员/宣传语/底部演职员表)** 与 **仅去非标题杂字 (`non_title_only`)**；\n"
                    "- 内置 **阴影/外发光光晕自动检测**、**原生 1:1 局部上下文 Big-LaMa 补全**（无全图缩放模糊、修正 mod-8 偏移）、"
                    "**局部胶片颗粒匹配** 与 **非遮罩区域严格零篡改保证 (`non_mask_max_diff == 0`)**。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        cs_poster = gr.Dropdown(label="测试集海报", choices=all_choices, value=default_aid)
                        cs_upload = gr.Image(label="或上传电影海报", type="filepath", height=180)
                        cs_scope = gr.Radio(
                            label="去字范围",
                            choices=[
                                ("仅去主副标题（保留其余海报文字）", "title_only"),
                                ("全去字（主副标题 + 演员/宣传语/底部演职员表）", "all_text"),
                                ("仅去非标题杂字（保护主副标题不动）", "non_title_only"),
                            ],
                            value="title_only",
                        )
                        cs_backend = gr.Radio(
                            label="背景补全引擎",
                            choices=[
                                ("Big-LaMa 原生分辨率局部裁剪（推荐）", "lama"),
                                ("OpenCV Telea 快速预览（CPU）", "opencv_fast"),
                            ],
                            value="lama",
                        )
                        cs_reuse_cb = gr.Checkbox(
                            label="自动复用同哈希主副标题缓存（秒级修复，免重复提取）",
                            value=True,
                        )
                        with gr.Accordion("高级阴影光晕与质感精修参数", open=False):
                            cs_halo_cb = gr.Checkbox(label="启用阴影/外发光光晕自动检测（清除立体字残影）", value=True)
                            cs_halo_sl = gr.Slider(label="光晕检测灵敏度", minimum=0.4, maximum=1.8, step=0.05, value=1.0)
                            cs_dil_sl = gr.Slider(label="笔画自适应外扩倍率", minimum=0.5, maximum=1.6, step=0.05, value=1.0)
                            cs_grain_cb = gr.Checkbox(label="启用局部胶片颗粒匹配（消除补全平滑块）", value=True)
                            cs_bridge_cb = gr.Checkbox(label="演职员表同行水平桥接（清除漏检极窄小字）", value=True)
                            cs_hisam_cb = gr.Checkbox(label="大号非标题字使用 Hi-SAM 笔画级掩码", value=True)

                        cs_run_btn = gr.Button("执行无字底图修复", variant="primary")
                        cs_download = gr.File(label="下载无字底图与完整诊断包 (.zip)")
                        cs_status = gr.Markdown("选择海报与去字范围后开始修复。")

                    with gr.Column(scale=2):
                        cs_summary_md = gr.Markdown("")
                        with gr.Tabs():
                            with gr.Tab("干净无字底图 & 左右对比"):
                                with gr.Row():
                                    cs_clean_out = gr.Image(label="最终干净无字底图 (clean_scene.png)", type="numpy")
                                    cs_cmp_out = gr.Image(label="原图 vs 无字底图 并排对比", type="numpy")
                            with gr.Tab("标题区域高清局部放大核查"):
                                cs_closeup_out = gr.Image(
                                    label="四联局部核查（原图 / 掩码与光晕 / 无字补全 / 重合成回检）",
                                    type="numpy",
                                )
                            with gr.Tab("色彩编码掩码与重合成回检"):
                                with gr.Row():
                                    cs_mask_out = gr.Image(
                                        label="去字掩码叠加（红=标题 / 橙=阴影光晕 / 青=非标题杂字）",
                                        type="numpy",
                                    )
                                    cs_recomp_out = gr.Image(
                                        label="标题重合成回检（Clean Scene + Title RGBA）",
                                        type="numpy",
                                    )

                cs_run_btn.click(
                    lambda: (None, None, None, None, None, None, "正在构建阴影光晕掩码并执行原生分辨率背景补全，请稍候…"),
                    inputs=[],
                    outputs=[cs_clean_out, cs_cmp_out, cs_closeup_out, cs_mask_out, cs_recomp_out, cs_download, cs_status],
                    queue=False,
                ).then(
                    ctrl.run_clean_scene,
                    inputs=[
                        cs_upload,
                        cs_poster,
                        cs_scope,
                        cs_backend,
                        cs_reuse_cb,
                        cs_halo_cb,
                        cs_halo_sl,
                        cs_dil_sl,
                        cs_grain_cb,
                        cs_bridge_cb,
                        cs_hisam_cb,
                    ],
                    outputs=[cs_clean_out, cs_cmp_out, cs_closeup_out, cs_mask_out, cs_recomp_out, cs_download, cs_summary_md],
                    concurrency_limit=1,
                    concurrency_id="poster_gpu",
                ).then(
                    lambda: "无字底图修复已完成，可查看高清局部放大核查或下载 ZIP。",
                    inputs=[],
                    outputs=[cs_status],
                    queue=False,
                )

            with gr.Tab("5.8 真人影视景深与散景（轨道 1）"):
                cached_live_choices = ctrl.live_depth_cached_choices()
                default_cached_live = next(
                    (p for lbl, p in cached_live_choices if "07_avengers" in lbl),
                    cached_live_choices[0][1] if cached_live_choices else None,
                )
                gr.Markdown(
                    "### 轨道 1：真人影视剧连续景深分层 + 电影级线性光散景 (`LiveActionDepthEngine`)\n"
                    "- 严格基于 **无字底图 (`clean_scene.png`)** 运行 `DA3/DA2` 连续深度 + `BiRefNet` 主体轮廓吸附 + 修正 mod-8 的 `Big-LaMa` 局部窄带遮挡补全；\n"
                    "- 支持 **2.5D 多层 DepthFlow 立体视差**、**零前景漏色分层光学散景 Bokeh（可实时拉焦/换光圈，秒级重渲染免重载模型）** 与 **刚性悬浮标题 + 动态微投影**。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        gr.Markdown("#### 秒开已产出的实测景深结果（免重算）")
                        ld_cached_dd = gr.Dropdown(
                            label="已生成的景深成果目录",
                            choices=cached_live_choices,
                            value=default_cached_live,
                        )
                        ld_load_cached_btn = gr.Button("秒开查看该景深与 2.5D WebGL 效果", variant="primary")
                        gr.Markdown("---\n#### 或现算任意海报（默认防撕裂保守人物配置）")
                        ld_poster = gr.Dropdown(label="测试集海报", choices=all_choices, value=default_aid)
                        ld_upload = gr.Image(label="或上传真人影视海报", type="filepath", height=165)
                        ld_scene_mode = gr.Radio(
                            label="场景分层模式",
                            choices=[
                                ("人物保守模式（完整主体锁形不切分 — 推荐）", "character"),
                                ("风景建筑模式（连续 multi-Otsu 深度分层）", "scenic"),
                            ],
                            value="character",
                        )
                        ld_clean_scope = gr.Radio(
                            label="优先衔接的无字底图类型",
                            choices=[("全去字 clean_scene (all_text — 推荐)", "all_text"), ("仅去标题 (title_only)", "title_only")],
                            value="all_text",
                        )
                        ld_depth_model = gr.Radio(
                            label="连续深度估计模型",
                            choices=[("DA3-Small（细节更锐利 — 推荐）", "da3_small"), ("DA2-Small（结构稳健）", "da2_small")],
                            value="da3_small",
                        )
                        ld_shift_sl = gr.Slider(
                            label="最大视差位移比例 (max_shift_ratio，防撕裂建议 0.008)",
                            minimum=0.004,
                            maximum=0.025,
                            step=0.001,
                            value=0.008,
                        )
                        ld_layers_sl = gr.Slider(label="风景模式空间层数（仅 scenic 生效，0=自动）", minimum=0, maximum=4, step=1, value=2)
                        with gr.Row():
                            ld_subject_cb = gr.Checkbox(label="BiRefNet 整体前景主体保护", value=True)
                            ld_shadow_cb = gr.Checkbox(label="标题悬浮微投影", value=False)
                        ld_vision_assist = gr.Radio(
                            label="DeepSeek 视觉漏人补查辅助（可选，512px low-detail 单次调用 + 缓存复用）",
                            choices=[
                                ("关闭（纯本地）", "off"),
                                ("省成本模式（仅本地异常触发）", "cost_saver"),
                                ("逐图辅助模式（每图统一检查一次）", "per_image"),
                            ],
                            value="off",
                        )

                        gr.Markdown("#### 分层虚化控制（艺术强度参数，非真实镜头光圈）")
                        with gr.Row():
                            ld_bokeh_cb = gr.Checkbox(label="开启分层虚化", value=False)
                            ld_webgl_bokeh_cb = gr.Checkbox(label="WebGL 视差联动虚化", value=True)
                        ld_aperture_sl = gr.Slider(label="虚化强度（艺术控制 0.0–1.0）", minimum=0.0, maximum=1.0, step=0.05, value=0.45)
                        ld_autofocus_cb = gr.Checkbox(label="自动对焦至主角/近景平面", value=True)
                        ld_focus_sl = gr.Slider(label="手动焦点平面 z（0=最远，1=最近）", minimum=0.0, maximum=1.0, step=0.02, value=0.68)
                        ld_shape_radio = gr.Radio(
                            label="虚化核形状",
                            choices=[("圆形核 (Disc)", "disc"), ("六边形核 (Hexagon)", "hexagon")],
                            value="disc",
                        )

                        ld_run_btn = gr.Button("生成真人影视景深分层与预览", variant="primary")
                        ld_rerender_btn = gr.Button("仅更新虚化/焦点/位移（免重算深度，<1秒）")
                        ld_download = gr.File(label="下载完整景深与分层资产包 (.zip)")
                        ld_status = gr.Markdown("选择真人影视海报后开始构建。")

                    with gr.Column(scale=2):
                        ld_summary_md = gr.Markdown("")
                        ld_webgl_out = gr.HTML(label="2.5D 立体景深 WebGL 实时交互（人物层锁形防撕裂）")
                        with gr.Tabs():
                            with gr.Tab("成片输出 & 对比"):
                                ld_dof_out = gr.Image(label="0° 当前成片输出 (dof_bokeh.png)", type="numpy")
                                ld_rack_out = gr.Image(label="锐利原层 vs 当前输出 对比", type="numpy")
                            with gr.Tab("多角度立体视差 & 精修深度图"):
                                ld_parallax_out = gr.Image(label="左 (-10°) / 正 (0°) / 右 (+10°) 立体视差检查", type="numpy")
                                ld_depth_vis_out = gr.Image(label="精修深度图 (INFERNO: 亮黄=近，暗紫=远)", type="numpy")
                            with gr.Tab("拆解图层画廊（背景 → 锁形主体 → 悬浮标题）"):
                                ld_gallery_out = gr.Gallery(label="多层 RGBA 拆解图", columns=4, height=360, object_fit="contain")

                ld_run_btn.click(
                    lambda: (None, None, None, None, None, [], None, "正在基于无字底图计算连续深度、完整主体锁定与局部遮挡补全…"),
                    inputs=[],
                    outputs=[ld_webgl_out, ld_dof_out, ld_rack_out, ld_parallax_out, ld_depth_vis_out, ld_gallery_out, ld_download, ld_status],
                    queue=False,
                ).then(
                    ctrl.run_live_action_depth,
                    inputs=[
                        ld_upload,
                        ld_poster,
                        ld_scene_mode,
                        ld_depth_model,
                        ld_layers_sl,
                        ld_shift_sl,
                        ld_subject_cb,
                        ld_bokeh_cb,
                        ld_aperture_sl,
                        ld_autofocus_cb,
                        ld_focus_sl,
                        ld_shape_radio,
                        ld_shadow_cb,
                        ld_webgl_bokeh_cb,
                        ld_clean_scope,
                        ld_vision_assist,
                    ],
                    outputs=[
                        ld_webgl_out,
                        ld_dof_out,
                        ld_rack_out,
                        ld_parallax_out,
                        ld_depth_vis_out,
                        ld_gallery_out,
                        ld_focus_sl,
                        ld_download,
                        ld_summary_md,
                    ],
                    concurrency_limit=1,
                    concurrency_id="poster_gpu",
                ).then(
                    lambda: "真人影视景深已完成！可拖动上方虚化强度/焦点/位移滑块点击“仅更新虚化/焦点/位移”实时预览。",
                    inputs=[],
                    outputs=[ld_status],
                    queue=False,
                )

                ld_load_cached_btn.click(
                    ctrl.load_cached_live_depth,
                    inputs=[ld_cached_dd, ld_webgl_bokeh_cb],
                    outputs=[
                        ld_webgl_out,
                        ld_dof_out,
                        ld_rack_out,
                        ld_parallax_out,
                        ld_depth_vis_out,
                        ld_gallery_out,
                        ld_focus_sl,
                        ld_shift_sl,
                        ld_summary_md,
                    ],
                )

                ld_rerender_btn.click(
                    ctrl.rerender_live_bokeh,
                    inputs=[ld_bokeh_cb, ld_aperture_sl, ld_focus_sl, ld_shape_radio, ld_shift_sl, ld_webgl_bokeh_cb],
                    outputs=[ld_webgl_out, ld_dof_out, ld_gallery_out],
                )

            with gr.Tab("5.9 动画番剧景深分层（轨道 2）"):
                cached_anime_choices = ctrl.anime_depth_cached_choices()
                default_cached_anime = cached_anime_choices[0][1] if cached_anime_choices else None
                gr.Markdown(
                    "### 轨道 2：动画电影与番剧赛璐璐多层摄影台引擎 (`AnimeDepthEngine`)\n"
                    "- 自动识别 **极简白底/平涂平面 (`graphic_flat`)**、**番剧赛璐璐多平面 (`cel_multiplane`)** 与 **新海诚/吉卜力厚涂风景 (`painterly_scenic`)**；\n"
                    "- 角色层 100% 刚性赛璐璐卡纸（`allow_depth_warp=False`），白底/纯色海报自动锁平背景并采用无灰斑干净修补，独立锐利主副标题置顶。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        gr.Markdown("#### 秒开已产出的动画景深结果（免重算）")
                        ad_cached_dd = gr.Dropdown(
                            label="已生成的动画景深成果目录",
                            choices=cached_anime_choices,
                            value=default_cached_anime,
                        )
                        ad_load_cached_btn = gr.Button("秒开查看该动画景深与 2.5D WebGL 效果", variant="primary")
                        gr.Markdown("---\n#### 或现算任意动画电影/番剧海报")
                        ad_poster = gr.Dropdown(
                            label="动画测试集海报（17 张）",
                            choices=anime_choices,
                            value=anime_choices[0][1] if anime_choices else None,
                        )
                        ad_upload = gr.Image(label="或上传动画/番剧海报", type="filepath", height=165)
                        ad_style_radio = gr.Radio(
                            label="背景风格判定",
                            choices=[
                                ("自动判定（推荐）", "auto"),
                                ("白底/平涂平面（锁定背景不扭曲）", "graphic_flat"),
                                ("赛璐璐多平面", "cel_multiplane"),
                                ("厚涂风光（低频平滑云海深度）", "painterly_scenic"),
                            ],
                            value="auto",
                        )
                        ad_shift_sl = gr.Slider(
                            label="最大视差位移比例 (max_shift_ratio)",
                            minimum=0.004,
                            maximum=0.020,
                            step=0.001,
                            value=0.009,
                        )
                        with gr.Row():
                            ad_multiplane_cb = gr.Checkbox(label="分离角色自动拆为中景/前景双平面", value=True)
                            ad_shadow_cb = gr.Checkbox(label="标题微投影", value=False)
                        ad_vision_assist = gr.Radio(
                            label="DeepSeek 动画漏人/道具补查辅助（可选）",
                            choices=[
                                ("关闭（纯本地）", "off"),
                                ("省成本模式（仅异常触发）", "cost_saver"),
                                ("逐图辅助模式", "per_image"),
                            ],
                            value="off",
                        )
                        ad_title_audit = gr.Radio(
                            label="DeepSeek 标题分割核查与补抠（可选，判断标题是否完整抽出）",
                            choices=[
                                ("省成本模式（本地失败/异常时自动补抠 — 推荐）", "cost_saver"),
                                ("逐图核查模式（每图均做视觉抽检）", "per_image"),
                                ("关闭（纯本地）", "off"),
                            ],
                            value="cost_saver",
                        )
                        with gr.Row():
                            ad_blur_cb = gr.Checkbox(label="开启轻度背景柔焦（默认关，保线稿锐利）", value=False)
                            ad_webgl_blur_cb = gr.Checkbox(label="WebGL 联动柔焦", value=True)
                        ad_blur_sl = gr.Slider(label="背景柔焦强度（艺术控制 0.0–1.0）", minimum=0.0, maximum=1.0, step=0.05, value=0.30)
                        ad_focus_sl = gr.Slider(label="焦点平面 z（0=远，1=近）", minimum=0.0, maximum=1.0, step=0.02, value=0.72)

                        ad_run_btn = gr.Button("生成动画番剧景深分层与预览", variant="primary")
                        ad_rerender_btn = gr.Button("仅更新柔焦/焦点/位移（<1秒）")
                        ad_download = gr.File(label="下载动画多层资产包 (.zip)")
                        ad_status = gr.Markdown("选择动画海报或秒开已产出结果。")

                    with gr.Column(scale=2):
                        ad_summary_md = gr.Markdown("")
                        ad_webgl_out = gr.HTML(label="2.5D 赛璐璐多层摄影台 WebGL 预览")
                        with gr.Tabs():
                            with gr.Tab("成片输出 & 对比"):
                                ad_dof_out = gr.Image(label="0° 当前输出", type="numpy")
                                ad_rack_out = gr.Image(label="锐利赛璐璐叠层 vs 当前输出", type="numpy")
                            with gr.Tab("多角度视差 & 深度图"):
                                ad_parallax_out = gr.Image(label="左 (-10°) / 正 (0°) / 右 (+10°) 立体视差检查", type="numpy")
                                ad_depth_vis_out = gr.Image(label="深度参考图 (INFERNO)", type="numpy")
                            with gr.Tab("拆解赛璐璐图层画廊"):
                                ad_gallery_out = gr.Gallery(label="多层 RGBA 拆解图", columns=4, height=360, object_fit="contain")

                ad_run_btn.click(
                    lambda: (None, None, None, None, None, [], None, "正在执行动画去字底图衔接、风格判定、刚性赛璐璐分层与补全…"),
                    inputs=[],
                    outputs=[ad_webgl_out, ad_dof_out, ad_rack_out, ad_parallax_out, ad_depth_vis_out, ad_gallery_out, ad_download, ad_status],
                    queue=False,
                ).then(
                    ctrl.run_anime_depth,
                    inputs=[
                        ad_upload,
                        ad_poster,
                        ad_style_radio,
                        ad_multiplane_cb,
                        ad_shift_sl,
                        ad_blur_cb,
                        ad_blur_sl,
                        ad_shadow_cb,
                        ad_webgl_blur_cb,
                        ad_vision_assist,
                        ad_title_audit,
                    ],
                    outputs=[
                        ad_webgl_out,
                        ad_dof_out,
                        ad_rack_out,
                        ad_parallax_out,
                        ad_depth_vis_out,
                        ad_gallery_out,
                        ad_focus_sl,
                        ad_download,
                        ad_summary_md,
                    ],
                    concurrency_limit=1,
                    concurrency_id="poster_gpu",
                ).then(
                    lambda: "动画番剧景深分层已完成！",
                    inputs=[],
                    outputs=[ad_status],
                    queue=False,
                )

                ad_load_cached_btn.click(
                    ctrl.load_cached_anime_depth,
                    inputs=[ad_cached_dd, ad_webgl_blur_cb],
                    outputs=[
                        ad_webgl_out,
                        ad_dof_out,
                        ad_rack_out,
                        ad_parallax_out,
                        ad_depth_vis_out,
                        ad_gallery_out,
                        ad_focus_sl,
                        ad_shift_sl,
                        ad_summary_md,
                    ],
                )

                ad_rerender_btn.click(
                    ctrl.rerender_anime_blur,
                    inputs=[ad_blur_cb, ad_blur_sl, ad_focus_sl, ad_shift_sl, ad_webgl_blur_cb],
                    outputs=[ad_webgl_out, ad_dof_out, ad_gallery_out],
                )

            # ==================== TAB 1: V2 Multi-Mode Poster Lab ====================
            with gr.Tab("1. 海报解析与 V2 多模式视差实验室"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        gr.Markdown("### 输入源")
                        cat_dd = gr.Dropdown(label="测试集分类筛选", choices=cat_choices, value="ALL")
                        poster_dd = gr.Dropdown(
                            label="选择已有测试集海报",
                            choices=all_choices,
                            value=default_aid,
                        )
                        upload_img = gr.Image(
                            label="或上传单张海报（优先于测试集选择）",
                            type="filepath",
                            height=165,
                        )

                        gr.Markdown("### V2 多模式分层架构（支持自动推荐 / 手动切换）")
                        render_mode_radio = gr.Radio(
                            label="空间分层与渲染模式",
                            choices=[
                                ("自动推荐最优模式 (Auto — 推荐)", "auto"),
                                ("LDI 深度感知可变分层 (2–5层 + 局部窄带补全)", "ldi_depth_layers"),
                                ("文字优先三层刚性视差 (Text-First BiRefNet)", "text_first_3layer"),
                                ("单层 DepthFlow 16-bit POM (对照组)", "single_pom"),
                            ],
                            value="auto",
                        )
                        ldi_layers_sl = gr.Slider(
                            label="LDI 空间层数覆盖（0 = 自动选择 1–4 层）",
                            minimum=0,
                            maximum=4,
                            step=1,
                            value=0,
                        )
                        inpaint_dd = gr.Radio(
                            label="局部遮挡/文字移除补全引擎",
                            choices=[
                                ("Big-LaMa 神经补全（高质量，推荐）", "lama"),
                                ("OpenCV Telea（极速预览）", "opencv_fast"),
                            ],
                            value="lama",
                        )
                        with gr.Row():
                            subj_layer_cb = gr.Checkbox(label="启用主体层 (3层模式)", value=True)
                            text_layer_cb = gr.Checkbox(label="独立刚性文字层 (去色溢)", value=True)

                        gr.Markdown("### 深度模型与 OCR 配置")
                        model_radio = gr.Radio(
                            label="深度估计模型（单模型驻留显存）",
                            choices=[
                                ("Depth Anything V2 Small", "da2_small"),
                                ("Depth Anything 3 Small", "da3_small"),
                            ],
                            value="da2_small",
                        )
                        device_radio = gr.Radio(
                            label="推理设备",
                            choices=["auto", "cuda", "cpu"],
                            value="auto",
                        )
                        with gr.Row():
                            ocr_enable_cb = gr.Checkbox(label="启用 PaddleOCR", value=True)
                            ocr_preset_dd = gr.Dropdown(
                                label="OCR 预设",
                                choices=["ppocr_v6_det_v5_rec", "ppocr_v5_mobile", "ppocr_v6_medium"],
                                value="ppocr_v6_det_v5_rec",
                            )

                        with gr.Accordion("高级：单层深度校正与消融开关", open=False):
                            clip_cb = gr.Checkbox(label="异常深度分位截断 (2%–98%)", value=True)
                            smooth_cb = gr.Checkbox(label="边缘感知平滑 (RGB Guided Filter)", value=True)
                            contour_cb = gr.Checkbox(label="主体轮廓保护", value=True)
                            text_prot_cb = gr.Checkbox(label="启用单层文字区域保护", value=True)
                            text_strat_dd = gr.Dropdown(
                                label="文字深度保护策略",
                                choices=["local_plane", "foreground_lift", "displacement_clamp"],
                                value="local_plane",
                            )
                            soft_blend_cb = gr.Checkbox(label="保护区域边缘羽化过渡", value=True)
                            force_flat_cb = gr.Checkbox(label="强制降级为平面显示 (Flat Fallback)", value=False)

                        gr.Markdown("### 视差与视角参数")
                        strength_sl = gr.Slider(label="深度/分层强度", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                        max_shift_sl = gr.Slider(label="最大视差位移比例", minimum=0.005, maximum=0.05, step=0.005, value=0.025)
                        yaw_sl = gr.Slider(label="水平观察角 Yaw (deg)", minimum=-15.0, maximum=15.0, step=1.0, value=8.0)
                        pitch_sl = gr.Slider(label="垂直观察角 Pitch (deg)", minimum=-15.0, maximum=15.0, step=1.0, value=0.0)

                        run_btn = gr.Button("运行 V2 海报解析与分层渲染", variant="primary")
                        with gr.Row():
                            export_btn = gr.Button("导出资源包 (含多层与诊断)")
                            unload_btn = gr.Button("释放 GPU 显存")
                        export_status = gr.Markdown("")
                        export_zip = gr.File(label="下载导出的资源包 ZIP")

                    with gr.Column(scale=2):
                        webgl_out = gr.HTML(label="V2 预乘 Alpha 多层 WebGL 视差预览（右侧抽屉可开关各层）")
                        with gr.Tabs():
                            with gr.Tab("可变多图层 RGBA 拆解画廊"):
                                layer_gallery = gr.Gallery(
                                    label="拆解后的全部 RGBA 图层（远 → 近 → 刚性文字）",
                                    columns=5,
                                    height=340,
                                    object_fit="contain",
                                )
                                layer_table = gr.Dataframe(
                                    headers=["#", "图层名称", "近度 z", "保护/深度属性", "有效像素占比"],
                                    label="V2 多图层栈元数据",
                                    interactive=False,
                                )
                            with gr.Tab("V2 文字三遮罩与零视差误差诊断"):
                                diag_summary_md = gr.Markdown("")
                                with gr.Row():
                                    tfs_out = gr.Image(label="无字场景工作图 (text_free_scene)", type="numpy")
                                    ocr_reg_out = gr.Image(label="1. OCR 区域遮罩", type="numpy")
                                    txt_alpha_out = gr.Image(label="2. 文字 Alpha 笔画遮罩", type="numpy")
                                    txt_rem_out = gr.Image(label="3. 紧贴笔画移除遮罩", type="numpy")
                                with gr.Row():
                                    recomp_out = gr.Image(label="零视差重合成图 (0°)", type="numpy")
                                    err_heat_out = gr.Image(label="5x 像素误差热力图 (TURBO)", type="numpy")
                                    txt_rgba_out = gr.Image(label="去色溢 Straight-Alpha 纯文字层", type="numpy")
                            with gr.Tab("原始海报 / 原始深度 / 校正深度"):
                                with gr.Row():
                                    orig_out = gr.Image(label="原始海报", type="numpy")
                                    raw_depth_out = gr.Image(label="原始深度图", type="numpy")
                                    ref_depth_out = gr.Image(label="校正后深度图", type="numpy")
                            with gr.Tab("OCR 检测与明细"):
                                with gr.Row():
                                    ocr_vis_out = gr.Image(label="OCR 检测结果（绿=成功，橙=未识别仍保护）", type="numpy")
                                    mask_out = gr.Image(label="区域级羽化文字保护遮罩", type="numpy")
                                ocr_table = gr.Dataframe(
                                    headers=["#", "识别文本", "置信度", "状态", "已保护", "坐标 [x1,y1,x2,y2]"],
                                    label="OCR 检出明细",
                                    interactive=False,
                                )
                            with gr.Tab("单层 POM 角度渲染"):
                                rendered_out = gr.Image(label="服务器端单层 POM 视角渲染", type="numpy")
                            with gr.Tab("实测指标与系统诊断"):
                                metrics_md = gr.Markdown("")

                def _filter_cat(cat: str):
                    ch = ctrl.dataset_choices(cat)
                    return gr.Dropdown(choices=ch, value=ch[0][1] if ch else None)

                cat_dd.change(_filter_cat, inputs=[cat_dd], outputs=[poster_dd])

                run_btn.click(
                    ctrl.run_single,
                    inputs=[
                        upload_img,
                        poster_dd,
                        render_mode_radio,
                        ldi_layers_sl,
                        inpaint_dd,
                        subj_layer_cb,
                        text_layer_cb,
                        model_radio,
                        device_radio,
                        ocr_enable_cb,
                        ocr_preset_dd,
                        clip_cb,
                        smooth_cb,
                        contour_cb,
                        text_prot_cb,
                        text_strat_dd,
                        soft_blend_cb,
                        force_flat_cb,
                        strength_sl,
                        max_shift_sl,
                        yaw_sl,
                        pitch_sl,
                    ],
                    outputs=[
                        webgl_out,
                        layer_gallery,
                        layer_table,
                        tfs_out,
                        ocr_reg_out,
                        txt_alpha_out,
                        txt_rem_out,
                        recomp_out,
                        err_heat_out,
                        txt_rgba_out,
                        diag_summary_md,
                        rendered_out,
                        orig_out,
                        raw_depth_out,
                        ref_depth_out,
                        ocr_vis_out,
                        mask_out,
                        ocr_table,
                        metrics_md,
                    ],
                )

                for sl in (yaw_sl, pitch_sl, strength_sl, max_shift_sl):
                    sl.release(
                        ctrl.rerender_angle,
                        inputs=[yaw_sl, pitch_sl, strength_sl, max_shift_sl],
                        outputs=[rendered_out, webgl_out],
                    )

                export_btn.click(ctrl.export_current_bundle, inputs=[], outputs=[export_status, export_zip])
                unload_btn.click(
                    lambda: (ctrl.pipeline.unload_models(), "已卸载模型并清理 CUDA 缓存。")[1],
                    inputs=[],
                    outputs=[export_status],
                )

            # ==================== TAB 2: Multi-Strategy Side-by-Side Comparison ====================
            with gr.Tab("2. 方案对比（V1 三层 vs V2 文字优先 vs LDI 深度分层 vs 单层 POM）"):
                preset_choices = [
                    "A: DA2-Small Raw (单层 POM)",
                    "B: DA2-Small Refined + Text Protected (单层 POM)",
                    "E: DA2-Small + V1 Legacy 3-Layer (原始三层)",
                    "G: DA2-Small + V2 Text-First 3-Layer (文字优先三层)",
                    "H: DA2-Small + V2 LDI Depth-Aware (深度感知可变分层)",
                    "C: DA3-Small Raw (单层 POM)",
                    "D: DA3-Small Refined + Text Protected (单层 POM)",
                    "I: DA3-Small + V2 LDI Depth-Aware (深度感知可变分层)",
                ]
                with gr.Row():
                    cmp_left = gr.Dropdown(label="左侧方案", choices=preset_choices, value=preset_choices[2])
                    cmp_right = gr.Dropdown(label="右侧方案", choices=preset_choices, value=preset_choices[4])
                    cmp_yaw = gr.Slider(label="对比视角 Yaw (deg)", minimum=-15, maximum=15, step=1, value=10)
                    cmp_pitch = gr.Slider(label="对比视角 Pitch (deg)", minimum=-15, maximum=15, step=1, value=0)
                    cmp_btn = gr.Button("执行左右实时对比", variant="primary")

                cmp_summary_md = gr.Markdown("")
                with gr.Row():
                    cmp_html_l = gr.HTML(label="左侧方案 WebGL 实时预览")
                    cmp_html_r = gr.HTML(label="右侧方案 WebGL 实时预览")
                with gr.Row():
                    cmp_depth_l = gr.Image(label="左侧深度图", type="numpy")
                    cmp_depth_r = gr.Image(label="右侧深度图", type="numpy")
                with gr.Row():
                    cmp_par_l = gr.Image(label="左侧 POM 视角图", type="numpy")
                    cmp_par_r = gr.Image(label="右侧 POM 视角图", type="numpy")

                cmp_btn.click(
                    ctrl.run_compare,
                    inputs=[
                        upload_img,
                        poster_dd,
                        cmp_left,
                        cmp_right,
                        cmp_yaw,
                        cmp_pitch,
                        max_shift_sl,
                        device_radio,
                    ],
                    outputs=[
                        cmp_html_l,
                        cmp_html_r,
                        cmp_depth_l,
                        cmp_depth_r,
                        cmp_par_l,
                        cmp_par_r,
                        cmp_summary_md,
                    ],
                )

            # ==================== TAB 3: See-through Anime PSD Lab (Scheme 2) ====================
            with gr.Tab("3. See-through 二次元多层 PSD 视差"):
                gr.Markdown(
                    "### 方案 2：接入 `G:\\妙妙工具箱\\see-through-main` 二次元多层拆解引擎\n"
                    "- 支持**直接加载**本机已生成的分层 `.psd`（自动读取同目录 `.psd.json` 中的各部件真实 `depth_median`）；\n"
                    "- 也支持针对**二次元/动画类海报**通过独立子进程调用 `see-through-main`（NF4 量化，调用前会自动卸载主引擎显存）。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=330):
                        gr.Markdown("#### 方式 A：加载已有分层 PSD（秒开预览）")
                        st_psd_dd = gr.Dropdown(
                            label="本机 see-through-main 已有 PSD",
                            choices=psd_choices,
                            value=default_psd,
                        )
                        st_upload_psd = gr.File(label="或上传分层 .psd 文件", file_types=[".psd"])
                        st_upload_json = gr.File(label="可选：上传配套 .psd.json 深度文件", file_types=[".json"])
                        with gr.Row():
                            st_trim_cb = gr.Checkbox(label="自动裁除四周透明留白", value=True)
                            st_bg_cb = gr.Checkbox(label="叠加深色卡片底衬", value=True)
                        st_strength_sl = gr.Slider(label="多层视差深度强度", minimum=0.2, maximum=2.0, step=0.05, value=1.1)
                        st_shift_sl = gr.Slider(label="最大视差位移比例", minimum=0.005, maximum=0.05, step=0.005, value=0.028)
                        st_load_btn = gr.Button("加载多层 PSD 并启动 WebGL 视差", variant="primary")

                        gr.Markdown("---\n#### 方式 B：调用 See-through 对动画图拆层（离线约 2–4 分钟）")
                        st_anime_dd = gr.Dropdown(
                            label="选择动画类测试集海报",
                            choices=anime_choices,
                            value=anime_choices[0][1] if anime_choices else None,
                        )
                        st_anime_upload = gr.Image(label="或上传二次元立绘/番剧图", type="filepath", height=160)
                        st_res_radio = gr.Radio(label="推理分辨率", choices=[768, 1024], value=1024)
                        st_run_btn = gr.Button("启动 See-through NF4 子进程拆层")

                    with gr.Column(scale=2):
                        st_webgl_out = gr.HTML(label="See-through 多图层 WebGL 刚性视差预览")
                        st_status_md = gr.Markdown("")
                        with gr.Row():
                            st_comp_out = gr.Image(label="全部可见图层合成预览", type="numpy")
                            st_layers_df = gr.Dataframe(
                                headers=["#", "部件图层名", "近度 z", "类型", "有效像素占比"],
                                label="PSD 图层与深度表",
                                interactive=False,
                            )

                st_load_btn.click(
                    ctrl.load_seethrough_preview,
                    inputs=[
                        st_psd_dd,
                        st_upload_psd,
                        st_upload_json,
                        st_trim_cb,
                        st_bg_cb,
                        st_strength_sl,
                        st_shift_sl,
                    ],
                    outputs=[st_webgl_out, st_comp_out, st_layers_df, st_status_md],
                )

                st_run_btn.click(
                    ctrl.run_seethrough_on_anime_poster,
                    inputs=[st_anime_dd, st_anime_upload, st_res_radio, st_strength_sl, st_shift_sl],
                    outputs=[st_webgl_out, st_comp_out, st_layers_df, st_status_md, st_psd_dd],
                )

            # ==================== TAB 4: Dataset Overview ====================
            with gr.Tab("4. 测试集清单与完整性"):
                summary = ctrl.dataset.integrity_summary()
                gr.Markdown(
                    f"- 测试集目录：`{summary['dataset_dir']}`\n"
                    f"- 已发现海报：`{summary['total_discovered']}` 张（有效 `{summary['valid_count']}`，损坏 `{summary['invalid_count']}`，重复哈希 `{len(summary['duplicate_hashes'])}`）\n"
                    f"- 分类分布：`{summary['by_category']}`"
                )
                ds_rows = [
                    [
                        r.asset_id,
                        r.category,
                        r.manifest_meta.get("title_zh", ""),
                        f"{r.width}x{r.height}",
                        r.image_format,
                        r.sha256[:12],
                        r.manifest_meta.get("test_focus", ""),
                    ]
                    for r in ctrl.dataset.records
                ]
                gr.Dataframe(
                    headers=["asset_id", "分类", "片名", "分辨率", "格式", "SHA-256 (前12位)", "测试重点"],
                    value=ds_rows,
                    interactive=False,
                )

            # ==================== LEGACY COMPARISON ====================
            with gr.Tab("6. 旧版全部文字（对照）"):
                gr.Markdown(
                    "### 海报文字专精抠图引擎（Hi-SAM ViT-L 双专家 GPU 推理 + 自适应高清分块 + CJK 兜底 + Big-LaMa 去色溢）\n"
                    "- 专门针对电影**艺术主标题、演员/主创名单、底部高密度演职员表、宣传语与竖排书法**进行像素级 Straight-Alpha 抠图；\n"
                    "- 支持按语义角色分别导出独立透明 PNG（`主标题` / `演员主创` / `演职员表` / `宣传语及其他`）与无损去字底图。"
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=340):
                        typo_poster_dd = gr.Dropdown(
                            label="选择测试集海报（30 张）",
                            choices=all_choices,
                            value=default_aid,
                        )
                        typo_upload = gr.Image(label="或上传任意电影海报", type="filepath", height=160)
                        typo_quality = gr.Radio(
                            label="抠图引擎模式",
                            choices=[
                                ("GPU 旗舰模式 Ultra（Hi-SAM 双专家 + 高清分块 + LaMa 去色溢）", "ultra"),
                                ("GPU 均衡模式 Balanced（最多 6 分块）", "balanced"),
                                ("GPU 极速预览 Fast（全局双专家 ~1.2s）", "fast"),
                                ("V2 基线对照（PaddleOCR + TextStrokeNet）", "legacy_ocr_net"),
                            ],
                            value="ultra",
                        )
                        typo_device = gr.Radio(label="计算设备", choices=["cuda", "auto", "cpu"], value="cuda")
                        typo_backdrop = gr.Radio(
                            label="透明图检查底衬（实时切换）",
                            choices=[
                                "深色透明棋盘格",
                                "纯白底衬（检查黑边/残影）",
                                "纯黑底衬（检查白边/漏色）",
                                "浅色透明棋盘格",
                            ],
                            value="深色透明棋盘格",
                        )
                        with gr.Accordion("高级抠图精修参数", open=False):
                            typo_tile_cb = gr.Checkbox(label="启用自适应高清分块（小字演职员表清晰度倍增）", value=True)
                            typo_decontam_cb = gr.Checkbox(label="启用 Big-LaMa GPU 去色溢 + Voronoi 边缘扩色", value=True)
                            typo_disc_cb = gr.Checkbox(label="启用缺失艺术标题 OCR 二次补识", value=True)
                            typo_grad_sl = gr.Slider(label="RGB Guided 边缘贴合半径", minimum=1, maximum=4, step=1, value=2)
                            typo_lo_sl = gr.Slider(label="去噪截断下限 (low_cut)", minimum=0.08, maximum=0.30, step=0.01, value=0.16)
                            typo_hi_sl = gr.Slider(label="实心饱和上限 (high_cut)", minimum=0.65, maximum=0.92, step=0.01, value=0.80)

                        typo_run_btn = gr.Button("执行 GPU 文字专精抠图", variant="primary")
                        with gr.Row():
                            typo_export_btn = gr.Button("导出全部透明 PNG 分层包 (.zip)")
                            typo_unload_btn = gr.Button("释放 GPU 显存")
                        typo_export_status = gr.Markdown("")
                        typo_export_file = gr.File(label="下载文字透明资源包 (.zip)")

                    with gr.Column(scale=2):
                        typo_summary_md = gr.Markdown("点击左侧 **执行 GPU 文字专精抠图** 查看完整透明文字层与语义角色拆分。")
                        with gr.Row():
                            typo_main_out = gr.Image(label="全部文字抠图（Straight-Alpha 预览）", type="numpy")
                            typo_role_vis_out = gr.Image(label="语义角色识别叠加（红=标题 / 蓝=演员 / 黄=演职员表 / 绿=宣传语）", type="numpy")

                        with gr.Tabs():
                            with gr.Tab("按语义角色分离的透明 PNG 图层"):
                                typo_role_gallery = gr.Gallery(
                                    label="独立语义文字透明层（主标题 / 演员主创 / 演职员表 / 宣传语）",
                                    columns=4,
                                    height=360,
                                    object_fit="contain",
                                )
                            with gr.Tab("四视图完整度与无黑边核查"):
                                with gr.Row():
                                    typo_orig_out = gr.Image(label="原始海报", type="numpy")
                                    typo_white_out = gr.Image(label="纯白底衬（核查黑边/背景残留）", type="numpy")
                                with gr.Row():
                                    typo_black_out = gr.Image(label="纯黑底衬（核查浅色字/白边）", type="numpy")
                                    typo_cleanbg_out = gr.Image(label="去字干净背景（核查是否漏字）", type="numpy")
                            with gr.Tab("结构化文字区域与角色明细"):
                                typo_regions_df = gr.Dataframe(
                                    headers=["ID", "语义角色", "识别文本", "OCR 置信度", "笔画像素", "来源", "坐标 [x0,y0,x1,y1]"],
                                    label="提取文字区域清单",
                                    interactive=False,
                                )

                typo_run_btn.click(
                    ctrl.run_typography_extraction,
                    inputs=[
                        typo_upload,
                        typo_poster_dd,
                        typo_quality,
                        typo_device,
                        typo_backdrop,
                        typo_tile_cb,
                        typo_decontam_cb,
                        typo_disc_cb,
                        typo_grad_sl,
                        typo_lo_sl,
                        typo_hi_sl,
                    ],
                    outputs=[
                        typo_main_out,
                        typo_role_vis_out,
                        typo_role_gallery,
                        typo_orig_out,
                        typo_white_out,
                        typo_black_out,
                        typo_cleanbg_out,
                        typo_regions_df,
                        typo_summary_md,
                    ],
                )
                typo_backdrop.change(
                    ctrl.switch_typography_backdrop,
                    inputs=[typo_backdrop],
                    outputs=[typo_main_out, typo_role_gallery],
                )
                typo_export_btn.click(
                    ctrl.export_typography_zip,
                    inputs=[],
                    outputs=[typo_export_status, typo_export_file],
                )
                typo_unload_btn.click(
                    lambda: (ctrl.typography_engine.unload_gpu_models(), "已卸载 Hi-SAM 与 LaMa 并释放 CUDA 显存。")[1],
                    inputs=[],
                    outputs=[typo_export_status],
                )

    return demo
