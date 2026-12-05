"""Phase 5B: Full 30-Poster Stage-Batched GPU V2 Regression Benchmark.

Compares under identical input, viewing angle (yaw=+10 deg), and max_shift_ratio=0.025:
  - Mode A: legacy_3layer      (V1 baseline on raw poster)
  - Mode B: text_first_3layer  (V2 Phase 2 text-first separation -> clean depth & BiRefNet)
  - Mode C: ldi_depth_layers   (V2 Phase 3/4 LDI + SLIDE adaptive strata & narrow-band inpaint)
  - Mode D: qwen_image_layered (hardware-guarded feasibility audit)

Outputs:
  outputs/evaluations/v2_regression_30/
    - v2_regression_report.json
    - v2_regression_table.csv
    - v2_regression_report.md
    - overview_sheet_01.png .. overview_sheet_03.png
"""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poster_engine.config import DepthConfig, DepthPostprocessConfig, OCRConfig
from poster_engine.dataset import PosterDataset
from poster_engine.depth import DepthModelManager
from poster_engine.io_utils import read_image_rgb, write_image_rgb, write_json
from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view
from poster_engine.layers import (
    BiRefNetSubjectSegmenter,
    LDIDepthLayeredReconstructor,
    NeuralTextStrokeMatter,
    PosterBackgroundInpainter,
    PosterMultiLayerReconstructor,
    QwenImageLayeredAdapter,
    evaluate_zero_parallax_recomposition,
    select_render_mode,
    separate_text_first,
)
from poster_engine.ocr import PosterOCREngine
from poster_engine.postprocess import refine_poster_depth


def _make_tile(img: np.ndarray, title: str, target_h: int = 340) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_h / float(h)
    nw = max(32, int(round(w * scale)))
    resized = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_AREA)
    bar_h = 26
    canvas = np.full((target_h + bar_h, nw, 3), 18, dtype=np.uint8)
    canvas[bar_h:, :, :] = resized
    cv2.putText(
        canvas,
        title[:44],
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 242, 252),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _hstack(tiles: list[np.ndarray], pad: int = 6) -> np.ndarray:
    max_h = max(t.shape[0] for t in tiles)
    out = []
    for i, t in enumerate(tiles):
        if t.shape[0] < max_h:
            p = np.full((max_h, t.shape[1], 3), 14, dtype=np.uint8)
            p[: t.shape[0], :, :] = t
            t = p
        out.append(t)
        if i < len(tiles) - 1:
            out.append(np.full((max_h, pad, 3), 10, dtype=np.uint8))
    return np.concatenate(out, axis=1)


def _vstack(rows: list[np.ndarray], pad: int = 8) -> np.ndarray:
    max_w = max(r.shape[1] for r in rows)
    out = []
    for i, r in enumerate(rows):
        if r.shape[1] < max_w:
            p = np.full((r.shape[0], max_w, 3), 14, dtype=np.uint8)
            p[:, : r.shape[1], :] = r
            r = p
        out.append(r)
        if i < len(rows) - 1:
            out.append(np.full((pad, max_w, 3), 10, dtype=np.uint8))
    return np.concatenate(out, axis=0)


def main() -> None:
    t_all = time.perf_counter()
    out_dir = ROOT / "outputs" / "evaluations" / "v2_regression_30"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Qwen hardware audit
    qwen_report = QwenImageLayeredAdapter().check_hardware_support()
    print("[Stage 0] Qwen-Image-Layered:", qwen_report.status, "|", qwen_report.reason)

    ds = PosterDataset()
    posters = [p for p in ds if p.valid]
    n = len(posters)
    print(f"[Dataset] Loaded {n} valid posters.")

    images: dict[str, np.ndarray] = {}
    for p in posters:
        images[p.asset_id] = read_image_rgb(p.path)

    # Stage 1: OCR (CPU PaddleOCR, updated title_rescue)
    print("\n[Stage 1/5] Running PaddleOCR + updated title_rescue on all 30 posters...")
    ocr_engine = PosterOCREngine()
    ocr_cfg = OCRConfig()
    ocr_results: dict[str, Any] = {}
    for i, p in enumerate(posters, 1):
        res = ocr_engine.analyze(images[p.asset_id], ocr_cfg)
        ocr_results[p.asset_id] = res
        rescued = sum(1 for b in res.boxes if b.get("failure_stage") == "rescued_spaced_title")
        print(
            f"  OCR [{i:02d}/{n}] {p.asset_id}: boxes={res.detected_boxes} "
            f"(rec={res.recognized_boxes}, rescued={rescued}) {res.inference_time_ms:.0f}ms"
        )
    del ocr_engine
    gc.collect()

    # Stage 2: Text-First Separation (GPU TextStrokeNet + Big-LaMa loaded ONCE)
    print("\n[Stage 2/5] Running Phase 2 Text-First Separation (GPU batched)...")
    shared_text_matter = NeuralTextStrokeMatter(device="auto", auto_unload=False)
    shared_inpainter = PosterBackgroundInpainter(backend="lama", device="auto", auto_unload=False)
    text_seps: dict[str, Any] = {}
    sep_times: dict[str, float] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, p in enumerate(posters, 1):
        t0 = time.perf_counter()
        sep = separate_text_first(
            images[p.asset_id],
            ocr_results[p.asset_id].boxes,
            inpaint_backend="lama",
            device="auto",
            shared_inpainter=shared_inpainter,
            shared_text_matter=shared_text_matter,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        text_seps[p.asset_id] = sep
        sep_times[p.asset_id] = ms
        print(
            f"  TextSep [{i:02d}/{n}] {p.asset_id}: {ms:.0f}ms | "
            f"ocr={sep.metadata.get('ocr_region_coverage', 0):.3f}, "
            f"rem={sep.metadata.get('text_removal_coverage', 0):.3f}, "
            f"non_mask_diff={sep.metadata.get('inpaint_meta', {}).get('non_mask_max_diff', 0)}"
        )
    vram_stage2 = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    shared_inpainter.unload()
    shared_text_matter.unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 3: Depth Anything V2 Small (GPU loaded ONCE for both raw & text-free scenes)
    print("\n[Stage 3/5] Running Depth Anything V2 Small on raw & text-free scenes (GPU batched)...")
    depth_mgr = DepthModelManager()
    depth_cfg = DepthConfig(model_key="da2_small", device="auto")
    raw_refs: dict[str, Any] = {}
    tf_refs: dict[str, Any] = {}
    depth_times_ms: dict[str, float] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, p in enumerate(posters, 1):
        aid = p.asset_id
        img = images[aid]
        ocr_r = ocr_results[aid]
        d_raw = depth_mgr.predict(img, depth_cfg)
        raw_refs[aid] = refine_poster_depth(
            d_raw.raw_depth,
            d_raw.near_is_larger,
            img,
            DepthPostprocessConfig(enable_text_protection=True),
            text_mask_hard=ocr_r.hard_mask,
            text_mask_soft=ocr_r.soft_mask,
        )
        tfs = text_seps[aid].text_free_scene_rgb
        d_tf = depth_mgr.predict(tfs, depth_cfg)
        tf_refs[aid] = refine_poster_depth(
            d_tf.raw_depth,
            d_tf.near_is_larger,
            tfs,
            DepthPostprocessConfig(enable_text_protection=False),
        )
        depth_times_ms[aid] = d_tf.inference_time_ms
        if i % 10 == 0 or i == n:
            print(f"  Depth [{i:02d}/{n}] completed (last={aid}, {d_tf.inference_time_ms:.1f}ms)")
    vram_stage3 = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    depth_mgr.unload_all()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 4: BiRefNet-lite (GPU loaded ONCE for both raw & text-free scenes)
    print("\n[Stage 4/5] Running BiRefNet-lite on raw & text-free scenes (GPU batched)...")
    seg = BiRefNetSubjectSegmenter(device="auto", auto_unload=False)
    raw_subjs: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    tf_subjs: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, p in enumerate(posters, 1):
        aid = p.asset_id
        raw_subjs[aid] = seg.predict_alpha(images[aid], raw_refs[aid].refined_closeness)
        tf_subjs[aid] = seg.predict_alpha(text_seps[aid].text_free_scene_rgb, tf_refs[aid].refined_closeness)
        if i % 10 == 0 or i == n:
            print(f"  BiRefNet [{i:02d}/{n}] completed (last={aid})")
    vram_stage4 = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    seg.unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 5: Build all 3 stacks + Zero-Parallax Diagnostics + +10 deg Parallax Renders (GPU LaMa ONCE)
    print("\n[Stage 5/5] Building Legacy / Text-First 3L / LDI stacks & evaluating all 30 posters...")
    reconstructor = PosterMultiLayerReconstructor(use_neural_text_matter=True)
    ldi_reconstructor = LDIDepthLayeredReconstructor(use_neural_text_matter=True)
    shared_text_matter = NeuralTextStrokeMatter(device="auto", auto_unload=False)
    shared_inpainter = PosterBackgroundInpainter(backend="lama", device="auto", auto_unload=False)

    records: list[dict[str, Any]] = []
    sheet_rows: list[np.ndarray] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for i, p in enumerate(posters, 1):
        aid = p.asset_id
        img = images[aid]
        ocr_r = ocr_results[aid]
        tsep = text_seps[aid]

        # A. Legacy 3-Layer
        t0 = time.perf_counter()
        leg_stack = reconstructor.build_3layer_stack(
            img,
            raw_refs[aid].refined_closeness,
            ocr_r.boxes,
            precomputed_subject_alpha=raw_subjs[aid][0],
            precomputed_subject_meta=raw_subjs[aid][1],
            shared_inpainter=shared_inpainter,
            shared_text_matter=shared_text_matter,
        )
        leg_ms = (time.perf_counter() - t0) * 1000.0
        leg_diag = evaluate_zero_parallax_recomposition(
            img,
            leg_stack,
            ocr_region_mask=tsep.ocr_region_mask,
            text_alpha_mask=tsep.text_alpha_mask,
        )

        # B. Text-First 3-Layer
        t0 = time.perf_counter()
        tf3_stack = reconstructor.build_text_first_3layer_stack(
            img,
            tf_refs[aid].refined_closeness,
            ocr_r.boxes,
            text_sep=tsep,
            precomputed_subject_alpha=tf_subjs[aid][0],
            precomputed_subject_meta=tf_subjs[aid][1],
            shared_inpainter=shared_inpainter,
            shared_text_matter=shared_text_matter,
        )
        tf3_ms = (time.perf_counter() - t0) * 1000.0
        tf3_diag = evaluate_zero_parallax_recomposition(
            img,
            tf3_stack,
            ocr_region_mask=tsep.ocr_region_mask,
            text_alpha_mask=tsep.text_alpha_mask,
            text_removal_mask=tsep.text_removal_mask,
            text_free_scene_rgb=tsep.text_free_scene_rgb,
        )

        # C. LDI Depth-Aware Stratified
        t0 = time.perf_counter()
        ldi_stack = ldi_reconstructor.build_ldi_stack(
            img,
            tf_refs[aid].refined_closeness,
            ocr_r.boxes,
            text_sep=tsep,
            max_shift_ratio=0.025,
            shared_inpainter=shared_inpainter,
            shared_text_matter=shared_text_matter,
        )
        ldi_ms = (time.perf_counter() - t0) * 1000.0
        ldi_diag = evaluate_zero_parallax_recomposition(
            img,
            ldi_stack,
            ocr_region_mask=tsep.ocr_region_mask,
            text_alpha_mask=tsep.text_alpha_mask,
            text_removal_mask=tsep.text_removal_mask,
            text_free_scene_rgb=tsep.text_free_scene_rgb,
        )

        biref_valid = tf3_stack.metadata.get("subject_meta", {}).get("birefnet_rejected_reason") is None
        biref_cov = float(np.mean(tf_subjs[aid][0] > 0.45))
        decision = select_render_mode(
            "auto",
            depth_closeness=tf_refs[aid].refined_closeness,
            fallback_to_flat=tf_refs[aid].fallback_to_flat,
            ldi_diag=ldi_diag.metrics,
            ldi_spatial_layers=int(ldi_stack.metadata.get("spatial_layer_count", 1)),
            birefnet_valid=biref_valid,
            birefnet_coverage=biref_cov,
            has_text=tsep.has_text,
        )

        # Render identical +10 deg parallax snapshots for overview visual inspection
        p_leg = render_multilayer_parallax_view(leg_stack, yaw_deg=10.0, max_shift_ratio=0.025, preview_max_dim=480)
        p_tf3 = render_multilayer_parallax_view(tf3_stack, yaw_deg=10.0, max_shift_ratio=0.025, preview_max_dim=480)
        p_ldi = render_multilayer_parallax_view(ldi_stack, yaw_deg=10.0, max_shift_ratio=0.025, preview_max_dim=480)

        lm = leg_diag.metrics
        tm = tf3_diag.metrics
        dm = ldi_diag.metrics

        row_tile = _hstack(
            [
                _make_tile(img, f"{aid} ({p.category})"),
                _make_tile(tsep.text_free_scene_rgb, f"TextFree (diff={tsep.metadata.get('inpaint_meta',{}).get('non_mask_max_diff',0)})"),
                _make_tile(p_leg, f"Leg +10d PSNR={lm['psnr_db']} L={lm['layer_count']}"),
                _make_tile(p_tf3, f"TF3 +10d PSNR={tm['psnr_db']} L={tm['layer_count']}"),
                _make_tile(p_ldi, f"LDI +10d PSNR={dm['psnr_db']} L={dm['layer_count']} [{decision.selected_mode[:3]}]"),
                _make_tile(ldi_diag.error_heatmap_rgb, f"LDI 5xErr MAE={dm['mae']} SSIM={dm['ssim']}"),
            ]
        )
        sheet_rows.append(row_tile)

        rec = {
            "asset_id": aid,
            "category": p.category,
            "width": p.width,
            "height": p.height,
            "ocr_boxes": ocr_r.detected_boxes,
            "ocr_recognized": ocr_r.recognized_boxes,
            "ocr_rescued": sum(1 for b in ocr_r.boxes if b.get("failure_stage") == "rescued_spaced_title"),
            "text_sep_ms": round(sep_times[aid], 1),
            "depth_ms": round(depth_times_ms[aid], 1),
            "auto_selected_mode": decision.selected_mode,
            "auto_reason": decision.reason,
            # Legacy 3-Layer
            "leg_psnr": lm["psnr_db"],
            "leg_ssim": lm["ssim"],
            "leg_mae": lm["mae"],
            "leg_txt_mae": lm["text_region_mae"],
            "leg_stroke_mae": lm["text_stroke_mae"],
            "leg_nontxt_mae": lm["non_text_mae"],
            "leg_layers": lm["layer_count"],
            "leg_inpaint_ratio": round(float(leg_stack.metadata.get("inpaint_meta", {}).get("hole_ratio", 0.0) or 0.0), 4),
            "leg_ms": round(leg_ms, 1),
            # Text-First 3-Layer
            "tf3_psnr": tm["psnr_db"],
            "tf3_ssim": tm["ssim"],
            "tf3_mae": tm["mae"],
            "tf3_txt_mae": tm["text_region_mae"],
            "tf3_stroke_mae": tm["text_stroke_mae"],
            "tf3_nontxt_mae": tm["non_text_mae"],
            "tf3_layers": tm["layer_count"],
            "tf3_inpaint_ratio": round(float(tf3_stack.metadata.get("inpaint_hole_ratio", 0.0) or 0.0), 4),
            "tf3_non_mask_diff": tm["non_mask_max_diff"],
            "tf3_ms": round(tf3_ms, 1),
            # LDI Depth-Aware
            "ldi_psnr": dm["psnr_db"],
            "ldi_ssim": dm["ssim"],
            "ldi_mae": dm["mae"],
            "ldi_txt_mae": dm["text_region_mae"],
            "ldi_stroke_mae": dm["text_stroke_mae"],
            "ldi_nontxt_mae": dm["non_text_mae"],
            "ldi_layers": dm["layer_count"],
            "ldi_spatial_layers": int(ldi_stack.metadata.get("spatial_layer_count", 1)),
            "ldi_inpaint_ratio": round(float(ldi_stack.metadata.get("inpaint_hole_ratio", 0.0) or 0.0), 4),
            "ldi_non_mask_diff": dm["non_mask_max_diff"],
            "ldi_ms": round(ldi_ms, 1),
        }
        records.append(rec)
        print(
            f"  [{i:02d}/{n}] {aid:24s} | PSNR Leg={lm['psnr_db']:5.2f} -> TF3={tm['psnr_db']:5.2f} -> LDI={dm['psnr_db']:5.2f} | "
            f"SSIM Leg={lm['ssim']:.4f} -> TF3={tm['ssim']:.4f} -> LDI={dm['ssim']:.4f} | "
            f"LDI_L={dm['layer_count']} Auto={decision.selected_mode}"
        )

    vram_stage5 = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    shared_inpainter.unload()
    shared_text_matter.unload()

    # Save 3 visual overview sheets (10 posters each)
    for s_idx in range(0, len(sheet_rows), 10):
        chunk = sheet_rows[s_idx : s_idx + 10]
        sheet_num = (s_idx // 10) + 1
        write_image_rgb(out_dir / f"overview_sheet_{sheet_num:02d}.png", _vstack(chunk))

    # Aggregate statistics
    def _avg(key: str) -> float:
        return round(float(np.mean([r[key] for r in records])), 4)

    mode_counts: dict[str, int] = {}
    for r in records:
        m = r["auto_selected_mode"]
        mode_counts[m] = mode_counts.get(m, 0) + 1

    peak_vram_overall = round(max(vram_stage2, vram_stage3, vram_stage4, vram_stage5), 1)
    total_sec = round(time.perf_counter() - t_all, 1)

    summary = {
        "poster_count": n,
        "total_wall_seconds": total_sec,
        "peak_vram_mb_by_stage": {
            "stage2_text_first": round(vram_stage2, 1),
            "stage3_depth_da2": round(vram_stage3, 1),
            "stage4_birefnet": round(vram_stage4, 1),
            "stage5_reconstruct": round(vram_stage5, 1),
            "overall_peak_vram_mb": peak_vram_overall,
        },
        "qwen_image_layered": qwen_report.to_dict(),
        "auto_mode_distribution": mode_counts,
        "averages": {
            "legacy_3layer": {
                "psnr_db": _avg("leg_psnr"),
                "ssim": _avg("leg_ssim"),
                "mae": _avg("leg_mae"),
                "text_region_mae": _avg("leg_txt_mae"),
                "text_stroke_mae": _avg("leg_stroke_mae"),
                "non_text_mae": _avg("leg_nontxt_mae"),
                "inpaint_ratio": _avg("leg_inpaint_ratio"),
                "avg_layers": _avg("leg_layers"),
                "avg_build_ms": _avg("leg_ms"),
            },
            "text_first_3layer": {
                "psnr_db": _avg("tf3_psnr"),
                "ssim": _avg("tf3_ssim"),
                "mae": _avg("tf3_mae"),
                "text_region_mae": _avg("tf3_txt_mae"),
                "text_stroke_mae": _avg("tf3_stroke_mae"),
                "non_text_mae": _avg("tf3_nontxt_mae"),
                "inpaint_ratio": _avg("tf3_inpaint_ratio"),
                "avg_layers": _avg("tf3_layers"),
                "avg_build_ms": _avg("tf3_ms"),
                "non_mask_immutable_count": sum(1 for r in records if r["tf3_non_mask_diff"] == 0),
            },
            "ldi_depth_layers": {
                "psnr_db": _avg("ldi_psnr"),
                "ssim": _avg("ldi_ssim"),
                "mae": _avg("ldi_mae"),
                "text_region_mae": _avg("ldi_txt_mae"),
                "text_stroke_mae": _avg("ldi_stroke_mae"),
                "non_text_mae": _avg("ldi_nontxt_mae"),
                "inpaint_ratio": _avg("ldi_inpaint_ratio"),
                "avg_layers": _avg("ldi_layers"),
                "avg_spatial_layers": _avg("ldi_spatial_layers"),
                "avg_build_ms": _avg("ldi_ms"),
                "non_mask_immutable_count": sum(1 for r in records if r["ldi_non_mask_diff"] == 0),
            },
        },
        "per_poster": records,
    }

    write_json(out_dir / "v2_regression_report.json", summary)

    csv_path = out_dir / "v2_regression_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Markdown report
    av_l = summary["averages"]["legacy_3layer"]
    av_t = summary["averages"]["text_first_3layer"]
    av_d = summary["averages"]["ldi_depth_layers"]
    md_lines = [
        "# 海报自动解析引擎 V2 — 30 张海报全量回归评测报告",
        "",
        f"- **测试样本**：{n} 张海报（相同输入、相同视角 `yaw=+10°`、相同 `max_shift_ratio=0.025`）",
        f"- **总耗时**：{total_sec} s | **全程峰值显存**：{peak_vram_overall} MiB（RTX 3060 6 GB）",
        f"- **Qwen-Image-Layered 状态**：`{qwen_report.status}` — {qwen_report.reason}",
        f"- **Auto 模式分布**：`{json.dumps(mode_counts, ensure_ascii=False)}`",
        "",
        "## 总体指标对比（30 张均值）",
        "",
        "| 方案 | 零视差 PSNR (dB) ↑ | SSIM ↑ | 全局 MAE ↓ | 文字区域 MAE ↓ | 文字笔画 MAE ↓ | 非文字 MAE ↓ | 修复面积占比 | 平均图层数 | 非遮罩零篡改 | 平均构层耗时 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 原始三层 (`legacy_3layer`) | {av_l['psnr_db']:.2f} | {av_l['ssim']:.4f} | {av_l['mae']:.3f} | {av_l['text_region_mae']:.3f} | {av_l['text_stroke_mae']:.3f} | {av_l['non_text_mae']:.3f} | {av_l['inpaint_ratio']*100:.1f}% | {av_l['avg_layers']:.2f} | N/A | {av_l['avg_build_ms']:.1f} |",
        f"| 文字优先三层 (`text_first_3layer`) | {av_t['psnr_db']:.2f} | {av_t['ssim']:.4f} | {av_t['mae']:.3f} | {av_t['text_region_mae']:.3f} | {av_t['text_stroke_mae']:.3f} | {av_t['non_text_mae']:.3f} | {av_t['inpaint_ratio']*100:.1f}% | {av_t['avg_layers']:.2f} | {av_t['non_mask_immutable_count']}/{n} | {av_t['avg_build_ms']:.1f} |",
        f"| LDI 深度感知分层 (`ldi_depth_layers`) | {av_d['psnr_db']:.2f} | {av_d['ssim']:.4f} | {av_d['mae']:.3f} | {av_d['text_region_mae']:.3f} | {av_d['text_stroke_mae']:.3f} | {av_d['non_text_mae']:.3f} | {av_d['inpaint_ratio']*100:.1f}% | {av_d['avg_layers']:.2f} | {av_d['non_mask_immutable_count']}/{n} | {av_d['avg_build_ms']:.1f} |",
        f"| Qwen-Image-Layered | 未运行 (`{qwen_report.status}`) | — | — | — | — | — | — | — | — | — |",
        "",
        "## 逐张海报明细",
        "",
        "| Asset ID | 类别 | Leg PSNR | TF3 PSNR | LDI PSNR | Leg SSIM | TF3 SSIM | LDI SSIM | Leg MAE | TF3 MAE | LDI MAE | LDI 层数 | Auto 推荐 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        md_lines.append(
            f"| `{r['asset_id']}` | {r['category']} | {r['leg_psnr']:.2f} | {r['tf3_psnr']:.2f} | {r['ldi_psnr']:.2f} | "
            f"{r['leg_ssim']:.4f} | {r['tf3_ssim']:.4f} | {r['ldi_ssim']:.4f} | "
            f"{r['leg_mae']:.3f} | {r['tf3_mae']:.3f} | {r['ldi_mae']:.3f} | {r['ldi_layers']} | `{r['auto_selected_mode']}` |"
        )

    (out_dir / "v2_regression_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n=== DONE! Summary ===")
    print(json.dumps(summary["averages"], indent=2, ensure_ascii=False))
    print("Peak VRAM:", summary["peak_vram_mb_by_stage"])
    print("Auto Mode Distribution:", mode_counts)


if __name__ == "__main__":
    main()
