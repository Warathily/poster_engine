"""Module 6: Evaluation & A/B/C/D Ablation Benchmark Suite.

Runs the four required experimental groups on representative posters (1 per category) or
the full poster dataset without fabricating any accuracy, timing, or quality numbers:
  A. Depth Anything V2 Small — raw depth (no refinement, no text protection)
  B. Depth Anything V2 Small — depth refinement + OCR text protection
  C. Depth Anything 3 Small — raw depth (no refinement, no text protection)
  D. Depth Anything 3 Small — depth refinement + OCR text protection

Exports per-poster Asset Bundles, side-by-side visual comparison sheets, quantitative
JSON/CSV/Markdown reports, and a structured manual review checklist for human grading.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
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
from poster_engine.io_utils import write_image_rgb, write_json
from poster_engine.pipeline import PosterIntelligencePipeline, PipelineOutput


def build_experiment_configs(
    *,
    device: str = "auto",
    ocr_preset: str = "ppocr_v5_mobile",
    preview_angle_deg: float = 10.0,
) -> dict[str, tuple[str, PipelineConfig]]:
    """Return the four canonical A/B/C/D experiment definitions."""
    raw_post = DepthPostprocessConfig(
        enable_percentile_clip=False,
        enable_edge_aware_smooth=False,
        enable_subject_contour_preserve=False,
        enable_text_protection=False,
        enable_soft_mask_blend=False,
        depth_strength=1.0,
        max_parallax_shift_ratio=0.025,
        enable_auto_flat_fallback=True,
    )
    refined_post = DepthPostprocessConfig(
        enable_percentile_clip=True,
        enable_edge_aware_smooth=True,
        enable_subject_contour_preserve=True,
        enable_text_protection=True,
        text_strategy="local_plane",
        text_plane_percentile=75.0,
        text_foreground_bias=0.04,
        enable_soft_mask_blend=True,
        depth_strength=1.0,
        max_parallax_shift_ratio=0.025,
        enable_auto_flat_fallback=True,
    )
    ocr_cfg = OCRConfig(enabled=True, ocr_preset=ocr_preset)

    return {
        "A_da2_raw": (
            "A. Depth Anything V2 Small (Raw)",
            PipelineConfig(
                depth=DepthConfig(model_key="da2_small", device=device),
                ocr=ocr_cfg,
                postprocess=raw_post,
                parallax=ParallaxConfig(max_shift_ratio=0.025),
                save_multi_angle_preview=True,
                preview_angle_deg=preview_angle_deg,
            ),
        ),
        "B_da2_refined_protected": (
            "B. Depth Anything V2 Small (Refined + Text Protected)",
            PipelineConfig(
                depth=DepthConfig(model_key="da2_small", device=device),
                ocr=ocr_cfg,
                postprocess=refined_post,
                parallax=ParallaxConfig(max_shift_ratio=0.025),
                save_multi_angle_preview=True,
                preview_angle_deg=preview_angle_deg,
            ),
        ),
        "C_da3_raw": (
            "C. Depth Anything 3 Small (Raw)",
            PipelineConfig(
                depth=DepthConfig(model_key="da3_small", device=device),
                ocr=ocr_cfg,
                postprocess=raw_post,
                parallax=ParallaxConfig(max_shift_ratio=0.025),
                save_multi_angle_preview=True,
                preview_angle_deg=preview_angle_deg,
            ),
        ),
        "D_da3_refined_protected": (
            "D. Depth Anything 3 Small (Refined + Text Protected)",
            PipelineConfig(
                depth=DepthConfig(model_key="da3_small", device=device),
                ocr=ocr_cfg,
                postprocess=refined_post,
                parallax=ParallaxConfig(max_shift_ratio=0.025),
                save_multi_angle_preview=True,
                preview_angle_deg=preview_angle_deg,
            ),
        ),
    }


def _fit_panel(img: np.ndarray, target_h: int, label: str) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_h / float(h)
    nw = max(32, int(round(w * scale)))
    resized = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_AREA)
    bar_h = 34
    canvas = np.full((target_h + bar_h, nw, 3), 20, dtype=np.uint8)
    canvas[bar_h:, :, :] = resized
    cv2.putText(
        canvas,
        label,
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_poster_comparison_sheet(
    poster: PosterRecord,
    outputs_by_group: dict[str, PipelineOutput],
    target_h: int = 520,
) -> Optional[np.ndarray]:
    """Create a 2-row comparison sheet: Row 1 = Depth maps (A/B/C/D), Row 2 = Right-angle parallax (A/B/C/D)."""
    order = [k for k in ("A_da2_raw", "B_da2_refined_protected", "C_da3_raw", "D_da3_refined_protected") if k in outputs_by_group]
    if not order:
        return None
    row_depth: list[np.ndarray] = []
    row_par: list[np.ndarray] = []
    short_labels = {
        "A_da2_raw": "A: DA2 Raw",
        "B_da2_refined_protected": "B: DA2 Refined+Text",
        "C_da3_raw": "C: DA3 Raw",
        "D_da3_refined_protected": "D: DA3 Refined+Text",
    }
    first = outputs_by_group[order[0]]
    row_depth.append(_fit_panel(first.image_rgb, target_h, f"Original ({poster.asset_id})"))
    row_par.append(_fit_panel(first.ocr_result.visualization, target_h, f"OCR ({first.ocr_result.detected_boxes} boxes)"))

    for k in order:
        out = outputs_by_group[k]
        lbl = short_labels.get(k, k)
        row_depth.append(_fit_panel(out.refinement_result.refined_visualization(), target_h, f"{lbl} Depth"))
        par_right = out.parallax_views.get("right")
        par_img = par_right if par_right is not None else next(iter(out.parallax_views.values()))
        row_par.append(_fit_panel(par_img, target_h, f"{lbl} Parallax (+10 deg)"))

    # Normalize widths across rows
    r1 = np.concatenate(row_depth, axis=1)
    r2 = np.concatenate(row_par, axis=1)
    max_w = max(r1.shape[1], r2.shape[1])
    if r1.shape[1] < max_w:
        pad = np.full((r1.shape[0], max_w - r1.shape[1], 3), 20, dtype=np.uint8)
        r1 = np.concatenate([r1, pad], axis=1)
    if r2.shape[1] < max_w:
        pad = np.full((r2.shape[0], max_w - r2.shape[1], 3), 20, dtype=np.uint8)
        r2 = np.concatenate([r2, pad], axis=1)
    return np.concatenate([r1, r2], axis=0)


def run_evaluation_suite(
    dataset: PosterDataset,
    posters: list[PosterRecord],
    *,
    output_dir: Optional[Path] = None,
    device: str = "auto",
    ocr_preset: str = "ppocr_v5_mobile",
    preview_angle_deg: float = 10.0,
) -> dict[str, Any]:
    """Execute groups A, B, C, D grouped by model to avoid repeated GPU reloads."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir = Path(output_dir) if output_dir else (default_outputs_root() / "evaluations" / f"eval_{ts}")
    eval_dir.mkdir(parents=True, exist_ok=True)
    bundles_root = eval_dir / "bundles"
    sheets_root = eval_dir / "comparison_sheets"
    sheets_root.mkdir(parents=True, exist_ok=True)

    experiments = build_experiment_configs(
        device=device,
        ocr_preset=ocr_preset,
        preview_angle_deg=preview_angle_deg,
    )

    pipe = PosterIntelligencePipeline()
    records: list[dict[str, Any]] = []
    outputs_by_poster: dict[str, dict[str, PipelineOutput]] = {p.asset_id: {} for p in posters}

    t_suite = time.perf_counter()
    # Run DA2 groups (A, B) first, then switch GPU model once for DA3 groups (C, D)
    for group_key, (group_label, cfg) in experiments.items():
        print(f"\n=== Running {group_label} on {len(posters)} posters ===", flush=True)
        for idx, poster in enumerate(posters, start=1):
            bundle_dir = bundles_root / poster.asset_id / group_key
            try:
                out = pipe.process_poster(
                    poster,
                    cfg,
                    export_dir=bundle_dir,
                    use_cache=True,
                    preview_max_dim=900,
                )
                outputs_by_poster[poster.asset_id][group_key] = out
                diag = out.refinement_result.diagnostics
                tb = diag.get("text_stats_before", {})
                ta = diag.get("text_stats_after", {})
                rec = {
                    "group": group_key,
                    "group_label": group_label,
                    "asset_id": poster.asset_id,
                    "category": poster.category,
                    "title_zh": poster.manifest_meta.get("title_zh", ""),
                    "test_focus": poster.manifest_meta.get("test_focus", ""),
                    "resolution": f"{poster.width}x{poster.height}",
                    "model_key": out.depth_result.model_key,
                    "device_used": out.depth_result.device_used,
                    "status": "ok",
                    "depth_infer_ms": round(out.depth_result.inference_time_ms, 2),
                    "peak_vram_mb": round(out.depth_result.peak_vram_mb, 2),
                    "ocr_infer_ms": round(out.ocr_result.inference_time_ms, 2),
                    "refinement_ms": out.processing_report["timings_ms"]["refinement_ms"],
                    "parallax_render_ms": out.processing_report["timings_ms"]["parallax_render_ms"],
                    "detected_boxes": out.ocr_result.detected_boxes,
                    "recognized_boxes": out.ocr_result.recognized_boxes,
                    "recognition_failed_boxes": out.ocr_result.recognition_failed_boxes,
                    "text_coverage_ratio": round(out.ocr_result.text_coverage_ratio, 4),
                    "text_depth_std_before": tb.get("mean_component_depth_std", 0.0),
                    "text_depth_std_after": ta.get("mean_component_depth_std", 0.0),
                    "text_depth_std_reduction_pct": diag.get("text_depth_std_reduction_pct", 0.0),
                    "fallback_to_flat": out.refinement_result.fallback_to_flat,
                    "fallback_reason": out.refinement_result.fallback_reason or "",
                    "warnings": "; ".join(out.processing_report["warnings"]),
                    "bundle_dir": str(bundle_dir),
                    "error": "",
                    "manual_review_text_integrity": "PENDING_HUMAN_REVIEW",
                    "manual_review_edge_quality": "PENDING_HUMAN_REVIEW",
                    "manual_review_notes": "",
                }
                print(
                    f"  [{idx}/{len(posters)}] {poster.asset_id} OK | "
                    f"depth={rec['depth_infer_ms']}ms vram={rec['peak_vram_mb']}MB | "
                    f"ocr={rec['detected_boxes']}box({rec['recognition_failed_boxes']}rec_fail) | "
                    f"text_std: {rec['text_depth_std_before']:.4f}->{rec['text_depth_std_after']:.4f} "
                    f"(-{rec['text_depth_std_reduction_pct']}%)",
                    flush=True,
                )
            except Exception as exc:
                rec = {
                    "group": group_key,
                    "group_label": group_label,
                    "asset_id": poster.asset_id,
                    "category": poster.category,
                    "title_zh": poster.manifest_meta.get("title_zh", ""),
                    "test_focus": poster.manifest_meta.get("test_focus", ""),
                    "resolution": f"{poster.width}x{poster.height}",
                    "model_key": cfg.depth.model_key,
                    "device_used": cfg.depth.device,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  [{idx}/{len(posters)}] {poster.asset_id} FAIL: {exc}", flush=True)
            records.append(rec)

    pipe.unload_models()

    # Build per-poster side-by-side comparison sheets (A/B/C/D)
    comparison_sheets: dict[str, str] = {}
    for poster in posters:
        sheet = build_poster_comparison_sheet(poster, outputs_by_poster[poster.asset_id])
        if sheet is not None:
            sp = write_image_rgb(sheets_root / f"{poster.asset_id}_ABCD_compare.png", sheet)
            comparison_sheets[poster.asset_id] = str(sp)

    total_sec = round(time.perf_counter() - t_suite, 2)

    # Aggregate real per-group statistics (never fabricated)
    group_summaries: dict[str, Any] = {}
    for group_key in experiments:
        rows = [r for r in records if r["group"] == group_key]
        ok_rows = [r for r in rows if r["status"] == "ok"]
        fail_rows = [r for r in rows if r["status"] != "ok"]
        group_summaries[group_key] = {
            "total": len(rows),
            "succeeded": len(ok_rows),
            "failed": len(fail_rows),
            "avg_depth_infer_ms": round(float(np.mean([r["depth_infer_ms"] for r in ok_rows])), 2) if ok_rows else None,
            "max_peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in ok_rows])), 2) if ok_rows else None,
            "avg_text_depth_std_after": round(float(np.mean([r["text_depth_std_after"] for r in ok_rows])), 5) if ok_rows else None,
            "avg_text_std_reduction_pct": round(float(np.mean([r["text_depth_std_reduction_pct"] for r in ok_rows])), 2) if ok_rows else None,
            "flat_fallback_count": sum(1 for r in ok_rows if r.get("fallback_to_flat")),
        }

    summary = {
        "eval_dir": str(eval_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset_integrity": dataset.integrity_summary(),
        "evaluated_posters": [p.asset_id for p in posters],
        "total_wall_time_sec": total_sec,
        "group_summaries": group_summaries,
        "comparison_sheets": comparison_sheets,
        "records": records,
    }

    write_json(eval_dir / "evaluation_report.json", summary)

    # Write CSV for spreadsheet & manual grading
    all_fields = list(dict.fromkeys(k for r in records for k in r))
    csv_path = eval_dir / "evaluation_report.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(records)

    # Write Markdown report
    md = _format_markdown_report(summary)
    (eval_dir / "evaluation_report.md").write_text(md, encoding="utf-8")

    return summary


def _format_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Poster Intelligence Engine — 四组对照评测报告（A / B / C / D）",
        "",
        f"- 评测时间：`{summary['created_at']}`",
        f"- 评测目录：`{summary['eval_dir']}`",
        f"- 评测海报数量：`{len(summary['evaluated_posters'])}`（{', '.join(summary['evaluated_posters'])}）",
        f"- 总墙钟耗时：`{summary['total_wall_time_sec']} s`",
        "",
        "## 1. 分组汇总（实测统计）",
        "",
        "| 实验组 | 成功/总数 | 平均深度推理 (ms) | 峰值显存 (MB) | 文字区校正后深度标准差 | 文字区深度离散度降幅 | 平面降级次数 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g, s in summary["group_summaries"].items():
        lines.append(
            f"| `{g}` | {s['succeeded']}/{s['total']} | {s['avg_depth_infer_ms']} | "
            f"{s['max_peak_vram_mb']} | {s['avg_text_depth_std_after']} | "
            f"{s['avg_text_std_reduction_pct']}% | {s['flat_fallback_count']} |"
        )

    lines += [
        "",
        "## 2. 逐海报对照记录",
        "",
        "| 海报 | 分类 | 实验组 | 状态 | 深度耗时(ms) | 峰值显存(MB) | OCR检出/识别失败 | 文字覆盖率 | 文字深度Std(前→后) | 降级 | 人工评测 |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for r in summary["records"]:
        if r["status"] != "ok":
            lines.append(
                f"| `{r['asset_id']}` | `{r['category']}` | `{r['group']}` | FAIL | - | - | - | - | - | - | `{r.get('error','')}` |"
            )
        else:
            lines.append(
                f"| `{r['asset_id']}` {r.get('title_zh','')} | `{r['category']}` | `{r['group']}` | OK | "
                f"{r['depth_infer_ms']} | {r['peak_vram_mb']} | "
                f"{r['detected_boxes']}/{r['recognition_failed_boxes']} | "
                f"{r['text_coverage_ratio']*100:.1f}% | "
                f"{r['text_depth_std_before']:.4f}→{r['text_depth_std_after']:.4f} (-{r['text_depth_std_reduction_pct']}%) | "
                f"{'YES' if r['fallback_to_flat'] else 'NO'} | {r['manual_review_text_integrity']} |"
            )

    lines += [
        "",
        "## 3. 多模型与策略对比拼接图",
        "",
    ]
    for aid, sp in summary["comparison_sheets"].items():
        lines.append(f"- `{aid}`: `{sp}`")

    lines += [
        "",
        "> 说明：本报告全部耗时、显存、OCR 检出数及文字区深度标准差均为真实运行实测值；人工视觉质量评分（文字完整性、主体边缘质量、视差舒适度）保留为 `PENDING_HUMAN_REVIEW`，供结合对比图与 Poster Lab 交互核查后填写。",
        "",
    ]
    return "\n".join(lines)
