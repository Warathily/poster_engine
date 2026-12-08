"""Full 30-Poster GPU Typography Matting Engine Benchmark & Production Asset Export.

Evaluates the dedicated GPU Poster Typography Matting Engine (`ultra`: Hi-SAM ViT-L
Dual-Specialist TextSeg + HierText Global & Adaptive High-Res Tiles + CJK Safety-Net +
RGB Guided Edge Refinement + Big-LaMa GPU Color Decontamination + Semantic Role Classifier)
directly against the V2 baseline (`legacy_ocr_net`: PaddleOCR + TextStrokeNet) across all
30 posters in `poster_dataset_download_kit/dataset/`.

Outputs:
  - Per-poster production RGBA bundles under `outputs/typography_engine_30/<asset_id>/`
  - 3 high-res 10-row comparison contact sheets (`overview_sheet_01..03.png`)
  - Quantitative reports (`typography_benchmark_report.md`, `.csv`, `.json`)
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from poster_engine.config import OCRConfig, default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb, write_image_rgb, write_json
from poster_engine.ocr import PosterOCREngine
from poster_engine.typography import (
    PosterTypographyEngine,
    TypographyConfig,
    composite_rgba_on_backdrop,
)


def _label_tile(img: np.ndarray, title: str, color: tuple[int, int, int] = (240, 245, 255)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (16, 18, 24), -1)
    cv2.putText(out, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def _build_comparison_row(
    asset_id: str,
    category: str,
    orig_rgb: np.ndarray,
    legacy_rgba: np.ndarray,
    gpu_rgba: np.ndarray,
    role_vis: np.ndarray,
    clean_bg: np.ndarray,
    legacy_m: dict[str, Any],
    gpu_m: dict[str, Any],
    tile_h: int = 340,
) -> np.ndarray:
    h, w = orig_rgb.shape[:2]
    tw = max(160, min(320, int(round(w * (tile_h / float(h))))))
    rz = lambda im: cv2.resize(im, (tw, tile_h), interpolation=cv2.INTER_AREA)

    c1 = _label_tile(rz(orig_rgb), f"{asset_id} ({w}x{h})")
    c2 = _label_tile(
        rz(composite_rgba_on_backdrop(legacy_rgba, "checker_dark")),
        f"V2 Base cov={legacy_m['stroke_coverage_pct']:.2f}%",
        (255, 195, 110),
    )
    c3 = _label_tile(
        rz(composite_rgba_on_backdrop(gpu_rgba, "checker_dark")),
        f"GPU Ultra Dark cov={gpu_m['stroke_coverage_pct']:.2f}%",
        (110, 255, 170),
    )
    c4 = _label_tile(
        rz(composite_rgba_on_backdrop(gpu_rgba, "white")),
        f"GPU Ultra White crisp={gpu_m['crisp_stroke_ratio']*100:.0f}%",
        (140, 225, 255),
    )
    c5 = _label_tile(
        rz(role_vis),
        f"Roles T:{gpu_m['title_region_count']} C:{gpu_m['cast_region_count']} B:{gpu_m['billing_region_count']}",
        (255, 150, 150),
    )
    c6 = _label_tile(
        rz(clean_bg),
        f"CleanBG PSNR={gpu_m['recomp_psnr_db']:.1f}dB d={gpu_m['non_mask_max_diff']}",
        (220, 220, 255),
    )
    return np.concatenate([c1, c2, c3, c4, c5, c6], axis=1)


def _stack_sheet(rows: list[np.ndarray]) -> np.ndarray:
    max_w = max(r.shape[1] for r in rows)
    padded = []
    for r in rows:
        if r.shape[1] < max_w:
            canvas = np.full((r.shape[0], max_w, 3), 16, dtype=np.uint8)
            canvas[:, : r.shape[1]] = r
            padded.append(canvas)
        else:
            padded.append(r)
    return np.concatenate(padded, axis=0)


def main() -> int:
    t_all = time.perf_counter()
    ds = PosterDataset()
    records = ds.valid_records
    out_root = default_outputs_root() / "typography_engine_30"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"=== Poster Typography Matting Engine — 30-Poster Full GPU Benchmark ===", flush=True)
    print(f"Posters: {len(records)} | Output: {out_root}", flush=True)

    # Reuse engine's single OCR instance + keep GPU models resident across the 30-poster sweep
    # (Hi-SAM ViT-L FP16 ~2.9 GB + Big-LaMa ~1.0 GB = ~3.9 GB < 6.0 GB RTX 3060!)
    engine = PosterTypographyEngine(device="cuda", keep_models_loaded=True)
    ocr_engine = engine.ocr_engine

    ocr_cfg = OCRConfig()
    cfg_legacy = TypographyConfig(quality_mode="legacy_ocr_net", device="cuda", ocr_config=ocr_cfg)
    cfg_ultra = TypographyConfig(
        quality_mode="ultra",
        device="cuda",
        enable_ocr=True,
        enable_ocr_discovery=True,
        enable_tiling=True,
        max_tiles=10,
        enable_bg_decontamination=True,
        inpaint_backend="lama",
        ocr_config=ocr_cfg,
    )

    records_summary: list[dict[str, Any]] = []
    visual_rows: list[np.ndarray] = []
    peak_vram_overall = 0.0

    for idx, rec in enumerate(records, start=1):
        rgb = read_image_rgb(rec.path)
        h, w = rgb.shape[:2]

        # Shared single OCR pass for apples-to-apples fairness
        ocr_res = ocr_engine.analyze(rgb, ocr_cfg)

        # A. V2 Baseline (PaddleOCR + TextStrokeNet)
        res_leg = engine.extract(rgb, cfg_legacy, precomputed_ocr=ocr_res)

        # B. Dedicated GPU Typography Engine (Hi-SAM ViT-L Dual-Specialist + Adaptive Tiling + CJK Guard + Guided + LaMa)
        res_gpu = engine.extract(rgb, cfg_ultra, precomputed_ocr=ocr_res)

        # Export full production RGBA asset bundle for this poster
        bundle_dir = out_root / rec.asset_id
        engine.export_bundle(bundle_dir, rec.asset_id, rgb, res_gpu)

        lm = res_leg.metrics
        gm = res_gpu.metrics
        peak_vram_overall = max(peak_vram_overall, float(gm.get("peak_vram_mb", 0.0)))

        row_data = {
            "index": idx,
            "asset_id": rec.asset_id,
            "category": rec.category,
            "width": w,
            "height": h,
            "ocr_boxes": gm["ocr_detected_boxes"],
            "leg_cov_pct": lm["stroke_coverage_pct"],
            "gpu_cov_pct": gm["stroke_coverage_pct"],
            "leg_ocr_recall": lm["ocr_box_recall"],
            "gpu_ocr_recall": gm["ocr_box_recall"],
            "hisam_discovery_gain_pct": gm["hisam_discovery_gain_pct"],
            "hisam_only_regions": gm["hisam_only_regions"],
            "cjk_rescued_boxes": gm["hisam_meta"].get("cjk_ocr_rescued_boxes", 0),
            "leg_crisp_ratio": lm["crisp_stroke_ratio"],
            "gpu_crisp_ratio": gm["crisp_stroke_ratio"],
            "leg_psnr_db": lm["recomp_psnr_db"],
            "gpu_psnr_db": gm["recomp_psnr_db"],
            "leg_ssim": lm["recomp_ssim"],
            "gpu_ssim": gm["recomp_ssim"],
            "leg_stroke_mae": lm["text_stroke_mae"],
            "gpu_stroke_mae": gm["text_stroke_mae"],
            "gpu_non_mask_diff": gm["non_mask_max_diff"],
            "gpu_regions_total": len(res_gpu.regions),
            "gpu_titles": gm["title_region_count"],
            "gpu_cast": gm["cast_region_count"],
            "gpu_billing": gm["billing_region_count"],
            "leg_ms": lm["total_time_ms"],
            "gpu_ms": gm["total_time_ms"],
            "gpu_peak_vram_mb": gm["peak_vram_mb"],
            "title_texts": " | ".join(r.text for r in res_gpu.regions if r.role == "title" and r.text)[:90],
        }
        records_summary.append(row_data)

        visual_rows.append(
            _build_comparison_row(
                rec.asset_id,
                rec.category,
                rgb,
                res_leg.all_text_rgba,
                res_gpu.all_text_rgba,
                res_gpu.role_visualization,
                res_gpu.clean_bg_rgb,
                lm,
                gm,
            )
        )

        print(
            f"[{idx:02d}/30] {rec.asset_id:26s} | "
            f"cov: {lm['stroke_coverage_pct']:5.2f}% -> {gm['stroke_coverage_pct']:5.2f}% "
            f"(+{gm['hisam_discovery_gain_pct']:4.1f}% new) | "
            f"recall: {lm['ocr_box_recall']*100:4.0f}% -> {gm['ocr_box_recall']*100:4.0f}% | "
            f"PSNR: {lm['recomp_psnr_db']:5.2f} -> {gm['recomp_psnr_db']:5.2f} | "
            f"crisp={gm['crisp_stroke_ratio']*100:4.1f}% | "
            f"reg={len(res_gpu.regions):2d}(T{gm['title_region_count']}/C{gm['cast_region_count']}/B{gm['billing_region_count']}) | "
            f"{gm['total_time_ms']:.0f}ms VRAM={gm['peak_vram_mb']:.0f}MB",
            flush=True,
        )

    engine.unload_gpu_models()

    # Save 3 10-row contact sheets
    for s_idx in range(3):
        chunk = visual_rows[s_idx * 10 : (s_idx + 1) * 10]
        if chunk:
            sheet = _stack_sheet(chunk)
            write_image_rgb(out_root / f"overview_sheet_{s_idx + 1:02d}.png", sheet)

    elapsed_s = time.perf_counter() - t_all

    # Aggregate statistics
    def avg(key: str) -> float:
        return float(np.mean([r[key] for r in records_summary]))

    agg = {
        "posters_evaluated": len(records_summary),
        "total_wall_time_sec": round(elapsed_s, 2),
        "peak_vram_overall_mb": round(peak_vram_overall, 2),
        "non_mask_immutable_count": sum(1 for r in records_summary if r["gpu_non_mask_diff"] == 0),
        "legacy_mean": {
            "stroke_coverage_pct": round(avg("leg_cov_pct"), 3),
            "ocr_box_recall": round(avg("leg_ocr_recall"), 4),
            "crisp_stroke_ratio": round(avg("leg_crisp_ratio"), 4),
            "recomp_psnr_db": round(avg("leg_psnr_db"), 3),
            "recomp_ssim": round(avg("leg_ssim"), 5),
            "text_stroke_mae": round(avg("leg_stroke_mae"), 4),
            "avg_time_ms": round(avg("leg_ms"), 1),
        },
        "gpu_ultra_mean": {
            "stroke_coverage_pct": round(avg("gpu_cov_pct"), 3),
            "ocr_box_recall": round(avg("gpu_ocr_recall"), 4),
            "hisam_discovery_gain_pct": round(avg("hisam_discovery_gain_pct"), 2),
            "crisp_stroke_ratio": round(avg("gpu_crisp_ratio"), 4),
            "recomp_psnr_db": round(avg("gpu_psnr_db"), 3),
            "recomp_ssim": round(avg("gpu_ssim"), 5),
            "text_stroke_mae": round(avg("gpu_stroke_mae"), 4),
            "avg_regions": round(avg("gpu_regions_total"), 2),
            "avg_time_ms": round(avg("gpu_ms"), 1),
        },
    }

    # Write JSON & CSV
    write_json(out_root / "typography_benchmark_report.json", {"summary": agg, "posters": records_summary})
    csv_path = out_root / "typography_benchmark_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records_summary[0].keys()))
        writer.writeheader()
        writer.writerows(records_summary)

    # Write Markdown report
    lm_a = agg["legacy_mean"]
    gm_a = agg["gpu_ultra_mean"]
    md_lines = [
        "# 海报文字专精抠图引擎（Poster Typography Matting Engine）— 30 张海报全量 GPU 评测报告",
        "",
        f"- **测试样本**：{agg['posters_evaluated']} 张电影海报（全量无删减）",
        f"- **总耗时**：{agg['total_wall_time_sec']:.1f} s | **全程峰值显存**：{agg['peak_vram_overall_mb']:.1f} MiB（RTX 3060 6 GB FP16）",
        f"- **非遮罩背景零篡改审计**：`{agg['non_mask_immutable_count']}/{agg['posters_evaluated']}`（`non_mask_max_diff == 0`）",
        "",
        "## 总体指标对比（30 张均值）",
        "",
        "| 引擎方案 | 笔画覆盖率 | OCR 框召回率 ↑ | Hi-SAM 新增发现占比 | 边缘锐利度 (α>0.85) ↑ | 零视差重合成 PSNR (dB) ↑ | SSIM ↑ | 文字笔画 MAE ↓ | 平均耗时 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| V2 基线 (`PaddleOCR + TextStrokeNet`) | {lm_a['stroke_coverage_pct']:.2f}% | {lm_a['ocr_box_recall']*100:.1f}% | — | {lm_a['crisp_stroke_ratio']*100:.1f}% | {lm_a['recomp_psnr_db']:.2f} | {lm_a['recomp_ssim']:.4f} | {lm_a['text_stroke_mae']:.3f} | {lm_a['avg_time_ms']:.0f} |",
        f"| **新 GPU 专精引擎 (`Hi-SAM ViT-L Dual + Guided + LaMa`)** | **{gm_a['stroke_coverage_pct']:.2f}%** | **{gm_a['ocr_box_recall']*100:.1f}%** | **+{gm_a['hisam_discovery_gain_pct']:.1f}%** | **{gm_a['crisp_stroke_ratio']*100:.1f}%** | **{gm_a['recomp_psnr_db']:.2f}** | **{gm_a['recomp_ssim']:.4f}** | **{gm_a['text_stroke_mae']:.3f}** | **{gm_a['avg_time_ms']:.0f}** |",
        "",
        "## 逐张海报实测明细",
        "",
        "| Asset ID | 尺寸 | V2 覆盖率 | GPU 覆盖率 | Hi-SAM 新增 | V2 召回 | GPU 召回 | 锐利度 | PSNR (dB) | 笔画 MAE | 区域 (T/C/B) | 耗时 (ms) | 峰值显存 (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in records_summary:
        md_lines.append(
            f"| `{r['asset_id']}` | {r['width']}x{r['height']} | {r['leg_cov_pct']:.2f}% | "
            f"{r['gpu_cov_pct']:.2f}% | +{r['hisam_discovery_gain_pct']:.1f}% | "
            f"{r['leg_ocr_recall']*100:.0f}% | {r['gpu_ocr_recall']*100:.0f}% | "
            f"{r['gpu_crisp_ratio']*100:.1f}% | {r['gpu_psnr_db']:.2f} | {r['gpu_stroke_mae']:.3f} | "
            f"{r['gpu_regions_total']} ({r['gpu_titles']}/{r['gpu_cast']}/{r['gpu_billing']}) | "
            f"{r['gpu_ms']:.0f} | {r['gpu_peak_vram_mb']:.0f} |"
        )
    (out_root / "typography_benchmark_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    print(f"V2 Baseline : recall={lm_a['ocr_box_recall']*100:.1f}%, crisp={lm_a['crisp_stroke_ratio']*100:.1f}%, PSNR={lm_a['recomp_psnr_db']:.2f}dB, stroke_MAE={lm_a['text_stroke_mae']:.3f}", flush=True)
    print(f"GPU Ultra   : recall={gm_a['ocr_box_recall']*100:.1f}%, crisp={gm_a['crisp_stroke_ratio']*100:.1f}%, PSNR={gm_a['recomp_psnr_db']:.2f}dB, stroke_MAE={gm_a['text_stroke_mae']:.3f}, +HiSAM={gm_a['hisam_discovery_gain_pct']:.1f}%, peakVRAM={peak_vram_overall:.0f}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
