"""Unified CLI for Poster -> Standard Trading Card Asset Bundle v2.1.0.

Runs the full end-to-end pipeline:
  Title Extraction -> Clean Scene -> Auto Track Router (Track 1 / 2 / 3)
  -> Track Stratification -> Standard Card Bundle v2.1.0 Export + Validation + ZIP.

Examples:
  # Single poster (auto-routes to Track 1 / Track 2 / Track 3)
  python scripts/run_card_pipeline.py --input 19_vertigo

  # Explicit track override
  python scripts/run_card_pipeline.py --input 21_grand_budapest --track live_action --live-scene-mode scenic

  # Batch an entire dataset category (e.g. 04_typography_graphic)
  python scripts/run_card_pipeline.py --category 04_typography_graphic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.card_pipeline import UnifiedCardConfig, UnifiedCardPipeline
from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.layers.vision_assist import VisionAssistBudget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="单张海报路径或精确测试集 asset_id")
    parser.add_argument(
        "--category",
        default=None,
        help="批量运行测试集指定分类（如 04_typography_graphic / 05_architecture / 06_special_challenges / all）",
    )
    parser.add_argument(
        "--track",
        choices=("auto", "live_action", "anime", "graphic_flat"),
        default="auto",
        help="自动或手动指定轨道：auto / live_action(轨道1) / anime(轨道2) / graphic_flat(轨道3)",
    )
    parser.add_argument(
        "--router-backend",
        choices=("auto", "qwen3_vl", "heuristic", "deepseek"),
        default="auto",
        help="自动轨道识别后端：auto=本地 Qwen3-VL + 空白平面守卫；heuristic=纯 CPU；deepseek=云端视觉",
    )
    parser.add_argument("--scope", choices=("all_text", "title_only"), default="all_text")
    parser.add_argument("--live-scene-mode", choices=("auto", "character", "scenic"), default="auto")
    parser.add_argument(
        "--anime-backdrop",
        choices=("auto", "graphic_flat", "cel_multiplane", "painterly_scenic"),
        default="auto",
    )
    parser.add_argument("--no-emblem-cutout", action="store_true", help="轨道 3 禁用前景图形提取，强制锁定单背景平面")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--max-working-side",
        type=int,
        default=2048,
        help="超清原图工作边长上限（默认 2048，4K/5K 扫描件提速 2.5-4 倍；设 0 保留原始分辨率）",
    )
    parser.add_argument("--depth-model", choices=("da3_small", "da2_small"), default="da3_small")
    parser.add_argument("--inpaint-backend", choices=("lama", "opencv_fast"), default="lama")
    parser.add_argument("--max-shift-ratio", type=float, default=None)
    parser.add_argument("--enable-bokeh", action="store_true", help="开启分层虚化（默认关闭防撕裂锐利基线）")
    parser.add_argument("--bokeh-intensity", type=float, default=0.45)
    parser.add_argument("--title-shadow", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--title-audit", choices=("off", "cost_saver", "per_image"), default="off")
    parser.add_argument("--vision-assist", choices=("off", "cost_saver", "per_image"), default="off")
    parser.add_argument("--vision-max-calls", type=int, default=20)
    parser.add_argument("--vision-max-per-image", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true", help="忽略已有缓存重新运行")
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="打包附带质检预览图与中间底图（默认关闭，仅输出精简 3D 景深/视差资源包）",
    )
    parser.add_argument("--no-zip", action="store_true", help="仅导出目录，不打包 ZIP")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.input and not args.category:
        parser.error("请提供 --input 或 --category")

    title_shadow_opt = None if args.title_shadow == "auto" else (args.title_shadow == "on")
    cfg = UnifiedCardConfig(
        requested_track=args.track,
        router_backend=args.router_backend,
        removal_scope=args.scope,
        reuse_caches=not args.no_cache,
        live_scene_mode=args.live_scene_mode,
        anime_backdrop_style=args.anime_backdrop,
        graphic_enable_emblem_cutout=not args.no_emblem_cutout,
        device=args.device,
        max_working_side=int(args.max_working_side),
        depth_model=args.depth_model,
        inpaint_backend=args.inpaint_backend,
        max_shift_ratio=args.max_shift_ratio,
        enable_bokeh=bool(args.enable_bokeh),
        bokeh_intensity=float(args.bokeh_intensity),
        enable_title_shadow=title_shadow_opt,
        title_audit_mode=args.title_audit,
        subject_vision_assist=args.vision_assist,
        vision_max_calls_per_image=int(args.vision_max_per_image),
        vision_max_batch_calls=int(args.vision_max_calls),
        include_diagnostics=bool(args.include_diagnostics),
        export_zip=not args.no_zip,
        validate_export=True,
    )

    pipeline = UnifiedCardPipeline(device=args.device)
    budget = VisionAssistBudget(
        max_calls=int(args.vision_max_calls),
        max_calls_per_image=int(args.vision_max_per_image),
    )

    targets: list[tuple[str, Optional[Path]]] = []
    if args.input:
        targets.append((args.input, args.output_dir))
    else:
        ds = PosterDataset()
        base_out = args.output_dir or (default_outputs_root() / "card_bundles")
        for rec in ds.records:
            if args.category == "all" or rec.category == args.category:
                targets.append((rec.asset_id, base_out / rec.asset_id))
        if not targets:
            parser.error(f"分类 {args.category!r} 下未找到任何海报")

    summaries = []
    if len(targets) > 1:
        def _log_prog(stage: str, done: int, total: int, label: Optional[str]) -> None:
            print(f"[Batch {done}/{total}] {stage}{f' · {label}' if label else ''}", flush=True)

        batch_out = pipeline.run_batch(targets, cfg=cfg, vision_budget=budget, on_progress=_log_prog)
        for item in batch_out:
            res = item["result"]
            if not item["ok"] or res is None:
                summaries.append({"asset_id": item["asset_id"], "bundle_valid": False, "error": item["error"]})
                continue
            summaries.append(
                {
                    "asset_id": res.asset_id,
                    "selected_track": res.route.selected_track,
                    "route_source": res.route.source,
                    "route_confidence": res.route.confidence,
                    "route_reason": res.route.reason,
                    "layer_count": len(res.layer_stack.layers),
                    "all_warp_locked": all(not ly.allow_depth_warp for ly in res.layer_stack.layers),
                    "has_foil_mask": res.manifest["masks"]["title_foil_mask"] is not None,
                    "has_rim_mask": res.manifest["masks"]["subject_rim_mask"] is not None,
                    "bundle_valid": res.bundle_valid,
                    "validation_errors": res.validation_errors,
                    "bundle_dir": str(res.bundle_dir),
                    "zip_path": str(res.zip_path) if res.zip_path else None,
                    "peak_vram_mb": res.metrics.get("pipeline_peak_vram_mb"),
                    "time_ms": res.metrics.get("pipeline_total_time_ms"),
                }
            )
    else:
        for ref, out_dir in targets:
            res = pipeline.run(ref, cfg=cfg, output_dir=out_dir, vision_budget=budget)
            summaries.append(
                {
                    "asset_id": res.asset_id,
                    "selected_track": res.route.selected_track,
                    "route_source": res.route.source,
                    "route_confidence": res.route.confidence,
                    "route_reason": res.route.reason,
                    "layer_count": len(res.layer_stack.layers),
                    "all_warp_locked": all(not ly.allow_depth_warp for ly in res.layer_stack.layers),
                    "has_foil_mask": res.manifest["masks"]["title_foil_mask"] is not None,
                    "has_rim_mask": res.manifest["masks"]["subject_rim_mask"] is not None,
                    "bundle_valid": res.bundle_valid,
                    "validation_errors": res.validation_errors,
                    "bundle_dir": str(res.bundle_dir),
                    "zip_path": str(res.zip_path) if res.zip_path else None,
                    "peak_vram_mb": res.metrics.get("pipeline_peak_vram_mb"),
                    "time_ms": res.metrics.get("pipeline_total_time_ms"),
                }
            )

    print(
        json.dumps(
            {
                "count": len(summaries),
                "vision_budget": budget.to_dict(),
                "results": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if all(s["bundle_valid"] for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
