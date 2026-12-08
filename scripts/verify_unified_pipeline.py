"""GPU End-to-End Validation across ALL 6 Poster Categories for Unified Card Pipeline.

Validates:
  - Automatic Track Routing (Track 1 Live-Action | Track 2 Anime | Track 3 Graphic Flat)
  - Remaining untested categories: 04_typography_graphic, 05_architecture, 06_special_challenges
  - Plus cross-track anchor checks from 01_scene, 02_ensemble, 03_animation
  - Standard Card Asset Bundle v2.1.0 schema, ZIP packaging, foil/rim masks, and WebGL round-trip reload.

Outputs markdown report, JSON metrics, and visual inspection strips to:
  `outputs/unified_card_validation/`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.card_bundle import load_card_bundle_as_stack
from poster_engine.card_pipeline import UnifiedCardConfig, UnifiedCardPipeline
from poster_engine.config import default_outputs_root
from poster_engine.io_utils import read_image_rgb, write_image_rgb

DEFAULT_VALIDATION_SET: list[tuple[str, str]] = [
    # Cross-track regression anchors (Tracks 1 & 2)
    ("02_lotr_fellowship", "live_action"),
    ("07_avengers_endgame", "live_action"),
    ("39_bocchi_the_rock", "anime"),
    ("42_first_slam_dunk", "anime"),
    # 04_typography_graphic (Track 3 & white-paper anime)
    ("16_shining", "graphic_flat"),
    ("17_akira", "anime"),
    ("19_vertigo", "graphic_flat"),
    ("20_moon", "graphic_flat"),
    # 05_architecture (Track 1 scenic / character)
    ("21_grand_budapest", "live_action"),
    ("24_dark_knight", "live_action"),
    # 06_special_challenges (Track 1 & Track 3 photomosaic)
    ("26_jaws", "live_action"),
    ("28_gravity", "live_action"),
    ("29_truman_show", "graphic_flat"),
]


def _make_contact_tile(bundle_dir: Path, asset_id: str, track: str, route_src: str) -> np.ndarray:
    grid_p = bundle_dir / "preview" / "parallax_grid.png"
    img = read_image_rgb(grid_p)
    h, w = img.shape[:2]
    target_w = 1350
    target_h = max(120, int(round(h * (target_w / float(w)))))
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    bar = np.full((34, target_w, 3), 18, dtype=np.uint8)
    label = f"{asset_id}  |  track={track}  |  source={route_src}"
    cv2.putText(bar, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (238, 242, 248), 1, cv2.LINE_AA)
    return np.concatenate([bar, resized], axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        nargs="*",
        default=None,
        help="可选：仅验证指定的 asset_id 列表（不填则运行 13 张跨 6 类标准验证集）",
    )
    parser.add_argument(
        "--router-backend",
        choices=("auto", "qwen3_vl", "heuristic", "deepseek"),
        default="auto",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=default_outputs_root() / "unified_card_validation",
    )
    args = parser.parse_args()

    out_root = Path(args.output_root)
    bundles_root = out_root / "bundles"
    bundles_root.mkdir(parents=True, exist_ok=True)

    expected_map = dict(DEFAULT_VALIDATION_SET)
    asset_ids = args.assets if args.assets else [aid for aid, _ in DEFAULT_VALIDATION_SET]

    cfg = UnifiedCardConfig(
        requested_track="auto",
        router_backend=args.router_backend,
        removal_scope="all_text",
        reuse_caches=True,
        device=args.device,
        export_zip=True,
        validate_export=True,
    )
    pipeline = UnifiedCardPipeline(device=args.device)

    rows: list[dict] = []
    tiles: list[np.ndarray] = []
    route_matches = 0
    route_checked = 0
    peak_vram_all = 0.0

    for aid in asset_ids:
        print(f"[UnifiedVerify] Running {aid} ...", flush=True)
        res = pipeline.run(aid, cfg=cfg, output_dir=bundles_root / aid)
        # Round-trip reload verification
        reloaded_stack, reloaded_manifest = load_card_bundle_as_stack(res.bundle_dir)
        reload_ok = (
            len(reloaded_stack.layers) == len(res.layer_stack.layers)
            and reloaded_manifest["protocol_version"] == "2.1.0"
        )

        exp = expected_map.get(aid)
        matched = (res.route.selected_track == exp) if exp is not None else None
        if matched is not None:
            route_checked += 1
            if matched:
                route_matches += 1

        pv = float(res.metrics.get("pipeline_peak_vram_mb", 0.0) or 0.0)
        peak_vram_all = max(peak_vram_all, pv)

        rows.append(
            {
                "asset_id": aid,
                "expected_track": exp,
                "selected_track": res.route.selected_track,
                "track_match": matched,
                "live_scene_mode": res.route.live_scene_mode,
                "anime_backdrop_style": res.route.anime_backdrop_style,
                "route_source": res.route.source,
                "route_confidence": res.route.confidence,
                "route_reason": res.route.reason,
                "layer_count": len(res.layer_stack.layers),
                "warp_locked_layers": sum(1 for ly in res.layer_stack.layers if not ly.allow_depth_warp),
                "foil_mask": res.manifest["masks"]["title_foil_mask"] is not None,
                "rim_mask": res.manifest["masks"]["subject_rim_mask"] is not None,
                "bundle_valid": res.bundle_valid,
                "reload_ok": reload_ok,
                "zip_kb": round(res.zip_path.stat().st_size / 1024.0, 1) if res.zip_path and res.zip_path.is_file() else 0.0,
                "peak_vram_mb": pv,
                "time_s": round(float(res.metrics.get("pipeline_total_time_ms", 0.0)) / 1000.0, 2),
                "validation_errors": res.validation_errors,
            }
        )
        tiles.append(_make_contact_tile(res.bundle_dir, aid, res.route.selected_track, res.route.source))

    # Save visual inspection contact sheets (4 posters per sheet for sharp readability)
    sheet_paths: list[str] = []
    for s_idx in range(0, len(tiles), 4):
        chunk = tiles[s_idx : s_idx + 4]
        sheet = np.concatenate(chunk, axis=0)
        sp = out_root / f"contact_sheet_{s_idx // 4 + 1:02d}.png"
        write_image_rgb(sp, sheet)
        sheet_paths.append(str(sp))

    report_json = {
        "router_backend": args.router_backend,
        "total_tested": len(rows),
        "all_bundles_valid": all(r["bundle_valid"] and r["reload_ok"] for r in rows),
        "route_accuracy": f"{route_matches}/{route_checked}" if route_checked else "n/a",
        "peak_vram_mb": round(peak_vram_all, 2),
        "contact_sheets": sheet_paths,
        "rows": rows,
    }
    (out_root / "validation_summary.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 统一闪卡管线 & 轨道 3 跨类别 GPU 实测验收报告",
        "",
        f"- 路由后端：`{args.router_backend}` | 路由命中：**`{report_json['route_accuracy']}`** | 标准包校验：**`{'ALL PASS' if report_json['all_bundles_valid'] else 'FAILED'}`** | 峰值显存：**`{peak_vram_all:.1f} MiB`**",
        "",
        "| 海报 | 期望轨道 | 实际路由 | 细分策略 | 图层 (锁形) | Foil / Rim | 包校验 | ZIP | 耗时 | 路由理由 |",
        "| --- | --- | --- | --- | :---: | :---: | :---: | ---: | ---: | --- |",
    ]
    for r in rows:
        sub = (
            r["live_scene_mode"]
            if r["selected_track"] == "live_action"
            else (r["anime_backdrop_style"] if r["selected_track"] == "anime" else "rigid_flat")
        )
        m_flag = "✅" if r["track_match"] is True else ("⚠️" if r["track_match"] is False else "—")
        v_flag = "✅" if (r["bundle_valid"] and r["reload_ok"]) else "❌"
        fr = f"{'Y' if r['foil_mask'] else 'N'}/{'Y' if r['rim_mask'] else 'N'}"
        lines.append(
            f"| `{r['asset_id']}` | `{r['expected_track'] or '-'}` | {m_flag} `{r['selected_track']}` | `{sub}` | `{r['layer_count']} ({r['warp_locked_layers']})` | `{fr}` | {v_flag} | `{r['zip_kb']} KB` | `{r['time_s']} s` | {r['route_reason']} |"
        )
    (out_root / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {out_root / 'validation_report.md'}", flush=True)
    print(f"Route accuracy: {report_json['route_accuracy']}, All valid: {report_json['all_bundles_valid']}, Peak VRAM: {peak_vram_all:.1f} MiB")
    return 0 if report_json["all_bundles_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
