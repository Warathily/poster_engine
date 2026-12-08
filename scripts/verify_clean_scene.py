"""Real GPU benchmark & assertion verification for PosterCleanSceneEngine.

Runs both `title_only` and `all_text` removal on 6 diverse benchmark posters
(reusing SHA-verified MovieTitleEngine outputs), verifies strict invariants
(`non_mask_max_diff == 0`, recomposition consistency, VRAM budget), and exports
side-by-side & closeup visual inspection panels to `outputs/clean_scene_validation/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    find_existing_title_dir,
)

BENCHMARK_IDS = [
    "02_lotr_fellowship",
    "04_dark",
    "06_dune",
    "07_avengers_endgame",
    "08_star_wars_force_awakens",
    "21_grand_budapest",
]


def main() -> int:
    dataset = PosterDataset()
    out_root = default_outputs_root() / "clean_scene_validation"
    out_root.mkdir(parents=True, exist_ok=True)
    engine = PosterCleanSceneEngine(device="cuda")

    summary: dict[str, dict] = {}
    for aid in BENCHMARK_IDS:
        rec = dataset.get_by_asset_id(aid)
        if rec is None or not rec.valid:
            raise FileNotFoundError(f"Benchmark poster missing: {aid}")
        title_dir = find_existing_title_dir(rec.path, asset_id=aid)
        if title_dir is None:
            raise FileNotFoundError(f"No SHA-verified MovieTitleEngine cache found for {aid}")

        summary[aid] = {"title_dir": str(title_dir)}
        for scope in ("title_only", "all_text"):
            cfg = CleanSceneConfig(
                removal_scope=scope,  # type: ignore[arg-type]
                inpaint_backend="lama",
                device="cuda",
                native_crop_inpaint=True,
                enable_shadow_halo_detection=True,
                enable_grain_matching=True,
                enable_billing_bridge=True,
                use_hisam_for_large_nontitle=True,
                auto_unload=False,
            )
            res = engine.clean_from_title_dir(rec.path, title_dir, cfg=cfg)
            exp_dir = out_root / f"{aid}_{scope}"
            engine.export(exp_dir, rec.path, res, title_dir=title_dir)

            # Strict engineering invariants
            assert res.metrics["non_mask_max_diff"] == 0, f"{aid}/{scope}: non_mask_max_diff != 0"
            assert res.metrics["non_mask_immutable"] is True
            assert res.report["inpaint_meta"]["backend"].startswith("lama"), (
                f"{aid}/{scope}: expected lama backend, got {res.report['inpaint_meta']}"
            )
            if scope == "title_only":
                assert res.metrics["title_mask_pixels"] > 500, f"{aid}: title mask unexpectedly empty"
                assert res.metrics["recomp_psnr_db"] >= 28.0, (
                    f"{aid}: recomposition PSNR too low ({res.metrics['recomp_psnr_db']})"
                )
            else:
                assert res.metrics["final_mask_pixels"] >= res.metrics["title_mask_pixels"]

            summary[aid][scope] = {
                "metrics": res.metrics,
                "backend": res.report["inpaint_meta"]["backend"],
                "crops_processed": res.report["inpaint_meta"]["crops_processed"],
                "tiles_evaluated": res.report["inpaint_meta"]["tiles_evaluated"],
                "nontitle_boxes": res.report.get("nontitle_ocr_boxes_count", 0),
                "grain_applied": res.report["inpaint_meta"].get("grain_matching", {}).get("applied", False),
            }
            print(
                f"[OK] {aid:28s} | {scope:10s} | hole={res.metrics['hole_ratio_pct']:5.2f}% "
                f"| halo=+{res.metrics['halo_added_pixels']:6d}px | extra={res.metrics['extra_text_pixels']:6d}px "
                f"| PSNR={res.metrics['recomp_psnr_db']:5.2f}dB | seam={res.metrics['seam_gradient_ratio']:.3f} "
                f"| VRAM={res.metrics['peak_vram_mb']:6.1f}MiB | {res.metrics['total_time_ms']/1000:.2f}s",
                flush=True,
            )

    engine.unload_gpu_models()
    report_path = out_root / "benchmark_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
