"""Real GPU benchmark & verification for Track 1: Live-Action Cinema Depth & Optical Bokeh.

Runs `LiveActionDepthEngine` on 5 iconic live-action posters consuming their
`all_text` `clean_scene.png` + `title_rgba.png` / `subtitle_rgba.png`, verifies
VRAM/depth/layer contracts, and exports visual inspection panels to
`outputs/live_action_depth_validation/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.layers.live_action_depth import (
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    find_existing_clean_scene_dir,
)

LIVE_ACTION_BENCHMARKS = [
    "02_lotr_fellowship",
    "04_dark",
    "06_dune",
    "07_avengers_endgame",
    "21_grand_budapest",
]


def main() -> int:
    out_root = default_outputs_root() / "live_action_depth_validation"
    out_root.mkdir(parents=True, exist_ok=True)
    engine = LiveActionDepthEngine(device="cuda")
    summary: dict[str, dict] = {}

    for aid in LIVE_ACTION_BENCHMARKS:
        clean_dir = find_existing_clean_scene_dir(aid, preferred_scope="all_text")
        if clean_dir is None:
            raise FileNotFoundError(f"Missing clean_scene cache for {aid}; run verify_clean_scene.py first")

        cfg = LiveActionDepthConfig(
            depth_model="da3_small",
            device="cuda",
            enable_subject_guidance=True,
            num_spatial_layers=0,
            inpaint_backend="lama",
            enable_optical_bokeh=True,
            aperture=0.58,
            bokeh_shape="disc",
            enable_title_drop_shadow=True,
            auto_unload=True,
        )
        res = engine.process_from_dirs(clean_dir, cfg=cfg)
        exp_dir = out_root / aid
        engine.export(exp_dir, res, clean_scene_path=clean_dir / "clean_scene.png")

        m = res.metrics
        assert m["spatial_layer_count"] >= 2, f"{aid}: expected >=2 spatial layers, got {m['spatial_layer_count']}"
        assert m["has_title_layer"] is True, f"{aid}: expected rigid title layer"
        assert m["peak_vram_mb"] < 4200.0, f"{aid}: peak VRAM exceeded 6GB safety margin ({m['peak_vram_mb']})"

        summary[aid] = {"clean_dir": str(clean_dir), "metrics": m, "layers": res.report["layers"]}
        print(
            f"[OK] {aid:24s} | strat={m['strategy']:20s} | layers={m['spatial_layer_count']}+{m['total_layer_count']-m['spatial_layer_count']} "
            f"| subj={str(m['subject_valid']):5s} | focus={m['focus_depth_used']:.2f} "
            f"| VRAM={m['peak_vram_mb']:6.1f}MiB | {m['total_time_ms']/1000:.2f}s",
            flush=True,
        )

    engine.unload_gpu_models()
    report_path = out_root / "benchmark_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Track 1 Live-Action Depth report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
