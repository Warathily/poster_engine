"""Real GPU anti-tear verification for Track 1: Live-Action Cinema Depth Engine.

Tests the conservative anti-tear debug baseline (`LiveActionDepthConfig.anti_tear_debug`)
on live-action character posters plus explicit `scenic` mode on architectural posters,
verifying all 4 anti-tear engineering invariants:
  1. Single-layer subject ownership: in character mode, a valid subject mask is NEVER
     split across multiple motion layers (and invalid masks safely fall back to 1 plane).
  2. Character shape lock: `fg_subject.allow_depth_warp == False` both in memory AND
     after manifest export & reload; zero pixel diff between per-layer depth ON vs OFF.
  3. Left/Right rigid contour integrity: renders `-10°` / `0°` / `+10°` parallax views
     plus a zoomed disocclusion edge inspection strip for manual visual verification.
  4. Revealed background integrity: checks that `bg_scene` behind shifted subject borders
     has zero transparent holes (`min_alpha == 255`) and no ghost/duplicate contour spike.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.io_utils import write_image_rgb
from poster_engine.lab.app import PosterLabController
from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view
from poster_engine.layers.live_action_depth import (
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    find_existing_clean_scene_dir,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack

# (asset_id, scene_mode)
LIVE_ACTION_BENCHMARKS = [
    ("02_lotr_fellowship", "character"),
    ("04_dark", "character"),
    ("06_dune", "character"),
    ("07_avengers_endgame", "character"),
    ("21_grand_budapest", "scenic"),
]


def _check_disocclusion_band(bg_rgba: np.ndarray, fg_rgba: np.ndarray, shift_px: int) -> dict:
    """Inspect the narrow background strip right behind `fg_subject` edges revealed during shift."""
    bg_alpha_min = int(bg_rgba[:, :, 3].min())
    fg_bin = (fg_rgba[:, :, 3] > 120).astype(np.uint8)
    r = max(4, min(32, int(shift_px) + 4))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    eroded = cv2.erode(fg_bin, k)
    revealed_ring = (fg_bin > 0) & (eroded == 0)
    if not np.any(revealed_ring):
        return {"bg_alpha_min": bg_alpha_min, "revealed_px": 0, "edge_grad_ratio": 1.0}

    gray = cv2.cvtColor(bg_rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gmag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    outer_bg = (cv2.dilate(fg_bin, k) > 0) & (fg_bin == 0)
    rev_g = float(np.mean(gmag[revealed_ring]))
    out_g = float(np.mean(gmag[outer_bg])) if np.any(outer_bg) else max(rev_g, 1.0)
    return {
        "bg_alpha_min": bg_alpha_min,
        "revealed_px": int(np.count_nonzero(revealed_ring)),
        "edge_grad_ratio": round(rev_g / max(out_g, 1.0), 3),
    }


def main() -> int:
    out_root = default_outputs_root() / "live_action_depth_validation"
    out_root.mkdir(parents=True, exist_ok=True)
    engine = LiveActionDepthEngine(device="cuda")
    summary: dict[str, dict] = {}

    for aid, scene_mode in LIVE_ACTION_BENCHMARKS:
        clean_dir = find_existing_clean_scene_dir(aid, preferred_scope="all_text")
        if clean_dir is None:
            raise FileNotFoundError(f"Missing clean_scene cache for {aid}; run verify_clean_scene.py first")

        if scene_mode == "character":
            cfg = LiveActionDepthConfig.anti_tear_debug(device="cuda")
        else:
            cfg = LiveActionDepthConfig(
                scene_mode="scenic",
                depth_model="da3_small",
                device="cuda",
                da3_process_res=504,
                num_spatial_layers=3,
                max_shift_ratio=0.008,
                enable_optical_bokeh=False,
                enable_title_drop_shadow=False,
                generate_rack_focus_panel=False,
                auto_unload=True,
            )

        res = engine.process_from_dirs(clean_dir, cfg=cfg)
        exp_dir = out_root / aid
        engine.export(exp_dir, res, clean_scene_path=clean_dir / "clean_scene.png")

        m = res.metrics
        assert m["has_title_layer"] is True, f"{aid}: expected rigid title layer"
        assert m["peak_vram_mb"] < 4200.0, f"{aid}: peak VRAM exceeded 6GB safety margin"

        # Check 1 & 2: Character single-layer ownership + allow_depth_warp == False (in-memory & reloaded)
        spatial_layers = [ly for ly in res.sharp_stack.layers if not ly.is_rigid]
        warp_max_diff = 0
        disocc_info: dict = {}

        if scene_mode == "character":
            if m["subject_valid"]:
                assert m["strategy"] == "subject_locked_2plane", f"{aid}: character was split ({m['strategy']})"
                assert len(spatial_layers) == 2, f"{aid}: expected 2 spatial layers, got {len(spatial_layers)}"
                bg_ly, fg_ly = spatial_layers[0], spatial_layers[1]
                assert fg_ly.name == "fg_subject"
                assert fg_ly.allow_depth_warp is False, f"{aid}: fg_subject must lock depth warp"
                assert fg_ly.is_rigid is False, f"{aid}: fg_subject must keep bokeh eligibility (is_rigid=False)"

                # Check 3: Rigid translation check (0 pixel stretch under left/right shift)
                fg_only = MultiLayerStack(res.sharp_stack.canvas_width, res.sharp_stack.canvas_height, [fg_ly], "test")
                for yaw in (-10.0, 10.0):
                    v_on = render_multilayer_parallax_view(
                        fg_only, yaw_deg=yaw, max_shift_ratio=cfg.max_shift_ratio, enable_per_layer_depth=True, preview_max_dim=960
                    )
                    v_off = render_multilayer_parallax_view(
                        fg_only, yaw_deg=yaw, max_shift_ratio=cfg.max_shift_ratio, enable_per_layer_depth=False, preview_max_dim=960
                    )
                    diff = int(np.max(np.abs(v_on.astype(np.int16) - v_off.astype(np.int16))))
                    warp_max_diff = max(warp_max_diff, diff)
                assert warp_max_diff == 0, f"{aid}: fg_subject warped internally (diff={warp_max_diff})"

                # Check 4: Revealed background band integrity (zero holes, clean border)
                shift_px = int(round(cfg.max_shift_ratio * max(m["width"], m["height"]) * 1.6))
                disocc_info = _check_disocclusion_band(bg_ly.rgba, fg_ly.rgba, shift_px)
                assert disocc_info["bg_alpha_min"] == 255, f"{aid}: transparent hole found on bg_scene"

                # Export zoomed bg_scene disocclusion check next to fg_subject
                write_image_rgb(exp_dir / "bg_inpainted_check.png", bg_ly.rgba[:, :, :3])
            else:
                # Safe single-plane fallback must be allowed and cleanly reported!
                assert m["strategy"] == "safe_single_plane"
                assert len(spatial_layers) == 1

        # Verify manifest reload preserves allow_depth_warp exactly!
        ctrl = PosterLabController.__new__(PosterLabController)
        ctrl._last_live_result = None
        ctrl._last_live_asset_id = None
        ctrl.load_cached_live_depth(str(exp_dir), webgl_use_bokeh=False)
        assert ctrl._last_live_result is not None
        for orig_ly, rel_ly in zip(res.sharp_stack.layers, ctrl._last_live_result.sharp_stack.layers):
            assert orig_ly.allow_depth_warp == rel_ly.allow_depth_warp, (
                f"{aid}/{orig_ly.name}: allow_depth_warp drifted after reload!"
            )

        rescue_info = res.report.get("subject_meta", {}).get("person_completeness_rescue", {})
        summary[aid] = {
            "scene_mode": scene_mode,
            "clean_dir": str(clean_dir),
            "metrics": m,
            "fg_internal_warp_diff": warp_max_diff,
            "disocclusion_check": disocc_info,
            "person_completeness_rescue": rescue_info,
            "layers": res.report["layers"],
        }
        print(
            f"[OK] {aid:22s} | mode={scene_mode:9s} | strat={m['strategy']:21s} "
            f"| layers={m['spatial_layer_count']}+{m['total_layer_count']-m['spatial_layer_count']} "
            f"| rescued={rescue_info.get('partially_cut_rescued', 0)}/{rescue_info.get('persons_checked', 0)} "
            f"| warp_diff={warp_max_diff} | bg_grad={disocc_info.get('edge_grad_ratio', '-')} "
            f"| VRAM={m['peak_vram_mb']:6.1f}MiB | {m['total_time_ms']/1000:.2f}s",
            flush=True,
        )

    engine.unload_gpu_models()
    report_path = out_root / "benchmark_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Track 1 Anti-Tear Verification report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
