"""GPU End-to-End Verification Suite for Track 2: Anime Multiplane Depth Engine.

Validates 6 diverse anime movie & TV anime key visuals on 6 GB VRAM:
  - 31_suzume (Shinkai painterly sky + water reflection + doorway)
  - 39_bocchi_the_rock (high-saturation cel band + foreground/midground depth)
  - 36_attack_on_titan (extreme foreground hero vs giant background Titan)
  - 37_demon_slayer_mugen_train (glowing flame VFX wrapping around characters)
  - 41_chainsaw_man (4K high-res painterly + foreground debris)
  - 42_first_slam_dunk (white-paper graphic flat backdrop -> MUST lock bg_allow_depth_warp=False)

Real anti-tear checks:
  1. Every non-background character cel layer has `allow_depth_warp == False` and 0 pixel stretch.
  2. `graphic_flat` posters lock `bg_scene.allow_depth_warp == False` and use clean flat infill.
  3. Zero transparent holes on `bg_scene` and peak VRAM stays safely inside 6 GB margin (< 4200 MiB).
  4. Manifest export & reload preserves `allow_depth_warp` and layer closeness cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb, write_image_rgb
from poster_engine.lab.app import PosterLabController
from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view
from poster_engine.layers.anime_depth import AnimeDepthConfig, AnimeDepthEngine
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    find_existing_title_dir,
    should_reuse_clean_scene_cache,
)
from poster_engine.layers.live_action_depth import find_existing_clean_scene_dir
from poster_engine.layers.seethrough_backend import MultiLayerStack
from poster_engine.layers.vision_assist import VisionAssistBudget, VisionAssistConfig
from poster_engine.typography.title_engine import MovieTitleEngine

ANIME_BENCHMARKS = [
    ("31_suzume", None),
    ("39_bocchi_the_rock", None),
    ("36_attack_on_titan", None),
    ("37_demon_slayer_mugen_train", None),
    ("41_chainsaw_man", None),
    ("42_first_slam_dunk", "graphic_flat"),
]


def _ensure_clean_scene(
    aid: str,
    ds: PosterDataset,
    *,
    title_audit_mode: str = "cost_saver",
    vision_budget: VisionAssistBudget | None = None,
    task_id: str | None = None,
) -> Path:
    clean_dir = find_existing_clean_scene_dir(aid, preferred_scope="all_text")
    if not should_reuse_clean_scene_cache(clean_dir, title_audit_mode):
        clean_dir = None

    if clean_dir is not None:
        return clean_dir
    rec = ds.get_by_asset_id(aid)
    if rec is None:
        raise FileNotFoundError(f"Anime poster {aid} not found in PosterDataset")
    title_dir = find_existing_title_dir(rec.path, asset_id=aid)
    cs_engine = PosterCleanSceneEngine(device="cuda")
    cs_cfg = CleanSceneConfig(removal_scope="all_text", device="cuda", auto_unload=True)
    out_clean = default_outputs_root() / "clean_scenes" / f"{aid}_all_text"
    try:
        if title_dir is not None and title_audit_mode != "per_image":
            cs_res = cs_engine.clean_from_title_dir(rec.path, title_dir, cfg=cs_cfg)
        else:
            rgb = read_image_rgb(rec.path)
            ta_cfg = VisionAssistConfig(mode=title_audit_mode, domain="anime")  # type: ignore[arg-type]
            cs_res, t_res, ta_meta = cs_engine.clean_poster_with_title_audit(
                rgb,
                cfg=cs_cfg,
                title_audit_cfg=ta_cfg,
                task_id=task_id or aid,
                vision_budget=vision_budget,
            )
            if ta_meta.get("rescued"):
                print(
                    f"[RESCUED TITLE] {aid}: DeepSeek title audit rescued title "
                    f"(cov={ta_meta.get('rescued_coverage')}, latency={ta_meta.get('latency_ms')}ms)",
                    flush=True,
                )
            if t_res is not None:
                title_dir = out_clean / "extracted_title"
                MovieTitleEngine.export(title_dir, rec.path, t_res)
            else:
                title_dir = None
        cs_engine.export(out_clean, rec.path, cs_res, title_dir=title_dir)
    finally:
        cs_engine.unload_gpu_models()
    return out_clean


def main() -> int:
    ds = PosterDataset()
    out_root = default_outputs_root() / "anime_depth_validation"
    out_root.mkdir(parents=True, exist_ok=True)

    engine = AnimeDepthEngine(device="cuda")
    shared_budget = VisionAssistBudget(max_calls=20, max_calls_per_image=1)
    summary: dict[str, dict] = {}

    for aid, expected_style in ANIME_BENCHMARKS:
        clean_dir = _ensure_clean_scene(aid, ds, vision_budget=shared_budget, task_id=aid)
        cfg = AnimeDepthConfig.anti_tear_debug(device="cuda")
        res = engine.process_from_dirs(clean_dir, cfg=cfg, task_id=aid, vision_budget=shared_budget)
        exp_dir = out_root / aid
        engine.export(exp_dir, res, clean_scene_path=clean_dir / "clean_scene.png")

        m = res.metrics
        assert m["peak_vram_mb"] < 4200.0, f"{aid}: peak VRAM exceeded 6GB margin ({m['peak_vram_mb']})"
        if expected_style is not None:
            assert m["backdrop_style"] == expected_style, (
                f"{aid}: expected backdrop_style={expected_style}, got {m['backdrop_style']}"
            )
            if expected_style == "graphic_flat":
                assert m["bg_allow_depth_warp"] is False, f"{aid}: graphic_flat must lock bg_scene warp"

        # Check every character cel layer has allow_depth_warp=False and 0 intra-layer pixel stretch
        cel_layers = [ly for ly in res.sharp_stack.layers if (not ly.is_background and not ly.is_rigid)]
        warp_max_diff = 0
        for cel in cel_layers:
            assert cel.allow_depth_warp is False, f"{aid}/{cel.name}: anime cel layer must lock shape"
            cel_only = MultiLayerStack(res.sharp_stack.canvas_width, res.sharp_stack.canvas_height, [cel], "test")
            for yaw in (-10.0, 10.0):
                v_on = render_multilayer_parallax_view(
                    cel_only, yaw_deg=yaw, max_shift_ratio=cfg.max_shift_ratio, enable_per_layer_depth=True, preview_max_dim=960
                )
                v_off = render_multilayer_parallax_view(
                    cel_only, yaw_deg=yaw, max_shift_ratio=cfg.max_shift_ratio, enable_per_layer_depth=False, preview_max_dim=960
                )
                diff = int(np.max(np.abs(v_on.astype(np.int16) - v_off.astype(np.int16))))
                warp_max_diff = max(warp_max_diff, diff)
        assert warp_max_diff == 0, f"{aid}: anime cel layer warped internally (diff={warp_max_diff})"

        # Check bg_scene has zero transparent holes
        bg_ly = res.sharp_stack.layers[0]
        assert int(bg_ly.rgba[:, :, 3].min()) == 255, f"{aid}: transparent hole on bg_scene"
        write_image_rgb(exp_dir / "bg_inpainted_check.png", bg_ly.rgba[:, :, :3])

        # Verify manifest reload compatibility with PosterLabController
        ctrl = PosterLabController.__new__(PosterLabController)
        ctrl._last_anime_result = None
        ctrl._last_anime_asset_id = None
        ctrl.load_cached_anime_depth(str(exp_dir), webgl_use_blur=False)
        assert ctrl._last_anime_result is not None
        for orig_ly, rel_ly in zip(res.sharp_stack.layers, ctrl._last_anime_result.sharp_stack.layers):
            assert orig_ly.allow_depth_warp == rel_ly.allow_depth_warp, (
                f"{aid}/{orig_ly.name}: allow_depth_warp drifted after reload!"
            )

        summary[aid] = {
            "clean_dir": str(clean_dir),
            "metrics": m,
            "backdrop_info": res.report.get("backdrop_info"),
            "cel_internal_warp_diff": warp_max_diff,
            "layers": res.report["layers"],
        }
        print(
            f"[OK] {aid:28s} | style={m['backdrop_style']:16s} | strat={m['strategy']:17s} "
            f"| layers={m['spatial_layer_count']}+{m['total_layer_count']-m['spatial_layer_count']} "
            f"| bg_warp={str(m['bg_allow_depth_warp']):5s} | cel_warp_diff={warp_max_diff} "
            f"| VRAM={m['peak_vram_mb']:6.1f}MiB | {m['total_time_ms']/1000:.2f}s",
            flush=True,
        )

    engine.unload_gpu_models()
    report_path = out_root / "benchmark_report.json"
    summary["_vision_budget"] = shared_budget.to_dict()
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Track 2 Anime Multiplane Verification report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
