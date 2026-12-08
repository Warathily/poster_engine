"""Unit tests for Track 1: Live-Action Cinema Depth & Linear-Light Optical Bokeh Engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from poster_engine.io_utils import write_image_rgb, write_json
from poster_engine.layers.live_action_depth import (
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    build_floating_title_shadow_rgba,
    estimate_auto_focus_depth,
    find_existing_clean_scene_dir,
    fuse_depth_with_subject,
    make_bokeh_kernel,
    normalize_raw_depth,
    render_layered_cinema_bokeh,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer


class TestLiveActionDepthEngine(unittest.TestCase):
    def test_normalize_raw_depth_handles_both_directions_and_nans(self) -> None:
        raw = np.linspace(1.0, 10.0, 100, dtype=np.float32).reshape(10, 10)
        raw[0, 0] = np.nan

        c_disp = normalize_raw_depth(raw, near_is_larger=True)
        self.assertTrue(np.all(np.isfinite(c_disp)))
        self.assertGreater(float(c_disp[-1, -1]), float(c_disp[1, 1]))

        c_dist = normalize_raw_depth(raw, near_is_larger=False)
        self.assertTrue(np.all(np.isfinite(c_dist)))
        self.assertGreater(float(c_dist[1, 1]), float(c_dist[-1, -1]))

    def test_make_bokeh_kernel_disc_and_hexagon_normalized(self) -> None:
        for shape in ("disc", "hexagon"):
            k = make_bokeh_kernel(9, shape=shape)  # type: ignore[arg-type]
            self.assertEqual(k.shape, (19, 19))
            self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
            self.assertGreaterEqual(float(k.min()), 0.0)
            self.assertGreater(float(k[9, 9]), 0.0)
            # Corners of disc/hexagon must be zero
            self.assertEqual(float(k[0, 0]), 0.0)

    def test_subject_guided_depth_fusion_lifts_foreground_cleanly(self) -> None:
        h, w = 160, 160
        rgb = np.full((h, w, 3), (40, 60, 90), dtype=np.uint8)
        rgb[40:120, 50:110] = (190, 150, 130)

        # Flat noisy depth where subject initially sits barely ahead of bg
        d = np.full((h, w), 0.45, dtype=np.float32)
        d[40:120, 50:110] = 0.48
        d[70:90, 70:90] = 0.25  # simulated dark-jacket depth hole inside hero!

        subj = np.zeros((h, w), dtype=np.float32)
        subj[40:120, 50:110] = 1.0

        fused, meta = fuse_depth_with_subject(
            rgb,
            d,
            subj,
            subject_depth_coherence=0.5,
            subject_depth_separation=0.12,
        )
        self.assertTrue(meta["subject_applied"])
        fg_med = float(np.median(fused[45:115, 55:105]))
        bg_med = float(np.median(fused[:25, :25]))
        self.assertGreater(fg_med - bg_med, 0.15)
        # Internal hole should be stabilized upward toward hero median
        self.assertGreater(float(np.mean(fused[75:85, 75:85])), 0.35)

    def test_layered_cinema_bokeh_zero_foreground_bleeding_and_sharp_titles(self) -> None:
        h, w = 160, 160
        # Background layer: clean deep blue + bright specular white point light at (30, 125)
        bg_rgb = np.full((h, w, 3), (20, 45, 160), dtype=np.uint8)
        bg_rgb[28:33, 123:128] = (255, 255, 255)
        bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        bg_depth = np.full((h, w), 0.12, dtype=np.float32)

        # Foreground hero layer: vivid pure red square at center (z=0.85, strictly in focus!)
        fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg_rgba[50:110, 50:110] = (240, 20, 20, 255)
        fg_depth = np.full((h, w), 0.85, dtype=np.float32)

        # Rigid white title bar at bottom
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[130:145, 30:130] = (250, 250, 250, 255)

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=[
                ParallaxLayer("bg_far", bg_rgba, closeness=0.12, is_background=True, is_rigid=False, depth_map_01=bg_depth),
                ParallaxLayer("fg_subject", fg_rgba, closeness=0.85, is_background=False, is_rigid=False, depth_map_01=fg_depth),
                ParallaxLayer("title_foreground", title_rgba, closeness=0.96, is_background=False, is_rigid=True, depth_map_01=None),
            ],
            source_type="test",
        )

        bokeh_stack, dof_rgb = render_layered_cinema_bokeh(
            stack,
            focus_depth=0.85,
            aperture=0.85,
            max_bokeh_radius_px=14,
            bokeh_shape="disc",
        )

        # 1. Foreground red square stays razor-sharp (in focus)
        self.assertGreater(float(np.mean(dof_rgb[55:105, 55:105, 0])), 235.0)
        # 2. ZERO red bleeding into blue background 4px outside red square!
        left_bg_red = float(np.mean(dof_rgb[55:105, 40:47, 0]))
        self.assertLess(left_bg_red, 26.0, "Foreground red must NEVER bleed into blurred blue background")
        # 3. Specular white point on far background blooms outward into bokeh disc
        self.assertGreater(float(dof_rgb[30, 118, 0]), 40.0, "Background specular dot should bloom into bokeh disc")
        # 4. Rigid title stays 100% razor-sharp
        self.assertTrue(np.array_equal(dof_rgb[132:143, 35:125], np.full((11, 90, 3), 250, dtype=np.uint8)))
        self.assertEqual(len(bokeh_stack.layers), 3)

    def test_floating_title_shadow_and_auto_focus(self) -> None:
        h, w = 120, 120
        title = np.zeros((h, w, 4), dtype=np.uint8)
        title[80:95, 25:95] = (255, 230, 120, 255)
        sh = build_floating_title_shadow_rgba(title, None, opacity=0.4, blur_px=8, offset_xy=(0, 5))
        self.assertIsNotNone(sh)
        assert sh is not None
        self.assertEqual(int(sh[:, :, :3].max()), 0)
        self.assertGreater(int(sh[:, :, 3].max()), 40)

        d = np.full((h, w), 0.2, dtype=np.float32)
        d[20:90, 35:85] = 0.78
        s = np.zeros((h, w), dtype=np.float32)
        s[20:90, 35:85] = 1.0
        z_f, mode = estimate_auto_focus_depth(d, s)
        self.assertEqual(mode, "subject_upper_focus")
        self.assertGreater(z_f, 0.70)

    def test_end_to_end_live_action_pipeline_export_and_discovery(self) -> None:
        h, w = 220, 180
        yy, xx = np.indices((h, w))
        clean = np.stack(
            [
                np.clip(30 + yy * 0.4, 0, 255),
                np.clip(50 + xx * 0.3, 0, 255),
                np.clip(90 + (yy + xx) * 0.2, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        # Distinct central hero
        clean[45:175, 50:130] = (180, 130, 110)

        raw_d = np.full((h, w), 0.15, dtype=np.float32)
        raw_d[120:, :] = 0.45  # mid ground
        raw_d[45:175, 50:130] = 0.85  # foreground hero

        subj = np.zeros((h, w), dtype=np.float32)
        subj[45:175, 50:130] = 1.0

        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[165:185, 30:150] = (245, 220, 90, 255)
        sub_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        sub_rgba[190:200, 50:130] = (230, 230, 230, 255)

        engine = LiveActionDepthEngine(device="cpu")
        cfg = LiveActionDepthConfig(
            device="cpu",
            inpaint_backend="opencv_fast",
            enable_optical_bokeh=True,
            aperture=0.6,
            bokeh_shape="hexagon",
            enable_title_drop_shadow=True,
        )
        res = engine.process_clean_scene(
            clean,
            title_rgba=title_rgba,
            subtitle_rgba=sub_rgba,
            cfg=cfg,
            precomputed_raw_depth=raw_d,
            precomputed_near_is_larger=True,
            precomputed_subject_alpha=subj,
        )
        self.assertGreaterEqual(res.metrics["spatial_layer_count"], 2)
        self.assertTrue(res.metrics["has_title_layer"])
        self.assertTrue(res.metrics["has_subtitle_layer"])
        self.assertEqual(res.dof_bokeh_rgb.shape, (h, w, 3))
        self.assertEqual(res.depth_vis_rgb.shape, (h, w, 3))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "depth_out"
            mf_path = engine.export(out_dir, res)
            self.assertTrue(mf_path.is_file())
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            self.assertEqual(mf["track"], "live_action_cinema")
            self.assertEqual(mf["width"], w)
            self.assertEqual(mf["height"], h)
            for fname in mf["files"].values():
                if fname:
                    self.assertTrue((out_dir / fname).is_file(), f"Missing file: {fname}")
            for le in mf["sharp_layers"]:
                self.assertTrue((out_dir / le["rgba_file"]).is_file())
                if le["depth_16bit_file"]:
                    self.assertTrue((out_dir / le["depth_16bit_file"]).is_file())

            # Test find_existing_clean_scene_dir preference (all_text over title_only)
            d_title = root / "clean_scenes" / "sample_title_only"
            d_all = root / "clean_scenes" / "sample_all_text"
            write_image_rgb(d_title / "clean_scene.png", clean)
            write_json(d_title / "clean_scene_manifest.json", {"ok": True})
            write_image_rgb(d_all / "clean_scene.png", clean)
            write_json(d_all / "clean_scene_manifest.json", {"ok": True})
            self.assertEqual(find_existing_clean_scene_dir("sample", preferred_scope="all_text", outputs_root=root), d_all)
            self.assertEqual(find_existing_clean_scene_dir("sample", preferred_scope="title_only", outputs_root=root), d_title)


if __name__ == "__main__":
    unittest.main()
