"""Unit tests for Track 1: Live-Action Cinema Depth & Linear-Light Optical Bokeh Engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from poster_engine.io_utils import write_image_rgb, write_json
from poster_engine.lab.multilayer_webgl import build_multilayer_webgl_html, render_multilayer_parallax_view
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

    def test_character_mode_never_splits_high_span_subject_and_safe_single_plane_fallback(self) -> None:
        h, w = 200, 180
        clean = np.full((h, w, 3), (40, 60, 90), dtype=np.uint8)
        clean[30:170, 50:130] = (190, 150, 130)

        # Subject spans huge internal depth range (0.15 -> 0.95, span=0.80 > 0.36)
        raw_d = np.full((h, w), 0.10, dtype=np.float32)
        raw_d[30:100, 50:130] = 0.95
        raw_d[100:170, 50:130] = 0.20

        subj = np.zeros((h, w), dtype=np.float32)
        subj[30:170, 50:130] = 1.0

        engine = LiveActionDepthEngine(device="cpu")
        cfg = LiveActionDepthConfig.anti_tear_debug(device="cpu", inpaint_backend="opencv_fast")

        # 1. Valid subject -> MUST stay intact as subject_locked_2plane with allow_depth_warp=False
        res = engine.process_clean_scene(
            clean,
            cfg=cfg,
            precomputed_raw_depth=raw_d,
            precomputed_near_is_larger=True,
            precomputed_subject_alpha=subj,
        )
        self.assertEqual(res.metrics["strategy"], "subject_locked_2plane")
        self.assertEqual(res.metrics["spatial_layer_count"], 2)
        fg = next(ly for ly in res.sharp_stack.layers if ly.name == "fg_subject")
        bg = next(ly for ly in res.sharp_stack.layers if ly.name == "bg_scene")
        self.assertFalse(fg.allow_depth_warp)
        self.assertFalse(fg.is_rigid)
        self.assertTrue(bg.allow_depth_warp)

        # 2. Invalid/empty subject -> MUST degrade safely to safe_single_plane (1 spatial layer)
        empty_subj = np.zeros((h, w), dtype=np.float32)
        res_fallback = engine.process_clean_scene(
            clean,
            cfg=cfg,
            precomputed_raw_depth=raw_d,
            precomputed_near_is_larger=True,
            precomputed_subject_alpha=empty_subj,
        )
        self.assertEqual(res_fallback.metrics["strategy"], "safe_single_plane")
        self.assertEqual(res_fallback.metrics["spatial_layer_count"], 1)
        self.assertEqual(res_fallback.sharp_stack.layers[0].name, "scene_plane")

    def test_allow_depth_warp_false_locks_character_shape_in_cpu_webgl_and_uniform_bokeh(self) -> None:
        h, w = 160, 160
        bg_rgba = np.full((h, w, 4), (30, 50, 110, 255), dtype=np.uint8)
        bg_d = np.full((h, w), 0.15, dtype=np.float32)

        # Crisp checkerboard character with wildly varying internal depth map (face=0.80, shoulder=0.15)
        yy, xx = np.indices((h, w))
        checker = (((yy // 6) + (xx // 6)) % 2).astype(np.uint8)
        fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg_rgba[30:130, 45:115, :3] = np.where(checker[30:130, 45:115, None] > 0, 230, 40)
        fg_rgba[30:130, 45:115, 3] = 255
        wild_d = np.full((h, w), 0.80, dtype=np.float32)
        wild_d[80:, :] = 0.15  # lower half has completely different depth

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=[
                ParallaxLayer("bg_scene", bg_rgba, closeness=0.15, is_background=True, is_rigid=False, depth_map_01=bg_d, allow_depth_warp=True),
                ParallaxLayer("fg_subject", fg_rgba, closeness=0.80, is_background=False, is_rigid=False, depth_map_01=wild_d, allow_depth_warp=False),
            ],
            source_type="live_action_depth_layers",
        )

        # 1. CPU parallax: fg_subject alone must have 0 diff between per_layer_depth=True and False
        fg_only = MultiLayerStack(w, h, [stack.layers[1]], source_type="test")
        v_with = render_multilayer_parallax_view(fg_only, yaw_deg=12.0, max_shift_ratio=0.02, enable_per_layer_depth=True)
        v_without = render_multilayer_parallax_view(fg_only, yaw_deg=12.0, max_shift_ratio=0.02, enable_per_layer_depth=False)
        self.assertEqual(int(np.max(np.abs(v_with.astype(np.int16) - v_without.astype(np.int16)))), 0)

        # 2. WebGL HTML: fg_subject must NOT encode a depth texture and must serialize allow_depth_warp=false
        import html as html_mod

        html_out = html_mod.unescape(build_multilayer_webgl_html(stack, max_shift_ratio=0.008))
        self.assertIn('"name": "fg_subject"', html_out)
        self.assertIn('"allow_depth_warp": false', html_out)
        self.assertIn('"depth_src": ""', html_out)

        # 3. Uniform character bokeh: focused at closeness=0.80 -> BOTH face (y<80) and shoulder (y>=80) stay sharp!
        b_stack, dof_rgb = render_layered_cinema_bokeh(stack, focus_depth=0.80, aperture=0.85, max_bokeh_radius_px=14)
        self.assertFalse(b_stack.layers[1].allow_depth_warp)
        # Shoulder checkerboard contrast must remain intact (not blurred even though wild_d[80:]=0.15!)
        shoulder_std = float(np.std(dof_rgb[90:120, 55:105, 0]))
        self.assertGreater(shoulder_std, 80.0, "Character shoulder must stay uniformly sharp at layer closeness")

    def test_manifest_export_and_reload_preserve_allow_depth_warp(self) -> None:
        from poster_engine.lab.app import PosterLabController

        h, w = 160, 140
        clean = np.full((h, w, 3), (45, 55, 75), dtype=np.uint8)
        clean[30:130, 35:105] = (200, 160, 140)
        raw_d = np.full((h, w), 0.2, dtype=np.float32)
        raw_d[30:130, 35:105] = 0.8
        subj = np.zeros((h, w), dtype=np.float32)
        subj[30:130, 35:105] = 1.0

        engine = LiveActionDepthEngine(device="cpu")
        res = engine.process_clean_scene(
            clean,
            cfg=LiveActionDepthConfig.anti_tear_debug(device="cpu", inpaint_backend="opencv_fast"),
            precomputed_raw_depth=raw_d,
            precomputed_near_is_larger=True,
            precomputed_subject_alpha=subj,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle"
            engine.export(out_dir, res)
            ctrl = PosterLabController.__new__(PosterLabController)
            ctrl._last_live_result = None
            ctrl._last_live_asset_id = None
            ctrl.load_cached_live_depth(str(out_dir), webgl_use_bokeh=False)
            assert ctrl._last_live_result is not None
            reloaded_fg = next(ly for ly in ctrl._last_live_result.sharp_stack.layers if ly.name == "fg_subject")
            reloaded_bg = next(ly for ly in ctrl._last_live_result.sharp_stack.layers if ly.name == "bg_scene")
            self.assertFalse(reloaded_fg.allow_depth_warp)
            self.assertTrue(reloaded_bg.allow_depth_warp)

    def test_person_completeness_guard_rescues_decapitated_body_without_pulling_bg_person(self) -> None:
        from poster_engine.layers.subject_seg import PersonInstance, complete_subject_alpha_with_persons

        h, w = 240, 240
        img = np.full((h, w, 3), (20, 25, 45), dtype=np.uint8)

        # Partially cut person (left): head y=[30:70], torso y=[70:170], x=[30:90]
        # Global subject_alpha ONLY captured the head (35% overlap -> triggers rescue!)
        subj = np.zeros((h, w), dtype=np.float32)
        subj[30:72, 35:85] = 1.0  # head only

        p_cut_mask = np.zeros((h, w), dtype=np.float32)
        p_cut_mask[30:170, 30:90] = 0.92
        p_cut = PersonInstance(
            bbox_xyxy=(30, 30, 90, 170),
            score=0.85,
            mask_prob=p_cut_mask,
        )

        # Unrelated distant background person (right): overlap=0% -> MUST NOT be pulled in
        p_bg_mask = np.zeros((h, w), dtype=np.float32)
        p_bg_mask[50:150, 170:220] = 0.95
        p_bg = PersonInstance(
            bbox_xyxy=(170, 50, 220, 150),
            score=0.90,
            mask_prob=p_bg_mask,
        )

        # Fake zoomed local segmenter returning crisp silhouette of head + torso + extended arm
        class _FakeLocalSeg:
            auto_unload = True

            def predict_alpha(self, crop_rgb: np.ndarray):
                ch, cw = crop_rgb.shape[:2]
                out = np.zeros((ch, cw), dtype=np.float32)
                # Fill interior corresponding to the person + outstretched arm connected to head
                out[10 : ch - 10, 5 : cw - 10] = 1.0
                return out, {"mock": True}

        completed, info = complete_subject_alpha_with_persons(
            img,
            subj,
            [p_cut, p_bg],
            segmenter=_FakeLocalSeg(),
        )
        self.assertEqual(info["persons_checked"], 2)
        self.assertEqual(info["partially_cut_rescued"], 1)
        self.assertEqual(info["local_crops_run"], 1)
        # Head AND torso of partially cut person must now both be solid foreground!
        self.assertGreater(float(completed[45:65, 45:75].mean()), 0.95)
        self.assertGreater(float(completed[110:150, 45:75].mean()), 0.90)
        # Outstretched arm (to the left of the Mask R-CNN box, x=15..28) also rescued by local crop!
        self.assertGreater(float(completed[90:120, 12:28].mean()), 0.90)
        # Unrelated background person must remain untouched background!
        self.assertLess(float(completed[60:140, 175:215].max()), 0.05)


if __name__ == "__main__":
    unittest.main()
