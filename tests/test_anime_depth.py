from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from poster_engine.lab.app import PosterLabController
from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view
from poster_engine.layers.anime_depth import (
    AnimeDepthConfig,
    AnimeDepthEngine,
    build_anime_multiplane_strata,
    classify_anime_backdrop,
    prune_distant_background_islands,
    refine_anime_cel_alpha,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack
from poster_engine.layers.vision_assist import DeepSeekVisionSubjectAuditor, VisionAssistConfig


class TestAnimeDepthEngine(unittest.TestCase):
    def test_classify_anime_backdrop_distinguishes_white_flat_and_scenic(self) -> None:
        h, w = 240, 180
        subj = np.zeros((h, w), dtype=np.float32)
        subj[60:200, 50:130] = 1.0

        # 1. Pure white paper (e.g. Slam Dunk) -> graphic_flat
        white_bg = np.full((h, w, 3), 248, dtype=np.uint8)
        white_bg[60:200, 50:130] = (180, 40, 40)
        st_white, _ = classify_anime_backdrop(white_bg, subj)
        self.assertEqual(st_white, "graphic_flat")

        # 2. Solid flat teal graphic (e.g. Edgerunners) -> graphic_flat
        flat_teal = np.full((h, w, 3), (32, 130, 145), dtype=np.uint8)
        flat_teal[60:200, 50:130] = (230, 210, 40)
        st_teal, _ = classify_anime_backdrop(flat_teal, subj)
        self.assertEqual(st_teal, "graphic_flat")

        # 3. Rich high-texture painterly scenery -> painterly_scenic
        rng = np.random.default_rng(7)
        scenic = rng.integers(30, 230, size=(h, w, 3), dtype=np.uint8)
        st_scenic, _ = classify_anime_backdrop(scenic, subj)
        self.assertEqual(st_scenic, "painterly_scenic")

    def test_refine_anime_cel_alpha_trims_haze_without_hurting_core(self) -> None:
        a = np.array([[0.0, 0.05, 0.5, 0.95, 1.0]], dtype=np.float32)
        ref = refine_anime_cel_alpha(a, edge_tightness=0.08)
        self.assertEqual(float(ref[0, 0]), 0.0)
        self.assertEqual(float(ref[0, 1]), 0.0)
        self.assertAlmostEqual(float(ref[0, 2]), 0.5, places=4)
        self.assertEqual(float(ref[0, 3]), 1.0)
        self.assertEqual(float(ref[0, 4]), 1.0)

    def test_multiplane_strata_keeps_single_character_intact_and_splits_separated_islands(self) -> None:
        h, w = 240, 200
        # 1. Single connected character with huge internal depth jump -> MUST stay 2-plane intact!
        subj1 = np.zeros((h, w), dtype=np.float32)
        subj1[30:210, 50:150] = 1.0
        d1 = np.full((h, w), 0.15, dtype=np.float32)
        d1[30:120, 50:150] = 0.92
        d1[120:210, 50:150] = 0.25
        alphas1, names1, meta1 = build_anime_multiplane_strata(subj1, d1)
        self.assertEqual(meta1["strategy"], "anime_cel_2plane")
        self.assertEqual(names1, ["bg_scene", "fg_character"])
        self.assertEqual(len(alphas1), 2)

        # 2. Two disconnected character islands (far midground top-left vs near foreground bottom-right) -> 3-plane!
        subj2 = np.zeros((h, w), dtype=np.float32)
        subj2[25:105, 20:80] = 1.0  # distant bandmate / giant
        subj2[115:230, 105:185] = 1.0  # foreground hero
        d2 = np.full((h, w), 0.12, dtype=np.float32)
        d2[25:105, 20:80] = 0.38
        d2[115:230, 105:185] = 0.88
        alphas2, names2, meta2 = build_anime_multiplane_strata(subj2, d2)
        self.assertEqual(meta2["strategy"], "anime_cel_3plane")
        self.assertEqual(names2, ["bg_scene", "mid_character", "fg_character"])
        self.assertGreater(float(alphas2[1][40:90, 30:70].mean()), 0.95)
        self.assertLess(float(alphas2[1][130:210, 120:170].max()), 0.05)
        self.assertGreater(float(alphas2[2][130:210, 120:170].mean()), 0.95)

        # 3. None subject -> safe_single_plane
        alphas0, names0, meta0 = build_anime_multiplane_strata(None, d2)
        self.assertEqual(meta0["strategy"], "safe_single_plane")
        self.assertEqual(names0, ["scene_plane"])
        self.assertEqual(len(alphas0), 1)

    def test_white_graphic_poster_locks_background_warp_and_preserves_clean_white_infill(self) -> None:
        h, w = 200, 160
        clean = np.full((h, w, 3), 250, dtype=np.uint8)
        clean[40:170, 40:120] = (200, 35, 35)  # bold anime character on pure white paper
        raw_d = np.full((h, w), 0.15, dtype=np.float32)
        raw_d[40:170, 40:120] = 0.85
        subj = np.zeros((h, w), dtype=np.float32)
        subj[40:170, 40:120] = 1.0
        title = np.zeros((h, w, 4), dtype=np.uint8)
        title[165:190, 20:140] = (20, 20, 20, 255)

        engine = AnimeDepthEngine(device="cpu")
        cfg = AnimeDepthConfig.anti_tear_debug(device="cpu", inpaint_backend="opencv_fast")
        res = engine.process_clean_scene(
            clean,
            title_rgba=title,
            cfg=cfg,
            precomputed_raw_depth=raw_d,
            precomputed_near_is_larger=True,
            precomputed_subject_alpha=subj,
        )
        self.assertEqual(res.backdrop_style, "graphic_flat")
        bg_ly = res.sharp_stack.layers[0]
        fg_ly = res.sharp_stack.layers[1]
        self.assertFalse(bg_ly.allow_depth_warp)
        self.assertFalse(fg_ly.allow_depth_warp)
        # Background infill behind red character MUST stay clean white (no muddy gray smudges!)
        self.assertGreater(float(bg_ly.rgba[45:165, 45:115, :3].mean()), 240.0)

        # Export & reload via PosterLabController preserves allow_depth_warp exactly
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "anime_bundle"
            engine.export(out_dir, res)
            ctrl = PosterLabController.__new__(PosterLabController)
            ctrl._last_anime_result = None
            ctrl._last_anime_asset_id = None
            ctrl.load_cached_anime_depth(str(out_dir), webgl_use_blur=False)
            assert ctrl._last_anime_result is not None
            for a, b in zip(res.sharp_stack.layers, ctrl._last_anime_result.sharp_stack.layers):
                self.assertEqual(a.allow_depth_warp, b.allow_depth_warp)

    def test_anime_vision_assist_rescues_missed_character_locally(self) -> None:
        h, w = 240, 200
        rng = np.random.default_rng(11)
        clean = rng.integers(30, 200, size=(h, w, 3), dtype=np.uint8)
        subj = np.zeros((h, w), dtype=np.float32)
        subj[40:200, 100:180] = 1.0  # right character already extracted
        raw_d = np.full((h, w), 0.15, dtype=np.float32)
        raw_d[40:200, 100:180] = 0.85
        raw_d[50:140, 15:75] = 0.45

        class _FakeSeg:
            auto_unload = True

            def predict_alpha(self, crop_rgb: np.ndarray, depth_closeness=None):
                ch, cw = crop_rgb.shape[:2]
                yy, xx = np.ogrid[:ch, :cw]
                oval = (((yy - ch / 2.0) / (ch * 0.28)) ** 2 + ((xx - cw / 2.0) / (cw * 0.28)) ** 2) <= 1.0
                return oval.astype(np.float32), {"mock": True}

            def unload(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            def _post_anime(url, headers, payload, timeout):
                self.assertIn("anime", payload["messages"][0]["content"].lower())
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "include_box_ids": [],
                                        "exclude_box_ids": [],
                                        "missed_subject_boxes": [[75, 210, 375, 580]],
                                    }
                                )
                            },
                        }
                    ]
                }

            va_cfg = VisionAssistConfig(mode="per_image", domain="anime", api_key="k", cache_dir=tmp)
            auditor = DeepSeekVisionSubjectAuditor(va_cfg, http_post=_post_anime)
            cfg = AnimeDepthConfig.anti_tear_debug(
                device="cpu", inpaint_backend="opencv_fast", vision_assist=va_cfg
            )
            res = AnimeDepthEngine(device="cpu").process_clean_scene(
                clean,
                cfg=cfg,
                task_id="anime_missed_test",
                vision_auditor=auditor,
                precomputed_raw_depth=raw_d,
                precomputed_near_is_larger=True,
                precomputed_subject_alpha=subj,
                local_segmenter=_FakeSeg(),
            )
            assert res.subject_alpha is not None
            # Left missed character center rescued, and raw corner stays 0
            self.assertGreater(float(res.subject_alpha[85:105, 35:55].mean()), 0.85)
            self.assertLess(float(res.subject_alpha[52, 17]), 0.05)
            # Disconnected left & right islands promoted to rigid 3-plane cel stack with 0 internal warp!
            self.assertEqual(res.metrics["strategy"], "anime_cel_3plane")
            for cel in [ly for ly in res.sharp_stack.layers if not ly.is_background and not ly.is_rigid]:
                self.assertFalse(cel.allow_depth_warp)
                s_one = MultiLayerStack(w, h, [cel], "test")
                v1 = render_multilayer_parallax_view(s_one, yaw_deg=10.0, max_shift_ratio=0.01, enable_per_layer_depth=True)
                v2 = render_multilayer_parallax_view(s_one, yaw_deg=10.0, max_shift_ratio=0.01, enable_per_layer_depth=False)
                self.assertEqual(int(np.max(np.abs(v1.astype(np.int16) - v2.astype(np.int16)))), 0)

    def test_prune_distant_background_island_prevents_background_titan_decapitation(self) -> None:
        h, w = 300, 200
        # Hero standing in near foreground bottom (depth=0.78, area=6000)
        subj = np.zeros((h, w), dtype=np.float32)
        subj[180:290, 70:130] = 1.0
        # Stray background giant head grabbed at top sky (depth=0.14, area=900)
        subj[20:50, 85:115] = 1.0

        d = np.full((h, w), 0.18, dtype=np.float32)
        d[180:290, 70:130] = 0.78
        d[20:50, 85:115] = 0.14  # clearly far background!

        pruned, info = prune_distant_background_islands(subj, d)
        self.assertEqual(info["pruned_count"], 1)
        # Distant background head MUST be pruned back to bg_scene (alpha == 0)
        self.assertEqual(float(pruned[20:50, 85:115].max()), 0.0)
        # Near foreground hero MUST remain 100% intact
        self.assertGreater(float(pruned[185:285, 75:125].mean()), 0.99)


if __name__ == "__main__":
    unittest.main()
