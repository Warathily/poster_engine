"""Unit tests for Track 3 Graphic Flat Engine, Automatic Track Router, Card Bundle v2.1.0, and Unified Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from poster_engine.card_bundle import (
    CARD_BUNDLE_PROTOCOL_VERSION,
    CardAssetBundleExporter,
    build_subject_rim_mask,
    build_title_foil_mask,
    load_card_bundle_as_stack,
    validate_card_bundle,
)
from poster_engine.card_pipeline import (
    UnifiedCardConfig,
    UnifiedCardPipeline,
    _clean_dir_matches_source,
    _prepare_working_image,
)
from poster_engine.io_utils import compute_sha256, read_image_rgb, write_image_rgb, write_image_rgba, write_json
from poster_engine.layers.graphic_flat_depth import (
    GraphicFlatConfig,
    GraphicFlatDepthEngine,
    analyze_graphic_backdrop,
    validate_graphic_emblem_mask,
)
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.track_router import (
    TrackRouteDecision,
    classify_poster_track_heuristic,
    extract_poster_style_signals,
    parse_track_route_json,
    resolve_poster_track,
)
from poster_engine.layers.vision_assist import VisionAssistBudget


class TestUnifiedCardPipeline(unittest.TestCase):
    def test_graphic_flat_locked_mode_on_blank_yellow_typography_poster(self) -> None:
        h, w = 240, 160
        # Pure flat yellow backdrop (like The Shining after title removal)
        clean_rgb = np.full((h, w, 3), (240, 210, 35), dtype=np.uint8)
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[80:130, 30:130, :3] = (20, 20, 20)
        title_rgba[80:130, 30:130, 3] = 255

        stats = analyze_graphic_backdrop(clean_rgb)
        self.assertTrue(stats["is_nearly_blank"])
        self.assertTrue(stats["is_uniform_flat"])

        engine = GraphicFlatDepthEngine(device="cpu")
        cfg = GraphicFlatConfig(device="cpu", enable_emblem_cutout=True, enable_title_drop_shadow=True)
        res = engine.process_clean_scene(clean_rgb, title_rgba=title_rgba, cfg=cfg)

        self.assertEqual(res.graphic_mode, "graphic_poster_locked")
        self.assertIsNone(res.subject_alpha)
        self.assertTrue(res.metrics["all_layers_warp_locked"])
        self.assertTrue(all(not ly.allow_depth_warp for ly in res.sharp_stack.layers))
        layer_names = [ly.name for ly in res.sharp_stack.layers]
        self.assertIn("bg_scene", layer_names)
        self.assertIn("title_shadow", layer_names)
        self.assertIn("title_foreground", layer_names)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "t3_export"
            mf = engine.export(out_dir, res)
            self.assertTrue(mf.is_file())
            payload = json.loads(mf.read_text(encoding="utf-8"))
            self.assertEqual(payload["track"], "graphic_flat")
            self.assertTrue(all(not e["allow_depth_warp"] for e in payload["sharp_layers"]))

    def test_graphic_emblem_validation_accepts_compact_and_rejects_fragmented_or_border_hugging(self) -> None:
        h, w = 240, 160
        # 1. Clean compact centered emblem (15% coverage) -> accept
        compact = np.zeros((h, w), dtype=np.float32)
        cv2.circle(compact, (w // 2, h // 2), 34, 1.0, -1)
        ok, reason, _ = validate_graphic_emblem_mask(compact)
        self.assertTrue(ok, reason)

        # 2. Fragmented scatter across canvas -> reject
        frag = np.zeros((h, w), dtype=np.float32)
        for y in range(16, h - 16, 28):
            for x in range(16, w - 16, 28):
                frag[y : y + 10, x : x + 10] = 1.0
        ok_f, reason_f, _ = validate_graphic_emblem_mask(frag)
        self.assertFalse(ok_f)
        self.assertIn("fragmented", reason_f)

        # 3. Full-canvas mask touching all 4 borders -> reject
        huge = np.ones((h, w), dtype=np.float32)
        ok_h, _, _ = validate_graphic_emblem_mask(huge)
        self.assertFalse(ok_h)

        # 4. End-to-end graphic_emblem_2plane with precomputed compact emblem on patterned backdrop
        yy, xx = np.indices((h, w))
        rings = (((np.hypot(xx - w // 2, yy - h // 2) // 6) % 2) * 200 + 30).astype(np.uint8)
        patterned_bg = np.stack([rings, rings, rings], axis=-1)
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[195:225, 25:135, :3] = (245, 245, 245)
        title_rgba[195:225, 25:135, 3] = 255

        engine = GraphicFlatDepthEngine(device="cpu")
        cfg = GraphicFlatConfig(device="cpu", inpaint_backend="opencv_fast")
        res = engine.process_clean_scene(
            patterned_bg,
            title_rgba=title_rgba,
            cfg=cfg,
            precomputed_subject_alpha=compact,
        )
        self.assertEqual(res.graphic_mode, "graphic_emblem_2plane")
        self.assertIsNotNone(res.subject_alpha)
        self.assertTrue(all(not ly.allow_depth_warp for ly in res.sharp_stack.layers))
        self.assertIn("fg_emblem", [ly.name for ly in res.sharp_stack.layers])

    def test_track_router_tiers_parsing_mosaic_guard_budget_and_cache(self) -> None:
        h, w = 256, 192
        # 1. Manual override returns immediately
        img = np.full((h, w, 3), 120, dtype=np.uint8)
        dec_man = resolve_poster_track(img, requested_track="anime", router_backend="heuristic")
        self.assertEqual(dec_man.selected_track, "anime")
        self.assertEqual(dec_man.source, "manual_override")

        # 2. Clean-scene blank guard routes immediately to graphic_flat without calling VLM
        blank_clean = np.full((h, w, 3), (242, 205, 30), dtype=np.uint8)
        vlm_called = {"n": 0}

        def _fake_vlm(_rgb):
            vlm_called["n"] += 1
            return {"track": "live_action", "scene_mode": "character", "backdrop_style": "auto", "confidence": 0.9, "reason": "test"}, 123.0

        dec_blank = resolve_poster_track(
            img,
            requested_track="auto",
            router_backend="qwen3_vl",
            clean_scene_rgb=blank_clean,
            vlm_fn=_fake_vlm,
            use_cache=False,
        )
        self.assertEqual(dec_blank.selected_track, "graphic_flat")
        self.assertEqual(dec_blank.source, "local_graphic_guard")
        self.assertEqual(vlm_called["n"], 0)

        # 3. Regular rectangular photomosaic grid triggers heuristic graphic_flat & post-VLM safety override
        mosaic = np.zeros((h, w, 3), dtype=np.uint8)
        rng = np.random.default_rng(7)
        for y in range(0, h, 12):
            for x in range(0, w, 12):
                mosaic[y : y + 11, x : x + 11] = rng.integers(30, 230, size=3, dtype=np.uint8)
        sig = extract_poster_style_signals(mosaic)
        self.assertGreaterEqual(sig["mosaic_grid_score"], 8.5)
        dec_m = classify_poster_track_heuristic(mosaic, signals=sig)
        self.assertEqual(dec_m.selected_track, "graphic_flat")

        # 4. VLM success + disk cache reuse + DeepSeek budget accounting
        textured = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "route_cache"
            calls = {"n": 0}

            def _vlm_anime(_rgb):
                calls["n"] += 1
                return {
                    "track": "anime",
                    "scene_mode": "character",
                    "backdrop_style": "painterly_scenic",
                    "confidence": 0.94,
                    "reason": "cel shaded anime visual",
                }, 2100.0

            d1 = resolve_poster_track(
                textured, router_backend="qwen3_vl", cache_dir=cdir, use_cache=True, vlm_fn=_vlm_anime
            )
            d2 = resolve_poster_track(
                textured, router_backend="qwen3_vl", cache_dir=cdir, use_cache=True, vlm_fn=_vlm_anime
            )
            self.assertEqual(d1.selected_track, "anime")
            self.assertEqual(d1.anime_backdrop_style, "painterly_scenic")
            self.assertEqual(calls["n"], 1)
            self.assertTrue(d2.cache_hit)
            self.assertEqual(d2.selected_track, "anime")

            # DeepSeek router respects VisionAssistBudget and falls back on malformed JSON
            budget = VisionAssistBudget(max_calls=2, max_calls_per_image=1)

            def _ok_transport(_payload):
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"track":"live_action","scene_mode":"scenic","backdrop_style":"auto","confidence":0.91,"reason":"wide architectural facade"}'
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 28},
                }

            d_ds = resolve_poster_track(
                textured,
                router_backend="deepseek",
                cache_dir=cdir,
                use_cache=False,
                task_id="poster_arch",
                vision_budget=budget,
                deepseek_transport=_ok_transport,
            )
            self.assertEqual(d_ds.selected_track, "live_action")
            self.assertEqual(d_ds.live_scene_mode, "scenic")
            self.assertEqual(budget.calls_used, 1)
            self.assertEqual(budget.total_tokens, 328)

        # 5. parse_track_route_json strips fences & rejects invalid track
        parsed = parse_track_route_json('```json\n{"track":"graphic_flat","confidence":0.88,"reason":"flat"}\n```')
        self.assertEqual(parsed["track"], "graphic_flat")
        with self.assertRaises(ValueError):
            parse_track_route_json('{"track":"invalid_track"}')

    def test_card_bundle_v21_export_validate_zip_and_roundtrip_reload(self) -> None:
        h, w = 180, 120
        bg_rgb = np.full((h, w, 3), (30, 45, 70), dtype=np.uint8)
        bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)

        subj_alpha = np.zeros((h, w), dtype=np.float32)
        cv2.circle(subj_alpha, (w // 2, h // 2), 28, 1.0, -1)
        fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg_rgba[:, :, :3] = (210, 160, 110)
        fg_rgba[:, :, 3] = (subj_alpha * 255).astype(np.uint8)

        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[130:160, 15:105, :3] = (250, 220, 90)
        title_rgba[130:160, 15:105, 3] = 255

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=[
                ParallaxLayer(name="bg_scene", rgba=bg_rgba, closeness=0.15, is_background=True, is_rigid=False, allow_depth_warp=False),
                ParallaxLayer(name="fg_subject", rgba=fg_rgba, closeness=0.65, is_background=False, is_rigid=False, allow_depth_warp=False),
                ParallaxLayer(name="title_foreground", rgba=title_rgba, closeness=0.96, is_background=False, is_rigid=True, allow_depth_warp=False),
            ],
            source_type="test_stack",
        )
        foil = build_title_foil_mask(stack)
        rim = build_subject_rim_mask(subj_alpha)
        self.assertIsNotNone(foil)
        self.assertIsNotNone(rim)
        self.assertGreater(int(foil.max()), 200)
        self.assertGreater(int(rim.max()), 150)

        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "poster.png"
            write_image_rgb(src_p, bg_rgb)
            bdir = Path(tmp) / "bundle_01"
            depth = np.full((h, w), 0.3, dtype=np.float32)
            vis = np.full((h, w, 3), 90, dtype=np.uint8)
            grid = np.full((h, w * 3, 3), 60, dtype=np.uint8)

            out = CardAssetBundleExporter.export(
                bdir,
                asset_id="test_poster",
                source_path=src_p,
                clean_scene_rgb=bg_rgb,
                refined_closeness=depth,
                depth_vis_rgb=vis,
                layer_stack=stack,
                parallax_grid_rgb=grid,
                dof_bokeh_rgb=bg_rgb,
                routing_dict=TrackRouteDecision(requested_track="auto", selected_track="anime").to_dict(),
                track="anime",
                focus_depth=0.65,
                subject_alpha=subj_alpha,
                pack_zip=True,
            )
            ok, errs = validate_card_bundle(bdir)
            self.assertTrue(ok, errs)
            self.assertIsNotNone(out["zip_path"])
            self.assertTrue(out["zip_path"].is_file())

            with zipfile.ZipFile(out["zip_path"]) as zf:
                names = set(zf.namelist())
                self.assertIn("card_manifest.json", names)
                self.assertIn("masks/title_foil_mask.png", names)
                self.assertIn("masks/subject_rim_mask.png", names)
                self.assertEqual(zf.getinfo("card_manifest.json").compress_type, zipfile.ZIP_DEFLATED)
                self.assertEqual(zf.getinfo("masks/title_foil_mask.png").compress_type, zipfile.ZIP_STORED)

            reloaded_stack, manifest = load_card_bundle_as_stack(bdir)
            self.assertEqual(manifest["protocol_version"], CARD_BUNDLE_PROTOCOL_VERSION)
            self.assertEqual(len(reloaded_stack.layers), 3)
            self.assertTrue(all(not ly.allow_depth_warp for ly in reloaded_stack.layers))
            self.assertEqual([ly.name for ly in reloaded_stack.layers], ["bg_scene", "fg_subject", "title_foreground"])

            # Validator catches deleted referenced file
            (bdir / "masks/title_foil_mask.png").unlink()
            ok_bad, errs_bad = validate_card_bundle(bdir)
            self.assertFalse(ok_bad)
            self.assertTrue(any("title_foil_mask" in e for e in errs_bad))

    def test_unified_pipeline_track3_end_to_end_and_sha_cache_guard(self) -> None:
        h, w = 200, 140
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_p = tmp_p / "minimal_poster.png"
            other_p = tmp_p / "other_poster.png"
            clean_rgb = np.full((h, w, 3), (242, 210, 38), dtype=np.uint8)
            poster_rgb = clean_rgb.copy()
            poster_rgb[70:115, 20:120] = (15, 15, 15)
            write_image_rgb(src_p, poster_rgb)
            write_image_rgb(other_p, np.full((h, w, 3), 20, dtype=np.uint8))

            title_dir = tmp_p / "title_dir"
            title_dir.mkdir()
            t_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            t_rgba[70:115, 20:120, :3] = (15, 15, 15)
            t_rgba[70:115, 20:120, 3] = 255
            write_image_rgba(title_dir / "title_rgba.png", t_rgba)

            clean_dir = tmp_p / "clean_dir"
            clean_dir.mkdir()
            write_image_rgb(clean_dir / "clean_scene.png", clean_rgb)
            write_json(
                clean_dir / "clean_scene_manifest.json",
                {
                    "version": "1.0.0",
                    "source_sha256": compute_sha256(src_p),
                    "title_dir": str(title_dir),
                },
            )

            # SHA cache guard rejects mismatched source file
            self.assertTrue(_clean_dir_matches_source(clean_dir, compute_sha256(src_p)))
            self.assertFalse(_clean_dir_matches_source(clean_dir, compute_sha256(other_p)))

            # Unified pipeline auto-routes blank yellow clean_scene -> Track 3 & exports validated v2.1 bundle
            pipe = UnifiedCardPipeline(device="cpu")
            cfg = UnifiedCardConfig(
                requested_track="auto",
                router_backend="heuristic",
                device="cpu",
                export_zip=True,
                validate_export=True,
            )
            res = pipe.run(
                src_p,
                cfg=cfg,
                output_dir=tmp_p / "out_bundle",
                clean_dir=clean_dir,
                title_dir=title_dir,
            )
            self.assertEqual(res.route.selected_track, "graphic_flat")
            self.assertEqual(res.route.source, "local_graphic_guard")
            self.assertTrue(res.bundle_valid, res.validation_errors)
            self.assertTrue(res.zip_path is not None and res.zip_path.is_file())
            self.assertIsNotNone(res.manifest["masks"]["title_foil_mask"])

    def test_prepare_working_image_downscales_oversized_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            small_p = tmp_p / "small.png"
            big_p = tmp_p / "big.png"
            write_image_rgb(small_p, np.full((300, 200, 3), 120, dtype=np.uint8))
            write_image_rgb(big_p, np.full((600, 400, 3), 80, dtype=np.uint8))

            out_small, scaled_small = _prepare_working_image(small_p, 400)
            self.assertFalse(scaled_small)
            self.assertEqual(out_small, small_p)

            out_big, scaled_big = _prepare_working_image(big_p, 300)
            self.assertTrue(scaled_big)
            resized = read_image_rgb(out_big)
            self.assertEqual(resized.shape[:2], (300, 200))

    def test_compact_production_bundle_and_standalone_diagnostics_module(self) -> None:
        from poster_engine.diagnostics import generate_bundle_diagnostics, inspect_card_bundle_zip

        h, w = 180, 120
        bg_rgb = np.full((h, w, 3), (45, 70, 110), dtype=np.uint8)
        bg_rgba = np.concatenate([bg_rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg_rgba[40:130, 30:90, :3] = (230, 190, 140)
        fg_rgba[40:130, 30:90, 3] = 255
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[140:168, 16:104, :3] = (255, 225, 80)
        title_rgba[140:168, 16:104, 3] = 255
        subj_alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=[
                ParallaxLayer(name="bg_scene", rgba=bg_rgba, closeness=0.15, is_background=True, is_rigid=False, allow_depth_warp=False),
                ParallaxLayer(name="fg_subject", rgba=fg_rgba, closeness=0.65, is_background=False, is_rigid=False, allow_depth_warp=False),
                ParallaxLayer(name="title_foreground", rgba=title_rgba, closeness=0.96, is_background=False, is_rigid=True, allow_depth_warp=False),
            ],
            source_type="test_compact",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_p = tmp_p / "poster.png"
            write_image_rgb(src_p, bg_rgb)
            bdir = tmp_p / "compact_bundle"
            out = CardAssetBundleExporter.export(
                bdir,
                asset_id="compact_test",
                source_path=src_p,
                layer_stack=stack,
                routing_dict=TrackRouteDecision(requested_track="auto", selected_track="anime").to_dict(),
                track="anime",
                focus_depth=0.65,
                subject_alpha=subj_alpha,
                include_diagnostics=False,
                pack_zip=True,
            )
            ok, errs = validate_card_bundle(bdir)
            self.assertTrue(ok, errs)
            self.assertEqual(out["manifest"]["bundle_profile"], "production")
            self.assertFalse((bdir / "preview").exists())
            self.assertFalse((bdir / "scene").exists())
            self.assertFalse((bdir / "source").exists())

            with zipfile.ZipFile(out["zip_path"]) as zf:
                names = set(zf.namelist())
                self.assertIn("card_manifest.json", names)
                self.assertIn("layers/00_bg_scene.png", names)
                self.assertIn("masks/title_foil_mask.png", names)
                self.assertFalse(any(n.startswith(("preview/", "scene/", "source/")) for n in names))

            # Standalone diagnostics module generates previews on demand without polluting bundle
            diag = generate_bundle_diagnostics(bdir, preview_max_dim=256)
            self.assertTrue(diag["bundle_valid"])
            self.assertTrue(Path(diag["files"]["parallax_grid"]).is_file())
            self.assertTrue(Path(diag["files"]["layers_contact_sheet"]).is_file())
            self.assertTrue(Path(diag["files"]["dof_bokeh"]).is_file())
            self.assertFalse((bdir / "preview").exists())

            # Also supports inspecting directly from a compact .zip archive
            diag_zip = inspect_card_bundle_zip(out["zip_path"], output_dir=tmp_p / "zip_qa", preview_max_dim=256)
            self.assertTrue(Path(diag_zip["files"]["parallax_grid"]).is_file())


if __name__ == "__main__":
    unittest.main()
