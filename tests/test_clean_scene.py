"""Unit tests for the standalone Clean Scene / Title Removal Inpainting Engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from poster_engine.io_utils import compute_sha256, write_image_rgb, write_image_rgba, write_json
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    bridge_billing_block_boxes,
    build_nontitle_removal_mask,
    build_title_removal_mask,
    cluster_mask_regions,
    find_existing_title_dir,
    match_local_film_grain,
)
from poster_engine.ocr.paddle_ocr import OCRResult


class TestCleanSceneModule(unittest.TestCase):
    def test_drop_shadow_halo_detected_without_swallowing_distant_dark_object(self) -> None:
        h, w = 220, 320
        bg = np.full((h, w, 3), (145, 165, 195), dtype=np.uint8)
        # Unrelated distant dark object that must stay untouched
        bg[15:55, 240:300] = (20, 22, 26)

        # Draw white bold letter bar with dark drop shadow shifted (+7, +7)
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[90:120, 80:190] = 1.0
        # Paint dark drop shadow on image behind & around letter
        bg[96:128, 86:198] = (45, 50, 58)
        # Paint bright white letter on top
        bg[90:120, 80:190] = (248, 248, 250)

        mask, halo, meta = build_title_removal_mask(
            bg,
            alpha,
            enable_shadow_halo_detection=True,
            halo_sensitivity=1.0,
            stroke_dilation_scale=1.0,
        )
        self.assertTrue(meta["has_title_pixels"])
        self.assertGreater(int(np.count_nonzero(halo)), 80, "Drop shadow halo should be detected")
        # Shadow bottom-right corner outside base letter must be covered
        self.assertEqual(int(mask[125, 194]), 255)
        # Distant unrelated dark block must remain untouched
        self.assertEqual(int(np.count_nonzero(mask[15:55, 240:300])), 0)

    def test_colored_outer_glow_detected_around_yellow_logo(self) -> None:
        h, w = 220, 320
        bg = np.full((h, w, 3), (18, 22, 32), dtype=np.uint8)
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[85:115, 70:230] = 1.0

        # Soft golden-yellow outer glow ring
        glow_mask = cv2.dilate((alpha > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        glow_blur = cv2.GaussianBlur(glow_mask.astype(np.float32), (17, 17), 5.0)
        glow_color = np.asarray([245.0, 200.0, 30.0], dtype=np.float32)
        img = bg.astype(np.float32) * (1.0 - glow_blur[:, :, None] * 0.75) + glow_color * (glow_blur[:, :, None] * 0.75)
        img[alpha > 0.5] = [255.0, 225.0, 45.0]
        img_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)

        mask, halo, _ = build_title_removal_mask(
            img_u8,
            alpha,
            enable_shadow_halo_detection=True,
            halo_sensitivity=1.0,
        )
        self.assertGreater(int(np.count_nonzero(halo)), 120, "Yellow outer glow should be captured")
        self.assertEqual(int(np.count_nonzero(mask[:20, :20])), 0)

    def test_adaptive_dilation_tighter_for_thin_subtitle_than_thick_title(self) -> None:
        h, w = 300, 360
        bg = np.full((h, w, 3), (100, 110, 120), dtype=np.uint8)
        alpha = np.zeros((h, w), dtype=np.float32)
        # Thick display title
        alpha[40:100, 40:300] = 1.0
        # Thin delicate subtitle
        alpha[210:215, 90:250] = 1.0
        bg[alpha > 0.5] = (240, 240, 240)

        _, _, meta = build_title_removal_mask(
            bg,
            alpha,
            region_boxes=[(30, 30, 310, 110), (80, 205, 260, 220)],
            enable_shadow_halo_detection=False,
        )
        self.assertEqual(meta["regions_processed"], 2)
        title_dil = meta["regions"][0]["base_dilation_px"]
        sub_dil = meta["regions"][1]["base_dilation_px"]
        self.assertGreater(title_dil, sub_dil)

    def test_billing_block_horizontal_bridge(self) -> None:
        boxes = [
            {"bbox_xyxy": [40, 820, 110, 838]},
            {"bbox_xyxy": [132, 821, 220, 839]},  # gap = 22px <= 3*18px -> bridge!
            {"bbox_xyxy": [380, 820, 460, 838]},  # gap = 160px > 3*18px -> no bridge
            {"bbox_xyxy": [40, 860, 110, 878]},   # different line -> no bridge
            {"bbox_xyxy": [50, 100, 400, 220]},   # giant box -> ignored
        ]
        bridges = bridge_billing_block_boxes(boxes, h=1000, w=700)
        self.assertEqual(len(bridges), 1)
        xs = [pt[0] for pt in bridges[0]]
        self.assertLessEqual(min(xs), 110.0)
        self.assertGreaterEqual(max(xs), 132.0)

    def test_cluster_mask_regions_separates_distant_top_and_bottom_blocks(self) -> None:
        mask = np.zeros((1600, 1000), dtype=np.uint8)
        mask[60:110, 200:700] = 255    # top cast line
        mask[1450:1540, 120:880] = 255 # bottom billing block
        crops = cluster_mask_regions(mask, min_context_px=120, max_crop_side=1280)
        self.assertEqual(len(crops), 2)
        # First crop near top, second near bottom, neither covers full 1600px height
        for x0, y0, x1, y1 in crops:
            self.assertLess(y1 - y0, 900)

    def test_film_grain_matching_preserves_non_mask_and_skips_smooth_bg(self) -> None:
        h, w = 160, 160
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[50:110, 50:110] = 255

        # Smooth background: grain matching should skip
        smooth = np.full((h, w, 3), 120, dtype=np.uint8)
        _, meta_smooth = match_local_film_grain(smooth, smooth.copy(), mask)
        self.assertFalse(meta_smooth["applied"])

        # Grainy photographic background with smooth inpainted hole
        rng = np.random.default_rng(7)
        grainy = np.clip(120 + rng.normal(0, 7.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
        inpainted = grainy.copy()
        inpainted[mask > 0] = 120
        out, meta_grain = match_local_film_grain(grainy, inpainted, mask)
        self.assertTrue(meta_grain["applied"])
        # Bit-for-bit identical outside mask
        self.assertEqual(int(np.max(np.abs(out[mask == 0].astype(np.int16) - grainy[mask == 0].astype(np.int16)))), 0)

    def test_clean_scene_engine_scopes_immutability_and_export(self) -> None:
        h, w = 240, 200
        # Textured gradient poster
        yy, xx = np.indices((h, w))
        base = np.stack(
            [
                np.clip(50 + yy * 0.5, 0, 255),
                np.clip(70 + xx * 0.4, 0, 255),
                np.clip(110 + (yy + xx) * 0.15, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)

        # Synthetic title + non-title credit line
        poster = base.copy()
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        poster[60:90, 40:160] = (245, 220, 80)
        title_rgba[60:90, 40:160] = (245, 220, 80, 255)
        poster[195:210, 30:170] = (230, 230, 230)  # credit line

        # Mock OCR returning both title box and credit box
        mock_ocr = MagicMock()
        mock_ocr.analyze.return_value = OCRResult(
            engine="mock",
            ocr_preset="mock",
            det_model="mock",
            rec_model="mock",
            inference_time_ms=1.0,
            input_scale=1.0,
            boxes=[
                {
                    "text": "TITLE",
                    "bbox_xyxy": [40, 60, 160, 90],
                    "polygon": [[40, 60], [160, 60], [160, 90], [40, 90]],
                    "protected": True,
                },
                {
                    "text": "CREDITS LINE",
                    "bbox_xyxy": [30, 195, 170, 210],
                    "polygon": [[30, 195], [170, 195], [170, 210], [30, 210]],
                    "protected": True,
                },
            ],
            raw_output={},
            hard_mask=np.zeros((h, w), np.uint8),
            soft_mask=np.zeros((h, w), np.uint8),
            visualization=poster.copy(),
            detection_failed=False,
            detected_boxes=2,
            recognized_boxes=2,
            recognition_failed_boxes=0,
            text_coverage_ratio=0.1,
        )

        engine = PosterCleanSceneEngine(device="cpu")
        engine._ocr_engine = mock_ocr

        # 1. title_only: removes title, leaves credit line untouched, non_mask_max_diff == 0
        res_title = engine.clean_from_title_layer(
            poster,
            title_rgba,
            cfg=CleanSceneConfig(removal_scope="title_only", inpaint_backend="opencv_fast", device="cpu"),
        )
        self.assertEqual(res_title.metrics["non_mask_max_diff"], 0)
        self.assertTrue(res_title.metrics["non_mask_immutable"])
        self.assertEqual(int(np.count_nonzero(res_title.extra_text_removal_mask)), 0)
        self.assertGreater(res_title.metrics["recomp_psnr_db"], 35.0)
        # Credit line untouched
        self.assertTrue(np.array_equal(res_title.clean_scene_rgb[195:210, 30:170], poster[195:210, 30:170]))

        # 2. non_title_only: removes credit line, strictly preserves title pixels!
        res_nontitle = engine.clean_from_title_layer(
            poster,
            title_rgba,
            cfg=CleanSceneConfig(
                removal_scope="non_title_only",
                inpaint_backend="opencv_fast",
                device="cpu",
                use_hisam_for_large_nontitle=False,
            ),
        )
        self.assertEqual(res_nontitle.metrics["non_mask_max_diff"], 0)
        self.assertEqual(int(np.count_nonzero(res_nontitle.final_removal_mask[60:90, 40:160])), 0)
        self.assertTrue(np.array_equal(res_nontitle.clean_scene_rgb[60:90, 40:160], poster[60:90, 40:160]))
        self.assertGreater(int(np.count_nonzero(res_nontitle.extra_text_removal_mask[195:210, 30:170])), 100)

        # 3. all_text + export + find_existing_title_dir SHA check
        res_all = engine.clean_from_title_layer(
            poster,
            title_rgba,
            cfg=CleanSceneConfig(
                removal_scope="all_text",
                inpaint_backend="opencv_fast",
                device="cpu",
                use_hisam_for_large_nontitle=False,
            ),
        )
        self.assertEqual(res_all.metrics["non_mask_max_diff"], 0)
        self.assertGreater(res_all.metrics["title_mask_pixels"], 0)
        self.assertGreater(res_all.metrics["extra_text_pixels"], 0)

    def test_boxed_studio_plaque_erases_full_badge_region(self) -> None:
        h, w = 300, 320
        bg = np.full((h, w, 3), (35, 30, 70), dtype=np.uint8)
        # Solid red MARVEL plaque with white text inside
        bg[100:160, 80:220] = (220, 20, 25)
        bg[114:146, 95:205] = (248, 248, 248)

        mock_ocr = MagicMock()
        mock_ocr.analyze.return_value = OCRResult(
            engine="mock",
            ocr_preset="mock",
            det_model="mock",
            rec_model="mock",
            inference_time_ms=1.0,
            input_scale=1.0,
            boxes=[
                {
                    "text": "MARVELSTUDIOS",
                    "bbox_xyxy": [92, 110, 208, 150],
                    "polygon": [[92, 110], [208, 110], [208, 150], [92, 150]],
                    "protected": True,
                },
            ],
            raw_output={},
            hard_mask=np.zeros((h, w), np.uint8),
            soft_mask=np.zeros((h, w), np.uint8),
            visualization=bg.copy(),
            detection_failed=False,
            detected_boxes=1,
            recognized_boxes=1,
            recognition_failed_boxes=0,
            text_coverage_ratio=0.05,
        )
        mask, _, _ = build_nontitle_removal_mask(
            bg,
            ocr_engine=mock_ocr,
            use_hisam_for_large_nontitle=False,
            device="cpu",
        )
        # Both white interior AND surrounding red plaque border must be covered
        self.assertEqual(int(mask[103, 140]), 255)
        self.assertEqual(int(mask[156, 140]), 255)
        self.assertEqual(int(mask[130, 84]), 255)

    def test_export_and_sha_title_dir_discovery(self) -> None:
        h, w = 180, 160
        poster = np.full((h, w, 3), (80, 95, 110), dtype=np.uint8)
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        poster[50:80, 30:130] = (240, 220, 90)
        title_rgba[50:80, 30:130] = (240, 220, 90, 255)
        engine = PosterCleanSceneEngine(device="cpu")
        res = engine.clean_from_title_layer(
            poster,
            title_rgba,
            cfg=CleanSceneConfig(removal_scope="title_only", inpaint_backend="opencv_fast", device="cpu"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_path = root / "sample_poster.png"
            write_image_rgb(src_path, poster)

            out_dir = root / "clean_out"
            manifest_path = engine.export(out_dir, src_path, res)
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["width"], w)
            self.assertEqual(manifest["height"], h)
            for fname in manifest["files"].values():
                self.assertTrue((out_dir / fname).is_file(), f"Missing exported file: {fname}")

            # Verify find_existing_title_dir validates SHA-256 strictly and prefers newest mtime
            old_cache = root / "movie_titles" / "sample_poster"
            write_image_rgba(old_cache / "combined_rgba.png", title_rgba)
            write_json(old_cache / "title_manifest.json", {"source_sha256": "wrong_sha"})
            self.assertIsNone(find_existing_title_dir(src_path, outputs_root=root))

            sha = compute_sha256(src_path)
            write_json(old_cache / "title_manifest.json", {"source_sha256": sha})
            found = find_existing_title_dir(src_path, outputs_root=root)
            self.assertEqual(found, old_cache)


if __name__ == "__main__":
    unittest.main()
