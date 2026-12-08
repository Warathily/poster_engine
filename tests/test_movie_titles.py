"""Observable title-layer contracts; GPU integration is run separately."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from poster_engine.typography.title_engine import MovieTitleEngine, TitleExtraction, matte_title_crop
from poster_engine.typography.title_locator import TitleRegion, parse_title_regions


class MovieTitleContracts(unittest.TestCase):
    def test_flat_ink_missing_stroke_is_restored_without_filling_the_counter(self):
        rgb = np.full((100, 100, 3), 20, np.uint8)
        # A hollow letter with a missing prediction on its left vertical stroke.
        cv2.rectangle(rgb, (20, 20), (75, 80), (250, 250, 250), 6)
        probability = np.zeros((100, 100), np.float32)
        probability[17:84, 25:80] = (rgb[17:84, 25:80, 0] > 200) * 0.95
        rgba = matte_title_crop(rgb, probability)
        self.assertEqual(int(rgba[50, 20, 3]), 255)
        self.assertEqual(int(rgba[50, 50, 3]), 0)

    def test_interlocking_main_and_subtitle_rectangles_are_valid(self):
        raw = json.dumps({"regions": [
            {"role": "title", "text": "AVENGERS", "bbox": [175, 710, 805, 875]},
            {"role": "subtitle", "text": "ENDGAME", "bbox": [296, 855, 780, 885]},
        ]})
        self.assertEqual(len(parse_title_regions(raw, 1800, 2700)), 2)

    def test_touching_title_and_subtitle_do_not_overlap_after_rescaling(self):
        raw = json.dumps({"regions": [
            {"role": "title", "text": "THE LORD OF THE RINGS", "bbox": [225, 788, 762, 860]},
            {"role": "subtitle", "text": "THE FELLOWSHIP OF THE RING", "bbox": [225, 860, 762, 891]},
        ]})
        regions = parse_title_regions(raw, 1200, 1758)
        self.assertEqual(regions[0].bbox_xyxy[3], regions[1].bbox_xyxy[1])

    def test_small_subtitle_is_retained_without_promoting_credit_roles(self):
        data = {"regions": [
            {"role": "title", "text": "STAR WARS", "bbox": [100, 600, 900, 750]},
            {"role": "subtitle", "text": "THE FORCE AWAKENS", "bbox": [200, 760, 800, 780]},
        ]}
        regions = parse_title_regions(json.dumps(data), 1200, 1800)
        self.assertEqual([r.text for r in regions], ["STAR WARS", "THE FORCE AWAKENS"])
        self.assertEqual(regions[1].bbox_xyxy, (240, 1368, 960, 1404))
        data["regions"][1]["role"] = "cast_actors"
        with self.assertRaises(ValueError):
            parse_title_regions(json.dumps(data), 1200, 1800)

    def test_ambiguous_overlap_and_malformed_output_do_not_export(self):
        for regions in ([], [
            {"role": "title", "text": "DUNE", "bbox": [100, 500, 800, 700]},
            {"role": "title", "text": "DUNE", "bbox": [200, 650, 600, 720]},
        ], [{"role": "title", "text": "DUNE", "bbox": [-1, 0, 100, 100]}]):
            with self.assertRaises(ValueError):
                parse_title_regions(json.dumps({"regions": regions}), 100, 100)
        with self.assertRaises(ValueError):
            parse_title_regions('{"Regions": []}', 100, 100)

    def test_opaque_ink_does_not_become_transparent_from_low_model_confidence(self):
        rgb = np.full((80, 160, 3), 230, np.uint8)
        rgb[20:60, 30:130] = [30, 70, 120]
        probability = np.zeros((80, 160), np.float32)
        probability[20:60, 30:130] = 0.62
        before = rgb.copy()
        rgba = matte_title_crop(rgb, probability)
        self.assertTrue(np.all(rgba[24:56, 34:126, 3] == 255))
        np.testing.assert_array_equal(rgba[24:56, 34:126, :3], rgb[24:56, 34:126])
        self.assertTrue(np.all(rgba[:15, :, 3] == 0))
        np.testing.assert_array_equal(rgb, before)

    def test_antialiased_ink_survives_black_and_white_compositing(self):
        scale = 4
        mask = np.zeros((100*scale, 200*scale), np.uint8)
        cv2.putText(mask, "FILM", (10*scale, 70*scale), cv2.FONT_HERSHEY_SIMPLEX,
                    1.8*scale, 255, 3*scale, cv2.LINE_AA)
        truth = cv2.resize(mask, (200, 100), interpolation=cv2.INTER_AREA) / 255.0
        bg = np.full((100, 200, 3), 210, np.float32)
        ink = np.array([20, 40, 80], np.float32)
        rgb = np.rint(ink * truth[:, :, None] + bg * (1-truth[:, :, None])).astype(np.uint8)
        probability = np.where(truth > 0.5, 0.95, 0.05).astype(np.float32)
        rgba = matte_title_crop(rgb, probability)
        a = rgba[:, :, 3] / 255.0
        self.assertGreater(np.count_nonzero((a > 0) & (a < 1)), 20)
        for backdrop in (0, 255):
            actual = rgba[:, :, :3] * a[:, :, None] + backdrop * (1-a[:, :, None])
            expected = ink * truth[:, :, None] + backdrop * (1-truth[:, :, None])
            self.assertLess(float(np.mean(np.abs(actual-expected))), 3.0)

    def test_png_bundle_preserves_coordinates_alpha_and_relative_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.zeros((40, 60, 3), np.uint8)
            source = root / "source.png"
            Image.fromarray(rgb).save(source)
            title = np.zeros((40, 60, 4), np.uint8)
            subtitle = title.copy()
            title[5:15, 10:40] = [200, 100, 20, 255]
            subtitle[20:23, 15:35] = [40, 80, 180, 128]
            combined = title.copy()
            combined[20:23, 15:35] = subtitle[20:23, 15:35]
            result = TitleExtraction(
                [TitleRegion("title", "FILM", (10, 5, 40, 15)),
                 TitleRegion("subtitle", "PART TWO", (15, 20, 35, 23))],
                {"title": title, "subtitle": subtitle, "combined": combined}, rgb, {},
            )
            manifest = MovieTitleEngine.export(root / "bundle", source, result)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual((data["width"], data["height"]), (60, 40))
            for role, expected in result.layers.items():
                path = manifest.parent / data["files"][role]
                self.assertFalse(Path(data["files"][role]).is_absolute())
                with Image.open(path) as image:
                    self.assertEqual(image.mode, "RGBA")
                    np.testing.assert_array_equal(np.array(image), expected)


if __name__ == "__main__":
    unittest.main()
