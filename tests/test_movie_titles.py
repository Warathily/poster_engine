"""Observable title-layer contracts; GPU integration is run separately."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from poster_engine.typography.title_engine import (
    MovieTitleEngine,
    TitleExtraction,
    build_component_exclusion_mask,
    classify_title_ocr_exclusions,
    filter_non_subtitle_regions,
    matte_title_crop,
    merge_tiled_logits,
    prune_stray_alpha_components,
    recover_outer_bevel_support,
    refine_alpha_edges,
)
from poster_engine.typography.title_locator import (
    TitleRegion,
    merge_global_and_zoom_regions,
    parse_title_regions,
)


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

    def test_studio_brand_and_same_line_sibling_excluded_without_dropping_studio_titles(self):
        rows, matches, rejected, _ = classify_title_ocr_exclusions(
            "title",
            "AVENGERS",
            (289, 1920, 1508, 2369),
            [
                ("MARVELS", (771, 1952, 963, 2040)),
                ("LSTUDIOS", (913, 1951, 1114, 2040)),
                ("AVENGERS", (300, 2060, 1480, 2340)),
            ],
            (2700, 1800),
        )
        by_text = {r["text"]: r["excluded"] for r in rows}
        self.assertTrue(by_text["MARVELS"])
        self.assertTrue(by_text["LSTUDIOS"])
        self.assertFalse(by_text["AVENGERS"])
        self.assertEqual(len(rejected), 2)
        self.assertEqual(len(matches), 1)

        # A movie whose actual title contains STUDIO must never be excluded.
        rows2, _, rejected2, _ = classify_title_ocr_exclusions(
            "title",
            "STUDIO 54",
            (100, 100, 600, 260),
            [("STUDIO", (120, 120, 420, 240)), ("54", (440, 120, 560, 240))],
            (1000, 800),
        )
        self.assertFalse(any(r["excluded"] for r in rows2))
        self.assertEqual(rejected2, [])

    def test_short_subtitles_and_short_subtitle_words_pass_local_ocr_alignment(self):
        rows, matches, rejected, covered = classify_title_ocr_exclusions(
            "subtitle",
            "Bad",
            (320, 430, 560, 565),
            [("Bad", (333, 438, 552, 559)), ("56", (432, 441, 466, 469))],
            (1287, 858),
        )
        self.assertEqual(len(matches), 1)
        self.assertEqual(float(np.mean(covered)), 1.0)
        self.assertEqual(len(rejected), 1)
        self.assertFalse(rows[0]["excluded"])
        self.assertTrue(rows[1]["excluded"])

        rows2, matches2, _, _ = classify_title_ocr_exclusions(
            "subtitle",
            "THE WANDERING EARTH",
            (300, 450, 650, 610),
            [("THE", (305, 470, 345, 520)), ("WANDERING", (350, 465, 620, 530))],
            (1434, 1024),
        )
        self.assertEqual(len(matches2), 2)
        self.assertFalse(rows2[0]["excluded"])

    def test_tiling_merge_preserves_strokes_dropped_by_context_poor_tiles(self):
        global_logits = np.full((60, 120), -4.0, np.float32)
        global_logits[10:50, 10:20] = 4.0   # Left bar of 'D' detected globally
        global_logits[10:50, 80:95] = 4.0   # Right stroke detected by both
        tile_logits = np.full((60, 120), -4.0, np.float32)
        tile_logits[10:50, 81:94] = 4.5     # Slightly sharper right stroke, left bar missed
        weight = np.ones((60, 120), np.float32)
        merged = merge_tiled_logits(global_logits, tile_logits, weight)
        self.assertGreater(float(merged[30, 15]), 2.0)   # Left bar rescued
        self.assertLess(float(merged[30, 80]), 0.0)      # Sharp tile contour kept on right stroke

    def test_outer_bevel_recovery_expands_stroked_logo_but_not_flat_text(self):
        # Synthetic beveled logo: purple core + 6px bright gold rim on dark background.
        rgb = np.full((160, 240, 3), (20, 18, 35), np.uint8)
        rgb[44:116, 44:196] = (235, 175, 45)  # 6px golden metallic outer bevel
        rgb[50:110, 50:190] = (90, 70, 200)   # purple inner face
        prob = np.zeros((160, 240), np.float32)
        prob[50:110, 50:190] = 0.95
        recovered = recover_outer_bevel_support(rgb, prob)
        self.assertGreaterEqual(float(recovered[47, 120]), 0.8)  # Bevel recovered
        self.assertLess(float(recovered[25, 120]), 0.1)          # Background untouched

        # Flat white text on dark background must NOT expand into background.
        flat = np.full((160, 240, 3), (20, 30, 25), np.uint8)
        flat[50:110, 50:190] = (245, 245, 245)
        unchanged = recover_outer_bevel_support(flat, prob)
        np.testing.assert_array_equal(unchanged, prob)

    def test_low_alpha_edge_does_not_amplify_textured_background_into_rainbow_speckles(self):
        rng = np.random.default_rng(7)
        rgb = rng.integers(10, 65, size=(80, 120, 3), dtype=np.uint8)
        rgb[20:60, 25:95] = (250, 250, 250)
        prob = np.zeros((80, 120), np.float32)
        prob[20:60, 25:95] = 0.95
        edge_alpha = np.zeros((80, 120), np.float32)
        edge_alpha[20:60, 25:95] = 1.0
        edge_alpha[19, 25:95] = 0.08
        rgba = matte_title_crop(rgb, prob, edge_alpha=edge_alpha)
        fringe = rgba[19, 25:95, :3].astype(np.int32)
        chroma = fringe.max(axis=1) - fringe.min(axis=1)
        self.assertLess(int(chroma.max()), 35)

    def test_merge_global_and_zoom_deduplicates_subtitle_and_keeps_wide_title_span(self):
        # Chungking Express pattern: zoom promotes subtitle to title, must not duplicate.
        global_regs = [
            TitleRegion("title", "林林", (200, 200, 360, 360)),
            TitleRegion("subtitle", "CHUNGKING EXPRESS", (245, 556, 382, 578)),
        ]
        zoom_regs = [TitleRegion("title", "CHUNGKING EXPRESS", (213, 548, 390, 581))]
        merged = merge_global_and_zoom_regions(global_regs, zoom_regs)
        self.assertEqual([(r.role, r.text) for r in merged], [("title", "CHUNGKING EXPRESS")])

        # Dune pattern: zoom shrank x1 of same title, union preserves full horizontal span.
        g_dune = [TitleRegion("title", "DUNE", (351, 1464, 1281, 1628))]
        z_dune = [TitleRegion("title", "DUNE", (354, 1496, 1220, 1620))]
        m_dune = merge_global_and_zoom_regions(g_dune, z_dune)
        self.assertEqual(m_dune[0].bbox_xyxy, (351, 1464, 1281, 1628))

        # Perfect Blue pattern: zoom severely shrank y1 of condensed title without subtitle.
        g_pb = [TitleRegion("title", "PERFECT BLUE", (38, 846, 654, 949))]
        z_pb = [TitleRegion("title", "PERFECT BLUE", (46, 845, 638, 917))]
        m_pb = merge_global_and_zoom_regions(g_pb, z_pb)
        self.assertEqual(m_pb[0].bbox_xyxy, (38, 845, 654, 949))

    def test_non_subtitle_credits_and_taglines_are_dropped_without_harming_real_subtitles(self):
        regions = [
            TitleRegion("title", "INCEPTION", (271, 1617, 1113, 1724)),
            TitleRegion("subtitle", "FROM THE DIRECTOR OF THE DARK KNIGHT", (359, 1723, 1046, 1748)),
            TitleRegion("subtitle", "INSPIRED BY TRUE EVENTS", (735, 2539, 1794, 2620)),
            TitleRegion("subtitle", "THE STORY OF A LIFETIME", (120, 725, 458, 764)),
            TitleRegion("subtitle", "THE FELLOWSHIP OF THE RING", (362, 1497, 846, 1531)),
            TitleRegion("subtitle", "ENDGAME", (657, 2303, 1410, 2394)),
        ]
        kept, dropped = filter_non_subtitle_regions(regions)
        self.assertEqual([r.text for r in kept], ["INCEPTION", "THE FELLOWSHIP OF THE RING", "ENDGAME"])
        self.assertEqual(len(dropped), 3)

    def test_arched_title_excludes_interior_small_cast_once_title_is_verified(self):
        rows, matches, rejected, _ = classify_title_ocr_exclusions(
            "title",
            "THE GRAND BUDAPEST HOTEL",
            (50, 40, 960, 300),
            [
                ("THE", (482, 41, 554, 84)),
                ("GRA ND", (40, 120, 290, 299)),
                ("BUD APEST", (293, 77, 762, 195)),
                ("HOTEL", (756, 134, 977, 302)),
                ("RALPH FIENNES", (425, 162, 589, 184)),
                ("EDWARD NORTON", (552, 199, 723, 222)),
            ],
            (1500, 1013),
        )
        by_text = {r["text"]: r["excluded"] for r in rows}
        self.assertEqual(len(matches), 4)
        self.assertFalse(by_text["BUD APEST"])
        self.assertTrue(by_text["RALPH FIENNES"])
        self.assertTrue(by_text["EDWARD NORTON"])
        self.assertEqual(len(rejected), 2)

    def test_prune_stray_alpha_removes_border_debris_but_keeps_interior_dots(self):
        alpha = np.zeros((160, 400), np.float32)
        # Two major letters in y=40..140
        alpha[40:140, 30:110] = 1.0
        alpha[40:140, 260:340] = 1.0
        # Legitimate small interior dot (like DUNE's planet dot inside 'E') at y=85..93
        alpha[85:93, 295:303] = 1.0
        # Border-clipped tagline sliver at y=0..6 and isolated speck at y=12..16
        alpha[0:6, 180:185] = 1.0
        alpha[12:16, 200:208] = 1.0
        cleaned = prune_stray_alpha_components(alpha)
        self.assertEqual(float(cleaned[2, 182]), 0.0)
        self.assertEqual(float(cleaned[14, 204]), 0.0)
        self.assertEqual(float(cleaned[89, 299]), 1.0)
        self.assertEqual(float(cleaned[90, 70]), 1.0)

    def test_outer_rim_decontamination_strips_background_colored_halo(self):
        # Dark bronze stroke on bright cyan sky with 1px cyan-tinted perimeter pixel.
        rgb = np.full((60, 120, 3), (150, 180, 180), np.uint8)
        rgb[15:45, 25:95] = (40, 25, 18)
        # Simulate cyan background bleed on the top 1px perimeter of the stroke
        rgb[15, 25:95] = (120, 145, 145)
        prob = np.zeros((60, 120), np.float32)
        prob[15:45, 25:95] = 0.95
        edge_alpha = np.zeros((60, 120), np.float32)
        edge_alpha[15:45, 25:95] = 1.0
        rgba = matte_title_crop(rgb, prob, edge_alpha=edge_alpha)
        # The cyan halo on y=15 must be replaced toward dark bronze, not stay cyan (B=145).
        self.assertLess(int(rgba[15, 60, 2]), 60)

    def test_excluded_tagline_tokens_bridge_horizontally_over_missed_thin_letters(self):
        _, _, rejected, _ = classify_title_ocr_exclusions(
            "title",
            "DUNE",
            (351, 1496, 1281, 1620),
            [
                ("T", (587, 1453, 616, 1489)),
                ("B", (714, 1453, 747, 1491)),
                ("G", (853, 1453, 892, 1487)),
                ("S", (1072, 1453, 1106, 1490)),
            ],
            (2048, 1638),
        )
        # Bridged box should span across x=587..1106, covering missed 'I' at x=940, y=1470.
        covered = any(x0 <= 940 <= x1 and y0 <= 1470 <= y1 for x0, y0, x1, y1 in rejected)
        self.assertTrue(covered, rejected)

    def test_component_aware_exclusion_removes_credit_line_without_clipping_adjacent_title(self):
        # Credit letters sit at y=0..17; title letters sit at y=18..72;
        # loose OCR credit box extends down to y=24, grazing top 6px of title letters
        # and bridging one credit glyph touching a title letter at y=17..18.
        prob = np.zeros((100, 120), np.float32)
        prob[0:17, 10:22] = 0.95   # Credit glyph 1 (100% inside box)
        prob[0:17, 30:42] = 0.95   # Credit glyph 2 (100% inside box)
        prob[18:72, 10:26] = 0.95  # Title glyph 1 (grazed y=18..24 -> ~11% overlap)
        prob[0:72, 60:74] = 0.95   # Credit glyph touching title glyph at y=17..18 (~33% overlap)
        excl = build_component_exclusion_mask(prob, [(5, 0, 100, 24)], offset_xy=(0, 0))
        # Credit glyphs fully removed
        self.assertTrue(np.all(excl[0:17, 10:22]))
        self.assertTrue(np.all(excl[0:17, 30:42]))
        self.assertTrue(np.all(excl[0:17, 60:74]))
        # Title glyph 1 top y=18..24 is completely protected (not decapitated!)
        self.assertFalse(np.any(excl[18:72, 10:26]))
        # Merged title glyph 2 below credit ink bottom (y=18..72) is completely protected!
        self.assertFalse(np.any(excl[18:72, 60:74]))


if __name__ == "__main__":
    unittest.main()
