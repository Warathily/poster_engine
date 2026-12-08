from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from poster_engine.layers.live_action_depth import LiveActionDepthConfig, LiveActionDepthEngine
from poster_engine.layers.subject_seg import PersonInstance
from poster_engine.layers.vision_assist import (
    DeepSeekVisionSubjectAuditor,
    DeepSeekVisionTitleAuditor,
    VisionAssistBudget,
    VisionAssistConfig,
    parse_title_audit_json,
    parse_vision_audit_json,
    render_audit_thumbnail,
    render_title_audit_thumbnail,
    should_trigger_vision_assist,
)


class TestVisionAssistModule(unittest.TestCase):
    def _sample_scene(self) -> tuple[np.ndarray, np.ndarray, list[PersonInstance]]:
        h, w = 400, 300
        img = np.full((h, w, 3), (25, 30, 50), dtype=np.uint8)
        subj = np.zeros((h, w), dtype=np.float32)
        subj[60:320, 90:210] = 1.0  # center hero already covered

        # Box #1: fully covered hero (ov ~ 1.0)
        m1 = np.zeros((h, w), dtype=np.float32)
        m1[60:320, 95:205] = 0.95
        p1 = PersonInstance((95, 60, 205, 320), 0.98, m1)

        # Box #2: completely uncovered foreground sidekick (ov = 0.0 < 12%)
        m2 = np.zeros((h, w), dtype=np.float32)
        m2[120:300, 15:75] = 0.92
        p2 = PersonInstance((15, 120, 75, 300), 0.85, m2)

        # Box #3: partially touching background person (ov ~ 0.25) -> should be excluded when LLM flags background
        m3 = np.zeros((h, w), dtype=np.float32)
        m3[80:220, 195:280] = 0.90
        p3 = PersonInstance((195, 80, 280, 220), 0.78, m3)

        return img, subj, [p1, p2, p3]

    def test_thumbnail_and_deepseek_request_payload_contract(self) -> None:
        img = np.full((1800, 1200, 3), (30, 40, 60), dtype=np.uint8)
        subj = np.zeros((1800, 1200), dtype=np.float32)
        subj[300:1500, 300:900] = 1.0
        m1 = np.zeros((1800, 1200), dtype=np.float32)
        m1[400:1400, 350:850] = 0.95
        p1 = PersonInstance((350, 400, 850, 1400), 0.96, m1)

        thumb, summary = render_audit_thumbnail(img, subj, [p1], max_side=512)
        self.assertLessEqual(max(thumb.shape[:2]), 512)
        self.assertIn("#1:", summary)

        cfg = VisionAssistConfig(mode="per_image", api_key="test-key")
        auditor = DeepSeekVisionSubjectAuditor(cfg)
        payload = auditor.build_request_payload(thumb, summary, image_width=1200, image_height=1800)

        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["max_tokens"], 384)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        content = payload["messages"][1]["content"]
        self.assertEqual(content[1]["image_url"]["detail"], "low")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        # Ensure API key is redacted in config serialization
        self.assertEqual(cfg.to_dict()["api_key"], "***")

    def test_cost_saver_vs_per_image_trigger_rules(self) -> None:
        h, w = 240, 240
        subj = np.zeros((h, w), dtype=np.float32)
        subj[40:200, 60:180] = 1.0
        m1 = np.zeros((h, w), dtype=np.float32)
        m1[45:195, 65:175] = 0.95
        p_clean = [PersonInstance((65, 45, 175, 195), 0.97, m1)]

        # Clean local detection -> cost_saver skips, per_image runs, off skips
        run_off, _ = should_trigger_vision_assist(
            VisionAssistConfig(mode="off"), subject_valid=True, subject_alpha=subj, person_instances=p_clean
        )
        run_cs, reason_cs = should_trigger_vision_assist(
            VisionAssistConfig(mode="cost_saver"), subject_valid=True, subject_alpha=subj, person_instances=p_clean
        )
        run_pi, _ = should_trigger_vision_assist(
            VisionAssistConfig(mode="per_image"), subject_valid=True, subject_alpha=subj, person_instances=p_clean
        )
        run_force, _ = should_trigger_vision_assist(
            VisionAssistConfig(mode="cost_saver", force_call=True),
            subject_valid=True,
            subject_alpha=subj,
            person_instances=p_clean,
        )
        self.assertFalse(run_off)
        self.assertFalse(run_cs)
        self.assertEqual(reason_cs, "local_check_clean_cost_saver_skip")
        self.assertTrue(run_pi)
        self.assertTrue(run_force)

        # High-conf uncovered person (<12% overlap) triggers cost_saver
        m2 = np.zeros((h, w), dtype=np.float32)
        m2[60:180, 5:45] = 0.95
        p_uncovered = p_clean + [PersonInstance((5, 60, 45, 180), 0.91, m2)]
        run_cs2, reason_cs2 = should_trigger_vision_assist(
            VisionAssistConfig(mode="cost_saver"), subject_valid=True, subject_alpha=subj, person_instances=p_uncovered
        )
        self.assertTrue(run_cs2)
        self.assertEqual(reason_cs2, "high_conf_uncovered_person")

    def test_truncation_timeout_malformed_json_discard_without_retry(self) -> None:
        img, subj, persons = self._sample_scene()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. finish_reason == "length" -> truncated output discarded immediately, 1 call only
            calls = {"n": 0}

            def _post_truncated(url, headers, payload, timeout):
                calls["n"] += 1
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": '{"include_box_ids":[2],"exclude_box_ids":[]'},
                        }
                    ]
                }

            cfg = VisionAssistConfig(mode="per_image", api_key="k", cache_dir=tmp)
            dec = DeepSeekVisionSubjectAuditor(cfg, http_post=_post_truncated).audit(
                img, subj, persons, subject_valid=True, task_id="trunc_case"
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(dec.source, "fallback")
            self.assertEqual(dec.reason, "truncated_output_discarded")
            self.assertFalse(dec.has_actionable_guidance())

            # 2. Timeout exception -> 1 call only, graceful fallback
            calls["n"] = 0

            def _post_timeout(url, headers, payload, timeout):
                calls["n"] += 1
                raise TimeoutError("simulated timeout")

            dec2 = DeepSeekVisionSubjectAuditor(cfg, http_post=_post_timeout).audit(
                img, subj, persons, subject_valid=True, task_id="timeout_case"
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(dec2.source, "fallback")
            self.assertIn("TimeoutError", dec2.reason or "")

            # 3. Malformed JSON -> 1 call only, graceful fallback
            calls["n"] = 0

            def _post_bad_json(url, headers, payload, timeout):
                calls["n"] += 1
                return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "sorry I cannot help"}}]}

            dec3 = DeepSeekVisionSubjectAuditor(cfg, http_post=_post_bad_json).audit(
                img, subj, persons, subject_valid=True, task_id="badjson_case"
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(dec3.source, "fallback")
            self.assertEqual(dec3.reason, "malformed_json_discarded")

    def test_task_id_cache_reuse_and_batch_budget_cap(self) -> None:
        img, subj, persons = self._sample_scene()
        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            def _post_ok(url, headers, payload, timeout):
                calls["n"] += 1
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "include_box_ids": [2],
                                        "exclude_box_ids": [3],
                                        "missed_subject_boxes": [],
                                    }
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                }

            budget = VisionAssistBudget(max_calls=1)
            cfg = VisionAssistConfig(mode="per_image", api_key="k", cache_dir=tmp, max_batch_calls=1)
            auditor = DeepSeekVisionSubjectAuditor(cfg, budget=budget, http_post=_post_ok)

            # Call 1: hits API and saves cache
            d1 = auditor.audit(img, subj, persons, subject_valid=True, task_id="poster_A")
            self.assertEqual(d1.source, "api")
            self.assertEqual(d1.include_box_ids, [2])
            self.assertEqual(d1.exclude_box_ids, [3])
            self.assertEqual(calls["n"], 1)
            self.assertEqual(budget.calls_used, 1)

            # Call 2 on SAME task_id (e.g. user changed focus/bokeh/shift): cache hit, 0 API calls even with budget=0 left!
            d2 = auditor.audit(img, subj, persons, subject_valid=True, task_id="poster_A")
            self.assertEqual(d2.source, "cache")
            self.assertEqual(d2.include_box_ids, [2])
            self.assertEqual(calls["n"], 1)

            # Call 3 on NEW task_id: batch budget exhausted -> skips cleanly without API call
            d3 = auditor.audit(img, subj, persons, subject_valid=True, task_id="poster_B")
            self.assertEqual(d3.source, "skipped")
            self.assertIn("batch_call_limit_reached", d3.reason or "")
            self.assertEqual(calls["n"], 1)

    def test_end_to_end_engine_rescues_low_overlap_and_missed_region_without_using_raw_box(self) -> None:
        img, subj, persons = self._sample_scene()
        h, w = img.shape[:2]
        raw_d = np.full((h, w), 0.20, dtype=np.float32)
        raw_d[60:320, 90:210] = 0.80

        # Mock local BiRefNet returning a crisp oval silhouette (NOT the full rectangular box!)
        class _FakeLocalSeg:
            auto_unload = True

            def predict_alpha(self, crop_rgb: np.ndarray, depth_closeness=None):
                ch, cw = crop_rgb.shape[:2]
                yy, xx = np.ogrid[:ch, :cw]
                cy, cx = ch / 2.0, cw / 2.0
                ry, rx = max(1.0, ch * 0.28), max(1.0, cw * 0.24)
                oval = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
                return oval.astype(np.float32), {"mock": True}

            def unload(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            # LLM flags:
            # - include_box_ids=[2]: rescues the 0%-overlap sidekick on the left (x=15..75)
            # - exclude_box_ids=[3]: keeps the partial-overlap background person on right (x=195..280) out of rescue
            # - missed_subject_boxes=[[750, 625, 950, 925]]: missed person bottom-right (x=225..285, y=250..370)
            def _post_audit(url, headers, payload, timeout):
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "include_box_ids": [2],
                                        "exclude_box_ids": [3],
                                        "missed_subject_boxes": [[750, 625, 950, 925]],
                                    }
                                )
                            },
                        }
                    ]
                }

            va_cfg = VisionAssistConfig(mode="per_image", api_key="k", cache_dir=tmp)
            auditor = DeepSeekVisionSubjectAuditor(va_cfg, http_post=_post_audit)
            cfg = LiveActionDepthConfig.anti_tear_debug(
                device="cpu",
                inpaint_backend="opencv_fast",
                vision_assist=va_cfg,
            )

            engine = LiveActionDepthEngine(device="cpu")
            res = engine.process_clean_scene(
                img,
                cfg=cfg,
                task_id="e2e_audit_demo",
                vision_auditor=auditor,
                precomputed_raw_depth=raw_d,
                precomputed_near_is_larger=True,
                precomputed_subject_alpha=subj,
                precomputed_person_instances=persons,
                local_segmenter=_FakeLocalSeg(),
            )
            assert res.subject_alpha is not None

            # 1. Uncovered sidekick (#2, x=15..75, y=120..300) was rescued!
            self.assertGreater(float(res.subject_alpha[150:270, 25:65].mean()), 0.85)
            # 2. Background person (#3, x=220..275, y=100..200) was EXCLUDED from rescue!
            self.assertLess(float(res.subject_alpha[100:200, 225:275].mean()), 0.05)
            # 3. Missed region bottom-right (x=225..285, y=250..370): center rescued by local oval segmenter,
            #    while corner of the raw LLM box stays 0.0 (proving raw LLM box was NOT pasted as a mask!)
            self.assertGreater(float(res.subject_alpha[295:325, 245:265].mean()), 0.85)
            self.assertLess(float(res.subject_alpha[252, 227]), 0.05)

            smeta = res.report["subject_meta"]
            self.assertEqual(smeta["vision_assist"]["source"], "api")
            self.assertEqual(smeta["missed_region_segmentation"]["regions_accepted"], 1)
            self.assertEqual(smeta["person_completeness_rescue"]["excluded_by_guidance"], 1)

    def test_parse_json_rejects_whole_canvas_box_and_resolves_conflicts(self) -> None:
        raw = '```json\n{"include_box_ids":[1,2],"exclude_box_ids":[2],"missed_subject_boxes":[[0,0,1000,1000],[100,100,300,400]]}\n```'
        dec = parse_vision_audit_json(raw, image_width=1000, image_height=1000, num_local_boxes=3)
        assert dec is not None
        # Conflict ID 2 stripped from both
        self.assertEqual(dec.include_box_ids, [1])
        self.assertEqual(dec.exclude_box_ids, [])
        # Whole-canvas box [0,0,1000,1000] rejected, valid box kept
        self.assertEqual(dec.missed_subject_boxes_xyxy, [(100, 100, 300, 400)])

    def test_title_auditor_thumbnail_cache_and_rescue_boxes(self) -> None:
        h, w = 900, 600
        poster = np.full((h, w, 3), (35, 30, 45), dtype=np.uint8)
        thumb = render_title_audit_thumbnail(poster, title_rgba=None, subtitle_rgba=None, max_side=512)
        self.assertLessEqual(max(thumb.shape[:2]), 512)

        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            def _post_title(url, headers, payload, timeout):
                calls["n"] += 1
                self.assertEqual(payload["model"], "deepseek-flash")
                self.assertEqual(payload["thinking"], {"type": "disabled"})
                self.assertEqual(payload["max_tokens"], 384)
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "title_split_ok": False,
                                        "issue": "missing_title_and_subtitle",
                                        "title_boxes": [[100, 400, 900, 560]],
                                        "subtitle_boxes": [[260, 565, 740, 620]],
                                    }
                                )
                            },
                        }
                    ]
                }

            cfg = VisionAssistConfig(mode="cost_saver", api_key="k", cache_dir=tmp)
            auditor = DeepSeekVisionTitleAuditor(cfg, http_post=_post_title)

            # Local extraction failed -> triggers audit & returns pixel boxes
            d1 = auditor.audit(poster, local_title_ok=False, local_error="OCR mismatch", task_id="aot_test")
            self.assertEqual(d1.source, "api")
            self.assertFalse(d1.title_split_ok)
            self.assertEqual(d1.title_boxes_xyxy, [(60, 360, 540, 504)])
            self.assertEqual(d1.subtitle_boxes_xyxy, [(156, 508, 444, 558)])
            self.assertEqual(calls["n"], 1)

            # Re-auditing same task_id hits cache with 0 extra API calls
            d2 = auditor.audit(poster, local_title_ok=False, task_id="aot_test")
            self.assertEqual(d2.source, "cache")
            self.assertEqual(d2.title_boxes_xyxy, d1.title_boxes_xyxy)
            self.assertEqual(calls["n"], 1)

            # Truncation discard check
            parsed_bad = parse_title_audit_json('{"title_split_ok":false,"title_boxes":[[0,0,1000,1000]]}', image_width=600, image_height=900)
            assert parsed_bad is not None
            self.assertEqual(parsed_bad.title_boxes_xyxy, [])

    def test_live_action_unified_fallback_reverts_bad_missed_region_without_persons(self) -> None:
        h, w = 300, 240
        img = np.full((h, w, 3), (30, 35, 55), dtype=np.uint8)
        subj_local = np.zeros((h, w), dtype=np.float32)
        subj_local[60:240, 70:170] = 1.0  # valid local subject (~25% area)
        raw_d = np.full((h, w), 0.2, dtype=np.float32)
        raw_d[60:240, 70:170] = 0.8

        # Segmenter returns ~85% crop fill (passes per-crop <=0.90 sanity) across two large missed boxes
        # so the combined union exceeds the global _validate_birefnet_mask coverage cap (>86%)!
        class _FakeOvergrabSeg:
            auto_unload = True

            def predict_alpha(self, crop_rgb: np.ndarray, depth_closeness=None):
                ch, cw = crop_rgb.shape[:2]
                m = np.ones((ch, cw), dtype=np.float32)
                m[: max(1, ch // 8), :] = 0.0
                return m, {"mock": "overgrab_87pct"}

            def unload(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            def _post_big_missed(url, headers, payload, timeout):
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "include_box_ids": [],
                                        "exclude_box_ids": [],
                                        # Two large boxes covering left/right halves whose combined alpha exceeds global cap
                                        "missed_subject_boxes": [[0, 0, 560, 1000], [440, 0, 1000, 1000]],
                                    }
                                )
                            },
                        }
                    ]
                }

            va_cfg = VisionAssistConfig(mode="per_image", api_key="k", cache_dir=tmp)
            auditor = DeepSeekVisionSubjectAuditor(va_cfg, http_post=_post_big_missed)
            cfg = LiveActionDepthConfig.anti_tear_debug(
                device="cpu",
                inpaint_backend="opencv_fast",
                vision_assist=va_cfg,
                enable_person_completeness_guard=False,
            )
            engine = LiveActionDepthEngine(device="cpu")
            res = engine.process_clean_scene(
                img,
                cfg=cfg,
                task_id="revert_without_persons",
                vision_auditor=auditor,
                precomputed_raw_depth=raw_d,
                precomputed_near_is_larger=True,
                precomputed_subject_alpha=subj_local,
                precomputed_person_instances=[],
                local_segmenter=_FakeOvergrabSeg(),
            )
            assert res.subject_alpha is not None
            # Must immediately revert to the valid local snapshot rather than keeping the corrupted over-grab
            self.assertTrue(np.allclose(res.subject_alpha, subj_local, atol=1e-4))
            self.assertTrue(res.report["subject_meta"].get("vision_assist_reverted"))

    def test_merge_title_extraction_with_rescue_accepts_per_role_without_regressing_local_title(self) -> None:
        from poster_engine.layers.clean_scene import merge_title_extraction_with_rescue
        from poster_engine.typography.title_engine import TitleExtraction
        from poster_engine.typography.title_locator import TitleRegion

        h, w = 200, 200
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        # Local extraction: intact main title (10% area), missing subtitle (0%)
        loc_title = np.zeros((h, w, 4), dtype=np.uint8)
        loc_title[40:80, 50:150] = [255, 255, 255, 255]  # 4000 px = 10%
        loc_sub = np.zeros((h, w, 4), dtype=np.uint8)
        local_res = TitleExtraction(
            [TitleRegion("title", "LOCAL TITLE", (50, 40, 150, 80))],
            {"title": loc_title, "subtitle": loc_sub, "combined": loc_title.copy()},
            overlay,
            {"alignment": [{"role": "title", "local_ocr": []}]},
        )

        # Case A: rescued title DROPS 50% of local title strokes, while rescued subtitle recovers missing subtitle
        res_title_bad = np.zeros((h, w, 4), dtype=np.uint8)
        res_title_bad[40:80, 100:150] = [255, 255, 255, 255]  # only half of local title!
        res_sub_good = np.zeros((h, w, 4), dtype=np.uint8)
        res_sub_good[95:115, 60:140] = [255, 80, 80, 255]  # 1600 px = 4%
        rescued_a = TitleExtraction(
            [
                TitleRegion("title", "[guided:title]", (100, 40, 150, 80)),
                TitleRegion("subtitle", "[guided:subtitle]", (60, 95, 140, 115)),
            ],
            {"title": res_title_bad, "subtitle": res_sub_good, "combined": np.maximum(res_title_bad, res_sub_good)},
            overlay,
            {"alignment": [{"role": "title", "local_ocr": []}, {"role": "subtitle", "local_ocr": []}]},
        )
        merged_a, info_a = merge_title_extraction_with_rescue(local_res, rescued_a)
        assert merged_a is not None
        self.assertTrue(info_a["rescued"])
        self.assertEqual(info_a["accepted_roles"], ["subtitle"])
        self.assertEqual(info_a["kept_local_roles"], ["title"])
        # Original local title pixels MUST remain 100% intact (never replaced by degraded rescue)
        self.assertTrue(np.array_equal(merged_a.layers["title"], loc_title))
        # Rescued subtitle accepted cleanly
        self.assertTrue(np.array_equal(merged_a.layers["subtitle"], res_sub_good))

        # Case B: rescued blows up into artwork (>45% title, >25% subtitle) -> rejected, local kept untouched
        res_huge_t = np.full((h, w, 4), 255, dtype=np.uint8)
        res_huge_s = np.zeros((h, w, 4), dtype=np.uint8)
        res_huge_s[0:120, 0:200] = 255  # 60% > 25%
        rescued_b = TitleExtraction(
            [],
            {"title": res_huge_t, "subtitle": res_huge_s, "combined": res_huge_t},
            overlay,
            {"alignment": []},
        )
        merged_b, info_b = merge_title_extraction_with_rescue(local_res, rescued_b)
        self.assertFalse(info_b["rescued"])
        self.assertIs(merged_b, local_res)

        # Case C: local_res is None -> accepts valid title, rejects out-of-bounds subtitle
        rescued_c = TitleExtraction(
            [TitleRegion("title", "[guided:title]", (50, 40, 150, 80))],
            {"title": loc_title, "subtitle": res_huge_s, "combined": loc_title},
            overlay,
            {"alignment": [{"role": "title", "local_ocr": []}]},
        )
        merged_c, info_c = merge_title_extraction_with_rescue(None, rescued_c)
        assert merged_c is not None
        self.assertTrue(info_c["rescued"])
        self.assertEqual(info_c["accepted_roles"], ["title"])
        self.assertEqual(int(np.count_nonzero(merged_c.layers["subtitle"][:, :, 3] > 0)), 0)

    def test_guided_box_nontitle_exclusions_filters_credits_dates_and_studios(self) -> None:
        from poster_engine.typography.title_engine import detect_guided_box_nontitle_exclusions

        region_box = (100, 300, 700, 520)
        ocr_items = [
            ("AVENGERS", (130, 340, 670, 460)),  # main title -> MUST stay kept
            ("MARVEL", (240, 305, 360, 330)),  # studio brand -> MUST exclude
            ("STUDIOS", (368, 305, 490, 330)),  # same studio line -> MUST exclude
            ("DIRECTED BY RUSSO", (180, 485, 520, 510)),  # director credit -> MUST exclude
            ("ONLY IN THEATERS MAY 5", (210, 525, 560, 548)),  # promo date -> MUST exclude
        ]
        rows, rejected = detect_guided_box_nontitle_exclusions("title", region_box, ocr_items, (1000, 800))
        by_text = {r["text"]: r["excluded"] for r in rows}
        self.assertFalse(by_text["AVENGERS"])
        self.assertTrue(by_text["MARVEL"])
        self.assertTrue(by_text["STUDIOS"])
        self.assertTrue(by_text["DIRECTED BY RUSSO"])
        self.assertTrue(by_text["ONLY IN THEATERS MAY 5"])
        self.assertEqual(len(rejected), 4)

    def test_shared_vision_budget_enforces_per_image_cap_and_tracks_tokens(self) -> None:
        img, subj, persons = self._sample_scene()
        with tempfile.TemporaryDirectory() as tmp:
            calls = {"title": 0, "subject": 0}

            def _post_title(url, headers, payload, timeout):
                calls["title"] += 1
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {"title_split_ok": False, "issue": "missing", "title_boxes": [[100, 100, 900, 250]], "subtitle_boxes": []}
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135},
                }

            def _post_subject(url, headers, payload, timeout):
                calls["subject"] += 1
                return 200, {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"include_box_ids": [2], "exclude_box_ids": [], "missed_subject_boxes": []})
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
                }

            # 1. Shared budget with max_calls_per_image=1: title runs first, subject is blocked on same poster!
            budget1 = VisionAssistBudget(max_calls=10, max_calls_per_image=1)
            cfg = VisionAssistConfig(mode="per_image", api_key="k", cache_dir=tmp)
            t_auditor = DeepSeekVisionTitleAuditor(cfg, budget=budget1, http_post=_post_title)
            s_auditor = DeepSeekVisionSubjectAuditor(cfg, budget=budget1, http_post=_post_subject)

            dt = t_auditor.audit(img, local_title_ok=False, task_id="shared_poster_1")
            ds = s_auditor.audit(img, subj, persons, subject_valid=True, task_id="shared_poster_1")
            self.assertEqual(dt.source, "api")
            self.assertEqual(ds.source, "skipped")
            self.assertEqual(ds.reason, "per_image_call_limit_reached_1")
            self.assertEqual(calls, {"title": 1, "subject": 0})
            self.assertEqual(budget1.calls_used, 1)
            self.assertEqual(budget1.total_tokens, 135)
            self.assertEqual(budget1.to_dict()["per_image_calls"], {"shared_poster_1": 1})

            # 2. Shared budget with max_calls_per_image=2: both title & subject allowed, tokens summed
            budget2 = VisionAssistBudget(max_calls=10, max_calls_per_image=2)
            t_auditor2 = DeepSeekVisionTitleAuditor(cfg, budget=budget2, http_post=_post_title)
            s_auditor2 = DeepSeekVisionSubjectAuditor(cfg, budget=budget2, http_post=_post_subject)

            dt2 = t_auditor2.audit(img, local_title_ok=False, task_id="shared_poster_2")
            ds2 = s_auditor2.audit(img, subj, persons, subject_valid=True, task_id="shared_poster_2")
            self.assertEqual(dt2.source, "api")
            self.assertEqual(ds2.source, "api")
            self.assertEqual(budget2.calls_used, 2)
            self.assertEqual(budget2.prompt_tokens, 230)
            self.assertEqual(budget2.completion_tokens, 40)
            self.assertEqual(budget2.total_tokens, 270)

    def test_should_reuse_clean_scene_cache_unifies_per_image_vs_cost_saver(self) -> None:
        from poster_engine.layers.clean_scene import should_reuse_clean_scene_cache

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Clean dir WITH a valid linked title_rgba.png
            title_dir = root / "title_ok"
            title_dir.mkdir()
            (title_dir / "title_rgba.png").write_bytes(b"fake_png")
            clean_with_title = root / "clean_ok"
            clean_with_title.mkdir()
            (clean_with_title / "clean_scene_manifest.json").write_text(
                json.dumps({"title_dir": str(title_dir)}), encoding="utf-8"
            )

            # Clean dir WITHOUT a linked title
            clean_no_title = root / "clean_no_title"
            clean_no_title.mkdir()
            (clean_no_title / "clean_scene_manifest.json").write_text(
                json.dumps({"title_dir": None}), encoding="utf-8"
            )

            # per_image MUST NEVER reuse existing clean_dir (always executes title audit, matching Lab & CLI)
            self.assertFalse(should_reuse_clean_scene_cache(clean_with_title, "per_image"))
            self.assertFalse(should_reuse_clean_scene_cache(clean_no_title, "per_image"))

            # cost_saver reuses ONLY when linked title_rgba.png exists
            self.assertTrue(should_reuse_clean_scene_cache(clean_with_title, "cost_saver"))
            self.assertFalse(should_reuse_clean_scene_cache(clean_no_title, "cost_saver"))

            # off always reuses if clean_dir exists
            self.assertTrue(should_reuse_clean_scene_cache(clean_with_title, "off"))
            self.assertTrue(should_reuse_clean_scene_cache(clean_no_title, "off"))
            self.assertFalse(should_reuse_clean_scene_cache(None, "off"))


if __name__ == "__main__":
    unittest.main()
