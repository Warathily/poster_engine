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


if __name__ == "__main__":
    unittest.main()
