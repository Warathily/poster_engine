"""API and workflow tests for the minimalist Poster Card Studio FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import time
import unittest
import zipfile

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from poster_engine.card_bundle import CardAssetBundleExporter
from poster_engine.card_pipeline import UnifiedCardResult
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.track_router import TrackRouteDecision
from poster_engine.web.server import create_studio_app


class _FakePipeline:
    """Fast deterministic stand-in for UnifiedCardPipeline to test full REST lifecycle."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.last_cfg = None

    def run(self, input_ref, *, cfg=None, output_dir=None, **_kwargs):
        self.last_cfg = cfg
        src_path = Path(input_ref)
        with Image.open(src_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        bg_rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[h // 2 : h // 2 + 20, 10 : w - 10, :3] = (240, 220, 60)
        title_rgba[h // 2 : h // 2 + 20, 10 : w - 10, 3] = 255

        stack = MultiLayerStack(
            canvas_width=w,
            canvas_height=h,
            layers=[
                ParallaxLayer(
                    name="bg_scene",
                    rgba=bg_rgba,
                    closeness=0.15,
                    is_background=True,
                    is_rigid=True,
                    allow_depth_warp=False,
                ),
                ParallaxLayer(
                    name="title_foreground",
                    rgba=title_rgba,
                    closeness=0.96,
                    is_background=False,
                    is_rigid=True,
                    allow_depth_warp=False,
                ),
            ],
            source_type="graphic_poster_locked",
        )
        route = TrackRouteDecision(
            requested_track=cfg.requested_track if cfg else "auto",
            selected_track="graphic_flat",
            source="test_stub",
            confidence=0.99,
            reason="stub",
        )
        bdir = Path(output_dir)
        exported = CardAssetBundleExporter.export(
            bdir,
            asset_id=src_path.stem,
            source_path=src_path,
            clean_scene_rgb=rgb,
            refined_closeness=np.full((h, w), 0.2, dtype=np.float32),
            depth_vis_rgb=rgb,
            layer_stack=stack,
            parallax_grid_rgb=np.concatenate([rgb, rgb, rgb], axis=1),
            dof_bokeh_rgb=rgb,
            routing_dict=route.to_dict(),
            track="graphic_flat",
            focus_depth=0.2,
            include_diagnostics=bool(cfg.include_diagnostics) if cfg else False,
            pack_zip=True,
        )
        return UnifiedCardResult(
            asset_id=src_path.stem,
            source_path=src_path,
            clean_dir=bdir,
            title_dir=None,
            bundle_dir=bdir,
            manifest_path=exported["manifest_path"],
            zip_path=exported["zip_path"],
            route=route,
            track_result=None,
            layer_stack=stack,
            clean_scene_rgb=rgb,
            bundle_valid=True,
            validation_errors=[],
            manifest=exported["manifest"],
        )


def _make_png_bytes(w: int = 120, h: int = 160) -> bytes:
    arr = np.full((h, w, 3), (235, 200, 40), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class TestStudioWebBackend(unittest.TestCase):
    def test_settings_persistence_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_studio_app(
                outputs_root=Path(tmp),
                pipeline_factory=lambda dev: _FakePipeline(dev),
            )
            client = TestClient(app)

            r0 = client.get("/api/settings")
            self.assertEqual(r0.status_code, 200)
            s0 = r0.json()
            self.assertEqual(s0["requested_track"], "auto")
            self.assertFalse(s0["enable_bokeh"])

            s1 = {**s0, "requested_track": "anime", "enable_bokeh": True, "bokeh_intensity": 0.7}
            r1 = client.put("/api/settings", json=s1)
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["requested_track"], "anime")
            self.assertTrue(r1.json()["enable_bokeh"])

            # Verify persisted on disk
            r2 = client.get("/api/settings")
            self.assertEqual(r2.json()["requested_track"], "anime")

            # Reset back to defaults
            r3 = client.post("/api/settings/reset")
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["requested_track"], "auto")
            self.assertFalse(r3.json()["enable_bokeh"])

    def test_upload_generate_preview_and_zip_download_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_pipe = _FakePipeline()
            app = create_studio_app(
                outputs_root=Path(tmp),
                pipeline_factory=lambda _dev: fake_pipe,
            )
            client = TestClient(app)

            # Reject non-image upload cleanly
            bad = client.post(
                "/api/jobs",
                files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
            )
            self.assertEqual(bad.status_code, 400)

            # Submit real Chinese-named poster PNG
            res = client.post(
                "/api/jobs",
                files={"file": ("测试海报.png", _make_png_bytes(), "image/png")},
            )
            self.assertEqual(res.status_code, 202)
            job_id = res.json()["job_id"]

            # Poll until completed
            final = None
            for _ in range(50):
                st = client.get(f"/api/jobs/{job_id}").json()
                if st["status"] in ("completed", "failed"):
                    final = st
                    break
                time.sleep(0.05)

            self.assertIsNotNone(final)
            self.assertEqual(final["status"], "completed", final)
            self.assertEqual(final["track"], "graphic_flat")
            self.assertEqual(final["layer_count"], 2)
            self.assertTrue(final["bundle_valid"])
            self.assertEqual(final["bundle_profile"], "production")
            self.assertFalse(final["has_diagnostics"])

            # Layer asset endpoint serves decomposed RGBA PNGs safely (works without diagnostics)
            self.assertEqual(len(final["layers"]), 2)
            lyr_resp = client.get(final["layers"][0]["url"])
            self.assertEqual(lyr_resp.status_code, 200)
            self.assertEqual(lyr_resp.headers["content-type"], "image/png")

            # Compact production ZIP excludes diagnostic previews/scenes
            dl = client.get(final["download_url"])
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.headers["content-type"], "application/zip")
            with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
                names = set(zf.namelist())
                self.assertIn("card_manifest.json", names)
                self.assertIn("masks/title_foil_mask.png", names)
                self.assertFalse(any(n.startswith(("preview/", "scene/", "source/")) for n in names))

            # On-demand diagnostics endpoint generates QA previews into sibling dir without bloating ZIP
            diag_resp = client.post(f"/api/jobs/{job_id}/diagnostics")
            self.assertEqual(diag_resp.status_code, 200)
            self.assertTrue(diag_resp.json()["job"]["has_diagnostics"])
            prev = client.get(final["parallax_preview_url"])
            self.assertEqual(prev.status_code, 200)
            self.assertEqual(prev.headers["content-type"], "image/png")

    def test_multi_poster_batch_upload_and_pack_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_studio_app(
                outputs_root=Path(tmp),
                pipeline_factory=lambda dev: _FakePipeline(dev),
            )
            client = TestClient(app)
            resp = client.post(
                "/api/batches",
                files=[
                    ("files", ("poster_a.png", _make_png_bytes(120, 180), "image/png")),
                    ("files", ("poster_b.png", _make_png_bytes(140, 200), "image/png")),
                ],
            )
            self.assertEqual(resp.status_code, 202)
            batch_id = resp.json()["batch_id"]

            final = None
            for _ in range(60):
                st = client.get(f"/api/batches/{batch_id}").json()
                if st["status"] in ("completed", "failed"):
                    final = st
                    break
                time.sleep(0.05)

            self.assertIsNotNone(final)
            self.assertEqual(final["status"], "completed", final)
            self.assertEqual(final["completed_count"], 2)
            self.assertEqual(len(final["items"]), 2)
            dl = client.get(final["download_url"])
            self.assertEqual(dl.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
                names = zf.namelist()
                self.assertEqual(len(names), 2)
                self.assertTrue(all(n.endswith("_card_bundle.zip") for n in names))


if __name__ == "__main__":
    unittest.main()
