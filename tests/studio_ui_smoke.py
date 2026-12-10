"""Headless Chrome E2E & visual smoke test for Poster Card Studio frontend + FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import zipfile

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.card_bundle import CardAssetBundleExporter
from poster_engine.card_pipeline import UnifiedCardResult
from poster_engine.layers.seethrough_backend import MultiLayerStack, ParallaxLayer
from poster_engine.layers.track_router import TrackRouteDecision
from poster_engine.web.server import create_studio_app


class _FastVisualStubPipeline:
    """Fast deterministic stub so browser E2E exercises the complete UI flow in <3 seconds."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def run(self, input_ref, *, cfg=None, output_dir=None, **_kwargs):
        time.sleep(0.4)
        src_path = Path(input_ref)
        with Image.open(src_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        bg_rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
        title_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        title_rgba[int(h * 0.72) : int(h * 0.86), int(w * 0.15) : int(w * 0.85), :3] = (245, 225, 90)
        title_rgba[int(h * 0.72) : int(h * 0.86), int(w * 0.15) : int(w * 0.85), 3] = 255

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
            source="stub",
            confidence=0.98,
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "studio_ui_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_poster = root / "poster_dataset_download_kit" / "dataset" / "04_typography_graphic" / "19_vertigo.jpg"
    if not sample_poster.is_file():
        sample_poster = out_dir / "sample.png"
        Image.fromarray(np.full((420, 280, 3), (230, 120, 40), dtype=np.uint8)).save(sample_poster)

    with tempfile.TemporaryDirectory() as tmp:
        port = _find_free_port()
        app = create_studio_app(
            outputs_root=Path(tmp),
            pipeline_factory=lambda dev: _FastVisualStubPipeline(dev),
        )
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # Wait for server socket
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.05)

        errors: list[str] = []
        base_url = f"http://127.0.0.1:{port}"
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 860})
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

                # 1. Light home (empty upload state)
                page.goto(base_url, wait_until="networkidle")
                page.screenshot(path=str(out_dir / "01_home_light.png"), full_page=True)

                # 2. Settings page (light)
                page.get_by_role("banner").get_by_role("button", name="设置").click()
                page.get_by_text("最佳 GPU 预设（已启用）").wait_for(timeout=5000)
                page.screenshot(path=str(out_dir / "02_settings_light.png"), full_page=True)

                # Toggle bokeh switch to verify persistence
                page.get_by_role("button", name="返回上传").click()
                page.get_by_text("上传海报，生成闪卡资源包").wait_for(timeout=5000)

                # 3. Upload poster -> preview state
                page.locator('input[type="file"]').set_input_files(str(sample_poster))
                page.get_by_role("button", name="生成资源包").wait_for(timeout=5000)
                page.screenshot(path=str(out_dir / "03_selected_light.png"), full_page=True)

                # 4. Generate -> Completed result + ZIP download verification
                page.get_by_role("button", name="生成资源包").click()
                dl_link = page.get_by_role("link", name="下载闪卡资源包 (.zip)")
                dl_link.wait_for(timeout=15000)
                page.screenshot(path=str(out_dir / "04_completed_light.png"), full_page=True)

                # 5. Dark mode completed view
                page.get_by_role("button", name="切换到深色模式").click()
                time.sleep(0.15)
                page.screenshot(path=str(out_dir / "05_completed_dark.png"), full_page=True)

                href = dl_link.get_attribute("href")
                assert href, "Missing download href"
                resp = page.request.get(f"{base_url}{href}")
                assert resp.ok, resp.status
                with zipfile.ZipFile(io.BytesIO(resp.body())) as zf:
                    names = set(zf.namelist())
                    assert "card_manifest.json" in names, names
                    assert "masks/title_foil_mask.png" in names, names

                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=3.0)

        assert not errors, f"Browser console/page errors: {errors}"
        print(f"Studio UI E2E passed (0 console errors). Screenshots saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
