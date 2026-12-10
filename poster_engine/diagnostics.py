"""Standalone On-Demand Diagnostics & QA Preview Module for Card Asset Bundles.

Decouples all human inspection / QA preview generation (`card_composite.png`,
`parallax_grid.png`, `dof_bokeh.png`, `layers_contact_sheet.png`, `depth_vis.png`)
from the default production rendering pipeline so production bundles stay compact,
fast to render, and free of debug clutter.

Usage:
    from poster_engine.diagnostics import generate_bundle_diagnostics, inspect_card_bundle_zip

    out = generate_bundle_diagnostics(Path("outputs/card_bundles/my_poster"))
    out = inspect_card_bundle_zip(Path("outputs/card_bundles/my_poster.zip"))
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any, Optional
import zipfile

import cv2
import numpy as np
from PIL import Image

from poster_engine.card_bundle import load_card_bundle_as_stack, validate_card_bundle
from poster_engine.io_utils import write_image_rgb, write_json
from poster_engine.layers.live_action_depth import colorize_depth_closeness, render_layered_cinema_bokeh
from poster_engine.layers.seethrough_backend import MultiLayerStack


def _annotate_bar(img_rgb: np.ndarray, label: str) -> np.ndarray:
    out = img_rgb.copy()
    h, w = out.shape[:2]
    bar_h = max(24, min(38, int(round(h * 0.042))))
    cv2.rectangle(out, (0, 0), (w, bar_h), (16, 18, 24), -1)
    cv2.putText(
        out,
        label,
        (10, int(bar_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.45, min(0.72, bar_h / 42.0)),
        (240, 244, 250),
        1,
        cv2.LINE_AA,
    )
    return out


def _make_checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy = (np.arange(h) // tile) & 1
    xx = (np.arange(w) // tile) & 1
    grid = (yy[:, None] ^ xx[None, :]).astype(np.uint8)
    bg = np.where(grid[:, :, None] > 0, 210, 172).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def render_layers_contact_sheet(
    stack: MultiLayerStack,
    *,
    cell_max_dim: int = 540,
) -> np.ndarray:
    """Render all straight-alpha layers side-by-side over a checkerboard for quick QA."""
    h, w = int(stack.canvas_height), int(stack.canvas_width)
    scale = min(1.0, float(cell_max_dim) / float(max(1, h, w)))
    cw = max(64, int(round(w * scale)))
    ch = max(64, int(round(h * scale)))
    checker = _make_checkerboard(ch, cw, tile=max(8, min(18, cw // 20)))

    panels: list[np.ndarray] = []
    sep = np.full((ch, 6, 3), 24, dtype=np.uint8)
    for idx, ly in enumerate(stack.layers):
        rgba = ly.rgba
        if rgba.shape[:2] != (ch, cw):
            rgba = cv2.resize(rgba, (cw, ch), interpolation=cv2.INTER_AREA)
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = rgba[:, :, :3].astype(np.float32) * a + checker.astype(np.float32) * (1.0 - a)
        comp_u8 = np.clip(np.rint(comp), 0, 255).astype(np.uint8)
        warp_tag = "warp" if ly.allow_depth_warp else "lock"
        lbl = f"{idx}: {ly.name} (z={ly.closeness:.2f}, {warp_tag})"
        if panels:
            panels.append(sep)
        panels.append(_annotate_bar(comp_u8, lbl))
    return np.concatenate(panels, axis=1)


def generate_bundle_diagnostics(
    bundle_dir: Path,
    *,
    output_dir: Optional[Path] = None,
    yaw_deg: float = 10.0,
    pitch_deg: float = 0.0,
    enable_bokeh: bool = True,
    bokeh_intensity: float = 0.45,
    preview_max_dim: int = 900,
) -> dict[str, Any]:
    """Generate on-demand QA visual diagnostics for any production or full Card Asset Bundle.

    Writes diagnostic images to `output_dir` (default: `<bundle_dir>_diagnostics` sibling
    directory) so the clean production bundle directory and `.zip` archive stay untouched.
    """
    t0 = time.perf_counter()
    bundle_dir = Path(bundle_dir)
    out_dir = Path(output_dir) if output_dir is not None else (bundle_dir.parent / f"{bundle_dir.name}_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    valid, val_errors = validate_card_bundle(bundle_dir)
    stack, manifest = load_card_bundle_as_stack(bundle_dir)
    defaults = manifest.get("card_render_defaults") or {}
    focus_z = float(defaults.get("recommended_focus_depth", 0.50))
    shift_ratio = float(defaults.get("recommended_max_shift_ratio", 0.009))

    # 1. Zero-parallax 2D composite check
    comp_rgb = stack.composite_rgb()
    comp_path = write_image_rgb(out_dir / "card_composite.png", comp_rgb)

    # 2. Layered optical DoF preview
    bokeh_stack = stack
    if enable_bokeh and bokeh_intensity > 1e-3:
        bokeh_stack, dof_rgb = render_layered_cinema_bokeh(
            stack,
            focus_depth=focus_z,
            aperture=float(bokeh_intensity),
        )
    else:
        dof_rgb = comp_rgb
    bokeh_path = write_image_rgb(out_dir / "dof_bokeh.png", dof_rgb)

    # 3. 3-angle stereo parallax verification strip (Left / Center / Right)
    from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view

    p_dim = max(256, int(preview_max_dim))
    yaw = abs(float(yaw_deg))
    pitch = float(pitch_deg)
    left_v = render_multilayer_parallax_view(
        stack,
        yaw_deg=-yaw,
        pitch_deg=pitch,
        max_shift_ratio=shift_ratio,
        focus_depth=focus_z,
        preview_max_dim=p_dim,
    )
    mid_v = render_multilayer_parallax_view(
        stack,
        yaw_deg=0.0,
        pitch_deg=0.0,
        max_shift_ratio=shift_ratio,
        focus_depth=focus_z,
        preview_max_dim=p_dim,
    )
    right_v = render_multilayer_parallax_view(
        stack,
        yaw_deg=+yaw,
        pitch_deg=pitch,
        max_shift_ratio=shift_ratio,
        focus_depth=focus_z,
        preview_max_dim=p_dim,
    )
    p_sep = np.full((mid_v.shape[0], 4, 3), 24, dtype=np.uint8)
    grid_rgb = np.concatenate(
        [
            _annotate_bar(left_v, f"Left (-{yaw:.0f} deg)"),
            p_sep,
            _annotate_bar(mid_v, "Center (0 deg)"),
            p_sep,
            _annotate_bar(right_v, f"Right (+{yaw:.0f} deg)"),
        ],
        axis=1,
    )
    grid_path = write_image_rgb(out_dir / "parallax_grid.png", grid_rgb)

    # 4. Decomposed layers checkerboard contact sheet
    sheet_rgb = render_layers_contact_sheet(stack, cell_max_dim=min(540, p_dim))
    sheet_path = write_image_rgb(out_dir / "layers_contact_sheet.png", sheet_rgb)

    # 5. Optional depth visualization (from background depth layer or scene depth16)
    depth_vis_path: Optional[Path] = None
    depth_01: Optional[np.ndarray] = stack.background_depth_01
    if depth_01 is None:
        scene_depth_rel = (manifest.get("scene") or {}).get("refined_depth_16bit")
        if scene_depth_rel:
            dp = bundle_dir / scene_depth_rel
            if dp.is_file():
                with Image.open(dp) as dim:
                    raw16 = np.asarray(dim)
                if raw16.ndim == 3:
                    raw16 = raw16[:, :, 0]
                depth_01 = np.clip(raw16.astype(np.float32) / 65535.0, 0.0, 1.0)
    if depth_01 is not None:
        depth_vis_rgb = colorize_depth_closeness(depth_01)
        depth_vis_path = write_image_rgb(out_dir / "depth_vis.png", depth_vis_rgb)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    bundle_bytes = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file())
    diag_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())

    report = {
        "asset_id": manifest.get("asset_id"),
        "track": manifest.get("track"),
        "bundle_profile": manifest.get("bundle_profile", "full"),
        "bundle_valid": valid,
        "validation_errors": val_errors,
        "layer_count": len(stack.layers),
        "focus_depth": focus_z,
        "max_shift_ratio": shift_ratio,
        "bundle_size_bytes": bundle_bytes,
        "diagnostics_size_bytes": diag_bytes,
        "elapsed_ms": elapsed_ms,
        "files": {
            "card_composite": str(comp_path),
            "parallax_grid": str(grid_path),
            "dof_bokeh": str(bokeh_path),
            "layers_contact_sheet": str(sheet_path),
            "depth_vis": str(depth_vis_path) if depth_vis_path is not None else None,
        },
    }
    report_path = write_json(out_dir / "diagnostics_report.json", report)
    report["report_path"] = str(report_path)
    report["output_dir"] = str(out_dir)
    return report


def inspect_card_bundle_zip(
    zip_path: Path,
    *,
    output_dir: Optional[Path] = None,
    yaw_deg: float = 10.0,
    pitch_deg: float = 0.0,
    enable_bokeh: bool = True,
    bokeh_intensity: float = 0.45,
    preview_max_dim: int = 900,
) -> dict[str, Any]:
    """Extract a `.zip` Card Asset Bundle into a temp folder and generate QA diagnostics."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Card bundle zip not found: {zip_path}")
    target_out = Path(output_dir) if output_dir is not None else (zip_path.parent / f"{zip_path.stem}_diagnostics")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp) / "bundle"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        return generate_bundle_diagnostics(
            tmp_dir,
            output_dir=target_out,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            enable_bokeh=enable_bokeh,
            bokeh_intensity=bokeh_intensity,
            preview_max_dim=preview_max_dim,
        )
