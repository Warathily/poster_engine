"""Phase 5A Verification Script: Priority Bad Case Fix on 02_lotr_fellowship (《指环王》).

Compares under identical input, angle (yaw=±10°), and max_shift_ratio=0.025:
  1. legacy_3layer (V1 baseline)
  2. text_first_3layer (V2 Phase 2)
  3. ldi_depth_layers (V2 Phase 3/4 LDI + SLIDE)
  4. qwen_image_layered (hardware feasibility report)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poster_engine.config import DepthConfig, DepthPostprocessConfig, OCRConfig
from poster_engine.dataset import PosterDataset
from poster_engine.depth import DepthModelManager
from poster_engine.io_utils import read_image_rgb, write_image_rgb, write_json
from poster_engine.lab.multilayer_webgl import render_multilayer_parallax_view
from poster_engine.layers import (
    LDIDepthLayeredReconstructor,
    PosterBackgroundInpainter,
    PosterMultiLayerReconstructor,
    QwenImageLayeredAdapter,
    evaluate_zero_parallax_recomposition,
    select_render_mode,
    separate_text_first,
)
from poster_engine.layers.ldi_reconstructor import _nearest_valid_extrapolate
from poster_engine.ocr import PosterOCREngine
from poster_engine.postprocess import refine_poster_depth


def _checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy = (np.arange(h) // tile)[:, None]
    xx = (np.arange(w) // tile)[None, :]
    dark = ((yy + xx) % 2 == 0)
    bg = np.where(dark[:, :, None], np.array([28, 32, 40], dtype=np.uint8), np.array([44, 50, 62], dtype=np.uint8))
    return bg


def _rgba_on_checker(rgba: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = _checkerboard(h, w).astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    out = rgb * a + bg * (1.0 - a)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _label_tile(img: np.ndarray, title: str, target_h: int = 560) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = _rgba_on_checker(img)
    h, w = img.shape[:2]
    scale = target_h / float(h)
    nw = max(32, int(round(w * scale)))
    resized = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_AREA)
    bar_h = 34
    canvas = np.full((target_h + bar_h, nw, 3), 18, dtype=np.uint8)
    canvas[bar_h:, :, :] = resized
    cv2.putText(
        canvas,
        title,
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 242, 252),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _hstack_pad(tiles: list[np.ndarray], pad: int = 8) -> np.ndarray:
    max_h = max(t.shape[0] for t in tiles)
    out_list = []
    for i, t in enumerate(tiles):
        if t.shape[0] < max_h:
            padded = np.full((max_h, t.shape[1], 3), 14, dtype=np.uint8)
            padded[: t.shape[0], :, :] = t
            t = padded
        out_list.append(t)
        if i < len(tiles) - 1:
            out_list.append(np.full((max_h, pad, 3), 10, dtype=np.uint8))
    return np.concatenate(out_list, axis=1)


def _vstack_pad(rows: list[np.ndarray], pad: int = 10) -> np.ndarray:
    max_w = max(r.shape[1] for r in rows)
    out_list = []
    for i, r in enumerate(rows):
        if r.shape[1] < max_w:
            padded = np.full((r.shape[0], max_w, 3), 14, dtype=np.uint8)
            padded[:, : r.shape[1], :] = r
            r = padded
        out_list.append(r)
        if i < len(rows) - 1:
            out_list.append(np.full((pad, max_w, 3), 10, dtype=np.uint8))
    return np.concatenate(out_list, axis=0)


def _unit_test_extrapolate() -> None:
    """Verify exact OpenCV distanceTransformWithLabels 1-based indexing."""
    vals = np.zeros((5, 5, 3), dtype=np.uint8)
    vals[0, 0] = [255, 0, 0]
    vals[4, 4] = [0, 255, 0]
    valid = np.zeros((5, 5), dtype=bool)
    valid[0, 0] = True
    valid[4, 4] = True
    ext, dist = _nearest_valid_extrapolate(vals, valid)
    assert tuple(ext[0, 1]) == (255, 0, 0), f"Unexpected ext[0,1]={ext[0,1]}"
    assert tuple(ext[4, 3]) == (0, 255, 0), f"Unexpected ext[4,3]={ext[4,3]}"
    assert abs(float(dist[0, 1]) - 1.0) < 1e-4, f"Unexpected dist[0,1]={dist[0,1]}"
    print("[PASS] _nearest_valid_extrapolate unit test verified.")


def main() -> None:
    _unit_test_extrapolate()

    out_dir = ROOT / "outputs" / "evaluations" / "lotr_v2_badcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Check Qwen-Image-Layered hardware feasibility
    qwen_report = QwenImageLayeredAdapter().check_hardware_support()
    print("[Qwen-Image-Layered Check]", json.dumps(qwen_report.to_dict(), ensure_ascii=False))

    # 1. Load 02_lotr_fellowship
    ds = PosterDataset()
    lotr = next((p for p in ds if "02_lotr" in p.asset_id), None)
    if lotr is None:
        raise RuntimeError("Could not find 02_lotr_fellowship in dataset!")
    image_rgb = read_image_rgb(lotr.path)
    print(f"[Loaded] {lotr.asset_id}: {image_rgb.shape[1]}x{image_rgb.shape[0]}")

    # 2. Run OCR once (CPU PaddleOCR, default ppocr_v6_det_v5_rec)
    ocr_engine = PosterOCREngine()
    ocr_res = ocr_engine.analyze(image_rgb, OCRConfig())
    print(
        f"[OCR] boxes={ocr_res.detected_boxes}, recognized={ocr_res.recognized_boxes}, "
        f"time={ocr_res.inference_time_ms:.1f}ms"
    )

    depth_mgr = DepthModelManager()
    depth_cfg = DepthConfig(model_key="da2_small", device="auto")
    pp_cfg = DepthPostprocessConfig(enable_text_protection=True)

    # 3. Raw-poster depth (for V1 Legacy 3-Layer baseline)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    raw_depth_res = depth_mgr.predict(image_rgb, depth_cfg)
    raw_ref = refine_poster_depth(
        raw_depth_res.raw_depth,
        raw_depth_res.near_is_larger,
        image_rgb,
        pp_cfg,
        text_mask_hard=ocr_res.hard_mask,
        text_mask_soft=ocr_res.soft_mask,
    )

    # 4. Phase 2 Text-First Separation
    inpainter = PosterBackgroundInpainter(backend="lama", device="auto", auto_unload=False)
    t_sep0 = time.perf_counter()
    text_sep = separate_text_first(
        image_rgb,
        ocr_res.boxes,
        inpaint_backend="lama",
        device="auto",
        shared_inpainter=inpainter,
    )
    sep_ms = (time.perf_counter() - t_sep0) * 1000.0
    print(
        f"[Text-First] sep_ms={sep_ms:.1f}, ocr_cov={text_sep.metadata['ocr_region_coverage']:.4f}, "
        f"alpha_cov={text_sep.metadata['text_alpha_coverage']:.4f}, "
        f"removal_cov={text_sep.metadata['text_removal_coverage']:.4f}, "
        f"non_mask_max_diff={text_sep.metadata['inpaint_meta'].get('non_mask_max_diff')}"
    )

    # 5. Clean Depth Estimation STRICTLY on text_free_scene_rgb
    tf_depth_res = depth_mgr.predict(text_sep.text_free_scene_rgb, depth_cfg)
    tf_ref = refine_poster_depth(
        tf_depth_res.raw_depth,
        tf_depth_res.near_is_larger,
        text_sep.text_free_scene_rgb,
        DepthPostprocessConfig(enable_text_protection=False),
    )
    depth_mgr.unload_all()

    # 6. Build all 3 stacks (Legacy 3-Layer, Text-First 3-Layer, LDI Depth-Aware)
    reconstructor = PosterMultiLayerReconstructor(use_neural_text_matter=True)
    ldi_reconstructor = LDIDepthLayeredReconstructor(use_neural_text_matter=True)

    # Mode A: Legacy 3-Layer
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    legacy_stack = reconstructor.build_3layer_stack(
        image_rgb,
        raw_ref.refined_closeness,
        ocr_res.boxes,
        shared_inpainter=inpainter,
    )
    legacy_ms = (time.perf_counter() - t0) * 1000.0
    legacy_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    legacy_diag = evaluate_zero_parallax_recomposition(
        image_rgb,
        legacy_stack,
        ocr_region_mask=text_sep.ocr_region_mask,
        text_alpha_mask=text_sep.text_alpha_mask,
    )

    # Mode B: Text-First 3-Layer
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tf3_stack = reconstructor.build_text_first_3layer_stack(
        image_rgb,
        tf_ref.refined_closeness,
        ocr_res.boxes,
        text_sep=text_sep,
        shared_inpainter=inpainter,
    )
    tf3_ms = (time.perf_counter() - t0) * 1000.0
    tf3_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    tf3_diag = evaluate_zero_parallax_recomposition(
        image_rgb,
        tf3_stack,
        ocr_region_mask=text_sep.ocr_region_mask,
        text_alpha_mask=text_sep.text_alpha_mask,
        text_removal_mask=text_sep.text_removal_mask,
        text_free_scene_rgb=text_sep.text_free_scene_rgb,
    )

    # Mode C: LDI Depth-Aware Stratified
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ldi_stack = ldi_reconstructor.build_ldi_stack(
        image_rgb,
        tf_ref.refined_closeness,
        ocr_res.boxes,
        text_sep=text_sep,
        max_shift_ratio=0.025,
        shared_inpainter=inpainter,
    )
    ldi_ms = (time.perf_counter() - t0) * 1000.0
    ldi_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    ldi_diag = evaluate_zero_parallax_recomposition(
        image_rgb,
        ldi_stack,
        ocr_region_mask=text_sep.ocr_region_mask,
        text_alpha_mask=text_sep.text_alpha_mask,
        text_removal_mask=text_sep.text_removal_mask,
        text_free_scene_rgb=text_sep.text_free_scene_rgb,
    )
    inpainter.unload()

    # Auto mode decision
    decision = select_render_mode(
        "auto",
        depth_closeness=tf_ref.refined_closeness,
        fallback_to_flat=tf_ref.fallback_to_flat,
        ldi_diag=ldi_diag.metrics,
        ldi_spatial_layers=int(ldi_stack.metadata.get("spatial_layer_count", 1)),
        birefnet_valid=tf3_stack.metadata.get("subject_meta", {}).get("birefnet_rejected_reason") is None,
        has_text=text_sep.has_text,
    )

    # 7. Save visual inspection grids
    # Grid 1: Text-First separation artifacts
    sep_row = _hstack_pad(
        [
            _label_tile(image_rgb, "1. Original LOTR", 520),
            _label_tile(text_sep.ocr_region_mask, "2. OCR Region Mask", 520),
            _label_tile(np.clip(text_sep.text_alpha_mask * 255, 0, 255).astype(np.uint8), "3. Text Alpha Mask", 520),
            _label_tile(text_sep.text_removal_mask, "4. Tight Removal Mask", 520),
            _label_tile(text_sep.text_free_scene_rgb, "5. Text-Free Scene (non-mask=0 diff)", 520),
            _label_tile(text_sep.text_rgba, "6. Decontaminated Text RGBA", 520),
        ]
    )
    write_image_rgb(out_dir / "lotr_text_first_grid.png", sep_row)

    # Grid 2: Per-layer comparison of Legacy vs Text-First 3-Layer vs LDI Depth-Aware
    row_leg = _hstack_pad(
        [_label_tile(l.rgba, f"Legacy L{i}: {l.name} (z={l.closeness:.2f})", 480) for i, l in enumerate(legacy_stack.layers)]
    )
    row_tf3 = _hstack_pad(
        [_label_tile(l.rgba, f"TextFirst3L L{i}: {l.name} (z={l.closeness:.2f})", 480) for i, l in enumerate(tf3_stack.layers)]
    )
    row_ldi = _hstack_pad(
        [_label_tile(l.rgba, f"LDI L{i}: {l.name} (z={l.closeness:.2f})", 480) for i, l in enumerate(ldi_stack.layers)]
    )
    write_image_rgb(out_dir / "lotr_layers_comparison.png", _vstack_pad([row_leg, row_tf3, row_ldi]))

    # Grid 3: Zero-Parallax Recomp + 5x Error Heatmap + Parallax (-10 deg, +10 deg) at identical params
    parallax_rows = []
    for tag, stk, diag in [
        ("Legacy 3-Layer", legacy_stack, legacy_diag),
        ("Text-First 3-Layer", tf3_stack, tf3_diag),
        ("LDI Depth-Aware", ldi_stack, ldi_diag),
    ]:
        p_left = render_multilayer_parallax_view(stk, yaw_deg=-10.0, pitch_deg=0.0, max_shift_ratio=0.025)
        p_right = render_multilayer_parallax_view(stk, yaw_deg=10.0, pitch_deg=0.0, max_shift_ratio=0.025)
        m = diag.metrics
        row = _hstack_pad(
            [
                _label_tile(diag.recomposed_rgb, f"{tag} | 0-deg PSNR={m['psnr_db']}dB SSIM={m['ssim']}", 500),
                _label_tile(diag.error_heatmap_rgb, f"{tag} | 5x Err MAE={m['mae']} TxtMAE={m['text_region_mae']}", 500),
                _label_tile(p_left, f"{tag} | Parallax yaw=-10 deg", 500),
                _label_tile(p_right, f"{tag} | Parallax yaw=+10 deg", 500),
            ]
        )
        parallax_rows.append(row)
    write_image_rgb(out_dir / "lotr_parallax_and_error.png", _vstack_pad(parallax_rows))

    summary = {
        "asset_id": lotr.asset_id,
        "resolution": [int(image_rgb.shape[1]), int(image_rgb.shape[0])],
        "qwen_hardware_check": qwen_report.to_dict(),
        "auto_mode_decision": decision.to_dict(),
        "text_separation_ms": round(sep_ms, 2),
        "text_separation_meta": text_sep.metadata,
        "modes": {
            "legacy_3layer": {
                "build_ms": round(legacy_ms, 2),
                "peak_vram_mb": round(legacy_vram, 1),
                "layer_count": len(legacy_stack.layers),
                "inpaint_hole_ratio": legacy_stack.metadata.get("inpaint_meta", {}).get("mask_coverage_ratio"),
                "diagnostics": legacy_diag.metrics,
            },
            "text_first_3layer": {
                "build_ms": round(tf3_ms, 2),
                "peak_vram_mb": round(tf3_vram, 1),
                "layer_count": len(tf3_stack.layers),
                "inpaint_hole_ratio": tf3_stack.metadata.get("inpaint_hole_ratio"),
                "diagnostics": tf3_diag.metrics,
            },
            "ldi_depth_layers": {
                "build_ms": round(ldi_ms, 2),
                "peak_vram_mb": round(ldi_vram, 1),
                "layer_count": len(ldi_stack.layers),
                "spatial_layer_count": ldi_stack.metadata.get("spatial_layer_count"),
                "strata_meta": ldi_stack.metadata.get("strata_meta"),
                "inpaint_hole_ratio": ldi_stack.metadata.get("inpaint_hole_ratio"),
                "diagnostics": ldi_diag.metrics,
            },
        },
    }
    write_json(out_dir / "lotr_v2_metrics.json", summary)
    print("\n=== LOTR V2 Comparison Summary ===")
    print(json.dumps(summary["modes"], indent=2, ensure_ascii=False))
    print("[Auto Mode Decision]", json.dumps(decision.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
