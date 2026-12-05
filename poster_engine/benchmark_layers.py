"""Stratified Dev (18) / Held-Out Val (12) Stage-Batched GPU Benchmark & Objective Evaluator.

Uses stage-batched single-model GPU execution + disk caching of raw Depth / raw OCR / raw BiRefNet
outputs so iterative optimization and Dev/Val ablations run 5-10x faster on RTX 3060 GPU without
reloading weights per poster.
"""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np

from poster_engine.config import (
    DepthConfig,
    DepthPostprocessConfig,
    OCRConfig,
    default_outputs_root,
)
from poster_engine.dataset import PosterDataset, PosterRecord
from poster_engine.depth import DepthModelManager
from poster_engine.io_utils import read_image_rgb, read_json, write_image_rgb, write_json
from poster_engine.layers import (
    BiRefNetSubjectSegmenter,
    MultiLayerStack,
    NeuralTextStrokeMatter,
    PosterBackgroundInpainter,
    PosterMultiLayerReconstructor,
)
from poster_engine.ocr import PosterOCREngine, build_text_protection_masks, render_ocr_visualization
from poster_engine.ocr.title_rescue import rescue_spaced_title_letters
from poster_engine.postprocess import refine_poster_depth

# Stratified split: 3 Dev + 2 Held-Out Val per category (deterministic, zero hardcoded names)
VAL_INDICES_IN_CAT = (1, 4)


def build_stratified_split(dataset: PosterDataset) -> dict[str, list[PosterRecord]]:
    dev: list[PosterRecord] = []
    val: list[PosterRecord] = []
    for cat in dataset.categories:
        recs = [r for r in dataset.valid_records if r.category == cat]
        for idx, rec in enumerate(recs):
            if idx in VAL_INDICES_IN_CAT:
                val.append(rec)
            else:
                dev.append(rec)
    return {"dev": dev, "val": val}


def _rgba_on_dark_checker(rgba: np.ndarray, tile: int = 16) -> np.ndarray:
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w))
    grid = (((yy // tile) + (xx // tile)) % 2).astype(np.float32)
    bg = np.where(grid[:, :, None] > 0.5, 40.0, 24.0)
    bg_rgb = np.repeat(bg, 3, axis=2)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    comp = rgba[:, :, :3].astype(np.float32) * a + bg_rgb * (1.0 - a)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def _grad_energy(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def compute_layer_metrics(
    orig_rgb: np.ndarray,
    stack: MultiLayerStack,
    ocr_boxes: list[dict[str, Any]],
) -> dict[str, Any]:
    h, w = orig_rgb.shape[:2]
    recomp = stack.composite_rgb()

    diff = orig_rgb.astype(np.float32) - recomp.astype(np.float32)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 * 255.0) / mse))

    poly_mask = np.zeros((h, w), dtype=np.uint8)
    for b in ocr_boxes:
        if not b.get("protected", True):
            continue
        poly = b.get("polygon")
        if poly and len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
            cv2.fillPoly(poly_mask, [np.rint(pts).astype(np.int32)], 255)
    has_text_boxes = bool(np.any(poly_mask > 0))

    bg_layer = next((l for l in stack.layers if l.name == "background_inpainted"), None)
    subj_layer = next((l for l in stack.layers if l.name == "subject_foreground"), None)
    text_layer = next((l for l in stack.layers if l.name == "text_foreground"), None)

    text_recomp_mae = float(np.mean(np.abs(diff[poly_mask > 0]))) if has_text_boxes else 0.0

    if has_text_boxes and bg_layer is not None:
        g_orig = _grad_energy(orig_rgb)
        g_bg = _grad_energy(bg_layer.rgba[:, :, :3])
        e_orig = float(np.mean(g_orig[poly_mask > 0])) + 1e-5
        e_bg = float(np.mean(g_bg[poly_mask > 0]))
        bg_text_residual_ratio = e_bg / e_orig
    else:
        bg_text_residual_ratio = 0.0

    # Measure whether any text-shaped hole exists inside Layer 1 where text overlaps subject
    subj_text_hole_ratio = 0.0
    if subj_layer is not None and text_layer is not None and has_text_boxes:
        subj_solid = subj_layer.rgba[:, :, 3] > 32
        # Dilated subject hull minus actual solid inside text boxes
        k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        subj_closed = cv2.morphologyEx(subj_solid.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_fill) > 0
        holes_in_text = subj_closed & (~subj_solid) & (poly_mask > 0)
        denom = float(np.sum(subj_closed & (poly_mask > 0)))
        subj_text_hole_ratio = float(np.sum(holes_in_text)) / denom if denom > 20 else 0.0

    subject_active = subj_layer is not None
    subject_coverage = float(np.mean(subj_layer.rgba[:, :, 3] > 32)) if subj_layer is not None else 0.0
    text_stroke_coverage = float(np.mean(text_layer.rgba[:, :, 3] > 32)) if text_layer is not None else 0.0

    return {
        "recomp_psnr_db": round(psnr, 2),
        "text_recomp_mae": round(text_recomp_mae, 3),
        "bg_text_residual_ratio": round(bg_text_residual_ratio, 4),
        "subj_text_hole_ratio": round(subj_text_hole_ratio, 4),
        "subject_active": subject_active,
        "subject_backend": (stack.metadata.get("subject_meta") or {}).get("backend", "none"),
        "subject_coverage": round(subject_coverage, 4),
        "text_layer_active": text_layer is not None,
        "text_stroke_coverage": round(text_stroke_coverage, 4),
        "text_method": (stack.metadata.get("text_meta") or {}).get("method", "none"),
        "layer_count": len(stack.layers),
    }


def build_4panel_sheet(
    poster: PosterRecord,
    orig_rgb: np.ndarray,
    stack: MultiLayerStack,
    ocr_vis: np.ndarray,
    target_h: int = 440,
) -> np.ndarray:
    def fit(img: np.ndarray, title: str) -> np.ndarray:
        h, w = img.shape[:2]
        sc = target_h / float(h)
        nw = max(40, int(round(w * sc)))
        r = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_AREA)
        bar = np.full((30, nw, 3), 18, dtype=np.uint8)
        cv2.putText(bar, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1, cv2.LINE_AA)
        return np.concatenate([bar, r], axis=0)

    h, w = orig_rgb.shape[:2]
    empty = np.full((h, w, 3), 28, dtype=np.uint8)
    cv2.putText(empty, "EMPTY", (w // 4, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (120, 120, 130), 4)

    bg_l = next((l for l in stack.layers if l.name == "background_inpainted"), None)
    subj_l = next((l for l in stack.layers if l.name == "subject_foreground"), None)
    text_l = next((l for l in stack.layers if l.name == "text_foreground"), None)

    p0 = fit(ocr_vis, f"{poster.asset_id} OCR")
    p1 = fit(bg_l.rgba[:, :, :3] if bg_l else empty, "L0: BG Inpainted")
    p2 = fit(_rgba_on_dark_checker(subj_l.rgba) if subj_l else empty, "L1: Subject RGBA")
    p3 = fit(_rgba_on_dark_checker(text_l.rgba) if text_l else empty, "L2: Text RGBA")
    return np.concatenate([p0, p1, p2, p3], axis=1)


def run_split_benchmark(
    split_name: Literal["dev", "val", "all"],
    run_name: str,
    *,
    dataset: Optional[PosterDataset] = None,
    device: str = "cuda",
    inpaint_backend: str = "lama",
    ocr_preset: str = "ppocr_v6_det_v5_rec",
    use_neural_text_matter: bool = True,
    enable_title_band_rescue: bool = True,
    out_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Stage-batched GPU benchmark with disk caching for raw Depth, OCR, and BiRefNet."""
    ds = dataset or PosterDataset()
    splits = build_stratified_split(ds)
    posters = ds.valid_records if split_name == "all" else splits[split_name]

    bench_root = default_outputs_root() / "benchmarks"
    cache_dir = bench_root / ".feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir = Path(out_root) if out_root else (bench_root / f"{run_name}_{split_name}")
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    images: dict[str, np.ndarray] = {p.asset_id: read_image_rgb(p.path) for p in posters}

    # ==================== STAGE 1: Batched GPU Depth (DA2-Small) ====================
    depths: dict[str, np.ndarray] = {}
    missing_depth = [p for p in posters if not (cache_dir / f"{p.sha256[:16]}_da2.npy").is_file()]
    if missing_depth:
        print(f"[Stage 1/4] Computing DA2-Small depth on {device} for {len(missing_depth)} uncached posters...", flush=True)
        dm = DepthModelManager()
        dcfg = DepthConfig(model_key="da2_small", device=device)  # type: ignore[arg-type]
        for p in missing_depth:
            res = dm.predict(images[p.asset_id], dcfg)
            np.save(cache_dir / f"{p.sha256[:16]}_da2.npy", res.raw_depth)
        dm.unload_all()
    for p in posters:
        depths[p.asset_id] = np.load(cache_dir / f"{p.sha256[:16]}_da2.npy")

    # ==================== STAGE 2: Batched Raw OCR (Cached) + Title Rescue ====================
    raw_ocr_boxes: dict[str, list[dict[str, Any]]] = {}
    ocr_cfg = OCRConfig(enabled=True, ocr_preset=ocr_preset, enable_title_band_rescue=False)  # type: ignore[arg-type]
    missing_ocr = [p for p in posters if not (cache_dir / f"{p.sha256[:16]}_ocr_{ocr_preset}.json").is_file()]
    if missing_ocr:
        print(f"[Stage 2/4] Running PaddleOCR ({ocr_preset}) for {len(missing_ocr)} uncached posters...", flush=True)
        ocr_eng = PosterOCREngine()
        for idx, p in enumerate(missing_ocr, start=1):
            ores = ocr_eng.analyze(images[p.asset_id], ocr_cfg)
            write_json(cache_dir / f"{p.sha256[:16]}_ocr_{ocr_preset}.json", {"boxes": ores.boxes})
            print(f"  OCR [{idx}/{len(missing_ocr)}] {p.asset_id}: {ores.detected_boxes} boxes ({ores.inference_time_ms:.0f}ms)", flush=True)
    for p in posters:
        cached = read_json(cache_dir / f"{p.sha256[:16]}_ocr_{ocr_preset}.json")
        raw_ocr_boxes[p.asset_id] = cached["boxes"]

    # ==================== STAGE 3: Batched GPU BiRefNet Subject Matting ====================
    biref_alphas: dict[str, np.ndarray] = {}
    biref_metas: dict[str, dict[str, Any]] = {}
    missing_seg = [p for p in posters if not (cache_dir / f"{p.sha256[:16]}_biref.npy").is_file()]
    if missing_seg:
        print(f"[Stage 3/4] Running BiRefNet_lite on {device} for {len(missing_seg)} uncached posters...", flush=True)
        seg = BiRefNetSubjectSegmenter(device=device, auto_unload=False)
        for p in missing_seg:
            alpha, meta = seg.predict_alpha(images[p.asset_id], None)
            np.save(cache_dir / f"{p.sha256[:16]}_biref.npy", alpha.astype(np.float16))
            write_json(cache_dir / f"{p.sha256[:16]}_biref.json", meta)
        seg.unload()
    for p in posters:
        biref_alphas[p.asset_id] = np.load(cache_dir / f"{p.sha256[:16]}_biref.npy").astype(np.float32)
        biref_metas[p.asset_id] = read_json(cache_dir / f"{p.sha256[:16]}_biref.json")

    # ==================== STAGE 4: Shared GPU TextStrokeNet + Big-LaMa Layer Build ====================
    print(f"[Stage 4/4] Building 3-layer stacks (neural_text={use_neural_text_matter}, title_rescue={enable_title_band_rescue})...", flush=True)
    reconstructor = PosterMultiLayerReconstructor(use_neural_text_matter=use_neural_text_matter)
    shared_text = NeuralTextStrokeMatter(device=device, auto_unload=False) if use_neural_text_matter else None
    shared_inp = PosterBackgroundInpainter(backend=inpaint_backend, device=device, auto_unload=False)  # type: ignore[arg-type]

    post_cfg = DepthPostprocessConfig()
    records: list[dict[str, Any]] = []

    try:
        for idx, poster in enumerate(posters, start=1):
            t0 = time.perf_counter()
            rgb = images[poster.asset_id]
            h, w = rgb.shape[:2]
            boxes = [dict(b) for b in raw_ocr_boxes[poster.asset_id]]
            rescued = 0
            if enable_title_band_rescue and boxes:
                boxes, rescued = rescue_spaced_title_letters(rgb, boxes)

            hard_m, soft_m, _ = build_text_protection_masks((h, w), boxes, ocr_cfg)
            ocr_vis = render_ocr_visualization(rgb, boxes, soft_m)

            ref_res = refine_poster_depth(
                raw_depth=depths[poster.asset_id],
                near_is_larger=True,
                image_rgb=rgb,
                cfg=post_cfg,
                text_mask_hard=hard_m,
                text_mask_soft=soft_m,
            )

            stack = reconstructor.build_3layer_stack(
                rgb,
                ref_res.refined_closeness,
                boxes,
                inpaint_backend=inpaint_backend,  # type: ignore[arg-type]
                device=device,
                source_path=str(poster.path),
                precomputed_subject_alpha=biref_alphas[poster.asset_id],
                precomputed_subject_meta=biref_metas[poster.asset_id],
                shared_inpainter=shared_inp,
                shared_text_matter=shared_text,
            )
            metrics = compute_layer_metrics(rgb, stack, boxes)
            sheet = build_4panel_sheet(poster, rgb, stack, ocr_vis)
            sheet_path = write_image_rgb(sheets_dir / f"{poster.asset_id}_4panel.png", sheet)

            rec = {
                "asset_id": poster.asset_id,
                "category": poster.category,
                "title_zh": poster.manifest_meta.get("title_zh", ""),
                "status": "ok",
                "ocr_boxes": len(boxes),
                "rescued_title_boxes": rescued,
                **metrics,
                "layer_build_ms": stack.metadata.get("total_layer_build_ms", 0.0),
                "total_sec": round(time.perf_counter() - t0, 2),
                "sheet_path": str(sheet_path),
                "error": "",
            }
            records.append(rec)
            print(
                f"  [{idx:02d}/{len(posters):02d}] {poster.asset_id:28s} | "
                f"PSNR={rec['recomp_psnr_db']:5.2f}dB | textMAE={rec['text_recomp_mae']:5.2f} | "
                f"bgResid={rec['bg_text_residual_ratio']:.3f} | hole={rec['subj_text_hole_ratio']:.3f} | "
                f"subj={'OK' if rec['subject_active'] else '2LYR':4s}({rec['subject_coverage']*100:4.1f}%,{rec['subject_backend'][:10]}) | "
                f"ocr={rec['ocr_boxes']:2d}(+{rescued}resc) | {rec['total_sec']:.1f}s",
                flush=True,
            )
    finally:
        if shared_text is not None:
            shared_text.unload()
        shared_inp.unload()

    ok = [r for r in records if r["status"] == "ok"]
    agg = {
        "run_name": run_name,
        "split": split_name,
        "created_at": datetime.now().astimezone().isoformat(),
        "total": len(records),
        "succeeded": len(ok),
        "failed": len(records) - len(ok),
        "wall_time_sec": round(time.perf_counter() - t_all, 2),
        "avg_recomp_psnr_db": round(float(np.mean([r["recomp_psnr_db"] for r in ok])), 2) if ok else 0.0,
        "avg_text_recomp_mae": round(float(np.mean([r["text_recomp_mae"] for r in ok])), 3) if ok else 0.0,
        "avg_bg_text_residual_ratio": round(float(np.mean([r["bg_text_residual_ratio"] for r in ok])), 4) if ok else 0.0,
        "avg_subj_text_hole_ratio": round(float(np.mean([r["subj_text_hole_ratio"] for r in ok])), 4) if ok else 0.0,
        "subject_active_rate": round(float(np.mean([1.0 if r["subject_active"] else 0.0 for r in ok])), 4) if ok else 0.0,
        "text_layer_active_rate": round(float(np.mean([1.0 if r["text_layer_active"] else 0.0 for r in ok])), 4) if ok else 0.0,
        "total_rescued_title_boxes": int(sum(r.get("rescued_title_boxes", 0) for r in ok)),
        "avg_ocr_boxes": round(float(np.mean([r["ocr_boxes"] for r in ok])), 2) if ok else 0.0,
    }

    payload = {"summary": agg, "records": records}
    write_json(out_dir / "benchmark_report.json", payload)

    fields = list(dict.fromkeys(k for r in records for k in r))
    with (out_dir / "benchmark_report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    sheet_imgs = []
    for r in ok:
        sp = Path(r["sheet_path"])
        if sp.is_file():
            raw = np.fromfile(str(sp), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if im is not None:
                im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                scale = 1400.0 / float(im_rgb.shape[1])
                nh = max(100, int(round(im_rgb.shape[0] * scale)))
                sheet_imgs.append(cv2.resize(im_rgb, (1400, nh), interpolation=cv2.INTER_AREA))
    for chunk_idx in range(0, len(sheet_imgs), 6):
        mega = np.concatenate(sheet_imgs[chunk_idx : chunk_idx + 6], axis=0)
        write_image_rgb(out_dir / f"overview_part_{chunk_idx // 6 + 1}.png", mega)

    print("\n=== SUMMARY ===", json.dumps(agg, ensure_ascii=False, indent=2), flush=True)
    return payload
