"""CLI runner for single-poster GPU typography matting extraction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb
from poster_engine.typography import PosterTypographyEngine, TypographyConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Poster Typography Matting Engine — Single Poster CLI")
    parser.add_argument("--input", type=str, required=True, help="Poster path or dataset asset_id")
    parser.add_argument(
        "--quality",
        type=str,
        default="ultra",
        choices=["ultra", "balanced", "fast", "legacy_ocr_net"],
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output-dir", type=str, default="")
    args = parser.parse_args()

    p = Path(args.input)
    if p.is_file():
        asset_id = p.stem
        rgb = read_image_rgb(p)
    else:
        ds = PosterDataset()
        rec = ds.get_by_asset_id(args.input)
        if rec is None:
            raise SystemExit(f"Poster not found: {args.input}")
        asset_id = rec.asset_id
        rgb = read_image_rgb(rec.path)

    out_dir = Path(args.output_dir) if args.output_dir else (default_outputs_root() / "typography_single" / asset_id)
    engine = PosterTypographyEngine(device=args.device, keep_models_loaded=False)
    cfg = TypographyConfig(quality_mode=args.quality, device=args.device)
    res = engine.extract(rgb, cfg)
    files = engine.export_bundle(out_dir, asset_id, rgb, res)
    engine.unload_gpu_models()

    m = res.metrics
    print(f"=== {asset_id} ({args.quality}) ===")
    print(f"Total time : {m['total_time_ms']:.1f} ms | Peak VRAM: {m['peak_vram_mb']:.1f} MB")
    print(
        f"Stroke cov : {m['stroke_coverage_pct']:.2f}% | Crisp: {m['crisp_stroke_ratio']*100:.1f}% | "
        f"OCR recall: {m['ocr_box_recall']*100:.1f}% | Hi-SAM discovery gain: {m['hisam_discovery_gain_pct']:.1f}%"
    )
    print(
        f"Recomp     : PSNR={m['recomp_psnr_db']:.2f} dB | SSIM={m['recomp_ssim']:.4f} | "
        f"MAE={m['recomp_mae']:.3f} | Stroke MAE={m['text_stroke_mae']:.3f} | "
        f"Non-mask diff={m['non_mask_max_diff']}"
    )
    print(
        f"Regions    : total={len(res.regions)} (title={m['title_region_count']}, "
        f"cast={m['cast_region_count']}, billing={m['billing_region_count']})"
    )
    print(f"Exported   : {out_dir} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
