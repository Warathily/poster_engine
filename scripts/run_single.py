"""CLI: Process a single poster image and export a v1.0.0 Asset Bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import (
    DepthConfig,
    DepthPostprocessConfig,
    OCRConfig,
    ParallaxConfig,
    PipelineConfig,
    default_outputs_root,
)
from poster_engine.dataset import PosterDataset
from poster_engine.pipeline import PosterIntelligencePipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Process a single poster with Poster Intelligence Engine.")
    parser.add_argument("--image", type=Path, help="Path to a poster image.")
    parser.add_argument("--asset-id", type=str, help="Asset ID from the dataset (e.g. 01_interstellar).")
    parser.add_argument("--model", choices=["da2_small", "da3_small"], default="da2_small")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--ocr-preset", choices=["ppocr_v6_det_v5_rec", "ppocr_v5_mobile", "ppocr_v6_medium"], default="ppocr_v6_det_v5_rec")
    parser.add_argument("--no-text-protection", action="store_true")
    parser.add_argument("--no-refinement", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.image:
        poster = PosterDataset.inspect_image(args.image)
    elif args.asset_id:
        ds = PosterDataset()
        poster = ds.get_by_asset_id(args.asset_id)
        if poster is None:
            print(f"Asset ID not found: {args.asset_id}", file=sys.stderr)
            return 1
    else:
        ds = PosterDataset()
        poster = ds.select_representatives(1)[0]

    refined = not args.no_refinement
    cfg = PipelineConfig(
        depth=DepthConfig(model_key=args.model, device=args.device),
        ocr=OCRConfig(enabled=True, ocr_preset=args.ocr_preset),
        postprocess=DepthPostprocessConfig(
            enable_percentile_clip=refined,
            enable_edge_aware_smooth=refined,
            enable_subject_contour_preserve=refined,
            enable_text_protection=(not args.no_text_protection) and refined,
            enable_soft_mask_blend=refined,
        ),
        parallax=ParallaxConfig(max_shift_ratio=0.025),
        save_multi_angle_preview=True,
    )

    tag = f"{args.model}_{'prot' if cfg.postprocess.enable_text_protection else 'raw'}"
    export_dir = args.out_dir or (default_outputs_root() / "assets" / poster.asset_id / tag)

    pipe = PosterIntelligencePipeline()
    out = pipe.process_poster(poster, cfg, export_dir=export_dir, use_cache=False)
    pipe.unload_models()

    print(json.dumps(out.processing_report, ensure_ascii=False, indent=2))
    print(f"\nExported bundle: {export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
