"""CLI: Batch process dataset posters and export Asset Bundles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import (
    DepthConfig,
    DepthPostprocessConfig,
    OCRConfig,
    PipelineConfig,
    default_outputs_root,
)
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import write_json
from poster_engine.pipeline import PosterIntelligencePipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch process posters from the dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--category", action="append", default=None, help="Filter by category (repeatable).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", choices=["da2_small", "da3_small"], default="da2_small")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--ocr-preset", choices=["ppocr_v6_det_v5_rec", "ppocr_v5_mobile", "ppocr_v6_medium"], default="ppocr_v6_det_v5_rec")
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args()

    ds = PosterDataset(dataset_dir=args.dataset_dir)
    posters = ds.select_batch(categories=args.category, limit=args.limit)
    cfg = PipelineConfig(
        depth=DepthConfig(model_key=args.model, device=args.device),
        ocr=OCRConfig(enabled=True, ocr_preset=args.ocr_preset),
        postprocess=DepthPostprocessConfig(),
        save_multi_angle_preview=True,
    )
    out_root = args.out_root or (default_outputs_root() / "assets")
    pipe = PosterIntelligencePipeline()
    records = pipe.process_batch(
        posters,
        cfg,
        output_root=out_root,
        progress_cb=lambda i, n, p, st: print(f"[{i}/{n}] {p.asset_id}: {st}", flush=True),
    )
    pipe.unload_models()
    report_path = write_json(out_root / f"batch_report_{args.model}.json", records)
    print(f"Batch finished ({len(records)} posters). Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
