"""CLI: Run A/B/C/D Evaluation Suite on representative posters or full dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.dataset import PosterDataset
from poster_engine.evaluation import run_evaluation_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Run A/B/C/D poster evaluation suite.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument(
        "--scope",
        choices=["representatives", "all"],
        default="representatives",
        help="representatives = 1 per category (6 posters); all = all valid posters.",
    )
    parser.add_argument("--per-category", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--ocr-preset", choices=["ppocr_v6_det_v5_rec", "ppocr_v5_mobile", "ppocr_v6_medium"], default="ppocr_v6_det_v5_rec")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ds = PosterDataset(dataset_dir=args.dataset_dir)
    if args.scope == "representatives":
        posters = ds.select_representatives(per_category=args.per_category)
    else:
        posters = ds.valid_records

    summary = run_evaluation_suite(
        ds,
        posters,
        output_dir=args.out_dir,
        device=args.device,
        ocr_preset=args.ocr_preset,
    )
    print(f"\nEvaluation complete! Reports saved to: {summary['eval_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
