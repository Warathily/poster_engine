"""Automatic movie title/subtitle extraction using the fixed 6 GB CUDA profile."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb
from poster_engine.typography.title_engine import MovieTitleEngine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="海报文件路径或测试集 asset_id")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        record = PosterDataset().get_by_asset_id(args.input)
        if record is None:
            parser.error("输入不是现有文件或测试集中的精确 asset_id")
        source = record.path
    out_dir = args.output_dir or default_outputs_root() / "movie_titles" / source.stem
    engine = MovieTitleEngine()
    result = engine.extract(read_image_rgb(source))
    manifest = engine.export(out_dir, source, result)
    print(json.dumps({"manifest": str(manifest), **result.report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
