"""Standalone CLI for High-Quality Poster Title & Text Removal / Clean Scene Inpainting.

Examples:
  # Remove only main title & subtitle (auto-reuses existing MovieTitleEngine output if SHA matches)
  python scripts/run_clean_scene.py --input 02_lotr_fellowship --scope title_only

  # Remove title + subtitle + cast + taglines + billing blocks (full clean poster)
  python scripts/run_clean_scene.py --input 02_lotr_fellowship --scope all_text

  # Explicitly point to a MovieTitleEngine output folder
  python scripts/run_clean_scene.py --input "path/to/poster.jpg" --title-dir "outputs/movie_titles/poster" --scope all_text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    find_existing_title_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="海报文件路径或测试集 asset_id")
    parser.add_argument(
        "--title-dir",
        type=Path,
        default=None,
        help="已有 MovieTitleEngine 导出目录（含 combined_rgba.png）；未指定时自动检索同哈希缓存",
    )
    parser.add_argument(
        "--no-reuse-title",
        action="store_true",
        help="不复用已有标题提取缓存，重新运行 MovieTitleEngine",
    )
    parser.add_argument(
        "--scope",
        choices=("title_only", "all_text", "non_title_only"),
        default="title_only",
        help="去字范围：title_only=仅去主副标题；all_text=主副标题+演职员/宣传语全去字；non_title_only=仅去非标题杂字",
    )
    parser.add_argument(
        "--backend",
        choices=("lama", "opencv_fast"),
        default="lama",
        help="补全引擎：lama (Big-LaMa 原生分辨率局部裁剪) 或 opencv_fast (CPU 快速回退)",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--max-crop-side", type=int, default=1280)
    parser.add_argument("--halo-sensitivity", type=float, default=1.0)
    parser.add_argument("--dilation-scale", type=float, default=1.0)
    parser.add_argument("--no-halo", action="store_true", help="关闭阴影/外发光光晕自动检测")
    parser.add_argument("--no-grain", action="store_true", help="关闭局部胶片颗粒匹配")
    parser.add_argument("--no-hisam-nontitle", action="store_true", help="大号非标题文字禁用 Hi-SAM 精细笔画分割")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    source = Path(args.input)
    asset_id = None
    if not source.is_file():
        record = PosterDataset().get_by_asset_id(args.input)
        if record is None:
            parser.error("输入不是现有文件或测试集中的精确 asset_id")
        source = record.path
        asset_id = record.asset_id

    out_dir = args.output_dir or (default_outputs_root() / "clean_scenes" / f"{source.stem}_{args.scope}")
    cfg = CleanSceneConfig(
        removal_scope=args.scope,
        inpaint_backend=args.backend,
        device=args.device,
        max_crop_side=args.max_crop_side,
        enable_shadow_halo_detection=not args.no_halo,
        halo_sensitivity=args.halo_sensitivity,
        stroke_dilation_scale=args.dilation_scale,
        enable_grain_matching=not args.no_grain,
        use_hisam_for_large_nontitle=not args.no_hisam_nontitle,
    )

    title_dir = args.title_dir
    if title_dir is None and not args.no_reuse_title:
        title_dir = find_existing_title_dir(source, asset_id=asset_id)

    engine = PosterCleanSceneEngine(device=args.device)
    if title_dir is not None and (title_dir / "combined_rgba.png").is_file():
        result = engine.clean_from_title_dir(source, title_dir, cfg=cfg)
        title_source = f"reused:{title_dir}"
    else:
        rgb = read_image_rgb(source)
        result, title_res = engine.clean_poster_end_to_end(rgb, cfg=cfg)
        # Also save the freshly extracted title bundle alongside if we ran MovieTitleEngine
        from poster_engine.typography.title_engine import MovieTitleEngine

        title_dir = out_dir / "extracted_title"
        MovieTitleEngine.export(title_dir, source, title_res)
        title_source = f"extracted:{title_dir}"

    manifest = engine.export(out_dir, source, result, title_dir=title_dir)
    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "title_source": title_source,
                "metrics": result.metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
