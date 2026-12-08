"""CLI for Track 1: Live-Action Cinema Depth Stratification & Linear-Light Bokeh.

Consumes `clean_scene.png` (and optional `title_rgba.png` / `subtitle_rgba.png`) to
produce continuous 16-bit depth, subject-aware LDI RGBA layers with narrow-band
disocclusion inpainting, cinema optical DoF Bokeh, rack-focus comparisons, and
stereo parallax previews.

Examples:
  # Auto-locate clean_scene (all_text) & linked title layers for a dataset poster
  python scripts/run_live_action_depth.py --input 02_lotr_fellowship

  # Specify explicit clean_scene dir and title dir with hexagonal f/1.4 bokeh
  python scripts/run_live_action_depth.py --clean-dir outputs/clean_scene_validation/06_dune_all_text --bokeh-shape hexagon --aperture 0.65
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    find_existing_title_dir,
)
from poster_engine.layers.live_action_depth import (
    LiveActionDepthConfig,
    LiveActionDepthEngine,
    find_existing_clean_scene_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="测试集 asset_id 或海报原图路径")
    parser.add_argument("--clean-dir", type=Path, default=None, help="已有 clean_scene 目录（含 clean_scene.png）")
    parser.add_argument("--title-dir", type=Path, default=None, help="可选：已有 MovieTitleEngine 目录（含 title_rgba.png）")
    parser.add_argument("--scope", choices=("all_text", "title_only"), default="all_text", help="若需现算无字底图或自动检索时的偏好模式")
    parser.add_argument("--depth-model", choices=("da3_small", "da2_small"), default="da3_small")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--layers", type=int, default=0, help="空间层数：0=自动(2-4)，或手动指定 1..4")
    parser.add_argument("--aperture", type=float, default=0.55, help="光圈散景强度（0=全清晰，0.55=电影浅景深，1.0=强散景）")
    parser.add_argument("--focus-depth", type=float, default=None, help="焦点平面近度 [0..1]；不填则自动对焦主体")
    parser.add_argument("--bokeh-shape", choices=("disc", "hexagon"), default="disc")
    parser.add_argument("--no-bokeh", action="store_true", help="关闭光学散景虚化，仅输出锐利多层")
    parser.add_argument("--no-subject", action="store_true", help="关闭 BiRefNet 主体引导深度精修")
    parser.add_argument("--no-title-shadow", action="store_true", help="关闭标题悬浮微投影")
    parser.add_argument("--inpaint-backend", choices=("lama", "opencv_fast"), default="lama")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    clean_dir = args.clean_dir
    title_dir = args.title_dir
    stem = None

    if clean_dir is None:
        if not args.input:
            parser.error("请至少提供 --clean-dir 或 --input")
        src = Path(args.input)
        aid = None
        if not src.is_file():
            rec = PosterDataset().get_by_asset_id(args.input)
            if rec is None:
                parser.error("输入不是有效文件路径或精确 asset_id")
            src = rec.path
            aid = rec.asset_id
        stem = aid or src.stem
        clean_dir = find_existing_clean_scene_dir(stem, preferred_scope=args.scope)
        if clean_dir is None:
            # Automatically run CleanScene (reusing existing title cache if present)
            if title_dir is None:
                title_dir = find_existing_title_dir(src, asset_id=aid)
            cs_engine = PosterCleanSceneEngine(device=args.device)
            cs_cfg = CleanSceneConfig(removal_scope=args.scope, device=args.device)
            clean_dir = default_outputs_root() / "clean_scenes" / f"{stem}_{args.scope}"
            if title_dir is not None:
                cs_res = cs_engine.clean_from_title_dir(src, title_dir, cfg=cs_cfg)
            else:
                from poster_engine.io_utils import read_image_rgb
                from poster_engine.typography.title_engine import MovieTitleEngine

                cs_res, t_res = cs_engine.clean_poster_end_to_end(read_image_rgb(src), cfg=cs_cfg)
                title_dir = clean_dir / "extracted_title"
                MovieTitleEngine.export(title_dir, src, t_res)
            cs_engine.export(clean_dir, src, cs_res, title_dir=title_dir)
    else:
        stem = clean_dir.name

    out_dir = args.output_dir or (default_outputs_root() / "live_action_depth" / stem)
    cfg = LiveActionDepthConfig(
        depth_model=args.depth_model,
        device=args.device,
        enable_subject_guidance=not args.no_subject,
        num_spatial_layers=args.layers,
        inpaint_backend=args.inpaint_backend,
        enable_optical_bokeh=not args.no_bokeh,
        aperture=args.aperture,
        focus_depth=args.focus_depth,
        bokeh_shape=args.bokeh_shape,
        enable_title_drop_shadow=not args.no_title_shadow,
    )

    engine = LiveActionDepthEngine(device=args.device)
    res = engine.process_from_dirs(clean_dir, title_dir=title_dir, cfg=cfg)
    manifest = engine.export(
        out_dir,
        res,
        clean_scene_path=clean_dir / "clean_scene.png",
        title_dir=title_dir,
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "clean_dir": str(clean_dir),
                "metrics": res.metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
