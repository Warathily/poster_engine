"""CLI for Track 2: Anime Movie & TV Anime Multiplane Depth Stratification Engine.

Consumes `clean_scene.png` (and optional `title_rgba.png` / `subtitle_rgba.png`) to
produce rigid anime cel-card layers (`allow_depth_warp=False`), style-aware backdrop
handling (`graphic_flat` | `cel_multiplane` | `painterly_scenic`), and stereo previews.

Examples:
  # Conservative anime anti-tear baseline (auto backdrop style, rigid cel cutouts)
  python scripts/run_anime_depth.py --input 39_bocchi_the_rock --preset anti_tear_debug

  # Flat white/graphic anime poster (locks background shape + clean flat infill)
  python scripts/run_anime_depth.py --input 42_first_slam_dunk --backdrop-style auto

  # Optional DeepSeek Vision audit for missed anime characters/weapons/instruments
  python scripts/run_anime_depth.py --input 31_suzume --preset anti_tear_debug --vision-assist per_image
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poster_engine.config import default_outputs_root
from poster_engine.dataset import PosterDataset
from poster_engine.io_utils import read_image_rgb
from poster_engine.layers.anime_depth import AnimeDepthConfig, AnimeDepthEngine
from poster_engine.layers.clean_scene import (
    CleanSceneConfig,
    PosterCleanSceneEngine,
    find_existing_title_dir,
    should_reuse_clean_scene_cache,
)
from poster_engine.layers.live_action_depth import find_existing_clean_scene_dir
from poster_engine.layers.vision_assist import VisionAssistBudget, VisionAssistConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="测试集 asset_id 或动画海报路径")
    parser.add_argument("--clean-dir", type=Path, default=None, help="已有 clean_scene 目录（含 clean_scene.png）")
    parser.add_argument("--title-dir", type=Path, default=None, help="可选：已有主副标题透明层目录")
    parser.add_argument("--scope", choices=("all_text", "title_only"), default="all_text")
    parser.add_argument("--preset", choices=("default", "anti_tear_debug"), default="anti_tear_debug")
    parser.add_argument(
        "--backdrop-style",
        choices=("auto", "graphic_flat", "cel_multiplane", "painterly_scenic"),
        default="auto",
        help="背景风格判定：auto=自动区分平涂/白底/赛璐璐/厚涂风景",
    )
    parser.add_argument("--depth-model", choices=("da3_small", "da2_small"), default="da3_small")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-char-planes", type=int, default=2, help="前景分离角色最大平面数（1 或 2）")
    parser.add_argument("--no-multiplane", action="store_true", help="关闭分离角色自动分平面，统一归为单前景层")
    parser.add_argument("--max-shift-ratio", type=float, default=0.009, help="最大视差位移比例")
    parser.add_argument("--enable-blur", action="store_true", help="开启轻度背景柔焦（动画默认关闭以保线稿锐利）")
    parser.add_argument("--blur-intensity", type=float, default=0.30, help="背景柔焦艺术强度 [0.0..1.0]")
    parser.add_argument("--title-shadow", action="store_true", help="开启标题悬浮微投影")
    parser.add_argument("--inpaint-backend", choices=("lama", "opencv_fast"), default="lama")
    parser.add_argument(
        "--title-audit",
        choices=("off", "cost_saver", "per_image"),
        default="cost_saver",
        help="可选 DeepSeek 标题分割质量核查与引导补抠（cost_saver=仅本地标题失败或异常时调用）",
    )
    parser.add_argument(
        "--vision-assist",
        choices=("off", "cost_saver", "per_image"),
        default="off",
        help="可选 DeepSeek 动画视觉补查（off / cost_saver / per_image）",
    )
    parser.add_argument("--vision-assist-model", default="deepseek-flash")
    parser.add_argument("--vision-assist-max-calls", type=int, default=20, help="整批云端调用总次数上限")
    parser.add_argument(
        "--vision-assist-max-per-image",
        type=int,
        default=1,
        help="单张海报跨标题+主体总计最多云端调用次数（默认 1，优先保障标题补抠；设为 2 允许标题与主体各调用 1 次）",
    )
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    clean_dir = args.clean_dir
    title_dir = args.title_dir
    stem = None
    vision_budget = VisionAssistBudget(
        max_calls=int(args.vision_assist_max_calls),
        max_calls_per_image=int(args.vision_assist_max_per_image),
    )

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
        shared_task_id = args.task_id or stem
        clean_dir = find_existing_clean_scene_dir(stem, preferred_scope=args.scope)
        # Unify cache rule with Poster Lab: per_image ALWAYS runs title audit; cost_saver reuses valid title cache.
        if not should_reuse_clean_scene_cache(clean_dir, args.title_audit):
            clean_dir = None

        if clean_dir is None:
            if title_dir is None:
                title_dir = find_existing_title_dir(src, asset_id=aid)
            cs_engine = PosterCleanSceneEngine(device=args.device)
            cs_cfg = CleanSceneConfig(removal_scope=args.scope, device=args.device, auto_unload=True)
            clean_dir = default_outputs_root() / "clean_scenes" / f"{stem}_{args.scope}"
            if title_dir is not None and args.title_audit != "per_image":
                cs_res = cs_engine.clean_from_title_dir(src, title_dir, cfg=cs_cfg)
            else:
                from poster_engine.typography.title_engine import MovieTitleEngine

                rgb = read_image_rgb(src)
                ta_cfg = VisionAssistConfig(
                    mode=args.title_audit,
                    domain="anime",
                    model=args.vision_assist_model,
                    max_batch_calls=int(args.vision_assist_max_calls),
                )
                cs_res, t_res, _ = cs_engine.clean_poster_with_title_audit(
                    rgb,
                    cfg=cs_cfg,
                    title_audit_cfg=ta_cfg,
                    task_id=shared_task_id,
                    vision_budget=vision_budget,
                )
                if t_res is not None:
                    title_dir = clean_dir / "extracted_title"
                    MovieTitleEngine.export(title_dir, src, t_res)
                else:
                    title_dir = None
            cs_engine.export(clean_dir, src, cs_res, title_dir=title_dir)
            cs_engine.unload_gpu_models()
    else:
        stem = clean_dir.name
        shared_task_id = args.task_id or stem

    va_cfg = VisionAssistConfig(
        mode=args.vision_assist,
        domain="anime",
        model=args.vision_assist_model,
        max_batch_calls=int(args.vision_assist_max_calls),
    )

    if args.preset == "anti_tear_debug":
        cfg = AnimeDepthConfig.anti_tear_debug(
            backdrop_style=args.backdrop_style,
            device=args.device,
            depth_model=args.depth_model,
            inpaint_backend=args.inpaint_backend,
            enable_multiplane_split=not args.no_multiplane,
            max_character_planes=int(args.max_char_planes),
            max_shift_ratio=float(args.max_shift_ratio),
            enable_background_blur=bool(args.enable_blur),
            blur_intensity=float(args.blur_intensity),
            enable_title_drop_shadow=bool(args.title_shadow),
            vision_assist=va_cfg,
        )
    else:
        cfg = AnimeDepthConfig(
            backdrop_style=args.backdrop_style,
            depth_model=args.depth_model,
            device=args.device,
            enable_multiplane_split=not args.no_multiplane,
            max_character_planes=int(args.max_char_planes),
            max_shift_ratio=float(args.max_shift_ratio),
            inpaint_backend=args.inpaint_backend,
            enable_background_blur=bool(args.enable_blur),
            blur_intensity=float(args.blur_intensity),
            enable_title_drop_shadow=bool(args.title_shadow),
            vision_assist=va_cfg,
            auto_unload=True,
        )

    out_dir = args.output_dir or (default_outputs_root() / "anime_depth" / stem)
    engine = AnimeDepthEngine(device=args.device)
    res = engine.process_from_dirs(
        clean_dir,
        title_dir=title_dir,
        cfg=cfg,
        task_id=shared_task_id,
        vision_budget=vision_budget,
    )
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
                "backdrop_info": res.report.get("backdrop_info"),
                "vision_assist": res.report.get("subject_meta", {}).get("vision_assist"),
                "vision_budget": vision_budget.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
