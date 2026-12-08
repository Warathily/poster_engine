"""CLI for Track 1: Live-Action Cinema Depth Stratification & Layered Optical Blur.

Consumes `clean_scene.png` (and optional `title_rgba.png` / `subtitle_rgba.png`) to
produce continuous 16-bit depth, anti-tear character-locked or scenic LDI RGBA layers
with narrow-band disocclusion inpainting, layered optical blur, and stereo previews.

Examples:
  # Anti-tear conservative debug baseline (character-locked 2-plane, small 0.008 shift, blur/shadow off)
  python scripts/run_live_action_depth.py --input 07_avengers_endgame --preset anti_tear_debug

  # Character mode with gentle layered blur
  python scripts/run_live_action_depth.py --input 06_dune --scene-mode character --max-shift-ratio 0.010 --aperture 0.45

  # Explicit scenic/architectural poster using continuous multi-Otsu strata
  python scripts/run_live_action_depth.py --input 21_grand_budapest --scene-mode scenic --layers 3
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
from poster_engine.layers.vision_assist import VisionAssistConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="测试集 asset_id 或海报原图路径")
    parser.add_argument("--clean-dir", type=Path, default=None, help="已有 clean_scene 目录（含 clean_scene.png）")
    parser.add_argument("--title-dir", type=Path, default=None, help="可选：已有 MovieTitleEngine 目录（含 title_rgba.png）")
    parser.add_argument("--scope", choices=("all_text", "title_only"), default="all_text", help="无字底图偏好模式")
    parser.add_argument(
        "--preset",
        choices=("default", "anti_tear_debug"),
        default="default",
        help="anti_tear_debug=保守防撕裂调试配置（人物整层锁定、小位移 0.008、关闭虚化与投影）",
    )
    parser.add_argument(
        "--scene-mode",
        choices=("character", "scenic"),
        default="character",
        help="character=人物保守模式（完整主体不按深度切分）；scenic=风景建筑模式（连续 multi-Otsu 分层）",
    )
    parser.add_argument("--depth-model", choices=("da3_small", "da2_small"), default="da3_small")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--layers", type=int, default=2, help="风景模式空间层数（0=自动 2-4，或 1..4）")
    parser.add_argument("--max-shift-ratio", type=float, default=0.012, help="最大视差位移比例（推荐调试期 0.008）")
    parser.add_argument("--aperture", type=float, default=0.55, help="虚化强度艺术控制参数（0=清晰，1.0=强虚化）")
    parser.add_argument("--focus-depth", type=float, default=None, help="焦点平面近度 [0..1]；不填则自动对焦主体")
    parser.add_argument("--bokeh-shape", choices=("disc", "hexagon"), default="disc")
    parser.add_argument("--no-bokeh", action="store_true", help="关闭分层虚化，仅输出锐利多层")
    parser.add_argument("--no-subject", action="store_true", help="关闭 BiRefNet 主体引导")
    parser.add_argument("--no-title-shadow", action="store_true", help="关闭标题悬浮微投影")
    parser.add_argument("--rack-focus", action="store_true", help="额外渲染另一焦点的对比图（批量默认关闭以省算力）")
    parser.add_argument("--inpaint-backend", choices=("lama", "opencv_fast"), default="lama")
    parser.add_argument(
        "--vision-assist",
        choices=("off", "cost_saver", "per_image"),
        default="off",
        help="可选 DeepSeek 视觉补查模式：off=纯本地，cost_saver=仅本地异常时调用，per_image=逐图辅助",
    )
    parser.add_argument("--vision-assist-model", default="deepseek-flash", help="DeepSeek 视觉模型名称")
    parser.add_argument("--vision-assist-max-calls", type=int, default=20, help="单批调用次数上限")
    parser.add_argument("--vision-assist-force", action="store_true", help="省成本模式下强制对本图触发一次视觉补查")
    parser.add_argument("--task-id", default=None, help="图片任务 ID（用于视觉补查结果缓存复用）")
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

    va_cfg = VisionAssistConfig(
        mode=args.vision_assist,
        model=args.vision_assist_model,
        max_batch_calls=int(args.vision_assist_max_calls),
        force_call=bool(args.vision_assist_force),
    )

    out_dir = args.output_dir or (default_outputs_root() / "live_action_depth" / stem)
    if args.preset == "anti_tear_debug":
        cfg = LiveActionDepthConfig.anti_tear_debug(
            device=args.device,
            depth_model=args.depth_model,
            inpaint_backend=args.inpaint_backend,
            vision_assist=va_cfg,
        )
    else:
        cfg = LiveActionDepthConfig(
            scene_mode=args.scene_mode,
            depth_model=args.depth_model,
            device=args.device,
            enable_subject_guidance=not args.no_subject,
            vision_assist=va_cfg,
            num_spatial_layers=args.layers,
            max_shift_ratio=args.max_shift_ratio,
            inpaint_backend=args.inpaint_backend,
            enable_optical_bokeh=not args.no_bokeh,
            aperture=args.aperture,
            focus_depth=args.focus_depth,
            bokeh_shape=args.bokeh_shape,
            generate_rack_focus_panel=bool(args.rack_focus),
            enable_title_drop_shadow=not args.no_title_shadow,
        )

    engine = LiveActionDepthEngine(device=args.device)
    res = engine.process_from_dirs(clean_dir, title_dir=title_dir, cfg=cfg, task_id=args.task_id)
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
                "vision_assist": res.report.get("subject_meta", {}).get("vision_assist"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
