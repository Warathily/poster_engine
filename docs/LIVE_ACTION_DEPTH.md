# 轨道 1：真人影视剧连续景深与电影级光学散景引擎 (`LiveActionDepthEngine`)

更新日期：2026-12-08。

## 适用域与架构定位

本模块是「双轨景深架构」中的 **轨道 1（真人影视剧专属）**，严格消费 `PosterCleanSceneEngine` 产出的无字底图 (`clean_scene.png`) 与 `MovieTitleEngine` 产出的主副标题透明层 (`title_rgba.png` / `subtitle_rgba.png`)，专为真实摄影透视、自然光影、多层次实景与群像真人影视海报设计（动画/番剧将由独立轨道 2 实现，避免跨城互相妥协）。

核心能力：
1. **无字场景连续深度估计 + 感知对数归一化**：
   - 在无字底图上运行 `DA3-Small`（或 `DA2-Small`），彻底杜绝文字凸起或边缘鬼影。
   - 针对正距离深度模型采用感知对数映射 `-log(d)` + 内缩 4% 防物理海报扫描边分位裁剪，防止极近地面/黑边挤压主体与中远景的深度动态范围。
2. **BiRefNet 主体边缘吸附与深度融合 (`fuse_depth_with_subject`)**：
   - `BiRefNet_lite` 提取高精人物/主体轮廓（带退化守卫），结合 RGB 引导滤波消除人物肩部/发丝处的深度溢出光环（Depth Halo），收敛主体内部暗部空洞并适度拉开主背景纵深差。
3. **主体感知 LDI 连续分层 + 修正 mod-8 的窄带补全**：
   - 完整保留连贯主角层不腰斩，深层群像/风景自动切分 2–4 个连续景深层，仅对被前景遮挡的局部窄带（`~2.15 × max_shift_px`）执行原生修正 mod-8 的 `Big-LaMa` 补全。
   - 每层携带独立外推 16-bit 局部深度图，支持 WebGL **Premultiplied Alpha + DepthFlow 两阶段光线步进**；顶层叠回 `is_rigid=True` 的主副标题与可选悬浮微投影（`title_drop_shadow`）。
4. **零前景漏色线性光空间分层散景 Bokeh (`render_layered_cinema_bokeh`)**：
   - 在线性光空间（Linear RGB）按物理弥散圆 `CoC(z)` 配合圆形（`disc`）或六边形（`hexagon`）光圈核及高光增强，对已补全遮挡带的各场景层**分别散景虚化后再从远到近 Premultiplied 合成**——彻底消除前景渗色，且悬浮主副标题保持 100% 锐利。
   - 支持在 Poster Lab 中拖动光圈/焦平面滑块 **<1 秒实时拉焦重渲染**（无需重载任何 GPU 模型），并可直接驱动 2.5D WebGL 立体散景视差卡片。

## 快速使用

### 1. CLI

```powershell
# 自动检索已有 all_text 无字底图与关联标题层并生成完整景深+散景资产包
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 02_lotr_fellowship

# 指定六边形光圈与强浅景深
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 07_avengers_endgame --bokeh-shape hexagon --aperture 0.65
```

### 2. Poster Lab 交互界面

启动 `scripts/launch_lab.py`，切换到 **`5.8 真人影视景深与散景（轨道 1）`** 页签：
- 自动衔接 5.5 页签刚生成的无字底图或磁盘缓存；
- 顶部提供 **2.5D 立体景深 + 光学散景 WebGL 实时交互**，下方查看 `dof_bokeh.png`、拉焦三联对比图、左右 10° 立体视差图、精修深度图与多层 RGBA 画廊，并支持一键下载完整 ZIP。

### 3. 输出资产包（默认 `outputs/live_action_depth/<stem>/`）

- `refined_depth_16bit.png` / `depth_vis.png` / `subject_alpha.png`
- `dof_bokeh.png` / `rack_focus_panel.png` / `parallax_grid.png`
- `layers/00_*.png` + `layers/*_depth16.png`（全锐利多层 RGBA + 每层独立 16-bit 深度）
- `bokeh_layers/00_*.png`（分层散景 RGBA，可直接用于 WebGL 立体散景卡片）
- `depth_scene_manifest.json`

## 实测验收摘要（2026-12-08，RTX 3060 6 GB）

- **单元测试**：`python -m unittest discover -s tests -v` — **35 项全部通过（含 6 项轨道 1 专项单测，验证零前景漏色与双向归一化）**。
- **5 张真人影视海报 GPU 实测**（`scripts/verify_live_action_depth.py`，峰值显存全程严格控制在 **`1602.6 MiB`**）：

| 海报 | 分层策略 | 场景层 + 文字/阴影层 | 自动对焦 `z` | 耗时 / 显存 | 视觉复核要点 |
| --- | --- | :---: | ---: | ---: | --- |
| `02_lotr_fellowship` | `cohesive_hero_3plane` | `3 + 3` | `0.36` | `23.2 s` / `1603 MiB` | 雕像/小船锐利，前后景柔和散景，左右 10° 立体视差无撕裂 |
| `04_dark` | `multi_otsu_ldi` | `3 + 2` | `0.46` | `78.9 s` / `1603 MiB` | 洞口黄雨衣主角绝对锐利，前景树根与远景树林自然拉焦虚化，`DARK` 锐利悬浮 |
| `06_dune` | `cohesive_hero_3plane` | `3 + 2` | `0.44` | `23.1 s` / `1603 MiB` | 主角群像清晰立体，前景沙丘/拉焦虚化零漏色，`DUNE` 带柔和悬浮投影 |
| `07_avengers_endgame` | `multi_otsu_ldi` | `4 + 3` | `0.49` | `33.5 s` / `1603 MiB` | 4 层英雄金字塔立体视差极强，远景灭霸与星空柔和散景，`AVENGERS ENDGAME` 锐利悬浮 |
| `21_grand_budapest` | `cohesive_hero_3plane` | `3 + 2` | `0.37` | `14.6 s` / `1603 MiB` | 粉色大饭店清晰突出，前景石墙与远景雪山可双向电影拉焦，拱形金字锐利悬浮 |
