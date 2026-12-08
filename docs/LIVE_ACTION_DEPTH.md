# 轨道 1：真人影视剧防撕裂景深分层与可控虚化引擎 (`LiveActionDepthEngine` v1.1.0)

更新日期：2026-12-08。

## 核心设计原则（人物防撕裂优先）

本模块严格消费 `PosterCleanSceneEngine` 产出的无字底图 (`clean_scene.png`) 与 `MovieTitleEngine` 产出的独立主副标题透明层 (`title_rgba.png` / `subtitle_rgba.png`)，遵循 **「完整主体层 → 关闭人物内部变形 → 小幅视差 → 遮挡补全 → 轻度统一虚化 →（后续）演员实例分层」** 的工程顺序：

1. **绝不按深度阈值切开人物 (`scene_mode = "character"`) + 半截人物实例完整性保护**：
   - 有有效 `BiRefNet_lite` 主体遮罩：将整个主体组锁定为完整一层 `fg_subject` + `bg_scene`（`subject_locked_2plane`），即使群像内部深度跨度大也绝不回退到 `multi_otsu_ldi` 把同一个人切碎。
   - **半截人物防身首分离保护 (`enable_person_completeness_guard=True`)**：针对暗色盔甲/服装或边缘群像角色容易被全局 `BiRefNet_lite` 只抠出人头、把身体和手臂留在背景层的问题，按单模型顺序先运行 `PersonInstanceDetector`（`maskrcnn_resnet50_fpn_v2`，约 642 MiB 显存，检完立即卸载），再对部分被切开的人物实例（`0.12 <= 遮罩重叠度 < 0.88`）执行**向外侧背景大扩边、向内侧人群收边**的单人局部放大 `BiRefNet_lite` 精抠与边缘羽化融合，确保每个人物的头、躯干、手臂与装备完整归属同一前景层。
   - 主体遮罩无效：安全降级为单平面 `scene_plane`（`safe_single_plane`）。
   - 仅在明确指定风景/建筑模式（`scene_mode = "scenic"`）时，才启用连续 `multi_otsu_ldi` 多层拆解。
2. **独立 `ParallaxLayer.allow_depth_warp` 字段（锁形不锁虚化）**：
   - 人物层设为 `is_rigid=False, allow_depth_warp=False`：整个人按 `closeness` 整体平移，脸、肩膀与手臂完全无逐像素拉伸变形；同时保留参与分层虚化的能力。
   - 标题与副标题保持 `is_rigid=True, allow_depth_warp=False`，始终独立锐利。
   - `allow_depth_warp` 已完整同步贯穿 CPU 渲染、WebGL 深度纹理编码、分层虚化图层复制、`depth_scene_manifest.json` 导出与 `load_cached_live_depth()` 缓存重载。
3. **人物恒定深度统一虚化 + 诚实艺术参数**：
   - 当 `not layer.allow_depth_warp` 时，虚化模块自动使用整层恒定深度 `layer.closeness`，杜绝“脸清晰、肩膀突然糊”的内部虚化断层。
   - 移除界面与标注中的虚构物理光圈（如 `f/1.8`），统一明确为艺术虚化强度参数（`0.0–1.0`）。
4. **防撕裂调试基线与性能约束**：
   - 内置 `LiveActionDepthConfig.anti_tear_debug()`：`da3_small` (`504`)、`scene_mode="character"`、`num_spatial_layers=2`、`max_shift_ratio=0.008`、`enable_optical_bokeh=False`、`enable_title_drop_shadow=False`、`generate_rack_focus_panel=False`、`auto_unload=True`。
   - 局部遮挡窄带补全采用 `alpha > 0.05` + `11×11` 外扩严格隔离前景发丝与边缘半透明像素，避免背景外推/LaMa 出现重复轮廓。
   - 交互预览统一限制在长边 `960 px` 以内，批量模式默认不额外计算第二焦点完整散景图。

## 快速使用

```powershell
# 防撕裂保守人物调试配置（推荐先用此基线核查人物完整度）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 07_avengers_endgame --preset anti_tear_debug

# 人物模式 + 轻度分层虚化
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 06_dune --scene-mode character --max-shift-ratio 0.010 --aperture 0.45

# 明确风景/建筑海报：开启连续 multi-Otsu 分层
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 21_grand_budapest --scene-mode scenic --layers 3
```

## 实测防撕裂验收结果（2026-12-08，RTX 3060 6 GB）

- **单元测试**：`python -m unittest discover -s tests -v` — **39/39 全部通过**（含 10 项轨道 1 专项测试，覆盖高跨度主体不切分、`safe_single_plane` 降级、CPU/WebGL 零内部变形、恒定人物深度统一虚化、导出重载 `allow_depth_warp` 保持，以及半截人物躯干/手臂完整性补全且不误拉背景人物）。
- **5 张海报 GPU 防撕裂基线验证**（`scripts/verify_live_action_depth.py`，峰值显存全程 `1602.6 MiB`）：

| 海报 | 模式 / 策略 | 场景层 + 文字层 | 半截人物补全 | 人物内部变形差 (`warp_diff`) | 揭示背景边界梯度比 (`bg_grad`) | 耗时 | 视觉复核要点 |
| --- | --- | :---: | :---: | ---: | ---: | ---: | --- |
| `02_lotr_fellowship` | `character` / `subject_locked_2plane` | `2 + 2` | `0/0` | `0` | `0.443` | `13.9 s` | 完整主体单层平移，无跨层撕裂 |
| `04_dark` | `character` / `subject_locked_2plane` | `2 + 1` | `0/1` | `0` | `0.463` | `27.5 s` | 人物轮廓完整，无内部拉伸 |
| `06_dune` | `character` / `subject_locked_2plane` | `2 + 1` | `0/14` | `0` | `0.267` | `11.7 s` | 群像整层锁定平移；14 人零误触发；发丝外沿零残留 |
| `07_avengers_endgame` | `character` / `subject_locked_2plane` | `2 + 2` | `3/14` | `0` | `0.318` | `13.9 s` | 战争机器头/胸甲/肩炮/五指红光手臂、蚁人、鹰眼全部完整归属前景层，彻底消除头身分离 |
| `21_grand_budapest` | `scenic` / `multi_otsu_ldi` | `3 + 1` | `0/0` | `0` | — | `11.7 s` | 风景建筑模式保留 3 层连续景深 |
