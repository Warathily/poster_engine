# 轨道 1：真人影视剧防撕裂景深分层与可控虚化引擎 (`LiveActionDepthEngine` v1.1.0)

更新日期：2026-12-08。

## 核心设计原则（人物防撕裂优先）

本模块严格消费 `PosterCleanSceneEngine` 产出的无字底图 (`clean_scene.png`) 与 `MovieTitleEngine` 产出的独立主副标题透明层 (`title_rgba.png` / `subtitle_rgba.png`)，遵循 **「完整主体层 → 关闭人物内部变形 → 小幅视差 → 遮挡补全 → 轻度统一虚化 →（后续）演员实例分层」** 的工程顺序：

1. **绝不按深度阈值切开人物 (`scene_mode = "character"`) + 半截人物实例完整性保护**：
   - 有有效 `BiRefNet_lite` 主体遮罩：将整个主体组锁定为完整一层 `fg_subject` + `bg_scene`（`subject_locked_2plane`），即使群像内部深度跨度大也绝不回退到 `multi_otsu_ldi` 把同一个人切碎。
   - **半截人物防身首分离保护 (`enable_person_completeness_guard=True`)**：针对暗色盔甲/服装或边缘群像角色容易被全局 `BiRefNet_lite` 只抠出人头、把身体和手臂留在背景层的问题，按单模型顺序先运行 `PersonInstanceDetector`（`maskrcnn_resnet50_fpn_v2`，约 642 MiB 显存，检完立即卸载），再对部分被切开的人物实例（`0.12 <= 遮罩重叠度 < 0.88`）执行**向外侧背景大扩边、向内侧人群收边**的单人局部放大 `BiRefNet_lite` 精抠与边缘羽化融合，确保每个人物的头、躯干、手臂与装备完整归属同一前景层。
   - **可选 DeepSeek 视觉补查辅助 (`poster_engine/layers/vision_assist.py`，默认 `mode="off"`)**：完全独立封装于本地分割模块之外，在全图 `BiRefNet_lite` 完成后、人物完整性补全之前介入，补齐“Mask R-CNN 漏检人物”与“重叠 < 12% 但属于主体的人物”两类边界，并避免误收背景人物：
     - 支持 `cost_saver`（仅本地异常或用户强制时调用）与 `per_image`（每图统一审计一次）两种模式。
     - 单次请求输入一张长边 ≤ 512 px、叠加主体轮廓与本地人物编号框的缩略图，调用 `deepseek-flash`（`detail="low"`、`max_tokens=384`、`thinking={"type":"disabled"}`），不自动循环重试；遇超时、格式错误或截断（`finish_reason=="length"`）直接丢弃并继续本地流程。
     - 云端返回的框绝不直接作为遮罩，仅指导本地局部重检 + 放大 `BiRefNet_lite` 精抠；结果按 `task_id` 缓存复用，调整景深/焦点/位移/虚化不重复调用，并支持单批调用上限 `max_batch_calls`。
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

# 开启可选 DeepSeek 视觉补查辅助（省成本模式 / 逐图辅助模式，需在环境变量或本地 .env 中配置 DEEPSEEK_API_KEY）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 23_parasite --preset anti_tear_debug --vision-assist cost_saver --task-id 23_parasite_v1
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_live_action_depth.py --input 09_matrix --preset anti_tear_debug --vision-assist per_image --vision-assist-max-calls 20 --task-id 09_matrix_v1
```

## 实测防撕裂验收结果（2026-12-08，RTX 3060 6 GB）

- **单元测试**：`python -m unittest discover -s tests -v` — **45/45 全部通过**（含 10 项轨道 1 专项测试 + 6 项视觉补查模块测试，覆盖请求参数协议、省成本/逐图触发策略、截断/超时/错 JSON 无重试回退、按 `task_id` 缓存复用、批次预算上限、`<12%` 漏人补回、背景人排除与漏检区域本地精抠）。
- **5 张海报 GPU 防撕裂基线验证**（`scripts/verify_live_action_depth.py`，峰值显存全程 `1602.6 MiB`）：

| 海报 | 模式 / 策略 | 场景层 + 文字层 | 半截人物补全 | 人物内部变形差 (`warp_diff`) | 揭示背景边界梯度比 (`bg_grad`) | 耗时 | 视觉复核要点 |
| --- | --- | :---: | :---: | ---: | ---: | ---: | --- |
| `02_lotr_fellowship` | `character` / `subject_locked_2plane` | `2 + 2` | `0/0` | `0` | `0.443` | `13.9 s` | 完整主体单层平移，无跨层撕裂 |
| `04_dark` | `character` / `subject_locked_2plane` | `2 + 1` | `0/1` | `0` | `0.463` | `27.5 s` | 人物轮廓完整，无内部拉伸 |
| `06_dune` | `character` / `subject_locked_2plane` | `2 + 1` | `0/14` | `0` | `0.267` | `11.7 s` | 群像整层锁定平移；14 人零误触发；发丝外沿零残留 |
| `07_avengers_endgame` | `character` / `subject_locked_2plane` | `2 + 2` | `3/14` | `0` | `0.318` | `13.9 s` | 战争机器头/胸甲/肩炮/五指红光手臂、蚁人、鹰眼全部完整归属前景层，彻底消除头身分离 |
| `21_grand_budapest` | `scenic` / `multi_otsu_ldi` | `3 + 1` | `0/0` | `0` | — | `11.7 s` | 风景建筑模式保留 3 层连续景深 |

- **3 张新增未测海报 DeepSeek 视觉补查端到端实测**（`deepseek-flash`，`detail="low"`，`thinking=disabled`，`max_tokens=384`）：

| 新海报 | 视觉补查耗时 | Token (`入 / 出`) | `include_box_ids` | `exclude_box_ids` | 峰值显存 | 视觉复核要点 |
| --- | ---: | :---: | --- | --- | ---: | --- |
| `08_star_wars_force_awakens` | `1.64 s` | `806 / 45` | `1..8, 10..13` | `9` | `1602.6 MiB` | 凯洛伦黑斗篷/红光剑、群像与冲锋队完整前景，弑星者基地留背景 |
| `09_matrix` | `1.02 s` | `638 / 35` | `1..7` | `[]` | `1603.7 MiB` | 暗色风衣四人组（含墨镜、皮衣、长枪与靴子）边缘干净无破洞 |
| `23_parasite` | `0.83 s` | `583 / 29` | `1, 5` | `2, 3, 4` | `1603.7 MiB` | 精准区分前景父女/双腿与中远景躺椅夫妇/门廊儿子（排除 3 名背景人物）；改虚化/位移参数重跑 `source="cache"` 命中 0 毫秒复用 |
