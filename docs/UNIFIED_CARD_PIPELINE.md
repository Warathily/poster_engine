# 统一闪卡管线、轨道 3 平面图形兜底与标准资源包协议 v2.1.0

更新日期：2026-12-09。

## 1. 设计目标与端到端收口架构

本阶段将此前分散的 4 个核心模块（主副标题提取、原生 1:1 无字底图修复、轨道 1 真人景深、轨道 2 动画赛璐璐景深）收口为单一入口 `UnifiedCardPipeline`（[card_pipeline.py](file:///g:/闪卡/poster_engine/card_pipeline.py)），并补齐 **轨道 3 平面图形/极简排版防变形兜底引擎 (`GraphicFlatDepthEngine`)** 与 **闪卡标准资源包协议 v2.1.0 (`CardAssetBundleExporter`)**。

全链路严格遵循 **RTX 3060 6 GB 单模型顺序加载/卸载** 与 **SHA-256 校验缓存复用**：

```text
原始海报 (只读)
  │
  ├─ Stage 1: MovieTitleEngine (+ 可选 DeepSeek 标题核查与引导补抠)
  ├─ Stage 2: PosterCleanSceneEngine (原生 1:1 局部 Big-LaMa，非遮罩零篡改)
  ├─ Stage 3: Automatic Track Router (本地空白平面守卫 → 缓存 → Qwen3-VL / DeepSeek / CPU 启发式)
  │             ├── Track 1: LiveActionDepthEngine (character 锁形 / scenic 连续多层)
  │             ├── Track 2: AnimeDepthEngine (graphic_flat / cel_multiplane / painterly_scenic)
  │             └── Track 3: GraphicFlatDepthEngine (100% 锁形平面图形 + 可选独立图形主体 + 浮雕标题)
  └─ Stage 5: CardAssetBundleExporter (Protocol v2.1.0 + 烫金/全息光学遮罩 + 校验器 + ZIP)
```

---

## 2. 轨道 3：平面图形 / 极简排版防变形兜底 (`GraphicFlatDepthEngine`)

源码：[graphic_flat_depth.py](file:///g:/闪卡/poster_engine/layers/graphic_flat_depth.py)

面向丝网印刷、极简排版、几何螺旋/同心圆（如《迷魂记》《月球》）、马赛克拼贴（如《楚门的世界》）与纯色海报（如《闪灵》）：

1. **背景层 100% 锁定 (`allow_depth_warp=False`)**：绝不对纯色纸底、螺旋线、同心圆或马赛克网格执行连续深度扭曲，彻底杜绝摩尔纹与线条弯曲。
2. **严格独立图形主体门控 (`validate_graphic_emblem_mask`)**：
   - 在非空白底图上运行 `BiRefNet_lite`；仅当遮罩同时通过基础有效性校验、面积紧凑（`3%–44%`）、触边不超过 2 条、非碎片化（前 2 大连通分量占比 ≥ 78%）且边缘清晰时，才提升为独立刚性前景层 `fg_emblem`（`z=0.62`, `allow_depth_warp=False`）。
   - 均匀纯色底自动使用无灰斑 `flat_graphic_telea` 补全；规律纹理底使用窄带 Big-LaMa 补全。
   - 若主体不满足紧凑门控（如《月球》同心圆被整体吸入或《楚门的世界》整脸马赛克），安全回退为 `graphic_poster_locked`（单锁形背景 + 悬浮刚性标题）。
3. **2.5D 浮雕悬浮标题**：默认在标题层后附加轻柔悬浮投影（`closeness=0.55–0.68`, `opacity=0.24`），并自动将垂直紧贴的主副标题锁在同一刚性平面，确保即便纯平面海报也具备立即可感知的闪卡立体浮雕感。

---

## 3. 自动三轨道路由器 (`track_router.py`)

源码：[track_router.py](file:///g:/闪卡/poster_engine/layers/track_router.py)

纯图像驱动（绝不读取文件名或测试集目录名），采用分层决策策略：
1. **手动覆盖 (`requested_track != "auto"`)**：立即返回指定轨道。
2. **纯排版空白底图硬守卫 (`local_graphic_guard`)**：若 `clean_scene.png` 几乎为空白纯色底，无需 GPU/网络，< 30 ms 直接路由至 `graphic_flat`。
3. **内容指纹磁盘缓存 (`outputs/track_route_cache/`)**：基于 256 px 归一化缩略图 SHA-256 缓存，复跑或调参零额外耗时与显存。
4. **语义视觉风格分类 (`qwen3_vl` / `deepseek`)**：
   - 默认 `auto` 调用本机已缓存的 NF4 `Qwen3-VL-2B-Instruct`（512 px 单次短 JSON 输出，峰值显存 ≤ 2.4 GB，推理完立即卸载），精准区分真人人物/真人风景、赛璐璐/厚涂/白底动画及平面图形设计。
   - 可选 `deepseek` 走统一 `VisionAssistBudget` 预算管控。
   - 内置马赛克网格 FFT 周期性安全覆写，防止整图马赛克被误送入连续深度扭曲。
5. **纯 CPU 离线启发式兜底 (`heuristic`)**：无 CUDA 或模型异常时自动平滑降级，零崩溃。

---

## 4. 闪卡标准资源包协议 v2.1.0 (`card_bundle.py`)

源码：[card_bundle.py](file:///g:/闪卡/poster_engine/card_bundle.py)

所有三条轨道统一导出完全自包含、路径全部为相对 POSIX 路径的标准资源包（目录 + `.zip`），供下一阶段 WebGL / Three.js / Unity / 移动端数字闪卡实时渲染引擎直接消费：

```text
<bundle_dir>/
├── card_manifest.json              # Protocol v2.1.0 主描述文件（含路由、渲染推荐参数、图层契约）
├── source/
│   └── original.<ext>              # 只读源图逐字节副本 + SHA-256
├── scene/
│   ├── clean_scene.png             # 全分辨率无字干净底图
│   ├── refined_depth_16bit.png     # 全分辨率 16-bit 归一化近度图（65535=近, 0=远）
│   ├── depth_vis.png               # 深度伪彩可视化
│   └── subject_alpha.png           # 可选 8-bit 前景主体遮罩
├── layers/
│   ├── 00_bg_scene.png             # 严格由远及近排序的 Straight-Alpha RGBA 图层
│   ├── 00_bg_scene_depth16.png     # 仅当 allow_depth_warp=True 时附带独立 16-bit 深度图
│   └── ...
├── masks/                          # 供下一阶段闪卡材质/光学特效直接读取的遮罩
│   ├── title_foil_mask.png         # 主副标题合并 Alpha（烫金 / 浮雕 UV 高光）
│   ├── subject_rim_mask.png        # 前景主体轮廓窄带（全息镭射轮廓光）
│   └── text_removal_mask.png       # 无字底图移除掩码
└── preview/
    ├── card_composite.png          # 零视差重合成成片
    ├── parallax_grid.png           # 左 / 中 / 右防撕裂视差验证条
    └── dof_bokeh.png               # 最终成片预览
```

配套工具：
- `validate_card_bundle(bundle_dir)`：校验协议版本、全量文件存在性、每层 RGBA 尺寸对齐、`allow_depth_warp` 布尔契约与由远及近顺序。
- `load_card_bundle_as_stack(bundle_dir)`：从任意 v2.1.0 资源包无损回载 `MultiLayerStack` 供 WebGL 零显存秒开预览。

---

## 5. 快速使用入口

### 命令行 CLI（`scripts/run_card_pipeline.py`）
```powershell
# 单张海报一键解析并导出标准闪卡包 ZIP（自动路由轨道 1/2/3）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_card_pipeline.py --input 19_vertigo

# 批量处理指定类别（如平面图形类 / 建筑类 / 特殊挑战类 / all）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_card_pipeline.py --category 04_typography_graphic

# 手动覆写轨道与细分策略
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_card_pipeline.py --input 21_grand_budapest --track live_action --live-scene-mode scenic
```

### Poster Lab 交互实验室
启动 `scripts/launch_lab.py` 后，默认首屏 **`0. 闪卡一键解析与标准包导出`** 页签提供：
- 秒开已生成的 v2.1.0 闪卡标准包（零显存直载 WebGL 交互预览）；
- 选择 42 张跨 6 类测试集海报或上传任意海报，一键运行自动路由与标准包导出；
- 同屏检视交互式 2.5D 防撕裂预览、成片与无字底图、多角度视差条、拆解图层画廊、烫金/全息光学遮罩，并一键下载 `.zip`。

---

## 6. 实测验收摘要（2026-12-09，RTX 3060 6 GB）

- **全部单元测试**：`F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v` — **62/62 全部通过**（含新增 `tests/test_unified_card_pipeline.py` 5 组专项契约测试）。
- **13 张跨全部 6 类海报 GPU 端到端实测**（`scripts/verify_unified_pipeline.py --router-backend auto --device cuda`，产物位于 `outputs/unified_card_validation/`）：
  - **自动路由准确率**：**`13/13`（100%，全部由本地 `Qwen3-VL-2B` 完成，零降级回退）**
  - **标准包校验 & 回载一致性**：**`13/13` 全部通过**
  - **全程峰值显存**：**`1660.8 MiB`**（6 GB 显存零 OOM）

| 海报 | 分类 | 自动路由结果 | 细分策略 | 图层 (锁形) | Foil / Rim | 校验 | 视觉复核要点 |
| --- | --- | --- | --- | :---: | :---: | :---: | --- |
| `02_lotr_fellowship` | 01 场景 | `live_action` | `scenic` | `5 (2)` | `Y/Y` | ✅ | 自动判为风景多层（峡谷/雕像/小船 + 悬浮主副标题） |
| `07_avengers_endgame` | 02 群像 | `live_action` | `character` | `4 (3)` | `Y/Y` | ✅ | 人物整层锁形防撕裂 + 悬浮主副标题 |
| `39_bocchi_the_rock` | 03 动画 | `anime` | `cel_multiplane` | `3 (3)` | `Y/Y` | ✅ | 赛璐璐角色卡纸锁形锐利，无拉伸 |
| `42_first_slam_dunk` | 03 动画 | `anime` | `graphic_flat` | `3 (3)` | `Y/Y` | ✅ | 白底平面锁定零扭曲，无灰斑 |
| `16_shining` | 04 平面图形 | `graphic_flat` | `rigid_flat` | `4 (4)` | `Y/Y` | ✅ | 纯黄底纸锁定 + 浮雕点阵人脸 + 刚性主标题 |
| `17_akira` | 04 平面图形 | `anime` | `graphic_flat` | `3 (3)` | `Y/Y` | ✅ | 准确识别为白底动画，红摩托/人物锁形平移 |
| `19_vertigo` | 04 平面图形 | `graphic_flat` | `rigid_flat` | `4 (4)` | `Y/Y` | ✅ | 橙色平面锁定，螺旋+双人剪影整体刚性浮起，零螺旋扭曲 |
| `20_moon` | 04 平面图形 | `graphic_flat` | `rigid_flat` | `3 (3)` | `Y/N` | ✅ | 同心圆与背景 100% 锁形零摩尔纹 + 悬浮 `MOON` |
| `21_grand_budapest` | 05 建筑 | `live_action` | `scenic` | `4 (1)` | `Y/Y` | ✅ | 自动判为建筑风景多层 + 拱形标题干净无杂字 |
| `24_dark_knight` | 05 建筑 | `live_action` | `character` | `3 (2)` | `Y/Y` | ✅ | 蝙蝠侠前景锁形 + 建筑火标背景 + 清晰轮廓 Rim 遮罩 |
| `26_jaws` | 06 特殊挑战 | `live_action` | `character` | `3 (2)` | `Y/Y` | ✅ | 大白鲨与水面框图完整无撕裂 |
| `28_gravity` | 06 特殊挑战 | `live_action` | `character` | `3 (2)` | `Y/Y` | ✅ | 宇航员前景锁形 + 地球弧线与深空背景干净 |
| `29_truman_show` | 06 特殊挑战 | `graphic_flat` | `rigid_flat` | `3 (3)` | `Y/N` | ✅ | 精准识别马赛克拼贴并锁定平面，零小格子撕裂 |
