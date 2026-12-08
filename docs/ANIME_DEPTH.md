# 轨道 2：动画电影与番剧赛璐璐多层景深引擎 (`AnimeDepthEngine` v1.0.0)

更新日期：2026-12-08。

## 核心设计原则（动画赛璐璐摄影台 / Multiplane Camera）

本轨道与轨道 1（真人影视剧 `live_action_depth.py`）完全解耦，专门针对二次元平涂、细描线、白底/纯色图形、水面倒影与发光特效等动画海报特性设计，严格面向 **6 GB 显存（RTX 3060 Laptop）单模型顺序加载/卸载**：

1. **自动背景风格判定 (`classify_anime_backdrop`)**：
   - `graphic_flat`（极简白底/纯色平面，如《灌篮高手》《赛博朋克：边缘行者》）：**强制锁定背景平面不变形 (`bg.allow_depth_warp=False`)**，遮挡补全切换为干净的边界扩散/TELEA 填充，彻底避免 LaMa 在白纸或纯色背景上修出灰斑，也避免平面大字或边框被深度图扭弯。
   - `cel_multiplane`（赛璐璐多平面）与 `painterly_scenic`（新海诚/吉卜力厚涂风光）：默认同样锁定 `bg_scene` 刚性平面（`enable_bg_depth_warp=False`），彻底杜绝背景中的巨型角色（如超大型巨人）、配角或直线建筑被逐像素拉伸撕裂；仅在显式开启 `enable_bg_depth_warp=True` 时才启用重度低频平滑背景起伏，并采用严格 `alpha > 0.05` + `11×11` 窄带 Big-LaMa 遮挡补全。
   - 紧贴在一起的主副标题组合（垂直间距 ≤ `0.45 × 主标题高度`）自动锁定在同一刚性平面（`z = 0.96`），拖动视差时作为一个整体同步平移，避免副标题与主标题笔画互相错位穿插。
2. **刚性赛璐璐角色卡纸 (`allow_depth_warp=False`) + 线稿锐边精修 (`refine_anime_cel_alpha`)**：
   - 任何连体动漫人物绝不按深度阈值切碎；所有角色层锁定 `allow_depth_warp=False`，左右视差平移时面部、黑线稿与发丝零拉伸变形。
   - 针对分离的多角色/前景道具孤岛，结合 **DA3 深度 + 底部接地 y 坐标 + 尺度** 综合定序，在深度差显著时自动拆分为 `mid_character` + `fg_character` 刚性双平面（`anime_cel_3plane`）。
3. **可选 DeepSeek 动画视觉补查 (`domain="anime"`) + 标题分割核查与引导补抠 (`DeepSeekVisionTitleAuditor`)**：
   - 复用独立云端模块 `poster_engine/layers/vision_assist.py`（单张 512 px `detail="low"`、关闭思考、`max_tokens=384`、单次请求无重试、按 `task_id` 缓存复用）：
     - **统一跨阶段预算 (`VisionAssistBudget`)**：命令行、批量验收与 Lab 入口统一创建单个共享 `VisionAssistBudget` 传入标题与主体两个阶段，集中统计总调用次数与 token 用量；默认 `max_calls_per_image=1`（单图跨阶段最多 1 次，优先保障标题阶段），可通过 `--vision-assist-max-per-image 2` 显式放开双阶段各 1 次。
     - **主体/道具补查**：补查漏抠的动画角色/武器/乐器，云端框仅交由本地放大 `BiRefNet_lite` 精抠；若补查后遮罩检验异常则统一回退本地快照。
     - **标题分割质量核查与按角色补抠 (`--title-audit cost_saver|per_image`)**：当艺术化书法/破损标题导致本地严格 OCR 校验失败或抽检不完整时，DeepSeek 审视原图高亮缩略图判断 `title_split_ok`，若失败则返回归一化 1:1 标题/副标题框，严格交由 `MovieTitleEngine.extract_from_guided_boxes()` 执行**本地非标题 OCR 排除（演员表/出品方/上映日期/标语）+ Hi-SAM + Alpha Matting 精抠**（云端框绝不直接当遮罩），并通过 `merge_title_extraction_with_rescue()` 按主标题 / 副标题独立择优接受，绝不因修副标题而替换本就完整的本地主标题。
     - **统一缓存策略 (`should_reuse_clean_scene_cache`)**：命令行（`run_anime_depth.py`）、批量验收（`verify_anime_depth.py`）与 Lab 界面保持一致——`per_image` 必跑标题核查（命中 `title_audit_{task_id}.json` 缓存时不重复计费），`cost_saver` 在已有合法标题关联缓存时跳过。
4. **模式 B 旗舰多部件桥接 (`compose_seethrough_with_titles`)**：
   - 预留与本机 `see-through-main` 分层 PSD 的统一桥接接口，自动保留所有部件刚性不拉伸并把独立主副标题叠回最顶层。
5. **动画测试集扩充（17 张）**：
   - 已在 `poster_dataset_download_kit/dataset/03_animation/` 补充 12 张不同画风高清动画电影/番剧官方海报（编号 `31`–`42`，覆盖新海诚、吉卜力、京阿尼、EVA、进击的巨人、鬼灭、咒术、孤独摇滚、边缘行者、链锯人、灌篮高手、蜘蛛侠平行宇宙）。

## 快速使用

```powershell
# 轨道 2 防撕裂动画基线（自动识别白底/平涂/风景，默认关虚化保线稿锐利）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_anime_depth.py --input 42_first_slam_dunk --preset anti_tear_debug

# 开启可选 DeepSeek 动画漏人/道具补查辅助
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_anime_depth.py --input 39_bocchi_the_rock --preset anti_tear_debug --vision-assist per_image --task-id 39_bocchi_v1

# 运行 6 张代表性动画海报 GPU 验收
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/verify_anime_depth.py
```

## 实测验收结果（2026-12-08，RTX 3060 6 GB）

- **全部单元测试**：`python -m unittest discover -s tests -v` — 全部通过（含 `tests/test_anime_depth.py`、`tests/test_vision_assist.py` 等，覆盖统一回退、按角色标题补抠合并、引导框非标题 OCR 排除、跨阶段共享预算及 `per_image` 缓存一致性）。
- **6 张代表性新动画海报 GPU 端到端验收**（`scripts/verify_anime_depth.py`，峰值显存全程 `1602.6 MiB`）：

> [!NOTE]
> **配置区分说明**：下表中标注为「低频平滑（旧配置实测）」的行采集自初版 `enable_bg_depth_warp=True` 批量实测；当前默认代码已将 `AnimeDepthConfig.enable_bg_depth_warp` 设为 **`False`**（所有背景风格默认输出 **锁定平面 `bg_allow_depth_warp=False`**，并叠加远景孤岛剪枝 `prune_distant_background_islands`），仅在显式开启 `enable_bg_depth_warp=True` 时才会启用低频平滑背景变形。

| 动画海报 | 自动风格判定 | 分层策略 | 场景层 + 文字层 | 实测时背景变形（当前默认均为锁定平面） | 角色内部变形 (`cel_warp_diff`) | 耗时 | 视觉复核要点 |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | --- |
| `31_suzume`（铃芽之旅） | `painterly_scenic` | `anime_cel_2plane` | `2 + 1` | 低频平滑（旧配置 `enable_bg_depth_warp=True`） | `0` | `13.9 s` | 铃芽发丝、三脚凳与裙摆轮廓锐利，门框与海面倒影分离干净 |
| `39_bocchi_the_rock`（孤独摇滚！） | `painterly_scenic` | `anime_cel_2plane` | `2 + 1` | 低频平滑（旧配置 `enable_bg_depth_warp=True`） | `0` | `9.9 s` | 波奇/喜多/凉与吉他琴颈边缘清晰，角色无拉伸 |
| `36_attack_on_titan`（进击的巨人） | `painterly_scenic` | `anime_cel_2plane` | `2 + 2` | **锁定平面**（当前默认 `enable_bg_depth_warp=False` 复测） | `0` | `12.8 s` | DeepSeek 标题核查 + 本地 Hi-SAM 完整救回 `進撃の巨人` / `attack on titan` 双悬浮层；远景孤岛剪枝 + 锁定背景平面后，城墙上方超大型巨人头身与手掌完全整体不分离 |
| `37_demon_slayer_mugen_train`（鬼灭之刃） | `painterly_scenic` | `anime_cel_2plane` | `2 + 2` | **锁定平面**（当前默认 `enable_bg_depth_warp=False` 复测） | `0` | `16.2 s` | 双专家 `textseg+hiertext` 完整抽出 `鬼滅の刃` 与红色毛笔副标题 `無限列車編`，紧贴组合锁同平面（`z=0.96`）拖动无错位 |
| `41_chainsaw_man`（链锯人 4K） | `painterly_scenic` | `anime_cel_2plane` | `2 + 1` | 低频平滑（旧配置 `enable_bg_depth_warp=True`） | `0` | `17.0 s` | 4K 分辨率稳定运行，电锯头盔、双臂锯刃与领带干净无破洞 |
| `42_first_slam_dunk`（灌篮高手） | `graphic_flat` | `anime_cel_2plane` | `2 + 1` | **锁定平面**（`graphic_flat` 始终锁定） | `0` | `6.9 s` | 精准识别白底平面风格并锁定背景大字零扭曲，白纸修补无灰斑 |
