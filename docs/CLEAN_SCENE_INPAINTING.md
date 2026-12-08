# 独立去标题 / 无字场景高质量修复模块 (`PosterCleanSceneEngine`)

更新日期：2026-12-08。

## 定位与目标

在 `MovieTitleEngine` 完成电影主副标题精确透明分层后，本模块作为独立下游组件负责生成**高保真、无残影、原生分辨率的无字底图（Clean Scene）**，可直接供数字收藏卡/2.5D 多层视差、主体拆层或离线海报去字使用。

核心特性：
1. **三种去字范围（`removal_scope`）**：
   - `title_only`：仅去除 `MovieTitleEngine` 提取的主标题与副标题，其余演职员表与画面像素零改动。
   - `all_text`：去除主副标题 **以及** 演员姓名、宣传语、带框片厂标牌（如 `MARVEL`、`IMAX`）和底部高密度演职员表。
   - `non_title_only`：仅去除非标题杂字，严格保护主副标题像素不动。
2. **自适应阴影 / 外发光 / 金属描边光晕掩码 (`build_title_removal_mask`)**：
   - 按各区域笔画半宽（distance transform）自适应缩放基础外扩半径：细小副标题紧凑保护周边细节，大型立体主标题充分清理描边与抗锯齿边。
   - 基于局部归一化高斯背景 Lab 估计自动检测暗色投影（Drop Shadow）、同色系外发光（Outer Glow）及大型立体徽标外圈高反差金属描边（Bevel Collar），并受 8 连通性与面积上限双重门控，防止吞噬相邻暗色人物或景物。
3. **非标题杂字互补发现 (`build_nontitle_removal_mask`)**：
   - PaddleOCR CPU 锚定 + 演职员表同行水平桥接 + 带框标牌外扩（如红底 `MARVEL` 标牌）。
   - 大号非标题文字使用 Hi-SAM `hiertext` 笔画级分割，并带水平覆盖率守卫（防止云层/低对比度宣传语漏字残影）。
   - 严格受 OCR 语境门控的 Hi-SAM 同行水平延伸（补抓宽字距宣传语如《沙丘》`I T`）与底部演职员区高清补扫（补抓低对比度暗蓝演职员表），卸载 Big-LaMa 后再加载 Hi-SAM，保证 RTX 3060 6 GB 显存安全。
4. **原生 1:1 分辨率局部上下文 Big-LaMa 补全**：
   - 将移除掩码聚类为含充裕场景上下文的局部裁剪窗口，直接在原图 1:1 分辨率推理（避免全图缩放模糊），并修正 `SimpleLama` 右/底边 mod-8 对称填充未裁回导致的像素偏移。
   - 超宽掩码区（如全宽演职员表）自动切分为带 256 px 重叠的原生分辨率分块并以 Hann 窗融合。
   - 内置有界局部胶片颗粒匹配（仅当周边存在真实摄影颗粒且补全区明显偏平滑时生效）与向内羽化融合，并数学保证 **非遮罩区域像素零篡改（`non_mask_max_diff == 0`）**。

## 使用入口

### 1. 命令行 CLI

```powershell
# 仅去主副标题（自动按源图 SHA-256 复用最新 MovieTitleEngine 缓存，单张约 1–12 秒）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_clean_scene.py --input 02_lotr_fellowship --scope title_only

# 全去字（主副标题 + 演员/宣传语/底部演职员表）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_clean_scene.py --input 07_avengers_endgame --scope all_text

# 任意本地海报（自动或手动指定已有标题目录；无缓存时自动运行 MovieTitleEngine）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/run_clean_scene.py --input "海报路径.jpg" --title-dir "outputs/movie_titles/海报" --scope all_text
```

### 2. Poster Lab 交互界面

启动 `scripts/launch_lab.py`，切换到 **`5.5 无字底图修复（去标题/全去字）`** 页签：
- 可直接复用第 5 页签刚提取的主副标题或磁盘同哈希缓存；
- 支持实时切换三种去字范围、调节光晕灵敏度与外扩倍率，查看 **干净底图 / 左右对比 / 四联局部放大 / 色彩编码掩码 / 重合成回检** 并一键下载完整 ZIP。

### 3. 输出产物（默认 `outputs/clean_scenes/<stem>_<scope>/`）

- `clean_scene.png`：原图尺寸无损 PNG 干净无字底图
- `removal_mask.png` / `title_removal_mask.png` / `extra_text_removal_mask.png` / `halo_extension_mask.png`：单通道 8-bit 掩码
- `mask_overlay.png`：色彩编码叠加图（红=标题核心，橙=阴影/光晕，青=非标题杂字）
- `recomposited.png`：将透明标题重新叠回 `clean_scene.png` 的一致性回检图
- `clean_comparison.png` / `clean_closeup.png`：全图并排对比与标题局部四联放大核查图
- `clean_scene_manifest.json`：源图 SHA-256、配置、耗时、显存、重合成 PSNR/SSIM、接缝梯度比与零篡改审计

## 实测验收摘要（2026-12-08，RTX 3060 6 GB）

- **单元测试**：`python -m unittest discover -s tests -v` — **29 项全部通过（含 9 项 CleanScene 专项单测）**。
- **6 张典型海报 GPU 实测与人工逐张视觉复核**（`scripts/verify_clean_scene.py`，产物位于 `outputs/clean_scene_validation/`）：

| 海报 | `title_only` 重合成 PSNR | `title_only` 接缝比 | `title_only` 耗时 / 显存 | `all_text` 非遮罩最大偏差 | 视觉核查要点 |
| --- | ---: | ---: | ---: | ---: | --- |
| `02_lotr_fellowship` | `40.82 dB` | `0.486` | `2.89 s` / `562 MiB` | `0` | 主副标题、云层宣传语与底部演职员表均干净消除，雕像与小船零损伤 |
| `04_dark` | `48.16 dB` | `1.086` | `12.20 s` / `502 MiB` | `0` | 宽字距 `DARK` 在复杂暗色森林纹理上无缝融合 |
| `06_dune` | `43.13 dB` | `0.930` | `1.97 s` / `578 MiB` | `0` | `DUNE`、宽字距 `I T BEGINS`、顶部演员表与底部上映信息全部清除 |
| `07_avengers_endgame` | `31.97 dB` | `0.885` | `3.59 s` / `835 MiB` | `0` | 3D 金属立体字零金色残影；`all_text` 下红底 `MARVEL STUDIOS` 标牌与暗蓝演职员表均清除 |
| `08_star_wars_force_awakens` | `36.42 dB` | `1.219` | `8.31 s` / `936 MiB` | `0` | 黄色外发光完全捕获清除，风暴兵与爆炸背景自然衔接 |
| `21_grand_budapest` | `47.63 dB` | `1.858` | `1.17 s` / `536 MiB` | `0` | 拱形主标题、拱内 10 条演员名与底部演职员表完整清除 |

## 复现命令

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/verify_clean_scene.py
```
