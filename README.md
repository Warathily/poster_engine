# Poster Intelligence Engine V2 — 海报自动解析引擎

> **开发状态（2026-12-08）**：本仓库保存 V2.0.0 历史基线及其后的文字专精提取源码。当前重点是将海报标题、演员姓名、宣传语和演职员文字提取为独立透明图层；文字漏提取、背景误提取和边缘色污染仍需优化，尚未达到稳定生产验收。完整状态、硬件、外部模型准备和优化计划见 [当前项目状态](docs/PROJECT_STATUS.md)。本次上传不代表新版本质量验收通过。

仓库地址：https://github.com/Warathily/poster_engine

## 独立海报下载引擎：`海报下载独立引擎/`（海报拾光 · Electron 桌面版）

与闪卡解析渲染引擎完全分离的独立影视海报批量检索、简体中文优先筛选、构图去重与桌面浏览工具（不依赖 GPU，不导入 `poster_engine`）：

- **核心能力**：对接 TMDB、Fanart.tv、Bangumi 与 DeepSeek OCR / 视觉模型；电影每部 / 剧集每季最多两张，严格按图片字形核查简体中文（无简体时回退原始语言，不混合补足），支持构图去重、待确认票券卡片、断点续传、双面翻面卡片、剧集卡包及三维档案陈列视图。
- **桌面与网页双模式**：提供 Electron 45.7.0 桌面端（`desktop/`）与独立 Python 后台（`poster_downloader/`），默认数据目录限定在 `海报下载独立引擎/海报下载` 且通过 `.gitignore` 排除本机凭据与大体积运行时。
- **详细文档与部署指南**：见 [海报下载独立引擎/README.md](海报下载独立引擎/README.md)、[功能边界与接口说明](海报下载独立引擎/poster_downloader/README.md) 与 [打包及验收记录](海报下载独立引擎/PACKAGING.md)。

## 极简前端界面：闪卡工坊 (`Poster Card Studio`，推荐新手使用)

基于 React + Vite + Tailwind CSS + shadcn/ui（Radix UI）构建的极简前端，主页面仅保留**上传海报 → 生成 → 下载标准 `.zip` 资源包**，所有高级解析与分层参数均收纳在独立的**设置**页中并自动持久化：

```powershell
# 首次构建前端静态资源（仅需执行一次或修改前端代码后执行）
cd frontend && npm install && npm run build && cd ..

# 一键启动极简闪卡工坊（浏览器访问 http://127.0.0.1:7868）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/launch_studio.py --host 127.0.0.1 --port 7868
```

## 统一闪卡一键入口（命令行 · Protocol v2.1.0）

已将主副标题提取、原生 1:1 无字底图修复、**自动三轨道路由（轨道 1 真人 / 轨道 2 动画 / 轨道 3 平面图形防变形兜底）** 与 **标准闪卡资源包 v2.1.0（含烫金/全息光学遮罩 + 校验 + ZIP）** 收口为单一入口：

```powershell
# 单张海报一键解析并导出标准闪卡包 ZIP（支持文件路径或 42 张测试集 asset_id）
python scripts/run_card_pipeline.py --input 19_vertigo

# 批量处理指定类别并校验标准包
python scripts/run_card_pipeline.py --category 04_typography_graphic

# 跨 6 类 13 张代表海报 GPU 端到端验收
python scripts/verify_unified_pipeline.py --router-backend auto --device cuda
```

实验室首屏 **`0. 闪卡一键解析与标准包导出`** 页签支持一键生成、秒开已缓存标准包与 ZIP 下载。完整架构、协议字段与 13/13 GPU 实测结果见 [统一闪卡管线与资源包协议 v2.1.0](docs/UNIFIED_CARD_PIPELINE.md)。

## 各分阶段独立入口

**仅电影主副标题的新流程**（不填写片名；固定本机配置）：

```powershell
python scripts/run_title_single.py --input "海报文件的实际路径"
```

实验室第 5 页签提供自动主副标题提取与 ZIP 下载；**第 5.5 页签提供独立去标题/无字底图高质量修复**（支持 `title_only` / `all_text` / `non_title_only`）；**第 5.8 页签提供轨道 1 真人影视剧连续景深分层与电影级光学散景**；旧版全部文字功能移至第 6 页签。详细说明见 [主副标题提取说明](docs/TITLE_EXTRACTION.md)、[无字底图修复说明](docs/CLEAN_SCENE_INPAINTING.md) 与 [轨道 1 真人影视景深说明](docs/LIVE_ACTION_DEPTH.md)。

**独立去标题 / 无字底图修复 & 轨道 1 真人影视景深 CLI**：

```powershell
python scripts/run_clean_scene.py --input "海报文件的实际路径" --scope all_text
python scripts/run_live_action_depth.py --input 02_lotr_fellowship --aperture 0.58
```

在已准备好依赖和权重的项目环境中，从仓库根目录执行：

```powershell
python scripts/run_typography_single.py --input "海报文件的实际路径" --quality ultra --device cuda
python scripts/launch_lab.py --host 127.0.0.1 --port 7860
```

旧版单张结果默认位于 `outputs/typography_single/<asset_id>/`，现有导出包含全部文字 RGBA、按角色分类的 RGBA、Alpha、背景修复图和描述文件。

**克隆仓库不包含完整运行资源**：Hi-SAM 大权重、第三方源码、海报原图、生成结果与归档包未上传。`requirements.txt` 使用版本下限，并非精确依赖锁文件；历史环境记录不等于在全新环境中重新验证。

面向数字收藏卡系统的影视海报自动解析引擎，将普通 2D 影视海报自动解析为 **无字场景工作图、三类独立文字遮罩、LDI/SLIDE 深度感知可变多层 RGBA（含每层独立 16-bit 深度贴图）、去色溢刚性文字层、零视差误差诊断热力图，以及版本化资源描述包（Protocol v1.0.0 + V2 扩展）**。

## 目录结构

```text
G:\闪卡\
├── poster_dataset_download_kit/   # 30 张海报测试集（只读源，绝不覆盖）
├── third_party/depth-anything-3/  # 官方 ByteDance-Seed/depth-anything-3 仓库
├── models/
│   └── text_stroke_net_v1.pt      # GPU 训练的像素级文字笔画提取网络（493K 参数）
├── docs/
│   ├── RESOURCE_PROTOCOL.md       # 海报解析资源协议 v1.0.0
│   ├── DEVELOPMENT_PLAN.md        # 本机环境审计与 V1 开发计划
│   ├── V2_AUDIT_REPORT.md         # V2 第一阶段代码审计报告
│   ├── V2_TECH_RESEARCH.md        # V2 第三阶段开源替代技术调研（Qwen / LDI / SLIDE / DepthFlow）
│   └── V2_MILESTONE_ARCHIVE.md    # V2.0.0 归档说明与 30 张回归实测基线
├── poster_engine/
│   ├── config.py                  # 全模块强类型配置与消融开关
│   ├── dataset.py                 # 模块一：动态测试集扫描、完整性与 SHA-256 校验
│   ├── protocol.py                # 资源协议 v1.0.0 + V2 多层/三遮罩/独立深度/诊断导出器
│   ├── depth/                     # 模块二：DA2-Small & DA3-Small 单模型显存管理
│   ├── ocr/                       # 模块三：PaddleOCR v6_det+v5_rec + 宽字距标题补救
│   ├── postprocess/               # 模块四：可消融深度校正与单层 POM 渲染
│   ├── layers/                    # V2 分层核心：文字优先分离、LDI+SLIDE 可变分层、BiRefNet、LaMa、零视差诊断、多模式路由、Qwen 硬件守卫、See-through PSD
│   ├── lab/                       # 模块五：Gradio Poster Lab V2 + 预乘 Alpha DepthFlow WebGL 渲染器
│   ├── evaluation.py              # 模块六：V1 A/B/C/D 四组对照评测器
│   └── pipeline.py                # 端到端解析与批量导出管线
├── scripts/
│   ├── launch_lab.py              # 启动 Poster Lab V2 交互实验室
│   ├── run_single.py              # 单张海报 CLI 解析
│   ├── run_batch.py               # 批量海报 CLI 解析
│   ├── run_eval.py                # V1 A/B/C/D 对照评测
│   ├── train_text_stroke_net.py   # TextStrokeNet GPU 训练脚本
│   ├── verify_lotr_v2.py          # 《指环王》Bad Case V2 专项验收
│   └── run_v2_regression.py       # 30 张海报 V2 全量分阶段 GPU 回归评测
├── archives/                      # 版本化里程碑归档包与 SHA-256 清单
├── outputs/                       # 派生资源包、评测结果与总览对比图
└── 海报下载独立引擎/               # 独立影视海报批量下载与 Electron 桌面端（海报拾光）
```

## 快速运行（项目隔离环境）

项目运行于独立环境 `F:\CondaEnvs\poster_engine_venv`（Python 3.12 + PyTorch 2.13.0+cu126 + NVIDIA RTX 3060 6 GB）：

### 1. 启动 Poster Lab V2（Gradio + 预乘 Alpha WebGL 多模式视差实验室）
```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe G:\闪卡\scripts\launch_lab.py --host 127.0.0.1 --port 7860
```
浏览器访问 `http://127.0.0.1:7860`：
- **Tab 1**：支持 `Auto / LDI 深度感知可变分层 / 文字优先三层 / 单层 DepthFlow POM` 切换、可变多图层画廊、三类文字遮罩与零视差 5× 误差热力图诊断、一键导出标准化 ZIP 资源包。
- **Tab 2**：左右实时对比 V1 原始三层 / V2 文字优先 / V2 LDI / 单层 POM，同步展示零视差 PSNR / SSIM / MAE。
- **Tab 3**：See-through 二次元多层 PSD 直接加载与子进程拆层。
- **Tab 4**：30 张测试集完整性与元数据清单。

### 2. 复现 V2 验证与 30 张回归评测
```powershell
# 《指环王》Bad Case 专项三方案对比
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe G:\闪卡\scripts\verify_lotr_v2.py

# 全部 30 张海报 V2 回归评测（生成 report.md / csv / json + 3 张总览对比图）
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe G:\闪卡\scripts\run_v2_regression.py
```
