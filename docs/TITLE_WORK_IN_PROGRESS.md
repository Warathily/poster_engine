# 主副标题提取：草稿提交与续作记录

日期：2026-12-08。关联 [Issue #1](https://github.com/Warathily/poster_engine/issues/1)。

## 用户确定的范围

仅凭海报图像全自动提取电影主标题和可见副标题，不要求填写片名。不保留演员表、主创姓名、宣传语、日期和片厂标识。副标题不能因为字号小而丢弃。通过草稿 PR 保存当前实现，暂不合并。

## 已实现与最新修复

- 独立 `MovieTitleEngine`、CLI `scripts/run_title_single.py` 和实验室“5. 电影主副标题”入口（已移到最前）。旧版全部文字入口保留作对照。
- Qwen3-VL-2B NF4 图像语义定位，全图与标题区域放大两次识别；PaddleOCR CPU 局部对齐，Hi-SAM 双专家局部分割，顺序卸载模型。
- **ViTMatte 三值图与上下文修复（`title_matting.py`）**：改为基于原图上下文填充（无原图时镜像填充）与按笔画半宽自适应 `erode_r / dilate_r`（细笔画以高置信度前景种子替代 `5x5` 腐蚀），彻底修复《指环王》小副标题被扩成整块黑底、以及《星球大战》黄色外描边缺损问题。
- **高清分块与断笔修复（`title_engine.py`）**：新增 `merge_tiled_logits`，保留分块边缘锐度的同时不再让缺乏语境的局部块抹掉全标题裁剪已确认的笔画；`restore_flat_ink_support` 改为在腐蚀核心采样颜色分布，彻底修复 `DARK` 首字母 `D` 左侧竖笔缺失；低 Alpha 前景反解引入向确定前景色的平滑正则，消除复杂纹理背景下的彩色噪点。
- **金属/描边外框恢复（`recover_outer_bevel_support`）**：基于 Lab 色差径向剖面严格门控（要求外环 `d=2..4` 中位色差 ≥ 35 且周长覆盖 ≥ 55%），对《复仇者联盟》等 3D 金属描边主标题恢复金色外描边，同时不在纯色/无描边标题上误触发。
- **片厂标识与短副标题对齐修复（`classify_title_ocr_exclusions`）**：补充常见片厂/发行商关键词（`STUDIOS?` 等）及同行小字联动排除，彻底清除《复仇者联盟》上方 `MARVEL STUDIOS`（0 px 残留）；同时放行精确匹配或独立词匹配的短副标题（修复 `Breaking Bad` 的 `Bad` 及 `THE WANDERING EARTH` 中的 `THE` 因长度 `< 4` 被误拒的问题）。

## 实际验证结果（2026-12-08 续测）

- **单元测试**：`F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v` — **13 项全部通过（0 失败）**。新增覆盖片厂同行排除、分块断笔保留、外描边恢复门控、低 Alpha 抗彩噪、短副标题核验。
- **4 张核心 GPU 回归（含像素级视觉断言）**：`scripts/verify_movie_titles.py` — **4/4 通过**，并人工逐张复核最新 `title_closeup.png`：
  - `02_lotr_fellowship`（52.4s）：主副标题转录准确，宣传语/演员表 0 混入，副标题背景透明干净（无黑底方框）。
  - `04_dark`（~48s）：`D` 左侧竖笔完整恢复，边缘清晰无彩噪。
  - `07_avengers_endgame`（45.8s）：`MARVEL STUDIOS` 残留 `0 px`，金色金属外描边完整恢复（保留 16,958 px 暖金属边缘像素），`ENDGAME` 清晰无底栏演职员表。
  - `08_star_wars_force_awakens`（48.5s）：`STAR WARS` 黄色外描边在黑底 `WARS` 区域召回率 `99.88%`（22,984/23,012），`THE FORCE AWAKENS` 清晰完整。
- **扩展 6 张跨类型/多语种泛化抽测**（输出在本机 `outputs/title_validation/generalization/`）：
  - `11_spirited_away`（日文手写体 `千と千尋の神隠し`）、`24_dark_knight`（`THE DARK KNIGHT`）、`30_breaking_bad`（修复短副标题后 `Breaking` + `Bad`）、`05_wandering_earth`（书法 `流浪地球` + 英文副标题）均正常提取且边缘干净。
  - `06_dune` 与 `17_akira` 抠图质量干净，但 Qwen3-VL-2B 对宽间距/艺术字右边界估计偏紧，最右侧字符边缘存在轻微裁切（`DUNE` 的 `E` 右端、`AKIRA` 末位 `A` 右侧）。
- **真实 Chrome 浏览器端到端测试**：启动更新后的实验室于 `127.0.0.1:7861`，执行 `tests/title_ui_smoke.py` — **全流程通过（console errors: 0）**。验证第 5 页签点击、实时提取、界面主副标题表格与预览渲染、以及实际下载 ZIP（2.6 MB，含 `title_rgba.png`、`subtitle_rgba.png`、`combined_rgba.png`、`title_manifest.json`）。截图与记录保存在 `outputs/title_validation/browser/`。

## 仍需注意的边界（非阻塞但诚实记录）

1. 宽间距或高风格化标题（如抽测中的 `06_dune`、`17_akira`）偶发语义定位框右边界略紧导致最末字母边缘轻微裁切；后续可结合 Hi-SAM 连通分量在安全水平边距内做标题框自适应外扩。
2. 当前已完成 4 张核心回归 + 6 张跨类抽测（共 10 张海报），尚未对全部 30 张测试集跑完逐张人工视觉验收。

## 复现命令

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/verify_movie_titles.py
```

浏览器完整测试（先启动 `scripts/launch_lab.py --host 127.0.0.1 --port 7861`）：

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe tests/title_ui_smoke.py
```
