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
- **语义后处理优化（第二轮，基于全量 30 张实测）**：
  - `merge_global_and_zoom_regions`（`title_locator.py`）：全局与放大结果合并时去重同名/高重叠的重复 `subtitle`（修复《重庆森林》主副重复），并在同一主标题放大收紧水平跨度时保留全局更宽的 `x0..x1`（结合宽标题按宽度 4% 水平安全边距，完整恢复《沙丘》右侧字母 `E`）。
  - `filter_non_subtitle_regions`（`title_engine.py`）：过滤模型误标为 `subtitle` 的导演署名、宣传语与片厂标语（修复《盗梦空间》`FROM THE DIRECTOR OF THE DARK KNIGHT`、《荒野猎人》`INSPIRED BY TRUE EVENTS`、《楚门的世界》`THE STORY OF A LIFETIME`），并确保被丢弃的误标框若与未排除的主标题 OCR 框重叠时绝不裁伤主标题。
  - 拱形/宽框内无关小字剔除（`classify_title_ocr_exclusions`）：当主标题 OCR 覆盖率 ≥ 80% 时，剔除框内不与同尺度主标题碰撞的独立小字（彻底清除《布达佩斯大饭店》拱形标题框内全部 10 条演员/角色名）。
- **边缘去毛边锯齿与杂项清理（第三轮，[title_engine.py](file:///g:/闪卡/poster_engine/typography/title_engine.py)）**：
  - `refine_alpha_edges`：仅在极窄边缘带执行 RGB 引导滤波（`radius=2, eps=0.004`）与紧致抗锯齿斜坡（`0.06..0.94`），让 Alpha 边缘贴合原图字形轮廓、压平神经掩码微锯齿，同时保留原图本身的手写/书法笔锋。
  - `matte_title_crop` 边缘带去色溢：对最外 1 px 不透明边及半透明边缘中偏向背景色的像素替换为内部前景色，消除青色天空边（《沙丘》）、绿草边（《寄生虫》）等彩色光晕。
  - `classify_title_ocr_exclusions` 排除行水平桥接 + `build_component_exclusion_mask` 连通分量精准排除 + `prune_stray_alpha_components` 边界微碎片清理：先对标题核心外的同行排除 OCR 框做水平桥接（覆盖漏识的细笔画 `I`）；排除署名/片厂框时按笔画连通分量重叠率判断（≥50% 整字清除、<25% 整字保护、粘连字按同行署名真实墨迹边界精确切分），彻底解决《流浪地球》上方 `A FRANTGWO FILM` 宽松排除框切伤下方 `WANDERING` 字母顶部的问题；抠图后再清理边界微碎片并保主字母带内有效小点（如《沙丘》`E` 中间圆点与 `i/j` 字母点）。

## 实际验证结果（2026-12-08 续测）

- **单元测试**：`F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v` — **20 项全部通过（0 失败）**。新增覆盖片厂同行排除、分块断笔保留、外描边恢复门控、低 Alpha 抗彩噪、短副标题核验、主副去重与宽标题跨度保留、伪副标题过滤、拱形框内小字剔除、边界微碎片清理（保内点）、边缘去色溢、排除行水平桥接与连通分量排除保护。
- **4 张核心 GPU 回归（含像素级视觉断言）**：`scripts/verify_movie_titles.py` — **4/4 通过**（三轮优化后复跑仍 4/4 零退化），并人工逐张复核最新 `title_closeup.png`：
  - `02_lotr_fellowship`（53.1s）：主副标题转录准确，宣传语/演员表 0 混入，副标题背景透明干净（无黑底方框）。
  - `04_dark`（~48s）：`D` 左侧竖笔完整恢复，边缘清晰无彩噪。
  - `07_avengers_endgame`（47.3s）：`MARVEL STUDIOS` 残留 `0 px`，金色金属外描边完整恢复（保留 16,958 px 暖金属边缘像素），`ENDGAME` 清晰无底栏演职员表。
  - `08_star_wars_force_awakens`（49.3s）：`STAR WARS` 黄色外描边在黑底 `WARS` 区域召回率 `99.88%`（22,984/23,012），`THE FORCE AWAKENS` 清晰完整。
- **全量 30 张测试集实测与二轮复测**（输出在本机 `outputs/title_validation/generalization/`、`remaining_20/`、`retest_phase2/`）：
  - 全量 30 张全部完成 GPU 实测并逐张视觉核验：**28/30 成功导出**，**26/30 视觉效果干净可用**。
  - 第二轮复测 7/7 受影响海报全部成功：`21_grand_budapest`（拱形框内 10 条演员/角色名 100% 清除）、`06_dune`（右侧字母 `E` 完整恢复）、`22_inception`（移除导演署名）、`27_revenant`（移除 `INSPIRED BY TRUE EVENTS`）、`18_chungking_express`（消除重复副标题）、`29_truman_show`（过滤伪宣传语并完整导出 `the TRUMAN show`）、`17_akira`（右侧跨度明显加宽）。
- **真实 Chrome 浏览器端到端测试**：启动更新后的实验室于 `127.0.0.1:7861`，执行 `tests/title_ui_smoke.py` — **全流程通过（console errors: 0）**。验证第 5 页签点击、实时提取、界面主副标题表格与预览渲染、以及实际下载 ZIP（2.6 MB，含 `title_rgba.png`、`subtitle_rgba.png`、`combined_rgba.png`、`title_manifest.json`）。截图与记录保存在 `outputs/title_validation/browser/`。

## 仍需注意的边界（诚实记录）

1. 极端低分辨率海报（`14_your_name`，仅 `413×568`）与 1927 复古斜排艺术字（`25_metropolis`）因局部 OCR 无法读取过小或大倾角副标题而按设计安全中止导出。
2. 字体内部嵌有人脸插画的极端设计（`16_shining` 的字母 `T`）以及 Qwen3-VL-2B 对部分日文极窄边缘框的轻微偏差（`17_akira` 最右端几像素、`29_truman_show` 底部边缘偏紧）仍属于视觉模型固有边界。

## 复现命令

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/verify_movie_titles.py
```

浏览器完整测试（先启动 `scripts/launch_lab.py --host 127.0.0.1 --port 7861`）：

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe tests/title_ui_smoke.py
```
