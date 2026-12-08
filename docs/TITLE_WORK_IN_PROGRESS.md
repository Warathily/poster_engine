# 主副标题提取：草稿提交与续作记录

日期：2026-12-08。关联 [Issue #1](https://github.com/Warathily/poster_engine/issues/1)。

## 用户确定的范围

仅凭海报图像全自动提取电影主标题和可见副标题，不要求填写片名。不保留演员表、主创姓名、宣传语、日期和片厂标识。副标题不能因为字号小而丢弃。通过草稿 PR 保存当前实现，暂不合并；用户因额度限制要求先提交。

## 已实现

- 独立 `MovieTitleEngine`、CLI `scripts/run_title_single.py` 和实验室“5. 电影主副标题”入口（已移到最前）。旧版全部文字入口保留作对照。
- Qwen3-VL-2B NF4 图像语义定位，全图与标题区域放大两次识别；PaddleOCR CPU 局部对齐，Hi-SAM 双专家局部分割，顺序卸载模型。
- 独立主、副、合并 RGBA，原图坐标和相对资源路径，原始模型响应与局部 OCR 证据，深浅底预览和标题局部对比图。
- 颜色单一且与背景反差很强时，恢复与确认笔画连通的同色像素；保留字母内孔。
- 最新增加 ViTMatte 小模型的自动三值图边缘估计。模型和固定修订见 `TITLE_EXTRACTION.md`，不是以分割置信度直接充当 Alpha。
- 新增依赖安装在原隔离环境；原有用户实验室 `127.0.0.1:7860` 未重启。

## 实际验证边界

- `python -m unittest discover -s tests -v`：8 项通过，失败 0。覆盖透明 PNG 导出、坐标、Alpha、主副标题结构、交叠框、实心字体保色、细边和断笔恢复。该测试不证明语义模型永远正确，也不代表已经验收神经抠图画质。
- 曾临时注入“用分割置信度乘 Alpha”的缺陷，实心字回归测试实际失败；随后恢复源代码，正常测试通过。记录在本机 `outputs/title_validation/mutation_check.log`。
- 增加 ViTMatte **之前的中间实现**，四张 GPU 检查（指环王、DARK、复仇者联盟、星球大战）4/4 通过转录、角色层及规定排除区检查。近看图仍发现缺笔画、描边丢失等问题，因此不能视为画质通过。
- 最新 ViTMatte 在《复仇者联盟》单张已运行并导出，记录时间约 52.5 秒，抠图阶段峰值约 349 MiB，Hi-SAM 阶段约 2925 MiB。最新四张 GPU 回归在用户要求提交时仍在进行；以本机报告实际完成的条目为准，不能沿用旧版 4/4 宣称最新版通过。
- 真实 Chrome 已验证新入口可见、可点击并截图。完整“运行提取→下载 ZIP”的浏览器测试尚未完成；脚本为 `tests/title_ui_smoke.py`。没有运行 30 张全量新流程回归。

## 尚未解决，禁止标记画质验收完成

1. 《复仇者联盟》等金属/描边字体仍有外描边损失，尚未达到用户要求的“抠干净且完整”。
2. 《复仇者联盟》局部输出仍残留 `STUDIOS` 字样；现有关键词排除不充分。必须根据局部 OCR 原文和图像修复，不能只看转录正确就通过。
3. DARK 曾出现 D 左侧断笔；新连通颜色恢复有合成用例通过，最新真实海报效果仍需检查。
4. 自动语义识别尚无全测试集正确率结论；主副标题框、漏副标题和演员混入还需更多海报验证。没有提供“所有海报一定干净”的保证。
5. `verify_movie_titles.py` 的转录/区域检查不能完整发现描边丢失和片厂标识残留。下一步需补有证据的实际图像验收条件，保留近看图人工复核。

## 下次继续

先看本机 `outputs/movie_titles/07_avengers_endgame/title_closeup.png`、`title_manifest.json` 和 `outputs/title_validation/` 各图，不直接重跑全部模型。处理片厂标识残留与标题描边，再运行：

```powershell
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -m unittest discover -s tests -v
F:\CondaEnvs\poster_engine_venv\Scripts\python.exe scripts/verify_movie_titles.py
```

浏览器完整测试需要更新后的实验室运行于 `127.0.0.1:7861`，然后执行 `python tests/title_ui_smoke.py`。截图和输出按现有忽略规则留在本机，不随源码上传。
