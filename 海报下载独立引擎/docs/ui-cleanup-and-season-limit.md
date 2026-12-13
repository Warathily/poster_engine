# 前端精简与剧集分季上限调整说明

日期：2026-12-10

## 一、改动目标

1. **去除前端多余元素与“AI 味”文案**：清除装饰性英文眉标、抒情口号、静态引导条、开发验收遗留按钮、重复免责声明与默认铺开的模型调试日志，将低频维护操作收纳至二级菜单，界面回归简洁实用的本地工具风格。
2. **统一剧集分季规则与展示**：将电视剧/番剧每个正常季度的海报保留上限从 **10 张**调整为与电影一致的 **2 张**，在海报库按季合并为同样的点击翻面卡片（两张时正反面切换，单张时背面显示作品名与季数）。
3. **同步桌面版资源与验证**：重新打包 `桌面版/海报拾光.exe` 并完成 Python 单元测试、Electron 打包测试与真实资料库只读检查。

---

## 二、后端与规则变更（剧集每季最多 2 张）

| 文件 | 变更内容 |
|---|---|
| [poster_downloader/curation.py](file:///g:/闪卡/海报下载独立引擎/poster_downloader/curation.py) | `Curator.select` 中的筛选上限 `limit` 由电影 2 / 剧集 10 统一改为 `2`。 |
| [poster_downloader/engine.py](file:///g:/闪卡/海报下载独立引擎/poster_downloader/engine.py) | `Engine.download_group` 中的下载上限 `limit` 及简体达标判定阈值由电影 2 / 剧集 10 统一改为 `2`。 |
| [README.md](file:///g:/闪卡/海报下载独立引擎/README.md)、[poster_downloader/README.md](file:///g:/闪卡/海报下载独立引擎/poster_downloader/README.md)、[docs/decisions-poster-downloader.md](file:///g:/闪卡/海报下载独立引擎/docs/decisions-poster-downloader.md) | 同步更新“电视剧/番剧每个正常季度最多两张，并与电影一致使用翻面卡片展示”的规则说明。 |

---

## 三、前端界面精简明细

涉及文件：[index.html](file:///g:/闪卡/海报下载独立引擎/poster_downloader/static/index.html)、[app.js](file:///g:/闪卡/海报下载独立引擎/poster_downloader/static/app.js)、[style.css](file:///g:/闪卡/海报下载独立引擎/poster_downloader/static/style.css)。

### 1. 全局结构
- **移除**所有页面的装饰性英文眉标（`COLLECT YOUR NEXT STORY`、`COLLECTION RULES`、`DOWNLOAD WORKSPACE`、`A LITTLE HELP FROM YOU`、`YOUR POSTER COLLECTION`、`MAKE IT YOURS`、`WORK DETAILS`、`FILM TITLE`、`STORY TITLE`）。
- **移除**顶栏右侧装饰性绿点 `● 个人素材工作台` 以及品牌副标 `POSTER HARBOR`，将主导航并入顶栏，压缩头部冗余高度。
- **移除**整栏抒情/说明书式页脚（`为下一张闪卡，收集一张好海报。` 等）。

### 2. 批量下载页
- **移除**营销标题 `把喜欢的故事，收进海报库。`、副标题及 `独立运行 · 本机保存` 胶囊。
- **移除**不可交互的静态三步引导条（`1 添加片单 — 2 自动检索与下载 — 3 挑选闪卡素材`）。
- **移除**开发验收遗留按钮 `填入你的 10 部片单`。
- **移除**右侧整块 `COLLECTION RULES` 说明卡片及底部重复的 DeepSeek 别名解析说明，改为干净的单栏输入表单。

### 3. 任务列表页 & 待确认卡片
- **移除**顶部 3 格统计卡片（消除“已保存图片包含历史留存”与海报库实际张数口径不一致的问题）。
- **精简任务行按钮**：
  - 仅在存在失败/部分完成条目时显示 `重试失败项`，已完成任务不再显示重试按钮。
  - 将低频的 `重新精选`（原 `按新规则重新精选`）与 `导出报告` 收纳至 `更多` 下拉菜单。
- **待确认卡片去 AI 味**：
  - 标题改为 `待确认作品`，主按钮由 `就是这个！` 改为 `确认`，空状态文案改为 `已排除本组全部条目` / `未检索到匹配条目`。
  - 移除每张卡片底部重复出现的免责脚注（`确认作品后，按简体优先规则下载海报`）。
  - 计数改为简洁的 `1 / N`；修正单张待确认卡片在宽屏下横向过度拉伸的问题（固定合理卡片列宽 `minmax(240px, 295px)`）。

### 4. 海报库 & 详情弹窗
- **收起维护按钮**：将原先抢占主视觉的 `OCR 核查当前精选`、`补找简体中文`、`显示历史留存`（统一命名，原为 `显示原始留存`）与 `打开历史留存目录` 统一收纳进工具栏 `更多操作` 下拉菜单。
- **翻面卡片优化（电影与剧集分季统一）**：
  - 电影与剧集每季（最多 2 张）均按同一套两面翻面逻辑展示；单张剧集卡片翻到背面时同时显示作品名、季数标签（如 `第 2 季`）与原名。
  - 移除常驻遮挡海报底部画面的白色 `点击翻面 / 再点一下，翻回正面` 胶囊，改为右上角半透明紧凑角标（`1 / 2`、`2 / 2`、`1 / 1`、`背面`）。
  - 移除卡片上无区分度的 `版本未确认` 徽章与冗余的 `长边至少/不足 2048px` 提示；底部精简为「片名 + 原图按钮」与单行元信息（季数 / 分辨率 / 来源 / 语言）。
- **海报详情弹窗**：
  - 首屏直接展示大图、分辨率/来源/本地路径以及 `打开原图` / `查看来源 ↗` 按钮。
  - 将 OCR 识别、简繁核查与构图比对等模型推理记录默认折叠至底部 `筛选与识别记录` 折叠栏，并将 `simplified` 等英文枚举值中文化，去掉固定免责套话。

### 5. 软件设置页
- 四个分组重命名为直白的 `数据源`、`DeepSeek`、`网络代理`、`保存与目录`。
- 移除不可编辑的 `使用模型：deepseek-flash` 只读输入框。
- 将备用的 `TMDB API Key` 折叠至 `改用 TMDB API Key`，把 `启用 OCR 简体筛选与构图去重` 归入 `DeepSeek` 卡片下。
- 删除各卡片下方大段重复的规则复述与免责声明，仅保留一行当前上限与数据目录提示。
- 移除导致滚动时遮挡卡片内容的 `position: sticky` 悬浮保存条，改为常规底部右对齐 `保存设置` 按钮。

---

## 四、测试与验收结果

1. **Python 单元测试**：运行 `./runtime/python.exe -B -X utf8 -m unittest discover -s poster_downloader/tests -p 'test_*.py' -v`
   - 结果：**35 项通过，0 失败**。
   - 新增/加强测试：
     - [test_curation.py](file:///g:/闪卡/海报下载独立引擎/poster_downloader/tests/test_curation.py)：`test_tv_season_selection_capped_at_two` 验证剧集单季精选最多保留 2 张。
     - [test_workflows.py](file:///g:/闪卡/海报下载独立引擎/poster_downloader/tests/test_workflows.py)：`test_seasons_and_general_art_are_separate` 验证单季返回 4 张来源图片时仅下载 2 张。
2. **Electron 桌面版重新打包与冒烟测试**：运行 `npm run package:win` 与 `npm run test:desktop`
   - 结果：**通过，控制台错误 0**。
   - 已同步更新 `桌面版/海报拾光.exe` 随附前后端资源；[desktop/test-desktop.cjs](file:///g:/闪卡/海报下载独立引擎/desktop/test-desktop.cjs) 已增加剧集第 1 季双图翻面（`1 / 2` → `2 / 2`）与第 2 季单图背面季数标签（`第 2 季`）验证。
3. **真实资料库只读验证**：运行 `node desktop/test-existing-library.cjs`
   - 结果：**通过，控制台错误 0**（当前 20 张海报卡片，未修改现有图片或记录）。
4. **更新后的界面截图证据**（位于 `outputs/poster_downloader_evidence/`）：
   - 批量下载：[electron-real-download.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-real-download.png)
   - 任务列表：[electron-real-library.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-real-library.png)
   - 待确认卡片：[electron-packaged-cards.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-packaged-cards.png)
   - 海报库：[electron-real-posters.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-real-posters.png)
   - 海报详情弹窗：[electron-real-detail.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-real-detail.png)
   - 剧集分季翻面：[electron-packaged-tv-flip.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-packaged-tv-flip.png)
   - 软件设置：[electron-real-settings.png](file:///g:/闪卡/海报下载独立引擎/outputs/poster_downloader_evidence/electron-real-settings.png)
