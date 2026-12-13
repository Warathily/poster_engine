# 海报下载独立引擎 · Electron 桌面版

双击 **启动桌面版.cmd**，或直接运行 **桌面版/海报拾光.exe**。原来的“启动海报下载.cmd”默认也会启动桌面版。程序随附 Electron、Python 和下载后台，与闪卡渲染引擎独立，不需要浏览器窗口。

## 当前选图规则

- 电影每部最多两张。有简体中文版就只选简体，只有一张也不补其他语言。
- 本次可核查图片中没有确认到简体中文版时，才选该片明确记录的原始语言版，最多两张。
- 使用 DeepSeek OCR 识别主标题及宣传语，保留逐字证据，再比较构图；优先高清、竖版和不同设计。
- 不用演员姓名或来源语言标签代替 OCR 证据；不根据语言推定发行地区。
- OCR 或模型接口报错时保留现有结果，提示重试。原始语言缺少资料时不自行指定英文。
- 电视剧及番剧仍按来源明确季度分别保存，每季最多两张，采用相同的简体中文优先规则和双面翻面卡片展示。

简繁检查会对照图片上的实际字形，排除繁体、混排和只含共用字而无法确认的海报；OCR 不得把繁体转写后的简体当作证明。海报库“补找简体中文”会重新查询来源标注中文的图片，再核查实际字形；无简体时复用原始语言版，不混合补足。

## 文件位置

| 内容 | 位置 |
|---|---|
| 当前海报 | `海报下载/海报/作品名_年份_来源_类型_编号/图片` |
| 历史图片 | `海报下载/历史留存` |
| 任务报告 | `海报下载/任务报告` |
| 配置、任务库、缓存及缩略图 | `海报下载` |
| 免安装桌面程序 | `桌面版/海报拾光.exe` |
| 桌面主进程及原生界面桥接 | `desktop` |
| 下载源码、开发用运行时 | `poster_downloader`、`runtime` |
| 桌面缓存、窗口位置及日志 | `海报下载/electron` |
| 验证报告及截图 | `outputs/poster_downloader_evidence` |

电影文件夹中直接是图片，不再添加“电影”、精选或任务编号层。剧集仅在作品目录下区分季度。

当前十部电影保留十六张：十四张通过图片字形核查的简体中文、两张《捕蝇纸》英文原版。结果及证据可在海报库与最新任务报告中查看。旧图片已移到历史留存，海报库可切换查看。

桌面版自动启动或兼容连接已有后台。关闭应用会暂停未完成任务，下次打开可继续；重复打开只聚焦已有窗口。旧版浏览器入口仍可用 `启动海报下载.cmd --no-browser` 启动，默认地址为 `http://127.0.0.1:7879`。所有项目文件默认仅保存在本独立目录；配置包含本机 API 凭据，勿公开上传。

验证命令：

```powershell
./runtime/python.exe -B -X utf8 -m unittest discover -s poster_downloader/tests -p 'test_*.py' -v
```

详细接口及功能边界见 `poster_downloader/README.md`，验收记录见 `PACKAGING.md`。

首页直接显示任务列表，片单输入按需展开；作品详情默认只显示进度，技术记录在“处理日志”中展开。任务按“当前任务 / 历史任务”整理。“继续未完成”跳过已经完成且文件仍存在的季度，复用已经完成的选图，只补未完成部分；缺失文件单独补下载。更新后完全退出并重新打开桌面版生效。

TMDB成功资料缓存24小时，查询间隔至少500ms；每部电影或每季最多核查22张，选够即停，未检查部分如实记为未核查。规则与验证见 `docs/task-resume-and-task-list.md`、`docs/home-progress-and-request-limits.md`。

- 下载核查顺序：先检查来源中文、没有语言标注及来源标记 `00` 的图片；确认有简体后不再为凑两张遍历其他语言，必要时检查原始语言版。来源标记仅界定本轮核查范围，是否保留仍由实际 OCR、字形及构图决定。其他来源语言记录为未核查，不称为已验证排除，也不承诺全网没有简体版。

## 看海报确认作品

任务列表会直接展示待确认作品的票券卡片：海报、片名、原名、日期、类型与简介。“就是这个！”保存确认并继续下载；“不是这个”记住排除并换下一部，刷新和重启后仍保留。全部不对时可补充原名重新搜索或重新查看本组。卡片海报仅用于身份核对，不计入最终下载张数，也不保证是简体版本。匹配明确的作品仍自动下载，不逐一弹出确认。

## 桌面版操作

- 软件设置新增原生“选择文件夹”，保存位置仍限制在本独立引擎目录内。
- 片单、API 凭据、当前海报、历史图片和四个待确认条目沿用现有资料库，无需重新填写。
- 菜单支持打开海报目录、任务报告、缩放与退出；导出报告保存到数据目录的“导出报告”。
- 主窗口关闭后暂停任务；普通网页模式或旧服务兼容连接时，不强行结束原有服务进程。
- 不单独移动“桌面版”。当前数据记录含绝对路径，整体迁移也需要同步修正数据路径。

开发运行：`npm start`。打包：`npm run package:win`。桌面打包验证：`npm run test:desktop`。真实资料库只读检查：`node desktop/test-existing-library.cjs`。测试记录见 `docs/electron-desktop.md`。

## 海报库翻面

同一作品的两张海报合为一张卡片，点击海报在正反两面切换；只有一张时背面显示作品名及原名。图片继续铺满卡面，下方来源、尺寸及原图入口随当前一面切换。不同作品编号及不同季度分别展示，历史留存独立配对，原始图片文件不合并或改写。支持鼠标、Enter 和空格翻面，后台刷新保留当前翻面状态。

## 剧集卡包

海报库默认把同一来源作品编号的剧集收为一个卡包。展开时，封面在原卡位变成可翻转卡牌，其后按季数排列，不重复显示整剧封面；点击封面卡牌右侧半透明“〈”可收起。前面的卡包保持原位，后续卡片连续排列。每季的大号标题与海报角标均标明季数。展开状态在本次使用中的页面切换与后台刷新后保留，重新打开软件默认收起。统计独占一行，筛选按钮位置固定。菜单与详情浮窗以触发按钮为锚点，采用 300ms 贝塞尔展开/收缩过渡。文件与下载记录不因展示改变。

## 档案陈列与界面验证

海报库包含三维档案陈列视图（Rhine 档案陈列），支持纵深阵列浏览、惯性拖动、详情卡片展开与反向归位、以及翻面与音效交互。相关自动化验证脚本位于 `poster_downloader/tests/`：

- 阵列过渡、惯性拖动与四尺寸适配：`verify_rhine_archive.mjs`
- 后方铺满、全纵深点击与跨列拖动身份保持：`verify_archive_grid.mjs`
- 频闪与材质透明度连续过渡检测：`verify_archive_flicker.mjs`
- 预览、音效与拖动性能采样：`verify_archive_preview.mjs`、`verify_archive_sound.mjs`、`diagnose_archive_motion.mjs`

## 源码目录结构

```text
海报下载独立引擎/
├── desktop/                     # Electron 桌面主进程、preload 桥接、路径边界、打包与测试脚本
├── poster_downloader/           # Python 下载后台、精选/OCR/简繁字形核查与前端静态页面
│   ├── core.py                  # 配置、SQLite 任务库与工作区路径边界约束
│   ├── sources.py               # TMDB、Fanart.tv、Bangumi、DeepSeek 别名检索客户端
│   ├── ocr.py                   # DeepSeek OCR 与主标题/宣传语语言判断
│   ├── chinese_script.py        # 简体中文字形核查（排除繁体、混排与仅共用字）
│   ├── curation.py              # 构图分组与简体优先 / 原始语言回退选图规则
│   ├── engine.py                # 批量任务调度、续传、保存上限与历史留存逻辑
│   ├── server.py                # 本机 HTTP 服务与 API 路由
│   ├── lifecycle.py             # 排他租约与所属后台进程生命周期管理
│   ├── legacy_bridge.py         # 旧版浏览器服务兼容连接桥接
│   ├── static/                  # 前端界面（HTML / CSS / JS / SVG）
│   └── tests/                   # Python 单元测试、Playwright 浏览器测试与档案陈列验证脚本
├── tools/                       # 运行时组装（assemble_runtime.py）、桌面打包（package_desktop.py）与辅助脚本
├── docs/                        # 设计决策、桌面版交付、续传、限流与交互文档
├── package.json                 # Electron 45.7.0 / Playwright 开发与打包脚本
├── runtime-packages.json        # 随附 Python 运行时依赖版本清单
├── desktop-layout.json          # 桌面打包目录相对路径布局
├── PACKAGING.md                 # 独立目录打包与各阶段验收记录
├── 启动桌面版.cmd                # Windows 桌面版一键启动脚本
└── 启动海报下载.cmd              # 兼容启动脚本（默认启动桌面版，带参数可启动网页服务）
```

## 从源码部署与本地运行

本仓库已通过 `.gitignore` 排除本机数据与二进制构建产物（`海报下载/`、`runtime/`、`outputs/`、`node_modules/`、`桌面版/`），克隆仓库后不包含本机 API 凭据、下载图片或预打包可执行文件。

1. **安装 Python 依赖**（Python 3.12+）：
   ```powershell
   pip install -r poster_downloader/requirements.txt
   ```
   或直接启动网页服务（默认监听 `http://127.0.0.1:7879`）：
   ```powershell
   python -B -X utf8 -m poster_downloader.server
   ```
2. **安装 Electron 桌面开发依赖并运行**：
   ```powershell
   npm install
   npm start
   ```
3. **组装随附 Python 运行时并打包免安装桌面版（Windows x64）**：
   - 如尚未准备 `runtime/`，可使用 `tools/assemble_runtime.py --python-root <Python目录> --socks-site <PySocks目录>` 从本机 Python 组装随附运行时。
   - 执行 `npm run package:win` 生成 `桌面版/海报拾光.exe`（仅打包程序与运行时，不复制用户资料库或凭据）。
4. **首次配置**：启动后在软件设置页填写 TMDB（Read Access Token 或 API Key）、Fanart.tv Project API Key 与 DeepSeek API Key，凭据仅保存在本目录的 `海报下载/` 中，不纳入 Git。

## 文档索引

| 文档 | 说明 |
|---|---|
| [poster_downloader/README.md](poster_downloader/README.md) | 详细使用说明、首版边界、官方接口依据与验证命令 |
| [PACKAGING.md](PACKAGING.md) | 独立目录打包记录与各轮功能、OCR、简体核查、续传验收日志 |
| [docs/decisions-poster-downloader.md](docs/decisions-poster-downloader.md) | 海报下载器最终设计决策 |
| [docs/electron-desktop.md](docs/electron-desktop.md) | Electron 桌面版架构、运行方式与验证记录 |
| [docs/home-progress-and-request-limits.md](docs/home-progress-and-request-limits.md) | 首页进度展示、TMDB 缓存/限频与每组核查上限说明 |
| [docs/task-resume-and-task-list.md](docs/task-resume-and-task-list.md) | 任务续传、旧任务恢复与任务列表结构说明 |
| [docs/series-pack-motion.md](docs/series-pack-motion.md) | 剧集卡包展开/收起与锚定浮窗交互方案 |
| [docs/ui-cleanup-and-season-limit.md](docs/ui-cleanup-and-season-limit.md) | 前端精简与剧集分季上限调整说明 |
| [docs/gemini-continuation-20261211.md](docs/gemini-continuation-20261211.md) | 续接修复与真实资料库只读回归验收记录 |
