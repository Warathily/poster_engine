# 独立目录打包验收

日期：2026-12-09。

## 首页进度与请求约束更新（2026-12-12）

首页整合片单输入与任务列表，作品详情只显示必要进度；来源、识别和错误记录默认折叠在处理日志中。真实完成组驱动进度条，整剧封面计入待处理范围；折叠使用300ms贝塞尔过渡，支持反向接续、键盘与减少动态效果。

TMDB成功资料缓存24小时，相同请求合并，资料查询共享至少500ms间隔；手动连接测试绕过缓存。每部或每季最多核查22张，选够即停，未扫描部分仍记为未核查。具体范围见 `docs/home-progress-and-request-limits.md`。

全套50项测试通过、0失败（115.986秒）；首页进度、日志动效、草稿及焦点、手机布局、原有续传与海报库浏览器检查通过。重新打包的Electron冒烟和真实资料库只读检查通过，未重复下载或改写真实任务、作品和海报记录；外部请求使用合成服务验证，未产生真实OCR费用。记录及截图位于 `outputs/poster_downloader_evidence`：`home-progress-unit-tests.txt`、`home-progress-browser.json`、`home-progress-running.png`、`home-processing-log.png`、`electron-real-library.png`。

## 交付位置与分离结果

- 主目录：`G:\闪卡\海报下载独立引擎`。
- 启动入口：根目录 `启动海报下载.cmd`，使用目录内的 `runtime/python.exe`。
- 程序、静态页面、配置、任务库、原图、精选、比较缓存、验收记录和设计文档均已收纳于本目录。
- 工作区根目录原来的 `poster_downloader` 与 `海报下载` 已不再存在。渲染引擎代码及其环境未改动。
- 旧数据副本的删除被自动审批拒绝，仅返回“blocked by policy”。已采用保留数据的替代方式，将其归档到 `outputs/迁移前数据留存`，不作为当前运行数据使用。

## 自带运行环境

- 随附 Windows 64 位 CPython 3.12.4 运行时，复制自本机已安装的标准 Python；包含所需标准库、原生扩展和运行库。
- 依赖版本见 `runtime-packages.json`，包含 requests、Pillow、PySocks 及其实际依赖，许可证随运行库和依赖元数据保留。
- `python312._pth` 明确限定模块目录，不导入用户 site-packages。启动脚本还启用隔离模式。
- 实际检查 `sys.executable`、`sys.prefix`、`sys.path` 及 requests、Pillow、SSL、SQLite、证书文件来源，均位于本目录；未使用渲染引擎的 Python 或包目录。
- JPEG、PNG、WebP 实际读写通过。

## 数据与页面

- 2 个历史任务、20 条任务作品、3 条人工确认关系保留。
- 原始 100 张与精选 96 张，共 196 张图片逐张解码通过；尺寸记录一致。
- 229 个预览缓存引用存在，任务、配置、图片与缓存路径已同步迁移。
- 实际页面显示精选 96 张，切换原始留存后显示 196 张；浏览器控制台错误为 0。
- 配置含凭据，已通过本目录和上级工作区的 `.gitignore` 排除；未在验收记录中输出凭据。

## 验证命令与结果

在本目录执行：

```powershell
./runtime/python.exe -B -X utf8 -m unittest discover -s poster_downloader/tests -p 'test_*.py' -v
```

结果：**14 项通过，0 失败**。

使用根目录启动脚本在临时端口 7881 实际启动，验证页面及数据读取；使用随附运行时完成 TMDB、Fanart.tv、DeepSeek 认证连接测试，均返回 HTTP 200。未重新下载整份片单或再次进行看图推理。

浏览器检查由开发用 Playwright 驱动本机 Chrome；被检验的应用后端使用随附运行时。检查完成后已关闭临时服务，7879 和 7881 均没有监听。

## 证据位置

位于 `outputs/poster_downloader_evidence`：

- `standalone-data-check.json`
- `standalone-launcher-check.json`
- `standalone-network-check.json`
- `standalone-browser-check.json`
- `standalone-settings.png`
- `standalone-library.png`

当前按交付目录路径配置；今后整体移动目录时，需要同步迁移任务及数据中的绝对路径。

## OCR 更新验收（2026-12-09）

当前版本接入 DeepSeek 官方 OCR，deepseek-flash 只读取 OCR 原文判断文字版本，另用图片比较构图。新增海报库“OCR 核查当前精选”入口。当前服务在 7879 运行。

真实片单 10 部、96 张全部完成：OCR 版本排除 8 张，构图去重排除 4 张，最终保留 84 张（中文 26、英文 47、日文 11），OCR 错误 0。历史文件保留，共 280 张保存图片解码通过；逐字证据、语言范围、同构图同语言数量及每部十张上限检查通过。

最终报告：`outputs/poster_downloader_evidence/ocr-live-verification.json`、`ocr-live-report.json`；页面证据：`ocr-live-browser.json`、`ocr-live-library.png`、`ocr-live-details.png`。此前章节记录打包时的历史状态，当前精选以 OCR 报告为准。

OCR 更新后的最终本地功能测试：**21 项通过，0 失败**。浏览器合成流程通过；真实页面显示当前 84 张、含历史留存 280 张，OCR 原文及判定理由可见，控制台错误为 0。

## 中文优先与目录简化验收（2026-12-10）

本节覆盖此前的十张及中日英并存规则。电影最多两张，有中文只选中文，无中文才用来源明确的原始语言版，不混合补足。电影直接保存到作品文件夹，报告及历史图片移出可见海报目录。

已有十部电影整理为十八张：中文十六张，英文原版两张。《捕蝇纸》使用现有可核查库中的原始语言版；《源代码》《利刃出鞘》各仅一张中文。此次整理未重新穷举外部网站，不能据此断言某影片在所有网站都没有中文版。

功能测试二十二项通过，零失败；包含中文不混合补足、原始语言不限于中日英、OCR 错误保护、重试、历史图片读取和直接作品目录。真实库十八张当前图片和二百八十张历史图片均可以解码，海报总目录仅十个作品文件夹，作品目录直接包含图片。迁移同步更新任务库、缓存和报告中的路径。

证据文件位于 `outputs/poster_downloader_evidence`：`simple-layout-migration.json`、`chinese-two-live-verification.json`、`chinese-two-live-report.json`、`chinese-two-browser.json`、`chinese-two-library.png`、`chinese-two-settings.png`。

## 简体中文优先更新（2026-12-10）

中文特指简体。新增 `chinese_script.py` 实际图片字形核查，繁体、混排、仅共用字不能区分及无法看清均不当作简体保留；OCR 正文即使把繁体转成简体，也必须通过图片字形检查。字形证据和理由记录到报告与图片详情。

新增“补找简体中文”入口，重新查询 TMDB、Fanart.tv 标注中文的海报，复用已有原始语言版作为回退。每部最多两张、不混合补足、电影直接保存在作品目录的规则保持适用。

功能测试 27 项通过，0 失败；新增测试覆盖繁体、混排、共用字不确定、OCR 规范化误判、明确简体及无效响应可重试。真实替换记录见 `outputs/poster_downloader_evidence/simplified-live-report.json`、`simplified-live-verification.json`；页面证据见 `simplified-library.png` 和 `simplified-details.png`。指定来源与图片范围内的补找不代表全网穷尽。

本轮真实替换已全部完成：10 部电影保留 16 张，其中经字形核查确认的简体中文 14 张，《捕蝇纸》原始语言英文版 2 张。所有电影不超过两张、不混合补足；当前电影目录仅包含保留图片，314 张当前与历史保存图片均可解码，验证错误为零。真实浏览器检查通过，展示简体标记与字形证据，控制台无错误。

## 第二批真实片单测试（2026-12-10）

片单：点球成金、彗星来的那一夜、偷拐抢骗、第九区、前目的地、看不见的客人、社交网络、环形使者、月球、大空头。

本轮发现并修复：已有可保留图片后，继续遍历大量其他来源语言，导致无关识别失败影响整部结果。现在依次核查来源中文、无语言标注及实际标记00的图片，必要时检查原始语言；确认简体后不为凑两张继续遍历其他语言。实际保留仍由 OCR、简繁字形和构图判断，来源语言仅界定范围。报告与详情显示其他来源语言未核查的数量，不把未核查称为已排除。

修复后的本地功能测试27项通过、零失败；浏览器合成流程通过。真实任务状态及片单匹配待确认项以 `outputs/poster_downloader_evidence/second-batch-verification.json` 为准；完整报告为 `second-batch-report.json`，检索身份依据为 `second-batch-matching.json`。

第二批已完成六部，九张均通过简体检查：点球成金1、偷拐抢骗1、第九区1、前目的地2、环形使者2、大空头2。四个同名作品等待用户确认：彗星来的那一夜、看不见的客人、社交网络、月球。真实目录检查已通过，当前图片均在作品目录，报告错误为零。另修复了重试错误复用归档路径的问题，并补充实际文件移动后重试的回归测试；同中英文片名并列时归入中文并做简繁核查，旧语言判断缓存按版本失效。

本轮最终功能测试：28 项通过、0 失败，包含历史图片重新入选后的目录回归检查。六部已完成作品的九张图片均为确认简体、均位于直接作品目录，真实浏览器无控制台错误。其余四部仍等待作品身份确认，未称为全批完成。

## 任务续传与列表更新（2026-12-12）

继续任务保留已完成季度、选图结果及实际文件；旧任务根据已保存记录恢复进度，缺失文件单独补下载。任务列表改为当前/历史分类、左侧片单选择和单任务明细，分别显示保存张数、已有海报作品数及全部完成作品数。详情见 `docs/task-resume-and-task-list.md`。

随附运行时全套测试44项通过、0失败（97.315秒）；浏览器续传流程与界面回归通过。重新打包后 Electron 冒烟及真实资料库只读检查通过，任务、作品及海报记录保持原值，未执行真实批量下载。证据为 `outputs/poster_downloader_evidence/task-resume-unit-tests.txt`、`task-resume-browser.json`、`uiux-verification.json` 及 `electron-real-library.png`。完全退出并重新打开软件后加载新版后台。

## 海报确认卡片（2026-12-10）

新增任务列表票券样式海报卡片；“就是这个！”确认后持久化作品关系并继续下载，“不是这个”持久化排除并显示下一条。支持全部排除、重新搜索、重新查看本组、详情弹窗与手机布局。无海报时显示明确占位图，不虚构海报。预览缓存在数据目录 `match_previews`，不计入当前海报或两张限额。

功能测试30项通过；浏览器验证拒绝后刷新、全部排除后恢复、弹窗与列表同步、确认后下载两张、移动布局无溢出，控制台无错误。现有4部真实待确认作品已加载海报并截图，未代替用户作选择。

正式服务重启命令被自动审批以 `blocked by policy` 拒绝，原进程30908仍在7879。为避免重复后台任务，仅在7880启动无工作线程且拒绝全部写请求的只读预览用于真实卡片验收。正式启用需要用户手动结束该海报服务后重新运行启动脚本。旧服务通过前端能力检测继续使用原来的文字确认界面，不调用它尚不支持的卡片接口。

证据：`identity-card-browser.json`、`identity-cards-live.json`、`identity-cards-live.png`、`identity-cards-live-dialog.png`、`identity-cards-live-mobile.png`，均位于 `outputs/poster_downloader_evidence`。

## Electron 重构交付（2026-12-10）

桌面入口 `桌面版/海报拾光.exe`，Electron 45.7.0 / 应用 2.0.0。随附 Python 和后台，沿用现有资料库。34 项功能测试通过，打包桌面程序的独立后台模式与现有资料库兼容模式均验证通过，控制台无错误。当前25张海报和4个待确认条目保持原记录，未重复批量下载。详情见 `docs/electron-desktop.md`。

## 海报库合并翻面（2026-12-10）

同一作品两张海报显示为正反面；单张海报背面显示片名。已同步 Electron 随附界面资源。真实资料库只读验证：33 张当前海报显示为 20 张卡片，《降临》验证双图翻面，《升级》验证片名背面，未改写图片或下载记录。交互测试涵盖键盘、原图对应、不同作品与季度分开、历史图片完整展示、刷新保持翻面和移动布局。证据位于 `outputs/poster_downloader_evidence/flip-cards-browser.json`、`flip-library-live.json` 及 `flip-library-live*.png`。
