# 验证记录

日期：2026-12-09。

## 本地工作流

执行：`F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -X utf8 -m unittest discover -s poster_downloader/tests -p 'test_*.py' -v`

结果：9 项通过，0 失败。覆盖真实 SQLite 持久化、真实图片文件写入、十张预算、失败后继续及重跑、同名人工确认、季度分目录、暂停及重启恢复、凭据不回传、译名必须有逐字资料支持、Fanart.tv 经 TVDB ID 与明确季号关联。

这些测试仅用本机 HTTP 服务代替外部数据源。图片明确标注为合成测试图片；程序的匹配、持久化、下载及解码逻辑实际执行，不代表真实影片来源已验收。

## 浏览器工作流

执行：`F:\CondaEnvs\poster_engine_venv\Scripts\python.exe -X utf8 poster_downloader/tests/browser_smoke.py`

结果：本机 Chrome 通过完整操作流程，控制台错误 0；生成 7 张页面截图。操作包括填入片单、创建任务、暂停继续、同名确认、海报库、原图、保存设置与刷新读取、390px 窄屏无横向溢出。

截图与机器结果在 `outputs/poster_downloader_evidence/`：`01-input.png` 至 `07-mobile.png`、`browser-result.json`。`app-preview.png` 和 `app-settings.png` 来自实际运行的个人配置实例，而非测试库。

## 真实接口

- 通过实际可连接的 Clash Verge 混合端口 `http://127.0.0.1:7897` 访问；配置文件列出的独立 HTTP 端口 7899 实测拒绝连接，未采用。
- DeepSeek 认证成功，返回模型列表包含 `deepseek-flash`。
- DeepSeek 搜索、读取资料与模型整理链路实际执行：输入“极速车王”，得到有逐字正文证据的 `Ford v. Ferrari`、“赛道狂人”、“极速传奇：福特决战法拉利”等名称及 2019 年资料。保留在 `alias-live.json`，模型输出与用量记录在 `alias-model-response.json`；不记录凭据或模型推理文本。
- TMDB 图片服务器实测返回一张 500×750 图片，完成解码。
- 用户填入的 TMDB 与 Fanart.tv 凭据均已通过真实认证；凭据未写入源码或此记录。
- 用户首批 10 部电影真实下载完成，每部 10 张，共 100 张，100 张均逐张解码且尺寸记录一致；总计 108944726 字节。每部未超过十张，文件路径没有重复，报告导出成功。明细见 `live-verification.json` 与 `live-download-report.json`。
- 《升级》经用户明确确认为 2018 年电影 `Upgrade`；《利刃出鞘》为 2019 年电影 `Knives Out`；《爆裂鼓手》为 2014 年长片 `Whiplash`，对应关系已持久化。
- 真实海报库页面展示 100 张，控制台错误 0；截图为 `live-tasks.png`、`live-library.png`。
- 本批最终保存的 100 张均来自 TMDB。Fanart.tv 亦返回实际海报；按竖版和分辨率排序后，TMDB 图片占满本批名额，未为了凑来源而改动已确认排序规则。来源复查记录在 `fanart-live.json`。
- 本机重复启动识别已有服务；独占端口检查通过，避免启动第二个下载进程。

## 验证范围与限制

真实联网验收覆盖本批 10 部电影；电视剧全季、番剧补充、取消及中断恢复的本地验证不能当成对所有作品与网络条件的覆盖。

来源图片缺少地区、设计关联证据时会保留未确认标记；跨源重复设计及 Bangumi 条目与 TMDB 季度关联的边界见 README。

## 语言精选与模型构图去重（后续更新）

- 用户确认按语言筛选，而不把语言当作发行地区证据。中、英、日文各保留版本；其他国家影片的独有构图允许保留原始语言。同构图已有中英日版本时排除其他语言，每种中英日语言最多一张。
- 本地测试命令同上，更新后结果为 **13 项通过，0 失败**；新增语言规则、同构图跨语言保留、完整输入缓存、无效模型引用拒绝、重新精选后原始文件留存测试。
- `python -X utf8 poster_downloader/tests/browser_curation.py` 通过。Chrome 实际点击启用精选、保存、重新精选、切换原始留存、查看构图依据；控制台错误 0。原有完整浏览器流程亦通过。
- 对原片单 10 部作品实际调用 `deepseek-flash` 看图比较，最终保留 **96 张**：中文 28、英文 52、日文 16；来源 TMDB 92、Fanart.tv 4。
- 《捕蝇纸》7 张，《源代码》9 张，其余 8 部各 10 张。合计看图比较 229 张；语言元数据先排除 799 张。达到每部十张后停止继续看图，并非穷举全部来源图片。
- 96 张逐张解码通过；同作品、同季度、同模型构图分组、同保留语言组合没有重复。该检查检验分组执行规则，不代表人工逐张确认了模型判断。
- 原始 100 张全部保留，默认海报库隐藏旧结果；实际浏览器显示精选 96 张、含原始留存 196 张，控制台错误 0。
- 结果目录：`G:\闪卡\海报下载独立引擎\海报下载\海报\精选\2e0fbff6c24947db806e7e33651c3e43`。
- 机器结果：`outputs/poster_downloader_evidence/curation-live-verification.json`；逐张分组依据：`curation-live-report.json`。截图：`curated-live-library.png`、`curated-live-tasks.png`。
- 可复查：`python -X utf8 poster_downloader/tests/verify_curation_live.py`。

## 工作区存放规则与数据迁移

- 已将海报工具的项目数据复制并切换至 `G:\闪卡\海报下载独立引擎\海报下载`，不再默认使用用户 AppData。原图及精选位于其 `海报` 子目录，配置、任务库、缩略图和比较缓存也位于该工作区数据目录。
- 共迁移 625 个文件；修正数据库及 JSON 报告中的实际路径。迁移后 196 张海报逐张读取通过，229 个预览缓存引用有效，原始 100 张与精选 96 张均保留。
- 服务重启后返回工作区内的数据与输出目录；Chrome 实际显示精选 96 张，控制台错误 0。截图为 `workspace-settings.png` 与 `workspace-library.png`。
- 更新后本地测试 **14 项通过、0 失败**，新增工作区外数据与输出路径拒绝测试；浏览器精选流程亦通过。测试数据、浏览器测试临时目录均改在工作区内。
- 本机凭据仍保留，工作区数据目录已被 `.gitignore` 排除。迁移记录见 `outputs/poster_downloader_evidence/workspace-migration.json`。
- 原外部副本的删除被自动审批拒绝，工具只返回“blocked by policy”，未提供更具体原因；外部旧副本尚未移除，当前服务已不使用它。
- 文件存放规则写入根目录 `agent.md`，由 `AGENTS.md` 引用，供后续工作区会话读取。
