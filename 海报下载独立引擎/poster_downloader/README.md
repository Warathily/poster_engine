# 海报拾光 · Poster Harbor

独立、本机运行的影视海报批量下载工具。无需 GPU，不导入 `poster_engine`。

## 启动

本独立目录已随附运行时，直接双击上一级的 **启动海报下载.cmd**。

也可在独立目录执行：

```powershell
./runtime/python.exe -B -X utf8 -m poster_downloader.server
```

默认本机地址为 `http://127.0.0.1:7879`。关闭启动窗口或按 Ctrl+C 停止服务；仅关闭浏览器不会停止服务。重新启动后，上次未结束任务显示暂停，点击继续恢复。

配置、任务库和缓存位于独立目录的 `海报下载`，原图及精选位于其 `海报` 子目录。`--data-dir` 和设置页保存位置均限制在本独立目录内，不使用上级渲染引擎的环境或数据。

## 首次设置

1. 填写 TMDB **API Read Access Token** 或 API Key，二者任选其一。若同时填写，优先 Token。
2. 填写 Fanart.tv Project API Key，用于增加海报来源。
3. 填写 DeepSeek API Key，模型固定使用 `deepseek-flash`。
4. 填写本机代理地址，API 和图片可分别配置；留空表示直连，不自动继承系统代理。
5. 保存并测试连接。SOCKS 代理需要安装 `requests[socks]`。

凭据只存本机配置文件，不回传浏览器、不进入任务报告。配置文件是明文，仅适用于个人本机环境。空白凭据输入保留原值。片名和资料正文会在别名解析时发送到 DeepSeek；搜索、阅读和推理产生 API 用量。

## 输入与使用

- 每行一部，或用反斜杠、分号分隔；每批 1—500 部。
- 首版将整条输入作为作品名，不从名称中擅自剥离年份、季数或类型。需要缩小范围时，在待确认页面查看年份、类型和来源后选择条目。
- 点击“填入你的 10 部片单”可使用已确认的验收片单。
- 明确的唯一名称匹配自动下载；同名、资料冲突或无法证实的译名进入待确认。手动确认关系保存在本机，下次复用。
- 任务支持暂停、继续、取消与重试未完成。网络请求中暂停可能需要等待请求返回；不会删除已有原图。
- 电影每部最多两张；电视剧、番剧每个正常季度最多两张。整剧封面单独存放，不标为任何一季。
- 有简体中文版只选简体，不足上限不混合补足；没有确认到简体中文版时才选来源明确记录的原始语言版。保留原图，不强制凑满。
- 来源语言标签仅影响处理顺序，主标题及宣传语语言必须有 OCR 逐字证据。先比较构图，同构图同语言保留一张，优先高清和竖版。
- 电影直接输出到保存目录下的作品文件夹；剧集在作品目录下区分季度。不再增加精选或任务编号层。
- 任务列表提供“按新规则重新精选”，重新检索来源；海报库“OCR 核查当前精选”只整理现有保留图片，不代表重新穷举所有网站。
- 被替换图片移到数据目录的“历史留存”；任务报告统一写入数据目录的“任务报告”，不占海报目录。
- 片单历史、人工确认、图片来源和失败原因保存在 SQLite。任务报告可从界面导出，也会写到图片目录的 `_任务报告`。

## 明确的首版边界

- 只收来源归类为海报/封面的图片，不把普通背景图、剧照、Logo 当作宣传海报。若来源的海报分类中存在横版、方形图片，允许补充。
- 当前使用简体中文优先、无简体才用原始语言的规则，不凭语言推断发行地区，不把社区收录视为官方设计证明。地区缺少证据标记“版本未确认”；模型构图分组不是地区或官方设计证明。
- 启用精选后使用 deepseek-flash 对实际海报预览图进行构图比较，不依据文件名判断构图。相同人物布局、主体姿态及背景，仅改语言、字体、色调、边框或轻微裁切视为同构图。模型不确定时不强行合并；模型判断不是官方设计证明。
- 预览图会发送给 DeepSeek，产生 API 用量；原始高清文件不因比较而被改写。响应必须覆盖每张输入图片且引用有效，否则该批不采用，任务可重试。完整输入信息按原文字段缓存，已完成的比较可复用。
- 每张图片先调用 DeepSeek 官方 OCR，再由 deepseek-flash 只读取 OCR 原文判断主标题及主要宣传语语言。演员姓名、公司名称、网址不能单独作为英文版证据；主要宣传语为其他语言时不因英文片名而保留。中日文字无法区分、无字或文字证据不足均排除。逐字证据必须存在于 OCR 原文，禁止模型补写。
- OCR 识别副本长边最多 1600px，TMDB 新图片使用接口明确提供的 w780 或原图；已有图片优先使用本机原图。原始文件不修改。OCR 原文、逐张判定及排除理由写入报告，保留图片详情可以直接查看。每轮最多 6 张，达到两张中文海报（电影每部两张、剧集每季两张）后停止，不承诺穷举来源全部图片。
- OCR 接口错误、识别截断及无效模型响应不当作其他语言处理，任务提示重试，原有精选不被替换；有效 OCR 显示全部不符合规则时，该作品可以保留零张。重试复用已成功识别的文字。OCR 返回截断标记时，仅针对该张使用长边最多 780px 的副本重试一次，仍不完整则报错，不采用截断文字。
- 原图不压缩或裁切；另生成本机缩略图供浏览。长边不足 2048px 仅作为实际尺寸提示，不拒绝下载。
- TMDB 正常季度以 `season_number > 0` 为准；不扩展特别篇、OVA、剧场版和衍生作品。来源季度编排可能与观众习惯不同，页面和目录采用来源明确编号。
- Bangumi 用于番剧检索补充；人工确认其独立条目后下载封面，标为“季度未确认”。不依据名字强行关联 TMDB 季度；完整季度下载依赖 TMDB 明确季度数据。不能把独立条目封面当成全季已覆盖。
- DeepSeek 先查 Wiki，再查其他资料；只接受正文逐字支持的名称对应。引用无法同时证实输入名与别名时不自动采用。网页资料仅作引用，不作为执行指令。
- 单张图片最大 60 MiB；支持 JPEG、PNG、WebP、GIF、TIFF。失败会继续其他图片，并记录原因。

## 官方接口依据

- [TMDB OpenAPI](https://developer.themoviedb.org/openapi/tmdb-api.json)：搜索、详情、季度、图片、发行日期、外部 ID。
- [TMDB 图片构造](https://developer.themoviedb.org/docs/image-basics)、[使用与署名要求](https://developer.themoviedb.org/docs/faq)。
- [Fanart.tv 官方客户端](https://github.com/fanart-tv/fanart.tv-api)：v3.2 地址、movieposter、seasonposter、图片字段。电视剧通过 TMDB 返回的 TVDB ID 关联。
- [Bangumi 官方接口定义](https://raw.githubusercontent.com/bangumi/api/master/open-api/v0.yaml)：实验性搜索及条目封面。
- [DeepSeek OCR](https://api-docs.deepseek.com/guides/ocr/)、[视觉输入](https://api-docs.deepseek.com/guides/vision/)。
- [DeepSeek Search / Fetch](https://api-docs.deepseek.com/guides/search/index.html)、[Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)。

This product uses the TMDB API but is not endorsed or certified by TMDB.
设置页的 TMDB 标志取自其官方批准的 [署名资源页面](https://www.themoviedb.org/about/logos-attribution)。

## 验证

```powershell
python -X utf8 -m unittest discover -s poster_downloader/tests -p 'test_*.py' -v
python -X utf8 poster_downloader/tests/browser_smoke.py
python -X utf8 poster_downloader/tests/browser_curation.py
```

浏览器检查使用 Playwright；`browser_curation.py` 通过 `POSTER_TEST_BROWSER` 指定实际浏览器程序路径，截图默认保存到仓库 `outputs/poster_downloader_evidence`。联网验收必须有真实数据源凭据；离线测试不代替实际来源下载验证。

## 简体中文核查

中文保留前增加实际图片字形检查，避免 OCR 将繁体规范化成简体后误判。繁体、混排、只有共用字无法判定及字形无法看清均排除，不改变海报上的原始文字。详情记录字形证据与理由。

“补找简体中文”重新查询来源标注中文的海报，并复用已有的原始语言版作为回退；这是指定来源和图片范围内的补找，不代表全网穷尽。每部仍最多两张，电影文件夹中直接放图片。

- 下载核查顺序：先检查来源中文、没有语言标注及来源标记 `00` 的图片；确认有简体后不再为凑两张遍历其他语言，必要时检查原始语言版。来源标记仅界定本轮核查范围，是否保留仍由实际 OCR、字形及构图决定。其他来源语言记录为未核查，不称为已验证排除，也不承诺全网没有简体版。
