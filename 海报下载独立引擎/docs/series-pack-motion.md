# 剧集卡包与浮窗交互（最终方案）

## 使用的技能

用户指定：SPT UI interaction skills。实际读取入口：
https://github.com/aixinxino/spt-ui-interaction-skills/blob/main/spt-project-interaction-design/SKILL.md

按需读取主题 02 浮层、04 展开组件、07 下拉选单、26 连续布局。参考副本在 `outputs/interaction-skill-reference`，没有全局安装技能或新增依赖。

## 当前实现

- 筛选控件固定在工具栏，统计文字单独占一行；切换全部、电影、剧集时控件位置不受统计长度影响。
- 卡包展开后在原网格中连续排列，不再将整个卡包设为跨满一行。原卡位由可翻转的封面卡牌承接，前面的卡包不移动，后续季度按升序插入。
- 封面只显示一次，右侧半透明“〈”按钮收起；单张卡仍以片名作背面，两张图可翻转。
- 移除筛选重绘时的整页入场运动及悬停卡片上移，避免操作目标漂移。
- 卡包用 300ms FLIP 位移，浮窗用触发按钮实际位置作为 transform-origin，300ms、cubic-bezier(.22,1,.36,1)，两个方向均有过渡。
- 菜单反向操作从当前可见状态接续，支持方向键、Home、End、Esc、外部点击及窄屏边界翻转。详情保留原生模态语义，关闭后焦点回到原按钮。
- 减少动态效果时保留完整功能。仅修改界面展示，不更改海报、任务或筛选结果。

## 实际验证

- `node poster_downloader/tests/verify_ui_ux.mjs`：通过，控制台错误 0。
- `poster_downloader/tests/browser_stable_library.py`：真实资料库只读检查通过。三个筛选状态的控件坐标完全相同；第二个卡包与展开后封面坐标均为 (416,279.5)，前方卡包未移动。封面翻转、单份整剧封面、收起归位、弹窗焦点、菜单键盘和连续切换、390px 窄屏均通过。
- 浮窗开、关及菜单开合实测时长均为 300ms，贝塞尔曲线及按钮锚点已读取确认。
- `poster_downloader/tests/browser_series_motion.py`：正常动画、中途连续触发、收起、滚动位置、减少动态效果对照通过；恢复瞬间展开的对照行为不能通过动效检查。
- `npm run test:desktop`：Electron 隔离数据测试通过，控制台错误 0。
- 测试前后真实任务、条目和图片记录相同，后台关闭时使用不运行工作线程且拒绝写请求的临时只读界面；没有恢复暂停下载。

## 交付证据

- `outputs/poster_downloader_evidence/stable-library-verification.json`
- `outputs/poster_downloader_evidence/stable-library-second-expanded.png`
- `outputs/poster_downloader_evidence/stable-library-interaction.webm`
- `outputs/poster_downloader_evidence/stable-library-mobile.png`

最新静态资源已同步至桌面版。实际验证平台为 Windows 上的 Chrome 和 Electron；未执行手机真机及硬件帧率测量。
