# Electron 桌面版交付与验证

日期：2026-12-10。桌面版本 2.0.0，Electron 45.7.0，Windows x64。

## 交付入口

`G:/闪卡/海报下载独立引擎/桌面版/海报拾光.exe`，或上一级“启动桌面版.cmd”。原有“启动海报下载.cmd”默认打开桌面版，带参数时保留网页服务入口。

应用资源包括 Electron、自带 Python 与下载后台。资料库、凭据、图片不装入应用资源；继续使用 `海报下载`。未提供系统安装器，交付免安装目录。

## 运行方式

Electron 主进程负责窗口、菜单、目录对话框、报告下载路径与所属后台进程。后台使用本机随机端口，不要求用户打开浏览器。渲染窗口启用隔离和沙盒，不提供 Node.js 或任意文件读写能力。

没有旧服务时启动并管理自己的下载工作线程；已有 7879 浏览器服务时使用兼容连接，将任务创建、控制、设置与确认委托原工作线程，新增卡片预览及排除逻辑由桌面接口提供，不恢复或重复启动原工作线程。关闭桌面版暂停未完成任务，退出自己的后台接口，保留原有服务进程。

通过数据目录租约禁止重复后台；通过 Electron 单实例聚焦已打开窗口。窗口关闭先销毁渲染视图，再停止后台，避免退出时图片请求继续访问已关闭端口。

## 文件位置

- Electron 配置、缓存、窗口位置与日志：`海报下载/electron`。
- 当前电影海报：`海报下载/海报/作品目录/图片`，层级及两张上限保持适用。
- 导出报告：`海报下载/导出报告`；后台任务报告仍在 `海报下载/任务报告`。
- 桌面测试资料与截图：`outputs`。

## 验证结果

1. Python 34 项功能测试通过、0 失败，包含目录租约、所属后台退出、兼容工作线程、卡片排除与确认、简体语言筛选及目录回归。
2. 实际打包的 .exe 自动启动自带后台；渲染隔离、数据路径、单实例、原生目录选择桥接与越界拒绝通过。
3. 关闭后后台退出，重新打开后排除记录仍在。
4. 现有资料库正常加载：25 张当前海报、4 张待确认卡片。没有替用户选择版本，没有重复实际下载片单。
5. 旧版兼容模式与独立后台模式均已验证，控制台错误为0。

桌面测试的原生对话框返回值由测试控制，以验证桥接和路径边界；本轮没有重新调用外部图片/OCR接口批量下载真实片单。

## 证据

`outputs/poster_downloader_evidence/electron-desktop-verification.json`、`electron-real-library-verification.json`、`electron-real-library.png`、`electron-real-settings.png`、`electron-real-posters.png`。

## 实现依据

- [Electron app 路径与单实例](https://www.electronjs.org/docs/latest/api/app/)
- [Electron 窗口和沙盒](https://www.electronjs.org/docs/latest/api/browser-window/)
- [Electron 原生目录对话框](https://www.electronjs.org/docs/latest/api/dialog)

