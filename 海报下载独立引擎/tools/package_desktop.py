"""Assemble the Windows desktop folder without copying personal credentials."""
import json
import shutil
from pathlib import Path


root=Path(__file__).resolve().parents[1]
dist=(root/'桌面版').resolve()
if not dist.is_relative_to(root) or dist==root:raise RuntimeError('打包目标超出本项目')
electron=root/'node_modules'/'electron'/'dist'
if not (electron/'electron.exe').is_file():raise RuntimeError('Electron Windows 运行时尚未准备好')
pkg=json.loads((root/'package.json').read_text(encoding='utf-8'))
shutil.copytree(electron,dist,dirs_exist_ok=True)
(dist/'electron.exe').replace(dist/'海报拾光.exe')
app=dist/'resources'/'app';(app/'desktop').mkdir(parents=True,exist_ok=True)
for name in ('main.cjs','preload.cjs','paths.cjs'):shutil.copy2(root/'desktop'/name,app/'desktop'/name)
shutil.copy2(root/'desktop-layout.json',app/'desktop-layout.json')
(app/'package.json').write_text(json.dumps({key:pkg[key] for key in ('name','productName','version','description','main')},ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copytree(root/'poster_downloader',dist/'resources'/'backend'/'poster_downloader',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','tests'))
python=dist/'resources'/'python'
shutil.copytree(root/'runtime',python,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
(python/'python312._pth').write_text('.\nLib\nDLLs\nLib\\site-packages\n../backend\n',encoding='utf-8')
(dist/'使用说明.txt').write_text('海报拾光 Electron 桌面版 2.0\n\n双击“海报拾光.exe”，无需另装 Python 或 Node.js。\n本文件夹必须保留在“海报下载独立引擎”目录内。\n片单、凭据和海报沿用上一级“海报下载”目录，关闭应用暂停任务。\n若旧版服务仍在运行，桌面版兼容连接它，不重复运行下载工作线程。\n不要单独移动本文件夹；整体迁移也需要同步修正资料库中的绝对路径。\n',encoding='utf-8')
report={'version':pkg['version'],'electron':pkg['devDependencies']['electron'],'executable':str(dist/'海报拾光.exe'),'workspace':str(root),'bundledPython':True,'bundledBackend':True,'credentialsIncluded':False}
(root/'outputs'/'electron-build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
