'use strict';
const fs=require('node:fs');
const path=require('node:path');

function inside(root,location) {
  const relative=path.relative(root,location);
  return relative!== '..' && !relative.startsWith('..'+path.sep) && !path.isAbsolute(relative);
}

function existingInside(root,location) {
  return inside(fs.realpathSync.native(root),fs.realpathSync.native(location));
}

function resolveLayout(app) {
  const sourceRoot=path.resolve(__dirname,'..');
  const config=JSON.parse(fs.readFileSync(path.join(sourceRoot,'desktop-layout.json'),'utf8'));
  let workspace=app.isPackaged?path.resolve(path.dirname(process.execPath),config.workspaceRelativeToExecutable):sourceRoot;
  if(process.env.POSTER_DESKTOP_SMOKE_ROOT) {
    const testRoot=path.resolve(process.env.POSTER_DESKTOP_SMOKE_ROOT);
    if(!inside(workspace,testRoot))throw new Error('桌面测试数据必须位于当前工作区');
    workspace=testRoot;
  }
  fs.mkdirSync(workspace,{recursive:true});
  const data=path.join(workspace,'海报下载');
  const desktopData=path.join(data,'electron');
  const folders={userData:path.join(desktopData,'profile'),sessionData:path.join(desktopData,'session'),
    crashDumps:path.join(desktopData,'crashes'),logs:path.join(desktopData,'logs'),temp:path.join(workspace,'outputs','electron-temp')};
  for(const folder of Object.values(folders))fs.mkdirSync(folder,{recursive:true});
  return {workspace,data,desktopData,folders,
    python:app.isPackaged?path.join(process.resourcesPath,config.pythonRelativeToResources,'python.exe'):path.join(sourceRoot,'runtime','python.exe'),
    backend:app.isPackaged?path.join(process.resourcesPath,config.backendRelativeToResources):sourceRoot};
}

module.exports={inside,existingInside,resolveLayout};
