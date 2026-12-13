'use strict';
const {app,BrowserWindow,Menu,dialog,ipcMain,shell,screen,session}=require('electron');
const fs=require('node:fs');
const path=require('node:path');
const {spawn}=require('node:child_process');
const {randomBytes}=require('node:crypto');
const {resolveLayout,existingInside}=require('./paths.cjs');

app.setName('海报拾光');
app.setAppUserModelId('cn.posterharbor.desktop');
const layout=resolveLayout(app);
for(const [name,folder] of Object.entries(layout.folders))app.setPath(name,folder);
app.setAppLogsPath(layout.folders.logs);
process.env.TEMP=layout.folders.temp;process.env.TMP=layout.folders.temp;
app.commandLine.appendSwitch('disk-cache-dir',path.join(layout.folders.sessionData,'Cache'));
const logFile=path.join(layout.folders.logs,'desktop.log');
function log(event,details={}) {fs.appendFileSync(logFile,JSON.stringify({time:new Date().toISOString(),event,...details})+'\n');}

let mainWindow=null,ownedChild=null,backend=null,stopping=false;
const owner=randomBytes(32).toString('hex');
const stateFile=path.join(layout.desktopData,'window.json');
fs.mkdirSync(layout.desktopData,{recursive:true});

async function legacyServiceRunning() {
  if(process.env.POSTER_DESKTOP_SMOKE_ROOT)return null;
  try {
    const response=await fetch('http://127.0.0.1:7879/api/bootstrap',{signal:AbortSignal.timeout(900)});
    const data=await response.json();
    return data.app_id==='poster-harbor' && existingInside(layout.workspace,data.settings.data_dir)?'http://127.0.0.1:7879':null;
  } catch {return null;}
}

async function startBackend() {
  const legacy=await legacyServiceRunning();
  const env={...process.env,POSTER_WORKSPACE_ROOT:layout.workspace,POSTER_DESKTOP_OWNER:owner,
    TEMP:layout.folders.temp,TMP:layout.folders.temp,PYTHONHOME:'',PYTHONPATH:'',PYTHONDONTWRITEBYTECODE:'1'};
  delete env.ELECTRON_RUN_AS_NODE;
  if(legacy)env.POSTER_LEGACY_BACKEND=legacy;
  else delete env.POSTER_LEGACY_BACKEND;
  const child=spawn(layout.python,['-I','-B','-X','utf8','-m','poster_downloader.server','--desktop','--no-browser','--port','0','--data-dir',layout.data],
    {cwd:layout.backend,env,windowsHide:true,stdio:['ignore','pipe','pipe']});
  ownedChild=child;
  child.stdout.setEncoding('utf8');
  log('backend-spawned',{pid:child.pid});
  child.stderr.on('data',data=>log('backend-stderr',{bytes:data.length}));
  child.on('exit',(code,signal)=>{
    log('backend-exited',{code,signal});
    if(backend && !stopping && mainWindow && !mainWindow.isDestroyed()) {
      dialog.showErrorBox('后台已停止','海报后台意外退出。请重新打开应用，未完成任务会从已保存状态恢复。');app.quit();
    }
  });
  const ready=await new Promise((resolve,reject)=>{
    let buffer='';
    const timer=setTimeout(()=>reject(new Error('海报后台启动超时，请查看桌面日志。')),25000);
    child.once('error',error=>{clearTimeout(timer);reject(error);});
    child.once('exit',code=>{clearTimeout(timer);reject(new Error(`海报后台未启动（退出码 ${code}）。请先关闭其他使用同一数据目录的服务。`));});
    child.stdout.on('data',chunk=>{
      buffer+=chunk.toString('utf8');
      let at;
      while((at=buffer.indexOf('\n'))!==-1) {
        const line=buffer.slice(0,at).trim();buffer=buffer.slice(at+1);
        try {
          const data=JSON.parse(line);
          if(data.event==='poster-backend-ready' && data.protocol===1 && Number.isInteger(data.port) && data.port>0 && data.port<65536 && data.pid===child.pid) {
            clearTimeout(timer);resolve(data);
          }
        } catch {}
      }
    });
  });
  const origin=`http://127.0.0.1:${ready.port}`;
  const response=await fetch(origin+'/api/bootstrap',{signal:AbortSignal.timeout(5000)});
  const boot=await response.json();
  if(boot.app_id!=='poster-harbor' || !boot.features.includes('desktop-backend-v1') || fs.realpathSync.native(boot.settings.data_dir)!==fs.realpathSync.native(layout.data))
    throw new Error('后台启动信息与本应用的数据目录不一致');
  backend={origin,token:boot.token,pid:ready.pid,mode:ready.mode};
  log('backend-ready',{port:ready.port,pid:ready.pid,mode:ready.mode});
  return backend;
}

function waitForExit(child,milliseconds) {
  if(!child || child.exitCode!==null || child.signalCode!==null)return Promise.resolve(true);
  return new Promise(resolve=>{
    const timer=setTimeout(()=>{child.removeListener('exit',finished);resolve(false);},milliseconds);
    function finished(){clearTimeout(timer);resolve(true);}
    child.once('exit',finished);
  });
}

async function stopBackend() {
  if(!ownedChild)return;
  if(backend && ownedChild.exitCode===null) {
    try {await fetch(backend.origin+'/api/desktop/shutdown',{method:'POST',headers:{'Content-Type':'application/json','X-App-Token':backend.token,'X-Desktop-Owner':owner},body:'{}',signal:AbortSignal.timeout(1800)});} catch {}
  }
  if(!await waitForExit(ownedChild,5000)) {
    log('owned-backend-stop-timeout',{pid:ownedChild.pid});
    ownedChild.kill();await waitForExit(ownedChild,2000);
  }
}

function trustedSender(event) {
  try {return backend && new URL(event.senderFrame.url).origin===backend.origin;}catch{return false;}
}

function configureIPC() {
  ipcMain.handle('poster-desktop:info',event=>{
    if(!trustedSender(event))throw new Error('请求来源无效');
    return {version:app.getVersion(),workspace:layout.workspace,dataDirectory:layout.data,backendPid:backend.pid,mode:backend.mode};
  });
  ipcMain.handle('poster-desktop:choose-folder',async(event,current)=>{
    if(!trustedSender(event))throw new Error('请求来源无效');
    let defaultPath=layout.workspace;
    if(typeof current==='string' && fs.existsSync(current) && existingInside(layout.workspace,current))defaultPath=current;
    const result=await dialog.showOpenDialog(mainWindow,{title:'选择海报保存文件夹',defaultPath,properties:['openDirectory']});
    if(result.canceled || !result.filePaths.length)return null;
    const selected=fs.realpathSync.native(result.filePaths[0]);
    if(!existingInside(layout.workspace,selected))throw new Error('请选择海报下载独立引擎工作区内的文件夹');
    return selected;
  });
}

function openExternal(url) {
  try {const target=new URL(url);if(['https:','http:'].includes(target.protocol))shell.openExternal(target.href).catch(()=>{});}catch{}
}

function secureWindow(window) {
  window.webContents.setWindowOpenHandler(({url})=>{
    try {
      const target=new URL(url);
      if(target.origin===backend.origin && target.pathname.startsWith('/media/')) {
        const imageWindow=new BrowserWindow({width:1000,height:850,title:'海报原图',parent:mainWindow,autoHideMenuBar:true,webPreferences:{sandbox:true,contextIsolation:true,nodeIntegration:false}});
        secureWindow(imageWindow);imageWindow.loadURL(target.href);
      } else if(target.origin!==backend.origin)openExternal(url);
    }catch{}
    return {action:'deny'};
  });
  window.webContents.on('will-navigate',(event,url)=>{
    try {if(new URL(url).origin===backend.origin)return;}catch{}
    event.preventDefault();openExternal(url);
  });
  window.webContents.on('will-attach-webview',event=>event.preventDefault());
}

function createWindow() {
  let saved={};try {saved=JSON.parse(fs.readFileSync(stateFile,'utf8'));}catch{}
  const area=screen.getPrimaryDisplay().workArea;
  const bounds={width:Math.max(820,Math.min(Number(saved.width)||1400,area.width)),height:Math.max(620,Math.min(Number(saved.height)||1050,area.height))};
  if(Number.isFinite(saved.x) && Number.isFinite(saved.y) && screen.getAllDisplays().some(d=>saved.x<d.workArea.x+d.workArea.width && saved.y<d.workArea.y+d.workArea.height && saved.x+bounds.width>d.workArea.x && saved.y+bounds.height>d.workArea.y))Object.assign(bounds,{x:saved.x,y:saved.y});
  mainWindow=new BrowserWindow({...bounds,minWidth:820,minHeight:620,show:false,title:'海报拾光',backgroundColor:'#f1f3f6',
    webPreferences:{preload:path.join(__dirname,'preload.cjs'),sandbox:true,contextIsolation:true,nodeIntegration:false,webSecurity:true}});
  secureWindow(mainWindow);
  mainWindow.once('ready-to-show',()=>{mainWindow.show();if(saved.maximized)mainWindow.maximize();});
  mainWindow.on('close',saveWindowState);
  mainWindow.on('closed',()=>{mainWindow=null;if(!stopping)app.quit();});
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    {label:'海报拾光',submenu:[{label:'打开海报文件夹',click:()=>shell.openPath(path.join(layout.data,'海报'))},{label:'打开任务报告',click:()=>shell.openPath(path.join(layout.data,'任务报告'))},{type:'separator'},{label:'退出',role:'quit'}]},
    {label:'编辑',submenu:[{role:'undo',label:'撤销'},{role:'redo',label:'重做'},{type:'separator'},{role:'cut',label:'剪切'},{role:'copy',label:'复制'},{role:'paste',label:'粘贴'},{role:'selectAll',label:'全选'}]},
    {label:'查看',submenu:[{role:'reload',label:'刷新界面'},{role:'resetZoom',label:'实际大小'},{role:'zoomIn',label:'放大'},{role:'zoomOut',label:'缩小'},{role:'togglefullscreen',label:'全屏'}]}
  ]));
  mainWindow.loadURL(backend.origin+'/#tasks');
}

function saveWindowState() {
  if(!mainWindow || mainWindow.isDestroyed())return;
  const temp=stateFile+'.tmp';fs.writeFileSync(temp,JSON.stringify({...mainWindow.getNormalBounds(),maximized:mainWindow.isMaximized()}));fs.renameSync(temp,stateFile);
}

if(!app.requestSingleInstanceLock()) {
  app.exit(0);
} else {
  app.on('second-instance',()=>{if(mainWindow){if(mainWindow.isMinimized())mainWindow.restore();mainWindow.show();mainWindow.focus();}});
  app.on('before-quit',event=>{
    if(stopping)return;
    event.preventDefault();stopping=true;
    saveWindowState();
    for(const window of BrowserWindow.getAllWindows())if(!window.isDestroyed())window.destroy();
    stopBackend().finally(()=>{log('desktop-stopped');app.exit(0);});
  });
  app.on('window-all-closed',()=>{if(!stopping)app.quit();});
  app.whenReady().then(async()=>{
    session.defaultSession.setPermissionRequestHandler((_contents,_permission,callback)=>callback(false));
    session.defaultSession.on('will-download',(event,item)=>{
      try {
        const target=new URL(item.getURL());
        if(!backend || target.origin!==backend.origin || !target.pathname.startsWith('/api/reports/')){event.preventDefault();return;}
        const folder=path.join(layout.data,'导出报告');fs.mkdirSync(folder,{recursive:true});
        item.setSavePath(path.join(folder,`任务报告-${Date.now()}-${randomBytes(4).toString('hex')}.json`));
      }catch{event.preventDefault();}
    });
    try {await startBackend();configureIPC();createWindow();}
    catch(error){log('startup-failed',{message:error.message});dialog.showErrorBox('海报拾光未能启动',error.message);app.quit();}
  });
}
