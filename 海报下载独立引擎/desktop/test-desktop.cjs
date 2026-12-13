'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const http=require('node:http');
const {spawn,spawnSync}=require('node:child_process');
const {once}=require('node:events');
const {_electron}=require('playwright-core');
const root=path.resolve(__dirname,'..');
const testRoot=path.join(root,'outputs','electron-smoke-'+Date.now());
fs.mkdirSync(testRoot,{recursive:true});
const fixture=http.createServer((request,response)=>{
  const file=({'/3.png':'3.png','/4.png':'4.png'})[request.url];
  if(!file){response.writeHead(404);response.end();return;}
  response.setHeader('Content-Type','image/png');response.end(fs.readFileSync(path.join(testRoot,file)));
});
const timeout=milliseconds=>new Promise(resolve=>setTimeout(resolve,milliseconds));
async function eventually(check,milliseconds=10000) {
  const end=Date.now()+milliseconds;
  while(Date.now()<end){if(await check())return;await timeout(100);}
  throw new Error('桌面状态未在时限内更新');
}

async function run() {
  fixture.listen(0,'127.0.0.1');await once(fixture,'listening');
  const port=fixture.address().port;
  const prepare=spawnSync(path.join(root,'runtime','python.exe'),['-B','-X','utf8',path.join(root,'tools','prepare_desktop_test.py'),testRoot,`http://127.0.0.1:${port}`],{encoding:'utf8',cwd:root});
  assert.equal(prepare.status,0,prepare.stderr);
  const prepared=JSON.parse(prepare.stdout.trim());
  const executable=path.join(root,'桌面版','海报拾光.exe');
  const env={...process.env,POSTER_DESKTOP_SMOKE_ROOT:testRoot};delete env.ELECTRON_RUN_AS_NODE;
  let desktop;
  const failures=[];
  try {
    desktop=await _electron.launch({executablePath:executable,env,timeout:40000});
    let page=await desktop.firstWindow();page.on('pageerror',e=>failures.push(String(e)));page.on('console',m=>{if(m.type()==='error')failures.push(m.text());});
    await page.locator('.review-queue .match-ticket').waitFor();
    assert.match(await page.locator('.brand em').innerText(),/桌面版 2\.0\.0/);
    assert.equal(await page.evaluate(()=>typeof window.require),'undefined');
    assert.equal(await page.evaluate(()=>typeof window.process),'undefined');
    const info=await page.evaluate(()=>window.posterDesktop.getInfo());
    assert.equal(info.mode,'owned');assert.equal(info.workspace,testRoot);
    const preferences=await desktop.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows()[0].webContents.getLastWebPreferences());
    assert.equal(preferences.sandbox,true);assert.equal(preferences.contextIsolation,true);assert.equal(preferences.nodeIntegration,false);
    const paths=await desktop.evaluate(({app})=>Object.fromEntries(['userData','sessionData','crashDumps','logs','temp'].map(name=>[name,app.getPath(name)])));
    for(const folder of Object.values(paths))assert.ok(folder.startsWith(testRoot+path.sep),folder);
    await page.locator('.match-image img').evaluate(image=>image.decode());
    await page.screenshot({path:path.join(root,'outputs','poster_downloader_evidence','electron-packaged-cards.png')});
    await page.getByRole('button',{name:'不是这个',exact:true}).click();
    await eventually(async()=> (await page.locator('.match-ticket').innerText()).includes('2021-01-01'));
    await page.reload();await page.getByText('2021-01-01',{exact:true}).waitFor();
    const backendPid=info.backendPid;
    const second=spawn(executable,[],{env,windowsHide:true,stdio:'ignore'});
    const secondExit=await Promise.race([once(second,'exit').then(([code])=>code),timeout(10000).then(()=>{throw new Error('重复打开未退出第二实例');})]);
    assert.equal(secondExit,0);
    assert.equal((await page.evaluate(()=>window.posterDesktop.getInfo())).backendPid,backendPid);
    const selected=path.join(testRoot,'原生目录选择');fs.mkdirSync(selected);
    await desktop.evaluate(({dialog},folder)=>{dialog.showOpenDialog=async()=>({canceled:false,filePaths:[folder]});},selected);
    await page.getByRole('button',{name:'软件设置',exact:true}).click();
    await page.getByRole('button',{name:'选择文件夹',exact:true}).click();
    assert.equal(await page.locator('#output_dir').inputValue(),selected);
    await desktop.evaluate(({dialog},folder)=>{dialog.showOpenDialog=async()=>({canceled:false,filePaths:[folder]});},root);
    await page.getByRole('button',{name:'选择文件夹',exact:true}).click();
    await page.getByRole('status').filter({hasText:'请选择海报下载独立引擎工作区内的文件夹'}).waitFor();
    assert.equal(await page.locator('#output_dir').inputValue(),selected);
    await page.screenshot({path:path.join(root,'outputs','poster_downloader_evidence','electron-packaged-settings.png')});
    await page.getByRole('button',{name:'海报库',exact:true}).click();
    await page.locator('.series-pack > summary').click();
    const s1=page.locator('.flip-poster[data-work-key="TMDB:tv:99"][data-season="1"]');
    await s1.waitFor();
    assert.equal(await s1.locator('.flip-badge').innerText(),'1 / 2');
    await s1.locator('.flip-trigger').click();
    assert.equal(await s1.locator('.flip-badge').innerText(),'2 / 2');
    assert.equal(await s1.getByRole('button',{name:'原图',exact:true}).getAttribute('data-id'),'tv-s1-b');
    const s2=page.locator('.flip-poster[data-work-key="TMDB:tv:99"][data-season="2"]');
    await s2.locator('.flip-trigger').click();
    assert.equal(await s2.locator('.flip-season').innerText(),'第 2 季');
    await page.screenshot({path:path.join(root,'outputs','poster_downloader_evidence','electron-packaged-tv-flip.png')});
    await desktop.close();desktop=null;
    const instanceFile=path.join(testRoot,'海报下载','backend-instance.json');
    await eventually(async()=>JSON.parse(fs.readFileSync(instanceFile,'utf8')).active===false);
    let alive=false;try{process.kill(backendPid,0);alive=true;}catch{}
    assert.equal(alive,false,'关闭窗口后后台进程仍在运行');
    desktop=await _electron.launch({executablePath:executable,env,timeout:40000});
    page=await desktop.firstWindow();await page.getByText('2021-01-01',{exact:true}).waitFor();
    assert.equal((await page.locator('.match-ticket').count()),1);
    await desktop.close();desktop=null;
    const result={result:'passed',packagedExecutable:executable,electron:require('electron/package.json').version,
      packagedBackendStarted:true,rendererIsolated:true,allAppDataInsideWorkspace:true,singleInstance:true,
      nativeFolderBridge:true,outsideFolderRejected:true,rejectionSurvivesAppRestart:true,backendStoppedWithApp:true,
      realDownloadsTested:false,consoleErrors:failures,fixtureRoot:testRoot};
    assert.deepEqual(failures,[]);
    fs.writeFileSync(path.join(root,'outputs','poster_downloader_evidence','electron-desktop-verification.json'),JSON.stringify(result,null,2));
    console.log(JSON.stringify(result,null,2));
  } finally {
    if(desktop)await desktop.close().catch(()=>{});
    fixture.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;fixture.close();});
