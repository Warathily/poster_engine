import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium, _electron } = require('playwright-core');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const assets = path.resolve(root, process.argv[2] || 'poster_downloader/static');
const out = path.resolve(root, process.argv[3] || 'outputs/archive-stability/flicker');
assert.ok(assets.startsWith(root + path.sep) && out.startsWith(path.join(root,'outputs') + path.sep));
fs.mkdirSync(out,{recursive:true});
const temp = path.join(out,'runtime'); fs.mkdirSync(temp,{recursive:true});
const env = {...process.env,POSTER_WORKSPACE_ROOT:root,TEMP:temp,TMP:temp}; delete env.ELECTRON_RUN_AS_NODE;
const python = `
import json
from pathlib import Path
from http.server import ThreadingHTTPServer
from poster_downloader.core import Store
from poster_downloader.engine import Engine
import poster_downloader.server as module
module.STATIC=Path(${JSON.stringify(assets)})
engine=Engine(Store(Path(${JSON.stringify(path.join(root,'海报下载'))})),start_worker=False)
server=ThreadingHTTPServer(('127.0.0.1',0),module.make_handler(engine))
print(json.dumps({'port':server.server_port}),flush=True)
server.serve_forever()
`;
const server=spawn(path.join(root,'runtime/python.exe'),['-B','-X','utf8','-c',python],{cwd:root,env,windowsHide:true,stdio:['ignore','pipe','pipe']});
let browser, desktop, stderr=''; server.stderr.on('data',d=>stderr+=d);
try {
  const port=await new Promise((resolve,reject)=>{
    let text=''; const timer=setTimeout(()=>reject(Error(stderr||'后台启动超时')),15000);
    server.once('error',reject);
    server.stdout.on('data',d=>{text+=d;if(text.includes('\n')){clearTimeout(timer);resolve(JSON.parse(text.split('\n')[0]).port);}});
  });
  let page, electronVersion=null;
  if(process.argv[4]==='electron') {
    const entry=path.join(out,'electron-review.cjs');
    fs.writeFileSync(entry,`
const {app,BrowserWindow}=require('electron');
const fs=require('node:fs'),path=require('node:path');
const base=${JSON.stringify(temp)};
for(const name of ['userData','sessionData','temp','crashDumps']) {const dir=path.join(base,name);fs.mkdirSync(dir,{recursive:true});app.setPath(name,dir);}
app.setAppLogsPath(path.join(base,'logs'));
app.whenReady().then(()=>{const win=new BrowserWindow({width:1440,height:860,show:false,webPreferences:{sandbox:true,contextIsolation:true,nodeIntegration:false,backgroundThrottling:false}});win.loadURL(${JSON.stringify(`http://127.0.0.1:${port}/#archive`)});});
app.on('window-all-closed',()=>app.quit());
`);
    desktop=await _electron.launch({executablePath:require('electron'),args:[entry],env,timeout:30000});
    page=await desktop.firstWindow();
    electronVersion=await desktop.evaluate(()=>process.versions.electron);
  } else {
    browser=await chromium.launch({executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',headless:true,env});
    page=await browser.newPage({viewport:{width:1440,height:820}});
    await page.goto(`http://127.0.0.1:${port}/#archive`);
  }
  const errors=[]; page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  await page.locator('.rhine-item.is-selected').waitFor(); await page.waitForTimeout(700);
  await page.evaluate(()=>{
    const changes=[];
    const observer=new MutationObserver(rows=>{
      for(const row of rows){const img=row.target;
        if(!img.matches('.rhine-item .rhine-art img'))continue;
        const item=img.closest('.rhine-item'),face=img.closest('.rhine-face'),bounds=item.getBoundingClientRect();
        const opacity=Number(getComputedStyle(face).opacity);
        if(getComputedStyle(item).display!=='none' && bounds.right>0 && bounds.left<innerWidth && bounds.bottom>0 && bounds.top<innerHeight && opacity>.05)
          changes.push({source:img.getAttribute('src'),opacity,row:item.dataset.slotIdx});
      }
    });
    observer.observe(document.getElementById('rhine-deck'),{subtree:true,attributes:true,attributeFilter:['src']});
    window.__posterSwapReview={changes,observer};
  });
  const cdp=await page.context().newCDPSession(page);
  const frames=path.join(out,'frames'); fs.mkdirSync(frames,{recursive:true});
  const captured=[];
  cdp.on('Page.screencastFrame',event=>{
    const file=`${String(captured.length).padStart(4,'0')}.jpg`;
    fs.writeFileSync(path.join(frames,file),Buffer.from(event.data,'base64'));
    captured.push({file,timestamp:event.metadata.timestamp});
    cdp.send('Page.screencastFrameAck',{sessionId:event.sessionId}).catch(()=>{});
  });
  await cdp.send('Page.startScreencast',{format:'jpeg',quality:72,maxWidth:960,maxHeight:600,everyNthFrame:1});
  for(let n=0;n<14;n++){await page.keyboard.press('ArrowDown');await page.waitForTimeout(95);}
  await page.waitForTimeout(650);
  const swaps=await page.evaluate(()=>{const review=window.__posterSwapReview;review.observer.disconnect();return review.changes;});
  const visibleSelection=await page.evaluate(()=>[...document.querySelectorAll('.rhine-item.is-selected, .rhine-vault-case.is-selected')].some(el=>{
    const face=el.querySelector('.rhine-face-front, .rhine-v-side'),img=face?.querySelector('img');
    return face && Number(getComputedStyle(face).opacity)>.5 && getComputedStyle(el).display!=='none' && img?.complete && img.naturalWidth>0;
  }));
  await page.screenshot({path:path.join(out,'selected-posters.png')});
  await page.reload();await page.locator('.rhine-item.is-selected').waitFor();
  await page.emulateMedia({reducedMotion:'reduce'});await page.waitForTimeout(100);
  await page.mouse.move(1100,250);await page.mouse.down();
  // Move along the projected depth track to straddle the same LOD boundary.
  const lane = await page.evaluate(() => {
    const x = rhine.dragMap(1,0), y = rhine.dragMap(0,1);
    const det = x.row*y.lane - y.row*x.lane;
    return {dx:-y.row/det, dy:x.row/det};
  });
  await page.mouse.move(1100+lane.dx*2.49,250+lane.dy*2.49,{steps:32});await page.waitForTimeout(180);
  await page.screenshot({path:path.join(out,'lod-before.png')});
  await page.mouse.move(1100+lane.dx*2.51,250+lane.dy*2.51);await page.waitForTimeout(180);
  const entering=await page.evaluate(()=>[...document.querySelectorAll('.rhine-vault-case[data-lane-idx="5"]')]
    .filter(el=>getComputedStyle(el).display!=='none').map(el=>({row:el.dataset.slotIdx,parentOpacity:Number(getComputedStyle(el).opacity),faceOpacity:Number(getComputedStyle(el.querySelector('.rhine-v-spine')).opacity)})));
  await page.screenshot({path:path.join(out,'lod-after.png')});
  await page.mouse.up();
  await cdp.send('Page.stopScreencast');
  const viewport=await page.evaluate(()=>({width:innerWidth,height:innerHeight,dpr:devicePixelRatio}));
  const result={ok:visibleSelection && swaps.length===0 && entering.length>0 && entering.every(cell=>cell.faceOpacity<.03&&cell.parentOpacity===1)&&errors.length===0,
    electronVersion,viewport,visibleSelection,visibleImageRebinds:swaps,enteringFaces:entering,frameCount:captured.length,errors};
  fs.writeFileSync(path.join(out,'frames.json'),JSON.stringify(captured,null,2));
  fs.writeFileSync(path.join(out,'flicker-verification.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify({ok:result.ok,electronVersion,visibleImageRebinds:swaps.length,lodFaces:entering.length,maxEnteringOpacity:Math.max(...entering.map(c=>c.faceOpacity)),frameCount:captured.length,errors}));
  assert.equal(visibleSelection,true,'选中作品的海报必须实际显示，不能靠隐藏全部展示盒通过频闪检查');
  assert.equal(swaps.length,0,'可见盒子不应在原位置直接换成另一张海报；总览应选中原盒，详情应在隐藏时完成换图');
  assert.ok(entering.length>0,'横向拖动必须进入下一排盒子');
  assert.ok(entering.every(cell=>cell.faceOpacity<.03),'远景切换为近景时必须从透明面连续进入，不能瞬间换材质');
  assert.ok(entering.every(cell=>cell.parentOpacity===1),'不应对整个3D盒子设置透明度，以免压平其立体结构');
  assert.deepEqual(errors,[]);
} finally {if(desktop)await desktop.close();if(browser)await browser.close();server.kill();}
