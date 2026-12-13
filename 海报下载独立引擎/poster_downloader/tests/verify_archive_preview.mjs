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
const out = path.resolve(root, process.argv[3] || 'outputs/preview-motion/current');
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
  await page.locator('.rhine-item.is-selected').waitFor({timeout:30000}).catch(async e=>{ console.log(errors, (await page.locator('body').innerText()).slice(0,160)); throw e; }); await page.waitForTimeout(700);
  const cdp=await page.context().newCDPSession(page);
  await cdp.send('Emulation.setDeviceMetricsOverride',{width:1447,height:819,deviceScaleFactor:1.75,mobile:false});
  await page.locator('.rhine-filters button[data-col-key="tv"]').click();
  await page.waitForTimeout(750);
  for(let n=0;n<12;n++) await page.keyboard.press('ArrowDown');
  await page.waitForTimeout(2300);
  const title=await page.locator('.rhine-item.is-selected').getAttribute('aria-label');
  console.log(title);
  const frames=path.join(out,'frames'); fs.mkdirSync(frames,{recursive:true});
  const captured=[];
  cdp.on('Page.screencastFrame',event=>{
    const file=`${String(captured.length).padStart(4,'0')}.jpg`;
    fs.writeFileSync(path.join(frames,file),Buffer.from(event.data,'base64'));
    captured.push({file,timestamp:event.metadata.timestamp});
    cdp.send('Page.screencastFrameAck',{sessionId:event.sessionId}).catch(()=>{});
  });
  await cdp.send('Page.startScreencast',{format:'jpeg',quality:72,maxWidth:960,maxHeight:600,everyNthFrame:1});
  await page.waitForTimeout(800);
  await page.evaluate(()=>{
    const rows=[];
    const sample=()=>{
      const stage=document.querySelector('#rhine-terminal');
      const face=document.querySelector('.rhine-vault-case.is-selected .rhine-v-spine');
      const hero=document.querySelector('.rhine-item .rhine-face-front');
      const angle = new DOMMatrix(rhine.dom.world.style.transform);
      const yaw = Math.atan2(angle.m31,angle.m11)*180/Math.PI;
      const bounds = hero.getBoundingClientRect();
      const lift = new DOMMatrix(face.parentElement.style.transform).m42;
      rows.push([performance.now(),Number(stage.style.getPropertyValue('--rhine-detail-progress')),Number(face?.style.opacity),Number(hero.style.opacity),getComputedStyle(face,'::after').backgroundColor,rhine.detailMix,yaw,lift,bounds.left,bounds.right]);
      if(rows.length<900)requestAnimationFrame(sample);
    };
    sample(); window.motionRows=rows;
  });
  const spine=await page.locator('.rhine-vault-case.is-selected .rhine-v-spine').boundingBox();
  await page.mouse.click(spine.x+spine.width/2,spine.y+spine.height*.12);
  await page.locator('.rhine-item.is-expanded').waitFor({timeout:4000});
  await page.waitForTimeout(2100);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(1800);
  await cdp.send('Page.stopScreencast');
  const rows=await page.evaluate(()=>window.motionRows);
  const tint=new Set(rows.map(r=>r[4])).size;
  const minCoverage=Math.min(...rows.map(r=>r[2]+r[3]));
  // Measure the rendered image, including blank compositor frames invisible to DOM probes.
  const pixels=await page.evaluate(async files=>{
    const canvas=document.createElement('canvas');
    canvas.width=96;canvas.height=54;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    const levels=[];
    for(const file of files){
      const bytes=Uint8Array.from(atob(file),c=>c.charCodeAt(0));
      const image=await createImageBitmap(new Blob([bytes],{type:'image/jpeg'}));

      ctx.drawImage(image,0,0,96,54); image.close();
      const data=ctx.getImageData(22,14,16,28).data;
      let sum=0;
      for(let i=0;i<data.length;i+=4)sum+=(data[i]+data[i+1]+data[i+2])/3;
      levels.push(Math.round(sum*4/data.length));
    }
    return levels;
  },captured.map(frame=>fs.readFileSync(path.join(frames,frame.file)).toString('base64')));
  const reversals=pixels.filter((level,i)=>i>=3 && i+3<pixels.length &&
    level-Math.max(Math.min(...pixels.slice(i-3,i)),Math.min(...pixels.slice(i+1,i+4)))>55);
  const start=rows.find(r=>r[5]===0);
  const raised=rows.find(r=>r[5]>.21 && r[5]<.3);
  const front=rows.find(r=>r[5]===1);
  const turning=rows.filter(r=>r[5]>.45 && r[5]<.94);
  const result={title,tint,minCoverage,errors,count:captured.length,reversals,
    startYaw:start?.[6],raisedYaw:raised?.[6],frontYaw:front?.[6],
    rise:start?.[7]-raised?.[7],turnFrames:turning.length,
    minLeft:Math.min(...turning.map(r=>r[8]))};
  console.log(result);
  fs.writeFileSync(path.join(out,'preview.json'),JSON.stringify({result,rows,captured,pixels},null,2));
  assert.ok(rows.some(r=>r[1]===1)&&rows.at(-1)[1]===0);
  assert.ok(captured.length>15);
  assert.ok(result.rise>16 && Math.abs(result.raisedYaw-result.startYaw)<4,'extract before orbiting');
  assert.ok(result.frontYaw < -70 && result.turnFrames>8,'rack should orbit to inspection view');
  assert.ok(result.minLeft>=0,'poster must remain in the viewport throughout the turn');
  assert.ok(Math.abs(rows.at(-1)[6]-result.startYaw)<5,'rack must turn back');
  assert.deepEqual(errors,[]);
  assert.deepEqual(reversals,[],'preview flashed bright between darker frames');
  assert.equal(tint,1,'opening must not repaint the background of every case');
  assert.ok(minCoverage>=.98,'sleeve and preview must crossfade without a gap');
} finally {if(desktop)await desktop.close();if(browser)await browser.close();server.kill();}



