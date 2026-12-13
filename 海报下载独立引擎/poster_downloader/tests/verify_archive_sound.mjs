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
const out = path.resolve(root, process.argv[3] || 'outputs/archive-sound/test');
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
  // Request compositor frames so the hidden Electron test window runs at display rate.
  const cdp=await page.context().newCDPSession(page);
  cdp.on('Page.screencastFrame',event=>{
    cdp.send('Page.screencastFrameAck',{sessionId:event.sessionId}).catch(()=>{});
  });
  await cdp.send('Page.startScreencast',{format:'jpeg',quality:50,maxWidth:480,maxHeight:300,everyNthFrame:1});
  const probe=await page.evaluate(()=>{
    const output=[];
    const original=archiveAudio.play;
    archiveAudio.play=function(type,pan){
      const c=this.start();
      if(c && c!==window.audioProbeContext){
        const analyser=c.createAnalyser();
        analyser.fftSize=8192;
        this.output.connect(analyser);
        window.audioProbeContext=c;
        window.sampleProbe=()=>{
          const samples=new Float32Array(analyser.fftSize);
          analyser.getFloatTimeDomainData(samples);
          return samples.reduce((max,v)=>Math.max(max,Math.abs(v)),0);
        };
      }
      original.call(this,type,pan);
      if(c){
        const row={type,peak:0};
        output.push(row);
        for(const ms of [45,90,140,190]) setTimeout(()=>{row.peak=Math.max(row.peak,window.sampleProbe());},ms);
      }
    };
    window.sounds=output;
    return rhine.activeSlot;
  });
  await page.locator('button[data-action="rhine-theme"]').click();
  await page.waitForTimeout(450);
  await page.locator('button[data-action="rhine-theme"]').click();
  await page.mouse.move(220,340);
  await page.waitForTimeout(3600);
  const measure=ms=>page.evaluate(ms=>new Promise(resolve=>{
    const start=performance.now(), samples=[];
    const cells=[-1,0,1,2].map(lane=>rhine.cellMap.get(lane+':1'));
    const frame=()=>{
      const y=cells.map(el=>new DOMMatrix(el.style.transform).m42);
      const far=rhine.dom.farCells.find(c=>c.lane===3 && c.row===1);
      if(far)y.push(far.paintY);
      samples.push({t:performance.now()-start,y,gain:rhine.idleGain});
      if(performance.now()-start<ms)requestAnimationFrame(frame);
      else resolve(samples);
    };frame();
  }),ms);
  const idle=await measure(1800);
  const moving=measure(1600);
  await page.mouse.wheel(0,100);
  const wave=await moving;
  const span=(frames,index)=>{
    const a=frames.map(f=>f.y[index]);
    return Math.max(...a)-Math.min(...a);
  };
  const ranges=frames=>frames[0].y.map((_,i)=>span(frames,i));
  const after=await page.evaluate(()=>rhine.target);
  await page.screenshot({path:path.join(out,'archive.png')});
  await page.locator('.rhine-callout-cta').click();
  await page.waitForTimeout(950);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(1050);
  await page.locator('.rhine-filters button[data-col-key="tv"]').click();
  await page.waitForTimeout(850);
  await page.locator('button[data-action="rhine-sound"]').click();
  await page.mouse.move(220,340);
  await page.mouse.wheel(0,-100);
  await page.waitForTimeout(500);
  const muted=await page.evaluate(()=>!archiveAudio.enabled&&!archiveAudio.context);
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.locator('button[data-action="rhine-sound"]').click();
  await page.keyboard.press('ArrowDown');
  await page.waitForTimeout(500);
  await cdp.send('Page.stopScreencast');
  const sounds=await page.evaluate(()=>window.sounds);
  const reduced=await page.evaluate(()=>({gain:rhine.idleGain,pulses:rhine.pulses.length}));
  const crestMs=ranges(wave).map((_,i)=>wave.reduce((best,row)=>row.y[i]<best.y[i]?row:best).t);
  const report={electronVersion,crestMs,probe,after,muted,sounds,idle:ranges(idle),wave:ranges(wave),reduced,errors};
  console.log(report);
  fs.writeFileSync(path.join(out,'test.json'),JSON.stringify({report,idle,wave},null,2));
  assert.equal(after,probe+1);
  assert.ok(muted);
  for(const type of ['ui-tick','tick','column','open','back'])
    assert.ok(sounds.some(v=>v.type===type&&v.peak>.0001),type+' silent');
  for(const i of [0,2,3])assert.ok(report.wave[i]>10,'missing ripple in neighboring lane '+i);
  assert.ok(crestMs[2]<crestMs[3] && crestMs[3]<crestMs[4], 'wave must travel toward distant lanes');
  assert.ok(report.idle.every(d=>d>.1));
  assert.equal(reduced.gain,0);
  assert.equal(reduced.pulses,0);
  assert.ok(wave.length>15);
  assert.deepEqual(errors,[]);
} finally {if(desktop)await desktop.close();if(browser)await browser.close();server.kill();}

