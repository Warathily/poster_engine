import fs from 'node:fs';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright-core');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const assets = path.resolve(root, process.argv[2] || 'poster_downloader/static');
const out = path.resolve(root, process.argv[3] || 'outputs/archive-drag-fix/grid-verification');
if (!assets.startsWith(root + path.sep) || !out.startsWith(path.join(root, 'outputs') + path.sep)) throw Error('诊断文件必须位于本项目内');
fs.mkdirSync(out, { recursive: true });
const temp = path.join(out, 'browser-temp');
fs.mkdirSync(temp, { recursive: true });
const env = { ...process.env, POSTER_WORKSPACE_ROOT: root, TEMP: temp, TMP: temp };
const python = `
import json
from pathlib import Path
from http.server import ThreadingHTTPServer
from poster_downloader.core import Store
from poster_downloader.engine import Engine
import poster_downloader.server as module
module.STATIC = Path(${JSON.stringify(assets)})
engine = Engine(Store(Path(${JSON.stringify(path.join(root, '海报下载'))})), start_worker=False)
server = ThreadingHTTPServer(('127.0.0.1', 0), module.make_handler(engine))
print(json.dumps({'port':server.server_port}), flush=True)
server.serve_forever()
`;

const server = spawn(path.join(root, 'runtime/python.exe'), ['-B', '-X', 'utf8', '-c', python], { cwd: root, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
let browser;
let stderr = '';
server.stderr.on('data', d => { stderr += d; });
try {
  const port = await new Promise((resolve, reject) => {
    let output = '';
    const timer = setTimeout(() => reject(Error('诊断后台启动超时：' + stderr)), 15000);
    server.once('error', reject);
    server.stdout.on('data', d => {
      output += d;
      if (output.includes('\n')) { clearTimeout(timer); resolve(JSON.parse(output.split('\n')[0]).port); }
    });
  });
  browser = await chromium.launch({ executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', headless: true, env });
  const browserCdp = await browser.newBrowserCDPSession();

  const context = await browser.newContext({ viewport: { width: 1440, height: 820 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  const report = { coverage: [], clicks: [], identity: null };
  const scan = async () => page.evaluate(() => {
    const lanes = {}, points = [], cells = [...document.querySelectorAll('.rhine-vault-case')].filter(el => getComputedStyle(el).display !== 'none');
    const physical = {};
    for (const cell of cells) physical[cell.dataset.laneIdx] = (physical[cell.dataset.laneIdx] || 0) + 1;
    for (let y = 120; y < innerHeight - 130; y += 14) for (let x = 32; x < innerWidth - 32; x += 14) {
      const cell = document.elementFromPoint(x, y)?.closest('.rhine-vault-case');
      if (!cell) continue;
      const lane = cell.dataset.laneIdx;
      if (!lanes[lane]) lanes[lane] = { x, y, lane: Number(lane), row: Number(cell.dataset.slotIdx), key: cell.dataset.cardKey, label: cell.getAttribute('aria-label') };
      points.push({x,y});
    }
    let rearHits = 0;
    for (const yf of [.16,.23]) for (const xf of [.2,.4,.6,.8]) {
      const x = innerWidth*xf, y = innerHeight*yf, hit = document.elementFromPoint(x,y);
      if (hit?.closest('.rhine-vault-case,.rhine-item')) rearHits++;
      else if (hit?.id === 'rhine-far-field') {
        const pixel = hit.getContext('2d').getImageData(Math.floor(x*hit.width/innerWidth),Math.floor(y*hit.height/innerHeight),1,1).data;
        if (pixel[3] > 180) rearHits++;
      }
    }
    return { lanes, rearHits, physical, points: points.length };
  });
  for (const size of [{width:1440,height:820},{width:2560,height:1440},{width:390,height:844}]) {
    await page.setViewportSize(size);
    await page.goto(`http://127.0.0.1:${port}/#archive`);
    await page.locator('.rhine-item.is-selected').waitFor();
    await page.waitForTimeout(800);
    const result = await scan();
    report.coverage.push({size,...result});
    fs.writeFileSync(path.join(out,'grid-verification.json'),JSON.stringify(report,null,2));
    await page.screenshot({path:path.join(out,`coverage-${size.width}.png`)});
    if (result.rearHits < 6) throw Error(`后方阵列未覆盖窗口 ${size.width}: ${result.rearHits}/8`);
  }
  await page.setViewportSize({width:1440,height:820});
  for (const depth of [-1,1]) {
    await page.reload();
    await page.locator('.rhine-item.is-selected').waitFor();
    await page.waitForTimeout(800);
    let result = await scan(), hit = result.lanes[depth];
    if (!hit) throw Error(`纵深 ${depth} 无可点击盒子: ${JSON.stringify(result)}`);
    await page.mouse.click(hit.x,hit.y);
    await page.waitForTimeout(800);
    const selected = await page.locator('.rhine-item.is-selected').evaluate(el=>({lane:Number(el.dataset.laneIdx),row:Number(el.dataset.slotIdx),key:el.dataset.cardKey}));
    if (selected.lane!==hit.lane || selected.row!==hit.row || selected.key!==hit.key) throw Error(`纵深点击未选中对应作品: ${JSON.stringify({hit,selected})}`);
    report.clicks.push({hit,selected});
    await page.screenshot({path:path.join(out,`clicked-depth-${depth}.png`)});
  }
  await page.reload();
  await page.locator('.rhine-item.is-selected').waitFor();
  await page.waitForTimeout(800);
  const farPoint = await page.evaluate(() => {
    const canvas = document.getElementById('rhine-far-field'), ctx = canvas.getContext('2d');
    for (let y=130;y<220;y+=8) for(let x=350;x<1000;x+=8) {
      if(document.elementFromPoint(x,y)!==canvas) continue;
      if(ctx.getImageData(Math.floor(x*canvas.width/innerWidth),Math.floor(y*canvas.height/innerHeight),1,1).data[3]>200) return {x,y};
    }
    return null;
  });
  if(!farPoint) throw Error('远景没有可见盒子');
  await page.mouse.move(farPoint.x,farPoint.y);
  await page.waitForTimeout(200);
  const farTitle = await page.locator('#rhine-hover-tip strong').innerText();
  await page.mouse.click(farPoint.x,farPoint.y);
  await page.waitForTimeout(850);
  const farSelected = await page.locator('.rhine-item.is-selected').evaluate(el=>({lane:Number(el.dataset.laneIdx),title:el.querySelector('.rhine-sleeve-label small').textContent}));
  if(farSelected.lane<3 || farSelected.title!==farTitle) throw Error(`远景点击未选中悬停作品: ${JSON.stringify({farTitle,farSelected})}`);
  report.clicks.push({farPoint,farTitle,farSelected});
  await page.screenshot({path:path.join(out,'clicked-far-field.png')});
  await page.reload();
  await page.locator('.rhine-item.is-selected').waitFor();
  await page.waitForTimeout(800);
  const scanned = await scan(), anchor = scanned.lanes[1];
  const element = await page.locator(`.rhine-vault-case[data-lane-idx="${anchor.lane}"][data-slot-idx="${anchor.row}"]`).elementHandle();
  const before = await element.evaluate(el=>({key:el.dataset.cardKey,lane:el.dataset.laneIdx,row:el.dataset.slotIdx,src:el.querySelector('img').getAttribute('src')}));
  await page.mouse.move(400,310); await page.mouse.down();
  for (let i=1;i<=12;i++) { await page.mouse.move(400-i*12,310); await page.waitForTimeout(20); }
  const after = await element.evaluate(el=>({key:el.dataset.cardKey,lane:el.dataset.laneIdx,row:el.dataset.slotIdx,src:el.querySelector('img').getAttribute('src')}));
  await page.mouse.up();
  if (JSON.stringify(before)!==JSON.stringify(after)) throw Error(`拖动时仍可见的盒子被替换: ${JSON.stringify({before,after})}`);
  report.identity={before,after};
  if (errors.length) throw Error(errors.join('\n'));
  report.ok=true; report.errors=errors;
  fs.writeFileSync(path.join(out,'grid-verification.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify({ok:true,coverage:report.coverage.map(r=>({size:r.size,rearHits:r.rearHits})),clicks:report.clicks.length,identityStable:true,errors}));
} finally { if(browser) await browser.close(); server.kill(); }
