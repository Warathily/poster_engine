import fs from 'node:fs';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright-core');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const assets = path.resolve(root, process.argv[2] || 'poster_downloader/static');
const out = path.resolve(root, process.argv[3] || 'outputs/archive-drag-fix/current');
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

function processMemory(pids) {
  const script = `Get-Process -Id ${pids.join(',')} -ErrorAction SilentlyContinue | Select-Object Id,PrivateMemorySize64,WorkingSet64 | ConvertTo-Json -Compress`;
  const value = execFileSync('powershell.exe', ['-NoProfile', '-Command', script], { encoding: 'utf8', windowsHide: true, env }).trim();
  const rows = value ? JSON.parse(value) : [];
  return (Array.isArray(rows) ? rows : [rows]).reduce((sum, row) => ({
    privateBytes: sum.privateBytes + row.PrivateMemorySize64,
    workingSetBytes: sum.workingSetBytes + row.WorkingSet64,
  }), { privateBytes: 0, workingSetBytes: 0 });
}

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
  const systemInfo = await browserCdp.send('SystemInfo.getInfo');
  fs.writeFileSync(path.join(out, 'graphics-environment.json'), JSON.stringify({ devices: systemInfo.gpu.devices, featureStatus: systemInfo.gpu.featureStatus }, null, 2));
  const reports = [];
  for (const dpr of [1, 1.75]) {
    const context = await browser.newContext({ viewport: { width: 1440, height: 820 }, deviceScaleFactor: dpr });
    const page = await context.newPage();
    const errors = [];
    let imageRequests = 0;
    page.on('pageerror', e => errors.push(String(e)));
    page.on('request', request => { if (request.resourceType() === 'image') imageRequests++; });
    await page.goto(`http://127.0.0.1:${port}/#archive`);
    await page.locator('.rhine-item').first().waitFor();
    await page.waitForTimeout(1400);
    await page.screenshot({ path: path.join(out, `overview-dpr-${dpr}.png`) });
    const hitTesting = await page.evaluate(() => {
      const cells = [...document.querySelectorAll('.rhine-vault-case')];
      const points = [];
      for (const cell of cells) {
        const face = cell.querySelector('.rhine-v-spine');
        const r = face.getBoundingClientRect();
        const x = r.left + r.width * 0.5, y = r.top + r.height * 0.4;
        if (x < 20 || x > innerWidth - 20 || y < 160 || y > innerHeight - 160) continue;
        points.push({ x, y, hit: document.elementFromPoint(x, y)?.closest('.rhine-vault-case') === cell });
      }
      return { totalCells: document.querySelectorAll('.rhine-item,.rhine-vault-case').length, checked: points.length, directlyClickable: points.filter(p => p.hit).length };
    });
    const cdp = await context.newCDPSession(page);
    await cdp.send('Performance.enable');
    const preMetrics = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(m => [m.name, m.value]));
    const preProcesses = (await browserCdp.send('SystemInfo.getProcessInfo')).processInfo;
    const preMemory = processMemory(preProcesses.map(p => p.id));
    await page.evaluate(() => {
      const probe = { frames: [], longTasks: [], styles: 0, classes: 0, imageSources: 0, children: 0, active: true, last: 0 };
      const mutations = new MutationObserver(rows => {
        for (const row of rows) {
          if (row.type === 'childList') probe.children++;
          else if (row.attributeName === 'style') probe.styles++;
          else if (row.attributeName === 'class') probe.classes++;
          else if (row.attributeName === 'src') probe.imageSources++;
        }
      });
      mutations.observe(document.getElementById('rhine-terminal'), { subtree: true, childList: true, attributes: true, attributeFilter: ['style', 'class', 'src'] });
      const longTasks = new PerformanceObserver(list => { for (const e of list.getEntries()) probe.longTasks.push(e.duration); });
      longTasks.observe({ type: 'longtask', buffered: false });
      probe.finish = () => { probe.active = false; mutations.disconnect(); longTasks.disconnect(); };
      window.__archiveMotionProbe = probe;
      const sample = now => { if (probe.last) probe.frames.push(now - probe.last); probe.last = now; if (probe.active) requestAnimationFrame(sample); };
      requestAnimationFrame(sample);
    });
    const initialRequests = imageRequests;
    for (const horizontal of [false, true, false, true]) {
      await page.mouse.move(420, 330);
      await page.mouse.down();
      for (let n = 1; n <= 16; n++) {
        await page.mouse.move(420 + (horizontal ? -260 * n / 16 : 0), 330 + (horizontal ? 0 : 180 * n / 16));
        await page.waitForTimeout(16);
      }
      await page.mouse.up();
      await page.waitForTimeout(450);
    }
    await page.waitForTimeout(500);
    const postMetrics = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(m => [m.name, m.value]));
    const postProcesses = (await browserCdp.send('SystemInfo.getProcessInfo')).processInfo;
    const postMemory = processMemory(postProcesses.map(p => p.id));
    const probe = await page.evaluate(() => {
      const p = window.__archiveMotionProbe;
      p.finish();
      const sorted = p.frames.slice().sort((a, b) => a - b);
      return { frames: sorted.length, p50Ms: sorted[Math.floor(sorted.length * 0.5)], p95Ms: sorted[Math.floor(sorted.length * 0.95)], maxMs: sorted.at(-1), over50Ms: sorted.filter(t => t > 50).length, longTasks: p.longTasks.length, longTaskMs: p.longTasks.reduce((a, b) => a + b, 0), styles: p.styles, classes: p.classes, imageSources: p.imageSources, children: p.children };
    });
    const elapsed = postMetrics.Timestamp - preMetrics.Timestamp;
    const cpuDelta = postProcesses.reduce((sum, p) => sum + p.cpuTime - (preProcesses.find(old => old.id === p.id)?.cpuTime ?? p.cpuTime), 0);
    reports.push({ dpr, viewport: { width: 1440, height: 820 }, hitTesting, elapsedSeconds: elapsed, mainThreadBusyPercent: 100 * (postMetrics.TaskDuration - preMetrics.TaskDuration) / elapsed,
      browserCpuSeconds: cpuDelta, scriptSeconds: postMetrics.ScriptDuration - preMetrics.ScriptDuration, styleLayoutSeconds: postMetrics.RecalcStyleDuration - preMetrics.RecalcStyleDuration + postMetrics.LayoutDuration - preMetrics.LayoutDuration,
      jsHeapBeforeMB: preMetrics.JSHeapUsedSize / 1048576, jsHeapAfterMB: postMetrics.JSHeapUsedSize / 1048576, memoryBefore: preMemory, memoryAfter: postMemory,
      newImageRequests: imageRequests - initialRequests, probe, errors });
    await page.screenshot({ path: path.join(out, `after-drag-dpr-${dpr}.png`) });
    await context.close();
  }
  fs.writeFileSync(path.join(out, 'motion-profile.json'), JSON.stringify(reports, null, 2));
  console.log(JSON.stringify(reports, null, 2));
} finally {
  if (browser) await browser.close();
  server.kill();
}
