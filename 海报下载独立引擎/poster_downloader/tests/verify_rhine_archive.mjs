import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright-core');

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const assetRoot = process.argv[2] ? path.resolve(process.argv[2]) : path.join(root, 'poster_downloader', 'static');
assert.ok(assetRoot.startsWith(root + path.sep), 'test assets must remain inside this project');
const out = process.argv[3] ? path.resolve(process.argv[3]) : path.join(root, 'outputs', 'archive-refinement');
assert.ok(out.startsWith(path.join(root, 'outputs') + path.sep), 'test evidence must remain inside project outputs');
const tmpRoot = path.join(root, 'outputs', 'poster_downloader_tmp', 'rhine-' + Date.now());
fs.mkdirSync(out, { recursive: true });
fs.mkdirSync(tmpRoot, { recursive: true });
const runtimeEnv = { ...process.env, POSTER_WORKSPACE_ROOT: root, TEMP: tmpRoot, TMP: tmpRoot };

const pyScript = `
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from poster_downloader.core import Store
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
import poster_downloader.server as server_module

server_module.STATIC = Path(${JSON.stringify(assetRoot)})

data_dir = Path(${JSON.stringify(path.join(root, '海报下载'))})
store = Store(data_dir)
engine = Engine(store, start_worker=False)
server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(engine))
print(json.dumps({'port': server.server_port}), flush=True)
server.serve_forever()
`;

async function waitImagesDecoded(page) {
  await page.evaluate(async () => {
    const imgs = [...document.querySelectorAll('.rhine-item img, .rhine-v-poster')].filter(img => img.offsetParent !== null);
    await Promise.all(imgs.map(img => img.complete ? img.decode().catch(() => {}) : new Promise(r => {
      img.addEventListener('load', () => img.decode().catch(() => {}).finally(r), { once: true });
      img.addEventListener('error', r, { once: true });
      setTimeout(r, 1500);
    })));
  });
}

async function run() {
  const proc = spawn(path.join(root, 'runtime', 'python.exe'), ['-B', '-X', 'utf8', '-c', pyScript], {
    cwd: root,
    env: runtimeEnv,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', d => { stderr += d.toString(); });
  const port = await new Promise((resolve, reject) => {
    let buf = '';
    const timer = setTimeout(() => reject(new Error('server timeout: ' + stderr)), 15000);
    proc.stdout.on('data', d => {
      buf += d.toString();
      const idx = buf.indexOf('\n');
      if (idx !== -1) {
        clearTimeout(timer);
        resolve(JSON.parse(buf.slice(0, idx)).port);
      }
    });
  });

  const browserPath = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
  const browser = await chromium.launch({ executablePath: browserPath, headless: true, env: runtimeEnv });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1365, height: 900 } });
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });

    await page.goto(`http://127.0.0.1:${port}/#archive`);
    await page.locator('.rhine-terminal').waitFor();
    await page.locator('.rhine-item').first().waitFor();
    await page.waitForTimeout(450);
    await waitImagesDecoded(page);

    const totalText = await page.locator('#rhine-total-num').textContent();
    const totalCards = Number(totalText.replace(/[^0-9]/g, ''));
    assert.ok(totalCards >= 10, `expected >= 10 real cards, got ${totalCards}`);

    // Point 1, 2, 7, 8, 9: Full-bleed viewport, transparent topbar, middle-right callout with guide line, no gold bar
    const layoutMetrics = await page.evaluate(() => {
      const stage = document.getElementById('rhine-stage').getBoundingClientRect();
      const topbar = document.querySelector('.topbar');
      const topbarBg = getComputedStyle(topbar).backgroundColor;
      const callout = document.getElementById('rhine-callout').getBoundingClientRect();
      const guide = document.querySelector('.rhine-callout-guide')?.getBoundingClientRect();
      const hasGoldBar = !!document.querySelector('.rhine-amber-track');
      const hasEdgeCues = !!document.querySelector('.rhine-edge-cue');
      const titleSize = parseFloat(getComputedStyle(document.querySelector('.rhine-brand-block h1')).fontSize);
      return {
        stageW: Math.round(stage.width),
        stageH: Math.round(stage.height),
        viewportW: window.innerWidth,
        viewportH: window.innerHeight,
        topbarBg,
        calloutTopRatio: +(callout.top / window.innerHeight).toFixed(2),
        calloutLeftRatio: +(callout.left / window.innerWidth).toFixed(2),
        hasGuide: !!(guide && guide.width > 40),
        hasGoldBar,
        hasEdgeCues,
        titleSize,
      };
    });
    assert.equal(layoutMetrics.stageW, layoutMetrics.viewportW, '3D stage should span full viewport width');
    assert.equal(layoutMetrics.stageH, layoutMetrics.viewportH, '3D stage should span full viewport height');
    assert.equal(layoutMetrics.topbarBg, 'rgba(0, 0, 0, 0)', 'topbar should be transparent without solid horizontal band');
    assert.ok(layoutMetrics.calloutTopRatio >= 0.25 && layoutMetrics.calloutTopRatio <= 0.58, `callout should sit middle-right: ${JSON.stringify(layoutMetrics)}`);
    assert.ok(layoutMetrics.calloutLeftRatio >= 0.48, `callout should sit on right half: ${JSON.stringify(layoutMetrics)}`);
    assert.equal(layoutMetrics.hasGuide, true, 'callout guide line should exist');
    assert.equal(layoutMetrics.hasGoldBar, false, 'bottom full-width gold bar should be removed');
    assert.equal(layoutMetrics.hasEdgeCues, false, 'large edge arrow boxes should be removed');
    assert.ok(Math.abs(layoutMetrics.calloutLeftRatio - 0.50520833) < 0.025, 'desktop callout must follow the reference horizontal anchor');
    assert.ok(Math.abs(layoutMetrics.calloutTopRatio - 0.43611111) < 0.035, 'desktop callout must follow the reference vertical anchor');
    const headerOverlap = await page.evaluate(() => {
      const title = document.querySelector('.rhine-brand-block').getBoundingClientRect();
      const nav = document.querySelector('.topbar nav').getBoundingClientRect();
      return title.left < nav.right && title.right > nav.left && title.top < nav.bottom && title.bottom > nav.top;
    });
    assert.equal(headerOverlap, false, 'archive heading and global navigation must not overlap');

    // Point 14 & 15: Vertical ArrowUp / ArrowDown infinite wrap + rolling index
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '01');
    await page.keyboard.press('ArrowUp');
    await page.waitForTimeout(450);
    assert.equal(Number(await page.locator('#rhine-reticle-num').textContent()), totalCards, 'ArrowUp from 01 should wrap seamlessly to last card');
    await page.keyboard.press('ArrowDown');
    await page.waitForTimeout(450);
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '01');

    // Step to index 05 and capture Light Overview
    for (let s = 0; s < 4; s++) await page.keyboard.press('ArrowDown');
    await page.waitForTimeout(600);
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '05');
    await waitImagesDecoded(page);
    await page.screenshot({ path: path.join(out, 'archive-overview-light.png'), fullPage: false });

    // Point 10: Subtle mouse-move camera parallax
    await page.mouse.move(140, 220);
    await page.waitForTimeout(320);
    const worldLeft = await page.locator('#rhine-world').evaluate(el => el.style.transform);
    await page.mouse.move(1220, 740);
    await page.waitForTimeout(320);
    const worldRight = await page.locator('#rhine-world').evaluate(el => el.style.transform);
    assert.notEqual(worldLeft, worldRight, 'mouse move should subtly shift camera parallax');

    // Point 11: Hover unselected case -> subtle lift smaller than selected lift + hover tip shown
    const hoverPoint = await page.locator('.rhine-vault-case[data-lane-idx="0"][data-slot-idx="6"]').evaluate(el => {
      const r = el.getBoundingClientRect();
      for (let y = Math.max(100, r.top); y < Math.min(innerHeight - 120, r.bottom); y += 3)
        for (let x = Math.max(12, r.left - 120); x < Math.min(innerWidth - 12, r.right + 120); x += 3)
          if (document.elementFromPoint(x, y)?.closest('.rhine-vault-case') === el) return { x, y };
      return null;
    });
    assert.ok(hoverPoint, 'unselected case must expose a real pointer target');
    await page.mouse.move(hoverPoint.x, hoverPoint.y);
    await page.waitForTimeout(340);
    const hoverMetrics = await page.evaluate(() => {
      const parseY = slot => {
        const el = document.querySelector(`[data-lane-idx="0"][data-slot-idx="${slot}"]:not([style*="visibility: hidden"])`);
        const m = el?.style.transform.match(/translate3d\([^,]+,\s*([^,]+)px/);
        return m ? parseFloat(m[1]) : null;
      };
      const tip = document.getElementById('rhine-hover-tip');
      return {
        ySelected: parseY(4),
        yHovered: parseY(6),
        yRest: parseY(8),
        tipShown: tip?.classList.contains('is-shown') || false,
        tipText: tip?.textContent.trim() || '',
      };
    });
    assert.ok(hoverMetrics.ySelected < hoverMetrics.yHovered && hoverMetrics.yHovered < hoverMetrics.yRest, `hover lift should sit clearly between selected and rest: ${JSON.stringify(hoverMetrics)}`);
    assert.equal(hoverMetrics.tipShown, true, 'hover tip should appear on unselected spine hover');
    assert.ok(hoverMetrics.tipText.length > 0);
    const ridge = await page.evaluate(() => {
      const y = slot => new DOMMatrix(getComputedStyle(document.querySelector(`[data-lane-idx="0"][data-slot-idx="${slot}"]:not([style*="visibility: hidden"])`)).transform).m42;
      return { near: y(8), far: y(14) };
    });
    assert.ok(ridge.far - ridge.near > 35, `neighboring cases must form a broad ridge rather than a flat shelf: ${JSON.stringify(ridge)}`);
    await page.mouse.move(10, 10);
    await page.waitForTimeout(260);

    // Point 14: Bidirectional column switch (ArrowRight switches to 电影档案, remembers row position when switching back!)
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(550);
    const col2Name = await page.locator('#rhine-col-name').textContent();
    const col2Total = Number((await page.locator('#rhine-total-num').textContent()).replace(/[^0-9]/g, ''));
    assert.equal(col2Name.trim(), '电影档案');
    assert.ok(col2Total > 0 && col2Total < totalCards);
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('ArrowDown');
    await page.waitForTimeout(450);
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '03', 'movie column should move to 03');
    await page.keyboard.press('ArrowLeft');
    await page.waitForTimeout(550);
    assert.equal((await page.locator('#rhine-col-name').textContent()).trim(), '全部作品');
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '05', 'returning to 全部作品 should remember 05');
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(500);
    assert.equal(await page.locator('#rhine-reticle-num').textContent(), '03', 'returning to 电影档案 should remember 03');
    await page.keyboard.press('ArrowLeft');
    await page.waitForTimeout(500);

    // Point 13: Drag with inertia + click-vs-drag guard (dragging must NOT expand detail panel!)
    // Measure rack travel through the actual CSS camera, independent of input mapping.
    const rack = () => page.evaluate(async () => {
      await new Promise(requestAnimationFrame);
      const camera = new DOMMatrix(getComputedStyle(document.querySelector('#rhine-world')).transform);
      const grid = new DOMMatrix(getComputedStyle(document.querySelector('#rhine-grid')).transform);
      const point = camera.transformPoint(new DOMPoint(grid.m41, 0, grid.m43, 0));
      return {x:point.x, y:point.y};
    });
    await page.mouse.move(480, 520);
    await page.waitForTimeout(450);
    await page.mouse.down();
    const start = await rack();
    const dragPath = [];
    for (const [dx,dy] of [[100,0],[108,-37],[45,-97],[0,-90],[-72,-48],[-85,35],[33,96],[0,0]]) {
      await page.mouse.move(480+dx, 520+dy, {steps:4});
      const point = await rack();
      const error = Math.hypot(point.x-start.x-dx, point.y-start.y-dy);
      dragPath.push({dx,dy,error});
      assert.ok(error < 9, JSON.stringify({dx,dy,start,point,error}));
    }
    await page.waitForTimeout(150);
    await page.mouse.move(460, 360, { steps: 8 });
    await page.mouse.up();
    const release = await rack();
    await page.waitForTimeout(220);
    const coast = await rack();
    const coastX = coast.x, releaseX = release.x;
    assert.ok(coast.y-release.y < -10 && Math.abs((coast.x-release.x)/(coast.y-release.y)-.125)<.1,
      JSON.stringify({release,coast}));
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 0, 'drag must not accidentally open detail view');
    // A vertical swipe now crosses lanes. Interrupt it and restore the test's initial category.
    await page.evaluate(() => rhineSelectColumn(0,4));
    await page.waitForTimeout(800);
    const afterDrag = Number(await page.locator('#rhine-reticle-num').textContent());

    // Wheel scrolls items inside current column
    await page.mouse.wheel(0, 360);
    await page.waitForTimeout(550);
    const afterWheel = Number(await page.locator('#rhine-reticle-num').textContent());
    assert.notEqual(afterWheel, afterDrag, 'wheel should advance items');

    // Point 16 & 17: Continuous 3D Detail extraction + flip + original modal + reverse close
    await page.keyboard.press('Home');
    await page.waitForTimeout(500);
    for (let s = 0; s < 4; s++) await page.keyboard.press('ArrowDown');
    await page.waitForTimeout(500);

    // The reference exposes the title and access button. Text and rules pass through.
    const hit = await page.evaluate(() => {
      const r = document.querySelector('.rhine-callout-guide').getBoundingClientRect();
      const node = document.elementFromPoint(r.left + r.width * .4, r.top + r.height / 2);
      return !!node.closest('.rhine-vault-case, .rhine-far-field');
    });
    assert.ok(hit, 'the callout must not swallow clicks on the array');
    const waitDetail = value => page.waitForFunction(v => rhine.detailMix === v, value, {timeout:6000});
    await page.locator('.rhine-callout-title').click();
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(out, 'archive-opening.png') });
    await waitDetail(1);
    await waitImagesDecoded(page);
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 1);
    assert.equal(await page.locator('.rhine-item.is-expanded').count(), 1);
    assert.equal(await page.locator('.rhine-card-head').count(), 0, 'poster top header strip should be removed');
    const expandedMetrics = await page.evaluate(() => {
      const front = document.querySelector('.rhine-item.is-expanded .rhine-face-front').getBoundingClientRect();
      const panelEl = document.getElementById('rhine-detail-panel');
      const panel = panelEl.getBoundingClientRect();
      return {
        posterW: Math.round(front.width),
        posterH: Math.round(front.height),
        posterRight: Math.round(front.right),
        panelLeft: Math.round(panel.left),
        gapX: Math.round(panel.left - front.right),
        panelOpacity: parseFloat(getComputedStyle(panelEl).opacity),
      };
    });
    assert.ok(expandedMetrics.panelOpacity > 0.9, 'detail panel should fade in smoothly');
    assert.ok(expandedMetrics.posterH >= 480, `expanded poster should be clearly enlarged, got ${JSON.stringify(expandedMetrics)}`);
    assert.ok(expandedMetrics.gapX >= 16, `enlarged poster must not overlap detail panel: ${JSON.stringify(expandedMetrics)}`);
    assert.equal(await page.locator('#rhine-detail-panel').evaluate(el => getComputedStyle(el).backgroundColor), 'rgba(0, 0, 0, 0)', 'detail text should sit directly on the scene');
    assert.equal(await page.locator('.rhine-dp-file').getAttribute('open'), null, 'file path should be collapsed initially');
    await page.screenshot({ path: path.join(out, 'archive-detail-light.png'), fullPage: false });
    await page.locator('.rhine-dp-file summary').click();
    const primaryButton = page.locator('#rhine-detail-panel button[data-action="poster"]');
    await page.mouse.move(10, 10);
    const primaryBackground = await primaryButton.evaluate(el => getComputedStyle(el).backgroundColor);
    await primaryButton.hover();
    await page.waitForTimeout(180);
    assert.equal(await primaryButton.evaluate(el => getComputedStyle(el).backgroundColor), primaryBackground, 'primary action must retain its solid contrast on hover');
    assert.ok((await page.locator('.rhine-dp-path-val').innerText()).length > 0, 'file disclosure should expose the real local path');
    await page.locator('.rhine-dp-file summary').click();

    // Dragging the opened case changes its angle without closing it or changing its poster side.
    const beforeInspect = await page.locator('.rhine-item.is-expanded .rhine-box').evaluate(el => el.style.transform);
    const inspectSide = await page.locator('.rhine-item.is-expanded').evaluate(el => el.classList.contains('is-flipped'));
    const inspectBounds = await page.locator('.rhine-item.is-expanded .rhine-face-front').boundingBox();
    await page.mouse.move(inspectBounds.x + inspectBounds.width * 0.5, inspectBounds.y + inspectBounds.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(inspectBounds.x + inspectBounds.width * 0.5 + 80, inspectBounds.y + inspectBounds.height * 0.5, { steps: 10 });
    await page.mouse.up();
    await page.waitForTimeout(350);
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 1, 'inspecting the case must not close its details');
    assert.equal(await page.locator('.rhine-item.is-expanded').evaluate(el => el.classList.contains('is-flipped')), inspectSide, 'inspection drag must not trigger a poster flip');
    assert.notEqual(await page.locator('.rhine-item.is-expanded .rhine-box').evaluate(el => el.style.transform), beforeInspect, 'inspection drag should rotate the case');
    await page.screenshot({ path: path.join(out, 'archive-inspection.png') });

    // Flip poster inside detail view & toggle Dark Mode
    await page.locator('button[data-action="rhine-theme"]').click();
    await page.waitForTimeout(260);
    await page.locator('.rhine-item.is-expanded .rhine-face-front').click();
    await page.waitForTimeout(650);
    await waitImagesDecoded(page);
    assert.equal(await page.locator('.rhine-item.is-expanded').evaluate(el => el.classList.contains('is-flipped')), true);
    await page.screenshot({ path: path.join(out, 'archive-detail-dark.png'), fullPage: false });

    // Open original modal from detail panel & close -> detail view remains open
    await page.locator('#rhine-detail-panel button[data-action="poster"]').click();
    await page.locator('#detail-dialog[open] .detail-image').waitFor();
    await page.locator('#detail-dialog .dialog-footer button').click();
    await page.waitForTimeout(220);
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 1);

    // Escape reverses extraction smoothly back to overview (capture Dark Overview)
    const returning = page.evaluate(async () => {
      const card = document.querySelector('.rhine-item.is-expanded');
      const box = card.querySelector('.rhine-box');
      const samples = [];
      const snapshot = () => {
        const b = box.getBoundingClientRect();
        samples.push({ elapsed: performance.now(), x: b.x, y: b.y, w: b.width, h: b.height, expanded: card.classList.contains('is-expanded') });
      };
      snapshot();
      document.getElementById('rhine-back-btn').click();
      snapshot();
      const began = performance.now();
      await new Promise(resolve => {
        const frame = () => { snapshot(); performance.now() - began < 520 ? requestAnimationFrame(frame) : resolve(); };
        requestAnimationFrame(frame);
      });
      return samples;
    });
    await page.waitForTimeout(180);
    await page.screenshot({ path: path.join(out, 'archive-returning.png') });
    const returnMotion = await returning;
    assert.equal(returnMotion[1].expanded, true, 'closing must retain the same case until reverse motion finishes');
    assert.ok(returnMotion.filter(s => s.elapsed - returnMotion[0].elapsed < 180).every(s => s.expanded), 'closing must retain the case during visible return motion');
    assert.ok(Math.abs(returnMotion[1].w - returnMotion[0].w) < 3, 'closing must not snap the case immediately back to a spine');
    assert.ok(returnMotion.some(s => Math.abs(s.w - returnMotion[0].w) > 40), 'case should rotate and return through visible intermediate positions');
    await waitDetail(0);
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 0);
    assert.equal(await page.locator('.rhine-item.is-expanded').count(), 0);
    await page.screenshot({ path: path.join(out, 'archive-overview-dark.png'), fullPage: false });

    // Point 18: Idle breathing resumes smoothly after stillness
    await page.locator('button[data-action="rhine-theme"]').click();
    await page.mouse.move(10, 10);
    await page.waitForTimeout(2800);
    const yIdle1 = await page.locator('.rhine-vault-case[data-lane-idx="0"][data-slot-idx="6"]').evaluate(el => el.style.transform);
    await page.waitForTimeout(420);
    const yIdle2 = await page.locator('.rhine-vault-case[data-lane-idx="0"][data-slot-idx="6"]').evaluate(el => el.style.transform);
    assert.notEqual(yIdle1, yIdle2, 'idle gentle breathing wave should subtly animate after stillness');

    // Horizontal release must settle to a real category, and an explicit filter interrupts it.
    await page.mouse.move(330, 250);
    await page.mouse.down();
    await page.mouse.move(145, 253, { steps: 10 });
    await page.mouse.up();
    await page.waitForTimeout(350);
    assert.equal(await page.locator('.rhine-terminal.has-expanded').count(), 0, 'column swipe must not open a poster');
    await page.locator('.rhine-filters button[data-col-key="movie"]').click();
    await page.waitForTimeout(650);
    assert.equal((await page.locator('#rhine-col-name').innerText()).trim(), '电影档案');
    await page.locator('.rhine-filters button[data-col-key="all"]').click();
    await page.waitForTimeout(650);
    assert.equal((await page.locator('#rhine-col-name').innerText()).trim(), '全部作品');

    // A wide window must keep the same pool, and the opened cover must remain separate from text.
    const poolSize = await page.locator('.rhine-item, .rhine-vault-case').count();
    await page.setViewportSize({ width: 2560, height: 1440 });
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(out, 'archive-overview-wide.png') });
    assert.equal(await page.locator('.rhine-item, .rhine-vault-case').count(), poolSize, 'wide layout should reuse the existing case pool');
    await page.locator('.rhine-callout-cta').click();
    await waitDetail(1);
    const wideDetail = await page.evaluate(() => {
      const cover = document.querySelector('.rhine-item.is-expanded .rhine-face-front').getBoundingClientRect();
      const text = document.getElementById('rhine-detail-panel').getBoundingClientRect();
      return { left: cover.left, top: cover.top, bottom: cover.bottom, gap: text.left - cover.right };
    });
    assert.ok(wideDetail.left >= 0 && wideDetail.top >= 0 && wideDetail.bottom <= 1440, `wide cover must stay inside viewport: ${JSON.stringify(wideDetail)}`);
    assert.ok(wideDetail.gap >= 16, `wide cover and detail text overlap: ${JSON.stringify(wideDetail)}`);
    const occluded = await page.evaluate(() => {
      const rect = document.querySelector('.rhine-item.is-expanded .rhine-box').getBoundingClientRect();
      const blocked = [];
      for (let i = 1; i < 10; i++) for (let j = 1; j < 10; j++) {
        const hit = document.elementFromPoint(rect.left + rect.width * i / 10, rect.top + rect.height * j / 10);
        if (!hit?.closest('.rhine-item.is-expanded')) blocked.push([i, j, hit?.className]);
      }
      return blocked;
    });
    assert.deepEqual(occluded, [], 'the rack must not obscure the opened poster on a wide display');
    await page.screenshot({ path: path.join(out, 'archive-detail-wide.png') });
    await page.keyboard.press('Escape');
    await waitDetail(0);

    await page.setViewportSize({ width: 960, height: 720 });
    await page.waitForTimeout(200);
    await page.locator('.rhine-callout-cta').click();
    await waitDetail(1);
    const compactDetail = await page.evaluate(() => {
      const cover = document.querySelector('.rhine-item.is-expanded .rhine-box').getBoundingClientRect();
      const panel = document.getElementById('rhine-detail-panel').getBoundingClientRect();
      return { left: cover.left, top: cover.top, bottom: cover.bottom, gap: panel.left - cover.right };
    });
    assert.ok(compactDetail.left >= 0 && compactDetail.top >= 0 && compactDetail.bottom <= 720, `compact cover must stay visible: ${JSON.stringify(compactDetail)}`);
    assert.ok(compactDetail.gap >= 16, `compact cover and text overlap: ${JSON.stringify(compactDetail)}`);
    await page.screenshot({ path: path.join(out, 'archive-detail-compact.png') });
    await page.keyboard.press('Escape');
    await waitDetail(0);

    // Mobile 390px viewport: zero horizontal overflow
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(420);
    const mobileOverflow = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      navButtonsWrapped: [...document.querySelectorAll('nav button')].some(b => b.getBoundingClientRect().height > 40),
    }));
    assert.ok(mobileOverflow.scrollWidth <= mobileOverflow.innerWidth, `mobile horizontal overflow: ${JSON.stringify(mobileOverflow)}`);
    assert.equal(mobileOverflow.navButtonsWrapped, false, `mobile nav wrapped: ${JSON.stringify(mobileOverflow)}`);
    await page.screenshot({ path: path.join(out, 'archive-mobile.png'), fullPage: false });
    await page.locator('.rhine-callout-cta').click();
    await waitDetail(1);
    const mobileDetail = await page.evaluate(() => {
      const cover = document.querySelector('.rhine-item.is-expanded .rhine-box').getBoundingClientRect();
      const panel = document.getElementById('rhine-detail-panel').getBoundingClientRect();
      const headerBottom = document.querySelector('.rhine-top-right').getBoundingClientRect().bottom;
      return { headerBottom, left: cover.left, right: cover.right, top: cover.top, bottom: cover.bottom, panelTop: panel.top, panelBottom: panel.bottom, gap: panel.top - cover.bottom };
    });
    assert.ok(mobileDetail.top > mobileDetail.headerBottom, 'archive controls must clear the opened poster');
    assert.ok(mobileDetail.left >= 0 && mobileDetail.right <= 390 && mobileDetail.top >= 90, `mobile cover must fit below header: ${JSON.stringify(mobileDetail)}`);
    assert.ok(mobileDetail.gap >= 12 && mobileDetail.panelBottom <= 844, `mobile cover and text must not overlap: ${JSON.stringify(mobileDetail)}`);
    await page.screenshot({ path: path.join(out, 'archive-detail-mobile.png') });
    await page.keyboard.press('Escape');
    await waitDetail(0);

    // Reduced motion must still show the selected cover and return immediately to usable navigation.
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.keyboard.press('ArrowDown');
    await page.locator('.rhine-callout-cta').click();
    await page.waitForTimeout(80);
    assert.equal(await page.locator('.rhine-item.is-expanded').count(), 1);
    const reducedBeforeFlip = await page.locator('.rhine-item.is-expanded .rhine-box').evaluate(el => el.style.transform);
    await page.locator('#rhine-detail-panel button[data-action="rhine-flip"]').click();
    await page.waitForTimeout(80);
    assert.notEqual(await page.locator('.rhine-item.is-expanded .rhine-box').evaluate(el => el.style.transform), reducedBeforeFlip, 'reduced motion must still switch the visible poster side');
    await page.keyboard.press('Escape');
    await page.waitForTimeout(80);
    assert.equal(await page.locator('.rhine-item.is-expanded').count(), 0);

    // Archive styling must disappear when returning to the existing library and home pages.
    await page.locator('nav button[data-page="library"]').click();
    await page.locator('.library-toolbar').waitFor();
    assert.equal(await page.locator('body.is-archive-page').count(), 0);
    await page.locator('nav button[data-page="tasks"]').click();
    assert.equal(await page.locator('.topbar .brand').isVisible(), true);

    assert.deepEqual(errors, [], `browser errors: ${errors.join('; ')}`);
    const result = {
      ok: true,
      totalCards,
      col2Total,
      layoutMetrics,
      hoverMetrics,
      dragPath,
      afterDrag,
      afterWheel,
      expandedMetrics,
      returnMotion,
      wideDetail,
      compactDetail,
      mobileOverflow,
      mobileDetail,
      ridge,
      coastDisplacement: {x: coastX - releaseX, y: coast.y - release.y},
    };
    fs.writeFileSync(path.join(out, 'verification.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify({ ...result, returnMotion: { samples: returnMotion.length, first: returnMotion[0], last: returnMotion.at(-1) } }, null, 2));
  } finally {
    await browser.close();
    proc.kill();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
}

run().catch(err => { console.error(err); process.exit(1); });
