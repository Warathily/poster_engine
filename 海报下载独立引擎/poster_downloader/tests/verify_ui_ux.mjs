import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright-core');

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const out = path.join(root, 'outputs', 'poster_downloader_evidence');
const tmpRoot = path.join(root, 'outputs', 'poster_downloader_tmp', 'ui-ux-' + Date.now());
fs.mkdirSync(tmpRoot, { recursive: true });
const runtimeEnv = { ...process.env, POSTER_WORKSPACE_ROOT: root, TEMP: tmpRoot, TMP: tmpRoot };

const pyScript = `
import json, tempfile, threading
from http.server import ThreadingHTTPServer
from poster_downloader.core import Store
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
from poster_downloader.tests.fixture import fixture_image

store = Store(${JSON.stringify(tmpRoot)})
store.save_config({'tmdb_token': 'synthetic-token', 'visual_dedup': True, 'use_bangumi': False, 'use_deepseek': False})
engine = Engine(store, start_worker=False)

# Create one finished TV job with warnings, season_results, curation_results, and posters; plus one cancelled job
j1 = engine.create_job('风骚律师', '美剧测试')
j1['status'] = 'needs_attention'
j1['note'] = '部分作品需要确认、配置或重试'
store.put('jobs', j1)
item1 = [i for i in store.all('items') if i['job_id'] == j1['id']][0]
item1.update(
    status='partial',
    downloaded=3,
    error='部分来源或图片失败，可重试',
    selected={'provider':'TMDB','media_type':'tv','provider_id':60059,'title':'风骚律师','original_title':'Better Call Saul','date':'2015-02-08','source_url':'https://www.themoviedb.org/tv/60059'},
    warnings=['image.tmdb.org 连接失败，请检查代理、网络或 SOCKS 依赖（3 次）', '第 2 季：仅取得 1 张'],
    season_results=[{'season': None, 'downloaded': 2, 'available': 16, 'failed': False}, {'season': 1, 'downloaded': 1, 'available': 10, 'failed': False}],
    curation_results=[{'season': None, 'ocr_checked': 3, 'ocr_excluded': 1, 'ocr_errors': 0, 'selected': 2, 'unreviewed_by_source_language': 13, 'decisions': []},
                      {'season': 1, 'ocr_checked': 3, 'ocr_excluded': 2, 'ocr_errors': 0, 'selected': 1, 'unreviewed_by_source_language': 7, 'decisions': []}],
)
store.put('items', item1)

j2 = engine.create_job('旧测试', '已取消任务')
j2['status'] = 'cancelled'
store.put('jobs', j2)

for idx, (pid, title, orig, work, season) in enumerate([
    ('mv-1', '降临', 'Arrival', 'TMDB:movie:329865', None),
    ('mv-2', '降临', 'Arrival', 'TMDB:movie:329865', None),
    ('tv-0a', '风骚律师', 'Better Call Saul', 'TMDB:tv:60059', None),
    ('tv-0b', '风骚律师', 'Better Call Saul', 'TMDB:tv:60059', None),
    ('tv-1a', '风骚律师', 'Better Call Saul', 'TMDB:tv:60059', 1),
    ('tv-3a', '风骚律师', 'Better Call Saul', 'TMDB:tv:60059', 3),
    ('tv-2a', '风骚律师', 'Better Call Saul', 'TMDB:tv:60059', 2),
]):
    f = store.directory / (pid + '.png')
    f.write_bytes(fixture_image(idx + 1))
    store.put('posters', {
        'id': pid, 'item_id': item1['id'], 'title': title, 'original_title': orig,
        'work_key': work, 'season': season, 'path': str(f), 'thumbnail': str(f),
        'status': 'downloaded', 'selection_status': 'active', 'width': 1200, 'height': 1800,
        'orientation': '竖版', 'source': 'TMDB', 'language': 'zh', 'retained_language': 'zh',
        'chinese_script_review': {'script': 'simplified', 'certain': True, 'evidence': [title], 'reason': '简体字形'},
        'source_url': 'https://example.com/' + pid
    })

server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(engine))
print(json.dumps({'port': server.server_port}), flush=True)
server.serve_forever()
`;

async function run() {
  const proc = spawn(path.join(root, 'runtime', 'python.exe'), ['-B', '-X', 'utf8', '-c', pyScript], {
    cwd: root,
    env: runtimeEnv,
    stdio: ['ignore', 'pipe', 'pipe']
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
    const page = await browser.newPage({ viewport: { width: 1365, height: 960 }, reducedMotion: 'reduce' });
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });

    await page.goto(`http://127.0.0.1:${port}/#download`);
    await page.getByRole('heading', { name: '首页', exact:true }).waitFor();
    await page.screenshot({ path: path.join(out, 'uiux-download.png'), fullPage: true });

    await page.locator('[data-page="tasks"]').click();
    await page.locator('.job').first().waitFor();
    const tvJob = page.locator('.job', { hasText: '美剧测试' });
    await page.screenshot({ path: path.join(out, 'uiux-tasks.png'), fullPage: true });

    // Open item details: verify TV season labels ("整剧封面", "第 1 季 · 筛选统计")
    await tvJob.locator('.item-row').first().getByRole('button', { name: '详情' }).click();
    const dialog = page.getByRole('dialog');
    assert.equal(await dialog.getByText('整剧封面 · 筛选统计', { exact:false }).isVisible(),false);
    await dialog.locator('.processing-log > summary').click();
    await dialog.getByText('整剧封面 · 筛选统计', { exact: false }).waitFor();
    await dialog.getByText('第 1 季 · 筛选统计', { exact: false }).waitFor();
    await page.screenshot({ path: path.join(out, 'uiux-item-dialog.png') });
    await page.getByRole('button', { name: '关闭弹窗', exact: true }).click();

    // Remove the cancelled job via menu
    await page.locator('[data-action="task-view"][data-view="history"]').click();
    const cancelledJob = page.locator('.job', { hasText: '已取消任务' });
    await cancelledJob.locator('summary', { hasText: '更多' }).click();
    await page.keyboard.press('Escape');
    assert.equal(await cancelledJob.locator('details.menu[open]').count(), 0);
    await cancelledJob.locator('summary', { hasText: '更多' }).click();
    await cancelledJob.getByRole('button', { name: '移除记录', exact: true }).click();
    await page.getByText('暂无历史记录', { exact: true }).waitFor();
    await page.locator('[data-action="task-view"][data-view="current"]').click();
    await page.locator('.job').waitFor();

    // Library page: test filter tabs ("全部", "电影", "剧集") and flip card
    await page.getByRole('button', { name: '海报库', exact: true }).click();
    await page.locator('.poster').first().waitFor();
    assert.equal(await page.locator('.poster').count(), 5);
    assert.equal(await page.locator('.series-pack').count(), 1);
    assert.equal(await page.locator('.season-gallery').isVisible(), false);
    await page.screenshot({ path: path.join(out, 'series-packs-closed.png'), fullPage: true });
    await page.getByRole('button', { name: '剧集', exact: true }).click();
    assert.equal(await page.locator('.poster').count(), 4);
    const pack = page.locator('.series-pack');
    await pack.locator(':scope > summary').press('Enter');
    assert.equal(await pack.locator('.season-gallery').isVisible(), true);
    assert.deepEqual(await pack.locator('.flip-poster').evaluateAll(cards=>cards.map(card=>card.dataset.season)), ['','1','2','3']);
    assert.equal(await pack.locator('.flip-poster[data-season="1"] .season-heading').innerText(), '第 1 季');
    const seasonOne = pack.locator('.flip-poster[data-season="1"]');
    await seasonOne.locator('.flip-trigger').click();
    assert.equal(await seasonOne.locator('.flip-title-back .flip-season').innerText(), '第 1 季');
    await pack.locator('.flip-poster[data-season=""]').locator('.flip-trigger').click();
    assert.equal(await pack.locator('.flip-poster[data-season=""] [data-action="poster"]').getAttribute('data-id'), 'tv-0b');
    await page.screenshot({ path: path.join(out, 'series-packs-open.png'), fullPage: true });
    await pack.locator('.pack-close').press('Enter');
    assert.equal(await pack.locator('.season-gallery').isVisible(), false);
    await pack.locator(':scope > summary').click();
    await page.getByRole('searchbox', { name: '搜索作品名' }).fill('降临');
    await page.getByRole('searchbox', { name: '搜索作品名' }).dispatchEvent('change');
    assert.equal(await page.locator('.poster').count(), 0);
    assert.equal(await page.getByRole('button', { name: '全部', exact: true }).count(), 1, '搜索结果不能隐藏当前类型筛选的返回入口');
    await page.getByRole('button', { name: '全部', exact: true }).click();
    assert.equal(await page.locator('.poster').count(), 1);
    await page.getByRole('searchbox', { name: '搜索作品名' }).fill('');
    await page.getByRole('searchbox', { name: '搜索作品名' }).dispatchEvent('change');
    await page.getByRole('button', { name: '电影', exact: true }).click();
    assert.equal(await page.locator('.poster').count(), 1);
    await page.getByRole('button', { name: '全部', exact: true }).click();
    assert.equal(await page.locator('.series-pack').getAttribute('open'), '');
    await page.locator('.poster img').evaluateAll(imgs => Promise.all(imgs.map(i => { i.loading = 'eager'; return i.decode().catch(() => {}); })));
    await page.screenshot({ path: path.join(out, 'uiux-library.png'), fullPage: true });

    // Settings page: test password visibility toggle
    await page.getByRole('button', { name: '软件设置', exact: true }).click();
    await page.locator('#tmdb_token').fill('test-secret-preview');
    await page.locator('.password-wrap button[data-target="tmdb_token"]').click();
    assert.equal(await page.locator('#tmdb_token').getAttribute('type'), 'text');
    await page.screenshot({ path: path.join(out, 'uiux-settings.png'), fullPage: true });

    // Mobile check
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole('button', { name: '海报库', exact: true }).click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({ path: path.join(out, 'uiux-mobile.png'), fullPage: true });

    assert.deepEqual(errors, []);
    const result = { result: 'passed', errors, typeFilterCanResetAfterSearch: true, mobileNoOverflow: true,
      seriesPackStartsClosed: true, seasonsSortedNumerically: true, coverFlipsInOriginalSlot: true,
      keyboardExpandCollapse: true, singleSeasonTitleBack: true, pairedCoverFlip: true };
    fs.writeFileSync(path.join(out, 'uiux-verification.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
    proc.kill();
    const resolvedTmp = fs.realpathSync(tmpRoot);
    const relativeTmp = path.relative(fs.realpathSync(root), resolvedTmp);
    assert.ok(relativeTmp && !path.isAbsolute(relativeTmp) && relativeTmp !== '..' && !relativeTmp.startsWith('..' + path.sep), '测试清理目标必须在工作区内');
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
}

run().catch(err => { console.error(err); process.exitCode = 1; });
