"""Read-only series pack UI verification against the running desktop backend."""
import json
import os
import sqlite3
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

root = Path(__file__).resolve().parents[2]
out = root / 'outputs/poster_downloader_evidence'
temp = root / 'outputs/browser_temp'
temp.mkdir(exist_ok=True)
os.environ.update(TEMP=str(temp), TMP=str(temp))

def library():
    with sqlite3.connect((root/'海报下载/library.sqlite3').as_uri()+'?mode=ro', uri=True) as connection:
        return {table: [json.loads(row[0]) for row in connection.execute('SELECT data FROM '+table+' ORDER BY rowid')]
                for table in ('jobs', 'items', 'posters')}

before = library()
instance = json.loads((root/'海报下载/backend-instance.json').read_text(encoding='utf-8'))
assert instance['active']
base = f'http://127.0.0.1:{instance["port"]}'
state = json.load(urllib.request.urlopen(base+'/api/state', timeout=10))
unique = {p['path']: p for p in state['posters'] if p['status']=='downloaded' and p.get('selection_status')!='archived'}
works = {p['work_key'] for p in unique.values() if ':movie:' not in p['work_key']}
errors = []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe', headless=True)
    try:
        page = browser.new_page(viewport={'width':1440, 'height':1100}, reduced_motion='reduce')
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('console', lambda message: errors.append(message.text) if message.type=='error' else None)
        page.goto(base+'/#library')
        expect(page.locator('.series-pack')).to_have_count(len(works))
        page.get_by_role('button', name='剧集', exact=True).click()
        assert page.locator('.series-pack[open]').count()==0
        page.locator('.pack-art img').evaluate_all('(images)=>Promise.all(images.map(i=>{i.loading="eager";return i.decode();}))')
        page.screenshot(path=str(out/'series-live-closed.png'), full_page=True, animations='disabled')
        pack = page.locator('.series-pack').first
        pack.locator(':scope > summary').click()
        numbers = pack.locator('.flip-poster').evaluate_all('(cards)=>cards.map(c=>c.dataset.season).filter(n=>n!=="").map(Number)')
        assert numbers==sorted(numbers)
        expect(pack.locator('.flip-poster[data-season="1"] .season-heading')).to_have_text('第 1 季')
        pack.locator('img').evaluate_all('(images)=>Promise.all(images.map(i=>{i.loading="eager";return i.decode();}))')
        page.screenshot(path=str(out/'series-live-open.png'), full_page=True, animations='disabled')
        season = pack.locator('.flip-poster[data-season="1"]')
        season.locator('.flip-trigger').click()
        expect(season.locator('.season-ribbon')).to_have_text('第 1 季')
        page.get_by_role('button', name='软件设置', exact=True).click()
        page.get_by_role('button', name='海报库', exact=True).click()
        expect(page.locator('.series-pack[open]')).to_have_count(1)
        page.set_viewport_size({'width':390, 'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'series-live-mobile.png'), full_page=True, animations='disabled')
        assert not errors, errors
    finally:
        browser.close()
assert library()==before, '真实资料库记录发生变化'
result = {'result':'passed', 'series_packs':len(works), 'season_order_checked':numbers,
          'real_records_unchanged':True, 'mobile_no_overflow':True, 'console_errors':errors}
(out/'series-live-verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(result)
