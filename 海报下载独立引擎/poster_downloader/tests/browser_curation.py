"""Chrome checks for refinement, archived originals and the new settings switch."""
import json
import sys
import tempfile
import threading
import time
import os
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from playwright.sync_api import sync_playwright
from poster_downloader.core import Store, workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import FixtureNetwork, Upstream


def main():
    out = Path(__file__).resolve().parents[2] / 'outputs' / 'poster_downloader_evidence'
    errors = []
    temp_root = workspace_temp_dir()
    os.environ.update(TEMP=str(temp_root), TMP=str(temp_root))
    with tempfile.TemporaryDirectory(dir=temp_root) as directory:
        store = Store(directory)
        store.save_config({'tmdb_token':'synthetic-token','visual_dedup':False,'use_bangumi':False,'use_deepseek':False})
        upstream = Upstream()
        engine = Engine(store, start_worker=False)
        engine.providers = lambda jid=None: Providers(FixtureNetwork(store.config(), upstream.url, (lambda:engine.checkpoint(jid)) if jid else lambda:None))
        engine.thread.start()
        original = engine.create_job('测试电影')
        until = time.monotonic() + 45
        while store.get('jobs', original['id'])['status'] not in ('completed','needs_attention'):
            if time.monotonic() > until:
                raise RuntimeError('原始测试任务超时')
            time.sleep(.1)
        originals = [Path(p['path']) for p in store.all('posters') if p['status']=='downloaded']
        server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(engine))
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=os.environ['POSTER_TEST_BROWSER'],headless=True)
                page = browser.new_page(viewport={'width':1365,'height':1000},reduced_motion='reduce')
                page.on('pageerror',lambda e:errors.append(str(e)))
                page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
                page.goto(f'http://127.0.0.1:{server.server_port}/#settings')
                page.locator('#deepseek_key').fill('synthetic-key')
                page.get_by_role('checkbox',name='启用 OCR 简体筛选与构图去重').check()
                page.get_by_role('button',name='保存设置',exact=True).click()
                page.get_by_role('status').filter(has_text='设置已保存').wait_for()
                page.screenshot(path=str(out/'curation-settings.png'),full_page=True)
                page.get_by_role('button',name='任务列表',exact=False).click()
                page.locator('.job').first.locator('summary',has_text='更多').click()
                page.get_by_role('button',name='重新精选',exact=True).click()
                page.locator('.job').first.locator('.job-top .badge').get_by_text('已完成',exact=True).wait_for(timeout=60000)
                page.screenshot(path=str(out/'curation-tasks.png'),full_page=True)
                page.get_by_role('button',name='海报库',exact=True).click()
                assert page.locator('.poster').count()==1
                page.locator('.poster img').first.evaluate('(img)=>img.decode()')
                page.screenshot(path=str(out/'curation-library.png'))
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='显示历史留存',exact=True).click()
                assert page.locator('.poster').count()==2
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='隐藏历史留存',exact=True).click()
                assert page.locator('.poster').count()==1
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='核查当前海报',exact=True).click()
                page.locator('.job').first.locator('.job-top .badge').get_by_text('已完成',exact=True).wait_for(timeout=60000)
                page.get_by_role('button',name='海报库',exact=True).click()
                assert page.locator('.poster').count()==1
                assert all(Path(poster['path']).is_file() for poster in store.all('posters') if poster['status']=='downloaded')
                page.get_by_role('button',name='原图',exact=True).click()
                page.locator('.debug-details summary').click()
                page.get_by_text('构图比对',exact=False).wait_for()
                page.get_by_text('文字识别',exact=True).wait_for()
                page.get_by_role('button',name='关闭',exact=True).click()
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='显示历史留存',exact=True).click()
                assert page.locator('.poster').count()==3
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='隐藏历史留存',exact=True).click()
                page.locator('summary',has_text='更多操作').click()
                page.get_by_role('button',name='补找简体中文',exact=True).click()
                page.locator('.job').first.locator('.job-top .badge').get_by_text('已完成',exact=True).wait_for(timeout=60000)
                page.get_by_role('button',name='海报库',exact=True).click()
                assert page.locator('.poster').count()==1
                assert not errors, errors
                browser.close()
            result={'result':'passed','console_errors':errors,'active_posters':1,'preserved_originals':2,
                    'upstream':'explicit synthetic service; real model quality is checked separately'}
            (out/'browser-curation-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps(result,ensure_ascii=False))
        finally:
            engine.stop.set();engine.wake.set();engine.thread.join(5)
            server.shutdown();server.server_close();upstream.close()


if __name__=='__main__':
    main()
