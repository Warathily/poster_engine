"""Real Chrome workflow against a local app and explicitly synthetic upstream."""
from pathlib import Path
import json
import sys
import tempfile
import threading
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from http.server import ThreadingHTTPServer
from playwright.sync_api import sync_playwright
from poster_downloader.core import Store, workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import FixtureNetwork, Upstream


def main():
    output = Path(__file__).resolve().parents[2] / 'outputs' / 'poster_downloader_evidence'
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    temp_root = workspace_temp_dir()
    os.environ.update(TEMP=str(temp_root), TMP=str(temp_root))
    with tempfile.TemporaryDirectory(dir=temp_root) as directory:
        store = Store(directory)
        store.save_config({'tmdb_token': 'synthetic-browser-token', 'use_bangumi': False, 'use_deepseek': False, 'visual_dedup': False})
        upstream = Upstream()
        engine = Engine(store, start_worker=False)
        engine.providers = lambda jid=None: Providers(FixtureNetwork(store.config(), upstream.url, (lambda: engine.checkpoint(jid)) if jid else lambda: None))
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(engine))
        engine.thread.start()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=os.environ['POSTER_TEST_BROWSER'], headless=True)
                context = browser.new_context(viewport={'width': 1365, 'height': 1000}, device_scale_factor=1, reduced_motion='reduce')
                tab = context.new_page()
                tab.on('pageerror', lambda e: errors.append(str(e)))
                tab.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
                tab.goto(f'http://127.0.0.1:{server.server_port}')
                tab.get_by_role('heading', name='批量下载').wait_for()
                tab.locator('#batch-title').fill('合成测试 · 电影 / 同名 / 季度')
                tab.locator('#film-list').fill('测试电影\\同名作品\\测试剧集')
                tab.screenshot(path=str(output/'01-input.png'), full_page=True)
                tab.get_by_role('button', name='开始下载', exact=True).click()
                tab.get_by_role('button', name='暂停', exact=True).click()
                tab.get_by_text('已暂停', exact=True).wait_for()
                tab.get_by_role('button', name='继续', exact=True).click()
                tab.get_by_text('待处理', exact=True).wait_for(timeout=60000)
                tab.screenshot(path=str(output/'02-tasks.png'), full_page=True)
                tab.locator('.item-row').get_by_role('button', name='确认', exact=True).click()
                tab.get_by_role('dialog').get_by_role('button', name='确认', exact=True).wait_for()
                tab.screenshot(path=str(output/'03-confirm.png'), full_page=True)
                tab.get_by_role('dialog').get_by_role('button', name='不是这个', exact=True).click()
                tab.get_by_role('dialog').get_by_role('button', name='确认', exact=True).click()
                tab.get_by_text('待处理', exact=True).wait_for(timeout=30000)
                tab.get_by_role('button', name='海报库', exact=True).click()
                tab.locator('.poster').first.wait_for()
                tab.locator('.poster img').evaluate_all('(images) => images.forEach(i => { i.loading = "eager"; })')
                for image in tab.locator('.poster img').all():
                    image.evaluate('(img) => img.decode()')
                tab.screenshot(path=str(output/'04-library.png'), full_page=True)
                assert tab.locator('.flip-face img').count() >= 7
                tab.get_by_role('button', name='原图', exact=True).first.click()
                tab.locator('.detail-image').wait_for()
                tab.locator('.detail-image').evaluate('(img) => img.decode()')
                tab.screenshot(path=str(output/'05-original.png'), full_page=True)
                tab.get_by_role('button', name='关闭', exact=True).click()
                tab.get_by_role('button', name='软件设置', exact=True).click()
                tab.locator('#api_proxy').fill('http://127.0.0.1:7899')
                tab.get_by_role('button', name='保存设置', exact=True).click()
                tab.get_by_role('status').filter(has_text='设置已保存').wait_for()
                assert store.config()['api_proxy'] == 'http://127.0.0.1:7899'
                assert store.config()['tmdb_token'] == 'synthetic-browser-token'
                tab.reload()
                assert tab.locator('#api_proxy').input_value() == 'http://127.0.0.1:7899'
                tab.screenshot(path=str(output/'06-settings.png'), full_page=True)
                tab.set_viewport_size({'width':390,'height':844})
                tab.get_by_role('button', name='批量下载', exact=True).click()
                tab.screenshot(path=str(output/'07-mobile.png'), full_page=True)
                assert tab.evaluate('document.documentElement.scrollWidth <= innerWidth')
                assert not errors, errors
                context.close()
                browser.close()
            result = {'browser': 'local Chrome', 'result': 'passed', 'console_errors': errors,
                      'screenshots': 7, 'upstream': 'explicit synthetic HTTP fixture; not real media download verification'}
            (output/'browser-result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps(result, ensure_ascii=False))
        finally:
            engine.stop.set()
            engine.wake.set()
            engine.thread.join(5)
            server.shutdown()
            server.server_close()
            upstream.close()


if __name__ == '__main__':
    main()
