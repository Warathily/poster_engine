"""Real browser interactions for reject, reload, reset, mobile layout and confirm."""
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from playwright.sync_api import sync_playwright,expect
from poster_downloader.core import Store,workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import FixtureNetwork,Upstream


def main():
    out=Path(__file__).resolve().parents[2]/'outputs'/'poster_downloader_evidence'
    temp=workspace_temp_dir();os.environ.update(TEMP=str(temp),TMP=str(temp));errors=[]
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        store=Store(directory);store.save_config({'tmdb_token':'synthetic-token','visual_dedup':False,'use_bangumi':False,'use_deepseek':False})
        upstream=Upstream();engine=Engine(store,start_worker=False)
        engine.providers=lambda jid=None:Providers(FixtureNetwork(store.config(),upstream.url,(lambda:engine.checkpoint(jid)) if jid else lambda:None))
        engine.thread.start();job=engine.create_job('同名作品')
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(engine));threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(executable_path=os.environ['POSTER_TEST_BROWSER'],headless=True)
                page=browser.new_page(viewport={'width':1365,'height':1100},reduced_motion='reduce')
                page.on('pageerror',lambda e:errors.append(str(e)));page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
                page.goto(f'http://127.0.0.1:{server.server_port}/#tasks')
                ticket=page.locator('.review-queue .match-ticket');expect(ticket).to_have_count(1,timeout=60000)
                expect(ticket).to_contain_text('2020-01-01');ticket.locator('.match-image img').evaluate('(img)=>img.decode()')
                page.screenshot(path=str(out/'identity-card-initial.png'),full_page=True,animations='disabled')
                ticket.get_by_role('button',name='不是这个',exact=True).click();expect(ticket).to_contain_text('2021-01-01')
                page.reload();expect(ticket).to_contain_text('2021-01-01')
                assert store.all('items')[0]['selected'] is None
                ticket.get_by_role('button',name='不是这个',exact=True).click();expect(ticket).to_contain_text('已排除本组全部条目')
                page.screenshot(path=str(out/'identity-card-exhausted.png'),full_page=True,animations='disabled')
                ticket.get_by_role('button',name='重新查看本组',exact=True).click();expect(ticket).to_contain_text('2020-01-01')
                page.set_viewport_size({'width':390,'height':844});ticket.locator('.match-image img').evaluate('(img)=>img.decode()')
                page.screenshot(path=str(out/'identity-card-mobile.png'),full_page=True,animations='disabled')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                page.set_viewport_size({'width':1365,'height':1100})
                ticket.get_by_role('button',name='详情',exact=True).click()
                dialog=page.get_by_role('dialog');dialog.get_by_role('button',name='不是这个',exact=True).click()
                expect(dialog).to_contain_text('2021-01-01');dialog.get_by_role('button',name='关闭',exact=True).click()
                expect(ticket).to_contain_text('2021-01-01')
                ticket.get_by_role('button',name='确认',exact=True).click();expect(ticket).to_have_count(0)
                page.locator('.job').first.locator('.job-top .badge').get_by_text('已完成',exact=True).wait_for(timeout=60000)
                selected=store.all('items')[0];assert selected['selected']['provider_id']==4 and selected['downloaded']==2
                assert store.mapping('同名作品')['provider_id']==4
                page.screenshot(path=str(out/'identity-card-confirmed.png'),full_page=True,animations='disabled')
                assert not errors,errors;browser.close()
            result={'result':'passed','rejection_persisted_after_reload':True,'all_rejected_reset':True,'dialog_and_queue_agree':True,
                    'mobile_no_overflow':True,'confirmed_provider_id':4,'downloaded_posters':2,'console_errors':errors}
            (out/'identity-card-browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(result)
        finally:
            engine.stop.set();engine.wake.set();engine.thread.join(5);server.shutdown();server.server_close();upstream.close()


if __name__=='__main__':main()
