"""Click continue in a real browser, verify source calls and saved files stay unchanged."""
from pathlib import Path
import json
import os
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from playwright.sync_api import sync_playwright,expect
from poster_downloader.core import Store,workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.sources import Providers
from poster_downloader.server import make_handler
from poster_downloader.tests.fixture import FixtureNetwork,Upstream

out=root/'outputs/poster_downloader_evidence'
temp=workspace_temp_dir();os.environ.update(TEMP=str(temp),TMP=str(temp))
with tempfile.TemporaryDirectory(dir=temp) as directory:
    store=Store(directory);store.save_config({'tmdb_token':'synthetic-token','visual_dedup':False,'use_bangumi':False,'use_deepseek':False})
    upstream=Upstream();engine=Engine(store,start_worker=False)
    engine.providers=lambda jid=None:Providers(FixtureNetwork(store.config(),upstream.url,(lambda:engine.checkpoint(jid)) if jid else lambda:None))
    job=engine.create_job('测试剧集\n同名作品','继续下载流程测试')
    original=engine.download_group;paused=threading.Event();errors=[]
    def pause_once(item,work,season,pool,provider,task,**kwargs):
        result=original(item,work,season,pool,provider,task,**kwargs)
        if season==1 and not paused.is_set():
            paused.set();engine.control(task['id'],'pause')
        return result
    engine.download_group=pause_once;engine.thread.start()
    until=time.monotonic()+30
    while time.monotonic()<until:
        if paused.is_set() and store.all('items')[0]['status']=='queued':break
        time.sleep(.05)
    else:raise AssertionError('任务未暂停')
    saved={p['id']:(p['path'],Path(p['path']).stat().st_mtime_ns) for p in store.all('posters') if p['status']=='downloaded'}
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(engine))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
            page=browser.new_page(viewport={'width':1440,'height':1100},reduced_motion='reduce')
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('console',lambda message:errors.append(message.text) if message.type=='error' else None)
            page.goto(f'http://127.0.0.1:{server.server_port}/#tasks')
            expect(page.get_by_role('button',name='继续未完成',exact=True)).to_be_enabled()
            page.screenshot(path=str(out/'task-resume-paused.png'),full_page=True)
            upstream.hits.clear()
            page.get_by_role('button',name='继续未完成',exact=True).click()
            page.get_by_role('button',name='不是这个',exact=True).wait_for(timeout=30000)
            assert '/3/tv/2/images' not in upstream.hits
            assert '/3/tv/2/season/1/images' not in upstream.hits
            assert '/3/tv/2' not in upstream.hits
            assert '/3/tv/2/season/2/images' in upstream.hits
            for pid,(path,modified) in saved.items():
                assert store.get('posters',pid)['path']==path and Path(path).stat().st_mtime_ns==modified
            expect(page.locator('.job-items .item-row').first).to_contain_text('已保存 3 张')
            page.screenshot(path=str(out/'task-resume-await-confirmation.png'),full_page=True)
            page.locator('.match-choice').get_by_role('button',name='确认',exact=True).click()
            page.get_by_text('这一片单已处理完成，海报已保存到作品目录。',exact=True).wait_for(timeout=30000)
            expect(page.locator('.task-tabs [data-view="history"]')).to_have_class('active')
            expect(page.locator('.job-items .item-row')).to_have_count(2)
            page.screenshot(path=str(out/'task-resume-completed.png'),full_page=True)
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.screenshot(path=str(out/'task-resume-mobile.png'),full_page=True)
            assert not errors,errors
            browser.close()
        result={'result':'passed','continued_via_ui':True,'completed_seasons_not_refetched':True,'saved_files_not_rewritten':True,
                'await_confirmation_then_finish':True,'finished_task_stays_selected_in_history':True,'mobile_no_overflow':True,'console_errors':errors}
        (out/'task-resume-browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(result)
    finally:
        engine.stop.set();engine.wake.set();engine.thread.join(5)
        server.shutdown();server.server_close();upstream.close()
