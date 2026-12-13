"""Home task visibility, measured progress, collapsible logs and input preservation."""
from pathlib import Path
import json
import os
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from playwright.sync_api import sync_playwright,expect
from poster_downloader.core import Store,workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler

out=root/'outputs/poster_downloader_evidence'
temp=workspace_temp_dir();os.environ.update(TEMP=str(temp),TMP=str(temp))
with tempfile.TemporaryDirectory(dir=temp) as directory:
    store=Store(directory);store.save_config({'tmdb_token':'synthetic-token'})
    engine=Engine(store,start_worker=False)
    job=engine.create_job('测试剧集','首页进度测试');job['status']='running';store.put('jobs',job)
    item=store.all('items')[0]
    item.update(status='reviewing',active_season=2,
        selected={'provider':'TMDB','media_type':'tv','provider_id':2,'title':'测试剧集','original_title':'Test Series',
                  'date':'2020-01-01','source_url':'https://example.com/test','seasons':[{'season_number':1},{'season_number':2}]},
        season_results=[{'season':1,'downloaded':0,'available':101,'failed':False}],
        curation_results=[{'season':1,'ocr_checked':3,'ocr_errors':0,'selected':0,'ocr_excluded':3,'source_total':101,'unreviewed_by_source_language':98,'decisions':[]}],
        curation_progress={'season':2,'stage':'ocr','ocr_checked':1,'eligible':6})
    store.put('items',item)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(engine));threading.Thread(target=server.serve_forever,daemon=True).start()
    errors=[]
    try:
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
            page=browser.new_page(viewport={'width':1440,'height':1100})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('console',lambda message:errors.append(message.text) if message.type=='error' else None)
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            expect(page.get_by_role('heading',name='首页',exact=True)).to_be_visible()
            expect(page.locator('.job')).to_be_visible()
            expect(page.locator('#film-list')).not_to_be_visible()
            bar=page.locator(f'[data-progress-key="job-{job["id"]}"]')
            assert abs(float(bar.get_attribute('data-value'))-100/3)<.01
            expect(page.locator('.job-live-status')).to_contain_text('第 2 季')
            page.screenshot(path=str(out/'home-progress-running.png'),full_page=True)
            page.locator('.item-row [data-action="item"]').click()
            log=page.locator('.processing-log')
            expect(log.locator('.evidence').first).not_to_be_visible()
            expect(page.locator('[data-live-item]')).to_contain_text('第 2 季')
            log.locator('summary').first.click()
            page.wait_for_timeout(70)
            motion=log.evaluate("el=>el.getAnimations().find(a=>a.id==='flow-collapse-motion')?.effect.getTiming()")
            assert motion and motion['duration']==300 and motion['easing']=='cubic-bezier(0.2, 0.8, 0.2, 1)'
            log.locator('summary').first.click();page.wait_for_timeout(40);log.locator('summary').first.click()
            expect(log.locator('.evidence').first).to_be_visible()
            page.wait_for_timeout(340)
            page.screenshot(path=str(out/'home-processing-log.png'),full_page=True)
            # Real persisted state advances; an open log must not be torn down by polling.
            item['season_results'].append({'season':2,'downloaded':0,'available':10,'failed':False})
            item['curation_results'].append({'season':2,'ocr_checked':3,'ocr_errors':0,'selected':0})
            item['status']='completed';store.put('items',item)
            job['status']='completed';store.put('jobs',job)
            expect(page.locator('[data-live-item] > strong')).to_have_text('已完成',timeout=7000)
            assert log.get_attribute('open') is not None
            page.get_by_role('button',name='关闭弹窗',exact=True).click()
            expect(bar).to_have_attribute('data-value','100')
            page.get_by_role('button',name='新建片单',exact=True).click()
            page.locator('#film-list').fill('保留我的片单草稿')
            # A changed job creates a poll update while the user is typing.
            job['note']='synthetic poll update';store.put('jobs',job)
            page.wait_for_timeout(2400)
            expect(page.locator('#film-list')).to_have_value('保留我的片单草稿')
            expect(page.locator('#film-list')).to_be_focused()
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.screenshot(path=str(out/'home-progress-mobile.png'),full_page=True)
            page.emulate_media(reduced_motion='reduce')
            page.locator('.new-list > summary').press('Enter')
            expect(page.locator('#film-list')).not_to_be_visible()
            assert not errors,errors
            browser.close()
        result={'result':'passed','home_shows_tasks':True,'progress_follows_stored_seasons':True,'logs_start_collapsed':True,
                'log_animation_300ms_bezier_and_reversible':True,'live_dialog_preserves_expanded_log':True,
                'polling_preserves_draft_and_focus':True,'mobile_no_overflow':True,'reduced_motion_supported':True,'console_errors':errors}
        (out/'home-progress-browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(result)
    finally:
        server.shutdown();server.server_close()
