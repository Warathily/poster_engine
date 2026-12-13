import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import requests
from http.server import ThreadingHTTPServer

from poster_downloader.core import AppError, Interrupted, Store, parse_list, rank_images, workspace_temp_dir, WORKSPACE_ROOT
from poster_downloader.engine import Engine, collapse_warnings
from poster_downloader.server import make_handler
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import FixtureNetwork, Upstream


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=workspace_temp_dir())
        self.store = Store(self.temp.name)
        self.store.save_config({'tmdb_token': 'synthetic-test-token', 'use_bangumi': False, 'use_deepseek': False, 'visual_dedup': False})
        self.upstream = Upstream()
        self.engine = Engine(self.store, start_worker=False)
        self.engine.providers = lambda jid=None: Providers(FixtureNetwork(self.store.config(), self.upstream.url, (lambda: self.engine.checkpoint(jid)) if jid else lambda: None))

    def tearDown(self):
        self.engine.stop.set()
        self.engine.wake.set()
        if self.engine.thread.is_alive():
            self.engine.thread.join(5)
        self.upstream.close()
        self.temp.cleanup()

    def start(self):
        self.engine.thread.start()

    def await_job(self, jid, states=('completed', 'needs_attention'), seconds=30):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            job = self.store.get('jobs', jid)
            if job['status'] in states:
                return self.engine.report(jid)
            time.sleep(.05)
        self.fail('任务未在时限内到达预期状态')

    def test_movie_download_cap_report_and_retry(self):
        job = self.engine.create_job('测试电影')
        self.start()
        report = self.await_job(job['id'])
        success = [p for p in report['posters'] if p['status'] == 'downloaded']
        self.assertEqual(len(success), 2)
        self.assertTrue(all(Path(p['path']).is_file() and Path(p['thumbnail']).is_file() for p in success))
        self.assertTrue(all(p['version_status'] == '版本未确认' for p in success))
        self.assertEqual(report['items'][0]['status'], 'partial')
        self.assertTrue(any(p['status'] == 'failed' for p in report['posters']))
        self.engine.control(job['id'], 'retry')
        self.await_job(job['id'])
        self.assertEqual(len(list(Path(self.store.config()['output_dir']).rglob('*.png'))), 2)
        exported = self.engine.report(job['id'])
        self.assertNotIn('synthetic-test-token', json.dumps(exported))
        self.engine.write_report(job['id'])
        self.assertTrue(list((self.store.directory/'任务报告').glob('*.json')))

    def test_same_name_requires_confirmation_and_remembers_choice(self):
        job = self.engine.create_job('同名作品')
        self.start()
        report = self.await_job(job['id'])
        item = report['items'][0]
        self.assertEqual(item['status'], 'waiting')
        self.assertEqual(report['posters'], [])
        with self.assertRaises(AppError):
            self.engine.confirm(item['id'], 'TMDB', 'movie', 999)
        self.engine.confirm(item['id'], 'TMDB', 'movie', 4)
        done = self.await_job(job['id'])
        self.assertEqual(done['items'][0]['selected']['provider_id'], 4)
        self.assertEqual(done['items'][0]['status'], 'completed')
        self.assertEqual(Store(self.temp.name).mapping('同名作品')['provider_id'], 4)

    def test_retry_copies_archived_selection_back_into_the_movie_folder(self):
        job=self.engine.create_job('测试电影');self.start();report=self.await_job(job['id'])
        poster=next(p for p in report['posters'] if p['status']=='downloaded')
        history=self.store.directory/'历史留存';history.mkdir(exist_ok=True)
        saved=history/(poster['id']+Path(poster['path']).suffix)
        Path(poster['path']).rename(saved)
        poster.update(path=str(saved),selection_status='archived');self.store.put('posters',poster)
        self.engine.control(job['id'],'retry');self.await_job(job['id'])
        active=[p for p in self.store.all('posters') if p['status']=='downloaded' and p.get('selection_status')!='archived']
        self.assertEqual(len(active),2)
        self.assertTrue(all(Path(p['path']).parent.parent==Path(self.store.config()['output_dir']) for p in active))
        self.assertTrue(saved.is_file())
        self.assertEqual(self.store.get('posters',poster['id'])['selection_status'],'archived')

    def test_seasons_and_general_art_are_separate(self):
        job = self.engine.create_job('测试剧集')
        self.start()
        report = self.await_job(job['id'])
        results = report['items'][0]['season_results']
        self.assertEqual({r['season'] for r in results}, {None, 1, 2})
        self.assertEqual(next(r['available'] for r in results if r['season'] == 1), 4)
        self.assertEqual(next(r['downloaded'] for r in results if r['season'] == 1), 2)
        self.assertEqual(next(r['downloaded'] for r in results if r['season'] == 2), 0)
        self.assertFalse(any('/season/0/' in p for p in self.upstream.hits))
        self.assertTrue(any('第01季' in p['path'] for p in report['posters']))
        self.assertTrue(any('整剧封面' in p['path'] for p in report['posters']))

    def test_pause_and_restart_preserve_queue(self):
        job = self.engine.create_job('测试电影\\同名作品')
        self.engine.control(job['id'], 'pause')
        self.assertEqual(self.store.get('jobs', job['id'])['status'], 'paused')
        reloaded = Store(self.temp.name)
        recovery = Engine(reloaded, start_worker=False)
        self.assertEqual(len(recovery.snapshot()['items']), 2)
        recovery.control(job['id'], 'resume')
        Engine(reloaded, start_worker=False)
        self.assertEqual(reloaded.get('jobs', job['id'])['status'], 'paused')

    def test_resume_after_restart_skips_finished_season_requests(self):
        job=self.engine.create_job('测试剧集')
        original=self.engine.download_group
        paused=threading.Event()
        def pause_after_first_season(item,work,season,pool,provider,task,**kwargs):
            result=original(item,work,season,pool,provider,task,**kwargs)
            if season==1 and not paused.is_set():
                paused.set();self.engine.control(task['id'],'pause')
            return result
        self.engine.download_group=pause_after_first_season
        self.start()
        until=time.monotonic()+30
        while time.monotonic()<until:
            item=self.store.all('items')[0]
            if paused.is_set() and item['status']=='queued':break
            time.sleep(.05)
        else:self.fail('未在季度完成后暂停')
        saved=[p for p in self.store.all('posters') if p['status']=='downloaded']
        paths={p['id']:(p['path'],Path(p['path']).stat().st_mtime_ns) for p in saved}
        self.engine.stop.set();self.engine.wake.set();self.engine.thread.join(5)
        self.engine=Engine(Store(self.temp.name),start_worker=False)
        self.engine.providers=lambda jid=None:Providers(FixtureNetwork(self.store.config(),self.upstream.url,(lambda:self.engine.checkpoint(jid)) if jid else lambda:None))
        self.upstream.hits.clear()
        self.engine.control(job['id'],'resume');self.start()
        report=self.await_job(job['id'])
        self.assertEqual(report['items'][0]['status'],'completed')
        self.assertNotIn('/3/tv/2/images',self.upstream.hits)
        self.assertNotIn('/3/tv/2/season/1/images',self.upstream.hits)
        self.assertNotIn('/3/tv/2',self.upstream.hits)
        self.assertIn('/3/tv/2/season/2/images',self.upstream.hits)
        for pid,(path,modified) in paths.items():
            self.assertEqual(self.store.get('posters',pid)['path'],path)
            self.assertEqual(Path(path).stat().st_mtime_ns,modified)

    def test_resume_after_selection_does_not_repeat_review(self):
        self.store.save_config({'visual_dedup':True,'deepseek_key':'synthetic-key'})
        job=self.engine.create_job('同名作品',selections={'同名作品':{'provider':'TMDB','media_type':'movie','provider_id':3,'title':'同名作品','original_title':'同名作品','date':'2020-01-01','source_url':'https://www.themoviedb.org/movie/3'}})
        item=self.store.all('items')[0]
        provider=self.engine.providers(job['id'])
        download=provider.net.download
        paused=False
        def pause_on_final_download(url):
            nonlocal paused
            if not paused and '/original/' in url:
                paused=True;self.engine.control(job['id'],'pause');raise Interrupted()
            return download(url)
        # Stop precisely after selection, not while OCR is obtaining its own input.
        from unittest.mock import patch
        from poster_downloader.curation import Curator
        select=Curator.select
        def select_then_pause(curator,pool,work):
            result=select(curator,pool,work)
            provider.net.download=pause_on_final_download
            return result
        with patch.object(Curator,'select',select_then_pause):
            with self.assertRaises(Interrupted):self.engine.process_item(item,provider,job)
        self.assertTrue(paused)
        self.engine.control(job['id'],'resume')
        provider.net.download=download
        with patch.object(Curator,'select',side_effect=AssertionError('重复执行了已完成的筛选')):
            self.engine.process_item(self.store.get('items',item['id']),provider,self.store.get('jobs',job['id']))
        self.assertGreater(self.store.get('items',item['id'])['downloaded'],0)

    def test_resume_repairs_only_the_missing_saved_file(self):
        from urllib.parse import urlparse
        job=self.engine.create_job('同名作品',selections={'同名作品':{'provider':'TMDB','media_type':'movie','provider_id':3,'title':'同名作品','original_title':'同名作品','date':'2020-01-01','source_url':'https://www.themoviedb.org/movie/3'}})
        item=self.store.all('items')[0];provider=self.engine.providers(job['id'])
        self.engine.process_item(item,provider,job)
        posters=[p for p in self.store.all('posters') if p['status']=='downloaded']
        missing,kept=posters
        original_time=Path(kept['path']).stat().st_mtime_ns
        Path(missing['path']).unlink()
        item=self.store.get('items',item['id']);item['status']='queued';self.store.put('items',item)
        self.upstream.hits.clear()
        self.engine.process_item(item,self.engine.providers(job['id']),job)
        self.assertEqual(self.upstream.hits,[urlparse(missing['url']).path])
        self.assertTrue(Path(missing['path']).is_file())
        self.assertEqual(Path(kept['path']).stat().st_mtime_ns,original_time)
        self.assertEqual(len(list(Path(job['output_dir']).rglob('*.png'))),2)

    def test_repeated_resume_does_not_requeue_work_while_running(self):
        job=self.engine.create_job('测试电影\\测试剧集');job['status']='running';self.store.put('jobs',job)
        first,second=self.store.all('items')
        first['status']='partial';second['status']='reviewing'
        self.store.put('items',first);self.store.put('items',second)
        result=self.engine.control(job['id'],'resume')
        self.assertEqual(result['status'],'running')
        self.assertEqual(self.store.get('items',first['id'])['status'],'partial')
        self.assertEqual(self.store.get('items',second['id'])['status'],'reviewing')

    def test_old_task_restores_cleared_season_results_without_rechecking_saved_seasons(self):
        self.store.save_config({'visual_dedup':True,'deepseek_key':'synthetic-key'})
        self.upstream.ocr_text='电影海报'
        job=self.engine.create_job('测试剧集');item=self.store.all('items')[0]
        self.engine.process_item(item,self.engine.providers(job['id']),job)
        item=self.store.get('items',item['id']);item.pop('download_plan');item['season_results']=[];item['status']='queued'
        self.store.put('items',item);self.upstream.hits.clear();calls=self.upstream.ocr_calls
        self.engine.process_item(item,self.engine.providers(job['id']),job)
        self.assertNotIn('/3/tv/2',self.upstream.hits)
        self.assertNotIn('/3/tv/2/images',self.upstream.hits)
        self.assertNotIn('/3/tv/2/season/1/images',self.upstream.hits)
        self.assertEqual(self.upstream.ocr_calls,calls)

    def test_explicit_source_identity_only(self):
        images = [dict(source='A', source_id='1', url='https://example.com/1', width=100, height=200),
                  dict(source='A', source_id='1', url='https://example.com/2', width=200, height=400),
                  dict(source='B', source_id='1', url='https://example.com/3', width=200, height=400)]
        result = rank_images(images, ['US'])
        self.assertEqual(len(result), 2)
        self.assertIn('https://example.com/2', [r['url'] for r in result])
        self.assertIn('https://example.com/3', [r['url'] for r in result])

    def test_api_settings_persistence_and_request_protection(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.engine))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        session = requests.Session()
        session.trust_env = False
        try:
            boot = session.get(url+'/api/bootstrap').json()
            self.assertNotIn('synthetic-test-token', json.dumps(boot))
            self.assertEqual(session.post(url+'/api/jobs', json={'text':'测试电影'}).status_code, 403)
            headers = {'X-App-Token': boot['token']}
            result = session.post(url+'/api/settings', headers=headers, json={'tmdb_token':'', 'api_proxy':'http://127.0.0.1:7899'})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(Store(self.temp.name).config()['tmdb_token'], 'synthetic-test-token')
            self.assertEqual(session.post(url+'/api/jobs', headers=headers, json={'text':'测试电影\\同名作品'}).status_code, 201)
            self.assertEqual(len(session.get(url+'/api/state').json()['items']), 2)
            self.assertEqual(session.post(url+'/api/settings', headers=headers, json={'output_dir':'relative/path'}).status_code, 400)
            self.assertEqual(session.post(url+'/api/jobs', headers={**headers,'Origin':'https://example.com'}, json={'text':'测试电影'}).status_code, 403)
        finally:
            session.close()
            server.shutdown()
            server.server_close()

    def test_input_does_not_strip_or_rewrite_titles(self):
        self.assertEqual(parse_list('捕蝇纸\\降临\n升级;捕蝇纸'), ['捕蝇纸','降临','升级'])
        self.assertEqual(parse_list('Movie (2020)\nmovie'), ['Movie (2020)','movie'])
        with self.assertRaises(AppError):
            parse_list('  ')

    def test_poster_review_rejection_persists_and_confirmation_resumes_download(self):
        job=self.engine.create_job('同名作品');self.start();report=self.await_job(job['id'])
        item=report['items'][0];self.assertEqual(item['status'],'waiting')
        # Existing saved searches may not yet contain the preview URL.
        for option in item['options']:option.pop('poster_preview_url',None)
        self.store.put('items',item)
        preview=self.engine.option_poster(item['id'],0)
        self.assertTrue(preview.is_file())
        self.assertTrue(preview.is_relative_to(self.store.directory/'match_previews'))
        self.assertEqual(self.store.all('posters'),[])
        self.engine.reject_option(item['id'],0)
        persisted=Store(self.temp.name).get('items',item['id'])
        self.assertEqual(persisted['rejected_options'],[{'provider':'TMDB','media_type':'movie','provider_id':3}])
        self.assertEqual(persisted['status'],'waiting')
        with self.assertRaises(AppError):self.engine.confirm(item['id'],'TMDB','movie',3)
        self.engine.confirm(item['id'],'TMDB','movie',4)
        result=self.await_job(job['id'])
        self.assertEqual(result['items'][0]['selected']['provider_id'],4)
        self.assertEqual(result['items'][0]['downloaded'],2)
        self.assertEqual(self.store.mapping('同名作品')['provider_id'],4)

    def test_review_reset_and_new_search_restore_options_without_selecting(self):
        job=self.engine.create_job('同名作品');self.start();item=self.await_job(job['id'])['items'][0]
        with self.assertRaises(AppError):self.engine.reject_option(item['id'],999)
        with self.assertRaises(AppError):self.engine.option_poster(item['id'],-1)
        self.engine.reject_option(item['id'],0);self.engine.reject_option(item['id'],0)
        self.assertEqual(len(self.store.get('items',item['id'])['rejected_options']),1)
        self.engine.reject_option(item['id'],1)
        self.assertEqual(len(self.store.get('items',item['id'])['rejected_options']),2)
        self.engine.reset_options(item['id'])
        self.assertEqual(self.store.get('items',item['id'])['rejected_options'],[])
        self.engine.reject_option(item['id'],0)
        result=self.engine.search_item(item['id'],'同名作品')
        self.assertEqual(result['rejected_options'],[])
        self.assertEqual(result['status'],'waiting')
        self.assertIsNone(result['selected'])
        self.assertIsNone(self.store.mapping('同名作品'))

    def test_data_and_output_paths_must_stay_in_workspace(self):
        outside = WORKSPACE_ROOT.parent / 'poster_downloader_external_test'
        with self.assertRaises(AppError):
            Store(outside)
        with self.assertRaises(AppError):
            self.store.save_config({'output_dir':str(outside)})
        self.assertTrue(Path(self.store.config()['output_dir']).is_relative_to(WORKSPACE_ROOT))

    def test_alias_requires_literal_source_evidence(self):
        cfg = dict(self.store.config(), use_deepseek=True, deepseek_key='synthetic-key')
        provider = Providers(FixtureNetwork(cfg, self.upstream.url))
        result = provider.resolve_aliases('测试译名')
        self.assertEqual(result['aliases'][0]['name'], 'Test Original')
        self.assertTrue(result['evidence'])
        self.upstream.model_answer['aliases'][0]['quote'] = '没有出现在资料正文中的引用'
        self.assertEqual(provider.resolve_aliases('测试译名')['aliases'], [])

    def test_fanart_uses_external_tvdb_identity_and_explicit_season(self):
        provider = Providers(FixtureNetwork(dict(self.store.config(), fanart_key='synthetic-key'), self.upstream.url))
        movie, warnings = provider.fanart_posters({'media_type':'movie','provider_id':1})
        self.assertEqual(movie[0]['source_id'], 'fanart-1')
        show, warnings = provider.fanart_posters({'media_type':'tv','provider_id':2})
        self.assertEqual(len(show), 1)
        self.assertEqual(show[0]['season'], 2)
        self.assertIsNone(show[0]['region'])
        self.assertIn('/v3.2/tv/42', self.upstream.hits)

    def test_collapse_warnings_and_hide_job_preserves_posters(self):
        self.assertEqual(collapse_warnings(['错误A', '错误B', '错误A', '错误A']), ['错误A（3 次）', '错误B'])
        job = self.engine.create_job('测试电影')
        self.start()
        self.await_job(job['id'])
        self.assertEqual(len(self.engine.snapshot()['jobs']), 1)
        hidden = self.engine.hide_job(job['id'])
        self.assertTrue(hidden['archived'])
        snap = self.engine.snapshot()
        self.assertEqual(snap['jobs'], [])
        self.assertEqual(snap['items'], [])
        self.assertEqual(len([p for p in snap['posters'] if p['status'] == 'downloaded']), 2)


if __name__ == '__main__':
    unittest.main()
