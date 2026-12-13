import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

import requests

from poster_downloader.core import Store,AppError,workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.lifecycle import BackendLease
from poster_downloader.legacy_bridge import LegacyClient,BridgeStore,LegacyEngine
from poster_downloader.server import make_handler
from poster_downloader.tests import test_workflows as workflows


class DesktopLifecycleTests(unittest.TestCase):
    def test_only_one_backend_owns_a_data_directory_and_releases_it(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as folder:
            store=Store(folder);first=BackendLease(store.directory);second=BackendLease(store.directory)
            first.acquire();first.publish(12345,True)
            try:
                with self.assertRaises(AppError):second.acquire()
                self.assertTrue(json.loads((store.directory/'backend-instance.json').read_text(encoding='utf-8'))['active'])
            finally:first.close()
            self.assertFalse(json.loads((store.directory/'backend-instance.json').read_text(encoding='utf-8'))['active'])
            second.acquire();second.close()

    def test_desktop_shutdown_requires_owner_and_pauses_pending_work(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as folder:
            store=Store(folder);engine=Engine(store,start_worker=False);job=engine.create_job('测试电影')
            stopped=threading.Event();server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(engine,stopped.set,'synthetic-owner'))
            threading.Thread(target=server.serve_forever,daemon=True).start();s=requests.Session();s.trust_env=False
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                token=s.get(base+'/api/bootstrap').json()['token']
                response=s.post(base+'/api/desktop/shutdown',headers={'X-App-Token':token,'X-Desktop-Owner':'wrong'},json={})
                self.assertEqual(response.status_code,403);self.assertFalse(stopped.is_set())
                self.assertEqual(store.get('jobs',job['id'])['status'],'queued')
                response=s.post(base+'/api/desktop/shutdown',headers={'X-App-Token':token,'X-Desktop-Owner':'synthetic-owner'},json={})
                self.assertEqual(response.status_code,200);self.assertTrue(stopped.wait(3))
                self.assertEqual(store.get('jobs',job['id'])['status'],'paused')
            finally:server.shutdown();server.server_close();s.close()

    def test_connecting_to_an_existing_worker_does_not_recover_its_running_items(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as folder:
            store=Store(folder);source=Engine(store,start_worker=False);job=source.create_job('测试电影')
            job['status']='running';store.put('jobs',job);item=store.all('items')[0];item['status']='reviewing';store.put('items',item)
            bridge=LegacyEngine(store,object())
            self.assertFalse(bridge.thread.is_alive())
            self.assertEqual(store.get('jobs',job['id'])['status'],'running')
            self.assertEqual(store.get('items',item['id'])['status'],'reviewing')


class DesktopBridgeWorkflowTests(unittest.TestCase):
    setUp=workflows.WorkflowTests.setUp
    tearDown=workflows.WorkflowTests.tearDown
    await_job=workflows.WorkflowTests.await_job
    start=workflows.WorkflowTests.start

    def test_bridge_reuses_existing_worker_for_review_settings_and_downloads(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(self.engine))
        threading.Thread(target=server.serve_forever,daemon=True).start();self.start()
        try:
            store=BridgeStore(self.store.directory)
            store.legacy=LegacyClient(f'http://127.0.0.1:{server.server_port}',store.directory,expected_port=server.server_port)
            bridge=LegacyEngine(store,store.legacy)
            job=bridge.create_job('同名作品','兼容桌面测试');item=self.await_job(job['id'])['items'][0]
            bridge.reject_option(item['id'],0)
            with self.assertRaises(AppError):bridge.confirm(item['id'],'TMDB','movie',3)
            bridge.confirm(item['id'],'TMDB','movie',4)
            result=self.await_job(job['id'])
            self.assertEqual(result['items'][0]['downloaded'],2)
            self.assertEqual(result['items'][0]['selected']['provider_id'],4)
            self.assertFalse(bridge.thread.is_alive())
            bridge.store.save_config({'use_bangumi':True})
            self.assertTrue(self.store.config()['use_bangumi'])
            self.assertTrue(bridge.store.config()['use_bangumi'])
        finally:server.shutdown();server.server_close()
