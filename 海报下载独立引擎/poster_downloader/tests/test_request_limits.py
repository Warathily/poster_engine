import tempfile
import threading
import time
import unittest

from poster_downloader.core import AppError,Store,workspace_temp_dir
from poster_downloader.sources import Providers
from poster_downloader.curation import Curator
from poster_downloader.engine import Engine
from poster_downloader.tests.fixture import FixtureNetwork,Upstream


class RequestLimitsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=workspace_temp_dir())
        self.store=Store(self.temp.name)
        self.store.save_config({'tmdb_token':'synthetic-token','deepseek_key':'synthetic-key'})
        self.upstream=Upstream()

    def tearDown(self):
        self.upstream.close();self.temp.cleanup()

    def provider(self):
        return Providers(FixtureNetwork(self.store.config(),self.upstream.url),self.store)

    def test_metadata_cache_survives_provider_restart_and_expires(self):
        first=self.provider().tmdb('/tv/2',language='zh-CN')
        again=self.provider().tmdb('/tv/2',language='zh-CN')
        self.assertEqual(first,again)
        self.assertEqual(self.upstream.hits.count('/3/tv/2'),1)
        key={'path':'/tv/2','params':{'language':'zh-CN'}}
        self.store.cache('tmdb_metadata',key,{'saved_at':0,'response':first})
        self.provider().tmdb('/tv/2',language='zh-CN')
        self.assertEqual(self.upstream.hits.count('/3/tv/2'),2)
        self.provider().tmdb('/tv/2',language='en-US')
        self.assertEqual(self.upstream.hits.count('/3/tv/2'),3)

    def test_parallel_identical_queries_share_one_response_and_errors_are_not_cached(self):
        results=[];errors=[]
        def query():
            try:results.append(self.provider().tmdb('/tv/2'))
            except Exception as error:errors.append(error)
        threads=[threading.Thread(target=query) for _ in range(3)]
        for thread in threads:thread.start()
        for thread in threads:thread.join(10)
        self.assertEqual(errors,[]);self.assertEqual(len(results),3)
        self.assertEqual(self.upstream.hits.count('/3/tv/2'),1)
        for _ in range(2):
            with self.assertRaises(AppError):self.provider().tmdb('/missing-test-resource')
        self.assertEqual(self.upstream.hits.count('/3/missing-test-resource'),2)

    def test_metadata_requests_are_paced_between_instances(self):
        dispatches=[]
        class RecordedNetwork(FixtureNetwork):
            def request(self,method,url,**kwargs):
                dispatches.append(time.monotonic())
                return super().request(method,url,**kwargs)
        # Measure dispatch, since server thread scheduling can shift arrival times.
        for path in ('/tv/2','/movie/1','/configuration'):
            Providers(RecordedNetwork(self.store.config(),self.upstream.url),self.store).tmdb(path)
        self.assertEqual(len(dispatches),3)
        self.assertTrue(all(b-a>=.49 for a,b in zip(dispatches,dispatches[1:])),dispatches)
        self.assertEqual(len(self.upstream.hits),3)

    def test_explicit_connection_test_bypasses_metadata_cache(self):
        self.provider().tmdb('/configuration')
        self.provider().tmdb('/configuration')
        self.assertEqual(self.upstream.hits.count('/3/configuration'),1)
        self.provider().tmdb('/configuration',use_cache=False)
        self.assertEqual(self.upstream.hits.count('/3/configuration'),2)

    def test_large_source_pool_does_not_trigger_unbounded_ocr(self):
        self.upstream.ocr_text=''
        pool=[{'source':'Test','source_id':str(i),'url':self.upstream.url+f'/original/{i+1}.png',
               'language':language,'width':420,'height':630,'season':None,'design_status':'unconfirmed'}
              for i,language in enumerate(['zh']*40+[None]*40+['en']*40)]
        selected,result=Curator(self.store,self.provider()).select(pool,{'title':'测试电影','original_language':'en'})
        self.assertEqual(selected,[])
        self.assertEqual(result['ocr_checked'],22)
        self.assertEqual(self.upstream.ocr_calls,22)
        self.assertEqual(result['source_total'],120)
        self.assertEqual(result['unreviewed_by_source_language'],98)

    def test_progress_keeps_incomplete_series_cover_in_remaining_work(self):
        engine=Engine(self.store,start_worker=False);job=engine.create_job('测试剧集')
        item=self.store.all('items')[0]
        item.update(status='partial',selected={'media_type':'tv','seasons':[{'season_number':1},{'season_number':2}]},
                    season_results=[{'season':number,'downloaded':0,'failed':False} for number in (1,2)],
                    curation_results=[{'season':number,'selected':0,'ocr_checked':1,'ocr_errors':0} for number in (1,2)])
        self.store.put('items',item)
        progress=engine.snapshot()['items'][0]['resume_progress']
        self.assertEqual(progress['groups_done'],2)
        self.assertEqual(progress['groups_total'],3)


if __name__=='__main__':unittest.main()
