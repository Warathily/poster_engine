import tempfile
import unittest
from pathlib import Path

from poster_downloader.core import AppError,Store,workspace_temp_dir
from poster_downloader.ocr import PosterOCR
from poster_downloader.curation import Curator
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import Upstream,FixtureNetwork
from poster_downloader.tests import test_workflows as workflows


class OCRTests(unittest.TestCase):
    def test_original_scripts_are_not_mistaken_for_textless_posters(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                for language,text in [('ar','ملصق فيلم'),('el','Αφίσα ταινίας')]:
                    with self.subTest(language=language):
                        upstream.ocr_text=text
                        upstream.version_override={'results':[{'index':0,'is_movie_poster':True,
                            'version_language':language,'certain':True,'title_text':text,'main_text':[],
                            'evidence':[text],'reason':'OCR 原文明确包含原始语言文字'}]}
                        image={'source':'Test','source_id':language,'url':upstream.url+'/original/1.png'}
                        gate=PosterOCR(store,FixtureNetwork(store.config(),upstream.url),('zh',language))
                        approved,rejected=gate.check([image])
                        self.assertEqual(rejected,[])
                        self.assertEqual(len(approved),1)
                        self.assertEqual(approved[0]['retained_language'],language)
            finally:upstream.close()

    def test_source_english_does_not_override_foreign_or_unconfirmed_ocr(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'})
            upstream=Upstream()
            try:
                image={'source':'Test','source_id':'1','url':upstream.url+'/original/1.png','language':'en','width':420,'height':630}
                upstream.ocr_text='РУССКИЙ ПЛАКАТ'
                chosen,report=Curator(store,Providers(FixtureNetwork(store.config(),upstream.url))).select([image],{'title':'测试','original_language':'en'})
                self.assertEqual(chosen,[])
                self.assertEqual(report['ocr_excluded'],1)
                self.assertEqual(report['decisions'][0]['ocr_result']['text'],'РУССКИЙ ПЛАКАТ')
                # A differently identified image containing only actor text is also excluded.
                upstream.ocr_text='ACTOR NAME';image=dict(image,source_id='2',url=upstream.url+'/original/2.png',language=None)
                chosen,report=Curator(store,Providers(FixtureNetwork(store.config(),upstream.url))).select([image],{'title':'测试'})
                self.assertEqual(chosen,[])
                self.assertEqual(report['decisions'][0]['language'],'unclear')
            finally:upstream.close()

    def test_original_language_outside_cjk_is_allowed_as_fallback(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                upstream.ocr_text='РУССКИЙ ПЛАКАТ'
                upstream.version_override={'results':[{'index':0,'is_movie_poster':True,'version_language':'ru','certain':True,
                    'title_text':upstream.ocr_text,'main_text':[],'evidence':[upstream.ocr_text],'reason':'原始语言俄语，有逐字证据'}]}
                image={'source':'Test','source_id':'1','url':upstream.url+'/original/1.png','language':None,'width':420,'height':630}
                chosen,report=Curator(store,Providers(FixtureNetwork(store.config(),upstream.url))).select([image],{'title':'测试','original_language':'ru'})
                self.assertEqual(len(chosen),1)
                self.assertEqual(chosen[0]['retained_language'],'ru')
            finally:upstream.close()

    def test_japanese_ocr_overrides_wrong_source_tag_and_reuses_recognition(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                upstream.ocr_text='映画ポスター'
                image={'source':'Test','source_id':'1','url':upstream.url+'/original/1.png','language':'ru','width':420,'height':630}
                gate=PosterOCR(store,FixtureNetwork(store.config(),upstream.url))
                approved,rejected=gate.check([image])
                self.assertEqual(rejected,[])
                self.assertEqual(approved[0]['retained_language'],'ja')
                self.assertEqual(approved[0]['ocr_review']['evidence'],['映画ポスター'])
                calls=upstream.ocr_calls
                gate.check([image])
                self.assertEqual(upstream.ocr_calls,calls)
            finally:upstream.close()

    def test_incomplete_ocr_can_be_retried_without_reusing_truncation(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                image={'source':'Test','source_id':'1','url':upstream.url+'/original/1.png'}
                gate=PosterOCR(store,FixtureNetwork(store.config(),upstream.url));upstream.ocr_finish_reason='length'
                with self.assertRaises(AppError):gate.recognize(image)
                upstream.ocr_finish_reason='stop'
                self.assertEqual(gate.recognize(image)['text'],'TEST POSTER')
            finally:upstream.close()

    def test_version_evidence_must_exist_in_actual_ocr(self):
        row={'index':0,'is_movie_poster':True,'version_language':'en','certain':True,'title_text':'INVENTED TITLE',
             'main_text':[],'evidence':['INVENTED TITLE'],'reason':'not present'}
        with self.assertRaises(AppError):PosterOCR.validate_versions({'results':[row]},[{'ocr_result':{'text':'ACTOR NAME'}}])

    def test_truncated_recognition_retries_smaller_copy_before_acceptance(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                upstream.ocr_finish_reasons=['length','stop']
                gate=PosterOCR(store,FixtureNetwork(store.config(),upstream.url))
                result=gate.recognize({'source':'Test','source_id':'1','url':upstream.url+'/original/1.png'})
                self.assertEqual(upstream.ocr_calls,2)
                self.assertEqual(result['finish_reason'],'stop')
                self.assertEqual(result['input_max_edge'],780)
            finally:upstream.close()


class ExistingOCRWorkflowTests(unittest.TestCase):
    setUp=workflows.WorkflowTests.setUp
    tearDown=workflows.WorkflowTests.tearDown
    start=workflows.WorkflowTests.start
    await_job=workflows.WorkflowTests.await_job

    def test_rejected_versions_leave_no_active_images_and_preserve_originals(self):
        job=self.engine.create_job('测试电影');self.start();report=self.await_job(job['id'])
        paths=[Path(p['path']) for p in report['posters'] if p['status']=='downloaded']
        self.store.save_config({'deepseek_key':'synthetic-key','visual_dedup':True});self.upstream.ocr_text='РУССКИЙ ПЛАКАТ'
        audit=self.engine.ocr_current();result=self.await_job(audit['id'],seconds=60)
        self.assertEqual(result['job']['status'],'completed')
        self.assertEqual(result['items'][0]['downloaded'],0)
        active=[p for p in self.store.all('posters') if p['status']=='downloaded' and p.get('selection_status')!='archived']
        self.assertEqual(active,[])
        self.assertTrue(all(Path(p['path']).exists() for p in self.store.all('posters') if p['item_id']==report['items'][0]['id']))

    def test_ocr_errors_keep_existing_collection_available(self):
        job=self.engine.create_job('测试电影');self.start();report=self.await_job(job['id'])
        self.store.save_config({'deepseek_key':'synthetic-key','visual_dedup':True});self.upstream.ocr_error=True
        audit=self.engine.ocr_current();result=self.await_job(audit['id'],seconds=60)
        self.assertEqual(result['job']['status'],'needs_attention')
        active=[p for p in self.store.all('posters') if p['status']=='downloaded' and p.get('selection_status')!='archived']
        self.assertEqual(len(active),2)

    def test_empty_and_numeric_ocr_skip_llm_version_calls(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                gate=PosterOCR(store,FixtureNetwork(store.config(),upstream.url))
                for text in ('', '   ', '1', '2024'):
                    with self.subTest(text=text):
                        upstream.ocr_text=text
                        upstream.version_override={'results':[]}  # Would fail validation if LLM were called.
                        img={'source':'Test','source_id':repr(text),'url':upstream.url+'/original/1.png'}
                        approved,rejected=gate.check([img])
                        self.assertEqual(approved,[])
                        self.assertEqual(rejected[0]['language'],'none')
            finally:upstream.close()
