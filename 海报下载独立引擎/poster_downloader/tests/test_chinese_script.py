import tempfile
import unittest

from poster_downloader.core import AppError,Store,workspace_temp_dir
from poster_downloader.curation import Curator
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import Upstream,FixtureNetwork


class ChineseScriptTests(unittest.TestCase):
    def check_script(self,script,evidence,text='电影海报',certain=True):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store=Store(temp);store.save_config({'deepseek_key':'synthetic-key'});upstream=Upstream()
            try:
                upstream.ocr_text=text
                upstream.version_override={'results':[{'index':0,'is_movie_poster':True,'version_language':'zh','certain':True,'title_text':text,'main_text':[],'evidence':[text],'reason':'中文逐字证据'}]}
                upstream.script_override={'results':[{'index':0,'script':script,'certain':certain,'evidence':evidence,'reason':'图片实际字形证据'}]}
                image={'source':'Test','source_id':'1','url':upstream.url+'/original/1.png','language':'zh','width':420,'height':630}
                return Curator(store,Providers(FixtureNetwork(store.config(),upstream.url))).select([image],{'title':'测试','original_language':'en'})
            finally:upstream.close()

    def test_traditional_chinese_is_excluded_even_when_language_is_zh(self):
        selected,report=self.check_script('traditional',['人類升級'],'人類升級')
        self.assertEqual(selected,[])
        self.assertEqual(report['decisions'][0]['chinese_script_review']['script'],'traditional')

    def test_visual_traditional_is_excluded_even_when_ocr_normalizes_to_simplified(self):
        selected,report=self.check_script('traditional',['升級'],'升级')
        self.assertEqual(selected,[])
        self.assertEqual(report['ocr_excluded'],1)

    def test_mixed_shared_and_uncertain_characters_are_not_proof_of_simplified(self):
        for script,evidence,certain in [('mixed',['赛道狂人','撼動全球'],True),('shared',['利刃出鞘'],True),('unclear',[],False)]:
            with self.subTest(script=script):
                selected,_=self.check_script(script,evidence,certain=certain)
                self.assertEqual(selected,[])

    def test_only_confirmed_simplified_is_retained_with_its_visual_evidence(self):
        selected,_=self.check_script('simplified',['电影海报'])
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]['chinese_script_review']['evidence'],['电影海报'])

    def test_invalid_script_response_is_a_retryable_error(self):
        with self.assertRaises(AppError):self.check_script('simplified',[])
