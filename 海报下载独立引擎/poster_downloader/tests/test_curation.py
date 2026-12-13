import tempfile
import unittest
from pathlib import Path

from poster_downloader.core import AppError, Store, workspace_temp_dir
from poster_downloader.curation import Curator, allowed_languages, choose_members
from poster_downloader.sources import Providers
from poster_downloader.tests.fixture import FixtureNetwork, Upstream
from poster_downloader.tests import test_workflows as workflows


class CurationTests(unittest.TestCase):
    def test_chinese_only_when_available_and_original_only_as_fallback(self):
        self.assertEqual(allowed_languages({'original_language':'fr'}), ['zh','fr'])
        groups = {'first': {'members': {'zh':{'url':'zh1'},'en':{'url':'en'},'fr':{'url':'fr1'}}},
                  'second': {'members': {'zh':{'url':'zh2'},'fr':{'url':'fr2'}}},
                  'third': {'members': {'zh':{'url':'zh3'}}}}
        self.assertEqual([r['url'] for r in choose_members(groups,['zh','fr'])], ['zh1','zh2'])
        self.assertEqual([r['url'] for r in choose_members({'one':groups['first']},['zh','fr'])], ['zh1'])
        self.assertEqual([r['url'] for r in choose_members({'only':{'members':{'fr':{'url':'fr'}}}},['zh','fr'])], ['fr'])
        self.assertEqual(choose_members({'other':{'members':{'en':{'url':'en'}}}},['zh','fr']), [])

    def test_model_comparison_filters_languages_and_reuses_exact_inputs(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store = Store(temp)
            store.save_config({'deepseek_key':'synthetic-key'})
            upstream = Upstream()
            try:
                provider = Providers(FixtureNetwork(store.config(), upstream.url))
                pool = [dict(source='Test',source_id=str(i),url=upstream.url+f'/original/{i+1}.png',
                             language=lang,width=420,height=630,season=None,design_status='unconfirmed')
                        for i,lang in enumerate(['en','en','zh','ja','ru','fr','de','fr'])]
                curator = Curator(store, provider)
                work = {'title':'合成测试','original_language':'en'}
                selected, result = curator.select(pool, work)
                self.assertEqual({p['retained_language'] for p in selected}, {'en'})
                self.assertEqual(len(selected), 1)
                self.assertEqual(result['metadata_excluded'], 0)
                self.assertEqual(result['ocr_checked'], 3)
                self.assertEqual(result['unreviewed_by_source_language'],5)
                self.assertEqual(len({p['composition_id'] for p in selected}), 1)
                self.assertTrue(all(Path(p['review_preview']).is_file() for p in selected))
                # Identical explicit inputs are reusable even when the upstream model later fails.
                upstream.vision_override = {'results': []}
                again, _ = curator.select(pool, work)
                self.assertEqual({p['url'] for p in again}, {p['url'] for p in selected})
            finally:
                upstream.close()

    def test_incomplete_model_output_is_not_accepted(self):
        with self.assertRaises(AppError):
            Curator.validate({'results': []}, 0, 1, ['zh','en','ja'])
        with self.assertRaises(AppError):
            Curator.validate({'results':[{'index':0,'same_as':'new0','certain':True,'language':'en','reason':'self reference'}]}, 0, 1, ['zh','en','ja'])

    def test_tv_season_selection_capped_at_two(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store = Store(temp)
            store.save_config({'deepseek_key':'synthetic-key'})
            upstream = Upstream()
            upstream.ocr_text = '电影海报'
            upstream.vision_override = {'results': [
                {'index': i, 'same_as': None, 'certain': True, 'language': 'zh', 'reason': f'不同构图 {i}'}
                for i in range(3)
            ]}
            try:
                provider = Providers(FixtureNetwork(store.config(), upstream.url))
                pool = [dict(source='Test', source_id=str(i), url=upstream.url+f'/original/{i+1}.png',
                             language='zh', width=420, height=630, season=1, design_status='unconfirmed')
                        for i in range(4)]
                curator = Curator(store, provider)
                selected, result = curator.select(pool, {'title':'测试剧集', 'media_type':'tv', 'original_language':'zh'})
                self.assertEqual(len(selected), 2)
                self.assertEqual(result['selected'], 2)
                self.assertEqual(result['ocr_checked'], 3)
            finally:
                upstream.close()

    def test_single_candidate_skips_compare_and_unknown_pool_is_capped(self):
        with tempfile.TemporaryDirectory(dir=workspace_temp_dir()) as temp:
            store = Store(temp)
            store.save_config({'deepseek_key':'synthetic-key'})
            upstream = Upstream()
            upstream.ocr_text = '电影海报'
            upstream.vision_override = {'results': []}  # Would raise if compare() hit upstream.
            try:
                provider = Providers(FixtureNetwork(store.config(), upstream.url))
                zh_one = [dict(source='Test', source_id='zh1', url=upstream.url+'/original/1.png',
                               preview_url=upstream.url+'/original/99.png', language='zh',
                               width=420, height=630, season=None, design_status='unconfirmed')]
                curator = Curator(store, provider)
                selected, result = curator.select(zh_one, {'title':'单张简体', 'media_type':'movie', 'original_language':'en'})
                self.assertEqual(len(selected), 1)
                self.assertFalse(any('/original/99.png' in h for h in upstream.hits))
                # Many textless/unknown images are capped to at most 4 OCR checks.
                upstream.ocr_text = ''
                many_unknown = [dict(source='Test', source_id=f'u{i}', url=upstream.url+f'/original/{i+2}.png',
                                     language=None, width=420, height=630, season=None, design_status='unconfirmed')
                                for i in range(10)]
                selected, result = curator.select(many_unknown, {'title':'大量无字图', 'media_type':'movie', 'original_language':'en'})
                self.assertEqual(selected, [])
                self.assertEqual(result['ocr_checked'], 4)
                self.assertEqual(result['unreviewed_by_source_language'], 6)
            finally:
                upstream.close()


class RefineWorkflowTests(unittest.TestCase):
    setUp = workflows.WorkflowTests.setUp
    tearDown = workflows.WorkflowTests.tearDown
    start = workflows.WorkflowTests.start
    await_job = workflows.WorkflowTests.await_job
    def test_refine_preserves_originals_and_keeps_one_per_composition_language(self):
        job = self.engine.create_job('测试电影')
        self.start()
        original = self.await_job(job['id'])
        original_paths = [Path(p['path']) for p in original['posters'] if p['status']=='downloaded']
        self.assertEqual(len(original_paths), 2)
        self.store.save_config({'visual_dedup':True,'deepseek_key':'synthetic-key'})
        refined = self.engine.refine(job['id'])
        report = self.await_job(refined['id'], seconds=60)
        self.assertEqual(report['job']['status'], 'completed')
        kept = [p for p in report['posters'] if p['status']=='downloaded']
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]['retained_language'], 'en')
        self.assertEqual(Path(kept[0]['path']).parent.parent, Path(self.store.config()['output_dir']))
        self.assertTrue(all(Path(p['path']).is_file() for p in self.store.all('posters') if p['item_id']==original['items'][0]['id'] and p['status']=='downloaded'))
        old_records = [p for p in self.store.all('posters') if p['item_id']==original['items'][0]['id'] and p['status']=='downloaded']
        self.assertTrue(all(p['selection_status']=='archived' for p in old_records))
        self.assertEqual(len([p for p in self.store.all('posters') if p['status']=='downloaded' and p.get('selection_status')!='archived']), 1)


if __name__ == '__main__':
    unittest.main()
