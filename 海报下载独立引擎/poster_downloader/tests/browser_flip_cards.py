"""Exercise paired posters (movie & TV season), title backs, distinct works/seasons and archived images."""
import json
import os
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from playwright.sync_api import sync_playwright, expect
from poster_downloader.core import Store, workspace_temp_dir
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler
from poster_downloader.tests.fixture import fixture_image


def main():
    out = Path(__file__).resolve().parents[2] / 'outputs' / 'poster_downloader_evidence'
    temp = workspace_temp_dir()
    os.environ.update(TEMP=str(temp), TMP=str(temp))
    errors = []
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        store = Store(directory)
        store.save_config({'visual_dedup': False})
        rows = [
            ('pair-front', '双面电影', 'TMDB:movie:1', None, False),
            ('pair-back', '双面电影', 'TMDB:movie:1', None, False),
            ('single', '单面电影', 'TMDB:movie:2', None, False),
            ('same-title', '双面电影', 'TMDB:movie:3', None, False),
            ('season-one-a', '分季剧集', 'TMDB:tv:4', 1, False),
            ('season-one-b', '分季剧集', 'TMDB:tv:4', 1, False),
            ('season-two', '分季剧集', 'TMDB:tv:4', 2, False),
            ('old-one', '双面电影', 'TMDB:movie:1', None, True),
            ('old-two', '双面电影', 'TMDB:movie:1', None, True),
            ('old-three', '双面电影', 'TMDB:movie:1', None, True),
        ]
        for index, (pid, title, work, season, archived) in enumerate(rows):
            file = store.directory / (pid + '.png')
            file.write_bytes(fixture_image(index + 1))
            store.put('posters', {
                'id': pid, 'item_id': 'synthetic-review', 'title': title, 'original_title': title + ' Original',
                'work_key': work, 'season': season, 'path': str(file), 'thumbnail': str(file),
                'status': 'downloaded', 'selection_status': 'archived' if archived else 'active',
                'width': 420, 'height': 630, 'orientation': '竖版', 'source': 'Test', 'language': 'zh',
                'resolution_note': '合成流程测试图片', 'version_status': '版本未确认',
                'source_url': 'https://example.com/poster'
            })
        engine = Engine(store, start_worker=False)
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(engine))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=os.environ['POSTER_TEST_BROWSER'], headless=True)
                page = browser.new_page(viewport={'width': 1365, 'height': 1100}, reduced_motion='reduce')
                page.on('pageerror', lambda e: errors.append(str(e)))
                page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
                page.goto(f'http://127.0.0.1:{server.server_port}/#library')
                expect(page.locator('.flip-poster')).to_have_count(5)
                page.get_by_text('共 5 张卡片 · 7 张海报', exact=True).wait_for()
                pair = page.locator('.flip-poster[data-work-key="TMDB:movie:1"]')
                expect(pair).to_have_count(1)
                pair.locator('.flip-trigger').click()
                expect(pair.locator('.flip-trigger')).to_have_attribute('aria-pressed', 'true')
                expect(pair.get_by_role('button', name='原图', exact=True)).to_have_attribute('data-id', 'pair-back')
                page.screenshot(path=str(out / 'flip-pair-back.png'), animations='disabled')
                pair.get_by_role('button', name='原图', exact=True).click()
                expect(page.locator('.detail-image')).to_have_attribute('src', '/media/pair-back/original')
                page.get_by_role('button', name='关闭', exact=True).click()
                expect(pair.locator('.flip-trigger')).to_have_attribute('aria-pressed', 'true')
                changed = store.get('posters', 'pair-back')
                changed['source'] = 'TMDB-Updated'
                store.put('posters', changed)
                page.get_by_text('TMDB-Updated', exact=False).wait_for(timeout=10000)
                expect(pair.locator('.flip-trigger')).to_have_attribute('aria-pressed', 'true')
                pair.locator('.flip-trigger').press('Enter')
                expect(pair.locator('.flip-trigger')).to_have_attribute('aria-pressed', 'false')
                expect(pair.get_by_role('button', name='原图', exact=True)).to_have_attribute('data-id', 'pair-front')
                single = page.locator('.flip-poster[data-work-key="TMDB:movie:2"]')
                single.locator('.flip-trigger').press('Space')
                expect(single.locator('.flip-trigger')).to_have_attribute('aria-pressed', 'true')
                expect(single.locator('.flip-title-back strong')).to_have_text('单面电影')
                page.screenshot(path=str(out / 'flip-single-title.png'), animations='disabled')
                # TV seasons: season 1 has 2 posters (flips between 2 images); season 2 has 1 poster (flips to title+season)
                expect(page.locator('.flip-poster[data-work-key="TMDB:tv:4"]')).to_have_count(2)
                s1 = page.locator('.flip-poster[data-work-key="TMDB:tv:4"][data-season="1"]')
                expect(s1.locator('.flip-badge')).to_have_text('1 / 2')
                s1.locator('.flip-trigger').click()
                expect(s1.locator('.flip-badge')).to_have_text('2 / 2')
                expect(s1.get_by_role('button', name='原图', exact=True)).to_have_attribute('data-id', 'season-one-b')
                s2 = page.locator('.flip-poster[data-work-key="TMDB:tv:4"][data-season="2"]')
                s2.locator('.flip-trigger').click()
                expect(s2.locator('.flip-season')).to_have_text('第 2 季')
                expect(page.locator('.flip-poster[data-work-key="TMDB:movie:3"]')).to_have_count(1)
                page.locator('summary', has_text='更多操作').click()
                page.get_by_role('button', name='显示历史留存', exact=True).click()
                expect(page.locator('.flip-poster')).to_have_count(7)
                expect(page.locator('.flip-poster .flip-face img')).to_have_count(10)
                page.locator('summary', has_text='更多操作').click()
                page.get_by_role('button', name='隐藏历史留存', exact=True).click()
                expect(page.locator('.flip-poster')).to_have_count(5)
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                page.screenshot(path=str(out / 'flip-cards-mobile.png'), full_page=True, animations='disabled')
                assert not errors, errors
                browser.close()
            result = {
                'result': 'passed', 'seven_images_grouped_into_five_cards': True,
                'pair_back_opens_second_original': True, 'tv_season_pair_flips_like_movie': True,
                'single_back_is_movie_title': True, 'same_title_distinct_works_preserved': True,
                'seasons_separate': True, 'background_refresh_keeps_side': True,
                'all_ten_archived_and_current_images_accessible': True, 'keyboard_flip': True,
                'mobile_no_overflow': True, 'console_errors': errors
            }
            (out / 'flip-cards-browser.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            print(result)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    main()
