"""Exercise the second series pack, fixed controls and anchored 300ms overlays."""
import json
import os
import sqlite3
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from live_library_backend import live_library_backend

root=Path(__file__).resolve().parents[2]
out=root/'outputs/poster_downloader_evidence'
os.environ.update(TEMP=str(root/'outputs/browser_temp'),TMP=str(root/'outputs/browser_temp'))

def records():
    with sqlite3.connect((root/'海报下载/library.sqlite3').as_uri()+'?mode=ro',uri=True) as connection:
        return {table:list(connection.execute('SELECT data FROM '+table+' ORDER BY rowid')) for table in ('jobs','items','posters')}

def settle(page):
    page.locator('.series-pack[data-motion]').wait_for(state='detached',timeout=5000)

def overlay_timing(page):
    rows=page.evaluate('document.getAnimations().filter(a=>a.id==="anchored-overlay-motion").map(a=>({duration:a.effect.getTiming().duration,easing:a.effect.getTiming().easing,origin:a.effect.target.style.transformOrigin}))')
    assert rows and all(row['duration']==300 and row['easing'].startswith('cubic-bezier') and row['origin'] for row in rows),rows
    return rows

before=records();errors=[]
with live_library_backend() as base, sync_playwright() as playwright:
    browser=playwright.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
    context=browser.new_context(viewport={'width':1440,'height':1100},reduced_motion='no-preference',record_video_dir=str(out/'stable-library-video'))
    page=context.new_page();video=page.video
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('console',lambda message:errors.append(message.text) if message.type=='error' else None)
    try:
        page.goto(base+'/#library')
        positions=[]
        for name in ('全部','电影','剧集'):
            page.get_by_role('button',name=name,exact=True).click()
            positions.append(page.locator('.segmented').bounding_box())
        assert max(p['x'] for p in positions)-min(p['x'] for p in positions)<1
        assert max(p['y'] for p in positions)-min(p['y'] for p in positions)<1
        first=page.locator('.series-pack').nth(0);second=page.locator('.series-pack').nth(1)
        first_before=first.bounding_box();second_before=second.bounding_box()
        page.locator('.pack-art img').evaluate_all('(images)=>Promise.all(images.map(i=>{i.loading="eager";return i.decode();}))')
        page.screenshot(path=str(out/'stable-library-before.png'))
        second.locator(':scope > summary').click();settle(page)
        anchor=second.locator('.flip-poster').first
        anchor_after=anchor.bounding_box();first_after=first.bounding_box()
        assert abs(anchor_after['x']-second_before['x'])<2 and abs(anchor_after['y']-second_before['y'])<2,(second_before,anchor_after)
        assert abs(first_before['x']-first_after['x'])<1 and abs(first_before['y']-first_after['y'])<1
        assert second.locator('.flip-poster[data-season=""]').count()==1
        assert not second.locator(':scope > summary').is_visible()
        anchor.locator('.flip-trigger').click()
        expect(anchor.locator('.flip-trigger')).to_have_attribute('aria-pressed','true')
        page.wait_for_timeout(550)
        assert 'rgba' in anchor.locator('.pack-close').evaluate('(button)=>getComputedStyle(button).backgroundColor')
        page.locator('.flip-face img').evaluate_all('(images)=>Promise.all(images.map(i=>{if(i.getClientRects().length){i.loading="eager";return i.decode();}}))')
        page.screenshot(path=str(out/'stable-library-second-expanded.png'),full_page=True)
        anchor.get_by_role('button',name='原图',exact=True).click()
        dialog_timing=overlay_timing(page)
        page.wait_for_timeout(320)
        page.screenshot(path=str(out/'stable-library-dialog.png'))
        page.get_by_role('button',name='关闭弹窗',exact=True).click()
        close_timing=overlay_timing(page)
        page.locator('#detail-dialog[open]').wait_for(state='detached')
        expect(second.locator('.flip-poster').first.get_by_role('button',name='原图',exact=True)).to_be_focused()
        page.locator('.library-toolbar details.menu > summary').click()
        menu_timing=overlay_timing(page)
        page.wait_for_timeout(320)
        page.screenshot(path=str(out/'stable-library-menu.png'))
        page.locator('.library-toolbar details.menu > summary').focus()
        page.keyboard.press('ArrowDown')
        assert page.locator('.library-toolbar .menu-panel button').first.evaluate('(button)=>document.activeElement===button')
        page.keyboard.press('Escape')
        overlay_timing(page)
        page.locator('details.menu[open]').wait_for(state='detached')
        menu_summary=page.locator('.library-toolbar details.menu > summary')
        menu_summary.click();menu_summary.click();menu_summary.click()
        page.wait_for_timeout(320)
        expect(page.locator('.library-toolbar details.menu')).to_have_attribute('open','')
        page.keyboard.press('Escape');page.locator('details.menu[open]').wait_for(state='detached')
        second.locator('.pack-close').click();settle(page)
        returned=second.bounding_box()
        assert abs(returned['x']-second_before['x'])<2 and abs(returned['y']-second_before['y'])<2
        for _ in range(2):
            second.locator(':scope > summary').click();settle(page)
            second.locator('.pack-close').click();settle(page)
        page.set_viewport_size({'width':390,'height':844})
        second.locator(':scope > summary').click();settle(page)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'stable-library-mobile.png'),full_page=True)
        page.locator('.library-toolbar details.menu > summary').click()
        page.wait_for_timeout(320)
        bounds=page.locator('.library-toolbar .menu-panel').bounding_box()
        assert bounds['x']>=0 and bounds['x']+bounds['width']<=390
        page.keyboard.press('Escape');page.locator('details.menu[open]').wait_for(state='detached')
        assert not errors,errors
    finally:
        context.close();video.save_as(str(out/'stable-library-interaction.webm'));browser.close()
assert records()==before
result={'result':'passed','filter_positions':positions,'second_pack_original_position':second_before,'expanded_anchor_position':anchor_after,
        'preceding_pack_stays_put':True,'no_duplicate_general_cover':True,'cover_flips':True,'collapse_returns_to_origin':True,
        'dialog_open_timing':dialog_timing,'dialog_close_timing':close_timing,'menu_timing':menu_timing,
        'mobile_no_overflow':True,'real_records_unchanged':True,'console_errors':errors}
(out/'stable-library-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(result)
