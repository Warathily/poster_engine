"""Measure actual deck animation, reverse clicks and unchanged real records."""
import json
import os
import sqlite3
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from live_library_backend import live_library_backend

root=Path(__file__).resolve().parents[2]
out=root/'outputs/poster_downloader_evidence'
temp=root/'outputs/browser_temp'
os.environ.update(TEMP=str(temp),TMP=str(temp))

def records():
    with sqlite3.connect((root/'海报下载/library.sqlite3').as_uri()+'?mode=ro',uri=True) as connection:
        return {table:list(connection.execute('SELECT data FROM '+table+' ORDER BY rowid')) for table in ('jobs','items','posters')}

def moving(page):
    return page.evaluate('document.getAnimations().filter(a=>a.id==="series-pack-motion" && a.playState==="running" && a.effect.target.closest(".series-pack")).length')

def settle(page):
    page.locator('.series-pack[data-motion="running"]').wait_for(state='detached',timeout=6000)

before=records();errors=[]
with live_library_backend() as base, sync_playwright() as playwright:
    browser=playwright.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
    context=browser.new_context(viewport={'width':1440,'height':1100},reduced_motion='no-preference',
                                record_video_dir=str(out/'series-motion-video'))
    page=context.new_page();video=page.video
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('console',lambda message:errors.append(message.text) if message.type=='error' else None)
    try:
        page.goto(base+'/#library')
        page.get_by_role('button',name='剧集',exact=True).click()
        pack=page.locator('.series-pack').first
        pack.locator('.pack-art img').evaluate('(image)=>image.decode()')
        page.screenshot(path=str(out/'series-motion-before.png'))
        position=page.evaluate('scrollY')
        pack.locator(':scope > summary').click()
        animation_count=moving(page)
        assert animation_count>0,'展开必须存在实际播放中的动画'
        page.wait_for_timeout(140)
        page.screenshot(path=str(out/'series-motion-midway.png'))
        settle(page)
        assert abs(page.evaluate('scrollY')-position)<2,'展开不应自动跳滚动位置'
        pack.locator('img').evaluate_all('(images)=>Promise.all(images.map(i=>{i.loading="eager";return i.decode();}))')
        page.screenshot(path=str(out/'series-motion-expanded.png'),full_page=True)
        pack.locator('.pack-close').click()
        assert moving(page)>0,'收起也必须播放动画'
        settle(page)
        assert not pack.evaluate('(element)=>element.open')
        for _ in range(3):
            pack.locator('.pack-close' if pack.evaluate('(element)=>element.open') else ':scope > summary').click()
        settle(page)
        assert pack.evaluate('(element)=>element.open'),'连续点击后应停在最后请求的展开状态'
        pack.locator('.pack-close').press('Enter');settle(page)
        assert not pack.evaluate('(element)=>element.open')
        page.set_viewport_size({'width':390,'height':844})
        pack.locator(':scope > summary').click();settle(page)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'series-motion-mobile.png'),full_page=True)
        assert not errors,errors

        # Restore the earlier instant toggle in this isolated page: the motion check must reject it.
        source=urllib.request.urlopen(base+'/app.js').read().decode('utf-8')
        source=source.replace('await toggleSeriesPack(packSummary.parentElement);',
                              'packSummary.parentElement.open = !packSummary.parentElement.open;')
        negative=browser.new_page(viewport={'width':1440,'height':1100},reduced_motion='no-preference')
        negative.route('**/app.js',lambda route:route.fulfill(body=source,content_type='text/javascript'))
        negative.goto(base+'/#library')
        negative.get_by_role('button',name='剧集',exact=True).click()
        negative.locator('.series-pack > summary').first.click()
        assert moving(negative)==0,'原先直接展开的行为不应通过动效检查'
        negative.close()
    finally:
        context.close();video.save_as(str(out/'series-pack-motion.webm'));browser.close()
assert records()==before,'动画测试不得改变下载资料库'
result={'result':'passed','running_pack_animations':animation_count,'open_and_close_animated':True,
        'rapid_clicks_settle':True,'keyboard_toggle':True,'scroll_position_preserved':True,
        'mobile_no_overflow':True,'instant_toggle_rejected':True,'real_records_unchanged':True,'console_errors':errors}
(out/'series-motion-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(result)
