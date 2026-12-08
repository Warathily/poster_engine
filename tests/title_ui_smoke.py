"""Run against a real Poster Lab server; exercises image-only title extraction."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
out = root / "outputs" / "title_validation" / "browser"
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.goto("http://127.0.0.1:7861", wait_until="networkidle")
    page.screenshot(path=str(out / "00_lab_loaded.png"), full_page=True)
    print(json.dumps(page.get_by_role("tab").all_text_contents(), ensure_ascii=True), flush=True)
    page.get_by_role("tab", name="5. 电影主副标题", exact=True).click()
    page.screenshot(path=str(out / "01_title_entry.png"), full_page=True)
    if "--entry-only" in sys.argv:
        print(page.locator("body").inner_text()[-1800:])
        browser.close()
        assert not errors, errors
        raise SystemExit(0)
    page.get_by_role("button", name="提取主标题与副标题", exact=True).click()
    page.get_by_text("提取完成，用时", exact=False).wait_for(timeout=240000)
    page.screenshot(path=str(out / "02_title_result.png"), full_page=True)
    assert page.get_by_text("THE LORD OF THE RINGS", exact=True).count() > 0, page.locator("body").inner_text()
    assert page.get_by_text("THE FELLOWSHIP OF THE RING", exact=True).count() > 0
    download = page.locator('a[href*="movie_titles_"]').first
    assert download.count() == 1, [a.get_attribute("href") for a in page.locator("a").all()]
    response = page.request.get(download.get_attribute("href"))
    assert response.ok and response.body()[:2] == b"PK"
    zip_out = out / "downloaded_titles.zip"
    zip_out.write_bytes(response.body())
    import zipfile
    with zipfile.ZipFile(zip_out) as zf:
        names = set(zf.namelist())
        for req in ("title_rgba.png", "subtitle_rgba.png", "combined_rgba.png", "title_manifest.json"):
            assert req in names, names
    (out / "console.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    browser.close()
    assert not errors, errors
print("Title UI flow and ZIP download passed; console errors: 0")
