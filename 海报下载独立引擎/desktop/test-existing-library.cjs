'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {spawnSync}=require('node:child_process');
const {_electron}=require('playwright-core');
const root=path.resolve(__dirname,'..');
const out=path.join(root,'outputs','poster_downloader_evidence');
const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;delete env.POSTER_DESKTOP_SMOKE_ROOT;

function readLibrary() {
  const script=`
import json, sqlite3
from pathlib import Path
database=Path('海报下载/library.sqlite3').resolve()
with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
    print(json.dumps({table:[json.loads(row[0]) for row in connection.execute('SELECT data FROM '+table+' ORDER BY rowid')] for table in ('jobs','items','posters')},ensure_ascii=False))
`;
  const result=spawnSync(path.join(root,'runtime','python.exe'),['-B','-X','utf8','-c',script],{cwd:root,encoding:'utf8',windowsHide:true,maxBuffer:64*1024*1024});
  assert.equal(result.status,0,result.stderr);
  return JSON.parse(result.stdout);
}

async function run() {
  let desktop;
  const errors=[];
  const before=readLibrary();
  assert.ok(!before.jobs.some(job=>['running','queued'].includes(job.status)),'请先暂停下载，再运行真实资料库只读检查');
  try {
    desktop=await _electron.launch({executablePath:path.join(root,'桌面版','海报拾光.exe'),env,timeout:40000});
    const page=await desktop.firstWindow();
    page.on('pageerror',error=>errors.push(String(error)));
    page.on('console',message=>{if(message.type()==='error')errors.push(message.text());});
    await page.locator('.job').first().waitFor({timeout:20000});
    const info=await page.evaluate(()=>window.posterDesktop.getInfo());
    assert.equal(info.workspace,root);
    const pending=await page.locator('.review-queue .match-ticket').count();
    if(pending>0)await page.locator('.review-queue .match-image img').evaluateAll(images=>Promise.all(images.map(image=>image.decode().catch(()=>{}))));
    await page.screenshot({path:path.join(out,'electron-real-library.png'),animations:'disabled'});
    await page.getByRole('button',{name:'新建片单',exact:true}).click();
    await page.locator('#film-list').waitFor();
    await page.screenshot({path:path.join(out,'electron-real-download.png'),animations:'disabled'});
    await page.getByRole('button',{name:'软件设置',exact:true}).click();
    await page.getByRole('button',{name:'选择文件夹',exact:true}).waitFor();
    await page.screenshot({path:path.join(out,'electron-real-settings.png'),animations:'disabled'});
    await page.getByRole('button',{name:'海报库',exact:true}).click();
    await page.locator('.poster').first().waitFor();
    const cards=await page.locator('.poster').count();
    assert.ok(cards>=1,`unexpected card count: ${cards}`);
    await page.locator('.poster img').evaluateAll(images=>Promise.all(images.map(image=>{image.loading='eager';return image.decode().catch(()=>{});})));
    await page.screenshot({path:path.join(out,'electron-real-posters.png'),animations:'disabled'});
    const packs=await page.locator('.series-pack').count();
    if(packs) {
      const pack=page.locator('.series-pack').first();
      await pack.locator(':scope > summary').click();
      const numbers=await pack.locator('.flip-poster').evaluateAll(cards=>cards.map(card=>card.dataset.season).filter(value=>value!=='').map(Number));
      assert.deepEqual(numbers,[...numbers].sort((a,b)=>a-b));
      await pack.locator('img').evaluateAll(images=>Promise.all(images.map(image=>{image.loading='eager';return image.decode().catch(()=>{});})));
      await page.screenshot({path:path.join(out,'electron-real-series-pack.png'),fullPage:true,animations:'disabled'});
    }
    await page.locator('.flip-poster .flip-trigger').first().click();
    await page.screenshot({path:path.join(out,'electron-real-posters-flipped.png'),animations:'disabled'});
    await page.getByRole('button',{name:'原图',exact:true}).first().click();
    await page.locator('.detail-image').waitFor();
    await page.locator('.detail-image').evaluate(img=>img.decode().catch(()=>{}));
    await page.screenshot({path:path.join(out,'electron-real-detail.png'),animations:'disabled'});
    await page.getByRole('button',{name:'关闭弹窗',exact:true}).click();
    assert.deepEqual(errors,[]);
    await desktop.close();desktop=null;
    assert.deepEqual(readLibrary(),before,'真实资料库记录发生变化');
    assert.deepEqual(errors,[]);
    const result={result:'passed',mode:info.mode,version:info.version,pendingCards:pending,currentCards:cards,seriesPacks:packs,
      dataDirectory:info.dataDirectory,realChoicesUnchanged:true,realDownloadsRepeated:false,consoleErrors:errors};
    fs.writeFileSync(path.join(out,'electron-real-library-verification.json'),JSON.stringify(result,null,2));
    console.log(JSON.stringify(result,null,2));
  } finally {if(desktop)await desktop.close().catch(()=>{});}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
