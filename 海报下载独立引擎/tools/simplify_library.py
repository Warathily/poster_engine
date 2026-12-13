"""Move the old visible hierarchy into local history and update exact stored paths."""
import json
import sqlite3
import sys
import uuid
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from poster_downloader.core import Store,DEFAULT_DATA_DIR,WORKSPACE_ROOT,require_workspace_path
from poster_downloader.engine import Engine


def main():
    store=Store(DEFAULT_DATA_DIR)
    if any(j['status'] in ('running','queued') for j in store.all('jobs')):
        raise RuntimeError('存在未结束任务，先停止迁移')
    source=require_workspace_path(store.config()['output_dir'])
    if source!=DEFAULT_DATA_DIR/'海报':raise RuntimeError('保存目录与本次明确整理范围不一致')
    destination=require_workspace_path(store.directory/'历史留存'/('目录整理前_2026-12-10_'+uuid.uuid4().hex[:8]))
    evidence=WORKSPACE_ROOT/'outputs'/'poster_downloader_evidence'
    backup=evidence/('整理前任务库_'+uuid.uuid4().hex+'.sqlite3')
    with sqlite3.connect(store.db) as src,sqlite3.connect(backup) as dest:src.backup(dest)
    entries=list(source.iterdir())
    for entry in entries:
        if not entry.resolve().is_relative_to(source) or not (destination/entry.name).resolve().is_relative_to(destination):
            raise RuntimeError('迁移路径超出本次整理范围')
    destination.mkdir(parents=True)
    for entry in entries:entry.rename(destination/entry.name)
    def rewrite(value):
        if isinstance(value,str):
            if value==str(source):return str(destination)
            if value.startswith(str(source)+'\\'):return str(destination)+value[len(str(source)):]
            return value
        if isinstance(value,list):return [rewrite(v) for v in value]
        if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
        return value
    for table in ('jobs','items','posters'):
        for row in store.all(table):store.put(table,rewrite(row))
    with store.connection() as c:
        for scope,key,data in c.execute('SELECT scope,cache_key,data FROM review_cache').fetchall():
            new_key=json.dumps(rewrite(json.loads(key)),ensure_ascii=False,separators=(',',':'))
            new_data=json.dumps(rewrite(json.loads(data)),ensure_ascii=False)
            c.execute('UPDATE review_cache SET cache_key=?,data=? WHERE scope=? AND cache_key=?',(new_key,new_data,scope,key))
    for directory in (destination,evidence):
        for path in directory.rglob('*.json'):
            data=json.loads(path.read_text(encoding='utf-8'))
            path.write_text(json.dumps(rewrite(data),ensure_ascii=False,indent=2),encoding='utf-8')
    engine=Engine(store,start_worker=False)
    for job in store.all('jobs'):engine.write_report(job['id'])
    result={'history':str(destination),'database_backup':str(backup),'moved_entries':len(entries),
            'current_output':str(source),'missing_poster_files':[p['id'] for p in store.all('posters') if p['status']=='downloaded' and not Path(p['path']).is_file()]}
    (evidence/'simple-layout-migration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['missing_poster_files']:raise RuntimeError('历史图片路径未全部迁移')


if __name__=='__main__':main()
