"""Copy an explicitly named legacy directory and rebase known persisted paths."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path

from .core import WORKSPACE_ROOT, require_workspace_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    destination = require_workspace_path(args.destination, '迁移目标')
    if destination.exists() or not source.is_dir() or source == destination:
        parser.error('源目录必须存在，迁移目标必须尚不存在')
    forms = [(str(source),str(destination)), (source.as_posix(),destination.as_posix())]

    def rebase(value):
        if isinstance(value, str):
            for before, after in forms:
                if value == before or value.startswith(before + '\\') or value.startswith(before + '/'):
                    return after + value[len(before):]
            return value
        if isinstance(value, list):
            return [rebase(v) for v in value]
        if isinstance(value, dict):
            return {k:rebase(v) for k,v in value.items()}
        return value

    originals = {p.relative_to(source).as_posix():p.stat().st_size for p in source.rglob('*') if p.is_file()}
    shutil.copytree(source,destination)
    if any(not (destination/name).is_file() or (destination/name).stat().st_size!=size for name,size in originals.items()):
        raise RuntimeError('迁移副本的文件数量或大小未匹配，保留原目录')
    counts = {}
    with sqlite3.connect(destination/'library.sqlite3') as db:
        # Exact table and column names are defined in core.py.
        for table in ('jobs','items','posters','mappings','review_cache'):
            rows = list(db.execute(f'SELECT rowid,data FROM {table}'))
            counts[table] = len(rows)
            for rowid, raw in rows:
                updated = rebase(json.loads(raw))
                db.execute(f'UPDATE {table} SET data=? WHERE rowid=?', (json.dumps(updated,ensure_ascii=False),rowid))
    json_files = list(destination.rglob('*.json'))
    evidence = WORKSPACE_ROOT/'outputs'/'poster_downloader_evidence'
    if evidence.is_dir():
        json_files += list(evidence.glob('*.json'))
    changed = 0
    for path in json_files:
        data = json.loads(path.read_text(encoding='utf-8'))
        updated = rebase(data)
        if updated != data:
            path.write_text(json.dumps(updated,ensure_ascii=False,indent=2),encoding='utf-8')
            changed += 1
    report = {'source':str(source),'destination':str(destination),'copied_files':len(originals),
              'copied_bytes':sum(originals.values()),'database_rows':counts,'updated_json_files':changed,
              'original_source_removed':False}
    evidence.mkdir(parents=True,exist_ok=True)
    (evidence/'workspace-migration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='source'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
