"""Check real saved language choices and the visible flat movie folders."""
import json
from collections import Counter
from pathlib import Path

import requests
from PIL import Image


def main():
    root=Path(__file__).resolve().parents[2];out=root/'outputs'/'poster_downloader_evidence'
    jid=json.loads((out/'chinese-two-job.json').read_text(encoding='utf-8'))['id']
    s=requests.Session();s.trust_env=False
    state=s.get('http://127.0.0.1:7879/api/state',timeout=20).json()
    report=s.get('http://127.0.0.1:7879/api/reports/'+jid,timeout=20).json()
    active=[p for p in state['posters'] if p['status']=='downloaded' and p.get('selection_status')!='archived']
    posters={p['id']:p for p in state['posters']};base=Path(report['job']['output_dir']);errors=[];rows=[]
    if report['job']['status']!='completed':errors.append('整理任务未全部完成')
    for item in report['items']:
        pool=[posters[pid] for pid in report['job']['poster_scope'][item['query']]]
        kept=[p for p in active if p['item_id']==item['id']]
        has_chinese=any(p['ocr_review']['version_language']=='zh' for p in pool)
        required='zh' if has_chinese else item['selected']['original_language']
        if not 0<len(kept)<=2:errors.append(item['query']+'：数量错误')
        if any(p['retained_language']!=required for p in kept):errors.append(item['query']+'：混入其他版本')
        for p in kept:
            path=Path(p['path'])
            if path.parent.parent!=base:errors.append(item['query']+'：存在多余目录层级')
            if p['ocr_review']['version_language']!=required:errors.append(item['query']+'：OCR 版本不符')
            for text in [p['ocr_review']['title_text'],*p['ocr_review']['main_text'],*p['ocr_review']['evidence']]:
                if text and text not in p['ocr_result']['text']:errors.append(item['query']+'：文字证据不在 OCR 原文')
        rows.append({'title':item['query'],'count':len(kept),'language':required,'folder':str(Path(kept[0]['path']).parent) if kept else ''})
    actual_files={str(p) for p in base.rglob('*') if p.is_file()}
    if actual_files!={p['path'] for p in active}:errors.append('可见海报目录混入历史文件或报告')
    if len(list(base.iterdir()))!=len(report['items']):errors.append('可见海报总目录有额外条目')
    decoded=0
    for p in state['posters']:
        if p['status']=='downloaded':
            try:
                with Image.open(p['path']) as image:image.load()
                decoded+=1
            except (OSError,ValueError):errors.append(p['title']+'：保存文件无法读取')
    result={'status':report['job']['status'],'active_posters':len(active),'languages':dict(Counter(p['retained_language'] for p in active)),
            'readable_saved_posters':decoded,'movie_folders':len(rows),'works':rows,'errors':errors}
    (out/'chinese-two-live-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'chinese-two-live-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
