"""Read-only checks of the real OCR audit, literal evidence and preserved images."""
import json
from collections import Counter
from pathlib import Path

import requests
from PIL import Image


def main():
    root=Path(__file__).resolve().parents[2]
    out=root/'outputs'/'poster_downloader_evidence'
    jid=json.loads((out/'ocr-job.json').read_text(encoding='utf-8'))['id']
    session=requests.Session();session.trust_env=False
    report=session.get('http://127.0.0.1:7879/api/reports/'+jid,timeout=20).json()
    state=session.get('http://127.0.0.1:7879/api/state',timeout=20).json()
    errors=[]
    if report['job']['status']!='completed':errors.append('真实核查尚未全部完成')
    active=[p for p in state['posters'] if p['status']=='downloaded' and p.get('selection_status')!='archived']
    pairs=Counter();buckets=Counter()
    for p in active:
        row=p.get('ocr_review');ocr=p.get('ocr_result')
        if not row or not ocr:errors.append(p['title']+'：缺少 OCR 证据');continue
        if not row['is_movie_poster'] or not row['certain'] or row['version_language'] not in ('zh','en','ja'):
            errors.append(p['title']+'：版本未通过')
        if p['retained_language']!=row['version_language']:errors.append(p['title']+'：语言记录不同')
        for text in [row['title_text'],*row['main_text'],*row['evidence']]:
            if text and text not in ocr['text']:errors.append(p['title']+'：证据不在 OCR 原文中')
        if not any(row['evidence']):errors.append(p['title']+'：无有效证据')
        pairs[(p['work_key'],p['season'],p['composition_id'],p['retained_language'])]+=1
        buckets[(p['work_key'],p['season'])]+=1
    if any(n>1 for n in pairs.values()):errors.append('同构图同语言重复')
    if any(n>10 for n in buckets.values()):errors.append('超过每部每季十张')
    decoded=0
    for p in state['posters']:
        if p['status']!='downloaded':continue
        try:
            with Image.open(p['path']) as image:
                image.load()
                if image.size!=(p['width'],p['height']):errors.append(p['title']+'：实际尺寸不符')
                decoded+=1
        except (OSError,ValueError):errors.append(p['title']+'：图片无法读取')
    reviews=[r for item in report['items'] for r in item.get('curation_results',[])]
    result={'status':report['job']['status'],'input_images':sum(map(len,report['job']['poster_scope'].values())),
            'ocr_checked':sum(r['ocr_checked'] for r in reviews),'ocr_excluded':sum(r['ocr_excluded'] for r in reviews),
            'ocr_errors':sum(r['ocr_errors'] for r in reviews),'active_images':len(active),
            'language_counts':dict(Counter(p['retained_language'] for p in active)),
            'all_saved_images_decoded':decoded,
            'works':[{'title':i['query'],'status':i['status'],'count':i['downloaded']} for i in report['items']],
            'output_dir':report['job']['output_dir'],'errors':errors}
    (out/'ocr-live-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'ocr-live-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
