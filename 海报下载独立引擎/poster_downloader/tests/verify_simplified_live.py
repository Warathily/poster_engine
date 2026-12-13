"""Inspect the live replacement job, script evidence, flat folders and saved files."""
import json
from collections import Counter
from pathlib import Path

import requests
from PIL import Image


def main():
    root=Path(__file__).resolve().parents[2];out=root/'outputs'/'poster_downloader_evidence'
    jid=json.loads((out/'simplified-job.json').read_text(encoding='utf-8'))['id']
    s=requests.Session();s.trust_env=False
    state=s.get('http://127.0.0.1:7879/api/state',timeout=20).json()
    report=s.get('http://127.0.0.1:7879/api/reports/'+jid,timeout=20).json()
    active=[p for p in state['posters'] if p['status']=='downloaded' and p.get('selection_status')!='archived']
    errors=[];rows=[];base=Path(report['job']['output_dir'])
    if report['job']['status']!='completed':errors.append('补找任务未全部完成')
    for item in report['items']:
        kept=[p for p in active if p['item_id']==item['id']]
        if not 0<len(kept)<=2:errors.append(item['query']+'：数量不符合范围')
        langs={p['retained_language'] for p in kept}
        if 'zh' in langs and len(langs)>1:errors.append(item['query']+'：简体与原版混合补足')
        original=item['selected'].get('original_language')
        for p in kept:
            if p['retained_language']=='zh':
                review=p.get('chinese_script_review')
                if not review or review['script']!='simplified' or not review['certain'] or not review['evidence']:
                    errors.append(item['query']+'：中文缺少明确简体字形证据')
            elif p['retained_language']!=original:errors.append(item['query']+'：回退语言不是原始语言')
            if Path(p['path']).parent.parent!=base:errors.append(item['query']+'：电影目录层级错误')
        reviews=item.get('curation_results',[])
        rejected=[d for r in reviews for d in r['decisions'] if d.get('chinese_script_review') and d['decision']=='exclude_ocr_version']
        rows.append({'title':item['query'],'count':len(kept),'languages':sorted(langs),
                     'excluded_scripts':dict(Counter(d['chinese_script_review']['script'] for d in rejected))})
    files={str(p) for p in base.rglob('*') if p.is_file()}
    if files!={p['path'] for p in active}:errors.append('可见海报目录混入旧图、报告或缺少当前文件')
    decoded=0
    for p in state['posters']:
        if p['status']=='downloaded':
            try:
                with Image.open(p['path']) as image:image.load()
                decoded+=1
            except (OSError,ValueError):errors.append(p['title']+'：图片无法读取')
    result={'job_id':jid,'status':report['job']['status'],'active_posters':len(active),
            'languages':dict(Counter(p['retained_language'] for p in active)),
            'readable_saved_posters':decoded,'works':rows,'errors':errors}
    (out/'simplified-live-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'simplified-live-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
