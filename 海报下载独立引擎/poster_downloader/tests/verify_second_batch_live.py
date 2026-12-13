"""Read the user's second batch and verify completed downloads and pending identities."""
import json
from collections import Counter
from pathlib import Path

import requests
from PIL import Image


def main():
    root=Path(__file__).resolve().parents[2];out=root/'outputs'/'poster_downloader_evidence'
    task=json.loads((out/'second-batch-job.json').read_text(encoding='utf-8'))
    s=requests.Session();s.trust_env=False
    state=s.get('http://127.0.0.1:7879/api/state',timeout=20).json()
    report=s.get('http://127.0.0.1:7879/api/reports/'+task['id'],timeout=20).json()
    active=[p for p in state['posters'] if p['status']=='downloaded' and p.get('selection_status')!='archived']
    images=[p for p in active if p['item_id'] in {i['id'] for i in report['items']}]
    errors=[];rows=[];waiting=[];base=Path(report['job']['output_dir'])
    if report['job']['status'] in ('running','queued'):errors.append('任务仍在执行')
    if [i['query'] for i in report['items']]!=task['names']:errors.append('任务片单与用户输入不一致')
    for item in report['items']:
        if item['status']=='waiting':waiting.append(item['query']);continue
        if item['status']!='completed':errors.append(item['query']+'：未正常完成');continue
        work=item['selected'];kept=[p for p in images if p['item_id']==item['id']]
        if not 0<len(kept)<=2:errors.append(item['query']+'：保存数量不在1至2张')
        if work['media_type']!='movie':errors.append(item['query']+'：作品类型不是电影')
        languages={p['retained_language'] for p in kept}
        if 'zh' in languages and len(languages)>1:errors.append(item['query']+'：简体与原版混合补足')
        for p in kept:
            if p['retained_language']=='zh':
                review=p.get('chinese_script_review')
                if not review or review['script']!='simplified' or not review['certain'] or not review['evidence']:
                    errors.append(item['query']+'：缺少明确简体字形证据')
            elif p['retained_language']!=work['original_language']:errors.append(item['query']+'：回退不是原始语言版')
            if Path(p['path']).parent.parent!=base:errors.append(item['query']+'：目录层级错误')
            with Image.open(p['path']) as image:
                image.load()
                if image.size!=(p['width'],p['height']):errors.append(item['query']+'：图片尺寸与记录不同')
        reviews=item.get('curation_results',[])
        if any(r['ocr_errors'] for r in reviews) and not (len(kept)==2 and languages=={'zh'}):
            errors.append(item['query']+'：未达到两张合格简体且存在OCR错误')
        rows.append({'title':item['query'],'original_title':work['original_title'],'date':work['date'],
                     'provider':work['provider'],'provider_id':work['provider_id'],'count':len(kept),'languages':sorted(languages),
                     'ocr_checked':sum(r['ocr_checked'] for r in reviews),
                     'unused_ocr_failures':sum(r['ocr_errors'] for r in reviews),
                     'other_source_languages_unreviewed':sum(r.get('unreviewed_by_source_language',0) for r in reviews)})
    if {str(p) for p in base.rglob('*') if p.is_file()}!={p['path'] for p in active}:
        errors.append('海报目录中的文件与当前保留结果不一致')
    result={'job_id':task['id'],'job_status':report['job']['status'],'completed_works':len(rows),'pending_identity_confirmation':waiting,
            'downloaded_posters':len(images),'language_counts':dict(Counter(p['retained_language'] for p in images)),
            'works':rows,'errors':errors}
    (out/'second-batch-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'second-batch-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
