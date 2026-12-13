"""Audit real saved refinement results without changing or deleting any image."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from poster_downloader.curation import CORE_LANGUAGES, allowed_languages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job-id')
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[2] / 'outputs' / 'poster_downloader_evidence'
    jid = args.job_id or json.loads((out/'curated-job.json').read_text(encoding='utf-8'))['id']
    session = requests.Session()
    session.trust_env = False
    response = session.get('http://127.0.0.1:7879/api/reports/'+jid, timeout=15)
    response.raise_for_status()
    report = response.json()
    errors = []
    if report['job']['status'] != 'completed':
        errors.append('精选任务尚未全部完成')
    images = [p for p in report['posters'] if p['status']=='downloaded']
    items = {i['id']: i for i in report['items']}
    pairs = Counter()
    designs = defaultdict(set)
    decoded = 0
    for poster in images:
        work = items[poster['item_id']]['selected']
        language = poster['retained_language']
        if language not in allowed_languages(work):
            errors.append(poster['title']+'：存在不允许的语言')
        scope = (poster['work_key'],poster['season'],poster['composition_id'])
        pairs[scope+(language,)] += 1
        designs[scope].add(language)
        try:
            with Image.open(poster['path']) as im:
                im.load()
                if im.size != (poster['width'],poster['height']):
                    errors.append(poster['title']+'：实际尺寸与记录不同')
                decoded += 1
        except (OSError, ValueError):
            errors.append(poster['title']+'：文件无法解码')
    if any(n>1 for n in pairs.values()):
        errors.append('同一构图与语言存在多张保留图片')
    if any(set(CORE_LANGUAGES)&languages and languages-set(CORE_LANGUAGES) for languages in designs.values()):
        errors.append('同构图已有中英日版本，仍保留了其他语言')
    counts = Counter((p['work_key'],p['season']) for p in images)
    if any(n>10 for n in counts.values()):
        errors.append('存在超过十张的作品或季度')
    raw_report = out/'live-download-report.json'
    preserved = None
    if raw_report.is_file():
        original = json.loads(raw_report.read_text(encoding='utf-8'))
        originals = [p for p in original['posters'] if p['status']=='downloaded']
        preserved = sum(Path(p['path']).is_file() for p in originals)
        if preserved != len(originals):
            errors.append('原始留存文件缺失')
    rows = []
    for item in report['items']:
        kept = [p for p in images if p['item_id']==item['id']]
        rows.append({'title':item['query'],'count':len(kept),'languages':dict(Counter(p['retained_language'] for p in kept)),
                     'compositions':len({p['composition_id'] for p in kept}),
                     'reviewed':sum(r['reviewed'] for r in item.get('curation_results',[])),
                     'metadata_excluded':sum(r['metadata_excluded'] for r in item.get('curation_results',[]))})
    result = {'job_id':jid,'status':report['job']['status'],'selected_images':len(images),'decoded_images':decoded,
              'language_counts':dict(Counter(p['retained_language'] for p in images)),
              'source_counts':dict(Counter(p['source'] for p in images)), 'preserved_originals':preserved,
              'works':rows,'errors':errors,'output_dir':report['job']['output_dir']}
    (out/'curation-live-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'curation-live-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
