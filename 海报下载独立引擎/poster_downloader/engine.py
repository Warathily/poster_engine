from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path

from .core import AppError, Interrupted, Network, inspect_image, parse_list, rank_images, safe_name, utc_now, require_workspace_path
from .sources import Providers
from .curation import Curator, POLICY


def collapse_warnings(messages):
    counts = {}
    order = []
    for raw in messages:
        base = str(raw).strip()
        if not base:
            continue
        if base not in counts:
            counts[base] = 0
            order.append(base)
        counts[base] += 1
    return [f'{msg}（{counts[msg]} 次）' if counts[msg] > 1 else msg for msg in order]


class Engine:
    resume_capable = True
    def __init__(self, store, start_worker=True, recover=True):
        self.store = store
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.mutation_lock = threading.RLock()
        for job in store.all('jobs') if recover else []:
            if job['status'] in ('running', 'queued'):
                job.update(status='paused', note='程序上次退出，点击继续恢复')
                store.put('jobs', job)
        for item in store.all('items') if recover else []:
            if item['status'] in ('searching', 'reviewing', 'downloading'):
                item['status'] = 'queued'
                store.put('items', item)
        self.thread = threading.Thread(target=self.run, daemon=True, name='poster-download-worker')
        if start_worker:
            self.thread.start()

    def create_job(self, text, title='', selections=None, job_mode='download', poster_scope=None):
        names = parse_list(text)
        jid = uuid.uuid4().hex
        config = self.store.config()
        curated = config['visual_dedup']
        output = Path(config['output_dir'])
        job = {'id': jid, 'title': str(title).strip()[:80] or f'片单 · {len(names)} 部作品', 'status': 'queued',
               'created_at': utc_now(), 'output_dir': str(output), 'note': '', 'curation_policy': POLICY if curated else None,
               'job_mode':job_mode,'poster_scope':poster_scope or {}}
        with self.mutation_lock:
            self.store.put('jobs', job)
            for query in names:
                self.store.put('items', {'id': uuid.uuid4().hex, 'job_id': jid, 'query': query, 'status': 'queued',
                                        'options': [], 'warnings': [], 'evidence': [], 'aliases': [], 'selected': (selections or {}).get(query),
                                        'downloaded': 0, 'error': '', 'season_results': []})
        self.wake.set()
        return job

    def refine(self, jid):
        source = self.store.get('jobs', jid)
        if not source or source['status'] in ('running', 'queued'):
            raise AppError('请先等待原任务结束或暂停，再重新精选')
        if not self.store.config()['visual_dedup']:
            raise AppError('请先在设置中启用语言精选与大模型构图去重')
        items = [i for i in self.store.all('items') if i['job_id'] == jid]
        selections = {i['query']: i['selected'] for i in items if i.get('selected')}
        return self.create_job('\n'.join(i['query'] for i in items), '重新精选 · ' + source['title'], selections)

    def ocr_current(self,refresh_sources=False):
        if not self.store.config()['visual_dedup']:
            raise AppError('请先启用 OCR 语言精选与构图去重')
        if any(j['status'] in ('running','queued') for j in self.store.all('jobs')):
            raise AppError('请先等待当前任务完成或暂停，再核查当前精选')
        images=[p for p in self.store.all('posters') if p['status']=='downloaded' and p.get('selection_status')!='archived']
        if not images:raise AppError('当前没有可核查的精选海报')
        selections,scope,work_keys={},{},{}
        for poster in images:
            source_item=self.store.get('items',poster['item_id'])
            if not source_item or not source_item.get('selected'):raise AppError('海报缺少作品身份记录，无法自动核查')
            query=source_item['query']
            if query in work_keys and work_keys[query]!=poster['work_key']:
                raise AppError('当前存在同名不同作品，请分任务核查，不能自动合并')
            work_keys[query]=poster['work_key'];selections[query]=source_item['selected']
            scope.setdefault(query,[]).append(poster['id'])
        return self.create_job('\n'.join(scope),'补找简体中文海报' if refresh_sources else 'OCR 核查当前精选',selections,'refresh_simplified' if refresh_sources else 'ocr_existing',scope)

    def control(self, jid, action):
        with self.mutation_lock:
            job = self.store.get('jobs', jid)
            if not job:
                raise AppError('任务不存在')
            if action == 'pause':
                if job['status'] not in ('queued', 'running'):
                    raise AppError('仅排队或运行中的任务可以暂停')
                job['status'] = 'paused'
            elif action == 'cancel':
                job['status'] = 'cancelled'
            elif action in ('resume', 'retry'):
                if action=='resume' and job['status'] in ('running','queued'):
                    return job
                if action == 'retry' and job['status'] in ('running','queued'):
                    raise AppError('请等待任务结束或先暂停再重试')
                for item in self.store.all('items'):
                    if item['job_id'] == jid and item['status'] in ('failed', 'config_error', 'partial'):
                        item.update(status='queued', error='')
                        self.store.put('items', item)
                job.update(status='queued', note='')
            else:
                raise AppError('不支持的操作')
            self.store.put('jobs', job)
        self.wake.set()
        return job

    def hide_job(self, jid):
        with self.mutation_lock:
            job = self.store.get('jobs', jid)
            if not job:
                raise AppError('任务不存在')
            if job['status'] in ('running', 'queued'):
                raise AppError('请先暂停或取消任务，再移除记录')
            job['archived'] = True
            self.store.put('jobs', job)
        return job

    def checkpoint(self, jid):
        job = self.store.get('jobs', jid)
        if self.stop.is_set() or not job or job['status'] in ('paused', 'cancelled'):
            raise Interrupted()

    def providers(self, jid=None):
        return Providers(Network(self.store.config(), (lambda: self.checkpoint(jid)) if jid else lambda: None),self.store)

    def run(self):
        while not self.stop.is_set():
            job = next((j for j in self.store.all('jobs') if j['status'] == 'queued'), None)
            if not job:
                self.wake.wait(1)
                self.wake.clear()
                continue
            jid = job['id']
            with self.mutation_lock:
                job = self.store.get('jobs', jid)
                if job['status'] != 'queued':
                    continue
                job['status'] = 'running'
                self.store.put('jobs', job)
            try:
                provider = self.providers(jid)
                for item in self.store.all('items'):
                    self.checkpoint(jid)
                    if item['job_id'] != jid or item['status'] != 'queued':
                        continue
                    try:
                        self.process_item(item, provider, job)
                    except Interrupted:
                        item['status'] = 'queued'
                        self.store.put('items', item)
                        raise
                    except Exception as exc:
                        # Exceptions are deliberately not serialized with request headers/URLs.
                        configured=provider.cfg['deepseek_key'] if job.get('job_mode')=='ocr_existing' else (provider.cfg['tmdb_token'] or provider.cfg['tmdb_api_key'])
                        item.update(status='config_error' if not configured else 'failed',
                                    error=str(exc) if isinstance(exc, AppError) else '处理失败，请重试；错误类型：' + type(exc).__name__)
                        self.store.put('items', item)
                with self.mutation_lock:
                    self.checkpoint(jid)
                    items = [i for i in self.store.all('items') if i['job_id'] == jid]
                    states = {i['status'] for i in items}
                    job['status'] = 'queued' if 'queued' in states else ('needs_attention' if states & {'waiting', 'failed', 'config_error', 'partial'} else 'completed')
                    job['note'] = '部分作品需要确认、配置或重试' if job['status'] == 'needs_attention' else '本批任务处理完成'
                    self.store.put('jobs', job)
            except Interrupted:
                pass
            except Exception as exc:
                job = self.store.get('jobs', jid)
                job.update(status='needs_attention', note='任务中断：' + type(exc).__name__)
                self.store.put('jobs', job)
            finally:
                self.write_report(jid)

    def find_work(self, item, provider):
        stored = item.get('selected') or self.store.mapping(item['query'])
        if stored:
            return stored
        options, complete = provider.search(item['query'])
        item['options'] = options
        exact = [o for o in options if item['query'] in (o['title'], o['original_title'])]
        # A single direct match across the retrieved search pages is explicit source evidence.
        if complete and len(exact) == 1:
            return exact[0]
        if complete and len(exact) > 1:
            item['error'] = '同名作品不唯一，请核对年份和类型'
            return None
        if not complete:
            item['error'] = '检索结果超过首版自动检查范围，请输入更具体的名称或手动确认'
            return None
        try:
            resolved = provider.resolve_aliases(item['query'])
            item['aliases'] = resolved['aliases']
            item['evidence'] = resolved['evidence']
            item['warnings'].extend(resolved['warnings'])
        except AppError as exc:
            item['warnings'].append(str(exc))
        matches = {}
        all_complete = True
        unique_aliases = {(a['name'], a['year']): a for a in item['aliases']}
        for alias in list(unique_aliases.values())[:6]:
            rows, done = provider.search(alias['name'])
            all_complete = all_complete and done
            for row in rows:
                if not any(row['provider_id'] == o['provider_id'] and row['media_type'] == o['media_type'] for o in item['options']):
                    item['options'].append(row)
                if alias['name'] in (row['title'], row['original_title']) and (not alias['year'] or row['date'][:4] == alias['year']):
                    matches[(row['media_type'], row['provider_id'])] = row
        if all_complete and len(matches) == 1:
            return next(iter(matches.values()))
        if provider.cfg['use_bangumi']:
            try:
                anime = provider.bangumi_search(item['query'])
                item['options'].extend(anime)
                # Cross-provider/season identity needs confirmation, not title similarity.
            except AppError as exc:
                item['warnings'].append('Bangumi：' + str(exc))
        item['error'] = '未获得唯一、可证实的作品对应关系，请选择条目或补充搜索词'
        return None

    def process_item(self, item, provider, job):
        require_workspace_path(job['output_dir'], '任务保存目录')
        if job.get('job_mode')=='ocr_existing':
            return self.process_existing(item,provider,job)
        self.restore_group_results(item)
        item.update(status='downloading' if item.get('selected') else 'searching', error='', warnings=[])
        item.pop('curation_progress',None)
        self.store.put('items', item)
        work = self.find_work(item, provider)
        if not work:
            item['status'] = 'waiting'
            self.store.put('items', item)
            return
        self.checkpoint(job['id'])
        plan=item.get('download_plan')
        same_work=plan and all(plan['work'][key]==work[key] for key in ('provider','media_type','provider_id'))
        if same_work:
            work=plan['work']
        elif work['provider'] == 'Bangumi':
            item['warnings'].append('Bangumi 封面对应独立条目，季度关系未确认；不从标题推断季度，不扩展续作')
            work = dict(work, first_regions=[], seasons=[])
            plan={'version':1,'work':work,'fanart':[], 'groups':[{'season':None,'images':provider.bangumi_cover(work)}]}
        else:
            if not (item.get('season_results') or item.get('curation_results')) or 'seasons' not in work or 'original_language' not in work:
                work = provider.detail(work)
            if work.get('metadata_warning'):
                item['warnings'].append(work['metadata_warning'])
            fanart, warnings = provider.fanart_posters(work)
            item['warnings'].extend(warnings)
            # Fetch and download groups independently; a later season error must not lose earlier seasons.
            season_numbers = {s['season_number'] for s in work['seasons']}
            season_numbers.update(p['season'] for p in fanart if p['season'] is not None)
            numbers=[None] if work['media_type']=='movie' else [None,*sorted(season_numbers)]
            plan={'version':1,'work':work,'fanart':fanart,'groups':[{'season':number} for number in numbers]}
            if work['media_type']=='tv' and not season_numbers:
                item['warnings'].append('数据源没有提供正常季度，未把整剧封面标为第 1 季')
        item.update(selected=work, status='downloading',download_plan=plan)
        self.store.put('items', item)
        any_error = False
        for group in plan['groups']:
            season=group['season']
            self.checkpoint(job['id'])
            if self.group_finished(item,season):
                continue
            item['active_season']=season
            if 'images' not in group or group.get('source_failed'):
                pool = [p for p in plan['fanart'] if p['season'] == season]
                group.pop('selected_images',None);group.pop('review',None)
                group['source_failed']=False
                try:
                    pool += provider.tmdb_posters(work, season)
                except AppError as exc:
                    item['warnings'].append(f'季度 {season}：{exc}')
                    group['source_failed']=True
                group['images']=pool
                self.store.put('items',item)
            pool=group['images']
            if job.get('job_mode')=='refresh_simplified':
                wid=f'{work["provider"]}:{work["media_type"]}:{work["provider_id"]}'
                original=work.get('original_language')
                saved=[p for p in self.store.all('posters') if p.get('work_key')==wid and p['season']==season and p['status']=='downloaded' and p.get('ocr_review',{}).get('version_language')==original]
                pool=[p for p in pool if p.get('language')=='zh' or (not saved and original and p.get('language')==original)]+saved
                item['scope_note']='重新查询来源标注中文的海报，并复用已有原始语言版；实际字形仍由图片核查，不把来源标记当作简体证明'
            count, failed = self.download_group(item, work, season, pool, provider, job,group_state=group)
            failed=failed or group.get('source_failed',False)
            if not count:
                item['warnings'].append(('整剧 / 条目封面' if season is None else f'第 {season} 季') + '：未取得可下载海报')
            any_error = any_error or failed
            item['season_results']=[r for r in item['season_results'] if r['season']!=season]+[{'season': season, 'downloaded': count, 'available': len(pool), 'failed': failed}]
            item['warnings'] = collapse_warnings(item['warnings'])
            self.store.put('items', item)
        item['downloaded'] = len([p for p in self.store.all('posters') if p['item_id'] == item['id'] and p['status'] == 'downloaded' and p.get('selection_status')!='archived'])
        item.update(status='partial' if any_error else 'completed', error='部分来源或图片失败，可重试' if any_error else '')
        filtered=bool(item.get('curation_results')) and sum(r.get('ocr_checked',0) for r in item['curation_results'])>0 and not any(r.get('ocr_errors',0) for r in item['curation_results'])
        if not item['downloaded'] and not filtered:
            item['status'] = 'waiting' if work['provider'] == 'Bangumi' else 'partial'
            item['error'] = '未下载到海报，请查看来源提示或重试'
        self.store.put('items', item)
        if job.get('curation_policy') and item['status']=='completed':
            self.archive_previous(item,work,job)

    def group_files(self,item,season):
        return [p for p in self.store.all('posters') if p['item_id']==item['id'] and p['season']==season
                and p['status']=='downloaded' and p.get('selection_status')!='archived'
                and Path(p['path']).is_file() and str(Path(p['path']).parent.resolve())==p.get('bucket')]

    def restore_group_results(self,item):
        """Recover pre-checkpoint tasks using their saved reviews and actual current files."""
        item.setdefault('season_results',[])
        known={row['season'] for row in item['season_results']}
        for review in item.get('curation_results',[]):
            season=review['season']
            if season in known:continue
            files=self.group_files(item,season)
            if len(files)!=review['selected']:continue
            enough_simplified=len(files)>=2 and all(p.get('retained_language')=='zh' and p.get('chinese_script_review',{}).get('script')=='simplified' and p['chinese_script_review']['certain'] for p in files)
            item['season_results'].append({'season':season,'downloaded':len(files),'available':review.get('source_total',review.get('eligible',0)),
                                           'failed':bool(review.get('ocr_errors')) and not enough_simplified})
            known.add(season)

    def group_finished(self,item,season):
        result=next((r for r in item.get('season_results',[]) if r['season']==season),None)
        if not result or result['failed']:return False
        if result['downloaded']:
            return len(self.group_files(item,season))==result['downloaded']
        review=next((r for r in item.get('curation_results',[]) if r['season']==season),None)
        return bool(review and review.get('ocr_checked') and not review['ocr_errors'] and not review['selected'])

    def archive_poster_file(self,poster,output):
        old=require_workspace_path(poster['path'])
        if not old.is_relative_to(Path(output)) or not old.is_file():return poster
        target=require_workspace_path(self.store.directory/'历史留存'/(poster['id']+'_'+uuid.uuid4().hex+old.suffix))
        target.parent.mkdir(exist_ok=True)
        if target.exists():raise AppError('历史留存目标已存在，未覆盖文件')
        shutil.move(str(old),str(target))
        for linked in self.store.all('posters'):
            if linked['path']==str(old):
                linked['path']=str(target)
                if linked['thumbnail']==str(old):linked['thumbnail']=str(target)
                self.store.put('posters',linked)
        return self.store.get('posters',poster['id'])

    def archive_previous(self,item,work,job):
        wid=f'{work["provider"]}:{work["media_type"]}:{work["provider_id"]}'
        active_paths={p['path'] for p in self.store.all('posters') if p['item_id']==item['id'] and p['status']=='downloaded' and p.get('selection_status')!='archived'}
        affected=set()
        items={i['id']:i for i in self.store.all('items')}
        for row in self.store.all('posters'):
            previous=self.store.get('posters',row['id'])
            if previous.get('work_key')==wid and previous['item_id']!=item['id'] and previous['status']=='downloaded':
                if previous['path'] not in active_paths:
                    previous=self.archive_poster_file(previous,job['output_dir'])
                previous.update(selection_status='archived',archived_by=job['id'])
                self.store.put('posters',previous)
                affected.add(items[previous['item_id']]['job_id'])
        for jid in affected:self.write_report(jid)

    def process_existing(self,item,provider,job):
        self.restore_group_results(item)
        item.update(status='reviewing',warnings=[],error='')
        self.store.put('items',item)
        work=item['selected'];groups={}
        for pid in job['poster_scope'][item['query']]:
            poster=self.store.get('posters',pid)
            if not poster or not Path(poster['path']).is_file():raise AppError('待核查的原图不存在，未替换当前精选')
            groups.setdefault(poster['season'],[]).append(poster)
        failed=False
        plan=item.setdefault('download_plan',{'version':1,'work':work,'groups':[]})
        for season,pool in groups.items():
            self.checkpoint(job['id'])
            if self.group_finished(item,season):continue
            group=next((g for g in plan['groups'] if g['season']==season),None)
            if group is None:
                group={'season':season};plan['groups'].append(group)
            item['active_season']=season
            count,error=self.download_group(item,work,season,pool,provider,job,group_state=group)
            failed=failed or error
            item['season_results']=[r for r in item['season_results'] if r['season']!=season]+[{'season':season,'downloaded':count,'available':len(pool),'failed':error}]
            self.store.put('items',item)
        item['downloaded']=len([p for p in self.store.all('posters') if p['item_id']==item['id'] and p['status']=='downloaded' and p.get('selection_status')!='archived'])
        item.update(status='partial' if failed else 'completed',error='部分 OCR 或文件处理失败，请重试' if failed else '')
        if not item['downloaded'] and not failed:item['filter_note']='OCR 未确认简体中文或原始语言版本，已全部排除；历史原图保留'
        self.store.put('items',item)
        if not failed:self.archive_previous(item,work,job)

    def download_group(self, item, work, season, pool, provider, job,group_state=None):
        review_failed=False
        if job.get('curation_policy'):
            item['status'] = 'reviewing'
            def progress(result):
                item['curation_progress'] = {k: v for k, v in result.items() if k != 'decisions'} | {'season': season}
                self.store.put('items', item)
            self.store.put('items', item)
            if group_state is not None and 'selected_images' in group_state and not group_state.get('review_failed'):
                pool,review=group_state['selected_images'],group_state['review']
            else:
                pool, review = Curator(self.store, provider, progress).select(pool, work)
            item.setdefault('curation_results', [])
            item['curation_results'] = [r for r in item['curation_results'] if r['season'] != season]
            item['curation_results'].append(dict(review, season=season))
            item['warnings'] = collapse_warnings([*item['warnings'], *review['warnings']])
            enough_simplified=len(pool)>=2 and all(
                p['retained_language']=='zh' and p.get('chinese_script_review',{}).get('script')=='simplified' and p['chinese_script_review']['certain'] for p in pool)
            review_failed=bool(review.get('ocr_errors')) and not enough_simplified
            if group_state is not None:
                group_state.update(selected_images=pool,review=review,review_failed=review_failed)
            if review.get('ocr_errors') and enough_simplified:
                item['warnings'].append('已取得达到上限的合格简体海报；其余 OCR 失败图片未采用，保留错误记录但不阻止本作品完成')
            item['status'] = 'downloading'
            self.store.put('items', item)
        wid = f'{work["provider"]}:{work["media_type"]}:{work["provider_id"]}'
        base = Path(job['output_dir'])
        label = '电影' if work['media_type'] == 'movie' else ('条目封面_季度未确认' if work['provider'] == 'Bangumi' else ('整剧封面' if season is None else f'第{season:02d}季'))
        folder = base / safe_name(f'{work["title"]}_{work["date"][:4]}_{work["provider"]}_{work["media_type"]}_{work["provider_id"]}')
        if work['media_type']!='movie':folder=folder/label
        folder.mkdir(parents=True, exist_ok=True)
        bucket = str(folder.resolve())
        selected_urls = {image['url'] for image in pool}
        selected_images = {image['url']:image for image in pool}
        if job.get('curation_policy') and not review_failed:
            for p in self.store.all('posters'):
                if p['item_id']==item['id'] and p.get('bucket')==bucket and p['status']=='downloaded' and p['url'] not in selected_urls:
                    p=self.archive_poster_file(p,job['output_dir'])
                    p['selection_status']='archived'
                    self.store.put('posters',p)
        limit = 2
        existing = [p for p in self.store.all('posters') if p['item_id']==item['id'] and p.get('bucket') == bucket and p['status'] == 'downloaded' and p.get('selection_status')!='archived' and Path(p['path']).is_file() and str(Path(p['path']).parent.resolve())==bucket
                    and (not job.get('curation_policy') or p['url'] in selected_urls)]
        # Retry files count toward the same per-movie or per-season budget.
        unique = {p['url']: p for p in existing}
        count, failed = 0, review_failed
        for p in unique.values():
            current=next((v for v in existing if v['item_id']==item['id'] and v['url']==p['url']),None)
            reused = dict(current or p, id=current['id'] if current else uuid.uuid4().hex, item_id=item['id'],selection_status='active')
            if job.get('curation_policy'):
                for field in ('ocr_result','ocr_review','ocr_review_policy','retained_language','visual_review','composition_id','selection_policy','review_preview'):
                    reused[field]=selected_images[p['url']][field]
                if selected_images[p['url']].get('chinese_script_review'):
                    reused['chinese_script_review']=selected_images[p['url']]['chinese_script_review']
            self.store.put('posters', reused)
            count += 1
        for img in rank_images(pool, work.get('first_regions', [])):
            self.checkpoint(job['id'])
            if img['url'] in unique or len(unique) >= limit:
                continue
            prior = next((p for p in self.store.all('posters') if p['item_id'] == item['id'] and p['url'] == img['url'] and p.get('selection_status')!='archived'), None)
            record = dict(img, id=prior['id'] if prior else uuid.uuid4().hex, item_id=item['id'], work_key=wid,
                          title=work['title'], original_title=work['original_title'], bucket=bucket,
                          status='downloading', path='', thumbnail='', error='', selection_status='active')
            try:
                local = next((p for p in self.store.all('posters') if p['url'] == img['url'] and p['status'] == 'downloaded' and Path(p['path']).is_file()), None)
                data = Path(local['path']).read_bytes() if local else provider.net.download(img['url'])
                ext, width, height = inspect_image(data)
                path = folder / (safe_name(img['source']) + '_' + record['id'] + ext)
                # Unique opaque filenames prevent accidental replacement of user files.
                part = path.with_suffix(path.suffix + '.part')
                with part.open('xb') as f:
                    f.write(data)
                part.replace(path)
                thumb = self.store.directory / 'thumbnails' / (record['id'] + '.jpg')
                thumb.parent.mkdir(exist_ok=True)
                from PIL import Image
                try:
                    with Image.open(path) as im:
                        im.thumbnail((480, 640))
                        im.convert('RGB').save(thumb, 'JPEG', quality=85)
                except OSError:
                    thumb = path
                record.update(status='downloaded', path=str(path), thumbnail=str(thumb), width=width, height=height,
                              bytes=len(data), resolution_note='长边不足 2048px' if max(width, height) < 2048 else '长边至少 2048px',
                              orientation='竖版' if height > width else ('方形' if height == width else '横版'), downloaded_at=utc_now())
                unique[img['url']] = record
                count += 1
            except Interrupted:
                raise
            except Exception as exc:
                failed = True
                record.update(status='failed', error=str(exc) if isinstance(exc, AppError) else '图片保存或解码失败：' + type(exc).__name__)
            self.store.put('posters', record)
            item['downloaded'] = len([p for p in self.store.all('posters') if p['item_id'] == item['id'] and p['status'] == 'downloaded' and p.get('selection_status')!='archived'])
            self.store.put('items', item)
        return count, failed

    def search_item(self, iid, query):
        item = self.store.get('items', iid)
        if not item or item['status'] not in ('waiting', 'failed', 'config_error', 'partial'):
            raise AppError('只有待处理项目可以重新搜索')
        query = str(query).strip()
        if not query or len(query) > 240:
            raise AppError('请输入有效搜索词')
        provider = self.providers()
        rows, complete = provider.search(query)
        if provider.cfg['use_bangumi']:
            try:
                rows.extend(provider.bangumi_search(query))
            except AppError:
                pass
        item.update(options=rows, rejected_options=[], status='waiting', error='' if complete else '结果较多，请补充更准确的名称')
        self.store.put('items', item)
        return item

    def option_poster(self,iid,index):
        item=self.store.get('items',iid)
        if not item or type(index) is not int or not 0<=index<len(item['options']):
            raise AppError('待核对条目不存在')
        option=item['options'][index]
        key={k:option[k] for k in ('provider','media_type','provider_id')}
        cached=self.store.cache('identity_cover',key)
        if cached and Path(cached['path']).is_file():return Path(cached['path'])
        provider=self.providers()
        try:
            url=option.get('poster_preview_url') or provider.identity_cover_url(option)
            if not url:return None
            raw=provider.net.download(url);inspect_image(raw)
            import io
            from PIL import Image
            folder=self.store.directory/'match_previews';folder.mkdir(exist_ok=True)
            path=folder/(uuid.uuid4().hex+'.jpg')
            with Image.open(io.BytesIO(raw)) as image:
                image.thumbnail((600,900));image.convert('RGB').save(path,'JPEG',quality=90)
            self.store.cache('identity_cover',key,{'path':str(path),'source_url':url})
            return path
        except (AppError,OSError,ValueError):
            return None

    def reject_option(self,iid,index):
        with self.mutation_lock:
            item=self.store.get('items',iid)
            if not item or item['status']!='waiting':raise AppError('只有待确认作品可以更换条目')
            if type(index) is not int or not 0<=index<len(item['options']):raise AppError('只能排除已展示的条目')
            option=item['options'][index]
            identity={k:option[k] for k in ('provider','media_type','provider_id')}
            rejected=item.setdefault('rejected_options',[])
            if identity not in rejected:rejected.append(identity)
            self.store.put('items',item)
        self.write_report(item['job_id'])
        return item

    def reset_options(self,iid):
        with self.mutation_lock:
            item=self.store.get('items',iid)
            if not item or item['status']!='waiting':raise AppError('只有待确认作品可以重新查看条目')
            item['rejected_options']=[];self.store.put('items',item)
        self.write_report(item['job_id'])
        return item

    def confirm(self, iid, provider_name, media_type, provider_id):
        with self.mutation_lock:
            item = self.store.get('items', iid)
            if not item or item['status'] != 'waiting':
                raise AppError('项目不在待确认状态')
            selected = next((o for o in item['options'] if o['provider'] == provider_name and o['media_type'] == media_type and str(o['provider_id']) == str(provider_id)), None)
            if not selected:
                raise AppError('只能确认已检索并展示的作品条目')
            if {k:selected[k] for k in ('provider','media_type','provider_id')} in item.get('rejected_options',[]):
                raise AppError('该条目已标记不是这个，请先重新查看本组再确认')
            self.store.mapping(item['query'], selected)
            item.update(selected=selected, status='queued', error='')
            self.store.put('items', item)
            job = self.store.get('jobs', item['job_id'])
            if job['status'] not in ('running', 'paused'):
                job.update(status='queued', note='')
                self.store.put('jobs', job)
        self.wake.set()
        return item

    def report(self, jid):
        job = self.store.get('jobs', jid)
        if not job:
            raise AppError('任务不存在')
        items = [{k:v for k,v in i.items() if k!='download_plan'} for i in self.store.all('items') if i['job_id'] == jid]
        ids = {i['id'] for i in items}
        posters = [p for p in self.store.all('posters') if p['item_id'] in ids]
        return {'job': job, 'items': items, 'posters': posters, 'exported_at': utc_now()}

    def write_report(self, jid):
        try:
            payload = self.report(jid)
            folder = require_workspace_path(self.store.directory/'任务报告', '任务报告目录')
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (jid + '.json')
            temp = target.with_suffix('.tmp')
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(target)
        except (OSError, AppError):
            pass  # The database remains the source for report export even if the output disk is unavailable.

    def snapshot(self):
        jobs = [j for j in self.store.all('jobs') if not j.get('archived')]
        items, posters = self.store.all('items'), self.store.all('posters')
        visible_ids = {j['id'] for j in jobs}
        public_items=[]
        for item in items:
            if item['job_id'] not in visible_ids:continue
            current=[p for p in posters if p['item_id']==item['id'] and p['status']=='downloaded' and p.get('selection_status')!='archived']
            archived={p['path'] for p in posters if p['item_id']==item['id'] and p['status']=='downloaded' and p.get('selection_status')=='archived'}
            counts={}
            for p in current:counts.setdefault(p['season'],set()).add(p['path'])
            results={r['season']:r for r in item.get('season_results',[])}
            for review in item.get('curation_results',[]):
                if review['season'] not in results:
                    files=[p for p in current if p['season']==review['season']]
                    enough=len(files)>=2 and all(p.get('retained_language')=='zh' and p.get('chinese_script_review',{}).get('script')=='simplified' and p['chinese_script_review']['certain'] for p in files)
                    results[review['season']]={'downloaded':review['selected'],'failed':bool(review.get('ocr_errors')) and not enough}
            seasons={s['season_number'] for s in (item.get('selected') or {}).get('seasons',[])}
            seasons.update(s for s in results if s is not None)
            done=sum(not results.get(s,{}).get('failed',True) and len(counts.get(s,set()))==results[s]['downloaded'] for s in seasons)
            group_ids={group['season'] for group in item.get('download_plan',{}).get('groups',[])}
            if item.get('selected'):group_ids.update({None,*seasons})
            reviews={row['season']:row for row in item.get('curation_results',[])}
            def group_ready(number):
                row=results.get(number,{});review=reviews.get(number,{})
                return not row.get('failed',True) and len(counts.get(number,set()))==row['downloaded'] and bool(row['downloaded'] or (review.get('ocr_checked') and not review.get('ocr_errors') and not review.get('selected')))
            groups_done=sum(group_ready(number) for number in group_ids)
            public={k:v for k,v in item.items() if k not in ('evidence','download_plan')}
            public['resume_progress']={'saved':sum(len(paths) for paths in counts.values()),'archived':len(archived),'seasons_done':done,'seasons_saved':sum(bool(counts.get(s)) for s in seasons),'seasons_total':len(seasons),'groups_done':groups_done,'groups_total':len(group_ids),
                                       'needs_retry':item['status'] in ('partial','failed','config_error') or any(r.get('failed') for r in results.values())}
            public_items.append(public)
        for job in jobs:
            children = [i for i in items if i['job_id'] == job['id']]
            public_children=[i for i in public_items if i['job_id']==job['id']]
            job['total'] = len(children)
            job['done'] = sum(i['status'] in ('completed', 'partial', 'waiting', 'failed', 'config_error') for i in children)
            job['downloaded'] = sum(i['resume_progress']['saved'] for i in public_children)
            job['completed']=sum(i['status']=='completed' for i in children)
            job['with_posters']=sum(i['resume_progress']['saved']>0 for i in public_children)
            job['archived_count']=sum(i['resume_progress']['archived'] for i in public_children)
        return {'jobs': list(reversed(jobs)), 'items': public_items, 'posters': posters}
