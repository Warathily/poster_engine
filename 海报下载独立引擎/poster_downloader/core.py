from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image


SAMPLE = '捕蝇纸\\降临\\升级\\极速车王\\极速风流\\机械姬\\源代码\\明日边缘\\利刃出鞘\\爆裂鼓手'
SECRET_FIELDS = ('tmdb_token', 'tmdb_api_key', 'fanart_key', 'deepseek_key')
_poster_workspace = os.environ.get('POSTER_WORKSPACE_ROOT')
if _poster_workspace and not Path(_poster_workspace).is_absolute():
    raise ValueError('POSTER_WORKSPACE_ROOT 必须是明确的绝对路径')
WORKSPACE_ROOT = Path(_poster_workspace).resolve() if _poster_workspace else Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = WORKSPACE_ROOT / '海报下载'


class AppError(Exception):
    pass


class Interrupted(Exception):
    pass


def require_workspace_path(value, label='文件路径'):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise AppError(label + '必须是工作区内的绝对路径')
    resolved = path.resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT):
        raise AppError(f'{label}必须位于 {WORKSPACE_ROOT} 工作区内')
    return resolved


def workspace_temp_dir():
    path = require_workspace_path(WORKSPACE_ROOT / 'outputs' / 'poster_downloader_tmp', '测试临时目录')
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def parse_list(text):
    if not isinstance(text, str) or len(text) > 100000:
        raise AppError('片单必须为文本，且不超过 100000 字符')
    values = list(dict.fromkeys(x.strip() for x in re.split(r'[\\\r\n;；]+', text) if x.strip()))
    if not values or len(values) > 500:
        raise AppError('每批请输入 1 至 500 部作品')
    if any(len(x) > 240 for x in values):
        raise AppError('单条作品名不能超过 240 字符')
    return values


def safe_name(value):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(value)).strip(' .')[:80]
    if not value or value.upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        value = '_' + value
    return value


def inspect_image(data):
    if len(data) > 60 * 1024 * 1024:
        raise AppError('图片超过 60 MiB 单文件上限')
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        width, height = img.size
        ext = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp', 'GIF': '.gif', 'TIFF': '.tiff'}.get(img.format)
    if not ext:
        raise AppError('图片格式不支持')
    return ext, width, height


def rank_images(images, first_regions):
    # Only explicit provenance may establish territory or a shared design.
    result, urls, source_ids, designs = [], set(), set(), set()
    ordered = sorted(images, key=lambda p: (
        not (p.get('region') in first_regions and bool(p.get('region_evidence'))),
        p.get('design_status') != 'official',
        not (p.get('height', 0) > p.get('width', 0)),
        -p.get('width', 0) * p.get('height', 0),
        -float(p.get('rating') or 0),
    ))
    for p in ordered:
        identity = (p['source'], p['source_id'])
        design = p.get('design_id')
        if p.get('design_status') == 'fanmade' or p['url'] in urls or identity in source_ids or (design and design in designs):
            continue
        urls.add(p['url'])
        source_ids.add(identity)
        if design:
            designs.add(design)
        result.append(p)
    return result


class Store:
    def __init__(self, directory):
        self.directory = require_workspace_path(directory, '数据目录')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = self.directory / 'library.sqlite3'
        self.lock = threading.RLock()
        self.config_path = self.directory / 'settings.json'
        self.settings = {
            'tmdb_token': '', 'tmdb_api_key': '', 'fanart_key': '', 'deepseek_key': '',
            'api_proxy': '', 'image_proxy': '', 'output_dir': str(self.directory / '海报'),
            'use_deepseek': True, 'use_bangumi': True, 'visual_dedup': True,
        }
        if self.config_path.exists():
            self.settings.update(json.loads(self.config_path.read_text(encoding='utf-8')))
        self.settings['output_dir'] = str(require_workspace_path(self.settings['output_dir'], '海报保存目录'))
        with self.connection() as c:
            c.executescript('''
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, job_id TEXT NOT NULL, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS posters(id TEXT PRIMARY KEY, item_id TEXT NOT NULL, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS mappings(query TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS review_cache(scope TEXT NOT NULL, cache_key TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(scope, cache_key));
                CREATE INDEX IF NOT EXISTS item_jobs ON items(job_id);
                CREATE INDEX IF NOT EXISTS poster_items ON posters(item_id);
            ''')

    @contextmanager
    def connection(self):
        with self.lock:
            c = sqlite3.connect(self.db, timeout=15)
            try:
                yield c
                c.commit()
            finally:
                c.close()

    def config(self, public=False):
        with self.lock:
            data = dict(self.settings)
        if public:
            for field in SECRET_FIELDS:
                data[field + '_set'] = bool(data.pop(field))
            data['data_dir'] = str(self.directory)
        return data

    def save_config(self, patch):
        with self.lock:
            new = dict(self.settings)
            for k in new:
                if k not in patch:
                    continue
                if k in SECRET_FIELDS and patch[k] == '':
                    continue  # Blank password fields preserve stored credentials.
                new[k] = patch[k]
            for field in ('api_proxy', 'image_proxy'):
                value = new[field]
                if not isinstance(value, str):
                    raise AppError('代理地址必须为文本')
                if value:
                    u = urlparse(value)
                    if u.scheme not in ('http', 'https', 'socks5', 'socks5h') or not u.hostname or not u.port:
                        raise AppError('代理格式应为 http://主机:端口 或 socks5h://主机:端口')
            for k in SECRET_FIELDS:
                if not isinstance(new[k], str):
                    raise AppError('凭据必须为文本')
                new[k] = new[k].strip()
            if not all(isinstance(new[k], bool) for k in ('use_deepseek', 'use_bangumi', 'visual_dedup')):
                raise AppError('开关值必须为布尔值')
            output = require_workspace_path(new['output_dir'], '海报保存目录')
            output.mkdir(parents=True, exist_ok=True)
            new['output_dir'] = str(output.resolve())
            temp = self.config_path.with_suffix('.tmp')
            temp.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(self.config_path)
            self.settings = new
        return self.config(public=True)

    def put(self, table, record):
        if table not in ('jobs', 'items', 'posters'):
            raise AppError('未知记录类型')
        record = dict(record)
        record['updated_at'] = utc_now()
        payload = json.dumps(record, ensure_ascii=False)
        with self.connection() as c:
            if table == 'items':
                c.execute('INSERT INTO items VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET job_id=excluded.job_id, data=excluded.data', (record['id'], record['job_id'], payload))
            elif table == 'posters':
                c.execute('INSERT INTO posters VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET item_id=excluded.item_id, data=excluded.data', (record['id'], record['item_id'], payload))
            else:
                c.execute('INSERT INTO jobs VALUES(?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data', (record['id'], payload))
        return record

    def get(self, table, record_id):
        return next((r for r in self.all(table) if r['id'] == record_id), None)

    def all(self, table):
        if table not in ('jobs', 'items', 'posters'):
            raise AppError('未知记录类型')
        with self.connection() as c:
            return [json.loads(r[0]) for r in c.execute(f'SELECT data FROM {table} ORDER BY rowid')]

    def mapping(self, query, value=None):
        with self.connection() as c:
            if value is not None:
                c.execute('INSERT OR REPLACE INTO mappings VALUES(?,?)', (query, json.dumps(value, ensure_ascii=False)))
            row = c.execute('SELECT data FROM mappings WHERE query=?', (query,)).fetchone()
            return json.loads(row[0]) if row else None

    def cache(self, scope, key, value=None):
        # The full, explicit input is the key; no content digests are used.
        encoded = json.dumps(key, ensure_ascii=False, separators=(',', ':'))
        with self.connection() as c:
            if value is not None:
                c.execute('INSERT INTO review_cache VALUES(?,?,?) ON CONFLICT(scope,cache_key) DO UPDATE SET data=excluded.data',
                          (scope, encoded, json.dumps(value, ensure_ascii=False)))
            row = c.execute('SELECT data FROM review_cache WHERE scope=? AND cache_key=?', (scope, encoded)).fetchone()
            return json.loads(row[0]) if row else None


class Network:
    def __init__(self, config, checkpoint=lambda: None):
        self.config = config
        self.checkpoint = checkpoint
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers['User-Agent'] = 'PosterHarbor/1.0 (personal local poster collection)'
        self.last = {}

    def fork(self):
        return Network(self.config, self.checkpoint)

    def request(self, method, url, image=False, **kwargs):
        proxy = self.config['image_proxy' if image else 'api_proxy']
        proxies = {'http': proxy, 'https': proxy} if proxy else {}
        timeout = kwargs.pop('request_timeout', (10, 45))
        host = urlparse(url).hostname
        delay = 0.4 - (time.monotonic() - self.last.get(host, 0))
        if delay > 0:
            time.sleep(delay)
        for attempt in range(3):
            self.checkpoint()
            try:
                response = self.session.request(method, url, proxies=proxies, timeout=timeout, **kwargs)
            except requests.RequestException:
                if attempt < 2:
                    self.session.close()
                    self.session = requests.Session()
                    self.session.trust_env = False
                    self.session.headers['User-Agent'] = 'PosterHarbor/1.0 (personal local poster collection)'
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise AppError(f'{host} 连接失败，请检查代理、网络或 SOCKS 依赖') from None
            self.last[host] = time.monotonic()
            if response.status_code == 429 or response.status_code >= 500:
                try:
                    wait = max(float(response.headers.get('Retry-After', 1 + attempt)), 1)
                except ValueError:
                    wait = 2 + attempt
                response.close()
                if attempt < 2 and wait <= 30:
                    until = time.monotonic() + wait
                    while time.monotonic() < until:
                        self.checkpoint()
                        time.sleep(max(0, min(0.25, until - time.monotonic())))
                    continue
                raise AppError(f'{host} 限流或暂不可用，请稍后重试')
            if response.status_code >= 400:
                code = response.status_code
                response.close()
                message = {401: '凭据无效或未授权', 402: '账户余额不足', 403: '访问被拒绝', 404: '未找到资源'}.get(code, '请求失败')
                raise AppError(f'{host} HTTP {code}：{message}')
            return response
        raise AppError('请求失败')

    def json(self, method, url, **kwargs):
        with self.request(method, url, **kwargs) as r:
            try:
                return r.json()
            except ValueError:
                raise AppError(f'{urlparse(url).hostname} 返回了非 JSON 内容') from None

    def download(self, url):
        chunks, size = [], 0
        with self.request('GET', url, image=True, stream=True) as r:
            for chunk in r.iter_content(65536):
                self.checkpoint()
                size += len(chunk)
                if size > 60 * 1024 * 1024:
                    raise AppError('图片超过 60 MiB 单文件上限')
                chunks.append(chunk)
        return b''.join(chunks)
