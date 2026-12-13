from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import socket
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .core import AppError, SAMPLE, Store, DEFAULT_DATA_DIR, require_workspace_path
from .engine import Engine
from .lifecycle import BackendLease


STATIC = Path(__file__).parent / 'static'


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(engine,on_shutdown=None,desktop_owner=None):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, payload, status=200):
            self.send_bytes(json.dumps(payload, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8', status)

        def send_bytes(self, data, content_type, status=200, attachment=False):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            if attachment:
                self.send_header('Content-Disposition', 'attachment; filename="poster-report.json"')
            try:
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Navigation can close a response before its image finishes sending.

        def valid_host(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

        def do_GET(self):
            if not self.valid_host():
                return self.reply({'error': '仅允许本机地址访问'}, 403)
            path = urlparse(self.path).path
            try:
                if path == '/api/bootstrap':
                    return self.reply({'app_id': 'poster-harbor', 'features':['poster-review-cards','desktop-backend-v1']+(['resumable-downloads-v1'] if engine.resume_capable else []), 'token': token, 'settings': engine.store.config(public=True), 'sample': SAMPLE})
                if path == '/api/state':
                    return self.reply(engine.snapshot())
                if path.startswith('/api/option-poster/'):
                    parts=path.split('/')
                    if len(parts)!=5 or not parts[4].isdigit():raise AppError('海报预览地址无效')
                    file=engine.option_poster(parts[3],int(parts[4]))
                    return self.send_bytes(file.read_bytes() if file else (STATIC/'no-poster.svg').read_bytes(), 'image/jpeg' if file else 'image/svg+xml')
                if path.startswith('/api/reports/'):
                    data = json.dumps(engine.report(path.split('/')[-1]), ensure_ascii=False, indent=2).encode('utf-8')
                    return self.send_bytes(data, 'application/json; charset=utf-8', attachment=True)
                if path.startswith('/media/'):
                    parts = path.split('/')
                    if len(parts) != 4 or parts[3] not in ('thumbnail', 'original'):
                        raise AppError('图片路径无效')
                    poster = engine.store.get('posters', parts[2])
                    if not poster or poster['status'] != 'downloaded':
                        raise AppError('图片不存在')
                    file = Path(poster['thumbnail' if parts[3] == 'thumbnail' else 'path'])
                    return self.send_bytes(file.read_bytes(), mimetypes.guess_type(file)[0] or 'application/octet-stream')
                routes = {'/no-poster.svg': ('no-poster.svg','image/svg+xml'), '/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8'), '/logo.svg': ('logo.svg', 'image/svg+xml'), '/tmdb-logo.svg': ('tmdb-logo.svg', 'image/svg+xml')}
                if path not in routes:
                    return self.reply({'error': '页面不存在'}, 404)
                name, mime = routes[path]
                return self.send_bytes((STATIC / name).read_bytes(), mime)
            except AppError as exc:
                return self.reply({'error': str(exc)}, 400)
            except OSError:
                return self.reply({'error': '文件无法读取，可能已被移动或磁盘不可用'}, 404)

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 0 or length > 200000:
                    return self.reply({'error': '请求内容过大'}, 400)
                raw = self.rfile.read(length)
            except (ValueError, OSError):
                return self.reply({'error': '请求内容无法读取'}, 400)
            if not self.valid_host() or self.headers.get('X-App-Token') != token:
                return self.reply({'error': '请求验证失败，请刷新页面'}, 403)
            origin = self.headers.get('Origin')
            if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
                return self.reply({'error': '请求来源不允许'}, 403)
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise AppError('请求内容必须为对象')
                path = urlparse(self.path).path
                if path == '/api/desktop/shutdown':
                    if not desktop_owner or self.headers.get('X-Desktop-Owner')!=desktop_owner or not on_shutdown:
                        return self.reply({'error':'此请求不能关闭该后台服务'},403)
                    for job in engine.store.all('jobs'):
                        if job['status'] in ('queued','running'):engine.control(job['id'],'pause')
                    engine.stop.set();engine.wake.set()
                    self.reply({'message':'任务已暂停，正在退出'})
                    threading.Thread(target=on_shutdown,daemon=True).start()
                    return
                if path == '/api/settings':
                    return self.reply(engine.store.save_config(data))
                if path == '/api/jobs':
                    return self.reply(engine.create_job(data.get('text', ''), data.get('title', '')), 201)
                if path == '/api/jobs/hide':
                    return self.reply(engine.hide_job(data['id']))
                if path == '/api/control':
                    return self.reply(engine.control(data['id'], data['action']))
                if path == '/api/refine':
                    return self.reply(engine.refine(data['id']), 201)
                if path == '/api/ocr-current':
                    return self.reply(engine.ocr_current(),201)
                if path == '/api/refresh-simplified':
                    return self.reply(engine.ocr_current(refresh_sources=True),201)
                if path == '/api/search':
                    return self.reply(engine.search_item(data['id'], data['query']))
                if path == '/api/confirm':
                    return self.reply(engine.confirm(data['id'], data['provider'], data['media_type'], data['provider_id']))
                if path == '/api/reject-option':
                    return self.reply(engine.reject_option(data['id'],data['index']))
                if path == '/api/reset-options':
                    return self.reply(engine.reset_options(data['id']))
                if path == '/api/test':
                    provider = engine.providers()
                    target = data['target']
                    if target == 'tmdb':
                        provider.tmdb('/configuration',use_cache=False)
                        return self.reply({'message': 'TMDB 认证及数据接口连接成功'})
                    if target == 'fanart':
                        if not provider.cfg['fanart_key']:
                            raise AppError('请先保存 Fanart.tv 凭据')
                        # ID 17645 is an explicit example in the official Fanart client README.
                        provider.net.json('GET', 'https://webservice.fanart.tv/v3.2/movies/17645', headers={'api-key': provider.cfg['fanart_key']})
                        return self.reply({'message': 'Fanart.tv 认证及数据接口连接成功'})
                    if target == 'deepseek':
                        if not provider.cfg['deepseek_key']:
                            raise AppError('请先保存 DeepSeek 凭据')
                        result = provider.net.json('GET', 'https://api.deepseek.com/models', headers={'Authorization': 'Bearer ' + provider.cfg['deepseek_key']})
                        if not any(m['id'] == 'deepseek-flash' for m in result['data']):
                            raise AppError('账户返回的模型列表中没有 deepseek-flash')
                        return self.reply({'message': 'DeepSeek 认证成功，已确认 deepseek-flash 可用'})
                    if target == 'image':
                        # Path is taken from the official TMDB image-basics example.
                        image = provider.net.download('https://image.tmdb.org/t/p/w500/1E5baAaEse26fej7uHcjOgEE2t2.jpg')
                        from .core import inspect_image
                        _, width, height = inspect_image(image)
                        return self.reply({'message': f'TMDB 图片服务器连接成功，收到 {width}×{height} 图片；其他图片服务器需随任务验证'})
                    raise AppError('未知连接测试')
                if path == '/api/open-folder':
                    if 'job_id' in data:
                        job = engine.store.get('jobs', data['job_id'])
                        if not job:
                            raise AppError('任务不存在')
                        folder = Path(job['output_dir'])
                    else:
                        folder = Path(engine.store.config()['output_dir'])
                        if data.get('originals'):
                            folder = engine.store.directory/'历史留存'
                    folder = require_workspace_path(folder, '海报目录')
                    folder.mkdir(parents=True, exist_ok=True)
                    if os.name == 'nt':
                        os.startfile(str(folder))
                    else:
                        raise AppError('当前平台请手动打开保存目录')
                    return self.reply({'message': '已打开保存目录'})
                return self.reply({'error': '接口不存在'}, 404)
            except (AppError, ValueError, KeyError, TypeError) as exc:
                return self.reply({'error': str(exc) if isinstance(exc, AppError) else '请求字段不符合接口定义'}, 400)
            except OSError:
                return self.reply({'error': '本机文件读写失败，请检查保存目录及磁盘权限'}, 400)
            except Exception as exc:
                return self.reply({'error': '操作失败：' + type(exc).__name__}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description='海报拾光 · 独立海报批量下载器')
    parser.add_argument('--port', type=int, default=7879)
    parser.add_argument('--data-dir', type=Path, help='工作区内的数据目录')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--desktop',action='store_true')
    args = parser.parse_args()
    directory = require_workspace_path(args.data_dir or DEFAULT_DATA_DIR, '数据目录')
    desktop_owner=os.environ.get('POSTER_DESKTOP_OWNER') if args.desktop else None
    if args.desktop and not desktop_owner:parser.error('桌面后台缺少所属应用标识')
    try:
        server = LocalServer(('127.0.0.1', args.port), BaseHTTPRequestHandler)
    except OSError:
        import requests
        session = requests.Session()
        session.trust_env = False
        url = f'http://127.0.0.1:{args.port}'
        try:
            response = session.get(url + '/api/bootstrap', timeout=3)
            if response.json().get('app_id') == 'poster-harbor':
                print(f'海报拾光已在运行：{url}', flush=True)
                if not args.no_browser:
                    webbrowser.open(url)
                return
        except (requests.RequestException, ValueError):
            pass
        finally:
            session.close()
        parser.exit(1, '端口已被其他服务占用，请使用 --port 指定另一个本机端口。\n')
    lease=BackendLease(directory)
    try:lease.acquire()
    except AppError as exc:
        server.server_close();parser.exit(1,str(exc)+'\n')
    legacy_url=os.environ.get('POSTER_LEGACY_BACKEND') if args.desktop else None
    if legacy_url:
        from .legacy_bridge import LegacyClient,BridgeStore,LegacyEngine
        store=BridgeStore(directory);store.legacy=LegacyClient(legacy_url,directory)
        engine=LegacyEngine(store,store.legacy)
    else:
        store = Store(directory)
        engine = Engine(store)
    server.RequestHandlerClass = make_handler(engine,server.shutdown,desktop_owner)
    server.daemon_threads = True
    lease.publish(server.server_port,args.desktop)
    url = f'http://127.0.0.1:{server.server_port}'
    if args.desktop:
        print(json.dumps({'event':'poster-backend-ready','protocol':1,'port':server.server_port,'pid':os.getpid(),'data_dir':str(store.directory),'mode':'legacy-bridge' if legacy_url else 'owned'},ensure_ascii=False),flush=True)
    else:
        print(f'海报拾光已启动：{url}\n数据目录：{store.directory}\n关闭此窗口或按 Ctrl+C 停止服务。', flush=True)
    if not args.no_browser and not args.desktop:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop.set()
        engine.wake.set()
        server.server_close()
        if engine.thread.is_alive():engine.thread.join(2)
        lease.close()


if __name__ == '__main__':
    main()
