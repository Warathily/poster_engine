"""Explicitly synthetic upstream HTTP service; never used by the application launcher."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from poster_downloader.core import Network


def fixture_image(index=1):
    im = Image.new('RGB', (420, 630), ('#8c414d', '#486c64', '#566a8a')[index % 3])
    draw = ImageDraw.Draw(im)
    draw.rectangle((28, 28, 392, 602), outline='#edd8c5', width=2)
    draw.ellipse((70 + index % 25, 110, 350, 390), fill='#d7b69c')
    draw.text((50, 470), f'TEST POSTER {index:02d}', fill='white', stroke_width=1)
    draw.text((50, 520), 'SYNTHETIC TEST IMAGE', fill='white')
    output = io.BytesIO()
    im.save(output, 'PNG')
    return output.getvalue()


class Upstream:
    def __init__(self):
        self.hits = []
        self.alias_content = '《测试译名》（英语：Test Original）是一部 2020 年电影。'
        self.model_answer = {'aliases': [{'name': 'Test Original', 'source_index': 0,
                                         'quote': self.alias_content, 'year': '2020'}]}
        self.vision_override = None
        self.version_override = None
        self.script_override = None
        self.ocr_text = 'TEST POSTER'
        self.ocr_finish_reason = 'stop'
        self.ocr_finish_reasons = []
        self.ocr_error = False
        self.ocr_calls = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                outer.hits.append(path)
                if path.startswith('/original/'):
                    index = int(path.rsplit('/', 1)[1].split('.')[0])
                    payload = b'not an image' if index == 0 else fixture_image(index)
                    mime = 'image/png'
                else:
                    mime = 'application/json'
                    data = outer.get(path, parse_qs(parsed.query))
                    if data is None:
                        self.send_error(404)
                        return
                    payload = json.dumps(data, ensure_ascii=False).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                raw=self.rfile.read(int(self.headers['Content-Length']))
                if self.path=='/v1/tools/ocr':
                    outer.ocr_calls+=1
                    if b'name="purpose"' not in raw or b'text_recognition' not in raw or b'name="file"' not in raw:
                        self.send_error(400);return
                    data={'error':{'message':'synthetic OCR failure'}} if outer.ocr_error else {
                        'id':'ocr-synthetic','purpose':'text_recognition','page_count':1,
                        'pages':[{'index':0,'text':outer.ocr_text,'finish_reason':outer.ocr_finish_reasons.pop(0) if outer.ocr_finish_reasons else outer.ocr_finish_reason}]}
                    body=None
                else:
                    body=json.loads(raw)
                if self.path=='/v1/tools/ocr':
                    pass
                elif self.path == '/v1/tools/search':
                    data = {'results': [{'title': '合成测试资料', 'url': 'https://example.com/test', 'content': outer.alias_content}]}
                elif self.path == '/chat/completions':
                    content = body['messages'][-1]['content']
                    if isinstance(content, list):
                        descriptions = [json.loads(c['text']) for c in content if c['type'] == 'text']
                        ocr_rows=[d for d in descriptions if 'ocr_text' in d]
                        images = [d for d in descriptions if 'image' in d]
                        reps = [d for d in images if d['image'].startswith('rep')]
                        fresh = [d for d in images if d['image'].startswith('new')]
                        answer = {'results': [{'index':i, 'same_as':('rep0' if reps else 'new0') if i else ('rep0' if reps else None),
                                               'certain':True, 'language':d['verified_language'],
                                               'reason':'合成测试服务：主体与背景位置相同，仅文字版本不同'} for i,d in enumerate(fresh)]}
                        script_rows=[d for d in descriptions if 'script_image' in d]
                        if script_rows:
                            answer={'results':[{'index':d['script_image'],'script':'simplified','certain':True,'evidence':[d['ocr_text']],'reason':'合成测试提供简体字形依据'} for d in script_rows]}
                            if outer.script_override is not None:answer=outer.script_override
                        elif ocr_rows:
                            answer={'results':[]}
                            for row in ocr_rows:
                                text=row['ocr_text'];lang={'TEST POSTER':'en','映画ポスター':'ja','电影海报':'zh','РУССКИЙ ПЛАКАТ':'other','ACTOR NAME':'unclear','':'none'}.get(text,'unclear')
                                answer['results'].append({'index':row['index'],'is_movie_poster':True,'version_language':lang,
                                                          'certain':lang in ('zh','en','ja'),'title_text':text,'main_text':[],
                                                          'evidence':[text] if text else [],'reason':'合成测试服务提供的逐字 OCR 文字依据'})
                            if outer.version_override is not None:answer=outer.version_override
                        elif outer.vision_override is not None:
                            answer = outer.vision_override
                    else:
                        answer = outer.model_answer
                    data = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]}
                else:
                    self.send_error(404)
                    return
                payload = json.dumps(data).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def row(self, sid, title, kind='movie', day='2020-01-01'):
        return dict(id=sid, title=title, original_title=title, name=title, original_name=title,
                    media_type=kind, release_date=day, first_air_date=day, poster_path=f'/{sid+100}.png', overview='明确标注的合成测试条目')

    def get(self, path, params):
        if path == '/3/configuration':
            return {'images': {'secure_base_url': self.url + '/', 'poster_sizes': ['original']}}
        if path == '/3/search/multi':
            name = params['query'][0]
            rows = {'测试电影': [self.row(1, '测试电影')], '测试剧集': [self.row(2, '测试剧集', 'tv')],
                    '同名作品': [self.row(3, '同名作品'), self.row(4, '同名作品', day='2021-01-01')],
                    'Unknown': []}.get(name, [])
            return {'page': 1, 'results': rows, 'total_pages': 1, 'total_results': len(rows)}
        if path in ('/3/movie/1', '/3/movie/3', '/3/movie/4'):
            sid = int(path.rsplit('/', 1)[1])
            return dict(self.row(sid, '测试电影' if sid == 1 else '同名作品'), original_language='en', origin_country=['US'])
        if path.endswith('/release_dates'):
            return {'results': [{'iso_3166_1': 'CN', 'release_dates': [{'release_date': '2020-01-01T00:00:00Z', 'type': 3}]}]}
        if path == '/3/tv/2':
            return dict(self.row(2, '测试剧集', 'tv'), original_language='zh', origin_country=['CN'],
                        seasons=[{'season_number': n, 'id': n, 'name': f'第{n}季'} for n in (0, 1, 2)])
        if path == '/3/tv/2/external_ids':
            return {'tvdb_id': 42}
        if path == '/v3.2/movies/1':
            return {'movieposter': [{'id':'fanart-1','url':self.url+'/original/41.png','width':'420','height':'630','lang':'en','likes':'2'}]}
        if path == '/v3.2/tv/42':
            return {'seasonposter': [{'id':'fanart-2','url':self.url+'/original/42.png','width':'420','height':'630','lang':'ja','likes':'3','season':'2'},
                                     {'id':'fanart-all','url':self.url+'/original/43.png','width':'420','height':'630','lang':'en','likes':'1','season':'all'}]}
        if path.endswith('/images'):
            if path == '/3/movie/1/images':
                indexes = list(range(15))
            elif path in ('/3/movie/3/images', '/3/movie/4/images'):
                indexes = [21, 22]
            elif path == '/3/tv/2/season/1/images':
                indexes = [21, 22, 23, 24]
            elif path == '/3/tv/2/images':
                indexes = [31]
            else:
                indexes = []
            return {'posters': [{'file_path': f'/{i}.png', 'width': 420, 'height': 630, 'iso_639_1': None, 'vote_average': 100-i} for i in indexes]}
        return None


class FixtureNetwork(Network):
    """Replace only the external transport address; use actual provider parsing."""
    def __init__(self, config, endpoint, checkpoint=lambda: None):
        super().__init__(config, checkpoint)
        self.endpoint = endpoint

    def fork(self):
        return FixtureNetwork(self.config,self.endpoint,self.checkpoint)

    def request(self, method, url, **kwargs):
        if url.startswith('https://api.themoviedb.org/3'):
            url = self.endpoint + url[len('https://api.themoviedb.org'):]
        elif url.startswith('https://webservice.fanart.tv/'):
            url = self.endpoint + url[len('https://webservice.fanart.tv'):]
        elif url.startswith('https://api.deepseek.com/'):
            url = self.endpoint + url[len('https://api.deepseek.com'):]
        return super().request(method, url, **kwargs)
