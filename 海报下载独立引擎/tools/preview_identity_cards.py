"""Preview saved pending cards without selecting titles or starting another worker."""
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from poster_downloader.core import Store,DEFAULT_DATA_DIR
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler


store=Store(DEFAULT_DATA_DIR)
if any(j['status'] in ('running','queued') for j in store.all('jobs')):
    raise RuntimeError('正式服务有执行中的任务，暂不启动只读预览')
engine=Engine(store,start_worker=False)
base=make_handler(engine)


class ReadOnlyHandler(base):
    def do_POST(self):
        self.close_connection=True
        return self.reply({'error':'此端口仅预览卡片，请重启正式服务后再确认作品'},403)


server=ThreadingHTTPServer(('127.0.0.1',7880),ReadOnlyHandler)
print('只读卡片预览：http://127.0.0.1:7880/#tasks',flush=True)
try:server.serve_forever()
except KeyboardInterrupt:pass
finally:server.server_close()
