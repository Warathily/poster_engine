"""Use the desktop backend, or expose a temporary read-only view without a worker."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import threading

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from poster_downloader.core import Store,DEFAULT_DATA_DIR
from poster_downloader.engine import Engine
from poster_downloader.server import make_handler

@contextmanager
def live_library_backend():
    instance=json.loads((root/'海报下载/backend-instance.json').read_text(encoding='utf-8'))
    if instance['active']:
        yield f'http://127.0.0.1:{instance["port"]}'
        return
    class ReadOnlyStore(Store):
        def __init__(self):
            self.directory=DEFAULT_DATA_DIR
            self.db=self.directory/'library.sqlite3'
            self.config_path=self.directory/'settings.json'
            self.lock=threading.RLock()
            self.settings=json.loads(self.config_path.read_text(encoding='utf-8'))

        @contextmanager
        def connection(self):
            connection=sqlite3.connect(self.db.resolve().as_uri()+'?mode=ro',uri=True)
            try:yield connection
            finally:connection.close()

    engine=Engine(ReadOnlyStore(),start_worker=False,recover=False)
    class ReadOnlyHandler(make_handler(engine)):
        def do_POST(self):
            self.reply({'error':'只读界面，不执行下载或写入'},403)

    server=ThreadingHTTPServer(('127.0.0.1',0),ReadOnlyHandler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:yield f'http://127.0.0.1:{server.server_port}'
    finally:server.shutdown();server.server_close()
