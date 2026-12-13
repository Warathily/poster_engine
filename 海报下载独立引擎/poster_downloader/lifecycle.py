"""One worker per data directory, shared by browser and desktop entry points."""
import json
import os
from pathlib import Path

from .core import AppError,require_workspace_path,utc_now


class BackendLease:
    def __init__(self,directory):
        self.directory=require_workspace_path(directory,'后台数据目录')
        self.directory.mkdir(parents=True,exist_ok=True)
        self.handle=None

    def acquire(self):
        handle=(self.directory/'backend.lock').open('a+b')
        handle.seek(0,2)
        if handle.tell()==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise AppError('这个数据目录已有海报服务在运行，请先关闭旧服务后再启动桌面版') from None
        self.handle=handle

    def publish(self,port,desktop):
        target=self.directory/'backend-instance.json'
        data={'pid':os.getpid(),'port':port,'desktop':desktop,'active':True,'updated_at':utc_now()}
        temp=target.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(target)

    def close(self):
        if not self.handle:return
        target=self.directory/'backend-instance.json'
        if target.is_file():
            data=json.loads(target.read_text(encoding='utf-8'))
            if data['pid']==os.getpid():
                data.update(active=False,updated_at=utc_now())
                temp=target.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(target)
        self.handle.close();self.handle=None
