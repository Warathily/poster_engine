"""Reuse a running browser worker while the desktop serves its new UI and previews."""
import json
from urllib.parse import urlsplit
from pathlib import Path

import requests

from .core import AppError,Store
from .engine import Engine


class LegacyClient:
    def __init__(self,url,directory,expected_port=7879):
        address=urlsplit(url)
        if address.scheme!='http' or address.hostname!='127.0.0.1' or address.port!=expected_port or address.path not in ('','/'):
            raise AppError('旧服务地址不是已配置的本机浏览器入口')
        self.url=url.rstrip('/');self.session=requests.Session();self.session.trust_env=False
        try:
            response=self.session.get(self.url+'/api/bootstrap',timeout=4);response.raise_for_status();data=response.json()
            if data['app_id']!='poster-harbor' or directory.resolve()!=Path(data['settings']['data_dir']).resolve():raise ValueError()
            self.token=data['token']
            self.features=data.get('features',[])
        except (requests.RequestException,KeyError,ValueError):raise AppError('旧海报服务身份或数据目录不一致，未连接') from None

    def post(self,path,data):
        try:
            response=self.session.post(self.url+path,headers={'X-App-Token':self.token},json=data,timeout=(5,180))
            answer=response.json()
            if response.status_code>=400:raise AppError(answer.get('error','旧服务拒绝了操作'))
            return answer
        except (requests.RequestException,ValueError):raise AppError('旧海报服务连接中断，请重新打开桌面版') from None


class BridgeStore(Store):
    def config(self,public=False):
        with self.lock:
            self.settings.update(json.loads(self.config_path.read_text(encoding='utf-8')))
        return super().config(public)

    def save_config(self,patch):
        self.legacy.post('/api/settings',patch)
        return self.config(public=True)


class LegacyEngine(Engine):
    def __init__(self,store,client):
        self.legacy=client
        self.resume_capable='resumable-downloads-v1' in getattr(client,'features',())
        super().__init__(store,start_worker=False,recover=False)

    def create_job(self,text,title='',**kwargs):return self.legacy.post('/api/jobs',{'text':text,'title':title})
    def hide_job(self,jid):return super().hide_job(jid)
    def control(self,jid,action):
        if action in ('resume','retry') and not self.resume_capable:raise AppError('旧服务尚未启用断点继续，请先关闭旧服务，再打开桌面版')
        return self.legacy.post('/api/control',{'id':jid,'action':action})
    def refine(self,jid):return self.legacy.post('/api/refine',{'id':jid})
    def ocr_current(self,refresh_sources=False):return self.legacy.post('/api/refresh-simplified' if refresh_sources else '/api/ocr-current',{})

    def confirm(self,iid,provider_name,media_type,provider_id):
        with self.mutation_lock:
            item=self.store.get('items',iid)
            if not item or item['status']!='waiting':raise AppError('项目不在待确认状态')
            selected=next((o for o in item['options'] if o['provider']==provider_name and o['media_type']==media_type and str(o['provider_id'])==str(provider_id)),None)
            if not selected:raise AppError('只能确认已检索并展示的作品条目')
            if {k:selected[k] for k in ('provider','media_type','provider_id')} in item.get('rejected_options',[]):
                raise AppError('该条目已标记不是这个，请先重新查看本组再确认')
            return self.legacy.post('/api/confirm',{'id':iid,'provider':provider_name,'media_type':media_type,'provider_id':selected['provider_id']})
