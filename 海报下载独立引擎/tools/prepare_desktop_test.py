"""Create a synthetic desktop library entirely inside the project test directory."""
import json
import os
import sys
from pathlib import Path

project=Path(__file__).resolve().parents[1]
target=Path(sys.argv[1]).resolve()
if not target.is_relative_to(project/'outputs'):raise RuntimeError('桌面测试目录超出项目 outputs')
os.environ['POSTER_WORKSPACE_ROOT']=str(target)
sys.path.insert(0,str(project))
from poster_downloader.core import Store
from poster_downloader.engine import Engine
from poster_downloader.tests.fixture import fixture_image

store=Store(target/'海报下载');store.save_config({'tmdb_token':'','use_deepseek':False,'use_bangumi':False,'visual_dedup':False})
engine=Engine(store,start_worker=False)
job=engine.create_job('同名作品','Electron 桌面验收')
job['status']='needs_attention';store.put('jobs',job)
item=store.all('items')[0];item.update(status='waiting',error='需要根据海报确认作品',options=[])
for sid,year in ((3,'2020'),(4,'2021')):
    image=target/f'{sid}.png';image.write_bytes(fixture_image(sid))
    item['options'].append({'provider':'TMDB','media_type':'movie','provider_id':sid,'title':'同名作品',
      'original_title':'Synthetic Poster '+year,'date':year+'-01-01','overview':'专用于桌面流程测试的合成条目，不是真实影视资料。',
      'source_url':f'https://example.com/test/{sid}','poster_preview_url':sys.argv[2]+f'/{sid}.png'})
store.put('items',item)
for idx,(pid,title,work,season) in enumerate((
    ('tv-s1-a','测试剧集','TMDB:tv:99',1),
    ('tv-s1-b','测试剧集','TMDB:tv:99',1),
    ('tv-s2-a','测试剧集','TMDB:tv:99',2),
)):
    file=store.directory/(pid+'.png');file.write_bytes(fixture_image(idx+10))
    store.put('posters',{'id':pid,'item_id':'synthetic-tv','title':title,'original_title':'Test Series',
        'work_key':work,'season':season,'path':str(file),'thumbnail':str(file),'status':'downloaded',
        'selection_status':'active','width':1000,'height':1500,'orientation':'竖版','source':'TMDB',
        'language':'zh','retained_language':'zh','chinese_script_review':{'script':'simplified','certain':True,'evidence':[title],'reason':'合成测试'},
        'source_url':'https://example.com/tv/99'})
print(json.dumps({'job_id':job['id'],'item_id':item['id'],'root':str(target)}))
