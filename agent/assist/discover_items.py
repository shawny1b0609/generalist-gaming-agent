"""Extend the set of known pickup appearances. Keep a previously verified
player and old object meanings unchanged. A new question only concerns visible
unassigned objects. No model output can select an input or replace the player.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .scene_parts import distance
from .role_lists import card,SYSTEM
from .read_families import combine

def candidacy(old,items,actor):
    if not items:return []
    b=np.asarray([t['box'] for t in items],np.float32)
    z=np.asarray([t['feature'] for t in items],np.float32)
    gap=distance(z,old).min(1)
    # Do not offer a blob which overlaps the known controlled body.
    clear=(np.abs(b[:,:2]-actor[:2])>.58*(b[:,2:4]+actor[2:4])).any(axis=1)
    return [int(i+1) for i in np.flatnonzero((gap>2.25)&clear)]

def classify(manager,info,jpeg,old,player):
    image,items=card(jpeg)
    possible=candidacy(old,items,player)
    if not possible:return [],[]
    req=(info['description']+'\n'+info['controls']+'\n'
        'We already know our own character. Find additional objects we may collect for points or for delivery. '
        'Below the screenshot are numbered samples from this same scene. '
        'Inspect the central object in each of these samples only: '+', '.join(map(str,possible))+'. '
        'List ALL matching items, including rare or clustered ones. Do not choose the player, enemies, '
        'scenery, obstacles, health or fuel supplies, the interface or a delivery location. '
        'Leave the list empty if none are clearly visible. Reply only with {"take":[]}.')
    labels=combine(manager.generate(SYSTEM,[image],req,'',54,'objects'),len(items),0)
    return possible,[items[i-1]for i in labels.get('take',[]) if i in possible]

def attach(view,found,limit=6):
    accept=[]
    for item in found[:limit]:
        z=np.asarray([item['feature']],np.float32)
        if distance(z,view.prototypes).min()<=2.25:continue
        view.prototypes=np.concatenate((view.prototypes,z))
        view.names.append('take')
        accept.append({'id':len(view.names),'sample':int(item['id']),'box':item['box']})
    return accept

class Extend:
    def __init__(self,manager,style):
        self.manager=manager
        self.style=style
        self.pool=None
        self.task=None
        self.shown=None
        self.source=None
        self.wait=-1
        self.attempts=0
        self.extra=[]
        self.report={}
        self.faults=0
    def close(self):
        if self.task is not None:self.task.cancel()
        if self.pool is not None:self.pool.shutdown(wait=False,cancel_futures=True)
        self.pool=None
        self.task=None
    def restore(self,view):
        if self.extra:attach(view,self.extra,len(self.extra))
    def step(self,obs,run,count,verified):
        self.report={}
        if self.task is not None:
            if not self.task.done():return
            try:possible,items=self.task.result()
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,OSError):
                self.faults+=1
                self.report=dict(failed=self.faults)
                return
            finally:self.close()
            if self.source is not run:
                self.report=dict(expired=self.shown)
                return
            used=attach(run.view,items)
            self.extra.extend(it for it in items if it['id']in {u['sample']for u in used})
            self.report=dict(frame=self.shown,options=possible,added=used)
        if self.style=='fixed' or not verified or self.task is not None or self.attempts>=8 or len(self.extra)>=12:return
        f=obs.frame
        if f<self.wait or run.missing or run.conflict>1 or run.trip.me is None:return
        if count<5 and not (self.style=='early' and run.age>47 and run.age%75==0):return
        if not self.manager.ready():return
        self.wait=f+max(148,obs.info.get('fps',20)*9)
        self.attempts+=1
        self.shown=f
        self.source=run
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='missing_items')
        self.task=self.pool.submit(classify,self.manager,dict(obs.info),bytes(obs.image),
                                   run.view.prototypes.copy(),run.trip.me.copy())
        self.report=dict(look=f,attempt=self.attempts)
