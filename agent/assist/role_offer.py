"""One live object dictionary. Foreground control consumes positions, not names.
The only long request concerns the role of each sample. The driver accepts no
instructions or generated code and cannot ask for game state or scores.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from PIL import Image
import io,re,json
from gga.protocol import Action
from .piece_groups import prompt,FIELDS
from .piece_match import cues,solve
from .visual_legend import compact
from .pass_through import ContactAware

def compatible(book,terms,info):
    if book.pointer or book.discrete or any(book.key_permission(k)for k in range(9,15)):return False
    if not all(book.key_permission(k)for k in (1,3,5,7)):return False
    if terms['free_motion']<.55 or max(terms[k]for k in ('camera','steer_or_turn','jump','grid_step','choose_cell'))>.48:return False
    _,need=cues(info)
    return need['collect'] and (need['avoid'] or need['drop']) and not need['attack']

def labels(text,n):
    for hit in re.finditer(r'\{[^{}]{2,280}\}',str(text)):
        try:data=json.loads(hit[0])
        except (TypeError,ValueError):continue
        if not isinstance(data,dict) or 'self' not in data:continue
        return {k:num for k,num in data.items()if k in FIELDS and type(num)is int and 0<=num<=n}
    return {}

def see(manager,info,jpeg,kind='compact'):
    if kind in ('split','identity'):
        from .hud_proposals import propose
        image,samples=propose(jpeg,info,separate=True)
    else:image,samples=compact(jpeg,info)
    if len(samples)<2:return {},{}
    frame=Image.open(io.BytesIO(image)).convert('RGB')
    message=manager.generate('Match the role names to the numbered visible objects. Reply with JSON only.',
                             [frame],prompt(info),'',62,'objects')
    found=labels(message,len(samples))
    if not found:return {},{}
    chosen=solve(info,samples,found)
    if kind=='identity':
        from .object_identity import exemplar
        chosen=exemplar(chosen,True)
    color,need=cues(info)
    required=['self','collect']+(['drop']if need['drop']else[])
    if not all(k in chosen and (found.get(k)or k in color)for k in required):return {},found
    return chosen,found

def confirm(manager,jpeg,key):
    frame=Image.open(io.BytesIO(jpeg)).convert('RGB')
    frame.thumbnail((860,620))
    task=('Is this a game over or a start menu which explicitly says to press '+key+
          ' to start or retry? If the key is missing or the action is in progress answer NO. Reply YES or NO.')
    text=manager.generate('Report only what is visible.',[frame],task,'',8,'line')
    return str(text).strip().rstrip('.!').upper()=='YES'

class Briefing:
    def __init__(self,manager,book,stats,kind='compact'):
        self.manager=manager
        self.stats=stats
        self.book=book
        self.kind=kind
        self.job=None
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.born=None
        self.attempts=0
        self.active=None
        self.positions=deque(maxlen=40)
        self.lost=None
        self.next_retry=0
        self.retry=book.retry or book.begin
        self.last_ask=-1
        self.last_job=''
        stats.update(calls=0,confirmed=0,visible=0,missed=0,retries=0,switches=0)
    def ask(self,frame,fun,*args):
        self.last_ask=frame
        self.job=self.pool.submit(fun,self.manager,*args)
        self.stats['calls']+=1
    def wait(self,mode):
        return Action('skip',{},meta=dict(skill=mode))
    def stop(self,why):
        self.stats['ended']=why
        self.pool.shutdown(wait=False,cancel_futures=True)
        return None
    def reset_motion(self):
        self.active=ContactAware(self.book,self.roles,self.kind)
        if getattr(self,'adjust_motion',False):
            from .travel_with_response import install
            install(self.active,'least',None)
            self.stats['fitting']=True
            if getattr(self,'direction_path',None) is not None:
                from .rank_live import enable
                enable(self.active,self.direction_path)
                self.stats['learn_direction']=True
                if getattr(self,'object_capacity',False):
                    from .choose_effect import install as configure_capacity
                    evidence=configure_capacity(self.active)
                    self.stats['has_cargo']=evidence is not None
                    if evidence is not None:
                        from .lost_piece import Find
                        self.active.view.recover=Find(self.active.view.roles)
        self.positions.clear()
        self.lost=None
        self.last_job=''
    def step(self,obs):
        f=obs.frame
        if self.born is None:self.born=f
        if self.active is None:
            if f-self.born>240:return self.stop('no grounding')
            if self.job is not None:
                if not self.job.done():return self.wait('reading')
                self.roles,raw=self.job.result()
                self.job=None
                self.stats['raw']=raw
                if self.roles:
                    self.stats['roles']={k:r['id']for k,r in self.roles.items()}
                    self.stats['ready']=f
                    self.reset_motion()
                elif self.attempts>=2:return self.stop('unknown objects')
            if self.active is None:
                if f-self.born>=16 and f-self.last_ask>=16 and self.manager.ready():
                    self.attempts+=1
                    self.ask(f,see,dict(obs.info),bytes(obs.image),self.kind)
                    self.stats['sample']=f
                return self.wait('reading')
        action=self.active.step(obs)
        if action:
            self.lost=None
            if self.job is not None and self.job.done():self.job=None
            self.stats['visible']+=1
            if self.stats.get('has_cargo'):
                measure=self.active.view.effects
                self.stats.update(load_seen=int(measure.max_seen),load_estimate=measure.level,
                                   contact_events=len(measure.events))
            m=action.meta
            if m['job']!=self.last_job and self.last_job:self.stats['switches']+=1
            self.last_job=m['job']
            self.positions.append(tuple(m['body']))
            if len(self.positions)==self.positions.maxlen and len(set(self.positions))<=2:
                return self.stop('stationary')
            return action
        if self.lost is None:self.lost=f
        self.stats['missed']+=1
        if f-self.lost>=176:return self.stop('lost')
        if self.job is not None and self.job.done():
            ok=self.job.result() and self.lost<=self.last_ask and f-self.last_ask<=100
            self.job=None
            if ok:
                self.stats['confirmed']+=1
                self.reset_motion()
                self.next_retry=f+60
                steps=[dict(keys=k,buttons=[],duration_frames=2)for k in ([self.retry],[])]
                return Action('sequence',dict(steps=steps),meta=dict(skill='retry'))
        if (self.retry and self.retry!='click' and self.book.max_keys and self.retry in self.book.physical['special']
                and f-self.lost>=20 and f>=self.next_retry and self.job is None and self.manager.ready()):
            self.stats['retries']+=1
            self.next_retry=f+80
            self.ask(f,confirm,bytes(obs.image),self.retry)
        return self.wait('hidden')
