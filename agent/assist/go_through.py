"""Cross an open area while steering around transverse movement.
Use the same route comparison as single-axis avoidance when traffic is visible.
"""
import numpy as np,re
from .body_response import Inspect,image_at
from .moving_lanes import Bodies,learn_surface
from .lane_control import send
from .control_trace import committed
from .safe_corridor import solve
from gga.protocol import Action

def offered(book,info):
    s=info['description'].lower()+' '+info['controls'].lower()
    if not book or book.pointer or book.discrete:return
    if not all(book.key_permission(i)for i in (1,3,5,7)):return
    if re.search(r'\b(?:jump|shoot|fire|build|break|attack|drive|fly|turn the|grid)\b',s):return
    if not re.search(r'\b(?:cross|traverse|other side|opposite side|across|far side)\b',s):return
    return bool(re.search(r'\b(?:avoiding|avoid|dodge|traffic|moving|hit|collid\w*|harm)\b',s))
def reply(order):
    tool,params,meta=order
    return Action(tool,params,meta=meta)

class Across:
    def __init__(self,layout,stats,method='avoid'):
        self.layout=layout
        self.stats=stats
        self.sense=Inspect(layout)
        self.future=method in ('future','buffer','convoy')
        self.buffer=method in ('buffer','convoy')
        self.convoy=method=='convoy'
        self.ground=None
        self.measure_core=method=='measure' or self.future
        self.recheck=method=='repaint' or self.measure_core
        self.check_edge=method=='verify' or self.recheck
        self.method='bounded' if self.check_edge else method
        self.units=None
        self.step_count=0
        self.touch=0
        self.returns=0
        self.wrong=0
        self.restarts=[]
        self.after=None
        self.past=None
        self.known=None
        self.last_field=None
    def step(self,obs):
        eye=self.sense
        if self.units is None:
            pic=eye.check(obs)
            if eye.found is None:
                if eye.count>10:return
                trial=((1,0),(0,0),(0,1),(0,0),(-1,0),(0,0),(0,-1),(0,0),(1,0),(0,0))[eye.count-1]
                return reply(send(np.array(trial)*.5,self.layout,dict(skill='calibrating')))
            field=learn_surface(pic,eye.found)
            if self.known is not None:
                # Re-identifying a sprite is not a new game. The same
                # field can be entered far from its original starting edge.
                old=self.known
                self.stats.update(new_field=int(field is not None),new_kind=eye.found['kind'])
                if self.method in ('retain','bounded') and eye.found['kind']=='hold':
                    p=eye.found['body']
                    span=old.hi-old.lo
                    local=np.minimum(p-old.lo,old.hi-p)/span
                    ratio=np.array(eye.found['shape'].shape[1::-1])/old.size
                    high=np.array_equal(eye.box,self.last_field) and np.all(local>=0) and np.all((ratio>.6)&(ratio<1.64))
                    speed_ok=abs(eye.found['step']-self.pace[old.j])<=self.pace[old.j]*.35
                    if high and (speed_ok or self.method=='bounded'):
                        sign=old.orient
                        if local[old.j]<.075:sign=1 if p[old.j]<(old.lo[old.j]+old.hi[old.j])*.5 else -1
                        field=(old.back,old.lo,old.hi,old.j,sign)
                        self.stats['kept']=self.stats.get('kept',0)+1
            if field is None or eye.found['kind']!='hold':return
            if self.method=='bounded':
                from .field_body import Bounded
                self.units=Bounded(eye.found,field)
                self.units.edge_check=self.check_edge
                self.units.recheck=self.recheck
                self.units.measure_core=self.measure_core
            else:self.units=Bodies(eye.found,field)
            self.pace=np.full(2,eye.found['step'],np.float32)
            self.stats.update(effect=eye.found['kind'],pace=self.pace.tolist(),axis=self.units.j,begin=obs.frame)
        else:pic=image_at(obs.image,eye.box)
        self.step_count+=1
        current=committed(self.layout,obs.program,obs.held,obs.frame)
        target=self.units
        pred,radii=target.advance(pic,obs.frame,current,self.pace)
        if self.step_count>18 and target.best<2:return
        if self.method=='bounded':
            if target.restart:
                self.touch=self.wrong=0
                self.stats['edge_restarts']=self.stats.get('edge_restarts',0)+1
            self.stats.update(pace=self.pace.tolist(),core=target.fragments,**target.events)
        if self.method in ('refresh','retain','bounded'):
            if self.after is not None:
                # A new sprite or a stopped decorative element can still
                # match the old outline. Test an executed full move against it.
                j0=target.j
                error=np.abs(self.after[j0]-target.pos[j0])
                changing=abs(self.past[j0])>.74
                wrong=changing and error>.66*self.pace[j0]
                if self.method=='bounded' and (target.restart or target.unseen):wrong=False
                self.wrong=self.wrong+1 if wrong else max(0,self.wrong-1)
            self.after=target.next
            self.past=current
            if target.unseen>=(9 if self.method=='bounded' else 5) or self.wrong>=5:
                self.restarts=[x for x in self.restarts if obs.frame-x<400]
                if len(self.restarts)>2:return
                self.restarts.append(obs.frame)
                self.stats['remeasure']=self.stats.get('remeasure',0)+1
                self.known=target
                self.last_field=eye.box
                self.sense=Inspect(self.layout)
                self.units=None;self.after=None;self.step_count=self.touch=self.wrong=0
                return Action('skip',{},meta=dict(skill='remeasure'))
        if target.unseen>12:return
        pos=target.pos
        lo,hi=target.lo,target.hi
        j=target.j
        crossing=target.orient
        span=hi[j]-lo[j]
        distance=(hi[j]-pos[j])if crossing>0 else (pos[j]-lo[j])
        if distance<=.72*target.size[j]+2.0:
            self.touch+=1
            if self.touch>=2:
                target.orient*=-1
                self.returns+=1
                self.touch=0
        else:self.touch=0
        progress=np.zeros(2,np.float32);progress[j]=target.orient
        delta=progress*self.pace*7.
        origin=pos+current*self.pace if self.future else pos
        goal=np.clip(origin+delta,lo,hi)
        if self.buffer:
            from .side_clearance import SafeWindow
            if self.ground is None:self.ground=SafeWindow()
            goal,pred,radii=self.ground.adjust(target,self.pace,goal,pred,radii,self.convoy)
        if self.method=='walk' or not len(radii):
            way=progress;log={}
        else:
            fast=self.method=='near'
            w=int(4 if fast else 7)
            if self.method=='brake':
                pace=self.pace.copy();pace[1-j]=0.
            else:pace=self.pace
            way,log=solve(pos,target.size*.5,pace,current,lo,hi,pred,radii,
                          goal=goal,depth=w,width=39,size_factor=1.16)
        self.stats.update(detections=target.count,changes=self.returns)
        return reply(send(way,self.layout,dict(skill='across',point=pos.tolist(),direction=int(target.orient),
             lost=target.unseen,objects=len(radii),recovered=target.reacquired,move=way.tolist(),**log)))
