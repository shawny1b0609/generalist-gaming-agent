"""Attribute a visible outcome to a recent encounter, not a whole game.
A single object may be nearby by accident. Prefer repeated, independent
outcomes and evidence from different encounters. Forget on game change.
"""
from collections import deque
import numpy as np

def appearance(pic,rect):
    """Small descriptor, local to this play session, independent of location.
    The distribution near the centre is less affected by rotation or trails.
    """
    x,y,w,h=rect[:4]
    a=max(2,min(14,round(float(w)*.19)))
    b=max(2,min(14,round(float(h)*.19)))
    x,y=round(float(x)),round(float(y))
    if x-a<0 or y-b<0 or y+b>=len(pic)or x+a>=pic.shape[1]:return
    p=pic[y-b:y+b+1,x-a:x+a+1].reshape(-1,3).astype(np.float32)
    center=np.median(p,0)
    spread=np.abs(p-center).mean(0)
    return np.concatenate((center,spread))

def similar(a,b):
    if a is None or b is None:return 0.
    diff=abs(a-b)
    return float(np.exp(-np.dot(diff[:3],diff[:3])/(2*33.**2)-np.dot(diff[3:],diff[3:])/(2*36.**2)))

class Outcomes:
    def __init__(self,required=2):
        self.required=required
        self.ends=deque(maxlen=24)
        self.precise=False
        self.events=[]
        self.clear()
    def clear(self):
        self.contact=deque()
        self.recent={}
        self.start=None
        self.at=None
    def mark(self,name='loss'):
        """Call only after independently observing an end screen or life loss."""
        if self.at is None:return
        candidates={}
        for clock,identity,vec,confidence in self.contact:
            if self.at-clock>8 or confidence<.22:continue
            if self.precise and clock!=self.at:continue
            weight=confidence*(.89**max(0,self.at-clock-3))
            if identity not in candidates or candidates[identity][0]<weight:
                candidates[identity]=(weight,vec)
        ordered=sorted(candidates.items(),key=lambda p:p[1][0],reverse=True)[:4]
        result=[(score,x)for _,(score,x)in ordered]
        if self.precise and len(ordered)>1:
            result=[(.52*score,x)for score,x in result]
        if result:self.ends.append(result)
        event=dict(at=self.at,kind=name,examples=[(int(i),round(float(c),3))for i,(c,v)in ordered])
        self.events.append(event)
        self.clear()
        return event

    def support(self,descriptor):
        scores=[max((s*similar(descriptor,item) for s,item in batch),default=0.)for batch in self.ends]
        return sum(s>=.37 for s in scores),sum(scores)
    def value(self,descriptor):
        n,score=self.support(descriptor)
        if n>=self.required and score>=.62*self.required:return -1.
        return 1.
    def watch(self,f,pic,body,near,motor,prior):
        if self.start is None:self.start=f
        self.at=f
        x,y,w,h=body[:4]
        command=np.asarray(prior,np.float32)
        drift=motor.velocity
        path=[x]
        for u in command:
            drift=drift*motor.memory+motor.speed*u
            path.append(path[-1]+drift)
        path=np.asarray(path)
        self.recent={k:v for k,v in self.recent.items()if f-v[0]<48}
        while self.contact and f-self.contact[0][0]>20:self.contact.popleft()
        weights=np.ones(len(near),np.float32)
        samples=[]
        for i,(k,px,py,a,b,vx,vy,dt) in enumerate(near):
            key=int(k);unit=(px,py,a,b)
            if not 0<dt<=36:continue
            pair=self.recent.get(key)
            if pair is None:pair=f,deque(maxlen=4)
            views=pair[1]
            if dt>=4 and abs(y-py)>.45*(h+b):
                rep=appearance(pic,unit)
                if rep is not None:views.append(rep)
            if not views:continue
            self.recent[key]=(f,views)
            obj=np.median(np.stack(views),axis=0)
            weights[i]=self.value(obj)
            if weights[i]<0:samples.append(key)
            if dt>13:continue
            ticks=np.arange(len(path))
            cross=px+vx*ticks
            at=abs(py+vy*ticks-y)-.47*(h+b)
            along=abs(path-cross)-.37*(w+a)
            margin=np.maximum(at,along)
            clearance=max(0.,float(margin.min()))
            score=np.exp(-(clearance/max(4.,.61*w))**2)
            if score>.16:
                self.contact.append((f,key,obj.copy(),float(score)))
        return weights,samples
