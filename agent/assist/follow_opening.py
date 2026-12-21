"""Screen-space path following when the safe interval moves past the
player. Choose the first four frames of the best feasible continuation.
All time units are game frames, all positions measured on the screen.
"""
from functools import lru_cache
import re, numpy as np
from .travel_band import scan
from .repeated_input import fresh
from gga.protocol import Action

@lru_cache(24)
def plans(length):
    # Each decision can keep a direction or change it once inside four frames.
    options=np.array([[d if i<k else -d for i in range(4)]for d in (-1,1)for k in range(1,5)],np.int8)
    paths=np.repeat(options,2**(length-1),axis=0)
    if length>1:
        tail=2*((np.arange(2**(length-1))[:,None]>>np.arange(length-1))&1)-1
        paths=np.concatenate([paths,np.tile(np.repeat(tail,4,1),(len(options),1))],1)
    return paths,np.cumsum(paths,1).astype(np.float32)

def choose(edges,start,speed,radius,style='search'):
    levels=len(edges)//4
    if levels<1:return
    y=np.asarray(edges[:levels*4],np.float32)
    path,offset=plans(levels)
    pos=start+speed*offset
    room=np.minimum(pos-y[:,0],y[:,1]-pos)
    middle=y.mean(axis=1)
    if style=='first':return path[np.argmin(abs(pos[:,3]-middle[3])),:4],{}
    # The first unsafe frame is irreversible. Prefer additional clearance
    # among survivors, then proximity to subsequent openings.
    valid=room>=radius
    run=np.cumprod(valid,axis=1).astype(np.float32)
    center=np.clip(np.abs(pos-middle)/(np.maximum(1.,y[:,1]-y[:,0])),0.,2.)
    risk=(np.clip(1.-room/max(2.,radius*3),0.,2.)**2)*2.+center**2
    discount=np.power(.965,np.arange(len(y)))
    value=(run*discount).sum(1)*8.-(risk*discount).sum(1)
    j=int(np.argmax(value))
    return path[j,:4],dict(available=int(run[j].sum()),plan=len(y),margin=round(float(room[j].min()),2))

def bind(info):
    from .bindings import listed_keys
    t=info.get('controls','')
    keys=set(listed_keys(t))
    if re.search(r'\b(?:click|mouse|hold\s+.{1,18}\bcharge|jump higher|aim|shoot|attack|drag)\b',t,re.I):return
    if not re.search(r'\b(?:runner|steer|dodge|avoid\w*|scroll\w*|surviv\w*|hazard\w*|duck\w*)\b',info.get('description',''),re.I):return
    intro=re.search(r'\b(Enter|Space)\b.{0,27}\b(?:start|begin|play)\b',t,re.I)
    if not intro or not re.search(r'\b(?:crash|game over|restart|retry|again|loss|losing)\b',t,re.I):return
    for axis,pair in enumerate((('ArrowLeft','ArrowRight'),('ArrowUp','ArrowDown'))):
        if set(k.lower()for k in pair)==keys-{intro[1].lower()}:return axis,pair,intro[1].title()

def pack(orders,pair,meta):
    out=[]
    for d in orders:
        keys=[pair[int(d>0)]] if d else []
        if out and out[-1]['keys']==keys:out[-1]['duration_frames']+=1
        else:out.append(dict(keys=keys,buttons=[],duration_frames=1))
    if out[-1]['keys']:out.append(dict(keys=[],buttons=[],duration_frames=0))
    return Action('sequence',dict(steps=out),meta=meta)

def pending(obs,pair,initial):
    state=initial
    moves=[]
    for f in range(obs.frame,obs.frame+4):
        keys=next((s['keys']for s in obs.program or ()if s['start_frame']<=f<s['end_frame']),[])
        if pair[0]in keys:state=-1
        elif pair[1]in keys:state=1
        moves.append(state)
    return np.array(moves,np.int32)

class Passage:
    def __init__(self,spec,mode='search'):
        self.axis,self.pair,self.key=spec
        self.last=None;self.mode=mode;self.frame=None
        self.vel=[];self.scroll=[];self.turns=0;self.empty=0;self.quiet=0
        self.in_game=False;self.launched=False;self.verification=0
        self.track=None;self.count=0;self.tries=0;self.cue=0
    def step(self,obs):
        f=obs.frame
        item=scan(obs.image,self.axis)
        if item is None:
            self.last=None
            self.empty+=1
            if not self.launched or (self.empty>=2 and f>=self.cue and self.in_game):
                if self.launched and self.verification<2:return
                self.cue=f+16
                self.turns+=1;self.count=0;self.launched=True;self.in_game=False
                return fresh(obs,self.key,dict(skill='start_band',round=self.turns))
            if self.empty>14:return
            return Action('skip',meta=dict(skill='listen'))
        self.empty=0
        self.in_game=True
        self.count+=1
        marker=item.marker
        if self.last is not None:
            dt=f-self.frame
            delta=item.shift(self.last)
            if delta is not None and abs(delta)>1:self.scroll.append(float(delta/dt));self.scroll=self.scroll[-7:]
            if marker and self.last.marker and abs(marker[0]-self.last.marker[0])<=max(2,marker[2]):
                self.verification+=1
                v=(marker[1]-self.last.marker[1])/max(1,dt)
                if .13<abs(v)<.055*item.height:
                    self.vel.append(abs(v));self.vel=self.vel[-32:]
                    self.track=np.sign(v)
        self.last=item;self.frame=f
        self.tries+=1
        if self.tries>17 and (self.verification<2 or not self.scroll or not self.vel):return
        if not marker:
            self.quiet+=1
            if self.quiet>8:return
            return Action('skip',meta=dict(skill='band_no_marker'))
        self.quiet=0
        if not self.vel or not self.scroll:
            n=self.count
            d=1 if n%4 in (0,1)else -1
            return pack([d,d,0,0],self.pair,dict(skill='scan_band',mark=list(marker)))
        speed=np.median(self.vel);scroll=np.median(self.scroll)
        x,y,_,a=marker
        start=y+pending(obs,self.pair,self.track or 0).sum()*speed
        span=x if scroll<0 else item.span-1-x
        n=min(6,int((span/abs(scroll)-4)//4))
        if n<1:return
        horizon=np.arange(5,n*4+5)
        future=item.ahead(scroll,horizon)
        if future is None:return
        # Each game frame may advance more than one map cell. Check that
        # intermediate sections can also contain the player's swept body.
        if 'sweep'in self.mode:
            for offset in (-.5,-.25,-.75):
                z=item.ahead(scroll,horizon+offset)
                future[:,0]=np.maximum(future[:,0],z[:,0])
                future[:,1]=np.minimum(future[:,1],z[:,1])
        meta=dict(skill='follow',speed=round(float(speed),2),flow=round(float(scroll),2),
                  origin=round(float(start),1),mark=list(marker),round=self.turns)
        decision,more=choose(future,start,speed,a*.43,self.mode)
        return pack(decision,self.pair,dict(meta,**more))
