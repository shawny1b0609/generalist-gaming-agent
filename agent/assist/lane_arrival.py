"""Match moving indicators to stationary arrowheads. Learn direction labels from
their silhouettes and approach speed from several tracks in the same scene.
"""
import cv2,numpy as np,statistics
from collections import defaultdict,deque
from .contact_clock import Path,arrival,closest,keys_at
from .repeated_input import fresh
from .vertical_body import field

def shape(mask):
    # A filled arrow has a flat tail and a tapering tip. The transverse axis
    # is nearly symmetric. Measure the profile on both axes.
    choices=[]
    for axis,pair in enumerate((('ArrowLeft','ArrowRight'),('ArrowUp','ArrowDown'))):
        v=mask.mean(axis=axis)
        v=v/float(np.max(v)+.001)
        n=max(2,len(v)//7)
        a,b=v[:n].mean(),v[-n:].mean()
        if min(a,b)>.31 or not .32<=max(a,b)<=.78:continue
        if max(a,b)-min(a,b)<.18:continue
        choices.append((abs(a-b),pair[0 if a<b else 1]))
    if choices:return max(choices)[1]

def anchors(pic):
    h,w=pic.shape[:2]
    gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    for mask in (np.uint8(gray<122),np.uint8(gray>182)):
        entries=[]
        for c in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,b,d=cv2.boundingRect(c)
            if (not max(14,.036*min(h,w))<=min(b,d) or max(b,d)>.21*min(h,w)
                    or abs(b-d)>.23*max(b,d) or not .26<cv2.contourArea(c)/(b*d)<.69):continue
            k=shape(mask[y:y+d,x:x+b])
            if k:entries.append((k,x+.5*b,y+.5*d,.5*(b+d)))
        for k,x,y,s in entries:
            line={k2:(x2,y2,s2) for k2,x2,y2,s2 in entries if abs(y2-y)<s*.35 and abs(s2-s)<.28*s}
            if len(line)<4:continue
            xs=sorted(a[0]for a in line.values())
            if min(np.diff(xs))<s or max(np.diff(xs))>5*s:continue
            return line

def signals(pic,line,strong=False):
    b,g,r=cv2.split(pic)
    v=cv2.max(b,cv2.max(g,r))
    c=cv2.subtract(v,cv2.min(b,cv2.min(g,r)))
    mask=cv2.bitwise_and(cv2.threshold(c,101 if strong else 69,255,cv2.THRESH_BINARY)[1],
                         cv2.threshold(v,145,255,cv2.THRESH_BINARY)[1])
    entries=defaultdict(list)
    for z in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(z)
        if h<6 or w<6:continue
        xx=x+w/2
        k=min(line,key=lambda k:abs(line[k][0]-xx))
        a,b,d=line[k]
        if abs(a-xx)>d*.35 or not .49*d<w<1.38*d or h<d*.55:continue
        yy=y+.5*min(h,d)
        if yy<b+d*.65 or y<=b+.31*d:continue
        if cv2.contourArea(z)<d*d*.19:continue
        entries[k].append((yy,h))
    return entries

def tail(pic,x,y,d):
    # Two continuous edges thinner than the note head indicate a held note.
    # Require a visible gap from nearby full notes. Duration can be extended
    # when the tail still reaches a long way down the lane.
    l,r=round(x-.41*d),round(x+.41*d)+1
    top=round(y+.66*d)
    raw=pic[top:round(y+5.9*d),l:r]
    if len(raw)<d:return 0
    intensity=np.ptp(raw,axis=2).astype(np.float32)
    w=intensity.shape[1]
    band=intensity[:,round(.24*w):round(.76*w)]
    if band.shape[1]<4:return 0
    bg=(intensity[:,:3].mean(axis=1)+intensity[:,-3:].mean(axis=1))*.5
    contrast=band-bg[:,None]
    margin=band.shape[1]//2
    line=(contrast[:,:margin].max(axis=1)>23)&(contrast[:,margin:].max(axis=1)>23)
    line&=(bg<67)
    k=max(4,round(.62*d))
    n=0
    for i in range(0,len(raw)-k+1,max(1,k//2)):
        s=contrast[i:i+k]
        if line[i:i+k].mean()<.65 or s[:,:margin].mean(axis=0).max()<27 or s[:,margin:].mean(axis=0).max()<27:break
        n=i+k
    return n if n>=d else 0

class Rhythm:
    def __init__(self,key,mode='exact'):
        self.key=key
        self.mode=mode
        self.line=None
        self.tracks={}
        self.speeds=deque(maxlen=41)
        self.pressed=defaultdict(lambda:-100)
        self.first=None
        self.count=0
        self.since=0
        self.ends={}
        self.pending={}
    def step(self,o):
        f=o.frame
        grid=o.info.get('grid_frames',4)
        pic=field(o.image)
        meta=dict(skill='track',count=self.count)
        if self.first is None:
            self.first=f
            return fresh(o,self.key,dict(skill='begin'))
        if not self.line:
            self.line=anchors(pic)
            if not self.line:return keys_at(o,[],dict(skill='locate'))
            self.since=f
            meta.update(line=self.line)
        signal=signals(pic,self.line,self.mode not in ('exact','coarse','now'))
        previous=self.tracks
        current={}
        for k,(u,v,d) in self.line.items():
            items=signal.get(k,[])
            out=[]
            speed=statistics.median(self.speeds) if self.speeds else None
            pool=[p for p in previous.get(k,[]) if p['track'].points and 0<f-p['track'].points[-1][0]<=grid*2]
            for y,h in sorted(items):
                best=None
                for p in pool:
                    t,x=p['track'].points[-1]
                    dt=f-t
                    vel=(y-x)/dt
                    if vel>=-.6 or abs(vel)>d*.92:continue
                    prior=p['v'] or speed
                    cost=abs(vel-prior) if prior else abs(vel)
                    if prior and cost>max(2.,abs(prior)*.5):continue
                    if best is None or cost<best[0]:best=(cost,p)
                if best:
                    p=best[1]
                    pool.remove(p)
                else:p=dict(track=Path(),v=None)
                vel=p['track'].add(f,y)
                if vel is not None and vel<-.8:
                    self.speeds.append(vel)
                    p['v']=vel
                out.append(p)
            current[k]=out
        self.tracks=current
        actions=[]
        meta.update(candidates=signal)
        if self.speeds:
            speed=statistics.median(self.speeds)
            meta.update(speed=round(speed,3))
            predicted={}
            for k,items in current.items():
                a,b,d=self.line[k]
                for p in items:
                    if p.get('hit'):continue
                    t,y=p['track'].points[-1]
                    eta=arrival(y,b,speed)
                    if self.mode in ('predict','flex','sustain') and grid*2-.5<=eta<3*grid-.5:
                        predicted[k]=eta+f
                    delay=closest(o,eta,self.mode,0,2.6)
                    if delay is None:continue
                    if f+grid+delay-self.pressed[k]<max(3,.91*d/-speed):continue
                    self.pressed[k]=f+grid+delay
                    p['hit']=True
                    span=tail(pic,a,y,d) if self.mode in ('sustain','flex') else 0
                    if span:
                        self.ends[k]=self.pressed[k]+int(round((span+d*.7)/-speed))+2
                        meta.setdefault('hold',{})[k]=self.ends[k]
                    actions.append((delay,grid if span else 2,k))
                    self.count+=1
            for k,at in self.pending.items():
                if self.mode not in ('predict','flex'):break
                dt=closest(o,at-f,self.mode,0,1.2)
                if dt is None or abs(at-self.pressed[k])<3:continue
                if self.pressed[k]>=f+grid:continue
                self.pressed[k]=f+grid+dt
                actions.append((dt,2,k))
                meta.setdefault('project',[]).append(k)
                self.count+=1
            self.pending=predicted
            for k,end in self.ends.items():
                if self.pressed[k]>=f+grid or end<=f+grid:continue
                a,b,d=self.line[k]
                if f+grid*2>=end:
                    more=tail(pic,a,b,d)
                    if more:
                        end=max(end,f+round((more+d*.7)/-speed)+3)
                        self.ends[k]=end
                actions.append((0,min(grid,end-f-grid),k))
            if actions:meta.update(skill='cue',strikes=actions)
        return keys_at(o,actions,meta)
