"""Estimate stopping range from already completed drags. Use the aiming
indicator to identify the sign. A deflection is not a range measurement.
"""
import math,numpy as np
from .travel_line import plan
from .aim_preview import sign
from .round_marks import endpoints
from .sight_drag import view,emit
from .aim_offset import Fit
import re
from .repeated_input import fresh
from gga.protocol import Action
class Roll:
    def __init__(self,mode='map',reader=None):
        self.mode=mode
        self.reader=reader
        self.last=None
        self.pause=-1
        self.first=None
        self.still=None
        self.hold=None
        self.history=[]
        self.travel=None
        self.misses=0
        self.turn=0
        self.forward=None
        self.seen=None
        self.fit=Fit()
        self.reset_prompt=-999
        self.restart_count=0
        self.read_at=-999
        self.origin=None
        self.tried=None
        self.closest=None
        self.bias=None
        self.attempts=0
        self.complete=False
        self.target=None
    def sample(self,piece):
        if self.travel is None:return
        start,vector=self.travel
        self.travel=None
        unit=start[2]
        dx,dy=np.subtract(piece[:2],start[:2])
        a,b=vector
        power=math.hypot(a,b)
        moved=math.hypot(dx,dy)
        if moved<.36*unit:
            self.misses+=1
            return
        self.misses=0
        cos=(dx*a+dy*b)/(power*moved)
        if abs(cos)<.985:return
        direction=1 if cos>0 else -1
        if self.forward is None:self.forward=direction
        if self.forward==direction and moved<unit*75:
            self.fit.update(start,vector,(dx,dy),self.origin,direction)
            self.history=(self.history+[(power,math.sqrt(moved))])[-16:]
    def force(self,goal,ball,point):
        r=ball[2]
        d=math.dist(point,ball[:2])
        if not self.history:return 4.6*r
        # Constant deceleration makes the square root of range linear
        # in the initial speed. Fit both the slope and any dead zone.
        x,y=np.array(self.history).T
        off=0.
        slope=np.median(y/x)
        if len(x)>1 and np.ptp(x)>r*1.35:
            a,b=np.triu_indices(len(x),k=1)
            ok=np.abs(x[a]-x[b])>r
            s=(y[a[ok]]-y[b[ok]])/(x[a[ok]]-x[b[ok]])
            if len(s) and .6*slope<np.median(s)<2.5*slope:
                slope=np.median(s)
                off=np.median(y-slope*x)
        force=(math.sqrt(d)-off)/slope
        return max(1.8*r,min(max(x.max()*1.7,8*r),16*r,force))
    def observe_miss(self,ball):
        if self.tried is None or self.travel is None:return
        start,cmd=self.travel
        goal=self.tried
        r=ball[2]
        length=math.dist(goal,start[:2])
        remaining=math.dist(goal,ball[:2])
        if length>4*r and remaining<=min(.35*length,4*r):
            if self.closest is None or remaining<self.closest[0]:
                self.closest=remaining,np.subtract(goal,ball[:2])
    def note_terminal(self,ok):
        # The end overlay can cover the resting piece. If we stopped just
        # short of the intended target, retain the last visible residual.
        if ok:
            self.attempts=0
            self.bias=None
        else:
            self.attempts+=1
            if self.closest is not None and self.travel is not None:
                err=self.closest[1]
                r=self.travel[0][2]
                n=np.linalg.norm(err)
                if n>.72*r:
                    self.bias=err*min(.82,1.55*r/n)
        self.closest=None
        self.tried=None
    def ended(self,o):
        if not self.reader or o.frame-self.last<19 or o.frame-self.read_at<18:return
        if o.frame-self.reset_prompt<40:return
        self.read_at=o.frame
        text=[row['text'].lower()for row in self.reader.scan(o.image,1216,35)if row.get('conf',0)>.70]
        # An end of the whole course is different from an opportunity
        # to advance one level. Require both a completion and replay text.
        if (any(re.search(r'(?:all (?:holes|levels|stages)|todas as fases)',x)for x in text)
                and any(re.search(r'(?:play again|jogar novamente|replay)',x)for x in text)):
            self.complete=True
            return Action('skip',meta=dict(skill='completed'))
        ok=any(re.search(r'\b(?:complete|completed|cleared|conclu[ií]da|conclu[ií]do|success|next hole|pr[oó]xim[ao])\b',x)for x in text)
        over=any(re.search(r'\b(?:limit|limite|over|failed|try again)\b',x)for x in text)
        allowed=re.search(r'\bspace\b.*\bnext\b',o.info['controls'],re.I)
        # OCR can duplicate a letter or its accented form. Normalize
        # repeated letters only within the one permitted action word.
        def mentioned(x):
            for v in re.findall(r'[a-zç]+',x):
                if re.sub(r'(.)\1+',r'\1',v.replace('ç','c')) in ('space','espaco'):return True
            return False
        prompt=any(mentioned(x) for x in text)
        if not allowed or not prompt or not (ok or over):return
        self.note_terminal(ok)
        self.turn=0
        self.target=None
        self.restart_count+=1
        self.reset_prompt=self.last=o.frame
        self.pause=o.frame+14
        self.travel=self.still=None
        self.misses=0
        return fresh(o,'Space',dict(skill='advance',outcome='clear'if ok else 'over',labels=text[:7]))
    def step(self,o):
        f=o.frame
        if self.complete:return Action('skip',meta=dict(skill='completed'))
        if self.first is None:self.first=self.last=f
        if f-self.last>180 or self.misses>=4:return
        if f<self.pause:return Action('skip',meta=dict(skill='in_motion'))
        pic=view(o.image)
        self.origin=np.array((pic.shape[1]*.5,pic.shape[0]*.5))
        if self.hold is not None:
            old,ball,delta,point=self.hold
            if 'left'not in o.held.get('buttons',[]):
                if f-self.last<16:return Action('skip',meta=dict(skill='pending'))
                self.hold=None
                self.misses+=1
                return
            orientation=sign(old,pic,ball,delta)
            if not orientation and f-self.last<13:return Action('skip',meta=dict(skill='confirm'))
            self.forward=orientation
            self.hold=None
            if not orientation:return
            cmd=tuple(orientation*v for v in delta)
            return self.release(o,ball,cmd,point,'release')
        if (self.turn or self.restart_count) and f-self.last>24:
            retry=self.ended(o)
            if retry:return retry
        found=endpoints(pic,'into',self.target)
        if not found:
            self.still=None
            return Action('skip',meta=dict(skill='observe'))
        ball,goal=found; r=ball[2]
        self.observe_miss(ball)
        self.target=goal
        prev=self.still
        self.still=ball
        if prev is None or math.dist(ball[:2],prev[:2])>.25*r:
            return Action('skip',meta=dict(skill='wait',piece=list(ball)))
        self.sample(ball)
        p=plan(pic,ball,goal)if self.mode!='direct'else None
        if p is None:p=goal[:2]
        self.tried=None
        self.closest=None
        if 'finish'in self.mode and math.dist(goal[:2],p)<r*.5:
            self.tried=goal[:2]
            if self.bias is not None and math.dist(goal[:2],ball[:2])>r*4:
                p=tuple(np.add(p,self.bias))
        power=self.force(goal,ball,p)
        v=np.subtract(p,ball[:2])
        cmd=tuple(int(round(x))for x in v*power/max(1.,np.linalg.norm(v)))
        self.last=f
        if self.forward is None:
            self.hold=pic,ball,cmd,p
            self.pause=f+8
            return emit(tuple(round(x)for x in ball[:2]),cmd,o.info,dict(skill='probe'),'begin')
        corrected=self.fit.aim(ball,p,self.origin,self.forward) if 'offset'in self.mode else None
        return self.release(o,ball,corrected or tuple(a*self.forward for a in cmd),p,'one')
    def release(self,o,ball,cmd,p,when):
        self.travel=ball,cmd
        self.turn+=1
        self.still=None
        self.last=o.frame
        self.pause=o.frame+14
        return emit(tuple(round(x)for x in ball[:2]),cmd,o.info,dict(skill='roll',aim=list(p),adjusted=bool(self.tried and self.bias is not None),index=self.turn,sign=self.forward,samples=len(self.history),fit=self.fit.prediction.tolist()if self.fit.prediction is not None else None),when)
