"""Separate displacement per press from displacement per held frame.

Associate a visible body only after moving it in both directions with
different durations. No default step, column count, tint or position.
"""
import re
from .side_response import inputs,correspond,similar,Motor
from .single_axis import pulse,offer
from .phase_controls import split
from .crossing_tracks import Moving
from .crossing_path import route
from gga.protocol import Action
import cv2
import numpy as np
from .field_candidates import rectangle
from .screen_text import image
def units(x,bounds):
    l,t,r,b=bounds
    rgb=x[t:b,l:r]
    h,w=rgb.shape[:2]
    sm=rgb[::7,::7,:]
    bg=np.median(sm,axis=(0,1)).astype(np.uint8)
    v=np.maximum.reduce(cv2.split(cv2.absdiff(rgb,tuple(map(int,bg)))))
    m=cv2.morphologyEx(cv2.threshold(v,47,255,cv2.THRESH_BINARY)[1],cv2.MORPH_CLOSE,np.ones((max(3,round(.049*min(h,w)))|1,3),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((max(3,round(.023*min(h,w)))|1,)*2,np.uint8))
    _,_,bb,_=cv2.connectedComponentsWithStats(m)
    chosen=[]
    for u,y,a,c,n in bb[1:]:
        if n<.34*a*c or min(a,c)<min(w,h)*.045 or max(a,c)>min(w,h)*.49: continue
        tint=cv2.mean(rgb[y:y+c,u:u+a],mask=m[y:y+c,u:u+a])[:3]
        chosen.append((u+a*.5+l,t+y+c*.5,a,c,*tint))
    return np.asarray(chosen,np.float32).reshape(-1,7)


def available(info):
    text=split(info).movement.lower()
    if not re.search(r'\b(?:switch|cross|change|move|shift|go|hop|step)\b.{0,26}\b(?:lanes?|tracks?|columns?|spaces?|steps?)\b',text):return
    if re.search(r'\b(?:[1-9]|jump|click|tap on|shoot|run)\b',text):return
    trial={**info,'controls':re.sub(r'\b(?:switch|change|shift|cross|step|hop)\b','move',text)}
    return offer(trial)

class Distance:
    def __init__(self,pair):
        self.pair=pair
        self.body=self.anchor=self.stats=self.pending=self.kind=None
        self.proof=[]
        self.lost=0
        self.used=[]
    def observe(self,items,f,program,width):
        past=self.pending
        self.pending=(f,items,inputs(program,f,self.pair))
        if not past:return
        stamp,last,keys=past
        if self.anchor is None:
            if f-stamp!=4 or not keys.any() or not abs(keys.sum())==np.abs(keys).sum():return
            trials=correspond(last,items,np.sign(keys.sum()),.52*width)
            fits=[]
            self.proof=[p for p in self.proof if f-p[0]<=20]
            for old,cur,step,err in trials:
                for tick,unit,prev,dist,error in self.proof:
                    k=keys.sum()
                    if k*prev>=0 or max(abs(k/prev),abs(prev/k))<1.7:continue
                    score=similar(unit,old)
                    if score>.92 or abs(old[0]-unit[0])>max(5.,.5*unit[2]):continue
                    div=abs(step-dist)/max(step,dist)
                    a,b=step/abs(k),dist/abs(prev)
                    rate=abs(a-b)/max(a,b)
                    if min(div,rate)>.22 or abs(div-rate)<.25:continue
                    mode,speed=('press',.5*(step+dist))if div<rate else ('hold',.5*(a+b))
                    fits.append((float(score+error+err+min(div,rate)-.2*np.log(cur[2]*cur[3])),
                                 cur,mode,speed,[(int(prev),round(float(dist),1)),(int(k),round(float(step),1))]))
            self.proof.extend((f,q,keys.sum(),d,c)for _,q,d,c in trials)
            if not fits:return
            fits.sort(key=lambda q:q[0])
            if len(fits)>1 and fits[1][0]-fits[0][0]<.22 and abs(fits[1][1][1]-fits[0][1][1])>fits[0][1][3]:return
            _,self.anchor,self.kind,speed,self.used=fits[0]
            self.body=self.anchor
            self.stats=Motor(speed)
            return self.body
        if len(items):
            cost=similar(self.anchor,items)
            dist=np.sign(keys.sum()) if self.kind=='press' else keys.sum()
            expected=self.body[0]+self.stats.speed*dist
            cost+=np.minimum(.68,abs(items[:,0]-expected)/max(self.body[2]*1.8,self.stats.speed))
            j=int(cost.argmin())
            if cost[j]<1.24:
                if not self.lost and f-stamp==4 and self.kind=='hold':
                    self.stats.add(items[j,0]-self.body[0],keys)
                self.body=items[j]
                self.lost=0
                return self.body
        self.lost+=1

class Guided:
    def __init__(self,spec,mode):
        self.pair,self.collect,self.evade=spec
        self.find=Distance(self.pair)
        self.traffic=Moving(common=True)
        self.traffic.aligned=True
        self.rect=None;self.seen=self.turns=0;self.mode=mode
        self.patch=None
    def decide(self,o):
        p=image(o.image)
        f=o.frame
        if self.rect is None or self.find.anchor is None:self.rect=rectangle(p)
        items=units(p,self.rect)
        self.traffic.update(f,items,self.rect)
        candidates=items
        quality=0.
        if self.patch is not None:
            fit=self.patch.at(p,self.rect)
            if fit is not None:
                match,quality=fit
                candidates=match[None]
        body=self.find.observe(candidates,f,o.program,self.rect[2]-self.rect[0])
        if body is not None and not self.patch and self.mode=='remember':
            from .own_patch import Patch
            self.patch=Patch(p,body)
        if body is None:
            if self.find.anchor is not None:
                if self.find.lost>8:return
                return Action('skip',meta=dict(skill='unseen',miss=self.find.lost))
            attempts=[1,0,-3,0,-1,0,3,0,3,0,-1,0,-3,0,1]
            if self.turns>=len(attempts):return
            v=attempts[self.turns]
            self.turns+=1
            return pulse(self.pair,v,dict(skill='calibrate',duration=v))
        flow=self.traffic.incoming(body,f,self.rect)
        if len(flow):self.seen+=1
        self.turns+=1
        if not self.seen and self.turns>64:return
        u=inputs(o.program,f,self.pair)
        motor=self.find.stats
        fixed=self.find.kind=='press'
        weights=np.ones(len(flow),np.float32) if self.collect else None
        if self.mode=='as_hold' and fixed:
            motor=Motor(motor.speed*.5);fixed=False
        v,extra=route(self.rect,body,motor,u,flow,weights,depth=7,one_step=fixed)
        return pulse(self.pair,v,dict(skill='steer',kind=self.find.kind,fixed=fixed,samples=self.find.used,
            move=v,pending=int(u.sum()),flow=flow[:9].round(2).tolist(),speed=round(float(motor.speed),2),patch=round(quality,3),
            box=self.rect,body=body[:4].tolist(),**extra))
