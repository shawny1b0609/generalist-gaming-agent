"""Estimate where a moving horizontal span will be when a drop key lands.
The top visible flat surface and the moving span are found anew every step.
"""
import cv2,numpy as np
from .contact_clock import Path,arrival,closest,keys_at
from .repeated_input import fresh
from .vertical_body import field

def surfaces(pic,fine=False):
    b,g,r=cv2.split(pic)
    value=cv2.max(b,cv2.max(g,r))
    chroma=cv2.subtract(value,cv2.min(b,cv2.min(g,r)))
    h,w=pic.shape[:2]
    mask=cv2.threshold(chroma,50,255,cv2.THRESH_BINARY)[1]
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,1 if fine else max(3,round(.007*w)|1)),np.uint8))
    rects=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,d=cv2.boundingRect(c)
        if (1 if fine else .007*w)<a<.82*w and .012*h<d<.95*h and cv2.contourArea(c)>.17*a*d:
            # The bounding box of an accumulated stack is often wider than
            # its exposed edge. Only the surface under the moving piece matters.
            offset=min(round(.014*h),max(1,d//2))
            slab=mask[y+offset-1:y+offset+2,x:x+a]
            spans=np.flatnonzero(slab.sum(axis=0)>=510)
            if not len(spans):continue
            parts=np.split(spans,np.flatnonzero(np.diff(spans)>1)+1)
            xs=max(parts,key=len)
            if len(xs)<(1 if fine else .006*w):continue
            center=float(x+(int(xs[0])+int(xs[-1])+1)*.5)
            rects.append((center,y,len(xs),d))
    return sorted(rects,key=lambda t:t[1])

def pair(rects,prior=None):
    pairs=[]
    for i,(x,y,w,h) in enumerate(rects[:-1]):
        if prior is None and h>w*2.1:continue
        if prior is not None:
            _,py,pw,ph,pa,pb=prior
            if abs(y-py)>1.35*ph or abs(h-ph)>.5*ph or w>pw*1.6+4:continue
        for a,b,c,d in rects[i+1:]:
            if b-y-h<.3*h:continue
            if b-y-h>8*h or abs(w-c)>max(4,.38*max(w,c)) or d<.6*h:continue
            if prior is not None and (abs(a-pa)>max(12,.7*pw) or abs(b-pb)>1.44*ph):continue
            pairs.append(((min(w,c)-abs(c-w))/(1.+.05*(b-y)/h),x,y,w,h,a,b))
    if pairs:return max(pairs)[1:]

class Ledges:
    def __init__(self,key,mode='exact'):
        self.key=key
        self.mode=mode
        self.track=Path()
        self.previous=None
        self.last=None
        self.index=0
        self.empty=0
        self.first=None
        self.wait=None
        self.advance=0.
        self.press=None
        self.passes=0
    def step(self,o):
        f=o.frame
        grid=o.info.get('grid_frames',4)
        pic=field(o.image)
        p=pair(surfaces(pic))
        fine=False
        if self.previous is not None and self.index and (not p or self.previous[2]<.025*pic.shape[1]):
            # Once the reference is known, look for narrow remnants close to
            # that reference in the original image. Express them in the same units.
            raw=cv2.imdecode(np.frombuffer(o.image,np.uint8),cv2.IMREAD_COLOR)
            k=pic.shape[1]/raw.shape[1]
            tight=pair([tuple(x*k for x in obj)for obj in surfaces(raw,True)],self.previous)
            if tight:
                fine=True
                p=tight
        m=dict(skill='align',spans=p,index=self.index,detail=fine)
        if self.first is None:
            self.first=f
            return fresh(o,self.key,dict(skill='begin'))
        if not p:
            self.empty+=1
            self.track.clear()
            return keys_at(o,[],m)
        self.empty=0
        x,y,w,h,a,b=p
        if self.previous is not None:
            _,py,pw,ph,pa,pb=self.previous
            if abs(y-py)>.4*h or abs(b-pb)>.4*h or abs(w-pw)>max(3.,.16*w):
                self.track.clear()
        # Samples during the just-issued fall are not references for
        # the next target. A transient descent should not shift a search window.
        if self.wait is not None:
            if f<self.wait:return keys_at(o,[],m)
            if self.previous is not None:
                _,py,pw,ph,pa,pb=self.previous
                if (pb-py)-(b-y)>.65*ph and abs(x-a)<max(2*ph,w):
                    m.update(transient=True)
                    return keys_at(o,[],m)
            self.wait=None
        self.previous=p
        vel=self.track.add(f,x)
        if vel is None:return keys_at(o,[],m)
        # A small falling piece can briefly resemble part of the stack.
        if abs(vel)>.11*pic.shape[1]:return keys_at(o,[],m)
        eta=arrival(x,a,vel)
        m.update(v=round(vel,3),eta=round(eta,3))
        delay=closest(o,eta,self.mode,self.advance,.68)
        if delay is None:return keys_at(o,[],m)
        error=abs(x+vel*(grid+delay)-a)
        if self.mode.startswith('narrow'):
            tolerance=pic.shape[1]*float(self.mode[6:])*.001
            if self.passes<4 and error>tolerance:
                self.passes+=1
                self.wait=f+grid*3
                m.update(skill='wait_next',error=round(error,3))
                return keys_at(o,[],m)
        m.update(skill='align_press',at=f+grid+delay,offset=delay,passes=self.passes,error=round(error,3))
        self.passes=0
        self.index+=1
        self.press=(f+grid+delay,vel,x,a)
        self.wait=f+delay+grid*2+1
        self.track.clear()
        return keys_at(o,[(delay,2,self.key)],m)
