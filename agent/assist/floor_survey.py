"""Discover a vertical response and likely horizontal contact lines.
Interpret widths relative to what is seen. The level need not be fixed in the viewport.
"""
import cv2,numpy as np
from collections import deque
from .field_candidates import rectangle
from .floor_units import parts
from .vertical_body import proposed,identify

def seams(pic,l,r):
    dx=cv2.absdiff(pic[2:,l:r],pic[:-2,l:r])
    b,g,r1=cv2.split(dx)
    sep=cv2.max(cv2.max(b,g),r1)
    frac=(sep>22).mean(1)
    avg=np.minimum(55,sep).mean(1)
    quality=.8*frac+.2*avg/55.
    return np.pad(quality,(1,1))

def contact(strength,at,h,limit=2.6):
    n=len(strength)
    y=np.arange(n)
    dist=((y-at)/max(h,6))
    available=(dist>=-.41)&(dist<=limit)&(strength>=.266)
    if not available.any():return
    # A flat line which can be reached by the actor. Prefer the first
    # such line if the texture under the floor also contains strong edges.
    val=np.where(available,np.sqrt(strength)-.14*np.maximum(0.,dist)-.21*np.maximum(0.,-dist),-1)
    j=int(val.argmax())
    if val[j]<.346:return
    return j,float(val[j])

def evidence(runs,pic,ridge,left,right,flip):
    candidates=[]
    for score,(x,w,h),track in runs:
        if not left+w*.32<x<right-w*1.4:continue
        y=np.array([a[1]for t,a in track])
        frames=np.array([t for t,a in track])
        widths=np.array([a[2]for t,a in track])
        heights=np.array([a[3]for t,a in track])
        n=len(track)
        if n<4 or np.ptp(y)<.62*h:continue
        # Reject jumps between HUD text and running scenery.
        rate=np.abs(np.diff(y))/np.diff(frames)/h
        if np.max(rate)>(1.4 if flip else 1.04):continue
        if np.max(y)-np.min(y)>max(h*13.5,pic.shape[0]*.68) and not flip:continue
        if flip and (np.ptp(y)<2.5*h or not np.any(np.diff(y)>.13*h) and not np.any(np.diff(y)<-.13*h)):continue
        near=np.percentile(y+heights*.5,96)
        pos=contact(ridge,near,h)
        if pos is None:continue
        b,value=pos
        top=None
        if flip:
            z=contact(ridge[::-1],len(ridge)-1-np.percentile(y-heights*.5,5),h,3.25)
            if not z:continue
            top=len(ridge)-1-z[0]
            if b-top<h*4.:continue
        margin=(x-left)/(right-left)
        fit=score*value*(.76 if margin>.67 else 1.)
        span=float(np.ptp(y))/h
        if score<5 or fit<3.9:continue
        candidates.append((float(fit),[round(float(x)),b,int(round(w)),int(round(h)),left,right],top,float(y[-1]),int(frames[-1])))
    return sorted(candidates,key=lambda q:-q[0])

class Survey:
    def __init__(self,flip=False):
        self.history=deque(maxlen=24)
        self.pic=None
        self.flip=flip
        self.seen=deque(maxlen=4)
        self.candidate=None
        self.dx=deque(maxlen=5)
        self.ready=False
        self.levels=deque(maxlen=8)
        self.widths=deque(maxlen=8)
    def update(self,pic,frame):
        l,t,r,b=rectangle(pic)
        self.widths.append([l,r])
        l,r=(int(k)for k in np.median(self.widths,axis=0))
        if r-l<.25*pic.shape[1]:l,r=0,pic.shape[1]
        self.levels.append(seams(pic,l,r))
        self.history.append((frame,proposed(pic,self.pic)))
        self.pic=pic
        if len(self.history)<5:return
        ranks=identify(list(self.history))
        ridge=np.mean(self.levels,axis=0)
        shortlist=evidence(ranks,pic,ridge,l,r,self.flip)
        if not shortlist:return
        self.candidate=shortlist[0]
        score,actor,top,y,tick=self.candidate
        if tick<frame-24 and not self.seen:return
        x,level,w,h,_,_=actor
        match=sum(abs(a[0]-x)<.55*w and abs(a[1]-level)<.32*h for a in self.seen)
        self.seen.append(actor)
        if match<1 or score<5:return
        self.ready=True
        side=1 if top is None or y>.5*(top+level) else -1
        return actor,top,side
    def refine(self,pic,body):
        x,b,w,h,l,r=body
        hits=parts(pic,l,r,b,1,(w,h))
        near=[k for k in hits if abs(k[0]-x)<w*1.1 and .59*w<=k[2]<=1.36*w and .52*h<=k[3]<=1.25*h]
        if len(near)!=1:return
        self.dx.append(near[0][0])
        if len(self.dx)<3:return
        xx=float(np.median(self.dx))
        if np.count_nonzero(np.abs(np.asarray(self.dx)-xx)<=max(1.5,w*.11))>=3 and abs(xx-x)>.18*w:
            return [round(xx),b,w,h,l,r]

def peak_time(survey,actor,acts):
    from .vertical_body import align
    import numpy as np
    x,b,w,h=actor[:4]
    series={}
    for f,z in survey.history:
        eligible=[t for t in acts if t<f]
        if not eligible:continue
        t=max(eligible);u=f-t
        if u>18:continue
        hit=align(z,(x,w,h))
        if hit is None:continue
        box,conf=hit
        d=b-box[1]-.5*box[3]
        if conf<.12 or d<=.27*h or d>6*h or abs(box[3]-h)>h*.65:continue
        series.setdefault(t,[]).append((u,d))
    heights=[]
    for values in series.values():
        for i,(s,v) in enumerate(values):
            for k,q in values[i+1:]:
                g=(v/s-q/k)/(k-s)
                if g<=.035*h/10:continue
                peak=(v/s+g*s)/(2*g)
                if not 3.5<=peak<=11. or g*peak*peak<.7*h:continue
                heights.append(peak)
    if not heights:return 6.
    return round(float(np.clip(np.median(heights),4.5,9.)),2)
