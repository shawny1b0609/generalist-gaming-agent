"""Short term motion of one or more units sliding on parallel tracks.
Positions, speeds and extents use image coordinates. An appearance is
sampled during this session and discarded on reset.
"""
from dataclasses import dataclass
import cv2
import numpy as np

def picture(raw):
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)

def strip(im,axis):return im if axis==0 else im.swapaxes(0,1)

def locate(segment,line,span,height,predicted,tint=None):
    # Work in the coordinate system of each component's motion.
    y0=max(0,int(line-1.3*height))
    y1=min(len(segment),int(line+1.3*height)+1)
    if y1-y0<4:return
    roi=np.ascontiguousarray(segment[y0:y1])
    h,w=roi.shape[:2]
    i=int(np.clip(predicted,1,w-1));j=int(np.clip(line-y0,1,h-1))
    dx=max(2,int(span*.16));dy=max(3,int(height*.48))
    if tint is None:
        inner=roi[max(0,j-dy):j+dy,max(0,i-dx):i+dx]
        # Prefer colours common in the candidate and rare along its track.
        def color(x):
            v=x.reshape(-1,3).astype(np.int32)//24
            return (v[:,0]*11+v[:,1])*11+v[:,2]
        a=color(inner);b=color(roi[:,::4])
        hist=np.bincount(a,minlength=1331)/len(a)-np.bincount(b,minlength=1331)/len(b)
        best=int(np.argmax(hist))
        if hist[best]<.08:return
        tint=np.median(inner.reshape(-1,3)[a==best],axis=0)
    # When appearance changes, compare to the local surface rather than
    # requiring the first observed colour throughout the episode.
    background=np.median(roi[:,::7],axis=1).astype(np.int16)
    delta=np.abs(roi.astype(np.int16)-background[:,None]).max(2)
    mask=np.uint8(delta>=36)
    small=max(3,2*int(height*.13)+1)
    kernel=np.ones((small,max(small,2*int(span*.11)+1)),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    _,_,stats,c=cv2.connectedComponentsWithStats(mask)
    cases=[]
    for x,y,sw,sh,n in stats[1:]:
        if not (.69*span<sw<1.28*span and .33*height<sh<1.93*height and n>.55*sw*sh):continue
        cx,cy=x+(sw-1)*.5,y0+y+(sh-1)*.5
        if abs(line-cy)>height:continue
        price=abs(cx-predicted)/w+abs(cy-line)/height*.2+abs(1-sw/span)
        cases.append((price,cx,cy,sw,sh))
    if not cases:return
    _,x,y,sw,sh=min(cases)
    i,j=round(x),round(y-y0)
    tint=np.median(roi[max(0,j-2):j+3,max(0,i-3):i+4],axis=(0,1))
    return np.array([x,y,sw,sh],np.float32),tint

class Rail:
    def __init__(self,entry,keys):
        self.keys=tuple(keys)
        self.axis=j=entry['axis']
        k=1-j
        scale=np.asarray(entry['pixels'],float)
        self.x,self.y=(np.asarray(entry['xy'])*scale)[[j,k]]
        self.width,self.height=(np.asarray(entry['size'])*scale)[[j,k]]
        self.base=float(entry['free'])
        self.speed=np.array([entry['velocity'][key]for key in keys],np.float32)
        self.stamp=entry['from_frame']
        self.drift=self.base
        self.color=None
        self.flips=0;self.misses=0;self.verified=0
        self.fixed=0;self.relative=0
    def rates(self,relative=True):
        use=relative if self.fixed+self.relative<3 else self.relative>self.fixed
        sign=-1 if use and self.drift*self.base<0 else 1
        return np.array([self.drift,sign*self.speed[0],sign*self.speed[1]],np.float32)
    def read(self,pic,f,previous=None,prior_frame=None,held=()):
        now=strip(pic,self.axis)
        data=locate(now,self.y,self.width,self.height,self.x,self.color)
        if not data:
            self.misses+=1
            return False
        first=self.color is None
        v,self.color=data
        old_x=self.x
        self.x,self.y=v[:2].astype(float)
        if first:self.width,self.height=v[2:].astype(float)
        self.misses=0
        delta=f-self.stamp
        self.stamp=f
        if previous is None or prior_frame is None or f<=prior_frame or not abs(self.base)>.41:return True
        before=locate(strip(previous,self.axis),self.y,self.width,self.height,self.x,self.color)
        if not before:return True
        obs=(self.x-before[0][0])/(f-prior_frame)
        which=next((i for i,k in enumerate(self.keys) if k in held),None)
        if which is None:
            if abs(abs(obs)-abs(self.base))<=max(.65,.33*abs(self.base)) and abs(obs)>.35:
                if obs*self.drift<0:self.flips+=1
                self.drift=float(np.copysign(abs(self.base),obs))
        elif abs(abs(obs)-abs(self.speed[which]))<=max(.77,.23*abs(self.speed[which])):
            if self.base*self.drift<0:
                if obs*self.speed[which]<0:self.relative+=1
                else:self.fixed+=1
            self.verified+=1
        return True
    def values(self):
        return [float(a)for a in (self.x,self.y,self.width,self.height,self.drift)]+[self.flips,self.relative,self.fixed]
