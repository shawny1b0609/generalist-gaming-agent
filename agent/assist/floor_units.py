"""Observe an approaching obstacle relative to a candidate contact surface.
Masks compare colours only within the current row of a single scene.
No dictionary of game palettes, sprites or controls is used.
"""
import numpy as np
import cv2
from collections import deque

def minority(pic):
    h,w=pic.shape[:2]
    if w<10 or h<2:return np.zeros((h,w),np.uint8)
    # Compare colours with other columns on the same scan-line: a foreground
    # object should not merge with a long horizontal floor or scrolling sky.
    # Include two horizontal scales to allow for a majority of thin scenery.
    n=16
    count=np.zeros((h,w),np.uint8)
    for f in range(n):
        v=pic[:,(2*f+1)*w//(2*n)]
        b,g,r=cv2.split(cv2.absdiff(pic,np.broadcast_to(v[:,None,:],pic.shape)))
        count+=cv2.max(r,cv2.max(b,g))<34
    return (count<=2).astype(np.uint8)

def parts(pic,left,right,level,sign,body):
    """sign=1 for obstacles sitting on the lower surface, -1 on the upper."""
    w,h=body
    l,r=max(0,int(left)),min(pic.shape[1],int(right))
    if r-l<4*w:return []
    if sign>0:
        start=max(0,round(level-2.3*h))
        crop=pic[start:round(level-1),l:r]
    else:
        start=round(level+1)
        crop=pic[start:min(len(pic),round(level+2.3*h)),l:r]
    if crop.size==0:return []
    mask=minority(crop)
    joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(joined)
    result=[]
    for x,y,a,b,c in stats[1:]:
        if not(.18*w<=a<=4.2*w and .24*h<=b<=2.36*h and c>=max(8.,.048*h*w)):continue
        if a>=.38*(r-l)or c<.13*a*b:continue
        st=y+start
        gap=level-(st+b) if sign>0 else st-level
        if gap>.52*h:continue
        col=tuple(cv2.mean(crop[y:y+b,x:x+a],mask[y:y+b,x:x+a])[:3])
        result.append((float(x+l+a*.5),float(st+.5*b),float(a),float(b),*col,int(sign)))
    return result

def breaks(pic,left,right,level,body):
    """Discontinuities in the strip immediately *under* a walking surface.
    Ignore patterned tiles by using the mean colour of a vertical slice.
    """
    w,h=body
    l,r=max(0,int(left)),min(pic.shape[1],int(right))
    y=round(level+max(1,.05*h))
    crop=pic[y:y+max(5,round(.41*h)),l:r]
    if len(crop)<3 or crop.shape[1]<5*w:return []
    base=cv2.reduce(crop,0,cv2.REDUCE_AVG,dtype=cv2.CV_32F)[0]
    center=np.median(base,axis=0)
    dist=np.max(np.abs(base-center),axis=1)
    cut=max(54.,np.median(dist)*3.)
    flags=(dist>cut).astype(np.uint8)[None]
    m=cv2.morphologyEx(flags,cv2.MORPH_CLOSE,np.ones((1,max(2,round(.12*w))),np.uint8))[0]
    result=[]
    edges=np.diff(np.pad(m.astype(np.int16),1))
    for x,x2 in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0)):
        if not .34*w<=x2-x<=4.5*w:continue
        result.append((float(.5*(x+x2)+l),float(level),float(x2-x),0.,*map(float,base[x:x2].mean(axis=0)),2))
    return result

def vivid(pic,left,right,level,body):
    """Contrast in chromaticity near a contact line when a background
    decoration overlaps the silhouette of a small foreground object."""
    w,h=body
    l,r=max(0,int(left)),min(pic.shape[1],int(right))
    start=max(0,round(level-2.2*h))
    crop=pic[start:round(level),l:r]
    if not crop.size:return []
    q=crop.astype(np.int16)
    chroma=q.max(2)-q.min(2)
    cut=max(68.,np.percentile(chroma,70)+32.)
    mask=(chroma>=cut).astype(np.uint8)
    joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(joined)
    result=[]
    for x,y,a,b,c in stats[1:]:
        if not (.23*w<=a<=3.8*w and .3*h<=b<=2.1*h and c>=max(10,.055*w*h)):continue
        if level-(start+y+b)>.4*h or c<.17*a*b:continue
        col=tuple(cv2.mean(crop[y:y+b,x:x+a],mask[y:y+b,x:x+a])[:3])
        result.append((float(l+x+.5*a),float(start+y+.5*b),float(a),float(b),*col,1))
    return result

def combined(pic,x,b,w,h,l,r,top=None):
    out=[]
    if top is not None:
        other=parts(pic,l,r,top,-1,(w,h))
    else:other=breaks(pic,l,r,b,(w,h))
    for k in other+vivid(pic,l,r,b,(w,h))+parts(pic,l,r,b,1,(w,h)):
        if k[0]+k[2]/2<x-w or k[2]>.28*(r-l):continue
        if any(t[-1]==k[-1] and abs(t[0]-k[0])<.45*max(t[2],k[2]) for t in out):continue
        out.append(k)
    return out

class Approach:
    """Match across short intervals using predicted position, shape and appearance."""
    def __init__(self):
        self.paths=[]
        self.by_speed=deque(maxlen=14)
        self.witnessed=-100
        self.last_still=-100
        self.count=0

    def update(self,frame,parts,body):
        w,h=body
        old=self.paths
        pairs=[]
        for i,(t,p,n,v,_) in enumerate(old):
            dt=frame-t
            if dt<=0 or dt>12:continue
            for j,k in enumerate(parts):
                if k[-1]!=p[-1]:continue
                dx=p[0]-k[0]
                speed=dx/dt
                if speed<max(.35,.06*w/dt) or speed>4.0*w/dt:continue
                dy=abs(p[1]-k[1])/h
                ds=abs(np.log((p[2]+1)/(k[2]+1)))+abs(p[3]-k[3])/h
                colour=max(abs(p[a]-k[a])for a in range(4,7))/72.
                if dy>.32 or ds>1.02 or colour>1.33:continue
                aim=abs(dx-v*dt)/max(w,p[2])if n>=2 else .3+.06*dx/w
                if n>=2 and aim>min(.88,.5+.15*dt/4) and abs(speed-v)>.25*v:continue
                cost=aim+dy+ds*.54+.74*colour-.08*min(n,5)
                pairs.append((cost,i,j,speed))
        used=set();matched=set()
        paths=[]
        for cost,i,j,speed in sorted(pairs):
            if i in used or j in matched:continue
            used.add(i);matched.add(j)
            t,p,n,v,err=old[i]
            sv=speed if n<2 else .47*speed+.53*v
            k=parts[j]
            paths.append((frame,k,n+1,sv,cost))
            if n>=2 or cost<.99:
                self.witnessed=frame
                if n>=2:self.by_speed.append(sv)
        for j,k in enumerate(parts):
            if j not in matched:paths.append((frame,k,1,0.,0.))
        for i,p in enumerate(old):
            if i not in used and p[2]>=2 and frame-p[0]<=8:paths.append(p)
        self.paths=paths
        self.count+=1

    def contacts(self,frame,avatar,min_frames=2,mode='retain'):
        x,b,w,h,l,r=avatar
        out=[]
        for t,p,n,v,err in self.paths:
            if n<min_frames or n==2 and err>1.08:continue
            if frame>t and (mode=='visible' or n<3):continue
            if v<.45 or v<.025*w:continue
            px=p[0]-(frame-t)*v
            rw=0 if p[-1]==2 else .33*w
            inside=(px-.43*p[2]-x-rw)/v
            finish=(px+.43*p[2]-x+rw)/v
            if finish<1 or inside>29:continue
            if mode.startswith('sense'):
                # Distinguish an approaching object from our own wobbling outline.
                travelled=v*4*(n-1)
                if px+travelled<x+max(.9*w,.45*p[2]) or inside< -3.0:continue
                if len(self.by_speed)>5:
                    typical=np.median(self.by_speed)
                    if v<.28*typical and travelled<w*2.:continue
            out.append([round(float(a),2)for a in (inside,finish,p[-1],n,px,p[1],v,p[3],t)])
        return sorted(out)

def embedded(pic,left,right,level,body):
    """A thin strip replacing the surface texture may be flush with the
    ground. Compare local chromaticity after removing intensity variation.
    """
    w,h=body
    l,r=max(0,int(left)),min(pic.shape[1],int(right))
    a=max(0,round(level-.19*h));z=min(len(pic),round(level+.55*h))
    strip=pic[a:z,l:r]
    if len(strip)<3 or strip.shape[1]<5*w:return []
    col=strip.astype(np.float32)
    chroma=col-col.mean(2,keepdims=True)
    err=np.abs(chroma-np.median(chroma,axis=1,keepdims=True)).max(2)
    mid=np.median(err,axis=1,keepdims=True)
    votes=(err>np.maximum(18.,3.0*mid)).mean(0)
    mask=(votes>.31).astype(np.uint8)[None]
    m=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,max(3,round(.18*w))),np.uint8))[0]
    if m.mean()>.35:return []
    edges=np.diff(np.pad(m.astype(np.int16),1))
    result=[]
    for x,u in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0)):
        if not .34*w<=u-x<=4.8*w:continue
        if votes[x:u].mean()<.33:continue
        result.append((float(.5*(x+u)+l),float(level),float(u-x),0.,*map(float,strip[:,x:u].mean(axis=(0,1))),2))
    return result
