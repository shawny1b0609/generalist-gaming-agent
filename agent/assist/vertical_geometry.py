"""Passages bounded by two aligned vertical obstacles.
Estimate horizontal velocity from repeated observations, separately from the
avatar. No game state, named colour, scale or fixed lane is assumed.
"""
from collections import deque
import cv2
import numpy as np

def uprights(pic,thin):
    b,g,r=cv2.split(cv2.absdiff(pic[:,2:],pic[:,:-2]))
    hit=cv2.threshold(cv2.max(b,cv2.max(g,r)),30,255,cv2.THRESH_BINARY)[1]
    hit=cv2.morphologyEx(hit,cv2.MORPH_CLOSE,np.ones((5,1),np.uint8))
    hit=cv2.morphologyEx(hit,cv2.MORPH_OPEN,np.ones((max(7,int(thin)),1),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(hit)
    z=stats[1:,:4].copy()
    z[:,0]+=1
    return z[z[:,2]<=thin]

def pairs(pic,width,height):
    h,w=pic.shape[:2]
    z=uprights(pic,max(10,height*.72))
    if not len(z):return []
    x,top,u,v=z.T
    center=x+u*.5
    low=top+v
    dy=top[None,:]-low[:,None]
    aligned=np.abs(center[:,None]-center[None,:])<=np.maximum(3.,.5*(u[:,None]+u[None,:]))
    valid=aligned&(dy>height*1.25)&(dy<.60*h)&((low[None,:]-top[:,None])>.30*h)
    i,j=np.where(valid)
    possible=sorted((float(.5*(center[a]+center[b])),float(low[a]),float(top[b]))for a,b in zip(i,j))
    groups=[]
    for mid,y,t in possible:
        for part in reversed(groups):
            l,r,hi,lo,n=part
            if mid-r>max(8.,1.75*width)or mid-l>width*4:continue
            if max(abs(y-hi),abs(t-lo))>max(height*1.35,(lo-hi)*.30):continue
            part[:]=[l,mid,max(hi,y),min(lo,t),n+1]
            break
        else:groups.append([mid,mid,y,t,1])
    return [(round(l-2.,2),round(r+2.,2),hi,lo) for l,r,hi,lo,n in groups
            if n>=2 and r-l>width*.36 and lo-hi>height*1.24]

class Roll:
    def __init__(self):
        self.before=None
        self.speed=deque(maxlen=21)
    def step(self,t,blocks,height):
        if self.before:
            old,then=self.before
            dt=t-old
            if 0<dt<=12:
                pairs=[]
                for l,r,y,b in blocks:
                    for p,q,u,v in then:
                        x=.5*(p+q-l-r)
                        if abs(x)<=1.0 or abs(x)>height*7*dt/4:continue
                        if abs(y-u)+abs(b-v)>height*.85:continue
                        score=abs(y-u)+abs(b-v)+abs((r-l)-(q-p))+.35*abs(x)
                        pairs.append((score,x/dt))
                if pairs:
                    self.speed.append(min(pairs)[1])
        self.before=(t,blocks)
        return self.value()
    def value(self):
        if len(self.speed)<2:return None
        a=np.array(list(self.speed))
        u=np.median(a)
        v=a[np.abs(a-u)<=.25*abs(u)+.3]
        if len(v)<2:return None
        return float(np.median(v))

class Corridors:
    """Keep well-observed bounds briefly during partial occlusion.
    Reject isolated rectangles with an inconsistent height or spacing.
    """
    def __init__(self):
        self.track=[]
        self.last=None
    def step(self,f,boxes,rate,height):
        if self.last is None or not rate or f-self.last>12:
            self.track=[(g,1,0)for g in boxes]
            self.last=f
            return boxes
        move=rate*(f-self.last)
        self.last=f
        candidates=list(boxes)
        next_tracks=[]
        for (x,r,t,b),n,miss in sorted(self.track,key=lambda item:-item[1]):
            x-=move;r-=move
            mid=(x+r)*.5
            near=[]
            for j,(p,q,u,v)in enumerate(candidates):
                gap=abs((p+q)*.5-mid)
                dy=abs(t-u)+abs(b-v)
                if gap>max(7.,.63*(r-x)) or dy>1.25*height:continue
                near.append((gap+dy+.35*abs(q-p-r+x),j))
            if not near:
                if n>=2 and miss<2:next_tracks.append(((x,r,t,b),n,miss+1))
                continue
            _,j=min(near)
            p,q,u,v=candidates.pop(j)
            if n>=2:
                wt=.7 if abs(p-x)+abs(q-r)<=.45*height else .14
                x+=wt*(p-x);r+=wt*(q-r)
                t+=(u-t)*.22;b+=(v-b)*.22
            else:
                x,r,t,b=p,q,u,v
            next_tracks.append(((x,r,t,b),min(n+1,12),0))
        next_tracks.extend((g,1,0)for g in candidates)
        self.track=next_tracks[:22]
        valid=sorted(g for g,n,miss in self.track if n>=2)
        return valid
