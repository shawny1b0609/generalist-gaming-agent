"""For observation actions (moving a light or a viewing tool), look for
coherent motion among weak local contrasts. Do not click a fixed counter.
A second arm first exposes the possible target with a normal pointer move."""
from gga.protocol import Action
from .status_rows import covered
from math import hypot
import cv2,numpy as np

def search_units(pic,area):
    l,y,r,d=area
    sub=pic[y:d,l:r]
    w,h=r-l,d-y
    m=min(w,h)
    # Relative brightness: preserve small details against smooth gradients.
    lum=cv2.cvtColor(sub,cv2.COLOR_BGR2GRAY)
    sm=cv2.GaussianBlur(lum,(3,3),.78)
    radius=max(9,round(m*.026))|1
    bg=cv2.blur(sm,(radius,radius))
    absd=cv2.absdiff(bg,sm)
    mask=cv2.threshold(absd,5,255,cv2.THRESH_BINARY)[1]
    a=max(3,round(.023*m))|1
    b=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(a,a))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,b)
    _,_,stat,_=cv2.connectedComponentsWithStats(mask)
    results=[]
    for u,v,x,z,n in stat[1:]:
        if min(x,z)<.014*m or max(x,z)>.18*m or min(x,z)<.29*max(x,z):continue
        if u<2 or v<2 or u+x>w-2 or v+z>h-2:continue
        if n<x*z*.19:continue
        patch=absd[v:v+z,u:u+x]
        results.append([round(u+l+x*.5),round(v+y+z*.5),int(x),int(z),int(patch.max()),round(float(patch.mean()),1)])
    return results

class Reveal:
    def __init__(self,how):
        self.how=how
        self.previous=[]
        self.prev=-10.
        self.pending=None
        self.attention=[]
    def step(self,pic,t,area,panels):
        if self.pending is not None:
            at,pt,dx,dy,conf=self.pending
            self.pending=None
            if 0<t-at<.42:
                u,v=round(pt[0]+dx*(t-at)),round(pt[1]+dy*(t-at))
                if area[0]<u<area[2] and area[1]<v<area[3] and not covered(panels,u,v):
                    return Action('click',dict(x=u,y=v),dict(skill='revealed',observed=conf))
        rows=[r for r in search_units(pic,area) if not covered(panels,r[0],r[1])]
        before,self.previous=self.previous,rows
        gap=t-self.prev
        self.prev=t
        if not .08<=gap<=.65:return
        offers=[]
        for x,y,w,h,b,m in rows:
            d=max(w,h)
            # A foreground detail travels as a unit. A change in contrast
            # alone might be the light we moved on the preceding step.
            if w/h>2.45 or h/w>2.45:continue
            rank=[]
            for ex,ey,ew,eh,eb,em in before:
                shape=abs(w-ew)+abs(h-eh)
                tone=abs(b-eb)+2*abs(m-em)
                dist=hypot(x-ex,y-ey)
                if shape>.51*d or tone>max(6.,.44*b) or dist>max(d*1.4,d*gap*8):continue
                rank.append((dist+.49*shape+.45*tone,dist,ex,ey))
            if not rank:continue
            err,dist,ex,ey=min(rank)
            if dist<=max(1.8,.07*d):continue
            dx,dy=(x-ex)/gap,(y-ey)/gap
            u,v=round(x+dx*.2),round(y+dy*.2)
            if not area[0]<=u<area[2] or not area[1]<=v<area[3] or covered(panels,u,v):continue
            # Prefer a shape seen more than once at the same scale. Ignore
            # cosmetic flares and unreliable long displacements.
            alike=sum(abs(w-r[2])+abs(h-r[3])<=.36*d and abs(b-r[4])<=.46*b for r in rows)
            factor=(1+.34*min(5,alike))*min(w/h,h/w)/(1+err/max(1.,d))
            if b>30:factor*=.65
            offers.append((factor,u,v,dx,dy,[x,y,w,h,b,m]))
        if not offers:return
        val,u,v,dx,dy,obs=max(offers)
        if self.how in ('settle','settle2'):
            duration=1 if self.how=='settle' else 2
            a=round(u+dx*(duration/20.))
            b=round(v+dy*(duration/20.))
            if area[0]<=a<area[2] and area[1]<=b<area[3] and not covered(panels,a,b):
                seq=[dict(keys=[],buttons=[],x=u,y=v,duration_frames=duration),
                     dict(keys=[],buttons=['left'],x=a,y=b,duration_frames=1),
                     dict(keys=[],buttons=[],x=a,y=b,duration_frames=3-duration)]
                return Action('sequence',dict(steps=seq),dict(skill='point_then_click',delay=duration,
                    observation=obs,options=len(offers),strength=round(val,2)))
        mode='click'
        if self.how=='expose':
            mode='move'
            self.pending=t,(u,v),dx,dy,obs
        return Action(mode,dict(x=u,y=v),dict(skill='probe_light' if mode=='move' else 'faint',
            center=obs,options=len(offers),strength=round(val,2)))
