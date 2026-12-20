"""Player, objects and projectiles for screen-relative scrolling play.
No palette, geometry or object pixels are supplied by a game adapter.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .surface_units import play_area

@dataclass
class Piece:
    x:float
    y:float
    w:float
    h:float
    color:np.ndarray
    hits:int
    detail:float
    dx:float=0.
    dy:float=0.
    def summary(self):
        return [round(float(v),4)for v in (self.x,self.y,self.w,self.h)]
    def position(self):
        return np.array([self.x,self.y])

def crop(raw,area=None):
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    if area is None:area=play_area(im)
    left,top,right,bottom=area
    return im[top:bottom,left:right],area

def isolate(field):
    h,w=field.shape[:2]
    bg=np.median(field[:,::max(1,w//27)],axis=1).astype(np.uint8)
    delta=cv2.absdiff(field,np.repeat(bg[:,None],w,axis=1)).max(2)
    flat=float((delta<17).mean())
    if flat>.78:
        mask=np.uint8(delta>103)
        edge=max(3,round(min(h,w)*.023))
        mask[:edge]=mask[-edge:]=0
        mask[:,:edge]=mask[:,-edge:]=0
    else:
        # Distinct luminous regions and high-contrast local edges.
        mx=np.maximum.reduce(cv2.split(field))
        mn=np.minimum.reduce(cv2.split(field))
        local=cv2.blur(mx,(23,23))
        mask=np.uint8(((mx>150)&(mx-mn>63)&(cv2.subtract(mx,local)>28)) | (mx>224))
        blur=max(2,int(round(.008*min(w,h))))|1
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((blur,blur),np.uint8))
    n,labels,boxes,xy=cv2.connectedComponentsWithStats(mask)
    res=[]
    size=min(w,h)
    for i in range(1,n):
        a,b,u,v,k=map(int,boxes[i])
        if min(u,v)<2 or k<max(4,.00005*w*h) or max(u,v)>.19*size or k<.14*u*v:continue
        x=(a+u*.5)/w;y=(b+v*.5)/h
        if y<.065 or y>.987:continue
        if not (.15<u/v<5):continue
        band=field[b:b+v,a:a+u]
        inside=np.uint8(labels[b:b+v,a:a+u]==i)
        c,d=cv2.meanStdDev(band,mask=inside)
        color=c.ravel().astype(np.float32)
        res.append(Piece(x,y,u/w,v/h,color,k,float(d.max())))
    return res,flat

def center_pattern(field,piece):
    h,w=field.shape[:2]
    ax=max(3,round(.47*w*piece.w));ay=max(3,round(.46*h*piece.h))
    x=round(w*piece.x);y=round(h*piece.y)
    if not(ax<=x<=w-ax and ay<=y<=h-ay):return
    patch=field[y-ay:y+ay,x-ax:x+ax]
    return patch.copy()

def mirror(patch):
    if patch is None:return 0.
    delta=cv2.absdiff(patch,cv2.flip(patch,1))
    return float(max(0.,1.-delta.mean()/(patch.std()+22.)))

def candidate(field,parts,plain):
    opts=[]
    for p in parts:
        if not .31<p.y<.95 or min(p.w,p.h)<.018 or max(p.w,p.h)>.136:continue
        if not .51<=p.w/p.h<=1.76:continue
        # On a textured field lettering can be symmetric too. A vehicle
        # has internal contrast at sprite scale in addition to its outline.
        if not plain and (p.detail<57 or p.h<.035 or p.w<.026 or p.y<.46):continue
        ax=.73 if not plain else .53
        d=abs(.5-p.x)+.66*abs(p.y-ax)
        patch=center_pattern(field,p)
        if patch is None:continue
        f=mirror(patch)
        bonus=.24*min(1.,p.detail/83.) if not plain else 0.
        s=f+bonus-.64*d
        if not plain:s+=min(.25,(p.detail-54.)*.008) - .11*abs(p.w/p.h-.85)
        opts.append((s,p,patch))
    if opts:
        return max(opts,key=lambda v:v[0])
    return 0.,None,None
