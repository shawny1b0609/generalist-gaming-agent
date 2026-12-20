"""Separate touching objects using colour contrast without giving a colour a role.
Channels only group neighboring pixels. Semantic roles require other evidence.
"""
import numpy as np
import cv2
from .flight_objects import Piece

def bands(im):
    h,w=im.shape[:2]
    sample=im[:,::max(1,w//26)]
    bg=np.median(sample,axis=1).astype(np.uint8)
    diff=cv2.absdiff(im,cv2.repeat(bg.reshape(h,1,3),1,w))
    b,g,r=cv2.split(im)
    top=cv2.max(cv2.max(b,g),r)
    floor=cv2.min(cv2.min(b,g),r)
    chroma=cv2.subtract(top,floor)
    db,dg,dr=cv2.split(diff)
    contrast=cv2.max(cv2.max(db,dg),dr)
    matte=float(cv2.countNonZero(cv2.compare(contrast,26,cv2.CMP_LT))/(w*h))
    if matte>.56:
        valid=(contrast>89)|((contrast>58)&(chroma>80))
    else:
        smooth=cv2.blur(im,(21,21))
        db,dg,dr=cv2.split(cv2.absdiff(im,smooth))
        detail=cv2.max(cv2.max(db,dg),dr)
        valid=((detail>54)&(chroma>42))|((detail>77)&(contrast>84))
    split=cv2.addWeighted(top,.46,floor,.54,0.)
    # Values in [1,7]. A different channel order only permutes the labels.
    letters=np.where(chroma<42,7,np.uint8(b>split)+np.uint8(g>split)*2+np.uint8(r>split)*4).astype('uint8')
    letters[~valid]=0
    return letters,matte

def separate(im,maximum=120):
    h,w=im.shape[:2]
    mark,flat=bands(im)
    area=h*w
    limit=min(w,h)*.205
    minimum=max(3,round(area*.000032))
    out=[]
    for kind in range(1,8):
        mask=cv2.compare(mark,kind,cv2.CMP_EQ)
        if cv2.countNonZero(mask)<minimum:continue
        _,idx,boxes,xy=cv2.connectedComponentsWithStats(mask,connectivity=8)
        a,b,u,v,n=boxes.T
        ok=(u>=2)&(v>=2)&(n>=minimum)&(u<limit)&(v<limit)&(n>=.13*u*v)&(u>=.15*v)&(v>=.15*u)
        good=np.flatnonzero(ok)
        if len(good)>maximum:
            good=good[np.argsort(-n[good],kind='stable')[:maximum]]
        for i in good:
            if i==0:continue
            x,y,s,t,k=map(int,boxes[i])
            patch=im[y:y+t,x:x+s]
            inside=np.uint8(idx[y:y+t,x:x+s]==i)
            c,d=cv2.meanStdDev(patch,mask=inside)
            item=Piece((x+.5*s)/w,(y+.5*t)/h,s/w,t/h,c.ravel().astype(np.float32),k,float(d.max()))
            item.tone=kind
            item.filled=k/(s*t)
            out.append(item)
    out.sort(key=lambda p:-p.hits)
    return out[:maximum],flat

def focus(im,p):
    h,w=im.shape[:2]
    x,y=round((p.x-p.w/2)*w),round((p.y-p.h/2)*h)
    a,b=round(p.w*w),round(p.h*h)
    return im[y:y+b,x:x+a]
