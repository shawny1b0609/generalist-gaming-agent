"""Decompose the current frame into repeated horizontal supports and a compact actor.
All distances are in pixels on the current crop. There is no reference level
image, title, gameplay metadata, fixed colour threshold by hue, or score.
"""
import cv2,numpy as np
from math import log

def field_parts(view):
    h,w=view.shape[:2]
    u=min(h,w)
    # Combine edges across channels. A single luminance projection would
    # merge different surfaces of similar brightness.
    edges=cv2.Canny(view,60,143)
    k=max(3,(int(u*.009)//2)*2+1)
    mask=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,k+2),np.uint8))
    n,idx,boxes,_=cv2.connectedComponentsWithStats(mask)
    objects=[]
    shapes=[]
    for j,row in enumerate(boxes[1:],1):
        x,y,a,b,s=map(int,row)
        if s<20 or a<.021*u or b<.009*u or y+b<h*.036:continue
        if b>h*.24 or a>w*.72:continue
        shape=(j,x,y,a,b)
        objects.append(shape)
        if not (.038*u<a<.7*w and a>1.68*b and .012*h<b<.105*h and a<.57*h):continue
        if x==0 or x+a>=w or y==0 or y+b>=h:continue
        shapes.append((x,y,a,b))
    if len(shapes)<2:return None
    shape=np.array(shapes,dtype=np.float32)
    # Repetition is strongest in thickness. Attach less weight to the
    # length since it varies with usable landing area.
    feat=np.log(shape[:,2:])
    err=np.square((feat[:,None]-feat[None,:])/np.array([.68,.22])).sum(-1)
    support=np.exp(-.5*err)
    best=int(support.sum(1).argmax())
    if support[best].sum()<1.45:return None
    use=err[best]<4.
    group=shape[use]
    length,depth=np.median(group[:,2:],axis=0)
    length=float(length);depth=float(depth)
    rows=np.sort(group[:,1])
    diff=np.diff(rows)
    gap=float(np.quantile(diff[diff>depth*1.3],.25))if np.any(diff>depth*1.3)else .118*h
    gap=float(np.clip(gap,1.38*depth,.22*h))
    size=float(np.clip(gap*.58,max(.032*u,depth*.87),.11*u))
    # Separate a standing avatar from the platform that touches its feet.
    for j,x,y,a,b in objects:
        if not(max(.60*length,1.54*size)<a<length*2.35 and depth*1.36<b<=depth+size*1.94):continue
        window=(idx[y:y+b,x:x+a]==j)
        count=window.sum(1)
        wide=np.flatnonzero(count>=max(a*.55,size*.96))
        if not len(wide):continue
        dy=int(wide[0])
        if not (.4*size<=dy<=size*1.85 and abs((b-dy)-depth)<.4*depth+2):continue
        shapes.append((x,y+dy,a,b-dy))
    slabs=[s for s in shapes if .39*length<=s[2]<=length*3.3 and .55*depth<=s[3]<=depth*1.6]
    if len(slabs)<2:return
    props=np.float32(sorted(slabs,key=lambda p:p[1]))
    # Local colour-invariant contrast for the controlled sprite. Remove
    # level edges so a player standing on an edge can remain separate.
    ink=cv2.dilate(edges,np.ones((2,2),np.uint8))
    for x,y,a,b in np.int32(props):
        ink[max(0,y-1):y+b+2,max(0,x-2):x+a+2]=0
    il,ids,segments,centers=cv2.connectedComponentsWithStats(ink)
    possible=[]
    walls=np.flatnonzero(np.count_nonzero(edges,axis=0)>.56*h)
    left=max([0]+[int(x)for x in walls if x<w*.36])
    right=min([w]+[int(x)for x in walls if x>w*.64])
    # Exclude the dense vertical edges of side bars, decorations and walls.
    # The target of a jump always lies in the usable interval.
    for i,(x,y,bx,by,s) in enumerate(segments[1:].tolist(),1):
        if not (.41*size<=by<=1.78*size and .32*size<=bx<=1.93*size and .37<bx/by<1.82):continue
        if y<h*.054 or s<max(16.,.15*bx*by):continue
        if x<=left or x+bx>=right:continue
        cx,cy=x+.5*bx,y+by
        # A family of identical sprites is more likely to be terrain.
        aspect=abs(log(bx/by))
        prior=abs(log(by/size))+.6*aspect+.28*abs(cx-w*.5)/w
        if prior>.86:continue
        prior+=.8*max(0.,.7*depth-by)/depth
        possible.append((prior,cx,cy,bx,by))
    return dict(gap=gap,depth=depth,width=length,size=size,pads=props,people=possible,h=h,w=w,limits=(left,right))

def locate(view,former=None):
    s=field_parts(view)
    if not s:return
    if not s['people']:return s
    def cost(c):
        d,x,y,a,b=c
        if former is None:return d
        px,py,pw,ph=former
        return d+.31*abs(x-px)/s['gap']+.16*abs(y-py)/s['gap']+.61*abs(log(a/pw))+.78*abs(log(b/ph))
    found=min(s['people'],key=cost)
    if former is not None and cost(found)>1.42:return s
    _,x,y,a,b=found
    s['me']=(x,y,a,b)
    return s
