"""Calibrate an ordered group of mutually exclusive absolute actions via pixels."""
import numpy as np
import cv2,re
from gga.protocol import Action
def ordered(info):
    s=' '.join(info['controls'].casefold().replace('centre','center').split())
    # Explicit ordered mapping is needed. Do not infer digits from a level count.
    found=re.search(r'\b(?:keys? |press |use )?([1-9])\s*[,/]\s*([1-9])\s*(?:[,/]|or |and )\s*([1-9])\b[^.;]{0,41}\bleft\b[^.;]{0,13}\b(?:middle|center)\b[^.;]{0,13}\bright\b',s)
    if not found or len(set(found.groups()))!=3:return
    keys=list(found.groups())
    if not re.search(r'\b(?:lanes?|positions?|columns?|tracks?)\b',s):return
    return keys

def pulse(k,meta):
    return Action('sequence',dict(steps=[
        dict(keys=[k],buttons=[],duration_frames=1),
        dict(keys=[],buttons=[],duration_frames=3)]),meta=meta)
def view(jpg,width=512):
    rgb=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
    h,w=rgb.shape[:2]
    return cv2.resize(rgb,(width,round(h*width/w)),interpolation=cv2.INTER_AREA)
def difference(a,b):
    return np.maximum.reduce(cv2.split(cv2.absdiff(a,b)))

def sample(frame,k,s):
    # At least two independent views at each location. The median of the
    # between-choice contrasts must dominate all within-choice changes.
    s.setdefault(k,[]).append(frame)

def regions(s):
    if any(len(s.get(k,()))<2 for k in range(3)):return
    h,w=s[0][0].shape[:2]
    centers=[]
    maps=[]
    anchors=[np.median(np.stack(s[k]),axis=0).astype('uint8') for k in range(3)]
    for k in range(3):
        a=anchors[k];l,r=[anchors[t]for t in range(3)if t!=k]
        changed=np.minimum(difference(a,l),difference(a,r))
        old=difference(l,r)
        noise=np.median(np.stack([difference(v,a)for v in s[k]]),axis=0)
        mask=np.uint8((changed>42)&(noise<.33*changed)&(old<.35*changed))
        maps.append(mask)
        wide=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,lab,stats,mean=cv2.connectedComponentsWithStats(wide,connectivity=8)
        if n<2:return
        ids=[i for i in range(1,n)if 3<=stats[i,2]<w*.58 and 3<=stats[i,3]<h*.61]
        if not ids:return
        i=max(ids,key=lambda ix:stats[ix,4])
        x,y,a,b,count=map(int,stats[i])
        yy,xx=np.where((lab==i)&(mask>0))
        if len(xx)<10:return
        centers.append(dict(x=round(x+a*.5,1),y=round(y+b*.5,1),w=a,h=b,area=len(xx),
            box=[x,y,x+a,y+b],feature=anchors[k][yy,xx],ys=yy,xs=xx))
    # Changes of the same indicator can be disconnected when the animation
    # finishes at slightly different times. Use the most complete part as
    # a template but require independent matching pixels for each position.
    first=max(range(3),key=lambda j:centers[j]['area'])
    best=centers[first]
    l,t,r,b=best['box']
    mask=maps[first][t:b,l:r]
    for k,q in enumerate(centers):
        if k==first:continue
        if q['area']>.54*best['area']and q['h']>.66*best['h']and q['w']>.66*best['w']:continue
        source=cv2.dilate(maps[k],np.ones((5,5),'uint8'))
        fit=cv2.matchTemplate(source,mask,cv2.TM_CCORR)
        strength,(px,py)=cv2.minMaxLoc(fit)[1::2]
        if strength<.27*mask.sum():return
        core=maps[k][py:py+b-t,px:px+r-l]
        yy,xx=np.where(core&cv2.dilate(mask,np.ones((7,7),'uint8')))
        if len(xx)<max(14,.18*best['area']):return
        yy=yy+py;xx=xx+px
        centers[k]=dict(x=px+(r-l)*.5,y=py+(b-t)*.5,w=r-l,h=b-t,area=len(xx),
            box=[px,py,px+r-l,py+b-t],feature=anchors[k][yy,xx],ys=yy,xs=xx)
    gap=np.diff([q['x']for q in centers])
    if min(gap)<=.035*w or max(gap)>min(gap)*1.67:return
    for dim in ('h','w'):
        span=[p[dim]for p in centers]
        if min(span)*1.55<max(span):return
    if np.ptp([q['y']for q in centers])>min(.09*h,.36*np.median([q['h']for q in centers])):return
    return centers
def isolate(regions):
    if not regions:return []
    return [{k:v for k,v in r.items()if k not in ('feature','ys','xs')}for r in regions]
