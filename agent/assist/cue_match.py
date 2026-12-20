"""The moving colour comparison from the earlier Prism experiment.
Coordinates come from repeated shapes only. An edge hint is required.
"""
import cv2 as _pc_cv
import numpy as _pc_np
import re as _pc_re
from gga.protocol import Action as _pc_action

def press_shape(info):
    c=info.get('controls','').lower()
    g=info.get('description','').lower()
    text=g+' '+c
    if not _pc_re.search(r'\b(click|tap|touch)\b',c):return
    if not _pc_re.search(r'\b(?:click|tap|touch)\b[^.;]{0,42}\b(?:tile|block|cell|square|piece|bubble|ball|orb|disc|token)s?\b',c):return
    if _pc_re.search(r'purchase|buy |upgrade|enemy|cooldown|[0-9] players|alternate turns|card pile|in order|drag (?:a |the |and )',text):return
    if _pc_re.search(r'\b(?:colou?r|hue)\b',text) and _pc_re.search('shown|target|match|indicat',text):
        edge=_pc_re.search(r'\b(left|top|right|bottom)\b',g)
        if edge:return ('match',edge[0])

def _pc_shapes(rgb,small=0.034):
    """Extract small, regular, contrasting shapes, including the glyph inside a button."""
    cv,np=_pc_cv,_pc_np
    H,W=rgb.shape[:2]
    scale=min(1.,660./min(H,W))
    if scale<1:rgb=cv.resize(rgb,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    h,w=rgb.shape[:2];m=min(h,w)
    gray=cv.cvtColor(rgb,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(gray,19,50)
    for ch in (0,2):edges=cv.bitwise_or(edges,cv.Canny(rgb[:,:,ch],36,76))
    outlines=cv.findContours(cv.morphologyEx(edges,cv.MORPH_CLOSE,np.ones((3,3),np.uint8)),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[-2]
    found=[]
    for contour in outlines:
        x,y,a,b=cv.boundingRect(contour)
        if not (m*small<=a<=m*.285 and .78<a/b<1.26 and .65*a*b<cv.contourArea(contour)):continue
        found.append((a*b,x,y,a,b))
    chosen=[]
    for _,x,y,a,b in sorted(found,reverse=True)[:260]:
        cx,cy=x+a/2,y+b/2
        if any(abs(u-cx)<max(d,a)*.30 and abs(v-cy)<max(d,b)*.30 for u,v,d,*_ in chosen):continue
        ix,iy=max(2,a//8),max(2,b//8)
        roi=rgb[y+iy:y+b-iy,x+ix:x+a-ix]
        if min(roi.shape[:2])<5:continue
        sample=cv.resize(roi,(16,16),interpolation=cv.INTER_AREA).astype(np.int16)
        bg=np.median(sample.reshape(-1,3),0)
        ink=np.max(np.abs(sample-bg),axis=2)>39
        mass=float(ink.mean())
        glyph=cv.resize(ink.astype(np.float32),(4,4),interpolation=cv.INTER_AREA)
        bits=int.from_bytes(np.packbits(glyph>.38).tobytes(),'big')
        chosen.append((cx,cy,(a+b)/2,bg,mass,bits))
    return [(int(round(u*W/w)),int(round(v*H/h)),int(round(d/scale)),color,pct,shape)for u,v,d,color,pct,shape in chosen]

class PiecePlayer:
    def __init__(self,choice):
        self.kind,self.arg=choice
        self.first_seen=None
        self.previous=[]
        self.last_valid=-90.
        self.last_hit=-90.
        self.guide=None
    def idle(self,reason):
        return _pc_action('skip',{},dict(skill=reason))
    def click(self,x,y,reason):
        return _pc_action('click',dict(x=int(x),y=int(y)),dict(skill=reason))
    def matching(self,items,w,h,t):
        np=_pc_np
        previous=self.previous
        self.previous=[(z,t)for z in items]
        if len(items)<2:return
        idx=0 if self.arg in ('left','right')else 1
        sign=1 if self.arg in ('left','top')else -1
        solids=[r for r in items if r[4]<.18]
        if len(solids)<2:return
        still=[r for r in solids if any(abs(r[0]-p[0])+abs(r[1]-p[1])<4 for p,_ in previous)]
        def side(p):return sign*p[idx]
        if self.guide is not None:
            still=[p for p in still if abs(p[0]-self.guide[0])+abs(p[1]-self.guide[1])<6]
        if not still:return self.idle('confirm-cue')if t-self.last_valid<1.3 else None
        goal=min(still,key=side)
        if self.guide is None and side(goal)>min(map(side,solids))+goal[2]:return
        self.guide=goal
        self.last_valid=t
        candidates=[]
        for p in solids:
            if p is goal or np.linalg.norm(p[3]-goal[3])>44:continue
            last=[(r,at)for r,at in previous if np.linalg.norm(p[3]-r[3])<46 and abs(p[2]-r[2])<.25*p[2]]
            if not last:continue
            r,at=min(last,key=lambda val:(val[0][0]-p[0])**2+(val[0][1]-p[1])**2)
            dx,dy=p[0]-r[0],p[1]-r[1]
            if not 0<t-at<=.7 or not 2<abs(dx)+abs(dy)<2.2*p[2]:continue
            x,y=int(p[0]+.20*dx/(t-at)),int(p[1]+.20*dy/(t-at))
            if 1<=x<w-1 and 1<=y<h-1:candidates.append((p[2],x,y))
        if candidates:
            _,x,y=max(candidates)
            self.last_hit=t
            return self.click(x,y,'match-moving')
        return self.idle('watch-cue')
    def step(self,obs):
        if (obs.program_left_s or 0)>.28:return None
        rgb=_pc_cv.imdecode(_pc_np.frombuffer(obs.image,_pc_np.uint8),1)
        h,w=rgb.shape[:2]
        items=_pc_shapes(rgb,.021)
        action=self.matching(items,w,h,obs.elapsed_s)
        if self.guide is not None and self.first_seen is None:self.first_seen=obs.elapsed_s
        if action is not None and self.first_seen is not None:
            if obs.elapsed_s-max(self.first_seen,self.last_hit)<5.:return action
        if obs.elapsed_s-self.last_valid>1.5:
            self.guide=None
            self.first_seen=None
        return None
