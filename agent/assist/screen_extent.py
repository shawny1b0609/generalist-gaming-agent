"""Detect page padding even when the canvas is flush with a page edge.
A candidate must leave a large, uniform band outside it. Coordinates stay
in the original observation space via the engine's box conversion.
"""
import numpy as np

def compact(frame,tolerance=18):
    w,h=frame.size
    k=max(2,round(max(w,h)/352))
    a=np.asarray(frame.reduce(k),dtype=np.int16)
    H,W=a.shape[:2]
    if min(H,W)<40:return
    # Candidate padding colour from the longest uniform edge. Ignore small
    # borders. At least a fifth of a dimension has to be outside the box.
    edges=[a[0],a[-1],a[:,0],a[:,-1]]
    samples=[edge[::3] for edge in edges]
    cases=[]
    for q in samples:
        mid=q[len(q)//2]
        flat=float((np.max(np.abs(q-mid),axis=1)<6).mean())
        if flat>=.985:cases.append((flat,mid))
    if not cases:return
    color=max(cases,key=lambda t:t[0])[1]
    d=np.max(np.abs(a-color),axis=2)
    rows=np.flatnonzero((d>tolerance).sum(1)>=2)
    cols=np.flatnonzero((d>tolerance).sum(0)>=2)
    if len(rows)<2 or len(cols)<2:return
    l,r=int(cols[0]),int(cols[-1])+1
    t,b=int(rows[0]),int(rows[-1])+1
    if (r-l)<.15*W or (b-t)<.15*H:return
    if max(l/W,t/H,1-r/W,1-b/H)<.195:return
    # Only white-ish, black-ish or very flat gutters, with no separated
    # status or active material outside. Persistent union handles new areas.
    off=(l*H+(W-r)*H)+(t+H-b)*(r-l)
    if off<.21*W*H:return
    d[t:b,l:r]=0
    if np.count_nonzero(d>9)>max(4,.002*off):return
    if np.count_nonzero(a[t:b,l:r].max(2)-a[t:b,l:r].min(2)>10)<4 and (b-t)<H*.2:return
    return l*w/W,t*h/H,r*w/W,b*h/H

def install(e,Base):
    lookup=e.content_box
    def measure(frame):
        normal=lookup(frame)
        if normal is not None:return normal
        return compact(frame,e.CROP_TOL)
    e.content_box=measure
    # Use the same visible part of the scene for motion estimation.
    # The movement of two small objects otherwise disappears in blank padding.
    import threading
    active=threading.local()
    small=e._small
    def reduced(img):
        box=getattr(active,'box',None)
        if box:
            w,h=img.size
            if (w,h)!=active.size:
                box=tuple(int(round(v*(w/active.size[0] if k%2==0 else h/active.size[1]))) for k,v in enumerate(box))
            img=img.crop(box)
        return small(img)
    e._small=reduced
    class Framed(Base):
        def _step(self,obs,tools):
            active.box=getattr(self,'fbox',None)
            active.size=getattr(self,'last_dims',(1600,1000))
            try:return super()._step(obs,tools)
            finally:active.box=None
        def _update_crop(self,frame,W,H):
            super()._update_crop(frame,W,H)
            self.last_dims=frame.size
            if self.fbox:
                self.reaction.stats['focus_box']=list(self.fbox)
    return Framed
