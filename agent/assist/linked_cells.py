"""What did the previous press toggle? Measure the footprint before reusing it."""
import numpy as np
from .cell_actions import crops,click,wait

def flipped(g,i,diagonal):
    return (1<<i)+sum(1<<j for j in g.neighbors(i,diagonal))

def shortest(g,lights,diagonal=False):
    # On each row after the first, the unresolved lights immediately
    # above it dictate which switches are still worth considering.
    if not 3<=g.cols<=8 or g.rows>10:return
    w=g.cols;mask=(1<<w)-1
    patterns=[[]for _ in range(mask+1)]
    same=[]
    for c in range(mask+1):
        horizontal=((c>>1)^(c<<1))&mask
        patterns[horizontal if diagonal else c].append(c)
        same.append(c if diagonal else c^horizontal)
    best=None
    def complete(y,state,toggles,presses):
        nonlocal best
        if best is not None and presses>=best[0]:return
        if y==g.rows:
            if not state:best=presses,toggles
            return
        options=range(mask+1)if not y else patterns[state&mask]
        for row in options:
            next_pressed=presses+row.bit_count()
            if best is not None and next_pressed>=best[0]:continue
            side=(((row>>1)^(row<<1))&mask)if diagonal else row
            after=(state>>w)if y else state
            after^=same[row]
            if y+1<g.rows:after^=side<<w
            complete(y+1,after,toggles|(row<<(y*w)),next_pressed)
    complete(0,lights,0,0)
    if best is not None:
        return [i for i in range(g.count)if best[1]>>i&1]

def two_states(parts):
    x=parts.mean((1,2))
    delta=np.linalg.norm(x[:,None]-x[None],axis=-1)
    i,j=np.unravel_index(np.argmax(delta),delta.shape)
    if delta[i,j]<36:return
    centers=x[[i,j]]
    for _ in range(2):
        d=np.linalg.norm(x[:,None]-centers,axis=-1)
        groups=d.argmin(1)
        centers=np.stack([x[groups==k].mean(0)for k in range(2)])
    if d.min(1).max()>max(24.,.34*delta[i,j]):return
    # A lit tile may glow on either a light or a dark backdrop.
    strength=centers.max(1)+.68*(centers.max(1)-centers.min(1))
    if abs(strength[0]-strength[1])<16:return
    return centers[np.argsort(strength)]

class Switches:
    def __init__(self):
        self.centers=None
        self.last=None;self.diagonal=False
        self.ready=False;self.count=0
        self.finished=False
    def step(self,o,im,g):
        if not 3<=g.cols<=8 or g.cols!=g.rows:return
        parts=crops(im,g,.29,14)
        if self.centers is None:
            self.centers=two_states(parts)
            if self.centers is None:return
        values=parts.mean((1,2))
        diff=np.linalg.norm(values[:,None]-self.centers,axis=-1)
        uncertain=diff.min(1)>max(25.,np.linalg.norm(self.centers[0]-self.centers[1])*.41)
        bits=sum(1<<int(i)for i in np.where(diff.argmin(1)==1)[0])
        if self.last is not None:
            before,i,t=self.last
            if o.frame-t<12:return wait('settle_press')
            expected=before^flipped(g,i,self.diagonal)
            if not expected:
                if bits==0 or uncertain.mean()>.23:
                    self.finished=True
                    return wait('end_switch')
            if uncertain.any() or before==bits:
                if o.frame-t<24:return wait('settle_press')
                return
            options=[diag for diag in (False,True) if (before^bits)==flipped(g,i,diag)]
            if len(options)!=1:return
            self.diagonal=options[0];self.ready=True;self.last=None
        if not bits:
            self.finished=True
            return wait('end_switch')
        if uncertain.any():return
        plan=shortest(g,bits,self.diagonal)
        if not plan and not self.ready:plan=shortest(g,bits,True)
        if not plan or self.count>g.count+2:return
        index=plan[0]
        self.last=bits,index,o.frame;self.count+=1
        return click(o,g.at(index),'switch',index=index,confirmed=self.ready,remaining=len(plan))
