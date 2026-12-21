"""Predict the frame a moving feature will cross a reference from recent observations.
Keep all commands inside one decision interval. Convert arrivals to input states,
including simultaneous keys. Do not use this for continuous steering.
"""
from collections import deque
import math
from gga.protocol import Action

def arrival(pos,reference,velocity):
    if abs(velocity)<.1:return None
    return (reference-pos)/velocity

class Path:
    def __init__(self,age=16):
        self.points=deque(maxlen=8)
        self.age=age
    def clear(self):self.points.clear()
    def add(self,frame,pos):
        p=self.points
        while p and (frame-p[0][0]>self.age or frame<=p[-1][0]):p.popleft()
        p.append((frame,pos))
        if len(p)<2:return None
        speed=(pos-p[-2][1])/(frame-p[-2][0])
        if abs(speed)<.2:return None
        v=speed
        for i in range(len(p)-2,-1,-1):
            dt=frame-p[i][0]
            s=(pos-p[i][1])/dt
            if speed*s<0 or abs(speed-s)>max(.9,.26*abs(speed)):break
            v=s
        return v

def closest(obs,eta,mode,advance=0,early=0.):
    grid=int(obs.info.get('grid_frames',4))
    if eta is None or not math.isfinite(eta):return None
    if mode=='now':return 0 if -early<=eta<grid else None
    d=eta-grid-advance
    if mode=='coarse':return 0 if -early<=d<grid/2 else None
    return int(max(0,math.floor(d+.5))) if -early<=d<grid-.5 else None

def keys_at(obs,events,meta):
    """Events are (start offset, duration, key). Zero means first eligible frame."""
    grid=int(obs.info.get('grid_frames',4))
    limit=int(obs.info.get('max_keys',8))
    rows=[set() for i in range(grid)]
    for start,n,key in events:
        assert isinstance(start,int) and 0<=start<grid and n>=1
        for i in range(start,min(grid,start+n)):
            if len(rows[i])<limit:rows[i].add(key)
    if not any(rows):return Action('skip',meta=meta)
    out=[]
    for keys in rows+[set()]:
        ks=sorted(keys)
        if out and out[-1]['keys']==ks:out[-1]['duration_frames']+=1
        else:out.append(dict(keys=ks,buttons=[],duration_frames=1))
    return Action('sequence',dict(steps=out),meta=meta)
