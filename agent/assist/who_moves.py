"""Identify a candidate by measuring how its motion follows the keys.
The first numbered card defines the available hypotheses. A single moving
sprite or a stationary HUD is insufficient evidence of agency.
"""
import numpy as np
from .scene_parts import parts,distance,rectangle
from .side_response import inputs
from gga.protocol import Action

# The net command and its first moment are both zero on each axis.
# An ideal non-inertial or frictionless body will finish near its start.
CROSS=((1,0),(-1,0),(-1,0),(1,0),(0,1),(0,-1),(0,-1),(0,1),(0,0),(0,0))

WIDE=((1,0),)*2+((-1,0),)*4+((1,0),)*2+((0,1),(0,-1),(0,-1),(0,1),(0,0),(0,0))

def send(axes,k,pattern=CROSS):
    x,y=pattern[k]
    keys=[axes[i*2+int(v>0)]for i,v in enumerate([x,y]) if v]
    m=dict(skill='identify_control',pulse=k)
    if not keys:return Action('skip',meta=m)
    return Action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_frames=4),
                      dict(keys=[],buttons=[],duration_frames=0)]),meta=m)

def exposure(program,frame,axes):
    return np.array([inputs(program,frame,a).mean() for a in (axes[:2],axes[2:])])

def catalogue(x):
    # Use only commands accepted by the environment, including decisions
    # spent waiting for the last issued key. Units are one decision period.
    rho=np.array([0.,.35,.7,.88,.97])[:,None].repeat(3,1).reshape(-1,1)
    lag=np.tile([0.,.31,.58],5)[:,None]
    speed=np.zeros((len(lag),2))
    last=np.zeros(2)
    values=[]
    for u in x:
        speed=speed*rho+(1.-lag)*u+lag*last
        last=u
        values.append(speed)
    return np.stack(values,1)

def compare(u,xy,size):
    # For every candidate, compare a constant unknown drift to an object
    # which responds to the presses. Center each axis to remove the drift.
    y=np.diff(xy,axis=0)
    ok=np.isfinite(y).all(2)
    k=ok.sum(0)[:,None]
    y=np.nan_to_num(y)
    mean=(y*ok[:,:,None]).sum(0)/k.clip(1)
    y=(y-mean)*ok[:,:,None]
    total=np.square(y).sum((0,2))
    w=catalogue(u)
    per_axis=np.einsum('mti,tn->mni',w,ok)
    energy=np.einsum('mti,tn->mn',w*w,ok)-(per_axis*per_axis).sum(-1)/k[:,0].clip(1)
    fit=np.einsum('mti,tni->mn',w,y)
    scores=np.maximum(fit,0.)**2/(energy.clip(1.e-6)*total.clip(1.))
    valid=(k[:,0]>=6)&(total/k[:,0].clip(1)>max(1.25,.004*size)**2)
    scores[:,~valid]=0.
    best=scores.max(0)
    return best,k[:,0],np.argmax(scores,0)

class Witness:
    def __init__(self,axes,pic,items):
        self.axes=axes
        self.area=rectangle(pic)
        l,t,r,b=self.area
        self.unit=float(min(b-t,r-l))
        self.proto=np.asarray([row['feature']for row in items],np.float32)
        self.anchor=np.asarray([row['box'][:2]for row in items],np.float32)
        n=len(items)
        self.last=self.anchor.copy()
        self.radius=np.full(n,.156)
        self.history=[]
        self.exposures=[]
        self.stamps=[]

    def observe(self,pic,o):
        pos=self.anchor.copy() if not self.history else self.match(pic)
        self.history.append(pos)
        self.exposures.append(exposure(o.program,o.frame,self.axes))
        self.stamps.append(o.frame)

    def match(self,pic):
        b,z=parts(pic,self.area)
        pos=np.full_like(self.anchor,np.nan)
        if len(b):
            ds=distance(self.proto,z)
            gap=np.linalg.norm(self.last[:,None,:]-b[None,:,:2],axis=2)/self.unit
            merit=np.where(gap<=self.radius[:,None],ds+4.*gap,1.e4)
            j=merit.argmin(1)
            present=(merit.min(1)<2.1)&(ds[np.arange(len(j)),j]<1.64)
            pos[present]=b[j[present],:2]
            self.last[present]=pos[present]
        self.radius=np.where(np.isfinite(pos[:,0]),.156,np.minimum(.48,self.radius+.115))
        return pos

    def result(self):
        if len(self.stamps)<8:return {}
        pos=np.stack(self.history)
        commands=np.stack(self.exposures[:-1])
        gaps=np.diff(self.stamps)!=4
        pos[1:][gaps]=np.nan
        # Require at least one change of direction in the actual commands.
        axes=np.flatnonzero((commands.max(0)>.4)&(commands.min(0)<-.4))
        if not len(axes):return {}
        scores,used,ids=compare(commands,pos,self.unit)
        ranking=np.argsort(-scores)
        i=ranking[0]
        strength=float(scores[i])
        alt=float(scores[ranking[1]])if len(scores)>1 else 0.
        sure=strength>=.69 and strength-alt>.16
        return dict(player=int(i+1) if sure else 0,best=int(i+1),q=round(strength,3),
                    other=round(alt,3),n=int(used[i]),model=int(ids[i]))
