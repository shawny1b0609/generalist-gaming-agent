"""Score visible short paths. No fixed playfield size, preferred direction or game ID.
A path has two parts: the next command and a possible later correction.
"""
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=16)
def basis(schedule):
    moves=np.asarray(schedule,np.float32)
    extended=moves[(np.abs(moves).max(1)==1)|(np.abs(moves).max(1)==0)]
    t=np.array([1.25,1.5,1.75,2.,2.35,2.75,3.,3.5,4.,4.5,5.,5.5],np.float32)
    m=moves[:,None,:];k=extended[:,None,:]
    initial=np.sign(m)*np.minimum(abs(m),np.clip(t-1.,0.,1.)[:,None])
    later=k*np.clip(t-2.,0.,3.5)[:,None]
    return initial[:,None]+later[None,:],t

def path_score(head,objects,vec,goal,guidance=None):
    base,t=basis(tuple(tuple(row)for row in vec))
    rad=head[2:4]
    travel=head[4:6]
    origin=np.clip(head[:2]+travel*head[6:],rad,1.-rad)
    raw=origin+base*travel
    path=np.clip(raw,rad,1.-rad)
    cost=np.zeros(path.shape[:2],np.float32)
    if goal is None:
        edge=np.square(np.maximum(0.,.10-np.minimum(raw,1.-raw)))
        cost+=np.amax(edge.sum(-1),axis=2)*.64
        cost+=.06*np.square(path[:,:,-1]-.5).sum(-1)
        cost+=.005*np.abs(base[:,:,3]).sum(-1)
    else:
        axis,d=goal
        other=1-axis
        # Progress is measured along the desired axis in units of one
        # movement. Stay on the same path when there is no visible threat.
        progress=d*(.088*base[:,:,3,axis]+.046*base[:,:,-1,axis])
        lateral=.02*np.abs(base[:,:,3,other])+.007*np.abs(base[:,:,-1,other])
        edge=np.maximum(0.,.11-np.minimum(raw[:,:,-1,other],1.-raw[:,:,-1,other]))
        cost+=lateral+.52*edge-progress
    used=objects[:,6]>0.
    if used.any():
        selected=objects[used]
        # Discount stale far predictions. Small crossing speeds remain relevant
        # even though velocity is only a few percent of a view per decision.
        p,v,w=selected[:,:2],selected[:,4:6],selected[:,2:4]
        probs=selected[:,6]
        scale=w[:,None]+rad+.003+np.abs(v[:,None])*(.04*t[:,None]+.04)
        center=p[:,None]+v[:,None]*t[:,None]
        x=(path[:,:,None,:,0]-center[None,None,:,:,0])/scale[None,None,:,:,0]
        y=(path[:,:,None,:,1]-center[None,None,:,:,1])/scale[None,None,:,:,1]
        # Approximate a soft swept-box intersection and separation margin.
        radius=np.maximum(np.abs(x),np.abs(y))
        risk=np.maximum(0.,1.52-radius).clip(max=1.12)
        support=np.exp(-.31*(t-1.25))[None,None,None]*probs[None,None,:,None]
        weighted=risk*support
        cost+=2.4*weighted.max(-1).max(-1)+.54*weighted.max(-1).sum(-1)
    q=-cost.min(1)
    if guidance is not None:
        q+=guidance*.24
    return q
