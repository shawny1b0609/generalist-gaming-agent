"""Bind a learned direction policy to the actor's current observations.
Candidates are filtered with the game's key permissions before choosing one.
No runtime environment, emulator or score access.
"""
import numpy as np
from .travel_with_response import WithResponse
from .move_legal import directions
from .control_law import integrate
from .piece_motion import norm

def fields(s,limit=8):
    import torch
    me=s['avatar']
    v=s['committed']
    loc=me[:2]+v
    span=s['range']
    to=s['target']
    ts=s['threats']
    flow=s['flow']
    z=np.zeros((limit,5),np.float32)
    mask=np.zeros((limit,1),bool)
    if len(ts):
        delta=ts[:,:2]+flow-loc
        dv=flow-v
        dt=np.clip(-(delta*dv).sum(-1)/(.000001+(dv**2).sum(-1)),0.,4.)
        cost=norm(delta+dv*dt[:,None])+.011*dt+.17*norm(delta)-ts[:,2]
        idx=np.argsort(cost)[:limit]
        z[:len(idx),:2]=ts[idx,:2]+flow[idx]
        z[:len(idx),2:4]=flow[idx]
        z[:len(idx),4]=ts[idx,2]
        mask[:len(idx)]=True
    raw=[loc,span,me[2:3],v,s['current'],s['physical_params'],to[:2],to[2:3],
         z[:,:2],z[:,2:4],z[:,4:5]]
    args=[torch.from_numpy(np.asarray(q,dtype=np.float32)[None])for q in raw]
    return (*args,torch.from_numpy(mask[None]))

def features(s,limit=8):
    from .steering_core import encode
    return encode(*fields(s,limit))

def hazard_control(s,options):
    """Which keys would immediately cross a visible hazard?"""
    hazards=s['threats']
    penalty=np.zeros(len(options))
    if not len(hazards):return penalty
    me=s['avatar']
    v=s['committed']
    loc=me[:2]+v
    flow=s['flow']
    vel=integrate(s['physical_params'],v,s['current'],directions[options])
    delta=loc-hazards[:,:2]-flow
    dv=vel[:,None,:]-flow[None,:,:]
    dt=np.clip(-(delta*dv).sum(-1)/(.0000001+(dv*dv).sum(-1)),0.,1.)
    gap=norm(delta+dv*dt[:,:,None])-me[2]-hazards[:,2]
    end=norm(delta+dv)-me[2]-hazards[:,2]
    danger=np.maximum(0.,.006-gap)+.55*np.maximum(0.,.011-end)
    return danger.sum(-1)*440.

class Touch(WithResponse):
    def __init__(self,book,model,guard=False):
        super().__init__(book,'learned')
        self.model=model
        self.guard=guard
        self.note={}
    def grade(self,s):
        if s['target'] is None or 'physical_params' not in s:
            return super().grade(s)
        import torch
        with torch.inference_mode():
            y,_=self.model(*features(s))
            logits=y[0].cpu().numpy()[self.options]
        if not np.isfinite(logits).all():return super().grade(s)
        orig=int(logits.argmax())
        overlap=hazard_control(s,self.options)if self.guard else np.zeros(len(self.options))
        idx=int((logits-overlap).argmax())
        chosen=int(self.options[idx])
        self.note=dict(learned=1,changed=orig!=idx,risk=round(float(overlap[idx]),3),
                       params=s['physical_params'].round(5).tolist())
        return chosen
