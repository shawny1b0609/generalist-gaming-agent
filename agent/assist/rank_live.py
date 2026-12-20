"""Score the legal steering options with a reusable action critic.
The comparison includes every possible control state. The output is
masked to permissions from the game brief. Diagnostic path for live play.
"""
import numpy as np
import torch
from .travel_with_response import WithResponse
from .steering_live import fields,hazard_control
from .steering_core import key_options
from .move_legal import directions
from .route_candidates import build

class Rank(WithResponse):
    def __init__(self,book,model,guard=False):
        super().__init__(book,'learned')
        self.model=model
        self.guard=guard
        self.keys=key_options('cpu')
        assert np.array_equal(directions,self.keys.numpy())
        self.note={}
    @torch.inference_mode()
    def grade(self,s):
        self.note={}
        if s['target'] is None or 'physical_params'not in s:
            return super().grade(s)
        args=fields(s)
        if args[5][0,1]<=0.:return super().grade(s)
        x,z=build(*args,self.keys)
        logits,_=self.model.scores(x,z)
        values=logits[0].cpu().numpy()[self.options]
        if not np.isfinite(values).all():return super().grade(s)
        prior=z[0,:,32].cpu().numpy()[self.options]
        base=int(np.argmax(prior))
        orig=int(np.argmax(values))
        penalty=hazard_control(s,self.options)if self.guard else np.zeros(len(values))
        i=int(np.argmax(values-penalty))
        chosen=int(self.options[i])
        self.note=dict(learned=1,changed=bool(base!=i),guarded=bool(i!=orig),
             choice=chosen,calculated=int(self.options[base]),risk=round(float(penalty[i]),4),
             bias=round(float(prior[i]),3),params=s['physical_params'].round(5).tolist())
        return chosen

def enable(agent,path):
    from .route_candidates import restore
    from .patch_centres import Restore
    from .coast_tracks import install as follow
    policy=Rank(agent.book,restore(path))
    agent.view.recover=Restore(agent.view.roles,priority=True,fast=True)
    follow(agent,group=True)
    agent.policy=policy
