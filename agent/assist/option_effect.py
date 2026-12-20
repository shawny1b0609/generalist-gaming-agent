"""Reconsider an ordered set of actions after the marked control changes.
The controller sees candidate boxes and their order, not names or prices.
"""
import numpy as np
from .ui_actions import Commands,amounts,pick,wait
from .ui_regions import image

class Available:
    def __init__(self,im,plan):
        self.options=plan['options']
        self.shape=im.shape[:2]
        self.kind=plan['kind']
        self.mode=plan.get('policy','priority')
        self.high=None
        self.low=None
        self.previous=None
        self.since=None
        self.ready=0
        self.rank=0
        self.due=0
        self.samples=[]
        self.done=False
        self.active=False
        self.last_choice=None
        self.cooldown={}
    def step(self,obs):
        f=obs.frame
        if f<self.due:return wait()
        im=image(obs.image)
        if im.shape[:2]!=self.shape:return None
        if self.since is None:self.since=f
        # Only compare a control to its own past states and its peers.
        # A more vivid face often marks a newly affordable action.
        signals=np.array([a+.21*b for a,b in (amounts(im,q) for q in self.options)])
        if self.high is None:
            self.high=self.low=signals
            self.since=f
        self.high=np.maximum(self.high,signals)
        self.low=np.minimum(self.low,signals)
        spread=self.high-self.low
        contrast=signals-self.low
        enabled=np.where(spread>25,contrast>spread*.58,signals>np.min(self.low)+27)
        onset=enabled.copy()if self.previous is None else enabled & ~self.previous
        self.previous=enabled
        if self.last_choice is not None:
            i=self.last_choice
            if not enabled[i] and self.active and i==self.rank:
                self.samples.append(f-self.since)
                self.since=f
            if self.active and enabled[i]:
                self.cooldown[i]=f+24
            self.last_choice=None
        if self.rank and any(enabled[:self.rank]):
            self.rank=int(np.flatnonzero(enabled)[0])
            self.since=f
            self.samples=[]
        order=list(range(self.rank,len(signals)))
        # A temporarily disabled priority purchase may justify waiting to
        # accumulate funds. Learn that waiting time from observed cycles.
        if self.rank+1<len(signals) and not enabled[self.rank] and any(enabled[self.rank+1:]):
            window=max(120,np.median(self.samples[-4:])*1.65)if self.samples else 640
            if self.mode=='available':window=0
            if f-self.since<window:order=order[:1]
        can=[i for i in order if enabled[i] and (onset[i] or f>=self.cooldown.get(i,0))]
        if can:
            i=can[0]
            if i>self.rank and self.mode=='priority':
                self.rank=i
                self.samples=[]
                self.since=f
            self.active=True
        elif f>=self.ready and not enabled.any():
            # Initial styles can be equal even for working controls.
            # A bounded check also covers monochrome games.
            i=self.rank
            self.active=False
            self.ready=f+160
        else:
            self.due=f+8
            return wait('awaiting_option')
        self.last_choice=i
        self.due=f+10
        self.ready=max(self.ready,f+160)
        return pick(obs,self.options[i].mid,dict(skill='select',candidate=i,active=self.active,
                   rank=self.rank,enabled=enabled.astype(int).tolist(),choice=list(self.options[i].mid)),self.shape)
def operate(im,plan):
    if plan['kind']=='buy':return Available(im,plan)
    return Commands(im,plan)
