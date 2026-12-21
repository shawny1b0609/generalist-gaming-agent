"""Produce a fresh press even when that same physical key is held.
Use for an explicit discrete action. Do not alter continuous movement.
"""
from gga.protocol import Action

def still_down(obs,key):
    k=key.lower()
    if any(str(i).lower()==k for i in (obs.held or {}).get('keys',())):return True
    grid=obs.info.get('grid_frames',4)
    landing=obs.frame+grid
    for row in obs.program or ():
        if row['start_frame']>=landing:continue
        if row['end_frame']>=landing and any(str(i).lower()==k for i in row.get('keys',())):return True
    return False

def fresh(obs,key,meta,force=False):
    need=bool(force or still_down(obs,key))
    states=[([],1),([key],2),([],1)] if need else [([key],2),([],2)]
    return Action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_frames=n)
                                         for keys,n in states]),meta=dict(meta,release_first=need))

class Confirm:
    """Wait for the new input to land. Retry a persistent start message
    at most twice, only when the caller confirms that the prompt remains."""
    def __init__(self):
        self.clear()
    def clear(self):
        self.ready=None;self.since=None;self.key=None;self.count=0
    def begin(self,obs,key,details):
        self.key=key
        self.since=obs.frame
        self.ready=None
        self.count+=1
        return fresh(obs,key,dict(details,attempt=self.count),self.count>1)
    def inspect(self,obs,same_message,details):
        if self.key is None:return
        if not same_message:
            self.clear();return
        if self.ready is None:
            starts=[row['end_frame'] for row in obs.program or [] if self.key in row.get('keys',()) and row['end_frame']-row['start_frame']<10]
            self.ready=max([obs.frame]+starts)+int(.77*obs.info.get('fps',20))
        if obs.frame<self.ready:return Action('skip',meta=dict(skill='await_press'))
        if self.count>=3:return False
        return self.begin(obs,self.key,details)
