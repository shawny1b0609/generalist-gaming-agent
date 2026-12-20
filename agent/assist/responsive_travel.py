"""When the current command has no effect along an axis, create a fresh
key-down edge. The risk planner still decides whether to request it again."""
from .piece_policy import PiecePolicy
from .move_legal import directions,build,Action
import numpy as np

class Renew(PiecePolicy):
    def __init__(self,*args):
        super().__init__(*args)
        self.anchor=None
        self.turn=None
        self.last=None
        self.count=np.zeros(2,int)
    def step(self,obs):
        prev=self.view.prev
        result=super().step(obs)
        now=self.view.prev
        if not result or prev is None or now is None or self.last is None:
            self.last=self.view.prekey
            return result
        moving=np.abs(now[:2]-prev[:2])>.002
        held=self.last
        self.last=self.view.prekey
        self.count=np.where((held!=0)&(~moving)&(self.last==held),self.count+1,0)
        if self.book.pointer or not (self.count>=3).any():return result
        key=directions[result.meta['key']].astype(int)
        change=(self.count>=3)&(key==held)
        if not change.any():return result
        self.count[change]=0
        key[change]=0
        index=int(key[0]*3+key[1]+4)
        if index not in self.policy.options:return result
        op=build(self.book,obs.info,key.tolist(),np.zeros((2,2)),[False,False])
        return Action('sequence',op,meta=dict(result.meta,key=index,renewed=True))
