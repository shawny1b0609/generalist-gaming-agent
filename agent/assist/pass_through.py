"""Do not miss a contact just because the two silhouettes overlapped.
Use a recent segment between two observable appearances of the same player.
"""
import numpy as np
from .piece_motion import Relation,norm
from .responsive_travel import Renew

def crossed(a,b,q):
    v=b-a
    frac=np.clip(np.sum((q-a)*v)/max(1e-7,np.sum(v*v)),0,1)
    return norm(a+frac*v-q)

class Crossing(Relation):
    def __init__(self,*args):
        super().__init__(*args)
        self.visible=-1
        self.where=None
        self.transitions=0
    def view(self,obs):
        carrying=self.carry
        before=self.home
        prev=self.where
        dt=obs.frame-self.visible
        z=super().view(obs)
        if z is None:return z
        p=z['avatar']
        if carrying and self.carry and before is not None and prev is not None and 0<dt<=32:
            near=before[2]+max(prev[2],p[2])
            reach=norm(p[:2]-prev[:2])<.128*max(1,dt/4)
            if reach and crossed(prev[:2],p[:2],before[:2])<near+.012 and self.old_goal is not None:
                self.carry=False
                self.last_switch=obs.frame
                self.transitions+=1
                z.update(role='collect',target=self.old_goal[:3])
        self.where=p
        self.visible=obs.frame
        return z

class ContactAware(Renew):
    def __init__(self,book,roles,mode):
        super().__init__(book,roles,mode)
        self.view=Crossing(book,roles)
    def step(self,obs):
        result=super().step(obs)
        if result:result.meta['crossings']=self.view.transitions
        return result
