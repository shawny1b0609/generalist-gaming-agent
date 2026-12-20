"""Bind an area-effect action to a legal charge gesture when described.
A short visual search allows opening the field. Hand back a missing target
rather than repeating on an unknown screen.
"""
from .impact_points import intent
from .approach_window import Window
from gga.protocol import Action

def area_needed(book,info):
    if not book:return
    q=intent(book,info)
    return q if q and q[0]=='area' else None

class Burst:
    def __init__(self,book,setting,stats):
        self.plan=Window(book,setting,'late')
        self.book=book
        self.tries=0
        self.unguided=0
        self.stats=stats
    def step(self,obs):
        action=self.plan.step(obs)
        if action is not None:
            self.tries=0
            self.stats['cycles']=self.plan.n
            if action.meta.get('attack'):self.stats['steering']=1+self.stats.get('steering',0)
            return action
        self.tries+=1
        self.unguided+=1
        if self.tries>28 or self.unguided>170:return
        if (self.tries%12==3 and not (self.book.begin or self.book.retry)
            and self.book.pointer_permission(1)):
            return Action('click',dict(x=obs.info['width']//2,y=obs.info['height']//2),meta=dict(skill='opening_probe'))
        return Action('skip',{},meta=dict(skill='seek'))
