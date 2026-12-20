"""Model systematic aiming error with a small set of alternative hypotheses.

A target that disappears ceases to vote. Repeated exposure of a surviving
target redistributes effort to other parts of the same target and other
visible candidates. No score, memory of a title, or preferred screen region.
"""
import numpy as np
from .ring_scene import wrap
class Focus:
    def __init__(self):
        self.readings=[]
    def select(self,frame,position,width,votes):
        # The first choice is always the observed centre. Test both signs
        # of a possible error in targeting at scales set by object width.
        position=np.asarray(position)
        width=np.clip(np.asarray(width),.006,.064)
        offsets=np.array([0.,-.32,.32,-.64,.64,-1.15,1.15,-1.68,1.68])
        candidates=position[:,None]+offsets*width[:,None]
        if self.readings:
            recent=np.array(self.readings)
            dt=(frame-recent[:,0])/4.
            delta=wrap(candidates[:,:,None]-recent[:,1])
            dist=delta/np.maximum(width[:,None,None]*.33,.003)
            exposures=np.sum(np.exp(-.5*dist*dist)*np.exp(-np.maximum(dt,0.)/29.),axis=-1)
        else:exposures=np.zeros_like(candidates)
        score=(votes[:,None]+.04)/((1.+.65*exposures)*(1.+1.35*abs(offsets)[None,:]))
        pick,offset=np.unravel_index(np.argmax(score),score.shape)
        theta=float(wrap(candidates[pick,offset]))
        self.readings.append([frame,theta])
        self.readings=self.readings[-64:]
        return theta,dict(alternative=int(offset),observed=round(float(position[pick]),4),
                          typical_width=round(float(width[pick]),4))
