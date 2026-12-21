"""Estimate the pointer action that would have zero strength. In a scaled
viewport, it can differ from the piece center by an amount proportional to
its distance from screen center. Fit both terms on actual movements."""
import math,numpy as np

class Fit:
    def __init__(self):
        self.observed=[]
        self.prediction=None
    def update(self,body,drag,actual,shape,sign):
        norm=math.hypot(*actual)
        if norm<.65*body[2] or not sign:return
        m=np.stack([np.array(drag)*sign,np.array(body[:2])-shape],axis=1)
        target=np.array(actual)/math.sqrt(norm)
        if self.prediction is not None:
            err=np.linalg.norm(m@self.prediction-target)
            if err>.30*np.linalg.norm(target)+.85:return
        self.observed=(self.observed+[(m,target)])[-30:]
        if len(self.observed)<2:return
        a=np.concatenate([i[0] for i in self.observed]);b=np.concatenate([i[1] for i in self.observed])
        # A narrow range of inputs cannot distinguish scale from offset.
        if np.linalg.cond(a)>38:return
        pars=np.linalg.lstsq(a,b,rcond=None)[0]
        if pars[0]<=0 or abs(pars[1])>.18*pars[0]:return
        if np.linalg.norm(a@pars-b)>.2*np.linalg.norm(b):return
        self.prediction=pars
    def aim(self,body,goal,shape,sign):
        if self.prediction is None or not sign:return
        a,b=self.prediction
        d=np.subtract(goal,body[:2])
        z=d/math.sqrt(max(1.,np.linalg.norm(d)))
        predicted=sign*(z-b*np.subtract(body[:2],shape))/a
        if np.linalg.norm(predicted)>body[2]*18:return
        return tuple(int(round(x))for x in predicted)
