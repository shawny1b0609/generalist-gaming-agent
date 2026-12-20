"""Learn when a pickup has come along for the ride.
Cue: an initially distinct pickup signal may merge with the controlled unit.
A contact alone is only tentative. After a demonstration the same visible
signal can confirm delivery or loss without an explicit game-over detector.
"""
import numpy as np,cv2
from .pass_through import Crossing
from .piece_motion import norm

class Payload:
    def __init__(self,roles):
        self.supported=all(k in roles for k in ('collect','self','drop'))
        self.positive=0;self.proved=False;self.outliers=0
        self.streak=0;self.prev=None
        if not self.supported:return
        self.p=np.array(roles['collect']['raw'][0][4:7],np.float32)
        self.s=np.array(roles['self']['raw'][0][4:7],np.float32)
        self.supported=norm(self.p-self.s)>90
        self.lower=None
        self.neg=0
    def trace(self,image,state):
        box=state['box'];center=np.rint(box[:2]+state['avatar'][:2]*state['unit']).astype(int)
        extent=round(max(4.,state['avatar'][2]*state['unit']))
        x,y=center
        im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        body=im[max(0,y-extent):y+extent,max(0,x-extent):x+extent]
        if not body.size:return None
        a=body.astype(np.float32)
        in_range=(norm(a-self.p)<min(88.,.53*norm(self.p-self.s)))
        hit=np.mean(in_range)
        return float(hit)
    def update(self,image,state,assumed):
        if not self.supported:return
        signal=self.trace(image,state)
        if signal is None:return
        if self.lower is None:
            self.lower=signal
            return
        if not assumed and self.positive<3:self.lower=min(self.lower,signal)
        strong=signal>=self.lower+.065
        if strong:
            self.streak+=1
            self.neg=0
            if assumed and self.streak>=2:self.positive+=1
        else:
            self.neg+=1;self.streak=0
        if self.positive>=2:self.proved=True
        if self.proved:
            if self.streak>=2:return True
            if self.neg>=2:return False
        return None

class Cargo(Crossing):
    def __init__(self,book,roles):
        super().__init__(book,roles)
        self.evidence=Payload(roles)
    def view(self,obs):
        before=self.prev
        state=super().view(obs)
        if state is None:return
        confirmed=self.evidence.update(obs.image,state,self.carry)
        if confirmed is not None and confirmed!=self.carry:
            self.carry=confirmed
            self.last_switch=obs.frame;self.transitions+=1
            if confirmed and self.home is not None:
                state.update(role='deliver',target=self.home[:3])
            elif not confirmed:
                state.update(role='collect' if self.old_goal is not None else 'none',
                             target=self.old_goal[:3]if self.old_goal is not None else None)
        return state
