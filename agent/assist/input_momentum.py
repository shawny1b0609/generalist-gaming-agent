"""Learn how much of the previous velocity is still present at a turn.
One sample is a full decision interval (four game frames). Inputs are
the keys actually held, not the keys most recently requested."""
from collections import deque
from statistics import median
import math

class Momentum:
    def __init__(self):
        self.gains=deque(maxlen=32)
        self.turns=deque(maxlen=24)
        self.begin()
    def begin(self):
        self.mark=None
        self.velocity=None
    @property
    def carry(self):
        if len(self.turns)<2:return None
        v=median(self.turns)
        if median(abs(k-v)for k in self.turns)>.13:return None
        return max(0.,min(.83,v))
    @property
    def speed(self):
        return median(self.gains) if len(self.gains)>=3 else None
    def update(self,frame,xy,held,unit=1.,interval=4):
        last=self.mark
        old_velocity=self.velocity
        self.mark=(frame,tuple(xy),tuple(held)) if xy is not None else None
        self.velocity=None
        if not (self.mark and last and frame-last[0]==interval):return
        v=tuple(a-b for a,b in zip(xy,last[1]))
        if math.hypot(*v)>.22*unit:return
        self.velocity=v
        ax,ay=last[2]
        if old_velocity is None:return
        speed=self.speed
        # During straight travel learn the distance per tick. No estimates
        # from a stall, an unobserved tick, or movement across the screen.
        if ax or ay:
            along=v[0]*ax+v[1]*ay
            behind=old_velocity[0]*ax+old_velocity[1]*ay
            if (.008*unit<along<.18*unit and abs(behind-along)<.2*along and
                abs(v[0]*ay-v[1]*ax)<.16*along):
                self.gains.append(along)
        if not speed:return
        desired=(ax*speed,ay*speed)
        x,y=old_velocity[0]-desired[0],old_velocity[1]-desired[1]
        mag=x*x+y*y
        if mag<(.82*speed)**2 or math.hypot(*old_velocity)<.34*speed:return
        a,b=v[0]-desired[0],v[1]-desired[1]
        retain=(x*a+y*b)/mag
        error=math.hypot(a-retain*x,b-retain*y)
        if -.18<=retain<.86 and error<.22*speed:
            self.turns.append(retain)
    def predict(self,axis,nominal=None,previous=None):
        speed=self.speed or nominal
        if not speed:return None
        u=self.carry or 0.
        old=previous if previous is not None else self.velocity
        if not old:u=0.
        return tuple((1.-u)*speed*c+u*z for c,z in zip(axis,old or (0.,0.)))
