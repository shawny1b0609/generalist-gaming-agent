"""Plan on relative directions and arrival times computed from visible objects."""
from .circular_action import send,Action
from .ring_scene import observe,wrap
from .ring_control import avatar
from .arrival_model import Approach,plan
import numpy as np

class Route:
    def __init__(self,link,kind):
        self.link=link
        self.kind=kind
        self.tracker=Approach()
        self.previous=None
        self.body=None
        self.speed=.025
        self.sign=0
        self.last_key=0
        self.last_input=-150
        self.gap=0
        self.quiet=0
        self.ready=False
        self.calibration=0
    def step(self,obs):
        f=obs.frame
        dt=(f-self.previous)/4. if self.previous is not None else 1.
        self.previous=f
        rows,center=observe(obs.image)
        reverse=self.link[0]=='reverse'
        ix=avatar(rows,self.body,None if self.body is None else self.body[1])
        if ix is None:
            self.gap+=1
            if self.gap>4:
                self.body=None
                self.tracker=Approach()
                self.sign=0
            if reverse and self.gap>4 and f-self.last_input>=25:
                self.last_input=f
                return send(self.link,obs,1,dict(skill='begin'))
            return Action('skip',{},meta=dict(skill='locate'))
        self.ready=True
        hero=rows[ix]
        if self.body is not None and not self.gap and dt<=3:
            rate=wrap(hero[0]-self.body[0])/dt
            if abs(rate)>.003 and abs(rate)<.135:
                self.sign=1 if rate>0 else -1
                self.speed=float(.23*self.speed+.77*abs(rate))
                self.quiet=0
            else:self.quiet+=1
        self.body=hero
        self.gap=0
        ok=((rows[:,5]>.29)|(rows[:,2]>.075))&(rows[:,2]<.48)&(rows[:,3]<.45)&(rows[:,1]>.12)
        ok[ix]=False
        hazards=self.tracker.forecast(f,rows[ok])
        if reverse and (not self.sign or self.quiet>=3):
            press=int(f-self.last_input>=20)
            if press:self.last_input=f
            return send(self.link,obs,press,dict(skill='launch',activate=press))
        if not reverse and not self.sign and not len(hazards) and self.calibration<1:
            self.calibration+=1
            self.last_key=1
            return send(self.link,obs,1,dict(skill='measure'))
        recent=f-self.last_input<=4
        pending=(-self.sign if recent else self.sign)if reverse else self.last_key
        choices=[pending,-pending] if reverse else [0,-1,1]
        q=plan(hero,self.speed,pending,hazards,choices,self.kind)
        q[0]+=.001
        act=int(q.argmax())
        key=act if reverse else choices[act]
        if reverse and recent:key=0
        if key:self.last_input=f
        self.last_key=int(key)
        m=dict(skill='route',pos=round(float(hero[0]),3),rate=round(self.speed,3),motion=int(pending),
                count=len(hazards),choice=key,price=[round(float(-s),3)for s in q])
        return send(self.link,obs,key,m)
