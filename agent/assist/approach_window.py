"""Time an area ability while keeping the pointer away from visible hazards.
Common controls for charge/release mechanics. All distances are normalised to
the visible play area. No game name, numerical score, or fixed screen region.
"""
import numpy as np
from .impact_density import Gather
from .student import sequence,Action

class Window(Gather):
    def __init__(self,book,setting,mode):
        super().__init__(book,setting,mode)
        self.fire=None
        self.choose=None
        self.total_hi=0
    def safe(self,obs):
        loc,vel,box,unit=self.measure
        span=box[2:4]/unit
        yy,xx=np.mgrid[.15:.86:8j,.13:.88:8j]
        xy=np.stack([xx,yy],axis=-1).reshape(-1,2)*span
        mid=span*.5
        if self.choose is not None:xy=np.vstack([xy,self.choose])
        # Minimise proximity to the nearest enemies and their short-term paths.
        risk=0.
        for dt in [0.,.18,.38]:
            dif=xy[:,None]-(loc+vel*dt)[None]
            d2=np.sum(dif*dif,axis=2)
            risk=risk+np.exp(-d2/.032).sum(axis=1)
        cost=risk+.38*np.linalg.norm(xy-mid,axis=1)
        if self.choose is not None:
            cost+=.36*np.linalg.norm(xy-self.choose,axis=1)
            cost[-1]-=.18
        self.choose=xy[int(cost.argmin())]
        return ((self.choose*unit+box[:2])/box[4:6]*[obs.info['width'],obs.info['height']]).round().astype(int).tolist()
    def step(self,obs):
        t=obs.frame
        aim=self.focus(obs)
        down='left' in (obs.held.get('buttons') or [])
        if self.last is None or t-self.last>30:
            self.arm=self.wait=self.fire=self.choose=None
            self.events.clear()
            self.total_hi=0
        if aim is None:
            if down:return Action('sequence',sequence(self.book.active,[4]*4,[0]*4,None,obs.info),meta=dict(skill='uncover'))
            return None
        self.last=t
        point,quality,total=aim
        refuge=self.safe(obs)
        self.total_hi=max(self.total_hi,total)
        self.events.append((t,total,quality))
        if self.wait is None:self.wait=t
        delay=t-self.wait
        peak=max(a[2]for a in self.events)
        if self.arm is None and self.fire is None:
            # Early shots compare chasing each small group against waiting for density.
            early=self.mode in ('rapid','rush')
            if (delay>= (16 if early else 160) and quality>.6*peak) or delay>=260:
                self.arm=t
        if self.arm is not None:
            if not down:self.arm=t
            age=t-self.arm
            if (age>=24 and quality>=.58*peak) or age>=40:
                self.fire=t
                self.arm=None
                self.events.clear()
                self.n+=1
        pressed=self.arm is not None
        if self.fire is not None and t-self.fire>=24:
            self.fire=None
            self.wait=t
        if self.fire is not None:
            # Compare steering right at release and just before the effect lands.
            delay=8 if self.mode in ('rush','late') else 0
            attack=t-self.fire>=delay
        else:
            attack=pressed and t-self.arm>=20 and self.mode in ('rapid','early')
        if not attack:point=refuge
        params=sequence(self.book.active,[4]*4,[int(pressed)]*4,point,obs.info)
        if pressed:params['steps'][0]['duration_frames']=12
        return Action('sequence',params,meta=dict(skill='window',total=total,mass=round(quality,3),
            armed=pressed,cycles=self.n,point=point,attack=attack))
