"""A conservative reachability check for a one-input response.
Update visual identities and include uncertainty from curved motion.
"""
import numpy as np
from .motion_signals import Alert,action,poll

class Window(Alert):
    def __init__(self,trigger,hue,look=2.4):
        super().__init__(trigger,hue,look)
        self.ready=None
        self.unknown=0
        self.probes=0
        self.locked=0
    def decide(self,f,v,t,frame):
        if not len(f):return -1.,False,None
        actor=(f[:,3]<.5)&(f[:,5]>.43)
        if not actor.any():return -1.,False,None
        speed=np.linalg.norm(v,axis=1)
        sharp=(speed>.009)&(speed<.17)
        recurring=f[:,5]**2*(f[:,2]**.47)
        if self.ready is not None:
            d=abs(f[:,4]-self.ready[4])
            color=np.minimum(d,180-d)
            identity=np.exp(-color/22.-3.*np.abs(np.log(f[:,2]/self.ready[2])))
            recurring=recurring*(1.+identity*3.)
        score=recurring*(1.+2.*sharp+.05*np.minimum(t,6))
        i=int(np.argmax(np.where(actor,score,-1.)))
        if not sharp[i]and self.ready is None:return -1.,False,None
        if sharp[i]and t[i]>=2:
            self.ready=f[i]
            self.locked+=1
        mask=f[:,3]>.5
        if not mask.any():return -1.,False,i
        other=f[mask]
        base=other[:,:2]-f[i,:2]
        dist=np.linalg.norm(base,axis=1)
        velocity=v[mask]-v[i]
        change=np.linalg.norm(velocity,axis=1)
        closing=-(base*velocity).sum(1)/np.maximum(.0001,dist)
        radii=other[:,2]+f[i,2]
        # Slow bend uncertainty is proportional to the distance travelled.
        max_speed=np.minimum(.2,speed[i]+speed[mask])
        travel=max_speed*self.look
        possible=travel+radii-dist
        linear=np.linalg.norm(base+velocity*np.clip((closing*dist)/np.maximum(.0001,change**2),.8,self.look)[:,None],axis=1)
        weak=(closing>-.1*max_speed)&(linear<radii+travel*.71)
        pressing=weak & (possible>=0.) & (change>.005)
        first_close=(t[mask]==1)&(dist<radii*2.55)
        danger=pressing|first_close
        return float((possible/np.maximum(radii,.004)).max()),bool(np.any(danger)),i
    def step(self,obs):
        if self.started is None:self.started=obs.frame
        f=poll(obs.image,self.hue)
        if f is None or len(f)>90:return None
        v,age=self.motion(obs.frame,f)
        strength,react,me=self.decide(f,v,age,obs.frame)
        count=int(f[:,3].sum())
        self.managed+=int(me is not None)
        self.missing=self.missing+1 if me is None else 0
        moving=me is not None and np.linalg.norm(v[me])>.006
        self.unknown=0 if count or moving else self.unknown+1
        if self.missing>68 or self.probes>=4:return None
        probe=self.unknown>=7 and obs.frame-self.tap>=42
        if count or moving:self.probes=0
        act=bool(probe or (react and obs.frame-self.tap>=12))
        if act:
            self.tap=obs.frame
            self.actions+=1
            self.probes+=int(probe)
        info=dict(skill='check'if probe else 'evade',ready=me is not None,near=round(strength,3),sent=self.actions,
                  hazards=count,me=f[me,:3].round(4).tolist()if me is not None else None)
        return action(obs,self.trigger,act,info)
