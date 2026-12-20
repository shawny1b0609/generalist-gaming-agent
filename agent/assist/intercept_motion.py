"""Screen-space interception. Compare click-at-centre with a travelling shot.
All positions, velocities and object sizes are in the detected game viewport.
"""
import numpy as np
from .impact_points import Field,foreground,features,Track

def meet(x,v,barrel,speed,lag):
    # closest positive intersection of a moving point and an expanding circle
    r=x+v*lag-barrel
    p=np.dot(v,v)-speed*speed
    q=np.dot(r,v)
    c=np.dot(r,r)
    disc=q*q-p*c
    t=c/(np.sqrt(max(0,disc))-q) if disc>0 and np.sqrt(disc)>q+.01 else 2.4
    return lag+min(2.4,t)

class Follow:
    def __init__(self,mode):
        self.mode=mode
        self.simple=Field(('intercept',''),'simple')
        self.track=Track()
        self.anchor=None
        self.frames=0
    def fire(self,obs):
        if self.mode=='base':
            result=self.simple.aim(obs)
            if result is None:return
            (x,y),meta=result
            return x*obs.info['width'],y*obs.info['height'],meta
        self.located=False
        scene=foreground(obs.image)
        if scene is None:return
        f,b=scene
        parts=features(f,b,'')
        if parts is None:return
        unit=min(b[2:4])
        z,m,c=parts
        # Is a large object actually visible at the apparent centre?
        central=np.linalg.norm(f[:,:2]-c,axis=1)<.02*unit
        size=np.sqrt(f[:,2]*f[:,3])
        if not np.any(central&(size>unit*.10)):return
        radius=max(size[central])*.5
        v,age=self.track.move(obs.frame,z,unit)
        off=z[:,:2]-c
        gap=np.linalg.norm(off,axis=1)
        speed=np.linalg.norm(v,axis=1)
        closing=-np.sum(off*v,1)/np.maximum(1,gap)
        self.frames+=1
        # Tangential motion by a non-round object near the defended centre
        # indicates a moving source. Use its position at firing time.
        candidates=(age>=2)&(gap<radius*2.3)&(gap>radius)&(speed>.043*unit)&(np.abs(closing)<.45*speed)
        candidates&=(z[:,9]<.69)
        lag=.20
        origin=c
        moving=bool(candidates.any())
        self.located=moving
        if moving:
            j=int(np.argmax(speed*candidates))
            origin=z[j,:2]+lag*v[j]
        incoming=(age>=2)&(closing>unit*.011)&(gap>radius*.96)&~candidates
        incoming&=(m>.29)&(z[:,9]>.52)
        if not incoming.any():return
        guarded=self.mode in ('guard','clear','sweep','quiet','precise')
        if guarded and not moving:return
        results=[]
        for i in np.where(incoming)[0]:
            x=z[i,:2]
            rate=.355*unit
            dt=meet(x,v[i],origin,rate,lag)
            deadline=(gap[i]-radius)/max(closing[i],1)
            guess=x+v[i]*dt
            risk=deadline+.30*dt+.25/max(m[i],.1)
            if deadline<dt-.18:risk+=5
            if np.linalg.norm(guess-c)<radius*.9:risk+=6
            if self.mode in ('direct','clear'):guess=x
            # The shot keeps travelling past the clicked point. Test its full
            # forward ray against the protected object, not just the cursor.
            if guarded:
                direction=guess-origin
                along=max(0.,np.dot(c-origin,direction)/max(np.dot(direction,direction),1.))
                clearance=np.linalg.norm(origin+direction*along-c)
                if clearance<radius*1.16:continue
                if self.mode in ('sweep','precise'):
                    # The observation may arrive after the next decision point.
                    # Consider the delayed launch positions along the measured
                    # orbit. A shot is safe only if the whole sector is clear.
                    delta=off[j]
                    omega=(delta[0]*v[j,1]-delta[1]*v[j,0])/max(1,gap[j]**2)
                    safe=True
                    for delay in (.16,.30,.45):
                        angle=omega*delay
                        rot=np.array([delta[0]*np.cos(angle)-delta[1]*np.sin(angle),
                                      delta[0]*np.sin(angle)+delta[1]*np.cos(angle)])
                        w=guess-(c+rot)
                        proj=max(0.,-np.dot(rot,w)/max(np.dot(w,w),1.))
                        if np.linalg.norm(rot+w*proj)<radius*1.10:
                            safe=False
                            break
                    if not safe:continue
            results.append((risk,int(i),guess,dt,deadline))
        if not results:return
        _,i,target,dt,end=min(results,key=lambda r:r[0])
        click=(np.clip(target,np.zeros(2),b[2:4]-1)+b[:2])/b[4:6]
        point=lambda x:[int(round(a))for a in (x+b[:2])*2]
        return click[0]*obs.info['width'],click[1]*obs.info['height'],dict(
            targets=len(results),track=int(age[i]),shot_from=point(origin),object_at=point(z[i,:2]),
            moving=moving,flight=round(float(dt-lag),3),deadline=round(float(end),3))
