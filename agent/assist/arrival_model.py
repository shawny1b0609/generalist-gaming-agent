"""A short-horizon model of apparent approach speed on cylindrical tracks.

Use consecutive detected components to infer how fast offset and distance change.
The predictor knows neither the game clock's score nor the state of the game.
"""
import numpy as np
from .ring_scene import wrap
from collections import deque

def radial(components):
    # The centroid of a curved thin bar lies well inside that bar. Convert
    # the centroid radius to a path radius only for arc-shaped objects.
    span=components[:,2]
    frac=np.sinc(np.clip(span,0.,.48))
    return components[:,1]/np.where(span>.09,frac,1.)

class Approach:
    def __init__(self):
        self.frames=deque(maxlen=7)
        self.growth=deque(maxlen=54)
    def forecast(self,frame,f):
        rad=radial(f)
        samples=[[]for _ in f]
        for when,data,r in self.frames:
            dt=(frame-when)/4
            if not (0<dt<=7 and len(data)and len(rad)):continue
            target=rad[:,None]
            shift=wrap(f[:,None,0]-data[None,:,0])
            scale=np.log(np.maximum(target,.02)/np.maximum(r[None,:],.02))
            shape=np.log((f[:,None,2]+.012)/(data[None,:,2]+.012))
            color=np.linalg.norm(f[:,None,8:11]-data[None,:,8:11],axis=-1)
            error=(shift/(.022+.013*dt))**2+(scale/(.09+.16*dt))**2+(shape/.37)**2+(color/82.)**2
            ix=error.argmin(1)
            for j,k in enumerate(ix):
                if error[j,k]>4.5 or error[:,k].argmin()!=j:continue
                g=scale[j,k]/dt
                angular=shift[j,k]/dt
                if not (.001<g<.42):continue
                samples[j].append((g,angular))
                if dt>=2 and abs(shape[j,k])<.16:self.growth.append(g)
        self.frames.append((frame,f,rad))
        typical=float(np.median(self.growth))if self.growth else .07
        out=[]
        for i,row in enumerate(f):
            if samples[i]:
                rate,omega=np.median(samples[i],axis=0)
                trust=min(1.,len(samples[i])/3.)
                rate=typical+(rate-typical)*trust
                omega=np.clip(omega,-.021,.021)*trust
            else:rate,omega=typical,0.
            out.append([row[0],rad[i],row[2],row[3],rate,omega])
        return np.asarray(out,np.float32).reshape(-1,6)

def plan(me,speed,pending,objects,choices,model='polar'):
    """Choose the first of the collision-free paths, recomputing after every observation."""
    if not len(objects):return np.zeros(len(choices))
    speed=float(np.clip(speed,.005,.145))
    horizon=int(np.clip(round(.33/speed),8,38))
    # The first interval belongs to controls already in the input queue.
    t=np.arange(1,horizon+1,dtype=np.float32)
    indices=np.arange(-horizon,horizon+1)
    angles=me[0]+speed*(pending+indices)
    pos,rad,width,depth,rate,omega=objects[:,None,:].transpose(2,0,1)
    if model=='linear':
        ahead=rad*(1+rate*t)
    else:ahead=rad*np.exp(np.minimum(rate*t,3.))
    # Match the current and next half-step, so a fast near miss counts.
    vertical=abs(ahead-me[1])
    allowance=depth*.53+me[3]*.38+ahead*rate*.57
    time_risk=np.clip(1.25-vertical/(allowance+.002),0,1)
    pred=pos+omega*t
    clearance=abs(wrap(angles[None,None,:]-pred[:,:,None]))
    half=width*.48+me[2]*.41
    belt=np.maximum(.006,.33*speed+.0006*t)
    risk=np.clip(1.-(clearance-half[:,:,None])/belt[None,:,None],0.,1.)
    loss=(risk*time_risk[:,:,None]).max(axis=0)
    loss*=np.power(.962,t)[:,None]
    # Work backwards over the reachable turn offsets. No plan is cached as
    # a command. If this key switches direction, there is no stationary choice.
    def step(value,k):
        val=np.roll(value,-k)
        if k>0:val[-1]=1.e3
        elif k<0:val[0]=1.e3
        return val+abs(k)*.0006
    future=loss[-1]
    for row in loss[-2:0:-1]:
        future=row+np.minimum.reduce([step(future,c)for c in choices])
    return -np.array([future[horizon+key]+.0006*abs(key)for key in choices])
