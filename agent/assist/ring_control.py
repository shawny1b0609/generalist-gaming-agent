"""Map the circular track to a straight one for the existing avoidance player.

Different controls change the available destinations. Passing the end of a
turn wraps to zero. Angular offsets to obstacles are continuous across that
seam as seen from the controlled unit.
"""
import numpy as np,torch
from .circular_action import send,Action
from .ring_scene import observe,wrap,TAU

def avatar(f,prev,radius):
    ok=(f[:,1]>.66)&(f[:,1]<1.04)&(f[:,5]>.27)&(f[:,6]>.28)&(f[:,2]<.16)&(f[:,3]<.52)&(f[:,7]>.0035)
    if not ok.any():return None
    q=np.sqrt(f[:,7])*f[:,5]**.5
    if prev is not None:
        deviation=np.abs(f[:,1]-radius)
        shift=np.abs(wrap(f[:,0]-prev[0]))
        diff=np.linalg.norm(f[:,8:11]-prev[8:11],axis=1)
        q*=np.exp(-(2*deviation+1.8*shift+diff/150.))
    return np.where(ok,q,-1).argmax()

def correspondence(now,last,dt):
    speed=np.zeros((len(now),2),np.float32)
    quality=np.full(len(now),.51,np.float32)
    if last is None or not len(last)or not len(now)or not 0<dt<=4:return speed,quality
    offset=now[:,None,:2]-last[None,:,:2]
    offset[:,:,0]=wrap(offset[:,:,0])
    color=(now[:,None,8:11]-last[None,:,8:11])/75.
    cost=np.sum((offset/[.078*dt,.32*dt])**2,2)+np.sum(color**2,2)
    size=np.log((now[:,None,7]+1.e-6)/(last[None,:,7]+1.e-6))
    cost+=.15*size**2
    i=np.arange(len(now))
    j=cost.argmin(1)
    ok=(cost[i,j]<3.7)&(i==cost.argmin(0)[j])
    speed[ok]=(offset[i,j]/dt)[ok]
    quality[ok]=1.
    return speed,quality

def inputs(body,speed,motion,foes,v,quality):
    x=np.float32(.5)
    y=body[1]*.75
    state=np.array([x,y,np.clip(body[2]*.43,.008,.09),np.clip(body[3]*.325,.025,.11),
                    speed,0.,motion,0.],np.float32)
    # Positions and velocities are fractions per four frames, in local
    # coordinates centred on the player. Width is angular and depth radial.
    group=np.zeros((14,7),np.float32)
    if len(foes):
        distance=wrap(foes[:,0]-body[0])
        dr=foes[:,1]-body[1]
        score=np.abs(distance)+.65*np.abs(dr)+.4*np.minimum(0,np.sign(dr)*v[:,1])
        ids=np.argsort(score)[:14]
        out=group[:len(ids)]
        out[:,0]=x+distance[ids]
        out[:,1]=foes[ids,1]*.75
        out[:,2:4]=foes[ids,2:4]*[.47,.375]
        out[:,4:6]=v[ids]*[1.,.75]
        out[:,6]=quality[ids]
    return state,group

def avoid(state,group,choices,network):
    if not np.any(group[:,6]):return np.zeros(len(choices))
    if network is not None:
        with torch.inference_mode():
            q=network(torch.from_numpy(state[None]),torch.from_numpy(group[None]))[0]
            expected=q.sigmoid().mean(-1).numpy()
        return expected[[2 if a<0 else 7 if a>0 else 0 for a in choices]]
    # Geometric reference. Move as predicted under the delayed command and
    # measure clearance at half-decision intervals.
    t=np.arange(1.,4.1,.5)
    a=np.asarray(choices)
    path=(state[6]+a[:,None]*(t-1.))*state[4]
    hazards=group[group[:,6]>0.]
    offset=hazards[:,None,:2]-state[:2]+hazards[:,None,4:6]*t[None,:,None]
    dx=wrap(offset[None,:,:,0]-path[:,None,:])
    near=np.maximum(np.abs(dx)/(hazards[None,:,None,2]+state[2]),
                    np.abs(offset[None,:,:,1])/(hazards[None,:,None,3]+state[3]))
    return -np.amax(np.maximum(0.,2.15-near)*np.exp(-.45*(t-1)),(1,2))

class Decide:
    def __init__(self,link,mode,player=None):
        self.link=link
        self.mode=mode
        self.player=player
        self.previous=None
        self.body=None
        self.radius=None
        self.old=None
        self.speed=.035
        self.stationary=0
        self.waiting=0
        self.direction=0
        self.reverse_at=-1000
        self.angle=0.
        self.focus=None
        if mode=='probe':
            from .focus_error import Focus
            self.focus=Focus()
        self.ready=False
    def aim(self,obs,f,center,dt):
        # When pointer direction controls automatic fire, align with the
        # densest tractable angular target. No privileged labels or palette.
        mask=(f[:,1]<.82)&(f[:,1]>.12)&(f[:,5]>.49)&(f[:,6]>.47)&(f[:,7]<.027)
        objects=f[mask]
        details={}
        v,d=correspondence(objects,self.old,dt)
        self.old=objects
        if not len(objects):
            self.angle+=.022
            self.waiting+=1
        else:
            self.waiting=0
            self.ready=True
            factor=1.65 if self.mode!='current'else 0.
            a=objects[:,0]+np.clip(v[:,0]*factor,-.08,.08)
            weight=objects[:,4]*np.sqrt(objects[:,5]*d)
            similar=np.exp(-(wrap(a[:,None]-a[None,:])/.029)**2)
            total=(similar*weight[None]).sum(1)
            focus=np.exp(-(wrap(a-self.angle)/.1)**2)
            k=int((total*(1.+.18*focus)).argmax())
            if self.focus is None:self.angle=float(a[k])
            else:self.angle,details=self.focus.select(obs.frame,a,objects[:,2],total*(1.+.18*focus))
        return send(self.link,obs,self.angle*TAU,dict(skill='align',count=len(objects),angle=round(self.angle,4),**details),center)
    def step(self,obs):
        dt=(obs.frame-self.previous)/4. if self.previous is not None else 1.
        self.previous=obs.frame
        f,center=observe(obs.image)
        if self.link[0]=='position':return self.aim(obs,f,center,dt)
        reverse=self.link[0]=='reverse'
        index=avatar(f,self.body,self.radius)
        if index is None:
            self.waiting+=1
            if self.waiting>3:
                self.body=None
                self.old=None
                self.radius=None
                self.direction=0
            if reverse and self.waiting>=4 and obs.frame-self.reverse_at>=28:
                self.reverse_at=obs.frame
                return send(self.link,obs,1,dict(skill='begin'))
            return Action('skip',{},meta=dict(skill='locate'))
        self.waiting=0
        hero=f[index]
        if self.body is not None and dt<=3:
            rate=wrap(hero[0]-self.body[0])/dt
            if abs(rate)>.003 and abs(rate)<.13:
                self.speed=float(.35*self.speed+.65*abs(rate))
                self.direction=1 if rate>0 else -1
                self.stationary=0
            else:self.stationary+=1
        self.body=hero
        self.radius=hero[1] if self.radius is None else .86*self.radius+.14*hero[1]
        # Straight, screen-wide guides can span radii but pose no approaching
        # collision. Curved barriers have short radial extent.
        good=((f[:,5]>.23)|(f[:,2]>.09))&(f[:,3]<.45)&(f[:,2]<.51)&(f[:,1]>.12)
        good[index]=False
        targets=f[good]
        velocity,quality=correspondence(targets,self.old,dt)
        self.old=targets
        self.ready=True
        if reverse and (not self.direction or self.stationary>=3):
            press=int(obs.frame-self.reverse_at>=20)
            if press:self.reverse_at=obs.frame
            return send(self.link,obs,press,dict(skill='launch',activate=press))
        pending=self.direction if reverse else 0
        if reverse and obs.frame-self.reverse_at<=4:pending=-pending
        state,group=inputs(hero,self.speed,pending,targets,velocity,quality)
        choices=[pending,-pending] if reverse else [0,-1,1]
        q=avoid(state,group,choices,self.player)
        q[0]+=.012
        act=int(q.argmax())
        value=act if reverse else choices[act]
        if reverse and (obs.frame-self.reverse_at<=4):value=0
        if reverse and value:self.reverse_at=obs.frame
        meta=dict(skill='ring',pos=round(float(hero[0]),3),velocity=round(self.speed,4),direction=int(self.direction),
                  objects=len(targets),values=[round(float(t),3)for t in q],pick=value)
        return send(self.link,obs,value,meta)
