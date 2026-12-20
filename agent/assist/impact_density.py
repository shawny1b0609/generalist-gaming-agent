"""A target field that measures concentrations before committing to area attacks.
Uses only visible geometry, the prior observations made in this game and the
button action allowed by the brief. Useful for both moving and stationary aims.
"""
from collections import deque
import numpy as np
from .impact_points import foreground,features
from .student import sequence,Action

class Contacts:
    def __init__(self):
        self.surfaces=deque(maxlen=6)
        self.current=None
        self.previous=None
    def move(self,item,box,t):
        # Compare actual screen positions across small variations of the crop.
        unit=min(box[2:4])
        pos=(item[:,:2]+box[:2])/unit
        size=np.sqrt(item[:,2]*item[:,3])/unit
        key=np.c_[item[:,:2]+box[:2],size,item[:,4:7]]
        stable=np.zeros(len(item))
        for previous in self.surfaces:
            if not len(previous):continue
            shapes=np.abs(key[:,None,2]-previous[None,:,2])<.013
            rgb=np.linalg.norm(key[:,None,3:]-previous[None,:,3:],axis=-1)<38
            gap=np.linalg.norm(key[:,None,:2]-previous[None,:,:2],axis=-1)
            stable+=np.any(shapes&rgb&(gap<.007*unit),axis=1)
        speed=np.zeros_like(pos)
        if self.previous is not None:
            at,last,scale=self.previous
            dt=t-at
            if 0<dt<=.65 and len(last):
                delta=(key[:,None,:2]-last[None,:,:2])/unit
                d2=np.linalg.norm(delta,axis=2)/max(.03,.43*dt)
                d2+=np.abs(size[:,None]-scale[None,:])/.038
                d2+=np.linalg.norm(key[:,None,3:]-last[None,:,3:],axis=-1)/94.
                i=np.arange(len(pos))
                j=d2.argmin(1)
                matched=(i==d2.argmin(0)[j])&(d2[i,j]<1.8)
                speed[matched]=delta[i,j][matched]/dt
        self.surfaces.append(key)
        self.previous=(t,key,size)
        return speed,stable

class Gather:
    def __init__(self,book,setting,mode):
        assert setting[0]=='area' and 1 in book.held_buttons and book.pointer_permission(1)
        self.contact=Contacts()
        self.book=book
        self.color=setting[1]
        self.mode=mode
        self.arm=None
        self.last=None
        self.wait=None
        self.last_goal=None
        self.events=deque(maxlen=24)
        self.cool=0
        self.n=0
        self.body=None
    def focus(self,obs):
        scene=foreground(obs.image)
        if not scene:return
        f,box=scene
        data=features(f,box,self.color)
        if data is None:return
        item,mass,_=data
        unit=min(box[2:4])
        velocity,stationary=self.contact.move(item,box,obs.elapsed_s)
        moving=stationary<3
        if not moving.any():return
        # A stationary status indicator must not attract the pointer.
        size=np.sqrt(item[:,2]*item[:,3])/unit
        locations=item[:,:2]/unit
        weight=np.minimum(1.,size/.025)**1.5*moving
        hit=locations+velocity*.14
        distance=np.linalg.norm(hit[:,None]-hit[None,:],axis=-1)
        # Estimate an attainable centre for each group, then rescore it.
        prior=np.exp(-.5*(distance/.115)**2)*weight[None,:]
        # Reductions on these small arrays do not need a second BLAS pool.
        centers=np.sum(prior[:,:,None]*hit[None,:,:],axis=1)/np.maximum(1e-8,prior.sum(1,keepdims=True))
        distance=np.linalg.norm(centers[:,None]-hit[None,:],axis=-1)
        covered=np.sum(np.exp(-.5*(distance/.113)**2)*weight[None,:],axis=1)
        if self.last_goal is not None:
            held=np.linalg.norm(centers-self.last_goal,axis=-1)
            continuity=np.exp(-held/.13)
        else:continuity=0.
        k=int(np.argmax(covered*(1.+continuity*(.6 if self.arm is not None else .08))))
        if covered[k]<.44:return
        self.last_goal=centers[k].copy()
        self.measure=(locations[moving],velocity[moving],box,unit)
        point=np.clip(centers[k]*unit,[1,1],box[2:4]-2)
        xy=((point+box[:2])/box[4:6]*[obs.info['width'],obs.info['height']]).round().astype(int).tolist()
        return xy,float(covered[k]),int(moving.sum())
    def step(self,obs):
        t=obs.frame
        aim=self.focus(obs)
        down='left' in (obs.held.get('buttons')or [])
        if not aim:
            self.wait=None
            self.arm=None
            self.last_goal=None
            self.events.clear()
            if down:return Action('sequence',sequence(self.book.active,[4]*4,[0]*4,None,obs.info),meta=dict(skill='uncover'))
            return None
        point,quality,total=aim
        if self.last is None or t-self.last>30:
            self.arm=self.wait=None
            self.events.clear()
        self.last=t
        if self.wait is None:self.wait=t
        self.events.append((t,total,quality))
        peak=max(a[2]for a in self.events)
        # Observe the flow of new targets until the population levels off.
        # High simultaneous coverage matters more than high shot frequency.
        if self.arm is None:
            delay=t-self.wait
            past=[q for q in self.events if t-q[0]>=40]
            growing=bool(past and total>min(q[1]for q in past)+2)
            ready=(delay>=68 and (not growing or quality>=.26*total) and quality>=.72*peak) or delay>=232
            if self.mode=='prompt':ready=delay>=8
            if self.mode=='patient':ready=delay>=160 and quality>=.80*peak or delay>=320
            if ready and t>=self.cool:
                self.arm=t
        if self.arm is not None and not down and t>self.arm:self.arm=t
        if self.arm is not None:
            hold=t-self.arm
            if down and ((hold>=24 and quality>=.77*peak) or hold>=44):
                self.n+=1
                self.arm=None
                self.wait=t
                self.events.clear()
                self.cool=t+16
        pressed=self.arm is not None
        state=[int(pressed)]*4
        params=sequence(self.book.active,[4]*4,state,point,obs.info)
        if pressed:params['steps'][0]['duration_frames']=12
        return Action('sequence',params,meta=dict(skill='concentrate',total=total,mass=round(quality,3),
            armed=pressed,cycles=self.n,point=point))
