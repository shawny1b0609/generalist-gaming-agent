"""Keyboard platform motion using the current field and measured momentum.
Predict motion during the input already active, then compare feasible runs.
No title, colour assignment, internal physics, score or map is supplied."""
from collections import deque
from itertools import product
import numpy as np
from .ledge_view import locate
from .ledge_drive import scroll
from .palette_lock import Distinct

class Runner:
    def __init__(self,spec,mode):
        self.spec=spec
        adaptive=mode.endswith('adapt')
        mode=mode.removesuffix('adapt')
        self.mode=mode.removesuffix('break')
        self.progress=None
        if mode.endswith('break'):
            from .repeat_motion import Progress
            self.progress=Progress()
        self.cue=Distinct(adaptive)
        self.last=None
        self.bounds=None
        self.gap=None
        self.direction=1
        self.age=0
        self.count=0
        self.ticks=0
        self.seen=0
        self.rx=deque(maxlen=48)
        self.ry=deque(maxlen=48)
        self.paths=np.asarray(list(product([-1.,0.,1.],repeat=4)))
        self.keep=0
    def adjust(self,obs,x,y,pads,g):
        keys=obs.held.get('keys',())
        held=int(self.spec['right']in keys)-int(self.spec['left']in keys)
        dx=dy=0.;z=0.
        if self.last and obs.frame-self.last[0]==4:
            _,px,py,old,vx,vy,prior=self.last
            z=scroll(old,pads,g)if len(pads)and len(old)else 0.
            dx=(x-px)/g
            dy=(y-py-z)/g
            if .09<abs(dx-vx)<1.05 and (dx-vx)*prior>0 and vx*prior>0:
                self.rx.append(abs(dx-vx))
            if .10<dy-vy<1.0 and vy!=0. and abs(dy)>.02 and abs(vy)<1.8:
                self.ry.append(dy-vy)
            self.keep=self.keep+1 if abs(dx)+abs(dy)<.05 else 0
        self.last=(obs.frame,x,y,pads,dx,dy,held)
        accel=float(np.median(self.rx)) if len(self.rx)>4 else .42
        grav=float(np.median(self.ry)) if len(self.ry)>4 else .42
        return held,dx,dy,float(np.clip(accel,.14,.72)),float(np.clip(grav,.19,.75)),z
    def chase(self,x,y,w,g,pads,base,speed):
        # Plan in units of the spacing between supports.
        a,dx,dy,u,v,shift=base
        L,R=self.bounds
        left=(L+w*.5)/g
        right=(R-w*.5)/g
        x=x/g;y=y/g
        if right-left<1.9:return self.direction,0.
        rightward=x<(left+right)*.5
        home=1 if rightward else -1
        if self.mode=='stride':
            # Carry momentum into takeoff. Change direction when the wall
            # is close enough for the current input to reach it.
            projection=x+1.16*dx+.42*u*a
            return (1 if projection<=left+.38 else -1 if projection>=right-.38 else self.direction),0.
        f=self.paths
        r=np.zeros(len(f))
        X=x+np.zeros(len(f))
        V=dx+np.zeros(len(f))
        best=np.full(len(f),-5.)
        acquired=np.zeros(len(f),bool)
        # Time until descending through each support. Ignore upwards
        # passage and distant supports outside this visible horizon.
        if y<.64 and abs(dy)<.44:dy=-.23
        B=pads/g
        for n,keys in enumerate([a,*f.T]):
            # Approximate acceleration/braking from steady held commands.
            prev=X
            delta=u*keys*(1.+.72*(V*keys<0))
            stop=np.minimum(abs(V),.9*u)*np.sign(V)
            V=np.clip(np.where(np.asarray(keys)==0,V-stop,V+delta),-2.4,2.4)
            X=prev+V
            bounced=(X<left)|(X>right)
            X=np.where(X<left,2*left-X,np.where(X>right,2*right-X,X))
            V=np.where(bounced,-.84*V,V)
            X=np.clip(X,left,right)
            r+=.043*np.minimum(abs(V),1.7)-.042*bounced
            if not len(B):continue
            for lo,j,width,h in B:
                d=(dy+.5*v)**2+2.*v*(j-y)
                if d<0:continue
                t=(np.sqrt(d)-(dy+.5*v))/v
                if n>=t or n+1<t:continue
                ax=prev+(X-prev)*(t-n)
                margin=.5*width-abs(ax-lo-width*.5)+.28*w/g
                touch=(margin>=.0)&(~acquired)
                value=2.1+.74*(y-j)+.55*np.minimum(margin,.58)+speed*np.minimum(abs(V),1.5)
                best=np.where(touch,value,best)
                acquired|=touch
        if self.mode=='runup':
            r+=np.minimum(abs(f[:,0]),1.)*.11+.06*(f[:,0]==self.direction)
        if not acquired.any():
            # In the ascending part just build running speed.
            r+=.22*(f[:,0]==self.direction)+.06*(f[:,0]==home)
        r+=best+np.where(f[:,0]==self.direction,.024,0.)
        j=int(np.argmax(r))
        return int(f[j,0]),round(float(best[j]),2)
    def choose(self,view,obs):
        self.ticks+=1
        s=locate(view)
        own=self.cue.find(view,s)
        if s and own and (self.bounds is None or self.cue.ref is not None):
            self.bounds=self.cue.box or s['limits']
            self.gap=self.cue.gap or s['gap']
        plan=0.
        if own and self.bounds:
            x,y,w,h=own
            self.age=0
            self.seen+=1
            B=s['pads'] if s else np.empty((0,4),np.float32)
            base=self.adjust(obs,x,y,B,self.gap)
            dx,plan=self.chase(x,y,w,self.gap,B,base,.68 if self.mode=='runup' else .19)
            if self.keep>2:dx=1 if x<sum(self.bounds)*.5 else -1
            meta=dict(visible=True,x=x,y=y,goal=plan,kin=[round(v,3) for v in base],count=len(B))
            if self.progress:
                k=self.progress.visit(obs.frame,x,y,dx,base[-1],self.gap)
                home=1 if x<sum(self.bounds)*.5 else -1
                if k:
                    self.progress.heading=-dx if dx else home
                    meta['period']=k
                dx=self.progress.change(obs.frame,dx,home)
                meta.update(released=self.progress.n,deviating=self.progress.until>obs.frame)
        else:
            self.age+=1
            if self.age>2:self.last=None
            dx=-self.direction if self.age%6==0 else self.direction
            meta=dict(visible=False)
        if dx:self.direction=dx
        jump=True
        meta.update(sign=dx,frames=4,present=self.seen)
        return [(dx,int(jump and i<2))for i in range(4)],meta
