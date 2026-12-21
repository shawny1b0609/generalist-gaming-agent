"""Estimate one controlled body and inertial response to short pulses.
Each sample relates a received input to *later* observations. Inputs still
queued are modelled separately. A single image can supply the next position.
"""
from collections import deque
import numpy as np

def inputs(program,t,pair,dt=4):
    x=np.zeros(dt,np.float32)
    for row in program or ():
        a=max(t,row['start_frame']);b=min(t+dt,row['end_frame'])
        if a>=b:continue
        k=row.get('keys') or ()
        x[a-t:b-t]=int(pair[1]in k)-int(pair[0]in k)
    return x

def similar(example,rows):
    geom=np.abs(np.log(np.maximum(1.,rows[...,2:4])/np.maximum(1.,example[...,2:4]))).max(-1)
    hue=np.linalg.norm(example[...,4:7]-rows[...,4:7],axis=-1)
    side=abs(example[...,1]-rows[...,1])/np.maximum(3.,example[...,3])
    return geom*1.8+hue/80.+side*1.9

def correspond(before,after,d,tol):
    if not len(before)or not len(after)or d==0:return []
    delta=after[:,0]-before[:,None,0]
    cost=similar(before[:,None],after)
    moves=(abs(delta)>1.6)&(abs(delta)<=tol)&(d*delta>0)
    # Check the unconstrained match. A stationary row of icons is not a response.
    good=np.where((cost<.73)&moves)
    result=[]
    for i,j in zip(*good):
        alt=np.flatnonzero((abs(delta[i])<1.8)&(cost[i]<cost[i,j]+.31))
        if len(alt)or min(after[j,2:4])<5:continue
        if (cost[i]<cost[i,j]-.17).any():continue
        result.append((before[i],after[j],delta[i,j]/d,float(cost[i,j])))
    return result

class Motor:
    """Fit velocity leakage and impulse size on actual displacements.
    If a constant-speed fit works, use it. No preset game physics.
    """
    decay=np.array([0.,.35,.58,.70,.78,.84,.88,.92,.96],np.float32)
    def __init__(self,speed):
        self.base=self.speed=float(speed)
        self.memory=0.;self.velocity=0.
        self.history=deque(maxlen=20)
        self.error=None
    def add(self,dx,u):
        if abs(dx)>9*self.base:return
        self.history.append((float(dx),u))
        if len(self.history)<3:return
        z=np.zeros_like(self.decay)
        pred=[];actual=[]
        for value,inp in self.history:
            distance=np.zeros_like(self.decay)
            for cmd in inp:
                z=z*self.decay+cmd;distance+=z
            pred.append(distance);actual.append(value)
        x=np.stack(pred);y=np.asarray(actual,np.float32)
        norm=(x*x).sum(0)
        if norm[0]<2:return
        b=(x*y[:,None]).sum(0)/np.maximum(1.,norm)
        loss=np.abs(x*b-y[:,None])
        # A bad overlap is an outlier. Refit after limiting its weight.
        w=np.minimum(1.,3./np.maximum(1.,loss))
        b=(x*w*y[:,None]).sum(0)/np.maximum(.01,(w*x*x).sum(0))
        err=np.minimum(abs(x*b-y[:,None]),8.).mean(0)
        fit=err+.7*self.decay
        fit[(b<.034*self.base)|(b>2.6*self.base)]=1e6
        j=int(fit.argmin())
        if fit[j]>=1e6:return
        self.memory=float(self.decay[j])
        self.speed=float(b[j])
        self.velocity=float(z[j]*b[j])
        self.error=float(err[j])

class Find:
    def __init__(self,pair):
        self.pair=pair
        self.pending=None
        self.proof=[]
        self.stats=None
        self.body=None
        self.anchor=None
        self.lost=0
    def observe(self,rows,f,program,width):
        prev=self.pending
        self.pending=(f,rows,inputs(program,f,self.pair))
        if not prev:return
        stamp,before,u=prev
        if self.anchor is None:
            if f-stamp!=4 or not u.any():return
            possibles=correspond(before,rows,u.sum(),.26*width)
            good=[]
            for old,current,speed,cost in possibles:
                for n,unit,d,rate,conf in self.proof:
                    if stamp-n>25 or d*u.sum()>=0:continue
                    val=float(similar(unit,old))
                    if val>.93 or abs(old[0]-unit[0])>max(.75*unit[2],.72*rate*(stamp-n)):continue
                    if abs(rate-speed)>.6*max(rate,speed):continue
                    good.append((val+cost+conf-.3*np.log(current[2]*current[3]),current,.5*(speed+rate)))
            self.proof=[q for q in self.proof if stamp-q[0]<25]
            self.proof.extend((f,c,u.sum(),v,d)for _,c,v,d in possibles)
            if not good:return
            good.sort(key=lambda q:q[0])
            if len(good)>1 and good[1][0]<good[0][0]+.18 and abs(good[1][1][1]-good[0][1][1])>good[0][1][3]:return
            _,self.anchor,rate=good[0]
            self.stats=Motor(rate)
            self.body=self.anchor
            return self.body
        if len(rows):
            score=similar(self.anchor,rows)
            v=self.stats.velocity;delta=0.
            for k in u:
                v=v*self.stats.memory+self.stats.speed*k
                delta+=v
            gap=abs(rows[:,0]-self.body[0]-delta)
            score+=np.minimum(.66,gap/max(6.,self.anchor[2]*3.))
            j=int(score.argmin())
            if score[j]<1.41:
                if not self.lost and f-stamp==4 and gap[j]<max(self.anchor[2]*1.3,self.stats.base*4.):
                    self.stats.add(rows[j,0]-self.body[0],u)
                self.body=rows[j]
                self.lost=0
                return self.body
        self.lost+=1
