"""Per-episode least squares and learned dynamics with shared units.
Both see past accepted key intervals and their observed displacements only.
"""
from collections import deque
import numpy as np
def integrate(params,v,last,key):
    rho,accel,lag,cap,diagonal,brake=params
    act=key*(1.-diagonal*np.abs(key).min(axis=-1,keepdims=True))
    old=last*(1.-diagonal*np.abs(last).min(axis=-1,keepdims=True))
    return np.clip(v*rho*(1.-brake*(key==0.))+accel*(act*(1.-lag)+old*lag),-cap,cap)
def inverse3(matrix,rhs):
    row=np.cross(matrix[1],matrix[2])
    det=np.dot(row,matrix[0])
    if det<=1.e-15:return None
    return (np.stack([row,np.cross(matrix[2],matrix[0]),np.cross(matrix[0],matrix[1])])@rhs)/det
class LearnKeys:
    def __init__(self,model=None):
        self.model=model
        self.history=deque(maxlen=14)
        self.recent=None
        self.velocity=np.zeros(2)
        self.last=np.zeros(2)
        self.position=None
        self.frame=-1
        self.weight=np.diag([.002,.85,.85])
        self.target=self.weight@np.array([.50,.012,.005])
        self.fitted=np.array([.5,.017,.005/.017,.21,0.,0.])
        self.count=0
        self.err={}
        self.pred={}
    def train(self,v):
        z=np.stack([self.velocity,self.recent,self.last],1)
        delta=v-integrate(self.fitted,self.velocity,self.last,self.recent)
        allowance=max(.008,.5*self.fitted[1])
        weight=1. if self.count<3 else min(1.,allowance/max(np.linalg.norm(delta),1.e-7))
        self.weight=self.weight*.995+z.T@z*weight
        self.target=self.target*.995+z.T@v*weight
        q=inverse3(self.weight,self.target)
        if q is None:return
        p,a,b=q
        gain=np.clip(a+b,.002,.173)
        self.fitted[:3]=np.clip(p,0.,.9995),gain,np.clip(b/gain,0.,.62)
        self.count+=1
    def known(self,time,position,current,observed=None):
        v=np.zeros(2)
        valid=self.recent is not None and self.frame+4==time
        if valid:
            v=position-self.position if observed is None else observed
            if np.linalg.norm(v)>.19 or np.linalg.norm(v-self.velocity)>.165:
                valid=False
                v=np.zeros(2)
        if valid:
            if self.history and self.history[-1][2]:
                self.train(v)
                for name,guess in self.pred.items():
                    d=min(.061,float(np.linalg.norm(guess-v)))
                    total,h=self.err.get(name,(.014,1.))
                    self.err[name]=(.97*total+d,.97*h+1.)
            self.last=self.recent
        else:self.last=np.zeros(2)
        self.velocity=v
        self.history.append((self.last,v,int(valid)))
        self.recent=current
        self.position=position
        self.frame=time
    def estimate(self,baseline,mode):
        options=dict(baseline=np.array([*baseline,0.,.25,0.,0.]))
        if self.count>=3:options['least']=self.fitted.copy()
        if self.model is not None and sum(v[2]for v in self.history)>=3:
            import torch
            example=np.zeros((1,14,5),np.float32)
            for i,(act,v,valid) in enumerate(self.history):
                example[0,i-len(self.history)]=[*act,*v,valid]
            item=torch.from_numpy(example)
            with torch.inference_mode():res=self.model(item[:,:,:2],item[:,:,2:4],item[:,:,4])[0].cpu().numpy().copy()
            options['net']=res
        self.pred={k:integrate(z,self.velocity,self.last,self.recent)for k,z in options.items()}
        if mode=='blend':
            names=list(options)
            score=np.array([self.err.get(k,(.014,1.))[0]/self.err.get(k,(.014,1.))[1]for k in names])
            weights=(score+.0005)**-3
            ans=np.average(np.stack(list(options.values())),0,weights)
        else:ans=options.get(mode,options['baseline'])
        return ans
    def update(self,obs,state,mode):
        self.known(obs.frame,state['avatar'][:2].copy(),state['current'].copy())
        params=self.estimate(state['response'],mode)
        state['physical_params']=params
        state['committed']=integrate(params,self.velocity,self.last,self.recent)
        state['start_velocity']=self.velocity.copy()
        return state
