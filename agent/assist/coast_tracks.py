"""Maintain a short list of moving hazards. Extend a missing detection
only after repeated measurements agree on its path. No fixed playfield.
"""
import numpy as np

def length(a):
    return np.sqrt(np.sum(a*a,axis=-1))

class Track:
    def __init__(self,steps=3,group=False):
        self.steps=steps
        self.group=group
        self.bank=None;self.frame=None
        self.added=0
        self.voted=0
        self.prev=None
    def update(self,frame,state):
        self.added=self.voted=0
        if state is None:return
        new=np.asarray(state['threats'],float).reshape(-1,3)
        velocity=np.asarray(state['flow'],float).reshape(-1,2)
        dt=(frame-self.frame)/4. if self.frame is not None else -1
        reset=not 0<dt<=self.steps+1
        if self.prev is not None and length(state['avatar'][:2]-self.prev)>.19*max(1.,dt):reset=True
        self.prev=state['avatar'][:2].copy()
        self.frame=frame
        s=len(new)
        t=new.copy();v=velocity.copy()
        count=np.ones(s);missing=np.zeros(s);noise=np.zeros(s)+.006
        if not reset and self.bank is not None:
            old,ov,hits,blank,err=self.bank
            linked=np.zeros(len(old),bool)
            known=np.zeros(s,bool)
            if s and len(old):
                ahead=old[:,:2]+ov*dt
                delta=new[:,None,:2]-old[None,:,:2]
                diff=length(new[:,None,:2]-ahead[None,:,:])
                ratio=np.abs(np.log((new[:,None,2]+.001)/(old[None,:,2]+.001)))
                dist=length(delta)
                tolerance=np.where(hits>=2,.023+np.minimum(.035,err*2.),.065)*np.sqrt(dt)
                cost=(diff+.012*ratio+.09*dist)/tolerance[None,:]
                idx=np.arange(s);k=cost.argmin(1)
                valid=(cost[idx,k]<1.)&(cost.argmin(0)[k]==idx)&(ratio[idx,k]<.78)
                older=k[valid];known[valid]=True;linked[older]=True
                obs=delta[idx[valid],older]/dt
                drift=ov[older]+(obs-ov[older])/(1.+blank[older,None])
                v[valid]=np.where((hits[older]>1)[:,None],ov[older]*.29+.71*drift,obs)
                count[valid]=hits[older]+1.
                noise[valid]=np.where(hits[older]>1,err[older]*.52+diff[idx[valid],older]*.48,.004)
                if self.group:
                    stable=(count>2)&(noise<.009)&(length(v)>.005)
                    # A field of similarly moving objects can provide a
                    # provisional velocity for a newly appeared member.
                    if stable.sum()>=3:
                        centre=np.median(v[stable],axis=0)
                        member=stable&(length(v-centre)<.006)
                        if member.sum()>=3 and member.sum()>=.6*stable.sum():
                            typical=np.median(t[member,2])
                            vote=(~known)&(np.abs(t[:,2]-typical)<.36*typical)
                            v[vote]=centre;self.voted=int(vote.sum())
            cand=old.copy()
            cand[:,:2]+=ov*dt
            keep=(~linked)&(hits>=3)&(blank+dt<=self.steps)&(err<.012)&(length(ov)>.004)
            keep&=np.all((cand[:,:2]>=0)&(cand[:,:2]<=state['range']),axis=-1)
            if s:keep&=length(cand[:,None,:2]-new[None,:,:2]).min(1)>.60*cand[:,2]
            if keep.any():
                ids=np.flatnonzero(keep)[:max(0,32-s)]
                t=np.concatenate([t,cand[ids]])
                v=np.concatenate([v,ov[ids]])
                count=np.r_[count,hits[ids]]
                missing=np.r_[missing,blank[ids]+dt]
                noise=np.r_[noise,err[ids]]
                self.added=len(ids)
        self.bank=t,v,count,missing,noise
        return {**state,'threats':t,'flow':v}

def install(model,steps=3,group=False):
    track=Track(steps,group)
    view=model.view.view
    def current(obs):
        return track.update(obs.frame,view(obs))
    model.view.view=current
    model.view.transition=track
    return track
