"""Use a common contact predictor for translation along one or two axes."""
import numpy as np,torch
from .steer_units import Drive,score_move
from .control_trace import committed,shortlist
from .surface_units import select

def flow(state,previous,axis,dt,drift):
    f=state['f'];current=state['flow'].copy()
    confidence=np.clip((state['age']-1)*.28+.24,.18,1.).astype(np.float32)
    me=state['me']
    if axis is None or previous is None or dt<.5 or dt>2.25:return current,confidence,drift
    # On a rail, visible traffic usually approaches along the other axis.
    # Match the same stripe first. Keep the measured flow if it is inconsistent.
    other=1-axis
    near=f[:,None,:2]-previous[None,:,:2]
    orthogonal=np.abs(near[:,:,axis])
    advance=near[:,:,other]/dt
    same=orthogonal<np.maximum(.012,f[:,None,2+axis]*.37)
    common=same&(np.abs(advance)>.007)&(np.abs(advance)<.34)
    valid=common.copy()
    valid[me,:]=False
    sign=1. if f[me,other]>.5 else -1.
    expected=drift if drift is not None else sign*.087
    if (valid&(advance*sign>0.)).sum()>2:
        v=advance[valid&(advance*sign>0.)]
        s=np.median(v)
        if drift is None:expected=s
        drift=float(.77*expected+.23*s)
    diff=orthogonal+.057*np.abs(advance-expected)
    diff[~common|(advance*sign<=0)]=10.
    old=diff.argmin(1)
    good=(diff.min(1)<.046)
    speed=advance[np.arange(len(f)),old]
    current[good,axis]=0.
    current[good,other]=speed[good]
    confidence[good]=.94
    infer=(state['age']==1)&~good
    current[infer,other]=expected
    confidence[infer]=.38
    return current,confidence,drift

def inputs(state,vel,quality):
    f=state['f'];me=state['me']
    body=f[me];pos=body[:2];scale=state['scale']
    size=body[2:4]*.45
    head=np.array([*pos,*size,*scale,*state['control']],np.float32)
    objects=np.zeros((14,7),np.float32)
    consider=(np.arange(len(f))!=me)&(state['steady']<4)
    if np.any(consider):
        d=f[:,:2]-pos
        v=vel
        eta=np.clip(-(d*v).sum(1)/np.maximum(.0001,np.square(v).sum(1)),.5,5.)
        miss=np.linalg.norm(d+eta[:,None]*v,axis=1)
        cost=miss+.033*eta+.15*np.linalg.norm(d,axis=1)-.04*quality
        ids=np.flatnonzero(consider)
        ids=ids[np.argsort(cost[ids])[:len(objects)]]
        objects[:len(ids),:2]=f[ids,:2]
        objects[:len(ids),2:4]=f[ids,2:4]*.45
        objects[:len(ids),4:6]=np.clip(vel[ids],-.3,.3)
        objects[:len(ids),6]=quality[ids]
    return head,objects

class Move(Drive):
    def __init__(self,info,book,demand,mode,policy):
        super().__init__(info,book,demand,mode)
        self.policy=policy
        self.drift=None
        options=policy.actions.detach().numpy()
        self.where=(np.square(options[:,None]-self.candidates[None]).sum(2)).argmin(0)
        assert np.allclose(options[self.where],self.candidates)
    def reset(self):
        super().reset()
        self.drift=None
    @torch.inference_mode()
    def choose(self,obs):
        if len(self.axes)==0:return None
        current=committed(self.book.active,obs.program,obs.held,obs.frame)
        view=self.horizon.view(obs.image,obs.frame)
        pts,meta=select(view)
        previous=self.track.prev
        dt=(obs.frame-self.track.t)/4.
        state=self.track.update(pts,obs.frame,current)
        if state is None:return None
        self.gameplay+=1
        selfinfo=state['f'][state['me']]
        goal=self.orient(state)
        if self.one is not None:
            state['scale'][1-self.one]=0.
        vel,quality,self.drift=flow(state,previous,self.one,dt,self.drift)
        head,objects=inputs(state,vel,quality)
        if self.mode=='fixed':
            q=1.-score_move(dict(state,flow=vel),self.candidates,goal,self.one)
        else:
            s,h=torch.from_numpy(head[None]),torch.from_numpy(objects[None])
            logits=self.policy(s,h)[0,self.where]
            pred=logits.sigmoid()
            q=pred.mean(1).numpy()
            # Keep clearance as a tie-breaker, including the border.
            start=head[:2]+head[4:6]*head[6:]
            end=start+self.candidates*head[4:6]
            rim=np.maximum(0.,head[None,2:4]+.018-np.minimum(end,1.-end))
            q-=.42*rim.sum(1)
            q-=.004*np.abs(self.candidates).sum(1)
            if goal is not None:
                axis,sign=goal
                q+=sign*self.candidates[:,axis]*.079
            else:
                q-=.04*np.square(end-.5).sum(-1)
        if self.mode in ('path','combined','combine_retry'):
            from .short_horizon import path_score
            q=path_score(head,objects,self.candidates,goal,q if self.mode!='path'else None)
        if self.mode in ('arrivals','risk_only','arrival_retry'):
            from arrival_lattice import lattice
            q=lattice(head,objects,self.candidates,goal,None if self.mode=='risk_only'else q)
        if self.one is not None and getattr(self,'intercept',None) is not None:
            q=self.intercept(head,objects,self.one,self.candidates,q)
        probe=(self.gameplay<=2 and not self.track.proof)
        if probe:
            axis=self.axes[0]
            requested=(1 if self.gameplay==1 else -1)*.5
            q-=np.abs(self.candidates[:,axis]-requested)*.14
        choice=int(q.argmax())
        if self.mode in ('revisit','combine_retry','arrival_retry'):
            from .avoid_cycle import Revisit
            if not hasattr(self,'revisit'):self.revisit=Revisit()
            choice=self.revisit.decide(obs,current,q,self.candidates)
            meta.update(alternatives=self.revisit.count,distinct=self.revisit.distinct)
        key,n=int(self.keys[choice]),int(self.spans[choice])
        meta.update(position=selfinfo[:2].round(4).tolist(),speed=state['scale'].round(4).tolist(),
                    proof=int(state['proof']),belief=round(self.track.belief,3),view=self.horizon.box,
                    key=key,span=n,destination=goal,units=int((objects[:,6]>0).sum()),
                    quality=round(float(q[choice]),4),stationary=round(float(q[0]),4),
                    probe=bool(probe),bearing=self.candidates[choice].tolist())
        return [key]*n+[4]*(4-n),meta
