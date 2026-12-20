"""Project candidate moves from the key that is already in effect.
All alternatives come from the interpreted legal directions.
"""
import re
import numpy as np
from .control_trace import Trace,committed
from .surface_units import Surface,select
from .play_meaning import MEANINGS

DIRECTIONS=np.asarray([(i//3-1,1-i%3)for i in range(9)],np.float32)
def plan_set(book):
    legal=[d for d in range(9)if book.key_permission(d)]
    assert 4 in legal
    choices=[(4,4)]+[(d,n)for n in [4,2,1]for d in legal if d!=4]
    keys,times=np.asarray(choices).T
    return keys,times,DIRECTIONS[keys]*(times[:,None]/4.)

def score_move(track,vec,goal,one,dt=.2):
    me=track['me'];f=track['f']
    pos=f[me,:2];size=f[me,2:4]
    speed=track['scale']
    onset=track['control']*speed
    probable=pos+onset
    # Current command occupies the first interval. Future moves can change again
    # after one step. Consider near and slightly longer windows with uncertainty.
    spans=np.array([1.25,1.5,1.75,2.,2.5,3.,3.7],np.float32)
    amount=np.minimum(spans-1.,1.)
    predicted=probable+vec[:,None]*speed*amount[None,:,None]
    edge=np.maximum(0.,size[None,None]*.6+.02-np.minimum(predicted,1.-predicted)).sum(-1)
    boundary=edge.max(-1)
    predicted=np.clip(predicted,.005,.995)
    moving=vec*speed
    dest=predicted[:,-1]
    # Without a destination, favor moves with room to maneuver again.
    center=(dest-.5)**2
    if one is not None:center[:,1-one]=0.
    cost=.16*center.sum(-1)+.009*np.linalg.norm(vec,axis=1)
    cost+=boundary*.72
    if goal is not None:
        axis,value=goal
        # Follow progress along the goal axis even if it briefly runs to the edge.
        lead=dest[:,axis]-np.clip(probable[axis],0.,1.)
        cost-=value*lead*1.88
        cost-=.07*center[:,axis]
    keep=(np.arange(len(f))!=me)&(track['steady']<=3)&(track['age']>1)
    if keep.any():
        vel=track['flow'][keep].copy()
        drift=f[keep,None,:2]+spans[None,:,None]*vel[:,None,:]
        distance=predicted[:,None,:,:]-drift[None]
        # Evaluate intersection and a continuous clearance estimate separately.
        radius=.46*(size+f[keep,2:4])
        err=.005+np.abs(vel)*.15
        scale=radius[:,None]+err[:,None]*spans[None,:,None]
        r=(distance/np.maximum(.009,scale)[None])**2
        risk=np.exp(-.61*r.sum(-1))
        confidence=np.clip(np.linalg.norm(vel,axis=1)*65.+.33,.36,1.)
        risk*=confidence[None,:,None]*np.exp(-.38*(spans-1.2))
        danger=risk.max(-1)
        peak=danger.max(-1)
        cost+=.83*peak+.34*danger.sum(-1)
    return cost

class Drive:
    def __init__(self,info,book,demand,mode):
        self.book=book
        self.keys,self.spans,self.candidates=plan_set(book)
        self.mode=mode
        self.axes=np.flatnonzero(np.any(self.candidates!=0,axis=0))
        self.one=int(self.axes[0]) if len(self.axes)==1 else None
        self.profile=dict(zip(MEANINGS,map(float,demand)))
        text=info['description'].lower()+' '+info['controls'].lower()
        self.cross=bool(re.search(r'\b(cross(?:ing)?|opposite (?:side|edge)|other (?:side|bank)|end to end)\b',text))
        self.horizon=Surface()
        self.track=Trace(self.one)
        self.goal=None
        self.gameplay=0
    def reset(self):
        self.horizon=Surface()
        self.track.reset()
        self.goal=None;self.gameplay=0
    def orient(self,state):
        if not self.cross or not len(self.axes):return None
        f=state['f'];i=state['me']
        if self.goal is None:
            if state['seen']<3:return None
            others=(state['age']>1)&(np.arange(len(f))!=i)
            drift=np.abs(state['flow'][others]).sum(0)
            # Prefer an axis perpendicular to the crossing traffic.
            axis=self.one if self.one is not None else (int(np.argmin(drift))if drift.max()>.025 else int(np.argmax(np.abs(f[i,:2]-.5))))
            direction=1 if f[i,axis]<.5 else -1
            self.goal=axis,direction
        ax,d=self.goal
        if state['confidence'][i]>1.5 and (f[i,ax]-.5)*d>.476:self.goal=(ax,-d)
        return self.goal
    def choose(self,obs):
        if len(self.axes)==0:return None
        current=committed(self.book.active,obs.program,obs.held,obs.frame)
        view=self.horizon.view(obs.image,obs.frame)
        pts,meta=select(view)
        state=self.track.update(pts,obs.frame,current)
        meta.update(view=self.horizon.box,probe=False)
        if state is None:return None
        self.gameplay+=1
        goal=self.orient(state)
        cost=score_move(state,self.candidates,goal,self.one)
        choice=int(cost.argmin())
        if self.mode=='anchor':
            state=dict(state,me=int(np.argmax(state['prior'])))
            choice=int(score_move(state,self.candidates,goal,self.one).argmin())
        if self.mode=='blind':
            choice=0
        elif (state['seen']<=4 and not self.track.proof and self.mode!='anchor') or (
            self.track.belief<.3 and self.gameplay%11==0 and self.mode!='anchor'):
            # A short, reversible movement supplies evidence about the player.
            k=(self.gameplay-1)//2
            axis=self.axes[k%len(self.axes)]
            sign=1 if self.gameplay%2==1 else -1
            request=np.zeros(2);request[axis]=.5*sign
            choice=int(np.argmin(cost*.12+np.square(self.candidates-request[None]).sum(-1)))
            meta['probe']=True
        key,n=int(self.keys[choice]),int(self.spans[choice])
        player=state['f'][state['me']]
        meta.update(position=player[:2].round(4).tolist(),speed=state['scale'].round(4).tolist(),
                    proof=int(state['proof']),belief=round(self.track.belief,3),
                    destination=goal,low=round(float(cost.min()),4),key=key,span=n,
                    bearing=self.candidates[choice].tolist())
        return [key]*n+[4]*(4-n),meta
