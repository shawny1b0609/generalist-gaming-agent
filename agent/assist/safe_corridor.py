"""Search for open routes using only the reported threats, body and controls.
The prediction is a hint. Recompute at the next decision after the game moves.
No board dimensions, directions of traffic or movement types are assumed.
"""
import numpy as np
from .evasion_moves import COMMANDS,limits,step_origin

def extend(p,frames):
    if len(p)>=frames:return p[:frames]
    # Extend the last measured trend, never infer new objects.
    slope=(p[-1]-p[-5])*.25
    tail=p[-1:]+slope*np.arange(1,1+frames-len(p),dtype=np.float32)[:,None,None]
    return np.concatenate((p,tail))

def solve(body,r,pace,running,lo,hi,traj,other_radii,goal=None,depth=7,width=48,
          size_factor=1.,cost_factor=1.,actions=COMMANDS,feedback=None):
    allow=limits(actions,pace)
    moves=actions[allow]
    raw_idx=np.flatnonzero(allow)
    span=np.maximum(hi-lo,1.)
    eps=max(1.,float(min(r))*.21)
    margins=np.maximum(size_factor*(r+other_radii),1.)
    predicted=extend(traj,4*(depth+1))
    lower=lo+r;upper=hi-r
    x=step_origin(body,r,pace,running,lo,hi)[None]
    basis=pace[None,None]*np.minimum(np.arange(1,5,dtype=np.float32)[None,:,None]*.25,np.abs(moves)[:,None])*np.sign(moves)[:,None]
    length=np.linalg.norm(moves,axis=1)
    penalty=length*.052*cost_factor
    n=len(moves)
    # A state cell is one frame's movement. Keep different routes to each
    # region when the positions are distinct. Idle is one legal move.
    scale=np.maximum(1.,pace*.21)
    weights=np.array([0.],np.float32)
    first=np.zeros(1,dtype=np.int32)
    bottleneck=np.full(1,1.e4,np.float32)
    importance=1.
    seen=0
    for i in range(depth):
        paths=np.clip(x[:,None,None,:]+basis,lower,upper).reshape(-1,4,2)
        post=paths[:,-1]
        # Cull objects that cannot possibly meet the reachable tube this step.
        future=predicted[4*(i+1):4*(i+2)]
        mask=(((future>paths.min((0,1))-margins-4*eps)&(future<paths.max((0,1))+margins+4*eps)).all(-1)).any(0)
        if mask.any():
            selected=future[:,mask];rad=margins[mask]
            horizontal=np.abs(paths[:,:,None,0]-selected[None,:,:,0])-rad[None,None,:,0]
            vertical=np.abs(paths[:,:,None,1]-selected[None,:,:,1])-rad[None,None,:,1]
            gaps=np.maximum(horizontal,vertical).min(-1)
            gap=gaps.min(1)
        else:gap=np.full(len(paths),eps*5,np.float32)
        # Reward clearance within a useful margin. A future violation has
        # less weight than a collision in the immediate course.
        cost=12.*(gap<0.)+np.minimum(-np.minimum(gap/eps,0.),4.)*4.+np.clip(1.-gap/(eps*3.),0.,1.)
        if i==0:
            now=gap.copy()
            first=np.arange(n)
            risk=np.zeros(n,np.float32)
            if feedback is not None:risk=feedback[raw_idx]
        else:
            first=np.repeat(first,n)
            risk=0.
        risk=risk+cost
        if goal is not None:
            dist=np.linalg.norm(post-goal,axis=1)/max(1.,float(np.max(pace)))
            risk+=.36*np.minimum(dist,16.)
        value=np.repeat(weights,n)-importance*(risk+np.tile(penalty,len(x)))
        worst=np.minimum(np.repeat(bottleneck,n),gap)
        seen+=len(value)
        if i==depth-1:break
        grid=np.rint((post-lower)/scale).astype(np.int32)
        bins=grid[:,0]*8192+grid[:,1]
        order=np.argsort(-value,kind='stable')
        _,unique=np.unique(bins[order],return_index=True)
        keep=order[np.sort(unique)[:width]]
        first=first[keep];weights=value[keep];x=post[keep];bottleneck=worst[keep]
        importance*=.79
    k=np.argmax(value)
    j=first[k]
    return moves[j],dict(now=round(float(now[j]),2),next=round(float(worst[k]),2),idle=round(float(now[0]),2),
        options=n,tries=seen,depth=int(depth),cost=round(-float(value[k]),3))
