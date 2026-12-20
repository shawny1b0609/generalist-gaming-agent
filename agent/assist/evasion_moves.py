"""Compare possible movements before deciding where to go.
Independent of image appearance: the observer supplies body, travel per
decision, current input, and each approaching object's path and half-width.
Pixel units throughout. Positive y points down. No keys or game identifiers.
"""
import numpy as np

COMMANDS=np.array([[0.,0.]]+[[a*f,b*f]for f in (1.,.5,.25)for a in (-1,0,1)for b in (1,0,-1)if a or b],np.float32)
def limits(commands,pace):
    return ((np.abs(commands)==0)|(pace[None]>0)).all(1)
def step_origin(x,r,pace,direction,lo,hi):
    return np.clip(x+pace*direction,lo+r,hi-r)
def paths(x,r,pace,commands,begin,end,lo,hi):
    dt=(np.arange(begin,end+1,dtype=np.float32)/4)[None,:,None]
    span=np.minimum(dt,np.abs(commands[:,None,:]))*np.sign(commands[:,None,:])
    return np.clip(x[...,None,None,:]+pace*span,lo+r,hi-r)

def gaps(path,obs,radii):
    delta=np.abs(path[...,None,:]-obs)-radii
    return np.max(delta,axis=-1).min(-1)

def routes(body,r,pace,running,lo,hi,trajectories,other_radii,commands=COMMANDS):
    valid=limits(commands,pace)
    a=commands[valid]
    init=step_origin(body,r,pace,running,lo,hi)
    p=paths(init,r,pace,a,1,4,lo,hi)
    after=p[:,-1,:]
    if len(other_radii)==0:
        return a,after,np.full(len(a),60.),np.full(len(a),60.),np.ones(len(a))
    # p[A,4,2], then continue with one of the cardinal or diagonal moves.
    later=commands[:9][limits(commands[:9],pace)]
    q=paths(after,r,pace,later,1,8,lo,hi)
    clearance=r+other_radii
    first=gaps(p,trajectories[4:8],clearance).min(-1)
    second=gaps(q,trajectories[8:16],clearance).min(-1)
    return a,after,first,np.minimum(first,second.max(1)),(second>=0).mean(1)

def rank(body,r,pace,running,lo,hi,trajectories,other_radii,goal=None):
    a,after,now,then,options=routes(body,r,pace,running,lo,hi,trajectories,other_radii)
    unit=max(1.,np.max(r))
    if goal is None:utility=-np.linalg.norm(a,axis=-1)*.14
    else:utility=-np.linalg.norm((after-goal),axis=-1)/max(1.,np.max(pace))
    # Explicit preference for an immediate safe option, then a safe continuation.
    # Leave similar safe choices open for the approach or collection tool.
    d=np.minimum(now,then)
    safety=8*np.minimum(now/unit,0.)+3*np.minimum(d/unit,0.)+np.clip(d/unit,0,.84)
    quality=safety+options*.18+.29*utility
    if now.max()>=0:quality[now<0]=-1.e6
    if then.max()>=0:quality[then<0]=-1.e6
    k=quality.argmax()
    return a[k],dict(now=round(float(now[k]),2),next=round(float(then[k]),2),idle=round(float(now[0]),2),
                 viable=int((then>=0).sum()),options=len(a))

def coast(net,body,r,pace,running,lo,hi,trajectories,other_radii,goal=None):
    import torch
    from .contact_model import objectives
    span=hi-lo
    task=torch.tensor(np.concatenate(((body-lo)/span,r/span,pace/span,running))[None],dtype=torch.float32)
    z=np.zeros((1,14,7),np.float32)
    if len(other_radii):
        until=trajectories[7]
        displacement=(until-trajectories[3])
        start=until-2.*displacement
        seq=np.argsort(np.abs(until-body).max(1))[:14]
        z[0,:len(seq),:6]=np.concatenate(((start-lo)/span,other_radii/span,displacement/span),1)[seq]
        z[0,:len(seq),6]=1.
    with torch.inference_mode():
        value=objectives(net,task,torch.from_numpy(z))[0].numpy().copy()
    value[~limits(COMMANDS,pace)]=-1.e6
    k=int(value.argmax())
    return COMMANDS[k],dict(now=round(float(value[k]),4),idle=round(float(value[0]),4))
