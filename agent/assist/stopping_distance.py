"""Choose a steering horizon from measured braking time.
Compare the whole swept segment, including crossings between observations.
This procedure only ranks permitted pulses and never issues inputs.
"""
import numpy as np
from .control_law import integrate
from .find_family import norm

def horizon(params,unit,v,size):
    rho,gain,lag,cap,diag,brake=params
    if rho<.63:return 4
    stop=norm(v)/(max(1.,gain*unit)+.36*norm(v)*(1.-rho))
    return min(11,max(6,int(round(4+min(stop,7.)))))

def choose(commands,params,u,velocity,pos,current,rect,size,threats,target,up,method):
    l,t,r,b=rect
    lo=np.array([l,t])+size
    hi=np.array([r,b])-size
    samples=len(commands)
    steps=horizon(params,u,velocity,size)
    danger='guard'in method
    rank=np.zeros(samples)
    contact=np.zeros(samples)
    best_approach=np.full(samples,1.e5)
    moving=threats[np.argsort(norm(threats[:,:2]-pos))[:10]]if len(threats)else None
    if moving is not None:
        rad=1.26*size+.44*moving[:,2:4].mean(1)
        motion=4.*moving[:,4:6]
        threat_start=moving[:,:2]+motion
    focus=None if target is None else float(max(target[2:4]))*.38+size
    for j in range(steps):
        # Compare early turns and early braking, then hold each later choice
        # longer to span a useful distance without a combinatorial search.
        stage=0 if j<(2 if steps>=7 else 1)else 1 if j<max(2,steps//2)else 2
        action=commands[:,stage]
        velocity=u*integrate(params,velocity/u,current,action)
        before=pos
        after=before+velocity
        pos=np.clip(after,lo,hi)
        leave=norm(pos-after)
        rank+=leave*.47
        if target is None:rank+=.033*norm(pos-(lo+hi)/2)
        else:
            gap=(pos[:,1]-t) if up else norm(pos-target[:2])
            best_approach=np.minimum(gap,best_approach)
            rank+=.14*gap+.21*best_approach
            rank-=(best_approach<=focus)*size*1.7
        if moving is not None:
            start=before[...,None,:]-threat_start
            delta=(pos-before)[:,None,:]-motion
            sq=np.maximum((delta*delta).sum(-1),.01)
            at=np.clip(-(start*delta).sum(-1)/sq,0.,1.)
            gap=norm(start+at[...,None]*delta)
            clearance=gap-rad
            # Keep a buffer for motion error while preserving narrow passages.
            rank+=np.sum(np.maximum(0.,.7*rad-clearance),axis=1)*(1.55*.87**j)
            if danger:
                strength=np.maximum(0.,.22-clearance/np.maximum(rad,1.))
                contact=np.maximum(contact,np.minimum(1.,strength.max(1)*3.)*(.92**j))
            threat_start=threat_start+motion
        rank+=norm(action-current)*(.053*size)
        current=action
    if target is not None:rank+=.33*best_approach
    rank+=contact*u*1.7
    k=int(np.argmin(rank))
    return commands[k,0].astype(int),dict(look=steps,safe=int((contact==0).sum())if danger else None)
