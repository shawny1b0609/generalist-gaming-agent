"""The reader picked an actual displayed exemplar, not the average of
every patch in its appearance cluster. Keep that identity and the other
members as competing explanations for a similar looking region.
"""
import numpy as np
from .piece_groups import desc
from .piece_motion import norm

def exemplar(roles,specific=False):
    roles=dict(roles)
    for key in ('self','drop'):
        if key not in roles or not roles[key].get('raw'):continue
        q=roles[key]
        examples=np.asarray(q['raw'],np.float32)
        features=desc(examples)
        roles[key]=dict(q,prototype=features[0].tolist())
        if specific:roles[key]['instance']=features.tolist()
    return roles

def rank(f,z,role,prev,step,motion):
    samples=np.asarray(role['instance'])
    diff=z[:,None]-samples[None]
    distance=norm(diff[:,:,:3])+norm(diff[:,:,3:])*.69
    raw=distance[:,0]
    estimate=raw.copy()
    # The identity must be close even if its hue changes on contact with a
    # second item. Use shape and the short reachable neighbourhood as well.
    if prev is not None and 0<step<=16:
        pos=f[:,:2]
        predicted=prev[:2]+motion*(step/4.)
        separation=norm(pos-predicted)
        vicinity=np.clip(1.-separation/(.075+.025*step/4.),0.,1.)
        shape=norm(diff[:,0,3:])
        support=np.minimum(1.6,np.maximum(raw-.45,0.))*(1.-np.minimum(.85,shape*.42))
        estimate-=vicinity*support
        estimate+=np.minimum(.76,separation*2.35)
    if len(samples)>1:
        others=distance[:,1:].min(1)
        estimate+=np.clip((raw-others)*.6,0.,1.25)
    return estimate
