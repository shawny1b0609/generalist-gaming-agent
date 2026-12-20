"""Motion after occlusion or first entry into a cross-flow field.
Use the observed local direction, then check conservation of the leading
edge of each previously moving region. Do not treat every mark as traffic."""
from collections import deque
import numpy as np

def watch(body,pred,radii):
    if not body.previous:return pred,radii
    j=body.j;l=1-j
    things,velocity,age=body.previous
    if not hasattr(body,'observed_flow'):
        body.observed_flow=deque(maxlen=128)
        body.forward_edges=[]
    previous=body.forward_edges
    body.forward_edges=[]
    vx=velocity[:,j]
    vy=velocity[:,l]
    active=(age>=1)&(np.abs(vy)>.4)&(np.abs(vy)>np.abs(vx)*1.9)
    for i in np.flatnonzero(active):
        v=things[i];u=vy[i]
        if age[i]>=2 and abs(vx[i])<.6 and v[l+2]>1.15*body.size[l]:
            body.observed_flow.append((body.tick,v[j],v[j+2],u,v[l+2]))
        lead=v[l]+.5*np.sign(u)*v[l+2]
        body.forward_edges.append((body.tick,v[j],lead,u,v[j+2],v[l+2]))
    if not len(body.observed_flow):return pred,radii
    prior=np.asarray(body.observed_flow,np.float32)
    prior=prior[body.tick-prior[:,0]<105]
    if not len(prior):return pred,radii
    extra=[];sizes=[]
    for i in np.flatnonzero(~active):
        v=things[i]
        if v[l+2]<1.03*body.size[l] or v[j+2]>.15*(body.hi[j]-body.lo[j]):continue
        compatible=(np.abs(prior[:,1]-v[j])<np.maximum(4.,.69*prior[:,2]))&(
                    np.abs(np.log(np.maximum(1,v[j+2])/prior[:,2]))<.48)
        near=prior[compatible]
        if len(near)<3:continue
        sign=np.sign(np.median(near[:,3]))
        if not sign or np.mean(near[:,3]*sign>0)<.84:continue
        speed=float(np.median(near[:,3]))
        lead=v[l]+.5*sign*v[l+2]
        gap=lead-body.lo[l] if sign>0 else body.hi[l]-lead
        arrival=gap<=abs(speed)*5+.91*np.median(near[:,4])
        parent=None
        for t,x,last,u,width,length in previous:
            df=body.tick-t
            if not 1<=df<=10 or sign*u<=0:continue
            if abs(x-v[j])>.64*max(width,v[j+2]):continue
            error=abs((lead-last)-speed*df)
            if error>max(5.,.35*v[l+2],abs(speed)*df*.52):continue
            if parent is None or error<parent[0]:parent=(error,t,last)
        if not arrival and parent is None:continue
        if parent is not None:
            _,t,last=parent
            speed=.58*speed+.42*(lead-last)/(body.tick-t)
        motion=np.zeros(2,np.float32);motion[l]=speed
        path=v[None,:2]+np.arange(1,1+len(pred),dtype=np.float32)[:,None]*motion
        extra.append(path);sizes.append(v[2:4]*.5)
        body.forward_edges.append((body.tick,v[j],lead,speed,v[j+2],v[l+2]))
        name='front_split'if parent is not None else 'new_edge'
        body.events[name]=body.events.get(name,0)+1
    if extra:
        pred=np.concatenate([pred,np.stack(extra,axis=1)],axis=1)
        radii=np.vstack([radii,np.array(sizes,np.float32)])
    return pred,radii
