"""Calibrate which on-screen candidate obeys the controls.
Only the latest screenshot is decoded. The state contains a small position table
and evidence of responses to past keys, never a sequence of images.
"""
import numpy as np

def controls(layout,keys):
    left,right,down,up=layout['direction']
    return np.array([int(right in keys)-int(left in keys),int(down in keys)-int(up in keys)],dtype=np.float32)

def committed(layout,program,held,frame):
    if not program:return controls(layout,held.get('keys',[]))
    out=np.zeros(2,np.float32)
    for item in program:
        ticks=min(frame+4,item.get('end_frame',frame+4))-max(frame,item.get('start_frame',frame))
        if ticks>0:out+=controls(layout,item.get('keys',[]))*(ticks/4.)
    return out

def shortlist(f):
    if len(f)==0:return f
    # Prefer separated items to long rows of small stationary text.
    x=f[:,:2];dx=x[:,None]-x
    dist=np.square(dx).sum(-1)
    area=f[:,7]
    tight=(dist<.034**2).sum(1)-1
    locality=(dist<.073**2).sum(1)-1
    ratio=f[:,2:4].min(1)/f[:,2:4].max(1)
    repeated=(different(f[:,None],f)<.20).sum(1)
    rarity=1./np.maximum(1.,np.sqrt(repeated))
    score=(area**.31)*ratio**.32*rarity/(1.+.8*tight+.23*locality)
    return f[np.argsort(-score)[:42]]

def different(a,b):
    # Position is kept out of the appearance metric.
    tone=np.square(a[...,4:7]-b[...,4:7]).sum(-1)
    shape=np.log((a[...,2:4]+.003)/(b[...,2:4]+.003))
    ratio=np.log((a[...,7]+.00002)/(b[...,7]+.00002))
    return (tone*9.+np.square(shape).sum(-1)*1.7+.23*ratio*ratio)

def track_score(f,one):
    b=f[:,:2]
    area=np.sqrt(f[:,7])
    size=np.exp(-abs(np.log((area+.001)/.038)))
    aspect=f[:,2:4].min(1)/f[:,2:4].max(1)
    alike=(different(f[:,None],f)<.42).sum(-1)
    spread=np.square(b[:,None]-b).sum(-1)
    crowded=((spread<.075**2).sum(1)-1).astype(np.float32)
    edges=np.minimum(b,1-b).min(-1)
    mid=1.-np.linalg.norm(b-.5,axis=-1)
    boundary=np.clip(1.-edges/.08,0.,1.)
    priority=1.05*size+.5*aspect-.32*np.minimum(4,crowded)+.58*mid-.62*boundary-.58*np.log(alike)
    if one is not None:
        # In games where threats move down or to the left this is a weak
        # initial guess. A confirmed intervention outweighs it.
        side=b[:,1] if one==0 else 1-b[:,0]
        priority+=1.55*side+.58*(1.-abs(b[:,one]-.5))
    return priority.astype(np.float32)

def pair_cost(points,prev,velocity,dt):
    d=points[:,None,:2]-prev[None,:,:2]
    after=d-velocity[None]*dt
    appearance=different(points[:,None],prev[None])
    motion=np.minimum((after**2).sum(-1)*.56,(d**2).sum(-1))
    return appearance+motion*52./max(.5,dt),d,appearance

class Trace:
    def __init__(self,one=None):
        self.one=one
        self.reset()
    def reset(self):
        self.prev=None
        self.seen=0
        self.vector=np.zeros(2,np.float32)
        self.velocity=None
        self.t=0
        self.stride=np.full(2,.078,np.float32)
        self.samples=np.zeros(2,np.int32)
        self.best=None
        self.template=None
        self.belief=0.
        self.ident=0
        self.proof=0
    def update(self,x,frame,pending):
        # pending starts at this screenshot. Displacement since our preceding
        # screenshot is due to the preceding pending instruction.
        dt=(frame-self.t)/4
        if dt<=0 or dt>4:self.reset()
        f=shortlist(x)
        old=self.prev
        self.t=frame
        v=self.vector.copy()
        self.vector=np.asarray(pending,np.float32)
        if not len(f):
            self.prev=None
            self.best=None
            self.seen=0
            return None
        prior=track_score(f,self.one)
        n=len(f)
        vel=np.zeros((n,2),np.float32)
        age=np.ones(n,np.int32)
        steady=np.zeros(n,np.float32)
        evidence=np.zeros(n,np.float32)
        link=np.zeros(n,bool)
        match=np.zeros(n,bool)
        if old is not None:
            cost,d,app=pair_cost(f,old,self.velocity,dt)
            closest=cost.argmin(1)
            index=np.arange(n)
            # Validated one-to-one short tracks disambiguate similar objects.
            link=(cost[index,closest]<4.5)&(cost.argmin(0)[closest]==index)
            displacement=d[index,closest]/dt
            vel[link]=displacement[link]
            known=link&(self.age[closest]>=2)
            vel[known]=.55*displacement[known]+.45*self.velocity[closest[known]]
            age[link]=self.age[closest[link]]+1
            quiet=link&(np.linalg.norm(displacement,axis=1)<.005)
            steady[quiet]=self.steady[closest[quiet]]+1.
            # Infer the amount travelled per key from agreement across frames.
            # Multiple possible amounts allow for different display scales.
            pred=self.stride*v
            distances=(d/dt-pred[None,None,:])
            error=np.linalg.norm(distances/(.02+np.abs(pred)*.8),axis=-1)
            direction=np.linalg.norm(v)
            if direction>0:
                delta=d/dt
                along=(delta*v).sum(-1)/(direction**2)
                side=np.linalg.norm(delta-along[:,:,None]*v,axis=-1)
                positive=(along>.006)&(along<.34)&(side<.014+.51*along)
                bonus=np.where(positive,2.5-.6*error,-.64-np.minimum(1.8,error*.22))
            else:
                positive=error<.32
                bonus=np.clip(.15-.44*error,-1.,.15)
            # A stationary copy at the old position is negative evidence for
            # moving between two simultaneous objects (e.g. text on a panel).
            still=(np.linalg.norm(d,axis=-1)<.005)&(app<.28)
            switched=~still&(still.any(1)[:,None]|still.any(0)[None,:])
            likelihood=.86*self.evidence[None,:]+bonus-app*1.18-5.0*switched
            likelihood-=.41*(~link[:,None])
            likelihood[app>4.]= -30
            pick=likelihood.argmax(1)
            strength=likelihood[index,pick]
            evidence=np.clip(strength,-1,10)
            corroborate=(strength>1.45)&positive[index,pick]&(app[index,pick]<1.5)
            if direction and np.any(corroborate):
                top=int((strength+prior*.4).argmax())
                if corroborate[top]:
                    dx=d[top,pick[top]]/dt
                    for j in range(2):
                        if v[j] and dx[j]*v[j]>.005:
                            k=1./min(7,self.samples[j]+1)
                            self.stride[j]=np.clip((1.-k)*self.stride[j]+k*abs(dx[j]/v[j]),.012,.34)
                            self.samples[j]+=1
                    self.template=f[top].copy()
                    self.proof+=1
            match=corroborate
        final=prior+evidence+.11*np.minimum(4,age)-.39*np.minimum(6,steady)
        if self.template is not None:
            final+=2.3*np.exp(-different(f,self.template)*1.2)
        idx=int(final.argmax())
        self.prev,self.best,self.seen=f,idx,self.seen+1
        self.velocity,self.age,self.steady,self.evidence=vel,age,steady,evidence
        self.belief=float(evidence[idx])
        return dict(f=f,me=idx,flow=vel,age=age,steady=steady,prior=prior,confidence=evidence,
                    control=self.vector.copy(),scale=self.stride.copy(),seen=self.seen,proof=self.proof)
