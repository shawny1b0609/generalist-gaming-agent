"""Compare horizontal pulses by projected overlap with moving units.
Every future action is tentative. Execute just the next decision.
"""
import numpy as np
ORDER=np.array([0,-1,1,-2,2,-3,3,-4,4],np.int32)

def route(rect,body,motor,held,cross,weights=None,depth=6,mode='predict',one_step=False):
    if weights is None:weights=-np.ones(len(cross),np.float32)
    # No reason to move if no other body approaches, except to arrest drift.
    x,y,w,h=body[:4]
    l,r=rect[0]+w*.50,rect[2]-w*.50
    leak=motor.memory if mode!='direct'else 0.
    gain=motor.speed if mode!='direct'else motor.base
    v=motor.velocity if mode!='direct'else 0.
    order=ORDER
    if one_step:
        # After a completed pulse the key is up. One extra press can move
        # by one measured distance, irrespective of how long we hold it.
        order=ORDER[:3]
        held=np.sign(np.sum(held,keepdims=True))
        l=x-np.floor((x-l+.12*gain)/gain)*gain
        r=x+np.floor((r-x+.12*gain)/gain)*gain
    for i in held:
        v=leak*v+gain*i;x=np.clip(x+v,l,r)
    if len(cross)==0 and abs(v)<.6:return 0,dict(leak=round(leak,2),valid=0)
    # Emit a pulse then coast through the rest of this four-frame reply.
    inp=np.sign(order)[:,None]*(np.arange(4)<np.abs(order)[:,None])
    v=np.array([v],np.float32);x=np.array([x],np.float32)
    n=len(order)
    scores=np.zeros(1,np.float32)
    plan=np.zeros(1,np.int32)
    discount=1.
    feasible=0
    for j in range(depth):
        z=x[:,None];dv=v[:,None]
        xs=[]
        for frame in range(4):
            dv=leak*dv+gain*inp[None,:,frame]
            z=np.clip(z+dv,l,r)
            xs.append(z)
        path=np.stack(xs,axis=2).reshape(-1,4)
        after=path[:,-1]
        ids=np.arange(len(path))%n
        val=np.repeat(scores,n)-discount*(.011*abs(order[ids]))
        if j:plan=np.repeat(plan,n)
        else:plan=ids
        if len(cross):
            times=np.arange(5+4*j,9+4*j,dtype=np.float32)[:,None]
            ox=cross[:,1]+times*cross[:,5]
            oy=cross[:,2]+times*cross[:,6]
            hits=(weights>0)&(cross[:,7]>=4.5+4*j)&(cross[:,7]<8.5+4*j)
            danger=(abs(oy-y)<.59*(cross[:,4]+h))&(weights<0)
            frames,cols=np.where(danger)
            if len(cols):
                gap=abs(path[:,frames]-ox[frames,cols])-.51*(w+cross[cols,3])
                risk=np.maximum(0,1.-gap/max(3.,.6*w))
                val-=discount*((gap.min(1)<0)*16.+2.5*risk.max(1))
                if not j:feasible=int((gap.min(1)>=0).sum())
            # A benefit should be scored only once, at its crossing time.
            if hits.any():
                cols=np.nonzero(hits)[0]
                take=np.clip(np.rint(cross[cols,7]).astype(int)-5-j*4,0,3)
                distance=abs(path[:,take]-ox[take,cols])
                target=.40*w+.17*cross[cols,3]
                val+=discount*((6.*(distance<=target)+2.*np.maximum(0.,1.-distance/np.maximum(w,12.)))*weights[cols]).sum(1)
        if j==depth-1:
            best=np.argmax(val)
            return int(order[plan[best]]),dict(leak=round(float(leak),2),valid=feasible,merit=round(float(val[best]),3))
        # Keep one best path per reachable position and momentum pair.
        xbins=np.rint((after-l)/max(1.,gain*.69)).astype(int)
        vbins=np.rint(dv.ravel()/max(1.,gain*.90)).astype(int) if leak>0 else 0
        bins=xbins*1024+vbins
        sorted_ids=np.argsort(-val,kind='stable')
        _,ind=np.unique(bins[sorted_ids],return_index=True)
        keep=sorted_ids[np.sort(ind)[:100]]
        x=after[keep];v=dv.ravel()[keep];scores=val[keep]
        plan=plan[keep]
        discount*=.84
    return 0,{}
