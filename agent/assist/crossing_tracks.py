"""Short tracks of compact objects travelling toward a controllable body.
Different objects may move at different speeds or have unrelated appearances.
Only keep measured positions and coarse features, with a small gap allowance.
"""
import numpy as np
from .seen_traffic import linear_sum_assignment
from collections import deque

def fit(track):
    if len(track)<2:return np.zeros(2,np.float32)
    t=np.array([q[0]for q in track],np.float32)
    y=np.stack([q[1][:2]for q in track])
    t-=t.mean()
    return t@y/max(1.,float(t@t))

class Moving:
    def __init__(self,common=False):
        self.common=common
        self.aligned=False
        self.stream=deque(maxlen=36)
        self.history={}
        self.seq=0
    def prevailing(self,f,scale):
        while self.stream and f-self.stream[0][0]>128:self.stream.popleft()
        if len(self.stream)<6:return
        data=np.array([u for _,u in self.stream])
        v=np.median(data,0)
        if abs(v[1])<max(.25,1.7*abs(v[0]),scale*.002):return
        keep=np.linalg.norm(data-v,axis=1)<max(.65,.38*abs(v[1]))
        if keep.mean()<.68:return
        return np.mean(data[keep],axis=0)
    def update(self,f,rows,rect):
        dtmax=6
        scale=min(rect[2]-rect[0],rect[3]-rect[1])
        table={};used=set()
        keys=list(self.history.keys())
        if keys and len(rows):
            old=[self.history[k]for k in keys]
            times=np.array([f-q[-1][0]for q in old],np.float32)
            last=np.stack([q[-1][1]for q in old])
            speed=np.stack([fit(q)for q in old])
            guess=last[:,:2]+times[:,None]*speed
            # Admit larger displacements while the velocity is unknown.
            init=np.array([len(q)==1 for q in old])
            gate=np.where(init,scale*.062*times,np.minimum(scale*.13,last[:,2:4].mean(1)*.71+times*1.6))
            stream=self.prevailing(f,scale) if self.common else None
            if stream is not None:
                # A fresh track has no velocity. In a coherent stream use
                # the measured flow to predict its next position. Established
                # stationary or moving tracks always use their own motion.
                guess[init]+=times[init,None]*stream
                gate[init]=np.maximum(.046*scale, np.linalg.norm(stream)*times[init]*.48)
            d=np.linalg.norm(guess[:,None]-rows[None,:,:2],axis=-1)
            shape=np.abs(np.log(last[:,None,2:4]/rows[None,:,2:4])).max(-1)
            tone=np.linalg.norm(last[:,None,4:7]-rows[None,:,4:7],axis=-1)
            cost=d/np.maximum(1.,gate[:,None])+.39*shape+.0035*tone
            cost[(shape>1.)|(tone>148.)|(d>gate[:,None])|(cost>1.34)]=1e8
            # Leaving a track unmatched is preferable to stealing a
            # different object when another one disappears.
            full=np.c_[cost,np.full((len(keys),len(keys)),1.08)] if stream is not None else cost
            for i,j in zip(*linear_sum_assignment(full)):
                if j>=len(rows) or cost[i,j]>=1e7:continue
                k=keys[i];q=self.history[k]
                q.append((f,rows[j]))
                while len(q)>2 and f-q[0][0]>11:q.popleft()
                if self.common and len(q)>=3 and abs(speed[i,1])>max(scale*.0017,1.45*abs(speed[i,0])):
                    self.stream.append((f,fit(q)))
                table[k]=q;used.add(j)
        for k,seq in self.history.items():
            if k not in table and len(seq)>=2 and f-seq[-1][0]<=dtmax:table[k]=seq
        for j,obj in enumerate(rows):
            if j in used:continue
            self.seq+=1
            table[self.seq]=deque([(f,obj)],maxlen=8)
        self.history=table

    def incoming(self,body,f,rect,limit=32):
        x,y,w,h=body[:4]
        low=min(rect[2]-rect[0],rect[3]-rect[1])*.00095
        out=[]
        consensus=None
        if self.aligned and self.common:
            center=self.prevailing(f,min(rect[2]-rect[0],rect[3]-rect[1]))
            if center is not None:
                dx=np.array([v[0]for _,v in self.stream])
                # A temporary merge with another sprite can pull a centroid
                # sideways. Shrink this estimate only if most independent
                # movements are aligned and dispersion is very small.
                if np.quantile(abs(dx),.8)<.075*abs(center[1]):
                    consensus=float(np.median(dx))
        for k,seq in self.history.items():
            if len(seq)<2:continue
            stamp,row=seq[-1]
            if stamp-seq[0][0]<2:continue
            vx,vy=fit(seq)
            if abs(vy)<max(low,abs(vx)*.24) or abs(vy)>max(rect[2]-rect[0],rect[3]-rect[1])*.084:continue
            if consensus is not None and abs(vx-consensus)<.31*abs(vy):
                vx=consensus+.13*(vx-consensus)
            ox,oy=row[:2]+(f-stamp)*np.array([vx,vy])
            if abs(oy-y)<.4*h and abs(row[1]-seq[0][1][1])<.38*h:continue
            width,height=np.median([r[1][2:4]for r in seq],0)
            dt=(y-oy)/vy
            if dt>limit+.5*(h+height)/abs(vy) or dt<-.5*(h+height)/abs(vy):continue
            if min(width,height)<min(w,h)*.15:continue
            out.append((k,ox,oy,width,height,vx,vy,dt))
        return np.array(sorted(out,key=lambda v:v[-1])[:24],np.float32).reshape(-1,8)
