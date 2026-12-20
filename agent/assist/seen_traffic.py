"""Past-only motion table for detected units. No pixels are retained.
Match nearby detections, allowing a constant drift between observations.
Normalize displacement across rows with unequal receipt times.
"""
import numpy as np
from collections import deque
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    def linear_sum_assignment(dist):
        # A notebook without the optional optimizer can still associate
        # the nearest pairs without assigning one unit to two tracks.
        rows,cols=[],[]
        for k in np.argsort(dist.ravel()):
            i,j=divmod(int(k),dist.shape[1])
            if dist[i,j]>=1.e8:break
            if i not in rows and j not in cols:
                rows.append(i);cols.append(j)
        return rows,cols

class Traffic:
    def __init__(self):
        self.tracks={}
        self.next=1
        self.time=None
    def advance(self,f,centers,gate):
        assert self.time is None or f>self.time
        tracks={}
        inherited=set()
        if self.tracks and len(centers):
            dt=f-self.time
            ids=list(self.tracks)
            pred=np.stack([self.at(k,f)for k in ids])
            prev=np.stack([z[-1][1]for z in self.tracks.values()])
            dist=np.linalg.norm(pred[:,None]-centers[None],axis=2)
            offset=np.linalg.norm(prev[:,None]-centers[None],axis=2)
            disallow=offset>dt*gate
            dist[disallow]=1.e8
            rr,cc=linear_sum_assignment(dist)
            for j,c in zip(rr,cc):
                k=ids[j]
                if dist[j,c]>max(dt*gate*(.6 if len(self.tracks[k])>=2 else 1.),4.):continue
                track=self.tracks[k]
                track.append((f,centers[c]))
                tracks[k]=track
                inherited.add(c)
        for c,p in enumerate(centers):
            if c not in inherited:
                tracks[self.next]=deque([(f,p)],maxlen=25)
                self.next+=1
        self.tracks=tracks;self.time=f
    def drift(self,k,steps=8):
        q=self.tracks[k]
        if len(q)<2:return np.zeros(2,dtype=np.float32)
        b,p=q[-1]
        a,t=next(v for v in q if v[0]>=b-steps)
        if a==b:a,t=q[-2]
        return (p-t)/(b-a)
    def at(self,k,f):
        t,p=self.tracks[k][-1]
        return p+self.drift(k,4)*(f-t)
    def predict(self,steps=8):
        dt=np.arange(1,17,dtype=np.float32)[:,None]
        if not self.tracks:return np.empty((16,0,2),np.float32)
        return np.stack([q[-1][1]+dt*self.drift(k,steps) for k,q in self.tracks.items()],1)
