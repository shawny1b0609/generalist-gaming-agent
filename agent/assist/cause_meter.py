"""Is touching an object of this appearance followed by an inventory increase?
Only downgrade a *purpose*, never delete the appearance or say that it is bad.
Only use observations and the prior chosen instance. Control delay is implicit:
a pass counts only if a contact was seen after the choice.
"""
from collections import Counter
import math

class Contact:
    def __init__(self):
        self.yes=Counter()
        self.no=Counter()
        self.clear()
    def clear(self):
        self.previous=None
        self.due=None
        self.latest={}
        self.event=None
    def prefer_other(self,n):
        # A crowded contact can produce an accidental gain. A repeated
        # absence and at least two successes with other looks are needed.
        return (self.no[n]>=3+4*self.yes[n] and
                sum(self.yes.values())-self.yes[n]>=2)
    def test(self,f,p,w,value):
        """p is a visible player center, w its characteristic size. Only a
        transition from an empty gauge is evidence about what can fill it."""
        self.event=None
        if value is None or p is None:
            self.due=None
            self.previous=None
            return
        now=self.previous
        self.previous=None
        if self.due:
            t,n=self.due
            if f-t>12 or f<=t:
                self.due=None
            elif value>0:
                self.yes[n]+=1
                self.due=None
                self.event=[n,1]
            elif f-t>=8:
                self.no[n]+=1
                self.due=None
                self.event=[n,0]
        if not now:return
        t,before,idx,loc,size=now
        if not 0<f-t<=8 or f-self.latest.get(idx,-100)<24:return
        x,y=before
        dx=p[0]-x;dy=p[1]-y
        if dx*dx+dy*dy>(w*2.7)**2:return
        k=max(0.,min(1.,((loc[0]-x)*dx+(loc[1]-y)*dy)/max(.0001,dx*dx+dy*dy)))
        d=math.hypot(x+dx*k-loc[0],y+dy*k-loc[1])
        if d>.36*(size+w):return
        self.latest[idx]=f
        if self.due:
            if self.due[1]!=idx:self.due=None
            return
        if self.event is not None:return
        if value>0:
            self.yes[idx]+=1
            self.event=[idx,1]
        else:self.due=(f,idx)
    def plan(self,f,p,idx,loc,size):
        self.previous=(f,tuple(p[:2]),int(idx),tuple(loc[:2]),float(size))
    def record(self):
        return {str(i):[self.yes[i],self.no[i]] for i in sorted(set(self.yes)|set(self.no))}
