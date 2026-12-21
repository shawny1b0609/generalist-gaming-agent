"""Check for a second purpose of an object without changing its appearance,
danger zone or identity. Only influence the choice among visible objects.
"""
from collections import Counter
import math

class Refills:
    def __init__(self):
        self.sign=Counter()
        self.restart()
    def restart(self):
        self.prev=None
        self.base=None
        self.recent={}
        self.used=-100
        self.granted=0
        self.met=0
        self.completed=0
        self.current=None
        self.got=None
        self.urgent_until=-1
    def emergency(self,f,level,changed):
        if self.got is not None or (level is not None and level>.88):
            self.urgent_until=-1
        if changed or (level is not None and level<.28):
            self.urgent_until=f+15
        if f>self.urgent_until or not self.sign:return
        idx,wins=self.sign.most_common(1)[0]
        if wins>=2 and wins>1.5*(sum(self.sign.values())-wins):
            return idx
    def observe(self,f,point,size,cargo,level):
        self.got=None
        prev=self.prev
        self.prev=None
        if cargo is not None and cargo>0:self.completed=f
        if level is None:return
        self.current=level
        if self.base:
            stamp,i,z=self.base
            if f-stamp>12 or cargo!=0:self.base=None
            elif level-z>.06:
                self.sign[i]+=1
                self.base=None
                self.got=i
                self.used=f
        if not prev or cargo!=0:return
        when,center,idx,before,w=prev
        if not 0<f-when<=8 or before is None:return
        if math.dist(center,point[:2])>.50*(size+w):return
        if f-self.recent.get(idx,-100)<22:return
        self.recent[idx]=f
        if level-before>.06:
            self.sign[idx]+=1
            self.got=idx
            self.used=f
            self.base=None
        else:self.base=(f,idx,before)
    def plan(self,f,row,level):
        idx=int(row[-2])
        self.prev=f,tuple(row[:2]),idx,level,(row[2]+row[3])*.5
    def permitted(self,f,n,level,kind):
        if f-self.used<20:return False
        if self.granted>f:return True
        if kind=='budget':
            # A bounded optional detour per trip or per brief interval.
            return f-self.met>=104 or self.completed>self.met
        if level is None:return False
        # A low reading permits another test of an unconfirmed benefit.
        if level<.58:return True
        if self.sign[n]>=2 and level<.80:return True
        if self.sign[n]>=1 and level<.71:return True
        return level<.77 and (f-self.met>=96 or self.completed>self.met)
    def commit(self,f):
        if self.granted<=f:
            self.met=f
            self.granted=f+28
