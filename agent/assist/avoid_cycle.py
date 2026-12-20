"""Use a different viable action on repeated decision sequences.

Never read a score or a game identifier. We retain signatures, the pending
control and visit counts for one game. Static pictures by themselves cannot
trigger alternative actions.
"""
import numpy as np,zlib
class Revisit:
    def __init__(self):
        self.records={}
        self.time=0
        self.distinct=0
        self.last=None
        self.streak=0
        self.changed=-100
        self.count=0
        self.period=0

    def decide(self,obs,pending,utility,actions,limit=.085):
        t=self.time
        self.time+=1
        crc=zlib.crc32(obs.image)
        key=(crc,tuple(int(round(4*v))for v in pending))
        arg=int(utility.argmax())
        if crc==self.last:
            return arg
        self.last=crc
        seen=self.records.get(key)
        if seen is None:
            self.records[key]=seen=[t,np.zeros(len(utility),np.int16),0]
            self.streak=0
            self.distinct+=1
        else:
            period=t-seen[0]
            if period>=4:
                self.streak=(self.streak+1 if abs(self.period-period)<=1 else 1)
                self.period=period
            else:
                self.streak=0
        count=seen[1]
        # A brief sequence of different observations must recur with the same
        # delay. Vary only one command, then let the controller react to it.
        if self.streak>=3 and self.distinct>=5 and t-self.changed>4 and count[arg]:
            margin=utility[arg]-utility
            legal=np.flatnonzero((margin<=limit)&(count<count[arg]))
            if len(legal):
                distance=np.abs(actions[legal]-actions[arg]).sum(axis=-1)
                value=utility[legal]+limit*(.4*distance-.88*count[legal])
                arg=int(legal[value.argmax()])
                self.changed=t
                self.streak=0
                self.count+=1
                seen[2]+=1
        count[arg]+=1
        seen[0]=t
        return arg
