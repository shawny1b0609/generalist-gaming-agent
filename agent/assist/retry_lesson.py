"""Learn from an abrupt return to an old starting position.
Only the agent's measured body, movement and commands enter this tool.
Keep a small local record of unsuccessful routes. Never treat the return
itself as a score, and never discard an action globally.
"""
from collections import deque
import numpy as np
from .piece_motion import norm
from .move_legal import directions

class Returns:
    def __init__(self):
        self.origin=None;self.recent=deque(maxlen=24)
        self.avoid=deque(maxlen=52);self.lengths=deque(maxlen=16)
        self.start=0;self.returns=0;self.matches=0
        self.last=0;self.crossed=False;self.appended=0
    def observe(self,state,f):
        pos=state['avatar'][:2];r=state['avatar'][2]
        active='collect' if state['role']=='collect' else state['role']
        if self.origin is None:
            self.origin=pos.copy();self.start=f
        if self.recent:
            time,previous,_,_,move=self.recent[-1]
            dt=(f-time)/4
            reach=np.maximum(.003,norm(move))
            jumped=norm(pos-previous-move*min(dt,2.))>max(r*3.,.054,reach*.92)
            returned=norm(pos-self.origin)<max(r*1.34,.015)
            far=norm(previous-self.origin)>max(4.5*r,.08)
            if jumped and returned and far and dt<=8 and f-self.start>=16:
                self.returns+=1
                self.lengths.append(f-self.start)
                # The last interval is already committed. Mark earlier decisions
                # close enough to the failure to change its outcome.
                if not self.crossed:
                    for tm,loc,role,action,move in self.recent:
                        d=(f-tm)//4
                        if 2<=d<=7:
                            self.avoid.append((loc,role,action,move,d))
                            self.appended+=1
                self.start=f;self.last=f
                self.recent.clear();self.crossed=False
            # Do not make a successful approach a negative example.
            if self.recent and self.recent[-1][2]=='deliver' and active=='collect' and not jumped:
                self.crossed=True
        return self.returns
    def bias(self,state,keys):
        pos=state['avatar'][:2];r=state['avatar'][2]
        vel=state['committed']
        loss=np.zeros(len(directions))
        if self.avoid:
            scale=max(.018,r*1.4)
            for loc,role,action,motion,d in self.avoid:
                if role!=state['role']:continue
                dev=np.sum(((loc-pos)/scale)**2)+np.sum(((vel-motion)/max(.016,r))**2)
                if dev>=3.:continue
                loss[action]=max(loss[action],np.exp(-dev*.6)*(.21 if d<=5 else .11))
            if loss.max()>.015:self.matches+=1
        return loss[keys]
    def record(self,state,f,action):
        self.recent.append((f,state['avatar'][:2].copy(),state['role'],action,state['committed'].copy()))
    def note(self):
        return dict(resets=self.returns,marks=self.appended,matches=self.matches)
