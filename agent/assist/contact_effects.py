"""Learn when one more contact still changes the controlled object.
Input is per-episode sensory evidence, including uncertainty. No fixed
colors, object identities, score, count labels or capacity are assumed.
"""
import math
from collections import deque
from statistics import median

def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])

def closest(a,b,point):
    x=b[0]-a[0]
    y=b[1]-a[1]
    f=((point[0]-a[0])*x+(point[1]-a[1])*y)/max(1.e-10,x*x+y*y)
    t=max(0.,min(1.,f))
    return math.hypot(a[0]+x*t-point[0],a[1]+y*t-point[1])

class Effects:
    """The visible change associated with a pickup is learned locally.
    A single miss cannot set the upper limit. Newly confirmed changes can
    reverse a mistaken belief. Uncertain states retain the normal choice.
    """
    def __init__(self):
        self.neutral=deque(maxlen=45)
        self.one=deque(maxlen=30)
        self.level=None
        self.max_seen=0
        self.higher_since=-100
        self.attach_at=None
        self.suspected=False
        self.last_value=None
        self.cutoff=-100
        self.retry_later=-100
        self.rejected={}
        self.events=[]
        self.last=-100
        self.body=None
        self.target=None
        self.touch=None
        self.recent=-100
        self.finished=-100
        self.filled=-100
        self.low=0
        self.zero=0
        self.change=None
        self.confirm=0
        self.prev_seen=-100
        self.crossed=False
        self.sampled=False
        self.intent=False
        self.committed=None
        self.attempt=-100
        self.inquiry={}
        self.used_attempt=False
        self.verified_trip=False

    def allows(self,n):
        if n is None:return None
        if n<=0 or n<self.max_seen:return True
        if self.rejected.get(n,0)>=2:return False
        return None

    def perceive(self,t,b,spot,home,cue):
        self.change=None
        if b is None or home is None or cue is None or not math.isfinite(cue):return None
        if t<=self.last:return self.level
        if t-self.last>16:
            self.target=self.body=self.touch=None
            self.intent=False
        prev=self.body
        earlier=self.target
        self.last=t
        self.body=b
        if spot is not None and distance(spot,b)>.85*(b[2]+spot[2]):
            self.target=spot
            self.prev_seen=t
        elif t-self.prev_seen>20:self.target=None
        prior=self.level
        # Look for contact with something that was not part of our own sprite.
        if prev is not None and earlier is not None and distance(b,prev)<.22:
            total=b[2]+earlier[2]
            gap=closest(prev,b,earlier)
            if gap<1.65*total+.005:
                self.recent=t
            if prior and gap<.82*total and self.touch is None and t-self.finished>=8:
                self.touch=(prior,earlier,t)
        jumped=spot is not None and earlier is not None and distance(spot,earlier)>max(.041,spot[2]*3.)
        if not self.neutral:
            self.neutral.append(cue)
            self.level=0
            return 0
        base=median(self.neutral)
        value=cue-base
        previous_value=self.last_value
        self.last_value=value
        new_object=t-self.recent<=8 and jumped
        if value<.040 and prior in (0,None)and t-self.recent>8:self.neutral.append(cue)
        attached=spot is not None and distance(b,spot)<.59*(b[2]+spot[2])
        if not self.one and new_object and value>.061:
            self.one.append(value)
        if not self.one:return None
        step=median(self.one)
        if step<.042:return None
        ratio=max(0.,value/step)
        sensed=int(math.floor(ratio+.5))
        if sensed>self.max_seen+1:sensed=self.max_seen+1
        # Count only a persistent appearance or replacement at contact.
        if sensed==0:
            self.zero+=1
            near_base=distance(b,home)<(b[2]+home[2])*1.6+.014
            if self.zero>=2 or near_base or jumped or (prev is not None and distance(prev,b)>.17):
                self.level=0
                self.used_attempt=False
                self.verified_trip=False
                self.touch=None
                self.intent=False
        else:
            self.zero=0
            if (new_object and prior and previous_value is not None and
                value-previous_value>.45*step and t-self.filled>=4 and prior<self.max_seen):
                sensed=max(sensed,prior+1)
            rising=sensed>int(prior or 0)
            if rising and t-self.recent<=8:
                if self.attach_at is None:
                    self.higher_since=t
                    self.attach_at=b
                # An overlapping component can momentarily have the same
                # appearance as a carried one. Re-identify a known cue now.
                if sensed<=self.max_seen and abs(sensed-ratio)<.38 and (attached or spot is None):
                    self.level=sensed
                    self.intent=False
                    self.touch=None
                # New levels also require leaving the contact with the change.
                if (attached and t-self.higher_since>=4 and
                    distance(b,self.attach_at)>.78*b[2] and abs(sensed-ratio)<.32):
                    new_object=True
            else:
                self.attach_at=None
            self.suspected=rising and t-self.recent<=8 and (attached or spot is None)
            if self.suspected or (rising and new_object):self.cutoff=t
            if new_object and rising:
                if prior and sensed>self.max_seen:self.verified_trip=True
                self.level=sensed
                self.max_seen=max(self.max_seen,sensed)
                self.rejected.pop(sensed-1,None)
                self.filled=t
                self.change='accepted'
                self.intent=False
                self.touch=None
            elif sensed<=self.max_seen and (sensed==prior or abs(ratio-sensed)<.32):
                if self.confirm==sensed:self.low+=1
                else:self.confirm=sensed;self.low=1
                if self.low>=2:self.level=sensed
            if self.level==1 and abs(value-step)<.35*step:
                self.one.append(value)
        # Confirm an unsuccessful contact after the sprite has separated.
        if self.touch is not None:
            at,old,f=self.touch
            if t-f>=8 and self.level==at:self.retry_later=t
            if self.level!=at or t-f>30 or jumped:self.touch=None
            elif (t-f>=4 and spot is not None and distance(spot,old)<.6*old[2]
                  and distance(b,spot)>1.16*(b[2]+spot[2])):
                self.rejected[at]=self.rejected.get(at,0)+1
                self.change='unchanged'
                self.finished=t
                self.touch=None
                self.intent=False
        if self.change:
            self.events.append((t,self.change,self.level))
            if len(self.events)>512:self.events.pop(0)
        return self.level

    def choose(self,t,b,spot,home,mode):
        # The observation of a slot is different from deciding whether the
        # extra trip will be worth making. Only compare available destinations.
        n=self.level
        if not self.one or n is None or b is None or home is None:return
        if not n:
            return 'collect'if self.target is not None else None
        known=self.allows(n)
        if known is False or self.target is None or self.suspected:return 'deliver'
        if t-self.retry_later<36:return 'deliver'
        if known is None and self.verified_trip:return 'deliver'
        if mode=='read':return 'deliver'
        if known is None and mode=='confirmed':return 'deliver'
        extra=self.target
        to_next=distance(b,extra)
        to_home=distance(b,home)
        cost=to_next+distance(extra,home)-to_home
        if self.intent and self.committed is not None and distance(self.committed,extra)<.038:
            if t-self.attempt<(72 if known is None else 144):return 'collect'
            self.finished=t
            self.intent=False
        if t-self.finished<12:return 'deliver'
        if known is None:
            # Avoid chasing an unverified opportunity throughout a whole trip.
            # A valid change overrides this budget on subsequent trips.
            if self.used_attempt or self.inquiry.get(n,0)>=3:return 'deliver'
        # Learn on inexpensive detours. Once accepted, a larger detour can
        # be considered. Decline to chase a new pickup when already at base.
        willing=(cost<(.32 if known is None else .67)*to_home or
                 to_next<(.60 if known is None else .92)*to_home)
        if not willing or to_home<1.8*(b[2]+home[2]):return 'deliver'
        if known is None:
            self.inquiry[n]=self.inquiry.get(n,0)+1
            self.used_attempt=True
        self.committed=extra
        self.intent=True
        self.attempt=t
        return 'collect'
