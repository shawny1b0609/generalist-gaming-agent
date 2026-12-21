"""Keep a target only while the observed movement agrees with physical input.
Read replay buttons only after losing visual control or sustained failure.
"""
import re,numpy as np
from gga.protocol import Action
from .play_again import enabled
from .resume_play import end_label,restart_at
from .repeated_input import fresh
from .side_response import inputs

def replay_action(o,reader,open_key):
    rows=reader.scan(o.image,min(1120,o.info['width']),38)
    rows=[r for r in rows if r['conf']>=.75]
    labels=[r['text'].strip()for r in rows]
    end=any(end_label(k) or re.fullmatch(r'out of [a-z ]{2,14}[!.]*|time[’\x27]?s up[!.]*|defeat[!.]*',k,re.I)for k in labels)
    if not end:return
    if open_key:
        for text in labels:
            if re.match(r'^(?:press|tap|hit)\s*'+re.escape(open_key)+r'\b.*(?:again|restart|retry|play)',text,re.I):
                return fresh(o,open_key,dict(skill='again'))
    if enabled(o.info):
        positions=[]
        for row in rows:
            if re.fullmatch(r'(?:(?:[a-z]{2,12})\s+again|retry|restart|replay)[!.]*',row['text'].strip(),re.I):
                l,t,r,b=row['xyxy']
                if (t+b)>.47*o.info['height']:positions.append(((l+r)//2,(t+b)//2))
        if len(positions)==1:return restart_at(*positions[0])

class Echo:
    def __init__(self):
        self.obs=None
        self.conflicts=0
        self.fixed=0
    def check(self,o,body,axes,expected=None):
        previous=self.obs
        u=np.array([inputs(o.program,o.frame,pair).mean()for pair in (axes[:2],axes[2:])])
        self.obs=o.frame,body[:2].copy(),u
        if not previous or previous[0]+4!=o.frame:return True
        _,old,key=previous
        delta=body[:2]-old
        active=np.linalg.norm(key)>.51
        if active and np.linalg.norm(delta)<.9:self.fixed+=1
        else:self.fixed=max(self.fixed-2,0)
        opposing=active and np.dot(key,delta)<-.8
        # Deceleration can be a valid response. An opposing displacement
        # predicted by the observed dynamics is not a contradiction.
        predicted=expected is not None and np.linalg.norm(delta-expected)<=max(3.,.65*np.linalg.norm(delta))
        if opposing and not predicted:self.conflicts+=1
        elif predicted or np.dot(key,delta)>1.:self.conflicts=0
        return self.conflicts<3 and self.fixed<6
