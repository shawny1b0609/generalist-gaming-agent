"""Identify translation and area effects from isolated physical inputs."""
import cv2,math,re
import numpy as np
from gga.protocol import Action

def pair(raw):
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)

def evidence(before,now):
    h,w=before.shape[:2];unit=min(h,w)
    if now.shape!=before.shape:return dict(effect='changed')
    # Keep the middle of the game. Captions can be dynamic while the world is still.
    margin=max(2,int(unit*.045))
    region=np.s_[margin:h-3*margin,margin:w-margin]
    a,b=(cv2.cvtColor(im[region],cv2.COLOR_BGR2GRAY).astype('float32') for im in (before,now))
    (dx,dy),fit=cv2.phaseCorrelate(a,b)
    diff=np.maximum.reduce(cv2.split(cv2.absdiff(now,before)))
    binary=np.uint8(diff>29)
    total=float(np.mean(binary))
    facts=dict(flow=[round(dx,2),round(dy,2)],fit=round(float(fit),3),change=round(total,4))
    if total>.60:return dict(facts,effect='changed')
    if .012*unit<math.hypot(dx,dy)<unit*.50 and fit>.19:return dict(facts,effect='world')
    n,idx,stats,centers=cv2.connectedComponentsWithStats(binary)
    def centrality(c):return math.hypot(c[0]-w*.5,c[1]-h*.5)/unit
    local=False
    for (x,y,bw,bh,count),ct in zip(stats[1:],centers[1:]):
        s=max(bw,bh)
        if centrality(ct)>.19:continue
        if .075*unit<s<.70*unit and min(bw,bh)>.85*s and .57<count/(bh*bw)<.90:
            r=(bw+bh)*.25
            fields=diff[y:y+bh,x:x+bw]
            yy,xx=np.ogrid[:bh,:bw]
            rr=np.hypot(xx+x-ct[0],yy+y-ct[1])/r
            good=np.mean(fields[rr<.89]>29)
            bad=np.mean(fields[rr>1.05]>29)
            if good>.85 and bad<.16:
                return dict(facts,effect='area',location=[int(round(t))for t in ct],radius=round(r,1))
        if count>=16 and s<unit*.12:local=True
    return dict(facts,effect='small'if local else'unknown')

def now_action(keys,phase,extra=None,release=False):
    steps=[dict(keys=keys,buttons=[],duration_ms=100 if release else 200)]
    if release:steps.append(dict(keys=[],buttons=[],duration_ms=100))
    return Action('sequence',dict(steps=steps),meta=dict(skill='test_inputs',phase=phase,**(extra or {})))

def potential(info):
    words=info.get('controls','').lower()
    if not (re.search(r'\barrows?\b',words)and re.search(r'\bscan\w*\b',words)and re.search(r'\b(?:move\w*|fly|drive|steer)\b',words)):return
    if re.search(r'\b(?:start|click|mouse|combat|jump|shoot|attack|fire|press [a-z] to scan)\b',words):return
    return ('ArrowDown','ArrowUp','ArrowLeft','ArrowRight')

class Experiment:
    def __init__(self,keys):
        self.pending=list(keys)
        self.seen={}
        self.started=None;self.finished=False
        self.key=None;self.snapshot=None
        self.ack=None
        self.still=None
        self.velocity=(0.,0.)
    def compare(self,image,frames):
        result=evidence(self.snapshot,image)
        span=max(1,frames)
        if result['effect']=='world':
            current=tuple(d/span for d in result['flow'])
            before=tuple(round(d*span,2)for d in self.velocity)
            norm=max(math.hypot(*current),math.hypot(*self.velocity))
            result['expected']=list(before)
            if math.dist(current,self.velocity)<.17*norm:
                result['effect']='coast'
            self.velocity=current
        else:self.velocity=(0.,0.)
        return result
    def conduct(self,obs):
        if self.finished:return
        extra={}
        if self.still is None:
            self.still=obs.frame;self.snapshot=pair(obs.image)
            return now_action([],'passive')
        if self.ack is None and self.key is None:
            if obs.frame-self.still<8:return now_action([],'passive')
            extra['passive']=self.compare(pair(obs.image),obs.frame-self.still)
        if self.started is not None:
            if self.ack is None:
                # The previous command can still be active up to this observation.
                # Count only changes after the new input has taken effect.
                if self.key not in obs.held.get('keys',[]):
                    self.finished=True
                    return
                self.ack=obs.frame
                self.snapshot=pair(obs.image)
            if obs.frame-self.ack<8:return now_action([],'watch')
            result=self.compare(pair(obs.image),obs.frame-self.ack)
            if result['effect']=='area' and 'area' in self.mapping():
                # A pulse can fade during the next trial.
                x,y=result['location'];r=result['radius']
                q=self.seen[self.mapping()['area']]
                if math.dist((x,y),q['location'])<.2*r and abs(r-q['radius'])<.2*r:
                    result['effect']='previous_area'
            self.seen[self.key]=result
            extra=dict(test=self.key,observation=result)
            self.started=None
            if 'area'in self.mapping()and'world'in self.mapping():self.pending=[]
            if not self.pending:
                self.finished=True
                self.snapshot=None
                return now_action([],'record',extra)
        self.key=self.pending.pop(0)
        self.started=obs.frame;self.ack=None;self.snapshot=None
        return now_action([self.key],'press',dict(extra,testing=self.key))
    def mapping(self):
        from collections import Counter
        counts=Counter(q['effect'] for q in self.seen.values())
        return {v['effect']:key for key,v in self.seen.items()if counts[v['effect']]==1}
