"""Watch just the outcome label and the replay link, even on an animated background."""
import cv2,re
import numpy as np
from gga.protocol import Action
from .play_again import enabled
from .resume_play import visible_return,end_label,restart_at
from .replay_caption import icon_action

def gray(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_GRAYSCALE)
def replay_pending(obs,box):
    # The observation can show the scene immediately before a click that
    # the host has already scheduled at the current decision point.
    left,top,right,bottom=box
    def here(x,y):
        return x is not None and y is not None and left-3<=x<=right+3 and top-3<=y<=bottom+3
    for step in getattr(obs,'program',None) or []:
        if step.get('end_frame',0)<=obs.frame or step.get('start_frame',0)>obs.frame+4:continue
        if 'left' in step.get('buttons',[]) and here(step.get('x'),step.get('y')):return True
    held=getattr(obs,'held',None) or {}
    xy=held.get('pointer')
    return bool('left' in held.get('buttons',[]) and xy and here(*xy))
def offer(info):
    s=info.get('controls','')
    return enabled(info) and bool(re.search(r'\b(?:replay|try again|play again|restart|retry|start|begin|defeat|game over|after (?:a )?loss)\b',s,re.I))
def locate(lines,rd,raw):
    pos=visible_return(lines,rd,raw) or icon_action(lines,rd,raw)
    if not pos:return
    x,y=pos
    heads=[r['xyxy']for r in lines if r['conf']>=.76 and end_label(r['text'])]
    actions=[r['xyxy']for r in lines if r['xyxy'][0]<=x<r['xyxy'][2] and r['xyxy'][1]<=y<r['xyxy'][3]]
    if not heads or len(actions)!=1:return
    above=[v for v in heads if v[3]<y]
    if not above:return
    upper=min(above,key=lambda v:abs(v[0]+v[2]-2*x))
    return pos,[upper,actions[0]]

class Captions:
    def __init__(self,jpeg,regions,point):
        self.point=point
        self.regions=regions
        img=gray(jpeg)
        self.samples=[img[t:b,l:r].copy()for l,t,r,b in regions]
        self.valid=all(im.size>=120 and np.std(im)>13 for im in self.samples)
    def match(self,jpeg):
        if not self.valid:return False
        img=gray(jpeg)
        for (l,t,r,b),patch in zip(self.regions,self.samples):
            pad=3
            sub=img[max(t-pad,0):b+pad,max(l-pad,0):r+pad]
            if sub.shape[0]<patch.shape[0]or sub.shape[1]<patch.shape[1]:return False
            if cv2.minMaxLoc(cv2.matchTemplate(sub,patch,cv2.TM_CCOEFF_NORMED))[1]<.90:return False
        return True

class Ending:
    def __init__(self,info,reader):
        self.reader=reader
        self.mouse=offer(info)
        self.moves=None;self.scans=0
        self.next=2.0;self.due=2.;self.wait=-1.
        self.pair=None;self.tries=0;self.actions=0;self.seen=0
        self.last_match=None;self.last_action=-10.
        self.off=0
    def get(self,obs):
        now=obs.elapsed_s
        if not self.mouse or not obs.image:return
        if now<self.wait:return Action('skip',{},meta=dict(skill='resume',reason='settling'))
        if now<self.next:return
        self.next=now+.3
        point=None
        remembered=False
        if self.pair:
            if self.pair.match(obs.image):
                point=self.pair.point
                self.last_match=now;self.seen+=1
                remembered=True
            else:
                self.off+=1
                if self.off>=2:self.tries=0
        if point is None and now>=self.due and now>=getattr(self,'motion_until',0.):
            self.scans+=1
            self.due=now+(10. if self.pair and self.pair.valid else 2.8)
            rd=self.reader()
            lines=rd.scan(obs.image,960,32)
            location=locate(lines,rd,obs.image)
            if not location and getattr(self,'pair_read',False):
                from .label_pair import repaired
                location=repaired(lines,rd,obs.image)
            if location:
                point,rects=location
                self.pair=Captions(obs.image,rects,point)
                self.last_match=now
            elif self.pair is None:self.tries=0
        if not point:return
        self.off=0
        if self.pair and replay_pending(obs,self.pair.regions[1]):
            self.wait=now+.45
            self.next=self.wait
            return Action('skip',{},meta=dict(skill='resume',reason='press_in_progress'))
        if self.tries>=2 or now<self.last_action+1.45:return
        self.tries+=1
        self.actions+=1
        self.wait=now+.45
        self.last_action=now
        a=restart_at(*point)
        return Action(a.tool,a.params,meta=dict(skill='resume',reason='replay',paired=remembered,attempt=self.tries,scans=self.scans))
    def record(self,action):pass

def attach(base,pair_read=False):
    class Return(base):
        def reset_game(self):
            self._flow=None
            return super().reset_game()
        def step(self,obs,tools):
            flow=getattr(self,'_flow',None)
            try:
                if flow is None:
                    # Preserve the original recovery for mouse games without an
                    # explicit starting or restart instruction.
                    flow=Ending(obs.info,self._reader)
                    flow.pair_read=pair_read
                    if not flow.mouse:
                        from .resume_play import Rescue
                        flow=Rescue(obs.info,self._reader)
                        flow.moves=None
                        flow.allow_icons=True
                    self._flow=flow
                act=flow.get(obs)
                if act is not None:return act
            except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError,RuntimeError,cv2.error):
                if flow is not None:flow.next=obs.elapsed_s+5.
            return super().step(obs,tools)
    return Return
