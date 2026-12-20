"""Open a game through its explicitly named visible button before a held action.
This is an outer fallback for unlabelled games. It has no sample dispatch table.
"""
import re
import cv2
import numpy as np
from gga.protocol import Action
from .screen_text import ScreenText

def automatic(info):
    controls=info.get('controls','').lower()
    # Restrict the first click to controls described as the way into the game.
    pattern=r'\b(?:click|press|tap|select)\s+(?:(?:the|on|green|large|blue|central|big|red|first)\s+){0,4}(?:button\s+)?[“"\'(]?(?:let.?s\s+)?(play|start)\b'
    found=re.search(pattern,controls)
    if not found or found.start()>145:return
    if re.search(r'\b(?:after|on)\s+(?:a\s+)?(?:death|defeat|loss|game over)\b|\bdo not\b|\bnever\b',controls[max(0,found.start()-41):found.start()]):return
    return found[1]

def label(s):
    word=' '.join(re.findall('[a-z]+',s.casefold()))
    if word in ('play','play now','play game','click to play','tap to play','press to play'):return 'play'
    if word in ('start','start game','let s start','lets start','press to start','tap to start','click to start',
                'click tap to start','start playing','start the game'):return 'start'
    return ''

def choose(lines,goal,w,h):
    targets=[]
    for v in lines:
        if label(v['text'])!=goal or v['conf']<.76:continue
        l,t,r,b=v['xyxy']
        x,y=(l+r)/2,(t+b)/2
        if not (w*.015<x<w*.985 and h*.064<y<h*.958 and b-t>=max(8,h*.008) and r-l<w*.65):continue
        targets.append(v)
    return targets[0]if len(targets)==1 else None

def grayscale(raw):
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)

class LabelPatch:
    def __init__(self,raw,rect):
        self.rect=rect
        l,t,r,b=rect
        self.x,self.y=(l+r)//2,(t+b)//2
        self.patch=self.view(raw)
    def view(self,raw):
        l,t,r,b=self.rect
        small=cv2.resize(grayscale(raw)[t:b,l:r],(96,36),interpolation=cv2.INTER_AREA)
        return cv2.subtract(small,cv2.GaussianBlur(small,(11,11),0),dtype=cv2.CV_32F)
    def appears(self,raw):
        v=self.view(raw)
        return float(cv2.matchTemplate(v,self.patch,cv2.TM_CCOEFF_NORMED)[0,0])>.68

class Entry:
    def __init__(self,goal,reader):
        self.goal=goal
        self.reader=reader
        self.label=None
        self.checks=0
        self.next=0.
        self.pause=-1.
        self.gone=None
        self.back=None
        self.tries=self.clicks=0
        self.in_play=False
        self.closed=False
    def press(self,t):
        self.tries+=1
        self.clicks+=1
        self.pause=t+.42
        self.next=t+.86
        self.back=None
        self.gone=None
        self.in_play=False
        x,y=self.label.x,self.label.y
        steps=[dict(x=x,y=y,keys=[],buttons=buttons,duration_ms=ms) for buttons,ms in
               (([],50),(['left'],100),([],50))]
        return Action('sequence',dict(steps=steps),meta={'skill':'entry_control','press':self.clicks})
    def step(self,obs):
        t=obs.elapsed_s
        if self.closed:return
        if t<self.pause:return Action('skip',{},meta={'skill':'entry_control'})
        if t<self.next:return
        if self.label is None:
            if self.checks>=3 or t>10.:
                self.closed=True
                return
            self.next=t+(1.55 if not self.checks else 2.6)
            self.checks+=1
            found=choose(self.reader().scan(obs.image,960,24),self.goal,obs.info['width'],obs.info['height'])
            if found is not None:
                self.label=LabelPatch(obs.image,found['xyxy'])
                return self.press(t)
            return
        self.next=t+.47
        if not self.label.appears(obs.image):
            self.back=None
            if self.gone is None:self.gone=t
            if t-self.gone>=1.45:
                self.tries=0
                self.in_play=True
            return
        self.gone=None
        if self.back is None:self.back=t
        if self.tries>=3 or t-self.back<(.50 if self.in_play else .90):return
        # The old caption must be legible again before interrupting a round.
        if self.in_play:
            l,top,r,b=self.label.rect
            frame=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
            text,conf=self.reader().read(frame,[(l,top,r,b)])[0]
            if conf<.72 or label(text)!=self.goal:
                self.next=t+2.
                return
        return self.press(t)

def bind(base,path,aim=None,rematch=False):
    class WithEntry(base):
        entry_control=True
        def __init__(self,*a,**kw):
            self._recognizer=None
            self._replay=None
            self._tracking=False
            self._caption=None
            self._arrived=None
            super().__init__(*a,**kw)
        def reset_game(self):
            self._replay=None
            self._caption=None
            self._arrived=None
            return super().reset_game()
        def _reader(self):
            if self._recognizer is None:self._recognizer=ScreenText(path,0,1)
            return self._recognizer
        def step(self,obs,tools):
            try:
                if self._arrived is None or obs.frame<=self._arrived:
                    goal=automatic(obs.info)
                    self._caption=Entry(goal,self._reader) if goal else False
                    self._tracking=False
                    if rematch:
                        from .play_again import enabled as replay_ok, Rematch
                        self._replay=Rematch(self._reader) if replay_ok(obs.info) else None
                    if goal and aim:
                        from mobile_aim import Aim,enabled
                        keys=enabled(obs.info)
                        if keys:self._tracking=Aim(keys,aim)
                self._arrived=obs.frame
                if self._replay:
                    try:
                        act=self._replay.step(obs)
                        if act is not None:
                            if self._tracking:self._tracking.reset()
                            return act
                    except Exception as exc:
                        self._replay=None
                        print('Replay reader unavailable',type(exc).__name__,flush=True)
                if self._caption:
                    act=self._caption.step(obs)
                    if act is not None:
                        if self._tracking:self._tracking.reset()
                        return act
                    if self._tracking and self._caption.label and self._caption.gone is not None:
                        act=self._tracking.step(obs)
                        if act is not None:return act
            except Exception as exc:
                self._caption=False
                print('Entry reader unavailable',type(exc).__name__,flush=True)
            return super().step(obs,tools)
    return WithEntry
