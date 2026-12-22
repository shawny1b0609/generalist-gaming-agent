"""Recognize explicit move + aim + sustained fire. Only a distinct entry
command can press an opening button. A supported map stays in charge."""
import re
from .motion_source import Source
from .moving_threats import Pursuit
from .click_intent import title_control
from .click_route import norm,button
from gga.protocol import Action

def supports(info):
    c=info.get('controls','').lower()
    d=info.get('description','').lower()
    if not re.search(r'\b(?:wasd|arrow keys?|arrows)\b',c):return False
    if not re.search(r'\b(?:move|movement|walk|fly|steer|maneuver|dodge|strafe)\w*\b',c):return False
    if not re.search(r'\b(?:mouse|pointer|cursor)\b',c) or not re.search(r'\baim\w*\b',c):return False
    if not re.search(r'\b(?:fire|firing|shoot\w*|autofire)\b',c):return False
    if not re.search(r'\b(?:hold(?: down)? (?:the )?(?:left|primary|mouse|click)|auto.?fire)\b',c):return False
    if re.search(r'\b(?:jump\w*|platform\w*|side.scroll\w*|driv(?:e|ing|er|es)|accelerat\w*|throttle|brakes?|race|racing|vehicle\w*)\b',c+' '+d):return False
    if re.search(r"\b(?:don't|do not|never|cannot|can't) (?:hold|shoot|use|fire|move)",c):return False
    return True

def install(relay):
    original=relay.interpretation
    if getattr(original,'checked',False):return
    def interpret(info):
        result=original(info)
        if result is None and supports(info):return 'pointer'
        return result
    interpret.checked=True
    relay.interpretation=interpret

def attach(base,path):
    """If the instructions specify a compound start label, match that label
    before attempting movement. Ordinary start and replay paths are intact."""
    class Start(base):
        _at=None
        _text_reader=None
        _boot=None
        def reset_game(self,*a,**kw):
            self._at=self._boot=None
            return super().reset_game(*a,**kw)
        def step(self,o,tools):
            if self._at is None or o.frame<=self._at:
                self._boot=None
                if supports(o.info):
                    title=title_control(o.info.get('controls',''))
                    if title and len(title.split())>1 and title not in ('start game','play game','play now'):
                        self._boot=title
                        self._fire_ctrl=norm(o.info['controls'])
                        self._read_at=self._lock=-1000
                        self._attempts=0
                        self._launched=False
            self._at=o.frame
            if self._boot:
                if o.frame<self._lock:return Action('skip',meta=dict(skill='entry_wait'))
                if o.frame>=self._read_at:
                    from .screen_text import ScreenText
                    if self._text_reader is None:self._text_reader=ScreenText(path,0,1)
                    self._read_at=o.frame+(44 if self._launched else 18)
                    rows=self._text_reader.scan(o.image,1120,32)
                    labels=[self._boot]
                    if self._launched:
                        labels+=[label for label in ('try again','play again','restart','retry')if label in self._fire_ctrl]
                    found=[z for z in (button(rows,k)for k in labels) if z]
                    if len(found)==1:
                        x,y=found[0]
                        self._lock=o.frame+8
                        self._launched=True
                        return Action('click',dict(x=round(x),y=round(y)),dict(skill='entry_control'))
                    if not self._launched:
                        self._attempts+=1
                        if self._attempts>=2:self._boot=None
            return super().step(o,tools)
    return Start

class Plane:
    def __init__(self,mode,manager,info):
        self.mode=mode
        self.visual=None
        if manager:
            from aim_labels import Lexicon
            self.visual=Lexicon(manager,info)
        self.reset_round()
    def reset_round(self):
        self.actor=Source()
        self.aim=Pursuit(self.mode)
        self.aim.lexicon=self.visual
        self.safety=None
        if self.mode=='bypass':
            from .path_contact import ShortPath
            self.safety=ShortPath(self.mode)
    def adjust(self,frame,image,held,choices,wh,centre,point,walk,relay):
        xy=self.actor.locate(frame,held,image)
        proposal,move=self.aim.offer(self.actor,image.shape[:2])
        if self.visual:self.visual.observe(self.actor,self.aim,image)
        if xy is None:return point,walk
        if proposal is None:proposal=relay.select(choices,xy,*wh)
        if move is None:move=relay.steering(xy,held,proposal)
        if self.safety:move=self.safety.choose(self.actor,self.aim,image.shape[:2],move)
        return proposal,move
