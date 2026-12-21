"""Use a one-button controller only with support from the brief and observations."""
import re
import cv2
from .vertical_body import field
from .surface_play import Ground,pulse
from .vertical_lift import Impulse

def recipe(info):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    c=' '.join(info['controls'].lower().split())
    d=' '.join(info['description'].lower().split())
    if re.search(r'\b(?:wasd|left|right|steer|directions?|drag|rotate|shoot|aim|change lanes?|negotiate|attack|move freely|interact|fire|press and hold|hold|stop|pause to|releas\w*)\b',c):return
    if re.search(r'\b(?:tap|press|click) (?:the |on )?(?:play|start|new game) (?:button|icon)\b',c):return
    key=re.search(r'\b(space(?:bar)?|up(?: arrow)?)\b',c)
    if not key:return
    key='Space' if key[1].startswith('space') else 'ArrowUp'
    if 'space' in c and 'up' in c and re.search(r'up(?: arrow)? (?:key )?(?:to |makes? |sends? |for )?(?:jump|fly|flap)\w*',c) and not re.search(r'space(?:bar)?\b.{0,10}(?:or up|jump|flap)',c):return
    if re.search(r'\b(?:flap\w*|boost\w* up\w*)\b',c) and re.search(r'\b(?:fall\w*|airborne|pipes?|pass through|gaps?|fly\w*)\b',c+' '+d):
        return 'flight',key
    if re.search(r'\b(?:flip\w*|switch\w*|reverse\w*) (?:the |your )?gravity\b',c) and re.search(r'\b(?:ceiling|roof|floor|avoid obstacles)\b',d):
        return 'flip',key
    if re.search(r'\bjump\w*\b',c) and re.search(r'\b(?:automat\w*|moves? (?:forward|along)|runner|side.scroll\w*|forward by itself|run as far)\b',c+' '+d):
        return 'jump',key

class Airborne:
    def __init__(self,key):
        self.air=Impulse('follow')
        self.key=key
        self.last=None
        self.update=0
        self.target=0
    def close(self):pass
    def step(self,obs,can_click=False):
        last=obs.last_action or {}
        ready=self.last if last.get('ok') and last.get('frame')==obs.frame else None
        lag,meta=self.air.decide(obs.frame,field(obs.image),ready)
        if meta['skill']=='course':self.update=obs.frame
        if meta.get('seen'):self.target=obs.frame
        if obs.frame-self.update>172 or obs.frame-self.target>246:return
        self.last=lag if lag<4 else None
        return pulse(lag,self.key,meta)

def create(info,path,timing=True,inset=False,trials=False,stops=False):
    spec=recipe(info)
    if not spec:return
    kind,key=spec
    if kind=='flight':return Airborne(key)
    control=Ground(kind,path,key,'sensesurface' if inset else 'sense',None if timing else 6.)
    control.stops=stops
    if trials and kind=='jump' and key=='Space':
        from jump_choice import Attempts
        option=Attempts(info)
        if option.two:control.options=option
    return control

def attach(base,path,timing=True,inset=False,trials=False,stops=False,existing=False):
    class Vertical(base):
        def reset_game(self):
            if getattr(self,'_vertical',None):self._vertical.close()
            self._vertical=None
            self._vstart=True
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_vstart',True):
                    self._vstart=False
                    protect=False
                    if existing:
                        from .timing_actions import timing_choice
                        protect=timing_choice(o.info) is not None
                    self._vertical=None if protect else create(o.info,path,timing,inset,trials,stops)
                if getattr(self,'_vertical',None):
                    can_click=any((m.get('name') if isinstance(m,dict) else getattr(m,'name',None))=='click' for m in tools)
                    a=self._vertical.step(o,can_click)
                    if a is not None:return a
                    self._vertical.close()
                    self._vertical=None
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                if getattr(self,'_vertical',None):self._vertical.close()
                self._vertical=None
            return super().step(o,tools)
    return Vertical
