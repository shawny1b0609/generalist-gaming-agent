"""Combine a visible key legend, state-based reactivation and existing steering.
The agent can fall back when the entry legend or live status is absent.
"""
import re
from .toggle_panel import accepts,Panel,pulse
from .follow_part import Core,in_field
from .flight_screen import Sight,move
from .flight_vectors import Vectors
from gga.protocol import Action

class Pilot:
    def __init__(self,reader,mode='steer'):
        self.reader=reader
        self.guard=mode.startswith('border') or mode.startswith('escape')
        self.retreat=self.guard
        self.restrict=mode.startswith('border')
        self.mode=mode.removeprefix('border').removeprefix('escape')
        self.panel=None
        self.bodies=None
        self.lost=0
        self.disabled=False
    def opening(self,obs):
        first=self.panel.new(obs)
        if not first:return
        self.bodies=Core(self.panel.book)
        self.aim=None
        self.vectors=Vectors()
        self.sight=Sight()
        self.lost=0
        self.cut=.964
        self.bound=None
        self.escaped=0
        self.deliberate=set()
        self.probes=0
        return first
    def decision(self,obs):
        p=self.panel
        if self.mode in ('steer','line','keep','fresh'):return p.turn_on(obs)
        if self.mode=='never':return []
        if self.mode=='tryon':
            for key in sorted(p.now):
                if p.now[key]=='charging' and key not in self.deliberate:
                    self.deliberate.add(key)
                    return [key]
            return p.turn_on(obs)
        if self.mode.startswith('check-'):
            if self.deliberate:return p.turn_on(obs)
            role=self.mode.split('-')[1]
            for key,status in p.now.items():
                if status.startswith('on') and p.legends[key].lower()==role:
                    self.deliberate.add(key)
                    return [key]
        return []
    def step(self,obs):
        if self.disabled:return
        if self.panel is None:
            self.disabled=True
            b=accepts(obs.info)
            if not b:return
            self.panel=Panel(self.reader,obs.info,b)
            first=self.opening(obs)
            if first:self.disabled=False
            return first
        p=self.panel
        taps=[];held=[]
        now=obs.frame
        dt=now-p.since
        if dt<8:return Action('skip',{},meta={'skill':'switch_wait'})
        note=dict(skill='toggle')
        if now-p.read_at>=16 or self.lost>=4 and now-p.read_at>=8:
            if p.reading(obs):
                taps=self.decision(obs)
            elif p.tried>=2:
                first=self.opening(obs)
                if first:return first
                if p.tried>=4:
                    self.disabled=True
                    return
        b=self.bodies
        if self.mode not in ('tryon','keep') and not self.mode.startswith('check-') and p.confirmed:
            own,parts=b.observe(obs)
            if self.guard and b.area and p.cached and self.bound is None:
                from .panel_limits import boundary
                self.bound=boundary(obs.image,b.area,p.cached)
                if self.bound:self.cut=min(self.bound,self.cut)
            if self.bound:note['edge']=round(self.bound,4)
            if own is None:
                self.lost+=1
                if self.retreat:
                    from .panel_limits import recover
                    held=recover(b,self.bound)
                    if held:
                        self.escaped+=1
                        note['retract']=self.escaped
                if self.lost>32:
                    self.disabled=True
                    return
            else:
                self.lost=0
                if p.cached and b.area:
                    l,u,r,v=b.area
                    bottom=(min(c[1]for c in p.cached)*.5-u)/(v-u)
                    if bottom>max(.57,own.y):self.cut=min(.97,bottom-.022)
                active,targets=self.sight.split(now,own,list(in_field(own,parts,self.cut)),b)
                if self.mode=='line':
                    ax,ay,self.aim,cost=move(own,active,targets,b,obs,'line',self.aim,(.775,1.))
                else:
                    ax,ay,self.aim,cost,extra=self.vectors.steer(obs,own,active,targets,b,self.aim,'visualpaths')
                    note.update(extra)
                if ax:held.append(b.book['move'][int(ax>0)])
                if ay:held.append(b.book['move'][2+int(ay>0)])
                if self.restrict and self.bound:
                    from .panel_limits import keep_visible
                    original=held[:]
                    held=keep_visible(b,self.vectors.step,obs,own,held,self.bound)
                    if held!=original:note['prevented']=original
                note.update(pos=own.summary(),aim=round(self.aim,3),risk=cost,n=len(active),enemies=len(targets),
                            positive=b.positives,opposite=b.negatives)
        note.update(taps=taps,move=held,lost=self.lost,**p.key_status())
        return pulse(taps,held,obs,note)

def available(info):
    text=info.get('description','')
    if not re.search(r"\b(?:shoot[- ']?em[- ']?up|shooter|shoot down|blast\w*|fire at)\b",text,re.I):return False
    if not re.search(r'\b(?:ships?|plane|gun|fighters?|aircraft|space)\b',text,re.I):return False
    if re.search(r'\b(?:turn|rotate|horizontal|side.scrolling|first.person|3D|mouse|aim|arena)\b',text,re.I):return False
    return bool(accepts(info) and info.get('grid_frames',4)==4 and info.get('max_keys',3)>=3)

def attach(base):
    class StateControl(base):
        def reset_game(self):
            self._switch=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_switch',None) is None:
                    self._switch=Pilot(self._reader,'escapesteer') if available(obs.info) else False
                if self._switch:
                    act=self._switch.step(obs)
                    if act is not None:return act
                    self._switch=False
            except Exception as exc:
                print('Switch status unavailable',type(exc).__name__,flush=True)
                self._switch=False
            return super().step(obs,tools)
    return StateControl
