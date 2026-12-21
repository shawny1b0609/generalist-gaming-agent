"""Short steering trials between observed menu and end screens.
Choose the player device from play instructions, not all menu controls.
"""
import re,cv2
from .entry_control import Entry
from .play_again import enabled,button
from .phase_controls import split
from .repeated_input import fresh
from .single_axis import Steer,offer
from .resume_play import restart_at,end_label
from gga.protocol import Action

def retry(text):
    p=re.search(r'\b(?:press|hit|tap|use)\s+(space|enter|return|[a-z])\b[^.;]{0,38}\b(?:replay|restart|repeat|retry|again)\b',text,re.I)
    if p:
        k=p[1].lower()
        return k if len(k)==1 else 'Space'if k=='space'else 'Enter'

def stage(info):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    spec=offer(info)
    if not spec:return
    # If the simpler dense-object method already applies, let it try first.
    from .lane_offer import available
    from .bindings import evidence
    if available(evidence(info),info):return
    return spec

class Session:
    def __init__(self,spec,reader,info,mode='patch'):
        self.spec=spec
        self.encounters=None
        if spec[1] and spec[2] and 'outcome' in mode:
            from .impact_examples import Outcomes
            self.encounters=Outcomes(1 if 'once'in mode else 2)
            self.encounters.precise='last'in mode
        self.read=reader
        self.mode=mode
        self.phase=split(info)
        self.can_click=enabled(info)
        self.key=retry(self.phase.retries)
        self.enter=None
        self.turn=0;self.last=-1.;self.started=False
        self.wake=0.;self.due=0.
        self.control=None;self.nothing=0
        self.idle=0;self.fail=0
    def launch(self,t):
        self.wake=t+.55
        if self.encounters and self.turn:
            self.encounters.mark()
        self.due=t+2.
        self.control=None;self.nothing=0
        self.idle=0;self.fail=0
        self.turn+=1
    def finish(self,o):
        if o.elapsed_s<self.due:return
        self.due=o.elapsed_s+1.35
        rows=self.read().scan(o.image,960,32)
        if self.can_click:
            p=button(rows,o.info['width'],o.info['height'])
            if p:
                self.launch(o.elapsed_s)
                return restart_at(*p)
        if not self.key:return
        good=[r['text'].strip()for r in rows if r['conf']>=.78]
        over=any(end_label(t) or re.fullmatch(r'(?:wipe\s*out|crash(?:ed)?|wrecked|out of lives|run over|you fell|total defeat|eliminated|time up)[.! ]*',t,re.I)for t in good)
        result=any(re.search(r'\b(?:best|score|record|points|distance|survived|time)\b.*\d',t,re.I)for t in good)
        if over and result:
            self.launch(o.elapsed_s)
            return fresh(o,self.key,dict(skill='try_again',turn=self.turn))
    def step(self,o):
        t=o.elapsed_s
        if not self.started:
            self.started=True
            if self.phase.open_key:
                self.launch(t)
                return fresh(o,self.phase.open_key,dict(skill='open_key'))
            if self.phase.open_label:self.enter=Entry(self.phase.open_label,self.read)
        if self.enter:
            a=self.enter.step(o)
            if a is not None:
                if a.tool!='skip':self.launch(t)
                return a
            if not self.enter.label:
                if t>4.5:return
                return Action('skip',meta=dict(skill='find_menu'))
        if t<self.wake:return Action('skip',meta=dict(skill='opening_delay'))
        if self.control is None:
            if self.mode in ('measured','as_hold','remember'):
                from .axis_distance import Guided
                self.control=Guided(self.spec,self.mode)
            else:
                self.control=Steer(self.spec,self.mode)
            self.control.encounters=self.encounters
        state=self.control.find
        prior=state.body
        pending=state.pending
        a=self.control.decide(o)
        if a is not None and a.meta.get('skill')=='steer':
            self.idle=0 if len(a.meta.get('flow',())) else self.idle+1
            if pending and prior is not None and o.frame-pending[0]==4:
                signed=int(pending[2].sum())
                dx=abs(prior[0]-state.body[0])
                if abs(signed)>=2 and state.stats.memory<=.06:
                    self.fail=self.fail+1 if dx<abs(signed)*state.stats.speed*.17 else 0
            if (self.idle>=7 and self.control.seen>=3) or self.fail>=2:
                if self.key or self.can_click:
                    res=self.finish(o)
                    if res is not None:return res
                if self.fail>=5:return
        if a is None or self.control.find.lost>=3:
            self.nothing+=1
            if self.nothing>=3 and (self.key or self.can_click):
                res=self.finish(o)
                if res is not None:return res
            if self.nothing>=21:return
            if a is None:return Action('skip',meta=dict(skill='look_again',n=self.nothing))
        else:self.nothing=0
        return a

def attach(base,mode='patch',measure_steps=False):
    class RelativeSteering(base):
        def reset_game(self):
            self._course=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_course',None) is None:
                    spec=stage(obs.info)
                    choice=mode
                    if measure_steps and not spec and obs.info.get('fps')==20 and obs.info.get('grid_frames')==4:
                        from .axis_distance import available
                        spec=available(obs.info)
                        if spec and spec[1] and spec[2]:spec=None
                        choice='measured'
                    self._course=Session(spec,self._reader,obs.info,choice)if spec else False
                if self._course:
                    a=self._course.step(obs)
                    if a is not None:return a
                    self._course=False
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,RuntimeError,cv2.error):
                self._course=False
            return super().step(obs,tools)
    return RelativeSteering
