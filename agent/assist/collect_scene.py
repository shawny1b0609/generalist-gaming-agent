"""Bind the visual vocabulary once. Subsequent movement reads only fresh
pixels, recent positions and commands, and changes on the displayed counters.
Fall back to the original policy if the field cannot be grounded.
"""
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from gga.protocol import Action
from .repeated_input import fresh
from .field_candidates import pixels
from .load_status import Gauge
from .check_progress import replay_action
from .move_between import Run
from .bring_back import specification
from .read_families import read

def eligible(info,delayed_only=False):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    spec=specification(info)
    if not spec:return
    if delayed_only and spec['home']=='none':return
    return spec

class Field:
    def __init__(self,spec,reader,manager,method,mode='normal'):
        self.spec=spec;self.reader=reader;self.manager=manager
        self.method=method;self.mode=mode
        self.started=False;self.run=None;self.gauge=None
        self.job=None;self.pool=None;self.answers=None
        self.anchor=None;self.tries=0;self.ocr_at=None
        self.test=None;self.proof={}
        self.estimate=None;self.meter=None
        self.restart=0;self.expires=None;self.fail=0
        self.discover=None
        if 'keepbody'in mode:
            from .discover_items import Extend
            self.discover=Extend(manager,'early' if 'earlylook'in mode else 'new' if 'newlook'in mode else 'fixed')
    def start(self,o):
        self.since=o.frame
        self.probes=0
        self.deadline=o.frame+280
        self.run=None
        self.gauge=None
        self.meter=None
        self.started=True
        self.fail=0
        self.ocr_at=None
    def close(self):
        if self.discover is not None:self.discover.close()
        if self.pool is not None:self.pool.shutdown(wait=False,cancel_futures=True)
        self.pool=None
    def sample(self,o):
        if self.answers is not None:return
        if self.job is not None:
            if not self.job.done():return Action('skip',meta=dict(skill='identify_roles'))
            labels,items=self.job.result()
            self.job=None
            if labels:
                self.answers=(labels,items)
                self.estimate=None
                self.close()
                return
            if self.tries>=3:return False
        if self.manager.ready():
            if 'witness' in self.mode and ('ondoubt' not in self.mode or self.tries>0):
                from .check_identity import Opening
                if self.test is None:self.test=Opening(o,self.spec,'wide'in self.mode)
                pulse=self.test.step(o)
                if pulse is not None:return pulse
            self.tries+=1
            if self.pool is None:self.pool=ThreadPoolExecutor(max_workers=1)
            self.proof=self.test.proof if self.test else {}
            picker=self.proof.get('player',0)
            if picker:
                self.anchor=self.test.jpeg
                self.anchor_stamp=self.test.frame
            else:
                self.anchor=bytes(o.image)
                self.anchor_stamp=o.frame
            self.test=None
            self.job=self.pool.submit(read,self.manager,dict(o.info),self.anchor,self.method,picker)
        return Action('skip',meta=dict(skill='ask_roles',trial=self.tries))
    def step(self,o):
        if not self.started:
            self.start(o)
            if self.spec['open']:return fresh(o,self.spec['open'],dict(skill='begin'))
        f=o.frame
        if self.run is None:
            if f-self.since<16:return Action('skip',meta=dict(skill='prepare'))
            if self.ocr_at is None and self.spec['home']!='none':
                self.ocr_at=f
                rows=self.reader().scan(o.image,min(o.info['width'],1280),32)
                self.gauge=Gauge(rows,pixels(o.image),(o.info['width'],o.info['height']))
                if 'price' in self.mode:
                    from .inventory_amount import Amount
                    from .screen_text import image
                    try:self.meter=Amount(self.reader(),rows,image(o.image))
                    except (ValueError,IndexError,ArithmeticError,TypeError,KeyError,RuntimeError,cv2.error):self.meter=None
            # For out-and-back movement start away from the return boundary.
            # An avatar can be hidden behind the home marker at spawn.
            if self.spec['home']=='upper' and self.probes<2:
                self.probes+=1
                cmd=[dict(keys=[self.spec['axes'][3]],buttons=[],duration_frames=4),
                     dict(keys=[],buttons=[],duration_frames=0)]
                return Action('sequence',dict(steps=cmd),meta=dict(skill='leave_edge',n=self.probes))
            if self.spec['home']=='upper' and self.probes==2:
                self.probes+=1
                return Action('skip',meta=dict(skill='settle'))
            if f>self.deadline:return
            decision=self.sample(o)
            if decision is False:return
            if decision is not None:return decision
            labels,items=self.answers
            # Keep both kinds of safe pickup in reach. A visual guess about
            # cargo versus supplies is revisable. The original labels remain
            # intact, and actual contact and gauge evidence decide the cost.
            if ('shareditems' in self.mode and self.meter is not None
                    and 'load' in self.meter.box and labels.get('supply')):
                excluded=set(labels.get('avoid',()))|set(labels.get('return',()))|{labels['player']}
                together=sorted((set(labels['take'])|set(labels['supply']))-excluded)
                labels=dict(labels,take=together)
            self.run=Run(o.info,self.spec,pixels(self.anchor),items,labels,self.gauge,self.mode)
            if self.discover is not None:self.discover.restore(self.run.view)
            if self.meter is not None and 'load' in self.meter.box:
                from .inventory_amount import Choose
                self.run.chooser=Choose(self.meter,self.mode,self.estimate)
                self.estimate=self.run.chooser.estimate
        action=self.run.step(o)
        self.fail=self.fail+1 if action.meta.get('job')=='search'else 0
        saved='safe' in self.mode
        steady=saved and (self.run.age>44 and self.run.conflict<=1 or self.run.trip.observed>0)
        keep=self.discover is not None and steady and self.run.conflict<=1
        if self.discover is not None:self.discover.step(o,self.run,self.fail,keep)
        if (self.run.missing>=4 and self.run.missing%12==4 or self.fail and self.fail%25==0
            or saved and self.run.missing in (9,14,22) or saved and self.run.conflict>=2 and self.run.missing==1):
            reply=replay_action(o,self.reader(),self.spec['open'])
            if reply is not None:
                self.restart+=1
                self.start(o)
                return reply
        # Steer normally until the command and the observed body contradict
        # one another. Never repeat the initial experiment on every reset.
        first_doubt='ondoubt' in self.mode and self.tries==1 and (
            self.run.conflict>=(3 if steady else 1) or self.run.missing>=(23 if steady else 10) or (not keep and self.fail>=26))
        if first_doubt or self.run.missing>=24 or (not keep and self.fail>48) or self.run.conflict>=4:
            if self.tries<3:
                reason='conflict' if self.run.conflict else 'missing' if self.run.missing else 'no_target'
                if self.discover is not None:
                    self.discover.close()
                    self.discover.extra.clear()
                self.answers=None;self.run=None;self.deadline=f+240
                self.fail=0
                return Action('skip',meta=dict(skill='reconsider',reason=reason))
            return
        action.meta.update(roles=self.answers[0],attempt=self.tries,at=self.anchor_stamp,round=self.restart)
        if saved:action.meta.update(partial=int(self.run.view.body.partial),stable=bool(steady))
        return action

def attach(base,manager,method='pieces',delayed_only=False,transport=False,probe=''):
    class Expedition(base):
        def reset_game(self):
            inst=getattr(self,'_collect',None)
            if inst:inst.close()
            self._collect=None
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_collect',None) is None:
                    spec=eligible(o.info,delayed_only)
                    if 'region' in probe and spec and spec['home']!='upper':spec=None
                    mode='normal'
                    if transport and spec:
                        mode='verifylongguard'
                        if spec['home']=='point':mode='markpayload'+mode
                    self._collect=Field(spec,self._reader,manager,method,mode+probe) if spec else False
                if self._collect:
                    a=self._collect.step(o)
                    if a is not None:return a
                    self._collect.close()
                    self._collect=False
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                if getattr(self,'_collect',False):self._collect.close()
                self._collect=False
            return super().step(o,tools)
    return Expedition
