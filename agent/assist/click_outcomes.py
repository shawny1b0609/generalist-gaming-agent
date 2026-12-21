"""Practice direct capture with optional sighting. A clicked object can
remain visible at the arrival grid even after a successful action."""
import math,cv2,numpy as np
from gga.protocol import Action
from .click_intent import find_entry,job
from .click_route import button
from .hit_field import Aim
from .screen_text import image
from .visible_return import command
from .read_ending import replay_pending

class Contact:
    def __init__(self,reader,kind,mode='single'):
        self.reader=reader
        self.kind=kind
        self.mode=mode
        self.since=self.end=self.good=self.menu=self.next=-1.
        self.count=0
        self.init_time=None
        self.sweep=0
        self.current=None
        self.attempts=0
        self.area=None
        self.lock=None
    def start(self,t):
        self.since=self.good=self.menu=t
        self.current=Aim('','',self.mode)
        self.end=t+.48
        self.count+=1
        self.sweep=0
        self.lock=None
        self.area=None
        self.travels=0
        self.reveal=None
        if self.kind=='reveal' and self.mode in ('faint','expose','settle','settle2'):
            from .search_contrast import Reveal
            self.reveal=Reveal(self.mode)
    def look(self,t):
        # Visit the interior in both dimensions. Do not send a click before
        # seeing a candidate. A pure mouse move changes the visible scene.
        l,y,r,b=self.area
        self.travels+=1
        x=round(l+(r-l)*(.12+.76*((.61803398875*self.travels) % 1)))
        v=round(y+(b-y)*(.15+.75*((.41421356237*self.travels) % 1)))
        return Action('move',dict(x=x,y=v),dict(skill='illuminate',n=self.travels))
    def inspect(self,o,opening):
        t=o.elapsed_s
        self.menu=t
        rows=self.reader.scan(o.image,1080,30)
        if opening:
            pt=find_entry(rows,o.info)
            if not pt:return
        else:
            answer=command(o.info,rows)
            if not answer or answer[0]!='left':return
            l,b,r,d=answer[2]
            if replay_pending(o,answer[2]):return Action('skip',meta=dict(skill='pending_return'))
            pt=(l+r)/2,(b+d)/2
        self.start(t)
        return Action('click',dict(x=round(pt[0]),y=round(pt[1])),dict(skill='entry' if opening else 'resume',round=self.count))
    def step(self,o):
        t=o.elapsed_s
        if self.init_time is None:self.init_time=t
        if self.current is None:
            if t-self.init_time>3.:return
            if self.menu<0. or t-self.menu>1.:
                a=self.inspect(o,True)
                if a:return a
            return Action('skip',meta=dict(skill='check_start'))
        if t<self.end:return Action('skip',meta=dict(skill='opening'))
        if t-self.menu>1.35 and (self.current.changed or t-self.good>1.6 or t-self.menu>5.):
            a=self.inspect(o,False)
            if a:return a
        pic=image(o.image)
        if self.mode in ('readouts','scan','faint','expose','settle','settle2') and self.area is None:
            from .status_rows import readouts
            from .field_candidates import rectangle
            h,w=pic.shape[:2]
            self.current.panels=readouts(self.reader.scan(o.image,1280,30),w,h)
            self.area=rectangle(pic)
            self.menu=t
        if self.reveal:
            shot=self.reveal.step(pic,t,self.area,self.current.panels)
            if shot is not None:
                self.good=t
                self.current.last=[]
                self.current.fired=None
                return shot
        a=self.current.sample(pic,t)
        if a is not None:
            self.good=t
            self.sweep=0
            self.attempts+=1
            if self.area:a.meta.update(filtered=self.current.ignored,panels=self.current.panels)
            return a
        if t-self.good>8:return
        if self.kind=='reveal' and self.mode in ('scan','faint','expose','settle','settle2') and t-self.good>.55 and not self.current.changed:
            self.sweep+=1
            if self.sweep%3==1:return self.look(t)
        return Action('skip',meta=dict(skill='survey'))
