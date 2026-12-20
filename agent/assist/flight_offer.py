"""Bind cursor follow and an optional evasion key to observed controls only.
Hand unknown openings, busy backgrounds and other pointer actions back to
the general controller. Keep the same coordinate system as the viewport.
"""
import cv2,numpy as np,re
from .flight_choices import Flight
from gga.protocol import Action

def ability(info,book):
    if not (book and book.pointer):return
    c=' '.join(info['controls'].lower().split())
    if not re.search(r'\b(?:mouse|pointer|cursor)\b.{0,48}\b(?:pointer|follow|move|fly|steer)\b|\b(?:follow|fly|move|steer)\b.{0,45}\b(?:mouse|pointer|cursor)\b',c):return
    if re.search(r'\b(?:aim|fire|drag|shoot|rotate|jump|click to attack)\b',c):return
    match=re.search(r'\b([a-z])\b.{0,10}\b(?:dash|ram|dodge)\b',c)
    if not match:return
    return next((int(k) for k,v in book.describe()['slots'].items()
                if v==[match[1]] and book.key_permission(int(k))),None)

class Shelter:
    def __init__(self,book,slot,info,stats,mode='react'):
        self.book=book
        self.slot=slot
        self.stats=stats
        self.mode=mode
        self.plan=None
        self.baseline=None
        self.ready_at=None
        self.dim=0
        self.light=0
        self.anywhere=(book.begin=='click' and book.retry=='click' and
            bool(re.search(r'\bclick\s+anywhere\b',info['controls'].lower())))
        self.idle=0
    def step(self,obs):
        if self.anywhere:
            img=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
            light=float(cv2.resize(img,(160,96),interpolation=cv2.INTER_AREA).mean())
            if self.baseline is None:self.baseline=light
            self.light=max(light,self.light*.9985)
            self.dim=self.dim+1 if light<min(1.2*self.baseline,.79*self.light) else 0
            if self.ready_at is None or (obs.frame>=self.ready_at and self.dim>=4):
                self.ready_at=obs.frame+36
                self.plan=None
                self.dim=0
                self.stats['open_clicks']=1+self.stats.get('open_clicks',0)
                return Action('click',dict(x=obs.info['width']//2,y=obs.info['height']//2),
                            meta=dict(skill='interface',mode='anywhere'))
        if self.plan is None:self.plan=Flight(self.book,self.slot,self.mode)
        reply=self.plan.step(obs)
        if reply is None:return
        if reply.meta['press']:self.stats['abilities']=1+self.stats.get('abilities',0)
        self.idle=0 if reply.meta['n'] else self.idle+1
        if self.idle>=60:return
        return reply
