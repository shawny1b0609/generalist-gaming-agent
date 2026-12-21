"""Interpret limited steering, then verify the action response in play."""
import numpy as np
import re
from .field_candidates import pixels,rectangle,objects
from .phase_controls import split
from .side_response import Find,inputs
from .crossing_tracks import Moving
from .crossing_path import route
from .own_patch import Patch
from gga.protocol import Action
from .bindings import listed_keys

def offer(info):
    role=split(info)
    c=role.movement
    purpose=info.get('description','')
    if not re.search(r'\b(?:steer|move\w*|slide|go|control\w*)\b',c,re.I):return
    if not re.search(r'\b(?:right|d)\b',c,re.I) or not re.search(r'\b(?:left|a)\b',c,re.I):return
    if re.search(r'\b(?:jump|fire|quicker|shoot|attack|rotate|brake|reverse|accelerate|throttle|interact|throw|aim|select|boost|pass|up|down|climb|dash|turn|hold to)\b',c,re.I):return
    if re.search(r'\b(?:goals?|ball|puck|return|bounce|blocks?|beat|rhythm)\b',purpose,re.I):return
    evade=bool(re.search(r'\b(?:dodge|avoid\w*|evade|surviv\w*|without (?:hitting|crashing)|steer clear)\b',purpose,re.I))
    collect=bool(re.search(r'\b(?:collect\w*|catch\w*|pick up|gather\w*)\b',purpose,re.I))
    if not (evade or collect):return
    keys=listed_keys(c)
    if not keys<=set('arrowleft arrowright arrowdown arrowup a d'.split()):return
    if {'arrowleft','arrowright'}<=keys:pair=('ArrowLeft','ArrowRight')
    elif {'a','d'}<=keys:pair=('a','d')
    else:return
    return pair,collect,evade

def pulse(pair,signed,meta):
    down=([pair[int(signed>0)]] if signed else [])
    if not down:return Action('skip',meta=meta)
    steps=[dict(keys=down,buttons=[],duration_frames=abs(signed)),dict(keys=[],buttons=[],duration_frames=0)]
    return Action('sequence',dict(steps=steps),meta=meta)

class Steer:
    def __init__(self,spec,mode):
        self.pair,self.collect,self.evade=spec
        self.by_effect='by_effect'in mode
        if self.by_effect:
            from .axis_distance import Distance
            self.find=Distance(self.pair)
        else:
            self.find=Find(self.pair)
        self.traffic=Moving(common='stream'in mode)
        self.traffic.aligned='smooth'in mode
        self.round=0;self.mode=mode
        self.turns=0;self.rect=None;self.seen=0
        self.decisions=0;self.patch=None;self.encounters=None
    def decide(self,o):
        pic=pixels(o.image)
        f=o.frame
        if self.rect is None or not self.find.stats:self.rect=rectangle(pic)
        units=objects(pic,self.rect)
        self.traffic.update(f,units,self.rect)
        self.turns+=1
        quality=0.
        candidates=units
        if self.patch:
            match=self.patch.at(pic,self.rect)
            if match:
                hit,quality=match
                candidates=hit[None]
        body=self.find.observe(candidates,f,o.program,pic.shape[1])
        if body is not None and self.patch is None and 'patch'in self.mode:
            self.patch=Patch(pic,body)
        if body is None:
            if self.find.stats:
                if self.find.lost>9:return
                return Action('skip',meta=dict(skill='unseen',miss=self.find.lost))
            if self.turns>20:return
            series=[1,0,-3,0,-1,0,3,0,3,0,-1,0,-3,0,1] if self.by_effect else [-2,0,2,-2,0,2,2,0,-2,0,-3,0,3]
            code=series[(self.turns-1)%len(series)]
            return pulse(self.pair,code,dict(skill='identify',n=self.turns,key=code))
        self.decisions+=1
        near=self.traffic.incoming(body,f,self.rect)
        if len(near):self.seen+=1
        if self.decisions>70 and not self.seen:return
        u=inputs(o.program,f,self.pair)
        motor=self.find.stats
        value=np.ones(len(near),np.float32) if self.collect else None
        avoid=[]
        if self.encounters:
            value,avoid=self.encounters.watch(f,pic,body,near,motor,u)
        fixed=self.by_effect and self.find.kind=='press'
        cmd,more=route(self.rect,body,motor,u,near,value,mode=self.mode,one_step=fixed)
        if self.by_effect:more.update(kind=self.find.kind,samples=self.find.used,fixed=fixed)
        info=dict(skill='steer',patch=round(quality,3),body=body[:4].tolist(),box=self.rect,guess=round(motor.base,2),
            speed=round(motor.speed,2),error=round(motor.error or 0.,2),move=cmd,
            velocity=round(motor.velocity,2),flow=near[:9].round(2).tolist(),**more)
        if self.encounters:
            info.update(avoid=avoid,episodes=len(self.encounters.ends),event=self.encounters.events[-1] if self.encounters.events else None)
        return pulse(self.pair,cmd,info)
