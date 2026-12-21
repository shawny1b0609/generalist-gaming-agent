"""Discover dual or coupled controls under a compact crossing threat.
No level templates, stored paths, object colour or game names are input.
"""
import re,cv2,numpy as np
from gga.protocol import Action
from .linked_tracks import Discover
from .rail_motion import Rail,picture
from .repeated_input import Confirm,fresh
from .moving_spot import Spot,Banner,surface,cover
from .crossing_choices import decide,held

def offer(info):
    text=info.get('controls','');desc=info.get('description','')
    if not re.search(r'\b(?:avoid\w*|dodge|evade|do not (?:hit|touch)|stay clear)\b',desc,re.I):return
    if not re.search(r'\b(?:balls?|orb|puck|boulder|projectile)\b',desc,re.I):return
    if re.search(r'\b(?:shoot|jump|aim|fire|click|mouse|catch|collect)\b',text,re.I):return
    pair=None
    if re.search(r'\barrow keys\b',text,re.I):pair=(('ArrowLeft','ArrowRight'),('ArrowUp','ArrowDown'))
    elif re.search(r'\bWASD\b',text,re.I):pair=(('a','d'),('w','s'))
    if not pair:return
    start=re.search(r'\b(Space|Enter|Return)\b[^.;]{0,42}\b(?:start|begin|play)\b',text,re.I)
    if not start:return
    k='Enter'if start[1].lower()!='space'else 'Space'
    boost=bool(re.search(r'\b'+k+r'\b[^.;]{0,39}\b(?:speed\w*|accelerat\w*|boost\w*)\b',text,re.I))
    return pair,k,boost

def pulse(commands,meta):
    out=[]
    for j in range(4):
        keys=[k for k,count in commands if j<count]
        if out and keys==out[-1]['keys']:out[-1]['duration_frames']+=1
        else:out.append(dict(keys=keys,buttons=[],duration_frames=1))
    return Action('sequence',dict(steps=out),meta=meta)

class Linked:
    def __init__(self,spec,mode='relative'):
        self.pairs,self.start,self.boost=spec
        self.mode=mode
        self.confirm=Confirm()
        self.banner=None;self.rounds=0
        self.restart=True;self.groups={};self.tries=0;self.step_id=0
        self.exam=Discover(self.pairs)
        self.failures=0
        self.previous=None
    def step(self,obs):
        f=obs.frame
        pic=picture(obs.image)
        if self.banner is None:
            self.banner=Banner(pic)
            if self.banner.reference<.035:return
        view=self.banner.rect
        mask=surface(pic,view)
        if self.confirm.key:
            follow=self.confirm.inspect(obs,cover(mask)>.12 and self.banner.similar(mask)>.55,
                          dict(skill='begin',round=self.rounds))
            if follow is False:return
            if follow is not None:return follow
        if self.restart or self.banner.returned(mask):
            self.restart=False;self.rounds+=1
            self.spot=Spot(view);self.step_id=0
            self.previous=None
            meta=dict(skill='begin',round=self.rounds)
            if 'confirm' in self.mode:return self.confirm.begin(obs,self.start,meta)
            if 'edge' in self.mode:return fresh(obs,self.start,meta)
            return pulse([(self.start,2)],meta)
        self.step_id+=1
        if cover(mask)>.12:
            if self.step_id>17 and not self.groups:return
            return Action('skip',meta=dict(skill='cover'))
        if len(self.groups)<len(self.pairs):
            self.exam.observe(obs)
            for pair,spec in self.exam.complete.items():
                if pair in self.groups:continue
                self.groups[pair]=[Rail(unit,pair) for unit in spec['units']]
                if any((pic.shape[1],pic.shape[0])!=tuple(item['pixels'])for item in spec['units']):return
        motion=[]
        data={int(round(t*obs.info.get('fps',20))):raw for t,raw in obs.frames}
        prev=picture(data[f-1]) if f-1 in data else None
        lost=0
        for pair,rail in self.groups.items():
            for unit in rail:
                if not unit.read(pic,f,prev,f-1):lost+=1
                motion.append(unit.values())
        exclude=[]
        if self.mode.startswith(('masked','auto')):
            for rail in self.groups.values():
                for unit in rail:
                    if unit.misses:continue
                    x,y=unit.x,unit.y
                    a,b=.44*unit.width,.43*unit.height
                    exclude.append((x-a,y-b,x+a,y+b) if not unit.axis else (y-b,x-a,y+b,x+a))
        self.spot.step(pic,f,mask,exclude)
        if self.mode.startswith('auto'):
            for pair,rail in self.groups.items():
                code=held(obs.program,f,pair)
                for unit in rail:
                    if self.previous and unit in self.previous and not unit.misses:
                        origin,stamp,expected,other=self.previous[unit]
                        if f-stamp==4 and abs(expected-other)>unit.width*.12:
                            gap=unit.x-origin
                            err=abs(gap-expected);alt=abs(gap-other)
                            if min(err,alt)<max(2.5,.3*abs(expected-other)):
                                if err<alt:unit.relative+=1
                                else:unit.fixed+=1
                    if self.previous is None:self.previous={}
                    if unit.misses:self.previous.pop(unit,None);continue
                    direct=np.r_[unit.drift,unit.speed]
                    reverse=direct if unit.drift*unit.base>=0 else direct*[1,-1,-1]
                    self.previous[unit]=(unit.x,f,float(reverse[code].sum()),float(direct[code].sum()))
        if len(self.groups)<len(self.pairs):
            if self.tries>=25:return
            # Demand forward and reverse evidence before making any decision.
            order=(0,None,1,1,None,0)
            p=next(pair for pair in self.pairs if pair not in self.groups)
            i=order[self.tries%len(order)]
            self.tries+=1
            return pulse([]if i is None else [(p[i],2)],dict(skill='map',groups=len(self.groups),n=self.tries))
        if len({r[0].axis for r in self.groups.values()})!=len(self.groups):return
        self.failures=self.failures+1 if lost>=2 else 0
        if self.failures>12:return
        ball=self.spot
        pred=ball.project(np.arange(1,17)+(f-(ball.last or f)))
        commands=[]
        features=[]
        for pair,rail in self.groups.items():
            j=rail[0].axis
            region=[view[j],view[j+2]]
            units=[[u.x,u.y,.5*u.width,.5*u.height,*u.rates('fixed' not in self.mode)]for u in rail if u.misses<=1]
            action=0;details={}
            if pred is not None and self.mode!='still':
                action,details=decide(units,j,region,held(obs.program,f,pair),pred[:,None],np.full((1,2),ball.radius),bounce=True)
            if action:commands.append((pair[int(action>0)],abs(action)))
            features.append(details)
        if self.boost and self.mode.endswith('fast'):commands.append((self.start,3 if 'tap' in self.mode else 4))
        return pulse(commands,dict(skill='crossing',round=self.rounds,probe=self.tries,
                     target=None if ball.pos is None or ball.missing else ball.pos.tolist(),
                     velocity=None if ball.velocity is None else ball.velocity.round(2).tolist(),
                     status=motion,gaps=features,lost=lost))
