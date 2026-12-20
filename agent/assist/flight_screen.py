"""Keyboard shooting. Recognize a body first, line up one visible opponent
and avoid approaching objects. Keep the same action vocabulary on every frame.
"""
from collections import deque
import math
import numpy as np
from .attack_controls import label,pulse
from .flight_identity import Identity,motion
from gga.protocol import Action

def draw(a,p):
    return math.hypot(a.x-p.x,a.y-p.y)

class Sight:
    def __init__(self):
        self.prev=[]
        self.f=-1
    def split(self,t,own,parts,identity):
        # Associate points by size, local appearance and displacement.
        # Use only part positions from the last decision.
        near=[];targets=[]
        dt=max(1,t-self.f)
        for p in parts:
            if p is own or (abs(p.x-own.x)<.61*own.w and abs(p.y-own.y)<.61*own.h):continue
            if p.y<.075 or p.y>.975 or p.x<.007 or p.x>.993:continue
            size=p.hits/max(1,own.hits)
            same=float(np.linalg.norm(p.color-own.color))<105.
            if identity.flat and same:continue
            if not identity.flat and (p.detail<25 or size<.032 or max(p.w,p.h)>.153):continue
            if not identity.flat and abs(p.y-own.y)<.45*own.h and abs(p.x-own.x)<1.48*own.w and size<.37:continue
            # Thin projectiles can be smaller than one short motion.
            best=.24
            if dt<=10:
                for q in self.prev:
                    if abs(q.x-p.x)>.161 or abs(q.y-p.y)>.23:continue
                    ratio=p.hits/max(1,q.hits)
                    if not .49<ratio<2.1:continue
                    cost=.13*abs(math.log(ratio))+.0014*float(np.linalg.norm(p.color-q.color))+draw(p,q)
                    if cost<best:
                        best=cost
                        p.dx=(p.x-q.x)*4/dt;p.dy=(p.y-q.y)*4/dt
            if size>.46 and .38<p.w/p.h<2.8 and p.y<own.y-.035 and p.dy>=-.064:
                targets.append(p)
            if (p.y>=own.y-.53 and p.y<own.y+.11 and (p.dy>-.04 or p.y>own.y-.07)):
                near.append(p)
        self.f=t;self.prev=parts
        return near,targets

def move(own,threats,targets,identity,obs,mode,last,settings):
    speed=identity.step
    pressed=motion(obs.held,identity.book['move'])
    x=own.x+pressed[0]*speed
    y=own.y+pressed[1]*speed
    x=max(.024,min(.976,x));y=max(.025,min(.975,y))
    ideal=settings[0] or (.79 if identity.flat else .83)
    def worth(p):
        tx=max(0.,min(1.,p.x+2.*p.dx))
        horizontal=abs(tx-x)
        return horizontal+.19*(y-p.y)-.06*(1 if last and abs(last-p.x)<.083 else 0.)
    enemy=min(targets,key=worth) if targets else None
    aim=.5 if enemy is None else min(.968,max(.032,enemy.x+1.15*enemy.dx))
    if mode.endswith('still'):return 0,0,aim,0.
    choices=[]
    for ax in (-1,0,1):
        for ay in (-1,0,1):
            tx=x+speed*ax;ty=y+speed*ay
            if (ax<0 and tx<.014)or(ax>0 and tx>.986)or(ay<0 and ty<.095)or(ay>0 and ty>.94):continue
            risk=0.
            for p in threats:
                dx,dy=p.dx,p.dy
                if not dx and not dy:dy=.045 if p.hits<own.hits*.45 else .032
                r=max(.02,(p.w+own.w)*.47)
                v=max(.027,(p.h+own.h)*.51)
                if abs(p.x-x)>.23+abs(dx)*3 or abs(p.y-y)>.37+abs(dy)*3:continue
                for wt,z in ((.59,.4),(1.,1.),(.57,1.65)):
                    ddx=(p.x+(1.+z)*dx-(x+ax*speed*min(z,1.)))/(r+.006*z)
                    ddy=(p.y+(1.+z)*dy-(y+ay*speed*min(z,1.)))/(v+.009*z)
                    d=ddx*ddx+ddy*ddy
                    if d<12:risk+=wt*math.exp(-.63*d)
            wall=max(0.,.096-min(tx,1.-tx))*.43
            if mode.endswith('line'):risk=0.
            utility=-(1.7 if enemy else .58)*abs(aim-tx)-.78*abs(ty-ideal)-wall
            utility-=min(6.,risk)*settings[1]
            utility-=.009*abs(ax)+.016*abs(ay)
            choices.append((utility,-risk,ax,ay))
    _,cost,ax,ay=max(choices)
    return ax,ay,aim,round(float(-cost),3)

class FlightScreen:
    def __init__(self,book,reader,mode='visual'):
        self.book=book
        self.reader=reader
        self.retry_text=mode.endswith('read')
        self.response_time=-1000
        self.likely=None
        self.unmoved=0.
        self.last_repeat=-1000
        mode=mode.removesuffix('read')
        self.mode=mode
        self.identity=Identity(book)
        self.sight=Sight()
        self.scanned=-100
        self.since=None
        self.first=None
        self.missing=0
        self.seen=0
        self.live=0
        self.aim=None
        self.reveal=-100
        self.tried=-100
        self.sent=[]
        self.prompts={}
        self.uses=[]
        self.restarts=0
        self.movable=False
        from .prompt_effects import Effects,Trial
        self.effects=Effects()
        self.experiment=Trial()
        self.status=None
        self.vectors=None
        self.portion=1.
        if mode in ('visualpaths','visualsteps','visualguard','visualscan'):
            from .flight_vectors import Vectors
            self.vectors=Vectors()
        self.tune=mode in ('visualtest','visualtrial')
        self.remember=mode in ('visualtools','visualtest')
    def step(self,obs):
        f=obs.frame
        b=self.book
        if self.first is None:self.first=f
        if self.since is None:self.since=f-99
        stage=button=''
        if f-self.since<8:
            return Action('skip',{},meta=dict(skill='flight_check',stage='wait'))
        identity=self.identity
        own,parts=identity.observe(obs)
        if own is None:
            self.missing+=1
        else:self.missing=0
        verify=[]
        waiting=False
        if self.retry_text and b['tutorial']:
            if own:
                if self.likely is None or draw(own,self.likely)>.012:
                    self.response_time=f;self.unmoved=0.
                elif any(motion(obs.held,b['move'])):self.unmoved+=1
                self.likely=own
                waiting=(f-self.response_time>=24 and self.unmoved>=2)
            else:
                self.likely=None
                waiting=self.missing>=9
        read=(f==self.first or (waiting and f-self.scanned>=27 and f-self.last_repeat>=65) or (f-self.scanned>=14 and self.missing>=2)or
              b['tutorial']and f-self.scanned>40 and len(self.prompts)<5)
        if read:
            lines=self.reader().scan(obs.image,960,34)
            stage,button=label(lines,b)
            if self.retry_text and not stage and b['tutorial'] and f-self.last_repeat>=34:
                from .attack_controls import reread
                if waiting:self.last_repeat=f
                found=reread(self.reader(),obs.image,b,lines,waiting)
                if found:
                    stage,button,lines,verify=found
                    self.last_repeat=f
            self.scanned=f
            if self.remember:self.effects.read(lines,f,stage,button)
            if self.tune and stage=='retry':self.experiment.end(f,lines,obs.info)
            if stage in ('focus','retry','begin')and f-self.since>=18:
                self.restarts+=1;self.since=f
                self.uses.clear()
                self.sight=Sight()
                if self.vectors:self.vectors.clear()
                self.portion=1.
                self.aim=None
                self.missing=0
                if not self.movable:self.identity=Identity(b)
                self.identity.previous=None
                if stage=='focus':
                    return Action('click',dict(x=obs.info['width']//2,y=obs.info['height']//2),
                                  meta=dict(skill='entry',stage=stage))
                return pulse([button],[],obs,dict(skill='entry',stage=stage,key=button))
            if stage in ('repeat','single'):
                self.uses=[button]*(8 if stage=='repeat' else 1)
                self.prompts[button]=f
        pulses=[];keys=[]
        note=dict(skill='keyboard_ship',stage=stage,prompt=button,seen=self.seen,
                  matched=identity.positives,opposite=identity.negatives,last=identity.certainty,rounds=self.restarts)
        if verify:note['reread']=verify
        if own:
            self.seen+=1
            self.live=f
            if identity.positives>=2:self.movable=True
            active,targets=self.sight.split(f,own,parts,identity)
            setup=self.experiment.tune()
            if self.vectors:
                ax,ay,aim,cost,extra=self.vectors.steer(obs,own,active,targets,identity,self.aim,self.mode,self.portion)
                note.update(extra)
            else:ax,ay,aim,cost=move(own,active,targets,identity,obs,self.mode,self.aim,setup)
            self.aim=aim
            if ax:keys.append(b['move'][int(ax>0)])
            if ay:keys.append(b['move'][2+int(ay>0)])
            look=self.mode in ('visualscan','visualguard') and self.movable
            delay=12 if look else setup[2]
            if b.get('reveal') and (look or not targets) and f-self.reveal>=delay and self.seen>=3:
                pulses=[b['reveal']];self.reveal=f
            note.update(pos=own.summary(),step=round(identity.step,3),aim=round(float(aim),3),
                        threats=len(active),targets=len(targets),cost=cost)
        elif f-self.live>202 and f-self.first>260 and f-self.since>140:return
        elif b['tutorial']and f-self.first<60 and f-self.since>=12:keys=[b['move'][1]]
        if self.remember and not self.uses and own and b['tutorial']:
            self.uses,use=self.effects.pick(f,note.get('targets',0),note.get('cost',0)>.56)
            note.update(alarm=self.effects.alarm,roles=dict(self.effects.keys),application=use)
        if self.tune:note.update(style=self.experiment.active,card=self.experiment.last_score,trials=self.experiment.attempts)
        sustained=None
        if self.uses:
            pulses=self.uses[:2];self.uses=self.uses[2:]
        elif b['fire'] and not (self.remember and self.effects.alarm and (f//4)%3):
            k=next((v for v in b['fire'] if v in self.prompts),b['fire'][0])
            if b.get('held') and len(keys)<obs.info.get('max_keys',1):sustained=k
            else:pulses=[k]
        note.update(base=keys,fire=pulses)
        if sustained:note['held_fire']=sustained
        self.portion=note.get('motion_frames',4)/4
        held=keys+([sustained] if sustained else [])
        cmd=pulse(pulses,held[:obs.info.get('max_keys',1)],obs,note)
        if self.portion<1 and keys:
            from gga.protocol import Action as Output
            seq=[]
            for part in cmd.params['steps']:
                for _ in range(part['duration_frames']):
                    chosen=[k for k in part['keys']if len(seq)<note['motion_frames'] or k not in keys]
                    seq.append(dict(keys=chosen,buttons=[],duration_frames=1))
            return Output('sequence',dict(steps=seq),meta=note)
        return cmd

def attach(base,mode='visual',predict=False,recognize=None):
    from .attack_controls import describe
    if recognize is None:recognize=describe
    class FlightPlayer(base):
        def reset_game(self):
            self._air=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_air',None) is None:
                    offer=recognize(obs.info)
                    self._air=False
                    # Arrow movement alone does not imply screen-vertical fire.
                    # Honour explicit orientation or the visible reveal mechanic.
                    if offer and (offer['vertical'] or (offer['reveal'] and offer['auto'])):
                        selected='visualpathsread' if predict and offer['reveal'] and offer['auto'] else mode
                        self._air=FlightScreen(offer,self._reader,selected)
                if self._air:
                    reply=self._air.step(obs)
                    if reply is not None:return reply
                    self._air=False
            except Exception as exc:
                self._air=False
                print('Flight control unavailable',type(exc).__name__,flush=True)
            return super().step(obs,tools)
    return FlightPlayer
