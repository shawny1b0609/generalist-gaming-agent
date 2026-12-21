"""Compare short legal movement sequences. Use measured response and
recent threat velocities. No rules specific to a particular scene.
"""
from itertools import product
import numpy as np
from gga.protocol import Action
from .control_law import LearnKeys,integrate
from .side_response import inputs
from .find_family import Families,norm
from .bring_back import Trip
from .field_candidates import pixels
from .check_progress import Echo

class Motor:
    def __init__(self,axes,diagonals):
        self.axes=axes
        self.law=LearnKeys()
        allowed=[(0,0),(-1,0),(1,0),(0,-1),(0,1)]
        if diagonals:allowed.extend(list(product((-1,1),repeat=2)))
        self.sequences=np.array(list(product(allowed,repeat=3)),np.float32)
        self.params=None
    def decide(self,obs,rect,body,threats,target,up,mode):
        l,t,r,b=rect
        u=float(min(r-l,b-t))
        incoming=np.array([inputs(obs.program,obs.frame,pair).mean() for pair in (self.axes[:2],self.axes[2:])])
        state=dict(avatar=body[:2]/u,current=incoming,response=(.35,.024))
        self.law.update(obs,state,'least')
        params=self.params=state['physical_params']
        v=state['committed']*u
        pos=body[:2]+v
        commands=self.sequences
        self.details={}
        if 'long'in mode and params[0]>=.63:
            from .stopping_distance import choose
            key,self.details=choose(commands,params,u,v,pos,incoming,rect,max(3.,.37*float(body[2:4].mean())),threats,target,up,mode)
            return key
        score=np.zeros(len(commands))
        current=incoming
        size=max(3.,.37*float(body[2:4].mean()))
        lo=np.array([l,t])+size
        hi=np.array([r,b])-size
        if len(threats):
            threats=threats[np.argsort(norm(threats[:,:2]-body[:2]))[:10]]
            rad=.36*threats[:,2:4].mean(1)+size
        for h in range(4):
            action=commands[:,min(2,h)]
            v=u*integrate(params,v/u,current,action)
            before=pos
            pos=np.clip(before+v,lo,hi)
            if target is None:score+=.014*norm(pos-(lo+hi)/2)
            else:
                gap=(pos[:,1]-t)if up else norm(pos-target[:2])
                score+=(.19+.067*h)*gap
                if not up:score-=.64*size*np.exp(-gap/(size+.25*target[2]))
            if len(threats) and 'unsafe'not in mode:
                dest=threats[:,:2]+threats[:,4:6]*4*(h+2)
                delta=pos[:,None,:]-dest[None,:,:]
                dist=norm(delta)
                margin=(dist-rad)/np.maximum(rad,2.)
                danger=np.clip(1.-margin*1.5,0.,2.3)
                risk=(1.35*(margin<0.)+danger)*rad
                score+=risk.sum(1)*.95*(.63**h)
            score+=norm(action-current)*(.045*size)
            current=action
        choice=commands[score.argmin(),0].astype(int)
        return choice
    def action(self,direction,meta):
        keys=[self.axes[2*i+int(k>0)] for i,k in enumerate(direction)if k]
        if not keys:return Action('skip',meta=meta)
        return Action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_frames=4),dict(keys=[],buttons=[],duration_frames=0)]),meta=meta)

class Run:
    def __init__(self,info,spec,role_pic,items,labels,gauge,mode):
        self.spec=spec
        self.mode=mode
        self.view=Families(role_pic,items,labels)
        self.view.body.border='border' in mode
        self.drive=Motor(spec['axes'],info.get('max_keys',1)>=2)
        self.attachment=None
        if 'mark'in mode:
            from .stable_mark import Mark,Attached
            me=items[labels['player']-1]
            self.view.body.mark=Mark(role_pic,me)
            if spec['home']=='point':
                self.attachment=Attached(role_pic,me,[items[j-1]for j in labels.get('take',[])])
        self.trip=Trip(spec,items,labels,gauge)
        self.gauge=gauge
        self.missing=0;self.conflict=0
        self.echo=Echo()
        self.age=0
        self.chooser=None
        self.check=None
        if 'certain'in mode:
            from single_event import Contact
            self.check=Contact(role_pic,items,labels)
    def step(self,o):
        pic=pixels(o.image)
        body,units=self.view.see(pic,o.frame)
        self.age+=1
        expected=None
        if 'verify'in self.mode and self.drive.law.count>=6:
            l,t,r,b=self.view.area
            possible=self.drive.law.pred.get('least')
            if possible is not None:expected=possible*min(r-l,b-t)
        if body is not None and not self.echo.check(o,body,self.spec['axes'],expected):
            self.conflict+=1
            self.view.body.last=None
            self.echo=Echo()
            body=None
        if body is None:
            self.missing+=1
            if self.spec['home']=='upper' and (self.age<=4 or self.missing in (3,5,7)):
                return self.drive.action((0,1),dict(skill='leave_edge',miss=self.missing))
            return Action('skip',meta=dict(skill='lost_body',miss=self.missing))
        self.missing=0
        if self.attachment:units['attached']=self.attachment.read(pic,body)
        job,target=self.trip.role(pic,body,units,o.frame,self.view.area,self.mode)
        if self.chooser is not None:
            try:
                self.chooser.observe(o)
                self.chooser.estimate.collision=self.check
                job,target=self.chooser.refine(self.trip,body,units,o.frame,self.view.area,job,target)
                if self.check is not None:self.check.remember(o.frame,body,units['take'],pic)
            except (TypeError,ValueError,ArithmeticError,IndexError,RuntimeError,KeyError):
                self.chooser=None
        up=job=='return' and self.trip.home=='upper'
        direction=self.drive.decide(o,self.view.area,body,units['threats'],target,up,self.mode)
        meta=dict(skill='trip',job=job,me=body[:2].tolist(),q=round(self.view.body.confidence,2),
            target=target[:2].tolist()if target is not None else None,seen=len(units['take']),risk=len(units['threats']),
            conflicts=self.conflict,keys=direction.tolist(),event=self.trip.receipt,receipts=self.trip.observed,
            motion=self.drive.params[:3].round(4).tolist())
        meta.update(self.drive.details)
        if self.chooser is not None:meta.update(self.chooser.estimate.note)
        if self.view.body.mark:meta.update(recoveries=self.view.body.flags,attached=units.get('attached'))
        if self.gauge is not None:meta.update(load=self.gauge.last)
        if 'verify'in self.mode:meta.update(separation=self.trip.outcome)
        return self.drive.action(direction,meta)
