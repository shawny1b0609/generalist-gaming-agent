"""Choose between collecting, carrying and returning.
The only score-like observation comes from the on-screen inventory.
"""
import re,numpy as np
from .phase_controls import split
from .bindings import listed_keys
from .load_status import Gauge
from .find_family import norm

def specification(info):
    t=split(info)
    full=info['controls']
    code=t.open_key
    if not code:
        p=re.search(r'\b(?:press|hit|tap) (space|enter) to (?:begin|play|start)\b',full,re.I)
        if p:code=p[1].title()
    keys=listed_keys(t.movement)
    if {'arrowleft','arrowright','arrowup','arrowdown'}<=keys:axes=('ArrowLeft','ArrowRight','ArrowUp','ArrowDown')
    elif {'a','d','w','s'}<=keys:axes=('a','d','w','s')
    else:return
    desc=info['description'].lower()
    if not re.search(r'\b(?:collect\w*|pick up|recover|gather\w*|fetch|bring|retrieve\w*|haul)\b',desc):return
    if not re.search(r'\b(?:swim|fly|move|steer|control|navigate|walk|guide)\b',full,re.I):return
    if re.search(r'\b(?:jump|thrust|dash|fire|push|slice|shoot|rotat|attack|build|throw|turn|launch|select|aim|grid|step|interact)\w*\b',full,re.I):return
    if re.search(r'\b(?:grid|turn-based|lanes?|platforms?|maze|keep on|stay on|stay inside)\b',desc):return
    home='none'
    if re.search(r'\b(?:bring|deliver\w*|bank|deposit\w*|return|store)\b',desc):
        home='point'
        if re.search(r'\b(?:resurface|surface)\b',desc):home='upper'
    return dict(axes=axes,home=home,open=code)

def closest_line(a,b,p):
    delta=b-a
    t=np.clip(np.dot(p-a,delta)/max(float(delta@delta),.001),0.,1.)
    return np.linalg.norm(a+t*delta-p)

class Trip:
    def __init__(self,spec,items,roles,gauge=None):
        self.gauge=gauge
        self.home=spec['home']
        self.point=None
        if self.home=='point' and roles.get('return'):
            self.point=np.asarray(items[roles['return'][0]-1]['box'],np.float32)
        self.me=None
        self.down=None
        self.target=None
        self.touched=None
        self.load=False
        self.approach=None
        self.changes=0
        self.entered=-1
        self.since=-1
        self.receipt=None
        self.observed=0
        self.last=-1
        self.signal=None
        self.counter=0
    def role(self,pic,body,units,frame,rect,mode):
        x,y,w,h=body
        l,t,r,b=rect
        pos=body[:2]
        old=pos if self.me is None else self.me[:2]
        self.me=body
        self.last=frame
        self.receipt=None
        self.outcome=None
        data=units['take']
        zone=self.point
        if self.home=='upper':
            zone=np.array([x,t,w,h])
        if units['return'] and self.home=='point':self.point=zone=units['return'][0][:4]
        prior=self.load
        gauge=None
        if self.gauge is not None:
            gauge=self.gauge.read(pic)
            self.receipt=self.gauge.fresh
            if self.gauge.moved and self.gauge.fresh=='empty':self.observed+=1
        if gauge is None and units.get('attached') is not None and 'payload'in mode:
            gauge=units['attached']
            if gauge!=prior:self.receipt='attached' if gauge else 'detached'
            if prior and not gauge and zone is not None:
                unit=min(r-l,b-t)
                near=min(norm(old-zone[:2]),norm(pos-zone[:2]))
                limit=.65*(max(w,h)+max(zone[2:4]))
                if norm(old-pos)>.23*unit:self.outcome='displaced'
                elif near<=limit:self.outcome='at_goal'
                else:self.outcome='uncertain'
        if zone is not None and 'direct' not in mode:
            if gauge is not None and 'touch' not in mode:self.load=gauge
            elif prior:
                home=closest_line(old,pos,zone[:2])<.43*(max(w,h)+max(zone[2:4]))
                if self.home=='upper':home=y<t+.16*(b-t)
                if home or frame-self.entered>180:self.load=False
            elif self.target is not None:
                contact=closest_line(old,pos,self.target[:2])<.41*(max(w,h)+max(self.target[2:4]))
                if contact:
                    self.load=True
                    self.receipt='near'
        if self.load!=prior:
            self.entered=frame
            self.target=None
            self.changes+=1
        if self.load and zone is not None:return 'return',zone
        if data:
            a=np.stack(data)
            cost=norm(a[:,:2]-pos)
            if self.target is not None:
                err=norm(a[:,:2]-self.target[:2])
                cost-=np.where(err<max(w,h)*.8,max(w,h)*.7,0.)
            if self.home=='upper':cost+=.19*(a[:,1]-t)
            elif zone is not None:cost+=.21*norm(a[:,:2]-zone[:2])
            cost+=a[:,-1]*.31*max(w,h)
            self.target=a[int(cost.argmin())][:4]
            self.since=frame
        elif frame-self.since>10:self.target=None
        return ('take',self.target)if self.target is not None else ('search',None)
