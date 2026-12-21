"""Match visible moving pieces to their terminals, then choose the next switch.
Only a verified failure permits using a restart that stays visible during play.
"""
from gga.protocol import Action
from .click_route import image,button,press,norm,all_done
from .visible_lines import markers,topology
import re,math,numpy as np,cv2

def lost(rows):
    line=norm(' '.join(k['text']for k in rows if k['conf']>.74))
    return re.search(r'\b(?:wrong (?:station|exit|destination|gate|color)|you lost|you lose|game over|crash|failed)\b',line)

class Flow:
    def __init__(self,reader,mode='path'):
        self.reader=reader
        self.mode=mode
        self.read=-999
        self.ready=-1
        self.started=None
        self.count=0
        self.layout=None
        self.last=None
        self.changed=-999
        self.idle=-999
        self.tapped=None
        self.total=0
        self.stop=None
    def step(self,o):
        f=o.frame
        if self.started is None:self.started=self.idle=f
        if self.stop:return Action('skip',meta=dict(skill='finish'))
        if self.ready>f:return Action('skip',meta=dict(skill='settle'))
        pic=image(o.image)
        if not re.search(r'\byellow\b',o.info['controls'].lower()):return
        nodes,others,lit=markers(pic)
        now=tuple((q[0]//4,q[1]//4)for q in others)
        if self.last is None or self.last!=now:
            self.last=now
            self.idle=f
        if (self.read<0 or f-self.idle>12 or not self.layout or f-self.read>160) and f-self.read>=32 and re.search(r'\brestart\b',o.info['controls'],re.I):
            self.read=f
            rows=self.reader.scan(o.image,1120,32)
            if self.total and all_done(rows) and not lost(rows):
                self.stop=True
                return Action('skip',meta=dict(skill='completed'))
            if lost(rows):
                target=button(rows,'restart')
                if target:
                    self.count+=1
                    self.layout=None
                    self.tapped=None
                    self.last=None
                    self.ready=f+16
                    return press(target,dict(skill='resume',index=self.count))
        if self.layout is not None:
            net=self.layout
            matched=[];surplus=[]
            for q in nodes:
                distance=min(math.dist(q[:2],p)for p in net.loc[:net.count])
                if distance<net.r:matched.append(q)
                else:surplus.append(q)
            if surplus or len(nodes)!=net.count:
                # A coloured vehicle can be mistaken for an extra switch.
                # Only accept a new switch arrangement when its tracks and
                # terminals also form a usable network.
                updated=None
                if len(nodes)>=net.count or len(matched)<net.count-1:
                    updated=topology(pic,nodes,others,lit)
                if updated is not None and (not matched or len(nodes)>=net.count):
                    self.layout=updated
                    self.tapped=None
                else:
                    if len(matched)<net.count-1 or (not matched and nodes): 
                        return Action('skip',meta=dict(skill='confirm_layout'))
                    others=others+surplus
        if self.layout is None:
            self.layout=topology(pic,nodes,others,lit)
            if not self.layout:
                if f-self.started>160 and f-self.changed>180:return
                return Action('skip',meta=dict(skill='read_paths',markers=len(nodes),others=len(others)))
        net=self.layout
        if net.read(lit):
            answer=net.decide(others,self.mode!='free')
            if answer:
                target,evidence=answer
                if target!=self.tapped or f-self.changed>12:
                    self.changed=f
                    self.ready=f+8
                    self.tapped=target
                    self.total+=1
                    return press(target,dict(skill='switch',decision=evidence,index=self.total))
        return Action('skip',meta=dict(skill='monitor',junctions=len(net.links),seen=len(others)))
