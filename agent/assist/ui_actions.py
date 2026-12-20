"""Operate only selected visual controls. The planner marks one-shot actions,
repeated alternatives, or a tool to apply on the field. The player only
receives these regions, an optional next-turn control and fresh observations.
"""
import cv2,numpy as np
from gga.protocol import Action
from .ui_regions import image,Rect

def pick(obs,loc,note,shape):
    w,h=obs.info['width'],obs.info['height']
    x,y=loc
    ih,iw=shape
    x=min(w-1,round((x+.5)*w/iw-.5))
    y=min(h-1,round((y+.5)*h/ih-.5))
    assert 0<=x<w and 0<=y<h
    return Action('click',dict(x=int(x),y=int(y)),meta=note)
def wait(tag='settle'):
    return Action('skip',{},meta=dict(skill=tag))
def amounts(im,box):
    block=box.crop(im)
    if block.size==0:return 0.,0.
    # Brightness and chroma differences are assessed relative to the
    # available inputs, not against a particular colour palette.
    b,g,r=cv2.split(block)
    s=cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))
    return float(s.mean()),float(s.max())

class Commands:
    def __init__(self,im,policy):
        self.kind=policy['kind']
        self.options=policy['options']
        self.advance=policy.get('advance')
        self.mode=policy.get('order','next')
        self.shape=im.shape[:2]
        self.moves=0
        self.due=0
        self.pending=None
        self.done=False
        if self.kind=='place':
            from .zone_coverage import Positions
            if policy.get('tiles'):
                from .panel_binding import Selected
                self.board=Selected(policy['tiles'])
            else:self.board=Positions(im)
            if not self.board.ready or self.advance is None:
                self.done=True
    def step(self,obs):
        if self.done:return
        if obs.frame<self.due:return wait()
        if self.kind=='open' and self.moves:return
        self.due=obs.frame+8
        if self.pending is not None:
            q=self.pending
            self.pending=None
            return pick(obs,q,dict(skill='place'),self.shape)
        im=image(obs.image)
        if im.shape[:2]!=self.shape:return
        self.moves+=1
        note=dict(skill=self.kind)
        if self.kind=='place':
            t=self.moves%4
            if t==0:
                choice=self.advance
                self.due=obs.frame+20
                note.update(skill='advance')
            else:
                loc=self.board.choose(im)
                if loc is None:return
                self.pending=loc
                choice=self.options[(self.moves-1)%len(self.options)]
        elif self.kind=='buy':
            self.due=obs.frame+18
            # Try items in priority order. Repeated controls often become
            # brighter after enough resources have been collected.
            v=np.array([list(amounts(im,p))for p in self.options])
            y=v[:,0]+.23*v[:,1]
            i=int(np.argmax(y)) if np.ptp(y)>12 else (self.moves-1)%len(v)
            choice=self.options[i]
        elif self.kind=='repeat':
            self.due=obs.frame+4
            if self.mode=='one':i=0
            else:i=(self.moves-1)%len(self.options)
            choice=self.options[i]
        elif self.kind=='open':
            choice=self.options[0]
            self.due=obs.frame+12
        else:return
        note.update(choice=list(choice.mid))
        return pick(obs,choice.mid,note,self.shape)
