"""Track one compact, stable colour region, even when a larger effect touches it.
Uses visible evidence only. Verify by the subsequent response to movement.
"""
from .flight_identity import Identity,motion
from .flight_objects import crop,center_pattern,mirror
from .contrast_parts import separate
import numpy as np
from math import log,hypot

class Core(Identity):
    def __init__(self,book):
        super().__init__(book)
        self.step=.06
        self.shapes=[]
        self.displacement=[]
        self.verify=0
        self.seen=0
        self.moves=0
    def start(self,screen,parts):
        h,w=screen.shape[:2]
        options=[]
        for p in parts:
            if not (.2<p.x<.8 and .37<p.y<.9):continue
            if min(p.w,p.h)<.019 or max(p.w,p.h)>.133 or p.filled<.32:continue
            aspect=p.w*w/(p.h*h)
            if not .58<=aspect<=1.94:continue
            score=mirror(center_pattern(screen,p))-.66*abs(log(aspect))*.28
            score+=.21*min(1.,p.h/.03)-.48*abs(p.filled-.56)
            score-=.91*abs(p.x-.5)+.55*abs(p.y-.72)
            options.append((score,p))
        if not options:return
        score,p=max(options,key=lambda t:t[0])
        if score<.40:return
        return p
    def match(self,now,parts):
        ref=self.origin
        old=self.previous
        target=None
        if old is not None:
            dt=now-self.seen_at
            target=(old.x,old.y)
            if dt==4:target=old.x+self.hold[0]*self.step,old.y+self.hold[1]*self.step
        tol=min(.7,.223+.055*self.drops)
        scores=[]
        for p in parts:
            ratio=p.hits/ref.hits
            if not .42<ratio<1.96 or not .61<p.w/ref.w<1.46 or not .59<p.h/ref.h<1.58:continue
            color=float(np.linalg.norm(p.color-ref.color))/255.
            if color>.51:continue
            dist=hypot(p.x-target[0],p.y-target[1])if target else 0.
            if dist>tol or p.y>.964:continue
            s=1.-color*.8-abs(log(ratio))*.34-.34*abs(log(p.w/ref.w))-.22*abs(log(p.h/ref.h))-.94*dist
            scores.append((s,p))
        if not scores:return
        confidence,p=max(scores,key=lambda t:t[0])
        self.certainty=round(confidence,3)
        return p if confidence>.39 else None
    def observe(self,obs):
        screen,zone=crop(obs.image,self.area)
        parts,flat=separate(screen,210)
        self.flat=flat>.60
        own=None
        if self.origin is None:
            p=self.start(screen,parts)
            if p:
                self.area=zone
                self.origin=own=p
                self.certainty=.5
        else:own=self.match(obs.frame,parts)
        if own:
            self.seen+=1
            if self.previous and obs.frame-self.seen_at==4 and any(self.hold):
                u,v=self.hold
                dx,dy=own.x-self.previous.x,own.y-self.previous.y
                d=(u*dx+v*dy)/max(1,abs(u)+abs(v))
                if .008<abs(d)<.23:
                    if d>0:
                        self.positives+=1
                        self.displacement.append(d)
                        self.step=float(np.clip(np.median(self.displacement[-12:]),.018,.16))
                    else:self.negatives+=1
            self.previous=own
            self.seen_at=obs.frame
            self.drops=0
        elif self.origin:
            self.drops+=1
        self.hold=motion(obs.held,self.book['move'])
        return own,parts

def in_field(own,parts,bottom=.97):
    for p in parts:
        if p.y>=bottom or p.y<.035:continue
        if abs(p.x-own.x)<max(.6*p.w,.76*own.w) and abs(p.y-own.y)<max(.58*p.h,own.h*1.11):continue
        if p.hits<.055*own.hits or max(p.w,p.h)>.188 or min(p.w,p.h)<.004:continue
        if not .24<p.w/p.h<5.6:continue
        yield p
