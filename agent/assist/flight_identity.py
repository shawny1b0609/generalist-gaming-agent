"""Localize the ship with recent, in-session visual evidence only.
The first plausible object is tentative. Track a high contrast template,
or its silhouette and primary colour when the background is flat.
"""
import cv2,numpy as np
from .flight_objects import candidate,Piece,center_pattern,crop,isolate

def horizontal(held,control):
    k=held.get('keys',[])
    return int(control[1]in k)-int(control[0]in k)
def vertical(held,control):
    k=held.get('keys',[])
    return int(control[3]in k)-int(control[2]in k)
def motion(held,control):return horizontal(held,control),vertical(held,control)

class Identity:
    def __init__(self,book):
        self.book=book
        self.area=None
        self.patch=None
        self.origin=None
        self.previous=None
        self.seen_at=None
        self.hold=(0,0)
        self.anchor=None
        self.drops=0
        self.positives=0
        self.negatives=0
        self.flat=None
        self.speed=[]
        self.step=.081
        self.certainty=0.
    def detect(self,frame,pieces):
        h,w=frame.shape[:2]
        p=self.origin
        if self.flat:
            options=[]
            for q in pieces:
                size=max(abs(np.log(q.w/p.w)),abs(np.log(q.h/p.h)))
                if size>.40:continue
                d=float(np.linalg.norm(p.color-q.color))/255
                if d>.55:continue
                age=min(.31,.15+.04*self.drops)
                prev=self.previous
                closeness=abs(prev.x-q.x)+abs(prev.y-q.y)if prev else 0.
                options.append((d+.6*size+max(0.,closeness-age),q))
            if not options:return 0.,None
            minerr,q=min(options,key=lambda t:t[0])
            return 1.-minerr,q
        patch=self.patch
        v,u=patch.shape
        if v>h or u>w:return 0.,None
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        matches=cv2.matchTemplate(gray,patch,cv2.TM_CCOEFF_NORMED)
        _,conf,_,(a,b)=cv2.minMaxLoc(matches)
        if conf<.48:return conf,None
        return conf,Piece((a+u*.5)/w,(b+v*.5)/h,p.w,p.h,p.color,p.hits,p.detail)
    def observe(self,obs):
        screen,rect=crop(obs.image,self.area)
        parts,flat=isolate(screen)
        own=None
        if self.origin is None:
            plain=flat>.78
            score,initial,patch=candidate(screen,parts,plain)
            if initial and (not plain or abs(initial.x-.5)+abs(initial.y-.5)<.3) and score>(.61 if plain else .58):
                if plain and (len(parts)>24 or (self.book['vertical'] and len(parts)>7)):return None,parts
                self.area=rect
                self.flat=plain
                self.origin=initial
                self.patch=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
                own=initial
        else:
            score,q=self.detect(screen,parts)
            if q and score>=.44:own=q
        self.certainty=round(float(score),3)
        if own is not None:
            if self.previous and 1<=obs.frame-self.seen_at<=9:
                dx=own.x-self.previous.x
                dy=own.y-self.previous.y
                u,v=self.hold
                predicted=(u*dx+v*dy)/max(1,abs(u)+abs(v))
                if .008<abs(predicted)<.21:
                    if predicted>0:
                        self.positives+=1
                        self.speed.append(predicted*(4/max(4,obs.frame-self.seen_at)))
                        self.step=float(np.clip(np.median(self.speed[-18:]),.019,.165))
                    else:self.negatives+=1
                own.dx=dx;own.dy=dy
            self.previous=own
            self.seen_at=obs.frame
            self.drops=0
        elif self.origin is not None:
            self.drops+=1
            if self.drops>=(16 if self.positives<3 else 78) or (self.negatives>=3 and self.positives==0):
                if self.positives<3:self.__init__(self.book)
        self.hold=motion(obs.held,self.book['move'])
        return own,parts
