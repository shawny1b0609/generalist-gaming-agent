from .floor_units import combined,Approach
import cv2,numpy as np
import re

class Surface:
    def __init__(self,kind,mode='retain',avatar=None,top=None):
        self.kind=kind
        self.mode=mode
        self.avatar=avatar
        self.top=top
        self.approach=Approach()
        self.previous=None
        self.still=0
        self.next='start'
        self.last=-100
        self.side=1
        self.pause=0
        self.idle=0
        self.detail={}
        self.read_panel=False
        self.peak=8.

    def decide(self,f,pic,controls,last):
        x,b,w,h,l,r=self.avatar
        view=pic[max(0,round(b-2*h)):round(b+.5*h),l:r]
        delta=1.
        if self.previous is not None and view.shape==self.previous.shape:
            layer=cv2.absdiff(view,self.previous)
            delta=float(np.mean(cv2.cvtColor(layer,cv2.COLOR_BGR2GRAY)>14))
        self.previous=view
        self.still=self.still+1 if delta<.0008 else 0
        rows=combined(pic,x,b,w,h,l,r,self.top)
        if self.top is None and 'surface' in self.mode:
            from .floor_units import embedded
            for k in embedded(pic,l,r,b,(w,h)):
                if k[0]<x-w or any(abs(p[0]-k[0])<.45*max(p[2],k[2]) for p in rows):continue
                rows.append(k)
        self.approach.update(f,rows,(w,h))
        hits=self.approach.contacts(f,self.avatar,mode=self.mode)
        events=dict(skill='observe',hits=hits[:3],stationary=self.still,side=self.side,avatar=self.avatar)
        def call(delay,why,key='Space'):
            self.last=f+4+delay
            events.update(skill=why,key=key,lag=delay)
            return delay,key,events
        if self.next=='start':
            self.next=None
            self.side=1
            return call(0,'begin')
        if not self.read_panel and self.still>=3 and f-self.last>=14 and f-self.approach.witnessed>=12:
            self.still=0
            self.approach=Approach()
            self.side=1
            key='R' if re.search(r'\br\b.{0,14}(?:again|restart|retry)',controls) else 'Space'
            return call(0,'reopen',key)
        if self.kind=='flip':
            for a,z,sg,n,*_ in hits:
                if int(sg)!=self.side or z<=4 or n<3 or f-self.last<8:continue
                if self.mode.startswith('sense'):
                    if a<0 or f+4-self.last<14:continue
                    # Cross between two opposing barriers halfway through the flip.
                    both=any(p[2]==-sg and p[3]>=3 and p[0]<z+5 and p[1]>a-4 for p in hits)
                    shift=round((a+z)/2-14.) if both else round(a-15.)
                    if shift>3:continue
                    self.side=-self.side
                    return call(max(0,shift),'switch')
                if a<15:
                    self.side=-self.side
                    return call(0,'switch')
        else:
            for a,z,sg,n,*_ in hits:
                if n<3 or z<5.5 or a<-.8:continue
                # Centre the airborne interval on the expected overlap.
                delay=round(.5*(a+z)-self.peak-4.)
                if delay>3:continue
                delay=max(0,delay)
                if f+4+delay-self.last<11:continue
                return call(delay,'clear')
        return 4,'Space',events
