"""Attend to a transient highlighted region only while an example is playing.
Return one click per recorded event when control is handed to the player.
"""
import re
import cv2
import numpy as np
from gga.protocol import Action
from .signal_window import clean,act
from .screen_text import image
from .entry_control import Entry,automatic

def requested(info):
    controls=clean(info.get('controls',''))
    goal=clean(info.get('description',''))
    if not (info.get('fps')==20 and info.get('grid_frames')==4 and automatic(info)):return
    if not re.search(r'\b(?:pattern|sequence|order)\b',goal+' '+controls):return
    if not re.search(r'\b(?:watch|memorize|copy|repeat|remember)\b',goal+' '+controls):return
    if not re.search(r'\b(?:lights?|flash\w*|highlight\w*|lit|blink\w*)\b',goal+' '+controls):return
    if not re.search(r'\b(?:click|tap)\b',controls) or re.search(r'\b(?:reverse|backward\w*|alternate|opposite|except|drag|right click)\b',controls):return
    return automatic(info)

def flash(before,current):
    h,w=before.shape[:2]
    diff=cv2.absdiff(current,before)
    mag=cv2.max(cv2.max(diff[:,:,0],diff[:,:,1]),diff[:,:,2])
    mask=np.uint8(mag>15)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    blobs=[]
    for z in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv2.boundingRect(z)
        if min(a,b)<max(6,.046*min(h,w)) or max(a,b)>.46*max(h,w):continue
        area=cv2.contourArea(z)
        if area<h*w*.00145 or area/(a*b)<.18:continue
        if y+b*.5<.085*h or y+b*.5>.919*h:continue
        if not .27<a/b<3.6:continue
        box=np.zeros((b+2,a+2),np.uint8)
        cv2.drawContours(box,[z],0,1,-1,offset=(1-x,1-y))
        dist=cv2.distanceTransform(box,cv2.DIST_L2,5)
        _,peak,_,pt=cv2.minMaxLoc(dist)
        if peak<max(4,min(h,w)*.012):continue
        # Curved and hollow controls can have a geometric centre outside the
        # clickable area. Prefer the interior of the highlighted portion.
        blobs.append((round(area),x+pt[0]-1,y+pt[1]-1,round(peak)))
    if not blobs:return
    blobs.sort(reverse=True)
    if len(blobs)>1 and blobs[1][0]>.62*blobs[0][0]:return
    return blobs[0]

def message(lines):
    labels={}
    for line in lines:
        if line['conf']<.65:continue
        l,t,r,b=line['xyxy'];word=clean(line['text'])
        if re.fullmatch(r'(?:watch|listen|watch closely|pay attention|memorize|watch now|remember)(?: the (?:pattern|lights?|sequence))?',word):kind='watch'
        elif re.fullmatch(r'(?:your turn|repeat|repeat now|your go|go|copy|copy now|repeat after me|now you|play it back)',word):kind='turn'
        elif re.fullmatch(r'(retry|try again|restart|play again)',word):kind='retry'
        elif re.search(r'\b(?:wrong|game over|mistake|failed|you lose)\b',word):kind='lost'
        elif re.fullmatch(r'(?:correct|well done|great|nice|success|perfect|right)',word):kind='pass'
        else:continue
        labels[kind]=((l+r)//2,(t+b)//2,word[:48])
    return labels

class Copy:
    def __init__(self,start,reader,method='single'):
        self.reader=reader
        self.entry=Entry(start,lambda:reader)
        self.method=method
        self.restarts=0
        self.begin(-1)
    def begin(self,f):
        self.last=f
        self.since=f
        self.previous=[]
        self.growth=0
        self.first_flash=None
        self.last_flash=None
        self.marked=False
        self.phase='await_watch'
        self.prelude=[]
        self.quiet=None
        self.example=[]
        self.ready=f+4
        self.labels={}
        self.ref=None
        self.checked=-80
        self.sent=0
        self.current=None
    @staticmethod
    def same(a,b):
        return (a[0]-b[0])**2+(a[1]-b[1])**2 <= (max(a[2],b[2])*3.8)**2
    @classmethod
    def prefix(cls,old,new):
        # How many previously confirmed signals reappeared in order?
        count=[0]*(len(old)+1)
        for item in new:
            prev=count
            count=[0]
            for n,a in enumerate(old):
                count.append(max(count[-1],prev[n+1],prev[n]+int(cls.same(a,item))))
        return count[-1]
    def complete(self):
        if self.method!='carry' or self.growth<2 or not self.previous or not self.example:return
        # Only extrapolate after multiple accepted examples have grown by
        # one event each. Use the last highlighted region from this turn.
        n=len(self.previous)
        if len(self.example)>n+1 or len(self.example)<n*.62:return
        agreement=self.prefix(self.previous,self.example[:-1])
        if agreement<min(n,max(2,n*.60)):return
        self.example=self.previous+[self.example[-1]]
        return (n,agreement)
    def step(self,o):
        f=o.frame
        if self.entry is not None:
            choice=self.entry.step(o)
            if choice:return choice
            if self.entry.label is None:
                if self.entry.closed:return
                return Action('skip',meta=dict(skill='opening'))
            if self.entry.gone is None:return Action('skip',meta=dict(skill='entering'))
            self.entry=None
            self.begin(f)
        if f-self.last>168 or (o.last_action or {}).get('dropped'):return
        meta=dict(skill='look',phase=self.phase,n=len(self.example),i=self.sent)
        def wait():return Action('skip',meta=meta)
        if f<self.ready:return wait()
        if self.phase=='perform' and self.sent<len(self.example):
            xy=self.example[self.sent][:2]
            self.sent+=1
            self.last=f
            self.ready=f+4
            if self.sent==len(self.example):
                self.phase='await_watch'
                self.since=f
                self.ready=f+8
            meta['loc']=xy
            meta['skill']='copy'
            return act(o,'tap','mouse',meta,1,xy)
        pic=image(o.image)
        if f-self.checked>=8 or self.phase!='watch':
            self.labels=message(self.reader.scan(pic,960,22))
            self.checked=f
        labels=self.labels
        meta.update(message=sorted(labels))
        if 'retry'in labels and ('lost' in labels or self.sent and f-self.last>=15):
            self.restarts+=1
            self.begin(f)
            self.ready=f+10
            meta.update(skill='replay',round=self.restarts)
            return act(o,'tap','mouse',meta,2,labels['retry'][:2])
        h,w=pic.shape[:2]
        view=cv2.resize(pic,(w//2,h//2),interpolation=cv2.INTER_AREA)
        if self.phase=='await_watch' and not self.sent:
            # Entering a screen and decoding its instructions are independent.
            # Keep short-lived locations, even if the caption was read late.
            if self.quiet is None:self.quiet=view
            else:
                motion=flash(self.quiet,view)
                if motion:
                    _,x,y,r=motion
                    if r>=max(5,min(view.shape[:2])*.015):
                        self.prelude.append((f,x*2,y*2,r*2))
            self.prelude=[p for p in self.prelude if f-p[0]<=24]
        if self.phase=='await_watch' and 'pass'in labels and self.sent and not self.marked:
            old=self.previous
            self.previous=list(self.example)
            self.marked=True
            if old and len(self.previous)==len(old)+1 and self.prefix(old,self.previous[:-1])==len(old):
                self.growth+=1
            elif old:self.growth=0
            meta.update(confirmed=len(self.previous),growth=self.growth)
        if self.phase=='await_watch' and ('watch' in labels or ('turn' in labels and self.prelude and not self.sent)):
            self.first_flash=self.last_flash=None
            self.marked=False
            self.phase='watch'
            self.ref=self.quiet if self.quiet is not None else view
            self.since=self.last=f
            self.example=[]
            self.current=None
            self.sent=0
            for t,x,y,r in self.prelude:
                if self.example and self.same((x,y,r),self.current) and t-self.last_flash<10:continue
                self.current=(x,y,r)
                self.last_flash=t
                self.example.append(self.current)
            self.prelude=[]
            self.quiet=None
            meta.update(skill='example',before_caption=len(self.example))
            if 'turn' not in labels:return wait()
        if self.phase!='watch':return wait()
        if 'turn'in labels:
            if not self.example:return
            meta['used_prefix']=self.complete()
            self.phase='perform'
            self.last=f
            self.sent=0
            meta['skill']='to_play'
            return wait()
        event=flash(self.ref,view)
        if not event:
            self.current=None
            return wait()
        _,x,y,r=event
        x,y,r=2*x,2*y,2*r
        if self.current:
            px,py,pr=self.current
            if self.same((x,y,r),self.current):
                if self.method=='single' or self.last_flash is None or f-self.last_flash<10:return wait()
        if self.first_flash is None:self.first_flash=f
        self.last_flash=f
        self.current=(x,y,r)
        self.example.append((x,y,r))
        self.last=f
        meta.update(skill='flash',loc=[x,y],radius=r)
        if len(self.example)>96:return
        return wait()
