"""A timed press tied to a specific place, not a message on the screen.

Locate a horizontal timing line, divide it according to the stated controls
and estimate when each approaching item crosses it. No palette, canvas
position, key names, fall speeds or game durations are assumed.
"""
from collections import defaultdict,deque
import cv2,re,numpy as np
from statistics import median
from .screen_text import image
from .contact_clock import Path,arrival,closest,keys_at
from gga.protocol import Action
from .entry_control import Entry,automatic
from .repeated_input import fresh

def columns(info):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    c=info.get('controls','').lower()
    text=info.get('description','').lower()+' '+c
    if not re.search(r'\b(?:columns?|lanes?|tracks?)\b',c) or not re.search(r'\b(?:line|bar)\b',c):return
    if not re.search(r'\b(?:fall\w*|drop\w*|descend\w*|rise|rising)\b',text):return
    if not re.search(r'\b(?:when|reach\w*|cross\w*|at|touch\w*)\b',c):return
    if re.search(r'\b(?:drag|steer|hold|except|mov\w*|change|switch|dodge|reverse\w*)\b',c):return
    found=re.search(r'\b(?:press|tap|use)\b([^.;]+?)\b(?:for|to|when|as|in|at)\b',c)
    if not found or not re.search(r'\b(?:right to left|left to right)\b',c):return
    keys=[x.upper() for x in re.findall(r'\b([a-z0-9])\b',found[1])]
    if len(set(keys))!=len(keys) or not 2<=len(keys)<=8:return
    if not automatic(info):return
    if re.search(r'\bright to left\b',c):keys.reverse()
    retry=re.search(r'\b([a-z0-9]) (?:to )?(?:restart|replay|retr(?:y|ies))s?\b',c)
    up=re.search(r'\b(?:rise|rising)\b',text)
    return (keys,-1 if up else 1,automatic(info),retry[1].upper() if retry and retry[1].upper() not in keys else None)

def accent(pic):
    b,g,r=cv2.split(pic)
    return cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))

def reference(mask,direction,n):
    h,w=mask.shape
    # Require a connected stripe near the receiving end of the field.
    counts=(mask>76).sum(axis=1)
    if direction==1:counts[:round(h*.51)]=0
    else:counts[round(h*.49):]=0
    for y in np.argsort(counts)[-6:][::-1]:
        if counts[y]<.155*w:break
        row=(mask[y]>56).astype(np.uint8)[None,:]
        row=cv2.morphologyEx(row,cv2.MORPH_CLOSE,np.ones((1,max(5,w//47)),np.uint8))
        changes=np.flatnonzero(np.diff(np.r_[0,row[0],0])).reshape(-1,2)
        if not len(changes):continue
        l,r=max(changes,key=lambda p:p[1]-p[0])
        width=int(r-l)
        if width<max(.15*w,16*n):continue
        proj=(mask[:,l:r]>56).mean(1)
        a=b=int(y)
        while a>0 and proj[a-1]>=.65:a-=1
        while b<h-1 and proj[b+1]>=.65:b+=1
        if b-a>max(5,width*.037):continue
        return int(l),int(r),.5*(a+b)

def items(mask,ref,direction,n):
    l,r,row=ref
    unit=(r-l)/n
    rect=mask[:,l:r]
    # The line itself is a different object from the approaching signal.
    cut=round(row)
    local=cv2.threshold(rect,72,255,cv2.THRESH_BINARY)[1]
    if direction==1:local[max(0,cut-3):]=0
    else:local[:cut+3]=0
    found=defaultdict(list)
    for c in cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if not .42*unit<=w<=unit*1.15 or not .045*unit<=h<=.55*unit:continue
        if cv2.contourArea(c)<.41*w*h:continue
        slot=int((x+w*.5)/unit)
        if slot>=n or abs(x+w*.5-(slot+.5)*unit)>.23*unit:continue
        v=(y+h*.5-row)*direction
        if v<-.19*unit:found[slot].append(v)
    return found

def game_end(lines,key):
    if not key:return False
    for x in lines:
        if x['conf']<.75:continue
        if re.fullmatch(r'(?i)(?:restart|retry|play again)\W*'+re.escape(key)+r'\W*',x['text']):return True
    return False

class Passage:
    def __init__(self,plan,reader,method='predicted'):
        self.keys,self.direction,start,self.retry=plan
        self.menu=Entry(start,lambda:reader)
        self.reader=reader
        self.method=method
        self.early=0.
        if re.fullmatch(r'advance[0-9]',method):self.early=.5*int(method[-1])
        self.started=None
        self.trial=0
    def setup(self,f):
        self.last_seen=self.check=self.started=f
        self.speeds=deque(maxlen=32)
        self.pending=[]
        self.old={}
        self.line=self.test=None
        self.sent=defaultdict(lambda:-120)
        self.active=False
    def step(self,o):
        f=o.frame
        if self.started is None:self.setup(f)
        if self.trial==0 and self.menu:
            choice=self.menu.step(o)
            if choice:return choice
            if self.menu.label is None:
                if self.menu.closed:return
                return Action('skip',meta=dict(skill='open_check'))
            if self.menu.gone is not None:
                self.menu=None
                self.setup(f)
        pic=image(o.image)
        scale=min(1.,720/pic.shape[1])
        if scale<1:pic=cv2.resize(pic,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        mask=accent(pic)
        n=len(self.keys)
        if self.line is None:
            line=reference(mask,self.direction,n)
            old=self.test
            self.test=line
            if line and old and max(abs(a-b)for a,b in zip(line,old))<3:self.line=line
            if f-self.started>120:return
            return Action('skip',meta=dict(skill='find_line',line=self.line))
        if f-self.last_seen>=34 and f-self.check>=20:
            self.check=f
            if self.active and self.retry and game_end(self.reader.scan(o.image,1120,24),self.retry):
                self.trial+=1
                self.setup(f)
                return fresh(o,self.retry,dict(skill='resume',trial=self.trial))
        if f-self.last_seen>150:return
        seen=items(mask,self.line,self.direction,n)
        grid=o.info['grid_frames']
        unit=(self.line[1]-self.line[0])/n
        # Match the closest plausible motion in a lane against the common speed.
        current=defaultdict(list)
        for i,spots in seen.items():
            candidates=list(self.old.get(i,()))
            for pos in sorted(spots,reverse=True):
                prior=median(self.speeds)if self.speeds else .125*unit
                choices=[]
                for path in candidates:
                    prev,old=path.points[-1]
                    if not 0<f-prev<=2*grid:continue
                    motion=(pos-old)/(f-prev)
                    if not .014*unit<motion<.62*unit:continue
                    if len(self.speeds)>2 and abs(motion-prior)>max(.6,.33*prior):continue
                    choices.append((abs(prior-motion),path))
                if choices:
                    _,path=min(choices,key=lambda x:x[0])
                    candidates.remove(path)
                else:path=Path()
                vel=path.add(f,pos)
                if vel and vel>0:
                    self.speeds.append(vel)
                    self.last_seen=f
                    self.active=True
                current[i].append(path)
        self.old=current
        meta=dict(skill='track_band',visit=self.trial,line=self.line)
        if not self.speeds:return keys_at(o,[],meta)
        speed=median(self.speeds)
        meta.update(speed=round(speed,3))
        upcoming=[]
        candidates=[]
        for i,paths in current.items():
            for path in paths:
                t,y=path.points[-1]
                eta=arrival(y,0.,speed)
                if eta is None:continue
                eta-=self.early
                if grid*2-.5<=eta<grid*3-.5:upcoming.append((i,f+eta))
                if grid-1.5<=eta<grid*2-.5:candidates.append((i,f+eta))
        if self.method!='seen':candidates+=self.pending
        self.pending=upcoming
        actions=[]
        for i,at in sorted(candidates,key=lambda item:item[1]):
            dt=closest(o,at-f,'exact',0,1.5)
            if dt is None or f+grid+dt-self.sent[i]<grid:continue
            self.sent[i]=f+grid+dt
            actions.append((dt,1,self.keys[i]))
        if actions:meta.update(skill='cross_line',events=actions)
        return keys_at(o,actions,meta)
