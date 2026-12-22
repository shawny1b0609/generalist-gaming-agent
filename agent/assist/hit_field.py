"""Follow compact foreground targets using visible motion.
Semantic constraints and bonus values are supplied separately. The tracker
does not read a game name, internal state or the evaluation score.
"""
import cv2
import math
import re
import numpy as np
from collections import namedtuple
from gga.protocol import Action
from .screen_text import image
from .click_route import norm,button

Item=namedtuple('Item','x y w h b g r')
def extract(pic):
    H,W=pic.shape[:2]
    s=min(1.,560/min(H,W))
    rgb=cv2.resize(pic,(round(W*s),round(H*s)),interpolation=cv2.INTER_AREA) if s<1 else pic
    h,w=rgb.shape[:2]
    m=min(h,w)
    edge=None
    for layer in cv2.split(rgb):
        a=cv2.Canny(layer,38,80)
        edge=a if edge is None else cv2.bitwise_or(a,edge)
    edge=cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    det=[]
    for a in cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[-2]:
        x,y,l,k=cv2.boundingRect(a)
        if not (.016*m<min(l,k) and max(l,k)<.26*m and .47<l/k<1.72):continue
        fill=cv2.contourArea(a)/(l*k)
        if fill<.40:continue
        if l<.025*m and fill<.58:continue
        if min(x,y,w-x-l,h-y-k)<1:continue
        # Thin stems and tails should not move a click toward the boundary.
        coef=cv2.moments(a)
        u=coef['m10']/coef['m00']
        v=coef['m01']/coef['m00']
        det.append((fill*l*k,u,v,l,k))
    items=[]
    for area,u,v,l,k in sorted(det,reverse=True)[:140]:
        x=u/s;y=v/s
        if any(abs(x-q.x)<.40*q.w and abs(y-q.y)<.40*q.h for q in items):continue
        a,b=int(max(2,l*.25)),int(max(2,k*.25))
        part=rgb[max(0,int(v)-b):int(v)+b,max(0,int(u)-a):int(u)+a]
        if not part.size:continue
        col=cv2.resize(part,(5,5),interpolation=cv2.INTER_AREA).reshape(-1,3)
        c=np.partition(col,12,axis=0)[12]
        items.append(Item(x,y,l/s,k/s,*map(int,c)))
    return items

def same(a,b):
    return max(abs(a[i]-b[i])for i in (4,5,6))<45
def link(previous,items,dt):
    edges=[]
    if 0<dt<=.7:
        for i,p in enumerate(previous):
            for j,r in enumerate(items):
                if not same(p,r):continue
                size=min(p.w,p.h,r.w,r.h)
                delta=abs(p.w-r.w)+abs(p.h-r.h)
                d=math.hypot(p.x-r.x,p.y-r.y)
                if delta>.61*size or d>size*(.44+dt*10):continue
                edges.append((d+1.4*delta,i,j))
    seen=set()
    matched={}
    for _,i,j in sorted(edges):
        if i not in seen and j not in matched:
            seen.add(i)
            matched[j]=i
    return matched

class Aim:
    def __init__(self,side=None,bonus='',mode='lead'):
        self.side=side
        self.bonus=bonus
        self.mode=mode
        self.last=[]
        self.time=-100.
        self.pred={}
        self.cue=None
        self.fired=None
        self.skipped=0
        self.shots=0
        self.history=[]
        self.rejected=0
        self.thumb=None
        self.changed=False
        self.panels=()
        self.ignored=0
    def sample(self,pic,t):
        tiny=cv2.resize(pic,(32,20),interpolation=cv2.INTER_AREA)
        self.changed=self.thumb is not None and (cv2.absdiff(self.thumb,tiny).max(2)>32).mean()>.29
        self.thumb=tiny
        if self.changed:
            self.last=[]
            self.pred={}
            self.fired=None
            self.cue=None
            return
        if self.side and self.mode not in ('wide','lead'):
            # A sample next to its label has a closed inner contour. Prefer
            # that uniform interior over a larger region joined to the text.
            from .cue_match import _pc_shapes
            items=[Item(x,y,d,d,*map(int,c)) for x,y,d,c,ink,_ in _pc_shapes(pic,.018) if ink<.18]
        else:
            items=extract(pic)
        h,w=pic.shape[:2]
        dt=t-self.time
        paired=link(self.last,items,dt)
        still=[]
        moving=[]
        pred={}
        consequence='none'
        for j,i in paired.items():
            p,r=self.last[i],items[j]
            dx,dy=(r.x-p.x)/dt,(r.y-p.y)/dt
            size=min(r.w,r.h)
            if math.hypot(dx,dy)*dt<max(2.,.039*size):
                still.append(r)
                continue
            if i==self.fired:
                consequence='continues'
            if i in self.pred:
                u,v=self.pred[i]
                if math.hypot(u-dx,v-dy)*dt<.37*size:
                    dx,dy=.35*u+.65*dx,.35*v+.65*dy
            pred[j]=(dx,dy)
            moving.append((j,r,dx,dy,i in self.pred))
        if self.fired is not None and consequence=='none':
            consequence='missing'
        self.history=(self.history+[[p for p in items if min(p.x,w-p.x,p.y,h-p.y)<min(w,h)*.16]])[-7:]
        awaiting=self.fired
        self.pred=pred
        self.last=items
        self.time=t
        self.fired=None
        goal=None
        if self.side:
            at=0 if self.side in ('left','right')else 1
            sign=1 if self.side in ('left','top')else -1
            possible=[q for q in still if q.w>=min(w,h)*.021 and .80<q.w/q.h<1.21]
            if self.cue:
                possible=[q for q in possible if math.dist(self.cue[:2],q[:2])<.13*q.w]
            if not possible:
                if t-getattr(self,'last_good',t)>1.6:self.cue=None
                return
            goal=min(possible,key=lambda p:sign*p[at])
            if not self.cue and any(sign*(r[at]-goal[at])<-goal.w for _,r,*_ in moving):return
            self.cue=goal
            self.last_good=t
        offers=[]
        delay=0. if self.mode=='current' else .20
        for j,p,dx,dy,longer in moving:
            if goal is not None and not same(p,goal):continue
            # The first picture is rendered before the last click.
            if self.mode in ('single','patrol','contrast') and awaiting is not None and paired.get(j)==awaiting:
                self.skipped+=1
                continue
            # A changing digit, pulsing icon or animation on a stationary
            # button is not a moving target. At the edge require motion
            # and check older visits, even through a one-frame occlusion.
            if min(p.x,w-p.x,p.y,h-p.y)<min(w,h)*.16:
                recently_here=sum(any(abs(a.x-p.x)<p.w*.21 and abs(a.y-p.y)<p.h*.21
                    for a in row)for row in self.history[:-1])
                if recently_here>=2 or math.hypot(dx,dy)*dt<.14*min(p.w,p.h):
                    self.rejected+=1
                    continue
            x,y=round(p.x+dx*delay),round(p.y+dy*delay)
            if self.panels:
                from .status_rows import covered
                if covered(self.panels,x,y) or covered(self.panels,p.x,p.y):
                    self.ignored+=1
                    continue
            if not .29*p.w<x<w-.29*p.w or not .29*p.h<y<h-.29*p.h:continue
            # Ignore groups of small controls aligned along an outside
            # edge. One icon lighting up can look like a moving piece.
            rail=min(w,h)*.105
            if min(x,w-x,y,h-y)<rail:
                neighbors=sum((min(y,h-y)<rail and abs(q.y-y)<.48*max(q.h,p.h) and abs(q.x-x)<6*max(p.w,q.w)) or
                    (min(x,w-x)<rail and abs(q.x-x)<.48*max(q.w,p.w) and abs(q.y-y)<6*max(p.h,q.h)) for q in items)
                if neighbors>=2 or not longer:
                    self.rejected+=1
                    continue
            value=1
            if self.bonus=='gold' and p.r>170 and p.g>115 and p.b+60<min(p.r,p.g) and p.r-p.g<94:
                value=5
            size=min(p.w,p.h)
            priority=value*(1+.35*longer)*(size/(size+.075*math.hypot(dx,dy)))
            offers.append((priority,j,x,y,value))
        if not offers:return
        _,j,x,y,value=max(offers)
        p=items[j]
        self.fired=j
        self.shots+=1
        return Action('click',dict(x=x,y=y),dict(skill='hit',seen=len(moving),index=self.shots,
                 center=[round(p.x),round(p.y)],value=value,on_arrival=consequence,rejected=self.rejected,withheld=self.skipped))

def objective(info):
    c=info['controls'].lower()
    d=info['description'].lower()
    if not re.search(r'\b(click|tap|touch)\b',c) or re.search(r'\b(?:upgrade|drag|build|hold|swipe|defend|launch|steer|move|jump|turns?)\b',c):return
    if re.search(r'\b(?:avoid|except|lose|wrong|penalty|bombs?|purchases?)\b',d):return
    if re.search(r'\b(pop|tap|catch|hit|click|burst)\b',d) and re.search(r'\b(?:float|fly|move|moving|pop|floating|escape|running|falling)\b',d):
        if not re.search(r'\b(?:click|tap|touch)\s+(?:on\s+)?(?:an?|the)\s+(?!button\b|screen\b|menu\b|field\b|play\b|start\b|controls?\b)\w+',c):return
        if re.search(r'\b(?:only|same|matching|indicated|equal|shown|hint|corresponding)\b',d):return
        return '',('gold' if re.search(r'\bgold(?:en)?\b.{1,26}\b(?:worth|points|more|bonus)\b',d) else '')

class Hit:
    def __init__(self,reader,config,mode='lead'):
        self.reader=reader
        self.config=config
        self.mode=mode
        self.track=Aim(*config,mode)
        self.created=self.hit=None
        self.menu=-999
        self.after=-1
        self.ever=0
    def step(self,o):
        t=o.elapsed_s
        if self.created is None:self.created=self.hit=t
        if t<self.after:return Action('skip',meta=dict(skill='opening'))
        if (t-self.hit>1.45 or not self.ever or self.track.changed) and self.menu+1.35<t:
            self.menu=t
            rows=self.reader.scan(o.image,1120,32)
            if self.ever and any(norm(q['text']) in ('paused','game paused') and q['conf']>.875 for q in rows):
                for label in ('resume','resume game','unpause','continue'):
                    pt=button(rows,label)
                    if pt:
                        self.track=Aim(*self.config,self.mode)
                        self.hit=t
                        self.after=t+.45
                        return Action('click',dict(x=round(pt[0]),y=round(pt[1])),dict(skill='unpause'))
                return
            for lbl in ('play again','try again','restart','start','play'):
                pt=button(rows,lbl)
                if not pt:continue
                if not re.search(r'\b'+lbl+r'\b',o.info['controls'],re.I):continue
                self.ever+=1
                self.track=Aim(*self.config,self.mode)
                self.hit=t
                self.after=t+.55
                return Action('click',dict(x=round(pt[0]),y=round(pt[1])),dict(skill='new_round',number=self.ever))
        action=self.track.sample(image(o.image),t)
        if action:
            self.hit=t
            return action
        if t-self.hit>5 and not (self.track.cue and t-self.hit<11 and self.track.pred):return
        return Action('skip',meta=dict(skill='observe'))

def attach(base,path,extended=False,contrast=False,longer=False):
    from .screen_text import ScreenText
    from .cue_match import press_shape
    class Foreground(base):
        def reset_game(self):
            self._chase=None
            self._chase_try=True
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_chase_try',True):
                    self._chase_try=False
                    self._chase=None
                    if o.info.get('fps')==20 and o.info.get('grid_frames')==4:
                        job=objective(o.info)
                        cue=press_shape(o.info)
                        if cue and re.search(r'\b(?:moving|sliding|rolling|drifting|falling)\b',o.info['description'],re.I):
                            job=(cue[1],'')
                        if any((item.get('name')if isinstance(item,dict)else getattr(item,'name',None))=='click'for item in tools):
                            if job:
                                self._chase=Hit(ScreenText(path,0,1),job)
                            elif extended:
                                from .click_intent import job as intent
                                from .click_outcomes import Contact
                                kind=intent(o.info)
                                if kind:
                                    mode='single' if kind=='precision' else 'duplicate'
                                    if contrast:
                                        offered={v.get('name')if isinstance(v,dict)else getattr(v,'name',None)for v in tools}
                                        if kind=='reveal' and {'move','sequence'}<=offered:mode='settle2' if longer else 'settle'
                                    self._chase=Contact(ScreenText(path,0,1),kind,mode)
                if self._chase is not None:
                    answer=self._chase.step(o)
                    if answer is not None:return answer
                    self._chase=None
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                self._chase=None
            return super().step(o,tools)
    return Foreground
