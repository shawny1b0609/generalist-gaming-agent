"""Button runner. Estimate the player, shelf, gaps and arrival time from the visible field."""
import cv2, re, numpy as np

def groups(mask,gap=4):
    row=np.array(mask,dtype='uint8')[None,:]
    if gap:row=cv2.morphologyEx(row,cv2.MORPH_CLOSE,np.ones((1,gap*2+1),np.uint8))
    edge=np.flatnonzero(np.diff(np.r_[0,row[0],0]))
    return [(int(x),int(y))for x,y in zip(edge[::2],edge[1::2]) if y-x>=3]

def field(jpeg):
    im=cv2.imdecode(np.frombuffer(jpeg,'uint8'),cv2.IMREAD_COLOR)
    coarse=im[::3,::3]
    margin=coarse[-1,0]
    ink=cv2.absdiff(coarse,tuple(float(c)for c in margin)).max(axis=2)>36
    x=np.flatnonzero(ink.mean(0)>.04)
    y=np.flatnonzero(ink.mean(1)>.09)
    if len(x)<60 or len(y)<45:return
    box=im[3*y[0]:3*y[-1]+3,3*x[0]:3*x[-1]+3]
    h=int(640*box.shape[0]/box.shape[1])
    if not 180<=h<=800:return
    return cv2.resize(box,(640,h),interpolation=cv2.INTER_AREA)

def observe(jpeg):
    img=field(jpeg)
    if img is None:return
    h=len(img)
    sky=np.median(img[h//5:3*h//5:5,::5],axis=(0,1))
    fg=cv2.absdiff(img,tuple(map(float,sky))).max(axis=2)>51
    if fg[h//5:3*h//5].mean()>.47:return
    hits=np.flatnonzero((fg.mean(1)>.655)&(np.arange(h)>.52*h))
    if len(hits)<4 or hits[0]>.92*h:return
    floor=int(hits[0])
    band=fg[floor-int(h*.20):floor-int(h*.022)]
    high=(band.sum(0)>h*.012)&(band[-int(h*.055):].sum(0)>h*.009)
    # A break or different surface can be level with the ground.
    shelf=img[floor+1:floor+round(.052*h)].astype('float32')
    dev=np.abs(shelf-np.median(shelf,axis=1,keepdims=True)).max(2).mean(0)
    density=cv2.blur(dev[None,:],(21,1))[0]
    low=density>np.median(density)+max(17.,np.std(density)*1.45)
    sky_band=1-fg[floor+1:floor+round(.026*h)].mean(0)
    absent=cv2.blur(sky_band[None,:],(11,1))[0]
    # Ignore regular texture across the whole shelf.
    if np.percentile(absent,70) < .07:
        low |= absent>max(.11,np.median(absent)+.095)
    objects=groups(high)
    features=[(x,y) for x,y in groups(low|high) if y-x>=8 and (y-x>=16 or high[x:y].any())]
    return dict(floor=floor,h=h,objects=objects,features=features)

from gga.protocol import Action
from collections import deque
class CrossGap:
    def __init__(self):
        self.tap=-40
        self.prev=None
        self.speeds=deque(maxlen=5)
        self.px=71
        self.nomotion=0
        self.last=None
        self.width=32
        self.identical=0
        self.last_hazard=None
        self.tries=0
    def step(self,obs,tools):
        brief=obs.info['controls'].lower()
        assert 'space' in brief and 'jump' in brief
        t=obs.elapsed_s
        r=observe(obs.image)
        reasons='wait'
        x=None
        if r:
            group=[(a,b)for a,b in r['objects'] if 32<(a+b)/2<111 and b-a>=7]
            if group:
                a,b=min(group,key=lambda s:abs((s[0]+s[1])*.5-self.px))
                if abs(self.px-(a+b)*.5)<34:
                    self.px=int((a+b)/2)
                    self.width=b-a
            past=self.prev
            nearest=[(a,b)for a,b in r['features'] if a>self.px+self.width*.32 and a<628]
            if nearest:x=nearest[0][0]
            if past and x is not None:
                dt=t-past[0]
                if dt>0 and past[1]:
                    prior=past[1][0][0]
                    v=(prior-x)/dt
                    if 18<v<1050:self.speeds.append(v)
                    elif v<-150:self.nomotion=0
            self.prev=(t,nearest)
            self.nomotion=self.nomotion+1 if r['features']==self.last else 0
            self.last=r['features']
        vel=int(np.median(self.speeds))if self.speeds else 180
        lead=round((x-self.px-.38*self.width)/vel,3)if x is not None else None
        hazard=(x,round(self.px/9))
        self.identical=self.identical+1 if self.last_hazard==hazard and x is not None else 0
        self.last_hazard=hazard
        if self.tap<0:reasons='start'
        elif self.identical>=8:
            # If a cue persists well beyond its predicted arrival, stop repeating at one rhythm.
            cooldown=(1.65,.97,.33,.56,2.2,.32,.37,.89)[self.tries%8]
            if t-self.tap>=cooldown:
                reasons='unstick'
                self.tries+=1
        elif self.nomotion>3 and t-self.tap>=.8:reasons='retry'
        elif r is None and t-self.tap>.8:reasons='probe'
        elif t-self.tap>=.51 and lead is not None and -.02<=lead<=.525:reasons='cross'
        info=dict(skill=reasons,x=x,px=self.px,w=self.width,v=vel,lead=lead)
        if reasons=='wait':return Action('skip',{},meta=info)
        self.tap=t
        return Action('sequence',dict(steps=[dict(keys=['Space'],buttons=[],duration_frames=1),dict(keys=[],buttons=[],duration_frames=3)]),meta=info)


"""Time a hold by comparing a growing column to the horizontal distance between two platforms.
Only JPEG observations, the player's instructions and the standard input state are used.
"""
import re
from collections import deque
import cv2
import numpy as np
from gga.protocol import Action

def intent(info):
    text=info.get('controls','').lower()
    return (bool(re.search(r'\b(hold|press and hold|keep pressing|keep .* down)\b',text))
            and bool(re.search(r'\b(grow|extend|lengthen|stretch|raise)\w*\b',text))
            and 'releas' in text
            and ('mouse' in text or 'click' in text or 'button' in text)
            and bool(re.search(r'\b(bridge|platform|stick|gap|ledge|building)s?\b',text+' '+info.get('description','').lower())))

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)

def read_platforms(image):
    height,width=image.shape
    jump=round(.018*height)
    low,high=int(.32*height),int(.77*height)
    cols=cv2.absdiff(image[low-jump:high-jump],image[low+jump:high+jump])
    edge=(cols>44)
    row=int(edge.sum(1).argmax())
    if edge[row].sum()<height*.016:return None
    floor=low+row+jump
    top=low+row-jump
    stable=(cv2.absdiff(image[floor],image[floor+height//10]).ravel()<16)
    mask=(edge[row]&stable).astype('uint8')
    m=mask
    spans=[(int(a),int(b))for a,b in runs(m) if height*.004<b-a<width*.46]
    spans=[(l,r)for l,r in spans if abs(int(image[floor,(l+r)//2])-int(image[top-height//16,(l+r)//2]))>44]
    if len(spans)!=2:return None
    (l,x),(y,r)=spans
    if y<=x or abs(int(image[floor,(l+x)//2])-int(image[floor,(y+r)//2]))>24:return None
    ledge=np.hstack([image[top:floor+5,l:x],image[top:floor+5,y:r]]).astype('int16')
    boundary=top+int(np.median(np.abs(ledge[1:]-ledge[:-1]).argmax(0)))+1
    return (l,x,y,r,boundary)

def popup(image,screen):
    h,w=image.shape
    l,a,b,r,y=screen
    lo=max(0,y-int(h*.185))
    start,end=max(0,w//2-h//6),min(w,w//2+h//6)
    area=image[lo:y-int(h*.01),start:end]
    contours,_=cv2.findContours(cv2.Canny(area,35,65),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for curve in contours:
        left,up,xlen,ylen=cv2.boundingRect(curve)
        if (h*.07<xlen<h*.27 and h*.026<ylen<h*.118 and 1.4<xlen/ylen<5.5
            and cv2.contourArea(curve)>.76*xlen*ylen and abs(start+left+xlen*.5-w*.5)<h/14):
            return start+left+xlen//2,lo+up+ylen//2

def length(gray,s):
    h,w=gray.shape
    l,x,y,r,bottom=s
    y0=int(h*.125)
    old=gray[y0:bottom-4,x-12:x+10].astype('int16')
    if old.size==0 or old.shape[1]<21:return 0
    d=np.abs(old[:,4:17]-old[:,:3].mean(1,keepdims=True))>43
    lines=np.flatnonzero(d.sum(0)>=.12*len(d))
    if not lines.size:return 0
    col=d[:,lines].any(1)
    if not col[-6:].any():return 0
    stop=np.flatnonzero(~col)[-1:] 
    return len(d)-(int(stop[0])+1 if stop.size else 0)+4

class Gauge:
    def __init__(self):
        self.traces=deque(maxlen=16)
        self.ready=0.
        self.play=None
        self.start=None
        self.last=None
        self.grid=None
        self.count=0
        self.seen=None
        self.attempts=0

    @staticmethod
    def cmd(x,y,n,which,**note):
        down=dict(keys=[],x=int(x),y=int(y),buttons=['left'],duration_frames=n)
        up=dict(down,buttons=[],duration_frames=1)
        return Action('sequence',dict(steps=[down,up]),meta=dict(skill=which,duration=n,**note))

    def step(self,obs,tools):
        t=obs.elapsed_s
        def quiet():return Action('skip',{},meta=dict(skill='observe'))
        if t+.001<self.ready and (not self.play or t>self.play[1]):return quiet()
        rgb=cv2.imdecode(np.frombuffer(obs.image,np.uint8),1)
        if rgb is None:return None
        im=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        h,w=im.shape
        pos=read_platforms(im)
        if pos or self.seen is None:self.seen=t
        if self.play:
            end=self.play[1]
            if self.start is None:self.start=t
            ticks=round((t-self.start)*20)
            if t<=end and ticks>=4 and ticks<=self.play[2]:
                size=length(cv2.flip(im,1) if self.reverse else im,self.play[0])
                if .003< size/(h*ticks)<.058 and size<h*.35:
                    self.traces.append((size+2)/(h*ticks))
                return quiet()
            if t+.001<self.ready:return quiet()
            self.play=None
        old=pos or (self.last if self.last else None)
        if old is None:return None if t-self.seen>1.8 else quiet()
        button=popup(im,old)
        if button is not None:
            self.ready=t+.8
            self.grid=None
            self.count+=1
            if self.count>50:return None
            return self.cmd(*button,2,'restart')
        if pos is None:return None if t-self.seen>1.8 else quiet()
        self.last=pos
        if self.grid is None or max(abs(x-y) for x,y in zip(pos,self.grid))>3:
            self.grid=pos
            return quiet()
        self.grid=None
        l,x,y,r,top=pos
        stripe=rgb[max(0,top-int(h*.013)):top-1,l:r].astype('int16')
        z=np.flatnonzero(((stripe.max(-1)-stripe.min(-1))>76).sum(0)>=2)
        mark=l+int(np.median(z)) if z.size and np.ptp(z)<h*.026 else None
        self.reverse=bool(mark is not None and l<=mark<x)
        if self.reverse:
            pos=(w-r,w-y,w-x,w-l,top)
            l,x,y,r,top=pos
            mark=w-mark
        speed=float(np.median(self.traces)) if self.traces else .02
        distance=(mark if mark is not None and y<=mark<=r else (y+r)*.5)-x
        n=max(1,min(65,round((distance+.0025*h)/(speed*h))))
        self.attempts+=1
        self.start=None
        self.play=(pos,t+.2+n/20+.01,n)
        self.ready=t+.2+n/20+.81
        return self.cmd(w//2,top-int(h*.08),n,'measured',edge=x,target=[y,r],reverse=self.reverse,mark=mark,speed=speed,points=len(self.traces))


"""Conservative entry via the stated interaction and visible playfield.
An unsupported or lost view returns the remaining time to the main policy.
"""
class Timed:
    def __init__(self,kind):
        self.kind=kind
        self.player=Gauge() if kind=='length' else CrossGap()
        self.recent=[]
        self.missing=0
        self.calls=0
        self.useful=0
        self.last_effect=0.
    def step(self,obs,tools):
        self.calls+=1
        if self.calls==1:self.last_effect=obs.elapsed_s
        if self.kind=='length':
            a=self.player.step(obs,tools)
            if a is None:return None
            record=a.meta or {}
            if record.get('skill')=='measured':
                self.recent=(self.recent+[(record['edge'],tuple(record['target']))])[-4:]
                if self.recent.count(self.recent[-1])>=4:return None
                self.last_effect=obs.elapsed_s
            return a if obs.elapsed_s-self.last_effect<5 else None
        answer=self.player.step(obs,tools)
        label=answer.meta.get('skill')
        self.missing=self.missing+1 if label=='probe' or self.missing and label=='wait' else 0
        if label=='cross':
            self.useful+=1
            self.last_effect=obs.elapsed_s
        if self.missing>15 or (obs.elapsed_s-self.last_effect>19 and self.useful==0):return None
        if obs.elapsed_s-self.last_effect>48:return None
        return answer

def timing_choice(info):
    ctrl=str(info.get('controls','')).lower()
    goal=str(info.get('description','')).lower()
    if intent(info) and not re.search(r'no (?:mouse|click)|keyboard only',ctrl):return 'length'
    if (re.search(r'\bspace(?:bar)?\b',ctrl) and 'jump' in ctrl and
        re.search(r'only (?:input|control|key|button)|by itself|automatically|on its own|runner|auto[- ]?run',ctrl+' '+goal)
        and not re.search(r'\b(?:left|right|down|up|arrows?|wasd|shift|hold|enter|double|fly|flap|interact|attack|climb)\b',ctrl)
        and not re.search(r'no space|space (?:does not|doesn.t)',ctrl)):
        return 'jump'
