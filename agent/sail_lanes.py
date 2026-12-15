"""Infer the ordered lane keys and whether an object is actionable now or only on crossing."""
import cv2,re,numpy as np
from collections import deque
from gga.protocol import Action
def parse(info):
    rules=info['description']+' '+info['controls']
    keys=re.search(r'\b[A-Za-z](?:[ ,/]+[A-Za-z]\b){2,7}',info['controls'])
    if not keys or not re.search('lane|column|track|piano|rhythm',rules,re.I):return
    return re.findall('[a-z]',keys.group().lower()),bool(re.search('cross|timing|reach.*line',rules,re.I))
def choose(key='',delay=0,**note):
    if not key:return Action('skip',{},meta=dict(skill='lanes',**note))
    steps=[dict(duration_frames=t,keys=k,buttons=[])for t,k in ((delay,[]),(1,[key]),(1,[]))if t]
    return Action('sequence',dict(steps=steps),meta=dict(skill='lanes',key=key,delay=delay,**note))
def bars(im,at_line):
    h,w=im.shape[:2]
    b,g,r=cv2.split(im)
    gap=cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))
    mask=np.uint8(gap>(50 if at_line else 29))
    strip=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,max(12,int(.046*h))),np.uint8))
    return [(x,y,a,b)for x,y,a,b,n in cv2.connectedComponentsWithStats(strip)[2].tolist()[1:]if y>.07*h and y<h*.92]
class Lanes:
    def __init__(self,spec):
        self.keys,self.strict=spec
        self.prev=None
        self.samples=deque(maxlen=15)
        self.last={}
        self.opened=-30
        self.empty=0
        self.reader=None
    def open(self,obs):return None
    def step(self,obs):
        im=cv2.imdecode(np.frombuffer(obs.image,np.uint8),1)
        h,w=im.shape[:2]
        rects=bars(im,self.strict)
        if not self.strict:
            visible=[(y,x+a/2,a)for x,y,a,b in rects if h*.075<a<h*.26 and b>.011*h and b<a*1.75]
            if visible:
                self.opened=obs.frame
                _,cx,a=max(visible)
                i=round((cx-w/2)/(.94*a)+(len(self.keys)-1)/2)
                if 0<=i<len(self.keys):return choose(self.keys[i],lane=i)
            if obs.frame-self.opened<20:return choose()
            self.opened=obs.frame
            return choose(self.keys[0],phase='open')
        band=[(a,x,y+b/2)for x,y,a,b in rects if a>w*.21 and y>h*.4 and b<a*.10]
        if not band:
            self.empty+=1
            return self.open(obs) if self.empty%6==1 else choose()
        self.empty=0
        width,left,line=max(band)
        pitch=width/len(self.keys)
        notes=[]
        for x,y,a,b in rects:
            lane=int((x+a*.5-left)//pitch)
            if .53*pitch<a<1.17*pitch and b>.047*pitch and 0<=lane<len(self.keys):
                notes.append((lane,y+b/2))
        if self.prev and 0<obs.frame-self.prev[0]<=12:
            frame,old=self.prev
            for lane,y in notes:
                match=[(y-p)/(obs.frame-frame)for i,p in old if i==lane and p<y]
                if match and .003*h<min(match)<.05*h:self.samples.append(min(match))
        self.prev=(obs.frame,notes)
        if not self.samples:return choose()
        velocity=float(np.median(self.samples))
        for lane,y in sorted(notes,key=lambda p:-p[1]):
            delay=round((line-y)/velocity)-4
            if -3<=delay<=4 and obs.frame-self.last.get(lane,-20)>=6:
                self.last[lane]=obs.frame
                return choose(self.keys[lane],max(delay,0),speed=velocity,lane=lane,line=line,center=y)
        return choose(speed=velocity)
