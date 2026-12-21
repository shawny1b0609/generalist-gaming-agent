"""Adjust a pointer while the button is down using the visible guide.
The probe is itself a legal partial gesture. The optional release is bounded
even if the detector later returns nothing.
"""
import re,math,numpy as np,cv2
from gga.protocol import Action
from .aim_preview import curve,plan,sign
from .round_marks import endpoints,openings
from .known_mark import Example
from .repeated_input import fresh
from .rendezvous import finish

def shape(info):
    d=info.get('description','').lower()
    c=info.get('controls','').lower()
    if not (info.get('fps')==20 and info.get('grid_frames')==4):return
    if not all(k in c for k in ('drag','release','aim','shoot')):return
    if re.search(r'\b(?:right(?: mouse)? button|steer|drive|fire at|stick|drop|hold down|multi|jump|cancel)\b',c):return
    if re.search(r'\b(?:no drag|avoid dragging|do not|don.t|cannot)\b',c):return
    if re.search(r'\b(?:basket(?:s|ball)?|hoop|net|rim)\b',d):return 'through'
    if re.search(r'\b(?:hole|golf|putt)\b',d) and 'ball'in c:return 'into'

def view(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)

def emit(start,vector,info,meta,when):
    x,y=start
    u=min(info['width']-2,max(1,x+round(vector[0])))
    v=min(info['height']-2,max(1,y+round(vector[1])))
    def step(loc,down,n):
        return dict(x=int(loc[0]),y=int(loc[1]),buttons=['left']if down else [],keys=[],duration_frames=n)
    rows=[]
    if when in ('begin','one'):rows=[step((x,y),False,1),step((x,y),True,1)]
    rows.append(step((u,v),True,24 if when=='begin' else 2))
    rows.append(step((u,v),False,1))
    meta.update(origin=[x,y],draw=[int(u-x),int(v-y)])
    return Action('sequence',dict(steps=rows),meta=meta)

class Pointer:
    def __init__(self,kind,method='guide',reader=None):
        self.kind=kind
        self.method=method
        self.still=None
        self.last=None
        self.ready=-1
        self.probe=None
        self.reader=reader
        self.checked=-999
        self.resumed=-999
        self.retries=0
        self.accepted=None
        self.calibrations=[]
        self.mark=Example()
        self.backup=False
        self.n=0
        self.fail=0
    def guard(self,o,piece):
        f=o.frame
        if not self.reader or f-self.resumed<24:return
        if not re.search(r'\b(?:press )?r to (?:play again|replay|retry|restart)\b',o.info['controls'].lower()):return
        prior=self.accepted
        changed=piece and prior and abs(piece[2]/prior[2]-1)>.21
        if f-self.checked<(9 if changed else (38 if piece else 50)):return
        self.checked=f
        if finish(self.reader.scan(o.image,1120,32),'R') and self.retries<2:
            self.still=None
            self.ready=f+14
            self.resumed=self.last=f
            self.retries+=1
            return fresh(o,'R',dict(skill='resume',attempt=self.retries))
    def reuse(self,ball,goal,delta):
        if len(self.calibrations)<2 or (self.n%6==0 and abs(goal[0]-ball[0])>=16*ball[2]):return
        ref=self.accepted
        if not ref or abs(ball[2]/ref[2]-1)>.18:return
        c,b=np.asarray(self.calibrations[-6:]).T
        if np.ptp(c)>.05*np.median(c) or np.ptp(b)>max(2.,.14*ball[2]):return
        dx=abs(delta[0])
        preview=(float(np.median(c))/dx**2,(float(np.median(b))+delta[1])/dx,0,0)
        return plan(preview,delta,ball,goal)
    def trial(self,ball,goal):
        h=ball[2]
        s=1 if goal[0]>ball[0] else -1
        return (s*round(4*h),-round(6*h))
    def step(self,o):
        f=o.frame
        if self.last is None:self.last=f
        if f<self.ready:return Action('skip',meta=dict(skill='wait_motion'))
        info=o.info
        img=view(o.image)
        if img is None or img.shape[:2]!=(info['height'],info['width']):return
        if self.probe is None:
            if f-self.last>155 or self.fail>=3:return
            seen=endpoints(img,self.kind)
            self.backup=False
            if not seen and self.kind=='through':
                pose=self.mark.get(img)
                if pose:
                    holes=openings(img,(0.,)+pose)
                    if len(holes)==1:
                        seen=pose,holes[0]
                        self.backup=True
            if not seen:
                self.still=None
                retry=self.guard(o,None)
                return retry or Action('skip',meta=dict(skill='find_marks'))
            ball,goal=seen
            m=self.still
            self.still=ball
            if m is None or math.dist(m[:2],ball[:2])>.23*ball[2]:
                return Action('skip',meta=dict(skill='wait_ball',piece=list(ball)))
            retry=self.guard(o,ball)
            if retry:return retry
            start=tuple(round(k)for k in ball[:2])
            delta=self.trial(ball,goal)
            if self.method=='memory' and self.kind=='through':
                cmd=self.reuse(ball,goal,delta)
                if cmd is not None:
                    self.last=f
                    self.n+=1
                    self.still=None
                    self.ready=f+24
                    self.accepted=ball
                    self.fail=self.retries=0
                    return emit(start,cmd,info,dict(skill='launch',reuse=True,recall=self.backup,goal=list(goal),n=self.n),'one')
            self.probe=(img,start,ball,goal,delta)
            self.last=f
            self.ready=f+8
            return emit(start,delta,info,dict(skill='preview',recall=self.backup,goal=list(goal),piece=list(ball)),'begin')
        blank,start,ball,goal,delta=self.probe
        if any('left'in a.get('buttons',()) and int(a['start_frame'])>=f and int(a['start_frame'])<=f+4 for a in o.program or ()):
            return Action('skip',meta=dict(skill='wait_down'))
        if 'left'not in (o.held or {}).get('buttons',[]):
            self.probe=None
            self.still=None
            self.fail+=1
            return Action('skip',meta=dict(skill='invalidated'))
        orientation=sign(blank,img,ball,delta)
        ahead=1 if goal[0]>ball[0]else -1
        p=curve(blank,img,ball,ahead)
        if p and p[1]<0:orientation=1
        cmd=None
        if p and self.kind=='through':
            cmd=plan(p,delta,ball,goal)
            if cmd is not None:
                self.accepted=ball
                if not self.backup:self.mark.store(blank,ball)
                self.retries=self.fail=0
                dx=abs(delta[0])
                self.calibrations=(self.calibrations+[(p[0]*dx*dx,p[1]*dx-delta[1])])[-8:]
        if self.method=='along':
            ds=np.subtract(goal[:2],ball[:2])
            cmd=tuple(ds*.24)
        if self.method=='memory' and not cmd and self.accepted and self.calibrations:
            cal,off=np.median(self.calibrations,axis=0)
            dx=abs(delta[0])
            if dx>1 and abs(ball[2]/self.accepted[2]-1)<.16:
                cmd=plan((cal/(dx**2),(delta[1]+off)/dx,0,0),delta,ball,goal)
        if cmd is None and f-self.last<=12:
            return Action('skip',meta=dict(skill='confirm_sign'))
        if cmd is None:
            cmd=delta
            self.fail+=1
        else:
            self.fail=0
        self.n+=1
        self.probe=None
        self.still=None
        self.ready=f+24
        self.last=f
        return emit(start,cmd,info,dict(skill='launch',sign=orientation,fit=p,goal=list(goal),n=self.n,miss=self.fail),'release')

def attach(base,path):
    from .screen_text import ScreenText
    class Aiming(base):
        def reset_game(self):
            self._aim_tool=None
            self._try_aim=True
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_try_aim',True):
                    self._try_aim=False
                    self._aim_tool=None
                    kind=shape(o.info)
                    if kind and any((a.get('name')if isinstance(a,dict)else getattr(a,'name',None))=='sequence'for a in tools):
                        if kind=='through':
                            self._aim_tool=Pointer(kind,'memory',ScreenText(path,0,1))
                        if kind=='into' and re.search(r'\bspace (?:starts|to start|begins)\b',o.info['controls'],re.I):
                            from .roll_tool import Roll
                            self._aim_tool=Roll('offsetfinish',ScreenText(path,0,1))
                            return fresh(o,'Space',dict(skill='open'))
                if self._aim_tool:
                    cmd=self._aim_tool.step(o)
                    if cmd is not None:return cmd
                    self._aim_tool=None
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                self._aim_tool=None
            return super().step(o,tools)
    return Aiming
