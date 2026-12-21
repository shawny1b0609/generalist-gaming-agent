"""Walk into range and use the stated attack button. Only offer this
when the brief asks for a close hit, an avatar responds to a real key and
the scene contains a separate small unit with a visible status strip.
"""
import cv2,numpy as np,re
from .body_response import Inspect,image_at,locate,four
from .lane_control import keys,send
from gga.protocol import Action

def offered(book,info):
    if book is None or book.pointer:return
    terms=info['description'].lower()
    text=info['controls'].lower()
    if not re.search(r'\b(?:melee|last[ -]hit\w*|close range|in front|when near|in reach|stand next|nearby)\b',text+' '+terms):return
    if re.search(r'\b(?:shoot|aim|firing|jump|fire|projectiles?)\b',text):return
    if not all(book.key_permission(i)for i in (1,3,5,7)):return
    for i,keyset in book.describe()['slots'].items():
        if i<9 or len(keyset)!=1:continue
        key=keyset[0]
        if re.search(r'\b'+re.escape(key.lower())+r'\b.{0,27}\b(?:hit|attack|strike|swing|punch|stab)\w*\b',text):
            return key

def marked(frame,where,shape):
    h,w=frame.shape[:2]
    th,tw=shape.shape[:2]
    # Status bar with a smaller contrasting body just below it.
    mask=cv2.Canny(frame,41,92)
    bars=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(bars)
    choices=[]
    for x,y,a,b,n in stats[1:]:
        if not 3.4*b<a<14*b or not .72*tw<a<3.5*tw or n<.24*a*b:continue
        cx,cy=int(x+a/2),int(round(y+b+th*.69))
        sx=min(round(a*.52),round(tw*.55));sy=max(3,round(th*.5))
        if sx<4 or cx<sx or cx+sx>w or cy<sy or cy+sy>h:continue
        if np.linalg.norm(where-[cx,cy])<th*1.45:continue
        patch=frame[cy-sy:cy+sy,cx-sx:cx+sx].copy()
        pixels=mask[cy-sy:cy+sy,cx-sx:cx+sx]
        fill=(pixels>0).mean()
        if not .045<fill<.61 or patch.std()<16:continue
        choices.append((np.array([cx,cy],np.float32),patch))
    if len(choices)==1:return choices[0]

class Approach:
    def __init__(self,layout,button,stats,rule='measured',track=True):
        self.layout=layout
        self.stats=stats
        self.button=button
        self.sense=Inspect(layout)
        self.rule=rule
        self.track=track
        self.gaps=self.misses=0
        self.first=None
        self.loops=0
        self.last_target=None
        self.moving=None
        self.meeting=None
        self.touched=0
    def step(self,obs):
        eye=self.sense
        if eye.found is None:
            pic=eye.check(obs)
            if eye.found is None:
                if eye.count>8:return
                k=[1,0,-1,0,0,1,0,0][eye.count-1]
                direction=np.array([k,0.],np.float32)*.5
                if eye.count in (5,7):direction[1]=.5 if eye.count==5 else -.5
                tool,params,meta=send(direction,self.layout,dict(skill='calibrating'))
                return Action(tool,params,meta=meta)
            data=eye.found
            self.pos=data['body']
            pair=marked(pic,self.pos,data['shape'])
            if pair is None:return
            self.other,self.pattern=pair
            self.first=self.other.copy()
            self.stats['instant']=data.get('instant',False)
            self.stats.update(effect=data['kind'],first=data['first'],pulse=data['total'],ready=obs.frame)
        else:
            pic=image_at(obs.image,eye.box)
            data=eye.found
            p,conf=locate(pic,data['shape'],self.pos,int(max(15,data['step']*2.4)))
            if conf<.47:p,conf=locate(pic,data['shape'])
            if conf<.43:
                self.gaps+=1
                if self.gaps>=14:return
                return Action('skip',{},meta=dict(skill='lost_body'))
            self.pos=p;self.gaps=0
            if self.track:
                other,prob=locate(pic,self.pattern)
                if prob>=.62:self.other=other;self.misses=0
                else:self.misses+=1
                if self.misses>36:return
        self.loops+=1
        t='edge' if self.rule=='edge' else 'hold' if self.rule=='hold' else data['kind']
        v=self.other-self.pos
        radius=max(data['shape'].shape[:2])*1.21
        attack=np.linalg.norm(v)<radius
        jump=data['step']
        if self.rule=='once':jump*=.5
        way=(np.abs(v)>.65*jump)*np.sign(v)
        down=keys(way,self.layout)
        use=[self.button]if attack else []
        if self.rule in ('again','early','save','lead','respond','along','sideways') and t=='edge':
            from .contact_rescue import rescue
            sequence,attack=rescue(self,obs,data)
        elif self.rule in ('post','gap','touch','side','press','meet') and t=='edge':
            from .hold_line import station
            sequence,attack=station(self,obs,data)
        elif self.rule in ('chase','return','patrol','drive','firm') and t=='edge':
            from .arrive import intercept
            sequence,attack=intercept(self,obs,data)
        elif self.rule in ('brace','anchor','push','ahead','wait') and t=='edge':
            from .arrive import counter
            sequence,attack=counter(self,obs,data)
        elif self.rule in ('square','front','round') and t=='edge':
            from .arrive import engage
            sequence,attack=engage(obs,self.layout,data,self.pos,self.other,self.button,self.rule)
        elif self.rule=='once':
            sequence=[dict(keys=s,buttons=[],duration_frames=2)for s in (down+use,[])]
        else:sequence=four(down,use,t)
        self.stats['contacts']=self.stats.get('contacts',0)+int(attack)
        return Action('sequence',dict(steps=sequence),meta=dict(skill='close',body=self.pos.tolist(),goal=self.other.tolist(),
            hit=bool(attack),timing=t,evidence=data['total'],miss=self.misses))
