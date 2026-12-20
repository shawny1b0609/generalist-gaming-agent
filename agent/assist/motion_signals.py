"""A brief can explicitly tell us how to recognize danger.
Convert color words to object roles once. The decision policy uses only
relative positions, sizes and velocities, independent of palette.
"""
import numpy as np,cv2,re,math
from gga.protocol import Action
HUES=dict(red=0,orange=15,yellow=30,green=60,lime=48,cyan=90,blue=120,indigo=126,purple=140,violet=141,pink=165,magenta=150)
COLOR='|'.join(HUES)
def named_danger(info):
    text=(info['description']+' '+info['controls']).lower()
    before=r'\b(?:avoid|dodge|evade|escape|hide from|watch out for|do not touch|keep away from|beware of)\s+(?:(?:all|any|a|the|incoming|moving|bright|dark|light|fast|small)\s+)*('+COLOR+r')\b'
    after=r'\b('+COLOR+r')\s+(?:(?:moving|falling|dangerous|enemy|glowing)\s+)?(?:enem(?:y|ies)|foes?|monsters?|obstacles?|hazards?|balls? of fire|lasers?|spikes?|bombs?|fire|attackers?|projectiles?|bullets?)\b'
    m=re.search(before,text)or re.search(after,text)
    return HUES[m.group(1)]if m else None

def permitted(info):
    ctrl=info['controls'].lower()
    if re.search(r'\b(?:press and hold|hold|release|fire|attack|drag|wasd|arrows?|aim|point|cursor|right.click|target)\b',ctrl):return
    if not re.search(r'\b(?:dive|dodge|jump|roll|switch|toggle|reverse|change|dash|shield|blink|hide)\w*\b',ctrl):return
    # A noun in "switch space" is not a keyboard binding.
    direct=bool(re.search(r'\b(?:spacebar|space key)\b|\b(?:press|hit|tap|use) (?:the )?space\b|^\s*space\b',ctrl))
    if direct and not re.search('no space',ctrl):return 'Space'
    if re.search(r'\b(?:click|tap)\b',ctrl):return 'left'
def obstacle_role(info):
    h=named_danger(info)
    key=permitted(info)
    return (key,h) if key and h is not None else None

def action(obs,key,go,info):
    if not go:return Action('skip',{},meta=info)
    if key=='left':
        extra=dict(x=int(obs.info['width']//2),y=int(obs.info['height']//2))
        hold=dict(keys=[],buttons=['left'],**extra)
    else:hold=dict(keys=[key],buttons=[])
    return Action('sequence',dict(steps=[dict(**hold,duration_frames=1),dict(keys=[],buttons=[],duration_frames=3)]),meta=info)

def distance_hue(t,code):
    d=np.abs(t.astype('i2')-code)
    return np.minimum(d,180-d)
def poll(jpeg,hue):
    # No game-specific size or coordinates. Keep the whole frame when the
    # background is close to the page margin.
    img=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    h,w=img.shape[:2]
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    u,s,l=cv2.split(hsv)
    vivid=(s>=96)&(l>=68)
    threat=distance_hue(u,hue)<12
    small=min(w,h)
    units=[]
    for bad,mask in [(True,threat&vivid),(False,~threat&vivid)]:
        chunks=cv2.morphologyEx(np.uint8(mask),cv2.MORPH_OPEN,np.ones((3,3),'u1'))
        n,area,boxes,center=cv2.connectedComponentsWithStats(chunks)
        if n>850:return None
        picks=np.where((boxes[:,4]>.008**2*small*small)&(boxes[:,4]<.15**2*small*small))[0]
        for i in picks:
            if not i:continue
            x,y,a,b,total=boxes[i]
            if min(a,b)<.011*small or max(a,b)>.158*small:continue
            density=total/(a*b)
            aspect=min(a,b)/max(a,b)
            if aspect<(.34 if bad else .55)or density<(.33 if bad else .52):continue
            px,py=center[i]
            tone=hsv[int(py),int(px)]
            if not bad and tone[1]<84:continue
            shape_score=aspect*density
            units.append(((px+.5)/small,(py+.5)/small,(a+b)/4./small,bad,int(tone[0]),shape_score))
    return np.array(units,np.float32).reshape(-1,6)

class Alert:
    def __init__(self,trigger,hue,look=2.3):
        self.trigger=trigger
        self.hue=hue
        self.last=-1
        self.prev=None
        self.est=None
        self.age=None
        self.look=look
        self.tap=-200
        self.managed=0
        self.missing=0
        self.started=None
        self.actions=0

    def motion(self,frame,f):
        prev=self.prev
        dt=(frame-self.last)*.25
        self.last=frame
        vel=np.zeros((len(f),2),np.float32)
        age=np.ones(len(f),np.int32)
        if prev is not None and len(prev)and len(f) and 0<dt<=3.:
            center=f[:,None,:2]-prev[None,:,:2]
            delta=center/dt
            dp=np.linalg.norm(delta,axis=2)
            pred=np.linalg.norm(delta-self.est[None],axis=2)
            scale=np.abs(np.log(f[:,None,2]/prev[None,:,2]))
            hue=np.abs(f[:,None,4]-prev[None,:,4])
            diff=np.minimum(hue,180.-hue)
            cost=4*scale+(f[:,None,3]!=prev[None,:,3])*100.+diff*.056+np.minimum(8*pred,12*dp)
            older=cost.argmin(1)
            idx=np.arange(len(f))
            active=(cost[idx,older]<2.5)&(cost.argmin(0)[older]==idx)&(dp[idx,older]<.3)
            vel[active]=delta[idx,older][active]
            age[active]=self.age[older[active]]+1
        self.prev=f
        self.age=age
        self.est=vel
        return vel,age

    def decide(self,f,v,t,frame):
        risk=(f[:,3]>.5)
        legal=(~risk)&(f[:,5]>.43)
        if not legal.any():return 0.,False,None
        # Prefer a coherent moving solid. Motion filters out HUD text.
        moving=np.linalg.norm(v,axis=1)
        preference=f[:,2]**.6*np.maximum(.05,f[:,5])*(1.+1.2*(moving>.004)+.12*np.minimum(t,5))
        i=int(np.argmax(np.where(legal,preference,-1.)))
        if not risk.any():return 0.,False,i
        dist=f[risk,:2]-f[i,:2]
        delta=v[risk]-v[i]
        r=f[risk,2]+f[i,2]
        speed=np.linalg.norm(delta,axis=1)
        # Project effects, including the observation-to-action delay.
        closest=-(dist*delta).sum(1)/np.maximum(1.e-7,speed**2)
        when=np.clip(closest,.79,self.look)
        offset=np.linalg.norm(dist+when[:,None]*delta,axis=1)
        confidence=(t[risk]>1)&(t[i]>1)
        span=r*1.17+speed*.15+np.linalg.norm(v[i])*.19
        safe=np.minimum(1.65,np.maximum(.39,when*.34))
        threat=(span+.21*safe*speed-offset)/np.maximum(r,.01)
        frozen=np.linalg.norm(dist,axis=1)/r
        score=np.where(confidence,threat,np.where(frozen<2.35,1.,-3.))
        score=np.where((closest<.12)&(frozen>1.4)&confidence,-2.,score)
        return float(score.max()),bool(score.max()>=0.),i
    def step(self,obs):
        if self.started is None:self.started=obs.frame
        f=poll(obs.image,self.hue)
        if f is None or len(f)>90:return None
        v,age=self.motion(obs.frame,f)
        strength,react,me=self.decide(f,v,age,obs.frame)
        self.managed+=int(me is not None)
        self.missing=self.missing+1 if me is None else 0
        if self.managed<2 and obs.frame-self.started>72 or self.missing>40:return None
        act=react and obs.frame-self.tap>=12
        if act:self.tap=obs.frame;self.actions+=1
        info=dict(skill='evade',ready=me is not None,near=round(strength,3),sent=self.actions,
                  hazards=int(f[:,3].sum()),me=f[me,:3].round(4).tolist()if me is not None else None)
        return action(obs,self.trigger,act,info)
