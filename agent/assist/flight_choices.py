"""Point-to-move games with a keyboard ability. Locate small movers by local
contrast, independent of their palette. Compare reusing the charge controller's
safe aim, following it over several actions, and evading on the way there."""
import numpy as np,cv2
from .aim_objects import scene_box
from .impact_density import Contacts
from .approach_window import Window
from .student import sequence,Action

def flow(image):
    im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    x,y,w,h=scene_box(im)
    patch=im[y:y+h,x:x+w]
    unit=min(w,h)
    box=np.array((x,y,w,h,im.shape[1],im.shape[0]),np.float32)
    # Small high-contrast parts against flat or shaded backgrounds. Joining
    # nearby fragments preserves compound sprites alongside flying dots.
    d=int(max(5,round(unit*.023)))|1
    diff=np.maximum.reduce(cv2.split(cv2.absdiff(patch,cv2.blur(patch,(d,d)))))
    gate=max(38,min(88,float(np.percentile(diff[::4,::4],99.8)*.53)))
    sel=(diff>gate).astype(np.uint8)
    if sel.mean()>.15:return None
    q=max(1,round(.003*unit))
    near=cv2.dilate(sel,np.ones((2*q+1,2*q+1),np.uint8))
    n,label,st,centers=cv2.connectedComponentsWithStats(near,8)
    if n>450:return None
    x0,y0,a,b,count=st[1:].T
    good=(np.minimum(a,b)>=2*q+2)&(np.maximum(a,b)<unit*.18)&(a*b<unit**2*.018)
    take=np.flatnonzero(good)+1
    if len(take)>150:take=take[np.argsort(-st[take,4])[:150]]
    group=[]
    for i in take:
        xx,yy,sw,sh,num=st[i]
        sl=np.s_[yy:yy+sh,xx:xx+sw]
        mask=(label[sl]==i)&(sel[sl]!=0)
        if mask.sum()<3:continue
        tone=cv2.mean(patch[sl],mask.astype(np.uint8))[:3]
        group.append([*centers[i],sw-2*q,sh-2*q,*tone,num])
    return np.array(group,np.float32).reshape(-1,8),box,unit

def route(loc,vel,me,span,previous=None):
    # Predicted risk along a legal path, including the short control delay.
    angle=np.linspace(0,2*np.pi,20,endpoint=False)
    offsets=np.c_[np.cos(angle),np.sin(angle)]
    dest=np.concatenate([offsets*r+me for r in (.079,.146,.24,.37)])
    dest=np.vstack([dest,me,.5*span])
    if previous is not None:dest=np.vstack([dest,previous])
    dest=np.clip(dest,.08,span-.08)
    length=np.linalg.norm(dest-me,axis=1)
    risk=0.
    peril=0.
    for t in (.16,.28,.42,.62,.82):
        danger=loc+vel*t
        travel=np.minimum(1.,np.maximum(0.,(t-.13)*.52)/np.maximum(.001,length))[:,None]
        pos=me+travel*(dest-me)
        d2=np.sum((pos[:,None]-danger[None])**2,axis=-1)
        risk=risk+np.exp(-d2/.008).sum(axis=1)+.4*np.exp(-d2/.045).sum(axis=1)
        if t<.5:peril=max(peril,float(np.exp(-np.sum((danger-me)**2,axis=1)/.008).sum()))
    margin=np.minimum(dest,span-dest).min(axis=1)
    score=risk+.36*np.linalg.norm(dest-span*.5,axis=1)+.35*length+np.maximum(.15-margin,0)
    if previous is not None:score[-1]-=.055
    return dest[int(score.argmin())],peril

class Flight:
    def __init__(self,book,feature,mode):
        assert book.pointer and feature in book.describe()['slots'] and book.key_permission(feature)
        self.book=book
        self.mode=mode
        self.key=feature
        self.contact=Contacts()
        self.choose=None
        self.here=None
        self.cool=-1
        self.at=0
    def step(self,obs):
        data=flow(obs.image)
        if data is None:return
        f,box,u=data
        want=np.array([obs.info['width'],obs.info['height']])
        span=box[2:4]/u
        prior=obs.held.get('pointer')or want*.5
        previous=(np.array(prior)/want*box[4:]-box[:2])/u
        if self.here is None:self.here=span*.5
        dt=min(.7,max(.01,obs.elapsed_s-self.at))
        self.at=obs.elapsed_s
        delta=previous-self.here
        self.here+=delta*min(1.,dt*.48/max(.001,np.linalg.norm(delta)))
        self.here=np.clip(self.here,.025,span-.025)
        if len(f):
            v,steady=self.contact.move(f,box,obs.elapsed_s)
            size=np.sqrt(f[:,2]*f[:,3])/u
            coords=f[:,:2]/u
            gap=np.linalg.norm(coords-self.here,axis=1)
            close=np.flatnonzero((gap<.15)&(size>.02)&(steady<3))
            if len(close):
                # Track the closest plausible body, excluding only its own parts.
                j=int(close[np.argmin(gap[close]-.48*size[close])])
                self.here=.35*self.here+.65*coords[j]
                body=np.linalg.norm(coords-coords[j],axis=1)<max(.019,.68*size[j])
            else:body=False
            moving=(steady<3)&~np.asarray(body)
            loc=coords[moving]
            vel=v[moving]
        else:loc=vel=np.zeros((0,2),np.float32)
        self.measure=loc,vel,box,u
        end,peril=route(loc,vel,self.here,span,self.choose)
        if self.mode=='refuge':
            point=Window.safe(self,obs)
        else:
            self.choose=end
            point=((self.choose*u+box[:2])/box[4:]*want).round().astype(int).tolist()
        ready=obs.frame>=self.cool
        press=ready and ((self.mode=='react' and peril>.46) or self.mode=='cycle')
        if press:self.cool=obs.frame+(12 if self.mode=='react' else 16)
        cmd=sequence(self.book.active,[self.key,4,4,4]if press else [4]*4,[0]*4,point,obs.info)
        return Action('sequence',cmd,meta=dict(skill='shelter',n=len(loc),peril=round(peril,3),press=press,
             here=[float(round(float(z),3)) for z in self.here],point=point))
