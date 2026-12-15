"""Control ascent and descent from a single picture, keeping only measured coordinates and the previous command."""
import cv2,numpy as np,re
from gga.protocol import Action
cv2.setNumThreads(1)

def read(im,at):
    h,w=im.shape[:2]
    small=cv2.resize(im,(480,300),interpolation=cv2.INTER_AREA)
    # Estimate the two long sides of the corridor from repeated vertical transitions.
    b=cv2.GaussianBlur(small,(7,3),0)
    edges=np.max(cv2.absdiff(b[4:],b[:-4]),axis=2)
    x0,y0=at or (.25,.5)
    columns=np.arange(round(480*max(.02,x0-.03)),round(480*min(.90,x0+.24)),3)
    gaps=[]
    for x in columns:
        v=edges[16:281,x]
        i=int(v.argmax())
        other=v.copy()
        other[max(0,i-46):i+47]=0
        j=int(other.argmax())
        low,high=sorted([i+18,j+18])
        if low>162 or high<138 or min(v[i],v[j])<10:
            # The passage can be open above or below.
            main=i+18
            low,high=(16,main) if main>150 else (main,284)
            if v[i]<10:low,high=16,284
        gaps.append([x,(low+high)/2,(high-low)/2])
    if len(gaps)<9:return None
    g=np.asarray(gaps)
    radius=np.median(g[:,2])
    g=g[abs(g[:,2]-radius)<max(6,.36*radius)]
    if len(g)<6:return None
    # Favor compact colored foreground components near the leading side of the changing field.
    rmax=small.max(2); rmin=small.min(2)
    contrast=cv2.absdiff(small,cv2.blur(small,(25,25))).max(2)
    mask=((rmax-rmin>68)&(contrast>35)&(rmax>118)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    candidates=[]
    for x,y,a,c,n in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        mx,my=(x+a*.5)/480,(y+c*.5)/300
        if not (.035<mx<.52 and .09<my<.91 and 5<=a<=65 and 3<=c<=42 and .7<a/c<6 and n>15):continue
        if at and abs(mx-x0)>.072:continue
        near=g[np.argmin(abs(g[:,0]-mx*480))]
        if abs(my*300-near[1])>near[2]+8:continue
        cost=9*abs(mx-x0)+2*abs(my-y0)-min(230,n)/630
        candidates.append((cost,mx,my))
    if not candidates:return None
    _,x,y=min(candidates)
    locate=lambda off:np.median(g[np.argsort(abs(g[:,0]-(x+off)*480))[:7],1])/300
    obstacles=[]
    if radius>80:
        intensity=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        field=round(np.median(intensity[85:208,160:402]))
        for xx,yy,a,b,n in cv2.connectedComponentsWithStats(np.uint8(abs(intensity.astype(int)-field)>66))[2][1:].tolist():
            if 9<=a<=38 and 8<=b<=38 and .5<a/b<1.8 and n>53:
                dx=(xx+a/2)/480-x
                v=(yy+b/2)/300
                if -.026<dx<.31 and .09<v<.87:obstacles.append((dx,v))
    return x,y,float(locate(.01)),float(locate(.11)),float(radius/300),obstacles

def issue(n,**meta):
    n=max(0,min(4,int(n)))
    steps=[dict(duration_frames=d,keys=keys,buttons=[])for d,keys in [(n,['Space']),(4-n,[])]if d]
    return Action('sequence',{'steps':steps},meta=dict(skill='height',key=n,**meta))

class Altitude:
    def __init__(self,predict):
        self.predict=predict
        self.pos=None
        self.frame=None
        self.previous=0
        self.missing=0
        self.v=0.
        self.trace=[]
        self.coeff=np.array([.038,.74,-.027,-.067])
        self.weight=np.diag([.002,.44,.004,.006])
        self.stuck=0
        self.choices=np.indices((5,5,5)).reshape(3,-1)/4
    def step(self,obs,tools):
        text=obs.info['controls']
        down=bool(re.search(r'(?:hold|press).{0,55}(?:dive|sink|descend|move down)',text,re.I))
        sign=-1. if down else 1.
        result=read(cv2.imdecode(np.frombuffer(obs.image,np.uint8),1),self.pos)
        if not result:
            self.missing+=1
            if self.missing>=3:self.pos=None
            self.trace=[]
            self.frame=None
            n=1 if self.missing%4==1 else 0
            self.previous=n
            return issue(n,reason='search')
        x,y,here,road,radius,obstacles=result
        self.missing=0
        dy=0. if not self.pos or not self.frame else (y-self.pos[1])*4/max(4,obs.frame-self.frame)
        if abs(dy)>.135:dy=0.
        at_start=self.pos is None or self.frame is None
        self.stuck=0 if at_start or abs(dy)>.002 else self.stuck+1
        if at_start or self.frame+4!=obs.frame:self.trace=[]
        self.frame=obs.frame
        self.pos=x,y
        if self.trace and 0<abs(dy)<.132:
            feat=self.trace[-1]
            err=sign*dy-self.coeff@feat
            if abs(err)<.072:
                k=self.weight@feat
                k=k/(.00044+feat@k)
                self.coeff+=k*err
                self.weight=(self.weight-np.outer(k,feat)@self.weight)*1.006
                self.coeff=np.clip(self.coeff,[.012,.20,-.105,-.165],[.1,1.,.025,-.022])
        last=self.trace[-1][-1] if self.trace else .5
        state=np.array([1.,sign*dy,last,self.previous*.25])
        self.trace=[state]
        if self.predict:
            # Simulate the pending action followed by every feasible pulse for three more decisions.
            g,drag,delayed,push=self.coeff
            u=state[-1]
            speed=self.coeff@state
            pos=y+sign*speed
            cost=np.zeros(125)
            for i,action in enumerate(self.choices,2):
                speed=np.clip(g+drag*speed+delayed*u+push*action,-.16,.16)
                pos=pos+sign*speed
                goal=(.65*road+.35*here) if i<3 else road
                margin=max(.065,radius*.58)
                cost+=(pos-goal)**2+.52*speed**2+8*np.maximum(abs(pos-goal)-margin,0)**2
                for dx,z in obstacles:
                    if abs(dx-i*.036)<.071:
                        cost+=24*np.maximum(.148-abs(pos-z),0)**2
                u=action
            n=round(self.choices[0,cost.argmin()]*4)
        else:n=4 if sign*(y-here)>0 else 0
        if at_start or self.stuck>=3:
            n=2 if self.stuck%4==0 else 0
        self.previous=max(0,min(4,n))
        return issue(n,site=[round(x,4),round(y,4)],effect=[round(float(z),4)for z in (here,road,radius,dy,*self.coeff)],planned=self.predict)
