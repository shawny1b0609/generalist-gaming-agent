"""Associate approaching objects with the rotating surface they will touch.
Learn background and surface colours within one game. No absolute hues."""
import cv2,math,numpy as np
from .radial_order import near

def spectrum(c):
    return c/(np.linalg.norm(c,axis=-1,keepdims=True)+.01)

class Sector:
    def __init__(self,n,r,offset,method):
        self.n,self.r,self.phase,self.method=n,r,offset,method
        self.baseline=None
        self.views=[]
        self.before=[]
        self.ready=0
        self.samples=[]
        self.best=None
    def arrivals(self,f,view):
        r=self.r
        start=round(r*1.135)
        capture=view[:,start:round(min(188,r*2.64))].copy()
        if capture.shape[1]<8:return []
        if not self.views or f-self.views[-1][0]>=8:
            self.views.append((f,capture))
            self.views=self.views[-7:]
        if len(self.views)<3:return []
        back=np.stack([v[1] for v in self.views[-5::2]],axis=0)
        if len(back)<3:back=np.stack([v[1]for v in self.views[-3:]],axis=0)
        base=cv2.max(cv2.min(back[0],back[1]),cv2.min(cv2.max(back[0],back[1]),back[2]))
        diff=cv2.absdiff(capture,base)
        mask=((diff.max(axis=2)>22)&(capture.max(axis=2)>46)).astype('uint8')
        hsv=cv2.cvtColor(capture,cv2.COLOR_BGR2HSV)
        count,ids,boxes,centres=cv2.connectedComponentsWithStats(cv2.dilate(mask,np.ones((3,3),np.uint8)))
        out=[]
        for j in range(1,count):
            x,y,w,h,a=[int(b) for b in boxes[j]]
            d,theta=centres[j]
            dist=d+start
            size=h*dist*np.pi/180
            if w>r*.53 or size>r*.57 or a<15 or w<3 or h<3:continue
            if min(w,size)/max(w,size)<.20:continue
            section=np.s_[y:y+h,x:x+w]
            pick=(ids[section]==j)&(mask[section]>0)&(hsv[section][:,:,1]>74)
            if pick.sum()<6:continue
            rgb=capture[section][pick].astype(np.float32)
            swatch=spectrum(rgb.mean(0))
            best=0
            speed=0.
            for frame,old,ang,c0,cnt,rate in self.before:
                if f-frame<1:continue
                arc=abs((theta-ang+180)%360-180)
                v=(old-dist)*4/(f-frame)
                if arc>7 or v<=.7 or v>.28*r or np.linalg.norm(swatch-c0)>.45:continue
                if cnt>=best:
                    best=cnt
                    speed=v if cnt<=1 else .52*rate+.48*v
            out.append((f,dist,theta,swatch,best+1,speed))
        self.before=[q for q in self.before if f-q[0]<=10]+out
        return sorted([q for q in out if q[4]>=2],key=lambda q:q[1]-.045*r*min(q[4],6))
    def surface(self,view):
        n,r=self.n,self.r
        a1=(np.arange(n)+.5)*360/n+self.phase
        rays=np.rint(a1[:,None]+np.linspace(-.285,.285,11)*360/n).astype(int)%360
        z=view[rays].astype(np.float32)
        bands=np.stack([z[:,:,round(r*a):round(r*b)].mean((1,2)) for a,b in [(.17,.315),(.365,.64),(.72,.95)]],axis=1)
        palette=spectrum(bands)
        if self.baseline is None:self.baseline=np.median(palette.reshape(-1,3),axis=0)
        changed=np.linalg.norm(palette-self.baseline,axis=2)>.111
        amount=changed.sum(1)
        return palette[:,2],amount,changed
    def choose(self,f,view,meta):
        colors,used,cells=self.surface(view)
        arrivals=self.arrivals(f,view)
        meta['depths']=[int(b)for b in used]
        if not arrivals:return 0
        _,d,theta,tone,count,speed=arrivals[0]
        eta=(d-self.r)/max(1.,speed)
        if eta>14 or count<2:return 0
        origin=int((theta-self.phase)%360*self.n/360)
        meta.update(incoming=[round(float(v),3)for v in tone],angle=round(float(theta),2),
                    side=origin,delay=round(float(eta),2),radius=round(float(d),1))
        opts=[]
        for i,x in enumerate(colors):
            m=(origin-i+self.n//2)%self.n-self.n//2
            same=float(x@tone)
            value=-.44*used[i]
            if self.method=='align':
                value+=(2.1 if cells[i,2] and same>.95 else -1.2 if cells[i,2] else 0.)
            if self.method=='apart':
                value+=(2.1 if cells[i,2] and same<.84 else -1.2 if cells[i,2] else 0.)
            if self.method=='spread':
                value+=1.55*float(not cells[i,2])
            if used[i]==3:value-=3.
            if self.method=='stationary':return 0
            available=max(0,int((eta+1.05)/2))
            if abs(m)<=available:opts.append((value-.235*abs(m),m))
        return max(opts)[1] if opts else 0
