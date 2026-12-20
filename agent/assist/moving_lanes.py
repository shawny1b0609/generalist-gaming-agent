"""Relate a controlled body to a flat region containing cross traffic.
Coordinates stay local to this observation. Color differences separate
objects from the surface. No fixed hue or direction labels are used.
"""
import cv2,numpy as np
from .body_response import locate
def difference(image,base):
    return cv2.max(cv2.max(*cv2.split(image)[:2]),cv2.split(image)[2]) if base is None else peak(cv2.absdiff(image,base))
def peak(d):
    a,b,c=cv2.split(d)
    return cv2.max(a,cv2.max(b,c))
def flat(view,body):
    samples=view[::3,::3].reshape(-1,3)
    code=(samples.astype(np.int32)//16)@np.array([256,16,1])
    counts=np.bincount(code)
    for k in np.argsort(-counts)[:3]:
        if counts[k]<.14*len(code):break
        tone=tuple(map(int,np.median(samples[code==k],0)))+(0,)
        back=difference(view,tone)<20
        xs=np.where(back.mean(0)>.49)[0];ys=np.where(back.mean(1)>.49)[0]
        if not len(xs) or not len(ys):continue
        lo=np.array([xs[0],ys[0]],np.float32)
        hi=np.array([xs[-1]+1,ys[-1]+1],np.float32)
        if min(hi-lo)<100 or np.any(body<lo)or np.any(body>=hi):continue
        if back[int(lo[1]):int(hi[1]),int(lo[0]):int(hi[0])].mean()<.60:continue
        return tone,lo,hi
def parts(im,back,lo,hi):
    l,t=lo.astype(int);r,b=hi.astype(int)
    delta=difference(im[t:b,l:r],back)
    mask=cv2.threshold(delta,20,1,cv2.THRESH_BINARY)[1]
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,_,boxes,centers=cv2.connectedComponentsWithStats(mask)
    if len(boxes)<2:return np.empty((0,5),np.float32)
    q=boxes[1:].astype(np.float32)
    w,h=q[:,2],q[:,3]
    keep=(np.minimum(w,h)>=4)&(np.maximum(w,h)<min(hi-lo)*.23)&(q[:,4]>=.42*w*h)
    q[:,:2]=centers[1:]+.5+lo
    q=q[keep]
    return q[:128]
def learn_surface(im,observation):
    p=observation['body']
    item=flat(im,p)
    if item is None:return
    back,lo,hi=item
    dist=np.minimum(p-lo,hi-p)/(hi-lo)
    j=int(np.argmin(dist))
    if dist[j]>.16:return
    sign=1 if p[j]<(lo[j]+hi[j])/2 else -1
    return back,lo,hi,j,sign

class Bodies:
    def __init__(self,observation,field):
        self.back,self.lo,self.hi,self.j,self.orient=field
        self.pos=observation['body']
        self.avatar=observation['shape']
        self.size=np.array(self.avatar.shape[1::-1],np.float32)
        self.previous=[]
        self.tick=None
        self.count=0
        self.best=0
        self.actual=0
        self.reacquired=0
        self.next=None
        self.unseen=0
    def locate(self,pic,entries):
        h,w=self.avatar.shape[:2]
        p=self.next if self.next is not None else self.pos
        nearby,sim=locate(pic,self.avatar,p,max(18,round(.055*min(self.hi-self.lo))))
        if sim>=.68:return nearby
        wide,s=locate(pic,self.avatar)
        if s>.75 and (p is None or s>sim+.15):
            self.reacquired+=1
            return wide
        if len(entries):
            shape=np.linalg.norm(np.log(entries[:,2:4]/self.size),axis=1)
            delta=np.linalg.norm((entries[:,:2]-p)/self.size,axis=1)
            score=shape+.28*delta
            k=score.argmin()
            if shape[k]<.57 and score[k]<1.13:return entries[k,:2]
        if sim>=.46:return nearby
    def advance(self,pic,f,pending,speed):
        entries=parts(pic,self.back,self.lo,self.hi)
        ratio=entries[:,2:4]/self.size
        usable=(ratio.max(1)>1.15)&(ratio.min(1)>.46)
        bodies=entries[usable]
        now=self.locate(pic,entries)
        if now is not None:
            self.pos=now
            self.unseen=0
        else:
            self.unseen+=1
            if self.next is not None:self.pos=self.next
        self.next=np.clip(self.pos+pending*speed,self.lo+self.size*.5,self.hi-self.size*.5)
        dt=f-self.tick if self.tick is not None else 0
        self.tick=f
        mov=np.zeros((len(bodies),2),np.float32)
        age=np.zeros(len(bodies),int)
        if self.previous and len(bodies) and 0<dt<=12:
            v,velocity,track=self.previous
            if len(v):
                shape=np.abs(np.log(bodies[:,None,2:4]/v[None,:,2:4])).sum(-1)
                travel=bodies[:,None,:2]-v[None,:,:2]
                err=travel-velocity[None]*dt
                cost=np.abs(err[:,:,self.j])*2.8+np.abs(err[:,:,1-self.j])+shape*13.
                idx=cost.argmin(1)
                m=np.arange(len(bodies))
                active=(cost.argmin(0)[idx]==m)&(cost[m,idx]<(self.size.max()*3.75+dt*5))
                delta=travel[m,idx]/dt
                active&=(np.abs(delta[:,self.j])<=1.65)
                fresh=(track[idx]<1)
                blended=.56*delta+.44*velocity[idx]
                mov[active]=np.where(fresh[:,None],delta,blended)[active]
                age[active]=1+track[idx[active]]
        self.previous=(bodies,mov,age)
        active=(age>=1)&(np.abs(mov[:,1-self.j])>.4)&(np.abs(mov[:,1-self.j])>np.abs(mov[:,self.j])*1.9)
        self.count+=int(active.sum());self.actual=int(active.sum())
        self.best=max(self.best,self.actual)
        q=bodies[active]
        velocity=mov[active]
        steps=np.arange(1,17,dtype=np.float32)
        prediction=q[None,:,:2]+steps[:,None,None]*velocity[None]
        return prediction,q[:,2:4]*.5
