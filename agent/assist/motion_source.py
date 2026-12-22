"""Locate the cause of a command in a field with many moving objects.
The template starts empty. No position, colour, scale or map from a game
is carried between sessions. Coordinates are on the reduced current image."""
from collections import namedtuple,deque
import math
import numpy as np
import cv2

Part=namedtuple('Part','x y a b n hue purity saturation bright size weight')
def segment(frame):
    h,w=frame.shape[:2]
    u=min(w,h)
    dim=max(11,round(u*.062)|1)
    blur=cv2.boxFilter(frame,-1,(dim,dim))
    b,g,r=cv2.split(cv2.absdiff(frame,blur))
    delta=cv2.max(cv2.max(b,g),r)
    comp=cv2.compare(delta,38,cv2.CMP_GT)
    return cv2.morphologyEx(comp,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))),delta

def tone(roi,part):
    # Use saturated detail even if most of the sprite is white.
    c=roi[(part>0)&(roi[:,:,1]>=70)&(roi[:,:,2]>=85)]
    if not len(c):return -1,0.,0.
    count=np.bincount(c[:,0]//4,minlength=45)
    k=int(np.argmax(count+np.roll(count,-1)+np.roll(count,1)))
    good=c[np.minimum(abs(c[:,0].astype('int16')-4*k-2),180-abs(c[:,0].astype('int16')-4*k-2))<=9]
    if not len(good):return -1,0.,0.
    return 4*k+2,float(len(good)/max(1,np.count_nonzero(part))),float(good[:,1].mean())

def items(frame):
    h,w=frame.shape[:2]
    u=min(w,h)
    mask,delta=segment(frame)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    _,ids,bb,cents=cv2.connectedComponentsWithStats(mask)
    points=[]
    for i in np.flatnonzero((bb[:,4]>(.01*u)**2)&(bb[:,4]<(.129*u)**2)&
                         (np.minimum(bb[:,2],bb[:,3])>=.36*np.maximum(bb[:,2],bb[:,3]))):
        if i==0:continue
        x,y,a,b,n=map(int,bb[i])
        if min(a,b)<4 or max(a,b)>.165*u:continue
        px,py=map(float,cents[i])
        sec=np.s_[y:y+b,x:x+a]
        part=ids[sec]==i
        hue,purity,sat=tone(hsv[sec],part)
        bright=cv2.mean(hsv[sec][:,:,2],mask=part.astype(np.uint8))[0]
        size=math.sqrt(n)
        weight=min(1.,size/(.037*u))*(.25+.75*min(1.,purity*3))*(.55+.45*min(a,b)/max(a,b))
        points.append(Part(px+.5,py+.5,a,b,n,hue,purity,sat,bright,size,weight))
    return hsv,sorted(points,key=lambda p:-p.weight)[:100]

def axis(held):
    x=int('d'in held)-int('a'in held)
    y=int('s'in held)-int('w'in held)
    mag=max(1.,math.hypot(x,y))
    return x/mag,y/mag

def hd(a,b):
    if a<0 or b<0:return 90 if a!=b else 0
    return min(abs(a-b),180-abs(a-b))

def color_blobs(hsv,hue):
    if hue<0:return []
    h,w=hsv.shape[:2];u=min(h,w)
    lo,hi=hue-11,hue+11
    v=cv2.inRange(hsv,(max(lo,0),56,85),(min(179,hi),255,255))
    if lo<0:v=cv2.bitwise_or(v,cv2.inRange(hsv,(lo+180,56,85),(179,255,255)))
    elif hi>179:v=cv2.bitwise_or(v,cv2.inRange(hsv,(0,56,85),(hi-180,255,255)))
    v=cv2.morphologyEx(v,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,bb,cc=cv2.connectedComponentsWithStats(v)
    blobs=[]
    for i in np.flatnonzero((bb[:,4]>(u*.006)**2)&(bb[:,4]<(u*.15)**2)):
        if i==0:continue
        _,_,a,b,n=map(int,bb[i])
        if min(a,b)<2 or max(a,b)>.20*u or min(a,b)<.135*max(a,b):continue
        x,y=map(float,cc[i])
        blobs.append((x+.5,y+.5,n,a,b))
    return blobs

def agreement(p,q):
    if hd(p.hue,q.hue)>14:return 0.
    return math.exp(-abs(math.log(p.size/q.size))*2-hd(p.hue,q.hue)*.044-abs(p.purity-q.purity)-abs(p.bright-q.bright)/100)

class Source:
    """Require a repeatable response. Recover a partial object with a local
    colour fragment after its identity is supported by consecutive moves."""
    def __init__(self,method='both'):
        self.method=method
        self.asset=None
        self.xy=None
        self.frame=None
        self.held=(0.,0.)
        self.parts=[]
        self.path=[]
        self.gap=0
        self.rate=None
        self.vel=(0.,0.)
        self.lines=deque(maxlen=14)
        self.confidence=0.
        self.contrib=None
        self.recent=[]
        self.fixed=deque(maxlen=9)
        self.outside=None
    def reset_view(self):
        asset=self.asset
        self.__init__(self.method)
        self.asset=asset
    def learn(self,t,parts,direction,hsv):
        h,w=hsv.shape[:2];u=min(h,w)
        dx,dy=direction
        routes=[]
        if dx or dy:
            for p in parts[:30]:
                if p.weight<.24:continue
                for q,prior,k,steps in self.path:
                    tx,ty=p.x-q.x,p.y-q.y
                    length=math.hypot(tx,ty)
                    if length<.009*u or length>.24*u*min(max(t,1),2):continue
                    cosine=(tx*dx+ty*dy)/length
                    if cosine<.74:continue
                    share=agreement(p,q)
                    if share<.25:continue
                    speed=length/max(t,1.)
                    # Prefer a repeated displacement to a new coincident crossing.
                    if steps:
                        matched=math.exp(-.5*abs(math.log(speed/steps[-1])))
                    else:matched=1.
                    support=prior+math.sqrt(p.weight*q.weight)*share*matched*(cosine**4)
                    routes.append((support,p,k+1,steps+[speed]))
        seen=set()
        self.path=[]
        for support,p,k,steps in sorted(routes,key=lambda a:-a[0]):
            if p in seen:continue
            seen.add(p)
            self.path.append((p,support,k,steps))
            if k<2 or support<.57:continue
            same=color_blobs(hsv,p.hue)
            px,py=p.x,p.y
            nearest=[b for b in same if math.hypot(b[0]-px,b[1]-py)<=max(p.a,p.b)*.46]
            nearby=max(nearest,key=lambda b:b[2],default=None)
            if not nearby:continue
            self.asset=(p,nearby)
            self.rate=float(np.median(steps))
            self.xy=(px,py)
            self.vel=(self.rate*dx,self.rate*dy)
            self.confidence=support
            self.contrib='movement'
            self.path=[]
            return
        self.path.extend((p,0.,0,[])for p in parts[:30]if p not in seen and p.weight>.22)
    def track(self,hsv,pts,t,move):
        p,template=self.asset
        h,w=hsv.shape[:2];u=min(h,w)
        trace=np.zeros((h,w),np.uint8)
        same=color_blobs(hsv,p.hue)
        for x,y,n,a,b in same:
            if self.xy and math.dist((x,y),self.xy)<=p.size*1.6:continue
            cv2.circle(trace,(int(x),int(y)),max(2,round(.009*u)),1,-1)
        if self.outside is None:self.outside=np.zeros_like(trace)
        if len(self.fixed)>=self.fixed.maxlen:self.outside-=self.fixed.popleft()
        self.fixed.append(trace)
        self.outside+=trace
        def decor(x,y):return self.outside[min(int(y),h-1),min(int(x),w-1)]>=4
        old=self.xy
        nominal=self.rate or .06*u
        dx,dy=move
        if old:
            # The most recent held keys applied between observations.
            pred=tuple(max(0,min(b,x+(.78*nominal*v+.22*last)*min(t,2.3)))for x,b,v,last in zip(old,(w,h),move,self.vel))
        else:pred=None
        def displacement(x,y):
            if not pred:return 0.
            radius=(.014*u+.57*nominal)*(1+.48*min(self.gap,7)+.28*max(0,t-1))
            return math.dist(pred,(x,y))/radius
        def affinity(x,y):
            d=displacement(x,y)
            return .25*min(d,6)**1.33
        blob=[]
        expected=template[2]
        sample=max(template[3:])
        if self.method!='shape':
            for x,y,n,a,b in same:
                if n<expected*.19 or n>expected*3.6 or decor(x,y):continue
                c=abs(math.log(n/expected))+.52*abs(math.log(max(a,b)/sample))
                # A touched object may be clipped or partly behind the HUD.
                # A fragment of the same colour is not by itself a new player.
                if n<expected*.7 and pred and displacement(x,y)<1.62:c*=.39
                score=c+affinity(x,y)
                if score<1.68:blob.append((score,x,y,n))
        match=[]
        if self.method!='color':
            for z in pts:
                quality=agreement(p,z)
                if quality<.24 or decor(z.x,z.y):continue
                c=-math.log(quality)
                cost=c+affinity(z.x,z.y)
                if cost<1.37:match.append((cost,z.x,z.y))
        best=min(blob) if blob else None
        pair=min(match) if match else None
        self.contrib=None
        # Size and outline together distinguish a controlled object from
        # a similarly coloured projectile or miniature elsewhere.
        if self.method=='both':
            coherent=[(z,b)for z in pts if agreement(p,z)>.40 and not decor(z.x,z.y)
                      for b in same if .59*expected<b[2]<2.1*expected and
                      math.hypot(z.x-b[0],z.y-b[1])<=max(p.a,p.b)*.39]
            if len(coherent)==1:
                z,b=coherent[0]
                pair=(0.,z.x,z.y)
                best=(0.,b[0],b[1],b[2])
        if best and pair and math.dist(best[1:3],pair[1:])<max(p.a,p.b)*.65:
            self.contrib='agreed'
            x=.6*pair[1]+.4*best[1]
            y=.6*pair[2]+.4*best[2]
        elif best and (not pair or best[0]+.25 < pair[0]):
            x,y=best[1:3]
            self.contrib='fragment'
        elif pair:
            x,y=pair[1:]
            self.contrib='object'
        else:
            self.gap+=1
            self.xy=pred if self.gap<=3 else None
            if self.xy:self.contrib='predicted'
            self.vel=dx*nominal,dy*nominal
            return
        if old and self.gap==0:
            vx,vy=(x-old[0])/t,(y-old[1])/t
            dist=vx*dx+vy*dy
            if .011*u<dist<.165*u and abs(vx*dy-vy*dx)<.42*dist:
                self.lines.append(dist)
                if len(self.lines)>=3:self.rate=float(np.median(self.lines))
            self.vel=vx,vy
        self.gap=0
        self.xy=x,y
    def see(self,frame,held,hsv,points):
        self.recent=points
        h,w=hsv.shape[:2]
        t=(frame-self.frame)/4 if self.frame is not None else 0.
        if t<=0 or t>8:
            self.reset_view()
            self.recent=points
        t=max(t,1)
        if not self.asset:self.learn(t,points,self.held,hsv)
        else:self.track(hsv,points,t,self.held)
        self.frame=frame
        self.held=axis(held)
        if self.xy:return self.xy[0]/w,self.xy[1]/h
    def locate(self,frame,held,img):
        return self.see(frame,held,*items(img))
