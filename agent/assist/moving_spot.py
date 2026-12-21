"""Track a compact object on an open playing surface. Reject overlay
transitions and long coloured trails. No palette or absolute coordinate.
"""
import numpy as np,cv2
from .surface_units import play_area

def surface(pic,view):
    l,t,r,b=view
    region=pic[t:b,l:r]
    a=np.median(region[::12,::12],axis=(0,1))
    gap=cv2.absdiff(region,tuple(map(int,a))+(0,))
    return np.asarray(np.maximum.reduce(cv2.split(gap))>35,np.uint8)

def cover(mask):
    h,w=mask.shape
    center=mask[h//8:-h//8,w//8:-w//8]
    return float(np.mean(center))

class Banner:
    """Require the appearance of the observed opening after it went away."""
    def __init__(self,pic):
        self.rect=play_area(pic)
        mask=surface(pic,self.rect)
        self.title=self.small(mask)
        self.reference=cover(mask);self.missing=0;self.present=0
    def small(self,mask):
        return cv2.resize(mask.astype(np.float32),(48,32),interpolation=cv2.INTER_AREA)[3:-3,5:-5]
    def similar(self,mask):
        return 1.-float(abs(self.small(mask)-self.title).sum()/max(1.,self.title.sum()))
    def returned(self,mask):
        if self.reference<.035:return False
        again=cover(mask)>.52*self.reference and self.similar(mask)>.55
        if not again:
            self.missing+=1
            self.present=0
        elif self.missing>=3:
            self.present+=1
            if self.present>=2:
                self.present=0;self.missing=0
                return True
        return False

def points(mask):
    """Rank compact objects by inscribed radius and shape. Suppress
    connected thin tails and long bars via a sampled circumference."""
    h,w=mask.shape
    dist=cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,5)[1:-1,1:-1]
    loc=(dist==cv2.dilate(dist,np.ones((7,7),np.uint8)))&(dist>max(2.4,min(h,w)*.008))&(dist<min(h,w)*.071)
    # Collapse the flat maxima of large elongated structures.
    _,_,_,centers=cv2.connectedComponentsWithStats(loc.astype(np.uint8))
    x,y=centers[1:].round().astype(int).T
    if not len(y):return np.empty((0,4))
    rad=dist[y,x]
    ii=np.argsort(-rad)[:240];y=y[ii];x=x[ii];rad=rad[ii]
    angle=np.arange(24)*np.pi/12
    dx=(np.cos(angle)[None,:]*rad[:,None]*1.36).round().astype(int)
    dy=(np.sin(angle)[None,:]*rad[:,None]*1.36).round().astype(int)
    xx=(x[:,None]+dx).clip(0,w-1)
    yy=(y[:,None]+dy).clip(0,h-1)
    free=1.-mask[yy,xx].mean(1)
    keep=free>=.43
    return np.stack([x[keep],y[keep],rad[keep],free[keep]],1)

class Spot:
    def __init__(self,view):
        self.rect=view
        self.last=None;self.radius=None;self.pos=None;self.velocity=None;self.appearance=None
        self.missing=0;self.count=0
    def nearest(self,mask,pic,f,exclude=()):
        candidates=points(mask)
        if not len(candidates):return
        candidates[:,:2]+=self.rect[:2]
        for l,t,r,b in exclude:
            x,y=candidates[:,:2].T
            candidates=candidates[(x<l)|(x>r)|(y<t)|(y>b)]
        if not len(candidates):return
        xy=candidates[:,:2]
        radius=candidates[:,2]
        confidence=candidates[:,3]
        if self.pos is None:
            size=np.asarray(self.rect[2:])-self.rect[:2]
            edge=np.min(np.minimum(candidates[:,:2]-self.rect[:2],np.asarray(self.rect[2:])-candidates[:,:2]),axis=1)
            score=radius*(.46+.54*confidence)
            score[(edge<radius*1.55)|(confidence<.61)]=-5.
        else:
            dt=f-self.last
            extrapolate=self.pos+(self.velocity*dt if self.velocity is not None else 0.)
            dist=np.linalg.norm(xy-extrapolate,axis=1)
            to=np.linalg.norm(xy-self.pos,axis=1)
            discrepancy=np.minimum(dist,to+.8*self.radius)
            similar=np.abs(radius-self.radius)/self.radius
            s=pic[xy[:,1].astype(int),xy[:,0].astype(int)].astype(float)
            dev=np.max(np.abs(s-self.appearance),axis=1)/100.
            score=confidence-.09*np.minimum(dev,1.5)-1.8*similar-.15*np.minimum(4.,discrepancy/max(self.radius*1.3,dt*6.))
            # The two sides of a long bar collapse to a ridge. Retain
            # rounded peaks over isolated particles and trails.
            l,t,r,b=self.rect
            edge=np.min(np.minimum(xy-[l,t],[r,b]-xy),axis=1)
            score-=(edge<1.95*radius)*.24
            score[(similar>.45)]=-100.
        i=int(np.argmax(score))
        if score[i]<-.29:return
        return candidates[i]
    def step(self,pic,f,mask=None,exclude=()):
        if mask is None:mask=surface(pic,self.rect)
        if cover(mask)>.12:return
        if self.last is not None and f<=self.last:return
        q=self.nearest(mask,pic,f,exclude)
        if q is None:
            self.missing+=1
            if self.missing>=9:self.__init__(self.rect)
            return
        pos=q[:2]
        if self.pos is not None:
            dt=f-self.last
            v=(pos-self.pos)/dt
            if self.velocity is not None and dt<=5:
                accel=np.linalg.norm(self.velocity-v)
                v=.73*v+.27*self.velocity if accel<2. else v
            self.velocity=v
        self.pos=pos
        self.radius=q[2] if self.radius is None else .90*self.radius+.10*q[2]
        if self.appearance is None:
            x,y=pos.astype(int)
            self.appearance=np.median(pic[max(0,y-2):y+3,max(0,x-2):x+3],axis=(0,1))
        self.last=f;self.count+=1;self.missing=0
        return pos
    def project(self,frames):
        if self.velocity is None or self.last is None or self.missing>2:return
        l,t,r,b=self.rect
        size=np.array([r-l,b-t])-2*self.radius
        lo=np.array([l,t])+self.radius
        p=self.pos-lo+np.array(frames)[:,None]*self.velocity
        return lo+size-np.abs((p%(2*size))-size)
