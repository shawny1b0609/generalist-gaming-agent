"""Pick buildable locations near the greatest length of a visible route.
A road is a connected, winding stripe of roughly consistent width. Pixel
values are discovered separately in each scene. Blank margins are allowed.
"""
import cv2
import numpy as np

def peaks(im):
    p=im[::3,::3].reshape(-1,3).astype(np.int32)
    key=(p[:,0]*256+p[:,1])*256+p[:,2]
    ids,count=np.unique(key,return_counts=True)
    tones=[]
    for i in np.argsort(-count)[:32]:
        if count[i]<.005*len(key):break
        k=int(ids[i]);c=np.array([k>>16,(k>>8)%256,k%256])
        if all(np.max(np.abs(c-q))>=4 for q in tones):tones.append(c)
    def tolerance(c):
        sep=min([np.max(abs(c-q))for q in tones if not np.array_equal(c,q)]+[40])
        return min(14,max(2,int(sep*.41)))
    return [(c,tolerance(c))for c in tones[:9]]

def within(im,c,r):
    return cv2.inRange(im,tuple(map(int,c-r)),tuple(map(int,c+r)))

def road(im):
    height,width=im.shape[:2]
    factor=max(1.,max(height,width)/820.)
    reduced=cv2.resize(im,(int(width/factor),int(height/factor)),interpolation=cv2.INTER_AREA)
    h,w=reduced.shape[:2]
    best=0.;item=None
    tones=peaks(reduced)
    for col,tol in tones:
        cover=within(reduced,col,tol)
        filled=cv2.morphologyEx(cover,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,seg,stats,_=cv2.connectedComponentsWithStats(filled)
        for i in np.argsort(-stats[1:,4])[:3]+1:
            l,t,a,b,count=map(int,stats[i])
            if count<.012*h*w or min(a,b)<.20*min(h,w):continue
            density=count/(a*b)
            if density>.67 or density<.042:continue
            mask=np.uint8(seg==i)
            dist=cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,3)[1:-1,1:-1]
            radius,tail=np.percentile(dist[mask>0],[93.,99.5])
            if radius<3.4 or radius>.103*min(a,b) or tail>radius*1.51:continue
            # Reject a screen border, a single line, text and solid blocks.
            roi=mask[t:t+b,l:l+a]
            xch=np.count_nonzero(np.diff(roi,axis=1),axis=1)
            ych=np.count_nonzero(np.diff(roi,axis=0),axis=0)
            bending=(xch>=4).mean()+(ych>=4).mean()
            length=count/(2.*radius*(a+b))
            if bending<.36 or length<.81:continue
            width_here=2.15*radius
            out=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
            region=(out>.32*width_here)&(out<2.3*width_here)
            zone=np.zeros_like(mask)
            zone[t:t+b,l:l+a]=1
            region&=zone>0
            if region.sum()<80:continue
            surroundings=[]
            for q,r in tones:
                if np.max(abs(q-col))<max(5,r+tol):continue
                same=within(reduced,q,r)
                area=np.count_nonzero(same[region])
                surroundings.append((area,q,r,same))
            if not surroundings:continue
            amount,base,margin,free=max(surroundings,key=lambda v:v[0])
            proportion=amount/region.sum()
            if proportion<.34:continue
            long=(count/(a+b))**.25
            score=(bending+.2)*min(4.,length)*long*proportion*radius/tail
            if score<=best:continue
            best=score
            item=(factor,reduced.shape[:2],mask,free,width_here,base,margin,best,(l,t,a,b),col)
    return item

class Sites:
    def __init__(self,im):
        self.ready=False
        self.note={}
        self.tried=[]
        self.reserved=[]
        self.clearance=None
        opt=road(im)
        if opt is None:return
        f,shape,path,free,width,base,tol,q,rect,shade=opt
        self.route=path
        self.scale=f
        self.width=width
        self.shape=shape[::-1]
        self.base=base
        self.tol=tol
        l,t,w,h=rect
        # Allow some margin outside the turn. Require room for a building.
        inner=cv2.distanceTransform(np.uint8(free>0),cv2.DIST_L2,3)
        outside=cv2.distanceTransform(1-path,cv2.DIST_L2,3)
        valid=(inner>=.31*width)&(outside>.34*width)&(outside<2.3*width)
        support=np.zeros(shape,bool)
        support[t:t+h,l:l+w]=True
        grid=max(1,int(round(width*.24)))
        y,x=np.where((valid&support)[::grid,::grid])
        if not y.size:return
        y*=grid;x*=grid
        self.positions=np.stack((x,y),axis=1)
        # Coverage at two ranges. A crossing can expose several sections
        # of the same route even from one place.
        blur=path.astype(np.float32)
        self.space=inner[y,x]/width
        self.weights=sum(c*cv2.GaussianBlur(blur,(0,0),s*width)[y,x]for s,c in [(1.0,.63),(2.3,.37)])
        self.weights*=np.clip(.80+.36*inner[y,x]/width,.85,1.06)
        self.ready=bool(len(self.weights)>3 and np.max(self.weights)>.10)
        self.note=dict(quality=round(float(q),2),width=round(float(width*f),1),count=len(x),
           area=[int(v*f)for v in rect],palette=[base.tolist(),shade.tolist()])
    def choose(self,im):
        if not self.ready:return
        small=cv2.resize(im,self.shape,interpolation=cv2.INTER_AREA)
        open_area=within(small,self.base,self.tol)
        kernel=max(3,int(.56*self.width))
        ok=cv2.blur(open_area,(kernel,kernel))[self.positions[:,1],self.positions[:,0]]>195
        value=self.weights.copy()
        for j,old in enumerate(self.tried[-24:][::-1]):
            r=((self.positions-old)**2).sum(1)/self.width**2
            value[r<.66]=-10.
            value-=np.exp(-.27*r)*(.12/(1.+j*.4))
        if self.clearance is not None:
            value[self.space<self.clearance]=-10.
        if self.reserved:
            taken=np.asarray(self.reserved).reshape(-1,2)
            gap=np.square(self.positions[:,None,:]-taken[None])
            nearest=(gap.sum(-1)/self.width**2).min(1)
            value[nearest<1.02]=-10.
            value-=.025*np.exp(-.24*nearest)
        value[~ok]=-10.
        if value.max()<.034:return
        p=self.positions[value.argmax()]
        self.tried.append(p)
        return tuple(map(int,(p+.5)*self.scale))
