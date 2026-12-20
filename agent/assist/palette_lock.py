"""A per-game, relative colour cue acquired from an isolated sprite.
Only keep a cue that repeatedly explains compact objects. Discard a
widely spread match and avoid the bright text over the platforms."""
import cv2,numpy as np
from .compact_mark import separate

def signature(view,body):
    x,y,w,h=body
    q=view[max(0,round(y-h)):round(y),max(0,round(x-.5*w)):round(x+.5*w)]
    if q.size<24:return
    hsv=cv2.cvtColor(q,cv2.COLOR_BGR2HSV)
    chroma=q.max(2)-q.min(2)
    high=max(70.,float(np.percentile(chroma,90))*.79)
    use=chroma>=high
    if use.sum()<10:return
    hue=hsv[:,:,0][use].astype('float32')
    # Compute circular mean on a coarse codebook.
    z=np.exp(1j*hue*(np.pi/90)).mean()
    if abs(z)<.76:return
    return int(round(np.angle(z)*90/np.pi))%180,float(np.median(chroma[use]))

def dist(a,b):
    x=abs(a-b)
    return min(x,180-x)
def detect(view,limits,colour,level,size):
    L,R=limits
    pix=view[:,L:R]
    H,S,V=cv2.split(cv2.cvtColor(pix,cv2.COLOR_BGR2HSV))
    spread=cv2.subtract(V,np.minimum.reduce(cv2.split(pix)))
    gap=cv2.absdiff(H,int(colour))
    mask=((gap<9)|(gap>171))&(spread>max(56.,.61*level))&(S>112)
    y,x=np.nonzero(mask)
    if len(y)<max(5.,size*size*.016) or len(y)>size*size*2.2:return
    # Reject background areas even if they use a similar colour.
    qx,qy=np.median(x),np.median(y)
    close=(abs(x-qx)<=.83*size)&(abs(y-qy)<=.88*size)
    if close.sum()<.75*len(y):return
    x=x[close];y=y[close]
    h=int(y.max()-y.min()+1);w=int(x.max()-x.min()+1)
    if not .16*size<=w<1.42*size or not .23*size<=h<1.4*size:return
    return .5*(int(x.max())+int(x.min())+1)+L,int(y.max()+1),w,h

class Distinct:
    def __init__(self,adaptive=False):
        self.adaptive=adaptive
        self.ref=None
        self.pending=None
        self.box=None
        self.scale=0.
        self.gap=0
        self.missing=0
    def find(self,view,s):
        if s is not None and self.ref is None:
            found=separate(s,view)
            if found is None:return
            sign=signature(view,found)
            if sign is None:return
            if self.pending is not None and dist(self.pending[0],sign[0])<7 and abs(self.pending[1]-sign[1])<61:
                self.ref=sign
                self.box=s['limits']
                self.scale=s['size']
                self.gap=s['gap']
            self.pending=sign
            if self.ref is None:return found
        if self.ref is None:return
        if self.box[-1]>view.shape[1]:
            self.__init__(self.adaptive)
            return
        found=detect(view,self.box,*self.ref,self.scale)
        if self.adaptive and found is None:
            # The hue of a new background can match the body. Retain the
            # strongest part of the original cue, discarding weak matches.
            hue,level=self.ref
            for ratio in (1.25,1.52,1.82):
                if level*.61*ratio>239:break
                found=detect(view,self.box,hue,level*ratio,self.scale)
                if found is not None:break
        self.missing=self.missing+1 if found is None else 0
        if self.missing>25:self.__init__(self.adaptive)
        return found
