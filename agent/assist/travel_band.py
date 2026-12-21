"""Recognize a traversable moving band. Use both polarities and select
a marker by its position inside, independent of hue and screen quadrant.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from .surface_units import play_area

@dataclass
class Band:
    edges:np.ndarray
    marker:object
    span:int
    height:int
    axis:int
    fill:float
    def shift(self,other):
        if not other or other.edges.shape!=self.edges.shape:return
        w=self.span
        score=[]
        old=other.edges
        new=self.edges
        # Compare a single measured trace with all horizontal translations.
        # Hold at least half the screen in common. A flat road is ambiguous.
        n=max(5,int(.26*w))
        for left,right in ((new,old),(old,new)):
            search=np.ascontiguousarray(left[:w+n].T,dtype=np.float32)
            fixed=np.ascontiguousarray(right[:w-n].T,dtype=np.float32)
            if fixed.std(axis=1).max()<1.2:score.append(None);continue
            v=cv2.matchTemplate(search,fixed,cv2.TM_SQDIFF)[0]
            m=int(v.argmin())
            score.append((np.sqrt(max(0.,float(v[m]))/fixed.size),m))
        items=[(v[0],v[1] if i else -v[1])for i,v in enumerate(score) if v is not None]
        if items:
            err,dx=min(items)
            if err<max(2.5,.02*self.height):return dx
    def ahead(self,dx,frames,anchor=None):
        x=float(self.marker[0] if anchor is None else anchor)
        loc=np.int32(np.rint(x+dx*np.asarray(frames)))
        if loc.min()<0 or loc.max()>=self.span:return
        return self.edges[loc]

def segment(mask):
    h,w=mask.shape
    z,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    if z<2:return
    k=1+np.argmax(stats[1:,4])
    x,y,a,b,n=stats[k]
    if a<.96*w or not .045*w*h<=n<=.73*w*h:return
    route=np.uint8(labels==k)
    top=route.argmax(0)
    bottom=h-1-route[::-1].argmax(0)
    height=bottom-top+1
    if np.median(height)<.05*h or np.quantile(height,.85)>.86*h:return
    if (top<=0).mean()>.55 or (bottom>=h-1).mean()>.55:return
    if n<.87*height.sum():return
    edges=np.stack([top,bottom],1).astype(np.float32)
    holes=np.uint8((np.arange(h)[:,None]>top)&(np.arange(h)[:,None]<bottom)&(route==0))
    _,_,boxes,cc=cv2.connectedComponentsWithStats(holes)
    marks=[]
    for (x,y,a,b,n),(cx,cy)in zip(boxes[1:],cc[1:]):
        if not (2<=a<.08*w and 2<=b<.17*h and x>0 and x+a<w and .38*a<b<2.7*a and n>=.4*a*b):continue
        marks.append((float(cx),float(cy),int(a),int(b)))
    return edges,marks,float(route.mean())

def scan(raw,axis=1):
    pic=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    l,t,r,b=play_area(pic)
    q=pic[t:b,l:r]
    if axis==0:q=np.ascontiguousarray(q.swapaxes(0,1))
    h,w=q.shape[:2]
    if w<40 or h<36:return
    # Select the channel with the most separation between surfaces.
    z=q[::4,::4].reshape(-1,3)
    span=np.percentile(z,93,axis=0)-np.percentile(z,7,axis=0)
    if span.max()<21:return
    source=q[:,:,np.argmax(span)]
    _,mask=cv2.threshold(source,0,1,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    out=[]
    for choice in (mask,1-mask):
        r=segment(choice)
        if not r:continue
        e,m,f=r
        out.append(Band(e,m[0] if len(m)==1 else None,w,h,axis,f))
    if len(out)==1:return out[0]
