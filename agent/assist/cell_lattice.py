"""Infer the rows, columns and cell centers of a repeated visual layout."""
from dataclasses import dataclass
import math
import numpy as np
import cv2

@dataclass(frozen=True)
class Layout:
    cols:int
    rows:int
    left:float
    top:float
    dx:float
    dy:float
    @property
    def step(self):return min(self.dx,self.dy)
    @property
    def count(self):return self.rows*self.cols
    def at(self,i):
        y,x=divmod(i,self.cols)
        return (round(self.left+x*self.dx),round(self.top+y*self.dy))
    def around(self,i,f=.36):
        x,y=self.at(i)
        r=round(f*self.step)
        return (slice(y-r,y+r),slice(x-r,x+r))
    def spots(self,f=.30):
        return [(*self.at(i),round(self.step*f))for i in range(self.count)]
    def neighbors(self,i,diagonal=False):
        y,x=divmod(i,self.cols)
        for (v,u)in (((-1,-1),(-1,1),(1,-1),(1,1)) if diagonal else ((-1,0),(0,1),(1,0),(0,-1))):
            if 0<=x+u<self.cols and 0<=y+v<self.rows:
                yield (y+v)*self.cols+x+u

def outlines(image,lo=10):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(gray,lo,3*lo)
    short=min(gray.shape)
    found=[]
    for shape in cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(shape)
        if min(w,h)<.022*short or max(w,h)>short*.39 or min(w,h)<max(w,h)*.84:continue
        found.append((x+w*.5,y+h*.5,(w+h)*.5))
    return np.array(found,dtype=float).reshape(-1,3)

def axes(values,radius):
    buckets=[]
    for v in sorted(values):
        if not buckets or v-buckets[-1][0]>radius:buckets.append([])
        buckets[-1].append(v)
    return np.array([np.median(b)for b in buckets])

def uniform(coords,span):
    """Keep an evenly-spaced run, rejecting inconsistent endpoints."""
    if len(coords)<3:return
    d=np.diff(coords)
    estimates=d[(d>.86*span)&(d<1.52*span)]
    if not len(estimates):return
    step=float(np.median(estimates))
    breaks=np.where(abs(d-step)>.16*step)[0]+1
    runs=[r for r in np.split(coords,breaks)if 3<=len(r)<=18]
    if not runs:return
    run=max(runs,key=len)
    a=np.arange(len(run));center=a-a.mean()
    slope=float(center@(run-run.mean())/(center@center))
    offset=float(np.median(run-slope*a))
    return int(len(run)),offset,slope

def score(tiles,g):
    xx,yy,size=tiles.T
    x=(xx-g.left)/g.dx;y=(yy-g.top)/g.dy
    k=x.round().astype(int);j=y.round().astype(int)
    delta=np.maximum(abs(x-k),abs(y-j))
    keep=(k>=0)&(k<g.cols)&(j>=0)&(j<g.rows)&(delta<=.17)&(size>=g.step*.58)&(size<=g.step*1.07)
    err=np.ones(g.count)
    np.minimum.at(err,j[keep]*g.cols+k[keep],delta[keep])
    votes=(err<.17).reshape(g.rows,g.cols)
    if votes.mean()<.62 or votes.sum(0).min()<max(1,.3*g.rows) or votes.sum(1).min()<max(1,.3*g.cols):return 0.
    return float(votes.mean()-.90*np.median(err[err<.17]))

def dense(image,dimensions=(),square=True,lo=10):
    tiles=outlines(image,lo)
    if len(tiles)<6 or len(tiles)>1300:return
    h,w=image.shape[:2]
    best=0.;layout=None
    used=[]
    for span in sorted(tiles[:,2],reverse=True):
        if any(abs(span-m)<.148*span for m in used):continue
        used.append(span)
        group=tiles[(tiles[:,2]>.78*span)&(tiles[:,2]<1.14*span)]
        if len(group)<6:continue
        span=float(np.median(group[:,2]))
        lx,ly=[axes(group[:,i],span*.33)for i in (0,1)]
        if len(lx)>80 or len(ly)>80:continue
        # Count distinct row-column intersections, not duplicate contours.
        ix=np.abs(group[:,0:1]-lx).argmin(axis=1)
        iy=np.abs(group[:,1:2]-ly).argmin(axis=1)
        covered=np.zeros((len(lx),len(ly)),dtype=np.uint8)
        covered[ix,iy]=1
        x=uniform(lx[covered.sum(1)>=2],span)
        y=uniform(ly[covered.sum(0)>=2],span)
        if not x or not y:continue
        if square and x[0]!=y[0] or dimensions and (x[0]not in dimensions or y[0]not in dimensions):continue
        grid=Layout(x[0],y[0],x[1],y[1],x[2],y[2])
        if abs(grid.dx-grid.dy)>.13*grid.step:continue
        if min(grid.dx*grid.cols,grid.dy*grid.rows)<.21*min(h,w):continue
        x1,y1=grid.at(0);x2,y2=grid.at(grid.count-1)
        if min(x1,y1,w-x2,h-y2)<.39*grid.step:continue
        quality=score(tiles,grid)
        merit=quality*grid.step*math.sqrt(grid.count)
        if quality>.57 and merit>best:best=merit;layout=grid
    return layout
