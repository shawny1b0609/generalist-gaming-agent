"""Find repeated line centers or repeated walls without assuming a grid size."""
import cv2
import numpy as np
from .cell_lattice import Layout

def fields(im):
    h,w=im.shape[:2];short=min(h,w)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,18,54)
    large=[]
    for c in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv2.boundingRect(c)
        if min(a,b)>.27*short and abs(a-b)<.04*min(a,b):large.append((x,y,a,b))
    chosen=[]
    for b in sorted(large,key=lambda q:-q[2]):
        if any(max(abs(v-w)for v,w in zip(b,t))<8 for t in chosen):continue
        chosen.append(b)
        if len(chosen)>=3:break
    return chosen

def ink(im,rect):
    x,y,w,h=rect
    part=im[y:y+h,x:x+w]
    bg=np.median(part[::4,::4].reshape(-1,3),axis=0)
    gap=np.max(np.abs(part.astype(np.int16)-bg.astype(np.int16)),axis=2)
    cut=max(37,min(84,int(np.percentile(gap[::2,::2],97))*.38))
    canvas=np.zeros(im.shape[:2],np.uint8)
    canvas[y:y+h,x:x+w]=(gap>cut)
    return canvas

def fit_lines(im,rect,boundary):
    x,y,w,h=rect
    masks=ink(im,rect)
    binary=masks[y:y+h,x:x+w]
    short=min(w,h)
    n=max(8,short//44)
    hist=[]
    for layer in (binary,binary.T.copy()):
        vertical=cv2.morphologyEx(layer,cv2.MORPH_OPEN,np.ones((n,1),np.uint8))
        length=vertical.sum(0).astype(float)
        length[:4]=0;length[-4:]=0
        if not length.sum():return
        hist.append(length)
    # A unit above the intersections is a row/column of wire centers.
    # Space between consecutive walls is a passable cell.
    side=(w+h)*.5
    profile=np.zeros(max(w,h))
    for a in hist:profile[:len(a)]+=a/max(1.,a.sum())
    distances=np.arange(len(profile))-side*.5
    active=profile>profile.max()*.022
    weights=profile[active]
    if weights.sum()<.3:return
    offsets=distances[active]
    candidates=[]
    for rows in range(4,min(40,int(side/12))+1):
        span=np.linspace(side*.936,side*1.017,35)
        pitch=span/rows
        ideal=offsets[:,None]/pitch[None,:]+rows*.5-(0. if boundary else .5)
        error=abs(ideal-np.rint(ideal))
        confidence=(np.exp(-.5*(error/.092)**2)*weights[:,None]).sum(0)/weights.sum()
        merits=confidence-.31*abs(1.-span/side)
        k=int(np.argmax(merits))
        candidates.append((float(merits[k]),rows,float(pitch[k])))
    fit,size,step=max(candidates)
    if fit<.49:return
    midx=x+w*.5;midy=y+h*.5
    org=(size-1)*step*.5
    grid=Layout(size,size,midx-org,midy-org,step,step)
    return grid,masks,fit

def read_field(pic,boundary):
    candidates=[]
    for box in fields(pic):
        item=fit_lines(pic,box,boundary)
        if item:candidates.append(item)
    return max(candidates,key=lambda t:t[-1])if candidates else None

# All directions use top, right, bottom, left in that order.
DX=(0,1,0,-1)
DY=(-1,0,1,0)
def adj(g,slot,d):
    y,x=divmod(slot,g.cols)
    x+=DX[d];y+=DY[d]
    if 0<=x<g.cols and 0<=y<g.rows:return y*g.cols+x

def connections(g,mask,boundary):
    # Test a narrow band perpendicular to a wall or an arm on a wire.
    ys,xs=np.divmod(np.arange(g.count),g.cols)
    x=g.left+xs*g.dx;y=g.top+ys*g.dy
    directions=np.zeros(g.count,dtype=int)
    h,w=mask.shape
    dense=mask.astype(bool)
    for d,(a,b)in enumerate(zip(DX,DY)):
        if boundary: # A continuous barrier passes through the cell edge.
            u=x+a*g.dx*.5;v=y+b*g.dy*.5
            along=np.linspace(-.27,.27,11);through=np.linspace(-.125,.125,13)
            m,n=np.meshgrid(through,along)
        else:
            u=x;v=y
            m,n=np.meshgrid(np.linspace(.20,.35,8),np.linspace(-.095,.095,9))
        xx=np.clip(np.rint(u[:,None,None]+g.dx*(m*a+n*b)).astype(int),0,w-1)
        yy=np.clip(np.rint(v[:,None,None]+g.dy*(m*b-n*a)).astype(int),0,h-1)
        vals=dense[yy,xx]
        if boundary:connected=vals.any(2).mean(1)<.40
        else:connected=vals.mean((1,2))>.24
        directions|=connected.astype(int)<<d
    return list(map(int,directions))
