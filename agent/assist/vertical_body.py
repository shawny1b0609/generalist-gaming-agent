"""Find a vertically moving sprite in a side view, without an assumed column
or colour. A changing texture cannot establish control on its own.
"""
from collections import deque
import cv2
import numpy as np
from .visible_parts import objects,screen

def field(jpeg):
    raw=np.frombuffer(jpeg,np.uint8)
    pic=cv2.imdecode(raw,cv2.IMREAD_COLOR)
    return screen(pic,640)

def proposed(pic,old):
    # Keep the full field until the location has been established. A wide
    # flat strip of sky can contain the player or the entire flight path.
    z=np.concatenate([objects(pic,k) for k in ('energy','outline','light')],axis=0)
    if not len(z):return np.empty((0,7))
    x,y,w,h,n=z.T
    u=min(pic.shape[:2])
    r=np.maximum(w,h)
    keep=(np.minimum(w,h)>=max(4,u*.012))&(r<=.235*u)&(r<=2.2*np.minimum(w,h))&(n>=10)
    z=z[keep]
    x,y,w,h,n=z.T
    if old is not None and old.shape==pic.shape:
        b,g,r=cv2.split(cv2.absdiff(pic,old))
        mask=cv2.max(b,cv2.max(g,r))>24
        s=cv2.integral(mask.astype(np.uint8))
        l=(x-w/2).astype(int);t=(y-h/2).astype(int)
        u=(x+w/2).astype(int);v=(y+h/2).astype(int)
        a=s[v,u]-s[t,u]-s[v,l]+s[t,l]
    else:a=np.zeros(len(z))
    rate=a/(w*h)
    merit=np.minimum(1.,np.sqrt(n/40.))*(.35+.65*np.minimum(1.,rate*3.))
    # Combine detections of the same outline. Components close to the border
    # still qualify if the first direction of travel has not yet been observed.
    out=[]
    for j in np.argsort(-merit,kind='stable')[:105]:
        if any(abs(x[j]-p[0])<=max(2.,.33*max(p[2],w[j])) and abs(y[j]-p[1])<=max(2.,.33*max(p[3],h[j]))for p in out):continue
        out.append([x[j],y[j],w[j],h[j],n[j],rate[j],merit[j]])
        if len(out)>=54:break
    return np.asarray(out,np.float32).reshape(-1,7)

def align(points,center):
    if not len(points):return
    x,w,h=center
    dx=np.abs(points[:,0]-x)/max(4.,min(w,26.))
    mix=(points[:,2:4]/[w,h])
    scale=np.abs(np.log(mix)).sum(axis=1)
    merit=points[:,6]-.96*dx-.48*scale
    j=merit.argmax()
    if dx[j]>.45 or scale[j]>1.14 or merit[j]<=-.03:return
    return points[j],float(merit[j])

def identify(history):
    if len(history)<4:return []
    stack=np.concatenate([p for _,p in history])
    if not len(stack):return []
    active=stack[stack[:,5]>.11]
    if not len(active):return []
    columns=[]
    # Derive candidates from several changes. The player need not be
    # momentarily moving or even be detected in the final picture.
    for row in active[np.argsort(-active[:,6],kind='stable')]:
        x,_,w,h=row[:4]
        if any(abs(x-u)<max(4.,min(10.,.32*c)) and .57*c<w<1.75*c and .57*d<h<1.75*d for u,c,d in columns):continue
        columns.append((x,w,h))
        if len(columns)>=36:break
    found=[]
    for center in columns:
        series=[]
        for t,x in history:
            hit=align(x,center)
            if hit is not None:series.append((t,*hit))
        if len(series)<3:continue
        a=np.array([t for t,_,_ in series])
        b=np.stack([k for _,k,_ in series])
        active=b[:,5]>.11
        if sum(active)<3:continue
        x,y,w,h=np.median(b[:,:4],0)
        rise=np.diff(b[:,1])
        valid=(np.diff(a)<=10)
        count=np.count_nonzero(valid&(np.abs(rise)>.24*h))
        span=np.ptp(b[:,1])
        if count<2 or span<.48*h:continue
        scatter=(np.median(np.abs(b[:,0]-x))+.2)/max(w,6.)
        repeat=(np.minimum(1,b[:,5]*3.)+np.array([v for _,_,v in series])).sum()
        score=repeat*(1.+min(1.,span/(2*h)))*np.exp(-2.8*scatter)*min(1.,count/4.)
        found.append((float(score),(float(x),float(w),float(h)),[(int(t),[float(v) for v in p[:6]])for t,p,m in series]))
    return sorted(found,key=lambda r:-r[0])
