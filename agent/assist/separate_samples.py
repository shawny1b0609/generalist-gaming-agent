"""Resolve a possible contact using another similar instance in the same frame.
No game identities, historical screen or fixed palette. This is for creating
the initial sample dictionary, not for parsing the screen on every decision.
"""
import cv2,numpy as np
from .piece_groups import desc
from .aim_objects import sense,scales

def candidate(pix,mask,detail,high,left,top,other):
    yy,xx=np.nonzero(mask)
    n=len(xx)
    if n<80 or not len(other):return
    values=pix[yy,xx].astype(np.float64)
    total=values.sum(0)
    # Try dividing along the horizontal, vertical or either diagonal axis.
    best=None
    for coord in (xx,yy,yy+xx,yy-xx):
        loc=coord-coord.min()
        count=np.bincount(loc).cumsum()
        ok=(count>n*.24)&(count<n*.76)
        if not ok.any():continue
        sums=np.stack([np.bincount(loc,v).cumsum() for v in values.T],1)
        mean=sums/np.maximum(1,count[:,None])
        remain=n-count
        delta=mean-(total-sums)/np.maximum(1,remain[:,None])
        separation=np.sum(delta**2,1)
        merit=count*remain*separation*ok
        j=merit.argmax()
        if separation[j]<74**2:continue
        if best is None or merit[j]>best[0]:best=(merit[j],loc<=j)
    if best is None:return
    rows=[]
    for chosen in (best[1],~best[1]):
        x,y=xx[chosen],yy[chosen]
        # Ignore individual stray pixels extending a component.
        l,r=np.quantile(x,[.01,.99])
        t,b=np.quantile(y,[.01,.99])
        w,h=r-l+1,b-t+1
        if min(w,h)<5 or min(w,h)<.51*max(w,h):return
        a=np.zeros_like(mask,np.uint8)
        a[y,x]=1
        a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
        density=int(a.sum())
        if density<.16*w*h:return
        rows.append([left+(l+r+1)/2,top+(t+b+1)/2,w,h,*values[chosen].mean(0),
                     density,high[y,x].mean(),detail[y,x].mean()])
    parts=np.array(rows,np.float32)
    if np.linalg.norm(parts[0,:2]-parts[1,:2])<.74*np.max(parts[:,2:4]):return
    # At least one recovered piece must look like another visible sprite,
    # independently in both appearance and shape.
    diff=desc(parts)[:,None,:]-desc(other)[None,:,:]
    if (diff**2).sum(2).min()>1.14**2:return
    return parts

def sample(jpeg):
    f,r,b,flat=sense(jpeg)
    if len(f)<2:return f,r,b,flat
    im=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    left,top,w,h=map(int,b[:4])
    field=im[top:top+h,left:left+w]
    high,detail,_,level=scales(field)
    out=[]
    for i,row in enumerate(f):
        x,y,a,c=row[:4]
        parts=None
        if row[7]>=80 and min(a,c)>.02*min(w,h):
            u,v=int(round(x-a/2)),int(round(y-c/2))
            zone=np.s_[v:v+int(c),u:u+int(a)]
            mask=high[zone]>=level
            parts=candidate(field[zone],mask,detail[zone],high[zone],u,v,
                            f[(np.arange(len(f))!=i)&(f[:,7]>=.13*row[7])])
        if parts is None:out.append(row)
        else:out.extend(parts)
    result=np.array(out,np.float32)
    from .aim_objects import roles
    return result,roles(result,min(w,h)),b,flat
