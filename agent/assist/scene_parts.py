"""An inventory of distinct visible examples. All coordinates refer to the working image.
Link examples only within this round. No role is assigned from an absolute palette.
"""
import cv2
import numpy as np
from .field_candidates import rectangle,pixels
from .visible_parts import objects

def bounds(pic,box):
    x,y,w,h=box[:4]
    radius=max(5,round(max(w,h)*.68))
    return (max(0,round(x-radius)),max(0,round(y-radius)),
            min(pic.shape[1],round(x+radius)),min(pic.shape[0],round(y+radius)))

def boxes(pic,rect=None,limit=45):
    rect=rect or rectangle(pic)
    l,t,r,b=rect
    items=objects(pic,'energy')
    x,y,w,h,n=items.T
    lo,hi=np.minimum(w,h),np.maximum(w,h)
    u=min(r-l,b-t)
    keep=(l<=x)&(x<r)&(t<=y)&(y<b)&(lo>=max(4,u*.012))&(hi<=u*.34)&(n>=max(20.,.00012*u*u))
    items=items[keep]
    if len(items)>0:
        # Small decorations may occur in a dozen palette variants. A brief
        # can still name a tiny target, so only trim after ranking by area.
        order=np.argsort(-items[:,4],kind='stable')
        items=items[order[:limit]]
    return items

def samples(pic,items):
    if not len(items):return np.empty((0,17),np.float32)
    patches=[]
    for j in items:
        x,y,r,b=bounds(pic,j)
        patches.append(cv2.resize(pic[y:b,x:r],(16,16),interpolation=cv2.INTER_LINEAR))
    stack=np.stack(patches).astype(np.float32)
    edge=np.concatenate((stack[:,0],stack[:,-1],stack[:,1:-1,0],stack[:,1:-1,-1]),axis=1)
    col=np.median(edge,axis=1)
    center=stack[:,2:14,2:14].reshape(len(items),-1,3)
    dist=np.abs(center-col[:,None]).max(-1)
    # Contrast-ranked pixels are stable under motion, mirroring and rotation.
    idx=np.argpartition(-dist,36,axis=1)
    rows=np.arange(len(items))[:,None]
    ink=center[rows,idx[:,:36]]
    val=center[rows,idx[:,36:62]]
    chroma=np.ptp(center-col[:,None],axis=-1)
    vivid=np.argpartition(-chroma,10,axis=1)[:,:10]
    peak=center[rows,vivid].mean(1)
    wh=items[:,2:4]
    return np.concatenate((ink.mean(1)/61.,ink.std(1)/77.,val.mean(1)/109.,
            (ink-col[:,None]).mean(1)/143.,peak/59.,np.log(wh.clip(1))/.55),axis=1).astype(np.float32)

def distance(a,b):
    diff=a[:,None]-b[None,:]
    d=np.einsum('ijk,ijk->ij',diff,diff)
    return np.sqrt(np.maximum(d,0.))

def group(items,z,cap=12):
    if not len(z):return []
    d=distance(z,z)
    clusters=[]
    for i in range(len(z)):
        if clusters:
            row=d[i,[q[0]for q in clusters]]
            j=int(np.argmin(row))
            if row[j]<1.58:
                clusters[j].append(i)
                continue
        clusters.append([i])
    return clusters[:cap]

def parts(pic,rect=None):
    b=boxes(pic,rect)
    return b,samples(pic,b)

def atlas(pic,rect=None):
    b,z=parts(pic,rect)
    g=group(b,z)
    if not len(g):return None,[]
    h,w=pic.shape[:2]
    vh=round(720*h/w)
    board=np.full((vh+2*141,720,3),239,np.uint8)
    board[:vh]=cv2.resize(pic,(720,vh),interpolation=cv2.INTER_LINEAR)
    result=[]
    for i,cluster in enumerate(g):
        k=cluster[0]
        x,y,r,a=bounds(pic,b[k])
        col=i%6*120+8
        row=vh+i//6*141+6
        board[row:row+104,col:col+104]=cv2.resize(pic[y:a,x:r],(104,104),interpolation=cv2.INTER_NEAREST)
        cv2.putText(board,str(i+1),(col+39,row+129),cv2.FONT_HERSHEY_DUPLEX,.81,(0,0,0),2,cv2.LINE_AA)
        result.append(dict(id=i+1,box=b[k,:4].tolist(),count=len(cluster),feature=z[k].tolist()))
    return board,result
