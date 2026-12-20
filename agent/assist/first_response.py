"""Observe the immediate response to one short directional input.
Compare motion during a real tap and in the short unpressed portion that
follows. Only three observations required. No prior knowledge of the game,
player location, color, or what the object should look like.
"""
import numpy as np
import cv2
from .visible_parts import screen

def gray(im,width=800):
    pic=screen(im,width)
    # Include boundaries visible in saturation but not in luminance.
    a=cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY)
    r,g,b=cv2.split(pic)
    peak=cv2.max(r,cv2.max(g,b))
    return cv2.addWeighted(a,.65,peak,.35,0)
def links(x,y,points):
    flags=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,16,.025),minEigThreshold=.000018)
    nxt,v,mae=cv2.calcOpticalFlowPyrLK(x,y,points,None,**flags)
    back,b,e=cv2.calcOpticalFlowPyrLK(y,x,nxt,None,**flags)
    ok=(v[:,0]>0)&(b[:,0]>0)&(mae[:,0]<29)&(np.abs(points-back).max(1)<1.25)
    return nxt,ok
def vectors(start,during,current):
    points=cv2.goodFeaturesToTrack(current,1250,.00038,4,blockSize=3)
    if points is None:return (np.empty((0,2),np.float32),)*3
    q=points.reshape(-1,2)
    mid,a=links(current,during,q)
    old,b=links(during,start,mid)
    ok=a&b
    return old[ok],mid[ok],q[ok]
def center_table(p,w,h):
    return (np.int32(p[:,0]*12/w)+12*np.int32(p[:,1]*8/h))
def identify_camera(pts,motion,w,h,axis,sign):
    def tiles(sel):return int(len(np.unique(cells[sel])))
    cells=center_table(pts,w,h)
    cover=len(np.unique(cells))
    along=sign*motion[:,axis]
    away=(along<-.65)
    count=tiles(away)
    if count<6 or count<.26*cover:return np.zeros(2,np.float32),count,cover
    v=np.median(motion[away],axis=0)
    coherent=away&(np.abs(motion-v).max(1)<max(.9,.28*np.max(np.abs(v))))
    if tiles(coherent)<max(6,.26*cover):return np.zeros(2,np.float32),count,cover
    return np.median(motion[coherent],axis=0),count,cover
def group(p,d,q,w,h,axis,camera):
    on=np.isfinite(q)&(q>0)
    if not on.any():return []
    pad=max(4,int(round(.008*w)))
    mask=np.zeros((h,w),np.uint8)
    x,y=np.rint(p).astype(np.int32).T
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    mask[y[on],x[on]]=1
    zone=cv2.dilate(mask,np.ones((2*pad+1,2*pad+1),np.uint8))
    n,labels=cv2.connectedComponents(zone)
    groups=labels[y,x]*on.astype(np.int32)
    out=[]
    for k in range(1,n):
        ids=groups==k
        m=int(ids.sum())
        if m<2:continue
        a=p[ids]
        extent=(a.max(0)-a.min(0))
        center=(a.min(0)+a.max(0))/2
        if max(extent)>.3*w:continue
        size=extent+5
        similarity=float(np.median(q[ids]))
        motion=np.median(d[ids],axis=0)
        score=similarity*np.sqrt(min(48,m))
        if camera:
            # Inert decorations at viewport edges share the camera residual.
            # Retain them as alternative hypotheses without treating them as bodies.
            distance=np.linalg.norm(center/[w,h]-.5)
            score*=np.exp(-distance**2/.09)
        if score<=.1:continue
        out.append(dict(xy=(center/[w,h]).tolist(),size=(size/[w,h]).tolist(),axis=axis,
                    shift=motion.tolist(),n=m,quality=round(float(score),5),coherent=round(similarity,4)))
    return sorted(out,key=lambda r:-r['quality'])[:10]
def bursts(start,mid,now,inp,pressed):
    h,w=now.shape
    if not 0<pressed<4 or sum(abs(v)for v in inp)!=1:return dict(camera=[0.,0.],values=[])
    axis=int(np.argmax(np.abs(inp)))
    sign=float(inp[axis])
    a,b,c=vectors(start,mid,now)
    if len(c)<3:return dict(camera=[0.,0.],values=[])
    delta=b-a
    idle=c-b
    camera,ac,cover=identify_camera(c,delta,w,h,axis,sign)
    cam=bool(np.any(camera))
    after=idle.copy()
    if cam:
        bg=(np.abs(delta-camera).max(1)<1.8)
        if bg.any():after-=np.median(idle[bg],axis=0)
    active=delta-camera
    strength=sign*active[:,axis]
    # The key can control only one component of a moving object.
    drift=sign*after[:,axis]*pressed/(4-pressed)
    change=strength-drift
    q=np.minimum(1.,strength/2.)*np.clip(change/(np.abs(strength)+.4),0,1)
    q[(strength<.6)|(change<.4)]=0.
    if cam:
        # For a continuing camera pan the controlled body can stay still.
        stationary=np.sqrt(np.sum(delta**2,axis=1))<.7
        q[stationary]=np.maximum(q[stationary],.8)
    out=group(c,active,q,w,h,axis,cam)
    return dict(camera=camera.tolist(),occupancy=[ac,cover],values=out,points=len(c))
