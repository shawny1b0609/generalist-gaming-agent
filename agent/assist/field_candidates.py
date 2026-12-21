"""Find self-contained visual objects on a field. Width, height, and location
are measured from current pixels, with no prescribed hue or theme. These are
hypotheses only. Movement and role have to be checked separately.
"""
import cv2,numpy as np

def rectangle(pic):
    """Prefer scene-wide parallel seams. A local icon cannot establish a frame."""
    def bounds(axis):
        size=pic.shape[axis]
        left=pic[:,:-1] if axis else pic[:-1]
        right=pic[:,1:] if axis else pic[1:]
        gap=np.maximum.reduce(cv2.split(cv2.absdiff(left,right)))
        extent=(gap>=6).mean(axis=1-axis)
        mean=np.minimum(gap,36).mean(axis=1-axis)
        ok=(extent>.21)&(mean>5)
        data=np.flatnonzero(ok)
        if len(data)<2:return 0,size
        s=max(data,key=lambda j:mean[j]*extent[j])
        rest=data[abs(data-s)>=.20*size]
        if not len(rest):return 0,size
        i=max(rest,key=lambda j:mean[j]*extent[j])
        l,r=sorted([int(i+1),int(s+1)])
        return l,r
    l,r=bounds(1);t,b=bounds(0)
    # Avoid trimming a full-screen game at HUD text or decorative lines.
    if r-l<.21*pic.shape[1]:l,r=0,pic.shape[1]
    if b-t<.22*pic.shape[0] or (l==0 and r==pic.shape[1] and b-t<.65*pic.shape[0]):t,b=0,pic.shape[0]
    return l,t,r,b

def objects(pic,rect,threshold=34):
    """Return xywh, contrast to local surround and intrinsic brightness."""
    l,t,r,b=rect
    image=pic[t:b,l:r];h,w=image.shape[:2]
    span=max(23,min(67,round(min(h,w)*.15)|1))
    avg=cv2.blur(image,(span,span))
    d=np.maximum.reduce(cv2.split(cv2.absdiff(image,avg)))
    m=cv2.morphologyEx(cv2.threshold(d,threshold,255,cv2.THRESH_BINARY)[1],cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stat,_=cv2.connectedComponentsWithStats(m)
    stat=stat[1:]
    v=min(w,h)
    z=stat[(stat[:,4]>max(9.,v*v*.00013))&(stat[:,2:4].min(1)>=max(3.,.01*v))&
           (stat[:,2:4].max(1)<.39*v)&(stat[:,2:4].max(1)<4*stat[:,2:4].min(1))]
    if len(z)>96:z=z[np.argsort(-z[:,4])[:96]]
    items=[]
    for x,y,a,c,n in z:
        if n<.11*a*c:continue
        # Exclude the faint halo that a bright object leaves in the surround.
        q=d[y:y+c,x:x+a]
        k=max(float(threshold),min(78.,q.max()*.48))
        start,up,ww,hh=cv2.boundingRect(cv2.threshold(q,k-1,255,cv2.THRESH_BINARY)[1])
        if min(ww,hh)<.41*min(a,c)or ww*hh<.22*a*c:start,up,ww,hh=0,0,a,c
        mask=cv2.threshold(q,k-1,255,cv2.THRESH_BINARY)[1]
        ch=cv2.mean(image[y:y+c,x:x+a],mask=mask)[:3]
        around=cv2.mean(avg[y:y+c,x:x+a],mask=mask)[:3]
        color=np.subtract(ch,around)
        items.append([l+x+start+.5*ww,t+y+up+.5*hh,ww,hh,*color,*ch])
    return np.asarray(items,np.float32).reshape(-1,10)

def pixels(raw):
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
