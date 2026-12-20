"""Nonsemantic visual cues. A hue can identify a single small sprite even
when it touches terrain. Never assign a fixed role to a particular hue."""
import cv2, numpy as np

def marks(field,expected,limits=None):
    h,w=field.shape[:2]
    L,R=limits if limits is not None else (0,w)
    L=max(0,int(L));R=min(w,int(R))
    if R-L<2*expected:return []
    hsv=cv2.cvtColor(field[:,L:R],cv2.COLOR_BGR2HSV)
    # Saturation alone includes dark JPEG noise, so require a real spread.
    hue,sat,val=cv2.split(hsv)
    valid=(sat>99)&(val>=91)&(sat.astype(np.uint16)*val>=17400)
    y,x=np.nonzero(valid)
    if len(x)<6:return []
    bins=(hue[y,x]//9).astype(int)
    count=np.bincount(bins,minlength=20)
    B=expected**2
    results=[]
    for i in np.flatnonzero((count>=max(5.,.043*B))&(count<1.45*B)):
        if count[i]<max(count[(i+19)%20],count[(i+1)%20]):continue
        group=(bins==i)|(bins==(i+19)%20)|(bins==(i+1)%20)
        xs=x[group];ys=y[group]
        if len(xs)>2.6*B:continue
        q=np.quantile([xs,ys],[.035,.965],axis=1)
        width,height=q[1]-q[0]+1
        if not .13*expected<width<1.35*expected or not .10*expected<height<1.46*expected:continue
        # Use the bulk, then restore the outermost contiguous tips.
        cx,cy=q.mean(0)
        close=(abs(xs-cx)<.74*expected)&(abs(ys-cy)<.74*expected)
        ah=ys[close];aw=xs[close]
        if not len(ah):continue
        n=len(ah)
        strength=n/B*min(1.,(height+width)/(1.3*expected))
        if strength<.035:continue
        left=int(aw.min())+L
        top=int(ah.min())
        right=int(aw.max())+L+1
        bottom=int(ah.max())+1
        results.append((float(strength),((left+right)/2,bottom,right-left,bottom-top)))
    return sorted(results,reverse=True)
def separate(scene,view):
    if scene is None:return
    found=marks(view,scene['size'],scene.get('limits'))
    if not found:return
    best,body=found[0]
    if any(v>.36*best and (abs(u[0]-body[0])+abs(u[1]-body[1])>.81*scene['size'])for v,u in found[1:]):return
    return body
