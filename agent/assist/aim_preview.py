"""Look at the new aiming marks between pressing a button and releasing it.
Check the sign of the drag before selecting a power. For a visible arc fit
the change of height against distance to predict the descending crossing.
"""
import cv2,numpy as np,math

def compare(start,pic,origin):
    x,y,r=origin
    aa=cv2.absdiff(start,pic)
    b,g,u=cv2.split(aa)
    diff=cv2.max(b,cv2.max(g,u))
    mask=(diff>22).astype(np.uint8)
    n,labels,boxes,centers=cv2.connectedComponentsWithStats(mask)
    wh=boxes[1:,2:4]
    area=boxes[1:,-1]
    keep=(wh.max(1)<r*1.35)&(area>max(4,r*r*.032))&(area<r*r*.68)
    pts=centers[1:][keep]
    return pts-np.asarray((x,y)),mask

def sign(start,pic,origin,drag):
    x,y,r=origin
    a,b=drag
    length=math.hypot(a,b)
    if length<.1:return
    _,mask=compare(start,pic,origin)
    j=max(0,round(y-8*r))
    i=max(0,round(x-8*r))
    v,u=np.nonzero(mask[j:round(y+8*r),i:round(x+8*r)])
    yy=v+j-y;xx=u+i-x
    s=(xx*a+yy*b)/length
    d=np.abs(xx*b-yy*a)/length
    # Compare only long, thin responses aligned to the probe about its pivot.
    ok=(d<.52*r)&(abs(s)>1.3*r)&(abs(s)<7.5*r)
    counts=[np.count_nonzero(ok&(q*s>0)) for q in (-1,1)]
    if max(counts)<r*1.5 or max(counts)<2.8*min(counts):return
    return 1 if counts[1]>counts[0]else -1

def curve(start,pic,origin,forward):
    x,y,r=origin
    a,_=compare(start,pic,origin)
    u=a[:,0]*forward
    v=a[:,1]
    size=pic.shape[0]
    ok=(u>2*r)&(v<.35*r)&(v>.10*size-y)
    u=u[ok];v=v[ok]
    if len(u)<6 or len(u)>260:return
    # The last action can still leave animated particles when aiming
    # again. Require a common path through the known origin. A pair of
    # guide dots determines a proposed path. Count support from other dots.
    if len(u)>92:
        idx=np.argsort(u)[:92]
        u=u[idx];v=v[idx]
    i,j=np.triu_indices(len(u),k=1)
    gap=u[i]-u[j]
    ok=np.abs(gap)>3*r
    if not ok.any():return
    i,j=i[ok],j[ok]
    c=(v[i]/u[i]-v[j]/u[j])/(u[i]-u[j])
    b=v[i]/u[i]-c*u[i]
    idx=(c>0)&(b<-.12)
    if not idx.any():return
    fitted=(c[idx,None]*u+b[idx,None])*u
    dev=np.abs(fitted-v)
    threshold=max(1.6,.12*r)
    merit=np.maximum(0.,1.-dev/threshold).sum(axis=1)
    good=dev[int(np.argmax(merit))]<threshold
    design=np.stack([u*u,u],1)
    if good.sum()<6 or np.ptp(u[good])<6*r:return
    c,b=np.linalg.lstsq(design[good],v[good],rcond=None)[0]
    if not (c>0 and b<-.12 and -b/c>4*r):return
    spacing=np.median(np.diff(np.sort(u[good])))
    return float(c),float(b),float(spacing),int(good.sum())

def plan(curve,vector,ball,goal):
    x,y,r=ball;gx,gy=goal[:2]
    ahead=abs(gx-x);dy=gy-y
    c,b,step,count=curve
    if dy>0:return
    # Curvature varies inversely with squared horizontal speed. Estimate
    # the scale at a low power so a limit on speed does not distort the fit.
    dx=abs(vector[0])
    if dx<2*r:return
    calibration=c*dx*dx
    correction=b-vector[1]/dx
    if abs(correction)>.22:return
    best=None
    side=1 if gx>x else -1
    if ahead<6*r:return steep(calibration,correction*dx,ball,goal)
    for i in range(max(3,int(dx*.25)),int(dx*3.6)):
        down=calibration*(ahead/i)**2
        slope=(dy+down)/ahead
        if not .66<slope<1.72:continue
        v=(dy-down)*i/ahead-i*correction*(dx/i)
        vert=round(v)
        if not 2<y+vert:continue
        err=abs(dy-((vert+correction*dx)*ahead/i+down))
        rank=err+.30*r*abs(slope-1.08)
        if best is None or rank<best[0]:best=(rank,(i*side,vert))
    return best[1] if best else steep(calibration,correction*dx,ball,goal)

def steep(k,offset,ball,goal):
    # With a high target very close to the starting point, try integer
    # drags by descending crossing time instead of enforcing a shallow arc.
    x,y,r=ball;gx,gy=goal[:2]
    if k<=0 or gy>y:return
    low,high=y-gy+3*r,y-1.5*r
    fit=None
    if low>=high:return
    for j in range(math.ceil(2*math.sqrt(low*k)+offset),math.floor(2*math.sqrt(high*k)+offset)+1):
        if y-j<2:continue
        root=(j-offset)**2-4*k*(y-gy)
        if root<=0:continue
        t=(j-offset+math.sqrt(root))/(2*k)
        i=round((gx-x)/t)
        cost=abs(i*t+x-gx)+.12*abs(root/(4*k)-6*r)
        if fit is None or cost<fit[0]:fit=(cost,(i,-j))
    return fit[1] if fit and fit[0]<r else None
