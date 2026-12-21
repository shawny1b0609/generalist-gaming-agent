"""A short straight move between visible obstacles. Read the floor next to
the two endpoints. Never assume a saved route or a fixed board placement."""
import numpy as np,cv2,math,heapq

def region(pic,body,goal):
    # Downsample relative to the radius of the moving piece.
    h,w=pic.shape[:2]
    r=body[2]
    if r<4:return
    scale=max(1.,r/3)
    im=cv2.resize(pic,(round(w/scale),round(h/scale)),interpolation=cv2.INTER_AREA)
    marks=[tuple(round(c/scale)for c in p[:2])for p in (body,goal)]
    radius=r/scale
    samples=[]
    for (x,y),p in zip(marks,(body,goal)):
        a=int(round(2.9*p[2]/scale))
        if x<a or y<a or x+a>=im.shape[1] or y+a>=im.shape[0]:return
        patch=im[y-a:y+a+1,x-a:x+a+1]
        d=np.hypot(*np.mgrid[-a:a+1,-a:a+1])
        samples.append(patch[(d>.6*a)&(d<=a)])
    samples=np.concatenate(samples)
    mean=np.median(samples,axis=0)
    dist=np.linalg.norm(samples-mean,axis=-1)
    if np.median(dist)>34:return
    threshold=np.clip(np.median(dist)*3.5,19,34)
    raw=(np.sum((im.astype(np.float32)-mean.astype(np.float32))**2,axis=-1)<threshold**2).astype(np.uint8)
    raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    for (x,y),p in zip(marks,(body,goal)):
        cv2.circle(raw,(x,y),round(1.52*p[2]/scale),1,-1)
    n,labels,boxes,centers=cv2.connectedComponentsWithStats(raw)
    (x,y),(u,v)=marks
    idx=labels[y,x]
    if not idx or labels[v,u]!=idx:return
    l,t,a,b,count=boxes[idx]
    if count<80*radius*radius or count>raw.size*.85:return
    floor=(labels[t:t+b,l:l+a]==idx).astype(np.uint8)
    z=cv2.distanceTransform(cv2.copyMakeBorder(floor,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,5)[1:-1,1:-1]
    return z,[(x-l,y-t),(u-l,v-t)],float(scale),int(l),int(t)

def plan(pic,body,goal):
    area=region(pic,body,goal)
    if area is None:return
    space,(src,dst),scale,l,t=area
    h,w=space.shape
    r=body[2]/scale
    # Only long narrow features and boundaries may define a bend.
    walls=(space<r*.73).astype(np.uint8)
    n,labels,bb,cc=cv2.connectedComponentsWithStats(walls)
    corners=[]
    for x,y,a,b,count in bb[1:]:
        if (a>.86*w and b>.86*h) or count<4*r*r:continue
        d=int(math.ceil(2*r))
        for i in (x-d,x+a+d):
            for j in (y-d,y+b+d):
                if 0<=i<w and 0<=j<h and space[j,i]>=r*1.2:corners.append((int(i),int(j)))
    # An obstacle can meet the outside border. The bounding rectangle
    # then describes the whole screen. Use inward bends of the free area
    # as additional candidates, with clearance for the moving piece.
    if not corners or any(a>.86*w and b>.86*h for x,y,a,b,count in bb[1:]):
        contours,_=cv2.findContours((1-walls),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for path in contours:
            if cv2.contourArea(path)<.05*w*h:continue
            vs=cv2.approxPolyDP(path,max(2,.74*r),True).reshape(-1,2)
            if len(vs)>80:continue
            d=int(math.ceil(2.05*r))
            for k,(u,v) in enumerate(vs):
                x,y=vs[k-1];a,b=vs[(k+1)%len(vs)]
                if (u-x)*(b-v)-(v-y)*(a-u)<=0:continue
                for i in (int(u)-d,int(u)+d):
                    for j in (int(v)-d,int(v)+d):
                        if 0<=i<w and 0<=j<h and space[j,i]>=r*1.3 and all(math.dist((i,j),p)>1.7*r for p in corners):
                            corners.append((i,j))
    if len(corners)>72:return
    # Use open intersections between the limits of visible obstacles.
    # A tight turn right at a corner may require two more actions than
    # aiming at the middle of the free channel beyond it.
    peaks=[]
    win=round(5*r)|1
    top=cv2.dilate(space,np.ones((win,win),np.uint8))
    ridges=((space>=top-.15)&(space>=2.2*r)).astype(np.uint8)
    _,_,_,centers=cv2.connectedComponentsWithStats(ridges)
    for i,j in centers[1:]:
        a,b=round(float(i)),round(float(j))
        if space[b,a]>=2.2*r:peaks.append((a,b))
    if len(peaks)>35:peaks=sorted(peaks,key=lambda p:-space[p[1],p[0]])[:35]
    for i,j in peaks:
        if all(math.dist((i,j),q)>1.9*r for q in corners):
            corners.append((i,j))
    if len(corners)>85:return
    # Safely leave the current position even when close to a wall.
    for margin in (1.7,1.15,.93):
        def clear(x,y):
            u,v=x;a,b=y
            k=1+math.ceil(max(abs(a-u),abs(b-v)))
            if k<=1:return False
            i=np.rint(np.linspace(u,a,k)).astype(np.int32)
            j=np.rint(np.linspace(v,b,k)).astype(np.int32)
            d=space[j,i]
            if x==src: d[:max(1,round(2*r))]=1e3
            if y==dst: d[-max(1,round(2*r)):]=1e3
            return d.min()>=margin*r
        if clear(src,dst):return tuple(goal[:2])
        agenda=[(0.,src,None)]
        best={src:0.}
        while agenda:
            cost,p,first=heapq.heappop(agenda)
            if p==dst:
                return ((first[0]+l)*scale,(first[1]+t)*scale)
            if cost>best[p]:continue
            for q in [dst]+corners:
                d=math.dist(p,q)
                v=cost+d+42*r+max(0,6*r-space[q[1],q[0]])*2.2
                if v>=best.get(q,1e9) or not clear(p,q):continue
                best[q]=v
                heapq.heappush(agenda,(v,q,first or q))
