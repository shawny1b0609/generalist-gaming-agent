"""Estimate positions and scroll from repeated solid cells in one new frame.
Use an isolated initial piece, or the unique square not sharing the dominant
trail colour. Values are local to a run. No named colours or absolute sizes.
"""
import numpy as np
import cv2
from collections import Counter,deque

def solids(jpeg,hint=None):
    factor=2
    im=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    h,w=im.shape[:2]
    lower=max(3,round(min(h,w)*.006))
    lim=max(h,w)*.13
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    # Keep coloured rectangles even when brightness matches the background.
    region=cv2.inRange(hsv,(0,83,51),(180,255,255))
    body=None
    if hint is not None:
        d=np.abs(hsv[:,:,0].astype(np.int16)-hint[4])
        own=cv2.bitwise_and(region,np.uint8(np.minimum(d,180-d)<=12)*255)
        # An avatar and a differently coloured hazard may touch without
        # being the same component. Split by the in-episode appearance.
        cnt,mask,bb,_=cv2.connectedComponentsWithStats(own)
        matches=[(int(2*x+w),int(2*y+h1),int(2*w),int(2*h1),hint[4])
                 for x,y,w,h1,area in bb[1:]if abs(2*w-hint[2])<=max(2.,hint[2]*.23)
                 and abs(2*h1-hint[3])<=max(2.,hint[3]*.23)and area>.58*w*h1]
        if len(matches)==1:
            body=matches[0]
            region=cv2.subtract(region,own)
    n,labels,stats,centres=cv2.connectedComponentsWithStats(region)
    out=[]
    for i in range(1,n):
        l,t,a,b,area=map(int,stats[i])
        if min(a,b)<lower or max(a,b)>lim or area<a*b*.72:continue
        x,y=np.round(centres[i]).astype(int)
        if hsv[y,x,1]<68:continue
        if a<1.8*b and float(cv2.meanStdDev(im[t:t+b,l:l+a])[1].mean())>35.:continue
        out.append((int(l*factor+a),int(t*factor+b),a*factor,b*factor,int(hsv[y,x,0])))
    if body:out.append(body)
    return out

def hue(a,b):
    d=abs(a-b)
    return min(d,180-d)

def seed(parts):
    single=[p for p in parts if .45<=p[2]/p[3]<=1.7]
    if len(single)==1 and len(parts)==1:return single[0]
    if len(parts)<5 or len(parts)>420:return
    # A shown charge bar can have a different scale and aspect ratio.
    candidate=[]
    for q in single:
        allies=sum(hue(p[4],q[4])<=12 for p in parts)
        if allies>1:continue
        compat=sum(abs(p[3]-q[3])<max(2.1,.21*q[3]) and abs(p[2]/q[2]-round(p[2]/q[2]))<.24 for p in parts)
        if compat>.56*len(parts):candidate.append((compat,q))
    if len(candidate)==1:return candidate[0][1]

def pitch(values,occupied):
    # A thin gap can separate adjacent cells. Use the mode of aligned gaps.
    gaps=Counter()
    for a,b in zip(values,values[1:]):
        d=b-a
        if d>=occupied*.66 and d<=occupied*5.2:gaps[d]+=1
    pairs=[(sum(c for gap,c in gaps.items() if abs(gap/k-round(gap/k))<=.13),count,-k) for k,count in gaps.items()]
    if pairs:return -max(pairs)[2]

def displacement(prev,current,axis,direction):
    if not prev or not current:return
    # Repeated shapes can merge. Compare occupied cells, not bounding boxes.
    best=(0,0,0)
    for d in range(0,11):
        dx=direction*d*(axis==0)
        dy=direction*d*(axis==1)
        n=sum((x+dx,y+dy)in current for x,y in prev)
        value=n/max(1,min(len(prev),len(current)))
        if value>best[0]:best=value,n,d
    if best[0]>.58 and best[1]>=3:return best[2]

class Lattice:
    def __init__(self,axis=0,direction=-1):
        self.axis=axis
        self.direction=direction
        self.spec=None
        self.periods=deque(maxlen=12)
        self.dx=0
        self.dy=0
        self.prev=set()
        self.rates=deque(maxlen=18)
        self.last=-1
        self.missing=0
        self.frame=None
        self.bounds=None
        self.own=None
        self.cells=set()
        self.motion=None
    def observe(self,jpeg,t):
        parts=solids(jpeg,self.spec)
        own=None
        if self.spec is None:
            own=seed(parts)
            if own:self.spec=own
        else:
            x,y,w,h,col=self.spec
            matching=[p for p in parts if hue(col,p[4])<12 and abs(p[2]-w)<=max(2,.23*w) and abs(p[3]-h)<=max(2,.23*h)]
            if len(matching)==1:own=matching[0]
        self.own=None
        self.motion=None
        if own is None:
            self.missing+=1
            self.prev=set()
            return
        self.missing=0
        x,y,w,h,col=self.spec
        on=[p for p in parts if (p==own or hue(col,p[4])>=12) and abs(p[3]-h)<max(3,.29*h) and p[2]>=.63*w]
        rows=sorted(set(int(p[1])for p in on))
        gap=pitch(rows,h)
        if gap:self.periods.append(gap)
        self.dx=w
        self.dy=Counter(self.periods).most_common(1)[0][0] if self.periods else h
        self.own=(round((own[0]-x)/self.dx),round((own[1]-y)/self.dy))
        blocks=set()
        for a,b,c,d,color in on:
            if hue(col,color)<12:continue
            u=(a-(c-w)/2-x)/self.dx
            row=(b-y)/self.dy
            if abs(row-round(row))>.24 or abs(u-round(u))>.41:continue
            for j in range(max(1,round(c/self.dx))):blocks.add((round(u)+j,round(row)))
        self.cells=blocks
        # A new round may put us beyond the previous observed extent
        # before any obstacles have appeared. Our own cell is reachable.
        if blocks or self.bounds is not None:
            loc=list(blocks)+[self.own]
            left,up=map(min,zip(*loc))
            right,down=map(max,zip(*loc))
            if self.bounds is None:self.bounds=[left,up,right,down]
            else:
                b=self.bounds
                self.bounds=[min(left,b[0]),min(up,b[1]),max(right,b[2]),max(down,b[3])]
        if t>self.last:
            ds=displacement(self.prev,blocks,self.axis,self.direction)
            if ds is not None and t-self.last<=12:
                self.motion=ds
                self.rates.append((ds,t-self.last))
        self.last=t
        self.prev=blocks
        return self.own
