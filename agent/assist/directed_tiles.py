"""Predict an indicated one-cell displacement, including a pushed neighbor.

This assumes nothing about the number, coordinates or arrangement of pieces.
The next click depends on the new observed state.
"""
import re,time
import numpy as np
import cv2
from .cell_lattice import outlines
from .cell_actions import wait,click,view

DELTA=((0,-1),(1,0),(0,1),(-1,0))
def eligible(info):
    goal=info['description'].lower()
    keys=info['controls'].lower()
    return (re.search(r'\b(?:click|tap|press)\w*\b',keys) and re.search(r'\b(?:tiles?|squares?|blocks?|pieces?)\b',keys)
            and 'arrow'in goal and re.search(r'\bpush\w*\b',goal) and re.search(r'\b(?:holes?|pits?|gaps?)\b',goal))

def symbol(patch):
    # An arrowhead has its tip at one extreme and both wings at the other.
    p=cv2.resize(patch,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)
    base=np.median(p.reshape(-1,3),axis=0)
    mask=np.max(abs(p-base),axis=2)>36
    if mask.mean()<.033:return -1
    if mask[11:37,11:37].mean()<.05 and .09<mask.mean()<.44:
        # Solid center with a border. Do not reinterpret its border as a tip.
        return -3
    y,x=np.where(mask)
    xx=x-x.mean();yy=y-y.mean()
    def fit(u,v):
        spread=abs(u);spread-=spread.mean()
        return float((v@spread)/max(1.,np.linalg.norm(spread)*np.linalg.norm(v)))
    a=fit(xx,yy);b=fit(yy,xx)
    values=(a,-b,-a,b)
    if max(values)<.48 or min(np.ptp(x),np.ptp(y))<10:return
    return int(np.argmax(values))

def quantize(points,size):
    # Candidate pitch from observed separation, allowing missing rows.
    a=np.array(points,dtype=float)
    distances=abs(a[:,None]-a[None,:]).ravel()
    deltas=distances[distances>size*.7]
    if len(deltas)<2:return
    best=None
    for pitch in np.linspace(.99*size,1.56*size,83):
        m=np.rint(deltas/pitch)
        err=abs(deltas/pitch-m)
        cost=float(np.quantile(err,.82)+.16*err.max()+.045*abs(pitch/size-1.15))
        if best is None or cost<best[0]:best=cost,pitch
    if best[0]>.23:return
    pitch=best[1]
    arr=np.rint((a-a.min(0))/pitch).astype(int)
    bias=np.median(a-pitch*arr,axis=0)
    if np.max(abs(bias+pitch*arr-a))>.19*pitch:return
    return [tuple(map(int,row))for row in arr]

def parse(pic):
    outlines1=outlines(pic,16)
    side=min(pic.shape[:2])
    group=[]
    for x,y,w in sorted(outlines1,key=lambda c:-c[2]):
        if not .035*side<w<.26*side:continue
        if any(abs(x-a)<.41*w and abs(y-b)<.41*w for a,b,c in group):continue
        group.append((x,y,w))
        if len(group)>78:return
    if not group:return
    for scale in sorted({round(w/side,2)*side for x,y,w in group},reverse=True):
        cells=[(x,y,w) for x,y,w in group if .78*scale<w<1.18*scale]
        if not 2<=len(cells)<=30:continue
        p=quantize([(x,y)for x,y,w in cells],float(np.median([c[2] for c in cells])))
        if not p or len(set(p))!=len(p):continue
        dest=set();objects={};locations={};reliable=True
        for (x,y,w),pos in zip(cells,p):
            rad=int(w*.391);u,v=int(x),int(y)
            region=pic[v-rad:v+rad,u-rad:u+rad]
            if not region.size:reliable=False;break
            tone=np.median(region.reshape(-1,3),axis=0)
            if tone.max()<56 and np.mean(region)<59:dest.add(pos)
            else:
                mark=symbol(region)
                # Keep an unknown glyph separate from a known blank tile.
                # The first interaction will test its predicted effect.
                if mark is None:mark=-2
                objects[pos]=mark
                locations[pos]=(u,v)
        if not reliable or (not dest and -3 not in objects.values()) or not objects or all(k==-1 for k in objects.values()):continue
        return locations,objects,dest

def push(board,ends,loc,clear=False):
    k=board.get(loc,-1)
    if k==-2 and clear:return {p:v for p,v in board.items()if p!=loc}
    if k<0:return
    a,b=DELTA[k]
    out=board.copy()
    item=out.pop(loc)
    x,y=loc
    while True:
        x+=a;y+=b
        dest=(x,y)
        if dest in ends:break
        prev=out.get(dest)
        out[dest]=item
        if prev is None:break
        item=prev
    return out

def frozen(board):
    return tuple(sorted(board.items()))

def transition(state,goals,tile,clear):
    if state.get(tile)==-3:
        return {q:v for q,v in state.items()if q!=tile},goals|{tile}
    return push(state,goals,tile,clear),goals

def search(board,ends,limit=175000,seconds=.047,clear=False):
    """Each turn can remove at most one object, a lower bound on time to finish."""
    from heapq import heappush,heappop
    points=list(board)+list(ends)
    xmin,ymin=map(min,zip(*points));xmax,ymax=map(max,zip(*points))
    def identity(b,e):return frozen(b),frozenset(e)
    start=time.monotonic()
    seen={identity(board,ends):0}
    queue=[(len(board),len(board),0,board,ends,[])]
    serial=0
    while queue and len(seen)<limit:
        if time.monotonic()-start>seconds:
            yield None
            start=time.monotonic()
        _,_,_,state,sinks,history=heappop(queue)
        if seen.get(identity(state,sinks))!=len(history):continue
        for x,k in state.items():
            if k<0 and k!=-3 and not (k==-2 and clear):continue
            after,goals=transition(state,sinks,x,clear)
            cost=len(history)+1
            if not after:
                yield history+[(x,k)]
                return
            if not goals and -3 not in after.values():continue
            if any(not (xmin-1<=u<=xmax+1 and ymin-1<=v<=ymax+1) for u,v in after):continue
            key=identity(after,goals)
            if key in seen and seen[key]<=cost:continue
            seen[key]=cost;serial+=1
            heappush(queue,(cost+len(after),len(after),serial,after,goals,history+[(x,k)]))

def solve(board,ends,limit=195000,seconds=.047):
    return next((p for p in search(board,ends,limit,seconds)if p),None)

def same_layout(expected,goal,seen,sinks):
    if len(sinks)!=len(goal) or len(expected)!=len(seen):return False
    x,y=min(goal or expected);a,b=min(sinks or seen)
    def at(q):return q[0]-x+a,q[1]-y+b
    return {at(p)for p in goal}==sinks and {at(p):k for p,k in expected.items()}==seen

def start_drag(o,text):
    from gga.protocol import Action
    m=re.search(r'\b(?:swipe|drag|slide)(?:\s+to\s+the)?\s+(left|right|up|down)\s+(?:to\s+(?:begin|play|start|continue)|for (?:the )?first (?:stage|round|puzzle|level))\b',text,re.I)
    if not m:return
    x,y=DELTA[['up','right','down','left'].index(m[1].lower())]
    w=o.info['width'];h=o.info['height'];s=.22*min(w,h)
    steps=[]
    for i in range(-4,5):
        u,v=int(.5*w+x*i*s/4),int(.5*h+y*i*s/4)
        steps.append(dict(x=u,y=v,keys=[],buttons=[]if i==-4 else ['left'],duration_frames=1))
    steps.append(dict(x=u,y=v,keys=[],buttons=[],duration_frames=2))
    return Action('sequence',dict(steps=steps),meta=dict(skill='swipe_label'))

class Press:
    def __init__(self,path):
        self.first=None
        self.path=path;self.ocr=None
        self.attempts=0;self.next_scan=-1
        self.last=None;self.t=None;self.pending=None
        self.waiting=0;self.same=0
        self.good=self.sent=self.solved=0
        self.bad=0
        self.calculating=None
        self.rest=[]
        self.skipped=0
        self.clear=None;self.sampling=False;self.opened=None;self.opening=False
    def prompt(self,o,img):
        if self.ocr is None:
            from .screen_text import ScreenText
            self.ocr=ScreenText(self.path,0,1)
        for row in self.ocr.scan(img,1024,15):
            act=start_drag(o,row['text'])
            if act is not None:return act
    def step(self,o):
        if self.first is None:self.first=o.frame
        if self.t is not None and o.frame-self.t<12:return wait('push_delay')
        pic=view(o)
        state=parse(pic)
        if state is None:
            if self.sent==0 and o.frame>=self.next_scan and self.attempts<3:
                self.attempts+=1
                self.next_scan=o.frame+42
                a=self.prompt(o,pic)
                if a is not None:self.t=o.frame;return a
            self.waiting+=1;self.same=0
            if self.waiting>42:return
            return wait('push_view')
        self.waiting=0
        centers,units,ends=state
        check=(frozen(units),frozenset(ends),tuple(sorted((round(x/14),round(y/14))for x,y in centers.values())))
        self.same=self.same+1 if check==self.last else 1
        self.last=check
        if self.same<2:return wait('steady_board')
        if self.pending is not None:
            before,predicted,goals,was=self.pending
            if predicted and same_layout(predicted,goals,units,ends):
                self.good+=1
                if self.sampling:self.clear=True
                if self.opening:self.opened=True
                x,y=min(goals or predicted);u,v=min(ends or units)
                self.rest=[((a-x+u,b-y+v),k)for (a,b),k in self.rest]
            elif not predicted and not same_layout(before,was,units,ends):
                self.solved+=1;self.rest=[]
            elif o.frame-self.t<36:return wait('check_push')
            else:
                self.bad+=1;self.rest=[]
                if self.sampling:self.clear=False
                if self.opening:self.opened=False;return
                if self.bad>2:return
            self.pending=None;self.sampling=False
        if self.same>100:return
        if self.rest and units.get(self.rest[0][0])!=self.rest[0][1]:self.rest=[]
        path=self.rest
        if not path:
            if self.calculating is None or self.calculating[0]!=check:
                self.calculating=check,search(units,ends,clear=self.clear is True)
            path=next(self.calculating[1],False)
            if path is False:
                # Probe only if treating a distinct symbol as directly
                # removable makes the remainder of the board solvable.
                if self.clear is not None:return
                for tile,k in units.items():
                    if k!=-2:continue
                    trial=push(units,ends,tile,True)
                    suffix=next(search(trial,ends,seconds=.03,clear=True),None)
                    if suffix:
                        self.sampling=True;path=[(tile,k)]+suffix;break
                if not path:return
            if not path:
                self.skipped+=1
                return wait('planning_click',pauses=self.skipped)
            self.calculating=None
        i=path[0][0]
        self.rest=path[1:]
        self.opening=units[i]==-3
        predicted,goals=transition(units,ends,i,self.sampling or self.clear is True)
        self.pending=units,predicted,goals,ends
        self.t=o.frame;self.sent+=1
        return click(o,centers[i],'push',expected=len(path),confirmed=self.good,
                     decisions=self.sent,changed=self.solved,misses=self.bad,testing=self.sampling,clear=self.clear,
                     probing=self.opening and self.opened is None,opened=self.opened)
