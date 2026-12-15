"""Private fast visual relay for the shared model. No game identifiers or evaluator data."""
import re,math,cv2
import numpy as np
from gga.protocol import Action
cv2.setNumThreads(1)


"""Equal-tile compression from a square grid, modelling one new low tile per move."""
from functools import lru_cache

@lru_cache(maxsize=65536)
def squash(row):
    left=[v for v in row if v]
    final=[]
    while left:
        first=left.pop(0)
        if left and left[0]==first:
            left.pop(0);first+=1
        final.append(first)
    return tuple(final+[0]*(len(row)-len(final)))

def slide(board,k):
    vertical=k>1
    rev=k%2
    lines=tuple(zip(*board)) if vertical else board
    out=tuple(squash(row[::-1])[::-1] if rev else squash(row) for row in lines)
    return tuple(zip(*out)) if vertical else out

@lru_cache(maxsize=65536)
def quality(row):
    # Count useful space, runs of equal tiles and jumps that break the order along the row.
    filled=[v for v in row if v]
    up=down=0
    for a,b in zip(row,row[1:]):
        d=a**4-b**4
        if d>0:up+=d
        else:down-=d
    pairs=sum(a==b for a,b in zip(filled,filled[1:]))
    return 260*row.count(0)+410*pairs-43*min(up,down)-10*sum(v**3.5 for v in filled)

def assess(board):
    return sum(map(quality,board))+sum(map(quality,zip(*board)))

def expand(board):
    for y,row in enumerate(board):
        for x,v in enumerate(row):
            if not v:
                for tile,w in ((1,.9),(2,.1)):
                    yield board[:y]+(row[:x]+(tile,)+row[x+1:],)+board[y+1:],w

def choose(board,steps=1):
    @lru_cache(maxsize=18000)
    def value(c,depth):
        if depth==0:return assess(c)
        nodes=list(expand(c))
        if not nodes:return assess(c)
        total=0
        for child,w in nodes:
            best=-1.e8
            for direction in range(4):
                b=slide(child,direction)
                if b!=child:best=max(best,value(b,depth-1))
            total+=best*w
        return total*2/len(nodes)
    turns=[(value(b,steps),-k,b) for k in range(4) if (b:=slide(board,k))!=board]
    if not turns:return None
    _,neg,after=max(turns)
    return -neg,after


def grid(image,n):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    boxes=[cv2.boundingRect(c) for c in cv2.findContours(cv2.Canny(gray,10,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]]
    for x,y,w,h in sorted(boxes,key=lambda z:-z[2]):
        if min(w,h)<min(gray.shape)*.22 or abs(w-h)>min(w,h)*.04:continue
        cells=[(l+a*.5,t+b*.5)for l,t,a,b in boxes if x<=l<l+a<=x+w and y<=t<t+b<=y+h and .55<a*n/w<1.05 and .87<a/b<1.14]
        seen={(int((cx-x)*n/w),int((cy-y)*n/h))for cx,cy in cells}
        if len(seen)<n*n*.65:continue
        return [(round(x+w*(i+.5)/n),round(y+h*(j+.5)/n),round(min(w,h)*.30/n))for j in range(n)for i in range(n)]

def features(image,spots):
    small=np.array([cv2.resize(image[y-r:y+r,x-r:x+r],(16,16),interpolation=cv2.INTER_AREA)for x,y,r in spots],np.float32)
    color=np.median(small.reshape(len(small),-1,3),axis=1)
    ink=np.linalg.norm(small-color[:,None,None,:],axis=3)
    glyph=(ink>32).astype(np.float32)
    return color,glyph

class Merge:
    def __init__(self):
        self.spots=None
        self.original=None
        self.due=0
        self.after=None
        self.patterns={}
        self.miss=0
        self.n=0

class Settled(Merge):
    def read(self,im):
        colors,glyphs=features(im,self.spots)
        ranks=[]
        for i,(color,ink)in enumerate(zip(colors,glyphs)):
            if ink.sum()<=5:
                ranks.append(0)
                continue
            distances={rank:float(np.linalg.norm(color-c)+4*abs(ink-g).mean())
                       for rank,(c,g)in self.patterns.items()}
            expected=self.after[i] if self.after else 0
            k=min(distances,key=distances.get,default=None)
            if k is None or distances[k]>6:
                if expected and expected not in self.patterns:k=expected
                if not expected:k=1 if 1 not in self.patterns else 2
                if k not in self.patterns:self.patterns[k]=(color,ink)
            ranks.append(k)
        return tuple(tuple(ranks[i:i+self.n]) for i in range(0,len(ranks),self.n))

class Responsive(Settled):
    def __init__(self,depth=1):
        super().__init__()
        self.depth=depth
        self.disagreements=0

def swapped(rank):
    return 3-rank if rank in (1,2)else rank

def agrees(predicted,observed):
    return [(a,b)for a,b in zip(predicted,observed)if a!=b]in ([(0,1)],[(0,2)])

class Ordered(Responsive):
    def __init__(self):
        super().__init__(2)
        self.last=None
        self.committed=False
        self.changed=False
    def read(self,im):
        self.changed=False
        old=self.patterns.copy()
        board=super().read(im)
        if self.committed or self.last is None or self.after is None:return board
        if agrees(self.after,sum(board,())):
            if max(self.after)>=3:self.committed=True
            return board
        if 1 not in old or 2 not in old or max(old)>2:return board
        prev,direction=self.last
        alt=tuple(tuple(map(swapped,row))for row in prev)
        predicted=sum(slide(alt,direction),())
        cache=self.patterns
        self.patterns={swapped(k):v for k,v in old.items()}
        before=self.after
        self.after=predicted
        recheck=super().read(im)
        if agrees(predicted,sum(recheck,())):
            self.changed=self.committed=True
            return recheck
        self.after=before
        self.patterns=cache
        return board

def top_action(image):
    view=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_GRAYSCALE)
    h,w=view.shape
    contours,_=cv2.findContours(cv2.Canny(view,16,43),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in contours:
        x,y,a,b=cv2.boundingRect(c)
        if not (h*.022<b<h*.14 and a>w*.08 and 2.2<a/b<10 and abs((x+a/2)/w-.5)<.2):continue
        boxes.append((x+a/2,y+b/2,a,b))
    pairs=[]
    for x,y,a,b in boxes:
        for X,Y,A,B in boxes:
            if abs(X-x)<.04*a and .92<A/a<1.1 and .8<B/b<1.28 and .87<(Y-y)/b<1.8:
                pairs.append((y,x))
    if pairs:
        y,x=min(pairs)
        return round(x),round(y)

def read_scene(jpg):
    frame=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    h,w=frame.shape[:2]
    scale=384/min(h,w)
    if scale<.8 or scale>1.4:
        frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return frame

def compact(frame, all_points=False):
    h,w=frame.shape[:2]
    u=min(w,h)
    blur=cv2.boxFilter(frame,-1,(max(9,round(u*.065)|1),)*2)
    b,g,r=cv2.split(cv2.absdiff(frame,blur))
    delta=cv2.max(cv2.max(b,g),r)
    # Restore holes only smaller than a single pixel. Filled and outlined items remain distinguishable.
    mask=cv2.threshold(delta,48,255,cv2.THRESH_BINARY)[1]
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    labels,ids,boxes,centres=cv2.connectedComponentsWithStats(mask,connectivity=8)
    found=[]
    base,mid,top=cv2.split(frame)
    chroma=cv2.subtract(cv2.max(base,cv2.max(mid,top)),cv2.min(base,cv2.min(mid,top)))
    # A bright character touching a neutral label can be in the same component.
    # Locate thick local peaks of the color contrast without fixing a hue.
    colored=cv2.bitwise_and(mask,cv2.threshold(chroma,50,255,cv2.THRESH_BINARY)[1])
    _,dist,_,location=cv2.minMaxLoc(cv2.distanceTransform(colored,cv2.DIST_L2,3))
    if 2.6<=dist<.033*u:
        x,y=location
        found.append((dist**2*9,(x+.5)/w,(y+.5)/h,dist,0,0,0))
    for i in np.flatnonzero((boxes[:,4]>=(u*.009)**2)&(boxes[:,4]<(u*.10)**2)):
        if i==0:continue
        x,y,a,b,n=map(int,boxes[i])
        if min(a,b)<max(3,max(a,b)*.49) or max(a,b)>.14*u:continue
        cx,cy=centres[i]
        shape=np.s_[y:y+b,x:x+a]
        part=np.uint8(ids[shape]==i)
        dist=cv2.distanceTransform(cv2.copyMakeBorder(part,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,3)
        r=float(dist.max())
        strength=float(cv2.mean(delta[shape],mask=part)[0])
        ratio=min(a,b)/max(a,b)
        rank=r*r*ratio*(n/(a*b))**.5*math.sqrt(strength)
        found.append((rank,(cx+.5)/w,(cy+.5)/h,r,a,b,n))
    found.sort(reverse=True)
    if all_points:return found
    if not found:return None
    best=found[0]
    return (float(best[1]),float(best[2]))

def candidates(jpg):
    img=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
    h,w=img.shape[:2]
    scale=320/min(h,w)
    img=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    h,w=img.shape[:2]
    # A local contrast maximum can be white, dark or any other color.
    coarse=cv2.medianBlur(img,21)
    raw=cv2.absdiff(img,coarse).max(2)
    high=cv2.morphologyEx(np.uint8(raw>12),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,regions,boxes,centers=cv2.connectedComponentsWithStats(high)
    found=[]
    for k,((left,top,a,b,n),(cx,cy)) in enumerate(zip(boxes[1:],centers[1:]),1):
        if min(a,b)<5 or max(a,b)>48 or min(a,b)<.57*max(a,b) or n<22:continue
        if cx<.035*w or cx>.965*w or cy<.045*h or cy>.94*h:continue
        section=np.s_[top:top+b,left:left+a]
        rel=raw[section][regions[section]==k]
        strength=np.log1p(np.percentile(rel,86)*np.sqrt(n)*min(a/b,b/a))
        found.append((float(cx/w),float(cy/h),float(strength)))
    return sorted(found,key=lambda v:-v[2])[:48]

def select(points,center,w,h):
    x0,y0=center
    near=[(d,x,y)for x,y,m in points if (d:=((x-x0)*w)**2+((y-y0)*h)**2)>(.03*min(w,h))**2 and m>=points[0][2]-1.2]
    return min(near)[1:] if near else points[0][:2]

def steering(position,prior,point):
    # Remember the direction through held input only. At rest choose the axis with more room away from the focus.
    current=[k for k in 'swda'if k in prior]
    if not current:
        axis=int(abs(position[1]-point[1])>abs(position[0]-point[0]))
        current=[(('a','d'),('w','s'))[axis][int(position[axis]>=point[axis])]]
    for axis,k1,k2 in ((0,'a','d'),(1,'w','s')):
        if abs(position[axis]-.5)>.14:
            current=[k for k in current if k not in (k1,k2)]
            current.append(k1 if position[axis]>.5 else k2)
    return current

"""Two short visual control programs. Test the stated controls and the screen before taking over."""
def interpretation(info):
    goal=info.get('description','').lower()
    keys=info.get('controls','').lower()
    directions=bool(re.search(r'\b(?:wasd|arrow keys?|arrows)\b',keys))
    if not directions:return
    if (re.search(r'\b(?:same|identical|equal|matching)\b',goal) and re.search(r'\b(?:merg|combin)\w*',goal)
            and re.search(r'\b(?:slid|tilt|swipe)\w*',keys+' '+goal) and re.search(r'grids?|tiles?|squares?|numbers?|blocks?',goal)):
        return 'slide'
    if (re.search(r'\b(?:mouse|pointer|cursor)\b',keys) and re.search(r'aim|direct|point at',keys)
        and re.search(r'hold (?:the )?(?:left|primary)|hold (?:down )?(?:the )?(?:mouse|click)|auto.?fire',keys)
        and not re.search(r'platform|jump|side.scroll|drive|throttle',keys+' '+goal)):
        return 'pointer'

def screen(jpg):
    return cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)

class Sliding(Ordered):
    def __init__(self,info):
        super().__init__()
        self.info=info
        self.lost=0
        self.grid_n=None
        m=re.search(r'\b([3-6])\s*[x×]\s*\1\b',info['description'].lower())
        self.sizes=(int(m[1]),)if m else (3,4,5,6)
        self.keys=('ArrowLeft','ArrowRight','ArrowUp','ArrowDown')if 'arrow'in info['controls'].lower() else tuple('adws')
    def act(self,obs):
        if self.due==-1:self.due=obs.frame+8
        if obs.frame<self.due:return Action('skip',{})
        bgr=screen(obs.image)
        if not self.spots:
            views=[(n,g) for n in self.sizes if (g:=grid(bgr,n))]
            if len(views)!=1:return
            self.n,self.spots=views[0]
        memory=self.patterns.copy()
        b=self.read(bgr)
        flat=sum(b,())
        valid=any(flat)and (self.after is None or agrees(self.after,flat))
        move=choose(b,2 if flat.count(0)<=6 else 1) if valid else None
        if not move:
            self.patterns=memory
            self.lost+=1
            if self.lost<=3:return Action('skip',{})
            return
        self.lost=0
        k,new=move
        self.last=(b,k)
        self.after=sum(new,())
        self.due=-1
        return Action('sequence',dict(steps=[dict(keys=[self.keys[k]],buttons=[],duration_frames=1),
                                               dict(keys=[],buttons=[],duration_frames=3)]))
class Pointer:
    def __init__(self,info):
        self.text=info['controls'].lower()
        self.keys=tuple('swda') if 'wasd'in self.text else ('ArrowDown','ArrowUp','ArrowRight','ArrowLeft')
        self.open_after=0
        self.gaps=0
        self.confirmed=False
    def act(self,obs):
        if all(k in self.text for k in ['play','click','menu']):
            target=top_action(obs.image)
            if target:
                if obs.frame<self.open_after:return Action('skip',{})
                self.open_after=obs.frame+16
                x,y=target
                return Action('sequence',dict(steps=[dict(x=x,y=y,duration_frames=1,keys=[],buttons=b)for b in [['left'],[]]]))
        choices=candidates(obs.image)
        centre=compact(read_scene(obs.image))
        if centre is not None and choices:self.confirmed=True
        if not choices or not centre:
            self.gaps+=1
            if (not self.confirmed and obs.frame>=self.open_after) or self.gaps>12:return
            if not choices:return Action('skip',{})
            centre=(.5,.5)
        else:self.gaps=0
        width,height=obs.info['width'],obs.info['height']
        point=select(choices,centre,width,height)
        prior=[k for k,v in zip('swda',self.keys)if v in obs.held['keys']]
        keys=steering(centre,prior,point)
        actual=[self.keys['swda'.index(k)]for k in keys]
        return Action('sequence',dict(steps=[dict(x=int(point[0]*width),y=int(point[1]*height),buttons=['left'],keys=actual,duration_frames=1)for _ in range(4)]))
class Relay:
    def __init__(self,main):
        self.main=main
        self._clear()
    def _clear(self):
        self.frame=-1
        self.tag=None
        self.kind=None
        self.program=None
        self.next_check=0
        self.retries=0
    def reset_game(self):
        self._clear()
        if hasattr(self.main,'reset_game'):self.main.reset_game()
    def step(self,obs,tools):
        info=obs.info
        tag=info.get('controls'),info.get('description')
        if tag!=self.tag or obs.frame<=self.frame:
            self._clear()
            self.tag=tag
            self.kind=interpretation(info)
        self.frame=obs.frame
        if self.kind and (self.program or (self.frame>=self.next_check and self.retries<4)):
            try:
                if self.program is None:
                    self.program=Sliding(info)if self.kind=='slide'else Pointer(info)
                answer=self.program.act(obs)
                if answer is not None:
                    return Action(answer.tool,answer.params,meta=dict(skill=self.kind))
            except Exception as exc:
                print('visual helper unavailable',type(exc).__name__,flush=True)
                self.retries=4
            self.program=None
            self.next_check=self.frame+100
            self.retries+=1
        return self.main.step(obs,tools)
