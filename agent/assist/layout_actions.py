"""Match pieces to their destinations. A board is identified by its visible
geometry, matched silhouettes by their observed masks. Commit each slide only
after locating the gap and the cells. The VLM sees only the current tiles.
"""
import numpy as np,cv2,json,re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import isqrt
from PIL import Image
from .layout_geometry import applicable,requested,path,cells,pairings
from gga.protocol import Action
from .visual_assignment import identify

def task(info,book):
    if not (book and book.pointer and book.pointer_permission(1)):return
    brief=info['controls']+' '+info['description']
    if 1 in book.held_buttons and requested(brief):return 'align'
    if applicable(info) and re.search(r'\b(?:slid\w+|move\w*)\b',brief.lower()):return 'arrange'

def wait(mode):return Action('skip',{},meta=dict(skill='layout',mode=mode))
def go(point,duration,button):
    return dict(keys=[],buttons=['left'] if button else [],x=int(point[0]),y=int(point[1]),duration_frames=int(duration))

class Align:
    def __init__(self,stats):
        self.until=0
        self.sent={}
        self.misses=0
        self.stats=stats
    def step(self,obs):
        if obs.frame<self.until:return wait('pending')
        pairs=pairings(obs.image)
        if not pairs:
            self.misses+=1
            if self.misses>=6:return
            return wait('matching')
        self.misses=0
        def key(m):return tuple(x//20 for p in m[1:] for x in p)
        match=min(pairs,key=lambda m:self.sent.get(key(m),0))
        _,src,dst=match
        n=self.sent.get(key(match),0)
        if n>=6:return
        self.sent[key(match)]=n+1
        frames=(4,6,2,9)[n%4]
        points=[tuple(round(a+(b-a)*t/frames)for a,b in zip(src,dst))for t in range(frames+1)]
        states=[go(src,1,False)]+[go(p,1,True)for p in points]+[go(dst,1,False)]
        self.until=obs.frame+len(states)
        self.stats['drags']=self.stats.get('drags',0)+1
        return Action('sequence',dict(steps=states),meta=dict(skill='align',src=src,dst=dst,pairs=len(pairs),attempt=n))

def read_order(msg,n,occupied):
    cells=n*n
    for start in re.finditer(r'\[',str(msg)):
        try:q=json.JSONDecoder().raw_decode(msg[start.start():])[0]
        except Exception:continue
        if len(q)==n and all(isinstance(row,list)and len(row)==n for row in q):q=sum(q,[])
        if len(q)!=cells or any(type(x) is not int for x in q):continue
        if any((x==0)!=(k not in occupied)for k,x in enumerate(q)):continue
        if set(q)==set(range(cells)):return tuple(q)

def label(manager,im,layout,attempt):
    centres,occupied,r=layout
    n=isqrt(len(centres))
    crop=Image.new('RGB',(n*116,n*116),'#808080')
    for k,(x,y) in enumerate(centres):
        patch=cv2.cvtColor(im[y-r:y+r,x-r:x+r],cv2.COLOR_BGR2RGB)
        if attempt%2:
            mono=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
            mono=cv2.normalize(mono,None,0,255,cv2.NORM_MINMAX)
            patch=cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB)
        tile=Image.fromarray(patch).resize((111,111))
        crop.paste(tile,(k%n*116+2,k//n*116+2))
    prompt=(f'Read the {n} rows of {n} numbered tiles. Each number 1 through {n*n-1} occurs once. '
            f'The empty cell is number 0. Read left to right, row by row, top to bottom. '
            f'Return just one JSON list of {n*n} integers including 0. Do not solve or change the order.')
    msg=manager.generate('Transcribe visible numerals in their original order. Use a JSON array only.',
                         [crop],prompt,'',n*n*4+22,'objects')
    return read_order(msg,n,occupied)

def features(im,layout):
    centres,occupied,r=layout
    out=[]
    for x,y in centres:
        t=im[y-r:y+r,x-r:x+r]
        if t.shape[:2]!=(2*r,2*r):return
        p=cv2.resize(cv2.cvtColor(t,cv2.COLOR_BGR2GRAY),(24,24),interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append(p.ravel())
    return np.array(out)

class Arrange:
    def __init__(self,manager,stats,consistent=False):
        self.consistent=consistent
        self.manager=manager
        self.stats=stats
        self.grid=self.templates=None
        self.first=None
        self.target=self.last=None
        self.moves=deque()
        self.naming=None
        self.pool=None
        self.tries=self.errors=self.stale=self.next=0
    def done(self,reason):
        if self.pool:self.pool.shutdown(wait=False,cancel_futures=True)
        self.stats['end']=reason
    def step(self,obs):
        if obs.frame<self.next:return wait('moving')
        if self.first is None:self.first=obs.frame
        if self.templates is None and obs.frame-self.first>520:return self.done('not read')
        if self.naming is not None:
            if not self.naming.done():return wait('transcribing')
            try:values=self.naming.result()
            except Exception:values=None
            self.naming=None
            if values is not None:
                self.templates=self.original[np.argsort(values)]
                self.stats['read']=True
            elif self.tries>=3:return self.done('unclear')
        im=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if self.grid is None:self.grid=cells(im)
        if self.grid is None:
            self.errors+=1
            if self.errors>=14:return self.done('unobserved')
            return wait('locating')
        features_now=features(im,self.grid)
        if features_now is None:return self.done('outside')
        if self.templates is None:
            if not self.manager.ready():return wait('loading')
            if self.pool is None:self.pool=ThreadPoolExecutor(max_workers=1)
            self.original=features_now
            self.naming=self.pool.submit(label,self.manager,im,self.grid,self.tries)
            self.tries+=1
            self.stats['reads']=self.tries
            return wait('request')
        if len(features_now)!=len(self.templates):return self.done('new size')
        state=identify(features_now,self.templates)
        if self.consistent and state is not None:
            from .board_transition import reconcile
            stable=reconcile(features_now,self.templates,state,self.last,self.target)
            if state!=stable:
                self.stats['reconciled']=self.stats.get('reconciled',0)+1
                state=stable
        if state is None:
            self.grid=None
            self.errors+=1
            if self.errors>=14:return self.done('unstable')
            return wait('transition')
        self.errors=0
        if state==self.last and self.target:
            self.stale+=1
            if self.stale>=8:return self.done('unchanged')
            j=self.target.index(0)
        else:
            self.stale=0
            if state!=self.target or not self.moves:self.moves=deque(path(state))
            if not self.moves:
                if state!=tuple(range(1,len(state)))+(0,):return self.done('inconsistent')
                self.stats['ordered']=True
                return wait('ordered')
            j,self.target=self.moves.popleft()
        n=isqrt(len(state))
        gap=state.index(0)
        assert abs(j%n-gap%n)+abs(j//n-gap//n)==1
        self.last=state
        self.next=obs.frame+4
        self.stats['slides']=1+self.stats.get('slides',0)
        x,y=self.grid[0][j]
        return Action('click',dict(x=x,y=y),meta=dict(skill='arrange',tile=state[j],state=state,remaining=len(self.moves)))
