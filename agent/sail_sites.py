"""Screen-only choices. The list of allowed actions comes from description and controls."""
import re,math
from collections import Counter,defaultdict
import cv2,numpy as np
from gga.protocol import Action

def mode(info):
    c=info['controls'].lower()
    d=info['description'].lower()
    if not re.search(r'\b(click|tap|mouse)\b',c):return
    if re.search('color|colour|swatch',c) and re.search('connected|absorb|spread|fill',d+' '+c):return 'grow'
    if re.search(r'rotat|flip .*(?:tile|panel)',c) and re.search('route|connect|turn|path|reflect|mirrors?',d):return 'turn'
    if re.search(r'zone|spot|area|region',c) and re.search('aim|defend|kick',c):return 'zone'

def image(obs):
    return cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)

def action(x,y,**note):
    steps=[dict(x=int(x),y=int(y),keys=[],buttons=b,duration_frames=d) for b,d in ((['left'],1),([],3))]
    return Action('sequence',{'steps':steps},meta=dict(skill='sites',site=[int(x),int(y)],**note))

def chroma(im):
    b,g,r=cv2.split(im)
    return cv2.subtract(cv2.max(cv2.max(r,b),g),cv2.min(cv2.min(r,b),g))

def boxes(mask):
    return cv2.connectedComponentsWithStats(np.uint8(mask))[2][1:].tolist()

def runs(lst,gap):
    groups=[]
    for x in sorted(lst):
        if groups and x-groups[-1][-1]<gap:groups[-1].append(x)
        else:groups.append([x])
    return [round(sum(g)/len(g)) for g in groups]

def detect_grid(im):
    found=[]
    for t in (69,112,149,36):
        geo=separate(im,t)
        if geo is not None:found.append(geo)
    if found:
        return max(found,key=lambda q:(len(q[0])*len(q[1]),len(q[2])))

def resample(im,geo):
    xs,ys,keys,centers=geo
    if ys[-1]>=im.shape[0] or xs[-1]>=im.shape[1]:return
    patch=im[np.ix_(ys,xs)].astype(np.float32)
    delta=((patch[:,:,None,:]-centers)**2).sum(-1)
    if (delta.min(2)<68**2).mean()<.93:return
    return keys,delta.argmin(-1).astype(np.uint8)

def separate(im,threshold):
    h,w=im.shape[:2]
    s=min(h,w)
    cs=[]
    for x,y,a,b,n in boxes(chroma(im)>threshold):
        if .014*s<a<.18*s and .75<a/b<1.28 and n>.61*a*b:
            cs.append((x+a//2,y+b//2,(a+b)/2))
    if len(cs)<12:return
    typical=Counter(round(a/3) for x,y,a in cs).most_common(1)[0][0]*3
    tiles=[(x,y) for x,y,r in cs if abs(r-typical)<typical*.25]
    xs,ys=([x for x in runs([q[i] for q in tiles],.45*typical)] for i in (0,1))
    if min(len(xs),len(ys))<4 or max(len(xs),len(ys))>36:return
    def regular(coords):
        series=[]
        for x in coords:
            if series and .75*typical<x-series[-1][-1]<1.68*typical:series[-1].append(x)
            else:series.append([x])
        return max(series,key=len)
    xs,ys=regular(xs),regular(ys)
    if min(len(xs),len(ys))<4:return
    palette=[(x,y)for x,y,r in cs if r>typical*.76 and
             (y>ys[-1]+typical or y<ys[0]-typical or x<xs[0]-typical or x>xs[-1]+typical)]
    if len(palette)<2:return
    lines=[]
    for i in (0,1):
        for pt in palette:
            line=sorted([p for p in palette if abs(p[i]-pt[i])<.33*typical])
            if 2<=len(line)<=12:lines.append(line)
    if not lines:return
    keys=max(lines,key=len)
    centers=np.array([im[y,x] for x,y in keys],dtype=np.float32)
    patch=im[np.ix_(ys,xs)].astype(np.float32)
    delta=((patch[:,:,None,:]-centers)**2).sum(-1)
    if (delta.min(2)<70**2).mean()<.96:return
    if min(np.linalg.norm(a-b) for i,a in enumerate(centers) for b in centers[:i])<22:return
    return xs,ys,keys,centers

def pivots(im):
    h,w=im.shape[:2]
    s=min(w,h)
    edge=cv2.Canny(cv2.GaussianBlur(im,(3,3),0),42,123)
    seg=cv2.HoughLinesP(edge,1,np.pi/180,threshold=max(12,int(.023*s)),minLineLength=.025*s,maxLineGap=.008*s)
    points=[]
    for x,y,u,v in ([] if seg is None else seg[:,0,:].tolist()):
        a,b=abs(x-u),abs(y-v)
        if not .028*s<=a<=.18*s or abs(a-b)>.16*a:continue
        pt=((x+u)//2,(y+v)//2)
        if not .09*h<pt[1]<h*.91:continue
        points.append((a,pt,(v-y)*(u-x)>0))
    found={}
    for size,pt,d in sorted(points,reverse=True):
        if size<max(points)[0]*.60:continue
        if any(math.dist(pt,o)<max(.053*s,size*.88) for o in found):continue
        found[pt]=d
    return sorted(found.items())

def opening(im):
    h,w=im.shape[:2]
    s=min(w,h)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(g,55,125)
    sides=cv2.morphologyEx(edge,cv2.MORPH_OPEN,np.ones((round(.093*s),1),np.uint8))
    uprights=[(x+a//2,y,b)for x,y,a,b,n in boxes(sides) if .105*s<b<.68*h and a<s*.04]
    choices=[]
    for x,y,b in uprights:
        for X,Y,B in uprights:
            if not 1.2*b<X-x<min(w*.86,b*4.7) or abs(b-B)+abs(y-Y)>.19*b:continue
            r=round(.023*s)
            support=edge[max(0,y-r):y+r,x:X].max(0).mean()/255
            if support>.62:choices.append((support*float(np.percentile(g[y:y+b,max(0,x-6):x+7],90))**2,x,y,X-x,b))
    if not choices:return
    return max(choices)[1:]

def sites(mode,im):
    if mode=='turn':return pivots(im)
    if mode=='zone':return opening(im)

def dialog(im):
    h,w=im.shape[:2]
    outline=cv2.Canny(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),27,67)
    possible=[]
    for c in cv2.findContours(outline,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv2.boundingRect(c)
        if not (.065*w<a<.36*w and .03*h<b<.14*h and 1.6<a/b<11 and .42*h<y<.88*h):continue
        if abs(x+a*.5-w*.5)>.22*w or cv2.contourArea(c)<a*b*.71:continue
        possible.append((-abs(float(im[y+b//2,x+a//5].mean())-float(im[y-6,x+a//5].mean()))+abs(x+a*.5-w*.5),y,x+a//2,y+b//2))
    if possible:return min(possible)[2:]

def route(board,origin,width=440):
    # All bits of a monochromatic component are gained together. Store only visible grid cells.
    h,w=board.shape
    if max(h,w)>40:return ()
    groups={}
    for i,c in enumerate(board.reshape(-1).tolist()):
        groups[c]=groups.get(c,0)|(1<<i)
    full=(1<<(h*w))-1
    left=full//((1<<w)-1)
    right=left<<(w-1)
    def edges(q):
        return ((q<<w)|(q>>w)|((q&~right)<<1)|((q&~left)>>1))&full&~q
    def absorb(s,component):
        while True:
            extra=edges(s)&component
            if not extra:return s
            s|=extra
    owned=absorb(1<<(origin[0]*w+origin[1]),groups[int(board[origin])])
    if owned==full:return ()
    ahead={owned:()}
    for turn in range(min(h*w,64)):
        candidates={}
        for q,path in ahead.items():
            front=edges(q)
            for c,bits in groups.items():
                start=front&bits
                if start:
                    add=absorb(start,bits&~q)
                    nxt=add|q
                    if nxt==full:return path+(c,)
                    if nxt not in candidates:candidates[nxt]=path+(c,)
        if not candidates:break
        def value(q):
            # A small isolated island of a new colour still costs a whole turn at the end.
            separate=sum(bool(group&~q) for group in groups.values())
            return 3*q.bit_count()+edges(q).bit_count()-6*separate
        ahead={q:candidates[q]for q in sorted(candidates,key=value,reverse=True)[:width]}
    return ()

class Local:
    def __init__(self,info,project):
        self.kind=mode(info)
        self.project=project
        self.ready=0
        self.i=0
        self.coords=[]
        self.geo=None
        self.extras=[]
        self.path=()
        self.expected=None
        self.expiry=0
        self.last=None
        self.static=0
        self.origin=(-1 if 'bottom' in info['description'].lower() else 0,-1 if 'right' in info['description'].lower() else 0)
    def step(self,obs):
        if not self.kind:return
        if obs.frame<self.ready:return Action('skip',{},meta={'skill':'settle'})
        im=image(obs)
        if self.kind=='grow':
            if self.geo is None:self.geo=detect_grid(im)
            choices=resample(im,self.geo) if self.geo else None
            if not choices:self.geo=None
        else:choices=sites(self.kind,im)
        self.ready=obs.frame+8
        if not choices:
            if self.kind!='grow':
                p=dialog(im)
                if p:
                    self.ready=obs.frame+16
                    return action(*p,reason='dialog')
            return
        if self.kind=='grow':
            ps,b=choices
            if self.expected is not None:
                if not np.array_equal(b,self.expected) and obs.frame<self.expiry:
                    self.ready=obs.frame+4
                    return Action('skip',{},meta={'skill':'settle','reason':'await projected change'})
                if not np.array_equal(b,self.expected):self.path=()
                self.expected=None
            state=b.tobytes()
            self.static=self.static+1 if self.last==state else 0
            self.last=state
            org=tuple(x%dim for x,dim in zip(self.origin,b.shape))
            if self.project and self.static<2:
                if not self.path:self.path=route(b,org)
                if not self.path and b.min()==b.max():return Action('skip',{},meta={'skill':'filled'})
                if self.path:k,self.path=self.path[0],self.path[1:]
                else:k=self.i%len(ps)
            else:k=self.i%len(ps)
            if self.project:
                self.expected=b.copy()
                cv2.floodFill(self.expected,None,(org[1],org[0]),int(k))
                self.expiry=obs.frame+48
            p=ps[k]
        elif self.kind=='turn':
            ps=[c[0]for c in choices]
            # Avoid replacing a set of switches because an animation occludes a switch for one frame.
            radius=.048*min(im.shape[:2])
            def near(p,pts):return any(math.dist(p,q)<radius for q in pts)
            if not self.coords or sum(near(p,ps) for p in self.coords)<len(self.coords)*.42:
                self.i=0
                self.coords=sorted(ps,key=lambda xy:(xy[1],xy[0]))
                self.extras=[]
            else:
                other=[p for p in ps if not near(p,self.coords)]
                for p in other:
                    if near(p,self.extras):self.coords.append(p)
                self.extras=other
            ps=self.coords
            if self.project:
                # A one-switch change per step covers binary settings before repeating.
                k=((self.i+1)&-(self.i+1)).bit_length()-1
                if k>=len(ps):k=len(ps)-1;self.i=-1
                p=self.coords[k]
            else:p=self.coords[self.i%len(ps)]
            self.ready=obs.frame+12
        else:
            x,y,w,h=choices
            corners=[(.14,.24),(.86,.24),(.19,.67),(.81,.67)]
            u,v=corners[self.i%4]if self.project else (.5,.5)
            p=(x+w*u,y+h*v)
            self.ready=obs.frame+16
        self.i+=1
        return action(*p,reason=self.kind,planned=self.project)
