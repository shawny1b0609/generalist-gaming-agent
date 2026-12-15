"""Small shared action vocabulary for moving visible objects. No game metadata or external state."""
import cv2,math,re,heapq
import numpy as np
from gga.protocol import Action
cv2.setNumThreads(1)
def jpeg(data):
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
def FrameState(pointer=None,button=None,keys=()):
    state=dict(keys=list(keys),buttons=[button] if button else [],duration_frames=1)
    if pointer is not None:state.update(x=int(pointer[0]),y=int(pointer[1]))
    return state
def commands(obs,states,**info):
    for t in states:
        if 'x' in t:
            assert 0<=t['x']<obs.info['width'] and 0<=t['y']<obs.info['height']
    return Action('sequence',dict(steps=states),meta=info)

class Choice:
    def __init__(self,*args):
        self.wait=0
        self.i=0
        self.missing=0
    def step(self,obs,tools):
        if self.wait:
            self.wait-=1
            return Action('skip',{})
        self.i+=1
        a=self.pull(obs,obs.info['controls'])
        if a.meta.get('search') or a.meta.get('advance'):
            self.missing+=1
        elif a.meta.get('track') or a.meta.get('drag'):
            self.missing=0
        if self.missing>28:return None
        return a

def technique(info):
    c=info.get('controls','').lower()
    g=info.get('description','').lower()
    if not re.search(r'\bdrag(?:ging)?\b',c):return
    if requested(c+' '+g) and not re.search('piles?|stock',c):return 'shape'
    if 'ball'in c+' '+g and re.search(r'\b(?:power|force|strength)\b',c) and 'aim'in c and 'release'in c:
        if re.search(r'\b(?:gravity|orbit|planets?|slingshot)\b',g):return
        return 'pull'
    if (re.search(r'pile|stock|draw',c)and re.search('suit|foundation',g)
            and re.search(r'\bace\b',g) and re.search(r'\bking\b',g)):
        return 'stack'

class Precision:
    def __init__(self,main):
        self.main=main
        self.last=-1
        self.tag=None
    def reset_game(self):
        self.last=-1
        self.tag=None
        if hasattr(self.main,'reset_game'):self.main.reset_game()
    def step(self,obs,tools):
        key=obs.info.get('description'),obs.info.get('controls')
        if self.tag!=key or obs.frame<=self.last:
            self.tag=key
            self.kind=technique(obs.info)
            self.program=None
            self.inactive=0
            self.next_try=0
            self.past={}
        self.last=obs.frame
        if self.kind and obs.frame>=self.next_try and self.inactive<4:
            try:
                if self.program is None:
                    self.program={'shape':Transfer,'stack':Cards,'pull':lambda:Travel('pull',None)}[self.kind]()
                reply=self.program.step(obs,tools)
                if reply is not None:
                    if self.kind=='shape':self.inactive=0
                    if self.kind=='pull' and reply.meta.get('drag'):
                        start=reply.meta['drag'][0]
                        self.past[start]=self.past.get(start,0)+1
                        if self.past[start]>15:
                            self.inactive=4
                            return self.main.step(obs,tools)
                    return Action(reply.tool,reply.params,meta={'skill':self.kind})
            except (IndexError,KeyError,ValueError,AssertionError,ArithmeticError,cv2.error,TypeError):
                self.program=None
            self.next_try=obs.frame+60
            self.inactive+=1
        return self.main.step(obs,tools)


def press(obs,key,**info):
    return commands(obs,[FrameState(keys=(key,)),FrameState()],**info)

def click(obs,p,**info):
    x,y=(max(0,min(int(v),obs.info[k]-1))for v,k in zip(p,('width','height')))
    return commands(obs,[FrameState(pointer=(x,y),button='left'),FrameState()],**info)

def table(im):
    small=cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    h,s,v=cv2.split(cv2.cvtColor(small,cv2.COLOR_BGR2HSV))
    fg=(s>=62)&(v>44)
    peak=np.argmax(np.bincount((h[fg]//7).ravel(),minlength=26))
    diff=np.abs(h.astype(np.int16)-int(peak*7+3))
    same=(np.minimum(diff,180-diff)<=11)&(s>60)&(v>28)
    objects=cv2.connectedComponentsWithStats(np.uint8(same))[2][1:]
    if not len(objects):return
    x,y,w,b,n=map(int,max(objects,key=lambda a:a[4]))
    if min(w,b)<60 or n<.17*w*b:return
    return (x*2,y*2,w*2,b*2),same[y:y+b,x:x+w]

def spots(mask,scale,fraction=.60):
    for x,y,w,h,n in cv2.connectedComponentsWithStats(np.uint8(mask))[2][1:]:
        if scale*.012<w<scale*.074 and .84<w/h<1.19 and fraction<n/(w*h)<.93:
            yield int(w),int(x+w//2),int(y+h//2)

def locate(im,area,diameter=None):
    (x,y,w,h),ground=area
    patch=im[y:y+h,x:x+w]
    _,s,v=cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
    size=max(3,int(round((diameter or max(w,h)/40)*.22))|1)
    mask=cv2.morphologyEx(np.uint8((s<56)&(v>91)),cv2.MORPH_OPEN,np.ones((size,size),'uint8'))
    light=list(spots(mask,max(h,w)))
    dark=list(spots(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<37,max(h,w),.29))
    if not dark or not light:return
    hole=max(dark)
    est=diameter or .66*hole[0]
    cand=[t for t in light if .76*est<=t[0]<=1.25*est]
    if not cand:return
    d,a,b=min(cand,key=lambda t:abs(t[0]-est))
    return (x+a,y+b),(x+hole[1],y+hole[2]),d

def path(area,src,dst,diameter):
    (x,y,w,h),table=area
    grid=np.uint8(table)
    u=lambda p:((p[0]-x)//2,(p[1]-y)//2)
    a,b=u(src),u(dst)
    radius=max(2,int(round(diameter/4)))
    cv2.circle(grid,a,radius+2,1,-1)
    cv2.circle(grid,b,2*radius+1,1,-1)
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    grid[[0,-1],:]=0;grid[:,[0,-1]]=0
    clearance=cv2.distanceTransform(grid,cv2.DIST_L2,5)
    pts=[a,b]
    # Corner candidates on the inside of the valid area, with room to land.
    for extra in (2.4,1.3):
        safe=np.uint8(clearance>=radius*extra)
        for contour in cv2.findContours(safe,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.arcLength(contour,True)<radius*5:continue
            for i,j in cv2.approxPolyDP(contour,radius*.60,True).reshape(-1,2):
                if len(pts)<106:pts.append((int(i),int(j)))
    pts=list(dict.fromkeys(pts))
    if len(pts)<2:return [dst]
    xy=np.asarray(pts,dtype=np.float32)
    dist=[float('inf')]*len(pts)
    queue=[(0.,0,[])]
    dist[0]=0.
    while queue:
        cost,i,hist=heapq.heappop(queue)
        if cost>dist[i]:continue
        if i==1:return [(pts[t][0]*2+x,pts[t][1]*2+y) for t in hist]
        length=np.linalg.norm(xy-xy[i],axis=1)
        select=np.where(np.array(dist)>cost+length+radius*6)[0]
        if not len(select):continue
        pos=np.linspace(xy[i],xy[select],1+int(length[select].max()/2)).round().astype(np.int32)
        m=clearance[pos[:,:,1],pos[:,:,0]]
        if i==0:m[np.linalg.norm(pos-xy[i],axis=2)<radius*1.2]=radius*1.1
        for k,j in enumerate(select):
            if m[:,k].min()<radius*.96:continue
            risk=np.maximum(radius*1.75-m[:,k],0).mean()/radius
            trial=cost+length[j]*(1+1.5*risk)+radius*6
            if trial<dist[j]:
                dist[j]=trial
                heapq.heappush(queue,(trial,j,hist+[int(j)]))
    return [dst]

def compact(area,src,dst,diameter):
    (x,y,w,h),table=area
    grid=np.uint8(table)
    u=lambda p:((p[0]-x)//2,(p[1]-y)//2)
    a,b=u(src),u(dst)
    radius=max(2,int(round(diameter/4)))
    cv2.circle(grid,a,radius+2,1,-1)
    cv2.circle(grid,b,2*radius+1,1,-1)
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    grid[[0,-1],:]=0;grid[:,[0,-1]]=0
    clearance=cv2.distanceTransform(grid,cv2.DIST_L2,5)
    pts=[a,b]
    # Corner candidates on the inside of the valid area, with room to land.
    for extra in (2.4,1.3):
        safe=np.uint8(clearance>=radius*extra)
        for contour in cv2.findContours(safe,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.arcLength(contour,True)<radius*5:continue
            for i,j in cv2.approxPolyDP(contour,radius*.60,True).reshape(-1,2):
                if len(pts)<106:pts.append((int(i),int(j)))
    # Interior landing points let one drag clear both edges of an obstacle.
    step=max(6*radius,int(max(grid.shape)/13))
    for row in range(step//2,grid.shape[0],step):
        for col in range(step//2,grid.shape[1],step):
            if clearance[row,col]>=radius*2.4:pts.append((col,row))
    pts=list(dict.fromkeys(pts))
    if len(pts)<2:return [dst]
    xy=np.asarray(pts,dtype=np.float32)
    dist=[float('inf')]*len(pts)
    queue=[(0.,0,[])]
    dist[0]=0.
    while queue:
        cost,i,hist=heapq.heappop(queue)
        if cost>dist[i]:continue
        if i==1:return [(pts[t][0]*2+x,pts[t][1]*2+y) for t in hist]
        length=np.linalg.norm(xy-xy[i],axis=1)
        select=np.where(np.array(dist)>cost+length+radius*28)[0]
        if not len(select):continue
        pos=np.linspace(xy[i],xy[select],1+int(length[select].max()/2)).round().astype(np.int32)
        m=clearance[pos[:,:,1],pos[:,:,0]]
        if i==0:m[np.linalg.norm(pos-xy[i],axis=2)<radius*1.2]=radius*1.1
        for k,j in enumerate(select):
            if m[:,k].min()<radius*.96:continue
            risk=np.maximum(radius*2.1-m[:,k],0).mean()/radius
            trial=cost+length[j]*(1+3.0*risk)+radius*28
            if trial<dist[j]:
                dist[j]=trial
                heapq.heappush(queue,(trial,j,hist+[int(j)]))
    return [dst]

def drag(obs,start,target,**meta):
    def limit(pt):
        return tuple(max(0,min(obs.info[k]-1,round(float(v))))for k,v in zip(('width','height'),pt))
    a,b=limit(start),limit(target)
    m=limit([(u+v)/2 for u,v in zip(a,b)])
    return commands(obs,[FrameState(pointer=a,button='left'),FrameState(pointer=m,button='left'),
                         FrameState(pointer=b,button='left'),FrameState(pointer=b)],drag=[a,b],**meta)

class Motion(Choice):
    def __init__(self,kind,url):
        super().__init__(kind,{})
        self.url=url;self.hold=None;self.dist=0;self.old=None;self.rate=3.8
        self.last_xy=None;self.keys=();self.visits={};self.started=False
    def pull(self,obs,c):
        if self.i==1:
            self.wait=2
            if 'space' in c.lower():return press(obs,'Space',begin=True)
            return click(obs,(obs.info['width']//2,obs.info['height']//2),begin=True)


class Travel(Motion):
    def pull(self,obs,c):
        if self.i==1:return super().pull(obs,c)
        im=jpeg(obs.image)
        field=table(im)
        points=field and locate(im,field,getattr(self,'diameter',None))
        if not points:
            self.blind=getattr(self,'blind',0)+1
            if self.blind>20 and re.search(r'\br restarts?',c,re.I):
                self.blind=0
                return press(obs,'r',retry=True)
            if self.i%4==0 and 'space'in c.lower():return press(obs,'Space',advance=True)
            return Action('skip',{},meta={'search':True})
        self.blind=0
        src,dst,d=points
        self.diameter=getattr(self,'diameter',d)
        if getattr(self,'goal',None)!=dst:
            self.hold=None;self.goal=dst;self.visits={}
        if self.last_xy is None or math.dist(self.last_xy,src)>1:
            self.last_xy=src
            return Action('skip',{},meta={'track':src})
        if self.hold:
            distance=math.dist(src,self.hold)
            actual=math.atan2(src[1]-self.hold[1],src[0]-self.hold[0])
            if distance>2 and math.cos(actual-self.heading)>.992:
                observed=distance/(self.dist*self.dist)
                if .1<observed*self.diameter<3:
                    hist=getattr(self,'estimates',[])
                    hist.append(observed)
                    self.estimates=hist[-10:]
            self.hold=None
        if math.dist(src,dst)<self.diameter*.5:
            if 'space'in c.lower():return press(obs,'Space',advance=True)
            return Action('skip',{})
        route=path(field,src,dst,self.diameter)
        if len(route)>4:
            option=compact(field,src,dst,self.diameter)
            if 1<len(option)<len(route):route=option
        target=dst if len(route)==1 else route[0]
        x,y=src
        zone=(x//7,y//7)
        m=self.visits.get(zone,0);self.visits[zone]=m+1
        theta=math.atan2(target[1]-y,target[0]-x)
        if target!=dst:theta+=(0,.09,-.12,.27,-.29)[m%5]
        want=math.dist(src,target)
        if target==dst:
            # Aim across the visible goal, with a little extra power for the last few ball widths.
            want+=self.diameter*max(.6,1.5-.08*want/self.diameter)
        elif m:want*=1.0+.06*((m%5)-2)
        import statistics
        history=getattr(self,'estimates',[])
        if history:
            scale=statistics.median(history)
            length=math.sqrt(want/scale)
        else:length=want/self.rate
        length=min(self.diameter*5.5,max(6,length))
        self.rate=want/length
        self.dist=math.hypot(round(length*math.cos(theta)),round(length*math.sin(theta)));self.hold=src;self.heading=theta;self.last_xy=None;self.wait=1
        return drag(obs,src,(x-length*math.cos(theta),y-length*math.sin(theta)),
                   aim=dst,waypoint=target,route=route,gain=self.rate)

def components(m):
    return [tuple(map(int,s))for s in cv2.connectedComponentsWithStats(np.uint8(m))[2][1:]]

def geometry(im):
    h,w=im.shape[:2]
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    rects=[(x,y,a,b)for x,y,a,b,n in components(g>177) if .025*w<a<.14*w and 1.18<b/a<1.65 and n>.43*a*b]
    for _,__,width,height in rects:
        row=sorted(set((x,y)for x,y,a,b in rects if abs(a-width)<width*.11 and abs(b-height)<height*.1))
        if len(row)<5:continue
        gaps=np.diff(sorted(set(x for x,y in row)))
        if not len(gaps):continue
        pitch=float(np.median(gaps))
        if not (width<=pitch<1.7*width):continue
        start=min(x for x,y in row)
        xs=[round(start+pitch*j)for j in range(round((max(x for x,y in row)-start)/pitch)+1)]
        if len(xs)!=7 or len(row)!=len(xs):continue
        first=min(y for x,y in row)
        above=sorted(int(y+(b-height)/2)for x,y,a,b,n in components(g>177)
                    if y+height<=first and abs(a-width)<.1*width and abs(b-height)<.15*height)
        if len(above)<2:continue
        return xs,round(float(np.median(above))),first,width,height
    raise ValueError('missing two-level layout')

def symbol(pic):
    cell=cv2.resize(pic,(90,125),interpolation=cv2.INTER_AREA)
    # Paper is inferred from the visible border. Suit identity depends on shape and
    # relative saturation; the absolute hue is not used.
    ink=cell.min(2)<145
    corner=ink[20:41,:21].copy()
    count=int(corner.sum())
    if count<65:return None
    warm=int(np.median(np.ptp(cell[20:41,:21],axis=2)[corner])>55)
    if warm:suit='H' if corner[:4].sum()>.21*count else 'D'
    else:suit='C'if count>=220 else 'S'
    ink[:41,:21]=False
    ink[-41:,-21:]=False
    blobs=[r for r in components(ink)if r[-1]>count*.46]
    if not blobs:return None
    l,t,w,h,n=max(blobs,key=lambda p:p[4])
    if len(blobs)==1 and 37<=h<65:
        if w>=43:rank=12
        elif ink[t:t+h,l:l+w//2].sum(0).max()>.78*h:rank=13
        elif h<46:rank=1
        else:rank=11
    elif len(blobs)==1 and h<32:rank=1
    else:rank=min(10,max(2,round(float(ink.sum()/count))))
    return (rank,suit)

def observe(im,layout):
    xs,top,low,w,h=layout
    def face(x,y):
        if y+h>im.shape[0]:return
        # A drawn card may sit a few pixels away from the printed outline.
        # Fit the light card before counting symbols, excluding any dark border.
        pad=max(2,round(w*.04))
        window=im[y-pad:y+h+pad,x-pad:x+w+pad]
        rects=[(l,t,a,b)for l,t,a,b,count in components(cv2.cvtColor(window,cv2.COLOR_BGR2GRAY)>184)
               if abs(w-a)<=pad and abs(h-b)<=pad and count>.44*h*w]
        if rects:
            l,t,a,b=rects[0]
            pic=window[t:t+b,l:l+a]
        else:pic=im[y:y+h,x:x+w]
        if (pic.min(2)>180).mean()<.48:return
        return symbol(pic)
    tableau=[]
    for x in xs:
        band=im[low:low+round(h*3.5),x+1:x+w-1]
        white=(cv2.cvtColor(band,cv2.COLOR_BGR2GRAY)>184).mean(axis=1)
        mask=white>.28
        line=np.flatnonzero(mask)
        if not len(line):
            tableau.append((None,0,(),low))
            continue
        # A thin outline between overlapped cards separates runs of light paper.
        runs=[s for s in np.split(line,np.flatnonzero(np.diff(line)>1)+1) if len(s)>h*.09]
        if not runs:
            tableau.append((None,0,(),low))
            continue
        pts=tuple(int(s[0])+low for s in runs)
        last=low+int(runs[-1][-1])+1-h
        pts=tuple(y for y in pts if y<last-int(.09*h))+(last,)
        visible=face(x,last) if last>=low-2 else None
        tableau.append((visible,max(0,round((pts[0]-low)/(h*.18))),pts,last))
    return face(xs[1],top),[face(x,top)for x in xs[-4:]],tableau

def allowed(src,dst):
    rank,suit=src
    if dst is None:return rank==13
    return rank+1==dst[0] and (suit in 'HD')!=(dst[1]in 'HD')

class Cards:
    def __init__(self):
        self.layout=None
        self.tried=set()
        self.draws=0
        self.last_gain=-1
        self.next=0
        self.old=None
        self.recycle=0
        self.hands=0
    def step(self,obs,tools):
        if obs.frame<self.next:return Action('skip',{})
        self.next=obs.frame+8
        im=jpeg(obs.image)
        if self.layout is None:self.layout=geometry(im)
        xs,high,low,w,h=self.layout
        stock=(xs[0]+w//2,high+h//2)
        waste,bases,cols=observe(im,self.layout)
        tops=tuple(s[0]for s in cols)
        sizes=tuple(s[1]for s in cols)
        targets=[(x+w//2,high+h//2)for x in xs[-4:]]
        signature=tuple(bases),tops,sizes
        gain=sum(c[0]for c in bases if c)
        if self.old!=signature:
            if self.last_gain<gain or (self.old and sum(self.old[2])>sum(sizes)):
                self.draws=0
                self.tried.clear()
            self.old=signature
        self.last_gain=gain
        moves=[]
        def add(weight,card,src,dst,tag):
            key=(signature,card,src,dst)
            if key not in self.tried:moves.append((weight,key,card,src,dst,tag))
        for i,card in enumerate(tops+(waste,)):
            if not card:continue
            rank,suit=card
            src=(xs[1]+w//2,high+h//2) if i==len(cols) else (xs[i]+w//2,cols[i][3]+h//2)
            for j,dst in enumerate(bases):
                if (rank==1 and not dst)or (dst and rank==dst[0]+1 and suit==dst[1]):
                    add(110-rank,card,src,targets[j],'store')
            if i==len(cols):
                for j,dst in enumerate(tops):
                    if allowed(card,dst):
                        add(35,card,src,(xs[j]+w//2,cols[j][3]+h//2),'place')
                continue
            _,backs,slots,last=cols[i]
            for distance,y in enumerate(reversed(slots)):
                if rank+distance>13:continue
                color=suit if distance%2==0 else ('C'if suit in 'HD'else'H')
                for j,dst in enumerate(tops):
                    if i==j or not allowed((rank+distance,color),dst):continue
                    exposes=distance==len(slots)-1
                    if not dst and exposes and not backs:continue
                    weight=(64+backs if backs else 30) if exposes else 6
                    pos=(xs[i]+w//2,y+min(h//2,round(.085*h))) if distance else src
                    add(weight,card,pos,(xs[j]+w//2,cols[j][3]+h//2),'expose'if exposes else 'transfer')
        meta=dict(top=tops,bases=bases,waste=waste,hidden=sizes,piles=[len(r[2])for r in cols],seen=gain)
        if moves:
            best=max(moves,key=lambda z:z[0])
            weight,key,card,src,dst,reason=best
            if weight>=30 or self.draws>23:
                self.tried.add(key)
                return drag(obs,src,dst,why=reason,**meta)
        self.draws+=1
        if self.draws>34:
            key=re.search(r'\b([A-Z])\s+to\s+(?:deal|reset|restart)',obs.info['controls'])
            if key:
                self.hands+=1;self.draws=0;self.tried.clear();self.old=None
                self.next=obs.frame+16
                return press(obs,key[1].lower(),why='deal',**meta)
        return click(obs,stock,why='draw',**meta)

def requested(text):
    text=text.lower()
    return 'drag' in text and bool(re.search('same|match|correspond',text)) and bool(re.search('shape|outline|hole|shadow',text))

def pieces(image):
    im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
    h,w=im.shape[:2]
    scale=max(1.,w/800.)
    view=cv2.resize(im,(round(w/scale),round(h/scale)),interpolation=cv2.INTER_AREA)
    kernel=np.ones((5,5),np.uint8)
    spread=(cv2.dilate(view,kernel)-cv2.erode(view,kernel)).max(2)
    n,lab,boxes,centres=cv2.connectedComponentsWithStats(np.uint8(spread<16))
    parts=[]
    for i in sorted(range(1,n),key=lambda i:-boxes[i,4]):
        x,y,u,v,area=map(int,boxes[i])
        if area<.00065*spread.size or len(parts)>=36:break
        if min(u,v)<9 or area>.32*spread.size or area<.12*u*v:continue
        shape=(lab[y:y+v,x:x+u]==i).astype(np.uint8)
        color=cv2.mean(view[y:y+v,x:x+u],mask=shape)[:3]
        mask=cv2.resize(shape,(48,48),interpolation=cv2.INTER_NEAREST)
        parts.append((mask,np.array([x,y]),np.array([u,v]),max(color)-min(color),float(np.mean(color))))
    return scale,parts

def pairings(image):
    scale,parts=pieces(image)
    choices=[]
    for a,x,sz,c,shade in parts:
        for b,y,other,d,base in parts:
            # Match neutral and nearly grey pieces by relative colour or brightness.
            if not (d<=min(32,c*.56) and c-d>=3 or (abs(c-d)<3 and shade-base>12)):continue
            if np.max(abs(sz-other)/np.maximum(sz,other))>.28:continue
            common=a&b
            match=common.sum()/max(1,(a|b).sum())
            if match<.73:continue
            # Move a point well inside the two objects by their shared translation.
            distance=cv2.distanceTransform(np.pad(common,1),cv2.DIST_L2,3)[1:-1,1:-1]
            anchor=(np.array(cv2.minMaxLoc(distance)[3])+.5)/48
            point=lambda p:tuple(map(int,np.rint(p*scale)))
            start=point(x+sz*anchor)
            end=point(y+other*anchor)
            cost=float(match-.2*np.mean(abs(sz-other)/np.maximum(sz,other)))
            choices.append((cost,start,end))
    return sorted(choices,reverse=True)

class Transfer:
    def __init__(self):
        self.until=0
        self.sent={}
    def step(self,obs,tools):
        if obs.frame<self.until:return Action('skip',{},meta={'skill':'align_outline'})
        matches=pairings(obs.image)
        if not matches:return None
        def key(m):return tuple(x//20 for p in m[1:] for x in p)
        match=min(matches,key=lambda m:self.sent.get(key(m),0))
        _,src,dst=match
        n=self.sent.get(key(match),0)
        self.sent[key(match)]=n+1
        frames=(4,6,2,9)[n%4]
        places=[tuple(round(a+(b-a)*t/frames)for a,b in zip(src,dst))for t in range(frames+1)]
        states=[FrameState(pointer=src)]+[FrameState(pointer=p,button='left')for p in places]+[FrameState(pointer=dst)]
        self.until=obs.frame+len(states)
        return commands(obs,states,skill='align_outline',src=src,dst=dst,pairs=len(matches),attempt=n)
