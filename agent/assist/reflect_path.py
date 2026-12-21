"""Recover a switch graph from a visible orthogonal beam, two terminals
and parallel diagonal features. Read the emitted direction from the beam
beside its endpoint. The planner itself has no concept of mirrors."""
import math,cv2,numpy as np
from .switch_network import route,changes
def bands(pic):
 b,g,r=cv2.split(pic)
 return cv2.subtract(cv2.max(b,cv2.max(g,r)),cv2.min(b,cv2.min(g,r)))
def forms(pic):
 h,w=pic.shape[:2]
 d=bands(pic)
 k=int(.013*h)|1
 mask=(d>82).astype('uint8')
 circles=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
 circles=cv2.morphologyEx(circles,cv2.MORPH_CLOSE,np.ones((k,k),'uint8'))
 dots=[]
 for x,y,u,v,S in cv2.connectedComponentsWithStats(circles)[2][1:]:
    if min(u,v)<.022*h or max(u,v)>.105*h or min(u/v,v/u)<.64:continue
    dots.append([int(x+u*.5),int(y+v*.5),int(u),int(v)])
 ways=[]
 for z0 in [1,-1]:
    z=np.eye(k+4,dtype=np.uint8)[::z0]
    seg=cv2.morphologyEx(mask,cv2.MORPH_OPEN,z)
    seg=cv2.morphologyEx(seg,cv2.MORPH_CLOSE,np.ones((k*2,k*2),'uint8'))
    for x,y,u,v,S in cv2.connectedComponentsWithStats(seg)[2][1:]:
        if min(u,v)<.038*h or max(u,v)>.13*h or min(u/v,v/u)<.7:continue
        ways.append((int(x+u/2),int(y+v/2),int(u),int(v),z0))
 return dots,ways

def infer(pic):
    terminals,raw=forms(pic)
    if len(terminals)!=2:return
    mirrors=[q for q in raw if all(math.dist(q[:2],p[:2])>.81*max(p[2:])for p in terminals)]
    if not 1<=len(mirrors)<=22:return
    r=float(np.median([p[2]for p in mirrors]))
    if any(not .68*r<k[2]<1.42*r for k in mirrors):return
    if any(math.dist(t[:2],s[:2])<.82*r for i,t in enumerate(mirrors) for s in mirrors[:i]):return
    echoes=[]
    h,w=pic.shape[:2]
    directions=((1,0),(0,1),(-1,0),(0,-1))
    # The ray and its emitter have related colour relative to grey.
    for j,(x,y,u,v) in enumerate(terminals):
        z=min(u,v)//3
        tone=pic[y-z:y+z,x-z:x+z].mean((0,1))
        tone-=tone.mean()
        tone/=max(1.,np.linalg.norm(tone))
        for heading,(i,k) in enumerate(directions):
            across=np.arange(-round(.075*r),round(.075*r)+1)
            along=np.arange(int(.57*u),int(max(.93*r,.89*u)))[:,None]
            xs=np.clip(x+i*along+k*across,0,w-1)
            ys=np.clip(y+k*along+i*across,0,h-1)
            response=pic[ys,xs]@tone
            strength=float(np.median(np.max(response,axis=1)))
            echoes.append((strength,j,heading))
    echoes.sort(reverse=True)
    best,j,first=echoes[0]
    if best<21 or best-echoes[1][0]<8:return
    start=terminals[j][:2]
    end=terminals[1-j][:2]
    goal=len(mirrors)
    positions=[p[:2]for p in mirrors]+[end,start]
    gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    def seek(src,heading):
        dx,dy=directions[heading];x,y=positions[src]
        points=[]
        for i,(a,b) in enumerate(positions):
            if i==src:continue
            gap=(a-x)*dx+(b-y)*dy
            if gap<.6*r or abs((a-x)*dy-(b-y)*dx)>.22*r:continue
            points.append((gap,i))
        if not points:return
        distance,t=min(points)
        if t==goal+1:return
        s=np.arange(round(.60*r),round(distance-.58*r))
        if len(s)>r*.7:
            # A dark solid barrier in the ray path breaks the connection.
            tone=gray[y+dy*s,x+dx*s].astype(float)
            if np.count_nonzero(tone<np.percentile(tone,88)*.58)>.43*r:return
        return t,heading
    settings=[q[-1] for q in mirrors]
    links={}
    for i in range(len(mirrors)):
        for j,(dx,dy) in enumerate(directions):
            links[i,j]={v:seek(i,directions.index((dy*v,dx*v)))for v in (-1,1)}
    seq=route(links,settings,seek(goal+1,first),goal)
    if seq is None:return
    edits=changes(seq,settings)
    return dict(start=start,end=end,heading=first,positions=positions[:goal],states=settings,path=seq,edit=edits,
                click=positions[edits[0]] if edits else None,confidence=round(best-echoes[1][0],2))
