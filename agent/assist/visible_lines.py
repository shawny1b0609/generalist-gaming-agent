"""Infer a directed network with visible highlighted branches.
Use a named switch colour only when it was explicitly specified.
Match a moving piece to a terminal by relative colour within this board.
"""
import cv2,math,numpy as np
from .reflect_path import bands
from .switch_network import route,changes

def markers(img):
    h,w=img.shape[:2]
    # For an instruction which names the yellow switching controls.
    controls=cv2.inRange(cv2.cvtColor(img,cv2.COLOR_BGR2HSV),(16,128,124),(40,255,255))
    bright=(bands(img)>88).astype('uint8')*255
    k=round(.010*h)|1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    def group(mask):
        m=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,kernel)
        n,l,bb,pt=cv2.connectedComponentsWithStats(m)
        found=[]
        for i in range(1,n):
            x,y,a,b,count=map(int,bb[i])
            if not .00019*h*h<count<.006*h*h or min(a,b)<.014*h or min(a/b,b/a)<.38:continue
            col=img[y:y+b,x:x+a][(l[y:y+b,x:x+a]==i)&(mask[y:y+b,x:x+a]>0)]
            if len(col)<.00012*h*h:continue
            c=np.median(col,0)
            c-=c.mean()
            c/=max(1.,np.linalg.norm(c))
            found.append((int(round(pt[i,0])),int(round(pt[i,1])),a,b,count,c))
        return found
    yellow=group(controls)
    others=group(cv2.bitwise_and(bright,cv2.bitwise_not(controls)))
    # A highlighted switch, a moving piece and an outlet may all have
    # the same hue. Use silhouette and agreement with other outlets.
    anchors=[q for q in others if min(q[2:4])>.034*h and q[4]>.00120*h*h]
    nodes=[]
    for p in yellow:
        end=any(sum(abs(p[axis]-q[axis])<.02*h for q in anchors)>=2 for axis in (0,1))
        if end or min(p[2:4])<.027*h or p[4]<.00091*h*h:
            others.append(p)
        else:nodes.append(p)
    return nodes,others,controls

def topology(pic,nodes,others,lit):
    # At shallow intersections, the tracks can share pixels well past
    # the visible button. Expand the separation only if the graph failed.
    for span in (2.65,3.77,2.10,4.60):
        net=connect(pic,nodes,others,span)
        if net is not None:return net

def connect(pic,nodes,others,span):
    # Outlets are similar, stationary squares clustered along a common edge.
    if not 1<=len(nodes)<=9:return
    h,w=pic.shape[:2]
    ref=float(np.median([(r[2]+r[3])/2 for r in nodes]))
    possible=[m for m in others if min(m[2:4])>.72*ref and m[4]>.70*ref**2 and min(m[2]/m[3],m[3]/m[2])>.78]
    if len(possible)<2:return
    groups=[]
    for axis in [0,1]:
        for p in possible:
            together=[v for v in possible if abs(v[axis]-p[axis])<ref*.55]
            if not 2<=len(together)<=len(nodes)+1:continue
            distances=np.asarray([p[axis]-q[axis]for q in nodes])
            if min(abs(distances))<ref or min(distances)*max(distances)<0:continue
            groups.append((axis,1 if distances[0]>0 else -1,together))
    if not groups:return
    axis,side,ends=max(groups,key=lambda a:len(a[2]))
    nodes=sorted(nodes,key=lambda q:(side*q[axis],q[1-axis]))
    ends=sorted(ends,key=lambda q:q[1-axis])
    # A moving piece can cover the symbol precisely at a failed terminal.
    # Do not learn the piece's colour as a second copy of a destination.
    if any(u[5]@v[5]>.91 for i,u in enumerate(ends) for v in ends[:i]):return
    loc=[q[:2]for q in nodes+ends]
    radius=float(np.median([np.sqrt(q[4])for q in ends]))*.5
    # Cut holes at interactive points; each remaining connected piece
    # joining two holes is a candidate edge, including bends in the rail.
    gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    shade=np.median(gray[::7,::7])
    mask=((gray<shade-44)|(bands(pic)>80)).astype('uint8')
    if len(ends)<=len(nodes):
        return straight(axis,side,loc,nodes,ends,radius,mask)
    cap=max(3,round(.32*radius)|1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((cap,cap),np.uint8))
    for i,p in enumerate(loc):
        cv2.circle(mask,p,round((span if i<len(nodes) else 1.68)*radius),0,-1)
    n,labels,bb,pt=cv2.connectedComponentsWithStats(mask)
    parts={}
    for i,pos in enumerate(loc):
        x,y=pos
        sz=round(((span if i<len(nodes) else 1.68)+.54)*radius)
        l=max(0,x-sz);t=max(0,y-sz)
        hits,counts=np.unique(labels[t:y+sz+1,l:x+sz+1],return_counts=True)
        for a,c in zip(hits,counts):
            if a and c>.15*radius**2 and bb[a,4]>radius**2:
                parts.setdefault(int(a),[]).append(i)
    links={};entry={};joins=[]
    for k,indices in parts.items():
        if len(indices)==1:
            i=indices[0]
            if i<len(nodes) and (pt[k,axis]-loc[i][axis])*side<-radius*.9:
                entry[k]=i
            continue
        if len(indices)!=2:continue
        a,b=sorted(indices,key=lambda i:loc[i][axis]*side)
        if a>=len(nodes):return
        joins.append((a,b,k))
        entry[k]=b
        links.setdefault((a,0),{})[k]=(b,0)
    if len(links)!=len(nodes) or any(len(v)!=2 for v in links.values()):return
    # Each junction must have an incoming component as well.
    if any(i not in entry.values()for i in range(len(nodes))):return
    return Layout(axis,side,loc,nodes,ends,radius,links,entry,labels,bb,joins)

def straight(axis,side,loc,nodes,ends,radius,tracks):
    # Branches may meet again. The number of destinations then no longer
    # identifies a tree and thin gaps can be lost between converging edges.
    labels=np.zeros(tracks.shape,dtype=np.int32)
    links={};entry={};joins=[];masks={}
    roots=set(range(len(nodes)))
    for i,(x,y) in enumerate(loc[:len(nodes)]):
        options=[]
        for j,(u,v) in enumerate(loc):
            if (loc[j][axis]-loc[i][axis])*side<2*radius:continue
            dx,dy=u-x,v-y
            length=math.hypot(dx,dy)
            # A switch lying in the middle must be visited before this one.
            if any(radius<((a-x)*dx+(b-y)*dy)/length<length-radius and
                abs((a-x)*dy-(b-y)*dx)<radius*length*.93 for a,b in loc):continue
            s=np.arange(radius*1.6,length-1.58*radius)
            if len(s)<radius:continue
            a=np.rint(x+s*dx/length).astype(int)
            b=np.rint(y+s*dy/length).astype(int)
            coverage=tracks[b,a].mean()
            if coverage<.88:continue
            options.append((j,(b,a)))
        if len(options)!=2:return
        for j,indices in options:
            k=len(joins)+1
            joins.append((i,j,k))
            entry[k]=j
            roots.discard(j)
            links.setdefault((i,0),{})[k]=(j,0)
            masks[k]=indices
            cv2.line(labels,loc[i],loc[j],k,round(radius))
    if any(v not in entry.values()for v in range(len(nodes),len(loc))):return
    if len(roots)!=1:return
    first=next(iter(roots))
    k=len(joins)+1
    entry[k]=first
    before=side*(np.arange(tracks.shape[1-axis])-loc[first][axis])<0
    if axis==0:labels[:,before]=k
    else:labels[before,:]=k
    graph=Layout(axis,side,loc,nodes,ends,radius,links,entry,labels,None,[])
    graph.masks=masks
    return graph

class Layout:
    def __init__(self,axis,side,loc,nodes,ends,radius,links,entry,labels,bb,joins):
        self.axis,self.side=axis,side
        self.loc=loc;self.count=len(nodes)
        self.r=radius
        self.ends=ends
        self.links=links;self.entry=entry
        self.labels=labels
        self.masks={}
        for a,b,k in joins:
            x,y,u,v,_=bb[k]
            j,i=np.nonzero(labels[y:y+v,x:x+u]==k)
            self.masks[k]=(j+y,i+x)
        self.chosen={}
    def read(self,lit):
        for (i,_),pair in self.links.items():
            cells=sorted([(int(np.count_nonzero(lit[self.masks[k]])),k)for k in pair],reverse=True)
            if cells[0][0]>max(2*self.r,2.0*cells[1][0]):
                self.chosen[i]=cells[0][1]
        return len(self.chosen)==self.count
    def direct(self,row):
        x,y=row[:2]
        r=self.r
        if row[4]>3.4*r*r or any(math.dist((x,y),q)<1.4*r for q in self.loc[self.count:]):return
        angle=sorted([(1-float(row[5]@end[5]),i+self.count)for i,end in enumerate(self.ends)])
        if angle[0][0]>.26 or angle[1][0]-angle[0][0]<.081:return
        goal=angle[0][1]
        a=self.axis
        # Use the incoming track under the vehicle. If it overlaps a
        # junction, do not change that junction as it crosses.
        k=int(self.labels[y,x])
        if k not in self.entry:
            d=round(2.05*r)
            crop=self.labels[max(0,y-d):y+d+1,max(0,x-d):x+d+1]
            items=[(int(np.count_nonzero(crop==t)),t)for t in self.entry]
            score,k=max(items)
            if score<.135*r*r:return
        nxt=self.entry[k]
        if nxt>=self.count:return
        gap=(self.loc[nxt][a]-row[a])*self.side
        if gap<.33*r:return
        path=route(self.links,self.chosen,(nxt,0),goal)
        if not path:return
        return (math.dist(row[:2],self.loc[nxt]),nxt,path[0][1],goal,row[:2])
    def decide(self,others,protect=True):
        records=sorted(v for o in others if (v:=self.direct(o)))
        managed=set()
        for gap,node,k,goal,point in records:
            if node in managed:continue
            managed.add(node)
            # A piece can cover both the switch and the incoming rail.
            # It still owns the route until it has crossed. Never flip
            # a junction under a piece to serve one approaching behind.
            if protect and any(math.dist(v[:2],self.loc[node])<1.75*self.r for v in others):
                continue
            if self.chosen[node]!=k:
                return self.loc[node],dict(piece=list(point),end=list(self.loc[goal]),gap=round(gap,1),node=node)
