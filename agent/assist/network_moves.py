"""Discrete paths over visible walls or rotatable connections.

Check every proposed displacement or rotation against the next observation.
No stored maps, shape library or access to an environment state.
"""
from collections import deque
import re,time
import numpy as np
import cv2
from .connection_grid import adj,read_field,connections,ink
from .cell_actions import click,view,wait
from gga.protocol import Action

def choose(info):
    brief=info['description'].lower()
    controls=info['controls'].lower()
    if (re.search(r'\b(?:pipes?|wires?|cables?|circuits?)\b',brief) and
        re.search(r'\b(?:connect|power|light|link)\b',brief) and
        re.search(r'\b(?:rotate|turn|spin)\b',controls) and
        re.search(r'\b(?:click|tap)\b',controls)):
        return Wires(-1 if re.search(r'(?:left.click|click)\s+(?:to )?(?:turn|rotate)\s+(?:counter.clockwise|anticlockwise)',controls) else 1)
    m=re.search(r'\b(red|green|blue|yellow|purple|orange|cyan|pink)\s+(?:exit|flag|goal|door|finish|target)\b',brief)
    if (m and 'maze' in brief and ('arrow' in controls or 'wasd' in controls)
        and not re.search(r'\b(?:jump|shoot|chas\w+|enemies|lava|monster\w*|avoid|collect|moving|dodg\w*|traps?|keys?|switch\w*)\b',brief)):
        return Walk(m[1],('ArrowUp','ArrowRight','ArrowDown','ArrowLeft') if 'arrow'in controls else tuple('wdsa'))

def layout_rect(g):
    return round(g.left-.5*g.dx),round(g.top-.5*g.dy),round(g.cols*g.dx),round(g.rows*g.dy)

def route(g,links,start,goal):
    q=deque([start]);prev={start:None}
    while q:
        i=q.popleft()
        if i==goal:
            result=[]
            while prev[i] is not None:
                i,d=prev[i];result.append(d)
            return result[::-1]
        for d in range(4):
            j=adj(g,i,d)
            if (j is not None and j not in prev and (links[i]>>d)&1 and (links[j]>>(d^2))&1):
                prev[j]=(i,d);q.append(j)

def centers(g,pic):
    y,x=np.divmod(np.arange(g.count),g.cols)
    r=max(1,int(g.step*.154));u,v=np.meshgrid(np.arange(-r,r+1),np.arange(-r,r+1))
    xx=np.rint(g.left+x[:,None]*g.dx+u.ravel()).astype(int)
    yy=np.rint(g.top+y[:,None]*g.dy+v.ravel()).astype(int)
    return np.median(pic[yy,xx],axis=1).astype(np.uint8)

def markers(g,pic,hue):
    colors=centers(g,pic)
    bg=np.median(colors,axis=0)
    contrast=np.max(abs(colors-bg),axis=1)
    active=np.flatnonzero(contrast>36)
    if len(active)!=2:return
    hsv=cv2.cvtColor(colors[active,None,:],cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float)
    dist=abs(hsv[:,0]-hue)
    dist=np.minimum(dist,180-dist)
    exit_idx=int(np.argmin(dist))
    if dist[exit_idx]>26 or dist[1-exit_idx]-dist[exit_idx]<10 or hsv[exit_idx,1]<43:return
    return int(active[1-exit_idx]),int(active[exit_idx])

class Walk:
    def __init__(self,color,keys):
        self.keys=keys;self.hue=dict(red=0,green=64,blue=115,yellow=30,purple=141,orange=15,cyan=90,pink=161)[color]
        self.g=None;self.expect=None;self.last=None;self.confirmed=0;self.misses=0
        self.lost=0;self.t=-99;self.goal=None;self.failed=False
    def step(self,o):
        if self.failed or self.lost>=8 or self.misses>=3:return
        if o.frame<self.t+8:return wait('travel')
        self.lost+=1;pic=view(o)
        if self.g is None:
            result=read_field(pic,True)
            if not result:return wait('check_walls')
            g,mask,merit=result
            if merit<.57 or not markers(g,pic,self.hue):return wait('check_exit')
            self.g=g
            self.links=connections(g,mask,True)
        g=self.g
        pair=markers(g,pic,self.hue)
        if not pair:return wait('moving')
        cur,goal=pair
        if self.expect is not None:
            if cur==self.expect and self.goal==goal:self.confirmed+=1
            elif o.frame<self.t+16:return wait('check_arrival')
            else:
                self.misses+=1
                if self.goal!=goal or self.expect==self.goal:
                    self.g=None;self.expect=None
                    return wait('changed_maze')
                if cur==self.last:self.links[cur]&=~(1<<self.d)
        self.lost=0
        steps=route(g,self.links,cur,goal)
        if not steps:self.failed=True;return
        self.d=steps[0];self.expect=adj(g,cur,self.d);self.last=cur;self.goal=goal;self.t=o.frame
        seq=[dict(keys=[self.keys[self.d]],buttons=[],duration_frames=1),
             dict(keys=[],buttons=[],duration_frames=3)]
        return Action('sequence',dict(steps=seq),meta=dict(skill='corridor',current=cur,exit=goal,
                  expected=self.expect,confirmed=self.confirmed,misses=self.misses,remaining=len(steps),cols=g.cols))

def turn(mask,count=1):
    k=count%4
    return ((mask<<k)|(mask>>(4-k)))&15

def wired(g,start,seconds=.055):
    if g.count>256 or 0 in start or sum(int(m).bit_count() for m in start)<2*(g.count-1):return
    latency=time.perf_counter()+seconds
    borders=[[(d,adj(g,i,d))for d in range(4)]for i in range(g.count)]
    initial=[]
    for i,m in enumerate(start):
        wall=sum(1<<d for d,j in borders[i]if j is None)
        initial.append({turn(m,k) for k in range(4) if not turn(m,k)&wall})
    def solve(sets):
        pending=deque(range(g.count))
        while pending:
            i=pending.popleft()
            if not sets[i]:return
            for d,j in borders[i]:
                if j is None:continue
                bits={m>>d&1 for m in sets[i]}
                if len(bits)==2:continue
                remain={m for m in sets[j] if (m>>(d^2)&1) in bits}
                if not remain:return
                if sets[j]!=remain:sets[j]=remain;pending.append(j)
        if time.perf_counter()>latency:return
        # Reject any disconnected island even if every internal edge matches.
        possible={0};queue=[0]
        for i in queue:
            for d,j in borders[i]:
                if j is not None and j not in possible and any(m>>d&1 for m in sets[i]):
                    possible.add(j);queue.append(j)
        if len(possible)!=g.count:return
        pivot=min((i for i,z in enumerate(sets) if len(z)>1),key=lambda i:len(sets[i]),default=None)
        if pivot is None:return [next(iter(z))for z in sets]
        for m in sorted(sets[pivot],key=lambda m:(m!=start[pivot],m)):
            alt=sets.copy();alt[pivot]={m}
            solution=solve(alt)
            if solution is not None:return solution
    return solve(initial)

class Wires:
    def __init__(self,spin=1):
        self.g=None;self.to=None;self.before=None;self.twist=spin;self.count=0
        self.last=None;self.confirm=0;self.reversed=False;self.tries=0;self.t=-100;self.fails=0;self.final=False
    def step(self,o):
        if self.final or self.fails>=3 or self.tries>=10:return
        if o.frame<self.t+8:return wait('settle_rotation')
        pic=view(o);self.tries+=1
        if not self.g:
            field=read_field(pic,False)
            if not field:return wait('find_links')
            g,mask,merit=field
            if merit<.57:return wait('check_lines')
            start=connections(g,mask,False)
            solution=wired(g,start)
            if not solution:return wait('check_endpoints')
            self.to=solution;self.g=g;current=start
        else:
            g=self.g
            current=connections(g,ink(pic,layout_rect(g)),False)
            if any(a.bit_count()!=b.bit_count() for a,b in zip(current,self.to)):return wait('verify_orientation')
        if self.before is not None:
            prev=self.before[self.last]
            seen=current[self.last]
            if turn(prev,self.twist)==seen:self.confirm+=1
            elif o.frame<self.t+16:return wait('check_rotation')
            elif turn(prev,-self.twist)==seen and not self.reversed:self.twist*=-1;self.reversed=True
            else:self.fails+=1
        self.tries=0
        left=[i for i,(a,b) in enumerate(zip(current,self.to))if a!=b]
        if not left:self.final=True;return wait('linked',confirmed=self.confirm)
        i=left[0]
        self.before=current;self.last=i;self.t=o.frame;self.count+=1
        return click(o,g.at(i),'rotate',cell=i,preset=current[i],target=self.to[i],
                     remaining=len(left),turns=self.count,verified=self.confirm,misses=self.fails)
