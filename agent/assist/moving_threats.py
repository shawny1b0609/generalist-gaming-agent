"""Infer who is approaching and who was just fired. Keep appearance local.
A command can be revised at every observation. No identifier-based rules."""
import math
from collections import deque,namedtuple
from .motion_source import hd,axis

Candidate=namedtuple('Candidate','p vx vy count stable confidence')
def velocity(p,z,t):
    return (p.x-z.x)/t,(p.y-z.y)/t

def match(points,previous,t,u):
    # Unique links stop a pair of overlapping objects using the same past motion.
    links=[]
    for i,p in enumerate(points):
        for j,old in enumerate(previous):
            z=old.p
            distance=math.hypot(p.x-z.x,p.y-z.y)
            if distance>.18*u*t:continue
            turn=hd(p.hue,z.hue)
            if turn>18 and not (p.purity<.08 and z.purity<.08):continue
            scale=abs(math.log(p.size/z.size))
            if scale>1.22:continue
            residual=math.hypot(p.x-z.x-old.vx*t,p.y-z.y-old.vy*t)
            cost=(.48*distance+.52*residual)/u/t+.09*scale+.002*min(20,turn)
            if cost<.21:links.append((cost,i,j))
    taken=set()
    used={}
    for cost,i,j in sorted(links):
        if i in used or j in taken:continue
        used[i]=previous[j]
        taken.add(j)
    return used

class Pursuit:
    def __init__(self,mode):
        self.mode=mode
        self.frame=None
        self.tracks=[]
        self.last=None
        self.chosen=None
        self.near=[]
        self.roles=deque(maxlen=64)
        self.prev=None
        self.walk=None
        self.zone=None
        self.lexicon=None
    def offer(self,body,dims):
        h,w=dims
        u=min(h,w)
        self.chosen=None
        now=body.frame
        t=min(3.,max(1.,(now-self.frame)/4)) if self.frame is not None else 1.
        if self.frame is not None and now-self.frame>32:self.tracks=[]
        self.frame=now
        if not body.asset or not body.xy:return None,None
        x,y=body.xy
        key=body.asset[0]
        points=[q for q in body.recent if q.size>=max(.011*u,key.size*.26)]
        links=match(points,self.tracks,t,u)
        updated=[]
        targets=[]
        recent=[s[1]for s in self.roles if now-s[0]<160]
        previous=self.prev or (x,y)
        self.prev=(x,y)
        for i,p in enumerate(points):
            old=links.get(i)
            vx=vy=0.
            stable=0
            seen=1
            if old:
                nx,ny=velocity(p,old.p,t)
                still=math.hypot(nx,ny)<.0038*u
                stable=old.stable+1 if still else 0
                vx,vy=(nx,ny) if old.count<2 or still else (.76*nx+.24*old.vx,.76*ny+.24*old.vy)
                seen=old.count+1
            dx,dy=p.x-x,p.y-y
            radius=max(1.,math.hypot(dx,dy))
            speed=math.hypot(vx,vy)
            ux,uy=p.x-previous[0],p.y-previous[1]
            approach=-(ux*vx+uy*vy)/(math.hypot(ux,uy)*speed+1.e-6)
            scale=p.size/key.size
            likeness=hd(p.hue,key.hue)
            repeated=sum(1 for a in recent if hd(a,p.hue)<12)
            colored=p.purity>.16
            conf=0.
            if radius>max(.017*u,.64*key.size)and stable<2 and speed<.145*u:
                # Don't chase matching fragments, ejected small shots or
                # stationary counters. Allow an independently moving lookalike.
                same=likeness<=14
                similar=scale>.52 and seen>=3 and approach>.62
                new_enemy=not same and scale>.42 and (colored or p.purity<.1)
                moving=seen>1 and speed>.004*u
                familiar=repeated>=2 and scale>.31
                if moving and approach>.34 and (new_enemy or similar) and stable==0:
                    self.roles.append((now,p.hue))
                if (moving or familiar) and (new_enemy or similar or (familiar and not same)) and scale<3.2:
                    conf=1.+.38*min(3,repeated)+(.65 if moving else 0.)+.93*max(-.55,approach)
                    if same:conf-=1.
                    if not colored:conf-=.67
                    conf*=min(1.,scale/.64)
                    if stable:conf*=.6
            z=Candidate(p,vx,vy,seen,stable,conf)
            updated.append(z)
            if conf<1.14:continue
            rank=(radius+.073*u)/conf
            if self.last and math.hypot(self.last[0]-p.x,self.last[1]-p.y)<.052*u:rank*=.79
            targets.append((rank,z))
        self.tracks=updated
        self.near=[z for rank,z in sorted(targets,key=lambda pair:pair[0])]
        if not self.near:return None,None
        target=self.near[0]
        if self.lexicon and self.lexicon.votes:
            target=min(targets,key=lambda q:q[0]/self.lexicon.priority(q[1].p))[1]
        z=target.p
        self.last=(z.x,z.y)
        self.chosen=[round(z.x/w,5),round(z.y/h,5)]
        pos=(z.x/w,z.y/h)
        move=None
        if self.mode in ('space','course','cast','orbit'):
            from .range_control import steer
            move=steer(self,body,dims)
        if self.mode in ('ahead','cast','course'):
            distance=math.hypot(z.x-x,z.y-y)
            delay=min(3.,1.+distance/(u*.25))
            mx=target.vx*delay
            my=target.vy*delay
            x1=z.x+mx
            y1=z.y+my
            pos=max(.003,min(.997,x1/w)),max(.003,min(.997,y1/h))
        return pos,move
