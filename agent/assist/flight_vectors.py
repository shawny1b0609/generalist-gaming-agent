"""Estimate motion from legal observations. One observed ship can explain one
later detection. Retain a moving projectile briefly while contrast disappears."""
import math
import numpy as np
from .flight_identity import motion

class Vectors:
    def __init__(self):
        self.samples=[[],[]]
        self.last=None
        self.shots=[]
        self.measures=[]
        self.clock=None
        self.step=[.078,.089]
        self.proof=0
        self.carry=0
    def clear(self):
        self.shots=[]
        self.last=None
        self.clock=None
    def measure(self,obs,own,book,portion):
        if self.last is not None:
            t,old,vec=self.last
            if obs.frame-t==4:
                for i,(act,new) in enumerate(zip(vec,(own.x,own.y))):
                    if not act or not .024<new<.976:continue
                    d=(new-old[i])/act
                    if .012<d<.18:
                        self.samples[i]=(self.samples[i]+[d])[-22:]
                        self.step[i]=float(np.median(self.samples[i]))
        held=motion(obs.held,book['move'])
        vec=[x*portion for x in held]
        self.last=obs.frame,[own.x,own.y],vec
        return tuple(max(.014,min(.986,z+s*v)) for z,s,v in zip((own.x,own.y),self.step,vec))
    def estimate(self,frame,near,own,flat,hidden):
        delta=(frame-self.clock)/4 if self.clock is not None else 999
        self.clock=frame
        if not 0<delta<=3:self.shots=[]
        # For a scrolling shooter, small incoming projectiles usually move
        # downwards. Large objects and debris have their own velocity.
        speed=float(np.clip(np.median(self.measures[-80:]),.033,.194)) if len(self.measures)>=8 else self.step[1]*.94
        edges=[];parts=[]
        for p in near:
            if len(parts)>=100:break
            small=p.hits<own.hits*.40 and p.h<own.h*.9
            if not small and p.hits<own.hits*.42 and not flat:continue
            vx,vy=0.,(speed if small else .032)
            parts.append((p,vx,vy,0,0.))
            for j,(old,dx,dy,age,ghost) in enumerate(self.shots):
                if abs(old.x-p.x)>.135*delta:continue
                ratio=old.hits/p.hits
                if not .55<ratio<1.88:continue
                if abs(old.w-p.w)>max(.012,.44*p.w) or abs(old.h-p.h)>max(.015,.48*p.h):continue
                ox=(p.x-old.x)/delta;oy=(p.y-old.y)/delta
                if oy<(-.038 if small else -.087)or oy>.235:continue
                a=old.color-p.color
                dist=math.sqrt(a.dot(a))
                if dist>113:continue
                geom=math.hypot(ox-dx,oy-dy)
                if geom>(.103 if not age else .062):continue
                error=geom+.00033*dist+.024*abs(math.log(ratio))+.015*ghost-.008*min(age,2)
                edges.append((error,len(parts)-1,j,ox,oy,small))
        taken=set();seen=set();new=[]
        for _,i,j,x,y,small in sorted(edges):
            if i in taken or j in seen:continue
            taken.add(i);seen.add(j)
            q,dx,dy,n,g=self.shots[j];p=parts[i][0]
            if n>0:
                x=.36*dx+.64*x;y=.36*dy+.64*y
            if small and n>=1 and .02<y<.212:
                self.measures.append(y)
            parts[i]=p,x,y,n+1,0.
        self.measures=self.measures[-90:]
        self.proof=len(taken);self.carry=0
        if hidden:
            from copy import copy
            for j,(p,x,y,n,g)in enumerate(self.shots):
                if j in seen or g+delta>3 or n<1 or y<.02:continue
                if p.hits>=own.hits*.44:continue
                q=copy(p)
                q.x+=delta*x;q.y+=delta*y
                if .0<q.x<1. and q.y<=1.04:
                    new.append((q,x,y,n,g+delta))
        self.carry=len(new)
        self.shots=parts+new[:48]
        return self.shots

    def steer(self,obs,own,near,targets,identity,last,mode,portion=1.):
        x,y=self.measure(obs,own,identity.book,portion)
        threats=self.estimate(obs.frame,near,own,identity.flat,identity.book.get('reveal'))
        sx,sy=self.step
        # Aim to meet the target. Avoid switching between nearly equivalent
        # targets as they cross. Switching does not reset avoidance.
        def price(p):
            dx=min(.075,max(-.075,p.dx))
            return abs(x-p.x-1.4*dx)+.15*(y-p.y)-.05*int(last is not None and abs(last-p.x)<.061)
        enemy=min(targets,key=price) if targets else None
        aim=.5 if not enemy else min(.962,max(.038,enemy.x+1.22*enemy.dx))
        choice=[];heights=.77 if identity.flat else .823
        spans=(1.,.5)if mode in ('visualsteps','visualguard')else (1.,)
        for ax in (-1,0,1):
            for ay in (-1,0,1):
                for n in spans:
                    if not (ax or ay)and n<1:continue
                    tx=x+ax*sx*n;ty=y+ay*sy*n
                    if ax and not .018<tx<.982:continue
                    if ay and not .093<ty<.959:continue
                    choice.append((ax,ay,n,tx,ty))
        C=np.asarray(choice)
        a=C[:,0];b=C[:,1];z=C[:,2];tx=C[:,3];ty=C[:,4]
        danger=np.zeros(len(C))
        if threats:
            data=np.array([(p.x,p.y,dx,dy,max(.022,(p.w+own.w)*.49),
                            max(.027,(p.h+own.h)*.49),min(1.,.75+.21*age)/(1.+.24*g))
                           for p,dx,dy,age,g in threats])
            q,r,u,v,s,h,w=data.T
            use=(np.abs(x-q-u*1.81)<sx+.19+abs(u)) & (np.abs(y-r-v*1.81)<sy+.18+abs(v))
            if use.any():
                q,r,u,v,s,h,w=data[use].T
                # Integrate closest pass over the four active frames,
                # through key release and a short margin for the next choice.
                peak=np.zeros((len(a),len(s)))
                for t in (.19,.4,.62,.84,1.,1.21,1.47):
                    along=np.minimum(t,z)
                    X=(x+a*sx*along)[:,None]
                    Y=(y+b*sy*along)[:,None]
                    d=((q+(1+t)*u-X)/(s+.004*t))**2+((r+(1+t)*v-Y)/(h+.006*t))**2
                    peak=np.maximum(peak,np.exp(-.75*d)*(1 if t<=1. else .5 if t<1.4 else .18))
                danger=peak@w
        wall=np.maximum(0.,.103-np.minimum(tx,1.-tx))
        reward=-(1.64 if enemy else .46)*abs(tx-aim)-.79*abs(ty-heights)-.62*wall
        reward-=.005*abs(a)+.009*abs(b)
        best=int(np.argmax(reward-2.7*danger))
        ax,ay,n,_,_=choice[best]
        cost=round(float(danger[best]),3)
        extra=dict(speed=[round(sx,4),round(sy,4)],tracks=self.proof,predicted=self.carry,
                   bullet=round(float(np.median(self.measures)),4)if self.measures else None,
                   motion_frames=int(4*n))
        return ax,ay,aim,cost,extra
