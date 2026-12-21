"""Learn a vertical impulse and plan short paths through an approaching gap.
Positions are measured on screen. One unit of model time is a decision interval.
"""
import numpy as np
from collections import deque
from .vertical_body import align,field,proposed,identify
from .vertical_geometry import Roll,pairs,Corridors

def portions(values,height,pulses):
    """Record velocity after a pulse and changes in velocity without one.
    Ignore missing intervals and partial presses. The returned medians are
    incremental estimates, independent of scoring and any initial game seed.
    """
    travel={}
    rise=[];gravity=[]
    for t,v in sorted(values.items()):
        if t-4 not in values:continue
        speed=v-values[t-4]
        if abs(speed)>height*6.:continue
        replay=pulses.get(t-4)
        if replay is not None and replay!=0:continue
        travel[t]=speed
        if replay==0:
            if -.12*height>speed:rise.append(speed)
        elif t-4 in travel:
            change=speed-travel[t-4]
            if .07*height<=change<=height*3.:gravity.append(change)
    return rise,gravity

def advance(y,speed,press,g,jump):
    # jump is the displacement in the first interval following a pulse.
    time=np.minimum(4,press)*.25
    y=y+time*(speed+.5*g*time)
    speed=speed+g*time
    return (y+(1-time)*(jump-.5*g*time),
            np.where(press<4,jump+(.5-time)*g,speed))

def heading(x,width,height,blocks,rate,normal,t):
    lo,hi=0.,0.
    if rate is None or not blocks:return normal,.10,0.
    upcoming=[]
    for a,b,u,v in blocks:
        enter,leave=sorted(((a-x)/rate/4.,(b-x)/rate/4.))
        pad=(width*.56+1)/abs(rate*4.)
        if t>leave+pad:continue
        upcoming.append((max(0.,enter-pad-t),enter,u,v))
    if not upcoming:return normal,.10,0.
    d,_,lo,hi=min(upcoming)
    weight=1./(1+d*.65)**2
    return (lo+hi)*.5,max(.08,weight),max(1.,(hi-lo-height)*.5-1.5)if d<=.2 else 0.

def path(x,y,w,h,vy,pending,power,g,blocks,rate,normal,plan='full'):
    choices=(0,4) if plan=='grid'else (0,1,2,3,4)
    if plan=='now':
        y,v=advance(y,vy,pending,g,power)
        dest,_,_=heading(x,w,h,blocks,rate,normal,2.)
        return int(0 if y+.36*v>dest else 4)
    y,v=advance(np.array([y]),np.array([vy]),np.array([pending]),g,power)
    costs=np.zeros(1)
    first=np.zeros(1,int)
    # A second impulse during steep ascent is often wasteful but is permitted.
    # Keep a small diversity of vertical states, then play only the first action.
    h=max(3.,h)
    for t in range(2,14):
        a=np.tile(choices,len(y))
        first=a if t==2 else np.repeat(first,len(choices))
        prev=np.repeat(y,len(choices))
        vel=np.repeat(v,len(choices))
        y,v=advance(prev,vel,a,g,power)
        cost=np.repeat(costs,len(choices))
        if plan in ('instant','complete','coast','follow'):
            # The rising or falling peak can be inside one 200 ms step.
            # Evaluate at the same 50 ms resolution as the control.
            times=a*.25
            pos_at=[]
            for fraction in (.25,.5,.75):
                u=np.minimum(times,fraction)
                vtime=fraction-u
                pos=prev+u*(vel+.5*g*u)+vtime*(power+.5*g*(vtime-1.))
                pos_at.append((fraction-1.,pos))
            pos_at.append((0.,y))
        else:pos_at=[(-.5,(prev+y)*.5),(0.,y)]
        for offset,pos in pos_at:
            aim,weight,clear=heading(x,w,h,blocks,rate,normal,t+offset)
            d=np.abs(pos-aim)
            cost+=weight*((d/h)**2)
            if clear>0.:
                cost+=18.*(np.maximum(0.,d-clear*.9)/h)**2
        cost+=.024*(a<4)+.003*(v/h)**2
        if len(cost)>72:
            order=np.argsort(cost,kind='stable')
            k=np.rint(y[order]*10/h)*2048+np.rint(v[order]*10/h)
            unique=np.unique(k,return_index=True)[1]
            top=order[np.sort(unique)[:72]]
            y,v,first,cost=y[top],v[top],first[top],cost[top]
        costs=cost
    return int(first[np.argmin(costs)])

class Impulse:
    def __init__(self,plan='full'):
        self.plan=plan
        self.history=deque(maxlen=30)
        self.values={}
        self.old=None
        self.pulses={}
        self.normal=None
        self.roll=Roll()
        self.body=None
        self.parameters=None
        self.missed=0
        self.gates=Corridors()
        self.last_at=-100
        self.estimate=None
    def read(self,frame,pic):
        z=proposed(pic,self.old)
        self.old=pic
        self.history.append((frame,z))
        if self.body is None and len(self.history)>=5:
            best=identify(self.history)
            if best and best[0][0]>=13. and (len(best)==1 or best[0][0]>=1.2*best[1][0]):
                score,self.body,points=best[0]
                self.values.update({f:p[1]for f,p in points})
                self.normal=points[0][1][1]
        if not self.body:return
        a=align(z,self.body)
        if a is not None:
            x,y,w,h=a[0][:4]
            self.values[frame]=float(y)
            self.missed=0
        else:
            self.missed+=1
        if self.missed>=16:
            self.body=None;self.parameters=None
            self.history.clear()
            self.values.clear()
            self.normal=None
            self.roll=Roll()
            self.gates=Corridors();self.estimate=None
        return a
    def update(self,frame,height):
        self.values={k:v for k,v in self.values.items()if frame-k<240}
        self.pulses={k:v for k,v in self.pulses.items()if frame-k<240}
        flights,fall=portions(self.values,height,self.pulses)
        if len(flights)>=2 and len(fall)>=2:
            jump=float(np.median(flights))
            g=float(np.median(fall))
            if .48<-jump/g<7. and np.median(np.abs(np.asarray(fall)-g))<max(.55*g,2.):
                self.parameters=(jump,g)
        return len(flights),len(fall)
    def decide(self,frame,pic,landed=None):
        if landed is not None:self.pulses[frame]=landed
        point=self.read(frame,pic)
        report=dict(skill='scan',frame=frame,miss=self.missed)
        probe=0 if frame-self.last_at>=16 else 4
        if self.body:
            x,w,h=self.body
            blocks=pairs(pic,w,h)
            rate=self.roll.step(frame,blocks,h)
            if self.plan=='follow':blocks=self.gates.step(frame,blocks,rate,h)
            n=self.update(frame,h)
            report.update(body=[round(t,1)for t in self.body],seen=blocks[:4],rate=rate,count=n)
            y=self.values.get(frame)
            if point is not None:report['position']=y
            estimate=self.estimate if self.estimate and self.estimate[0]==frame else None
            informed=self.plan in ('follow','coast')
            if self.parameters and informed and estimate and self.missed<=2:
                if y is None:
                    report['estimated']=round(estimate[1],1)
                    y=estimate[1]
                if abs(estimate[1]-y)>h*.9:estimate=None
            if y is not None and self.parameters and (self.values.get(frame-4) is not None or estimate is not None):
                jump,g=self.parameters
                pending=self.pulses.get(frame,4)
                if self.values.get(frame-4) is None or report.get('estimated') is not None:vy=estimate[2]
                else:
                    vy=y-self.values[frame-4]+g/2
                    if estimate is not None and informed:vy=vy*.45+estimate[2]*.55
                before=self.pulses.get(frame-4,0)
                if (before or informed and frame-4 in self.pulses)and self.plan in ('speed','complete','coast','follow'):
                    # A late impulse interrupted motion. The distance travelled
                    # is an average across the two parts, not the exit velocity.
                    vy=jump+(.5-before*.25)*g
                if abs(vy)<h*4.:
                    if informed:
                        yy,vv=advance(y,vy,pending,g,jump)
                        self.estimate=(frame+4,float(yy),float(vv))
                    apply=path(x,y,w,h,vy,pending,jump,g,blocks,rate,self.normal,self.plan)
                    report.update(skill='course',kick=jump,gravity=g,vy=vy)
                    probe=apply
            elif y is not None and y<self.normal-.6*h:probe=4
        if probe<4:self.last_at=frame
        report.update(offset=probe)
        return probe,report
