"""Compare legal directions over a short stopping distance, using screen units."""
from .motion_source import axis
import math
DIRECTIONS=[(s,axis(s))for s in ('','s','d','a','w','sd','sa','wd','wa')]

def steer(field,body,dimensions):
    h,w=dimensions
    u=min(h,w)
    x,y=body.xy
    speed=max(.015*u,min(.15*u,body.rate or .058*u))
    if field.zone is None:field.zone=[.038*w,.064*h,.962*w,.958*h]
    bounds=field.zone
    last=getattr(field,'holder',None)
    if last:
        for i,d in enumerate(last[1]):
            if not d:continue
            p=body.xy[i]
            change=(p-last[0][i])*d
            index=i+(2 if d>0 else 0)
            limit=(w,h)[i]
            if abs(change)<.06*speed and (p-.5*limit)*d>.25*limit:
                bounds[index]=p
            if (p-bounds[index])*d>0:bounds[index]=p
    field.holder=(body.xy,body.held)
    previous=field.walk or (0.,0.)
    sx,sy=body.held
    ax=x+speed*sx*.8
    ay=y+speed*sy*.8
    hs=body.asset[0].size
    threats=[]
    for q in field.near[:12]:
        dx,dy=q.p.x-x,q.p.y-y
        radius=math.hypot(dx,dy)
        d=max(hs*.40+q.p.size*.55,.022*u)
        vx,vy=q.vx,q.vy
        threats.append((dx,dy,vx,vy,d,radius,q.confidence))
    def value(choice):
        name,(dx,dy)=choice
        risk=0.
        margin=0.
        exit_penalty=0.
        for t,wgt in ((1.,1.),(2.,.79),(3.35,.65),(5.,.53)):
            bx,by=ax+speed*t*dx,ay+speed*t*dy
            mx=min(bx-bounds[0],bounds[2]-bx)
            my=min(by-bounds[1],bounds[3]-by)
            px=max(bounds[0],min(bounds[2],bx))
            py=max(bounds[1],min(bounds[3],by))
            exit_penalty+=wgt*(max(0,.11-min(mx,my)/u)**1.5)
            total=0.
            for tx,ty,vx,vy,rad,dist,c in threats:
                # Turning pursuit limits how far a crossing lasts.
                forward=t+1.
                rx=x+tx+vx*forward-px
                ry=y+ty+vy*forward-py
                d=math.hypot(rx,ry)
                closest=d/max(1.,rad+speed*.23)
                total+=(4.*max(0.,1.52-closest)**1.4+1./(.32+closest)**1.65)*min(1.,c/2.)
                if field.mode in ('orbit','course')and dist>u*.17:
                    delta=(tx*dx+ty*dy)/dist
                    # Prefer an exit with a tangential component at long range.
                    total+=.035*max(0.,delta+.04)
            risk+=wgt*total
            margin+=.014*wgt*min(.42,min(mx,my)/u)
        keep=.034*(dx*previous[0]+dy*previous[1])
        if not name:keep-=.025
        return margin+keep-.67*exit_penalty-risk
    name,vec=max(DIRECTIONS,key=value)
    field.walk=vec
    return list(name)
