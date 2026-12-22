"""Short paths in a free-movement arena. Keep the aiming decision independent.
All coordinates, speeds and sizes are measured on the local screen."""
import math
from .input_momentum import Momentum
from .motion_source import axis

STATES=tuple((list(s),axis(s))for s in ('','w','s','d','a','wd','wa','sd','sa'))

def separation(x,y,dx,dy):
    # Nearest point during this relative path, not just at its end.
    length=dx*dx+dy*dy
    t=max(0.,min(1.,-(x*dx+y*dy)/length)) if length else 0.
    return math.hypot(x+dx*t,y+dy*t)

class ShortPath:
    def __init__(self,mode):
        self.mode=mode
        self.motion=Momentum()
        self.steer=None
        self.info={}
    def choose(self,body,field,dims,usual):
        h,w=dims
        unit=min(h,w)
        model=self.motion
        self.info={}
        seen=body.xy if not body.gap else None
        model.update(body.frame,seen,body.held,unit)
        if not seen or not body.asset or not model.speed:return usual
        here=body.xy
        speed=model.speed
        carry=model.carry or 0.
        vx,vy=model.predict(body.held,previous=model.velocity or body.vel)
        # The command sent now starts at the next decision point.
        x,y=here[0]+vx,here[1]+vy
        me=max(.009*unit,body.asset[0].size*.49)
        threats=[]
        for z in field.near[:14]:
            p=z.p
            if z.count<2:continue
            dx,dy=p.x+z.vx-x,p.y+z.vy-y
            distance=math.hypot(dx,dy)
            r=me+max(.005*unit,p.size*.5)
            if distance>r+3.8*(speed+math.hypot(z.vx,z.vy)):continue
            threats.append((dx,dy,z.vx,z.vy,r))
        anchor=self.mode=='brake'
        primary=[] if anchor else usual
        wanted=axis(primary)
        def evaluate(key):
            ax,ay=key
            ux,uy=vx,vy
            px,py=0.,0.
            loss=0.
            border=0.
            closest=100.
            for tick,weight in ((0,1.),(1,.69),(2,.38)):
                ux=carry*ux+(1.-carry)*ax*speed
                uy=carry*uy+(1.-carry)*ay*speed
                nx,ny=px+ux,py+uy
                clearance=min(x+nx,w-x-nx,y+ny,h-y-ny)
                border+=weight*max(0.,(2.*me-clearance)/max(me,speed))**2
                for dx,dy,sx,sy,r in threats:
                    gap=separation(dx+sx*tick-px,dy+sy*tick-py,sx-ux,sy-uy)
                    margin=(gap-r)/(r+.28*speed)
                    closest=min(closest,margin)
                    loss+=weight*max(0.,.67-margin)**2
                px,py=nx,ny
            excess=(ax-wanted[0])**2+(ay-wanted[1])**2
            loss+=.37*border+.032*excess
            if self.steer and key!=self.steer:loss+=.029
            return loss,closest
        original,near=evaluate(wanted)
        self.info=dict(hazards=len(threats),coast=round(carry,2),speed=round(speed,1),
                       margin=round(near,2),ordinary=list(usual))
        if not threats or near>.56:
            self.steer=wanted
            return primary
        options=[(evaluate(k),buttons,k)for buttons,k in STATES]
        (best,after),buttons,steer=min(options,key=lambda item:item[0][0])
        if best+.024>=original:
            self.steer=wanted
            return primary
        self.steer=steer
        self.info.update(dodged=True,after=round(after,2))
        return buttons
