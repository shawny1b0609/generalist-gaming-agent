"""Screen-only aiming. Estimate camera translation using a verified overlay.
Retain a few numeric positions per marker. No images or state cross games.
"""
import numpy as np
from .panel_targets import Overview,norm,cast

def cap(v,maximum):
    length=norm(v)
    return v*np.minimum(1.,maximum/np.maximum(length,.001))[...,None]

def corrected(uv,delta,scale,period):
    a,b=uv
    return (b-a-delta*scale)/period

class Lead(Overview):
    def __init__(self,mode='track'):
        super().__init__('ray')
        self.method=mode
        self.previous=None
        self.cam=None
        self.speed=None
        self.frames=[]
        self.features=None
        self.learner=None
    def update(self,t,size,where,change,visible,indices,pts):
        anchor,scale=self.alignment
        screen=where+change
        sizes=pts[indices,2]
        screen[visible]=pts[indices[visible],:2]
        world=anchor+change/scale
        field=self.field
        unit=min(field[2:])
        dt=(t-self.previous[0])/4. if self.previous else -1.
        matched=np.zeros(len(visible),bool)
        velocities=np.zeros_like(change)
        counts=np.ones(len(visible),int)
        observed=np.zeros_like(change)
        shot_screen=np.zeros_like(change)
        hero_change=np.zeros(2)
        if not 0.<dt<=3.5:
            self.cam=np.zeros(2)
            self.frames=[]
        else:
            _,old_body,old_anchor,old_world,old_screen,was,old_speed,count,old_size=self.previous
            # The direction of background movement and that of a moving
            # object are different, even when the two look alike on screen.
            shift=corrected((old_body,where),anchor-old_anchor,scale,dt)
            hero_change=(where-old_body)/dt
            shift=cap(shift,.16*unit)
            self.cam=.55*self.cam+.45*shift
            proposal=old_world+old_speed*dt/scale
            err=norm(world[:,None,:]-proposal)*scale
            step=norm(world[:,None,:]-old_world)*scale
            penalty=err+.35*step+.012*unit*np.minimum(3.,np.abs(sizes[:,None]-old_size))
            j=penalty.argmin(1)
            rows=np.arange(len(world))
            matched=(penalty.argmin(0)[j]==rows)&(step[rows,j]<unit*(.074+.073*dt))
            counts=np.where(matched,count[j]+1,1)
            use_pixels=matched&was[j]&visible
            ds=(screen-old_screen[j])/dt
            observed=cap((world-old_world[j])*scale/dt,unit*.135)
            observed=np.where(use_pixels[:,None],.76*(ds-self.cam)+.24*observed,observed)
            old=old_speed[j]
            moving=np.where((count[j]>1)[:,None],.34*old+.66*observed,observed)
            velocities[matched]=cap(moving[matched],unit*.125)
            shot_screen=np.where(use_pixels[:,None],ds,observed+self.cam)
        self.previous=t,where,anchor,world,screen,visible,velocities,counts,sizes
        return screen,velocities,counts,shot_screen,hero_change,matched

    def point(self,unit,where,point,velocity,count,displacement,hero,visible):
        relative=point-where
        d=norm(relative)
        direction=relative/max(1.,d)
        conf=min(1.,(count-1)*.65)
        cam=self.cam
        # Use a fraction of the viewport per decision as a prior. A later
        # measurement may replace this value using visible projectiles.
        speed=unit*.205 if self.speed is None else self.speed
        delay=1.45
        life=min(4.5,d/max(speed,1.))
        motion=velocity*conf
        features=np.concatenate([relative,[d],direction*unit,velocity,cam,hero,displacement,
                                 [speed,conf*unit,float(visible)*unit]])
        self.features=features/unit
        if self.method=='linear':lead=conf*displacement*delay
        elif self.method=='drift':lead=(cam+motion)*delay
        elif self.method=='flight':lead=conf*displacement*(delay+life)
        elif self.method=='fixed':lead=velocity*(delay+life)+cam*delay
        else:
            # Iteratively account for a target moving closer or farther away.
            for _ in range(2):
                adjusted=relative+(motion+cam-hero)*delay+motion*life
                life=min(5.,norm(adjusted)/max(1.,speed))
            lead=motion*(delay+life)+cam*delay
        if self.learner is not None:lead=self.learner(self.features,lead/unit)*unit
        return point+cap(lead,.26*unit)

    def choose(self,t,jpeg,wh,centre,choices,default,keys):
        self.features=None;self.note={}
        size=np.array(wh,dtype=float)
        where=size*centre
        pts=np.asarray(choices,dtype=float)
        pts[:,:2]*=size
        found=self.locate(t,jpeg,where,pts)
        if found is None:return default,keys
        change,real,index=found
        screen,vel,counts,ds,hero,matched=self.update(t,size,where,change,real,index,pts)
        unit=min(self.field[2:])
        d=norm(screen-where)
        eligible=real if real.any() else np.ones(len(real),bool)
        rank=d-(counts>1)*.018*unit
        i=int(np.argmin(np.where(eligible,rank,np.inf)))
        point=self.point(unit,where,screen[i],vel[i],counts[i],ds[i],hero,real[i])
        aim=cast(where,point-where,self.field)
        self.note.update(using=1,visible_choice=bool(real[i]),frames=int(counts[i]),
            length=round(float(d[i]/unit),3),moving=bool(matched[i]),
            offset=np.rint(point-screen[i]).astype(int).tolist(),
            body=np.rint(where).astype(int).tolist(),now=np.rint(screen[i]).astype(int).tolist(),
            camera=np.round(self.cam,2).tolist(),rate=np.round(vel[i],2).tolist())
        return np.clip(aim/size,.002,.998),keys
