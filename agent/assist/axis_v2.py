"""Read a corridor or incoming objects, then plan several short actions on the free axis.
The controller sees only the description, controls and game frames.
"""
import itertools as _ax_it
import re as _ax_re
import numpy as _ax_np
import cv2 as _ax_cv
from gga.protocol import Action as _ax_action

def _axis_info(info):
    c=info.get('controls','').lower()
    text=info.get('description','').lower()+' '+c
    word=lambda x,s:bool(_ax_re.search(r'\b(?:'+x+r')\b',s))
    if not word('arrows?|arrow keys',c):return
    if word('aim|shoot|attack|fire|build|match|turns|choose|collect|colored|colour|multiplayer|sideways jump',text):return
    lr=word('left',c) and word('right',c)
    ud=word('up',c) and word('down',c)
    if lr and not ud and word('dodge|avoid|survive|stay alive',text) and word('fall|falling|ceiling|drops?|rain|descending|from above',text):
        return 'objects',('ArrowLeft','ArrowRight')
    if ud and not lr and word('runner|passage|avoid|through|fly|tunnel|hazards?|dodge',text):
        return 'corridor',('ArrowUp','ArrowDown')

def _ax_region(img):
    # Inside a flat margin, find a contrasting rectangular game area.
    cv,np=_ax_cv,_ax_np
    h,w=img.shape[:2]
    thumb=img[::3,::3].copy()
    corners=thumb[[0,0,-1,-1],[0,-1,0,-1]]
    color=np.median(corners,axis=0)
    off=np.abs(corners-color).max(1)
    if (off<14).sum()>=3:
        x,y,ww,hh=cv.boundingRect((np.abs(thumb.astype(np.int16)-color.astype(np.int16)).max(2)>25).astype('u1'))
        if min(ww,hh)>30 and ww*hh>thumb.shape[0]*thumb.shape[1]*.027:
            x,y=max(0,x*3-1),max(0,y*3-1)
            return x,y,min(w,x+ww*3),min(h,y+hh*3)
    return 0,0,w,h

def _axis_band(img):
    # A wide band whose transverse boundaries are visible at almost every point.
    cv,np=_ax_cv,_ax_np
    h,w=img.shape[:2]
    ends=img[[int(h*.045),int(h*.95)],::5,:].reshape(-1,3)
    ink=np.median(ends,axis=0).astype('i2')
    if np.percentile(np.abs(ends-ink).max(1),78)>23:return
    dist=cv.absdiff(img,tuple(int(x) for x in ink))
    mask=(cv.max(cv.max(dist[:,:,0],dist[:,:,1]),dist[:,:,2])>42).astype('u1')
    n,idx,stats,centers=cv.connectedComponentsWithStats(mask)
    if n<2:return
    k=1+int(stats[1:,4].argmax())
    x,y,bw,bh,pixels=stats[k]
    if bw<w*.89 or not (h*w*.065<pixels<h*w*.78):return
    path=idx==k
    top=path.argmax(0)
    bottom=h-1-path[::-1].argmax(0)
    thickness=bottom-top
    if (thickness>h*.045).mean()<.95 or np.median(thickness)>h*.65:return
    # A small isolated silhouette inside the band at its entry end.
    limit=int(w*.39)
    inner=(np.arange(h)[:,None]>top[:limit]+1)&(np.arange(h)[:,None]<bottom[:limit]-1)
    holes=inner&~path[:,:limit]
    n,idx,stats,centers=cv.connectedComponentsWithStats(holes.astype('u1'))
    opts=[]
    for (rx,ry,rw,rh,a),(u,v) in zip(stats[1:].tolist(),centers[1:]):
        if .008*h<max(rw,rh)<.14*h and a>=6 and min(rw,rh)>=2 and .17<rw/rh<5.0 and a>=.22*rw*rh:
            opts.append((a/(.1+u/w),float(u),float(v),float(rh)))
    if not opts:return
    _,x,y,size=max(opts)
    return x,y,size,np.array([top,bottom],np.float32)

def _ax_objects(img):
    # Directions are normalized: the image advances from right to left.
    cv,np=_ax_cv,_ax_np
    h,w=img.shape[:2]
    sample=img[::8,::8].reshape(-1,3)
    base=np.median(sample,axis=0).astype('i2')
    diffuse=np.percentile(np.abs(sample-base).max(1),70)
    if diffuse>65:return
    delta=cv.absdiff(img,tuple(int(v) for v in base))
    dist=cv.max(cv.max(delta[:,:,0],delta[:,:,1]),delta[:,:,2])
    mask=(dist>max(36,2.2*diffuse)).astype('u1')
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),'u1'))
    n,idx,stats,centers=cv.connectedComponentsWithStats(mask)
    if n>400:return
    objects=[]
    for i,((rx,ry,a,b,m),(u,v)) in enumerate(zip(stats[1:].tolist(),centers[1:]),1):
        if .016*h<=b<.21*h and .014*w<=a<.2*w and .25<a/b<3.5 and m>=a*b*.26:
            crop=img[ry:ry+b,rx:rx+a]
            avg=cv.mean(crop,(idx[ry:ry+b,rx:rx+a]==i).astype('u1'))[:3]
            objects.append((float(u),float(v),float(a),float(b),np.array(avg)))
    return objects if 1<=len(objects)<80 else None

class AxisNavigator:
    def __init__(self,profile,info):
        self.kind,self.keys=profile
        c=info.get('controls','').lower()
        self.start=next((s for s in ('Space','Enter')if _ax_re.search(r'\b'+s.lower()+r'\b[^.;]{0,32}\b(?:start|restart|retry|play)\b',c)),None)
        self.reset_view()
        self.tries=0
        self.last_valid=0.
        self.start_time=-3.
        self.crop=None
        self.count=0
        self.handed=False
    def reset_view(self):
        self.objects=[]
        self.appearance=None
        self.curr=None
        self.limits=None
        self.speed=None
        self.prior=0
        self.scroll=0.
        self.cmd=0
        self.t=-10.
    def control(self,v,skill,meta):
        keys=[self.keys[int(v>0)]] if v else []
        return _ax_action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_frames=4)]),dict(skill=skill,**meta))
    def steering(self,img,dt):
        cv,np=_ax_cv,_ax_np
        h,w=img.shape[:2]
        if self.kind=='corridor':
            result=_axis_band(img)
            if result is None:return
            x,y,size,limits=result
            if self.limits is not None and limits.shape==self.limits.shape:
                cut=int(w*.4)
                start=min(int(w*.07),int(x))
                sample=limits[:,start:start+cut]
                if np.std(sample,1).max()>h*.015:
                    val=cv.matchTemplate(self.limits,sample,cv.TM_SQDIFF)
                    diff,_,(shift,_),_=cv.minMaxLoc(val)
                    speed=(shift-start)/dt
                    if w*.002<=speed<w*.13 and diff/(2*cut)<(.035*h)**2:
                        self.scroll=speed
            self.limits=limits
            scroll=self.scroll or w*.026
            maxf=int((w-x-3)/scroll)
            if maxf<6:return
            future=np.arange(5,min(24,maxf)+1)
            offsets=np.minimum(w-1,np.rint(future*scroll+x).astype('i4'))
            low=limits[0,offsets]
            high=limits[1,offsets]
            if not self.speed:self.speed=h*.005
            drift=self.cmd
            if self.curr is not None:
                move=(y-self.curr)/dt
                if .001*h<abs(move)<h*.048:
                    self.speed=.45*self.speed+.55*abs(move)
                    if not drift:drift=int(np.sign(move))
            # Some games keep the last velocity. Use an idle key only before motion.
            choices=(-1,1) if drift else (-1,0,1)
            lead=drift*self.speed*4
            self.curr=y
            extra=(low,high,max(.012*h,size*.6))
        else:
            objs=_ax_objects(img)
            if not objs:return
            possible=[]
            for i,(u,v,a,b,color) in enumerate(objs):
                if u>w*.185 or u>a*1.75:continue
                cost=abs(v-h*.5)/h*.24+u/w
                if self.appearance is not None:
                    appearance,rt=self.appearance
                    cost+=float(np.linalg.norm(color-appearance))/72+abs(b-rt)/rt
                    if self.curr is not None:cost+=abs(v-self.curr)/h
                elif u<.33*a:cost+=.5
                possible.append((cost,i))
            if not possible:return
            index=min(possible)[1]
            x,y,length,size,appearance=objs[index]
            if self.appearance is None:self.appearance=(appearance,size)
            if not self.speed:self.speed=h*.018
            if self.curr is not None and self.prior and abs(abs(y-self.curr)-self.speed*dt)<h*.06:
                measured=(y-self.curr)*self.prior/dt
                if .003*h<measured<.055*h:self.speed=.58*measured+.42*self.speed
            lead=self.cmd*self.speed*4
            self.curr=y
            extra=[]
            for i,(u,v,a,b,color) in enumerate(objs):
                if i==index or u<x-length:continue
                matches=[(abs(ov-v)+.03*abs(ou-u-w*.017*dt),ou,os)for ou,ov,os,_ in self.objects
                         if abs(ov-v)<max(5.,.32*b) and 0<ou-u<dt*w*.086]
                speed=w*.022
                if matches:
                    _,ou,prev=min(matches)
                    speed=(ou-u)/dt
                extra.append((u,v,speed,(size+b)*.47))
            self.objects=extra
            choices=(-1,0,1)
            future=np.arange(5,25)
        # Predict where the already-issued command ends. Compare paths from there.
        actions=np.array(list(_ax_it.product(choices,repeat=5)),np.float32)
        movement=actions[:,(future-5)//4]
        pos=y+lead+movement.cumsum(1)*self.speed
        time=np.exp(-.082*(future-5))
        margin=np.minimum(pos,h-pos)
        if self.kind=='corridor':
            low,high,r=extra
            clearance=np.minimum(pos-low,high-pos)-r
            losses=.09*((pos-(low+high)*.5)/(.03*h))**2+np.clip(1-clearance/(.04*h),0,3)**2
            losses+=25*(clearance<0)
        else:
            clearance=margin-size*.52
            losses=.014*((pos-h*.5)/(.39*h))**2+np.clip(1-clearance/(.07*h),0,4)**2
            for u,v,speed,r in extra:
                dx=np.abs(u-x-speed*future)
                if dx.min()>length*1.6:continue
                dy=np.abs(pos-v)
                near=np.maximum(dx/length,dy/r)
                losses+=2.8*np.maximum(1.52-near,0)**2+32*(near<1.03)
            losses+=35*(clearance<0)
        score=(losses*time).sum(1)+.024*(actions**2).sum(1)
        v=int(actions[score.argmin(),0])
        return v,dict(p=round(y/h,4),rate=round(self.speed/h,4),ahead=round(self.scroll/w,4),dir=v)
    def step(self,obs):
        if self.handed:return
        t=float(obs.elapsed_s)
        dt=max(1,round(20*(t-self.t)))
        if dt>10:self.reset_view()
        cv,np=_ax_cv,_ax_np
        img=cv.imdecode(np.frombuffer(obs.image,np.uint8),1)
        if self.crop is None:self.crop=_ax_region(img)
        x,y,x1,y1=self.crop
        img=img[y:y1,x:x1]
        if self.kind=='objects':img=cv.rotate(img,cv.ROTATE_90_CLOCKWISE)
        result=self.steering(img,dt)
        if result is not None:
            v,meta=result
            self.last_valid=t
            self.t=t
            self.count+=1
            self.tries=0
            self.prior,self.cmd=self.cmd,v
            return self.control(v,'avoid-'+self.kind,meta)
        self.reset_view()
        self.crop=None
        if t-self.last_valid>7 or self.tries>6:
            self.handed=True
            return
        if self.start and t-self.start_time>.8:
            self.tries+=1
            self.start_time=t
            return _ax_action('sequence',dict(steps=[dict(keys=[self.start],buttons=[],duration_frames=2),dict(keys=[],buttons=[],duration_frames=0)]),dict(skill='axis-start'))
        return _ax_action('skip',{},dict(skill='axis-watch'))
