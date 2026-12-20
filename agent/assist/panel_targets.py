"""A small overview is useful only after it has agreed with the main view.
Detect a rectangular panel with a highlighted viewport, then look for
markers that agree with the player's apparent position on successive frames.
Only JPEGs and the regular pointer tool are used.
"""
import cv2
import numpy as np
from .aim_objects import scene_box

def norm(p):
    return np.sqrt((p*p).sum(-1))

def panels(image,field):
    x,y,w,h=map(int,field)
    gray=cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    proposals=[]
    for c in cv2.findContours(cv2.Canny(gray,25,50),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        l,t,b,f=cv2.boundingRect(c)
        if not (.05*h<=f<.25*h and .05*w<=b<.25*w):continue
        if min(l,w-l-b)>.11*w or min(t,h-t-f)>.11*h:continue
        aspect=abs(np.log((b*h)/(f*w)))
        ratio=cv2.contourArea(c)/(b*f)
        if ratio>.84 and aspect<.25:
            proposals.append((ratio-.35*aspect,(x+l,y+t,b,f)))
    for _,p in sorted(proposals,reverse=True)[:10]:yield p

def read(image,field,box,where):
    x,y,w,h=box
    edge=max(1,int(round(.028*min(w,h))))
    patch=image[y+edge:y+h-edge,x+edge:x+w-edge]
    if not patch.size:return
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    smooth=cv2.medianBlur(gray,5)
    low,high=np.quantile(smooth,[.18,.90])
    if high-low<7:return
    _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(smooth>.5*(high+low)))
    if len(stats)<2:return
    u,v,a,b,s=stats[1:][stats[1:,4].argmax()]
    if not (.23*w<=a<=.81*w and .23*h<=b<=.81*h and s>=.73*a*b):return
    if abs(np.log((a*field[3])/(b*field[2])))>.22:return
    # Search around the map location predicted by the main playfield.
    ext=np.array((a,b),float)
    rel=(where-field[:2])/field[2:]
    here=rel*ext+(u,v)
    top=np.maximum.reduce(cv2.split(patch))
    _,_,boxes,centers=cv2.connectedComponentsWithStats(np.uint8(top>=high+38))
    area=boxes[:,4]
    longest=boxes[:,2:4].max(1)
    shortest=boxes[:,2:4].min(1)
    ok=(area>=2)&(longest<=max(4,min(w,h)*.12))&(longest<=2.15*shortest)
    ok[0]=False
    if ok.sum()<2:return
    markers=centers[ok]
    gap=norm(markers-here)
    idx=int(gap.argmin())
    err=gap[idx]
    if err>max(2.65,min(a,b)*.095):return
    origin=markers[idx]
    delta=markers-origin
    # Reject tiny flecks, the player's marker, and nearby fragments.
    size=area[ok]
    useful=(size>=max(2,min(3,.48*size[idx])))&(norm(delta)>1.85)
    if not useful.any():return
    scale=np.mean(field[2:]/ext)
    return origin+(x+edge,y+edge),delta[useful]*scale,scale,float(err)

def as_direction(change):
    threshold=norm(change)*.42
    return [positive if dist>0 else negative for dist,(negative,positive) in zip(change,(('a','d'),('w','s'))) if abs(dist)>threshold]

def cast(x,delta,field):
    low=field[:2]+.036*field[2:]
    high=field[:2]+.964*field[2:]
    amount=np.where(delta>0,high-x,x-low)/np.maximum(.00001,np.abs(delta))
    # Keep the aim point in the play area, even for distant directions.
    return np.clip(x+delta*max(.0,min(1.,amount.min())),low,high)

class Overview:
    def __init__(self,mode='ray'):
        self.mode=mode
        self.panel=None
        self.field=None
        self.good=self.missing=self.matched=0
        self.search=0
        self.note={}
    def locate(self,t,image,where,options):
        if self.panel is None and t<self.search:return
        frame=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
        found=None
        if self.panel is not None:
            found=read(frame,self.field,self.panel,where)
            if found is None:
                self.missing+=1
                if self.missing>25:self.panel=None
                return
        else:
            self.field=np.asarray(scene_box(frame),float)
            self.search=t+12
            for box in panels(frame,self.field):
                found=read(frame,self.field,box,where)
                if found is not None:
                    self.good=self.matched=0
                    self.panel=box
                    break
            if not found:return
        self.missing=0
        anchor,change,scale,error=found
        self.alignment=anchor,scale
        self.good+=1
        # A second, non-player pair should agree before allowing a take-over.
        targets=where+change
        score=options[:,2]
        possible=(norm(options[:,:2]-where)>.047*self.field[3])&(score>=score.max()-1.73)
        correspondence=norm(targets[:,None,:]-options[None,:,:2]) + (~possible)[None,:]*1.e5
        nearest=correspondence.argmin(1)
        real=correspondence.min(1)<max(scale*1.76,.037*self.field[3])
        self.matched+=int(real.any())
        self.note=dict(ok=self.good,pairs=self.matched,mark=np.round(anchor,2).tolist(),
                       count=len(change),error=round(error,2),visible=int(real.sum()))
        if self.good<3 or self.matched<2:return
        return change,real,nearest
    def choose(self,t,jpeg,wh,centre,choices,default,keys):
        self.note={}
        size=np.array(wh,dtype=float)
        where=size*centre
        pts=np.asarray(choices,dtype=float)
        pts[:,:2]*=size
        found=self.locate(t,jpeg,where,pts)
        if found is None:return default,keys
        change,real,index=found
        lengths=norm(change)
        # Prefer the closest confirmed target over an extended trajectory.
        i=(lengths-(.067*self.field[3])*real).argmin()
        if real.any() and self.mode in ('ray','seek'):
            i=(lengths+(~real)*1.e6).argmin()
        vector=change[i]
        if real[i]:vector=pts[index[i],:2]-where
        point=cast(where,vector,self.field)
        d=norm(vector)/self.field[3]
        self.note.update(using=1,visible_choice=bool(real[i]),length=round(float(d),3),
                         direction=np.rint(vector).astype(int).tolist())
        if self.mode in ('seek','hunt') and d>.45 and not real.any():
            keys=as_direction(vector)
        return np.clip(point/size,.001,.999),keys
