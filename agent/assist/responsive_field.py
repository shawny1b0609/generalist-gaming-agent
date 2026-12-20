"""Locate a continuous play surface and keep track of a controlled object.
Use one current image. Evidence from earlier observations is stored as a short
object table, estimated motion, and a single likely controlled-object record.
"""
import cv2,numpy as np
from .surface_units import Surface,play_area
from .control_trace import Trace,different,shortlist

def foreground_panel(frame):
    # A screenshot can contain a web page with rules on either side of the
    # playfield. A large uniform playing surface may be separated by a frame.
    x,y,r,b=box=play_area(frame)
    view=frame[y:b,x:r]
    h,w=view.shape[:2]
    if min(h,w)<50:return box
    ref=np.median(view[::3,::3],axis=(0,1))
    diff=np.maximum.reduce(cv2.split(cv2.absdiff(view,tuple(ref)+(0,))))
    mask=diff<27
    if mask.mean()<.38:return box
    def side(axis):
        signal=axis.mean(1)
        take=np.flatnonzero(signal>.46)
        if not take.size:return 0,len(signal)
        a,c=take[0],take[-1]+1
        if c-a<.51*len(signal):return 0,len(signal)
        # A sharp boundary and many excluded pixels all the way to either
        # edge distinguish panels from padding within the playfield.
        if a==0 or signal[:a].mean()>.12:a=0
        if c==len(signal)or signal[c:].mean()>.12:c=len(signal)
        return int(a),int(c)
    L,R=side(mask.T)
    T,B=side(mask)
    clipped=mask[T:B,L:R]
    if clipped.mean()<max(.61,mask.mean()+.115)or clipped.size<.44*mask.size:return box
    return x+L,y+T,x+R,y+B

class Panel(Surface):
    def view(self,jpeg,frame,scale=510):
        screen=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        if self.box is None or frame>=self.hold:
            candidate=foreground_panel(screen)
            if self.box is None or max(abs(a-b)for a,b in zip(self.box,candidate))>9:
                self.box=candidate
            self.hold=frame+144
        x,y,r,b=self.box
        field=screen[y:b,x:r]
        scale=min(1.,scale/max(field.shape[:2]))
        if scale<.999:field=cv2.resize(field,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        return field

class Attached(Trace):
    """Position tracking and motion estimation are separate decisions. A car
    that briefly moves along the right axis should not become the player.
    """
    def reset(self):
        super().reset()
        self.anchor=None
        self.estimate=None
        self.lost=0
        self.certain=0
        self.speeds=[[],[]]
        self.sample=None
    def update(self,x,frame,pending):
        dt=(frame-self.t)/4
        old=self.prev
        previous=self.vector.copy()
        last=self.estimate
        s=super().update(x,frame,pending)
        if s is None:return None
        f=s['f']
        controlled=np.any(previous)
        v=np.asarray(previous)
        if self.anchor is None:
            i=s['me']
            if self.proof and self.belief>1.4 and controlled:
                self.anchor=f[i].copy()
                self.estimate=f[i,:2].copy()
                self.certain=1
        else:
            expected=np.clip(last+v*dt*self.stride,0.,1.)
            error=np.linalg.norm(f[:,:2]-expected,axis=1)
            shape=different(f,self.anchor)
            unit=np.clip(np.mean(self.anchor[2:4]),.01,.09)
            delta=np.linalg.norm(f[:,:2]-last,axis=1)
            score=shape+np.minimum(error/(unit+.013),3.8)*.77+.07*np.minimum(delta/.04,2.)
            i=int(score.argmin())
            if score[i]>3.1 or (error[i]>.16 and shape[i]>.32):
                self.lost+=1
                if self.lost>=6:
                    self.anchor=None
                    self.estimate=None
                    self.certain=0
                    return s
                # Preserve the identity while an obstacle overlaps the player.
                # Insert the short projected track for this observation only.
                self.estimate=expected
                ghost=self.anchor.copy()
                ghost[:2]=expected
                j=len(f)
                s.update(f=np.concatenate([f,ghost[None]]),me=j,
                         flow=np.concatenate([s['flow'],np.zeros((1,2),np.float32)]),
                         steady=np.r_[s['steady'],0.],age=np.r_[s['age'],self.certain],
                         confidence=np.r_[s['confidence'],1.])
            else:
                self.estimate=f[i,:2].copy()
                s['me']=i
                self.belief=round(float(4.-score[i]),4)
                if self.lost==0 and controlled and shape[i]<1.5:
                    obs=(f[i,:2]-last)/dt
                    correct=(v*obs>0.003)
                    moved=np.linalg.norm(obs)
                    residual=np.linalg.norm(obs-np.dot(obs,v)*v/max(.01,np.square(v).sum()))
                    response=bool(correct.any()and residual<.006+.32*moved and moved<.29)
                    if response:
                        self.anchor=.93*self.anchor+.07*f[i]
                        self.certain=min(25,self.certain+1)
                        for a in range(2):
                            if correct[a] and abs(v[a])>.2:
                                self.speeds[a]=(self.speeds[a]+[abs(float(obs[a]/v[a]))])[-17:]
                    elif min(np.minimum(last,1.-last))>.06:
                        self.certain-=1
                        if self.certain<-1:
                            self.anchor=None
                            self.estimate=None
                            self.certain=0
                            self.speeds=[[],[]]
                self.lost=0
                if self.certain>2:s['confidence'][i]=max(2.,s['confidence'][i])
            self.template=self.anchor
        for a,h in enumerate(self.speeds):
            if len(h)>=2:self.stride[a]=np.clip(np.median(h),.007,.32)
        s['scale']=self.stride.copy()
        s['attached']=self.certain
        s['lost']=self.lost
        return s
