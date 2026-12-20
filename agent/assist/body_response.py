"""Infer the effect of a directional key using ordinary play.
Separate the first frame of a press, its held part, and the release.
Images are discarded as soon as the short measurement is complete.
"""
import cv2,numpy as np
from .first_response import bursts,gray
from .moving_family import at_body
from .surface_units import play_area

def extent(image):
    # A uniform band in the middle of a canvas can be traversable.
    # Keep the second active area when both areas end at the same page edge.
    box=play_area(image)
    if box[0]==0 or box[1]==0:
        from .screen_extent import compact
        from PIL import Image
        larger=compact(Image.fromarray(image))
        if larger is not None:
            l,t,r,b=box
            x,y,u,v=map(round,larger)
            if x<=l+4 and y<=t+4 and u>=r-4 and v>=b-4:
                return min(x,l),min(y,t),max(u,r),max(v,b)
    return box

def image_at(jpg,box):
    a=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
    x,y,u,v=box
    return a[y:v,x:u]
def locate(frame,pattern,center=None,margin=0):
    x=y=0
    part=frame
    h,w=pattern.shape[:2]
    if center is not None:
        k,l=np.rint(center).astype(int)
        x=max(0,k-w-margin);y=max(0,l-h-margin)
        part=frame[y:l+h+margin,x:k+w+margin]
        if part.shape[0]<h or part.shape[1]<w:return None,0.
    a=cv2.matchTemplate(part,pattern,cv2.TM_CCOEFF_NORMED)
    _,prob,_,pt=cv2.minMaxLoc(a)
    return np.array((pt[0]+x+w*.5,pt[1]+y+h*.5),np.float32),float(prob)

def recognize(old,one,two,now,cmd):
    # Use the two ends of a performed two-frame pulse. Compare nearby
    # matches in actual pixels, including dim shapes on dark backgrounds.
    h,w=now.shape[:2]
    m=np.array([w,h],dtype=np.float32)
    gray_pics=[gray(img,w)for img in (old,two,now)]
    result=bursts(*gray_pics,cmd,2)
    if any(result['camera']):return
    axis=int(np.argmax(np.abs(cmd)))
    for v in result['values'][:4]:
        shift=np.array(v['shift'])
        if v['n']<2 or shift[axis]*cmd[axis]<1.5 or abs(shift[1-axis])>max(1.5,.26*abs(shift[axis])):continue
        found=at_body(now,v['xy']*m,v['size']*m)
        if not found:continue
        bounds,patch=found
        p=bounds[:2]
        prior,prob=locate(old,patch,p-shift,5)
        middle,conf=locate(one,patch,p-shift*.5,6)
        if min(conf,prob)<.53:continue
        delta=p-prior
        if np.linalg.norm(delta-shift)>max(2.,np.linalg.norm(shift)*.34):continue
        full=cmd[axis]*delta[axis]
        first=cmd[axis]*(middle-prior)[axis]
        if full<1.5 or first<.5 or first>full+1:continue
        # A constant-speed body should have moved about half way.
        # A tap moves once even though the key is held a second frame.
        if abs(first-full)<.65 and full>=2.:kind='edge'
        elif abs(first*2-full)<=max(1.2,.32*full):kind='hold'
        else:continue
        speed=full*2.
        return dict(shape=patch,body=p,first=float(first),total=float(full),kind=kind,
                    step=float(speed),confidence=round(float(min(conf,prob)),3))

class Inspect:
    def __init__(self,layout):
        self.layout=layout
        self.box=None
        self.prev=None
        self.last=0
        self.count=0
        self.found=None
        self.before=None
    def check(self,obs):
        from .lane_control import pulse
        if self.box is None:self.box=extent(cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR))
        now=image_at(obs.image,self.box)
        f=obs.frame
        history={int(round(s*obs.info['fps'])):b for s,b in obs.frames}
        if self.prev is not None and self.last+4==f:
            step=pulse(self.program,self.last,self.layout)
            if step is not None and step[1]==2:
                if f-3 in history and f-2 in history:
                    a=image_at(history[f-3],self.box)
                    b=image_at(history[f-2],self.box)
                    self.found=recognize(self.prev,a,b,now,step[0])
                    # On a press event some games draw the new position in the
                    # very first observation that acknowledges the key.
                    if self.found is None and self.before is not None:
                        pre=image_at(self.before,self.box)
                        self.found=recognize(pre,self.prev,a,b,step[0])
                        if self.found is not None:self.found['instant']=True
        self.before=history.get(f-1) if self.found is None else None
        self.count+=1
        self.last=f
        self.program=obs.program or []
        self.prev=None if self.found is not None else now
        return now
def four(keys,button,kind):
    if kind=='edge':
        return [dict(keys=a,buttons=[],duration_frames=1)for a in (keys+button,[],keys+button,[])]
    return [dict(keys=keys+button,buttons=[],duration_frames=2),dict(keys=keys,buttons=[],duration_frames=2)]
