"""Re-find pieces using only color differences learned in the current game.
A near-contact can merge silhouettes that are very different colors. Use
the single-scene role dictionary to ask whether the two parts remain visible.
"""
import cv2,numpy as np
def polar(bgr):
    h,s,v=cv2.cvtColor(np.uint8(np.clip(bgr,0,255)).reshape(1,1,3),cv2.COLOR_BGR2HSV)[0,0]
    return int(h),int(s),int(v)
def proposal(role):
    raw=np.array(role['raw'])[0]
    w,h=raw[2:4]
    hue,s,b=polar(raw[4:7])
    if s<76 or b<42 or min(w,h)<4:return
    return hue,s,b,float(w),float(h)
def separate(a,b):
    return min((a-b)%180,(b-a)%180)
def masks(hsv,spec,width):
    h,s,b=spec[:3]
    c=int(max(48,s*.47))
    v=int(max(32,b*.45))
    a=cv2.inRange(hsv,(max(0,h-width),c,v),(min(179,h+width),255,255))
    if h-width<0:a|=cv2.inRange(hsv,(h+180-width,c,v),(179,255,255))
    elif h+width>179:a|=cv2.inRange(hsv,(0,c,v),(h+width-180,255,255))
    return a
def components(hsv,spec,width):
    w,h=spec[3:]
    mask=masks(hsv,spec,width)
    side=max(1,round(min(w,h)*.22)|1)
    if side>1:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((side,side),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    if n==1:return np.empty((0,6))
    x,y,s,t,area=stats[1:].astype(np.float32).T
    ok=(s>.44*w)&(t>.44*h)&(s<1.82*w)&(t<1.82*h)&(area>.09*w*h)
    size=(s*s+t*t)**.5*.31
    score=np.hypot(np.log(s/w),np.log(t/h))+.1/s*t
    v=np.stack([x+s*.5,y+t*.5,size,score,s,t],1)[ok]
    return v[np.argsort(v[:,3])[:40]]
class Palette:
    def __init__(self,roles):
        found={k:v for k,r in roles.items()if (v:=proposal(r))}
        self.specs={}
        for key,values in found.items():
            margin=min([separate(values[0],v[0]) for k,v in found.items()if k!=key]+[90])
            if margin<13:continue
            self.specs[key]=(values,min(12,int(.44*margin)))
    def describe(self,image,box):
        if not self.specs:return {}
        im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        x,y,w,h=map(int,box[:4])
        hsv=cv2.cvtColor(im[y:y+h,x:x+w],cv2.COLOR_BGR2HSV)
        return {k:components(hsv,*spec)for k,spec in self.specs.items()}

class Recover:
    def __init__(self,roles):
        self.palette=Palette(roles)
        self.known={}
        self.use={}
        self.gain={}
    def repair(self,image,box,pieces,unit):
        groups=self.palette.describe(image,box)
        for key in ('self','collect','avoid'):
            if key not in groups:continue
            a=groups[key][:,:4].astype(float)
            if len(a)==0:continue
            a[:,:3]/=unit
            b=pieces.get(key,np.empty((0,4)))
            if key=='self':a=a[:1]
            # Reject weak, fragmented or excessively large alternate shapes.
            a=a[a[:,3]<( .55 if key=='self' else .77 )]
            if len(a)==0:continue
            self.use[key]=self.use.get(key,0)+1
            size=np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=-1)
            paired=(size<.93*np.maximum(a[:,None,2],b[None,:,2])).any(1)
            hits,total=self.known.get(key,(0.,0.))
            if len(b):
                hits=hits*.994+int(paired.sum())
                total=total*.994+len(a)
                self.known[key]=(hits,total)
            if total<3 or hits<.56*total:continue
            if key=='self' and len(b) and b[0,3]>1.2 and a[0,3]<.33 and not paired.any():b=b[:0]
            if key!='avoid' and (len(b) or len(a)>1):continue
            new=a[~paired]
            if not len(new):continue
            self.gain[key]=self.gain.get(key,0)+len(new)
            pieces[key]=np.concatenate([b,new])
        return pieces
