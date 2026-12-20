"""Single-view object candidates with normalized positions and local appearance.
Palette and global location do not give an object its role. No game registry.
"""
import cv2,numpy as np
from dataclasses import dataclass

def play_area(view):
    h,w=view.shape[:2]
    whole=0,0,w,h
    corners=view[[0,0,-1,-1],[0,-1,0,-1]].astype(np.int16)
    border=np.concatenate([view[::3,0],view[::3,-1],view[0,::3],view[-1,::3]])
    edge=np.median(border,0)
    if (np.abs(border-edge).max(1)<14).mean()<.46:return whole
    delta=cv2.absdiff(view,tuple(map(int,edge))+(0,))
    m=(np.maximum.reduce(cv2.split(delta))>25).astype(np.uint8)
    # Exclude a distinct, full-width strip outside the play field, such
    # as a page masthead. Keep a full image if the field spans both sides.
    if m.mean()<.55:
        for axis in (m,m.T):
            left_right=(axis[:,0]>0)&(axis[:,-1]>0)&(axis.mean(1)>.94)
            if left_right.mean()<.22:axis[left_right,:]=0
    r=max(3,(min(w,h)//90)|1)
    mask=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((r,r),np.uint8))
    if mask.mean()<.04:return whole
    nc,_,boxes,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if nc<=1:return whole
    i=np.argmax(boxes[1:,4])+1
    x,y,a,b,n=map(int,boxes[i])
    if n>.65*mask.sum() and n>.56*a*b and min(a,b)>.19*min(w,h):
        return x,y,min(x+a,w),min(y+b,h)
    x,y,a,b=cv2.boundingRect(mask)
    if a<.2*w or b<.2*h:return whole
    return x,y,min(x+a,w),min(y+b,h)

def colorspace(pic):
    a,b,c=cv2.split(pic)
    return ((a.astype(np.int32)>>5)<<6)+((b.astype(np.int32)>>5)<<3)+(c.astype(np.int32)>>5)

def select(frame):
    # Extract candidates with both a scene-wide palette and local center-surround
    # contrast. Work within an already established frame to avoid margin objects.
    h,w=frame.shape[:2]
    u=min(h,w)
    codes=colorspace(frame)
    count=np.bincount(codes.ravel(),minlength=512)
    keys=np.argsort(count)[::-1]
    dominant=count[keys[0]]/(w*h)
    base=np.array([keys[0]>>6,(keys[0]>>3)&7,keys[0]&7],np.float32)*32.+15.5
    def distant(ref):
        d=cv2.absdiff(frame,tuple(map(float,ref))+(0,))
        return np.maximum.reduce(cv2.split(d))>43
    blur=max(7,(u//14)|1)
    context=cv2.blur(frame,(blur,blur))
    gap=np.maximum.reduce(cv2.split(cv2.absdiff(frame,context)))
    local=gap>32
    if dominant>.34:
        # Permit multiple large, flat bands of different colors in the background.
        fg=distant(base)
        for idx in keys[1:4]:
            if count[idx]<.103*w*h:break
            fg&=distant(np.array([idx>>6,(idx>>3)&7,idx&7])*32.+15.5)
        if fg.mean()>.31:fg=local
    else:
        fg=local
    binary=fg.astype(np.uint8)*255
    if u>=120:binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    # Join neighboring parts of a single sprite without closing the space between units.
    mask=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    total,region,boxes,pos=cv2.connectedComponentsWithStats(mask,connectivity=8)
    spots=[]
    indices=np.flatnonzero((boxes[:,4]>=max(5,(.004*u)**2))&(boxes[:,4]<(u*.18)**2))
    if len(indices)>128:indices=indices[np.argsort(-boxes[indices,4])[:128]]
    for i in indices:
        if i==0:continue
        x,y,a,b,n=map(int,boxes[i])
        if min(a,b)<2 or max(a,b)>u*.285 or n<.125*a*b:continue
        center=pos[i]
        select=np.s_[y:y+b,x:x+a]
        part=(region[select]==i).astype(np.uint8)
        tone=cv2.mean(frame[select],mask=part)[:3]
        texture=cv2.mean(gap[select],mask=part)[0]
        # The entire downstream state is smaller than a single row of pixels.
        spots.append([*(center+.5),a,b,*tone,n,texture])
    f=np.asarray(spots,np.float32).reshape(-1,9)
    f[:,:4]/=np.asarray([w,h,w,h],np.float32)
    f[:,4:7]/=255.
    f[:,7]/=w*h
    f[:,8]/=255.
    return f,dict(coverage=float(dominant),foreground=float(mask.mean()/255.),objects=len(f))

class Surface:
    """Anchor a screen rectangle, with no rolling history of frames."""
    def __init__(self):
        self.box=None
        self.hold=-1
    def view(self,jpeg,frame,scale=492):
        screen=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        h,w=screen.shape[:2]
        if self.box is None or frame>=self.hold:
            self.box=play_area(screen)
            self.hold=frame+48
        x,y,r,b=self.box
        field=screen[y:b,x:r]
        z=min(1.,scale/max(field.shape[:2]))
        if z<.999:field=cv2.resize(field,None,fx=z,fy=z,interpolation=cv2.INTER_AREA)
        return field
