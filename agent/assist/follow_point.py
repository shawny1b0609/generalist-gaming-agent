"""Look for an object a player once pointed to on the visible game surface.
The point is supplied by an image model or a controller. Keep patches within
one play session. Do not infer that a match means a controllable object.
"""
import cv2
import numpy as np

def reduce_view(pic,limit=416):
    h,w=pic.shape[:2]
    z=min(1.,limit/max(h,w))
    if z<.999:pic=cv2.resize(pic,(round(w*z),round(h*z)),interpolation=cv2.INTER_AREA)
    return pic.astype(np.uint8,copy=False)

def channel(pic,mode='rgb'):
    if mode=='rgb':return pic
    if mode=='gray':return cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY)
    # Keep signed deviations from the immediate surroundings. A global
    # change to background colour should have little effect on this part.
    lo=cv2.blur(pic,(9,9))
    d=cv2.addWeighted(pic,.72,lo,-.72,128.)
    return d

def read_patch(pic,xy,radius):
    h,w=pic.shape[:2]
    x,y=map(int,np.rint(xy))
    if not(0<=x<w and 0<=y<h):return
    l=max(0,x-radius);t=max(0,y-radius)
    p=pic[t:min(h,y+radius+1),l:min(w,x+radius+1)].copy()
    if min(p.shape[:2])<4:return
    return p,(x-l,y-t)

def search(pic,pattern,offset,rule='center'):
    h,w=pic.shape[:2];m,n=pattern.shape[:2]
    if min(h-m,w-n)<0:return
    method=cv2.TM_CCOEFF_NORMED if rule=='center' else cv2.TM_SQDIFF_NORMED
    s=cv2.matchTemplate(pic,pattern,method)
    if rule=='color':s=1.-s
    _,top,_,(bx,by)=cv2.minMaxLoc(s)
    if not np.isfinite(top):return
    s[max(by-m//2,0):by+m//2+1,max(0,bx-n//2):bx+n//2+1]=-2.
    second=cv2.minMaxLoc(s)[1]
    return (bx+offset[0],by+offset[1]),round(top,5),round(top-second,5)

def unambiguous(pic,source,xy):
    """Single reply or None. All coordinates are raw pixels on equal surfaces.
    A matching flat patch or two equally convincing matches carry no identity.
    """
    if pic is None or source is None or source.shape!=pic.shape:return None
    group=read_patch(source,xy,4)
    if group is None:return None
    patch,offset=group
    if max(cv2.meanStdDev(patch)[1].ravel())<7:return None
    first=search(pic,patch,offset,'color')
    if first is not None:
        point,score,gap=first
        if score>=.84 and gap>=.008:return point
    # A larger template can distinguish characters with a similar solid core.
    # Keep the centre of that patch tied to the original small feature.
    wide=read_patch(source,xy,9)
    if wide is None:return None
    second=search(pic,*wide,'center')
    if second is None:return None
    (x,y),score,gap=second
    if score<.75 or gap<.065:return None
    current=read_patch(pic,(x,y),4)
    if not current or current[0].shape!=patch.shape:return None
    if np.mean(cv2.absdiff(current[0],patch))>34.:return None
    return x,y
