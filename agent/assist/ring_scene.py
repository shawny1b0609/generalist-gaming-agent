"""Read objects in a circular playfield without assigning any fixed colours.

Positions are (turn, radial distance). A turn is a fraction of a full circle,
clockwise from the right. Radius one is the short screen half-axis.
"""
import numpy as np,cv2
from functools import lru_cache
from .aim_objects import scene_box

def wrap(x):return (x+.5)%1.-.5
TAU=np.pi*2.
SIDE=388
R=SIDE*.5

@lru_cache(1)
def coords():
    t=np.arange(256,dtype=np.float32)*TAU/256.
    d=np.arange(1,int(R*1.43)+2,dtype=np.float32)[:,None]
    x,y=np.meshgrid(np.arange(SIDE),np.arange(SIDE))
    radii=np.minimum(np.hypot(x-R,y-R).round().astype(np.int32),len(d)-1)
    return R+d*np.cos(t),R+d*np.sin(t),radii

def disk(jpeg):
    rgb=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    x,y,w,h=scene_box(rgb)
    n=min(w,h)
    cx,cy=x+w/2,y+h/2
    l,t=int(cx-n/2),int(cy-n/2)
    field=cv2.resize(rgb[t:t+n,l:l+n],(SIDE,SIDE),interpolation=cv2.INTER_AREA)
    center=tuple((cx*2,cy*2,.70*n))
    return field,center

def extract(image):
    # Remove the dominant tone of each ring independently, then retain thin
    # circular barriers separately from compact, filled sprites.
    mapx,mapy,r=coords()
    stripe=cv2.remap(image,mapx,mapy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT)
    background=np.partition(stripe,127,axis=1)[:,127]
    normal=background[r]
    dev=np.maximum.reduce(cv2.split(cv2.absdiff(image,normal)))
    threshold=np.clip(float(np.percentile(dev[::4,::4],96))*.46,29.,65.)
    inside=r<1.04*R
    mark=np.uint8((dev>threshold)&inside)
    # A narrow radial line may mark the playing field. Preserve small symbols
    # with interior area and discard wide parts touching a screen boundary.
    tiles=cv2.morphologyEx(mark,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    tiles=cv2.morphologyEx(tiles,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    count,idx,boxes,positions=cv2.connectedComponentsWithStats(tiles)
    result=[]
    for j in range(1,count):
        x,y,w,h,size=map(int,boxes[j])
        a,b=positions[j]-R
        radius=np.hypot(a,b)/R
        if not(.08<=radius<=1.05 and size>=26 and min(w,h)>=5):continue
        if size>R*R*.53:continue
        roi=np.s_[y:y+h,x:x+w]
        region=np.uint8(idx[roi]==j)
        mask=cv2.findNonZero(region)
        if mask is None:continue
        mx=mask[:,0,0]+x-R
        my=mask[:,0,1]+y-R
        turn=np.arctan2(b,a)/TAU
        angles=wrap(np.arctan2(my,mx)/TAU-turn)
        dist=np.hypot(mx,my)/R
        sw=angles.max()-angles.min()
        depth=dist.max()-dist.min()
        short,long=sorted(cv2.minAreaRect(mask)[1])
        contrast=cv2.mean(dev[roi],mask=region)[0]
        ratio=short/max(1.,long)
        density=size/max(1,w*h)
        bgr=cv2.mean(image[roi],mask=region)[:3]
        result.append([turn,radius,sw,depth,contrast/255.,ratio,density,size/(R*R),*bgr])
    data=np.array(result,np.float32).reshape(-1,11)
    if len(data)>80:data=data[np.argsort(-data[:,7])[:80]]
    return data,tiles

def observe(jpeg):
    field,center=disk(jpeg)
    f,mask=extract(field)
    return f,center
