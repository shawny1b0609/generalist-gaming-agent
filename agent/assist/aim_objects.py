"""Group visually similar sprites for point-and-shoot control.

The place of each group in a scene depends on the instructions and on the
presence of other groups. No named colors or title-specific coordinates.
"""
import cv2,numpy as np

def scene_box(image):
    h,w=image.shape[:2]
    edge=np.concatenate((image[:,0],image[:,-1],image[0],image[-1]))
    matte=np.median(edge,0)
    if (np.abs(edge-matte).max(-1)<6.).mean()>.9:
        delta=cv2.absdiff(image,tuple(map(float,matte))+(0,))
        mask=(np.maximum.reduce(cv2.split(delta))>6).astype(np.uint8)
        x,y,a,b=cv2.boundingRect(mask)
        inside=mask[y:y+b,x:x+a]
        if min(a/w,b/h)>.2 and inside.mean()>.3:return x,y,a,b
    return 0,0,w,h

def scales(field):
    h,w=field.shape[:2]
    u=min(w,h)
    # A flat background and a textured one have different suitable contrasts.
    small=field[::4,::4]
    mono=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    ranked=np.bincount((mono>>4).ravel(),minlength=16)
    bg=ranked.argmax()
    tone=np.median(small[(mono>>4)==bg],0)
    delta=cv2.absdiff(field,tuple(map(float,tone))+(0,))
    contrast=np.maximum.reduce(cv2.split(delta))
    size=max(7,(u//12)|1)
    detail=np.maximum.reduce(cv2.split(cv2.absdiff(field,cv2.blur(field,(size,size)))))
    clean=np.mean(contrast[::3,::3]>44)<.2
    high=contrast if clean else detail
    ref=np.histogram(high[::3,::3],bins=256,range=(0,256))[0].cumsum()
    cutoff=np.clip(np.searchsorted(ref,.989*ref[-1])*.54,38,93)
    return high,detail,clean,cutoff

def extract(field):
    h,w=field.shape[:2]
    u=min(h,w)
    high,detail,clean,cutoff=scales(field)
    binary=(high>=cutoff).astype(np.uint8)
    if not clean:
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    r=max(3,round(.015*u)|1)
    closed=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r)))
    count,indices,boxes,positions=cv2.connectedComponentsWithStats(closed,connectivity=8)
    x,y,a,b,n=boxes.T
    near=np.minimum(a,b)
    far=np.maximum(a,b)
    valid=(near>=max(4,.01*u))&(near>=.46*far)&(far<.16*u)&(n>.16*a*b)
    ix=np.flatnonzero(valid)
    ix=ix[ix!=0]
    if len(ix)>120:ix=ix[np.argsort(-n[ix])[:120]]
    items=[]
    for j in ix:
        left,top,wide,high0,area=map(int,boxes[j])
        sl=np.s_[top:top+high0,left:left+wide]
        mask=((indices[sl]==j)&(binary[sl]>0)).astype(np.uint8)
        color=cv2.mean(field[sl],mask=mask)[:3]
        power=cv2.mean(high[sl],mask=mask)[0]
        texture=cv2.mean(detail[sl],mask=mask)[0]
        if texture<17:continue
        items.append([left+wide*.5,top+high0*.5,wide,high0,*color,area,power,texture])
    return np.array(items,np.float32).reshape(-1,10),clean

def roles(f,u):
    if len(f)==0:return np.empty((0,3),np.float32)
    size=np.sqrt(f[:,2]*f[:,3])
    ratio=np.minimum(f[:,2],f[:,3])/np.maximum(f[:,2],f[:,3])
    # Repeat evidence for sprites of the same family. Color comparisons are
    # relative within this scene. Unlike a palette index they need no labels.
    y=np.concatenate((f[:,4:7]/71.,np.log(size[:,None])/.34,ratio[:,None]/.31),-1)
    repeat=(np.exp(-np.sum((y[:,None]-y[None,:])**2,-1)*.5).sum(1)-1).clip(0,12)
    mark=ratio**1.6*np.minimum(1.,size/(.034*u))*np.sqrt(f[:,9]/98.)
    # Extreme edges often contain labels. Do not suppress all edge sprites.
    repeated=mark*(.5+np.log1p(repeat))
    distinct=mark*np.sqrt(f[:,7])/(1.+repeat)**1.4
    return np.stack([repeated,distinct,repeat],1)

def sense(jpeg):
    image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    x,y,w,h=scene_box(image)
    field=image[y:y+h,x:x+w]
    objects,flat=extract(field)
    a=roles(objects,min(w,h))
    return objects,a,np.array([x,y,w,h,image.shape[1],image.shape[0]],np.float32),flat
