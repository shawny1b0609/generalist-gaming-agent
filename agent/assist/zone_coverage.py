"""Place an object on an open area near a visible route.
No game coordinates, colours or fixed orientation are supplied.
"""
import cv2
import numpy as np
from collections import Counter

def tones(im,maximum=7):
    # Estimate uniform regions. Do not assume one hue means a path.
    cols=im[::4,::4].reshape(-1,3).astype(np.int32)//8
    s=np.bincount(cols[:,0]*1024+cols[:,1]*32+cols[:,2])
    result=[]
    for i in np.argsort(-s)[:60]:
        if s[i]<len(cols)*.012 or len(result)>=maximum:break
        point=np.array((i//1024,i//32%32,i%32))*8+4
        if not any(np.max(abs(point-q))<25 for q in result):result.append(point)
    return result
def identify(im):
    h,w=im.shape[:2]
    factor=max(h,w)/512
    thumb=cv2.resize(im,(round(w/factor),round(h/factor)),interpolation=cv2.INTER_AREA)
    candidates=[]
    for q in tones(thumb):
        mask=cv2.inRange(thumb,tuple(map(int,q-13)),tuple(map(int,q+13)))
        filled=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
        if .038<filled.mean()<.79:candidates.append((q,filled))
    options=[]
    for base,free in candidates:
        for tone,track in candidates:
            if np.max(abs(tone-base))<24 or track.sum()>free.sum()*1.19:continue
            mark=(track|free)
            y,x=np.where(mark)
            x0,x1=np.percentile(x,[.65,99.35])
            y0,y1=np.percentile(y,[.65,99.35])
            aw,ah=x1-x0+1,y1-y0+1
            if min(aw,ah)<77:continue
            # Connected route spans the play area, most of the surrounding
            # margin is legal ground. Diverse cross-sections favour paths.
            patch=track[int(y0):int(y1)+1,int(x0):int(x1)+1]
            dens=mark.sum()/(aw*ah)
            xcross=(np.count_nonzero(np.diff(patch,axis=1),1)>=2).mean()
            ycross=(np.count_nonzero(np.diff(patch,axis=0),0)>=2).mean()
            if dens<.64 or xcross+ycross<.53:continue
            grid=np.median([np.diff(np.flatnonzero(np.diff(row))).mean()for row in patch[::7]if np.count_nonzero(np.diff(row))>2]or[0])
            if grid<4:continue
            # Most frequent run length, independent of the number of cells.
            lengths=Counter()
            for row in [*patch[::5],*patch.T[::5]]:
                cuts=np.flatnonzero(np.diff(row))
                for v in np.diff(cuts):
                    if 5<=v<=min(aw,ah)/3:lengths[round(v/2)*2]+=1
            if not lengths:continue
            size=lengths.most_common(1)[0][0]
            quality=dens*(xcross+ycross)*(mark.mean()**.5)
            options.append((quality,base,tone,free,track,size,factor))
    if not options:return
    return max(options,key=lambda q:q[0])

class Positions:
    """Greedy coverage of an observed track, updated with actual occupancy."""
    def __init__(self,im):
        self.tried=[]
        self.ready=False
        match=identify(im)
        if match is None:return
        self.quality,self.base,self.tone,free,path,size,self.factor=match
        self.size=size
        self.shape=(free.shape[1],free.shape[0])
        # Prefer positions in the interior of an open area. Rank by how much
        # of the nearby route would be covered, with diminishing returns.
        distance=cv2.distanceTransform(free.astype(np.uint8),cv2.DIST_L2,3)
        radius=max(1,int(.31*size))
        support=(distance>radius)&(distance>=cv2.dilate(distance,np.ones((radius,radius),np.uint8)))
        support=cv2.dilate(support.astype(np.uint8),np.ones((3,3),np.uint8))
        y,x=np.where(support)
        if not len(x):return
        self.coords=np.stack([x,y],1)
        self.cover=cv2.GaussianBlur(path.astype(np.float32),(0,0),1.15*size)[y,x]
        self.ready=bool(self.cover.max()>.23)
    def choose(self,im):
        if not self.ready:return
        thumb=cv2.resize(im,self.shape,interpolation=cv2.INTER_AREA)
        hit=cv2.inRange(thumb,tuple(map(int,self.base-20)),tuple(map(int,self.base+20)))
        ok=cv2.blur(hit,(int(.55*self.size),)*2)[self.coords[:,1],self.coords[:,0]]>162
        value=self.cover.copy()
        value[~ok]=-1
        if len(self.tried)>24:self.tried=self.tried[-16:]
        for j,p in enumerate(self.tried[::-1]):
            dist2=np.sum((self.coords-p)**2,axis=1)/float(self.size**2)
            value-=np.exp(-dist2*.27)*(.44/(1+j*.20))
            value[dist2<.67]=-1
        if value.max()<=0.05:
            if not self.tried:return
            self.tried.clear()
            return self.choose(im)
        p=self.coords[value.argmax()]
        self.tried.append(p)
        return tuple(map(int,(p+.5)*self.factor))
