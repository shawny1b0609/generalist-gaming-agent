"""Use an observed object's local contrast mask as a small template.
It estimates centers even when a connected component includes two things.
Hue, shape, and scale are per episode. Discard all templates at reset.
"""
import numpy as np,cv2
from .episode_palette import Palette,masks

def norm(q):
    return np.sqrt((q*q).sum(-1))

class Example:
    def __init__(self,spec,priority=False):
        self.priority=priority
        self.spec,self.width=spec
        self.size=np.array(self.spec[3:],float)
        self.radius=float(norm(self.size))*.31
        self.pad=int(np.ceil(self.size.max()*.59))
        self.good=0
        self.template=None
    fast=False
    def observe(self,mask,known):
        n=self.pad
        if self.good>=12:return
        for x,y,r,score in known:
            if self.good>=12:break
            if abs(r/self.radius-1)>.27 or score>1.22:continue
            p,q=np.rint([x-.5,y-.5]).astype(int)
            if p<n or q<n or p+n>=mask.shape[1] or q+n>=mask.shape[0]:continue
            cell=mask[q-n:q+n+1,p-n:p+n+1].astype(np.float32)/255.
            if cell.sum()<.105*self.size.prod():continue
            if self.template is None:self.template=cell
            else:
                t=self.template
                if (t*cell).sum()<min(cell.sum(),t.sum())*.40:continue
                self.template=(t*self.good+cell)/(self.good+1.)
            self.good+=1
    def find(self,image,known,key):
        x,y=self.size
        if self.pad<3 or self.pad>54:return np.empty((0,4))
        mask=masks(image,self.spec,self.width)
        self.observe(mask,known)
        if self.good<3 or mask.shape[0]<=2*self.pad or mask.shape[1]<=2*self.pad:return np.empty((0,4))
        h=self.template
        # Ignore foreign colors and use the overlap of the expected pixels.
        # The score combines visible fraction and a modest excess-area cost.
        l=top=0
        if self.fast:
            # Combine both linear correlations and search only windows
            # touching at least one foreground pixel, with a peak margin.
            a,b,w,t=cv2.boundingRect(mask)
            if not w:return np.empty((0,4))
            pad=3*self.pad+3
            l=max(0,a-pad);top=max(0,b-pad)
            patch=mask[top:b+t+pad,l:a+w+pad]
            if min(patch.shape)<h.shape[0]:return np.empty((0,4))
            search=patch.astype(np.float32)/255.
            weight=h/max(1.,float(h.sum()))-.26*(1.-h)/max(1.,float(h.size-h.sum()))
            match=cv2.matchTemplate(search,weight,cv2.TM_CCORR)
        else:
            search=mask.astype(np.float32)/255.
            a=cv2.matchTemplate(search,h,cv2.TM_CCORR)
            cov=a/max(1.,float(h.sum()))
            excess=cv2.matchTemplate(search,1.-h,cv2.TM_CCORR)
            match=cov-.26*excess/max(1.,float(h.size-h.sum()))
        high=match.max()
        cutoff=.43 if key=='self' else .47
        if high<cutoff:return np.empty((0,4))
        r=max(3,int(.72*min(self.size))|1)
        yx=np.transpose(np.nonzero((match>=cutoff)&(match>=cv2.dilate(match,np.ones((r,r),np.uint8)))))
        if not len(yx):return np.empty((0,4))
        quality=match[yx[:,0],yx[:,1]]
        found=[]
        for i in np.argsort(-quality)[:50]:
            p=yx[i,::-1]+(l,top)+self.pad+.5
            if any(norm(p-v[:2])<self.radius*1.54 for v in found):continue
            found.append(np.r_[p,self.radius,1.-quality[i]])
            if key=='self' or len(found)>=32:break
        return np.asarray(found)
    def add(self,original,fresh,key):
        if not len(fresh):return original
        if key=='self':
            if self.priority and fresh[0,3]<.53:return fresh[:1]
            if not len(original)or(fresh[0,3]<.36 and original[0,3]>1.32):return fresh[:1]
            return original
        # Separate a merged silhouette if two independent peaks explain it.
        if not len(original):return fresh
        dist=norm(original[:,None,:2]-fresh[None,:,:2])
        cover=(dist<np.maximum(original[:,2:3],self.radius)*1.41)
        compounds=cover.sum(1)>=2
        old=original[~compounds]
        seen=(dist[~compounds]<self.radius).any(0)
        return np.concatenate([old,fresh[~seen]])[:32]

class Restore:
    def __init__(self,roles,enabled=('self','avoid'),priority=False,fast=False):
        self.lookup={k:Example(q,priority)for k,q in Palette(roles).specs.items()if k in enabled}
        for a in self.lookup.values():a.fast=fast
        self.gain={}
    def repair(self,image,box,pieces,unit):
        if not self.lookup:return pieces
        frame=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        l,t,w,h=map(int,box[:4]);scene=frame[t:t+h,l:l+w]
        hsv=cv2.cvtColor(scene,cv2.COLOR_BGR2HSV)
        for k,example in self.lookup.items():
            current=pieces.get(k,np.empty((0,4))).astype(float)
            current[:,:3]*=unit
            extra=example.find(hsv,current,k)
            out=example.add(current,extra,k)
            if not len(out):continue
            out[:,:3]/=unit
            self.gain[k]=self.gain.get(k,0)+len(out)-len(current)
            pieces[k]=out
        return pieces
