"""Locate a player, objects of interest and moving hazards using examples
from the agent's own earlier observations. Never read held-out identities.
"""
import cv2,numpy as np
from .scene_parts import rectangle,parts,distance
from .crossing_tracks import Moving,fit

def norm(a):
    return np.sqrt((a*a).sum(axis=-1))

class Follow:
    def __init__(self,pic,box,area):
        self.last=None
        self.area=area
        self.initial=np.asarray(box,np.float32)
        self.size=max(7.,min(box[2:]))
        x,y,w,h=box
        a=max(3,round(w*.42))
        b=max(3,round(h*.42))
        l,t=max(0,round(x)-a),max(0,round(y)-b)
        patch=pic[t:round(y)+b+1,l:round(x)+a+1].copy()
        self.templates=[patch,cv2.flip(patch,1)]
        self.miss=0
        self.mark=None
        self.flags=0
        self.border=False
        self.partial=0
        self.confidence=0.
        self.spread=np.mean(cv2.meanStdDev(patch)[1])

    def locate(self,pic,b,d,estimate=None):
        l,t,r,a=self.area;w,h=self.initial[2:4]
        prior=estimate if estimate is not None else self.last
        size=self.size
        if prior is not None and self.miss<5:
            x,y=prior[:2]
            radius=max(2.1*size,.076*min(r-l,a-t))*(1.+self.miss)
            l=max(l,round(x-radius-w/2));t=max(t,round(y-radius-h/2))
            r=min(r,round(x+radius+w/2));a=min(a,round(y+radius+h/2))
        # A sprite centre can remain on the field when its matching
        # template extends into a margin. Keep a small halo for matching
        # while still excluding anything centred outside the play area.
        pad_x=pad_y=0
        if self.border:
            pad_x=round(w*.42)
            pad_y=round(h*.42)
            view=pic[t:a,l:r]
            view=cv2.copyMakeBorder(view,pad_y,pad_y,pad_x,pad_x,cv2.BORDER_REPLICATE)
        else:view=pic[t:a,l:r]
        top=-1.;candidate=None
        for pat in self.templates:
            ph,pw=pat.shape[:2]
            if ph>len(view) or pw>view.shape[1] or self.spread<4:continue
            scores=cv2.matchTemplate(view,pat,cv2.TM_CCOEFF_NORMED)
            q,(i,j)=cv2.minMaxLoc(scores)[1::2]
            if q<.43 or q<=top:continue
            cut=view[j:j+ph,i:i+pw]
            if np.mean(cv2.meanStdDev(cut)[1])<.38*self.spread:continue
            center=np.array([l+i+(pw-1)*.5-pad_x,t+j+(ph-1)*.5-pad_y])
            if self.border and not(l<=center[0]<r and t<=center[1]<a):continue
            q-=min(.18,np.mean(cv2.mean(cv2.absdiff(cut,pat))[:3])/420.)
            if q>top:top=q;candidate=center
        if top<.68 and self.mark is not None:
            hit=self.mark.find(pic[t:a,l:r] if self.border else view)
            if hit is not None:
                strength,where=hit
                if strength>top:
                    candidate=where+[l,t];top=strength
                    self.flags+=1
        if len(b) and top<.67:
            merit=d.copy()
            if prior is not None and self.miss<5:
                merit+=norm(b[:,:2]-prior[:2])/(size*(2.+self.miss))
            i=np.argmin(merit)
            q=.88-.25*merit[i]
            if d[i]<1.61 and q>top:top=q;candidate=b[i,:2]
        if candidate is None or top<(.57 if prior is None or self.miss>=3 else .47):
            self.miss+=1;self.confidence=0.
            return None
        self.miss=0
        if self.border:
            m,n,u,v=self.area
            if min(candidate[0]-m,u-candidate[0])<.43*w or min(candidate[1]-n,v-candidate[1])<.43*h:self.partial+=1
        self.last=np.r_[candidate,w,h].astype(np.float32)
        self.confidence=float(top)
        return self.last.copy()

class Families:
    def __init__(self,pic,tokens,classes):
        self.tags=classes
        self.id=classes['player']-1
        assert 0<=self.id<len(tokens)
        self.prototypes=np.asarray([q['feature']for q in tokens],np.float32)
        self.area=rectangle(pic)
        self.body=Follow(pic,tokens[self.id]['box'],self.area)
        self.tracker=Moving()
        self.names=['other']*len(tokens)
        for name in ('aim','supply','take','return','avoid'):
            for i in classes.get(name,[]):self.names[i-1]=name
        self.names[self.id]='player'
    def see(self,pic,f,estimate=None):
        b,z=parts(pic,self.area)
        d=distance(z,self.prototypes)
        me=self.body.locate(pic,b,d[:,self.id],estimate)
        choice=np.argmin(d,axis=1)
        result={k:[]for k in ('take','return','avoid','supply','aim')}
        for i,u in enumerate(choice):
            tag=self.names[u]
            if d[i,u]>1.88 or tag not in result:continue
            result[tag].append(np.r_[b[i,:4],z[i,:3]*61,u+1,d[i,u]])
        threats=np.asarray(result['avoid'],np.float32).reshape(-1,9)
        self.tracker.update(f,threats,self.area)
        hazards=[]
        for k,seq in self.tracker.history.items():
            stamp,o=seq[-1];vel=fit(seq)
            if norm(vel)>min(self.area[2]-self.area[0],self.area[3]-self.area[1])*.046:vel=np.zeros(2)
            hazards.append(np.r_[o[:2]+(f-stamp)*vel,o[2:4],vel,k,stamp])
        result['threats']=np.asarray(hazards,np.float32).reshape(-1,8)
        return me,result
