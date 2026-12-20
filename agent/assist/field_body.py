"""Track a verified control target inside a previously observed play area.
Update movement magnitude only from observed responses to committed input.
Appearance is measured in this episode, never a table of named colours."""
from collections import deque
import cv2,numpy as np
from .moving_lanes import Bodies
from .body_response import locate

class Bounded(Bodies):
    def __init__(self,obs,field):
        super().__init__(obs,field)
        self.base_speed=float(obs['step'])
        self.core=None
        self.events={}
        self.pushed=None
        self.trials=deque(maxlen=5)
        self.initial=None
        self.confidence=0.
        self.restart=False
        self.edge_check=False
        self.suspect=None
        self.adapted=0
        self.recheck=False
        self.changes=deque(maxlen=3)
        self.fragments=0
        self.measure_core=False
        self.shape_samples=deque(maxlen=7)
        self.visual_size=None

    def mark(self,pic):
        # A flat centre with clear local contrast is a useful cue even
        # when the outer contour is clipped by an edge or a centre line.
        w,h=self.size
        x,y=self.pos
        inner=pic[round(y-.23*h):round(y+.23*h),round(x-.23*w):round(x+.23*w)]
        if inner.size<9:return
        med=np.median(inner,axis=(0,1))
        dev=np.max(abs(inner.astype(np.float32)-med),axis=2)
        background=np.array(self.back[:3])
        if max(abs(med-background))<42 or np.median(dev)>19:return
        self.core=med
        self.limit=int(np.clip(max(18.,np.max(abs(med-background))*.18),16,40))
    def fresh(self,pic,p):
        if self.core is None:return
        l,t=self.lo.astype(int);r,b=self.hi.astype(int)
        y=pic[t:b,l:r]
        mask=cv2.inRange(y,tuple(self.core-self.limit),tuple(self.core+self.limit))
        n,_,boxes,centers=cv2.connectedComponentsWithStats(mask)
        if n>1:
            shape=boxes[1:,2:4].astype(np.float32)
            pos=centers[1:].astype(np.float32)+.5+self.lo
            clip=np.minimum(pos-self.lo,self.hi-pos)<=.61*self.size+1
            frac=shape/self.size
            ok=(frac<=1.40).all(1)&(frac>=np.where(clip,.19,.31)).all(1)
            ok&=boxes[1:,4]>=np.maximum(5.,.47*shape.prod(1))
            score=np.abs(np.log(frac)).sum(1)
            dist=np.linalg.norm((pos-p)/self.size,axis=1)
            score=.56*score+np.minimum(.75,.10*dist)
            eligible=ok & ((dist<4.)|(ok.sum()==1))
            if eligible.any():
                i=int(np.where(eligible,score,1e6).argmin())
                if dist[i]>4.:
                    self.reacquired+=1
                self.confidence=1.
                self.fragments+=1
                return pos[i]
    def observe_shape(self,pic,center):
        # The template that located the player includes context. Measure
        # only its coherent centre, away from a clipped edge and on moves.
        if self.core is None or self.visual_size is not None:return
        if np.any(np.minimum(center-self.lo,self.hi-center)<self.size*.68):return
        x,y=np.floor(center).astype(int)
        a,b=np.ceil(self.size).astype(int)
        crop=pic[max(y-b,0):y+b,max(x-a,0):x+a]
        i,j=min(y,b),min(x,a)
        mask=cv2.inRange(crop,tuple(self.core-self.limit),tuple(self.core+self.limit))
        _,labels,boxes,_=cv2.connectedComponentsWithStats(mask)
        chosen=labels[i,j]
        if not chosen:return
        _,_,w,h,n=map(float,boxes[chosen])
        size=np.float32([w,h])
        if n<.64*w*h or np.any(size<np.maximum(4.,self.size*.36)) or np.any(size>self.size*1.24):return
        self.shape_samples.append((center.copy(),size))
        if len(self.shape_samples)<4:return
        at,obs=map(np.asarray,zip(*self.shape_samples))
        med=np.median(obs,axis=0)
        if np.max(np.linalg.norm(at-at[0],axis=1))<.65*self.base_speed:return
        if (np.max(np.abs(obs/med-1.),axis=1)<.24).sum()<4:return
        self.visual_size=med.astype(np.float32)
        self.events.update(mark_size=self.visual_size.tolist(),patch_size=self.size.tolist())
    def reborn(self,pic,entries):
        # Re-entry near a side may use another appearance. First test
        # geometry, then require a repeated detection and body motion
        # consistent with the last dispatched key (allow a clipped side).
        if not len(entries):return
        j=self.j
        dist=np.minimum(entries[:,:2]-self.lo,self.hi-entries[:,:2])
        size=self.visual_size if self.visual_size is not None else self.size
        ratio=entries[:,2:4]/size
        short=dist<size*.84
        ok=(ratio>=np.where(short,.30,.55)).all(1)&(ratio<=1.42).all(1)
        ok&=dist[:,j]<.105*(self.hi[j]-self.lo[j])
        ok&=entries[:,4]>.58*entries[:,2]*entries[:,3]
        rows=entries[ok]
        if len(rows)!=1:return
        p=rows[0,:2]
        a,b=p.astype(int)
        view=pic[b-1:b+2,a-1:a+2]
        col=np.median(view,axis=(0,1))
        if max(np.abs(col-self.back[:3]))<34:return
        prev=self.suspect
        self.suspect=(p.copy(),col)
        if prev is None or np.max(abs(col-prev[1]))>35:return
        assumed=np.clip(prev[0]+self.pushed*self.base_speed,self.lo+size*.24,self.hi-size*.24)
        if max(np.abs(assumed-p))>max(4.,.54*self.base_speed):return
        self.suspect=None
        self.core=col
        self.limit=int(np.clip(np.max(abs(col-self.back[:3]))*.18,18,40))
        self.reacquired+=1
        self.adapted+=1
        self.events['appearance_changes']=self.adapted
        self.confidence=.88
        return p.copy()
    def recolour(self,pic,p):
        # Some pickups, damage and shields alter the player's colours.
        # Require a compact mark following three consecutive predictions
        # and at least one real move. Only then change the appearance cue.
        a,b=np.rint(p).astype(int)
        c=max(1,int(.17*min(self.size)))
        patch=pic[b-c:b+c+1,a-c:a+c+1]
        if not patch.size:return
        col=np.median(patch,axis=(0,1))
        tolerance=int(np.clip(.20*np.max(np.abs(col-self.back[:3])),20,42))
        if max(np.abs(col-self.back[:3]))<36 or np.median(abs(patch-col))>21:
            self.changes.clear()
            return
        if self.changes and np.max(np.abs(self.changes[-1][1]-col))>45:self.changes.clear()
        self.changes.append((p.copy(),col))
        if len(self.changes)<3:return
        ps,cs=map(np.array,zip(*self.changes))
        if np.max(np.linalg.norm(ps-ps[0],axis=1))<self.base_speed*.6:return
        w,h=np.maximum(4,np.rint(self.size*1.8).astype(int))
        l,t=max(0,a-w),max(0,b-h)
        local=pic[t:b+h,l:a+w]
        signal=cv2.inRange(local,tuple(col-tolerance),tuple(col+tolerance))
        _,idx,boxes,centers=cv2.connectedComponentsWithStats(signal)
        i=idx[b-t,a-l]
        if not i:return
        d=boxes[i,2:4]/self.size
        if min(d)<.36 or max(d)>1.48:return
        center=(centers[i]+(l+.5,t+.5)).astype(np.float32)
        if np.linalg.norm((center-p)/self.size)>.44:return
        self.core=np.median(cs,axis=0)
        self.limit=tolerance
        self.confidence=.9
        self.changes.clear()
        self.events['in_place']=self.events.get('in_place',0)+1
        return center
    def locate(self,pic,entries):
        if self.initial is None:
            self.initial=self.pos.copy()
            self.mark(pic)
        self.confidence=0.
        p=self.next if self.next is not None else self.pos
        known=self.fresh(pic,p)
        if known is not None:
            if self.measure_core:self.observe_shape(pic,known)
            self.suspect=None
            self.changes.clear()
            return known
        if self.recheck and self.core is not None and self.pushed is not None:
            adapted=self.recolour(pic,p)
            if adapted is not None:return adapted
        if self.edge_check and self.pushed is not None:
            returned=self.reborn(pic,entries)
            if returned is not None:
                self.changes.clear()
                return returned
        # Keep the search within the playing field, especially when a
        # lookalike in a static instruction panel is a better template match.
        x,y=self.lo.astype(int);r,b=self.hi.astype(int)
        region=pic[y:b,x:r]
        near,sim=locate(region,self.avatar,p-self.lo,max(16,round(self.base_speed*2.7)))
        if near is not None and sim>.64:
            v=near+self.lo
            if self.core is not None:
                a,c=np.rint(v).astype(int)
                patch=pic[c-2:c+2,a-2:a+2]
                if not patch.size or np.max(np.abs(np.median(patch,axis=(0,1))-self.core))>56:return
            self.confidence=sim
            return v
        if self.core is None:
            wide,prob=locate(region,self.avatar)
            if prob>.84:
                self.reacquired+=1
                self.confidence=prob
                return wide+self.lo
    def advance(self,pic,f,pending,speed):
        old=self.pos.copy()
        dt=f-self.tick if self.tick is not None else 0
        prev=self.unseen
        paths,rd=super().advance(pic,f,pending,speed)
        # Keep the longitudinal direction across speed changes. Re-enter
        # from an edge only after observing a large displacement.
        self.restart=False
        span=self.hi-self.lo
        if not self.unseen:
            j=self.j
            jump=np.abs((self.pos-old)/span)
            rel=(self.pos[j]-self.lo[j])/span[j]
            if (jump.max()>.28 or prev>3) and min(rel,1-rel)<.075:
                self.orient=1 if rel<.5 else -1
                self.restart=True
                self.trials.clear()
                speed[:]=self.base_speed
            elif dt==4 and self.pushed is not None and prev==0 and self.confidence>=.68:
                self.observe_speed(old,self.pushed,speed)
            self.next=np.clip(self.pos+pending*speed,self.lo+self.size*.5,self.hi-self.size*.5)
        self.pushed=pending.copy()
        return paths,rd
    def observe_speed(self,old,cmd,speed):
        t=np.abs(cmd)>.48
        if not t.any():return
        a=np.flatnonzero(t)
        k=int(a[np.argmax(np.abs(cmd[a]))])
        gap=min(self.pos[k]-self.lo[k],self.hi[k]-self.pos[k])
        if gap<self.size[k]*.74:return
        amount=(self.pos[k]-old[k])/cmd[k]
        if not .43*self.base_speed<amount<3.15*self.base_speed:return
        self.trials.append(float(amount))
        if len(self.trials)<3:return
        recent=list(self.trials)[-3:]
        v=float(np.median(recent))
        if max(recent)-min(recent)>v*.31 or abs(v-speed[k])<speed[k]*.24:return
        speed[:]=v
        self.trials.clear()
        self.events['speed_changes']=self.events.get('speed_changes',0)+1
