"""Check that a marked command still exists after the planner has read it.
Large visibly empty tiles can be chosen directly when no route is visible.
"""
import cv2,numpy as np
from .ui_regions import Rect

def terrain(im):
    h,w=im.shape[:2]
    unit=max(1,round(min(w,h)/336))
    fit=cv2.resize(im,(w//unit,h//unit),interpolation=cv2.INTER_AREA)
    H,W=fit.shape[:2]
    field=fit[::3,::3].astype(np.int32)//12
    ids=field[:,:,0]*1024+field[:,:,1]*32+field[:,:,2]
    histogram=np.bincount(ids.ravel())
    items=[]
    for i in np.argsort(-histogram)[:20]:
        if histogram[i]<len(ids.ravel())*.005:break
        c=np.array([i//1024,i//32%32,i%32])*12+6
        mask=cv2.inRange(fit,tuple(map(int,c-9)),tuple(map(int,c+9)))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        _,_,stat,_=cv2.connectedComponentsWithStats(mask)
        for x,y,a,b,n in stat[1:]:
            if min(a,b)<.081*H or not(.63<a/b<1.55):continue
            if max(a,b)>.485*H or n<.64*a*b:continue
            if x<.07*W or x+a>.93*W:continue
            x,y,a,b=[int(x)*unit for x in (x,y,a,b)]
            p=Rect(x,y,a,b)
            if not any(abs(p.mid[0]-q.mid[0])<a*.42 and abs(p.mid[1]-q.mid[1])<b*.42 for q in items):items.append(p)
    return sorted(items,key=lambda p:(p.y,p.x))[:6]

def stable(im,previous,boxes):
    if im.shape!=previous.shape:return False
    # Action validity depends on the extent and position of the control.
    # Some letters can animate and game play can continue around the panel.
    for p in boxes:
        u=p.crop(im)
        v=p.crop(previous)
        if not u.size or u.shape!=v.shape:return False
        delta=cv2.absdiff(u,v).max(2)
        if (delta>41).mean()>.31 and delta.mean()>29:return False
    return True

class Selected:
    def __init__(self,items):
        self.items=list(items)
        self.ready=bool(self.items)
        self.next=0
    def choose(self,im):
        if not self.ready:return
        option=self.items[self.next%len(self.items)]
        self.next+=1
        return option.mid
