"""Follow a verified player's local image when it overlaps another object.
A patch is never accepted from a screen without a confirmed response.
"""
import cv2,numpy as np

class Patch:
    def __init__(self,pic,anchor):
        self.origin=anchor.copy()
        x,y,w,h=map(round,anchor[:4])
        self.l=max(0,x-w//2)
        self.t=max(0,y-h//2)
        self.offset=anchor[:2]-[self.l,self.t]
        self.img=pic[self.t:self.t+h,self.l:self.l+w].copy()
        self.spread=np.mean(cv2.meanStdDev(self.img)[1])
    def at(self,pic,rect):
        a=self.origin
        h,w=self.img.shape[:2]
        l,t,r,b=rect
        p=max(2,int(h*.24))
        top=max(0,t,self.t-p)
        area=pic[top:min(b,self.t+h+p),l:r]
        if min(area.shape[0]-h,area.shape[1]-w)<0 or self.img.std()<7.:return
        scores=cv2.matchTemplate(area,self.img,cv2.TM_CCOEFF_NORMED)
        score,loc=cv2.minMaxLoc(scores)[1::2]
        x,y=loc
        if not score>.60:return
        scores[:,max(0,x-w//2):x+w//2+1]=0.
        if scores.max()>.94*score:return
        # A disabled playfield can remain visible under a translucent menu.
        spread=np.mean(cv2.meanStdDev(area[y:y+h,x:x+w])[1])
        if spread<.33*self.spread:return
        unit=self.origin.copy()
        unit[:2]=self.offset+[l+x,top+y]
        return unit,score
