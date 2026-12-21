"""Identify the part of a sprite which remains visible on pickup or overlap.
Palette choices are inferred from one earlier observation in the same run.
"""
import cv2,numpy as np
from .episode_palette import masks,polar,separate

def descriptor(item):
    color=np.array(item['feature'][12:15])*59.
    return (*polar(color),*item['box'][2:4])

class Mark:
    def __init__(self,pic,item):
        self.enabled=False
        self.spec=descriptor(item)
        hue,s,v,w,h=self.spec
        if s<90 or v<45 or min(w,h)<6:return
        a,b=round(w*.57),round(h*.57)
        x,y=map(round,item['box'][:2])
        patch=pic[y-b:y+b+1,x-a:x+a+1]
        if patch.shape[:2]!=(2*b+1,2*a+1):return
        self.mask=masks(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV),self.spec,10)
        self.n=cv2.countNonZero(self.mask)
        if not .067<self.n/(w*h)<.97:return
        self.mask=(self.mask>0).astype(np.float32)
        self.enabled=True
        self.half=a,b
    def find(self,pic):
        if not self.enabled:return
        a,b=self.half
        if pic.shape[1]<=2*a or len(pic)<=2*b:return
        hsv=cv2.cvtColor(pic,cv2.COLOR_BGR2HSV)
        region=masks(hsv,self.spec,11)
        if not cv2.countNonZero(region):return
        # Score visible foreground agreement. The surroundings or the hole
        # in the middle may have been filled by the picked up object.
        mask=(region>0).astype(np.float32)
        surf=cv2.matchTemplate(mask,self.mask,cv2.TM_CCORR)
        h,w=self.mask.shape
        summed=cv2.integral(region,sdepth=cv2.CV_32F)/255.
        m=summed[h:,w:]+summed[:-h,:-w]-summed[h:,:-w]-summed[:-h,w:]
        score=2.*surf/(self.n+m)
        q,(i,j)=cv2.minMaxLoc(score)[1::2]
        if q<.57:return
        score[max(0,j-b):j+b+1,max(0,i-a):i+a+1]=0.
        if score.max()>.92*q:return
        return float(q),np.array([i+a,j+b])

class Attached:
    def __init__(self,reference,me,tokens):
        self.active=False
        if len(tokens)!=1:return
        self.spec=descriptor(tokens[0])
        hue,s,v,w,h=self.spec
        if min(s,v)<68 or separate(hue,descriptor(me)[0])<20:return
        self.low=self.share(reference,me['box'])
        self.active=self.low<.07
    def share(self,pic,body):
        x,y,w,h=body[:4]
        region=pic[max(0,round(y-.41*h)):round(y+.41*h),max(0,round(x-.41*w)):round(x+.41*w)]
        if region.size<48:return 0.
        return float((masks(cv2.cvtColor(region,cv2.COLOR_BGR2HSV),self.spec,11)>0).mean())
    def read(self,pic,body):
        if not self.active:return
        fraction=self.share(pic,body)-self.low
        if fraction>.095:return True
        if fraction<.036:return False
