"""Recover a previously confirmed piece when a full contour is not
visible. No name, palette, scale, fixed screen position or cross-game state."""
from .follow_point import reduce_view,unambiguous,read_patch,search
import numpy as np
class Example:
    def __init__(self):
        self.ref=None
    def store(self,pic,body):
        x,y,r=body
        if r<5:return
        image=reduce_view(pic)
        h,w=image.shape[:2]
        scale=(pic.shape[1]/w,pic.shape[0]/h)
        pos=((x+.5)/scale[0]-.5,(y+.5)/scale[1]-.5)
        if r/scale[0]<3:return
        self.ref=image.copy(),pos,scale,r
    def get(self,pic):
        if not self.ref:return
        old,pos,(sx,sy),r=self.ref
        now=reduce_view(pic)
        if old.shape!=now.shape:return
        match=unambiguous(now,old,pos)
        if match is None:return
        model=read_patch(old,pos,max(4,round(1.25*r/sx)))
        if model is None:return
        point,score,gap=search(now,*model,'center')
        if score<.78 or gap<.1 or np.linalg.norm(np.subtract(match,point))>2:return
        return (float((point[0]+.5)*sx-.5),float((point[1]+.5)*sy-.5),r)
