"""Find similar controls arranged in a line. A vertical list keeps its
descriptions and prices with the corresponding buttons in the visual query.
"""
import numpy as np,cv2
from PIL import Image
from .ui_regions import rows
def candidates(im,boxes,kind):
    if kind not in ('repeat','buy'):return boxes,None
    values=[]
    for quality,axis,group in rows(boxes):
        if kind=='buy':
            if axis!=0 or np.median([p.w/p.h for p in group])<1.32:continue
            quality*=np.median([p.w*p.h for p in group])**.4
        else:
            if axis!=1 or len(group)<4:continue
            # An action row should not overlap a nearby link or annotation.
            if np.median([p.w/p.h for p in group])>2.9:continue
        values.append((quality,group))
    if not values:return boxes,None
    group=max(values,key=lambda a:a[0])[1]
    if kind!='buy':return group,None
    h,w=im.shape[:2]
    if len(group)>8:return boxes,None
    pitch=int(np.median(np.diff([p.mid[1]for p in group])))
    width=min(w,int(max(5.9*np.median([p.w for p in group]),pitch*7.5)))
    if pitch<12 or width<110:return boxes,None
    ratio=min(2.5,782/width,145/pitch)
    tw,th=round(width*ratio),round(pitch*ratio)
    canvas=np.full(((th+4)*len(group),tw+60,3),27,np.uint8)
    for i,p in enumerate(group):
        x=min(max(0,p.mid[0]-int(width*(.87 if p.mid[0]>w/2 else .13))),w-width)
        y=min(max(0,p.mid[1]-int(pitch*.64)),h-pitch)
        patch=im[y:y+pitch,x:x+width].copy()
        cv2.rectangle(patch,(p.x-x-3,p.y-y-3),(p.x-x+p.w+2,p.y-y+p.h+2),(24,166,255),2)
        start=i*(th+4)
        canvas[start:start+th,56:56+tw]=cv2.resize(patch,(tw,th),interpolation=cv2.INTER_CUBIC)
        factor=min(1.12,th/44)
        cv2.putText(canvas,str(i+1),(12,round(start+th*.52+9*factor)),cv2.FONT_HERSHEY_DUPLEX,
                    factor,(159,242,255),max(1,int(2*factor)),cv2.LINE_AA)
    return group,Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
