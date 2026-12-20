"""Find a rectangular playfield inside a uniform page margin.
Page padding may touch only two edges. Recover the last few pixels around
the border without assuming that a particular colour is blank.
"""
import cv2,numpy as np

def bounds(img):
    h,w=img.shape[:2]
    fallback=(0,0,w,h)
    if min(w,h)<64:return fallback
    corners=np.float32([img[0,0],img[0,-1],img[-1,0],img[-1,-1]])
    dist=np.max(abs(corners[None]-corners[:,None]),2)
    selected=(dist<13.).sum(1).argmax()
    if (dist[selected]<13.).sum()<2:return fallback
    ref=np.median(corners[dist[selected]<13.],0)
    diff=np.maximum.reduce(cv2.split(cv2.absdiff(img,tuple(float(v)for v in ref)+(0.,))))
    cut=diff>=25
    rows=cut.mean(1)
    cols=cut.mean(0)
    def range_of(extent):
        s=np.flatnonzero(extent>.085)
        if not len(s):return (0,len(extent))
        off,end=int(s[0]),int(s[-1]+1)
        # Widespread foreground at the first occupied line is evidence of a
        # border, unlike isolated sprites on a constant dark or light field.
        if off<3 or extent[:off].mean()>.018 or extent[off:off+3].mean()<.19:off=0
        if end>=len(extent)-2 or extent[end:].mean()>.018 or extent[end-3:end].mean()<.19:end=len(extent)
        return off,end
    x,x1=range_of(cols)
    y,y1=range_of(rows)
    if min(x1-x,y1-y)<52 or (x1-x)*(y1-y)<.07*h*w:return fallback
    return x,y,x1-x,y1-y
