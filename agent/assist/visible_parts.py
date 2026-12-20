"""Small visible units from local color contrast, without fixed palette IDs.
Positions in pixels of the input RGB frame. No history or role labels here.
"""
import numpy as np
import cv2

def screen(im,width):
    h,w=im.shape[:2]
    if w<=width:return im
    return cv2.resize(im,(width,round(width*h/w)),interpolation=cv2.INTER_AREA)

def contours(pic,kind):
    if kind=='outline':
        edge=cv2.Canny(pic,31,65,L2gradient=True)
        return cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    if kind=='light' or kind=='large':
        d=max(13,round(pic.shape[1]*(.021 if kind=='light'else .060)))|1
        kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(d,d))
        a=cv2.morphologyEx(pic,cv2.MORPH_TOPHAT,kernel)
        b=cv2.morphologyEx(pic,cv2.MORPH_BLACKHAT,kernel)
        c=cv2.max(a,b)
        u,v,w=cv2.split(c)
        return cv2.threshold(cv2.max(cv2.max(u,v),w),26,255,cv2.THRESH_BINARY)[1]
    if kind=='energy':
        d=cv2.absdiff(pic,cv2.GaussianBlur(pic,(0,0),1.72))
        r,g,b=cv2.split(d)
        return cv2.threshold(cv2.max(r,cv2.max(g,b)),11,255,cv2.THRESH_BINARY)[1]
    raise KeyError(kind)

def objects(pic,kind='outline',limit=400):
    h,w=pic.shape[:2]
    hit=contours(pic,kind)
    n,_,stats,centers=cv2.connectedComponentsWithStats(hit,connectivity=8)
    if n<=1:return np.empty((0,5),np.float32)
    data=stats[1:].astype(np.float32)
    x,y,s,t,m=data.T
    lo,hi=np.minimum(s,t),np.maximum(s,t)
    ok=(lo>=2)&(hi>=3)&(hi<max(72,.148*max(w,h)))&(hi<5.1*lo)&(m>=5)
    data[:,:2]+=.5*data[:,2:4]
    data=data[ok]
    if len(data)>limit:data=data[np.argsort(-data[:,4],kind='stable')[:limit]]
    return data
