"""Rank isolated contrast and icons in addition to simple rectangles."""
from .ui_regions import Rect,grouped,objects,channel_range,contours
import cv2
import numpy as np

def panels(im,n=19,aux=True):
    h,w=im.shape[:2]
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    boxes=objects(im,84)
    candidates=[]
    scale=max(1,min(w,h)/720.)
    minimum=max(9,scale*8)
    for i,p in enumerate(boxes):
        if p.h<minimum or p.w<minimum:continue
        a=p.crop(gray)
        core=a[int(.15*p.h):round(.85*p.h),int(.15*p.w):round(.85*p.w)]
        variance=cv2.meanStdDev(core)[1][0,0]
        value=min(.83,12/(12+i))+.12*(p.w>1.4*p.h)+.16*(p.h>1.7*minimum)
        if variance<6:value-=.62
        elif variance<12:value-=.3
        candidates.append((float(value),p))
    if aux:
        # A nearby pointer or glow can join all shapes in a weak edge map.
        # Retain clear rectangular outlines as a second independent cue.
        edges=cv2.morphologyEx(cv2.Canny(gray,63,151),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for c in contours(edges):
            x,y,a,b=cv2.boundingRect(c)
            if not (minimum*1.6<=b<h*.135 and a<w*.30 and 1.45<a/b<5.95):continue
            rect=Rect(x,y,a,b)
            fullness=cv2.contourArea(c)/(a*b)
            if fullness<.76:continue
            core=gray[y+int(.21*b):y+round(.79*b),x+int(.17*a):x+round(.83*a)]
            strength=cv2.meanStdDev(core)[1][0,0]
            if strength>=17:candidates.append((.50+min(.29,strength*.006)+.18*fullness,rect))
        # A small symbol on a table can be more informative than an empty
        # frame, even when the frame boundaries all touch.
        spread=channel_range(im)
        for mask in (spread>90,gray>160,gray<60):
            mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            for contour in contours(mask):
                x,y,a,b=cv2.boundingRect(contour)
                if not(minimum<=b<=h*.11 and minimum<=a<=w*.092 and .6<a/b<2.5 and cv2.contourArea(contour)>.27*a*b):continue
                p=Rect(x,y,a,b)
                around=p.crop(im,round(minimum*.50))
                if around.shape[0]<b+6 or around.shape[1]<a+6:continue
                border=np.vstack([around[0],around[-1],around[:,0],around[:,-1]])
                clarity=float(np.mean(np.std(border,0)))
                if clarity>29:continue
                interior=p.crop(im)
                difference=float(np.mean(abs(np.mean(interior,(0,1))-np.median(border,0))))
                if difference<28:continue
                value=.32+min(.24,difference/530)+.12*min(1,b/minimum/2)-clarity/180.
                candidates.append((value,p))
    ans=[]
    for v,p in sorted(candidates,key=lambda a:-a[0]):
        x,y=p.mid
        if not any(abs(x-q.mid[0])<.375*(p.w+q.w)and abs(y-q.mid[1])<.375*(p.h+q.h)for q in ans):
            ans.append(p)
        if len(ans)>=n:break
    return ans
