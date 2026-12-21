"""Candidate round objects and thin horizontal openings. Uses local contrast,
roundness and relative geometry. No fixed palette or screen position."""
import cv2,numpy as np

def circles(pic):
    h,w=pic.shape[:2]
    scores=[]
    mono=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    contours=[]
    b,g,r=cv2.split(pic)
    chroma=cv2.subtract(cv2.max(b,cv2.max(g,r)),cv2.min(b,cv2.min(g,r)))
    for z0 in (mono,chroma):
        edges=cv2.Canny(cv2.GaussianBlur(z0,(3,3),.72),32,72)
        contours+=list(cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
        closed=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours+=list(cv2.findContours(closed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    for q in contours:
        x,y,a,b=cv2.boundingRect(q)
        if a<max(8,.016*h) or b<max(8,.016*h) or a>.078*h or b>.078*h or y<.065*h or y+b>.964*h or x<4 or a<.81*b or b<.81*a:continue
        (u,v),r=cv2.minEnclosingCircle(q)
        fill=cv2.contourArea(q)/(3.14159*r*r)
        if fill<.70:continue
        k=round(1.5*r)
        i,j=int(u+.5),int(v+.5)
        if min(i,j,w-i-1,h-j-1)<k:continue
        tile=pic[j-k:j+k+1,i-k:i+k+1]
        d=np.hypot(*np.mgrid[-k:k+1,-k:k+1])
        middle=tile[d<r*.74]
        outside=tile[(d>r*1.15)&(d<r*1.4)]
        tone=np.median(middle,0)
        gap=np.percentile(np.linalg.norm(outside-tone,axis=1),25)
        if gap<29:continue
        weight=fill*min(148,gap)*r**.72
        scores.append((round(float(weight),1),round(u,1),round(v,1),round(r,1),round(tone.mean()),round(float(fill),2)))
    kept=[]
    for z in sorted(scores,reverse=True):
        if all(abs(z[1]-y[1])+abs(z[2]-y[2])>z[3] for y in kept):kept.append(z)
    return kept

def openings(pic,body):
    _,px,py,rad,*_=body
    h,w=pic.shape[:2]
    b,g,r=cv2.split(pic)
    spread=cv2.subtract(cv2.max(b,cv2.max(g,r)),cv2.min(b,cv2.min(g,r)))
    pix=(spread>54).astype(np.uint8)
    horizontal=cv2.morphologyEx(pix,cv2.MORPH_OPEN,np.ones((1,int(1.7*rad)|1),np.uint8))
    shapes=[]
    for q in cv2.findContours(horizontal,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv2.boundingRect(q)
        if not 2.1*rad<a<7.2*rad or b>rad*1.3 or a<3.3*b:continue
        if y<.065*h or y>py-3*rad:continue
        shapes.append((x+a/2.,y+b/2.,a,b))
    return shapes

def curves(pic):
    h,w=pic.shape[:2]
    b,g,r=cv2.split(pic)
    spread=cv2.subtract(cv2.max(b,cv2.max(g,r)),cv2.min(b,cv2.min(g,r)))
    opts=[]
    for raw in (spread,cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)):
        small=cv2.GaussianBlur(raw,(5,5),1.2)
        found=cv2.HoughCircles(small,cv2.HOUGH_GRADIENT,dp=1.,minDist=.038*h,param1=78.,param2=21.,minRadius=max(5,round(.009*h)),maxRadius=round(.033*h))
        if found is None:continue
        for x,y,t in found[0][:22]:
            if y<.065*h or y>.95*h:continue
            n=int(t*1.5);i,j=round(float(x)),round(float(y))
            if min(i,j,w-i-1,h-j-1)<n:continue
            tile=pic[j-n:j+n+1,i-n:i+n+1]
            d=np.hypot(*np.mgrid[-n:n+1,-n:n+1])
            tone=np.median(tile[d<t*.67],0)
            near=np.linalg.norm(tile[d<t*.73]-tone,axis=1)
            outside=np.linalg.norm(tile[(d>t*1.15)&(d<t*1.39)]-tone,axis=1)
            contrast=np.percentile(outside,27)
            if contrast<35 or np.mean(near>contrast*.75)>.52:continue
            score=t**.72*min(135,contrast)
            opts.append((round(float(score),1),float(x),float(y),float(t),round(tone.mean()),.75))
    return sorted(opts,reverse=True)

def endpoints(pic,style,prior=None):
    outlines=circles(pic)
    found=pair(pic,style,outlines,prior)
    if found:return found
    arcs=curves(pic)
    # An overlapping pair can have one complete outline and a separate arc.
    found=pair(pic,style,arcs,prior)
    if not found and prior is not None:found=pair(pic,style,outlines[:3]+arcs[:2],prior)
    return found

def pair(pic,style,balls,prior=None):
    if not balls:return
    if style=='through':
        for piece in balls[:3]:
            targets=openings(pic,piece)
            if len(targets)==1:return piece[1:4],targets[0]
    elif style=='into':
        found=[]
        for piece in balls[:5]:
            for mark in balls[:5]:
                # Once the target is known, the moving piece and the
                # target may come into close contact. Require a familiar
                # target pose and size before admitting overlapping marks.
                stable=(prior is not None and
                        np.linalg.norm(np.subtract(mark[1:3],prior[:2]))<.34*mark[3]
                        and .74*mark[3]<prior[2]<1.35*mark[3])
                if (.95*piece[3]<mark[3]<2.7*piece[3] and mark[4]<piece[4]-48 and
                        np.linalg.norm(np.subtract(mark[1:3],piece[1:3]))>piece[3]*(.86 if stable else 1.9)):
                    found.append((piece[0]+mark[0],piece[1:4],mark[1:4]))
        if found:
            _,ball,goal=max(found)
            return ball,goal
