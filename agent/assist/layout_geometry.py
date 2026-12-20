"""Grid localization and incremental tile paths from our earlier Layout player."""
from collections import deque
from math import isqrt
import cv2
import numpy as np
import re

def applicable(info):
    text=(info['description']+' '+info['controls']).lower()
    return bool(re.search(r'\btile',text)and re.search(r'\b(?:hole|empty space|blank|gap)\b',text)
                and re.search(r'order|arrange|sort',text) and 'click'in text)

def path(board):
    n=isqrt(len(board))
    assert len(board)==n*n and set(board)==set(range(n*n))
    around=[[j for j in (k-n,k+n,k-1,k+1)if 0<=j<n*n and abs(k//n-j//n)+abs(k%n-j%n)==1]for k in range(n*n)]
    work=list(board)
    fixed=set()
    result=[]
    groups=[]
    for layer in range(n-2):
        for line in ([layer*n+q for q in range(layer,n)],[q*n+layer for q in range(layer+1,n)]):
            groups.extend((k,)for k in line[:-2])
            groups.append(tuple(line[-2:]))
    groups.append((n*(n-2)+n-2,n*(n-2)+n-1,n*(n-1)+n-2))
    for group in groups:
        state=(work.index(0),)+tuple(work.index(k+1) for k in group)
        route={state:None}
        queue=deque([state])
        while queue:
            cur=queue.popleft()
            if cur[1:]==group:break
            for j in around[cur[0]]:
                if j in fixed:continue
                move=(j,)+tuple(cur[0]if x==j else x for x in cur[1:])
                if move not in route:
                    route[move]=cur
                    queue.append(move)
        else:break
        steps=[]
        while route[cur] is not None:
            steps.append(cur[0]);cur=route[cur]
        for j in reversed(steps):
            blank=work.index(0)
            work[j],work[blank]=0,work[j]
            result.append((j,tuple(work)))
        fixed.update(group)
    return result

def cells(im):
    grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(grey,20,80)
    grid=from_edges(im,edges)
    if grid is not None:return grid
    # A bright or a dark separator can join two edge traces on neighbouring raised buttons.
    for barrier in (grey>=235,grey<=20):
        seams=edges|np.uint8(barrier)*255
        result=from_edges(im,cv2.dilate(seams,np.ones((3,3),np.uint8)),True)
        if result is not None:return result
def from_edges(im,edges,connected=False):
    boxes=[tuple(map(int,b[:4]))for b in cv2.connectedComponentsWithStats(np.uint8(edges==0))[2][1:]] if connected else [cv2.boundingRect(c)for c in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]]
    squares=[b for b in boxes if .88<b[2]/b[3]<1.13 and .027*min(im.shape[:2])<b[2]<.35*min(im.shape[:2])]
    for ref in sorted(squares,key=lambda b:-b[2])[:32]:
        side=ref[2]
        group=[]
        for x,y,w,h in squares:
            if abs(w-side)>side*.06:continue
            c=(x+w/2,y+h/2)
            if all(max(abs(a-b) for a,b in zip(c,q))>.25*side for q in group):group.append(c)
        n=isqrt(len(group)+1)
        if n*n!=len(group)+1 or not 3<=n<=6:continue
        axes=[]
        for values in zip(*group):
            lines=np.linspace(min(values),max(values),n)
            if not .94*side<lines[1]-lines[0]<1.65*side:break
            if any(min(abs(lines-v))>.085*side for v in values):break
            axes.append(np.rint(lines).astype(int))
        if len(axes)!=2:continue
        xs,ys=axes
        centres=[(int(x),int(y))for y in ys for x in xs]
        filled={int(np.argmin([abs(x-a)+abs(y-b) for a,b in centres]))for x,y in group}
        if len(filled)==len(group):return centres,filled,round(side*.3)

def requested(text):
    text=text.lower()
    return 'drag' in text and bool(re.search('same|match|correspond',text)) and bool(re.search('shape|outline|hole|shadow',text))

def pieces(image):
    im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
    h,w=im.shape[:2]
    scale=max(1.,w/800.)
    view=cv2.resize(im,(round(w/scale),round(h/scale)),interpolation=cv2.INTER_AREA)
    kernel=np.ones((5,5),np.uint8)
    spread=(cv2.dilate(view,kernel)-cv2.erode(view,kernel)).max(2)
    n,lab,boxes,centres=cv2.connectedComponentsWithStats(np.uint8(spread<16))
    parts=[]
    for i in sorted(range(1,n),key=lambda i:-boxes[i,4]):
        x,y,u,v,area=map(int,boxes[i])
        if area<.00065*spread.size or len(parts)>=36:break
        if min(u,v)<9 or area>.32*spread.size or area<.12*u*v:continue
        shape=(lab[y:y+v,x:x+u]==i).astype(np.uint8)
        color=cv2.mean(view[y:y+v,x:x+u],mask=shape)[:3]
        mask=cv2.resize(shape,(48,48),interpolation=cv2.INTER_NEAREST)
        parts.append((mask,np.array([x,y]),np.array([u,v]),max(color)-min(color),float(np.mean(color))))
    return scale,parts

def pairings(image):
    scale,parts=pieces(image)
    choices=[]
    for a,x,sz,c,shade in parts:
        for b,y,other,d,base in parts:
            # Match neutral and nearly grey pieces by relative colour or brightness.
            if not (d<=min(32,c*.56) and c-d>=3 or (abs(c-d)<3 and shade-base>12)):continue
            if np.max(abs(sz-other)/np.maximum(sz,other))>.28:continue
            common=a&b
            match=common.sum()/max(1,(a|b).sum())
            if match<.73:continue
            # Move a point well inside the two objects by their shared translation.
            distance=cv2.distanceTransform(np.pad(common,1),cv2.DIST_L2,3)[1:-1,1:-1]
            anchor=(np.array(cv2.minMaxLoc(distance)[3])+.5)/48
            point=lambda p:tuple(map(int,np.rint(p*scale)))
            start=point(x+sz*anchor)
            end=point(y+other*anchor)
            cost=float(match-.2*np.mean(abs(sz-other)/np.maximum(sz,other)))
            choices.append((cost,start,end))
    return sorted(choices,reverse=True)
