"""Extract clickable candidates and rows from a current game frame.
Only the dimensions of the image enter the scale estimates. Coordinates
are kept in pixels until the final conversion to the observation size.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from PIL import Image,ImageDraw
from collections import Counter

@dataclass(frozen=True)
class Rect:
    x:int
    y:int
    w:int
    h:int
    @property
    def mid(self):return self.x+self.w//2,self.y+self.h//2
    def crop(self,im,margin=0):
        return im[max(0,self.y-margin):self.y+self.h+margin,max(0,self.x-margin):self.x+self.w+margin]

def image(data):
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
def contours(mask):
    return cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
def channel_range(im):
    b,g,r=cv2.split(im)
    return cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))
def grouped(im):
    h,w=im.shape[:2]
    scale=max(1,round(min(w,h)/475))
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    color=channel_range(im)
    # Opposite polarities and nearly isoluminant elements are all possible.
    gray_edge=cv2.Canny(gray,26,67)
    e=cv2.bitwise_or(gray_edge,cv2.Canny(color,34,92))
    e=cv2.morphologyEx(e,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    tests=[(0,e),(1,cv2.morphologyEx(np.uint8(color>=48),cv2.MORPH_CLOSE,np.ones((scale+1,scale+1),np.uint8)))]
    # Filled control, hollow outline, and isolated icon.
    ans=[]
    for kind,mask in tests:
        for c in contours(mask):
            x,y,a,b=cv2.boundingRect(c)
            if not (scale*6<=b<=.147*h and scale*6<=a<=.29*w and .56<=a/b<=7.2):continue
            density=cv2.contourArea(c)/(a*b)
            if density<.22:continue
            candidate=Rect(x,y,a,b)
            # Clean empty space or a sharp change around an icon increases
            # confidence that it is separated from neighbouring elements.
            q=e[max(0,y-scale*2):y+b+scale*2,max(0,x-scale*2):x+a+scale*2]
            if q.shape[0]<b+scale*2 or q.shape[1]<a+scale*2:continue
            edge=(np.mean(q[:scale])+np.mean(q[-scale:])+np.mean(q[:,:scale])+np.mean(q[:,-scale:]))/1020.
            score=.97*min(1.,density)+.22*np.clip(np.sqrt(a*b)/(scale*32),.08,1.)-.8*edge+.13*kind
            if a>b*1.35:score+=.11
            if score>.37:ans.append((float(score),candidate))
    return sorted(ans,key=lambda a:-a[0])

def objects(im,n=64):
    items=[]
    options=grouped(im)[:600]
    for quality,p in options:
        if 1.6<p.w/p.h<5 and p.h>=28:
            # If two equal-height controls with a visible gap fit in one
            # bounding box, retain their own hit areas instead of the gap.
            candidates=[q for score,q in options if .6<=score and
                        .31<q.w/p.w<.66 and .77<q.h/p.h<1.09 and
                        abs(q.mid[1]-p.mid[1])<.12*p.h and abs(q.mid[0]-p.mid[0])<.34*p.w]
            pair=next(((r,q)for q in candidates for r in candidates if .425*p.w<q.mid[0]-r.mid[0]<.64*p.w and q.x>=r.x+r.w),None)
            if pair:
                for q in pair:
                    if not any(abs(q.mid[0]-r.mid[0])<.40*(q.w+r.w)and abs(q.mid[1]-r.mid[1])<.40*(q.h+r.h) for r in items):items.append(q)
                if len(items)>=n:break
                continue
        x,y=p.mid
        if any(abs(x-q.mid[0])<.41*(p.w+q.w) and abs(y-q.mid[1])<.41*(p.h+q.h)for q in items):continue
        items.append(p)
        if len(items)>=n:break
    return items

def rows(boxes):
    seen=set()
    matches=[]
    for axis in (0,1):
        for p in boxes:
            group=[q for q in boxes if abs(q.mid[axis]-p.mid[axis])<=max(5,.32*(p.h if axis else p.w)) and
                   .55<q.h/p.h<1.8 and .45<q.w/p.w<2.2]
            if len(group)<3:continue
            group.sort(key=lambda q:q.mid[1-axis])
            dim=np.median([(q.w,q.h)[1-axis] for q in group])
            steps=np.diff([q.mid[1-axis]for q in group])
            pitch=np.median(steps)
            if pitch>dim*7 or pitch<dim*.65:continue
            # Permit single missing or dimmed states in a regularly spaced bar.
            good=(np.abs(steps/pitch-1)<.24)|(np.abs(steps/pitch-2)<.25)
            quality=good.mean()
            if quality<.61:continue
            signature=tuple(group)
            if signature in seen:continue
            seen.add(signature)
            matches.append((float(quality*len(group)),axis,group))
    return sorted(matches,key=lambda e:-e[0])

def display(im,boxes,limit=36):
    # The second image is an enlarged index. Do not draw on small interactive
    # areas or turn an arbitrary position into an available command.
    size=176,78
    boxes=boxes[:limit]
    columns=min(len(boxes),5)or 1
    w=columns*size[0]
    h=size[1]*max(1,(len(boxes)+columns-1)//columns)
    out=Image.new('RGB',(w,h),'#19222f')
    draw=ImageDraw.Draw(out)
    for i,p in enumerate(boxes):
        x,y=(i%columns)*size[0],(i//columns)*size[1]
        rect=p.crop(im,2)
        pil=Image.fromarray(cv2.cvtColor(rect,cv2.COLOR_BGR2RGB))
        factor=min(144/pil.width,66/pil.height,4.)
        pil=pil.resize((round(pil.width*factor),round(pil.height*factor)),Image.Resampling.BICUBIC)
        out.paste(pil,(x+26+(146-pil.width)//2,y+(size[1]-pil.height)//2))
        digit=Image.new('RGB',(14,12),'#19222f')
        ImageDraw.Draw(digit).text((0,-2),str(i+1),fill='#FFF5B5')
        out.paste(digit.resize((26,24)),(x+1,y+26))
        draw.rectangle((x,y,x+size[0]-1,y+size[1]-1),outline='#45576b')
    return out
