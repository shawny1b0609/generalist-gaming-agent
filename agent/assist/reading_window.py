"""Remember the bounds of an instruction panel, never reuse a stale instruction."""
import cv2,numpy as np,re
from .visible_traits import COLOR,read_traits,clean,command

class Window:
    def __init__(self):
        self.bounds=None
        self.until=0
        self.previous=None
        self.cache=None
    def read(self,im,now,reader):
        h,w=im.shape[:2]
        if self.bounds is not None and now<=self.until:
            a,b,c,d=self.bounds
            field=im[b:d,a:c]
            if field.size and self.previous is not None and self.previous.shape==field.shape and cv2.norm(field,self.previous,cv2.NORM_INF)<=4:
                return self.cache
            items=reader.scan(field,max(288,max(field.shape[:2])),16)
            for item in items:
                x,y,r,s=item['xyxy']
                item['xyxy']=[x+a,y+b,r+a,s+b]
            text=' '.join(clean(t['text']) for t in items if t['conf']>.53)
            if read_traits(items) or re.search(r'\b(?:thank|correct|well done|wrong)\w*\b',text):
                self.previous=field.copy()
                self.cache=items
                return items
        self.previous=None
        items=reader.scan(im,1280,32)
        marked=[t['xyxy']for t in items if t['conf']>.54 and re.search(r'\b'+COLOR+r'\b',t['text'],re.I)]
        if marked and read_traits(items):
            line=np.median([q[3]-q[1]for q in marked])
            left,top=np.min(marked,axis=0)[:2]
            right,bottom=np.max(marked,axis=0)[2:]
            a=max(0,int(left-2.8*line));c=min(w,int(right+3.4*line))
            b=max(0,int(top-5.5*line));d=min(h,int(bottom+2.4*line))
            if (c-a)*(d-b)<.32*h*w:
                self.bounds=(a,b,c,d)
                self.until=now+80
        return items
