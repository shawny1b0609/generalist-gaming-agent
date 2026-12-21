"""Read inventory from the game's own display. Learn empty from the start.
No location, currency, font or color is assumed. Unknown is different from zero.
"""
import cv2,re
import numpy as np

LOAD=re.compile(r'^(?:bag|carrying|carry|cargo|haul|load|holding|payload|in hand|held|unbanked|backpack|inventory|on board)\s*[:=]?\s*(\d*)\s*$',re.I)
STORED=re.compile(r'^(?:banked|delivered|stored|deposited|safe|saved|home|rescued)\s*[:=]?\s*(\d*)\s*$',re.I)

def region(row,pic,source,same_line):
    x,y,r,b=np.asarray(row['xyxy'],float)*np.tile([pic.shape[1]/source[0],pic.shape[0]/source[1]],2)
    h=b-y
    if same_line:left,top,right,bottom=x-.2*h,y-.2*h,r+2.5*h,b+.25*h
    else:left,top,right,bottom=x-.15*h,b-.04*h,x+max(2.4*h,r-x),b+1.4*h
    if right<0 or top<0 or bottom>len(pic)+1:return
    box=(max(0,round(left)),max(0,round(top)),min(pic.shape[1],round(right)),min(len(pic),round(bottom)))
    if min(box[2]-box[0],box[3]-box[1])>=4:return box

def crop(pic,box):
    l,t,r,b=box
    a=pic[t:b,l:r]
    return a.astype(np.int16)

def change(pic,box,origin):
    patch=crop(pic,box)
    if patch.shape!=origin.shape:return
    d=abs(patch-origin).max(-1)
    return float((d>23).mean()),float(np.minimum(d,90).mean())

class Gauge:
    def __init__(self,rows,pic,source):
        self.labels={}
        self.previous={}
        self.loaded=None
        self.moved=False
        self.receipts=0
        self.prev=False
        self.fresh=None
        self.last={}
        for row in rows:
            if row['conf']<.79:continue
            text=row['text'].strip()
            for name,pat in [('load',LOAD),('stored',STORED)]:
                hit=pat.fullmatch(text)
                if not hit or name in self.labels:continue
                box=region(row,pic,source,bool(hit[1]))
                if box is None:continue
                # A clearly nonempty initial value cannot define empty.
                if hit[1] and int(hit[1])!=0 and name=='load':continue
                v=crop(pic,box)
                if np.ptp(v.astype(int),axis=(0,1)).max()>=28:
                    self.labels[name]=(box,v)
                    self.previous[name]=v
    def read(self,pic):
        self.fresh=None;self.moved=False
        current={}
        for k,(box,baseline)in self.labels.items():
            d=change(pic,box,baseline)
            if not d:continue
            proportion,mean=d
            current[k]=round(mean,1)
            if k=='load':
                self.loaded=True if mean>5.4 and proportion>.062 else False if mean<3.2 and proportion<.042 else None
            if k=='stored':
                fraction,avg=change(pic,box,self.previous[k])
                self.moved=avg>5.4 and fraction>.062
                if self.moved:self.previous[k]=crop(pic,box)
        if self.loaded is not None and self.loaded!=self.prev:
            self.fresh='taken' if self.loaded else 'empty'
            self.prev=self.loaded
            if self.fresh=='empty' and self.moved:self.receipts+=1
        self.last=current
        return self.loaded
