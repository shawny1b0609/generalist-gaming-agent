"""Find a balance by a visible decrease after spending. Measurements of
health, score and other counters are never accepted on location alone."""
import re
import numpy as np

def amount(text):
    s=text.strip().replace(',','')
    k=re.fullmatch(r'(?:\W*(?:cash|coins?|money|gold|funds?)\s*)?[$€£ ]*(\d{1,7})\s*',s,re.I)
    return int(k[1])if k else None

class Balance:
    def __init__(self,reader,lines,wh):
        self.reader=reader
        self.boxes=[]
        self.start=[]
        self.slot=None
        self.pre=None
        self.last=None
        self.waits=0
        self.good=0
        self.changed=False
        w,h=wh
        for q in lines:
            value=amount(q['text'])
            if q['conf']<.63 or value is None or value<1:continue
            x,y,r,b=q['xyxy']
            margin=max(6,round(.6*(b-y)))
            if r-x>w*.24:continue
            self.boxes.append((max(0,x-margin),max(0,y-1),min(w,r+margin),min(h,b+1)))
            self.start.append(value)
        self.prior=list(self.start)
    def numbers(self,im):
        boxes=self.boxes if self.slot is None else [self.boxes[self.slot]]
        if not boxes:return []
        return [amount(s) if conf>=.76 else None for s,conf in self.reader().read(im,boxes)]
    def note(self,im):
        if self.slot is None:
            self.prior=self.numbers(im)
            return
        self.pre=self.numbers(im)[0]
    def paid(self,im,cost):
        if not cost or not self.boxes:return None
        obs=self.numbers(im)
        if self.slot is None:
            changed=[i for i,(start,end)in enumerate(zip(self.prior,obs)) if start is not None and end is not None
                     and cost*.61<=start-end<=cost*1.15]
            if len(changed)!=1:return None
            self.slot=changed[0]
            self.last=obs[self.slot]
            self.pre=self.prior[self.slot]
        else:self.last=obs[0]
        if self.last is None or self.pre is None:return None
        self.waits=0
        real=cost*.54<=self.pre-self.last<=cost*1.28
        if real:self.good+=1
        return real
    def current(self,im):
        if self.slot is None:return
        self.last=self.numbers(im)[0]
        if self.last is None:return
        return self.last
