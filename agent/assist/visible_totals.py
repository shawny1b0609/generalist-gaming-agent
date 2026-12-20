"""Find a visible run total, including counters drawn below their labels.
The first detection uses the screen. Follow the printed digits in a small crop
after that. Re-scan on a lost label. Do not confuse 'best' with the current run.
"""
import unicodedata
import re,math
from .screen_text import image

def clean(s):
    s=unicodedata.normalize('NFKC',s).strip().lower()
    s=re.sub(r'\b[5s$](?:c|e)[o0]re','score',s)
    s=re.sub(r'(?<=\d)\.\s+(?=\d)','.',s)
    return s.replace('_',' ').strip()
_READING=re.compile(r"(?:^|[^a-z])(score|points?|distance|gold|money|height|kills?|coins?|wave|round|floors?|levels?|time survived)\b",re.I)
_INVALID=re.compile(r"(?:be[5s]t|hi(?:gh)?|top|record|bonus|target|next|need|cost|your highest|price|spend|to beat|per sec|^max)",re.I)
def digits(s):
    s=s.strip(' :=+-~_$|£#')
    a=re.fullmatch(r'([\dOo, ]{1,12}(?:\.\d{1,4})?)(?:\s+(?:pts?|points?)|\s*(?:km|m|s|ft|px))?',s)
    if not a:return
    t=re.sub('[, ]','',a.group(1)).replace('o','0').replace('O','0')
    if not t or len(t)>10:return
    num=float(t)
    return num if 0<=num<1e9 else None

def categories(brief):
    rule=clean(brief)
    want=['score','point']
    for label in ('distance','height','time survived','wave','money','gold','coin','floor','level','kill','round'):
        if re.search(r'\b'+label+r's?\b',rule):want.append(label)
    return want

def values(rows,want):
    scalar=[]
    for row in rows:
        if row['conf']<.62:continue
        num=digits(clean(row['text']))
        if num is not None:scalar.append((num,row))
    for row in rows:
        if row['conf']<.58:continue
        s=clean(row['text'])
        match=_READING.search(s)
        if not match or _INVALID.search(s[:match.start()+1]):continue
        name=match.group(1).rstrip('s')
        if name not in want:continue
        rank=want.index(name)
        value=digits(s[match.end():])
        box=row['xyxy']
        x,y,r,b=box
        if value is not None:
            yield (rank+.35*(1-row['conf']),value,name,box,'row')
            continue
        if len(s[match.end():].strip(' #=:-_'))>1:continue
        h=max(6,b-y)
        for v,o in scalar:
            left,top,right,bottom=o['xyxy']
            dy=((top+bottom)-(y+b))*.5/h
            gap=(left-r)/h
            if -.5<=gap<=8 and abs(dy)<.58 and bottom-top>.29*h:
                loss=.06*max(gap,0)+abs(dy)*.4
                align='right'
            elif .5<dy<2.35 and min(right,r)-max(left,x)>0:
                loss=.12*dy+abs(x+r-left-right)*.08/h
                align='below'
            else:continue
            yield (rank+.06+loss+.3*(1-o['conf']),v,name,o['xyxy'],align)

def locate(rows,description):
    return min(values(rows,categories(description)),default=None)

def expand(box,shape,mode):
    x,y,r,b=box
    h=b-y
    if mode=='row':pads=(.15,.39)
    elif mode=='below':pads=(1.,.18)
    else:pads=(1.22,.40)
    return [max(0,x-int(h*pads[0])),max(0,y-int(h*.04)),
            min(shape[1],r+int(h*pads[1])),min(shape[0],b+int(h*.04))]

class Printed:
    def __init__(self,reader,brief,side=1280):
        self.net=reader
        self.brief=brief
        self.side=side
        self.shape=self.box=self.kind=self.mode=None
        self.last=-99
        self.scan_at=0
        self.stable=0
        self.latest=[]
        self.n=0
        self.total_full=self.total_crop=0

    def update(self,jpeg,t):
        frame=image(jpeg)
        shape=frame.shape[:2]
        result=None
        self.n+=1
        if self.box and self.shape==shape and t<self.scan_at:
            self.total_crop+=1
            label,conf=self.net.read(frame,[self.box])[0]
            label=clean(label)
            val=None
            if conf>=.63:
                if self.mode=='row':
                    m=_READING.search(label)
                    if m and m.group(1).rstrip('s')==self.kind and not _INVALID.search(label[:m.start()+1]):
                        val=digits(label[m.end():])
                else:val=digits(label)
            if val is not None:
                self.last=t
                self.stable+=1
                result=val
            elif t-self.last>1.8:self.scan_at=t
        if self.shape!=shape or t>=self.scan_at:
            self.shape=shape
            self.total_full+=1
            side=(self.side,int(self.side*1.12),int(self.side*.80))[self.total_full%3-1]
            self.latest=self.net.scan(frame,side)
            found=locate(self.latest,self.brief)
            if found:
                _,result,self.kind,box,self.mode=found
                self.box=expand(box,shape,self.mode)
                if self.mode=='row' and self.stable==0:self.box[2]=min(shape[1],self.box[2]+1)
                self.last=t
                self.scan_at=t+(6 if result<10 else 10)
            else:
                self.box=None
                self.scan_at=t+min(8.,1.+self.total_full*.5)
        return result
