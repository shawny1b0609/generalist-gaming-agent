"""Tap only an identified ability whose own visible gauge is full.
Buttons are looked up by their labels. Use stereo readings of the same
current screen to suppress a near-miss such as 10% read as 100%.
"""
import re
from .screen_text import image

def instructions(info):
    controls=info.get('controls','')
    if not re.search(r'(?i)(?:charge|fill|meter|bars?|ready)\b.{0,32}(?:100\s*%|full)',controls):return {}
    keys={}
    for m in re.finditer(r'(?<!\w)([A-Z])\s+(?:(?:to|uses?|triggers?|for)\s+)?(?:the |a )?(\w+)\s+(\w+)',controls):
        if m[2].lower() in ('move','moves','press','start','or','and','the'):continue
        tokens=(m[2].lower(),m[3].lower())
        if set(tokens).intersection(('weak','light','strong','heavy','special','strike','cut','attack','fire','blast','dash','shield','hit')):
            keys[m[1].lower()]=tokens
    return keys

def bars(lines,desc,w,h):
    result={}
    for key,names in desc.items():
        matched=[]
        for r in lines:
            text=r['text'].lower()
            keyprint=bool(re.search(r'(?:\(|\[|\b)'+re.escape(key)+r'(?:\)|\])',text))
            words=re.findall(r'[a-z]+',text)
            if r['conf']>=.63 and ((keyprint and any(v in words for v in names)) or all(v in words for v in names)):
                matched.append(r)
        if len(matched)!=1:continue
        x,y,right,bottom=matched[0]['xyxy'];size=bottom-y
        if size<7 or bottom+size>=h:continue
        result[key]=[(max(0,x),bottom-int(.20*size),min(w,x+int(a*size)),bottom+int(b*size))
                       for a,b in ((2.2,.64),(2.3,.78))]
    if len(set(row[0]for row in result.values()))!=len(result):return {}
    return result

def percent(row):
    s,conf=row
    m=re.fullmatch(r'\s*(\d{1,3})\s*[%％]\s*',s)
    if m and conf>=.76 and int(m[1])<=100:return int(m[1])

class Meter:
    def __init__(self,desc,reader):
        self.desc=desc
        self.reader=reader
        self.zones={}
        self.first=True
        self.due=0
        self.scan_at=0
        self.used={}
        self.latest={}
        self.spent={}
        self.issued=0
        self.verified=0
    def check(self,obs,blocked):
        t=obs.frame
        if not self.desc or not self.reader or t<self.due:return
        if not self.zones:
            if t<self.scan_at:return
            self.scan_at=t+90
            lines=self.reader().scan(obs.image,1280,30)
            self.zones=bars(lines,self.desc,obs.info['width'],obs.info['height'])
            if not self.zones:return
        boxes=sum(self.zones.values(),[])
        reads=list(map(percent,self.reader().read(image(obs.image),boxes)))
        self.latest={}
        for i,k in enumerate(self.zones):
            a,b=reads[2*i:2*i+2]
            if a is not None and a==b:
                self.latest[k]=a
                if a<100 and k in self.spent:
                    if 0<t-self.spent[k]<40:self.verified+=1
                    self.spent.pop(k)
        self.due=t+(4 if blocked or self.spent else 10)
        # A gauge being full says when the action works. It doesn't say
        # there is a target in range. That is the caller's responsibility.
        if not blocked:return
        avail=[k for k,v in self.latest.items()if v==100 and t-self.used.get(k,-99)>16]
        if not avail:return
        choice=min(avail,key=lambda k:(self.desc[k][0] in ('strong','heavy'),k))
        self.used[choice]=t
        self.spent[choice]=t
        self.issued+=1
        return choice
    def restart(self):
        self.spent.clear()
        self.latest={}
        self.used.clear()
