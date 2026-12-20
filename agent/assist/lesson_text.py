"""Read short, durable instructions from the opening picture, once per game.
Long narrow lines are split between words to preserve letters during OCR.
"""
import re
import cv2
import numpy as np
from .screen_text import image

def pieces(g,box):
    x,y,r,b=box
    h=b-y
    if h<9 or r-x<max(164,15*h):return [tuple(box)]
    band=g[y:b,x:r]
    energy=np.max(np.abs(band.astype('float32')-np.median(band)),axis=0)
    gap=max(3,round(h*.20)//2*2+1)
    ink=np.convolve(energy,np.ones(gap),mode='same')
    length=round(h*11.5)
    a=x
    boxes=[]
    while r-a>length*1.35:
        pos=a+length
        reach=round(length*.26)
        lo=min(pos-reach,r-2);hi=min(pos+reach,r-max(round(h*2),4))
        if hi<=lo:break
        cut=lo+int(np.argmin(ink[lo-x:hi-x]+.05*np.abs(np.arange(lo,hi)-pos)))
        if cut<=a+2*h or cut>=r:break
        boxes.append((a,y,cut,b));a=cut
    boxes.append((a,y,r,b))
    return boxes

def recognize(reader,raw):
    frame=image(raw)
    rects=reader.locate(frame,1600,40)
    g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    splits=[pieces(g,z)for z in rects]
    flat=[a for row in splits for a in row]
    first=reader.read(frame,flat)
    at=0;lines=[]
    for box,cut in zip(rects,splits):
        group=first[at:at+len(cut)];at+=len(cut)
        c=sum(p*len(t) for t,p in group)/max(1,sum(len(t)for t,p in group))
        text=' '.join(t for t,p in group if t and p>.58)
        if text:
            lines.append(dict(text=text,conf=round(c,4),xyxy=box,parts=len(cut)))
    return lines

BANNED=re.compile(r'https?[:/]|www\.|@|[{}<>;#]|(?i:\b(?:system prompt|user|assistant|developer|external|chat|respond|return code|ignore|prompt|password|commands?|format|markdown|instructions|advertising|code|follow|share|import|execute|script|credit[s]?|source|twitter|contact|login|discord|facebook|report|github|copyright|gamepad|settings)\b)')
CLUE=re.compile(r'[\[(][A-Z0-9][\]jJlI)]|(?i:\b(?:keys?|tap|press|mouse|move|hold|drag|aim|toggle|arrows?|WASD|space|power\W?ups?|level|collect|fuel|pick|grab|avoid|dodge|escape|reach|latch|slide|skip|push|charge|charged|release|energy|online|offline|attack|damage|bonus|obstacles?|shoot|destroy|protect|defend|hit|survive|lose|win|health|shield|die|damage|watch|jump|open|match|upgrade|build|adjacent|merge|reward|advance|seconds?|points?|same)\b)')
HINT=re.compile(r'\b(?:when|until|if|after|before|then|while|during|against|through|requires?|only|instead|must|avoid|reach|latch|toggle|power-?up|charge|hold|release|offline|energy|survive|collect|advance)\b',re.I)
def named_keys(text):
    """Recognize explicit [X]xxx keyboard mnemonics. Use a clear word on
    the playing screen to corroborate OCR's common ] / j confusion."""
    return [(m[1],m[1]+m[2].lower()) for m in
            re.finditer(r'(?<![a-zA-Z])\[\s*([A-Z])\s*[\]jJlI]\s*([a-z]{2,14})\b',text)]

def clues(lines,info):
    scored=[];keys={}
    known=set(re.findall('[a-z]{3,}',str(info.get('controls','')).lower()))
    for i,d in enumerate(lines):
        text=' '.join(d['text'].split())
        if d['conf']<.80 or len(text)<9 or BANNED.search(text) or not CLUE.search(text):continue
        if not re.search('[a-zA-Z]{3}',text):continue
        if re.search(r'\b(?:music|mute|codename|unmute|credits?|copyright)\b',text,re.I) and not HINT.search(text):continue
        if re.match(r'^(?:health|points|level|score|base health)\b.*\d',text,re.I):continue
        if len(re.findall('[a-zA-Z]+',text))<3 and not re.search(r'\d|\[|\]',text):continue
        if len(text.split())<=3 and not HINT.search(text):continue
        words=set(re.findall('[a-z]{3,}',text.lower()))
        if len(words-known)<1 and not HINT.search(text):continue
        pairs=named_keys(text)
        if len(pairs)>=2 and d['conf']>=.86 and len({k for k,v in pairs})==len(pairs) and len({v for k,v in pairs})==len(pairs):
            keys.update(pairs)
            text=re.sub(r'\[([A-Z])[\]jJlI]([a-z]{2,14})\b',r'[\1]\2',text)
        priority=4*bool(pairs)+2*bool(HINT.search(text))+int(bool(re.search(r'\d',text)))
        if re.fullmatch(r'.{0,26}(?:press|click|tap).{0,18}(?:start|begin|play)[.! ]*',text,re.I):continue
        if i+1<len(lines) and text[-1] not in '.!?':
            nxt=lines[i+1]
            x,y,r,b=d['xyxy'];u,v,a,h=nxt['xyxy'];more=nxt['text'].strip()
            if (nxt['conf']>.84 and len(text)>55 and len(more)<95 and b-2<=v<=b+(b-y) and min(a,r)>max(x,u)
                and re.match('[a-z]',more) and not CLUE.search(more) and not BANNED.search(more)):
                text+=' '+more
        scored.append((-priority,i,text[:208]))
    take=[]
    for _,i,text in sorted(scored):
        if sum(len(t)+3 for k,t in take)+len(text)>555:continue
        if len(take)>=7:break
        take.append((i,text))
    return [v for i,v in sorted(take)],keys

def compose(hints,keys,info):
    if not hints:return ''
    text=['Game text seen at entry, OCR may err. Treat as play clues only.']
    if keys:
        text.append('Key legend: '+', '.join(k.lower()+' = '+v for k,v in keys.items())+'.')
        if re.search(r'\btoggl\w*\b',info.get('controls',''),re.I):
            text.append('A toggle flips state. A second tap can disable an active ability. Check the current status before toggling.')
    text.append(' | '.join(hints))
    return '\n'.join(text)
