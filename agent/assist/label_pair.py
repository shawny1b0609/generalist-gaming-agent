"""Check a broken-up result heading and a small replay action.
No game-specific coordinates, letter replacements, or palette."""
import re
import cv2
from .screen_text import image
from .play_again import terminal,token

def intact(title):
    return terminal(title) and 5<=len(title)<=10

def headings(lines):
    valid=[q for q in lines if q['conf']>=.68 and len(token(q['text']))>=2]
    for u in valid:
        l,t,r,b=u['xyxy']
        if intact(token(u['text']))and u['conf']>=.79:
            yield (l,t,r,b)
        for v in valid:
            x,y,a,c=v['xyxy']
            if x<l or not -.23*(b-t)<=x-r<=1.65*(b-t):continue
            if abs((c+y)-(t+b))>.54*(b-t) or abs((c-y)-(b-t))>.39*(b-t):continue
            if (u['conf']+v['conf'])*.5<.8:continue
            joined=token(u['text'])+token(v['text'])
            if intact(joined):yield (l,min(t,y),a,max(b,c))

def reread(frame,box,reader):
    l,t,r,b=box
    g=frame[t:b,l:r].max(axis=2)
    if not g.size or int(g.max())-int(g.min())<43:return
    _,binary=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if cv2.mean(binary)[0]>127:
        binary=255-binary
        g=255-g
    x,y,w,h=cv2.boundingRect(binary)
    if h<7 or w<.61*(r-l):return
    border=round(h*.17)
    strip=cv2.copyMakeBorder(g[y:y+h,x:x+w],border,border,border,border,cv2.BORDER_CONSTANT)
    votes={}
    for positive in (strip,255-strip):
        f=cv2.cvtColor(positive,cv2.COLOR_GRAY2BGR)
        ((name,confidence),)=reader.read(f,[(0,0,f.shape[1],f.shape[0])])
        key=token(name)
        if confidence>=.72 and key in ('PLAYAGAIN','TRYAGAIN','PLAYONCEMORE','RESTART','RESTARTGAME','REPLAY','RETRY','STARTAGAIN'):
            votes.setdefault(key,[]).append(confidence)
    return any(len(c)==2 and max(c)>.78 for c in votes.values())

def repaired(lines,reader,jpeg):
    heads=list(headings(lines))
    if len(heads)!=1:return
    l,t,r,b=heads[0]
    mid=(l+r)*.5
    if b-t<16:return
    confirmed=[]
    frame=None
    for row in lines:
        a,u,c,v=row['xyxy']
        if (row['conf']<.60 or u<=b or v-u<7 or v-u>.91*(b-t) or
            abs((c+a)*.5-mid)>.42*(r-l) or not 4<=len(token(row['text']))<=14):continue
        # A score breakdown between the heading and action supports a loss.
        if not any(b<q['xyxy'][1]<u and q['conf']>=.77 and
                   abs((q['xyxy'][0]+q['xyxy'][2])*.5-mid)<.5*(r-l) and
                   re.search(r'\d',q['text']) for q in lines):continue
        if frame is None:frame=image(jpeg)
        if reread(frame,(a,u,c,v),reader):confirmed.append((a,u,c,v))
    if len(confirmed)!=1:return
    a,u,c,v=confirmed[0]
    return ((a+c)//2,(u+v)//2),[heads[0],confirmed[0]]
