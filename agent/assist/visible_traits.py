"""Resolve words in an instruction to compact visible marks.
Palette names matter only when stated. No global screen coordinates,
fixed arrangement or target appearance are assumed."""
import cv2,numpy as np,re

NAMES=('red','orange','yellow','green','cyan','blue','purple','pink','red')
BINS=(8,21,36,79,98,132,149,171)
COLOR=r'(?:red|green|blue|pink|yellow|purple|violet|cyan|orange)'
def read_traits(lines):
    text=' '.join(t['text']for t in lines if t['conf']>.52)
    text=text.lower().replace('biue','blue').replace('yeliow','yellow').replace('violet','purple')
    text=re.sub(r'\bno[\s.\-]*t[\s.\-]*shirt','no shirt',text)
    text=re.sub(r't[\s.\-]*shirt','shirt',text)
    text=re.sub(r'[^a-z ]+',' ',text)
    words=tuple(re.findall(r'\b'+COLOR+r'\b',text))
    # Attributes are interpreted relative to each other, so two similarly
    # coloured objects with reversed arrangements need not be the same.
    first=re.search(r'\b('+COLOR+r'|no)\s+(?:\w{1,6} )?(?:shirt|top|jacket|hat|cap|hoodie|blouse|upper|head)\b',text)
    second=re.search(r'\b('+COLOR+r')\s+(?:shorts|bottom\w*|pants|skirt|trousers|base|feet|legs)\b',text)
    if not words:return
    above=first[1] if first else ''
    below=second[1] if second else ''
    if not above and not below and len(words)>3:return
    return dict(colors=words,above=above,below=below)
def clean(v):
    return re.sub('[^a-z ]','',v.lower()).strip()
def caption(lines):
    return [t['xyxy'] for t in lines if len(clean(t['text']))>=3 and t['conf']>=.65]
def command(lines,allowed):
    for t in lines:
        w=clean(t['text'])
        if t['conf']>=.69 and w in allowed:
            x,y,u,v=t['xyxy']
            return ((x+u)//2,(y+v)//2)
def proposals(img,lines,traits):
    h,w=img.shape[:2]
    u=min(h,w)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    pattern=(sat>169)&(val>73)
    # Discard a full-field flood when extracting compact foreground.
    raw=pattern.astype(np.uint8)
    for l,t,r,b in caption(lines):
        raw[max(0,t-2):b+2,max(l-2,0):r+2]=0
    k=max(3,(int(.0046*u)//2)*2+1)
    mask=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    count,assignment,boxes,_=cv2.connectedComponentsWithStats(mask)
    tags=traits['colors']
    options=[]
    for i in range(1,count):
        x,y,a,b,l=map(int,boxes[i])
        if not u*.004<=min(a,b)or max(a,b)>.24*u or l<u*u*.000029:continue
        if l<a*b*.20:continue
        yy,xx=np.where((assignment[y:y+b,x:x+a]==i)&pattern[y:y+b,x:x+a])
        if len(yy)<20:continue
        yy+=y;xx+=x
        ident=np.searchsorted(BINS,hue[yy,xx])
        labels=np.array(NAMES)[ident]
        by={word:float(np.mean(labels==word))for word in set(tags)}
        colors={word:float(np.mean(labels==word))for word in set(labels)}
        colors={k:v for k,v in colors.items() if v>=.094}
        matches=sum(by[k]>.09 for k in set(tags))
        intensity=sum(by.values())
        useful={k:float(np.mean(yy[labels==k])) for k,v in by.items()if v>.085}
        tall=b/(a+1)
        spread=np.clip(np.log(l/max(16.,.000143*u*u))*.19,-.4,.38)
        score=2.*matches+.8*intensity+.42*min(1.,b/(a*.95))+spread
        above=traits['above'];below=traits['below']
        if above and below:
            if above=='no':
                score+=.67*(len(colors)==1)+.44*(.58<=tall<=1.65)
                if tall>1.86:score-=.7
            elif above==below:
                score+=1.05*(len(colors)==1)+min(.95,.40*tall)
            elif above in useful and below in useful:
                score+=1.33*np.clip((useful[below]-useful[above])/(.27*b),-1.,1.)+.67*(b>a*.87)
        dx=xx-(x+.5*a);dy=yy-(y+.53*b)
        n=int(np.argmin(dx*dx+dy*dy))
        options.append(dict(point=[int(xx[n]),int(yy[n])],extent=[x,y,a,b],colors=sorted(map(str,colors)),
                            count=matches,score=round(float(score),3)))
    return sorted(options,key=lambda v:-v['score'])
