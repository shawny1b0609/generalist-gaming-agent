"""Match a requested arrangement of coloured parts.
Keep touching regions of different hues separate until their relation
is checked. All distances are measured relative to the parts or screen."""
import numpy as np,cv2
from .visible_traits import NAMES,BINS,caption,proposals

def painted(img,lines):
    h,w=img.shape[:2]
    s=min(h,w)
    hue,chroma,lum=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
    hue[chroma<177]=255
    hue[lum<93]=255
    text=caption(lines)
    for l,t,r,b in text:
        hue[max(0,t-2):b+2,max(l-2,0):r+2]=255
    lut=np.zeros(256,np.uint8)
    labels=list(dict.fromkeys(NAMES))
    for j in range(180):lut[j]=labels.index(NAMES[np.searchsorted(BINS,j)])+1
    pixels=cv2.LUT(hue,lut)
    # Word balloons and menu portraits may share a colour with a target.
    # Lower the confidence of small items directly aligned with a paragraph.
    axes=[]
    for a,b,c,d in text:
        cx=(a+c)/2
        group=[z for z in text if z[0]<=cx<=z[2]]
        if len(group)>=4:
            ce=np.median([(t[0]+t[2])/2 for t in group])
            axes.append((ce,max(t[3]for t in group),np.median([t[2]-t[0]for t in group])))
    parts=[]
    for ix,name in enumerate(labels,1):
        mask=cv2.inRange(pixels,ix,ix)
        if cv2.countNonZero(mask)<20:continue
        k=1+2*int(.00155*s)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
        _,ids,boxes,_=cv2.connectedComponentsWithStats(mask)
        for num in np.flatnonzero(boxes[:,4]>=max(11,.000018*s*s)):
            if not num:continue
            x,y,a,b,n=map(int,boxes[num])
            if min(a,b)<max(3,s*.0028) or max(a,b)>.24*s or n<.21*a*b:continue
            v,u=np.where((ids[y:y+b,x:x+a]==num)&(pixels[y:y+b,x:x+a]==ix))
            if len(u)<12:continue
            l=int(np.argmin((u-.5*a)**2+(v-.53*b)**2))
            near=any(abs(x+a*.5-cx)<.24*width and 0<y-cy<1.2*width for cx,cy,width in axes)
            parts.append(dict(x=x,y=y,a=a,b=b,cx=x+.5*a,cy=y+.5*b,n=n,
                              name=name,point=[int(x+u[l]),int(y+v[l])],margin=2.85 if near else 0.))
    return parts

def paired(img,lines,traits):
    above,below=traits['above'],traits['below']
    if not above or not below:return proposals(img,lines,traits)
    s=min(img.shape[:2])
    parts=painted(img,lines)
    results=[]
    def add(p,score,other=None):
        group=[p]if other is None else [p,other]
        x,y=min(q['x'] for q in group),min(q['y'] for q in group)
        w,h=max(q['x']+q['a'] for q in group)-x,max(q['y']+q['b'] for q in group)-y
        colors=sorted(set(q['name'] for q in group))
        results.append(dict(point=p['point'],extent=[x,y,w,h],colors=colors,count=len(colors),
                            score=round(float(score-max(z['margin'] for z in group)),3)))
    for p in parts:
        if p['name']!=below:continue
        x,y,a,b=p['x'],p['y'],p['a'],p['b']
        elong=b/a
        size=p['n']/(s*s)
        scale=float(np.clip(.28*np.log(size/.00018),-.52,.37))
        v=0.;touch=0.
        for o in parts:
            if o is p:continue
            dx=abs(o['cx']-p['cx'])/max(a,o['a'])
            dy=(y-o['y']-o['b'])/max(5,min(b,o['b']))
            ratio=o['n']/p['n']
            overlap=(min(x+a,o['x']+o['a'])-max(x,o['x']))/min(a,o['a'])
            if -.35<=dy<=.46 and overlap>.48 and dx<.50 and .28<=ratio<=5:
                v=max(v,min(1.,(overlap+.25)*(1-max(0,dy))))
                if o['name']==above and above!=below:
                    value=4.3+1.7*overlap-1.2*dx-2.8*abs(dy)
                    value+=.9-.83*abs(np.log(ratio/1.65))+.54*min(1,(b+o['b'])/max(a,o['a']))
                    add(p,value+scale,o)
            gap=max(x-o['x']-o['a'],o['x']-x-a,y-o['y']-o['b'],o['y']-y-b)
            if gap<.3*min(a,b)and .26<=ratio<=5:touch=max(touch,1.)
            if above not in ('no',below)and o['name']==above and -.95<dy<1. and dx<1.18 and gap<.41*max(a,b):
                if abs(o['cy']-p['cy'])<.84*max(b,o['b']):
                    add(p,2.6-.64*abs(np.log(ratio/1.65))-.7*max(0,gap)/max(a,b)+scale,o)
        if above=='no':
            # Expect a short lower part with no matching upper region.
            value=3.7-.97*abs(np.log(elong/.93))-.55*max(0,elong-1.64)
            value-=2.85*v+.62*touch
            if elong<.52:value+=.53
            if size>.00118:value-=1.58
            if elong>1.65 and size>.00062:value-=.89
            add(p,value+scale*.26)
        elif above==below:
            value=3.25-.94*abs(np.log(elong/2.08))-.46*touch-1.45*v
            if size<.00028:value-=1.2
            add(p,value+scale)
        elif not v:add(p,.36+scale)
    if not results:return proposals(img,lines,traits)
    found=[];points=set()
    for r in sorted(results,key=lambda q:-q['score']):
        key=tuple(r['point'])
        if key not in points:found.append(r)
        points.add(key)
    return found
