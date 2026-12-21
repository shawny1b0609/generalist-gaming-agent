"""Infer on-screen counters from captions, aligned values and group membership.
A changing digit can be paired as a moving target. Retain the measured region
for this round rather than reserving a fixed fraction of every image."""
import re
LABEL=re.compile(r'^(?:time(?:r| left)?|clock|score|best|record|high score|combo|lives|life|points|gold|level|round|wave|hits|misses|caught|kills|hp|health|streak|count|left|accuracy|coins|total|money)(?:\s*[: ]\s*[x×]?\d+[\d,:./%sm]*)?$',re.I)
VALUE=re.compile(r'^[#x×$]?\s*\d[\d ,:./%×xsm]*$',re.I)
def readouts(rows,w,h):
    captions=[];values=[];other=[]
    for q in rows:
        if q['conf']<.72:continue
        x,y,r,d=map(float,q['xyxy'])
        if min(x,w-r,y,h-d)<-1 or d-y<4 or d-y>.095*h:continue
        text=' '.join(q['text'].strip(' :.').lower().split())
        box=(x,y,r,d)
        if LABEL.fullmatch(text):captions.append(box)
        if VALUE.fullmatch(text):values.append(box)
        if text in ('modes','menu','help','pause','settings','restart','reset','shop','home'):other.append(box)
    result=[]
    for x,y,r,d in captions:
        size=d-y
        aligned=[a for a in captions if abs(a[1]-y)<1.1*size]
        if len(aligned)<2 and min(y,h-d,x,w-r)>.135*min(w,h):continue
        close=[]
        for a,b,c,f in values:
            below=abs(b-d)<1.14*size and abs(x-a)<max(size*1.75,(r-x)*.75) and f>y+.86*size
            after=abs(y-b)<size*.6 and -.28*size<a-r<size*1.25
            if below or after:close.append((a,b,c,f))
        if not close and len(aligned)<2:continue
        group=close+[(x,y,r,d)]
        l=min(u[0]for u in group);t=min(u[1]for u in group)
        k=max(u[2]for u in group);g=max(u[3]for u in group)
        pad=size*.68
        result.append((round(l-pad),round(t-.36*size),round(k+pad),round(g+.48*size)))
    for x,y,r,d in other:
        if min(y,h-d,x,w-r)<.16*min(w,h):
            m=.65*(d-y)
            result.append((round(x-m),round(y-m),round(r+m),round(d+m)))
    return result

def covered(items,x,y):
    return any(a<=x<=b and c<=y<=d for a,c,b,d in items)
