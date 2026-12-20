"""Measure small option groups and their visible tooltips in the current game.
No absolute hue or ordering is assigned a meaning. Giving the cursor a
destination does not buy an item."""
import cv2
import re
import numpy as np

def palette(im,before,point,width,reference=None):
    if im.shape!=before.shape:return []
    diff=cv2.absdiff(im,before)
    delta=np.maximum.reduce(cv2.split(diff))
    highest=np.maximum.reduce(cv2.split(im))
    lowest=np.minimum.reduce(cv2.split(im))
    color=cv2.subtract(highest,lowest)
    area=np.uint8((delta>52)&(color>38))
    n,groups,stats,_=cv2.connectedComponentsWithStats(area)
    candidates=[]
    for i,row in enumerate(stats[1:],1):
        x,y,w,h,s=map(int,row)
        if not(.32*width<min(w,h)and max(w,h)<2.5*width and .65<w/h<1.55):continue
        if s<.60*w*h:continue
        p=(x+w//2,y+h//2)
        if np.linalg.norm(np.subtract(p,point))>7.5*width:continue
        shade=np.median(im[y:y+h,x:x+w].reshape(-1,3),axis=0)
        candidates.append(dict(p=p,w=w,h=h,color=shade))
    if reference:
        seen={}
        for q in candidates:
            scores=[]
            for j,ref in enumerate(reference):
                relative=max(abs(np.log(q[key]/ref[key]))for key in ('w','h'))
                color=float(np.linalg.norm(ref['color']-q['color']))
                if color<52. and relative<.17:scores.append((color+70.*relative,j))
            if scores:
                score,j=min(scores)
                if j not in seen or score<seen[j][0]:seen[j]=(score,q)
        return [dict(seen[j][1],index=j) for j in sorted(seen)]
    if not 2<=len(candidates)<=12:return []
    def aligned(a,b):
        x,y=np.abs(np.subtract(a['p'],b['p']))
        return min(x,y)<.24*width and max(x,y)<7.*width and abs(a['w']-b['w'])<.25*width
    group=max(([b for b in candidates if aligned(a,b)]for a in candidates),key=len)
    axis=int(np.argmax(np.ptp(np.array([b['p'] for b in group]),axis=0)))
    return sorted(group,key=lambda p:p['p'][axis])if len(group)>=2 else []

def attribute(text,name,default=1.):
    found=re.search(r'\b(?:'+name+r')\W*(?:[Il|1]\s+)?(very\s+)?(low|short|slow|medium|normal|high|large|long|fast)\b',text,re.I)
    if not found:return default
    level=found[2].casefold()
    return 1.30 if level in ('high','large','long','fast')else .71 if level in ('low','short','slow')else 1.

def details(lines,p,span):
    local=[]
    for v in lines:
        l,t,r,b=v['xyxy']
        if max(abs(.5*(l+r)-p[0]),abs(.5*(b+t)-p[1]))>span*6. or v['conf']<.58:continue
        local.append(v['text'])
    text=' '.join(local)
    key=re.search(r'\b(damage|range|power|rate|speed|cost|build|fires?|attack)\b',text,re.I)
    if not key:return
    head=next((v for v in local if re.match(r'^\s*[\$£€]?\s*\d+\b(?!\s*[/%])',v)),None)
    cost=None
    if head:
        m=re.search(r'\d+',head)
        if m and 0<int(m[0])<100000:cost=int(m[0])
    return dict(caption=head or '',cost=cost,damage=attribute(text,'damage|power'),
         reach=attribute(text,'range|reach'),rate=attribute(text,'rate|speed|fires?'),lines=local[:8])

def rank(options,learned,style='efficient'):
    values=[]
    for i,q in enumerate(options):
        record=learned.get(i)
        if not record:values.append(0.);continue
        cost=record['cost']
        if not cost:values.append(0.);continue
        if style=='cheap':values.append(1./cost);continue
        reach=record['reach']**(.85 if style!='range'else 2.2)
        values.append(record['damage']*record['rate']*reach/cost)
    return list(map(int,np.argsort(-np.asarray(values),kind='stable')))
