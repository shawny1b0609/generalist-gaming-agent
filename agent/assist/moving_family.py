"""Find recurring moving visual units from a small sample of normal play.
Outputs an observed patch and tentative locations. There is no assumption
that repeated objects must be bad. That decision belongs to the caller.
"""
import cv2,numpy as np
from .visible_parts import objects

def patch_at(rgb,v):
    h,w=rgb.shape[:2]
    x,y,c,d=v[:4];a,b=round(c),round(d)
    l,t=round(x-a/2),round(y-b/2)
    if l<0 or t<0 or l+a>w or t+b>h:return
    return rgb[t:t+b,l:l+a].copy()
def boxes(rgb):
    h,w=rgb.shape[:2]
    lo=max(5,min(h,w)*.009)
    data=np.concatenate([objects(rgb,k)for k in ('outline','light','energy')])
    x,y,a,b,m=data.T
    keep=(np.minimum(a,b)>=lo)&(np.maximum(a,b)<=min(w,h)*.16)&(a/b>.38)&(b/a>.38)&(m>=.14*a*b)
    keep&=(x-a/2>=0)&(y-b/2>=0)&(x+a/2<=w)&(y+b/2<=h)
    data=data[keep]
    # Do not issue separate template requests for near-identical crops.
    samples=[]
    for row in data[np.argsort(-data[:,4])]:
        u,v,a,b,_=row
        if any(abs(u-x)<.23*s and abs(v-y)<.23*t and abs(s/a-1)<.3 and abs(t/b-1)<.3 for x,y,s,t,_ in samples):continue
        samples.append(row)
        if len(samples)>=75:break
    return np.array(samples,np.float32).reshape(-1,5)

def match(m,pattern,min_score=.69,max_count=56):
    a=cv2.matchTemplate(m,pattern,cv2.TM_CCOEFF_NORMED)
    h,w=pattern.shape[:2]
    span=(round(.72*min(h,w)))|1
    top=cv2.dilate(a,np.ones((span,span),np.uint8))
    y,x=np.where((a==top)&(top>=min_score))
    idx=np.argsort(-a[y,x])[:max_count]
    return np.stack((x[idx]+w/2,y[idx]+h/2,a[y[idx],x[idx]]),1).astype(np.float32)
def centers(image,pattern,minimum=.69):
    return match(image,pattern,minimum)[:,:2]

def learn(prev,current,max_tries=18):
    h,w=current.shape[:2]
    scale=min(1.,388/max(h,w))
    old,now=[cv2.cvtColor(cv2.resize(q,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)for q in (prev,current)]
    rows=boxes(current)
    if not len(rows):return []
    step=cv2.absdiff(now,old)
    rank=[]
    for v in rows:
        patch=patch_at(step,v*scale)
        if patch is None or min(patch.shape)<6:continue
        altered=(patch>22).mean()
        if altered<.09:continue
        quality=altered**.5*min(v[2],v[3])**.56
        rank.append((quality,v))
    chosen=[];tried=0
    for _,v in sorted(rank,key=lambda z:-z[0]):
        a,b=v[2:4]
        if any(np.linalg.norm(np.subtract(loc[:2],v[:2]))<min(a,b)*.42 for item in chosen for loc in item['centers']):continue
        key=patch_at(now,v*scale)
        if key is None or min(key.shape)<6:continue
        if key.std()<6:continue
        tried+=1
        if tried>max_tries:break
        latest=match(now,key,.66)
        if not 3<=len(latest)<=45:continue
        recent=match(old,key,.62)
        if len(recent)<2:continue
        near=np.linalg.norm(latest[:,None,:2]-recent[None,:,:2],axis=-1)
        delta=latest[:,:2]-recent[near.argmin(1),:2]
        dist=np.linalg.norm(delta,axis=1)
        moving=(dist>1.4)&(dist<min(h,w)*.29*scale)
        if moving.sum()<2 or moving.mean()<.45:continue
        template=patch_at(current,v)
        if template is None:continue
        quality=(moving.sum()**.85)*(np.median(latest[:,2])**2)*min(min(a,b),min(w,h)*.075)**.45
        speed=np.median(dist[moving])/scale
        chosen.append(dict(box=v[:4].tolist(),template=template,centers=latest[:,:2]/scale,
            count=int(moving.sum()),weight=round(float(quality),4),speed=round(float(speed),3)))
    return sorted(chosen,key=lambda v:-v['weight'])
def at_body(rgb,xy,size):
    v=boxes(rgb)
    if not len(v):return
    dist=np.linalg.norm((v[:,:2]-xy)/np.maximum(3,v[:,2:4]),axis=1)
    candidate=(dist<=.70)
    shape=np.linalg.norm(np.log(v[:,2:4]/np.maximum(size,5)),axis=1)
    score=dist+shape*.38
    if not candidate.any():return
    k=np.argmin(np.where(candidate,score,1.e5))
    p=patch_at(rgb,v[k])
    if p is None:return
    return v[k],p
