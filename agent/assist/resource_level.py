"""Read a horizontal status strip near an explicit resource label.
Uncertain locations and non-contiguous fills abstain. All coordinates
come from recognized text or current pixels. No game-specific palette.
"""
import re,cv2,numpy as np

def strips(pic,rect):
    x,y,x2,y2=map(int,rect)
    h=y2-y
    if h<8:return
    ht,w=pic.shape[:2]
    for a,b in ((x,y2),(x2,round(y-.30*h))):
        x0=max(0,a-round(.9*h));r=min(w,a+round(24*h))
        y0=max(0,b-round(.55*h));d=min(ht,b+round(h*1.7))
        p=pic[y0:d,x0:r].astype(np.float32)
        if p.shape[0]<10 or p.shape[1]<4*h:continue
        # Long edges with two aligned endpoints. It is not enough to
        # have a single boundary, e.g. a real wall under a floating word.
        grad=np.abs(p[1:]-p[:-1]).max(axis=-1)
        mask=(grad>6).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,max(3,round(.3*h)|1)),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,max(9,round(2.1*h)|1)),np.uint8))
        edges=[]
        for j in np.flatnonzero(mask.sum(axis=1)>2.1*h):
            ab=np.flatnonzero(np.diff(np.r_[0,mask[j],0]))
            for left,right in ab.reshape(-1,2):
                l=x0+left
                if not a-.46*h<=l<=a+1.15*h or right-left<2.1*h:continue
                edges.append((l,x0+right,y0+j+1))
        for l,r,top in edges:
            if not b-.24*h<=top<=b+.98*h:continue
            for ll,rr,bot in edges:
                dy=bot-top
                if dy<max(4,.19*h) or dy>1.33*h:continue
                if (r-l)<max(4*dy,2.8*h) or abs(l-ll)>.40*h or abs(r-rr)>.75*h:continue
                xstart=max(l,ll)+2;stop=min(r,rr)-1
                if not (top>=4 and bot+4<=ht and stop>xstart+12):continue
                q=pic[top+1:bot-1,xstart:stop].astype(np.float32)
                flat=np.median(q,axis=0)
                surround=(pic[top-4:top-1,xstart:stop].astype(np.float32).mean(0)+pic[bot+1:bot+4,xstart:stop].mean(0))/2.
                contrast=np.linalg.norm(flat-surround,axis=-1)
                if np.quantile(contrast,.4)<7.5:continue
                if np.percentile(np.std(q,axis=0),75)>18:continue
                align=(abs(l-ll)+abs(r-rr)+.45*abs(a-l)+.5*abs(b-top))/h
                rank=min(18,(r-l)/h)-1.1*align
                yield float(rank),tuple(int(u) for u in (xstart,top,stop,bot))

def locate(pic,rows):
    results=[]
    for row in rows:
        label=' '.join(re.findall('[a-z0-9]+',row['text'].lower()))
        if row.get('conf',0)<.84:continue
        if not re.fullmatch(r'(?:oxygen|o2|air|fuel|energy|health|hp|stamina|shield|battery|mana|breath)(?: remaining| level)?',label):continue
        for score,box in strips(pic,row['xyxy']):
            results.append((score,box,label))
    if not results:return None
    results.sort(reverse=True)
    if any(q[-1]!=results[0][-1] for q in results[1:]):return None
    return results[0][1:]

def profile(pic,box):
    x,y,r,b=box
    body=pic[y+1:b-1,x:r].astype(np.float32)
    if not body.size or b+4>len(pic) or r>pic.shape[1]:return
    fg=body.mean(0)
    bg=(pic[y-4:y-1,x:r].astype(np.float32).mean(0)+pic[b+1:b+4,x:r].mean(0))/2.
    a=fg-bg
    return cv2.blur(a[None,:,:].astype(np.float32),(5,1))[0]

class Bar:
    def __init__(self,pic,rows):
        self.location=locate(pic,rows)
        self.base=None
        self.changed=False
        self.run=0
        self.peak=0.
        if self.location:
            p=profile(pic,self.location[0])
            self.base=np.median(p[:max(4,len(p)//2)],axis=0)
            if np.linalg.norm(self.base)<7.5:self.location=None
    def read(self,pic):
        self.changed=False
        if not self.location:return
        p=profile(pic,self.location[0])
        if p is None or len(p)<24:return
        left=np.median(p[:6],axis=0)
        if np.linalg.norm(left)<6.:return
        anchor=self.base
        if left@anchor<.52*float(anchor@anchor):
            # Many warnings change the fill color near empty.
            if np.linalg.norm(left)<14:return
            anchor=left
        z=(p@anchor)/float(anchor@anchor)
        on=z>.5
        if on[:6].sum()<4:return
        # Use the best left-to-right split. Abstain on striped displays.
        cost=np.r_[0,np.cumsum(~on)]+np.r_[np.cumsum(on[::-1])[::-1],0]
        cut=int(cost.argmin())
        if cost[cut]>max(4,len(z)*.06):return
        if cut<3:return
        value=cut/len(z)
        sample=np.median(p[3:min(20,max(5,cut-1))],axis=0)
        change=float(np.linalg.norm(sample-self.base))
        # Compare the fill to its own former appearance, not a fixed hue.
        # Require evidence of depletion and two views in the new state.
        self.peak=max(self.peak,value)
        suspect=(value<self.peak-.18 and change>max(12,.6*np.linalg.norm(self.base))
                 and np.linalg.norm(sample)>9)
        self.run=self.run+1 if suspect else 0
        self.changed=self.run>=2
        return value
