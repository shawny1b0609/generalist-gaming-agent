"""Keep the picture, omit a likely counter glyph from the object samples.
Only small singleton components near the border are eligible. A number on a
tile or an entire strip of the playing field must not disappear with the HUD.
"""
import cv2,numpy as np
from functools import lru_cache
from .visual_legend import foreground
from .piece_groups import panel

def shape(mask):
    x,y,w,h=cv2.boundingRect(mask)
    if w<3 or h<4:return None
    m=cv2.resize(mask[y:y+h,x:x+w],(20,28),interpolation=cv2.INTER_AREA)
    return (m.astype(np.float32)/255.).reshape(-1)

@lru_cache(1)
def bank():
    # Rendered outlines are generic digit shapes. No captured game glyphs.
    masks=[]
    for font in (cv2.FONT_HERSHEY_SIMPLEX,cv2.FONT_HERSHEY_DUPLEX,cv2.FONT_HERSHEY_TRIPLEX,
                 cv2.FONT_HERSHEY_COMPLEX,cv2.FONT_HERSHEY_PLAIN):
        for thick in (1,2,3,4):
            for c in '0123456789':
                canvas=np.zeros((56,52),np.uint8)
                cv2.putText(canvas,c,(3,43),font,1.28,255,thick,cv2.LINE_AA)
                sample=shape(canvas)
                if sample is not None:masks.append(sample)
    return np.asarray(masks)

def digit_score(crop):
    bg=np.median(np.vstack((crop[0],crop[-1],crop[:,0],crop[:,-1])),0)
    power=np.max(np.abs(np.float32(crop)-bg),axis=2).astype(np.uint8)
    if power.max()<38:return 0.
    _,bw=cv2.threshold(power,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    count,labels,stats,xy=cv2.connectedComponentsWithStats(bw)
    if count<=1:return 0.
    center=np.array(bw.shape[::-1])*.5
    gap=np.sum(((xy[1:]-center)/center)**2,axis=1)
    area=stats[1:,4]
    idx=1+np.argmax(area/(1.+gap*6.))
    mask=np.uint8(labels==idx)*255
    item=shape(mask)
    if item is None:return 0.
    known=bank()
    # A solid disk or rectangle is a poor candidate, even if one thickly
    # rendered digit has similar average brightness.
    if float(item.mean())>.72:return 0.
    return float(np.max(np.sum(np.minimum(item,known),1)/np.maximum(1.,np.sum(np.maximum(item,known),1))))

def propose(jpeg,info,details=None,separate=False):
    if separate:
        from .separate_samples import sample
        base,items=panel(jpeg,sample)
    else:base,items=panel(jpeg)
    v=cv2.imdecode(np.frombuffer(base,np.uint8),cv2.IMREAD_COLOR)
    h=v.shape[0]-128
    rows=foreground(items,info)
    keep=[]
    scale=max((q['raw'][0][7]for q in items),default=0.)
    for i in rows:
        sample=items[i]
        x,y=sample['center']
        area=sample['raw'][0][7]
        lone=sample['examples']==1 and min(y,1.-y)<.105 and area<scale*.43
        score=digit_score(v[h+9:h+85,i*84+4:i*84+80])if lone or details is not None else 0.
        if details is not None:details.append((i+1,lone,round(score,3)))
        if lone and score>=.67:continue
        keep.append(i)
    if len(keep)<2:keep=rows
    if len(keep)==len(items):return base,items
    strip=v.copy()
    strip[h:]=237
    result=[]
    for j,i in enumerate(keep):
        result.append(dict(items[i],id=j+1))
        strip[h+9:h+85,j*84+4:j*84+80]=v[h+9:h+85,i*84+4:i*84+80]
        cv2.putText(strip,str(j+1),(j*84+32,h+116),cv2.FONT_HERSHEY_DUPLEX,.91,(5,5,5),2,cv2.LINE_AA)
    return cv2.imencode('.jpg',strip,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes(),result
