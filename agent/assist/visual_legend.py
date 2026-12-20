"""Reduce repeated decoration but keep small distinct objects.
The observation itself remains available to the reader even for unlisted shapes.
"""
import numpy as np,cv2,re
from .piece_groups import panel,assign
from .piece_language import term

def foreground(items,info):
    if len(items)<5:return list(range(len(items)))
    # Deduplicate a field of near-identical tiny specks in many palette
    # variants. Keep a whole family if the manual distinguishes its hue.
    first=np.array([q['raw'][0]for q in items])
    count=np.array([q['examples']for q in items])
    size=np.sqrt(first[:,2]*first[:,3])
    scale=np.partition(size,-2)[-2]
    spread=np.maximum(first[:,2],first[:,3])/np.minimum(first[:,2],first[:,3])
    small=(size<scale*.32)&(count>=2)&(spread<1.35)
    pile=np.abs(size[:,None]/size[None,:]-1.)<.25
    variants=(pile&small[None,:]).sum(-1)
    keep=[]
    brief=info.get('description','').lower()
    for i in range(len(items)):
        color=term(first[i]).split()[-1]
        named=re.search(r'\b'+re.escape(color)+r'\b',brief)
        if not (small[i]and variants[i]>=3) or named:keep.append(i)
    return keep

def compact(jpeg,info):
    image,items=panel(jpeg)
    ids=foreground(items,info)
    if len(ids)==len(items):return image,items
    view=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
    h=view.shape[0]-128
    out=view.copy()
    out[h:]=237
    shortlist=[]
    for j,i in enumerate(ids):
        attrs=dict(items[i],id=j+1)
        shortlist.append(attrs)
        x0=j*84
        x1=i*84
        out[h+9:h+85,x0+4:x0+80]=view[h+9:h+85,x1+4:x1+80]
        cv2.putText(out,str(j+1),(x0+32,h+116),cv2.FONT_HERSHEY_DUPLEX,.91,(5,5,5),2,cv2.LINE_AA)
    return cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes(),shortlist
