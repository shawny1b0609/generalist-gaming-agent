"""Use a known cost and an advertised reward to time spending and waves.
Relate effects to the option names and the current scene's own icon colours.
"""
import cv2
import re
import numpy as np

def tool_names(record):
    txt=record.get('caption') or ''
    names=re.findall(r'[A-Za-z][A-Za-z-]{2,}',txt)
    group=names[-1].lower() if names else None
    # The price and object name can be two OCR boxes on the same line.
    # Accept only a short name next to that price, never the opponent
    # reported by a later "bonus vs ..." row.
    parts=record.get('lines') or []
    if group is None and txt in parts:
        j=parts.index(txt)
        for ix in (j+1,j-1):
            if ix<0 or ix>=len(parts):continue
            m=re.fullmatch(r'\s*([a-zA-Z][a-zA-Z-]{1,18})(?:\s+(?:turret|tower))?\s*',parts[ix],re.I)
            if m and not re.fullmatch('cost|price|money|next|wave|power|speed|level|damage|range|rate|tower|build',m[1],re.I):
                group=m[1].lower()
                break
    special=re.search(r'\+\s*(\d{1,3})\s*%\s*(?:vs\.?|against)\s*([a-z]+)', ' '.join(record.get('lines',[])), re.I)
    if not special:return group,None,0.
    return group,special[2].lower(),int(special[1])*.01

def unit_shares(im,board,icons):
    if len(icons)<2:return {}
    field=cv2.resize(im,board.shape,interpolation=cv2.INTER_AREA)
    colors=np.uint8([v['color']for v in icons])[None]
    palette=cv2.cvtColor(colors,cv2.COLOR_BGR2HSV)[0].astype(float)
    area=cv2.cvtColor(field,cv2.COLOR_BGR2HSV)
    pixels=area[(board.route>0)&(area[:,:,1]>100)&(area[:,:,2]>80)]
    if len(pixels)<20:return {}
    distance=np.abs(pixels[:,:1]-palette[None,:,0])
    distance=np.minimum(distance,180.-distance)
    distance[:,palette[:,1]<80]=999.
    best=np.argmin(distance,axis=1)
    near=distance.min(axis=1)<12
    if near.sum()<20:return {}
    weights=np.bincount(best[near],minlength=len(icons))
    return {i:round(float(v/weights.sum()),3)for i,v in enumerate(weights)}

def evaluate(learned,offered,shares,previous,style):
    scores=[]
    names={tool_names(v)[0]:i for i,v in learned.items()}
    for i in sorted(offered):
        v=learned.get(i)
        if not v or not v['cost']:continue
        label,target,bonus=tool_names(v)
        bonus*=shares.get(names.get(target),0.) if target else 0.
        damage=v['damage']
        rate=v['rate']
        reach=v['reach']
        dmg=damage*rate
        score=dmg*reach**.72*(1.+bonus)/v['cost']
        if style in ('balance','rotate','protect'):
            # Keep a distinct estimate for each group. A weak counter
            # that cannot fire over a section may waste most of its reach.
            score*=1.+1.25*bonus
            score*=min(1.35,reach)**.8
        if style in ('vary','plan','income','balance','rotate','protect'):
            score/=1.+previous.count(i)*.24
        scores.append((score,-i))
    if scores:return -max(scores)[1]

def optional_reward(lines,info):
    ctrl=info.get('controls','').lower()
    if not re.search(r'(\bearly\b|call the next\b|send next)',ctrl):return False
    return any(re.search(r'\b(?:send|call|next|wave)\b.*\+\s*\d+',v['text'],re.I) for v in lines)
