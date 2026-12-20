"""Represent a turn as clockwise displacement in screen coordinates.
Direction, absolute position and a switch that reverses motion are different
actuators. The positional goal used by a planner can be shared across them.
"""
import re,math
from gga.protocol import Action

def binding(info,book):
    c=info['controls'].lower().replace('center','centre')
    text=info['description'].lower()+' '+c
    if not any(w in text for w in ('steer','tube','orbit','around','circl','turn','rotation','dial')):return
    if 'angle' in c and ('around' in c or 'circl' in c) and 'centre' in c and book.pointer and ('cursor'in c or 'mouse'in c):
        return ('position',)
    keys={seq[0].lower():seq[0]for k,seq in book.describe()['slots'].items()if seq and len(seq)==1 and book.key_permission(k)}
    if 'clockwise'in c:
        # Accept symmetric control phrasing ("A turns clockwise and D
        # counter-clockwise"). Do not infer clockwise from left/right.
        pos=re.search(r'\b(\w+)\s+(?:(?:to|turns?|rotates?|moves?)\s+)?clockwise\b',c)
        neg=re.search(r'\b(\w+)\s+(?:(?:to|turns?|rotates?|moves?)\s+)?(?:counter|anti)[- ]?clockwise\b',c)
        if pos and neg and pos[1]in keys and neg[1]in keys and pos[1]!=neg[1]:
            return 'direction',keys[pos[1]],keys[neg[1]]
    if len(keys)==1 and re.search(r'\b(?:change\w*|flip\w*|reverse\w*|switch\w*)\s+(?:(?:its|the|your)\s+)?direction\b',c):
        return 'reverse',next(iter(keys.values()))
    return None

def tap(key,skill='begin'):
    return Action('sequence',dict(steps=[dict(keys=[key],buttons=[],duration_frames=2),
                                        dict(keys=[],buttons=[],duration_frames=2)]),meta=dict(skill=skill))

def send(rule,obs,value,meta,center=None):
    keys=[]
    if rule[0]=='position':
        w,h=obs.info['width'],obs.info['height']
        x,y,r=center if center is not None else (w/2,h/2,.35*min(w,h))
        x=min(w-1,max(0,round(x+r*math.cos(value))))
        y=min(h-1,max(0,round(y+r*math.sin(value))))
        return Action('move',dict(x=x,y=y),meta=meta)
    if rule[0]=='direction'and value:keys=[rule[1]if value>0 else rule[2]]
    if rule[0]=='reverse'and value:
        pressed=tap(rule[1])
        return Action('sequence',pressed.params,meta=meta)
    return Action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_frames=4)]),meta=meta)
