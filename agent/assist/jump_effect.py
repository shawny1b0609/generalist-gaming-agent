"""Two different devices can both say 'move left or right, jump now'.
Ask for effects with explicit controls only. The desired direction of travel
is taken from the goal, rather than implicitly assuming ascent.
"""
import re
import numpy as np
import cv2
from gga.protocol import Action
from .play_bounds import bounds

def bind(info,book):
    if not book or book.discrete:return
    c=info['controls'].lower()
    d=info['description'].lower()
    if 'platform' not in d:return
    goal=None
    if re.search(r'\b(down|descend|drop|depth|below|deeper)\b',d):goal=1
    elif re.search(r'\b(up|climb\w*|height|high|higher|highest|top|upward\w*)\b',d):goal=-1
    if goal is None:return
    if book.pointer and book.pointer_permission(1) and 'left'in c and 'right'in c and 'mouse'in c and 'click'in c:
        return dict(device='mouse',way=goal,begin=book.begin)
    if book.pointer or not all(book.key_permission(i)for i in (1,7)):return
    # Only the separately declared jump key may accompany horizontal motion.
    slots=book.describe()['slots']
    options=[s[0]for i,s in slots.items() if i>=9 and book.key_permission(i)and len(s)==1]
    jump=next((z for z in options if re.search(r'\b'+re.escape(z.lower())+r'(?: key)?\s+to\s+jump\b',c)),None)
    if not jump and ('jump'in c or not re.search(r'\b(bounce|fall\w*|descend)\b',d)):return
    return dict(device='key',way=goal,left=slots[1][0],right=slots[7][0],jump=jump,begin=book.begin)

def surface(image):
    raw=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    x,y,w,h=bounds(raw)
    return raw[y:y+h,x:x+w],(2*x,2*y,2*w,2*h)

def command(spec,obs,box,values,meta):
    assert len(values)==4
    x,y,w,h=box
    act=[]
    for delta,jump in values:
        d=dict(keys=[],buttons=[],duration_frames=1)
        if spec['device']=='mouse':
            d.update(x=min(obs.info['width']-1,round(x+(.5+.39*delta)*w)),
                     y=min(obs.info['height']-1,round(y+.54*h)))
            if jump:d['buttons']=['left']
        else:
            if delta:d['keys'].append(spec['left'if delta<0 else 'right'])
            if jump and spec['jump']:d['keys'].append(spec['jump'])
        if act and all(act[-1][k]==v for k,v in d.items()if k!='duration_frames'):
            act[-1]['duration_frames']+=1
        else:act.append(d)
    return Action('sequence',dict(steps=act),meta=meta)
