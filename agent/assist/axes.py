"""Coordinates of a fixed attack direction. Key meanings, not key codes, define an axis."""
import re
import numpy as np

# grid index (dx+1)*3+(dy+1), plus y denotes up
DIRECTIONS={'right':0,'down':1,'left':2,'up':3}
def axis_from_instruction(words):
    text=words.lower()
    if re.search(r'\b(mouse|pointer|aim|rotat\w*|last|facing|toward|diagonal\w*|angle)\b',text):return None
    match=re.findall(r'\b(?:fir(?:e|es|ing)|shoot(?:s|ing)?|throw(?:s|ing)?|attack(?:s|ing)?)\s+(?:directly |straight |to the )?(right|left|up|down)(?:wards?)?\b',text)
    if len(set(match))!=1:return None
    return DIRECTIONS[match[0]]

def mapping(k,slots=21):
    # Map each real-world key into the shared frame.
    order=list(range(slots))
    for a in range(9):
        x,y=a//3-1,a%3-1
        for _ in range(k%4):x,y=-y,x
        order[a]=(x+1)*3+(y+1)
    assert len(set(order))==slots
    return order

def fixed_axis(labels,allowed):
    options={i:axis_from_instruction(labels[i])for i in range(9,15)if allowed[i]}
    if not options or None in options.values():return None
    a=options[min(options)]
    if not all(v==a or v==(a+2)%4 for v in options.values()):return None
    return a
