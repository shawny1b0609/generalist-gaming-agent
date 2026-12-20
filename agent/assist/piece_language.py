"""Match words about appearance in the briefing to this palette only.
No color index or game-specific categories enter the motor model.
"""
import cv2,numpy as np
from .piece_groups import prompt

def term(f):
    bgr=np.array([f[4:7]],np.float32).clip(0,255)/255.
    hue,s,v=cv2.cvtColor(bgr[None],cv2.COLOR_BGR2HSV)[0,0]
    if s<.17:
        return 'white' if v>.7 else ('black or dark gray' if v<.36 else 'gray or white')
    names=('red','orange','yellow','green','cyan','blue','purple','pink','red')
    ix=np.searchsorted([14,39,72,158,198,255,293,344],hue)
    return ('dark 'if v<.38 else '')+names[ix]

def grounded(info,items):
    table=[]
    for i in items:
        x,y=i['center']
        f=i['raw'][0]
        shade=term(f)
        table.append(f"{i['id']}  {shade}, count {i['examples']}, sample at {int(x*100)}% from left {int(y*100)}% from top.")
    details='\n'.join(table)
    start=prompt(info).split('Return only')[0]
    return start+"""
Image measurements of the numbered crops. Colors are estimates.
"""+details+"""
Cross-check the controls and objective with color words, location and repeated shapes.
For delivery, pick up one kind of object and return it to a different kind of object.
Only assign attack if the player has a weapon. Do not assign particles or backgrounds.
Return just JSON with keys self, collect, drop, avoid, attack. Each value is an integer ID or 0."""
