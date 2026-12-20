"""Re-read a button caption after removing a possible leading icon.
A single game-over label and an unambiguous action beneath it are required.
"""
import re
from .screen_text import image

def icon_action(lines,reader,raw):
    from .resume_play import again,end_label
    from .play_again import token
    over=[v for v in lines if v['conf']>=.80 and end_label(v['text'])]
    if not over:return
    options=[]
    for line in lines:
        text=line['text'].strip()
        if line['conf']<.74:continue
        m=re.fullmatch(r'(\S{1,2})\s+(.+)',text)
        if not m:
            if again.match(text):return
            continue
        if m[1].lower()in ('no','or','to','do','on','/','if','do','x','&'):continue
        action=m[2].strip(' .!?-')
        if not again.fullmatch(action):
            if again.match(text):return
            continue
        l,t,r,b=line['xyxy']
        w=r-l
        if w<28 or b-t<7:continue
        if not any(t>=v['xyxy'][3]for v in over):continue
        options.append((l,t,r,b,action))
    if len(options)!=1:return
    l,t,r,b,action=options[0]
    # Duplicate recognition with two masks guards against swallowing another word.
    im=image(raw)
    boxes=[(l+round(p*(r-l)),t,r,b) for p in (.075,.115,.155,.195,.235)]
    labels=reader.read(im,boxes)
    ok=[box for box,(word,confidence)in zip(boxes,labels) if confidence>=.84 and token(word)==token(action)]
    if len(ok)<2:return
    return ((ok[0][0]+r)//2,(t+b)//2)
