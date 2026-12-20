"""Bind screen displacement to the available direction keys. Optional clicks share that plan."""
from .student import sequence,Action
import numpy as np

# The permission table uses positive y up. Network vectors and the screen use positive y down.
# KEY_ORDER already inverts the vertical component when building physical key commands.
KEY_ORDER=[2,1,0,5,4,3,8,7,6]
directions=np.array([(x,y)for x in (-1,0,1)for y in (-1,0,1)],np.float32)

def build(book,info,keys,uv,tap):
    wh=np.array((info['width'],info['height']),np.int32)
    key=KEY_ORDER[int(keys[0]*3+keys[1]+4)]
    assert book.key_permission(key)
    btn=[0]*4
    aim=[None]*4
    if book.pointer_permission(1):
        for j in range(2):
            if not tap[j]:continue
            point=np.clip(np.round(uv[j]*wh).astype(int),0,wh-1).tolist()
            btn[j*2]=1
            aim[2*j:2*j+2]=[point,point]
        if 1 in book.held_buttons and any(btn):
            start=next(i for i,u in enumerate(btn)if u)
            for i in range(start,4):
                btn[i]=1
                if aim[i] is None:aim[i]=aim[i-1]
    return sequence(book.active,[key]*4,btn,aim,info)
