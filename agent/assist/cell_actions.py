"""Isolated click, then observe a visual effect before the next choice."""
import numpy as np,cv2
from gga.protocol import Action

def view(o):
    return cv2.imdecode(np.frombuffer(o.image,np.uint8),cv2.IMREAD_COLOR)

def click(o,xy,name,*,away=None,**details):
    x,y=map(int,xy)
    if not (0<=x<o.info['width'] and 0<=y<o.info['height']):return
    path=[dict(x=x,y=y,keys=[],buttons=buttons,duration_frames=n)
          for buttons,n in (([],1),(['left'],1),([],2))]
    if away:
        path[-1]['duration_frames']=1
        u,v=map(int,away)
        if 0<=u<o.info['width'] and 0<=v<o.info['height']:
            path.append(dict(x=u,y=v,keys=[],buttons=[],duration_frames=1))
    return Action('sequence',dict(steps=path),meta=dict(skill=name,**details))

def wait(name,**details):
    return Action('skip',{},meta=dict(skill=name,**details))

def crops(image,layout,f=.36,res=28):
    return np.array([cv2.resize(image[layout.around(i,f)],(res,res),interpolation=cv2.INTER_AREA)
                     for i in range(layout.count)],np.float32)
