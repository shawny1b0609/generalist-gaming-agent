from .briefing import decode
from gga.protocol import Action
def sequence(lay,keys,press,aim,info):
    # The last held state automatically expires at the next decision. All-idle is explicit.
    steps=[]
    last=None
    for index,(key,btn) in enumerate(zip(keys,press)):
        physical=decode(lay,key)
        if len(physical)>info.get('max_keys',4):
            physical=physical[:info['max_keys']]
        step=dict(keys=physical,buttons=[('left','right')[btn-1]]if btn else [])
        pt=aim[index] if isinstance(aim,list) and len(aim)==4 else aim
        if pt is not None:step.update(x=int(pt[0]),y=int(pt[1]))
        if last==step:steps[-1]['duration_frames']+=1
        else:
            last=step
            steps.append(dict(**step,duration_frames=1))
    return dict(steps=steps)

