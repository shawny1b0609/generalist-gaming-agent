"""Deliver a legal sequence of key-down edges while accounting for
unavoidable pending inputs. Align a short approach before making contact.
"""
import numpy as np
from .control_trace import controls
from .lane_control import keys

def scheduled(obs,layout,immediate):
    f=obs.frame
    plan=obs.program or []
    final=4
    current=np.zeros(2)
    queued=np.zeros(2)
    for i in range(final):
        now=next((z.get('keys',[]) for z in plan if z['start_frame']<=f+i<z['end_frame']),[])
        state=controls(layout,now)
        if i>0 or not immediate:queued+=np.where(state==current,0.,state)
        current=state
    return queued
def engage(obs,layout,data,position,target,button,rule):
    tick=data['total']
    immediate=data.get('instant',False)
    p=position+scheduled(obs,layout,immediate)*tick
    v=target-p
    h,w=data['shape'].shape[:2]
    reach=np.array([w,h],np.float32)
    # A body with a small footprint can be blocked on a diagonal. If both
    # sides are close to touching, first clear the smaller remaining offset.
    align=int(np.argmin(abs(v)))
    depth=1-align
    if rule=='front':
        align=0 if h>w else 1
        depth=1-align
    count=np.rint(np.abs(v)/tick).astype(int).clip(0,2)
    if rule in ('square','front') and count[align]>0 and abs(v[depth])<1.46*reach[depth]:
        count[depth]=0
    if rule=='front' and count[align]>0 and abs(v[depth])<.87*reach[depth] and abs(v[align])<reach[align]*1.9:
        v[depth]=-np.sign(v[depth] if abs(v[depth])>.2*tick else 1.)*tick
        count[depth]=1
    near=np.linalg.norm(target-p)<max(h,w)*1.28 or np.linalg.norm(target-position)<max(h,w)*1.2
    cmd=[]
    for i in (0,1):
        down=keys(np.sign(v)*(count>i),layout)
        if near:down.append(button)
        cmd.extend([dict(keys=down,buttons=[],duration_frames=1),dict(keys=[],buttons=[],duration_frames=1)])
    return cmd,bool(near)

def counter(agent,obs,data):
    target=agent.other.copy()
    position=agent.pos
    m=agent.rule
    dist=np.linalg.norm(target-position)
    radius=max(data['shape'].shape[:2])
    step=data['step']
    fire=dist<2.8*radius
    if agent.last_target is not None:
        dx=target-agent.last_target
        speed=np.linalg.norm(dx)
        if .15*step<speed<3.5*step:
            agent.moving=dx
        elif speed>4*radius:
            agent.moving=None
    agent.last_target=target
    if dist<1.4*radius:
        agent.touched+=1
        if agent.touched==1:agent.meeting=position.copy()
    q=target
    if agent.moving is not None:
        axis=np.argmax(np.abs(agent.moving))
        rel=(position[axis]-target[axis])*np.sign(agent.moving[axis])
        if m in ('brace','anchor','wait') and -1.1*radius<rel<2.7*radius:
            q=q.copy();q[axis]=position[axis]
    if m=='anchor' and agent.touched>0:
        q=agent.meeting
    if m=='wait' and agent.touched>=2 and dist>radius*3:
        q=position
    sequence,_=engage(obs,agent.layout,data,position,q,agent.button,'square' if m=='push' else 'round')
    for r in sequence[::2]:
        if agent.button in r['keys']:r['keys'].remove(agent.button)
        if fire:r['keys'].append(agent.button)
    return sequence,fire

def intercept(agent,obs,data):
    radius=max(data['shape'].shape[:2])
    goal=agent.other
    p=agent.pos
    dist=np.linalg.norm(goal-p)
    prior=agent.last_target
    if prior is not None and np.linalg.norm(prior-p)<2.1*radius and dist>5*radius:
        # After an encounter the next unit may reappear far away.
        # Protect a useful position instead of chasing the spawn point.
        agent.touched+=1
        if agent.meeting is None or agent.rule=='return':agent.meeting=p.copy()
    agent.last_target=goal.copy()
    near=dist<radius*1.95
    dt=data['step']
    v=goal-p
    if agent.meeting is not None and agent.rule in ('patrol','return','firm'):
        if dist>radius*3.1:
            v=agent.meeting-p
            if agent.rule=='firm':v=np.zeros(2)
    if agent.rule in ('drive','firm'):near=True
    count=np.where(abs(v)>.60*dt,2,0)
    way=keys(np.sign(v)*(count>0),agent.layout)
    if near:way.append(agent.button)
    cmd=[dict(keys=x,buttons=[],duration_frames=1)for x in (way,[],way,[])]
    return cmd,near
