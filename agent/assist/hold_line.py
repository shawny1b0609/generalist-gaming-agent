"""Keep an intercept in front of a defended point after an observed approach."""
from .arrive import scheduled,intercept
from .lane_control import keys
import numpy as np

def station(agent,obs,data):
    # First attack: no assumption about what will happen after contact.
    p=agent.pos
    g=agent.other
    r=max(data['shape'].shape[:2])
    if not hasattr(agent,'home'):
        if agent.last_target is None or np.linalg.norm(g-p)<5*r or np.linalg.norm(agent.last_target-p)>2.2*r:
            return intercept(agent,obs,data)
        agent.home=agent.last_target.copy()
        lane=g-agent.home
        agent.path=lane/max(1.,np.linalg.norm(lane))
        agent.meeting=p.copy()
        agent.stats.update(target=agent.home.tolist(),from_where=g.tolist(),size=r)
    tick=data['total']
    origin=p+scheduled(obs,agent.layout,data.get('instant',False))*tick
    above=agent.path
    to=agent.home+above*r*{'post':1.4,'gap':2.6,'side':1.4,'touch':.64,'press':1.4,'meet':1.4}[agent.rule]
    if agent.rule=='side':
        to=to+np.array([-above[1],above[0]])*tick*2.
    if agent.rule=='meet':
        forward=above@((g-agent.home))
        to=agent.home+above*(min(r*3.5,max(r*.75,forward-r*.80)))
    v=to-origin
    count=np.rint(np.abs(v)/tick).clip(0,2).astype(int)
    near=np.linalg.norm(g-p)<2.4*r or agent.rule!='press'
    sequence=[]
    for n in range(2):
        key=keys(np.sign(v)*(count>n),agent.layout)
        if near:key.append(agent.button)
        sequence.extend([dict(keys=k,buttons=[],duration_frames=1)for k in (key,[])])
    return sequence,bool(near)
