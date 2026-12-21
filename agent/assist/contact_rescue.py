"""A moving threat may pass the actor. Re-acquire it and use an explicitly described
repelling action only in danger, without taking a key away from the movement.
"""
import numpy as np
from .arrive import intercept,scheduled
from .lane_control import keys
from .ability_effects import identify

def rescue(agent,obs,data):
    if not hasattr(agent,'defence'):
        moves=identify(obs.info)
        powers=[v for v in moves if v.effect=='repel' and v.cooldown>0 and not v.hold]
        agent.defence=powers[0] if len(powers)==1 else None
        agent.next_shove=obs.frame
        agent.gate=agent.other.copy()
        agent.spawn=None
        agent.before_contact=False
        agent.elapsed_near=0
        agent.stats['ability']=agent.defence.key if agent.defence else ''
    goal=agent.other.copy()
    actor=agent.pos
    r=max(data['shape'].shape[:2])
    prior=agent.last_target
    gap=np.linalg.norm(goal-actor)
    if prior is not None and np.linalg.norm(prior-goal)>6*r:
        if np.linalg.norm(prior-agent.gate)<4*r:
            agent.spawn=goal.copy()
            agent.stats['arrivals']=agent.stats.get('arrivals',0)+1
        agent.elapsed_near=0
    away=np.linalg.norm(goal-agent.gate)
    if agent.spawn is not None:
        course=agent.spawn-agent.gate
        path=course/max(1.,np.linalg.norm(course))
    else:path=None
    if gap<r*1.95:agent.elapsed_near+=1
    elif gap>3.5*r:agent.elapsed_near=0
    mode=agent.rule
    if mode in ('again','early','save'):
        agent.rule='firm'
        sequence,attack=intercept(agent,obs,data)
        agent.rule=mode
    else:
        agent.last_target=goal
        tick=data['total']
        start=actor+scheduled(obs,agent.layout,data.get('instant',False))*tick
        target=goal.copy()
        if path is not None:
            center=agent.gate+path*r*1.85
            if away>5*r:
                target=center
            else:
                # Recover laterally if a moving unit turned to go around us.
                # The first part of the move is in the input pipeline.
                d=(goal-agent.gate)@path
                if mode in ('lead','respond'):
                    limit=max(.24*r,min(2.45*r,d-.47*r))
                    target=goal+(limit-d)*path
                elif mode in ('along','sideways'):
                    target=goal+path*max(-.46*r,min(.56*r,.7*r-d))
        v=target-start
        count=np.rint(np.abs(v)/tick).clip(0,2).astype(int)
        attack=bool(gap<2.8*r)
        sequence=[]
        for i in range(2):
            pressed=keys(np.sign(v)*(count>i),agent.layout)
            if attack:pressed.append(agent.button)
            sequence.extend([dict(keys=k,buttons=[],duration_frames=1)for k in (pressed,[])])
    if agent.defence is not None and obs.frame>=agent.next_shove and mode not in ('along','lead'):
        if mode=='early':danger=away<1.5*r
        elif mode=='save':danger=away<.8*r and agent.elapsed_near>=2
        else:danger=away<1.2*r and (gap>1.42*r or agent.elapsed_near>=4)
        if danger:
            power=agent.defence
            # Separate the two attacks: do not assume simultaneous skills can stack.
            sequence[0]['keys']=[power.key]
            agent.next_shove=obs.frame+int(round(power.cooldown*obs.info.get('fps',20)))+8
            agent.stats['used']=agent.stats.get('used',0)+1
    return sequence,attack
