"""A confirmed entry is a boundary between runs, not an in-game click.
Click carries held keyboard inputs across the boundary. Set an explicit
empty state to let the next movement produce an actual key-down event."""
from gga.protocol import Action

def release_on_entry(o,tools,action):
    if not action or action.tool!='click':return action
    if (action.meta or {}).get('skill') not in ('entry_control','new_round','resume'):return action
    if not (o.held or {}).get('keys') or action.params.get('button','left')!='left':return action
    if not any((t.get('name') if isinstance(t,dict) else getattr(t,'name',None))=='sequence' for t in tools):
        return action
    x,y=action.params['x'],action.params['y']
    steps=[dict(keys=[],buttons=[],duration_frames=1),
           dict(keys=[],buttons=['left'],x=x,y=y,duration_frames=2),
           dict(keys=[],buttons=[],duration_frames=1)]
    return Action('sequence',dict(steps=steps),meta=dict(action.meta,released_previous=True))

def attach(base):
    class RoundStart(base):
        def step(self,o,tools):
            return release_on_entry(o,tools,super().step(o,tools))
    return RoundStart
