"""Pass the visible state to the existing navigation policy. No hints about
capacity enter the reader. Roles lacking a destination do not activate it.
"""
from .contact_effects import Effects
from .pickup_state import Payload

class Readout(Payload):
    last=None
    def trace(self,image,state):
        self.last=super().trace(image,state)
        return self.last

def install(player,mode='explore'):
    view=player.view
    if not hasattr(view,'evidence') or not view.evidence.supported:return
    visible=Readout(view.roles)
    view.evidence=visible
    e=Effects()
    prior=view.view
    def update(obs):
        visible.last=None
        z=prior(obs)
        if z is None:return
        t=obs.frame
        body=z['avatar']
        pickup=view.old_goal
        home=view.home
        level=e.perceive(t,body,pickup,home,visible.last)
        if level is None:return z
        to=e.choose(t,body,pickup,home,mode)
        if to=='collect'and e.target is not None:z.update(role='collect',target=e.target[:3])
        if to=='deliver'and home is not None:z.update(role='deliver',target=home[:3])
        return z
    view.view=update
    view.effects=e
    return e
