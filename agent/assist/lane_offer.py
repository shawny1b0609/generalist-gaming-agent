"""Only offer an avoidance-only controller if the available keys agree.
Yield to the general player on ambiguous movement, lost identity or a changed scene.
"""
from gga.protocol import Action
from .lane_control import directions,Lane
from .safe_corridor import solve

def available(book,info):
    if book is None or book.pointer or book.discrete:return
    layout=directions(info)
    if not layout:return
    allowed=tuple(book.active['direction'])
    pair=(0,1) if layout['axis']==0 else (2,3)
    if any(allowed[i]!=layout['direction'][i]for i in pair):return
    if any(book.key_permission(k)for k in range(9,15)):return
    return layout

class Avoid:
    def __init__(self,layout,stats):
        self.control=Lane(layout,decide=solve)
        self.stats=stats
    def step(self,obs):
        order=self.control.step(obs)
        if order is None:return
        tool,params,meta=order
        if self.control.ready:
            self.stats.setdefault('detected',obs.frame)
            self.stats['directed']=self.control.picks
        return Action(tool,params,meta=meta)
