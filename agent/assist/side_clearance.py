"""Use observed approach speeds to leave room for unseen arrivals.
Never infer a specific hidden object. Clearance is a soft preference."""
import numpy as np
class SafeWindow:
    def __init__(self):
        self.minimum=None
    def adjust(self,body,pace,goal,traj,radii,group=False):
        j=body.j;l=1-j
        if len(radii):
            vel=np.abs(traj[1,:,l]-traj[0,:,l])
            # A reaction can take four frames, then a sidestep may
            # take several more. Prefer a place with time to react.
            travel=np.minimum(18.,4.+4.*(body.size[j]*.5+np.median(radii[:,j]))/max(1.,pace[j]))
            space=np.quantile(vel,.75)*travel+np.median(radii[:,l])+.5*body.size[l]
            space=min(space,(body.hi[l]-body.lo[l])*.29)
            if self.minimum is None:self.minimum=space
            self.minimum=.94*self.minimum+.06*space
        if self.minimum is not None:
            goal[l]=np.clip(goal[l],body.lo[l]+self.minimum,body.hi[l]-self.minimum)
        if group:
            from .group_motion import watch
            traj,radii=watch(body,traj,radii)
        return goal,traj,radii
