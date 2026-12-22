"""For continuous-fire mouse games, aim using an agreed pair of views.
The relay's original menu and recovery behavior remains in force.
"""
from gga.protocol import Action
from .lead_tool import Lead
import numpy as np

def guided(scroll=False,free=None,manager=None):
    choose=Lead
    if scroll:
        from scroll_aim import ScrollLead
        choose=ScrollLead
    # The application defines its relay in a later notebook cell.
    import relay_control as relay
    if free:
        from .free_aim import install,Plane
        install(relay)
    if getattr(relay.Pointer,'map_reader',False):return
    class Guide(relay.Pointer):
        map_reader=True
        def __init__(self,info):
            super().__init__(info)
            self.panel=choose('track')
            self.space=Plane(free,manager,info) if free else None
        def act(self,obs):
            if all(k in self.text for k in ('play','click','menu')) and relay.top_action(obs.image):
                self.panel=choose('track')
                if free:self.space.reset_round()
                return super().act(obs)
            choices=relay.candidates(obs.image)
            picture=relay.read_scene(obs.image)
            centre=relay.compact(picture)
            if centre is not None and choices:self.confirmed=True
            if not choices or not centre:
                self.gaps+=1
                if (not self.confirmed and obs.frame>=self.open_after) or self.gaps>12:return
                if not choices:return Action('skip',{})
                centre=(.5,.5)
            else:self.gaps=0
            w,h=obs.info['width'],obs.info['height']
            point=relay.select(choices,centre,w,h)
            held=[k for k,v in zip('swda',self.keys)if v in obs.held['keys']]
            walk=relay.steering(centre,held,point)
            try:
                if scroll:self.panel.held=tuple(obs.held['keys'])
                aim,_=self.panel.choose(obs.frame,obs.image,(w,h),centre,choices,point,walk)
                if np.isfinite(aim).all():point=aim
                if self.space and self.panel.features is None:
                    point,walk=self.space.adjust(obs.frame,picture,held,choices,(w,h),centre,point,walk,relay)
            except (ArithmeticError,ValueError,IndexError):
                self.panel=choose('track')
                if free:self.space.reset_round()
            x,y=int(point[0]*w),int(point[1]*h)
            actual=[self.keys['swda'.index(k)]for k in walk]
            return Action('sequence',dict(steps=[dict(x=x,y=y,buttons=['left'],keys=actual,
                                                     duration_frames=1)for _ in range(4)]))
    relay.Pointer=Guide
