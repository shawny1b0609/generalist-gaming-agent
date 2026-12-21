"""Offer trajectory prediction only on observed geometry and compatible
controls. Relinquish control if a menu or response no longer matches."""
import cv2
def attach(base):
    class Trajectories(base):
        def reset_game(self):
            self._paths=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_paths',None) is None:
                    self._paths=False
                    from .follow_opening import Passage,bind
                    from .linked_avoid import Linked,offer
                    if obs.info.get('grid_frames',4)==4 and obs.info.get('fps',20)==20:
                        p=bind(obs.info)
                        q=offer(obs.info)
                        if p and not q:self._paths=Passage(p,'sweep')
                        if q and not p and obs.info.get('max_keys',3)>=3:
                            self._paths=Linked(q,'autoconfirmfast')
                    self._idle=0
                if self._paths:
                    action=self._paths.step(obs)
                    quiet=action is None or (action.meta or {}).get('skill') in ('cover','await_press','listen','band_no_marker')
                    self._idle=self._idle+1 if quiet else 0
                    if action is not None and self._idle<18:return action
                    self._paths=False
            except (KeyError,TypeError,AttributeError,cv2.error,ValueError,ArithmeticError,IndexError):
                self._paths=False
            return super().step(obs,tools)
    return Trajectories
