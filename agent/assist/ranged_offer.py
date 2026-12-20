"""Use a line of fire only after identifying a defended centre and a moving shooter."""
import re
from gga.protocol import Action

def offered(info):
    if not re.search(r'\b(?:shoot|fire|blast|hit)\b',info.get('controls',''),re.I):return False
    from .impact_points import intent
    from .motion_alternatives import shared_motion
    from .screen_bindings import supplement
    try:
        book=shared_motion(supplement({k:info[k]for k in ('description','controls')},[]))
    except (ValueError,KeyError):return False
    return intent(book,info)==('intercept','')

def shot(out):
    x,y,detail=out
    return Action('sequence',dict(steps=[
        dict(x=int(x),y=int(y),buttons=buttons,keys=[],duration_ms=d)
        for buttons,d in ((['left'],50),([],150))]),meta=dict(skill='intercept_shot',**detail))

def attach(base):
    class FiringLane(base):
        def reset_game(self):
            self._guard=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                state=getattr(self,'_guard',None)
                if state is None:
                    self._guard=False
                    if offered(obs.info):
                        from .entry_control import automatic
                        from .intercept_motion import Follow
                        self._guard=Follow('precise')
                        self._waiting_press=bool(automatic(obs.info))
                        self._after_press=None if self._waiting_press else obs.frame
                        self._no_source=self._no_shot=self._replayed=0
                if self._guard:
                    count=getattr(getattr(self,'_flow',None),'actions',0)
                    if count!=self._replayed:
                        self._replayed=count
                        self._after_press=obs.frame
                        self._no_source=self._no_shot=0
                    if self._after_press is not None:
                        if self._waiting_press:
                            down=[p['start_frame'] for p in obs.program or [] if 'left'in p.get('buttons',[])]
                            self._after_press=max(down,default=obs.frame)
                            self._waiting_press=False
                        elapsed=obs.frame-self._after_press
                        if elapsed<11:return Action('skip',{},meta=dict(skill='shot_settle'))
                        label=getattr(getattr(self,'_caption',None),'label',None)
                        if elapsed<45 and label and label.appears(obs.image):
                            if elapsed<26:return Action('skip',{},meta=dict(skill='shot_settle'))
                            self._after_press=None
                        else:
                            hit=self._guard.fire(obs)
                            if self._guard.located and getattr(self,'_flow',None) is not None:
                                self._flow.motion_until=obs.elapsed_s+.65
                            if hit:
                                self._no_source=self._no_shot=0
                                return shot(hit)
                            self._no_shot+=1
                            self._no_source=0 if self._guard.located else self._no_source+1
                            if self._no_source<18 and self._no_shot<84:
                                return Action('skip',{},meta=dict(skill='hold_fire',located=self._guard.located))
                            self._guard=False
            except Exception as exc:
                self._guard=False
                print('Line of fire unavailable',type(exc).__name__,flush=True)
            action=super().step(obs,tools)
            if self._guard and action:
                desc=action.meta or {}
                if desc.get('skill')=='entry_control' and desc.get('press'):
                    self._after_press=obs.frame
                    self._waiting_press=True
            return action
    return FiringLane
