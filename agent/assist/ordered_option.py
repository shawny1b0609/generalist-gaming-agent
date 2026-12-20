"""A measured row of absolute inputs inside the current game; no external geometry."""
from .ordered_catch import offer,signs,Intercept
from gga.protocol import Action
def attach(base):
    class Ordered(base):
        def reset_game(self):
            self._row=None
            self._pending_start=False
            self._played=None
            self._returns=0
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_row',None) is None:
                    self._row=False
                    self._played=None;self._returns=0
                    keys=offer(obs.info)
                    if keys and signs(self._reader().scan(obs.image,1280,32)):
                        self._row=Intercept(keys,'early')
                if self._row and self._played is not None:
                    count=getattr(getattr(self,'_flow',None),'actions',0)
                    if self._returns!=count:
                        self._returns=count;self._played=obs.frame
                    # At the first observation after a late reply the mouse may
                    # still be moving to the button. The game has not received
                    # the click yet. Start the settle period on actual delivery.
                    if getattr(self,'_pending_start',False):
                        clicks=[step['start_frame'] for step in obs.program or []
                                if 'left' in step.get('buttons',[])]
                        self._played=max(clicks,default=obs.frame)
                        self._pending_start=False
                    elapsed=obs.frame-self._played
                    if elapsed<14:return Action('skip',{},meta=dict(skill='alignment_wait'))
                    label=getattr(getattr(self,'_caption',None),'label',None)
                    if label and elapsed<43 and label.appears(obs.image):
                        if elapsed<30:return Action('skip',{},meta=dict(skill='wait_for_open'))
                        # Only after the actual press and grace period has
                        # expired should Entry decide whether to try again.
                        self._played=None
                    else:
                        action=self._row.decide(obs)
                        if action is not None:return action
                        if not self._row.prev_failed and self._row.zero<18:
                            return Action('skip',{},meta=dict(skill='recheck_position'))
                        self._row=False
            except Exception as exc:
                self._row=False
                print('Choice alignment unavailable',type(exc).__name__,flush=True)
            choice=super().step(obs,tools)
            if self._row and choice is not None:
                meta=choice.meta or {}
                if meta.get('skill')=='entry_control'and meta.get('press'):
                    self._played=obs.frame
                    self._pending_start=True
            return choice
    return Ordered
