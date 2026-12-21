"""Scout by moving between area actions. Take both key roles from this run."""
from .discover_inputs import Experiment,potential,now_action
import math

class Survey:
    def __init__(self,keys,mode='pace'):
        self.test=Experiment(keys)
        self.ready=False;self.mode=mode
        self.period=None
    def step(self,obs):
        act=self.test.conduct(obs)
        if act is not None:return act
        if not self.ready:
            pos=self.test.mapping()
            if 'world'not in pos or'area'not in pos:return
            self.walk=pos['world'];self.fire=pos['area']
            eye=self.test.seen[self.fire]
            f=self.test.seen[self.walk]
            delta=max(.1,math.hypot(*f['flow']))
            # Travel by roughly two measured pulse diameters between probes.
            self.period=max(5,min(19,round(eye['radius']*3.8/delta)))
            if self.mode=='long':self.period=18
            if self.mode=='fast':self.period=6
            self.next=obs.frame+(self.period-1)*4
            self.ready=True
        if obs.frame>=self.next:
            self.next=obs.frame+self.period*4
            return now_action([self.fire],'use',dict(period=self.period),release=True)
        return now_action([self.walk],'advance',dict(period=self.period))

def attach(base):
    class Interactive(base):
        def reset_game(self):
            self._survey=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_survey',None) is None:
                    self._survey=False
                    controls=potential(obs.info)
                    if controls:self._survey=Survey(controls)
                if self._survey:
                    r=self._survey.step(obs)
                    if r is not None:return r
                    self._survey=False
            except (ValueError,KeyError,TypeError,AttributeError,ArithmeticError):
                self._survey=False
            return super().step(obs,tools)
    return Interactive
