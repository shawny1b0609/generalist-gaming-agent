"""Use the same controller with a playfield estimate and optional identity tracking."""
from .field_policy import Move
from .responsive_field import Panel,Attached
from .control_trace import Trace
import numpy as np

class Adjusted(Move):
    def __init__(self,info,book,demand,mode,policy):
        super().__init__(info,book,demand,mode,policy)
        self.reset()
    def reset(self):
        super().reset()
        self.horizon=Panel()
        self.track=(Trace if self.mode=='bounded'else Attached)(self.one)
        self.reached=0
    def orient(self,state):
        if self.mode in ('bounded','attached') or not self.cross:return super().orient(state)
        if self.goal is None:
            found=super().orient(state)
            if found is not None and self.track.anchor is None:self.goal=None
            return self.goal
        i=state['me']
        axis,direction=self.goal
        distance=.5-direction*(state['f'][i,axis]-.5)
        # When a side is the actual goal, allow the last input to reach it.
        # A blocked movement calibrates the endpoint when the game clips the
        # actor by its actual sprite footprint or leaves a small inner margin.
        radius=state['f'][i,2+axis]*.5
        motion=state['scale'][axis]
        blocked=(state['control'][axis]*direction>.1 and state['steady'][i]>=1)
        edge=distance<max(.032,radius+motion*.87) or (blocked and distance<max(.075,2.*radius))
        if edge and (state.get('attached',0)>0 or blocked) and not state.get('lost'):
            self.reached+=1
            if self.reached>=2:
                self.goal=axis,-direction
                self.reached=0
        else:self.reached=0
        return self.goal
    def choose(self,obs):
        result=super().choose(obs)
        if result is not None:
            result[1].update(attachment=int(getattr(self.track,'certain',0)),missing=int(getattr(self.track,'lost',0)))
        return result
