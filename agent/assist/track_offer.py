"""Use the steering interface only when direction or cursor position on a
circular track is explicit. The player must be able to play without another
input such as a fire key. No branch by title, genre, seed or visible score.
"""
from .circular_action import binding
from .ring_round import Round
from .ring_control import Decide
import re

def offer(info,book):
    link=binding(info,book)
    if not link:return
    words=' '.join((info['description'],info['controls'])).lower()
    if link[0]=='direction':
        if not re.search(r'\b(?:dodge|avoid|evade|weave|obstacles?)\b',words):return
        # A pair of opposite directions can keep the same position. A
        # switch that reverses an ongoing movement must not take this path.
        return Round(info,book,link)
    if link[0]=='position':
        static_fire=bool(re.search(r'(?:fires?|shoots?|attacks?)\s+(?:by itself|on its own|automatically)|auto[- ]?(?:fire|shoot)',words))
        if static_fire:return AngularAim(link)

class AngularAim:
    def __init__(self,link):
        self.track=Decide(link,'predict')
    def step(self,obs):
        action=self.track.step(obs)
        # Always permit the player to recover after a menu transition.
        if self.track.waiting>24:return
        return action
