"""Verify early role hypotheses with a short, reversible movement.
The slower probe gives momentum-driven vehicles time to respond. It runs
only during initial grounding or after visible control has been lost.
"""
from .who_moves import CROSS,WIDE,Witness,send
from .role_lists import card
from .field_candidates import pixels

class Opening:
    def __init__(self,o,spec,wide):
        self.jpeg=bytes(o.image)
        self.frame=o.frame
        _,items=card(self.jpeg)
        self.plan=WIDE if wide else CROSS
        self.track=Witness(spec['axes'],pixels(self.jpeg),items) if items else None
        self.proof={}
        self.finished=False
    def step(self,o):
        if self.finished:return
        if self.track is not None:
            k=len(self.track.stamps)
            self.track.observe(pixels(o.image),o)
            if k<len(self.plan):return send(self.track.axes,k,self.plan)
            self.proof=self.track.result()
        self.finished=True
        self.track=None
