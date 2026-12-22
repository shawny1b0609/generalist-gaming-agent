"""Resolve an unstated board dimension using the layout of repeated cells.

The player sees the same pixels for every candidate. One outlined cell gets
one vote, even if it has nested contours. Ambiguity preserves the prior path.
"""
import cv2
from .cell_lattice import dense

def narrow(rc,play,obs):
    if len(play.sizes)==1:return
    image=rc.screen(obs.image)
    layout=dense(image,play.sizes)
    if not layout:return
    n=layout.cols
    play.sizes=(n,)
    if rc.grid(image,n) is None:
        play.n=n
        play.spots=layout.spots()

def attach(base):
    import relay_control as rc
    class Spacing(base):
        def reset_game(self):
            self._read_sizes=False
            self._unspecified=None
            return super().reset_game()
        def step(self,o,tools):
            try:
                if not getattr(self,'_read_sizes',False):
                    self._read_sizes=True;self._unspecified=None
                    if rc.interpretation(o.info)=='slide':
                        candidate=rc.Sliding(o.info)
                        if len(candidate.sizes)>1 and any((b.get('name')if isinstance(b,dict)else getattr(b,'name',None))=='sequence'for b in tools):
                            narrow(rc,candidate,o)
                            if len(candidate.sizes)==1:self._unspecified=candidate
                if self._unspecified is not None:
                    a=self._unspecified.act(o)
                    if a is not None:
                        from gga.protocol import Action
                        return Action(a.tool,a.params,meta=dict(skill='slide',dimension=self._unspecified.n))
                    self._unspecified=None
            except (ArithmeticError,RuntimeError,TypeError,IndexError,KeyError,ValueError,AttributeError,cv2.error):
                self._unspecified=None
            return super().step(o,tools)
    return Spacing
