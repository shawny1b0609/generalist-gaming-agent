"""Activate a physical board operation only with visual and control evidence."""
import re,cv2
from .cell_actions import view,wait
from .cell_lattice import dense

def mechanic(info):
    text=info['description'].lower()
    ctrl=info['controls'].lower()
    if not re.search(r'\b(?:click|tap|mouse|select|choose|touch)\b',ctrl):return
    words=text+' '+ctrl
    if re.search(r'\b(?:pairs?|two matching)\b',words) and re.search(r'\b(?:match|matching|identical)\b',words) and re.search(r'\b(?:flip|reveal|face.down|turn over)\b',words):
        return 'pairs'
    if 'toggle' in words and re.search(r'\b(?:adjacent|neighbou?rs?)\b',words) and re.search(r'\b(?:off|extinguish)\b',text) and re.search(r'\b(?:lights?|lamps?|buttons?|cells?)\b',words):
        return 'switch'

def select(info,path=None):
    from .directed_tiles import eligible,Press
    if path and eligible(info) and 'black' in info['description'].lower():return Press(path)
    from .network_moves import choose
    job=choose(info)
    if job:return job
    k=mechanic(info)
    if k:return Cells(k,path)

class Cells:
    def __init__(self,kind,path):
        self.kind=kind;self.path=path
        self.layout=None;self.tries=0
        self.at=None;self.done=None
        if kind=='switch':
            from .linked_cells import Switches
            self.policy=Switches()
        elif kind=='pairs':
            from .matched_cards import Match
            self.policy=Match()
    def step(self,o):
        if self.at is None:self.at=o.frame
        if self.done is not None:
            if o.frame-self.done<32:return wait('result')
            return
        if self.layout is None and self.tries>8:return
        im=view(o)
        if self.layout is None:
            self.tries+=1
            self.layout=dense(im,square=self.kind!='pairs')
            if not self.layout:return wait('check_grid')
        act=self.policy.step(o,im,self.layout)
        if self.policy.finished:self.done=o.frame
        if act and (act.meta or {}).get('skill')=='preview' and o.frame-self.at>180:return
        return act

def attach(base,path):
    class VisualCells(base):
        def reset_game(self):
            self._cells=None;self._found_grid=False
            return super().reset_game()
        def step(self,o,tools):
            try:
                if not getattr(self,'_found_grid',False):
                    self._found_grid=True;self._cells=None
                    if any((v.get('name') if isinstance(v,dict) else getattr(v,'name',None))=='sequence'for v in tools):
                        self._cells=select(o.info,path)
                if self._cells is not None:
                    result=self._cells.step(o)
                    if result is not None:return result
                    self._cells=None
            except (ValueError,RuntimeError,TypeError,KeyError,IndexError,ArithmeticError,AttributeError,cv2.error):
                self._cells=None
            return super().step(o,tools)
    return VisualCells
