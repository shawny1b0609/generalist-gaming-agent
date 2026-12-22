"""Obey an explicit wait, copy or timing condition before issuing a command.
If its required evidence is absent, relinquish control to the general agent.
"""
import cv2
from .column_event import columns,Passage
from .signal_window import demand,Window
from .take_turn import requested,Copy
from .screen_text import ScreenText

def use(info):
    plan=demand(info)
    if plan:return 'text',plan
    plan=columns(info)
    if plan:return 'line',plan
    plan=requested(info)
    if plan:return 'example',plan

def attach(base,path):
    class CueUse(base):
        def reset_game(self):
            self._used_cue=False
            self._cue_control=None
            return super().reset_game()
        def step(self,o,tools):
            try:
                if not getattr(self,'_used_cue',False):
                    self._used_cue=True
                    self._cue_control=None
                    signal=use(o.info)
                    if signal and any((v.get('name') if isinstance(v,dict) else getattr(v,'name',None))=='sequence' for v in tools):
                        task,plan=signal
                        text=ScreenText(path,0,1)
                        if task=='text':self._cue_control=Window(plan,text)
                        elif task=='example':self._cue_control=Copy(plan,text,'carry')
                        else:self._cue_control=Passage(plan,text,'predicted')
                if self._cue_control:
                    result=self._cue_control.step(o)
                    if result is not None:return result
                    self._cue_control=None
            except (ValueError,IndexError,TypeError,RuntimeError,AttributeError,KeyError,OSError,ArithmeticError,cv2.error):
                self._cue_control=None
            return super().step(o,tools)
    return CueUse
