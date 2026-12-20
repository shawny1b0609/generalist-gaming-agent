"""Repeat a successful introductory selection only after a verified end.
No pixel reference or button coordinate survives a change of game.
"""
import cv2
import re
from gga.protocol import Action
from .resume_play import screen,steady,restart_at

def accepts(info):
    words=info.get('controls','').casefold()
    return bool(re.search(r'\b(?:click|select|choose|tap)\b[^.;\n]{0,68}\b(?:to|and)\s+(?:start|begin|play)\b',words))

def point(action):
    if action is None:return
    a=action.params
    if action.tool=='click'and a.get('button','left')=='left':
        pair=a.get('x'),a.get('y')
    elif action.tool=='sequence':
        steps=a.get('steps',())
        active=[v for v in steps if v.get('buttons')]
        if len(active)!=1 or active[0]['buttons']!=['left'] or any(v.get('keys')for v in steps):return
        pair=active[0].get('x'),active[0].get('y')
    else:return
    if all(isinstance(v,(int,float))for v in pair):return tuple(map(int,pair))

class FirstScreen:
    def __init__(self):
        self.before=None
        self.start=None
        self.clicked=None
        self.changed=None
        self.place=None
        self.until=-1.
        self.entered=None
        self.pause=-1.
        self.due=-1.
        self.check=-1.
        self.uses=0

    def observe(self,obs):
        t=obs.elapsed_s
        if t<self.pause:return Action('skip',{},meta={'skill':'resume','reason':'settling'})
        if self.place is not None:
            if t>self.until or t<self.due:return
            if not steady(self.before,screen(obs.image)):
                self.entered=None
                return
            if self.entered is None:self.entered=t
            if t-self.entered<.32:return
            self.until=-1.
            self.pause=t+.65
            self.uses+=1
            x,y=self.place
            a=restart_at(x,y)
            return Action(a.tool,a.params,meta={'skill':'resume','reason':'entry_recalled'})
        if t>80.:return
        if self.before is None:
            self.before=screen(obs.image)
            self.start=t
        if self.clicked is None:return
        click,xy=self.clicked
        if t-click>3.2:
            self.clicked=self.changed=None
            return
        now=screen(obs.image)
        diff=cv2.mean(cv2.absdiff(self.before,now))[0]
        if diff<3.:
            self.changed=None
            return
        if self.changed is None and .1<=t-click<=1.15:self.changed=t
        if self.changed is not None and t-self.changed>=1.25:self.place=xy

    def record(self,obs,answer):
        if answer is None:return
        t=obs.elapsed_s
        if self.place is not None:
            if (answer.meta or {}).get('reason')=='replay' and (answer.meta or {}).get('skill')=='resume':
                self.until=t+10.
                self.due=t+.36
                self.entered=None
            return
        if self.before is None or t>78.:return
        xy=point(answer)
        if xy is not None and steady(self.before,screen(obs.image)):
            self.clicked=(t,xy)
            self.changed=None

def attach(base):
    class FirstEntry(base):
        def reset_game(self):
            self._first_entry=None
            return super().reset_game()
        def step(self,obs,tools):
            memory=getattr(self,'_first_entry',None)
            if memory is None:self._first_entry=memory=FirstScreen() if accepts(obs.info) else False
            if memory:
                try:
                    answer=memory.observe(obs)
                    if answer is not None:return answer
                except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError,cv2.error):
                    self._first_entry=memory=False
            answer=super().step(obs,tools)
            if memory:
                try:memory.record(obs,answer)
                except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError,cv2.error):
                    self._first_entry=False
            return answer
    return FirstEntry
