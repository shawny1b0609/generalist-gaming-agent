"""Bind a repeated game to declared input and let the general player recover
when a valid controlled object cannot be found on the visible track.
"""
from .circular_action import binding,tap
from .ring_route import Route
import re

def retry_action(info,book):
    key=book.begin
    if not key or key=='click':return
    token=re.escape(key)
    text=info['controls']
    if re.search(r'\b'+token+r'(?:\s+key)?\s+(?:to|for)\s+(?:re[- ]?start|try again|replay)\b',text,re.I):
        return key

class Round:
    def __init__(self,info,book,link,model='polar'):
        self.retry=retry_action(info,book)
        self.link=link
        self.model=model
        self.count=0
        self.wait=0
        self.trial=Route(link,model)
        self.turns=0
        self.done=False
    def step(self,obs):
        if self.done:return
        self.turns+=1
        # The observer will take over if the title, or an unexpected dialog,
        # persists. The interval counts observations, not time since game load.
        choice=self.trial.step(obs)
        if not self.trial.gap:
            self.wait=0
            self.count+=1
        else:
            self.wait+=1
        if self.wait>=10 and self.link[0]=='direction' and self.retry and self.count>=10:
            self.wait=0
            self.count=0
            self.trial=Route(self.link,self.model)
            return tap(self.retry,'replay')
        if self.wait>28:
            self.done=True
            return
        return choice
