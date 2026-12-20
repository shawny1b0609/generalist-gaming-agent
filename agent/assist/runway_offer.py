"""Use the climbing aid only with explicit side movement, a jump and
a vertical goal. Take key names from the actual controls, not directions
appearing in a sentence about a different key."""
import re
from .control_language import vocabulary
from .jump_effect import surface,command
from .circular_action import tap
from .runway import Runner

def offer(info):
    controls=info.get('controls','')
    desc=info.get('description','')
    text=controls.lower()
    if info.get('grid_frames',4)!=4 or info.get('max_keys',2)<2:return
    if not re.search(r'\b(?:platform\w*|ledges?|climber|climbing|ascend\w*)\b',desc,re.I):return
    if not re.search(r'\b(?:higher|up|top|climb\w*|ascent|high\w*|ascend\w*|height|upwards?)\b',desc,re.I):return
    if re.search(r'\b(?:click\w*|aim\w*|shoot\w*|cursor|mouse|tilt|charge|attack|fire|hold\s+.{0,12}jump|release)\b',text):return
    if not re.search(r'\bjump\w*\b',text):return
    if re.search(r'\b(?:do nothing|does nothing|no effect|unused|instead of|not used|only input|automatically)\b',text):return
    keys=set(vocabulary(controls))
    if not re.search(r'\b(?:left|run\w*|move\w*|walk\w*|steer\w*)\b',text):return
    if re.search(r'\b(?:a\s*(?:and|or|[/,&])\s*d|wasd)\b',text) and {'a','d'}<=keys:
        if re.search(r'\ba\s+(?:to\s+)?(?:go\s+)?right|d\s+(?:to\s+)?(?:go\s+)?left\b',text):return
        left,right='a','d'
    elif {'ArrowLeft','ArrowRight'}<=keys:
        if not ('left' in text and 'right' in text) and not re.search(r'\b(?:arrow keys|arrows)\s+(?:to\s+)?(?:run|move|steer|walk)\b',text):return
        if re.search(r'\b(?:up and down|up/down|vertical)\s+arrow',text):return
        left,right='ArrowLeft','ArrowRight'
    else:return
    def role(words):
        for k in sorted(keys,key=lambda x:(x!='Space',x)):
            if k in (left,right):continue
            nm={'Space':'space(?:bar)?','ArrowUp':'(?:(?:up|up arrow)|arrow ?up)'}.get(k,re.escape(k.lower()))
            if re.search(r'\b'+nm+r'\b(?:\s+key)?(?:\s+(?:to|for|can|will|makes? \w+))?[\s:=-]+(?:'+words+r')\b',text):return k
            if re.search(r'\b(?:'+words+r')\s*(?:by pressing|with|using|via|[-=:])\s*(?:the\s+)?'+nm+r'\b',text):return k
    jump=role('jumps?|leap')
    if not jump:return
    start=role('start|begin|play')or ''
    if not start and re.search(r'\b(?:start|begin)\b',text):return
    return dict(device='key',left=left,right=right,way=-1,jump=jump,begin=start)

def attach(base,mode='runup',recognize=offer):
    class Climb(base):
        def reset_game(self):
            self._run=None
            self._run_t=None
            self._run_read=-200
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_run_t',None)is None or obs.frame<=self._run_t:
                    self._run=None
                self._run_t=obs.frame
                if self._run is None:
                    rules=recognize(obs.info)
                    self._run=False
                    if rules:
                        self._run=Runner(rules,mode)
                        if rules['begin']:return tap(rules['begin'],'begin')
                if self._run:
                    view,box=surface(obs.image)
                    controls,meta=self._run.choose(view,obs)
                    if mode.endswith('adapt') and self._run.age>=3 and obs.frame-getattr(self,'_run_read',-200)>=21:
                        start=self._run.spec.get('begin')
                        if start:
                            from .key_wakeup import matches
                            self._run_read=obs.frame
                            if matches(self._reader().scan(view,704,28),start):
                                self._run=Runner(self._run.spec,mode)
                                return tap(start,'reenter')
                    if self._run.age>=(22 if self._run.seen<3 else 38):
                        self._run=False
                    else:
                        meta.update(skill='platform')
                        return command(self._run.spec,obs,box,controls,meta)
            except Exception as exc:
                self._run=False
                print('Platform aid unavailable',type(exc).__name__,flush=True)
            return super().step(obs,tools)
    return Climb
