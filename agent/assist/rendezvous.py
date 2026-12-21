"""Choose a momentary-key tool only when both its purpose and key are given.
Drop back to the regular agent when the expected reference cannot be measured.
"""
import cv2,re
from .drop_alignment import Ledges
from .lane_arrival import Rhythm
from .screen_text import ScreenText
from .repeated_input import fresh

def words(s):
    return ' '.join(re.findall('[a-z0-9]+',s.lower()))

def allowed(info):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    c=words(info.get('controls',''))
    d=words(info.get('description',''))
    def has(p,t=c):return bool(re.search(r'\b(?:'+p+r')\b',t))
    if has(r'no keyboard|mouse only|keyboard disabled|no keys|drag|type|wasd to move|steer|rotate|swap|shuffle|change lanes?|shoot|flip|pause only|jump'):return
    start=re.search(r'\b(space(?:bar)?|enter|return)(?: key)? (?:to )?(?:begin|start|play)\b',c)
    if not start or has('not|except|disabled|forbidden'):return
    key='Space' if start[1].startswith('space') else 'Enter'
    restart='R' if has(r'r (?:to )?(?:restarts?|retr(?:y|ies)|replay)') else (key if has('play again|restart|replay|retry') and not has('click to (?:play again|restart|retry)') else None)
    if has('hold to charge|hold down|press and hold'):return
    if has('drop|release|place') and not (has('space|spacebar') and has('enter|return')) and has('moving|sliding|swinging',d) and has(r'align\w*|stack\w*|flush',d) and not has('hold|turn|move|other|down|right|left|up|shift|tab|control'):
        return 'surface',key,restart
    if (has(r'arr(?:ow|ows)') and has('notes?|arrows?|beats?|music|combo|rhythm',d)
            and has('reache?s?|reaching|arrives?|crosses?|hit|pass|overlap|matches?|tap') and all(has(k) for k in ('left','down','up','right'))
            and not has(r'inverted|reverse\w*|opposite|offset|wrong|rebind') and int(info.get('max_keys',8))>=2):
        return 'markers',key,restart

def finish(lines,key=None):
    labels={words(x['text']) for x in lines if x.get('conf',0)>.79}
    over=any(re.fullmatch('(?:game|round|match) over|(?:level |song |stage )?(?:clear(?:ed)?|failed|complete)|you (?:lose|win)|out of time|time(?: s)? up|time expired',w)for w in labels)
    if not over or not key:return False
    suffix=r'(?:restart|play again|retry|replay|try again)'
    expected=words(key)
    for w in labels:
        if re.fullmatch(suffix,w):return True
        if re.search(r'\b(?:no|not|don t|cannot|never|disable|disabled|only|hold)\b',w):continue
        # Require the specified key and a separate clear ending. Word splits
        # frequently disappear between the verb and a highlighted key.
        if re.fullmatch(r'(?:(?:click|tap) or )?(?:(?:hit|pres{1,2}|tap) ?)?'+re.escape(expected)+r' to '+suffix,w):
            return True
    return False

class Instance:
    def __init__(self,plan,path):
        self.kind,self.key,self.retry=plan
        self.path=path
        self.reader=None
        self.cycle=0
        self.new()
    def new(self):
        self.player=Ledges(self.key,'exact') if self.kind=='surface' else Rhythm(self.key,'flex')
        self.start=None
        self.read=None
        self.last=None
        self.seen=False
    def step(self,o):
        f=o.frame
        if self.start is None:
            self.start=f
            self.read=f
            self.last=f
        a=self.player.step(o)
        m=a.meta
        m.update(cycle=self.cycle)
        if m.get('candidates') or m.get('v') is not None or 'line'in m:
            self.last=f
            self.seen=True
        if f-self.last>=40 and self.retry and f-self.read>=20:
            self.read=f
            if self.reader is None:self.reader=ScreenText(self.path,0,1)
            if finish(self.reader.scan(o.image,1120,36),self.retry):
                self.cycle+=1
                self.new()
                self.player.first=f
                return fresh(o,self.retry,dict(skill='resume',cycle=self.cycle,recovery=dict(method=self.retry)))
        if f-self.last>(139 if self.seen else 120):return
        return a

def attach(base,path):
    class TimedMatch(base):
        def reset_game(self):
            self._timed=None
            self._try_time=True
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_try_time',True):
                    self._try_time=False
                    plan=allowed(o.info)
                    self._timed=None
                    if plan and any((q.get('name')if isinstance(q,dict)else getattr(q,'name',None))=='sequence'for q in tools):
                        self._timed=Instance(plan,path)
                if self._timed:
                    out=self._timed.step(o)
                    if out is not None:return out
                    self._timed=None
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                self._timed=None
            return super().step(o,tools)
    return TimedMatch
