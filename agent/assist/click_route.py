"""One click per observed update of a visible switch network.
A control turn always remains revocable. Leave unrecognized screens alone."""
import math,re,cv2
from gga.protocol import Action
from .screen_text import image
from .reflect_path import infer

def task(info):
    if info.get('fps')!=20 or info.get('grid_frames')!=4:return
    d=info.get('description','').lower()
    c=info.get('controls','').lower()
    if not re.search(r'\b(?:click|tap)\b',c) or re.search(r'\b(?:drag|hold|right.click|double|cannot|never|do not)\b',c):return
    if re.search(r'\b(?:mirror|reflector)s?\b',c) and re.search(r'\b(?:turn|rotate|flip)\b',c) and re.search(r'\b(?:ray|beam|laser|light)\b',d):
        return 'ray'
    if re.search(r'\b(?:junction|switch|fork)s?\b',c) and re.search(r'\b(?:station|exit|gate)s?\b',d) and re.search(r'\bcolou?rs?\b',d):
        return 'flow'

def press(point,meta):
    x,y=map(round,point)
    return Action('sequence',dict(steps=[dict(x=x,y=y,keys=[],buttons=['left'] if down else [],duration_frames=t)
                    for t,down in [(1,False),(2,True),(1,False)]]),meta=meta)
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
def button(rows,target):
    boxes=[o['xyxy']for o in rows if norm(o['text'])==target and o['conf']>.79]
    if len(boxes)==1:
        x,y,u,v=boxes[0]
        return ((x+u)/2,(y+v)/2)
def all_done(rows):
    summary=norm(' '.join(v['text']for v in rows if v['conf']>.74))
    return re.search(r'\ball (?:levels|chambers|rounds|stages|tasks) (?:lit|complete|solved|done|cleared)\b',summary)
class Ray:
    def __init__(self,reader,method='path'):
        self.reader=reader
        self.method=method
        self.read=-999
        self.initial=None
        self.last=-1
        self.sent=False
        self.ready=0
        self.prev=None
        self.stale=0
        self.pressed=0
        self.done=False
    def step(self,o):
        f=o.frame
        if self.initial is None:self.initial=self.last=f
        if f<self.ready or self.done:return Action('skip',meta=dict(skill='settle'))
        state=infer(image(o.image))
        if not state:
            if f-self.read>22:
                self.read=f
                rows=self.reader.scan(o.image,1120,32)
                c=norm(o.info['controls'])
                if not self.sent:
                    for word in ('start','play','begin','power up'):
                        if not re.search(r'\b(?:tap|click) (?:the )?'+word+r'\b',c):continue
                        pos=button(rows,word)
                        if pos:
                            self.sent=True
                            self.ready=f+10
                            self.last=f
                            return press(pos,dict(skill='open',word=word))
                summary=norm(' '.join(k['text']for k in rows if k['conf']>.72))
                if self.pressed and 'play again'in summary and all_done(rows):
                    self.done=True
                    return Action('skip',meta=dict(skill='completed'))
                if self.pressed and any(re.fullmatch(r'(?:all (?:levels|chambers) (?:complete|solved)|you win|victory|game complete)',norm(k['text'])) for k in rows):
                    self.done=True
                    return Action('skip',meta=dict(skill='completed'))
            if f-self.last>95:return
            return Action('skip',meta=dict(skill='inspect'))
        self.sent=True
        x=state['click']
        if x is not None:
            self.last=f
            if self.prev and math.dist(x,self.prev)<8:self.stale+=1
            else:self.stale=0
            self.prev=x
            if self.stale>=2:return
            self.pressed+=1
            self.ready=f+8
            return press(x,dict(skill='route',observation=state,count=self.pressed))
        if f-self.last>98:return
        return Action('skip',meta=dict(skill='connected'))

def attach(base,path,traffic=False):
    from .screen_text import ScreenText
    class ViaEdges(base):
        def reset_game(self):
            self._path=None
            self._try_path=True
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_try_path',True):
                    self._try_path=False
                    self._path=None
                    kind=task(o.info)
                    if kind and any((item.get('name')if isinstance(item,dict)else getattr(item,'name',None))=='sequence'for item in tools):
                        if kind=='ray':self._path=Ray(ScreenText(path,0,1))
                        if kind=='flow' and traffic:
                            from .flow_select import Flow
                            self._path=Flow(ScreenText(path,0,1))
                if self._path:
                    command=self._path.step(o)
                    if command is not None:return command
                    self._path=None
            except (ValueError,AttributeError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,cv2.error,OSError):
                self._path=None
            return super().step(o,tools)
    return ViaEdges
