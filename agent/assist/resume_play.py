"""Recover from a verified result page or controls that have stopped
affecting a real-time game. Only the brief, screen and official actions
are observed. No game-specific coordinates or reusable images.
"""
import cv2
import re
import numpy as np
from gga.protocol import Action
from .play_again import enabled,token,terminal
from .control_language import keyboard,vocabulary
from .screen_text import image

def screen(jpeg):
    gray=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(gray,(296,180),interpolation=cv2.INTER_AREA)

def steady(a,b):
    if a is None:return False
    diff=cv2.absdiff(a,b)
    return cv2.countNonZero(cv2.threshold(diff,15,255,cv2.THRESH_BINARY)[1])<=29 and cv2.mean(diff)[0]<.64

def pulse(keys,frames,reason):
    seq=[dict(keys=k,buttons=[],duration_frames=n)for k,n in (([],1),(keys,frames),([],1))]
    return Action('sequence',dict(steps=seq),meta={'skill':'resume','reason':reason})

def restart_at(x,y):
    steps=[dict(keys=[],buttons=b,x=int(x),y=int(y),duration_frames=n)
           for b,n in (([],1),(['left'],2),([],1))]
    return Action('sequence',dict(steps=steps),meta={'skill':'resume','reason':'replay'})

again=re.compile(r'^(?:click(?: here)? (?:to )?)?(play again|try again|replay|retry|restart(?: game)?|start again)\b',re.I)
notice=re.compile(r'\b(?:game over|you (?:died|lost|win|won|lose)|defeat|times? up|time is up)\b',re.I)
def end_label(s):
    return bool(terminal(token(s))or notice.match(s.strip()))

def visible_return(lines,reader,raw):
    """Localize one replay link, not the centre of a whole sentence."""
    ends=[q['xyxy']for q in lines if q['conf']>=.76 and end_label(q['text'])]
    if not ends:return
    frame=None
    possible=[]
    for q in lines:
        if q['conf']<.74:continue
        s=q['text'].strip()
        m=again.match(s)
        if not m:continue
        tail=s[m.end():].strip(' \t.!,?:-')
        if tail and not re.match(r'^(or\b|[|/])',tail,re.I):continue
        l,t,r,b=q['xyxy']
        if r-l<14 or b-t<6:continue
        # Segments in the same OCR row can have different functions.
        # Confirm the candidate phrase in a cropped second reading.
        if tail:
            if frame is None:frame=image(raw)
            right=l+(r-l)*m.end()/len(s)
            pads=[1.,1.09,1.17,.94]
            boxes=[(l,t,min(r,int(round(l+(right-l)*j))),b)for j in pads]
            tests=reader.read(frame,boxes)
            high=[(c,box[2])for (txt,c),box in zip(tests,boxes)
                    if c>=.72 and token(txt)==token(s[:m.end()])]
            if not high:continue
            r=max(high)[1]
        x,y=(l+r)//2,(t+b)//2
        if any(y>.5*(a[1]+a[3]) for a in ends):possible.append((x,y))
    if len(possible)==1:return possible[0]

def motion(info):
    s=keyboard(info)
    if s is None:return None
    if re.search(r'\b(?:turn.based|puzzle|board|slide|menu selection|place a|build a|choose (?:the |a )?card)\b',
                 s+' '+info.get('description',''),re.I):return None
    options=vocabulary(s)
    if not re.search(r'\b(move|moves|run|runs|jump|jumps|fly|flies|walk|steer|dodge)\b',s,re.I):return None
    choices=[k for k in ('ArrowRight','ArrowLeft','d','a','ArrowUp','ArrowDown','w','s') if k in options]
    jump=None
    if 'Space'in options and re.search(r'\bspace(?:bar)?\b[^.;]{0,29}\bjump',s,re.I):
        jump='Space'
    elif 'ArrowUp'in options and re.search(r'\bup\b[^.;]{0,27}\bjump',s,re.I):
        jump='ArrowUp'
    if jump and re.search(r'\bup\s+or\s+space\b',s,re.I):choices=[k for k in choices if k!='ArrowUp']
    if not choices and not jump:return None
    start=None
    m=re.search(r'\b(space|enter)\b[^.;]{0,26}\b(?:start|begin)\b',s,re.I)
    if m and m[1].title()in options:start=m[1].title()
    return dict(dirs=choices,jump=jump,start=start)

def unsupported(action):
    if action.tool in ('click','drag','move','mouse_click','move_mouse','scroll','double_click'):return True
    steps=action.params.get('steps')or []
    return any(q.get('buttons')for q in steps)and not any(q.get('keys')for q in steps)

class Rescue:
    def __init__(self,info,reader):
        self.mouse=enabled(info)
        self.moves=motion(info)
        self.reader=reader
        self.frozen=None
        self.next=-1.
        self.start=None
        self.last=-1.
        self.scans=0
        self.wait=-1.
        self.repeat=0
        self.actions=0
        self.looking=0.
        self.invalid=0
        self.anchor=None
        self.candidate=None
        self.trials=0

    def get(self,obs):
        t=obs.elapsed_s
        if not self.mouse and not self.moves:return
        if t<self.wait:return Action('skip',{},meta={'skill':'resume','reason':'finishing'})
        if t<self.next or not obs.image:return
        self.next=t+.37
        now=screen(obs.image)
        if not steady(self.frozen,now):
            self.frozen=now
            self.start=t
            self.invalid=0
            self.repeat=0
            self.looking=t+2.2
            if self.anchor is not None and not steady(self.anchor,now):
                self.anchor=None;self.trials=0
            return
        if self.start is None or t-self.start<2.1 or t<4. or t<self.last+1.8:return
        if self.mouse and t>=self.looking:
            self.scans+=1
            self.looking=t+8.
            lines=self.reader().scan(obs.image,960,32)
            point=visible_return(lines,self.reader(),obs.image)
            if not point and getattr(self,'allow_icons',False):
                from .replay_caption import icon_action
                point=icon_action(lines,self.reader(),obs.image)
            if point and self.trials<2:
                self.last=t;self.wait=t+.45
                self.trials+=1
                self.anchor=now
                self.actions+=1
                return restart_at(*point)
        if self.moves and self.invalid and t-self.start>=2.4:
            m=self.moves
            keys=m['dirs']
            j=self.repeat
            if j==0 and m['start'] is not None:
                direction=[m['start']]
            else:
                direction=[keys[(j-int(bool(m['start'])))%len(keys)]] if keys else []
                if m['jump']and m['jump']not in direction:
                    direction.append(m['jump'])
            if not direction:return
            self.actions+=1
            self.last=t
            self.wait=t+.61
            self.repeat+=1
            return pulse(direction,8,'inactive_keys')

    def record(self,action):
        if self.moves is not None and action is not None and unsupported(action):self.invalid+=1

def attach(base,move_retry=True,icons=False):
    class Recoverable(base):
        def reset_game(self):
            self._flow=None
            return super().reset_game()
        def step(self,obs,tools):
            flow=getattr(self,'_flow',None)
            try:
                if flow is None:
                    self._flow=flow=Rescue(obs.info,self._reader)
                    flow.allow_icons=icons
                    if not move_retry:flow.moves=None
                reply=flow.get(obs)
                if reply is not None:return reply
            except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError,RuntimeError,cv2.error):
                if flow is not None:flow.looking=obs.elapsed_s+20.
            outcome=super().step(obs,tools)
            if flow is not None:
                flow.record(outcome)
                if flow.moves and outcome is not None and unsupported(outcome):
                    return Action('skip',{},meta={'skill':'resume','reason':'irrelevant_click'})
            return outcome
    return Recoverable
