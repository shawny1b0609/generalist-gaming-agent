"""Recognize a changed replay caption on a visible end screen."""
import re
from gga.protocol import Action

def enabled(info):
    controls=info.get('controls','').casefold()
    return bool(re.search(r'\b(mouse|click|clicking|point and click|pointer|lmb)\b',controls))

def token(s):
    return re.sub('[^A-Z0-9]', '', s.upper()).replace('0','O')

def near(s,t):
    return len(s)==len(t) and sum(a!=b for a,b in zip(s,t))<=1

def terminal(s):
    return (s in ('YOUWIN','YOULOSE','YOULOST','DEFEAT','TIMESUP','TIMEUP','GAMEOVER','TIMEISUP','YOUWON','YOUDIED') or
            s.startswith('GAMEOVER') or (s.startswith('GAME') and near(s,'GAMEOVER')))

def button(lines,w,h):
    # Exclude sentences, keyboard instructions and links on other panels.
    ends=[]
    choices=[]
    for v in lines:
        t=token(v['text'])
        if v['conf']<.68:continue
        x0,y0,x1,y1=v['xyxy']
        x,y=(x0+x1)/2,(y0+y1)/2
        if terminal(t) and v['conf']>=.76:ends.append((x,y))
        if not (.08*w<x<.92*w and .16*h<y<.96*h and y1-y0>=max(8,.009*h) and x1-x0<.68*w):continue
        t=re.sub(r'^(CLICKTAP|CLICK|TAP)(?:HERETO|TO)?','',t)
        if t in ('PLAYAGAIN','RETRY','REPLAY','TRYAGAIN','RESTART','RESTARTGAME','STARTAGAIN') and v['conf']>=.74:
            choices.append((x,y))
        elif t.startswith('PLAY') and near(t,'PLAYAGAIN'):
            choices.append((x,y))
    if len(choices)!=1:return
    x,y=choices[0]
    if any(abs(x-u)<.41*w and .01*h<y-v<.76*h for u,v in ends):
        return int(x),int(y)

class Rematch:
    def __init__(self,reader):
        self.reader=reader
        self.due=9.
        self.pause=-1.
        self.tries=self.count=0
        self.last=None
    def step(self,obs):
        t=obs.elapsed_s
        if t<self.pause:return Action('skip',{},meta={'skill':'rematch'})
        if t<self.due:return
        self.due=t+7.8
        lines=self.reader().scan(obs.image,960,32)
        place=button(lines,obs.info['width'],obs.info['height'])
        if place!=self.last:
            self.tries=0
            self.last=place
        if not place or self.tries>=2:return
        self.tries+=1
        self.count+=1
        self.pause=t+.44
        self.due=t+4.2
        x,y=place
        seq=[dict(x=x,y=y,keys=[],buttons=b,duration_ms=ms) for b,ms in (([],50),(['left'],100),([],50))]
        return Action('sequence',dict(steps=seq),meta={'skill':'rematch','play':self.count})
