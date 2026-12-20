"""Confirm the meaning of a menu click when it would discard a running game.
Never block ordinary clicks merely because a restart button is on screen."""
import re
from gga.protocol import Action
from .screen_text import image
from .resume_play import end_label

END=re.compile(r'^(?:reset|restart|new game|start over|quit(?: game)?|surrender|forfeit|abandon)(?:\s+(?:run|game|level|match|round))?[.!]?$',re.I)
STATUS=re.compile(r'\b(?:wave|round|lives|life|time left|cash|health|level|score|enemies|base|points|energy)\b\s*[:#=$x ]*\d+',re.I)
def offered(info):
    c=info.get('controls','')
    d=info.get('description','')
    if not re.search(r'\b(?:click\w*|mouse|drag\w*|pointer|left[- ]button)\b',c,re.I):return False
    # Aiming and continuous pointer motion must stay on the fast path.
    if re.search(r'\b(?:aim|shoot|fire|steer|cursor follows|move your (?:hero|ship))\b',c,re.I):return False
    return bool(re.search(r'\b(?:buy|build|place|waves?|defen[cs]e|lives|base|tower|board|puzzle|tiles?|match|connect|swap|deploy|cards?|upgrade|turns?)\b',c+' '+d,re.I))

def clicks(action,pointer):
    p=action.params
    if action.tool in ('click','double_click','mouse_click')and p.get('button','left')=='left':
        if p.get('x')is not None and p.get('y')is not None:yield int(p['x']),int(p['y'])
        elif pointer is not None:yield tuple(pointer)
    if action.tool=='sequence':
        down=False
        for step in p.get('steps',[]):
            if step.get('x')is not None and step.get('y')is not None:pointer=(int(step['x']),int(step['y']))
            button='left'in(step.get('buttons')or [])
            if button and not down and pointer is not None:yield tuple(pointer)
            down=button

def label_at(lines,x,y):
    confident=[q for q in lines if q['conf']>=.75]
    if any(end_label(q['text'])for q in confident):return
    candidates=[]
    for q in confident:
        a,b,c,d=q['xyxy'];h=d-b
        name=q['text'].strip()
        if h<5 or not END.fullmatch(name):continue
        if a-.52*h<=x<=c+.52*h and b-.18*h<=y<=d+.18*h:
            candidates.append(name)
    if len(candidates)!=1:return
    words=[q['text'].strip() for q in confident]
    strong=any(t.lower()in ('pause','resume','unpause','paused')for t in words)
    scores=[t for t in words if STATUS.search(t)]
    if any(re.search(r'\b(?:life|lives|health)\s*[:x ]*0\b',v,re.I) for v in scores):return
    if (strong and scores)or len(scores)>=2:return candidates[0]

class Running:
    def __init__(self,info):
        self.use=offered(info)
        self.last=None
        self.total=0
        self.seen=0
    def reason(self,obs,action,reader):
        if not self.use:return
        points=list(dict.fromkeys(clicks(action,obs.held.get('pointer'))))
        if not points:return
        # Restrict OCR to the clicked control and nearby status text.
        v=image(obs.image)
        for x,y in points[:4]:
            x0=max(0,x-133);y0=max(0,y-73)
            small=v[y0:y+73,x0:x+133]
            if 0 in small.shape or min(small.shape[:2])<26 or small.std()<8:continue
            self.seen+=1
            lines=reader().scan(small,512,20)
            risk=label_at(lines,x-x0,y-y0)
            if risk:
                full=reader().scan(v,960,52)
                if any(q['conf']>.71 and end_label(q['text'])for q in full):return
                self.last=(x,y,risk,obs.elapsed_s)
                self.total+=1
                return self.last

def attach(base):
    class Checked(base):
        def reset_game(self):
            self._running=None
            self._guard_frame=None
            super().reset_game()
        def step(self,obs,tools):
            reply=super().step(obs,tools)
            try:
                if getattr(self,'_guard_frame',None)is None or obs.frame<=self._guard_frame:
                    self._running=Running(obs.info)
                self._guard_frame=obs.frame
                hit=self._running.reason(obs,reply,self._reader)
                if hit:
                    x,y,meaning,t=hit
                    direct=getattr(getattr(getattr(getattr(self,'controller',None),'main',None),'main',None),'gemma',None)
                    if direct is not None:
                        direct.prevented=hit
                        st=direct.reaction.stats
                        st.update(preserved=self._running.total,last_block=hit)
                    return Action('sequence',dict(steps=[dict(keys=[],buttons=[],duration_frames=obs.info['grid_frames'])]),
                                  meta=dict(skill='keep_playing',avoided=meaning))
            except Exception as error:
                print('Click check unavailable',type(error).__name__,flush=True)
            return reply
    return Checked
