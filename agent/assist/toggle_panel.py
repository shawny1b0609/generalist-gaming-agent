"""Persistent on/off controls. Each action is based on a fresh status label.
Words in the opening hint establish possible keys. The HUD has to show the
same ability before its key becomes usable. No title, sample ID or RGB code.
"""
import re
from .lesson_text import recognize,clues
from .screen_text import image
from .control_effects import Bindings
from .attack_controls import pulse,label

USEFUL=r'(?:Attack|Fire|Shoot|Beam|Weapon|Gun|Shield|Heal|Protection|Armor|Barrier|Defend|Drive|Engine|Speed|Thrust|Boost|Move|Propulsion)'
def accepts(info):
    c=info['controls']
    if not re.search(r'\btoggl\w*\b',c,re.I):return
    if not re.search(r'\b(?:activat\w*|abilit\w*|online|offline|power\w*|system\w*)\b',c+' '+info['description'],re.I):return
    if re.search(r'\b(mouse|cursor|drag|keys? (do nothing|disabled)|scrolls? the view)\b',c,re.I):return
    b=Bindings(c)
    move=b.axes(4);start=b.start()
    if not move or not start or start in move:return
    return dict(start=start,again=b.retry(start),move=move,auto=True,fire=[],vertical=False,
                tutorial=False,focus=False,keys=sorted(b.keys),reveal=None)

def parse(text,keys):
    word=re.sub('[^A-Z0-9]+','',text.upper())
    for k,name in keys.items():
        if not word.startswith(name.upper()):continue
        rest=word[len(name):]
        if rest.startswith(('OFFLINE','DISABLED','INACTIVE')):
            if 'RECHARG' in rest or 'COOLDOWN' in rest or 'NOTREADY' in rest:return k,'charging'
            if 'FULLYCHARGED' in rest or 'READY' in rest:return k,'ready'
            return k,'off'
        match=re.match('(?:LEVEL|LVL)([0-9]+)',rest)
        if match:return k,'on'+match[1]
        if rest.startswith(('ONLINE','ENABLED','ACTIVE')):return k,'on'
    return None,None

def initial(book,lines,info):
    stage,key=label(lines,book)
    _,pairs=clues(lines,info)
    valid={k.lower():name for k,name in pairs.items()if re.fullmatch(USEFUL,name,re.I)}
    if len(valid)<2 or set(valid)&set(book['move'])or book['start'] in valid:return
    if stage!='begin' or key!=book['start']:return
    return valid

class Panel:
    def __init__(self,reader,info,book):
        self.reader=reader
        self.info=info
        self.book=book
        self.legends={}
        self.cached=[]
        self.read_at=-100
        self.seen={}
        self.confirmed=set()
        self.hints={}
        self.previous={}
        self.ready={}
        self.sent={}
        self.since=-1
        self.restarts=0
        self.tried=0
        self.now={}
        self.paused={}
        self.count=0
        self.matches=0
    def new(self,obs):
        lines=recognize(self.reader(),obs.image)
        keys=initial(self.book,lines,self.info)
        if not keys:return
        self.legends=keys
        self.since=obs.frame
        self.cached=[]
        self.seen.clear();self.ready.clear();self.sent.clear()
        self.paused.clear();self.confirmed.clear()
        self.now={};self.hints={}
        self.previous={}
        self.tried=0
        self.restarts+=1
        return pulse([self.book['start']],[],obs,dict(skill='entry',key=self.book['start'],legend=keys))
    def reading(self,obs):
        self.now={}
        self.read_at=obs.frame
        frame=image(obs.image)
        reader=self.reader()
        found={}
        if self.cached:
            rows=reader.read(frame,self.cached)
            for line,conf in rows:
                if conf<.82:continue
                k,status=parse(line,self.legends)
                if k:found[k]=status
        if len(found)<max(2,len(self.cached)):
            lines=reader.scan(frame,1280,28)
            found={};boxes=[]
            for row in lines:
                if row['conf']<.82:continue
                k,status=parse(row['text'],self.legends)
                if not k:continue
                l,t,r,b=row['xyxy']
                if b<=t or r<=l:continue
                margin=round((b-t)*.105)
                l=max(0,l-margin)
                width=min(round(18*(b-t)),frame.shape[1]-l)
                if width>=r-l:boxes.append((l,t+margin,l+width,b-margin))
                else:boxes.append((l,t,r,b))
                found[k]=status
            if len(found)>=2:
                self.cached=boxes
                self.hints={k:v for k,v in self.legends.items()if k in found}
        if len(found)<2:
            self.tried+=1
            return False
        self.tried=0
        self.now=found
        self.confirmed.update(found)
        self.count+=1
        for k in self.legends:
            state=found.get(k)
            prev=self.previous.get(k)
            if prev=='ready'and state=='ready':self.ready[k]=self.ready.get(k,0)+1
            else:self.ready[k]=int(state=='ready')
            if k in self.sent and state and state.startswith('on'):
                self.matches+=1;self.sent.pop(k)
            if state:self.seen[k]=state
        self.previous=dict(found)
        return True
    def turn_on(self,obs):
        if self.read_at!=obs.frame:return []
        if obs.frame+1<self.since+9:return []
        options=[]
        for k in self.confirmed:
            if self.now.get(k)!='ready' or self.ready.get(k,0)<2:continue
            if k in obs.held.get('keys',[]) or obs.frame-self.sent.get(k,-500)<32:continue
            role=self.legends[k].casefold()
            options.append((int(not re.fullmatch('attack|fire|shoot|beam|weapon|gun',role)),k))
        if not options:return []
        k=min(options)[1];self.ready[k]=0;self.sent[k]=obs.frame
        return [k]
    def key_status(self):
        return dict(legend=self.legends,status=self.seen,read_at=self.read_at,restored=self.matches,
                    entry=self.restarts)
