"""Public instructions -> menu responsibilities, in-play effects, legal controls and timing.
The scorer receives a goal, a description of effects and an in-play action mask.
The binding table and all UI operations stay outside it.
"""
import re
import numpy as np
from dataclasses import dataclass
from .briefing import layout,decode,identity,features,frozen
START=r'\b(?:start(?:ing)?|begin|launch|play\b(?! again)|new game)'
RESTART=r'\b(?:restart|retry|try again|play again|start again|new round|after (?:dying|death|losing)|when (?:dead|defeated))'
ADMIN=r'\b(?:pauses?|resumes?|mutes?|menu|instructions|settings|quit|exit game)'
UI=r'\b(?:'+START+'|'+RESTART+'|'+ADMIN+r')\b'
EFFECT=r'\b(?:shoot|fire|attack|jump|throw|cast|fight|stop|move|build|use|steer|push|drop|fly|accelerate|brake|dig|open|make|place|pick|split|aim|scroll|catch|walk|charge|collect|interact|strike|rotate|duck|dash|pass|cycle|climb|switch|throw|slide|run|hold|sprint|select|take|drive|swim)(?:s|ing)?\b'
TRIGGER=r'\b(?:click|tap|press|hit|push|select|choose|touch|use)\b'
CLICK=r'\b(?:click|clicks|tap|button|touch|select)\b'
RIGHT=r'\bright(?:[- ](?:mouse )?(?:click|button)| mouse\b)|\brmb\b'
HOLD=r'\b(?:hold|keep (?:holding|pressing)|continuously|while (?:held|pressed)|drag)\b'
PRESS=r'\b(?:per (?:key )?press|grid step|one step|tap once|single press|one square|per tap)\b'
MOUSE=r'\b(?:mouse|pointer|cursor|click|hover|touch|drag|aim|lmb|rmb)\b'
def has(pattern,text):return bool(re.search(pattern,text,re.I))
def clauses(s):
    return [t.strip()for t in re.split(r'[.;!?\n]+',s) if t.strip()]
def assigned(part,slot):
    # Single-letter controls are declared in upper case by layout(). The
    # article in "hold up to charge a jump" does not assign a held A key.
    if len(slot)==1:return bool(re.search(r'\b'+re.escape(slot.upper())+r'\b',part))
    return has(r'\b'+re.escape(slot)+r'\b',part) or (slot=='Space' and has(r'\bany key\b',part))
def without_keys(t,lay):
    t=t.lower()
    t=t.replace('left-click','primary action ').replace('right-click','secondary action ')
    # Direction names in an effect such as shoot right remain meaningful.
    t=re.sub(r'\b(?:wasd|arrow keys?|the arrows|arrows)\b',' movement ',t)
    for key in lay['special']+['spacebar']:
        t=re.sub(r'\b'+re.escape(key.lower())+r'\b',' ',t)
    t=re.sub(r'\b(?:keyboard|press|hold|keys?|use|click|mouse|button)\b',' ',t)
    t=re.sub(r'\s+',' ',t).strip(' ,-:')
    t=re.sub(r'\bmovement or (?:the )?movement\b','movement',t)
    if re.fullmatch('(?:the )?movement (?:to )?moves?',t):return ''
    return t
@dataclass
class Book:
    physical:dict
    active:dict
    goal:str
    effects:str
    begin:str
    retry:str
    confirm:bool
    discrete:bool
    pointer:bool
    held_buttons:tuple
    held_functions:tuple
    max_keys:int
    topic:str
    def semantic(self):
        return {'description':self.goal,'controls':self.effects}
    def mask(self):
        return np.asarray(self.active['mask']+self.active['mouse'],dtype=np.bool_)
    def vector(self,zero=False):
        z=np.zeros(768,np.float32) if zero else frozen(self.semantic())
        return np.concatenate((z*10.,self.mask().astype(np.float32)))
    def flags(self):
        return np.array([bool(self.begin),bool(self.retry),self.begin=='click',self.retry=='click',self.confirm,
                         self.discrete,self.pointer,bool(self.active['mouse'][2])],np.float32)
    def key_permission(self,k):
        return 0<=k<15 and bool(self.active['mask'][k])
    def pointer_permission(self,b):
        return (0<=b<3 and bool(self.active['mouse'][b])) and (b==0 or self.pointer)
    def active_words(self):
        return {k:decode(self.active,k)for k in range(15) if self.key_permission(k)}
    def describe(self):
        return dict(active_effects=self.effects,slots=self.active_words(),opening=self.begin,
                    retry=self.retry,confirm=self.confirm,one_step=self.discrete,
                    pointer=self.pointer,keys_held=self.held_functions,mouse_held=self.held_buttons)
def read_book(info):
    s=info['controls'].strip()
    base=layout(info)
    parts=clauses(s)
    start=resume=''
    confirm=False
    inplay=[]
    for q in parts:
        if has(CLICK,q) and has(r'\b(?:OK|continue|confirm|close)\b',q) and not has(EFFECT,q):
            confirm=True
        if has(r'\b(?:click|tap|select|choose|touch)\b',q):
            if has(START,q) and not has(r'\b(?:right|left)[- ]click\b',q):start='click'
            if has(RESTART,q) or (has(r'\b(?:again|then|after)\b',q)and has(START,q)):resume='click'
        # Mixed descriptions may explain both a gameplay action and how to begin.
        if not has(UI,q) or has(EFFECT,q) and not has(r'\b(?:run ends|game over|to start|to begin)\b',q):
            inplay.append(q)
    enable=base['mask'].copy()
    sustained=[]
    for i,k in enumerate(base['special']):
        assigned_sentences=[q for q in parts if assigned(q,k)]
        functional=[]
        for q in assigned_sentences:
            first=has(START,q)
            again=has(RESTART,q)
            if first and (has(TRIGGER,q) or has(r'\bany key\b',q)):start=k
            if again:resume=k
            if not has(UI,q) or (has(EFFECT,q) and not has(r'\b(?:run ends|game over)\b',q)):
                functional.append(q)
        if assigned_sentences and not functional:
            enable[i+9]=0
        if enable[i+9]:
            if any(has(HOLD,q) and not (has(MOUSE,q)and not has(r'\bhold\s+(?:down\s+)?'+re.escape(k)+r'\b',q))for q in functional):
                sustained.append(i+9)
    if start and not resume and has(RESTART,s):resume=start
    if start=='click' and not resume and confirm:resume='click'
    body=' . '.join(inplay)
    pointer=has(MOUSE,body)and not has(r'\b(?:no mouse|keyboard only)\b',body)
    left=pointer and has(r'\b(?:left[- ]click|click|tap|button|lmb|drag|touch)\b',body)
    right=pointer and has(RIGHT,body)
    if right and not has(r'\b(?:left[- ]|lmb\b)',body)and not has(r'(?<!right[ -])\bclick\b',body):left=False
    mouse=[1,int(left),int(right)]
    sustained_buttons=[]
    for q in inplay:
        if has(MOUSE,q)and has(HOLD,q):
            if has(RIGHT,q):sustained_buttons.append(2)
            if not has(RIGHT,q)or has(r'\bleft\b',q):sustained_buttons.append(1)
    discrete=has(PRESS,body)
    max_keys=int(info.get('max_keys',8))
    if max_keys<1:enable=[int(i==4)for i in range(15)]
    for i in range(9):
        if len(decode(base,i))>max_keys or (discrete and i in (0,2,6,8)):enable[i]=0
    # Keep private physical bindings outside the scoring features.
    active=dict(base,mask=enable,mouse=mouse)
    desc=[]
    if sum(enable[:9])>1:
        axes=[i for i,active in enumerate(enable[:9]) if active]
        if axes==[1,4,7]:desc.append('Move left or right only')
        elif axes==[3,4,5]:desc.append('Move up or down only')
        else:desc.append('Move one step in four directions' if discrete else 'Move in four directions' if not enable[0] else 'Move in eight directions')
    if pointer:desc.append('Point at a location')
    for q in inplay:
        if has(r'\b(?:left|right|down|up)\b',q) and has(r'\b[a-z]\s+(?:key\s+)?moves?\s+(?:up|left|down|right)\b',q):
            continue
        if has(EFFECT,q) or has(MOUSE,q)or has(r'\b(?:direction|diagonal|step)\b',q):
            x=without_keys(q,base)
            if x and x not in desc:desc.append(x)
    effects='. '.join(desc) or 'Wait'
    return Book(base,active,info['description'],effects,start,resume,confirm,discrete,pointer,
                tuple(sorted(set(sustained_buttons))),tuple(sustained),max_keys,identity(info))
