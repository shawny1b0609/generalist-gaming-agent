"""Compile a small, conservative subset of control descriptions.
A switch is allowed only when the objective, actuator and action agree.
Output ordering is horizontal negative, positive, vertical negative, positive.
An unrecognised control remains with the general player."""
import re
from .control_language import vocabulary
from functools import lru_cache

NONE=(None,None,None)
FOUR=['ArrowLeft','ArrowRight','ArrowUp','ArrowDown']
WASD=['a','d','w','s']
DIRECTIONS=('left','right','up','down')
ACTION_KEY=r'(?:(?-i:[A-Z])|space(?:bar)?|enter|(?:left|right|up|down)(?: arrow)?|arrow ?(?:left|right|up|down))'
def find(pattern,text):
    return re.search(pattern,text,flags=re.I)
def canonical(name):
    text=name.lower().replace('arrow','').strip()
    if text in DIRECTIONS:return FOUR[DIRECTIONS.index(text)]
    if text in ('space','spacebar'):return 'Space'
    if text=='enter':return 'Enter'
    return text

class Bindings:
    def __init__(self,c):
        self.c=c
        self.keys=set(vocabulary(c))
        # A capital A can be an article. Accept it by itself only when
        # an explicit direction is assigned to it.
        if re.search(r'\bA\s+(?:goes|moves|runs|to|for)\s+(?:left|right)\b',c):self.keys.add('a')
    def key(self,verb):
        patterns=(
          r'\b('+ACTION_KEY+r')\b(?:\s+key)?(?:\s+(?:to|for|can|will|makes? you))?[\s:=–-]+(?:'+verb+r')\b',
          r'\b(?:'+verb+r')\s*(?:by pressing|with|using|via|[-:=])\s*(?:the\s+)?('+ACTION_KEY+r')\b',
          r'\b('+ACTION_KEY+r')\b\s+(?:starts?|begins?)\s+and\s+(?:'+verb+r')\b',
          r'\b('+ACTION_KEY+r')\b\s+(?:on |in )?(?:the )?(?:title|start|main) (?:screen|menu) to (?:'+verb+r')\b',
        )
        for pattern in patterns:
            for m in re.finditer(pattern,self.c,re.I):
                v=canonical(m[1])
                if v in self.keys:return v
    def axes(self,n):
        order=[self.key(r'(?:(?:go|move|run|fly|walk|shift)(?:es|s)?\s+)?'+q) for q in DIRECTIONS[:n]]
        if all(order) and len(set(order))==n:return order
        arrow=bool(find(r'\b(?:arrow keys?|arrows)\b',self.c))
        letters=bool(find(r'\bW[\s,/-]*A[\s,/-]*S[\s,/-]*D\b',self.c))
        pair=bool(find(r'\bA\s*(?:and|/|,|&)\s*D\b',self.c))
        if n==2 and pair and set(WASD[:2])<=self.keys and find(r'\bA\s*(?:and|/|,)\s*D\s+(?:to |keys? )?(?:run|move|walk)\s+left\s+(?:and|or|/)\s*right\b',self.c):return WASD[:2]
        ways=[]
        if letters or n==2 and pair:ways.append(WASD[:n])
        if arrow:ways.append(FOUR[:n])
        for keys in ways:
            if set(keys)<=self.keys and all(k==a or a is None or a not in keys for a,k in zip(order,keys)):
                return keys
    def start(self):
        return self.key('start(?:s)?|begin(?:s)?|play') or ''
    def retry(self,start):
        key=self.key(r'restart|retry|replay|play again')
        if key:return key
        if start and find(r'\b(?:again after|again to|after (?:a )?(?:game over|loss|death)|to restart)\b',self.c):return start
        return ''
def four_axis(c):
    return not find(r'\b(?:left (?:and|or) right only|left/right only|horizontally only|only (?:move )?left|up and down only)\b',c)

def climbing(t,c,b,start):
    if not find(r'\b(?:platform\w*|ledges?|climb\w*|ascend\w*)\b',t):return
    if not find(r'\b(?:higher|up|top|climb\w*|ascent|high\w*|ascend\w*|height|upwards?)\b',t):return
    if find(r'\b(?:descend\w*|descent|jump down|bottom)\b',t):return
    if find(r'\b(?:charge|release|attack|shoot|fire|automatically|hold\s+.{0,15}(?:jump|hop)|move (?:the )?platforms?)\b',c):return
    if not find(r'\b(?:left|right|run\w*|move\w*|walk\w*)\b',c):return
    pair=b.axes(2)
    jump=b.key('jump(?:s)?|leap(?:s)?|hop(?:s)?')
    if not jump or not pair or jump in pair:return
    return dict(device='key',left=pair[0],right=pair[1],way=-1,jump=jump,begin=start)
def shooting(t,c,b,start):
    if not find(r"\b(?:shooter|shoot.?['’]?em.?up|shoot\s+down|destroy\s+(?:the\s+)?enemy\s+ships)\b",t):return
    if not find(r'\b(?:ships?|aliens?|invaders?|space|starfighter|plane|aircraft)\b',t+' '+c):return
    if find(r'\b(?:turn|steer|tilt|angle|bombs?|charg\w*|cooldown|release to|jump|dash)\b',c):return
    if not find(r'\b(?:move[sd]?|fly|flies|maneuver|pilot)\b',c):return
    axes=b.axes(4)
    if not axes or not four_axis(c):return
    auto=bool(find(r'\b(?:(?:fires?|shoots?)\s+(?:by itself|automatically|on its own)|auto[- ]?(?:fires?|shoot\w*))\b',c))
    key=b.key('fire(?:s)?|shoot(?:s)?')
    fire=[] if not key or auto else [key]
    # Only consider alternatives belonging to the same shooting clause.
    m=find(r'\b('+ACTION_KEY+r')\s+(?:or|/)\s+('+ACTION_KEY+r')\s+(?:to\s+)?(?:fire|shoot)s?\b',c)
    if m and not auto:
        fire=[canonical(q)for q in m.groups() if canonical(q)in b.keys]
    if not (auto or fire)or set(fire).intersection(axes):return
    reveal=b.key(r'(?:reverses?|changes?|swaps?|switches?|flips?)\s+(?:the\s+)?(?:ground|background|colou?r)')
    if reveal and not find(r'\b(?:reveal\w*|invisib\w*|hidden|uncover)\b',t):reveal=None
    vertical=bool(find(r'\b(?:vertical|up the screen|from above|ships above|shoot upwards?)\b',t))
    if not vertical and not (auto and reveal):return
    if find(r'\b(?:side[- ]scroll\w*|horizontal shooter)\b',t):return
    focus=bool(find(r'\bclick\b.{0,26}\b(?:focus|anywhere to start)\b',c))
    held=bool(key and find(r'\bhold\s+(?:the )?'+re.escape(key)+r'\b[^.;,]{0,12}(?:fire|shoot)',c))
    return dict(start=start,again=b.retry(start),reveal=reveal,keys=sorted(b.keys),held=held,
                focus=focus,auto=auto,fire=fire,move=axes,vertical=vertical,
                tutorial=bool(find(r'actions? (?:shown|displayed) on (?:the )?screen',c)))
def grid(t,c,b,start):
    if not find(r'\b(?:one|a|1|single)\s+(?:cell|space|square|tile)\b',c):return
    if not find(r'\b(?:move[sd]?|step|shift\w*|walk|travel)\b',c):return
    if not find(r'\b(?:avoid\w*|stay (?:off|clear)|surviv\w*|dodge\w*|evade)\b',t):return
    if find(r'\b(?:slide|hole|empty|puzzle|tiles|merge|rotate|pushing|push)\b',t+' '+c):return
    axes=b.axes(4)
    if not axes or not four_axis(c):return
    m=find(r'\b(?:f[ua]rther|f[ua]rthest|towards?|go|move|reach|progress)\s+(?:to )?(?:the )?(left|right|east|west)\b|\b(east|west|left|right)wards?\b',t)
    if not m:return
    return dict(keys=axes,sign=1 if (m[1] or m[2]).lower()in ('right','east') else -1,begin=start,reset=b.retry(start))

@lru_cache(maxsize=12)
def select(t,c):
    if not c or not t:return NONE
    # An explicitly unused set is removed before binding other inputs.
    c=re.sub(r'\b(?:the )?arrow keys (?:do nothing|are (?:unused|not used)|have no effect)\b','',c,flags=re.I)
    if find(r'\b(?:aim\w*|cursor|camera|scrolls? (?:the )?view|view|pan\w*|pointer|mouse|drag\w*|rotate|trackpad|tilt|3D|FPS|heroes|players|both characters|player [12]|second player|disabled|does nothing|no effect|do nothing|unused|instead of|not used|inverted|reversed controls|preview)\b',c):return NONE
    outside=re.sub(r'\bclick\s+(?:on )?(?:the )?(?:game|screen|canvas|anywhere)\s+to\s+(?:focus(?: it)?|start)\b','',c,flags=re.I)
    if find(r'\b(?:click\w*|swipe\w*|touch\w*)\b',outside):return NONE
    b=Bindings(c)
    start=b.start()
    if not start and find(r'\b(?:start|begin|play)\b',c)and not find(r'\b(?:in play|during play|anywhere to start)\b',c):return NONE
    specs=tuple(compute(t,c,b,start) for compute in (climbing,shooting,grid))
    return specs if sum(bool(x)for x in specs)==1 else NONE
def parse(info):
    if info.get('grid_frames',4)!=4:return NONE
    choices=select(info.get('description',''),info.get('controls',''))
    if (choices[0] or choices[1]) and info.get('max_keys',3)<(3 if choices[1] else 2):return NONE
    return choices

def climb(info):return parse(info)[0]
def shoot(info):return parse(info)[1]
def walk(info):return parse(info)[2]
