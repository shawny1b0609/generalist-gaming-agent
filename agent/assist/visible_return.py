"""Last chance for a player still issuing commands over a visible result.
Keep a confirmed result and its one matching command separate from ordinary
actions. An unchanged field, a stop in scoring or an isolated "end" is not
a sufficient reason to restart.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,re
from .read_ending import Captions,replay_pending
from .resume_play import restart_at
from .repeated_input import fresh
from .screen_text import ScreenText

def pack(text):
    return re.sub(r'[^a-z0-9]','',text.lower())

def final(text):
    return bool(re.fullmatch(r'(?:gameover|matchover|youlose|youlost|youdied|youfailed|defeat|timeup|timesup|timeisup|crash(?:ed)?|gameended|runover|roundover|(?:ran)?outof(?:time|lives|energy|air|power|health|oxygen|fuel|moves|battery|ammo))',pack(text)))

def can_point(c):
    if re.search(r'\b(?:no (?:mouse|click)|without (?:a )?mouse|keyboard only|mouse (?:is )?(?:ignored|disabled)|only (?:input|key|control))\b',c):return False
    return bool(re.search(r'\b(?:click\w*|mouse|tap|cursor|pointer|lmb)\b',c))


_REPLAY=r'(?:re[- ]?start|replay|try again|play again|start again|start over|run again|retry|continue playing)'
_BUTTON=r'(?:space(?:bar)?|enter|return|[a-z]|[0-9])'

def key_action(text):
    # Accept an explicit imperative even when it follows an unrelated
    # score or record. A negation, branch choice or settings line is not
    # evidence that this key repeats an episode.
    t=' '.join(text.casefold().split())
    if re.search(r"\b(?:not|never|dont|don't|without|except|if|disabled|only after|unavailable|quit|cancel|exit|reset progress)\b",t):return
    m=(re.search(r'\b(?:press|hit|tap|push|use)\s+(?:the )?[\[(]?('+_BUTTON+r')[\])]? (?:key )?(?:to |for )?'+_REPLAY+r'[\s.!]*$',t)
       or re.fullmatch(_REPLAY+r'\s*[\[(:-]\s*('+_BUTTON+r')\s*[\])]?[.!]?',t)
       or re.fullmatch(r'[\[(]('+_BUTTON+r')[\])]\s*'+_REPLAY+r'[.!]?',t))
    if m:return {'space':'Space','spacebar':'Space','enter':'Enter','return':'Enter'}.get(m[1],m[1].upper())

def listed_again(key,controls):
    text=controls.lower()
    name={'Space':'space(?:bar)?','Enter':'(?:enter|return)'}.get(key,key.lower())
    for part in re.split(r'[.!;\n]',text):
        if not re.search(r'\b'+name+r'\b',part):continue
        if re.search(r"\b(?:without|not|don't|except|disabled|never|no)\b",part):continue
        if re.search(r'\b'+name+r'\b[^,;.!]{0,43}\b'+_REPLAY+r'\b',part) or re.search(r'\b'+_REPLAY+r'\b.{0,17}\b'+name+r'\b',part):
            if not re.search(r'\b(?:moves?|presses?|fire|shoot|reload|pause|steer|accelerate|reset (?:level|save|progress))\b',part):return True
    return False

def agree(info,rows,head):
    matches=[]
    for r in rows:
        box=r['xyxy']
        if r['conf']<.83 or box[1]<head[3]-3 or box[3]-box[1]<7 or box[2]-box[0]<12:continue
        k=key_action(r['text'])
        if k:matches.append((k,box))
    choices={k for k,_ in matches}
    if len(choices)!=1:return
    k,=choices
    if not listed_again(k,info.get('controls','')):return
    # Prefer the compact hotkey label over a status line containing a score.
    return k,head,min((b for _,b in matches),key=lambda r:r[2]-r[0])


def summary_return(info,rows):
    """A result panel may have a narrative headline instead of GAME OVER.
    Require an aligned score summary, a replay instruction and a headline.
    Never infer a loss from an ordinary restart button or a score alone.
    """
    width,height=info['width'],info['height']
    controls=info['controls'].lower()
    rows=[r for r in rows if r.get('conf',0)>.77 and len(r.get('xyxy',()))==4]
    def h(r):return r['xyxy'][3]-r['xyxy'][1]
    def mid(r):return (r['xyxy'][0]+r['xyxy'][2])/2
    def center(r):return (r['xyxy'][1]+r['xyxy'][3])/2
    def tokens(r):return re.sub('[^a-z0-9]+',' ',r['text'].lower()).strip()
    candidates=[]
    for r in rows:
        caption=tokens(r)
        box=r['xyxy']
        if not (.13*width<mid(r)<.87*width and .25*height<center(r)<.92*height and h(r)>9):continue
        again=re.fullmatch(r'([a-z]{2,14}) again',caption)
        if again and again[1] not in ('not','never','buy','sell','upgrade','shoot','fire','attack','skip','bet','roll','hit','tap','pay','ask','watch','spin','ad') and can_point(controls):
            command='left'
        else:
            # Several hotkeys may share a single hint. Check the actual
            # binding in the controls before using a listed alternative.
            m=re.search(r'\b([a-z]{2,14}) again$',caption)
            if not m or not re.search(r'\b'+m[1]+r' again\b',controls):continue
            if not re.search(r'[/|]',r['text']):continue
            possible=[k for k in ('R','Space','Enter')if re.search(r'\b'+k.lower()+r'\b',caption)
                and re.search(r'\b'+k.lower()+r'\b[^.;]{0,25}\b'+m[1]+r' again\b',controls)]
            if not possible:continue
            command=possible[0]
        top=[v for v in rows if .12*height<center(v)<box[1]-h(r) and
             abs(mid(v)-mid(r))<.148*width and (v['xyxy'][2]-v['xyxy'][0])>=.037*width]
        # A final score or count appears under an unusually large
        # heading, along with a distinct high-score or record field.
        stats=[v for v in top if re.search(r'\d',tokens(v)) and h(v)>.008*height]
        best=[v for v in top if re.search(r'\b(?:best|high score|record)\b',tokens(v))]
        if not stats or not best:continue
        heads=[v for v in top if h(v)>1.26*h(r) and h(v)>.029*height and
               .043*height<box[1]-center(v)<.515*height and len(tokens(v).split())<=6 and
               re.fullmatch(r'[a-z ]{3,42}',tokens(v)) and
               not re.search(r'\b(?:ready|pause\w*|settings|victory|completed|stage|level|win|won|upgrade|shop)\b',tokens(v)) and
               any(center(v)<center(s)for s in stats)and any(center(v)<center(s)for s in best)]
        if not heads:continue
        heading=max(heads,key=h)
        candidates.append((command,heading['xyxy'],box))
    if len(candidates)==1:return candidates[0]

def command(info,rows):
    controls=info.get('controls','').lower()
    mouse=can_point(controls)
    keys={k:v for k,v in [('space','Space'),('return','Enter'),('enter','Enter'),('r','R')]
          if re.search(r'\b'+k+r'(?:bar)?\b',controls) and not re.search(r'\b(?:no |without |except |not )'+k+r'\b',controls)}
    rows=[q for q in rows if q['conf']>=.78 and len(q['xyxy'])==4]
    heads=[q for q in rows if final(q['text'])]
    if not heads:return summary_return(info,rows)
    if len(heads)!=1:return
    head=heads[0]['xyxy']
    possible=[]
    for row in rows:
        line=row['text'].lower().strip()
        box=row['xyxy']
        if box[1]<head[3]-3 or box[2]-box[0]<12 or box[3]-box[1]<7:continue
        s=pack(line)
        key=re.fullmatch(r'(?:tap|hit|press)?(space|enter|return|r)(?:bar|key)?(?:to)?(?:restart|replay|playagain|tryagain|runagain|retry|startagain|startover)',s)
        if key and key[1]in keys:possible.append((keys[key[1]],box))
        elif mouse and re.fullmatch(r'(?:replay|restart|retry|(?:[a-z]{2,13})\s+again)[!. ]*',line):
            if line.split()[0] in ('never','not','once','only','and','then','no','off','now','stop'):continue
            if re.match(r'^(?:try|go|play|start|run|restart|replay|retry)\b',line) or re.search(r'\b'+re.escape(line.split()[0])+r'\b',controls):
                possible.append(('left',box))
    if not possible:return agree(info,rows,head)
    if len(possible)!=1:return
    what,box=possible[0]
    if what=='left' and abs(head[0]+head[2]-box[0]-box[2])>.52*info['width']:return
    return what,head,box

class LastChance:
    def __init__(self,location):
        self.location=Path(location)
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='read_result')
        self.reader=None
        self.job=None
        self.last_scan=-10.
        self.tickets=0
        self.record=None
        self.last_press=-20.
        self.tries=0
        self.failed=0
        self.misses=0
        self.report={}
        self.confirming=None
        self.wake=-100
    def close(self):
        if self.worker:self.worker.shutdown(wait=False,cancel_futures=True)
        self.worker=None
    def read(self,info,jpeg,t,side):
        if self.reader is None:self.reader=ScreenText(self.location,0,1)
        rows=self.reader.scan(jpeg,side,30)
        cmd=command(info,rows)
        if not cmd:return
        key,head,box=cmd
        pt=((box[0]+box[2])//2,(box[1]+box[3])//2)
        test=Captions(jpeg,[head,box],pt)
        if test.valid:return key,test,t
    def step(self,o):
        t=o.elapsed_s
        self.report={}
        if self.worker is None or t<3. or not o.image:return
        if t<self.last_press+.45:return fresh_wait()
        if t<self.wake:return
        self.wake=t+.32
        if self.job and self.job.done():
            item=self.job.result()
            self.job=None
            if item and t-item[2]<3.:self.record=item
        if self.record:
            key,items,when=self.record
            if not items.match(o.image):
                self.misses+=1
                if self.misses>=2:
                    self.report.update(no_longer_visible=True)
                    self.record=None
                    self.tries=0
                    self.confirming=None
            else:
                self.misses=0
                if self.confirming is None:self.confirming=t
                if self.tries>=2 or t-self.last_press<3. or t-self.confirming<1.4:return
                if key=='left' and replay_pending(o,items.regions[1]):return
                if (o.last_action or {}).get('ok') is False:return
                self.last_press=t
                self.tries+=1
                self.report.update(trial=self.tries,observed=when,method=key)
                if key=='left':
                    a=restart_at(*items.point)
                    a.meta.update(reason='persistent_result',trial=self.tries)
                    return a
                return fresh(o,key,dict(skill='resume',reason='persistent_result',trial=self.tries))
        if self.record is None and self.job is None and t-self.last_scan>3.:
            side=(960,1120,1280)[self.tickets%3]
            self.job=self.worker.submit(self.read,dict(o.info),bytes(o.image),t,side)
            self.tickets+=1
            self.last_scan=t

def fresh_wait():
    from gga.protocol import Action
    return Action('skip',meta=dict(skill='resume',reason='allow_press'))

def attach(base,path):
    class ResultWatch(base):
        def reset_game(self):
            if getattr(self,'_endcheck',None):self._endcheck.close()
            self._endcheck=None
            return super().reset_game()
        def step(self,obs,tools):
            if obs.elapsed_s>=3. and not getattr(self,'_vertical',None):
                try:
                    if getattr(self,'_endcheck',None) is None:
                        self._endcheck=LastChance(path)
                    if self._endcheck:
                        recovery=self._endcheck.step(obs)
                        if recovery is not None:return recovery
                except (AttributeError,TypeError,ArithmeticError,IndexError,ValueError,KeyError,RuntimeError,cv2.error,OSError):
                    if getattr(self,'_endcheck',None):self._endcheck.close()
                    self._endcheck=False
            return super().step(obs,tools)
    return ResultWatch
