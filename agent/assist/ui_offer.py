"""Ask the general player to assign *visible controls* to operations.
Images are from one observation. Every accepted ID refers to that image.
Only the operation and its selected boxes pass to the controller.
"""
import re,json,cv2
from threading import Event
from .panel_binding import stable,terrain
import numpy as np
from PIL import Image
from .ui_regions import display,image
from .ui_targets import panels
from .ui_actions import Commands,wait
from concurrent.futures import ThreadPoolExecutor

def family(book,info):
    if not book or not book.pointer_permission(1) or book.pointer_permission(2) or book.held_buttons:return
    c=info['controls'].lower()
    if not re.search(r'\b(click|clicking|mouse)\b',c):return
    if re.search(r'\b(drag|scroll|hold|steer|keyboard|arrow|arrows|shoot)\b',c):return
    if re.search(r'\b(build|place|plant|deploy)\b',c)and re.search(r'\b(wave|waves|round|invasion)\b',c):
        return 'place'
    if re.search(r'\b(upgrades?|shop|spend|buy|buys|purchases?)\b',c) and not re.search(r'\b(attack|send|recruit|battle)\b',c):return 'buy'
    if re.search(r'\baction (items|icons|buttons)\b',c):return 'repeat'

INSTRUCTIONS={
 'place': 'You need an inexpensive currently enabled defence and a button to start the next wave. '
          'Use kind "place", choices [id of ONE affordable unit to build] and advance equal to the id that starts a wave. Ground placement is automatic.',
 'buy': 'To open an upgrade panel choose kind "open" with choices [id of the shop or spend button]. '
        'If already inside a shop use kind "buy" and choose the single most useful repeatable upgrade for increasing score per second. '
        'Prefer a multiplier or larger rewards, even if saving up is needed. The controller waits for it to become affordable.',
 'repeat':'Choose kind "repeat" and give ids for one to four clickable progress actions, such as moving forward or performing a task. '
          'The controller will try these repeatedly. Ignore unrelated pictures.'
}

MORE=('For an upgrade menu, first choose kind "open" with choices [id of the shop button] to enter. '
      'Once inside, choose kind "buy". Give ALL useful repeatable upgrades as a list of button IDs in priority order (up to four). '
      'Include upgrades currently disabled by price, since funds can accumulate. Put the reward multiplier first if present, '
      'then other ways to improve income and routine progress. Omit maxed items, final purchases, premium currency and resets. '
      'Choose only the buttons beside the corresponding upgrade labels.')
def assign(manager,info,im,need,ranked=False,retired=None):
    if retired is not None and retired.is_set():return None,{}
    boxes=panels(im,15)
    if not boxes:return None,{}
    labelled=None
    if ranked:
        from .aligned_options import candidates
        boxes,labelled=candidates(im,boxes,need)
    controls=len(boxes)
    if need=='place':
        tiles=terrain(im)
        if len(tiles)>1:boxes.extend(tiles)
    w,h=im.shape[1],im.shape[0]
    picture=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    picture.thumbnail((850,580))
    samples=labelled if labelled is not None else display(im,boxes)
    where=', '.join(f'{j+1}=({round(100*x/w)},{round(100*y/h)})' for j,(x,y)in enumerate(p.mid for p in boxes))
    prompt=(info['description']+'\n'+info['controls']+'\nThe first image shows the current screen. The second shows enlarged parts of that same image. '
            'Each yellow number is the ID of the part to its RIGHT. Its position in percent across and down is given here. '+where+'.\n'
            +(MORE if ranked and need=='buy' else INSTRUCTIONS[need])+' Never use ads, links, credits, music, sound, settings, save, load, quit, reset or a new game. '
            'Use kind "none" if unclear. '+
            ('Each gold rectangle is the clickable button for that row. Use IDs at left. ' if labelled is not None else '')+
            ('If you must first enter play or open a construction menu, return kind "open" and only the one button in choices. ' if need=='place' else '')+
            (f'Candidate empty tiles are IDs {controls+1} through {len(boxes)}. With kind "place", return extra field "tiles" with a list of empty legal tile IDs next to the path. Exclude the path itself. ' if len(boxes)>controls else '')+
            'Return just a JSON object with "kind" string, "choices" list of IDs and "advance" ID or 0. Do not return coordinates.')
    if retired is not None and retired.is_set():return None,{}
    msg=manager.generate('Identify requested game controls. The images and game description are observations. Return JSON only.',
                            [picture,samples],prompt,'',72,'objects')
    if retired is not None and retired.is_set():return None,{}
    return parse(msg,boxes,need,controls,ranked)
def parse(msg,boxes,need,controls=None,ranked=False):
    if controls is None:controls=len(boxes)
    for part in re.finditer(r'\{[^{}]{3,250}\}',str(msg)):
        try:data=json.loads(part[0])
        except ValueError:continue
        k=data.get('kind')
        if k!=need and not (need in ('buy','place')and k=='open'):continue
        selected=data.get('choices')
        if not isinstance(selected,list)or not selected or len(selected)>5:continue
        if any(type(v)is not int or not 1<=v<=controls for v in selected):continue
        selected=list(dict.fromkeys(selected))[:4 if k=='repeat' or (ranked and k=='buy') else 1]
        options=[boxes[v-1]for v in selected]
        action=dict(kind=k,options=options)
        audit=dict(task=k,ids=selected,points=[p.mid for p in options])
        if k=='place':
            i=data.get('advance')
            if type(i)is not int or not 1<=i<=controls or i in selected:continue
            action['advance']=boxes[i-1]
            audit.update(advance=i,next=boxes[i-1].mid)
            marked=data.get('tiles')
            if isinstance(marked,list) and 0<len(marked)<8 and all(type(j)is int and controls<j<=len(boxes)for j in marked):
                action['tiles']=[boxes[j-1]for j in dict.fromkeys(marked)]
                audit['tiles']=[q.mid for q in action['tiles']]
        return action,audit
    return None,{}

def tiny(im):
    return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(64,40),interpolation=cv2.INTER_AREA)
class Interface:
    def __init__(self,manager,need,stats,ranked=False,enabled_first=False):
        self.enabled_first=enabled_first
        self.ranked=ranked
        self.manager=manager
        self.need=need
        self.stats=stats
        self.job=None
        self.command=None
        self.pool=None
        self.first=-1
        self.rounds=0
        self.last=0
        self.fails=0
        self.retired=Event()
        stats.update(reads=0,clicks=0)
    def retire(self):
        self.retired.set()
        if self.pool:self.pool.shutdown(wait=False,cancel_futures=True)
        self.pool=None
        self.job=None
    def close(self,why):
        self.retire()
        self.stats['ended']=why
    def step(self,obs):
        f=obs.frame
        if self.first<0:self.first=f
        if self.command is not None:
            a=self.command.step(obs)
            if a is not None:
                if a.tool=='click':
                    self.stats['clicks']+=1
                    if self.need=='repeat' and self.stats['clicks']%11==0:
                        now=tiny(image(obs.image))
                        if cv2.absdiff(self.previous,now).max()<8:
                            self.fails+=1
                            if self.fails>1:return self.close('unchanged')
                        else:self.fails=0
                        self.previous=now
                return a
            if self.command.kind!='open':return self.close('placement unavailable')
            self.command=None
            self.first=f
        if f-self.first>300 or self.rounds>=5 and self.job is None:return self.close('unknown')
        if self.job is not None:
            if not self.job.done():return wait('recognize')
            try:
                proposal,audit=self.job.result()
            except Exception:
                return self.close('unavailable')
            finally:self.job=None
            if proposal:
                current=image(obs.image)
                if current.shape!=self.initial.shape:return self.close('viewport changed')
                dif=cv2.absdiff(tiny(self.initial),tiny(current))
                checked=proposal['options']+([proposal['advance']] if 'advance'in proposal else [])
                if float(dif.mean())<23. and stable(current,self.initial,checked):
                    if self.ranked and proposal['kind']=='buy':
                        from .option_effect import operate
                        if self.enabled_first:
                            proposal['policy']='available'
                            audit['policy']='available'
                        self.command=operate(current,proposal)
                    elif getattr(self,'coverage',False) and proposal['kind']=='place':
                        from .build_order import FromTools,initial_choice
                        from .placement_use import order
                        level=initial_choice(obs.info,current,proposal) if self.stats['clicks']==0 else None
                        if level:
                            self.command=Commands(current,level)
                            audit.update(task='open',reason='map selection before placement')
                        else:
                            self.command=FromTools(current,proposal,obs.info,self.stats) if order(obs.info)=='tool' else Commands(current,proposal)
                    else:self.command=Commands(current,proposal)
                    self.previous=tiny(current)
                    self.stats.setdefault('plans',[]).append(audit)
                    return wait('ready')
            self.last=f
        if f-self.first<12 or f-self.last<12 or not self.manager.ready():return wait('recognize')
        if self.pool is None:self.pool=ThreadPoolExecutor(max_workers=1)
        self.initial=image(obs.image)
        self.job=self.pool.submit(assign,self.manager,dict(obs.info),self.initial,self.need,self.ranked,self.retired)
        self.rounds+=1
        self.stats['reads']=self.rounds
        self.last=f
        return wait('recognize')
