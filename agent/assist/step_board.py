"""Cell motion under moving obstacles. A policy decides where to go,
a small executor presses only the stated movement keys. An unknown scene
stays with the main agent instead of assigning object roles by colour.
"""
import re
import numpy as np
from gga.protocol import Action
from .grid_cells import Lattice
from .control_language import vocabulary,keyboard

def bind(info):
    desc=info.get('description','')
    c=keyboard(info)
    if not c or not re.search(r'(?i)\b(?:one|a|1|single) (?:cell|space|square|tile)\b',c):return
    if not re.search(r'\b(?:avoid\w*|stay off|surviv\w*|dodge\w*)\b',desc,re.I):return
    values=vocabulary(c)
    if all(k in values for k in 'adws') and re.search(r'\bW\W*A\W*S\W*D\b',c,re.I):
        keys=list('adws')
    elif all('Arrow'+v in values for v in ('Left','Right','Up','Down')):
        keys=['Arrow'+v for v in ('Left','Right','Up','Down')]
    else:return
    wanted=re.search(r'\b(?:f[ua]rther|f[ua]rthest|towards?|go|move|reach)\s+(?:to )?(?:the )?(left|right|up|down)\b',desc,re.I)
    if not wanted:return
    d=wanted[1].lower()
    if d not in ('left','right'):return
    start=re.search(r'\b(space|enter)(?:bar)?\s+to (?:start|begin)',c,re.I)
    begin=start[1].title() if start and start[1].title() in values else ''
    reset=begin if re.search(r'again|restart|game over|replay',c,re.I) else ''
    return dict(keys=keys,sign=1 if d=='right' else -1,begin=begin,reset=reset)

def press(key,extra,repeat,**kw):
    m=dict(skill='step_avoid',key=key,repeat=repeat,**kw)
    if not key and not extra:return Action('skip',{},meta=m)
    k=[key] if key else []
    seq=[]
    for j in range(repeat):
        use=k+([extra]if j==0 and extra else [])
        if not use:break
        seq.extend([dict(keys=use,buttons=[],duration_frames=1 if repeat>1 else 2),
                    dict(keys=[],buttons=[],duration_frames=1 if repeat>1 else 2)])
    return Action('sequence',dict(steps=seq),meta=m)

def decide(board,mode,side,margin=0):
    x,y=board.own
    sign=-board.direction
    if board.bounds is None:return 1,0,1,{}
    xmin,ymin,xmax,ymax=board.bounds
    front=xmax if sign>0 else xmin
    left=(front-x)*sign
    # New objects may enter at the near edge. Keep time to react where
    # the grid is wide enough, and never reward a step through the wall.
    if margin:
        limit=min(int(margin),max(0,(xmax-xmin)//7))
        target=front-sign*limit
    # Account for the input already in flight. Include other reachable
    # rows only after their spacing is well defined.
    space=(ymax-ymin>=2 and len(board.periods)>=2)
    running=mode not in ('single','center','manual')
    near=1 if left<3 or not running else 2
    rows=board.cells
    toward=0
    if mode in ('edge','single','cut','rush','adapt')and space:
        toward=ymin if side<0 else ymax
    if mode=='rush':
        if space and y!=toward:return 0,(1 if toward>y else -1),1,{}
        return 1,0,2,{}
    choices=[(1,0,i)for i in range(near,0,-1)]+[(0,0,1)]
    if space:
        for v in (1,-1):
            if ymin<=y+v<=ymax:choices.append((0,v,1))
    if margin:
        choices=[c for c in choices if c[0]==0 or xmin<=x+c[2]*c[0]*sign<=xmax]
        if (x-xmin if sign==1 else xmax-x)>0:choices.append((-1,0,1))
    elif rows and (x+sign,y) in rows:choices.append((-1,0,1))
    results=[]
    for dx,dy,n in choices:
        m=x+n*dx*sign
        k=y+dy
        remain=max(0,(front-m)*sign)
        risk=0.
        for step in range(1,n+1):
            xx=x+step*dx*sign
            if (xx,k)in rows:risk+=100.
        if rows:
            for u,v in rows:
                a=(u-m)*sign;b=abs(v-k)
                if not -1<=a<=4 or b>=3:continue
                if a<0:risk+=.2/(1.+b);continue
                risk+=([9.,6.,3.,1.,.3][a])*[1.,.26,.07][b]
        score=-risk
        score-=min(remain,2)*.5
        if margin:
            score-=2.1*max(0.,(m-target)*sign)
            score+=.25*dx if (target-m)*sign>0 else 0.
            score-=min(5,abs(m-target))*1.06
        else:score+=n*dx*1.35 if left>=n else -.3*abs(dx)
        if space and mode not in ('center','forward'):
            score-=min(4,abs(k-toward))*2.3
        if dy:score-=.16
        results.append((score,-risk,dx,dy,n))
    _,danger,dx,dy,n=max(results)
    return dx,dy,n,dict(cost=round(float(-danger),2),distance=int(left))

class Driver:
    def __init__(self,spec,mode='edge',reader=None):
        self.c=spec
        self.meter=None
        self.reader=reader
        self.scan=0
        self.status=''
        self.margin=0
        self.select_side=False
        if mode in ('guard','ample','density','perimeter'):
            self.margin={'guard':3,'ample':6,'density':3,'perimeter':0}[mode]
            self.select_side=mode in ('density','perimeter')
            mode='recover'
        self.side_votes=[]
        self.chosen_side=None
        self.mode=mode
        self.board=Lattice(0,-spec['sign'])
        self.start=-1
        self.end=None
        self.press_at=-999
        self.lost_since=None
        self.last_cell=None
        self.until_visible=-1
        self.side=-1 if self.mode=='single' else 1
        self.seen=0
        self.started=0
        self.restarts=0
        self.stopped=False
    def step(self,obs):
        if self.stopped:return
        f=obs.frame
        c=self.c
        if self.reader and self.mode in ('cut','smart','gauge','recover','renew') and self.meter is None:
            from .ready_meter import Meter,instructions
            self.meter=Meter(instructions(obs.info),self.reader)
        if self.start<0:
            self.start=f
            if c['begin']:
                self.press_at=f
                return press(c['begin'],None,1,stage='begin')
        l=self.board
        body=l.observe(obs.image,f)
        if body is None:
            if self.end is None:self.end=f
            if self.lost_since is None:self.lost_since=f
            if self.reader and f-self.end>=4 and f>=self.scan:
                lines=self.reader().scan(obs.image,1280,36)
                text=' '.join(v['text'].strip()for v in lines if v['conf']>.66)
                self.status='unknown'
                if re.search(r'\b(?:game|status|play)\W+(?:active|in progress|playing|running)\b',text,re.I):self.status='active'
                elif re.search(r'\b(?:game\W+over|replay|you (?:died|lost)|try again|restart)\b',text,re.I):self.status='ended'
                self.scan=f+23
            # A phase marked active is not time spent waiting for a restart.
            # In particular, the very next observation can be a valid end prompt.
            if self.status=='active':self.end=f
            if self.status=='ended' and c['reset'] and f-self.press_at>=30 and self.seen>=3:
                self.press_at=f
                self.started+=1
                self.side_votes.clear()
                self.chosen_side=None
                self.end=f
                self.last_cell=None
                self.status=''
                if self.meter:self.meter.restart()
                return press(c['reset'],None,1,stage='retry')
            if f-self.end>=108 and self.status!='active':
                self.stopped=True
                return None
            if (self.status=='active' and self.last_cell is not None and f-self.lost_since>=14
                    and f>self.until_visible and self.mode in ('recover','renew')):
                x,y=self.last_cell
                if l.bounds:
                    lo,top,hi,bottom=l.bounds
                    key=c['keys'][int(x<.5*(lo+hi))]
                    self.until_visible=f+50
                    self.last_cell=None
                    return press(key,None,1,stage='recover')
            return press('',None,1,stage='absent',status=self.status)
        if self.end is not None and self.started>self.restarts:
            self.restarts=self.started
        self.scan=0
        self.status=''
        self.last_cell=body
        self.lost_since=None
        self.seen+=1
        self.end=None
        mode='single' if self.mode in ('cut','smart','gauge','recover','renew') else self.mode
        if self.mode in ('cut','smart','gauge','recover','renew'):self.side=-1
        if self.select_side and l.bounds and self.chosen_side is None:
            lo,top,hi,bottom=l.bounds
            if bottom-top>=4 and len(l.cells)>4:
                mass=[sum(1.0/(1.+abs(row-y))**2 for x,y in l.cells
                    if (x-body[0])*c['sign']>=-2)for row in (top,bottom)]
                self.side_votes.append(mass[1]-mass[0])
                if len(self.side_votes)>=4:self.chosen_side=-1 if sum(self.side_votes)>=0 else 1
        if self.chosen_side:self.side=self.chosen_side
        dx,dy,n,meta=decide(l,mode,self.side,self.margin)
        if self.margin or self.select_side:meta.update(margin=self.margin,edge=self.side)
        extra=None
        if self.meter:
            risk=any(-1<=(col-body[0])*c['sign']<=4 and abs(row-body[1])<=2 for col,row in l.cells)
            extra=self.meter.check(obs,risk) if self.mode not in ('gauge','renew') else self.meter.check(obs,False)
            meta.update(filled=self.meter.latest,ability=extra,tapped=self.meter.issued,spent=self.meter.verified)
            if extra:
                keyset=int(obs.info.get('max_keys')or 1)
                if keyset<2 or self.mode=='smart':dx=dy=0
                n=1
        direction=dx*c['sign']
        key=c['keys'][int(direction>0)]if dx else c['keys'][2+(dy>0)]if dy else ''
        return press(key,extra,n,stage='walk',position=list(body),bounds=l.bounds,
            blocked=len(l.cells),pitch=[l.dx,l.dy],**meta)

def attach(base,recognize=bind):
    class OnGrid(base):
        def reset_game(self):
            self._board_steps=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_board_steps',None) is None:
                    spec=recognize(obs.info)
                    self._board_steps=Driver(spec,'recover',self._reader) if spec else False
                if self._board_steps:
                    result=self._board_steps.step(obs)
                    if result is not None:return result
                    self._board_steps=False
            except Exception as exc:
                self._board_steps=False
                print('Grid observation stopped',type(exc).__name__,flush=True)
            return super().step(obs,tools)
    return OnGrid
