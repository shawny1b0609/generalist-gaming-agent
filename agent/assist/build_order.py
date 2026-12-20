"""Complete one normal tool-then-location interaction, and check whether
the site stayed different before trying to spend there again."""
import cv2
import numpy as np
import re
from gga.protocol import Action
from .ui_regions import image
from .placement_use import act,wait,changed
from .road_layout import Sites

def initial_choice(info,im,proposal):
    """When the brief requires selecting a level, a miniature in the
    level list cannot be a builder. A new panel must then be grounded
    anew. Never reassign an option when a playable road is visible.
    """
    if not proposal.get('options'):return
    c=info.get('controls','')
    if not re.search(r'\b(?:select|choose|click|pick)\s+(?:on |any |the |a )*(?:level|map|stage|scenario)\b[^.;]{0,20}\b(?:begin|start|play)\b',c,re.I):return
    if Sites(im).ready:return
    choice=proposal['options'][0]
    x,y=choice.mid
    if min(choice.h,choice.w)<18 or not .7<choice.w/choice.h<2.9:return
    from .ui_targets import panels
    def miniature(r):
        a=r.crop(im);b=r.crop(im,max(4,int(r.h*.14)))
        outside=np.median(np.vstack([b[0],b[-1],b[:,0],b[:,-1]]),axis=0)
        return (np.abs(a.astype(np.float32)-outside).max(2)>38).mean()>.43
    if not miniature(choice):return
    options=panels(im,15)
    # Other map examples must exist in the same aligned list.
    other=[]
    for r in options:
        if r==choice or not (.7<r.w/choice.w<1.4 and .7<r.h/choice.h<1.4):continue
        dx,dy=abs(r.mid[0]-x),abs(r.mid[1]-y)
        if (dx<.27*choice.w and dy>=.83*choice.h)or(dy<.27*choice.h and dx>=.83*choice.w):
            if miniature(r):other.append(r)
    if len(other)<2:return
    return dict(kind='open',options=[choice])

def permanent(old,im,point,w):
    if not changed(im,old,point,w):return False
    x,y=point
    d=int(max(5,w*.40))
    edge=cv2.absdiff(im[max(0,y-d):y+d,max(0,x-d):x+d],old[max(0,y-d):y+d,max(0,x-d):x+d])
    # A broad transparent tint or menu overlay is insufficient.
    diff=edge.max(-1)
    return float(diff.max())>=49 and float(np.std(diff))>14 and float((diff>40).mean())>.20

def direct_wave(info):
    s=info['controls']
    if re.search(r'\bEnter\b[^.;]{0,32}\b(?:wave|round)\b',s,re.I):
        return 'Enter'

def key(k,skill):
    steps=[dict(keys=a,buttons=[],duration_frames=n)for a,n in [([],1),([k],2),([],1)]]
    return Action('sequence',dict(steps=steps),meta=dict(skill='construct',stage=skill))

class FromTools:
    def __init__(self,im,policy,info,stats):
        self.stats=stats
        self.board=Sites(im)
        self.last_field=im
        self.options=policy['options']
        self.advance=policy.get('advance')
        self.wave=direct_wave(info)
        self.kind=policy['kind']
        self.ready=self.board.ready and bool(self.options)
        self.stage='tool'
        self.due=-1
        self.time=None
        self.arm=0
        self.tried=0
        self.success=0
        self.bad=0
        self.old=None
        self.total_bad=0
        self.checked=None
        self.board.clearance=.49
        self.full=False
        self.earned_at=0.
        self.wave_at=-1.
        self.width=self.board.note.get('width',0)
        self.stats.update(road=self.board.note,placed=0,where=[])
    def stop(self,what):
        self.ready=False
        self.stats['build_end']=what
    def step(self,obs):
        if not self.ready:return
        f=obs.frame
        if self.due>f:return wait()
        if self.time is None:
            self.time=obs.elapsed_s
            self.wave_at=self.time
        self.due=f+8
        im=image(obs.image)
        if im.shape!=self.last_field.shape:return self.stop('changed layout')
        if self.stage in ('place','last'):
            # Check once more after selecting the next tool. A pending
            # preview can stay on screen until a new selection is made.
            if self.checked is not None:
                prior,point,where=self.checked
                self.checked=None
                if permanent(prior,im,point,self.width):
                    self.board.reserved.append(where)
                    self.success+=1
                    self.earned_at=obs.elapsed_s
                    self.stats['placed']=self.success
                    self.bad=0
                    if len(self.stats['where'])<8:self.stats['where'].append(point)
                else:
                    self.stats['previews']=self.stats.get('previews',0)+1
                    self.total_bad+=1
                    self.stats['missing']=self.total_bad
                    self.bad+=1
            if self.stage=='last':
                self.stage='tool'
                self.due=f+20
                return wait()
            self.stage='clear'
            self.due=f+8
            return act(self.p,'apply')
        if self.stage=='clear':
            # A footprint can be an uncommitted preview. Return to the tool
            # without clicking it, then check the original ground again.
            self.stage='review'
            self.due=f+8
            return act(self.option.mid,'clear','move')
        if self.stage=='review':
            self.stage='tool'
            if permanent(self.old,im,self.p,self.width):
                self.checked=(self.old,self.p,self.board.tried[-1])
            else:
                self.bad+=1;self.total_bad+=1
                self.stats['missing']=self.total_bad
                if self.bad>=4 and not self.success:return self.stop('no effect')
                if self.bad>=8 and obs.elapsed_s-self.earned_at>63.:return self.stop('no further effect')
                self.due=f+min(196,32*self.bad)
                return wait()
        if self.stage=='tool':
            if self.success and obs.elapsed_s-self.wave_at>19.:
                self.wave_at=obs.elapsed_s
                if self.wave:return key(self.wave,'wave')
                if self.advance:return act(self.advance.mid,'wave')
            p=self.board.choose(im)
            if p is None:
                if self.checked is not None:
                    # Even a full board has one unverified site. Reselect
                    # the same tool so its hover image cannot count as a unit.
                    self.stage='last'
                    return act(self.option.mid,'close')
                if self.success>1 and self.wave and obs.elapsed_s-self.earned_at<165.:
                    self.due=f+56
                    self.stats['full']=True
                    return wait()
                return self.stop('grid no longer visible')
            self.p=p
            self.old=im
            self.stage='place'
            self.tried+=1
            self.stats['build_attempts']=self.tried
            option=self.options[self.arm%len(self.options)]
            self.option=option
            self.arm+=1
            return act(option.mid,'tool')
