"""Local controller for automatic advancement with a discrete vertical action.
The only run-time measurements are from the current episode's images and input receipts.
"""
from gga.protocol import Action
from .floor_survey import Survey
from .surface_notice import ReturnMonitor
from .floor_decide import Surface
from .floor_units import Approach
from .vertical_body import field
from .repeated_input import fresh

def pulse(offset,key,meta):
    if offset>=4:return Action('skip',meta=meta)
    # A sequence can end on the press. The platform releases remaining keys.
    states=[([],offset),([key],1),([],3-offset)]
    steps=[dict(keys=k,buttons=[],duration_frames=n) for k,n in states if n or not k and offset==3]
    return Action('sequence',dict(steps=steps),meta=meta)

class Ground:
    def __init__(self,kind,location,key='Space',mode='retain',peak=6.,strict=True):
        self.survey=Survey(kind=='flip')
        self.lane=Surface(kind,mode)
        self.lane.peak=peak
        self.lane.read_panel=True
        self.notice=ReturnMonitor(location)
        self.key=key
        self.strict=strict
        self.at=0
        self.i=0
        self.ready=-1
        self.out=0
        self.attempts=0
        self.last_progress=-1
        self.obstacles=0
        self.samples=[]
        self.options=None
        self.stops=False
        self.force=-100
        self.attempted=0
        self.waiting=-1
        self.calibrate=peak is None
        self.starts=[]
        self.last_img=None
        self.y_seen=None
    def close(self):
        if self.notice.pool:self.notice.close()
    def step(self,obs,can_click=False):
        current=obs.frame
        pic=field(obs.image)
        controls=obs.info['controls'].lower()
        lane=self.lane
        if lane.avatar is None:
            if self.strict and current>172:return None
            sel=self.survey.update(pic,current)
            if sel:
                lane.avatar,lane.top,lane.side=sel
                self.ready=self.last_progress=current
                lane.next=None
                if self.calibrate:
                    from .floor_survey import peak_time
                    lane.peak=peak_time(self.survey,lane.avatar,self.starts) if lane.kind=='jump' else 6.
                lane.last=self.starts[-1] if self.starts else self.at-8
            else:
                op=self.notice.update(current,obs.image,controls,can_click)
                meta=dict(skill='sample',**self.notice.report)
                if op:return self.reopen(op,meta)
                if current<self.at:return Action('skip',meta=meta)
                self.at=current+(12,16,8,12,20,8,8,16)[self.i%8]
                self.i+=1
                self.starts.append(current+4)
                return fresh(obs,self.key,dict(meta,trigger=self.i))
        elif current-self.ready<160 and lane.kind!='flip':
            lane.avatar=self.survey.refine(pic,lane.avatar)or lane.avatar
        if lane.kind=='flip' and lane.mode.startswith('sense'):
            from .vertical_body import align,proposed
            x,b,w,h,_,_=lane.avatar
            hit=align(proposed(pic,self.last_img),(x,w,h))
            if hit is not None:
                y=float(hit[0][1])
                if self.y_seen is not None:
                    frame,old=self.y_seen
                    if current-lane.last>=5 and current-frame<=8 and abs(y-old)>.68*h:
                        lane.side=1 if y>old else -1
                    if current-lane.last>=16:
                        if y>b-1.3*h:lane.side=1
                        elif y<lane.top+1.3*h:lane.side=-1
                self.y_seen=current,y
            self.last_img=pic
        lag,key,details=lane.decide(current,pic,controls,obs.last_action or {})
        details['apex']=lane.peak
        fresh_track=any(s[3]>=3 and s[-1]==current for s in details['hits'])
        if fresh_track:self.last_progress=current
        op=self.notice.update(current,obs.image,controls,can_click,fresh_track)
        if self.options is not None:
            if op and op not in ('wait','give_back'):
                self.options.complete(current,self.last_progress)
            if not op:
                lag=self.options.decide(obs,lag,details)
                if lag<4:lane.last=current+4+lag
            self.options.report(self.notice.report)
        if self.stops and self.lane.kind=='jump' and not op:
            if fresh_track:
                self.waiting=current
                self.attempted=0
            # The camera can reach a limit. Automatic forward motion
            # then no longer generates the horizontal cue we expected.
            if self.waiting>0 and current-self.waiting>=18 and lane.still>=2 and lag>=4 and current-lane.last>=10:
                if self.attempted<10 and current-self.force>=(11,8,12,16,8)[self.attempted%5]:
                    self.force=current
                    self.attempted+=1
                    lag=0
                    lane.last=current+4
                    details.update(skill='clear',lag=0,stationary_pulse=self.attempted)
                    self.notice.report.update(stationary_pulse=self.attempted)
        if details['skill'] in ('clear','switch'):
            self.obstacles+=1
            self.samples.append(current)
        details.update(self.notice.report)
        if op:return self.reopen(op,details)
        if self.strict and (current-self.last_progress>150 or
            (current-self.ready>260 and self.obstacles==0) or self.attempts>4):
            return None
        return pulse(lag,self.key,details)
    def reopen(self,op,meta):
        meta.update(skill='resume',call=op)
        self.lane.approach=Approach()
        self.lane.side=1
        self.waiting=-1
        self.attempted=0
        if op=='give_back' and self.strict:return
        if op in ('wait','give_back'):return Action('skip',meta=meta)
        self.attempts=0 if len(self.samples)>=2 else self.attempts+1
        self.samples=[]
        if isinstance(op,tuple):return Action('click',dict(x=op[0],y=op[1]),meta=meta)
        return pulse(0,op,meta)
