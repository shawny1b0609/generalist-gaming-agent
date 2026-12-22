"""Use a repeated screen prompt to decide when a single input is legal.

These are observable phases. A cue is consumed on the first press. It becomes
eligible again after the waiting message returns. Consecutive presses are
permitted only for controls that explicitly ask for many fresh taps.
"""
import re
import numpy as np
import cv2
from .screen_text import ScreenText,image
from gga.protocol import Action

def clean(t):
    return ' '.join(re.findall('[a-z0-9]+',str(t).casefold()))

def demand(info):
    if (info.get('fps'),info.get('grid_frames'))!=(20,4):return
    c=clean(info.get('controls',''))
    d=clean(info.get('description',''))
    has=lambda p,s=c:bool(re.search(r'\b(?:'+p+r')\b',s))
    if has('drag|aim|right click|right button|hover|rotate|steer|dodge|move|align|type|double click|avoid|do not|never'):return
    if not has('tap|click|space'):return
    start=re.search(r'\b(?:press |tap )?(space(?:bar)?|enter) (?:key )?to (?:start|begin)\b',c)
    begin='Enter' if start and start[1]=='enter' else 'Space' if start else 'mouse'
    charge=has(r'hold') and has('release|let go') and has('charge|power')
    if has('tap|click') and has('wait for|wait until|only when|as soon as|after the signal') and not has('lanes?|tiles?|pads?|icons?|cards?|targets?|order'):
        if charge and not (has('button|mouse') and re.search(r'\brelease\b.*?\bwait\b.*?\b(?:click|tap)\b',c)):return
        if not charge and not has('screen|signal|turns? green|prompt|lights? up|cue|go sign',c+' '+d):return
        return 'charge' if charge else 'once',begin,'mouse'
    if has('countdown|go signal') and has('mash|repeatedly|as (?:fast|often|many)|rapidly') and has('presses|taps|clicks|press counts|tap counts|click counts',d) and not charge:
        return 'repeat',begin,'Space' if has('space|spacebar') else 'mouse'

def instruction(phrase):
    a=clean(phrase)
    if not a:return
    if re.search(r'\+\s*\d+(?:[.,]\d+)?\s*(?:pts?|points?|xp|coins?)\b',phrase,re.I):return 'reward'
    if re.fullmatch(r'(?:click|tap|press|hit) ?now[it1l]?',a):return 'go'
    if re.search(r'\b(?:too (?:soon|early|late)|missed|got away|failed|escaped)\b',a):return 'miss'
    if re.search(r'\b(?:wait|don t|not yet|do not|not now|watch|stay still|get ready)\b',a):return 'wait'
    if re.fullmatch(r'(?:press |click |tap )?(?:the )?(?:space(?:bar)? |enter |screen |anywhere )?(?:or tap |or click )?(?:to )?(?:begin|start)',a):return 'start'
    if re.fullmatch(r'(?:click |tap )?(?:to )?(?:(?:[a-z]+ )?again|retry|restart|replay|another round)',a):return 'replay'
    if 'hold' in a and re.search(r'\b(?:charge|release|power)\b',a):return 'arm'
    if re.fullmatch(r'(?:tap|press|click|hit|go|now|mash|fire|strike|shoot|pull|grab|release|jump|catch)(?: (?:the )?(?:space|button|screen|anywhere))?(?: now)?',a):return 'go'
    if re.search(r'\b(?:clicked|caught|great|perfect|success|nice|good|you got|amazing|correct|well done)\b',a):return 'reward'

def read_signals(reader,pic):
    cues={}
    lines=reader.scan(pic,1024,26)
    h,w=pic.shape[:2]
    for line in lines:
        l,t,r,b=line['xyxy']
        if t<h*.035 or t>h*.956 or line['conf']<.48:continue
        kind=instruction(line['text'])
        if not kind and len(clean(line['text']))<=14 and (line['conf']<.81 or re.search(r'^(?:ta|c|pre|go|hi|ca|st|pu)',clean(line['text']))):
            # Luminance alone may hide two equally bright colours.
            patch=pic[t:b,l:r]
            gray=max(cv2.split(patch),key=lambda c:float(np.std(c)))
            pad=max(1,round((b-t)*.10))
            rect=[(0,0,r-l,b-t),(pad,pad,r-l-pad,b-t-pad)] if min(r-l,b-t)>3*pad else [(0,0,r-l,b-t)]
            for variant in (gray,255-gray):
                luminance=cv2.cvtColor(cv2.normalize(variant,None,0,255,cv2.NORM_MINMAX),cv2.COLOR_GRAY2BGR)
                if any(instruction(s)=='go' and c>.72 for s,c in reader.read(luminance,rect)):
                    kind='go'
                    break
        if kind and (line['conf']>=.66 or kind=='go'):
            if kind not in cues or b-t>cues[kind][3]:
                cues[kind]=((l+r)//2,(t+b)//2,line['text'][:60],b-t,r-l)
    return cues

def act(o,mode,device,metadata,n=2,xy=None):
    x,y=xy or (o.info['width']//2,o.info['height']//2)
    click=device=='mouse'
    seq=[]
    def add(on,length):
        row=dict(buttons=['left']if click and on else [],keys=[device]if not click and on else [],duration_frames=length)
        if click:row.update(x=int(x),y=int(y))
        seq.append(row)
    if mode=='repeat':
        add(True,1);add(False,1);add(True,1);add(False,1)
    else:
        add(True,n);add(False,1)
    return Action('sequence',dict(steps=seq),meta=metadata)

class KnownSignal:
    # Keep only a locally observed, positively read trigger. Use the edges
    # of the text, not the background colour, to distinguish two messages.
    def __init__(self,pic,line):
        x,y,_,h,w=line
        l,t=x-w//2,y-h//2
        m=min(4,w//5,h//5)
        self.rect=(l+m,t+m,w-2*m,h-2*m)
        self.label=line
        self.pattern=self.residual(pic[t:t+h,l:l+w])[m:h-m,m:w-m].copy()
        self.power=float(np.mean(self.pattern*self.pattern))
    @staticmethod
    def residual(a):
        return cv2.subtract(a,cv2.GaussianBlur(a,(9,9),0),dtype=cv2.CV_32F)
    def appears(self,pic):
        l,t,w,h=self.rect
        frame=pic[max(0,t-4):t+h+4,max(0,l-4):l+w+4]
        if frame.shape[0]<h or frame.shape[1]<w or self.power<1.:return False
        view=self.residual(frame)
        return float(cv2.matchTemplate(view,self.pattern,cv2.TM_CCORR_NORMED).max())>.85

class Window:
    def __init__(self,plan,reader,method='explicit'):
        self.style,self.begin,self.control=plan
        self.reader,self.method=reader,method
        self.next_use=0
        self.transition=None
        self.known=self.offer=None
        self.wait_mark=None
        self.retries=0
        self.reset(0)
    def reset(self,f):
        self.observed=self.started=f
        self.previous=None
        self.phase='initial'
        self.last={}
        self.issued=0
        self.saw_wait=False
    def step(self,o):
        f=o.frame
        if (o.last_action or {}).get('dropped'):return
        if f-self.observed>240 or (f-self.started>=100 and self.phase=='initial'):return
        meta=dict(skill='wait_signal',phase=self.phase)
        def stop():return Action('skip',meta=meta)
        if f<self.next_use:return stop()
        pic=image(o.image)
        small=cv2.resize(pic,(96,60),interpolation=cv2.INTER_AREA)
        if self.previous is None:changed=True
        else:
            diff=cv2.absdiff(small,self.previous)
            changed=np.count_nonzero(diff.max(2)>19)>=5
        if self.phase=='waiting' and self.saw_wait and self.known is not None and self.known.appears(pic):
            meta['signal_match']=True
            self.last={'go':self.known.label}
            self.last_read=f
            changed=False
        if self.phase=='multiple' and self.last.get('go') and f-self.last_read<22:changed=False
        if self.phase=='waiting' and self.wait_mark is not None and 'wait' in self.last:
            # Reread the instruction when it changes. Ignore background motion.
            x,y,_,h,_=self.last['wait']
            ya,yb=[int(np.clip(round(60*r/pic.shape[0]),0,60)) for r in (y-h*.65,y+h*.65)]
            xa,xb=[int(np.clip(round(96*r/pic.shape[1]),0,96)) for r in (x-5*h,x+5*h)]
            if yb>ya and xb>xa:
                ref=self.wait_mark[ya:yb,xa:xb]
                small_delta=cv2.absdiff(ref,small[ya:yb,xa:xb])
                changed=float(small_delta.mean())>2.25 or np.max(small_delta)>44
        if changed or f-self.last_read>=(22 if self.phase=='multiple' else 12):
            self.last=read_signals(self.reader,pic)
            if 'wait' in self.last:self.wait_mark=small.copy()
            self.last_read=f
            self.previous=small
        signs=self.last
        meta['signs']={k:s[2] for k,s in signs.items()}
        def send(name,phase,control,n=2,xy=None):
            meta['skill']=name
            self.issued=f
            self.observed=f
            self.phase=phase
            self.next_use=f+max(8,n+3) if name!='repeat' else f+4
            if name!='repeat':self.previous=None
            return act(o,name,control,meta,n,xy)
        if self.phase!='initial' and 'replay' in signs and 'wait' not in signs and f-self.started>=40:
            if 'go' in signs and 'miss' not in signs and self.phase=='multiple' and f-self.issued<10:return stop()
            self.reset(f)
            return send('replay','initial','mouse',2,signs['replay'][:2])
        if 'start' in signs and self.style!='charge' and self.phase=='initial':
            return send('start','entered',self.begin,2,signs['start'][:2])
        if self.offer is not None and self.phase=='consumed':
            if 'miss' in signs:self.offer=None
            elif 'reward' in signs or 'wait' in signs:
                self.known=self.offer
                self.offer=None
        if 'wait' in signs:
            if self.phase!='waiting':
                self.transition=None
                self.observed=f
                self.saw_wait=True
            self.phase='waiting'
            if self.method=='early' and f-self.issued>=12:return send('early','consumed',self.control)
            return stop()
        if self.phase=='next' and f-self.issued>=20 and ('miss' in signs or 'reward' in signs):
            self.phase='arming'
        if self.style=='charge' and ('arm' in signs or
                (self.phase in ('waiting','consumed','arming') and ('miss' in signs or 'reward' in signs) and f-self.issued>=24)):
            if self.phase=='arming' and f-self.issued<56:return stop()
            if self.phase=='arming' and self.retries>=2:return
            self.retries=self.retries+1 if self.phase=='arming' else 0
            self.saw_wait=False
            if 'arm' not in signs:
                if self.transition is None:self.transition=f
                if f-self.transition<6:return stop()
                if self.phase!='arming':
                    return send('advance','next','mouse',2)
            self.transition=None
            return send('arm','arming','mouse',13)
        if 'go' in signs and 'miss' not in signs and self.phase in ('waiting','entered','multiple'):
            if self.style=='repeat':
                return send('repeat','multiple',self.control)
            if self.saw_wait:
                if not meta.get('signal_match'):self.offer=KnownSignal(pic,signs['go'])
                self.saw_wait=False
                return send('react','consumed',self.control)
        if self.method=='early' and self.phase in ('waiting','arming','entered','consumed') and f-self.issued>=12:
            return send('early','consumed',self.control)
        return stop()
