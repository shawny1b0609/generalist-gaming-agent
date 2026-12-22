"""Operate an object that turns by discrete increments.
Measure the increment before using it. Keep the decision in screen space."""
from gga.protocol import Action
import re,math
import numpy as np
import cv2
from .screen_text import image
from .click_route import button,press,norm
from .repeated_input import fresh
from .radial_order import sweep,shift,edge,faces,position

def mechanics(info):
    brief=info['controls'].lower()
    if not re.search(r'\b(?:rotate\w*|turn|spin)\b',brief) or not all(k in brief for k in ('left','right')):return
    whole=brief+' '+info['description'].lower()
    if re.search(r'\b(?:accelerat\w*|brake|racing|steer|jump|shoot|fly|throttle|flip)\b',whole):return
    if not re.search(r'\b(?:fall\w*|approach\w*|incoming|catch)\b',whole):return
    if re.search(r'\b(?:connect\w*|match\w*|adjacent)\b',whole) and 'col' in whole:return 'match'
    if re.search(r'\b(?:tile|section|segment|slot)s?\b',whole) and re.search(r'\b(?:incoming|fall toward\w*|land\w*)\b',whole):return 'fill'

def replay_icon(frame,lines):
    # A single, nearly square coloured control with a circular light
    # stroke at a verified loss. Ignore buttons with text and external links.
    h,w=frame.shape[:2]
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,1]>145)&(hsv[:,:,2]>134)).astype(np.uint8)
    count,ids,box,centres=cv2.connectedComponentsWithStats(mask)
    options=[]
    for ix in range(1,count):
        x,y,a,b,n=map(int,box[ix])
        if not .034*h<min(a,b)<.18*h or not .73<a/b<1.43 or n<.44*a*b:continue
        if any(not(x>r or x+a<l or y>v or y+b<t)for line in lines if line['conf']>.65 and len(norm(line['text']))>=2 for l,t,r,v in [line['xyxy']]):continue
        inside=hsv[y:y+b,x:x+a]
        yy,xx=np.mgrid[:b,:a]
        rr=np.hypot((xx-a*.5)/a,(yy-b*.5)/b)
        stroke=(inside[:,:,2]>181)&(inside[:,:,1]<85)&(rr<.35)
        if stroke.sum()<.023*a*b or (stroke&(rr<.085)).sum()>.28*stroke.sum():continue
        bins=np.arctan2(yy-b*.5,xx-a*.5)[stroke]
        q=np.histogram(bins,bins=8,range=(-np.pi,np.pi))[0]
        if (q>2).sum()>=6:options.append((x+a*.5,y+b*.5))
    return options[0] if len(options)==1 else None

class Wheel:
    def __init__(self,reader,method='match'):
        self.reader=reader
        self.method=method
        self.n=self.r=None
        self.until=0
        self.probe=None
        self.tries=0
        self.quiet=0
        self.review=0
        self.start=None
        self.phase=0.
        self.direction=1
        self.terrain=None
        self.scene=None
        self.idle=0
    def step(self,o):
        f=o.frame
        if self.start is None:self.start=f
        if f<self.until:return Action('skip',meta=dict(skill='let_turn_finish'))
        im=image(o.image)
        wheel=sweep(im)
        mode=mechanics(o.info)
        if self.n is None:
            if self.probe:
                before,sign=self.probe
                guess=shift(before,wheel)
                if guess:
                    n,travel,confidence=guess
                    outline=edge(wheel,n)
                    if outline:
                        self.n=n
                        self.direction=travel*sign
                        self.r,self.phase=outline
                self.probe=None
            if self.n is None:
                if f-self.start>550:return
                if f<self.start+40 or self.tries>0 and f<self.last+27:
                    return Action('skip',meta=dict(skill='watch_rotation'))
                self.tries+=1
                self.last=f
                key='ArrowRight' if self.tries%2 else 'ArrowLeft'
                self.probe=(wheel,1 if self.tries%2 else -1)
                self.until=f+12
                return fresh(o,key,dict(skill='measure_turn'))
        meta=dict(skill='watch_fall',spokes=self.n,edge=self.r,direction=self.direction,offset=round(self.phase,2))
        delta=0
        if mode=='match':
            screen=faces(wheel,self.n,self.r,self.phase)
            if screen:
                board,air,width=screen
                meta.update(rows=board,inbound=air[:5],width=round(width,2))
                self.quiet=0
                delta=position(board,air,self.method)or 0
            else:self.quiet+=1
        elif mode=='fill':
            if self.terrain is None:
                from .turning_slots import Sector
                self.terrain=Sector(self.n,self.r,self.phase,self.method)
            delta=self.terrain.choose(f,wheel,meta)
        else:return
        # Some status and share icons are bright enough to look like a
        # falling object. Check the underlying field for a real change too.
        patch=cv2.resize(wheel[:,20:155],(58,128),interpolation=cv2.INTER_AREA)
        self.idle=self.idle+1 if self.scene is not None and cv2.absdiff(patch,self.scene).mean()<.22 else 0
        self.scene=patch
        if (self.quiet>=3 or self.idle>=5)and f>=self.review:
            self.review=f+32
            rows=self.reader().scan(o.image,1120,32)
            if any(norm(z['text']) in ('game over','you lost','try again')and z['conf']>.86 for z in rows):
                pt=next((p for s in ('restart','retry','try again','play again')if(p:=button(rows,s))),None)
                if pt is None and re.search(r'\b(?:replay|restart|retry) (?:button|icon)\b',o.info['controls'],re.I):
                    pt=replay_icon(im,rows)
                if pt:
                    self.until=f+20
                    self.quiet=self.idle=0
                    self.scene=None
                    return press(pt,dict(skill='new_round'))
        if self.quiet>72:return
        if not delta:return Action('skip',meta=meta)
        self.until=f+8
        meta.update(skill='rotate',distance=int(delta))
        return fresh(o,'ArrowRight' if delta*self.direction>0 else 'ArrowLeft',meta)

def opening(o,reader):
    message=norm(o.info.get('controls',''))
    ui=reader().scan(o.image,1120,32)
    # Text beside a centrally labelled symbol is often not itself clickable.
    if button(ui,'play') and re.search(r'\b(?:central|centre|center)\b.{0,12}\bplay\b',message):
        return (o.info['width']*.5,o.info['height']*.5)
    for word in ('easy','begin','start','play'):
        if word not in message.split():continue
        pos=button(ui,word)
        if pos:return pos

def connected_field(info):
    if mechanics(info)!='match':return False
    text=(info['description']+' '+info['controls']).lower()
    return bool(re.search(r'\b(?:three|3)\b',text) and
                re.search(r'\b(?:clear\w*|remov\w*|eliminat\w*|pop\w*|disappear\w*)\b',text)
                and not re.search(r'\b(?:four|4|five|5) (?:in a row|block\w*|tile\w*)\b',text))

def attach(base,path,two=False,connected=False):
    from .screen_text import ScreenText
    class Aligned(base):
        def reset_game(self):
            self._wheel=None
            self._wheel_frame=None
            return super().reset_game()
        def step(self,o,tools):
            try:
                if getattr(self,'_wheel_frame',None) is None or o.frame<=self._wheel_frame:
                    self._wheel=None
                    self._wheel_frame=o.frame
                    kind=mechanics(o.info)
                    if connected and not connected_field(o.info):kind=None
                    if kind and any((v.get('name') if isinstance(v,dict)else getattr(v,'name',None))=='sequence'for v in tools):
                        self._wheel_text=ScreenText(path,0,1)
                        reader=lambda:self._wheel_text
                        pt=opening(o,reader)
                        if pt:
                            self._wheel=Wheel(reader,('pair' if two else 'match') if kind=='match' else 'align')
                            return press(pt,dict(skill='enter'))
                self._wheel_frame=o.frame
                if self._wheel is not None:
                    action=self._wheel.step(o)
                    if action is not None:return action
                    self._wheel=None
            except (TypeError,ValueError,AttributeError,ArithmeticError,RuntimeError,IndexError,KeyError,OSError,cv2.error) as exc:
                print('Wheel reader',type(exc).__name__,flush=True)
                self._wheel=None
            return super().step(o,tools)
    return Aligned
