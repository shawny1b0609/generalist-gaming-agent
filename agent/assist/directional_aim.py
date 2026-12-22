"""When movement belongs to the pointer and attacks to four keys,
place the actor on a firing line instead of pointing at the target."""
import re,math
from .motion_source import items,hd
import numpy as np
import cv2
from .moving_threats import Pursuit
from types import SimpleNamespace
from gga.protocol import Action

def relation(info):
    c=info.get('controls','').lower()
    fragments=[a.strip()for a in re.split(r'[.;\n]|,\s*(?=fire|shoot|use|move)',c)]
    def move(a):
        return (re.search(r'\b(?:mouse|pointer|cursor)\b',a) and re.search(r'\b(?:move|steer|follow|control)\w*\b',a)
                and not re.search(r'aim|click|hold|button|shoot|drag|do not|never|only (?:left|right)',a))
    def fire(a):
        return (re.search(r'\b(?:shoot|fire|attack)\w*\b',a)and re.search(r'\barrow(?:s| key)?',a)
                and not re.search(r'mouse|move|do not|never|no effect',a)
                and (all(re.search(r'\b'+direction+r'\b',a)for direction in ('left','right','up','down'))
                    or re.search(r'(?:four|4) directions|in (?:the |that )?direction|directional|arrow keys to (?:fire|shoot)',a)))
    return bool(any(map(move,fragments))and any(map(fire,fragments)))

def shot(dx,dy):
    if abs(dx)>abs(dy):return 'ArrowRight'if dx>=0 else 'ArrowLeft'
    return 'ArrowDown'if dy>=0 else 'ArrowUp'

def rectangle(img):
    # A playfield can be only slightly different in brightness from the
    # outside page. Require continuous opposing edges before using it.
    h,w=img.shape[:2]
    corners=np.asarray([img[1,1],img[1,-2],img[-2,1],img[-2,-2]],np.float32)
    b,g,r=map(float,np.median(corners,axis=0))
    d=cv2.absdiff(img,(b,g,r,0.))
    peak=np.maximum.reduce(cv2.split(d))
    visible=(peak>=9)
    def extent(projection):
        used=np.where(projection>.28)[0]
        if len(used)<.32*len(projection):return
        x,y=int(used[0]),int(used[-1]+1)
        if (projection[x:y]>.26).mean()<.94:return
        if x>3 and projection[:x].mean()>.51*projection[x:y].mean():return
        if y<len(projection)-3 and projection[y:].mean()>.51*projection[x:y].mean():return
        return x,y
    xp=extent(visible.mean(0))
    yp=extent(visible.mean(1))
    if xp and yp and visible[yp[0]:yp[1],xp[0]:xp[1]].mean()>.86:
        return xp[0],yp[0],xp[1],yp[1]
    return 0,0,w,h

def align(x,y,z,points,h,w,r,area):
    # Choose a line of fire that remains outside immediate contact range.
    left,top,right,bottom=area
    candidates=[]
    border=max(r*1.35,.025*min(h,w))
    for vx,vy in ((0.,1.),(0.,-1.),(1.,0.),(-1.,0.)):
        along=(x-z.x)*vx+(y-z.y)*vy
        for length in (max(r*4.,along),max(6.*r,.175*min(w,h)),.31*min(w,h)):
            px=z.x+vx*length
            py=z.y+vy*length
            if not left+border<px<right-border or not top+border<py<bottom-border:continue
            travel=math.hypot(px-x,py-y)
            danger=sum((r*3/max(1.,math.hypot(px-t.p.x,py-t.p.y)))**3 for t in points[:12])
            cost=travel/min(h,w)+.15*length/min(h,w)+.35*danger
            candidates.append((cost,px,py))
    if not candidates:return x,y
    return min(candidates)[1:]

class FollowPointer:
    def __init__(self,mode='align'):
        self.mode=mode
        self.sight=Pursuit('threat')
        self.template=None
        self.position=None
        self.samples=0
        self.aimless=0
        self.area=None
        self.repeat=0
        self.confirmed=False
    def run(self,o,img):
        h,w=img.shape[:2]
        width,height=o.info['width'],o.info['height']
        cx,cy=w/2,h/2
        _,visible=items(img)
        pointer=o.held.get('pointer')
        u=min(w,h)
        if self.area is None:self.area=rectangle(img)
        if pointer:
            cx,cy=w*pointer[0]/width,h*pointer[1]/height
        candidates=visible
        if self.confirmed and self.mode=='inside':
            candidates=[p for p in visible if hd(p.hue,self.template.hue)<13 and .47*self.template.size<p.size<1.8*self.template.size]
        nearest=min(candidates,key=lambda p:math.hypot(p.x-cx,p.y-cy),default=None)
        if self.mode=='inside' and nearest and self.confirmed and math.hypot(nearest.x-cx,nearest.y-cy)>.043*u:
            left,top,right,bottom=self.area
            if not left<=cx<right or not top<=cy<bottom:cx,cy=nearest.x,nearest.y
        if nearest and math.hypot(nearest.x-cx,nearest.y-cy)<.027*u:
            if (pointer and self.position and math.hypot(nearest.x-self.position[0],nearest.y-self.position[1])>.024*u
                  and (not self.template or hd(nearest.hue,self.template.hue)<12)):
                self.samples+=1
            if pointer:self.position=(nearest.x,nearest.y)
            if pointer and nearest.purity>.14 and (not self.template or
                    (hd(nearest.hue,self.template.hue)<12 and .56*self.template.size<nearest.size<1.63*self.template.size)):
                self.template=nearest
        self.confirmed=self.samples>=1 and self.template is not None
        if not self.confirmed:
            self.repeat+=1
            if self.repeat>8:return
            if self.repeat==5:
                self.template=None
                self.position=None
            angle=(self.repeat-1)*2.41
            left,top,right,bottom=self.area
            px=(left+right)*.5+.22*math.cos(angle)*(right-left)
            py=(top+bottom)*.5+.21*math.sin(angle)*(bottom-top)
            return Action('move',dict(x=round(width*px/w),y=round(height*py/h)),dict(skill='probe_cursor'))
        body=SimpleNamespace(frame=o.frame,asset=(self.template,),xy=(cx,cy),recent=visible)
        self.sight.offer(body,(h,w))
        projected=None
        left,top,right,bottom=self.area if self.mode=='inside' else (0,0,w,h)
        if self.sight.near:
            z=self.sight.near[0].p
            projected=[round(z.x/w,5),round(z.y/h,5)]
            self.aimless=0
            if self.mode in ('align','inside'):
                x,y=align(cx,cy,z,self.sight.near,h,w,self.template.size*.56,(left,top,right,bottom))
            else:x,y=cx,cy
            direction=shot(z.x-x,z.y-y)
        else:
            self.aimless+=1
            # Moving slightly during a quiet phase reveals if the cursor
            # still carries the actor and keeps room on every side.
            x,y=((left+right)*.5,(top+bottom)*.5) if self.aimless>=6 else (cx,cy)
            direction=None
        fx,fy=round(x*width/w),round(y*height/h)
        fx=max(0,min(width-1,fx))
        fy=max(0,min(height-1,fy))
        steps=[]
        for i in range(4):
            keys=[direction] if direction and i in (0,2) else []
            steps.append(dict(x=fx,y=fy,buttons=[],keys=keys,duration_frames=1))
        return Action('sequence',dict(steps=steps),dict(skill='aim_with_keys',target=projected,
                 actor=[round(cx*width/w),round(cy*height/h)],direction=direction))

def replay(rows,info):
    # Require explicit loss plus a single matching clickable caption. The
    # final letter can be obscured by a sprite when the page freezes.
    from .click_route import norm,button
    c=norm(info.get('controls',''))
    terminal=any(re.fullmatch(r'(?:game ?[a-z]?ver|game over|you died|defeat|game ended)',norm(v['text'])) and v['conf']>.81 for v in rows)
    if not terminal:return
    choices=[label for label in ('restart','try again','play again','retry') if label in c]
    options=[]
    for word in choices:
        exact=button(rows,word)
        if exact:options.append(exact)
        elif len(choices)==1:
            for row in rows:
                seen=norm(row['text'])
                if row['conf']>.94 and len(seen)>=4 and word.startswith(seen):
                    x,y,r,b=row['xyxy']
                    options.append(((x+r)*.5,(y+b)*.5))
    if len(options)==1:return options[0]

class Player:
    def __init__(self,reader,how='inside'):
        self.reader=reader
        self.how=how
        self.trial=FollowPointer(how)
        self.due=0
        self.earliest=0
        self.before=None
        self.still=0
        self.fail=0
    def step(self,o):
        import relay_control as relay
        if self.fail>=4:return
        if o.frame<self.earliest:return Action('skip',meta=dict(skill='loading'))
        frame=relay.read_scene(o.image)
        small=cv2.resize(frame,(72,54),interpolation=cv2.INTER_AREA)
        self.still=self.still+1 if self.before is not None and cv2.absdiff(small,self.before).mean()<.20 else 0
        self.before=small
        if o.frame>=self.due and (self.still>=4 or self.trial.aimless>5 or self.trial.repeat>8):
            self.due=o.frame+30
            pt=replay(self.reader().scan(o.image,1120,32),o.info)
            if pt:
                self.earliest=o.frame+8
                self.trial=FollowPointer(self.how)
                self.fail+=1
                return Action('click',dict(x=round(pt[0]),y=round(pt[1])),dict(skill='new_round'))
        if self.trial.confirmed and self.still<2:self.fail=0
        if self.still>35:return
        return self.trial.run(o,frame)

def attach(base,path):
    class Controls(base):
        _pointer_frame=None
        def step(self,o,tools):
            if self._pointer_frame is None or self._pointer_frame>=o.frame:
                self._hand=None
                if relation(o.info):
                    from .screen_text import ScreenText
                    self._hand=Player(lambda:ScreenText(path,0,1))
            self._pointer_frame=o.frame
            if self._hand:
                a=self._hand.step(o)
                if a is not None:return a
                self._hand=None
            return super().step(o,tools)
    return Controls
