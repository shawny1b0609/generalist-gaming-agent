"""Observe actual return to a game. A keyboard receipt alone is insufficient.
Scan the image in a separate CPU thread and revalidate the exact label before acting.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,numpy as np
import re
from .screen_text import ScreenText,image

def banner(rows):
    for item in rows:
        text=re.sub(r'[^a-z]','',item['text'].lower())
        if item['conf']<.74:continue
        if text in ('gameover','crashed','youdied','youlose','youlost','defeat','runover','tryagain','timeup','timesup','roundover'):
            return text,item['xyxy']

    # A detector may have split a short phrase into two neighbouring words.
    for left in rows:
        if left['conf']<.84 or re.sub('[^a-z]','',left['text'].lower())!='game':continue
        a,b,c,d=left['xyxy']
        h=d-b
        for right in rows:
            if right['conf']<.75 or re.sub('[^a-z]','',right['text'].lower())!='over':continue
            x,y,u,v=right['xyxy']
            if abs(b-y)>.35*h or not -h*.3<=x-c<=h*2:continue
            return 'gameover',[a,min(b,y),u,max(d,v)]

def below(bgr,bb):
    """An isolated square symbol centred immediately below the terminal label.
    Last resort for a visible retry icon after ineffective keyboard requests.
    """
    a,b,c,d=bb
    h=d-b;w=c-a;cx=(a+c)*.5
    if h<6 or w<40:return
    l=max(int(cx-.42*w),0); r=min(int(cx+.42*w),bgr.shape[1])
    top=d; end=min(d+5*h,len(bgr))
    grey=cv2.cvtColor(bgr[top:end,l:r],cv2.COLOR_BGR2GRAY)
    if grey.size<10:return
    bg=np.median(grey)
    mask=(np.abs(grey.astype(np.float32)-bg)>60).astype(np.uint8)
    n,_,s,_=cv2.connectedComponentsWithStats(mask)
    icons=[]
    for x,y,u,v,m in s[1:]:
        if not .97*h<=u<=3.9*h or not .68*u<=v<=1.43*u:continue
        if x<2 or x+u>=r-l-2 or y<1 or y+v>=end-top-1:continue
        if not .34<=m/(u*v)<=.95:continue
        if abs(x+l+u*.5-cx)>.065*w:continue
        icons.append((int(x+l+u//2),int(top+y+v//2)))
    if len(icons)==1:return icons[0]

def fragment(bgr,xyxy):
    x,y,u,v=xyxy
    box=bgr[y:v,x:u]
    if not box.size:return None
    return cv2.resize(cv2.cvtColor(box,cv2.COLOR_BGR2GRAY),(56,15),interpolation=cv2.INTER_AREA)

def same_label(pattern,patch):
    if pattern is None or patch is None or pattern.shape!=patch.shape:return False
    # Sparse dark letters on a light panel have little effect on the mean.
    # Test that their pattern is still present, including for split OCR boxes.
    if cv2.absdiff(patch,pattern).mean()>19.:return False
    a=pattern.astype(np.float32)
    b=patch.astype(np.float32)
    a-=a.mean()
    b-=b.mean()
    if np.mean(a*a)<12:return False
    return float(np.sum(a*b)/max(np.sum(a*a),np.sum(b*b),1.))>.64

class ReturnMonitor:
    def __init__(self,location):
        self.path=Path(location)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='check_end')
        self.pending=None
        self.reader=None
        self.detected=None
        self.last_scan=-100
        self.sent=-100
        self.tries=0
        self.return_frame=-1
        self.scans=0
        self.errors=0
        self.last_op=None
        self.last_icon=None
        self.suggestion=None
        self.candidate=None
        self.proved=None
        self.cached=False
        self.last_reuse=-100
        self.report={}
    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.pool=None
    def scan(self,raw,f):
        if self.reader is None:self.reader=ScreenText(self.path,0,1)
        bgr=image(raw)
        # Repeating the same resampling operation can keep the same OCR
        # failure for a whole episode. Alternate scales without blocking play.
        side=(992,1280,832)[self.scans%3]
        self.scans+=1
        label=banner(self.reader.scan(bgr,side,18))
        if label:
            text,bb=label
            return text,bb,fragment(bgr,bb),f
    def icon(self,v,pair,box):
        x,y=pair
        half=min(x,y,v.shape[0]-x,v.shape[1]-y,max(6,int(.57*(box[3]-box[1]))))
        if half<5:return
        return cv2.resize(v[y-half:y+half,x-half:x+half],(24,24),interpolation=cv2.INTER_AREA)
    def update(self,frame,raw,controls,can_click=False,progress=False):
        self.report={}
        if self.candidate and 8<=frame-self.return_frame<=180 and progress:
            self.proved=self.candidate
            self.candidate=None
            self.report['verified_reopen']=True
        self.cached=False
        if frame<24 or not self.pool or self.errors>=2:return
        if self.pending and self.pending.done():
            try:
                found=self.pending.result()
                if found and self.detected is None:self.detected=found
                elif found and self.suggestion is None and self.tries>0:self.detected=found
            except Exception:self.errors+=1
            self.pending=None
        if self.pending is None and frame-self.last_scan>=16:
            self.pending=self.pool.submit(self.scan,raw,frame)
            self.last_scan=frame
        v=None
        if self.proved and frame-self.sent>=18 and self.tries==0:
            prior,self_method,reference=self.proved
            v=image(raw)
            patch=fragment(v,prior[1])
            if same_label(prior[2],patch) and cv2.absdiff(patch,prior[2]).mean()<10.:
                match=not isinstance(self_method,tuple)
                if not match and can_click and reference is not None:
                    current=self.icon(v,self_method,prior[1])
                    match=current is not None and cv2.absdiff(reference,current).mean()<=9.
                if match:
                    self.cached=True
                    self.detected=prior
        if self.detected is None:return
        text,box,pattern,when=self.detected
        if v is None:v=image(raw)
        patch=fragment(v,box)
        if not same_label(pattern,patch):
            self.report.update(notice='label_gone',attempts=self.tries)
            self.candidate=(self.detected,self.last_op,self.last_icon) if 0<=frame-self.sent<=16 and self.last_op is not None else None
            self.detected=None
            self.suggestion=None
            self.return_frame=frame
            self.tries=0
            return
        if can_click and self.suggestion is None:
            on_screen=below(v,box)
            if on_screen:
                icon=self.icon(v,on_screen,box)
                if icon is not None:
                    self.suggestion=(on_screen,icon,box)
        self.report.update(notice=text,attempts=self.tries)
        if frame-self.sent<20:return 'wait'
        if self.cached and frame-self.last_reuse>=36:
            self.sent=self.last_reuse=frame
            self.last_op,self.last_icon=self.proved[1:]
            self.tries+=1
            self.report['reused_notice']=True
            return self.last_op
        if self.tries>=2 and can_click and not re.search(r'\b(?:no mouse|only (?:input|control)|keyboard only)\b',controls):
            pair=None
            if self.suggestion:
                center,icon,bounds=self.suggestion
                actual=self.icon(v,center,bounds)
                if actual is not None and cv2.absdiff(icon,actual).mean()<=9.:pair=center
                else:self.suggestion=None
            if pair is not None and self.tries<4:
                self.sent=frame
                self.tries+=1
                self.last_op=pair
                self.last_icon=self.icon(v,pair,box)
                return pair
        if self.tries>=4:return 'give_back'
        # Use only a named key in the brief.
        before=re.search(r'\b(space|enter|return|r)(?:bar)?\b[^.;]{0,22}\b(?:again|restart\w*|retry|replay)',controls)
        key={'r':'R','space':'Space','enter':'Enter','return':'Enter'}.get(before[1]) if before else None
        if key is None and re.search(r'\bspace(?:bar)?\b',controls):key='Space'
        if not key:return 'give_back'
        self.sent=frame
        self.tries+=1
        self.last_op=key
        self.last_icon=None
        return key
