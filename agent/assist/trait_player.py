"""Find visible items matching an on-screen description. Use only named
attributes. Do not repeat rejected targets while the same task is visible."""
import re,cv2,numpy as np
from gga.protocol import Action
from .visible_traits import clean,read_traits,command,proposals

def appropriate(info):
    t=info.get('description','')+' '+info.get('controls','')
    if re.search(r'\b(?:drag\w*|right click|swipe|WASD|arrow keys|shoot\w*|draw|double.click)\b',t,re.I):return False
    need_object=re.search(r'\b(?:find|locate|select|look for|search for|matches?)\b',t,re.I)
    specified=re.search(r'\b(?:descri\w*|clue\w*|hint\w*|riddle|instruct\w*)\b',t,re.I)
    return bool(need_object and specified and re.search(r'\b(?:click|tap)\b',t,re.I))
class Pick:
    def __init__(self,reader,mode='settle'):
        self.reader=reader
        self.mode=mode
        self.due=0
        self.started=None
        self.signature=None
        self.tried=[]
        self.last_progress=0
        self.sel=0
        self.window=None
        self.skip=0
        self.entries=0
        self.scene=None
        self.reason=''
    def choose(self,obs):
        now=obs.frame
        if self.started is None:
            self.started=self.last_progress=now
            self.can_skip=bool(re.search(r'\bskip\b',obs.info.get('controls',''),re.I))
        def hold(why):
            return Action('skip',{},meta=dict(skill='read_choice',phase=why))
        def click(xy,why,**meta):
            self.due=now+12
            return Action('click',dict(x=int(xy[0]),y=int(xy[1])),meta=dict(skill='read_choice',phase=why,**meta))
        if self.mode in ('settle','clear','answer','reply') and 'left' in (obs.held.get('buttons') or []):
            return hold('release')
        if now<self.due:return hold('observe')
        flexible=self.mode not in ('rank','shape')
        if not flexible and now-self.last_progress>210:return
        self.due=now+8
        img=None
        if self.mode in ('answer','reply'):
            from .reading_window import Window
            if self.window is None:self.window=Window()
            img=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
            lines=self.window.read(img,now,self.reader())
        else:lines=self.reader().scan(obs.image,1280,32)
        text=' '.join(clean(v['text'])for v in lines if v['conf']>.56)
        launch=command(lines,{'start','play','begin','lets start','start game','play now','try again','play again','restart'})
        query=read_traits(lines)
        if launch and not query and ('time remaining' not in text) and self.entries<12:
            self.entries+=1
            self.last_progress=now
            self.tried.clear()
            self.signature=None
            return click(launch,'entry')
        if not query:
            if flexible:
                if now-self.last_progress>420:return
                if now-self.last_progress>39:self.signature=None
            if re.search(r'thank|correct|well done|right one|found ',text):self.signature=None
            return hold('reading')
        if flexible:self.last_progress=now
        key=(query['colors'],query['above'],query['below'])
        if img is None:img=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if self.mode in ('paired','parts','settle','answer'):
            from .matched_parts import paired
            options=paired(img,lines,query)
        else:options=proposals(img,lines,query)
        if not options:return hold('search')
        # Scene change: a different requested object or a fresh set of
        # candidates. Clocks and dialogue text are not candidate objects.
        signature=np.float32([v['point'] for v in options])
        minimum=max(7,min(img.shape[:2])*.018)
        def close(pt,pts):
            return bool(len(pts) and (np.linalg.norm(np.array(pts)-pt,axis=-1)<minimum).any())
        moved=self.scene is not None and len(signature)>2 and sum(close(p,self.scene) for p in signature)<.36*len(signature)
        if self.signature!=key or moved:
            self.signature=key
            self.tried=[]
            self.skip=0
            self.last_progress=now
        self.scene=signature
        if self.mode in ('shape','neutral'):
            options.sort(key=lambda t:-t['extent'][2]*t['extent'][3])
        available=[v for v in options if not close(v['point'],self.tried) and (v['count'] or self.mode in ('shape','neutral'))]
        if available and len(self.tried)<6:
            v=available[0]
            xy=v['point']
            self.sel+=1
            self.tried.append(xy)
            return click(xy,'select',required=query,selected=v,attempt=len(self.tried),
                         remaining=len(available)-1,replies=self.sel)
        if self.can_skip and self.skip<1:
            pt=command(lines,{'skip','next'})
            if pt:
                self.skip+=1
                self.signature=None
                return click(pt,'pass',required=query)
        return hold('no_match')

def attach(base):
    class VisibleQuestion(base):
        def reset_game(self):
            self._choice=None
            self._choice_time=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_choice_time',None)is None or obs.frame<=self._choice_time:
                    self._choice=Pick(self._reader) if appropriate(obs.info)else False
                self._choice_time=obs.frame
                if self._choice:
                    a=self._choice.choose(obs)
                    if a is not None:return a
                    self._choice=False
            except Exception as e:
                self._choice=False
                print('Visible selection unavailable',type(e).__name__,flush=True)
            return super().step(obs,tools)
    return VisibleQuestion
