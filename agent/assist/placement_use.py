"""Visible placement interaction. Independently identify a route, pick a
site and complete the interaction in the order specified in the controls."""
import re
import cv2
import numpy as np
from gga.protocol import Action
from .road_layout import Sites
from .spending import Balance
from .hover_catalog import palette,details,rank
from .ui_regions import image

def order(info):
    s=(info.get('controls')or '').lower()
    goal=info.get('description','').lower()
    if not re.search(r'\b(?:tower|turrets?|towers|defen[cs]e)\b',goal):return
    if not re.search(r'\b(?:path|route|road|lane|track)\b',goal):return
    if not re.search(r'\b(?:click|tap|mouse)\b',s):return
    if not re.search(r'\b(?:build|deploy|place|buy)\b',s):return
    if re.search(r'\b(?:drag|wasd|arrows?|scroll)\b',s):return
    if re.search(r'(?:click|tap|select|choose)\b[^.;]{0,23}\b(?:tile|spot|location|space|square|cell)\b(?:[^.;]{0,16})\b(?:build|deploy|place|buy)\b',s):return 'site'
    if re.search(r'(?:then|followed by)\b[^.;]{0,25}\b(?:tile|spot|location|square|space|cell)\b',s):return 'tool'

def act(p,tag,kind='click',**kwargs):
    return Action(kind,dict(x=int(p[0]),y=int(p[1])),meta=dict(skill='construct',stage=tag,**kwargs))

def wait():
    return Action('skip',{},meta=dict(skill='construct_wait'))

def center(v):
    l,t,r,b=v['xyxy']
    return (l+r)//2,(t+b)//2

def controls(lines):
    buttons=[r for r in lines if r['conf']>.68]
    names=[]
    for r in buttons:
        txt=r['text'].strip()
        if re.fullmatch(r'[×Xx*]\s*[1-5]',txt):names.append((int(txt[-1]),center(r)))
    fast=None
    if len(names)>=2 and min(q[0]for q in names)==1 and len(set(q[0]for q in names))==len(names):
        y=[q[1][1] for q in names]
        if max(y)-min(y)<12:fast=max(names)[1]
    def find(pattern):
        choices=[center(r)for r in buttons if re.search(pattern,r['text'],re.I)]
        if len(choices)==1:return choices[0]
    return dict(begin=find(r'^\W*(?:play|start|begin)(?: game)?\W*$'),
          turn=find(r'\b(?:(?:send|start|call)\s+(?:next|wave)|next\s+wave)\b'),fast=fast)

def legible(im,point,w):
    x,y=point
    region=im[max(0,y-int(.33*w)):y+int(.33*w),max(0,x-int(1.34*w)):x+int(1.34*w)]
    if region.size<50:return 0.
    tone=cv2.cvtColor(region,cv2.COLOR_BGR2GRAY)
    return float(np.percentile(tone,99)-np.percentile(tone,32))

def changed(im,old,p,width):
    x,y=p;k=max(4,int(.42*width))
    sl=np.s_[max(0,y-k):y+k+1,max(0,x-k):x+k+1]
    d=cv2.absdiff(im[sl],old[sl])
    return d is not None and float((d.max(-1)>32).mean())>.15

class Setup:
    def __init__(self,read,mode='efficient',stats=None):
        self.read=read
        self.stats=stats if stats is not None else {}
        self.style=mode
        self.due=0
        self.sites=None
        self.next='start'
        self.active=False
        self.failed=0
        self.guessed=0
        self.verified=0
        self.tried=0
        self.learned={}
        self.catalog=None
        self.control={}
        self.start_sent=False
        self.last_wave=-999.
        self.last_win=0.
        self.waves=0
        self.candidates=[]
        self.picked=None
        self.already=False
        self.declined=0
        self.price=None
        self.menu_seen=False
        self.start_time=None
        self.until_cash=0
        self.icons=[]
        self.look_for_reset=False
        self.initial_view=None
        self.successful_sites=[]
        self.check_reset=0
        self.missing_sites=0
        self.returns=0
        self.reset_counts=0
        self.opening=None
        self.purchases=[]
        self.color_mix={}
        self.reward_turn=False
        self.dim_limit=None
        self.policy=mode in ('plan','income','vary','match_units','balance','rotate','protect')
    def rolled_back(self,now):
        """A reload can already contain one new object or a hover highlight.
        Check that the old purchases are gone and the original switch is back.
        Require an observed change at each site before using it as evidence.
        """
        if not self.control.get('begin') or len(self.successful_sites)<3:return False
        delta=cv2.absdiff(self.initial_view,now)
        if float(delta.mean())>.57:return False
        x,y=self.control['begin']
        h,w=delta.shape
        u,v=int(x*self.sx),int(y*self.sy)
        e=self.e
        button=delta[max(0,v-e):v+e+1,max(0,u-2*e):u+2*e+1]
        if button.size<10 or float(button.mean())>=5.:return False
        gone=0
        for u,v,contrast in self.successful_sites:
            roi=delta[max(0,v-e):v+e+1,max(0,u-e):u+e+1]
            if roi.size and float(roi.mean())<=max(2.5,.29*contrast):gone+=1
        return gone>=max(3,.70*len(self.successful_sites))
    def watch_reset(self,obs):
        if self.initial_view is None or not self.look_for_reset or self.start_time is None or self.verified<1:return
        if obs.frame<self.check_reset or obs.elapsed_s-self.start_time<6:return
        from .resume_play import screen,steady
        self.check_reset=obs.frame+12
        now=screen(obs.image)
        if steady(now,self.initial_view)or self.rolled_back(now):
            self.reset_counts+=1
        else:self.reset_counts=0
        if self.reset_counts<2:return
        # The same initial screen has returned after confirmed placements.
        self.returns+=1
        n=self.returns
        self.__init__(self.read,self.style,self.stats)
        self.returns=n
        self.stats.clear()
        self.stats.update(reopened=n)
    def gone(self,why):
        self.next='stop'
        self.stats.update(stopped=why)
    def step(self,obs):
        f=obs.frame
        if self.next=='stop':return
        self.watch_reset(obs)
        if self.reset_counts:return wait()
        if self.due>f:return wait()
        self.due=f+8
        im=image(obs.image)
        if self.sites is None:
            self.guessed+=1
            sites=Sites(im)
            if not sites.ready:
                if self.guessed>=3:return self.gone('no visible route')
                self.due=f+18
                return wait()
            self.sites=sites
            self.look_for_reset=bool(re.search(r'\b(?:restart\w*|reload\w*|replay\w*)\b',obs.info.get('controls',''),re.I))
            if self.look_for_reset:
                from .resume_play import screen
                self.initial_view=screen(obs.image)
                self.sx=self.initial_view.shape[1]/im.shape[1]
                self.sy=self.initial_view.shape[0]/im.shape[0]
                self.e=max(2,round(.46*sites.note['width']*min(self.sx,self.sy)))
            self.width=sites.note['width']
            self.stats.update(road=sites.note,placed=0)
            text=self.read().scan(obs.image,1120,32)
            self.control=controls(text)
            if self.policy and self.control.get('turn'):
                from .wave_budget import optional_reward
                self.reward_turn=optional_reward(text,obs.info)
                self.stats.update(early_reward=self.reward_turn)
                if self.reward_turn:self.dim_limit=legible(im,self.control['turn'],self.width)*1.30
            self.wallet=Balance(self.read,text,im.shape[1::-1])
            self.start_time=obs.elapsed_s
            self.stats['allows']={k:v for k,v in self.control.items() if v}
            self.next='speed'
            if self.control['begin'] and not self.already:
                self.start_sent=True
                return act(self.control['begin'],'start')
        if self.next=='speed':
            self.next='site'
            if self.control.get('fast') and self.style!='protect' and not (self.style=='rotate' and self.returns%3==2):return act(self.control['fast'],'speed')
        if self.next=='inspect':
            # Only a persistent change at the selected spot is evidence.
            visible=changed(im,self.before,self.p,self.width)
            paid=self.wallet.paid(im,self.price)
            live=visible and (not self.menu_seen or self.price is not None) and paid is not False
            self.stats.update(receipts=self.wallet.good,remaining=self.wallet.last)
            if live:
                self.verified+=1
                self.failed=0
                self.last_win=obs.elapsed_s
                self.stats.update(placed=self.verified)
                if self.initial_view is not None and paid:
                    from .resume_play import screen
                    dx,dy=int(self.p[0]*self.sx),int(self.p[1]*self.sy)
                    region=np.s_[max(0,dy-self.e):dy+self.e+1,max(0,dx-self.e):dx+self.e+1]
                    d=cv2.absdiff(self.initial_view[region],screen(obs.image)[region])
                    if d.size and d.mean()>=6 and not any(abs(dx-u)<self.e and abs(dy-v)<self.e
                        for u,v,contrast in self.successful_sites):
                        self.successful_sites.append((dx,dy,float(d.mean())))
                        self.stats['references']=len(self.successful_sites)
                if hasattr(self,'selected') and paid:
                    self.purchases.append(self.selected)
                    self.stats['orders']=self.purchases[-12:]
            else:
                self.failed+=1
            self.next='site'
            self.stats['missed']=self.failed
            if self.failed>=3 and not self.verified:return self.gone('no placements')
            if self.failed>=8:return self.gone('no further placements')
            if not live:
                self.due=f+min(270,40*self.failed)
                return wait()
        if self.next=='site':
            available=self.wallet.current(im)
            desired=(self.learned.get(self.selected)or{}).get('cost')if self.learned and hasattr(self,'selected') else None
            self.stats.update(remaining=available)
            gap=32.
            if self.policy:
                from .wave_budget import unit_shares
                if self.icons and self.learned:
                    self.color_mix=unit_shares(im,self.sites,self.icons)
                    self.stats['on_route']={str(k):v for k,v in self.color_mix.items()}
                    desired=min([u['cost'] for u in self.learned.values() if u.get('cost')]or[desired])
                if self.style=='match_units':gap=2000.
                if self.reward_turn and self.style in ('income','plan'):
                    gap=1.15 if self.style=='income' else 7.
                if self.style=='vary':gap=18.
                if self.reward_turn and self.style in ('balance','rotate','protect'):
                    if self.style=='balance':gap=1.15
                    elif self.style=='protect':gap=4.
                    else:gap=[1.15,4.,6.5][self.returns%3]
                    # Keep longer intervals once the route fills. Early waves
                    # finance the initial purchases while the track is empty.
                    if self.style!='balance' and gap>2 and self.verified<5:gap=1.8
                    self.stats['min_gap']=gap
                if self.verified and self.look_for_reset and self.wallet.slot is not None and self.initial_view is not None and available==self.wallet.start[self.wallet.slot]:
                    from .resume_play import screen,steady
                    if steady(screen(obs.image),self.initial_view):return wait()
            if self.verified>=2 and self.control.get('turn') and obs.elapsed_s-self.last_wave>gap and (
                  self.dim_limit is None or legible(im,self.control['turn'],self.width)>self.dim_limit):
                self.last_wave=obs.elapsed_s
                self.waves+=1
                self.stats['requested_waves']=self.waves
                return act(self.control['turn'],'wave')
            if desired and available is not None and available<desired:
                self.until_cash+=1
                if self.until_cash>=(126 if gap<3 else 40):return self.gone('income stalled')
                self.due=f+(12 if gap<3 else 32)
                return wait()
            self.until_cash=0
            self.price=None
            self.wallet.note(im)
            dest=self.sites.choose(im)
            if dest is None:
                # A page transition can remove every buildable spot briefly.
                self.missing_sites+=1
                if self.verified and self.missing_sites<6:
                    self.due=f+14
                    return wait()
                return self.gone('no sites')
            self.missing_sites=0
            self.before=im;self.p=dest
            self.next='menu';self.tried+=1
            self.stats.update(build_attempts=self.tried)
            return act(dest,'site')
        if self.next=='menu':
            offered=palette(im,self.before,self.p,self.width,self.icons)
            if not offered:
                self.next='inspect'
                return wait()
            self.menu_seen=True
            if not self.icons:self.icons=offered
            self.options=list(self.icons)
            self.enabled=set()
            for i,item in enumerate(offered):
                which=item.get('index',i)
                self.options[which]=item
                self.enabled.add(which)
            self.order=sorted(self.enabled)
            self.next='hover'
            self.picked=None
            self.catalog=len(offered)
        if self.next=='hover':
            if self.picked is not None:
                p=self.options[self.picked]['p']
                lines=self.read().scan(obs.image,1120,35)
                got=details(lines,p,self.width)
                if got:self.learned[self.picked]=got
                self.picked=None
                self.stats['prices']=[v.get('cost')for k,v in sorted(self.learned.items())]
            pending=[j for j in self.order if j not in self.learned]
            if pending and self.tried<=2 and self.style!='first':
                j=pending[0]
                self.order.remove(j)
                self.picked=j
                return act(self.options[j]['p'],'look','move',option=j)
            self.selected=next(i for i in rank(self.options,self.learned,self.style) if i in self.enabled)
            if self.policy:
                from .wave_budget import evaluate
                ix=evaluate(self.learned,self.enabled,self.color_mix,self.purchases,self.style)
                if ix is not None:self.selected=ix
            self.price=(self.learned.get(self.selected)or{}).get('cost')
            self.next='confirm'
            self.due=f+20
            return act(self.options[self.selected]['p'],'buy',option=self.selected)
        if self.next=='confirm':
            if palette(im,self.before,self.p,self.width,self.icons):
                self.declined+=1
                self.stats['unresolved']=self.declined
                # Do not guess what an unfamiliar control will do.
                return self.gone('selection still visible')
            self.next='inspect'
            return wait()

def attach(base,style='efficient'):
    class Placement(base):
        def reset_game(self):
            self._placing=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_placing',None) is None:
                    self._placing=Setup(self._reader,style) if order(obs.info)=='site' else False
                if self._placing:
                    act=self._placing.step(obs)
                    if act is not None:
                        return Action(act.tool,act.params,meta={**act.meta,**self._placing.stats})
                    self._placing=False
            except (ValueError,TypeError,AttributeError,RuntimeError,KeyError,ArithmeticError,
                    IndexError,cv2.error,StopIteration) as exc:
                print('Placement unavailable',type(exc).__name__,flush=True)
                self._placing=False
            return super().step(obs,tools)
    return Placement
