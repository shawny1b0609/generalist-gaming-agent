"""Estimate road centre at several distances from narrowing pairs of bright boundaries."""
import re,cv2
import numpy as np
from gga.protocol import Action
def bindings(info):
    from .bindings import listed_keys,listed_name
    raw=info.get('controls','')
    words=' '.join(raw.lower().split())
    if not re.search(r'\b(steer|turn|steering)\b',words):return
    if re.search(r'\b(shoot|mouse|press . to start|jump|click|fly|aircraft|disabled|remap|boost only|negate|reverse steering)\b',words):return
    allowed=listed_keys(raw)
    def allowed_one(key):return listed_name(key) in allowed
    # Keep a positively stated binding in preference to physical key names.
    roles={}
    for clause in re.split(r'[.;,\n]|\band\s+(?=hold|press|tap|use)',words):
        if re.search(r'\b(no|not|avoid|instead|unavailable)\b',clause):continue
        effect=r'(?:throttle|accelerat(?:e|ion|or)|gas|speed up)'
        role=None
        if re.search(r'\b'+effect+r'\b',clause):role='drive'
        for d in ('left','right'):
            if re.search(r'\b(?:steer|turn)\s+(?:to (?:the )?)?'+d+r'\b',clause):
                if role:return
                role=d
        if role:
            part=re.split(r'\b(?:steer|turn)\s+(?:to (?:the )?)?(?:left|right)\b',clause)[0]
            choice=['Arrow'+d.title() for d in ('down','up','left','right') if re.search(r'\b(?:'+d+r' arrow|arrow ?'+d+r')\b',part)]
            choice.extend(re.findall(r'\b[a-z]\b',part))
            valid=[v for v in choice if allowed_one(v)]
            if ' or ' not in clause and len(set(valid))>1:return
            if valid:roles[role]=valid[0]
    if 'drive' not in roles:return
    if not ('left'in roles or 'right'in roles):
        if re.search(r'\b(?:left\s*(?:and|/|or)\s*right|left/right) arrows?\b',words):
            roles.update(left='ArrowLeft',right='ArrowRight')
        elif re.search(r'\ba\s*(?:and|/|or)\s*d (?:keys? )?(?:to |for )?(?:steer|turn)',words):
            roles.update(left='a',right='d')
    keys=tuple(roles.get(k)for k in ('left','right','drive'))
    if all(keys) and len(set(keys))==3 and all(map(allowed_one,keys)):return keys

def corridor(im):
    # At the horizon both edges are visible. Keep narrow high-contrast marks,
    # including white ones, regardless of the track's colour.
    h,w=im.shape[:2]
    base=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    coords=[];strong=[]
    for y in range(round(.567*h),round(.741*h),max(1,h//64)):
        row=base[y]
        split=np.flatnonzero(row>np.median(row)+26)
        if len(split)<4 or len(split)>.32*w:continue
        groups=[g for g in np.split(split,np.flatnonzero(np.diff(split)>.013*w)+1)if 1<len(g)<w*.124]
        if len(groups)<2 or len(groups)>4:continue
        left=float(groups[0].mean());right=float(groups[-1].mean())
        if (right-left)<w*.157:continue
        if len(groups)>2:
            inner=(groups[1][0]+groups[-2][-1])/2
            if abs(inner-(right+left)/2)>.127*(right-left):continue
        coords.append((y/h,(right+left)*.5/w,(right-left)/w))
        if len(groups)>2:strong.append(coords[-1])
    # A missing border can leave only the centre line and the opposite border.
    # Do not mix that half width into a full-width corridor fit.
    if len(strong)>=4:coords=strong
    if len(coords)<4:return
    p=np.array(coords)
    # Hypothesise the longest consistent stretch with both road edges visible.
    u=(p[:,0]-.63)
    a=np.stack([np.ones_like(u),u],1)
    keep=np.ones(len(u),bool)
    for _ in range(3):
        if keep.sum()<4 or np.ptp(u[keep])<.04:return
        coeff=np.linalg.lstsq(a[keep],p[keep,1:],rcond=None)[0]
        residual=np.abs(a@coeff-p[:,1:]).max(1)
        if residual[keep].max()<.026:break
        keep[np.argmax(residual*keep)]=False
    (c,b),(slope,spread)=coeff
    if residual[keep].max()>.046:return
    if not (1<spread<6.2 and .19<b<.88 and abs(slope)<4.3):return
    horizon=.63-b/spread
    if abs(horizon-.5)>.19:return
    return dict(offset=round(float((c-.5)/(.5*b)),5),heading=round(float(slope/spread*2),5),
                horizon=round(float(horizon),4),support=int(keep.sum()))

class Road:
    def __init__(self,info,mode='early'):
        self.keys=bindings(info)
        self.mode=mode
        self.bad=0
        self.prev=None;self.v=0.
        self.recent=[]
    def step(self,obs):
        if not self.keys:return
        im=cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_REDUCED_COLOR_4)
        p=corridor(im)
        left,right,move=self.keys
        keys=[move]
        info=dict(skill='throttle',road=p)
        if not p:
            self.bad+=1
            if self.bad>9:return
        else:
            self.bad=0
            offset=p['offset']*.62+.38*p['heading']
            if self.prev:
                dt=max(.2,(obs.frame-self.prev[0])/20)
                raw=(offset-self.prev[1])/dt
                self.v=.64*self.v+.36*raw if abs(raw)<1.4 else 0.
            self.prev=obs.frame,offset
            gap=offset+self.v*dict(simple=0.,early=1.75,long=3.2).get(self.mode,1.0)
            if abs(gap)>.09:keys.append(right if gap>0 else left)
            info.update(delta=round(self.v,3),gap=round(gap,3))
        return Action('sequence',dict(steps=[dict(keys=keys,buttons=[],duration_ms=200)]),meta=info)

def attach(base):
    class Steering(base):
        def reset_game(self):
            self._corner=None
            return super().reset_game()
        def step(self,obs,tools):
            try:
                if getattr(self,'_corner',None) is None:
                    self._corner=Road(obs.info,'long')
                if self._corner:
                    move=self._corner.step(obs)
                    if move is not None and self._corner.prev is not None:return move
                    if not self._corner.keys or self._corner.bad>9:self._corner=False
            except (cv2.error,ValueError,TypeError,KeyError,ArithmeticError,AttributeError):
                self._corner=False
            return super().step(obs,tools)
    return Steering
