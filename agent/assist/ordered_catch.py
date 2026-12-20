"""Intercept at a measured choice of positions. Directions come from the brief,
target polarity from the displayed instructions and motion from foreground pixels.
"""
from .choice_alignment import sample,regions,ordered,isolate,pulse,view
import numpy as np,cv2,re
from gga.protocol import Action

def offer(info):
    keys=ordered(info)
    goal=info['description'].casefold()
    if keys and re.search(r'\b(catch|grab|collect|intercept)\b',goal):return keys

def signs(lines):
    words=' '.join(r['text'].casefold()for r in lines if r['conf']>=.75)
    return bool(re.search(r'\b(?:dodge|avoid|evade|skip)\s+(?:the\s+)?(?:dark|black)\b',words)
        or re.search(r'\b(?:dark|black)\b[^.!?]{0,35}\b(?:dodge|evade|avoid)\b',words))

def centers(refs,im):
    v=[]
    for q in refs:
        a=im[q['ys'],q['xs']].astype(np.int16)
        b=q['feature'].astype(np.int16)
        v.append(round(float(np.mean(np.max(np.abs(a-b),axis=-1)<34)),3))
    return v

def targets(pic,positions,background,style):
    h,w=pic.shape[:2];mid=positions[1]
    space=(positions[2]['x']-positions[0]['x'])/2
    scale=float(np.median([r['h']for r in positions]))
    # Assumes contact takes place in roughly the same band as the player.
    left=max(0,round(mid['x']-1.64*space))
    right=min(w,round(mid['x']+1.64*space))
    top=max(0,round(mid['y']-.78*scale))
    bottom=min(h,round(mid['y']+.52*scale))
    f=pic[top:bottom,left:right]
    ref=background[top:bottom,left:right]
    val=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    delta=val.astype(np.int16)-cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
    # The opening explicitly distinguishes a dark hazard. Suppress stationary
    # scenery. Preserve bright objects that are visible throughout calibration.
    light=((val>184)&(delta>35))|(val>231)
    if style=='relative':
        light=(((delta>42)&(val>157))|(val>226))
    dark=(val<56)&((delta<-42)|(cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)>75))
    found=[]
    for effect,mask in ((1,light),(-1,dark)):
        keep=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
        cnt,components,stats,average=cv2.connectedComponentsWithStats(keep)
        for i in range(1,cnt):
            x,y,a,b,n=map(int,stats[i]);kx,ky=map(float,average[i])
            if n<scale*scale*.023 or max(a,b)<.19*scale or min(a,b)<.09*scale:continue
            if a>space*1.9 or b>scale*1.35:continue
            lateral=(left+kx-mid['x'])/space
            if abs(lateral)>1.49:continue
            chord=a/scale
            # A lateral approach expands away from the vanishing point. The space
            # between lane centres is measured where inputs take effect.
            limit=.23 if style=='early' else .31
            idx=1+int(np.sign(lateral)) if abs(lateral)>limit else 1
            if effect<0 and n<.052*scale*scale:continue
            found.append(dict(i=idx,polarity=effect,offset=round(lateral,3),x=round(left+kx),
                              y=round(top+ky),w=a,h=b,n=n))
    return sorted(found,key=lambda x:-x['n'])

class Intercept:
    def __init__(self,keys,style='plain'):
        self.keys=keys;self.style=style
        self.setup=[0,1,2,1,0,2,0,1,2,0,2,1]
        self.i=0;self.chosen=None;self.stamp=-1
        self.history={};self.samples=[];self.layout=None
        self.anchor=None;self.zero=0;self.prev_failed=False
    def pick(self,index,obs,meta):
        self.chosen=index;self.stamp=obs.frame
        return pulse(self.keys[index],meta)
    def decide(self,obs):
        if self.layout is None and self.prev_failed:return
        frame=view(obs.image)
        if not self.layout:
            if self.chosen is not None:
                if obs.frame-self.stamp<12:return Action('skip',{},meta=dict(skill='align_wait'))
                sample(frame,self.chosen,self.history);self.samples.append(frame)
                self.layout=regions(self.history)
            if not self.layout:
                if self.i>=len(self.setup):
                    self.prev_failed=True
                    return
                choice=self.setup[self.i];self.i+=1
                return self.pick(choice,obs,dict(skill='align',option=choice))
            # Static background estimate assembled before decisions begin.
            self.anchor=np.median(np.asarray(self.samples),axis=0).astype('uint8')
            self.samples.clear();self.history.clear()
        status=centers(self.layout,frame)
        signal=float(max(status))
        self.zero=self.zero+1 if signal<.16 else 0
        if self.zero>=3:return
        objects=targets(frame,self.layout,self.anchor,self.style)
        threats={v['i']for v in objects if v['polarity']<0}
        objective=next((v for v in objects if v['polarity']>0 and v['i']not in threats),None)
        if objective:idx=objective['i']
        else:idx=next((k for k in (self.chosen,1,0,2)if k not in threats),self.chosen)
        active=int(np.argmax(status))if signal>.4 else None
        meta=dict(skill='intercept',choose=idx,confidence=status,
            seen=active,targets=objects[:5],edge=isolate(self.layout)if self.stamp<obs.frame and self.i else [])
        self.i=0
        if active==idx and idx==self.chosen:return Action('skip',{},meta=meta)
        return self.pick(idx,obs,meta)
