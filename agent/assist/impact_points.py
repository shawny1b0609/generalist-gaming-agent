"""Aim at moving objects in the play area using a shared observation.

Infer the intended effect from the briefing and button contract. An area effect
values nearby targets together. A projectile prioritizes a threat approaching
a protected object. Inputs are screenshots and the agent's own control state.
"""
import re
import numpy as np
import cv2
from .aim_objects import scene_box
from .piece_language import term

def intent(book,info):
    if not book.pointer or not book.pointer_permission(1):return None
    if any(book.key_permission(k)for k in range(15)if k!=4):return None
    text=info['description'].lower()
    signals=info['controls'].lower()
    if re.search(r'\b(?:drag|golf|recoil|slingshot|place a|build|select a)\b',signals):return None
    # Require an action with a screen location, not just permission to click.
    if re.search(r'\brelease\b.{0,24}\b(?:explod\w*|detonat\w*|burst\w*|blast\w*)',signals) and 1 in book.held_buttons:
        effect='area'
    elif re.search(r'\b(?:shoot|fire|blast|hit)\b',signals) and re.search(r'\b(?:defen\w+|protec\w+|incoming|before they hit)\b',text+' '+signals):
        effect='intercept'
    else:return None
    hue=re.search(r'\b(?:kill|hit|shoot|destroy|explode|pop|blast)\s+(?:(?:at|all|the|any|only)\s+){0,3}(red|blue|yellow|cyan|green|purple|orange|pink|black|white)\b',text)
    return effect,hue[1]if hue else ''

def foreground(pic):
    image=cv2.imdecode(np.frombuffer(pic,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    x,y,w,h=scene_box(image)
    field=image[y:y+h,x:x+w]
    sample=field[::5,::5].reshape(-1,3)
    bg=np.median(sample,axis=0)
    diff=cv2.absdiff(field,tuple(map(float,bg))+(0,))
    power=np.maximum.reduce(cv2.split(diff))
    cutoff=np.clip(np.percentile(power[::4,::4],98.1)*.45,46.,86.)
    binary=np.uint8(power>cutoff)
    # A busy natural scene is unsuitable for a sprite tracking operation.
    if binary[::3,::3].mean()>.32:return None
    unit=min(h,w)
    count,idx,boxes,center=cv2.connectedComponentsWithStats(binary)
    l,t,a,b,size=boxes[1:].T
    side=np.sqrt(a*b)
    ratio=np.minimum(a,b)/np.maximum(a,b)
    density=size/(a*b)
    onscreen=(l>0)&(t>0)&(l+a<w)&(t+b<h)
    take=np.flatnonzero(onscreen & (side>=max(3,unit*.013)) & (side<unit*.45) & (density>.22) & (ratio>.4))
    if len(take)>180:take=take[np.argsort(-size[take])[:180]]
    rows=[]
    for k in take:
        zone=np.s_[t[k]:t[k]+b[k],l[k]:l[k]+a[k]]
        mask=np.uint8(idx[zone]==k+1)
        mean=cv2.mean(field[zone],mask=mask)[:3]
        rows.append([*center[k+1],a[k],b[k],*mean,size[k],ratio[k],density[k]])
    return np.array(rows,np.float32).reshape(-1,10),np.array([x,y,w,h,image.shape[1],image.shape[0]],np.float32)

def features(f,box,color):
    if not len(f):return None
    unit=min(box[2:4])
    size=np.sqrt(f[:,2]*f[:,3])
    ratio=f[:,8]
    mid=box[2:4]*.5
    # The largest compact central object provides a more accurate reference
    # than the centre of the entire browser, which can include broad margins.
    dist=np.linalg.norm(f[:,:2]-mid,axis=1)/unit
    anchor=size*ratio*np.maximum(0,1-2*dist)
    protected=f[anchor.argmax(),:2] if anchor.max()>.102*unit else mid
    accept=(size<=unit*.125)
    if color:accept&=np.array([color in term(q).split() for q in f])
    if not np.any(accept):return None
    subset=f[accept]
    size=size[accept]/unit
    # Repeat evidence is independent of hue, so recoloured members of the
    # same physical group can represent the same objective.
    detail=np.stack([np.log(size)/.25,subset[:,8]/.22,subset[:,9]/.21],1)
    repeat=np.exp(-.5*np.sum((detail[:,None]-detail[None])**2,-1)).sum(1)
    prominence=np.clip(size/.032,.1,1.)**2*subset[:,8]**2
    mass=np.sqrt(np.minimum(4,repeat))*prominence*subset[:,9]
    if color:mass=np.maximum(mass,.63)
    return subset,mass,protected

class Track:
    def __init__(self):
        self.before=None
    def move(self,frame,items,unit):
        velocity=np.zeros_like(items[:,:2])
        know=np.ones(len(items))
        if self.before is not None:
            last,old,prior,age=self.before
            dt=(frame-last)*.05
            if 0<dt<=.65:
                delta=items[:,None,:2]-old[None,:,:2]
                scale=(items[:,None,2:4]+old[None,:,2:4])*.5
                err=np.sum(((items[:,None,4:7]-old[None,:,4:7])/59.)**2,-1)
                err+=np.sum(((items[:,None,2:4]-old[None,:,2:4])/(scale*.42))**2,-1)
                dist=np.linalg.norm(delta-prior[None,:,:]*dt,axis=-1)
                err+=(dist/(.025*unit+unit*.23*dt))**2
                j=err.argmin(1)
                i=np.arange(len(items))
                good=(err[i,j]<4)&(i==err.argmin(0)[j])
                speed=delta[i,j]/dt
                ratio=np.where((age[j]<2)[:,None],1.,.7)
                velocity[good]=(speed*ratio+prior[j]*(1-ratio))[good]
                know[good]=age[j[good]]+1.
        self.before=(frame,items,velocity,know)
        return velocity,know

class Field:
    def __init__(self,setting,method='lead'):
        self.effect,self.color=setting
        self.method=method
        self.track=Track()
        self.current=None
    def aim(self,obs):
        res=foreground(obs.image)
        if res is None:return None
        f,box=res
        feats=features(f,box,self.color)
        if feats is None:return None
        item,salience,protected=feats
        unit=min(box[2:4])
        v,age=self.track.move(obs.frame,item,unit)
        loc=item[:,:2]
        speed=np.linalg.norm(v,axis=1)
        dist=np.linalg.norm(loc-protected,axis=1)
        projected=loc+v*.21 if self.method!='simple' else loc
        if self.effect=='intercept':
            approaching=(dist-np.linalg.norm(projected-protected,axis=1))/unit
            danger=np.clip(approaching/.03,-1,1)
            if self.method!='simple':
                salience*=np.where((age>2)&(speed<.01*unit),.08,1.)
                salience*=np.exp(danger*.46)
            weight=salience/(dist/unit+.21)
            k=weight.argmax()
            if weight[k]<.24:return None
            target=projected[k]
            count=1
        else:
            diff=projected[:,None]-projected[None,:]
            together=np.exp(-np.sum(diff*diff,2)/(2.*(unit*.096)**2))
            votes=together*salience[None,:]
            density=votes.sum(1)
            if self.current is not None:
                near=np.linalg.norm(projected-self.current,axis=1)
                density*=1.+.55*np.exp(-near/(unit*.16))
            k=density.argmax()
            if self.method=='simple':target=loc[k]
            else:target=np.average(projected,axis=0,weights=votes[k])
            count=int(np.sum(together[k]>.44))
        self.current=target.copy()
        field=np.clip(target,np.zeros(2),box[2:4]-1)
        xy=(field+box[:2])/box[4:6]
        return xy,dict(items=len(loc),near=count,track=int(age[k]),speed=round(float(speed[k]/unit),3))
