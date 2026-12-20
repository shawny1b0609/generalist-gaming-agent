"""A reusable movement reader for an explicitly one-axis avoidance task.
Obtain the avatar, step length and repeated moving pattern during play.
Only accept motion that follows opposite actual inputs. Abort on ambiguity.
No fixed coordinates, image examples, seeds, or previous games required.
"""
import cv2,numpy as np,re
from .control_trace import committed,controls
from .first_response import bursts,gray
from .moving_family import match,centers,at_body,learn
from .surface_units import play_area
from .evasion_moves import coast,rank

def directions(info):
    desc=info.get('description','').lower()
    text=info.get('controls','').lower()
    if not re.search(r'\b(dodge|avoid|evade|sidestep|steer clear)\b',desc):return
    if re.search(r'\b(collect|pick up|catch|grab|deliver|hit|shoot|return|attack|save|destroy|jump|fire)\b',text+' '+desc):return
    if not re.search(r'\b(move|slide|steer|go|left|right)\b',text):return
    if 'arrow' in text:
        x=all(v in text for v in ('left','right'))
        y=all(v in text for v in ('up','down'))
        if x==y:return
        return dict(direction=['ArrowLeft','ArrowRight','ArrowDown','ArrowUp'],axis=int(y))
    for i,keys in enumerate(('ad','ws')):
        if all(re.search(r'\b'+k+r'\b',text) for k in keys) and not any(re.search(r'\b'+k+r'\b',text) for k in ('ad'if i else'ws')):
            return dict(direction=['a','d','s','w'],axis=i)

def pulse(program,frame,layout):
    u=[]
    for k in range(frame,frame+4):
        keys=next((row['keys'] for row in program if row['start_frame']<=k<row['end_frame']),[])
        u.append(controls(layout,keys))
    u=np.array(u)
    n=int(np.sum(np.abs(u).sum(1)>0))
    if 0<n<4 and np.abs(u[0]).sum()==1 and np.all(u[:n]==u[0])and not u[n:].any():
        return u[0],n

def keys(way,layout):
    return [layout['direction'][j]for j,x in enumerate((-way[0],way[0],way[1],-way[1]))if x>0]
def send(way,layout,meta):
    down=keys(way,layout)
    if not down:return 'skip',{},meta
    t=round(float(np.abs(way).max())*4)
    return 'sequence',dict(steps=[dict(keys=down,buttons=[],duration_frames=t),
        dict(keys=[],buttons=[],duration_frames=0)]),meta

class Lane:
    def __init__(self,layout,net=None,interval=1,decide=None):
        self.layout=layout
        self.axis=layout['axis']
        self.net=net
        self.decide=decide
        self.interval=interval
        from .seen_traffic import Traffic
        self.T=Traffic()
        self.attempts=self.lost=self.picks=0
        self.proof=[]
        self.me=self.obstacle=self.field=self.last=None
        self.ready=False
        self.disabled=False
    def establish(self,f,old,mid,now,command):
        key,n=command
        j=self.axis
        edge=bursts(*[gray(q,now.shape[1])for q in (old,mid,now)],key,n)
        if any(edge.get('camera',[])):return
        dims=np.array(now.shape[1::-1],np.float32)
        for q in edge['values'][:3]:
            delta=np.array(q['shift'])
            if q['n']<4 or abs(delta[1-j])>max(1.7,.26*abs(delta[j])) or delta[j]*key[j]<1.5:continue
            xy=q['xy']*dims;size=q['size']*dims
            rate=abs(delta[j])*4/n
            if rate>dims[j]*.32:continue
            for previous in self.proof[::-1]:
                before,u,p,so,t=previous
                if f-before>20 or u*key[j]>0 or abs(rate-t)>.22*t:continue
                if np.linalg.norm(xy-p-delta)>max(7.,.48*min(max(so),max(size))):continue
                result=at_body(now,xy,size)
                if result is None:continue
                bounds,pattern=result
                if np.min(bounds[2:4])<.37*min(size)or np.max(bounds[2:4])>1.75*max(size):continue
                if len(match(now,pattern,.71))!=1:continue
                self.me=pattern
                self.r=bounds[2:4].copy()/2
                self.pace=np.zeros(2,np.float32)
                self.pace[j]=round((rate+t)*4)/8
                return
            self.proof.append((f,key[j],xy,size,rate))
            break
    def recognize(self,old,now):
        opts=learn(old,now,11)
        for z in opts:
            pattern=z['template']
            size=np.array(pattern.shape[1::-1],np.float32)
            if min(size)/max(size)<.49 or z['count']<3:continue
            if len(centers(now,pattern,.71))<3:continue
            self.obstacle=pattern
            self.b=size*.5
            self.gate=max(4.,min(max(size)*1.5,max(z['speed']*.52,min(size)*.58)))
            return
    def step(self,obs):
        if self.disabled:return
        f=obs.frame
        cache={}
        def crop(t):
            if t not in cache:
                b=provided.get(t)
                if b is None:return
                x=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                if self.field is None:
                    self.field=play_area(x)
                l,top,r,bot=self.field
                cache[t]=x[top:bot,l:r]
            return cache[t]
        provided={int(round(t*obs.info['fps'])):b for t,b in obs.frames}
        now=crop(f)
        if now is None:return
        if not self.ready:
            if self.last is not None:
                prev,old,program=self.last
                if prev+4==f and old.shape==now.shape:
                    trial=pulse(program,prev,self.layout)
                    if trial is not None and self.me is None:
                        mid=crop(prev+trial[1])
                        if mid is not None:self.establish(f,old,mid,now,trial)
                    if self.obstacle is None and (self.attempts<3 or self.attempts%4==0):
                        self.recognize(old,now)
            self.last=(f,now.copy(),obs.program or [])
            if self.me is None or self.obstacle is None:
                if self.attempts>=24:
                    self.disabled=True;self.last=None
                    return
                u=np.zeros(2,np.float32)
                if self.me is None:u[self.axis]=(.5,-.5,0.,-.5,.5,0.)[self.attempts%6]
                self.attempts+=1
                return send(u,self.layout,dict(skill='find',trials=len(self.proof),moving=self.obstacle is not None,
                            body=self.me is not None,action=u.tolist()))
            self.ready=True;self.last=None
            self.lo=np.zeros(2,np.float32)
            self.hi=np.array(now.shape[1::-1],np.float32)
        for tick in sorted(provided):
            if tick<f-3 or (self.T.time is not None and tick<=self.T.time):continue
            if (f-tick)%self.interval:continue
            self.T.advance(tick,centers(crop(tick),self.obstacle,.72),self.gate)
        loc=match(now,self.me,.6,2)
        self.picks+=1
        if not len(loc)or (len(loc)>1 and loc[1,2]>.94*loc[0,2]):
            self.lost+=1
            if self.lost>16:self.disabled=True;return
            return 'skip',{},dict(skill='unseen',lost=self.lost)
        self.lost=0
        pos=loc[0,:2]
        active=committed(self.layout,obs.program,obs.held,f)
        proj=self.T.predict(8)
        args=(pos,self.r,self.pace,active,self.lo,self.hi,proj,np.broadcast_to(self.b,(proj.shape[1],2)))
        if self.decide is not None:way,log=self.decide(*args)
        elif self.net is not None:way,log=coast(self.net,*args)
        else:way,log=rank(*args)
        meta=dict(skill='dodge',body=pos.tolist(),size=(self.r*2).tolist(),obstacle=(self.b*2).tolist(),
                  gate=round(float(self.gate),2),pace=self.pace.tolist(),action=way.tolist(),pending=active.tolist(),
                  count=len(self.T.tracks),**log)
        return send(way,self.layout,meta)
