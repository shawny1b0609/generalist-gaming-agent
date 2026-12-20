"""Stationary camera role assignment and one-step control calibration.
An object prototype belongs to this episode only. The decision program receives
relative geometry and velocities, never the original palette or role indices.
"""
import numpy as np
from .piece_groups import desc,sense

def norm(d):return np.linalg.norm(d,axis=-1)
def identify(f,roles,unit,prev=None,step=0,motion=None):
    ret={}
    if not len(f):return ret
    z=desc(f)
    for key,r in roles.items():
        center=np.asarray(r['prototype'])
        delta=z-center[None,:]
        cost=norm(delta[:,:3])+norm(delta[:,3:])*.69
        if 'instance'in r and key in ('self','drop'):
            from .object_identity import rank
            points=f.copy()
            points[:,:2]/=unit
            cost=rank(points,z,r,prev if key=='self' else None,step,motion)
        ids=np.flatnonzero(cost<1.58)
        if not len(ids):continue
        ids=ids[np.argsort(cost[ids])]
        if key in ('self','drop'):ids=ids[:1]
        sizes=norm(f[ids,2:4])*.31
        ret[key]=np.c_[f[ids,:2]/unit,sizes/unit,cost[ids]]
    return ret

class Inertia:
    """Fit the effect of a key after accounting for the movement already under way.
    Both axes supply evidence about whether the avatar coasts or stops.
    """
    def __init__(self):
        self.xtx=np.diag([.0011,1.15])
        self.xty=self.xtx@np.array([.32,.021])
        self.params=np.array([.32,.021])
        self.speed=np.zeros(2)
        self.valid=False
        self.n=0
    def update(self,previous_action,instant,dt):
        if dt!=4 or norm(instant)>.21:
            self.speed=np.zeros(2)
            self.valid=False
            return
        if self.valid and (norm(instant)>.002 or norm(previous_action)==0):
            X=np.stack([self.speed,previous_action],1)
            # A reset, map wrap or screen shake is a poor local dynamics label.
            if norm(instant-np.sum(X*self.params,axis=1))<.085 or self.n<4:
                self.xtx=self.xtx*.974+np.sum(X[:,:,None]*X[:,None,:],axis=0)
                self.xty=self.xty*.974+np.sum(X*instant[:,None],axis=0)
                # Closed form for the two coefficients avoids invoking a second
                # threaded BLAS runtime in the Windows CPU-only policy process.
                (a,b),(_,c)=self.xtx
                y,w=self.xty
                det=max(1.e-12,a*c-b*b)
                inertia,effect=(c*y-b*w)/det,(a*w-b*y)/det
                self.params=np.clip([inertia,effect],[0.,.005],[.93,.109])
                self.n+=1
        self.speed=instant
        self.valid=True
    def base(self,current):
        p,g=self.params
        return self.speed*p+current*g

def pair_hazards(new,old,dt):
    if not len(new):return np.empty((0,2))
    if not len(old)or not 0<dt<=12:return np.zeros((len(new),2))
    delta=new[:,None,:2]-old[None,:,:2]
    dist=norm(delta)
    a=np.arange(len(new))
    b=dist.argmin(1)
    match=(dist[a,b]<.18*dt/4)&(dist.argmin(0)[b]==a)
    return 4/dt*delta[a,b]*match[:,None]

def physical(obs,book):
    order=book.active['direction']
    keys=(obs.held or {}).get('keys',[])
    return np.array([(order[1]in keys)-(order[0]in keys),(order[2]in keys)-(order[3]in keys)],float)

class Relation:
    def __init__(self,book,roles):
        self.book=book
        self.roles=roles
        self.last=-1
        self.prev=None
        self.prekey=np.zeros(2)
        self.motion=Inertia()
        self.hazards=np.empty((0,4))
        self.carry=False
        self.old_goal=None
        self.last_switch=-100
        self.home=None
    def view(self,obs):
        f,r,b,flat=sense(obs.image)
        unit=min(b[2:4])
        objects=identify(f,self.roles,unit,self.prev,obs.frame-self.last,self.motion.speed)
        if getattr(self,'recover',None) is not None:
            objects=self.recover.repair(obs.image,b,objects,unit)
        current=physical(obs,self.book)
        dt=obs.frame-self.last
        avoid=objects.get('avoid',np.empty((0,4)))[:32]
        moving=pair_hazards(avoid,self.hazards,dt)
        self.hazards=avoid
        self.last=obs.frame
        if 'self'not in objects:
            self.prev=None
            return None
        me=objects['self'][0]
        if self.prev is not None:
            self.motion.update(self.prekey,me[:2]-self.prev[:2],dt)
        self.prekey=current
        self.prev=me
        dest=None
        role='none'
        if 'drop' in objects:self.home=objects['drop'][0]
        near=None
        if 'collect'in objects:
            choices=objects['collect']
            merit=norm(choices[:,:2]-me[:2])+.21*choices[:,3]
            near=choices[int(merit.argmin())]
        # A pickup may vanish or be replaced elsewhere. Change objectives once,
        # and only on an observed contact followed by a changed pickup.
        if self.home is not None and obs.frame-self.last_switch>10:
            if self.carry and norm(self.home[:2]-me[:2])<me[2]+self.home[2]+.011:
                self.carry=False
                self.last_switch=obs.frame
            elif not self.carry and self.old_goal is not None:
                close=norm(self.old_goal[:2]-me[:2])<self.old_goal[2]+me[2]+max(.018,norm(self.motion.speed))
                gone=near is None or norm(near[:2]-self.old_goal[:2])>.065
                if close and gone:
                    self.carry=True
                    self.last_switch=obs.frame
        self.old_goal=near
        if self.carry:
            dest=self.home
            role='deliver'
        elif near is not None:dest=near;role='collect'
        elif self.home is not None:dest=self.home;role='drop'
        return dict(avatar=me[:3],target=dest[:3]if dest is not None else None,role=role,
            threats=avoid[:,:3],flow=moving,range=b[2:4]/unit,current=current,
            committed=self.motion.base(current),response=self.motion.params.copy(),
            weapon=objects.get('attack',np.empty((0,4)))[:,:3],unit=unit,box=b)
