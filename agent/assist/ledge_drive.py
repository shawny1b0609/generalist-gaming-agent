"""Give priority to the next viable landing. Time the horizontal move from the
distance of that landing and the measured response to recent movement.
"""
import numpy as np
from .ledge_view import locate

def scroll(previous,slabs,spacing):
    if previous is None:return 0.
    d=slabs[:,None,:]-previous[None,:,:]
    err=np.abs(d[:,:,0])+.5*abs(d[:,:,2])+.26*abs(d[:,:,1])
    i=err.argmin(1);y=d[np.arange(len(i)),i,1]
    m=(err.min(1)<.23*spacing)&(abs(y)<.91*spacing)
    return float(np.median(y[m])) if m.any()else 0.

def pick(s,me,height,motion,goal,mode):
    x,y,w,h=me
    gap=s['gap']
    pads=s['pads']
    centers=pads[:,0]+pads[:,2]/2
    dx=centers-x
    run=np.maximum(0,abs(dx)-pads[:,2]*.42)
    rise=y-pads[:,1]
    near=(abs(rise)<gap*.34)&(run<w*.42)
    if goal>0:
        # A descent means leaving a ledge without falling past the next one.
        # Wait near its centre until a lower support is in view.
        if y>s['h']*.68 and near.any():return int(np.argmin(np.where(near,abs(dx),1e6))),True
        cost=np.where((rise<-.3*gap)&(rise>-3.35*gap),.5*abs(rise)+.69*run,np.inf)
        if not np.isfinite(cost).any():return None,True
        return int(cost.argmin()),bool(near.any())
    # The upward goal is the highest reachable pad on the current arc.
    # As soon as the body falls, compare only landings in front of the feet.
    descending=motion>gap*.115 and mode!='near'
    cap=height if not descending else .17*gap
    progress=np.clip(rise,-2.6*gap,1.9*gap)
    penalty=np.maximum(0,rise-cap)*6.+np.maximum(0,-rise-2.3*gap)*.5
    cost=penalty+run*.71-progress*.67+.055*abs(dx)
    if mode=='near':
        cost=np.where((rise>gap*.27)&(rise<=2.5*gap),rise+.47*run,4.*gap+np.abs(rise))
    if near.any():
        cost+=np.where(near,gap,0.)
    return int(cost.argmin()),bool(near.any())

class Driver:
    def __init__(self,spec,mode):
        self.spec=spec
        self.mode=mode
        self.prev=None
        self.last=None
        self.lost=0
        self.keys=[]
        self.response=[]
        self.step=0
        self.spin=-1
        self.passive=not spec['jump']
        self.anchor=None
        self.goal=None
        self.age=0
        self.apex=0.
    def action(self,dx,amount,jump,**meta):
        if dx:self.spin=dx
        self.keys.append(dx*amount/4.)
        self.keys=self.keys[-3:]
        meta.update(sign=dx,frames=amount)
        return [(dx if i<amount else 0,int(jump and i<2))for i in range(4)],meta
    def choose(self,view,obs):
        self.step+=1
        s=locate(view,self.prev)
        if not s or 'me' not in s:
            self.lost+=1
            if self.lost>3:self.prev=self.last=self.goal=None
            # Keep steering briefly through visual occlusion.
            return self.action(self.spin,3 if self.lost<4 else 0,not self.passive,visible=False)
        me=s['me']
        x,y,w,h=me
        spacing=s['gap']
        dy=scroll(self.last,s['pads'],spacing)
        motion=0.
        if self.prev and not self.lost:
            px,py,_,_=self.prev
            motion=y-py-dy
            if len(self.keys)>=2 and abs(self.keys[-2])>=.5:
                sign=self.keys[-2]
                speed=(x-px)/sign
                if spacing*.045<speed<spacing*2.5:self.response=(self.response+[speed])[-13:]
        self.last=s['pads']
        self.prev=me
        self.lost=0
        way=self.spec['way']
        height=(2.15 if self.passive else 1.8)*spacing
        ix,ground=pick(s,me,height,motion,way,self.mode)
        speed=float(np.median(self.response)) if len(self.response)>=3 else spacing*(.72 if way>0 else .4)
        if ix is None:return self.action(0,0,not self.passive,visible=True,x=x,y=y)
        xx,yy,width,depth=map(float,s['pads'][ix])
        tx=xx+width*.5
        if way>0 and ground and yy>y+.3*spacing:
            # Pick the lip nearest the next support; align while falling.
            origin=min((abs(y-b)+max(0.,abs(x-a-c*.5)-c*.5),float(a),float(c))
                        for a,b,c,d in s['pads'])
            _,left,l=origin
            tx=left+l+w*.45 if tx>left+l*.5 else left-w*.45
        # The command selected one interval ago is already in flight.
        offset=tx-x
        travel=speed*self.keys[-1]if self.keys else 0.
        remaining=offset-travel
        amount=min(4,round(4*abs(remaining)/max(1.,speed)))
        hold=width*.17 if self.passive else width*.085
        if abs(remaining)<hold:amount=0
        if self.mode=='near':amount=4 if abs(offset)>hold else 0;remaining=offset
        sign=(1 if remaining>0 else -1)if amount else 0
        return self.action(sign,amount,not self.passive,visible=True,x=x,y=y,target=[round(tx),round(yy)],
                           speed=round(speed,1),platforms=len(s['pads']),flat=ground)
