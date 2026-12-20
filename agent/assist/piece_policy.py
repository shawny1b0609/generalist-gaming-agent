"""Predict the consequences of permitted moves. Decisions use live geometry."""
import numpy as np
from itertools import product
from .move_legal import directions,KEY_ORDER,build,Action
from .piece_motion import Relation,norm

class Travel:
    def __init__(self,book,mode):
        self.mode=mode
        self.options=[i for i,k in enumerate(KEY_ORDER)if book.key_permission(k)]
        self.paths=np.array(list(product(self.options,repeat=3)))
        self.moves=directions[self.paths]
    def grade(self,state):
        pos=state['avatar']
        target=state['target']
        inertia,acceleration=state['response']
        velocity=state['committed']
        before=pos[:2]+velocity
        if self.mode=='short':
            if target is None:return 4
            gaps=norm(before+directions[self.options]*acceleration-target[:2])
            return self.options[int(gaps.argmin())]
        q=before[None,:]
        loss=np.zeros(len(self.paths))
        threats=state['threats']
        future=state['flow']
        speeds=[]
        for k in range(4):
            velocity=velocity*inertia+self.moves[:,min(k,2)]*acceleration
            q=q+velocity
            if target is not None:
                gap=norm(q-target[:2])
                loss+=gap*(.18+.046*k)
                loss-=np.exp(-gap/(target[2]+.65*pos[2]+.007))*.029
            else:
                loss+=norm(q-state['range']*.5)*.012
            wall=np.maximum(0.,pos[2]-np.minimum(q,state['range']-q).min(-1))
            loss+=wall*.13
            if len(threats):
                delta=q[:,None,:]-threats[None,:,:2]-future[None,:,:]*(k+2.)
                margin=norm(delta)-threats[:,2][None,:]-pos[2]
                danger=np.exp(-np.maximum(-.015,margin)/(.024+.002*k))
                loss+=danger.sum(-1)*(.29*.74**k)
        if target is not None and inertia>.52:
            worst=velocity*min(inertia/(1.-inertia),3.)
            loss+=norm(q+worst*.5-target[:2])*.22
        loss+=norm(self.moves[:,0]-state['current'])*.001
        return int(self.paths[np.argmin(loss),0])

class PiecePolicy:
    def __init__(self,book,roles,mode):
        self.policy=Travel(book,mode)
        self.view=Relation(book,roles)
        self.book=book
        self.mode=mode
    def step(self,obs):
        state=self.view.view(obs)
        if state is None:return None
        j=self.policy.grade(state)
        b=state['box']
        attack=state['weapon']
        at=None
        if self.book.pointer_permission(1)and len(attack):
            i=norm(attack[:,:2]-state['avatar'][:2]).argmin()
            at=(attack[i,:2]*state['unit']+b[:2])/b[4:]
        uv=np.tile(at if at is not None else [.5,.5],(2,1))
        command=build(self.book,obs.info,directions[j].astype(int).tolist(),uv,[at is not None,False])
        def show(pos):
            return np.rint(pos[:2]*state['unit']).astype(int).tolist()if pos is not None else None
        meta=dict(skill='role_control',mode=self.mode,key=j,body=show(state['avatar']),goal=show(state['target']),
                  job=state['role'],avoid=len(state['threats']),response=np.round(state['response'],4).tolist())
        return Action('sequence',command,meta=meta)
