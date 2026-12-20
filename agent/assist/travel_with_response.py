"""Same legal movements and cost as Travel. Replace just the motion model."""
from .piece_policy import Travel
from .move_legal import directions
from .piece_motion import norm
from .control_law import integrate
import numpy as np

class WithResponse(Travel):
    def grade(self,state):
        if 'physical_params' not in state:return super().grade(state)
        pos=state['avatar']
        target=state['target']
        params=state['physical_params']
        inertia=params[0]
        velocity=state['committed']
        control=state['current']
        q=pos[None,:2]+velocity
        loss=np.zeros(len(self.paths))
        threats=state['threats']
        future=state['flow']
        for k in range(4):
            action=self.moves[:,min(k,2)]
            velocity=integrate(params,velocity,control,action)
            control=action
            q=q+velocity
            if target is not None:
                gap=norm(q-target[:2])
                loss+=gap*(.18+.046*k)
                loss-=np.exp(-gap/(target[2]+.65*pos[2]+.007))*.029
            else:loss+=norm(q-state['range']*.5)*.012
            wall=np.maximum(0.,pos[2]-np.minimum(q,state['range']-q).min(-1))
            loss+=wall*.13
            if len(threats):
                delta=q[:,None,:]-threats[None,:,:2]-future[None,:,:]*(k+2.)
                margin=norm(delta)-threats[:,2][None,:]-pos[2]
                danger=np.exp(-np.maximum(-.015,margin)/(.024+.002*k))
                loss+=danger.sum(-1)*(.29*.74**k)
        if target is not None and inertia>.52:
            worst=velocity*min(inertia/max(.002,1.-inertia),3.)
            loss+=norm(q+worst*.5-target[:2])*.22
        loss+=norm(self.moves[:,0]-state['current'])*.001
        retry=state.get('retry')
        if retry is not None:loss+=retry.bias(state,self.paths[:,0])
        index=int(np.argmin(loss))
        self.note=dict(cost=round(float(loss[index]),3),params=params.round(5).tolist())
        chosen=int(self.paths[index,0])
        if retry is not None:
            retry.record(state,state['frame'],chosen)
            self.note.update(**retry.note())
        return chosen

def install(agent,method,model):
    from .pickup_state import Cargo
    from .control_law import LearnKeys
    from .retry_lesson import Returns
    undo=method.startswith('recall')
    if undo:method=method[6:]
    class Controlled(Cargo):
        def __init__(self,book,roles):
            super().__init__(book,roles)
            self.law=LearnKeys(model)
            self.retry=Returns()if undo else None
        def view(self,obs):
            q=super().view(obs)
            if q is None:return
            ans=self.law.update(obs,q,method)
            if self.retry is not None:
                self.retry.observe(ans,obs.frame)
                ans.update(retry=self.retry,frame=int(obs.frame))
            return ans
    agent.view=Controlled(agent.book,agent.view.roles)
    agent.policy=WithResponse(agent.book,method)
