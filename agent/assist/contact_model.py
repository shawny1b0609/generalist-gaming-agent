"""Predict whether each available movement leaves time to react to incoming units.
The same layers run independently on each movement and each hazard. Pooling
removes dependence on object order. Inputs are in fractions of the play area.
"""
import torch
from torch import nn
from torch.nn import functional as F

def endpoints(states,actions,times):
    p=states[:,None,None,0:2]
    r=states[:,None,None,2:4]
    v=states[:,None,None,4:6]
    held=states[:,None,None,6:8]
    def bounds(q):return q.maximum(r).minimum(1.-r)
    start=bounds(p+held*v)
    shift=actions[None,:,None].sign()*torch.minimum((times[None,None,:,None]-1).clamp(0.,1.),actions[None,:,None].abs())
    return bounds(start+shift*v)

class Survival(nn.Module):
    def __init__(self,actions,width=48):
        super().__init__()
        self.width=width
        self.register_buffer('actions',torch.as_tensor(actions,dtype=torch.float32))
        self.register_buffer('times',torch.tensor([1.25,1.5,1.75,2.,2.5,3.,4.]))
        self.register_buffer('intervals',torch.tensor([5,6,7,8,10,12,14,16]))
        self.pair=nn.Sequential(nn.Linear(7*3+7,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.vote=nn.Sequential(nn.Linear(2*width+10,width*2),nn.SiLU(),nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,8))

    def forward(self,states,scene):
        b,n,_=scene.shape
        k=len(self.actions)
        path=endpoints(states,self.actions,self.times)
        unit=scene[:,:,None,:2]+self.times[None,None,:,None]*scene[:,:,None,4:6]
        radius=states[:,None,2:4]+scene[:,:,2:4]
        d=(unit[:,None]-path[:,:,None])/radius[:,None,:,None].clamp_min(.009)
        # Direction and distance to contact for each phase. Late phases are
        # observations of where the other unit will go if we stop after this action.
        contact=(d.abs().amax(-1)-1.).unsqueeze(-1)
        proximity=torch.cat((d,contact),-1)
        info=torch.cat((radius,scene[:,:,4:7],states[:,None,4:6].expand(b,n,-1)),2)
        features=torch.cat((proximity.clamp(-5.,5.).flatten(3),info[:,None].expand(b,k,n,7)),3)
        layer=self.pair(features)
        active=scene[:,None,:,6:7]>0.
        score=layer.masked_fill(~active,0.)
        danger=score.amax(2)
        crowd=score.sum(2)*.25
        describe=torch.cat((states[:,None,:].expand(b,k,8),self.actions[None].expand(b,k,2)),2)
        pred=self.vote(torch.cat((danger,crowd,describe),-1))
        return pred.float()

def objectives(net,state,scene):
    logit=net(state,scene)
    return logit.sigmoid().mean(-1)

def loss(net,pred,label):
    real=(label[:,:,None]>=net.intervals).float()
    legal=label>=0
    bce=F.binary_cross_entropy_with_logits(pred,real,reduction='none').mean(-1)
    calibration=(bce*legal).sum()/legal.sum().clamp_min(1)
    oracle=(label.float()/1.35).masked_fill(~legal,-1.e4).softmax(-1)
    judge=pred.sigmoid().mean(-1)*9.
    preference=-(oracle*judge.masked_fill(~legal,-1.e4).log_softmax(-1)).sum(-1).mean()
    return calibration+.16*preference,calibration,preference

def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    net=Survival(data['model']['actions'],data['width'])
    net.load_state_dict(data['model'])
    return net.eval()
