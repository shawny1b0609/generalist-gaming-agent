"""Rank simultaneous key states after comparing their consequences.
All distances use the short side of the view. Positive y is down.
This module does not depend on a renderer, a game identity or its score.
"""
import torch
from torch import nn
from .steering_core import advance,key_options,nearest,encode

def project(pos,span,body,vel,prior,p,goal,radius,objects,speed,radii,mask,keys):
    # All directions face the same test. Horizontal, vertical and diagonal
    # decisions are compared to releasing all keys at the next boundary.
    origin=pos[:,None,:];edge=span[:,None,:]
    old=vel[:,None,:];law=p[:,None,:]
    rho,gain,lag,cap,diag,brake=law.split(1,-1)
    cmd=keys[None,:,:].expand(origin.shape[0],-1,-1)
    v=advance(law,old,prior[:,None,:],cmd)
    nxt=origin+v
    gap=goal[:,None,:]-nxt
    initial=goal[:,None,:]-origin
    reach=body[:,None,:]+radius[:,None,:]
    d1=gap.norm(dim=-1,keepdim=True)
    d0=initial.norm(dim=-1,keepdim=True)
    crossing=nearest(initial,-v).sqrt()
    coast=rho*v+gain*lag*cmd
    drag=(1-rho).clamp(.001,.998)
    steps=torch.log1p(drag*coast.abs()/gain)/(-torch.log(1.-drag))
    drift=coast*(.54*steps+.5).clamp(0.,8.)*(1.-.85*brake)
    miss=(gap-drift).norm(dim=-1,keepdim=True)
    # This part is identical to the existing one-step teacher.
    contact=crossing<reach
    distance=.28*d1+.72*miss-.15*contact
    delta=objects[:,None,:,:]-origin[:,:,None,:]
    rel=speed[:,None,:,:]-v[:,:,None,:]
    r=body[:,None,None,:]+radii[:,None,:,:]
    close=nearest(delta,rel*2.25).sqrt()-r
    hit=nearest(delta,rel).sqrt()-r
    active=mask[:,None,:,:]
    risk=((-close.clamp_min(-.012)/.018).exp()*.085+.35*(-hit.clamp_min(-.012)/.012).exp())*active
    cost=distance+risk.sum(2)
    best=cost.amin(1,True)
    # Retain these logits even when the learned residual is close to zero.
    bias=(best-cost)/(gain*.70+.0018)
    # A second forecast explicitly considers continued acceleration.
    v2=advance(law,v,cmd,cmd)
    v3=advance(law,v2,cmd,cmd)
    pos3=nxt+v2+v3
    gain2=gain.clamp_min(.001)
    turn=v2+v3
    d3=(goal[:,None,:]-pos3).norm(dim=-1,keepdim=True)
    wall=torch.minimum(nxt,edge-nxt).amin(-1,True)-body[:,None,:]
    wall3=torch.minimum(pos3,edge-pos3).amin(-1,True)-body[:,None,:]
    leg=delta+rel
    u=2*speed[:,None,:,:]-turn[:,:,None,:]
    late=nearest(leg,u).sqrt()-r
    t2=(-(leg*u).sum(-1,True)/(u.square().sum(-1,True)+1.e-9)).clamp(0.,1.)
    near=leg+t2*u
    box=near.abs().amax(-1,True)-1.14*r
    end=leg.norm(dim=-1,keepdim=True)-r
    def tight(x):return torch.where(active,x,.45).amin(2)
    danger=tight(close)
    # Rotation-relevant features retain separate axes as walls, gravity,
    # and admissible keys may have different behavior on each axis.
    step=(v-old)/gain2
    def regret(x):return (x-x.amin(1,True))/gain2
    def improvement(x):return (x-x.amax(1,True))/gain2
    candidates=torch.cat((
        cmd,                                      # 0:2
        step,v*25.,                               # 2:6
        gap*3.,(gap-drift)*3.,                    # 6:10
        (d1-d0)/gain2,(d3-d0)/(gain2*4.),         # 10:12
        regret(d1),regret(miss),regret(d3)*.25,   # 12:15
        crossing/(reach+.002),contact.float(),     # 15:17
        wall*16.,wall3*16.,                       # 17:19
        tight(hit)*32.,danger*32.,tight(end)*32., # 19:22
        tight(late)*32.,tight(box)*32.,           # 22:24
        improvement(tight(hit)),improvement(danger),
        improvement(tight(late))*.35,improvement(tight(box))*.35,
        risk.sum(2)*6.,regret(distance),
        bias,bias.clamp_min(-15.)*.24),-1)
    # Retain the prior separately from the learned feature clipping.
    z=candidates.clamp(-5.,5.)
    return torch.cat([z,bias.clamp(-24.,0.)],-1)

def build(pos,span,body,vel,prior,p,goal,radius,objects,speed,radii,mask,keys):
    fields=pos,span,body,vel,prior,p,goal,radius,objects,speed,radii,mask
    x=encode(*fields)[0]
    chosen=project(*fields,keys)
    return x,chosen

class Ranker(nn.Module):
    """One score function for every legal key combination. The critic sees
    additional training context, which is never used to form an action."""
    def __init__(self,width=128,scale=2.5,prior=1.):
        super().__init__()
        self.width=width
        self.scale=float(scale)
        self.prior=float(prior)
        m=width//2
        self.root=nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,m),nn.SiLU())
        self.proposal=nn.Sequential(nn.Linear(32,m),nn.SiLU(),nn.Linear(m,m),nn.SiLU())
        self.combine=nn.Sequential(nn.Linear(m*3,width),nn.SiLU(),nn.Linear(width,m),nn.SiLU())
        self.gate=nn.Linear(m,1)
        self.value=nn.Sequential(nn.Linear(width+16,width),nn.SiLU(),nn.Linear(width,m),nn.SiLU(),nn.Linear(m,1))
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()
    def scores(self,scene,candidates):
        root=self.root(scene)
        z=self.proposal(candidates[:,:,:32])
        agg=z.amax(1)
        common=torch.cat([root,agg],-1)
        value=self.combine(torch.cat([z,common[:,None,:].expand(-1,z.shape[1],-1)],-1))
        adjustment=self.gate(value).squeeze(-1).float()
        logits=candidates[:,:,32]*self.prior+self.scale*torch.tanh(adjustment)
        return logits,common
    def forward(self,scene,candidates,teacher):
        scores,common=self.scores(scene,candidates)
        # A separate value function can condition the baseline on streak and
        # remaining time. No gradient from the hidden variables drives perception.
        val=self.value(torch.cat([common.detach().float(),teacher],-1))
        return scores,val.float()

def restore(path):
    s=torch.load(path,map_location='cpu',weights_only=True)
    net=Ranker(s['width'],s['scale'],s['prior'])
    net.load_state_dict(s['weights'])
    return net.eval()
