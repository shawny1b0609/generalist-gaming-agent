"""One reusable steering skill. The policy sees geometry in short-edge units.
+X right, +Y down. Prefix dimensions are samples. State is at the next
effective key interval. No field names, images, palettes, scores or IDs.
"""
import torch
from torch import nn

def key_options(dev):
    return torch.tensor([(x,y)for x in (-1.,0.,1.)for y in (-1.,0.,1.)],device=dev)

def advance(p,v,last,key):
    rho,gain,lag,cap,diagonal,brake=p.split(1,-1)
    act=key*(1.-diagonal*key.abs().amin(-1,True))
    old=last*(1.-diagonal*last.abs().amin(-1,True))
    v=v*rho*(1.-brake*(key==0.))+gain*(act*(1.-lag)+old*lag)
    return torch.minimum(cap,torch.maximum(-cap,v))

def nearest(delta,rel):
    t=(-(delta*rel).sum(-1,True)/(rel.square().sum(-1,True)+1.e-10)).clamp(0.,1.)
    return ((delta+t*rel)**2).sum(-1,True)

def encode(pos,span,body,v,last,p,goal,radius,objects,vel,radii,mask):
    """Construct body and per-hazard features, independent of hazard order."""
    rho,a,lag,cap,diag,brake=p.split(1,-1)
    drift=v*rho+a*lag*last*(1.-diag*last.abs().amin(-1,True))
    grip=(a*(1.-.50*lag)).clamp_min(.0015)
    # Residual under coasting, in units of control authority over the horizon.
    miss=goal-pos
    one=miss-drift
    three=miss-drift*(1.+rho+rho.square())
    six=three-(miss-three)*rho.pow(3)
    reach=radius+body
    az=torch.cat([v*24.,last,rho,a*50.,lag,cap*6.,diag*3.,brake,
        miss*4.,miss/(miss.norm(dim=-1,keepdim=True)+.002),
        one/(reach+grip),three/(reach+grip*5.),six/(reach+grip*14.),
        reach*20.,body*35.,v/(grip*3.),pos*6.,(span-pos)*6.,
        (pos+v*3.)*5.,(span-pos-v*3.)*5.],-1)
    dist=objects-pos[:,None,:]
    rel=vel-v[:,None,:]
    r=body[:,None,:]+radii
    t=(-(dist*rel).sum(-1,True)/(rel.square().sum(-1,True)+1.e-7)).clamp(0.,6.)
    close=dist+rel*t
    scale=1./(r+.008)
    hazard=torch.cat([dist*9.,vel*25.,rel*22.,r*16.,t*.33,
        close*scale,dist*scale,(dist+rel*2)*scale,close.norm(dim=-1,keepdim=True)*scale,
        dist.norm(dim=-1,keepdim=True)*scale],-1)
    return az.clamp(-4.,4.),hazard.clamp(-4.,4.),mask

class Steer(nn.Module):
    def __init__(self,width=192):
        super().__init__()
        self.width=width
        m=width//4
        self.context=nn.Sequential(nn.Linear(32,width),nn.SiLU())
        self.elements=nn.Sequential(nn.Linear(16,m),nn.SiLU(),nn.Linear(m,m),nn.SiLU())
        self.join=nn.Sequential(nn.Linear(width+2*m,width),nn.SiLU(),
                   nn.Linear(width,width),nn.SiLU())
        self.actor=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,9))
        self.critic=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,1))
        with torch.no_grad():
            self.actor[-1].weight.mul_(.1)
            self.actor[-1].bias.zero_()
    def forward(self,x,h,b):
        f=self.context(x)
        g=self.elements(h)
        g=g*b.to(g.dtype)
        pooled=torch.cat([f,g.amax(1),g.sum(1)*.3],-1)
        z=self.join(pooled)
        return self.actor(z).float(),self.critic(z).float()
def restore(path):
    r=torch.load(path,weights_only=True,map_location='cpu')
    p=Steer(int(r['width']))
    p.load_state_dict(r['weights'])
    return p.eval()
