"""Game-independent, overlapping descriptions of what the controls are for.
No filename, game name, publisher or genre is an inference feature.
"""
import torch
from torch import nn
from torch.nn import functional as F
# Continuous targets. A title can combine any subset of the demands.
MEANINGS=('free_motion','one_axis','steer_or_turn','jump','grid_step','follow_pointer',
    'attack','fixed_fire','aim_with_pointer','auto_fire','face_to_fire',
    'avoid','collect','reach','align','timing','choose_cell','manage','camera')
def targets(spec):
    names=spec.split()
    assert not set(names)-set(MEANINGS),spec
    return [float(n in names) for n in MEANINGS]

class Demands(nn.Module):
    def __init__(self,width=192):
        super().__init__()
        self.width=width
        self.goal=nn.Sequential(nn.Linear(384,width),nn.LayerNorm(width),nn.GELU())
        self.controls=nn.Sequential(nn.Linear(384,width),nn.LayerNorm(width),nn.GELU())
        self.combine=nn.Sequential(nn.Dropout(.14),nn.Linear(width*2,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(.1))
        self.readout=nn.Linear(width,len(MEANINGS))
    def forward(self,features):
        g,k=features[:,:384],features[:,384:768]
        return self.readout(self.combine(torch.cat((self.goal(g),self.controls(k)),dim=1)))
    def probability(self,features):
        return torch.sigmoid(self(features))

def related(query,memory):
    # Weighted Jaccard on continuous, nonexclusive demands. A movement shared
    # by two titles can matter even when the ways to fire are different.
    a=query.unsqueeze(1)
    b=memory.unsqueeze(0)
    return torch.minimum(a,b).sum(-1)/torch.maximum(a,b).sum(-1).clamp_min(.00001)
