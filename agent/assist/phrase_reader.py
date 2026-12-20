"""One soft question per reusable operation, attended to different words in a brief."""
import torch
from torch import nn
from torch.nn import functional as F
from .play_meaning import MEANINGS
from .fast_text import embed
from pathlib import Path

def tokens(rows):
    value,valid=embed(Path(__file__).resolve().parent,rows,context=True)
    return value,valid

class Questions(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.width=width
        self.proj=nn.Sequential(nn.Linear(384,width),nn.LayerNorm(width))
        self.origin=nn.Parameter(torch.randn(1,2,1,width)*.17)
        self.request=nn.Sequential(nn.GELU(),nn.Linear(width,len(MEANINGS)))
        self.tell=nn.Sequential(nn.Dropout(.15),nn.Linear(width,width),nn.GELU())
        self.context=nn.Sequential(nn.Dropout(.2),nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,width))
        self.answer=nn.Parameter(torch.randn(len(MEANINGS),width)*.05)
        self.bias=nn.Parameter(torch.zeros(len(MEANINGS)))
        self.combine=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Dropout(.15))
    def forward(self,x,valid):
        value=self.proj(x.float())+self.origin
        n=len(value)
        mean=(value*valid[...,None]).sum(2)/valid.sum(2,keepdim=True).clamp_min(1)
        context=self.context(mean.flatten(1))
        v=value.flatten(1,2)
        weights=self.request(v).masked_fill(~valid.flatten(1,2)[...,None],-1.e4).softmax(1)
        pooled=weights.transpose(1,2)@self.tell(v)
        merged=self.combine(torch.cat((pooled,context[:,None,:].expand_as(pooled)),-1))
        return (merged*self.answer[None]).sum(-1)+self.bias

class Language:
    def __init__(self,data):
        self.net=Questions(data['width'])
        self.net.load_state_dict(data['model']);self.net.eval()
    @torch.inference_mode()
    def probability(self,rows):
        return self.net(*tokens(rows)).sigmoid()
