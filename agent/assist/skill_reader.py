"""Read a brief once and project the supported operations into reusable axes.
Plain data and continuous scores cross the boundary. The skill has no host access.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .play_meaning import Demands,MEANINGS,related
from .axes import fixed_axis,mapping
@dataclass
class Request:
    demand:torch.Tensor
    likeness:torch.Tensor
    rotation:int
    attack_index:int|None
    source:int|None
    allowed:torch.Tensor

def attack_axis(info,b,chart):
    # Act only on explicit, reversible direction words. A mouse, rotating shot
    # or a shot in the last direction of motion does not define a fixed axis.
    group=chart(info,b,True)
    enabled=b.mask()
    k=fixed_axis(group,enabled)
    return k, next((i for i in range(9,15) if enabled[i]),None)

class Reader:
    def __init__(self,data,encode):
        self.encoder=encode
        self.phrases=data.get('family')=='questions'
        if self.phrases:
            from .phrase_reader import Language
            self.net=Language(data)
        else:
            self.net=Demands(data['width'])
            self.net.load_state_dict(data['model'])
            self.net.eval()
        self.memory=data['demands']
        self.reference=data['prototypes']
    @torch.inference_mode()
    def query(self,info,book,chart):
        rows=[{'controls':info['controls'],'description':info['description']}]
        if self.phrases:p=self.net.probability(rows)
        else:p=self.net.probability(torch.as_tensor(self.encoder(rows),dtype=torch.float32))
        score=related(p,self.memory)[0]
        best=int(score.argmax())
        k,idx=attack_axis(info,book,chart)
        allowed=torch.tensor(book.mask())
        # A weak match does not replace the original sentence input. Keep it
        # as evidence for partial skills independently of full reuse.
        source=best if score[best]>=.6 else None
        return Request(p[0],score,k or 0,idx if k is not None else None,source,allowed)
