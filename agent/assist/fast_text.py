"""Once-per-game MiniLM inference from local weights. No downloads or GPU requests."""
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F

@lru_cache(maxsize=1)
def local(directory):
    from tokenizers import Tokenizer
    from safetensors.torch import load_file
    folder=Path(directory)
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=0,pad_token='[PAD]')
    return tok,load_file(str(folder/'model.safetensors'),device='cpu')

@torch.inference_mode()
def embed(directory,briefs,*,context=False):
    tokenizer,w=local(str(directory))
    raw=[x for b in briefs for x in (b['description'],b['controls'])]
    tokens=tokenizer.encode_batch(raw)
    ids=torch.tensor([e.ids for e in tokens],dtype=torch.long)
    mask=ids.ne(0)
    n,t=ids.shape
    def norm(x,field):
        return F.layer_norm(x,(384,),w[field+'.weight'],w[field+'.bias'],1.e-12)
    def linear(x,field):
        return F.linear(x,w[field+'.weight'],w[field+'.bias'])
    value=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]
    value=norm(value+w['embeddings.position_embeddings.weight'][None,:t],'embeddings.LayerNorm')
    valid=mask[:,None,None,:]
    for i in range(6):
        root='encoder.layer.'+str(i)+'.'
        def heads(k):
            return linear(value,root+'attention.self.'+k).reshape(n,t,12,32).transpose(1,2)
        y=F.scaled_dot_product_attention(heads('query'),heads('key'),heads('value'),attn_mask=valid)
        y=linear(y.transpose(1,2).reshape(n,t,384),root+'attention.output.dense')
        value=norm(y+value,root+'attention.output.LayerNorm')
        y=linear(F.gelu(linear(value,root+'intermediate.dense')),root+'output.dense')
        value=norm(y+value,root+'output.LayerNorm')
    if context:return value.view(-1,2,t,384),mask.view(-1,2,t)
    count=mask.float().unsqueeze(-1)
    z=(value*count).sum(1)/count.sum(1)
    return F.normalize(z,dim=-1).reshape(-1,768).numpy()
