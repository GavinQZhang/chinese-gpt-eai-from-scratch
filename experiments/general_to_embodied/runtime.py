"""Inference that loads only the scratch GPT checkpoint and its BPE."""
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from model.gpt import GPT,Config

MAX_NEW=112
STATUS={"A":"回答","C":"需补充","O":"范围外"}
TAGS={name+"：":s for s,name in STATUS.items()}

def prompt(question):
    return "问题："+" ".join(question.split())+"\n答复："

def encode(t,q,context=512,mode="qa",maximum=MAX_NEW):
    if not isinstance(q,str) or not q.strip():raise ValueError("请输入非空问题或续写前缀。")
    if len(q)>4000:raise ValueError("输入过长。")
    ids=[1]+t.encode(prompt(q) if mode=="qa" else q).ids
    if len(ids)+maximum-1>context:raise ValueError("输入超过上下文的 token 预算。")
    return ids

def parse(raw,eos):
    text=raw.strip()
    for p,s in TAGS.items():
        if eos and text.startswith(p) and text[len(p):].strip():return s,text[len(p):].strip()
    return "invalid",""

def load_assets(path,vocab,device):
    ck=torch.load(Path(path),map_location="cpu",weights_only=True)
    data=Path(vocab).read_bytes()
    if hashlib.sha256(data).hexdigest()!=ck["tokenizer"]:raise ValueError("词表版本与检查点不一致。")
    m=GPT(Config(**ck["architecture"]));m.load_state_dict(ck["model"])
    return m.to(device).eval(),Tokenizer.from_file(str(vocab))

@torch.inference_mode()
def generate_batch(model,tok,prefixes,maximum=MAX_NEW,*,temperature=0.,top_k=None,
                   generator=None,scored=False):
    if not math.isfinite(temperature) or temperature<0 or (top_k is not None and top_k<1):
        raise ValueError("生成参数无效。")
    device=model.token.weight.device
    width=max(map(len,prefixes));n=len(prefixes)
    if width+maximum-1>model.cfg.context:raise ValueError("生成预算超出上下文。")
    lengths=torch.tensor(list(map(len,prefixes)),device=device)
    valid=torch.arange(width,device=device)[None,:]>=width-lengths[:,None]
    pos=(valid.cumsum(1)-1).clamp_min(0)
    ids=torch.tensor([[0]*(width-len(x))+x for x in prefixes],device=device)
    mask=valid[:,None,None,:] & torch.ones(width,width,device=device,dtype=torch.bool).tril()
    caches=[None]*len(model.blocks);selected=[[] for _ in prefixes];ended=[False]*n
    logp_sums=[0.]*n
    for i in range(maximum):
        x=model.token(ids)+model.position(pos)
        for j,b in enumerate(model.blocks):
            a=b.attention;s,l,d=x.shape
            q,k,v=a.qkv(b.ln1(x)).view(s,l,3,a.heads,d//a.heads).permute(2,0,3,1,4)
            if caches[j] is not None:
                pk,pv=caches[j];k=torch.cat((pk,k),dim=2);v=torch.cat((pv,v),dim=2)
            caches[j]=k,v
            z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            x=x+a.proj(z.transpose(1,2).reshape(s,l,d))
            x=x+b.ffn(b.ln2(x))
        scores=model.head(model.final(x[:,-1])).float();scores[:,[0,1,3]]=-torch.inf
        if temperature:
            if top_k is None:
                ids=torch.multinomial((scores/temperature).softmax(-1),1,generator=generator)
            else:
                choices,index=scores.topk(min(scores.size(-1),top_k),dim=-1)
                pick=torch.multinomial((choices/temperature).softmax(-1),1,generator=generator)
                ids=index.gather(1,pick)
        else:
            ids=scores.argmax(dim=1,keepdim=True)
        increments=(scores.log_softmax(-1).gather(1,ids).flatten().tolist()
                    if scored else None)
        for j,value in enumerate(ids.flatten().tolist()):
            if not ended[j]:
                if scored:
                    logp_sums[j]+=increments[j]
                if value==2:ended[j]=True
                else:selected[j].append(value)
        if all(ended):break
        pos=(lengths+i).clamp_max(model.cfg.context-1)[:,None]
        valid=torch.cat((valid,torch.ones(n,1,device=device,dtype=torch.bool)),dim=1)
        mask=valid[:,None,None,:]
    result=[dict(raw=tok.decode(seq),eos=done,tokens=len(seq)) for seq,done in zip(selected,ended)]
    if scored:
        for row,logp in zip(result,logp_sums):
            row["mean_logprob"]=logp/max(1,row["tokens"]+int(row["eos"]))
    return result
