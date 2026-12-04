"""Score fixed character spans. All models receive the same original UTF-8 text."""
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F

from common import DATA,DOMAINS,ROOT,SOURCES,read_rows

def spans(names,split,new,old,maximum=220):
    out={}
    for name in names:
        if name=="external" and split=="dev":continue
        path=(DATA/"general"/("external.jsonl" if name=="external" else split+".jsonl")
              if name in ("general","external") else DATA/"domain"/f"{name}_{split}.jsonl")
        rows=list(read_rows(path));groups=defaultdict(list)
        if name=="general":
            companion=DATA/"general"/f"wikisource_{split}.jsonl"
            if companion.is_file():rows.extend(read_rows(companion))
        for r in rows:
            groups[str(r.get("source",name)) if name in ("general","external") else name].append(r)
        rng=np.random.default_rng(238 if split=="dev" else 129)
        for src,rr in sorted(groups.items()):
            for i in rng.permutation(len(rr))[:maximum]:
                row=rr[i];text=row["text"].strip()
                if not text:continue
                lo=1;hi=min(len(text),1200)
                while lo<hi:
                    mid=(lo+hi+1)//2
                    part=text[:mid]
                    if max(len(x.encode(part).ids) for x in (new,old))<=255:lo=mid
                    else:hi=mid-1
                raw=text[:lo]
                if len(raw)<18:continue
                group=f"{name}/{src}" if name in ("general","external") else name
                out.setdefault(group,[]).append(dict(id=str(row["id"]),source=src,text=raw))
    return out

@torch.inference_mode()
def score(m,t,rows):
    device=m.token.weight.device;m.eval()
    counts=defaultdict(float)
    for i in range(0,len(rows),16):
        sample=rows[i:i+16];qq=[t.encode(r["text"]).ids for r in sample]
        width=max(map(len,qq));x=torch.zeros((len(qq),width),dtype=torch.long,device=device);y=torch.full_like(x,-100)
        for j,q in enumerate(qq):
            x[j,:len(q)]=torch.tensor([1]+q[:-1],device=device);y[j,:len(q)]=torch.tensor(q,device=device)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            z=m(x)
            loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction="sum").item()
        counts["nats"]+=loss;counts["positions"]+=sum(map(len,qq));counts["bytes"]+=sum(len(r["text"].encode("utf-8")) for r in sample)
    ce=counts["nats"]/counts["positions"]
    return dict(docs=len(rows),nats=counts["nats"],target_tokens=int(counts["positions"]),
                bytes=int(counts["bytes"]),ce=ce,ppl=math.exp(ce),bpb=counts["nats"]/counts["bytes"]/math.log(2))

def suite(m,t,slices):
    groups={name:score(m,t,rows) for name,rows in slices.items()}
    cats={}
    for key in SOURCES:
        res=[v for name,v in groups.items() if name.split("/")[0]==key]
        if res:
            cats[key]=dict(bpb=sum(v["nats"] for v in res)/sum(v["bytes"] for v in res)/math.log(2),
                           ce=sum(v["nats"] for v in res)/sum(v["target_tokens"] for v in res),
                           source_groups=len(res))
    return dict(partitions=groups,summary=cats)
