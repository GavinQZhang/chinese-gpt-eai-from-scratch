"""Resumable single-GPU training for new general, DAPT and SFT stages."""
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from model.gpt import GPT,Config

from common import (ARCH,BATCH,CTX,DATA,DOMAINS,ROOT,RUNS,RESULTS,TOKENIZER,DAPT_TARGETS,
                    SEED,SFT_STEPS,hash_file,load,dump,read_rows,write_rows)
from assess import assess,summarize,publish
from lm_eval import spans,suite
from runtime import encode,generate_batch,STATUS

OLD_T=ROOT/"data/tokenizer/bpe.json"
OLD_B=ROOT/"experiments/robotics_qa/runs/pretrain_large/pretrain_best.pt"
GT_DEBUG=ROOT/"experiments/robotics_qa/results/comparison.json"

def tokenizer(p=TOKENIZER):return Tokenizer.from_file(str(p))

def model(parent=None,arch=ARCH):
    ck=None
    if parent:
        ck=torch.load(parent,map_location="cpu",weights_only=False)
        arch=ck.get("architecture",arch)
    m=GPT(Config(**arch))
    if ck:m.load_state_dict(ck["model"])
    return m.cuda()

def save(path,obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(".tmp")
    torch.save(obj,tmp);os.replace(tmp,p)

def lr_rule(step,steps):
    warm=max(1,round(steps*.04))
    if step<warm:return (step+1)/warm
    return .1+.45*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm-1)))

def optimizer(m,lr,steps):
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.1,fused=True)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_rule(s,steps))
    return opt,schedule

def ce(m,x,y):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=-100)

def update(m,opt,schedule,x,y):
    m.train();opt.zero_grad(set_to_none=True)
    loss=ce(m,x,y);loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    rate=opt.param_groups[0]["lr"];opt.step();schedule.step()
    return float(loss.detach()),float(grad),rate

def stamp(m,step,config,opt=None,schedule=None):
    result=dict(model=m.state_dict(),step=step,architecture=config["architecture"],tokenizer=config["tokenizer"],config=config)
    if opt is not None:result.update(optimizer=opt.state_dict(),scheduler=schedule.state_dict())
    return result

def smoke():
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    root=RUNS/"smoke";root.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic();torch.manual_seed(1831);m=model()
    assert sum(x.numel() for x in m.parameters())==35_981_312
    rng=np.random.default_rng(919);q=torch.from_numpy(rng.integers(4,8192,size=(6,8,CTX+1))).cuda()
    cfg=dict(architecture=ARCH,tokenizer="smoke_synthetic",seed=1831)
    opt,lr=optimizer(m,.0003,6);torch.cuda.reset_peak_memory_stats()
    for i in range(3):update(m,opt,lr,q[i,:,:-1],q[i,:,1:])
    p=root/"resume.pt";save(p,stamp(m,3,cfg,opt,lr))
    for i in range(3,6):update(m,opt,lr,q[i,:,:-1],q[i,:,1:])
    checkpoint=torch.load(p,map_location="cpu",weights_only=False)
    del opt,lr
    resumed=model(p);cap,rs=optimizer(resumed,.0003,6)
    cap.load_state_dict(checkpoint["optimizer"]);rs.load_state_dict(checkpoint["scheduler"])
    for i in range(3,6):update(resumed,cap,rs,q[i,:,:-1],q[i,:,1:])
    diff=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(m.parameters(),resumed.parameters()))
    assert diff==0,diff
    torch.cuda.synchronize()
    start=time.monotonic()
    for i in range(6):update(resumed,cap,rs,q[i].repeat(2,1)[:,:-1],q[i].repeat(2,1)[:,1:])
    torch.cuda.synchronize()
    dump(RESULTS/"smoke.json",dict(device=torch.cuda.get_device_name(0),physical=os.getenv("CUDA_VISIBLE_DEVICES"),
        torch=torch.__version__,params=35_981_312,tie=resumed.token.weight.data_ptr()==resumed.head.weight.data_ptr(),
        atomic_resume_steps=3,parameter_max_diff=diff,seconds=time.monotonic()-t0,
        synthetic_512_batch16_positions_per_s=6*16*CTX/(time.monotonic()-start),
        mib=torch.cuda.max_memory_allocated()/2**20))
    print("BF16 smoke and exact optimizer resume passed",flush=True)

def stream(name):
    if name=="general":return np.memmap(DATA/"general/train.u16",dtype="<u2",mode="r")
    file=DATA/"domain"/f"{name}_train.u16"
    if not file.is_file():
        t=tokenizer();tmp=file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            for r in read_rows(DATA/"domain"/f"{name}_train.jsonl"):
                np.asarray([1]+t.encode(r["text"]).ids+[2],dtype="<u2").tofile(f)
        os.replace(tmp,file)
    return np.memmap(file,dtype="<u2",mode="r")

def schedule_lm(streams,allocations,seed,independent_streams=False):
    rng=np.random.default_rng(seed);source=[];positions=[]
    for i,(data,n) in enumerate(zip(streams,allocations)):
        stream_rng=np.random.default_rng(np.random.SeedSequence([seed,i])) if independent_streams else rng
        maxidx=(len(data)-1)//CTX
        if n and not maxidx:raise ValueError("Source has no complete context")
        remaining=n
        while remaining:
            size=min(remaining,maxidx)
            positions.append(stream_rng.permutation(maxidx)[:size]*CTX);source.extend([i]*size);remaining-=size
    idx=np.concatenate(positions);src=np.asarray(source,dtype=np.uint8)
    perm=rng.permutation(len(src)) if len(streams)>1 else np.arange(len(src))
    return src[perm],idx[perm]

def rows_lm(streams,src,idx):
    arr=np.stack([streams[i][j:j+CTX+1] for i,j in zip(src,idx)]).astype(np.int64,copy=False)
    x=torch.from_numpy(arr).cuda()
    return x[:,:-1].contiguous(),x[:,1:].contiguous()

def crossing(steps,milestones):
    index={max(1,min(steps,math.ceil(p/(BATCH*CTX)))):name for name,p in milestones.items()}
    index[steps]="final"
    return index

def write_log(path,records):
    write_rows(path,records)

def lm_run(name,alloc,lr,seed,validation,parent=None,milestones=None,streams_override=None,extra_config=None,
           independent_streams=False):
    dst=RUNS/name;dst.mkdir(parents=True,exist_ok=True)
    done=dst/"summary.json"
    if done.is_file():return load(done)
    labels=list(alloc)
    sources=streams_override or {}
    arrays=[np.memmap(sources[k],dtype="<u2",mode="r") if k in sources else stream(k) for k in labels]
    src,idx=schedule_lm(arrays,list(alloc.values()),seed,independent_streams)
    steps=math.ceil(len(idx)/BATCH);marks=crossing(steps,milestones or {})
    # Stage provenance includes immutable corpus and tokenizer manifests.
    spec=dict(name=name,architecture=ARCH,seed=seed,steps=steps,lr=lr,batch=BATCH,context=CTX,
        tokenizer=hash_file(TOKENIZER),parent_sha256=hash_file(parent) if parent else None,parent=str(parent) if parent else None,
        general_manifest=hash_file(DATA/"general/manifest.json"),requested_windows=alloc,
        domain_manifest=hash_file(DATA/"domain/manifest.json") if len(labels)>1 else None,
        prediction_targets=len(idx)*CTX,unique_targets={s:int(np.unique(idx[src==i]).size)*CTX for i,s in enumerate(labels)},
        precision="bf16",clip=1.,device=os.getenv("CUDA_VISIBLE_DEVICES"))
    if extra_config:spec["additional_input"]=extra_config
    if independent_streams:
        spec["schedule_mode"]="independent_by_stream"
        spec["stream_window_sha256"]={name:sha256(idx[src==i].astype("<i8").tobytes()).hexdigest()
                                      for i,name in enumerate(labels)}
    cfg=dst/"config.json"
    if cfg.exists() and load(cfg)!=spec:raise ValueError("Resume configuration changed")
    dump(cfg,spec)
    torch.manual_seed(seed);m=model(parent);opt,lr_scheduler=optimizer(m,lr,steps)
    start=0;clock=0;history=[];metrics=[]
    latest=dst/"resume.pt"
    if latest.is_file():
        ck=torch.load(latest,map_location="cpu",weights_only=False)
        m.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);lr_scheduler.load_state_dict(ck["scheduler"])
        start=ck["step"];clock=ck["elapsed_s"];history=ck["history"];metrics=ck["metrics"]
        del ck
    elif name=="base":
        save(dst/"random.pt",stamp(m,0,spec))
    torch.cuda.reset_peak_memory_stats();t=tokenizer();wall=time.monotonic();ce_sum=0;count=0
    for j in range(start,steps):
        x,y=rows_lm(arrays,src[j*BATCH:(j+1)*BATCH],idx[j*BATCH:(j+1)*BATCH]);n=y.numel()
        c,g,rate=update(m,opt,lr_scheduler,x,y)
        ce_sum+=c*n;count+=n;step=j+1
        targets=min(step*BATCH,len(idx))*CTX
        log_due=step%50==0 or step in marks
        if log_due:
            row=dict(step=step,targets=targets,batch_target_ce=ce_sum/count,lr=rate,grad=g,wall_s=clock+time.monotonic()-wall)
            history.append(row);ce_sum=0;count=0
            if step%250==0 or step in marks:print(name,row,flush=True)
        if step in marks:
            val=suite(m,t,validation);tag=marks[step];target=dst/(tag+".pt")
            save(target,stamp(m,step,spec,opt,lr_scheduler))
            metrics.append(dict(step=step,targets=targets,tag=tag,path=str(target),sha256=hash_file(target),dev=val))
        if step%400==0 or step in marks:
            write_log(dst/"steps.jsonl",history)
            save(latest,dict(**stamp(m,step,spec,opt,lr_scheduler),history=history,metrics=metrics,
                             elapsed_s=clock+time.monotonic()-wall))
    summary=dict(**spec,checkpoints=metrics,elapsed_s=clock+time.monotonic()-wall,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(done,summary);return summary

def base():
    t=tokenizer();old=tokenizer(OLD_T)
    corpus=load(DATA/"general/manifest.json")
    assert t.get_vocab_size()==8192 and corpus["tokenizer_sha256"]==hash_file(TOKENIZER)
    assert corpus["wikipedia_fraction_prediction_positions"]<=.65+1e-10
    assert len(corpus["training_source_ranges"])>=3
    val=spans(("general",),"dev",t,old)
    available=(len(stream("general"))-1)//CTX
    alloc={"general":min(120_000_000//CTX,available)}
    assert alloc["general"]>0
    train=lm_run("base",alloc,.0003,20261201,val,parent=None,milestones={"10m":10_000_000,"50m":50_000_000})
    point=min(train["checkpoints"],key=lambda v:v["dev"]["summary"]["general"]["bpb"])
    dump(RUNS/"base_selection.json",point)
    test=spans(("general","external"),"test",t,old)
    write_rows(RESULTS/"base_eval_spans.jsonl",({"partition":k,**r} for k,rr in test.items() for r in rr))
    comparison={}
    paths=[("random",RUNS/"base/random.pt",t)]
    if OLD_B.is_file():paths.append(("historical50m",OLD_B,old))
    paths.extend((p["tag"],p["path"],t) for p in train["checkpoints"])
    for label,path,tok in paths:
        mm=model(path)
        example_prefixes=[r["text"][:40] for rr in test.values() for r in rr[:2]]
        generated=generate_batch(mm,tok,[encode(tok,q,mm.cfg.context,"completion",64) for q in example_prefixes],64)
        comparison[label]=dict(**suite(mm,tok,test),samples=[dict(prefix=q,**g) for q,g in zip(example_prefixes,generated)])
        del mm
    b=comparison[point["tag"]]["partitions"];a=comparison["random"]["partitions"]
    passed=all(b[k]["bpb"]<a[k]["bpb"] for k in a if k.startswith("general/"))
    dump(RESULTS/"base_evaluation.json",dict(selected=point["tag"],improved_each_general_source=passed,models=comparison))
    print("base foundation source loss gate",passed,flush=True)
    if not passed:raise RuntimeError("General base failed loss gate")

def domain():
    t=tokenizer();old=tokenizer(OLD_T)
    baseline=load(RUNS/"base_selection.json");parent=Path(baseline["path"])
    val=spans(("general",*DOMAINS),"dev",t,old)
    original=suite(model(parent),t,val);n=DAPT_TARGETS//CTX
    const=dict(lr=.0001,seed=20261202,validation=val,parent=parent)
    control=lm_run("general_continuation",{"general":n},**const)["checkpoints"][-1]
    proportions={"ai":2*n//5,"embodied":2*n//5};proportions["general"]=n-sum(proportions.values())
    mix=lm_run("dapt_40_40_20",proportions,**const)["checkpoints"][-1]
    options=[mix]
    gen=original["summary"]["general"]["bpb"]
    if mix["dev"]["summary"]["general"]["bpb"]-gen>.05:
        b=3*n//10
        options.append(lm_run("dapt_30_30_40",{"ai":b,"embodied":b,"general":n-2*b},**const)["checkpoints"][-1])
    def rank(x):
        d=x["dev"]["summary"]
        return d["general"]["bpb"]-gen<=.05,-sum(d[k]["bpb"] for k in DOMAINS)
    best=max(options,key=rank)
    dump(RUNS/"dapt_selection.json",dict(best=best,options=options,control=control,base_dev=original))
    test=spans(("general","external",*DOMAINS),"test",t,old)
    test_compare={}
    for tag,cp in [("B",baseline),("general",control)]+[(Path(o["path"]).parent.name,o) for o in options]:
        mm=model(cp["path"]);test_compare[tag]=suite(mm,t,test);del mm
    dump(RESULTS/"dapt_evaluation.json",dict(selected=Path(best["path"]).parent.name,models=test_compare))
    print("domain matched branches finished",Path(best["path"]).parent.name,flush=True)

def encode_qa(t,row):
    x=encode(t,row["question"])
    y=t.encode(STATUS[row["status"]]+"："+row["answer"]).ids+[2]
    if len(y)>112 or len(x)+len(y)-1>CTX:raise ValueError(row["id"]+" answer exceeds context")
    return x+y[:-1],[-100]*(len(x)-1)+y

def qa_batch(items):
    w=max(len(x) for x,_ in items)
    x=np.zeros((len(items),w),dtype=np.int64);y=np.full_like(x,-100)
    for i,(a,b) in enumerate(items):x[i,:len(a)]=a;y[i,:len(b)]=b
    return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()

def qa_gen(m,t,rows,prediction="qa"):
    m.eval();res=[]
    for i in range(0,len(rows),32):
        group=rows[i:i+32];q=[encode(t,r["question"],m.cfg.context) for r in group]
        out=generate_batch(m,t,q)
        res.extend(assess(r,g,prediction) for r,g in zip(group,out))
    return res

def sft_run(name,parent):
    dst=RUNS/name;dst.mkdir(exist_ok=True,parents=True)
    if (dst/"summary.json").exists():return load(dst/"summary.json")
    p=DATA/"qa/train.jsonl";dev=DATA/"qa/dev.jsonl"
    t=tokenizer();data=[encode_qa(t,r) for r in read_rows(p)];val=list(read_rows(dev))
    seed=SEED;torch.manual_seed(seed);m=model(parent);opt,lr=optimizer(m,.00015,SFT_STEPS)
    cfg=dict(name=name,architecture=ARCH,tokenizer=hash_file(TOKENIZER),parent_sha256=hash_file(parent),
             seed=seed,steps=SFT_STEPS,lr=.00015,batch=BATCH,train=hash_file(p),dev=hash_file(dev),precision="bf16")
    if (dst/"config.json").exists() and load(dst/"config.json")!=cfg:raise ValueError("SFT configuration changed")
    dump(dst/"config.json",cfg)
    rng=np.random.default_rng(seed)
    seq=np.concatenate([rng.permutation(len(data)) for _ in range(math.ceil(SFT_STEPS*BATCH/len(data)))])
    logs=[];options=[];step0=0;count=0;clock=0;latest=dst/"resume.pt"
    if latest.exists():
        ck=torch.load(latest,map_location="cpu",weights_only=False)
        m.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);lr.load_state_dict(ck["scheduler"])
        step0,logs,options,count,clock=ck["step"],ck["logs"],ck["options"],ck["targets"],ck["elapsed_s"];del ck
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i in range(step0,SFT_STEPS):
        k=i+1;x,y=qa_batch([data[j] for j in seq[i*BATCH:(i+1)*BATCH]])
        c,g,l=update(m,opt,lr,x,y);count+=int((y!=-100).sum())
        logs.append(dict(step=k,supervised_tokens=count,answer_ce=c,grad=g,lr=l))
        if k%300==0:
            path=dst/(f"step{k}.pt")
            save(path,stamp(m,k,cfg,opt,lr))
            generated=qa_gen(m,t,val);write_rows(dst/f"dev_{k}.jsonl",generated)
            options.append(dict(step=k,path=str(path),sha256=hash_file(path),dev=summarize(generated)))
            write_log(dst/"steps.jsonl",logs)
            save(latest,dict(**stamp(m,k,cfg,opt,lr),logs=logs,options=options,targets=count,elapsed_s=clock+time.monotonic()-start))
            print(name,k,options[-1]["dev"],flush=True)
    out=dict(**cfg,options=options,supervised_targets=count,elapsed_s=clock+time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(dst/"summary.json",out);return out

def sft():
    b=load(RUNS/"base_selection.json")
    d=load(RUNS/"dapt_selection.json")["best"]
    exp=[sft_run("sft_from_base",b["path"]),sft_run("sft_from_dapt",d["path"])]
    def rank(o):
        s=o["dev"]
        return s["critical"]==0,min(v["correct"]/v["n"] for v in s["topics"].values()),s["correct"],-o["step"]
    options=[dict(branch=a["name"],**max(a["options"],key=rank)) for a in exp]
    selected=max(options,key=rank)
    dump(RUNS/"sft_selection.json",dict(best=selected,options=options,hypothesis="matched SFT, develop-only selection"))
    print("locked SFT",selected["branch"],selected["step"],flush=True)

def acceptance():
    t=tokenizer();old=tokenizer(OLD_T)
    b=load(RUNS/"base_selection.json")
    d=load(RUNS/"dapt_selection.json")["best"]
    s=load(RUNS/"sft_selection.json")
    paths={"random":RUNS/"base/random.pt","B":b["path"],"DAPT":d["path"]}
    paths.update({x["branch"]:x["path"] for x in s["options"]})
    frozen={k:hash_file(DATA/"qa"/(k+".jsonl")) for k in ("test","boundary","hard")}
    dump(RESULTS/"locked_acceptance.json",dict(selected=s["best"],stage_weights={k:hash_file(v) for k,v in paths.items()},frozen=frozen))
    splits={k:list(read_rows(DATA/"qa"/(k+".jsonl"))) for k in frozen}
    test=spans(("general","external",*DOMAINS),"test",t,old);scoreboard={}
    for label,p in paths.items():
        m=model(p)
        metrics={};style="qa" if label.startswith("sft_") else "base"
        for key,rows in splits.items():
            gen=qa_gen(m,t,rows,style);write_rows(RESULTS/label/f"{key}.jsonl",gen)
            metrics[key]=summarize(gen)
        metrics["lm"]=suite(m,t,test)
        metrics["automatic_gate"]=publish(metrics["test"],metrics["boundary"])
        scoreboard[label]=metrics;del m
        print("acceptance",label,metrics["test"]["correct"],metrics["boundary"]["correct"],flush=True)
    dump(RESULTS/"qa_evaluation.json",scoreboard)
    choice=s["best"]["branch"]
    dump(RESULTS/"release.json",dict(candidate=choice,step=s["best"]["step"],
         automatic_gate=scoreboard[choice]["automatic_gate"],release="experimental",
         verification="pending semantic audit and platform verification"))

if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("smoke","base","domain","sft","acceptance"))
    globals()[a.parse_args().stage]()
