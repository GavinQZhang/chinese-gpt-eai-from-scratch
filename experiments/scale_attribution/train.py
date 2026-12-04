"""Serial single-GPU experiment with explicit phase identities and recoverable states."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import gc
import math
import time
import subprocess
from torch.nn import functional as F
from shared import *
from lm_eval import suite

def scheduler(opt, steps):
    warm = max(1, round(steps * .04))
    def rule(step):
        if step < warm:
            return (step+1) / warm
        return .1 + .45 * (1 + math.cos(math.pi*(step-warm)/max(1,steps-warm-1)))
    return torch.optim.lr_scheduler.LambdaLR(opt, rule)

def optimization(model, rate, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.1, fused=True)
    return opt, scheduler(opt, steps)

def update(model, opt, schedule, x, y):
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=-100)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    rate = opt.param_groups[0]["lr"]
    opt.step()
    schedule.step()
    return float(loss.detach()), float(grad), rate

def save(path, model, size, step, config, opt=None, schedule=None, meters=None):
    value = dict(model=model.state_dict(), architecture=ARCHS[size], tokenizer=TOKENIZER_SHA,
                 step=step, config=config)
    if opt is not None:
        value.update(optimizer=opt.state_dict(), scheduler=schedule.state_dict(), meters=meters)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)

def device_details():
    cmd = ["nvidia-smi","--id="+os.environ["CUDA_VISIBLE_DEVICES"],
           "--query-gpu=name,uuid,memory.total,memory.used,utilization.gpu","--format=csv,noheader,nounits"]
    return subprocess.check_output(cmd, text=True).strip()

def smoke():
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    result = {}
    rng = np.random.default_rng(214)
    batch = torch.from_numpy(rng.integers(4,8192,(8,16,513))).cuda()
    for size in ARCHS:
        model = get_model(size, seed=123)
        opt, sch = optimization(model, 3e-4, 8)
        out = HERE / "smoke" / size
        out.mkdir(parents=True,exist_ok=True)
        for i in range(4):
            update(model,opt,sch,batch[i,:,:-1],batch[i,:,1:])
        save(out/"resume.pt",model,size,4,{},opt,sch,{})
        for i in range(4,8):
            update(model,opt,sch,batch[i,:,:-1],batch[i,:,1:])
        expected = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        del model,opt,sch
        gc.collect();torch.cuda.empty_cache()
        model = get_model(size,checkpoint=out/"resume.pt")
        ck = torch.load(out/"resume.pt",map_location="cpu",weights_only=False)
        opt,sch = optimization(model,3e-4,8)
        opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        del ck
        for i in range(4,8):
            update(model,opt,sch,batch[i,:,:-1],batch[i,:,1:])
        diff = max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in model.state_dict().items())
        assert diff == 0, diff
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();start=time.perf_counter()
        for i in range(8):
            update(model,opt,sch,batch[i,:,:-1],batch[i,:,1:])
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        result[size]=dict(params=PARAMS[size],resume_parameter_max_diff=diff,
                         next_batch_equal=True,train_positions_per_s=8*16*512/elapsed,
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        del model,opt,sch,expected
        gc.collect();torch.cuda.empty_cache()
    dump(HERE/"smoke/results.json",dict(device=device_details(),torch=torch.__version__,models=result))
    print(result,flush=True)

def phase(size, budget, seed, stage, lock, parent=None):
    dst = RUNS/f"{size}_{budget}_seed{seed}"/stage
    dst.mkdir(parents=True,exist_ok=True)
    plan_name = {"base":"general","dapt":"dapt","sft":"sft"}[stage]
    plan_file = FROZEN/f"{plan_name}_{seed}.npy"
    steps = STEPS[budget] if stage=="base" else (611 if stage=="dapt" else 1200)
    rate = {"base":3e-4,"dapt":1e-4,"sft":1.5e-4}[stage]
    config = dict(size=size,budget=budget,seed=seed,stage=stage,architecture=ARCHS[size],steps=steps,
        batch=16,lr=rate,tokenizer=TOKENIZER_SHA,protocol_sha256=lock,
        input_order_sha256=sha(plan_file),parent_sha256=sha(parent) if parent else None,
        code=read(HERE/"protocol.json")["training_code"])
    if (dst/"config.json").exists():
        assert read(dst/"config.json")==config, "Run identity changed"
    else:
        dump(dst/"config.json",config)
    if (dst/"summary.json").exists():
        done=read(dst/"summary.json")
        assert sha(dst/"final.pt")==done["final_sha256"]
        return dst/"final.pt"
    model=get_model(size,checkpoint=parent,seed=seed)
    opt,sch=optimization(model,rate,steps)
    meters=dict(train_s=0.,data_s=0.,validation_s=0.,checkpoint_s=0.,
                prediction_tokens=0,processed_positions=0,wall_s=0.)
    first=0
    if (dst/"resume.pt").exists():
        ck=torch.load(dst/"resume.pt",map_location="cpu",weights_only=False)
        assert ck["config"]==config
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        sch.load_state_dict(ck["scheduler"]);first=ck["step"];meters=ck["meters"]
        del ck
    elif stage=="base":
        save(dst/"random.pt",model,size,0,config)
    order=np.load(plan_file,mmap_mode="r")
    general=np.memmap(DATA/"general/train.u16",mode="r",dtype="<u2")
    corpora=[np.memmap(FROZEN/(x+".u16"),mode="r",dtype="<u2") for x in ("ai","embodied")]
    corpora.append(general)
    sft=[encode_sft(tokenizer(),x) for x in rows(DATA/"qa/train.jsonl")] if stage=="sft" else None
    log_path=dst/"steps.jsonl"
    existing=rows(log_path) if log_path.exists() else []
    jsonl(log_path,[r for r in existing if r["step"]<=first])
    tok=tokenizer();dev=read(FROZEN/"lm_dev.json")
    torch.cuda.reset_peak_memory_stats();wall=time.perf_counter()
    prior_wall=meters["wall_s"]
    with log_path.open("a",encoding="utf-8",buffering=1) as log:
        for i in range(first,steps):
            k=i+1;start=time.perf_counter()
            part=order[i*16:(i+1)*16]
            if stage=="sft":
                x,y=sft_batch([sft[j] for j in part])
            else:
                windows=[general[j:j+513] for j in part] if stage=="base" else [corpora[s][j:j+513] for s,j in part]
                array=torch.from_numpy(np.stack(windows).astype(np.int64)).cuda()
                x,y=array[:,:-1].contiguous(),array[:,1:].contiguous()
            torch.cuda.synchronize();meters["data_s"]+=time.perf_counter()-start
            start=time.perf_counter()
            loss,grad,lr=update(model,opt,sch,x,y)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            meters["train_s"]+=elapsed
            n=int((y!=-100).sum());meters["prediction_tokens"]+=n;meters["processed_positions"]+=y.numel()
            log.write(json.dumps(dict(step=k,loss=loss,grad=grad,lr=lr,targets=n,positions=y.numel(),
                train_s=elapsed,wall_s=prior_wall+time.perf_counter()-wall,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))+"\n")
            if k%1000==0 or k==steps:
                print(size,budget,seed,stage,k,round(loss,4),device_details(),flush=True)
            if k%1000==0 or k==steps:
                start=time.perf_counter()
                metrics=suite(model,tok,dev)
                torch.cuda.synchronize();meters["validation_s"]+=time.perf_counter()-start
                dump(dst/f"dev_{k}.json",metrics)
                start=time.perf_counter()
                meters["wall_s"]=prior_wall+time.perf_counter()-wall
                save(dst/"resume.pt",model,size,k,config,opt,sch,meters)
                if k==steps:
                    save(dst/"final.pt",model,size,k,config,opt,sch,meters)
                meters["checkpoint_s"]+=time.perf_counter()-start
    meters["wall_s"]=prior_wall+time.perf_counter()-wall
    meters.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    expected = steps*16*512 if stage=="base" else 4999680 if stage=="dapt" else read(FROZEN/"training_manifest.json")["sample_checks"][str(seed)]["sft_supervised"]
    assert meters["prediction_tokens"]==expected
    dump(dst/"summary.json",dict(**config,meters=meters,final_sha256=sha(dst/"final.pt")))
    del model,opt,sch
    gc.collect();torch.cuda.empty_cache()
    return dst/"final.pt"

def run():
    lock=verify_lock()
    assert torch.cuda.device_count()==1
    for budget in ("50M","25M"):
        for seed in SEEDS:
            for size in ("S","L"):
                parent=None
                for stage in ("base","dapt","sft"):
                    parent=phase(size,budget,seed,stage,lock,parent)
                print("CHAIN_COMPLETE",size,budget,seed,flush=True)
    dump(HERE/"training_complete.json",dict(protocol_sha256=lock,chains=12))

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["smoke","run"])
    args=parser.parse_args()
    smoke() if args.action=="smoke" else run()
