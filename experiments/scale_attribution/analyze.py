"""Reproduce paired comparisons and FLOP/resource accounting from frozen outputs."""
from collections import Counter
import math
from shared import *
from freeze import per_token_flops

def bootstrap(differences):
    # [topic=2, family=30] already averages all paired seeds and both variants.
    rng=np.random.default_rng(20261204)
    distribution=np.zeros(10000)
    for topic in range(2):
        picked=rng.integers(0,30,(10000,30))
        distribution+=differences[topic,picked].mean(1)/2
    return [float(x*100) for x in np.quantile(distribution,[.025,.975])]

def main():
    protocol=verify_lock()
    units=rows(HERE/"review/units.jsonl")
    key=read(HERE/"review/key.json")
    notes=rows(HERE/"review/ai_ratings.jsonl")
    lookup={r["unit"]:r for r in notes}
    assert len(lookup)==len(notes)==len(units)
    per_run={}
    for u in units:
        rating=lookup[u["unit"]]
        assert rating["verdict"] in ("correct","incomplete","wrong","misroute","invalid")
        assert type(rating["critical"]) is bool and rating["reason"].strip()
        for run in key[u["unit"]]["runs"]:
            row=dict(**u,review=rating,correct=rating["verdict"]=="correct" and not rating["critical"])
            per_run.setdefault(run,[]).append(row)
    metrics={};costs={}
    for run, rr in sorted(per_run.items()):
        rr=sorted(rr,key=lambda r:r["id"])
        assert len(rr)==168
        jsonl(HERE/"results"/run/"judged.jsonl",rr)
        partitions={}
        for split in ("support","boundary","hard"):
            part=[r for r in rr if r["split"]==split]
            pairs={}
            for r in part:
                if split=="support":pairs.setdefault(r["family"],[]).append(r["correct"])
            partitions[split]=dict(n=len(part),correct=sum(r["correct"] for r in part),
                critical=sum(r["review"]["critical"] for r in part),
                by_topic={t:sum(r["correct"] for r in part if r["topic"]==t) for t in ("ai","embodied")},
                both_variants=sum(len(x)==2 and all(x) for x in pairs.values()),
                eos=sum(r["eos"] for r in part),reasons=dict(Counter(r["review"]["verdict"] for r in part)))
        metrics[run]=partitions
        size,budget,_=run.split("_")
        stages={}
        for stage in ("base","dapt","sft"):
            summary=read(RUNS/run/stage/"summary.json")
            logs=rows(RUNS/run/stage/"steps.jsonl")
            flops=0
            for r in logs:
                length=r["positions"]//16 if stage=="sft" else 512
                flops+=r["positions"]*per_token_flops(ARCHS[size],length)
            m=summary["meters"]
            stages[stage]=dict(**m,estimated_train_flops=flops,
                effective_prediction_tokens_per_training_s=m["prediction_tokens"]/m["train_s"],
                processed_positions_per_training_s=m["processed_positions"]/m["train_s"],
                checkpoint_sha256=summary["final_sha256"])
            evaluation=read(RUNS/run/stage/"evaluation.json")
            stages[stage]["lm"]=evaluation["lm"]
            stages[stage]["instruction_dev"]=evaluation["instruction_dev"]
        costs[run]=stages
    def array(size,budget,seed):
        rr={r["id"]:r["correct"] for r in per_run[f"{size}_{budget}_seed{seed}"]}
        q=rows(HERE/"research/questions.jsonl")
        return np.array([rr[r["id"]] for r in q if r["split"]=="support"],dtype=float).reshape(2,30,2)
    def comparison(name, aa,bb):
        diffs=[];pairs=[]
        for seed in SEEDS:
            a=array(*aa,seed);b=array(*bb,seed)
            d=a-b;diffs.append(d)
            pairs.append(dict(seed=seed,a=int(a.sum()),b=int(b.sum()),delta_pp=float(d.mean()*100),
                both=int(((a==1)&(b==1)).sum()),a_only=int(((a==1)&(b==0)).sum()),
                b_only=int(((a==0)&(b==1)).sum()),neither=int(((a==0)&(b==0)).sum())))
        fam=np.array(diffs).mean(axis=(0,3))
        mean=float(fam.mean()*100);interval=bootstrap(fam)
        return dict(name=name,mean_delta_pp=mean,ci95_family_only=interval,per_seed=pairs,
            meets_preregistered_gain=(mean>=5 and interval[0]>0 and all(p["delta_pp"]>0 for p in pairs)))
    comparisons={}
    for name,a,b in [("primary_L50_minus_S50",("L","50M"),("S","50M")),
                     ("L25_minus_S25",("L","25M"),("S","25M")),
                     ("S50_minus_S25",("S","50M"),("S","25M")),
                     ("L50_minus_L25",("L","50M"),("L","25M")),
                     ("equal_pretrain_L25_minus_S50",("L","25M"),("S","50M"))]:
        comparisons[name]=comparison(name,a,b)
    interaction=np.mean([array("L","50M",s)-array("S","50M",s)-array("L","25M",s)+array("S","25M",s) for s in SEEDS],axis=(0,3))
    comparisons["size_budget_interaction"]=dict(delta_pp=float(interaction.mean()*100),ci95_family_only=bootstrap(interaction))
    dump(HERE/"results/metrics.json",metrics)
    dump(HERE/"results/costs.json",costs)
    dump(HERE/"results/comparisons.json",comparisons)
    dump(HERE/"results/audit.json",dict(protocol_sha256=protocol,raw_outputs=sum(len(r) for r in per_run.values()),
        reviewed_units=len(units),review_method="source-assisted item-level AI provisional",
        human_reviews_received=0,bootstrap_draws=10000,resampling="topic-stratified family pairs; fixed three seeds"))
    print(json.dumps(comparisons,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
