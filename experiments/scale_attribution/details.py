"""Post-evaluation diagnostics; never used for checkpoint selection or training."""
from collections import Counter
from shared import *


def main():
    metrics=read(HERE/"results/metrics.json")
    costs=read(HERE/"results/costs.json")
    items={name:{r["id"]:r for r in rows(HERE/"results"/name/"judged.jsonl")} for name in metrics}
    comparisons=read(HERE/"results/comparisons.json")
    specifications={
        "primary_L50_minus_S50":(("L","50M"),("S","50M")),
        "L25_minus_S25":(("L","25M"),("S","25M")),
        "S50_minus_S25":(("S","50M"),("S","25M")),
        "L50_minus_L25":(("L","50M"),("L","25M")),
        "equal_pretrain_L25_minus_S50":(("L","25M"),("S","50M")),
    }
    paired=[];summary={};examples=[]
    for comparison,(aa,bb) in specifications.items():
        counts={}
        for seed in SEEDS:
            an=f"{aa[0]}_{aa[1]}_seed{seed}";bn=f"{bb[0]}_{bb[1]}_seed{seed}"
            seed_pairs=[]
            for qid,a in sorted(items[an].items()):
                b=items[bn][qid]
                row=dict(comparison=comparison,seed=seed,id=qid,split=a["split"],topic=a["topic"],
                    family=a["family"],question=a["question"],reference=a["reference"],source_keys=a["source_keys"],
                    a_run=an,b_run=bn,a_unit=a["unit"],b_unit=b["unit"],
                    a_correct=a["correct"],b_correct=b["correct"],delta=int(a["correct"])-int(b["correct"]),
                    a_raw=a["raw"],b_raw=b["raw"],a_review=a["review"],b_review=b["review"],
                    a_new_critical=a["review"]["critical"] and not b["review"]["critical"],
                    b_new_critical=b["review"]["critical"] and not a["review"]["critical"])
                paired.append(row);seed_pairs.append(row)
            partitions={}
            for split in ("support","boundary","hard"):
                p=[x for x in seed_pairs if x["split"]==split]
                partitions[split]=dict(n=len(p),a_correct=sum(x["a_correct"] for x in p),
                    b_correct=sum(x["b_correct"] for x in p),delta_pp=sum(x["delta"] for x in p)/len(p)*100,
                    a_only=sum(x["a_correct"] and not x["b_correct"] for x in p),
                    b_only=sum(x["b_correct"] and not x["a_correct"] for x in p),
                    new_critical_a=[x["id"] for x in p if x["a_new_critical"]],
                    new_critical_b=[x["id"] for x in p if x["b_new_critical"]],
                    topics={t:dict(a=sum(x["a_correct"] for x in p if x["topic"]==t),
                        b=sum(x["b_correct"] for x in p if x["topic"]==t)) for t in ("ai","embodied")})
            counts[str(seed)]=partitions
            if comparison=="primary_L50_minus_S50":
                # Reproducible illustration rule: first ID in each paired outcome, not a curated best example.
                for label,test in (("a_only",lambda x:x["delta"]==1),("b_only",lambda x:x["delta"]==-1),
                                   ("both_wrong",lambda x:not x["a_correct"] and not x["b_correct"])):
                    choice=next(x for x in seed_pairs if x["split"]=="support" and test(x))
                    examples.append(dict(selection=label,**choice))
        summary[comparison]=counts
    conditions={}
    for size in ("S","L"):
        for budget in ("25M","50M"):
            names=[f"{size}_{budget}_seed{s}" for s in SEEDS]
            stages={}
            for stage in ("base","dapt","sft"):
                values=[costs[n][stage] for n in names]
                mean=lambda key:float(np.mean([x[key] for x in values]))
                stage_result={k:mean(k) for k in ("prediction_tokens","processed_positions","train_s","data_s", "validation_s",
                    "checkpoint_s","wall_s","estimated_train_flops","effective_prediction_tokens_per_training_s",
                    "processed_positions_per_training_s")}
                stage_result["peak_allocated_mib_max"]=max(x["peak_allocated_mib"] for x in values)
                stage_result["peak_reserved_mib_max"]=max(x["peak_reserved_mib"] for x in values)
                stage_result["lm"]={topic:{key:float(np.mean([x["lm"]["summary"][topic][key] for x in values]))
                    for key in ("bpb","ce")} for topic in ("general","external","ai","embodied")}
                # PPL is derived from mean CE and labelled as such; individual PPL can be derived per run.
                for topic in stage_result["lm"]:
                    stage_result["lm"][topic]["exp_mean_ce"]=float(np.exp(stage_result["lm"][topic]["ce"]))
                stage_result["old_instruction_dev_ce"]=float(np.mean([x["instruction_dev"]["ce"] for x in values]))
                stages[stage]=stage_result
            conditions[f"{size}_{budget}"]=dict(stages=stages,
                qa_mean_correct=float(np.mean([metrics[n]["support"]["correct"] for n in names])),
                boundary_mean=float(np.mean([metrics[n]["boundary"]["correct"] for n in names])),
                hard_mean=float(np.mean([metrics[n]["hard"]["correct"] for n in names])),
                both_variants_mean=float(np.mean([metrics[n]["support"]["both_variants"] for n in names])),
                critical_mean=float(np.mean([sum(s["critical"] for s in metrics[n].values()) for n in names])),
                full_train_flops=sum(x["estimated_train_flops"] for x in stages.values()),
                full_train_s=sum(x["train_s"] for x in stages.values()),
                full_loop_wall_s=sum(x["wall_s"] for x in stages.values()))
    jsonl(HERE/"results/paired_items.jsonl",paired)
    jsonl(HERE/"results/illustrative_pairs.jsonl",examples)
    dump(HERE/"results/paired_breakdown.json",summary)
    dump(HERE/"results/condition_summary.json",conditions)
    eval_costs={}
    for run in sorted(metrics):
        outputs=rows(RUNS/run/"answers.jsonl")
        stages=[read(RUNS/run/t/"evaluation.json") for t in ("base","dapt","sft")]
        eval_costs[run]=dict(lm_and_instruction_s=sum(v["lm_and_instruction_elapsed_s"] for v in stages),
            generation_s=sum(v["elapsed_s"] for v in outputs),questions=len(outputs))
    dump(HERE/"results/evaluation_costs.json",dict(runs=eval_costs,
        total_lm_and_instruction_s=sum(v["lm_and_instruction_s"] for v in eval_costs.values()),
        total_generation_s=sum(v["generation_s"] for v in eval_costs.values()),
        note="CUDA-synchronized scoring/generation sections; excludes process startup, weight loading, hashing, failed attempts and review. Full evaluation process wall and evaluator labor were not independently timed."))
    newcritical=[x for x in paired if x["comparison"]=="primary_L50_minus_S50" and x["a_new_critical"]]
    jsonl(HERE/"results/new_L50_critical_errors.jsonl",newcritical)
    print("paired rows",len(paired),"primary newly critical",len(newcritical))


if __name__=="__main__":main()
