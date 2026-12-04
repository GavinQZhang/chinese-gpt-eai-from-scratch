"""Lock all inputs, schedules, research questions and code before official training."""
from datetime import datetime, timezone
from shared import *

def per_token_flops(arch, length=512):
    d,l,v=arch["width"],arch["layers"],arch["vocab"]
    return 3*(l*(24*d*d+4*length*d)+2*v*d)

def freeze():
    assert not (HERE/"protocol.json").exists()
    question=rows(HERE/"research/questions.jsonl")
    assert len(question)==168
    smoke=read(HERE/"smoke/results.json")
    assert all(x["resume_parameter_max_diff"]==0 for x in smoke["models"].values())
    files=list(FROZEN.glob("*"))+[HERE/"research/questions.jsonl",HERE/"research/sources.json",
        HERE/"research/overlap.json",HERE/"research/SCORING.md"]
    manifests=read(FROZEN/"training_manifest.json")
    assets={str(p.relative_to(ROOT)):sha(p) for p in sorted(files) if p.is_file()}
    assets.update(manifests["input_hashes"])
    flops={k:per_token_flops(a) for k,a in ARCHS.items()}
    pretrain_gpu_s=sum((STEPS[b]*16*512)/smoke["models"][s]["train_positions_per_s"]
                       for b in STEPS for _ in SEEDS for s in ARCHS)
    protocol=dict(run_id="scale_attribution_20261204_v1",frozen_utc=datetime.now(timezone.utc).isoformat(),
        architectures=ARCHS,parameters=PARAMS,seeds=SEEDS,base_steps=STEPS,batch=16,context=512,
        dapt_targets={"ai":1999872,"embodied":1999872,"general":999936},
        sft_steps=1200,source_mix="frozen pool; 25M=one pass; 50M=two independently shuffled passes",
        checkpoint_selection="last step in each phase, SFT step1200 primary; no research-based selection",
        primary=dict(comparison="L50M-S50M",metric="source-assisted complete semantic correctness",
                     meaningful_gain_pp=5,bootstrap=10000,resampling="30 families per topic, all variants and seeds"),
        equal_pretraining_compute=dict(S50M_tokens=49987584,L25M_tokens=24993792,
            flops_per_token=flops,ratio=flops["S"]*2/flops["L"],tolerance=.05),
        flop_convention="multiply and add=2; dense projections+FFN and full square QK/AV plus vocabulary head; backward=2*forward; omits LN/activation/optimizer, same convention every arm",
        generation=dict(temperature=0.,maximum=112,parser="shared original runtime.parse"),
        scoring="SCORING.md; anonymous source-assisted AI provisional, actual human scores only when received",
        estimates=dict(pretraining_training_only_gpu_h=pretrain_gpu_s/3600,
            storage_gib_approx=40,annotation_hours_estimate="4-12 for one evaluator across unique question+answer; actual human availability unknown"),
        assets=assets,training_code=code_hashes())
    dump(HERE/"protocol.json",protocol)
    print("FROZEN",sha(HERE/"protocol.json"),"estimated training-only base hours",pretrain_gpu_s/3600,flush=True)

if __name__=="__main__":
    freeze()
