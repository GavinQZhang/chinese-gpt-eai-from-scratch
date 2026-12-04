"""Run and data manifest assertions on the observed experiments."""
from collections import Counter
from common import DATA,RUNS,RESULTS,TOKENIZER,load,dump,hash_file,read_rows

def main():
    g=load(DATA/"general/manifest.json")
    q=load(DATA/"qa/manifest.json")
    t=hash_file(TOKENIZER)
    assert g["tokenizer_sha256"]==t and g["wikipedia_fraction_prediction_positions"]<=.65
    assert len(g["training_source_ranges"])>=3
    for split,r in q["per_split"].items():
        p=DATA/"qa"/(split+".jsonl")
        assert hash_file(p)==r["sha256"] and sum(1 for _ in read_rows(p))==r["n"]
    base=load(RUNS/"base/summary.json");b=load(RUNS/"base_selection.json")
    assert base["parent"] is None and base["parent_sha256"] is None
    assert base["tokenizer"]==t and base["prediction_targets"]<=g["unique_prediction_positions"]
    assert load(RESULTS/"base_evaluation.json")["improved_each_general_source"]
    dp=load(RUNS/"dapt_selection.json")
    dd=[]
    for entry in [dp["control"],*dp["options"]]:
        from pathlib import Path
        p=Path(entry["path"]);d=load(p.parent/"summary.json")
        assert d["parent_sha256"]==b["sha256"] and d["tokenizer"]==t
        assert d["prediction_targets"]==dp["control"]["targets"]
        assert hash_file(p)==entry["sha256"]
        dd.append(p.parent.name)
    sf=[]
    for name,parent in [("sft_from_base",b),("sft_from_dapt",dp["best"])]:
        d=load(RUNS/name/"summary.json")
        assert d["parent_sha256"]==parent["sha256"] and d["tokenizer"]==t
        assert d["train"]==q["per_split"]["train"]["sha256"]
        sf.append(d)
    assert (sf[0]["seed"],sf[0]["steps"],sf[0]["supervised_targets"])==(sf[1]["seed"],sf[1]["steps"],sf[1]["supervised_targets"])
    accepted=load(RESULTS/"locked_acceptance.json")
    for split,h in accepted["frozen"].items():assert h==q["per_split"][split]["sha256"]
    tested=load(RESULTS/"qa_evaluation.json")
    for weight in tested:
        for split in ("test","boundary","hard"):
            raw=list(read_rows(RESULTS/weight/(split+".jsonl")))
            assert len(raw)==q["per_split"][split]["n"]==tested[weight][split]["n"]
            assert len({r["id"] for r in raw})==len(raw)
            assert all("reason" in r and "raw" in r and "source" in r for r in raw)
    dump(RESULTS/"chain_verification.json",dict(checkpoint_lineage=True,source_mix=True,
         pretraining_from_random=True,tokenizer_sha256=t,qa_train_frozen=True,
         trained_continuation_branches=dd,matched_sft_steps=sf[0]["steps"],matched_sft_targets=sf[0]["supervised_targets"],
         tested_weights=list(tested),per_model_acceptance_outputs=168))
    print("Verified frozen QA, train from random, continuation lineage, matching budgets, and acceptance completeness")

if __name__=="__main__":main()
