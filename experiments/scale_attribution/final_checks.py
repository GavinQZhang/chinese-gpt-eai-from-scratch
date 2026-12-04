"""Validate delivery consistency without training, regrading or selecting candidates."""
import csv
from collections import Counter
from shared import *


def main():
    protocol=verify_lock()
    questions=rows(HERE/"research/questions.jsonl")
    support=[q for q in questions if q["split"]=="support"]
    assert Counter(q["topic"] for q in support)=={"ai":60,"embodied":60}
    for topic in ("ai","embodied"):
        families=Counter(q["family"] for q in support if q["topic"]==topic)
        assert len(families)==30 and set(families.values())=={2}
    units=rows(HERE/"review/units.jsonl")
    key=read(HERE/"review/key.json")
    ratings=rows(HERE/"review/ai_ratings.jsonl")
    lookup={r["unit"]:r for r in ratings}
    assert len(lookup)==len(ratings)==len(units)==1316
    metrics=read(HERE/"results/metrics.json")
    costs=read(HERE/"results/costs.json")
    completions=read(HERE/"evaluations_complete.json")
    answer_hashes={f"{x['size']}_{x['budget']}_seed{x['seed']}":x["raw_answers_sha256"] for x in completions["runs"]}
    records=0
    for run in metrics:
        raw=rows(RUNS/run/"answers.jsonl")
        assert sha(RUNS/run/"answers.jsonl")==answer_hashes[run]
        assert len(raw)==168 and len({r["id"] for r in raw})==168
        judged=rows(HERE/"results"/run/"judged.jsonl")
        records+=len(judged)
        for r in judged:
            assert r["review"]==lookup[r["unit"]] and run in key[r["unit"]]["runs"]
        for split in ("support","boundary","hard"):
            part=[r for r in judged if r["split"]==split]
            assert sum(r["correct"] for r in part)==metrics[run][split]["correct"]
        for stage in ("base","dapt","sft"):
            log=rows(RUNS/run/stage/"steps.jsonl")
            assert sum(r["targets"] for r in log)==costs[run][stage]["prediction_tokens"]
            assert sum(r["positions"] for r in log)==costs[run][stage]["processed_positions"]
    assert records==2016
    assert len(rows(HERE/"results/paired_items.jsonl"))==2520
    primary=read(HERE/"results/comparisons.json")["primary_L50_minus_S50"]
    for s in primary["per_seed"]:
        assert s["a"]==metrics[f"L_50M_seed{s['seed']}"]["support"]["correct"]
        assert s["b"]==metrics[f"S_50M_seed{s['seed']}"]["support"]["correct"]
        assert s["both"]+s["a_only"]+s["b_only"]+s["neither"]==120
    human_rows={}
    for name in ("reviewer_A.csv","reviewer_B.csv"):
        with (HERE/"review"/name).open(encoding="utf-8-sig",newline="") as f:rr=list(csv.DictReader(f))
        assert len(rr)==1316 and all(not r["verdict"] and not r["critical"] and not r["reason"] for r in rr)
        human_rows[name]=len(rr)
    runtime=read(HERE/"results/runtime_check/summary.json")
    assert runtime["routes_identical"] and runtime["overlength_input_explicit_error"]
    retry={}
    for stage in ("base","dapt"):
        path=RUNS/"S_50M_seed17"/stage
        old=read(path/"evaluation_record_failure.json")
        new=read(path/"evaluation.json")
        assert old["lm"]==new["lm"] and old["instruction_dev"]==new["instruction_dev"]
        retry[stage]=dict(lm_identical=True,instruction_ce_identical=True)
    dump(HERE/"results/evaluation_retry_audit.json",retry)
    dump(HERE/"results/final_consistency.json",dict(protocol_sha256=protocol,runs=len(metrics),raw_outputs=records,
        unique_reviewed_units=len(units),paired_item_rows=2520,all_checks_passed=True,
        ratings_sha256=sha(HERE/"review/ai_ratings.jsonl"),human_blank_rows=human_rows,
        bootstrap_scope="fixed three seeds, topic-stratified fact-family pairs",
        full_chain_retraining_performed=False,old_release_exam_evaluated=False))
    print("Delivery consistency passed: 12 runs, 2016 outputs, 1316 reviewed units, 2520 paired rows.")


if __name__=="__main__":main()
