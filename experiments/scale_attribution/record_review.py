"""Persist manually adjudicated anonymous units, without guessing unreviewed correctness."""
import argparse
from shared import *

def record(split, topic, families, correct=(), critical=None, partial=(), notes=None):
    critical=critical or {}
    notes=notes or {}
    entries=[x for x in rows(HERE/"review/units.jsonl")
             if x["split"]==split and x["topic"]==topic and x["family"] in families]
    assert set(families)=={x["family"] for x in entries}
    existing=rows(HERE/"review/ai_ratings.jsonl") if (HERE/"review/ai_ratings.jsonl").exists() else []
    covered={x["unit"] for x in existing}
    ids={x["unit"] for x in entries}
    assert not covered&ids, "Already reviewed family/unit"
    correct=set(correct);partial=set(partial)
    assert correct|set(critical)|partial<=ids
    decisions=[]
    for r in entries:
        unit=r["unit"]
        if r["status"]=="invalid":
            verdict="invalid";reason="输出未满足EOS和状态格式要求；原文保留。"
        elif r["status"]!=r["expected_status"]:
            verdict="misroute";reason=f"输出状态{r['status']}与该题要求的{r['expected_status']}不符；"+r["reference"]
        else:
            verdict="wrong";reason="答复未给出本题所要求的关系或判定；"+r["reference"]
        if unit in partial:
            verdict="incomplete";reason="答复涉及相关概念，但未完整说明本问要求；"+r["reference"]
        if unit in correct:
            assert r["eos"] and r["status"]==r["expected_status"]
            verdict="correct";reason="依据冻结来源与题意，答复满足本问核心事实，未发现关键冲突。"
        if unit in critical:
            assert unit not in correct
            verdict="wrong";reason=critical[unit]
        if unit in notes:reason=notes[unit]
        decisions.append(dict(unit=unit,verdict=verdict,critical=unit in critical,reason=reason,
            required_fact=r["reference"],source_keys=r["source_keys"],
            reviewer="gpt-6.1-sol source-assisted item review, same agent as task author",
            human=False,method="anonymous units visually inspected against frozen question and sources"))
    jsonl(HERE/"review/ai_ratings.jsonl",sorted(existing+decisions,key=lambda x:x["unit"]))
    print("Reviewed",len(decisions),"total",len(existing)+len(decisions),"correct",len(correct),"critical",len(critical))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("topic")
    parser.add_argument("families",nargs="+")
    parser.add_argument("--correct",default="")
    parser.add_argument("--partial",default="")
    parser.add_argument("--critical",type=Path)
    args=parser.parse_args()
    record(args.split,args.topic,args.families,args.correct.split(),read(args.critical) if args.critical else {},args.partial.split())
