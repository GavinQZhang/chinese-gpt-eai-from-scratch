"""Display anonymous question-family packets for source-assisted manual AI review."""
import argparse
from collections import defaultdict
from shared import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["support","boundary","hard"])
    p.add_argument("--topic",choices=["ai","embodied"])
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int,default=5)
    a=p.parse_args()
    entries=[x for x in rows(HERE/"review/units.jsonl") if x["split"]==a.split and (not a.topic or x["topic"]==a.topic)]
    families=sorted({(x["topic"],x["family"]) for x in entries})
    selected=families[a.start:a.start+a.count]
    for topic,family in selected:
        rr=sorted([x for x in entries if (x["topic"],x["family"])==(topic,family)],key=lambda x:x["unit"])
        print("\nFAMILY",topic,family,"units",len(rr))
        questions={}
        by_answer=defaultdict(list)
        for r in rr:
            questions[r["id"]]=(r["question"],r["reference"],r["expected_status"])
            by_answer[r["raw"],r["eos"]].append(r)
        for q,(text,reference,status) in sorted(questions.items()):
            print(q,"Q",text,"REF",reference,"EXPECT",status)
        for (raw,eos),items in by_answer.items():
            print(",".join(r["unit"]+"@"+r["id"] for r in items), "EOS" if eos else "NO_EOS",raw)
    print("families",a.start,a.start+len(selected),"/",len(families))

if __name__=="__main__":
    main()
