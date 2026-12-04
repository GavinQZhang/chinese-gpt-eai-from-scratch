"""Freeze effort-matched QA partitions and audit train/acceptance overlap."""
from collections import Counter,defaultdict
import hashlib
import random
from pathlib import Path
import sys

import ai_qa
import embodied_qa
from assess import norm,assess
from common import DATA,DOMAINS,dump,hash_file,read_rows,write_rows

def validate_eval(splits):
    seen=set()
    for key,rows in splits.items():
        for row in rows:
            sig=norm(row["question"])
            assert sig and sig not in seen,(key,row["id"])
            seen.add(sig)
            prototype=dict(raw={"A":"回答","C":"需补充","O":"范围外"}[row["status"]]+"："+row["gold"],eos=True,tokens=0)
            assert assess(row,prototype)["correct"],(key,row)
    pairs=Counter(r["pair"] for r in splits["test"])
    assert len(pairs)==60 and set(pairs.values())=={2}
    assert Counter(r["topic"] for r in splits["test"])=={"ai":60,"embodied":60}
    assert len(splits["boundary"])==len(splits["hard"])==24
    return seen

def grams(question):
    s=norm(question)
    return {s[i:i+3] for i in range(len(s)-2)}

def main():
    dst=DATA/"qa"
    splits={key:list(getattr(ai_qa,key.upper()))+list(getattr(embodied_qa,key.upper()))
            for key in ("dev","test","boundary","hard")}
    forbidden=validate_eval(splits)
    sigs={};purged=0;train={}
    for name,module in (("ai",ai_qa),("embodied",embodied_qa)):
        pool=[]
        for row in module.TRAIN:
            sig=norm(row["question"])
            if sig in sigs or sig in forbidden:
                purged+=1;continue
            sigs[sig]=name
            pool.append({**row,"topic":name})
        train[name]=pool
    n=min(map(len,train.values()))
    assert 1250<=n<=2500
    real=[]
    # Keep every family represented, then use a seeded draw over the remaining variants.
    for i,(topic,rows) in enumerate(train.items()):
        first={};left=[]
        for row in rows:
            if row["family"] in first:left.append(row)
            else:first[row["family"]]=row
        random.Random(781+i).shuffle(left)
        real.extend(list(first.values())+left[:n-len(first)])
    train_grams=[grams(r["question"]) for r in real]
    overlap={}
    for key,rows in splits.items():
        values=[]
        for r in rows:
            q=grams(r["question"])
            best=max((len(q&v)/len(q|v) if q|v else 0 for v in train_grams))
            values.append(dict(id=r["id"],max_jaccard=best))
        overlap[key]=dict(max=max(x["max_jaccard"] for x in values),at_or_above_point8=sum(x["max_jaccard"]>=.8 for x in values),examples=values)
    assert not any(overlap[k]["at_or_above_point8"] for k in ("test","boundary","hard")),overlap
    for key,rows in dict(train=real,**splits).items():
        write_rows(dst/(key+".jsonl"),rows)
    dump(dst/"manifest.json",dict(n=len(real),balance=dict(Counter(r["topic"] for r in real)),
        families={k:len({r["family"] for r in real if r["topic"]==k and r["status"]=="A"}) for k in DOMAINS},
        per_split={k:dict(n=len(rows),sha256=hash_file(dst/(k+".jsonl"))) for k,rows in dict(train=real,**splits).items()},
        duplicate_or_heldout_exact_dropped=purged,source_rule="records contain fact-level source URLs; no exact input overlap and no tested tri-gram similarity >= .8",
        overlap=overlap))
    print("Frozen QA",len(real),[len(splits[k]) for k in splits],flush=True)

if __name__=="__main__":main()
