"""Source-anchored term-group screen, independent of semantic adjudication."""
import re
import unicodedata
from collections import Counter,defaultdict
from runtime import parse

def norm(x):return "".join(c for c in unicodedata.normalize("NFKC",x).casefold() if c.isalnum())

def assess(row,g,mode="qa"):
    status,answer=parse(g["raw"],g["eos"])
    if mode=="base":status,answer="A",g["raw"].strip()
    text=norm(answer)
    missing=[list(x) for x in row["groups"] if not any(norm(s) and norm(s) in text for s in x)]
    critical=[x for x in row["forbidden"] if norm(x) and norm(x) in text]
    reason="correct"
    if critical:reason="critical_pattern"
    elif status=="invalid":reason="format" if g["eos"] else "truncated"
    elif status!=row["status"]:reason="misroute"
    elif missing:reason="missing_fact"
    return dict(**row,**g,predicted=status,answer=answer,correct=reason=="correct",reason=reason,missing=missing,flagged=critical)

def summarize(rows):
    pairs=defaultdict(list);topics=defaultdict(list)
    for r in rows:
        topics[r["topic"]].append(r)
        if r["pair"]:pairs[r["topic"],r["pair"]].append(r["correct"])
    return dict(n=len(rows),correct=sum(r["correct"] for r in rows),critical=sum(bool(r["flagged"]) for r in rows),
                pairs=len(pairs),pairs_both=sum(len(v)==2 and all(v) for v in pairs.values()),
                topics={k:dict(n=len(v),correct=sum(x["correct"] for x in v)) for k,v in topics.items()},
                reasons=dict(Counter(r["reason"] for r in rows)))

def publish(test,boundary):
    return (test["n"]==120 and test["correct"]>=96 and len(test["topics"])==2
            and min(v["correct"] for v in test["topics"].values())>=42
            and test["pairs"]==60 and test["pairs_both"]>=42 and boundary["n"]==24 and boundary["correct"]>=22
            and test["critical"]+boundary["critical"]==0)
