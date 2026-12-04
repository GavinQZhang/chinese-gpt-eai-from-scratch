"""Deduplicate identical question+raw answers and prepare anonymous evaluation packets."""
import csv
import hashlib
import random
from collections import defaultdict
from shared import *

def main():
    complete=read(HERE/"evaluations_complete.json")
    indexed=defaultdict(list)
    unique={}
    for entry in complete["runs"]:
        run=f"{entry['size']}_{entry['budget']}_seed{entry['seed']}"
        raw=RUNS/run/"answers.jsonl"
        assert sha(raw)==entry["raw_answers_sha256"]
        for r in rows(raw):
            key=hashlib.sha256(json.dumps([r["id"],r["raw"],r["eos"]],ensure_ascii=False).encode()).hexdigest()
            unique[key]={k:r[k] for k in ("id","question","topic","split","family","reference","source_keys","expected_status","status","raw","eos")}
            indexed[key].append(run)
    order=list(unique)
    random.Random(20261204).shuffle(order)
    packets=[];mapping={}
    sources=read(HERE/"research/sources.json")
    for i,key in enumerate(order,1):
        unit=f"u{i:04d}"
        packets.append(dict(unit=unit,**unique[key]))
        mapping[unit]=dict(signature=key,runs=indexed[key])
    jsonl(HERE/"review/units.jsonl",packets)
    dump(HERE/"review/key.json",mapping)
    for name in ("reviewer_A.csv","reviewer_B.csv"):
        with (HERE/"review"/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["unit","question","raw","expected_status","reference","source_urls","verdict","critical","reason"])
            w.writeheader()
            for r in packets:
                item={k:r[k] for k in ("unit","question","raw","expected_status","reference")}
                links=[]
                for family in r["source_keys"]:
                    links.append(sources[family]["source"])
                    if sources[family]["primary_supplement"]:
                        links.append(sources[family]["primary_supplement"]["url"])
                item["source_urls"]=" | ".join(dict.fromkeys(links)) or "research/SCORING.md"
                w.writerow(item)
    dump(HERE/"review/packet_manifest.json",dict(units=len(packets),output_records=sum(map(len,indexed.values())),
        units_sha256=sha(HERE/"review/units.jsonl"),key_sha256=sha(HERE/"review/key.json"),
        human_reviews_received=0,source_index_sha256=sha(HERE/"research/sources.json"),
        rubric_sha256=sha(HERE/"research/SCORING.md")))
    print("Anonymous units",len(packets),"raw records",sum(map(len,indexed.values())),flush=True)

if __name__=="__main__":
    main()
