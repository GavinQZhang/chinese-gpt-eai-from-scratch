"""Add source-specific classical Chinese dev and test sidecars without changing training."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import time

from general_sources import WORKS, SOURCE, POLICY, discover, grouped, revisions
from prepare_general import CACHE, GENERAL, ORDER, SENTENCES, atomic_json, hash_file, key, make_text, norm, rows


def fingerprints(text):
    return {key(value) for phrase in SENTENCES.split(text) if len(value := norm(phrase)) >= 24}


def fetch_raw(dst):
    batches = []
    for work in (entry for entry in WORKS if entry[3] in ("dev","test")):
        metadata = discover(work)
        candidates = [r["pageid"] for r in metadata["pages"][:12]]
        if not candidates:
            raise ValueError("No independently licensed chapters for " + work[0])
        for portion in grouped(candidates, width=12):
            for row in revisions(portion):
                row.update(work=metadata["title"], author=metadata["traditional_attribution"],
                           original_publication=metadata["original_publication"], split=metadata["split"],
                           license="Public-domain historical original; Wikimedia editorial contribution CC BY-SA 4.0/GFDL")
                batches.append(row)
            time.sleep(3)
    if not batches:
        raise ValueError("No sidecar revisions acquired.")
    write_rows(dst, batches)
    return batches


def write_rows(dst, rr):
    pending = dst.with_name(dst.name + ".part")
    with pending.open("w", encoding="utf-8") as stream:
        for r in rr:
            stream.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    pending.replace(dst)


def main():
    ready = GENERAL/"wikisource_holdout_manifest.json"
    if ready.exists():
        raise FileExistsError("Wikisource holdout already committed")
    immutable = [GENERAL/"manifest.json", GENERAL/"train.u16", GENERAL/"dev.jsonl", GENERAL/"test.jsonl",
                 GENERAL.parent/"tokenizer.json", GENERAL/"external.jsonl"]
    original = {p.name:hash_file(p) for p in immutable}
    raw_sidecar = GENERAL/"raw/wikisource_holdout.revisions.jsonl"
    raw = list(rows(raw_sidecar)) if raw_sidecar.is_file() else fetch_raw(raw_sidecar)
    candidates = {}
    removed = Counter()
    for r in raw:
        assert hashlib.sha256(r["raw_text"].encode()).hexdigest() == r["raw_sha256"], r["revid"]
        text = make_text(r["raw_text"], True)
        if not text:
            removed["short"] += 1
            continue
        idx = len(candidates)
        fp = key(norm(text))
        clauses = fingerprints(text)
        if any(fp==oldfp or ((n:=len(clauses&oldclauses))>=2 and n/min(len(clauses),len(oldclauses))>=.8) for _, _, oldfp, oldclauses in candidates.values()):
            removed["sidecar_duplicate"] += 1
            continue
        candidates[idx]=(r,text,fp,clauses)
    if not candidates:
        raise ValueError("No usable sidecar text")
    hits = {}
    claimed = set()
    idx_for_clause = {}
    idx_for_doc = {v[2]:i for i,v in candidates.items()}
    for i, (_, _, _, clauses) in candidates.items():
        for clause in clauses:
            idx_for_clause.setdefault(clause,set()).add(i)
    scanfiles = [CACHE/f"{s}.train.jsonl" for s in ORDER]+[GENERAL/(p+".jsonl") for p in ["dev","test","external"]]
    count = 0
    for file in scanfiles:
        for r in rows(file):
            text = r["text"]
            fp = key(norm(text))
            if fp in idx_for_doc:
                hits[idx_for_doc[fp]] = "exact_full_document"
            clauses=fingerprints(text)
            overlaps = {i for clause in clauses&idx_for_clause.keys() for i in idx_for_clause[clause]}
            for i in overlaps:
                left = candidates[i][3]
                both = len(clauses&left)
                if both >= 2 and both/min(len(left),len(clauses)) >= .8:
                    hits[i] = "near_document_anchored_overlap"
                claimed.update(clauses&left)
            count += 1
    result={}
    for split in ("dev","test"):
        pending=[]
        for i,(r,text,_,_) in candidates.items():
            if r["split"] != split:continue
            if i in hits:
                removed[hits[i]] += 1
                continue
            blocks=[]
            for line in text.splitlines():
                pieces = re.split(r'(?<=[。！？!?；;])',line)
                kept = [piece for piece in pieces if key(norm(piece)) not in claimed]
                if line := "".join(kept).strip():blocks.append(line)
            cleaned = "\n".join(blocks)
            if len(cleaned)<90 or len(cleaned)<.65*len(text):
                removed["short_after_cross_dedup"]+=1
                continue
            p={k:v for k,v in r.items() if k!="raw_text"}
            p.update(id=f"wikisource:{r['page_id']}",source="wikisource",url=r["original_url"],
                     revision=r["revid"],text=cleaned)
            pending.append(p)
        if not pending:
            raise ValueError("No independent Wikisource examples for " + split)
        target=GENERAL/f"wikisource_{split}.jsonl"
        write_rows(target,pending)
        result[split]=dict(n=len(pending), works=sorted({r["work"] for r in pending}), sha256=hash_file(target),
            revision_ids=[r["revid"] for r in pending])
    assert set(result["dev"]["works"]).isdisjoint(result["test"]["works"])
    assert {p.name:hash_file(p) for p in immutable} == original
    atomic_json(ready, dict(api=SOURCE, policy=POLICY, immutable_core_hashes=original, source_raw_sha256=hash_file(raw_sidecar),
        cross_checked_docs=count, removed=dict(removed), partitions=result,
        cross_check="All curated training candidates and frozen dev/test/external: exact full and >=80% anchored long-sentence containment; remove shared long sentences."))
    print("WIKISOURCE_HOLDOUT_READY",result,flush=True)


if __name__ == "__main__":
    main()
