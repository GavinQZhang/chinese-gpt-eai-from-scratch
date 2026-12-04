"""Recover more unique approved Chinese text while keeping encyclopedia exposure capped."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_general import (BOOKS, CACHE, DATA, GENERAL, LITERATURE, NEWS, SENTENCES,
                             WIKIPEDIA, atomic_json, hash_file, key, norm, rows, split_document)

OUT = DATA/"recovery_extension"
TRAIN_TARGETS = 94_000_538
CORE = GENERAL/"manifest.json"
SIDECAR = GENERAL/"wikisource_holdout_manifest.json"
BPE = DATA/"tokenizer.json"
ANCHOR_SOURCES = (BOOKS, NEWS, LITERATURE, WIKIPEDIA)
HELDOUT = ("dev", "test", "external", "wikisource_dev", "wikisource_test")
SEED = 61204


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signatures(text):
    clauses = {key(value) for phrase in SENTENCES.split(text) if len(value := norm(phrase)) >= 24}
    return key(norm(text)), clauses


class ReferenceIndex:
    """Exact text IDs plus shared long-clause candidates for near-copy checks."""

    def __init__(self):
        self.exact = set()
        self.clauses = defaultdict(list)
        self.counts = []

    def add(self, text):
        fingerprint, long_clauses = signatures(text)
        self.exact.add(fingerprint)
        index = len(self.counts)
        self.counts.append(len(long_clauses))
        for clause in long_clauses:
            self.clauses[clause].append(index)

    def collision(self, text):
        fingerprint, clauses = signatures(text)
        if fingerprint in self.exact:
            return "excluded_exact_text"
        candidates = Counter(i for x in clauses for i in self.clauses.get(x, ()))
        if any(n >= 2 and n / min(len(clauses), self.counts[i]) >= .8 for i, n in candidates.items()):
            return "excluded_near_text_80pct_long_clause_containment"
        return None


def check_inputs():
    core = json_read(CORE)
    sidecar = json_read(SIDECAR)
    for file, expected in core["hashes"].items():
        if hash_file(GENERAL/file) != expected:
            raise ValueError(f"Frozen original B file changed: {file}")
    for short in ("dev","test"):
        if hash_file(GENERAL/f"wikisource_{short}.jsonl") != sidecar["partitions"][short]["sha256"]:
            raise ValueError(f"Frozen Wikisource {short} changed")
    if hash_file(BPE) != core["tokenizer_sha256"]:
        raise ValueError("Tokenizer not the original frozen BPE")
    return core


def references(old_train):
    ids = {rec["id"] for rec in old_train}
    index = ReferenceIndex()
    check_counts = Counter()
    deny_ids = set(ids)
    tracked = set()
    for name in HELDOUT:
        for record in rows(GENERAL/(name+".jsonl")):
            if record["id"] in deny_ids:
                raise ValueError(f"Input heldout repeats a document id: {record['id']}")
            deny_ids.add(record["id"])
            index.add(record["text"])
            check_counts["heldout:"+name] += 1
    for source in ANCHOR_SOURCES:
        for record in rows(CACHE/f"{source}.train.jsonl"):
            if record["id"] not in ids:
                continue
            if record["id"] in tracked:
                raise ValueError("Duplicate original training id")
            tracked.add(record["id"])
            index.add(record["text"])
            check_counts["original_train:"+source] += 1
            if len(tracked) == len(ids):
                break
    if tracked != ids:
        raise ValueError("Cannot locate original train documents in deduplicated cache")
    return index, deny_ids, check_counts


def select_wiki(index, deny_ids, quota):
    encoded = CACHE/f"{WIKIPEDIA}.encoded.jsonl"
    clean = CACHE/f"{WIKIPEDIA}.train.jsonl"
    token_file = CACHE/f"{WIKIPEDIA}.u16"
    t = np.memmap(token_file, mode="r", dtype="<u2")
    tokenizer = Tokenizer.from_file(str(BPE))
    selected = []
    counts = Counter()
    n = 0
    previous_end = 0
    for text, info in zip(rows(clean),rows(encoded)):
        # Both artifacts were written in the same loop by the original build.
        offset, end = info["offset"], info["ends_at"]
        if info["id"] != text["id"] or info["url"] != text["url"] or offset != previous_end or split_document(text) != "train":
            raise ValueError(f"Original wiki encoded cache disagrees with text provenance at {info['id']}")
        if int(t[offset]) != 1 or int(t[end-1]) != 2 or end-offset != info["length"]:
            raise ValueError("Bad original Wiki token boundaries")
        previous_end = end
        counts["candidate_documents_seen"] += 1
        if info["id"] in deny_ids:
            counts["excluded_existing_B_or_heldout_id"] += 1
            continue
        if reason := index.collision(text["text"]):
            counts[reason] += 1
            continue
        if n+info["length"] > quota:
            counts["excluded_budget_document_boundary"] += 1
            continue
        if len(selected)%1024 == 0:
            independent = np.asarray([1,*tokenizer.encode(text["text"]).ids,2],dtype="<u2")
            if not np.array_equal(t[offset:end],independent):
                raise ValueError("Cache sample does not match frozen tokenizer")
            counts["independent_token_cache_samples"] += 1
        selected.append(info)
        n += info["length"]
        if len(selected) % 20000 == 0:
            print("selected independent Wikipedia",len(selected),n,flush=True)
    counts["available_cached_wikipedia_tokens"] = len(t)
    counts["selected_independent_total_positions"] = n
    counts["selected_independent_documents"] = len(selected)
    return selected, n, counts, t


def choose_replay(old_train, nonwiki_budget, approved_ranges):
    source_records = {s:[r for r in old_train if r["source"] == s] for s in ANCHOR_SOURCES[:-1]}
    total = sum(r["stream_tokens"] for s,r in approved_ranges.items() if s!=WIKIPEDIA)
    selected = []
    planned_ratio = {}
    remaining = nonwiki_budget
    for order,(source, records) in enumerate(source_records.items()):
        size = sum(r["length"] for r in records)
        if size != approved_ranges[source]["stream_tokens"]:
            raise ValueError(f"Approved replay range changed for {source}")
        proportional = nonwiki_budget*size//total
        budget = remaining if order == len(source_records)-1 else proportional
        if budget <= 0:
            raise ValueError("Insufficient non-Wikipedia replay budget")
        rounds, remaining_partial = divmod(budget,size)
        for rep in range(rounds):
            selected.extend((rep+1,r) for r in records)
        tail = random.Random(SEED+order).sample(records,len(records))
        for record in tail:
            if record["length"] <= remaining_partial:
                selected.append((rounds+1,record))
                remaining_partial -= record["length"]
        assigned = budget-remaining_partial
        remaining -= assigned
        planned_ratio[source] = dict(available_original_stream_tokens=size, intended=budget,
                                      full_cycles=rounds, continuation_positions=assigned)
    return selected, planned_ratio


def write_atomic_stream(base, wiki, replay, new, dst):
    out = dst/"train.u16"
    provenance = dst/"train_documents.jsonl"
    part = out.with_suffix(".part")
    doc_part = provenance.with_suffix(".part")
    by_source = Counter()
    counts = Counter()
    start = 0
    with part.open("wb") as stream, doc_part.open("w",encoding="utf-8") as meta:
        for old,records,stream_data in ((True,replay,base),(False,((0,r) for r in new),wiki)):
            for replicate,r in records:
                lo,hi = r["offset"],r["ends_at"]
                length = hi-lo
                if int(stream_data[lo])!=1 or int(stream_data[hi-1])!=2:
                    raise ValueError("Extension would split document boundaries.")
                stream_data[lo:hi].tofile(stream)
                meta.write(json.dumps(dict(id=r["id"],url=r["url"],source=r["source"],
                    already_consumed_in_B=old,replay_cycle=replicate,original_offset=lo,
                    offset=start,ends_at=start+length,length=length),ensure_ascii=False,separators=(",",":"))+"\n")
                counts["replayed_documents" if old else "new_documents"] += 1
                by_source[r["source"]] += length
                start += length
        stream.flush()
        os.fsync(stream.fileno())
    if start*2 != part.stat().st_size:
        raise IOError("Output volume differs from document accounting")
    wiki_share=by_source[WIKIPEDIA]/(start-1)
    if wiki_share > .65:
        raise ValueError(f"Encyclopedia exposure cap violated: {wiki_share}")
    part.replace(out)
    doc_part.replace(provenance)
    return start, by_source, counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--targets",type=int,default=TRAIN_TARGETS)
    args=parser.parse_args()
    goal=args.targets
    if goal<16384:
        raise ValueError("Insufficient recovery extension budget")
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"manifest.json").exists():
        raise FileExistsError("Recovery extension already published")
    core=check_inputs()
    old_train=list(rows(GENERAL/"train_documents.jsonl"))
    index,deny_ids,reference_counts=references(old_train)
    print("reference index",dict(reference_counts),flush=True)
    wiki_quota=(65*(goal-8192))//100
    new,wiki_positions,screening,wiki=select_wiki(index,deny_ids,wiki_quota)
    if wiki_positions<goal*.35:
        # Limit repeated non-Wikipedia exposure when much less new text is available.
        goal=min(goal,math.floor(wiki_positions/.65)+8192)
    nonwiki_goal=goal+1-wiki_positions
    replay,replay_plan=choose_replay(old_train,nonwiki_goal,core["training_source_ranges"])
    original=np.memmap(GENERAL/"train.u16",mode="r",dtype="<u2")
    n,by_source,doc_counts=write_atomic_stream(original,wiki,replay,new,OUT)
    if not 0<n-1<=goal:
        raise ValueError("Continuation volume outside its budget")
    for r in new:
        if r["id"] in deny_ids:
            raise AssertionError("Known train or heldout id in new extension")
    first_replay_token_unscored = 1
    nonwiki_prediction_count = n-wiki_positions-first_replay_token_unscored
    manifest=dict(target_requested=args.targets, stream_tokens=n,
        total_prediction_positions=n-1, unique_prediction_positions=wiki_positions,
        additional_unique_prediction_positions=wiki_positions, replay_prediction_positions=nonwiki_prediction_count,
        wikipedia_fraction_prediction_positions=wiki_positions/(n-1), source_stream_tokens=dict(by_source),
        source_prediction_positions={s:num-(s==BOOKS) for s,num in by_source.items()},
        source_documents=dict(doc_counts),
        original_general_manifest_sha256=hash_file(CORE),
        original_general_train_sha256=core["hashes"]["train.u16"], tokenizer_sha256=hash_file(BPE),
        supplemental_holdout_manifest_sha256=hash_file(SIDECAR),
        original_frozen_holdout_unchanged=True, 
        original_B_unique_prediction_positions=core["unique_prediction_positions"],
        cumulative_independent_if_main_uses_full_streams=core["unique_prediction_positions"]+wiki_positions,
        mandatory_replay=True, replay_plan=replay_plan, duplicate_screening=dict(screening),
        reference_document_counts=dict(reference_counts), train_sha256=hash_file(OUT/"train.u16"),
        train_document_provenance_sha256=hash_file(OUT/"train_documents.jsonl"),
        wiki_cache_hashes={name:hash_file(CACHE/name) for name in ["wikipedia.train.jsonl","wikipedia.encoded.jsonl","wikipedia.u16"]},
        format="Unsegmented <u2 stream with BOS/EOS for every document. First BOS excluded from target counts.",
        replay_seed=SEED,
        policy="New Wikipedia documents drawn only from original deduplicated training candidate pool. "
               "Exclude all original B train IDs, core and supplemental heldout IDs, exact normalized text and anchored "
               ">=80% shared long-clause document containment against those reference texts. All replay is licensed non-Wikipedia."
               " Prior exact and anchored candidate dedup does not exhaust semantic paraphrases.")
    atomic_json(OUT/"manifest.json",manifest)
    print("RECOVERY_EXTENSION_READY",dict(tokens=n-1,new=wiki_positions,replay=nonwiki_prediction_count,
          wiki_share=manifest["wikipedia_fraction_prediction_positions"],docs=dict(doc_counts)),flush=True)


if __name__ == "__main__":
    main()
