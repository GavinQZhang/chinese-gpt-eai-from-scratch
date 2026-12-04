"""Verify cap, tokenizer identity, and document boundary/heldout invariants of the frozen stream."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare_general import DATA, GENERAL, WIKIPEDIA, VOYAGE, atomic_json, hash_file, key, norm, rows, split_document


def verify():
    m = json.loads((GENERAL / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in m["hashes"].items():
        assert hash_file(GENERAL / name) == expected, name
    tokenizer_path = DATA / "tokenizer.json"
    assert hash_file(tokenizer_path) == m["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(tokenizer_path))
    assert tok.get_vocab_size() == 8192
    tokens = np.memmap(GENERAL / "train.u16", dtype="<u2", mode="r")
    assert len(tokens) == m["stream_tokens"] == 1+m["unique_prediction_positions"]
    assert np.max(tokens) < 8192 and np.min(tokens) > 0
    assert m["replay_prediction_positions"] == 0
    source_tokens = Counter()
    source_documents = Counter()
    all_train_ids = set()
    end = 0
    for r in rows(GENERAL / "train_documents.jsonl"):
        assert r["id"] not in all_train_ids and r["offset"] == end
        all_train_ids.add(r["id"])
        end = r["ends_at"]
        assert r["length"] == end-r["offset"] and int(tokens[end-1]) == 2 and int(tokens[r["offset"]]) == 1
        source_tokens[r["source"]] += r["length"]
        source_documents[r["source"]] += 1
    assert end == len(tokens)
    assert len(source_tokens) >= 3 and VOYAGE not in source_tokens
    assert source_tokens[WIKIPEDIA] / (len(tokens)-1) <= .65
    assert all(r["stream_tokens"] == source_tokens[s] for s, r in m["training_source_ranges"].items())
    seen_heldout = set()
    seen_fingerprints = set()
    result = {}
    for split in ["dev", "test", "external"]:
        sources = Counter()
        targeted_tokens = 0
        for r in rows(GENERAL / (split + ".jsonl")):
            assert split_document(r) == split
            fp = key(norm(r["text"]))
            assert r["id"] not in all_train_ids and r["id"] not in seen_heldout and fp not in seen_fingerprints
            seen_heldout.add(r["id"])
            seen_fingerprints.add(fp)
            sources[r["source"]] += 1
            targeted_tokens += len(tok.encode(r["text"]).ids)+1
        assert sources and sum(sources.values()) == m["heldout_dataset_documents"][split]
        result[split] = dict(sources=sources, target_tokens=targeted_tokens)
    assert set(result["external"]["sources"]) == {VOYAGE}
    atomic_json(GENERAL / "verification.json", dict(all_file_hashes_match=True, unique_training_documents=len(all_train_ids),
        all_train_document_boundaries_match=True, training_and_heldout_ids_disjoint=True, heldout_text_hashes_disjoint=True,
        source_training_tokens=source_tokens, source_training_documents=source_documents, heldout=result,
        wikipedia_fraction=source_tokens[WIKIPEDIA] / (len(tokens)-1)))
    print("verified", len(tokens), dict(source_tokens), {p:dict(x["sources"]) for p,x in result.items()}, flush=True)


if __name__ == "__main__":
    verify()
