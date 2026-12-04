"""Independently verify every recovery stream copy and document boundary."""
from collections import Counter

import numpy as np

from prepare_extension import OUT, HELDOUT, json_read
from prepare_general import CACHE, GENERAL, atomic_json, hash_file, rows


def verify():
    manifest = json_read(OUT / "manifest.json")
    assert hash_file(OUT / "train.u16") == manifest["train_sha256"]
    assert hash_file(OUT / "train_documents.jsonl") == manifest["train_document_provenance_sha256"]
    old = np.memmap(GENERAL / "train.u16", dtype="<u2", mode="r")
    wiki = np.memmap(CACHE / "wikipedia.u16", dtype="<u2", mode="r")
    new = np.memmap(OUT / "train.u16", dtype="<u2", mode="r")
    assert new.size == manifest["stream_tokens"] and int(new.min()) > 0 and int(new.max()) < 8192

    trained = {row["id"] for row in rows(GENERAL / "train_documents.jsonl")}
    heldout = {row["id"] for split in HELDOUT for row in rows(GENERAL / (split + ".jsonl"))}
    assert not trained & heldout
    new_wiki = set()
    end = 0
    source_tokens, token_counts, documents = Counter(), Counter(), Counter()
    for row in rows(OUT / "train_documents.jsonl"):
        start, stop, origin = row["offset"], row["ends_at"], row["original_offset"]
        size = stop - start
        assert start == end and row["length"] == size and size > 1
        assert int(new[start]) == 1 and int(new[stop - 1]) == 2
        source, doc_id = row["source"], row["id"]
        replay = row["already_consumed_in_B"]
        if replay:
            assert source != "wikipedia" and doc_id in trained
        else:
            assert source == "wikipedia" and doc_id not in trained and doc_id not in heldout
            assert doc_id not in new_wiki
            new_wiki.add(doc_id)
        reference_stream = old if replay else wiki
        assert np.array_equal(new[start:stop], reference_stream[origin:origin + size])
        token_counts["non_wiki_replay" if replay else "new_wiki"] += size
        source_tokens[source] += size
        documents["replayed_documents" if replay else "new_documents"] += 1
        end = stop
    assert end == new.size
    assert token_counts["new_wiki"] == manifest["additional_unique_prediction_positions"]
    assert token_counts["non_wiki_replay"] - 1 == manifest["replay_prediction_positions"]
    assert source_tokens == manifest["source_stream_tokens"] and documents == manifest["source_documents"]
    atomic_json(OUT / "verification.json", dict(
        all_files_hash_verified=True, full_document_copy_verified=True, all_BOS_EOS_boundaries_verified=True,
        no_new_wikipedia_id_repeats_or_B_heldout_overlap=True, by_source_document_stream_tokens=source_tokens,
        unique_new_document_ids=len(new_wiki), heldout_ids=len(heldout), verified_docs=documents,
        full_stream_tokens=end))
    print("RECOVERY_EXTENSION_VERIFIED", len(new_wiki), end, flush=True)


if __name__ == "__main__":
    verify()
