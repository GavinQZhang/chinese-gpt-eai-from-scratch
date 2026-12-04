"""Prepare training-only schedules and frozen LM slices, without model training."""
import math
from collections import Counter
from shared import *

def save_array(name, value):
    path = FROZEN / name
    np.save(path, value)
    return sha(path)

def prepare():
    assert not (HERE / "protocol.json").exists(), "Already locked"
    FROZEN.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    manifest = read(DATA / "general/manifest.json")
    assert sha(DATA / "general/train.u16") == manifest["hashes"]["train.u16"]
    sources = read(DATA / "general/train_sources.json")
    available = {}
    for name, source in sources.items():
        first, end = source["first_token"], source["end_token_exclusive"]
        starts = np.arange(math.ceil(first / 512) * 512, end - 512, 512, dtype=np.int64)
        available[name] = starts
    n = 48816
    proportions = {k: v["eligible_next_token_positions"] / manifest["unique_prediction_positions"] for k, v in sources.items()}
    quota = {k: int(n * f) for k, f in proportions.items()}
    for name in sorted(quota, key=lambda k: -(n * proportions[k] - quota[k]))[:n - sum(quota.values())]:
        quota[name] += 1
    rng = np.random.default_rng(20261204)
    pool = np.concatenate([rng.choice(available[k], quota[k], replace=False) for k in sorted(available)])
    assert len(np.unique(pool)) == n
    save_array("general_pool.npy", pool)
    corpus = {}
    for scope in ("ai", "embodied"):
        array_path = FROZEN / (scope + ".u16")
        with array_path.open("wb") as f:
            for row in rows(DATA / "domain" / (scope + "_train.jsonl")):
                np.asarray([1] + tok.encode(row["text"]).ids + [2], dtype="<u2").tofile(f)
        corpus[scope] = np.memmap(array_path, mode="r", dtype="<u2")
    corpus["general"] = np.memmap(DATA / "general/train.u16", mode="r", dtype="<u2")
    sft = [encode_sft(tok, x) for x in rows(DATA / "qa/train.jsonl")]
    sample_checks = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(pool), rng.permutation(pool)])
        save_array(f"general_{seed}.npy", order)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 100]))
        src, pos = [], []
        for i, (name, count) in enumerate([("ai", 3906), ("embodied", 3906), ("general", 1953)]):
            maximum = (len(corpus[name]) - 1) // 512
            samples = []
            while len(samples) < count:
                samples.extend(rng.permutation(maximum)[:min(count-len(samples), maximum)].tolist())
            src.extend([i] * count)
            pos.extend([j * 512 for j in samples])
        perm = rng.permutation(len(src))
        dapt = np.stack([np.asarray(src)[perm], np.asarray(pos)[perm]], axis=1)
        save_array(f"dapt_{seed}.npy", dapt)
        rng = np.random.default_rng(seed)
        seq = np.concatenate([rng.permutation(len(sft)) for _ in range(math.ceil(1200 * 16 / len(sft)))])[:1200*16]
        save_array(f"sft_{seed}.npy", seq)
        dig = hashlib.sha256()
        targets = positions = 0
        for start in range(0, len(seq), 16):
            x, y = sft_batch([sft[i] for i in seq[start:start+16]], "cpu")
            dig.update(y.numpy().astype("<i8").tobytes())
            targets += int((y != -100).sum())
            positions += int(y.numel())
        sample_checks[str(seed)] = dict(sft_supervised=targets, sft_processed=positions,
            sft_masks_sha256=dig.hexdigest(), dapt_unique_positions={
                name: int(len(np.unique(dapt[dapt[:,0] == i,1])) * 512)
                for i, name in enumerate(["ai", "embodied", "general"])})
    # Reuse exactly the published fixed LM slices; does not read the QA release exam.
    from lm_eval import spans
    old = Tokenizer.from_file(str(ROOT / "data/tokenizer/bpe.json"))
    for split in ("dev", "test"):
        slices = spans(("general", "external", "ai", "embodied"), split, tok, old)
        dump(FROZEN / f"lm_{split}.json", slices)
    dump(FROZEN / "training_manifest.json", dict(quota=quota, available={k:len(v) for k,v in available.items()},
        independent_general_targets=48816*512, long_repeated_targets=48816*512,
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in [
            DATA/"general/train.u16", DATA/"general/train_sources.json", DATA/"general/manifest.json",
            DATA/"domain/ai_train.jsonl", DATA/"domain/embodied_train.jsonl",
            DATA/"domain/manifest.json", DATA/"qa/train.jsonl", DATA/"tokenizer.json"]},
        sample_checks=sample_checks))
    print("Schedules ready", quota, sample_checks, flush=True)

if __name__ == "__main__":
    prepare()
