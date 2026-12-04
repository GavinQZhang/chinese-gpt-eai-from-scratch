"""Explicit paths and deterministic I/O for the scale experiment."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import os
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "experiments/general_to_embodied"
DATA = OLD / "data"
FROZEN = HERE / "frozen"
RUNS = HERE / "runs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))
from model.gpt import GPT, Config
from runtime import encode, generate_batch, parse, STATUS
from tokenizers import Tokenizer

TOKENIZER_SHA = "0c2dac9f5aba0ef64de9bcff36fa32e978daa4ed8babd85441ddbbefb7c42f22"
SEEDS = (17, 43, 97)
ARCHS = {
    "S": asdict(Config(context=512, width=384, layers=8, heads=6, ffn=1536)),
    "L": asdict(Config(context=512, width=512, layers=10, heads=8, ffn=2048)),
}
PARAMS = {"S": 17538816, "L": 35981312}
STEPS = {"25M": 3051, "50M": 6102}
BATCH, CONTEXT = 16, 512

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def jsonl(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    os.replace(tmp, path)

def tokenizer():
    assert sha(DATA / "tokenizer.json") == TOKENIZER_SHA
    return Tokenizer.from_file(str(DATA / "tokenizer.json"))

def get_model(size, device="cuda", checkpoint=None, seed=17):
    torch.manual_seed(seed)
    model = GPT(Config(**ARCHS[size])).to(device)
    assert sum(p.numel() for p in model.parameters()) == PARAMS[size]
    assert model.head.weight is model.token.weight
    if checkpoint:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert ck["architecture"] == ARCHS[size] and ck["tokenizer"] == TOKENIZER_SHA
        model.load_state_dict(ck["model"])
    return model

def encode_sft(tok, row):
    prefix = encode(tok, row["question"])
    answer = tok.encode(STATUS[row["status"]] + "：" + row["answer"]).ids + [2]
    assert len(answer) <= 112 and len(prefix) + len(answer) - 1 <= CONTEXT
    return prefix + answer[:-1], [-100] * (len(prefix) - 1) + answer

def sft_batch(items, device="cuda"):
    width = max(len(x) for x, y in items)
    x = np.zeros((len(items), width), dtype=np.int64)
    y = np.full_like(x, -100)
    for j, (a, b) in enumerate(items):
        x[j, :len(a)], y[j, :len(b)] = a, b
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

def code_hashes():
    paths = list(HERE.glob("*.py")) + list((ROOT / "model").glob("*.py"))
    paths += [OLD / "runtime.py", OLD / "lm_eval.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}

def verify_lock():
    lock = read(HERE / "protocol.json")
    for name, digest in lock["assets"].items():
        assert sha(ROOT / name) == digest, f"Frozen asset changed: {name}"
    for name, digest in lock["training_code"].items():
        assert sha(ROOT / name) == digest, f"Frozen code changed: {name}"
    return sha(HERE / "protocol.json")
