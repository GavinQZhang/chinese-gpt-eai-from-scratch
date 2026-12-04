"""Frozen experiment paths, JSON, and new GPT configuration."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from model.gpt import Config

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
DATA=HERE/"data"
RUNS=HERE/"runs"
RESULTS=HERE/"results"
TOKENIZER=DATA/"tokenizer.json"
ARCH=asdict(Config(width=512,layers=10,heads=8,ffn=2048,context=512))
CTX=ARCH["context"]
BATCH=16
MAX_NEW=112
SEED=413
DAPT_TARGETS=5_000_000
SFT_STEPS=1200
DOMAINS=("ai","embodied")
SOURCES=("general","external","ai","embodied")

def hash_file(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))

def dump(path,obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    q.replace(p)

def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)

def write_rows(path,rows):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix(p.suffix+".tmp")
    with q.open("w",encoding="utf-8",newline="\n") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    q.replace(p)
