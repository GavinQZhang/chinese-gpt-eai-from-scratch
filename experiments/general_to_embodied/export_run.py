"""Export model-only phase assets and a separate reproducibility archive."""
from pathlib import Path
import shutil
import sys
import zipfile
import torch

from common import HERE,ROOT,DATA,RUNS,RESULTS,TOKENIZER,load,dump,hash_file

D=HERE/"delivery"
RUNTIME=D/"runtime"
PROD=D/"gpt_workflow_experimental.zip"
EVIDENCE=D/"gpt_workflow_evidence.zip"
DATA_BUNDLE=D/"gpt_frozen_training_data.zip"

def export_models():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    b=load(RUNS/"base_selection.json")
    d=load(RUNS/"dapt_selection.json")["best"]
    s=load(RUNS/"sft_selection.json")["best"]
    model_paths={"base.pt":b,"domain.pt":d,"qa.pt":s}
    tokenizer_hash=hash_file(TOKENIZER); files={}
    for name,target in model_paths.items():
        p=RUNTIME/name
        ck=torch.load(target["path"],map_location="cpu",weights_only=False)
        assert ck["tokenizer"]==tokenizer_hash
        torch.save({k:ck[k] for k in ("model","architecture","tokenizer","step")},p)
        files[name]=dict(sha256=hash_file(p),source_checkpoint_sha256=hash_file(target["path"]),step=ck["step"])
    shutil.copy2(TOKENIZER,RUNTIME/"tokenizer.json")
    files["tokenizer.json"]=dict(sha256=tokenizer_hash)
    dump(RUNTIME/"manifest.json",dict(assets=files,release=load(RESULTS/"release.json")))
    (RUNTIME/"SHA256SUMS").write_text("\n".join(v["sha256"]+"  "+k for k,v in files.items())+"\n")
    (RUNTIME/"requirements.txt").write_text("torch>=2.7,<2.8\ntokenizers>=0.21,<0.23\n")
    for name in ("ask.py","runtime.py","README.md","sample_questions.jsonl"):
        shutil.copy2(HERE/name,RUNTIME/name)
    shutil.copytree(ROOT/"model",RUNTIME/"model",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    files={p.relative_to(RUNTIME).as_posix():p for p in RUNTIME.rglob("*") if p.is_file()}
    bundle(PROD,files,1)

def bundle(path,files,level):
    dest=path.with_suffix(".tmp")
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=level) as z:
        for arc,p in sorted(files.items()):z.write(p,arc)
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    dest.replace(path)

def evidence():
    evidence={}
    data={}
    def add(p,dest=evidence):
        if p.is_file():dest[p.relative_to(HERE).as_posix()]=p
    for ext in ("*.py","*.sh","*.md","*.jsonl"):
        for p in HERE.glob(ext):add(p)
    for folder in (RESULTS,HERE/"logs",RUNS):
        for p in folder.rglob("*"):
            if "__pycache__" not in p.parts and p.suffix in (".json",".jsonl",".png",".csv",".log",".md"):
                add(p)
    for folder in (DATA/"general",DATA/"domain",DATA/"qa"):
        for p in folder.iterdir():
            if p.is_file() and (p.suffix in (".json",".md") or folder==DATA/"qa" or "heldout" in p.name):add(p)
            if p.is_file() and (p.suffix in (".u16",".json",".jsonl",".gz",".txt",".md")):add(p,data)
    for p in (DATA/"domain/source_notices").rglob("*"):
        add(p);add(p,data)
    for p in (ROOT/"model").glob("*.py"):
        evidence["model/"+p.name]=p
    add(TOKENIZER,data)
    # Stable chapter-level provenance for raw Wikisource and Wikimedia dump revisions remains in manifests.
    bundle(EVIDENCE,evidence,3);bundle(DATA_BUNDLE,data,3)

if __name__=="__main__":
    D.mkdir(exist_ok=True)
    if "--models-only" in sys.argv:export_models()
    elif "--evidence-only" in sys.argv:evidence()
    else:export_models();evidence()
    files=[p for p in (PROD,EVIDENCE,DATA_BUNDLE) if p.exists()]
    (D/"SHA256SUMS").write_text("\n".join(hash_file(p)+"  "+p.name for p in files)+"\n")
