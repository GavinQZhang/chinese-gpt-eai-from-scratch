"""Generate locked candidates on fixed slices and the independently frozen research bank."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import gc
import time
from shared import *
from lm_eval import suite
from torch.nn import functional as F

@torch.inference_mode()
def instruction_ce(model, tok):
    samples=[]
    for row in rows(DATA/"qa/dev.jsonl"):
        samples.append(encode_sft(tok,dict(row,answer=row.get("answer",row.get("gold")))))
    total=0.;count=0
    for start in range(0,len(samples),16):
        x,y=sft_batch(samples[start:start+16])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100,reduction="sum")
        total+=loss.item();count+=int((y!=-100).sum())
    return dict(ce=total/count,targets=count,split_sha256=sha(DATA/"qa/dev.jsonl"),teacher_forced=True)

def main():
    lock=verify_lock()
    assert (HERE/"training_complete.json").exists()
    questions=rows(HERE/"research/questions.jsonl")
    tok=tokenizer()
    tests=read(FROZEN/"lm_test.json")
    all_runs=[]
    for budget in ("50M","25M"):
        for seed in SEEDS:
            for size in ("S","L"):
                run=RUNS/f"{size}_{budget}_seed{seed}"
                records=[]
                meta=dict(protocol_sha256=lock,questions_sha256=sha(HERE/"research/questions.jsonl"),
                          generation_code={"infer.py":sha(HERE/"infer.py"),"runtime.py":sha(OLD/"runtime.py")},
                          evaluation_code_sha256=sha(__file__),
                          size=size,budget=budget,seed=seed,greedy=True,max_new_tokens=112)
                for stage in ("base","dapt","sft"):
                    path=run/stage/"final.pt"
                    output=run/stage/"evaluation.json"
                    identity=dict(**meta,checkpoint_sha256=sha(path))
                    if output.exists():
                        value=read(output)
                        assert value["identity"]==identity
                        if stage=="sft":records=rows(run/"answers.jsonl")
                        continue
                    model=get_model(size,checkpoint=path).eval()
                    start=time.perf_counter()
                    lm=suite(model,tok,tests)
                    dev_qa=instruction_ce(model,tok)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    if stage=="sft":
                        # Exact single-question public CLI path, same function for every arm.
                        from infer import answer
                        for q in questions:
                            torch.cuda.synchronize()
                            start=time.perf_counter()
                            g=answer(model,tok,q["question"])
                            torch.cuda.synchronize()
                            g["elapsed_s"]=time.perf_counter()-start
                            records.append(dict(**q,**g,checkpoint_sha256=identity["checkpoint_sha256"]))
                        jsonl(run/"answers.jsonl",records)
                    dump(output,dict(identity=identity,lm=lm,instruction_dev=dev_qa,lm_and_instruction_elapsed_s=elapsed,
                        raw_answers_sha256=sha(run/"answers.jsonl") if stage=="sft" else None))
                    del model
                    gc.collect();torch.cuda.empty_cache()
                all_runs.append(dict(**meta,raw_answers_sha256=sha(run/"answers.jsonl")))
                print("EVALUATED",size,budget,seed,len(records),flush=True)
    dump(HERE/"evaluations_complete.json",dict(protocol_sha256=lock,runs=all_runs))

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    main()
