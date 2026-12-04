"""Exercise the public Linux CPU CLI with subprocesses and retained stdout."""
import subprocess
import time
from shared import *


def main():
    directory=HERE/"results/runtime_check"
    directory.mkdir(parents=True,exist_ok=True)
    question=rows(HERE/"research/questions.jsonl")[0]["question"]
    queries=[dict(id="same",question=question),dict(id="too_long",question="人工智能"*5000)]
    jsonl(directory/"questions.jsonl",queries)
    checkpoint=RUNS/"L_50M_seed17/sft/final.pt"
    command=[sys.executable,"-B",str(HERE/"infer.py"),"--size","L","--checkpoint",str(checkpoint),"--device","cpu"]
    records=[]
    for mode,args,stdin in (
        ("single",["--question",question],None),
        ("batch",["--batch",str(directory/"questions.jsonl"),"--output",str(directory/"batch_answers.jsonl")],None),
        ("interactive",[],question+"\n/exit\n")):
        started=time.perf_counter()
        result=subprocess.run(command+args,input=stdin,text=True,encoding="utf-8",capture_output=True,cwd=HERE,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONIOENCODING="utf-8"),timeout=120)
        wall=time.perf_counter()-started
        (directory/f"{mode}.stdout.log").write_text(result.stdout,encoding="utf-8")
        (directory/f"{mode}.stderr.log").write_text(result.stderr,encoding="utf-8")
        assert result.returncode==0,(mode,result.stderr)
        if mode=="batch":answers=rows(directory/"batch_answers.jsonl")
        else:answers=[json.loads(result.stdout[result.stdout.index("{"):].splitlines()[0])]
        records.append(dict(mode=mode,process_wall_s=wall,answers=answers,returncode=result.returncode))
    answers=[r["answers"][0] for r in records]
    assert len({a["raw"] for a in answers})==1
    assert records[1]["answers"][1]["status"]=="input_error"
    old=rows(RUNS/"L_50M_seed17/answers.jsonl")[0]
    dump(directory/"summary.json",dict(platform=sys.platform,device="cpu",checkpoint=str(checkpoint),
        checkpoint_sha256=sha(checkpoint),tokenizer_sha256=TOKENIZER_SHA,question=question,
        routes_identical=True,overlength_input_explicit_error=True,
        same_raw_as_research_cuda=old["raw"]==answers[0]["raw"],research_cuda_raw=old["raw"],
        timing_note="Subprocess cold wall includes interpreter/model load/generation; no OS page-cache flush. Per-answer elapsed_s is generation wrapper time.",
        runs=records))
    print("CPU single/batch/interactive routes identical; overlength error passed.")


if __name__=="__main__":main()
