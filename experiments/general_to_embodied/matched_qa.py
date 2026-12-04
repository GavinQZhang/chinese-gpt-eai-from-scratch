"""Analysis-only comparison at the same final SFT step; selection stays sealed."""
from collections import Counter
import math
from common import DATA,RUNS,RESULTS,SFT_STEPS,load,dump,read_rows,write_rows,hash_file
from assess import summarize
from train_chain import model,tokenizer,qa_gen

def main():
    frozen=load(RESULTS/"locked_acceptance.json")
    split="test";data=DATA/"qa"/(split+".jsonl")
    assert hash_file(data)==frozen["frozen"][split]
    orig=list(read_rows(data))
    outputs={}
    t=tokenizer()
    for arm in ("sft_from_base","sft_from_dapt"):
        path=RUNS/arm/(f"step{SFT_STEPS}.pt")
        live=hash_file(path)
        if live==frozen["stage_weights"][arm]:
            rows=list(read_rows(RESULTS/arm/(split+".jsonl")))
        else:
            m=model(path);rows=qa_gen(m,t,orig);del m
        outputs[arm]=rows
        write_rows(RESULTS/"qa_matched_final"/(arm+".jsonl"),rows)
    aa,bb=outputs.values()
    assert [r["id"] for r in aa]==[r["id"] for r in bb]
    count=Counter((a["correct"],b["correct"]) for a,b in zip(aa,bb))
    only_a=count[True,False];only_b=count[False,True];N=only_a+only_b
    p=min(1,2*sum(math.comb(N,k) for k in range(min(only_a,only_b)+1))/(2**N))
    dump(RESULTS/"qa_matched_final.json",dict(step=SFT_STEPS,analysis_only=True,
        models={key:summarize(data) for key,data in outputs.items()},
        both_correct=count[True,True],base_only=only_a,dapt_only=only_b,both_wrong=count[False,False],
        paired_question_discordance_p_unadjusted=p,
        caution="exploratory question-level p-value; paraphrase-pair dependence precludes an independent-sample inference"))
    print("Matched QA 1200", {k:summarize(v)["correct"] for k,v in outputs.items()},flush=True)

if __name__=="__main__":
    main()
