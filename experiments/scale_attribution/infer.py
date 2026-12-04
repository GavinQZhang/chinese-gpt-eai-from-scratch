"""One frozen greedy path for single, interactive and batch scale checkpoints."""
import argparse
import time
from shared import *

def answer(model,tok,question):
    start=time.perf_counter()
    try:
        prefix=encode(tok,question,512,maximum=112)
    except ValueError as error:
        return dict(status="input_error",answer=str(error))
    with torch.inference_mode():
        generated,=generate_batch(model,tok,[prefix],112)
    status,text=parse(generated["raw"],generated["eos"])
    return dict(**generated,status=status,answer=text,elapsed_s=time.perf_counter()-start)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--size",choices=ARCHS,required=True)
    parser.add_argument("--question")
    parser.add_argument("--batch",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    model=get_model(args.size,args.device,args.checkpoint).eval()
    tok=tokenizer()
    if args.batch:
        output=[dict(id=r.get("id"),**answer(model,tok,r["question"])) for r in rows(args.batch)]
        if args.output:jsonl(args.output,output)
        else:
            for r in output:print(json.dumps(r,ensure_ascii=False))
    elif args.question:
        print(json.dumps(answer(model,tok,args.question),ensure_ascii=False))
    else:
        while True:
            q=input("问题：")
            if q.strip()=="/exit":break
            print(json.dumps(answer(model,tok,q),ensure_ascii=False))

if __name__=="__main__":
    main()
