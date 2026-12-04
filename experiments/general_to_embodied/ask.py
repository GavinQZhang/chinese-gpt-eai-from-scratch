"""Run the self-trained GPT locally with one question, JSONL, or a terminal."""

import argparse
import json
import pickle
from pathlib import Path
import sys
import time

import torch

from runtime import MAX_NEW, encode, generate_batch, load_assets, parse


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("请输入正整数。")
    return value


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--question", help="一个中文问题或续写前缀")
    inputs.add_argument("--batch", type=Path, help="UTF-8 JSONL，每行含 question 和可选 id")
    parser.add_argument("--checkpoint", type=Path, help="默认 qa.pt；续写模式优先使用 base.pt")
    parser.add_argument("--tokenizer", type=Path, default=here / "tokenizer.json")
    parser.add_argument("--mode", choices=("qa", "completion"), default="qa")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--max-new-tokens", type=positive_int, default=MAX_NEW)
    options = parser.parse_args(argv)
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    checkpoint = options.checkpoint
    if checkpoint is None:
        base = here / "base.pt"
        checkpoint = base if options.mode == "completion" and base.is_file() else here / "qa.pt"
    try:
        torch.set_num_threads(options.threads)
        start = time.perf_counter()
        model, tokenizer = load_assets(checkpoint, options.tokenizer, options.device)
    except (KeyError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        parser.exit(2, f"无法加载模型 {checkpoint.name}：{exc}\n")
    print(f"模型 {checkpoint.name} 加载 {time.perf_counter() - start:.3f}s", file=sys.stderr)
    if options.max_new_tokens > model.cfg.context:
        parser.error("生成 token 数不能超过模型上下文。")

    def ask(question):
        start = time.perf_counter()
        try:
            prefix = encode(tokenizer, question, model.cfg.context, options.mode, options.max_new_tokens)
        except ValueError as exc:
            return {"status": "input_error", "answer": str(exc)}
        output, = generate_batch(model, tokenizer, [prefix], maximum=options.max_new_tokens)
        if options.mode == "completion":
            status, answer = "completion", output["raw"]
        else:
            status, answer = parse(output["raw"], output["eos"])
            if status == "invalid":
                answer = "模型未生成完整答复。"
        return {
            "status": status,
            "answer": answer,
            "eos": output["eos"],
            "generated_tokens": output["tokens"],
            "elapsed_s": round(time.perf_counter() - start, 4),
        }

    if options.question is not None:
        emit(ask(options.question))
        return
    if options.batch is not None:
        try:
            with options.batch.open(encoding="utf-8-sig") as handle:
                for number, line in enumerate(handle, 1):
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        item = None
                    if not isinstance(item, dict):
                        emit({"line": number, "status": "input_error", "answer": "该行需要 JSON 对象。"})
                        continue
                    emit({"id": item.get("id"), "line": number, **ask(item.get("question"))})
        except (OSError, UnicodeError) as exc:
            parser.exit(2, f"无法读取 UTF-8 JSONL：{exc}\n")
        return
    label = "提问" if options.mode == "qa" else "续写前缀"
    print(f"中文 GPT。输入{label}，输入 /exit 结束。", flush=True)
    while True:
        try:
            question = input("你：")
        except (EOFError, KeyboardInterrupt):
            break
        if question.strip() == "/exit":
            break
        result = ask(question)
        print(f"GPT [{result['status']}]：{result['answer']}", flush=True)


if __name__ == "__main__":
    main()
