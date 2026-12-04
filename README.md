# Chinese GPT from Scratch: General Pretraining to AI & Embodied Intelligence

[English](README.md) | [简体中文](README.zh-CN.md)

A PyTorch course project that trains a Chinese decoder-only GPT from random initialization, continues training on AI and embodied-intelligence documents, and performs answer-only supervised instruction fine-tuning. Inference uses the trained checkpoint and its frozen Byte-Level BPE tokenizer.

This repository contains the source and recorded results covered by the report **《从零构建通用GPT及其具身智能知识微调》**: the main training chain, the cumulative pretraining extension, and the paired model-scale experiment.

## Models and training

| Configuration | Small (S) | Large (L, main model) |
|---|---:|---:|
| Parameters | 17,538,816 | 35,981,312 |
| Transformer layers | 8 | 10 |
| Hidden width / heads | 384 / 6 | 512 / 8 |
| FFN width | 1,536 | 2,048 |
| Context / vocabulary | 512 / 8,192 | 512 / 8,192 |

Both models use Pre-LayerNorm, GELU, learned absolute position embeddings, causal multi-head attention through PyTorch SDPA, and tied token embedding/output weights. The implementation exposes causal and padding masks explicitly. Training uses BF16, AdamW, warmup, cosine decay, and gradient clipping.

The original training environment was Ubuntu 24.04, Python 3.11.15, PyTorch 2.7.0+cu128, and one NVIDIA RTX 4090 D (24 GB).

| Main stage | Recorded prediction targets | Configuration |
|---|---:|---|
| General pretraining B | 25,999,360 | random initialization, 3,174 updates, LR 3e-4 |
| General continuation control | 4,999,680 | from B, 611 updates, LR 1e-4 |
| Domain continuation | 4,999,680 | from B; 40% AI, 40% embodied, 20% general |
| B → SFT | 698,555 answer/EOS targets | 2,962 training examples, 1,200 updates |
| B → DAPT → SFT | 698,555 answer/EOS targets | same examples/order/budget, LR 1.5e-4 |
| General extension | 93,999,616 additional | 119,998,976 cumulative targets |

Independent corpus size and repeated exposure are recorded separately in the data manifests. The main general corpus contains 25,999,462 prediction positions; the complete extension stream contains 61,094,996 additional positions and 32,905,101 replay positions before complete-batch trimming.

## Quick start

Use Python 3.11 and an independent environment. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cu128.txt
python -m unittest discover -s tests -v
python scripts/verify_sources.py
```

Windows CPU setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
```

The source repository includes both tokenizer files, frozen configurations, question banks, sampling schedules, and recorded outcomes. Checkpoints and corpus streams are supplied as separate experiment artifacts. Paths and hashes are listed in [REPRODUCING.md](docs/REPRODUCING.md).

### Inference

Place an experiment checkpoint in `checkpoints/qa.pt`; its tokenizer hash must match the supplied main tokenizer.

```bash
# One question
python scripts/ask.py --checkpoint checkpoints/qa.pt --question "过拟合与欠拟合有什么区别？"

# Interactive Chinese CLI
python scripts/ask.py --checkpoint checkpoints/qa.pt

# UTF-8 JSONL: {"id":"...","question":"..."}
python scripts/ask.py --checkpoint checkpoints/qa.pt --batch examples/questions.jsonl

# Text continuation with the general base checkpoint
python scripts/ask.py --checkpoint checkpoints/base.pt --mode completion --question "机器人通过传感器"
```

Add `--device cuda` on the training server. QA output statuses are `A` (answer), `C` (request more information), `O` (out of scope), `invalid`, and `input_error`. The CLI uses greedy decoding; the model sampling API in `model/gpt.py` also implements temperature, top-k, and top-p. The shared cached runtime is used by the quantitative QA experiments.

### Reproduce training

Restore the exact processed inputs from the course artifact archive:

```bash
python scripts/import_artifacts.py /path/to/report_materials_20261204.zip
python scripts/verify_sources.py
```

Run the main chain on one visible GPU:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_main.sh
```

The chain runs the BF16/resume smoke test, general pretraining, matched continuation branches, matched SFT branches, and fixed evaluation. It writes new records under `experiments/general_to_embodied/runs/` and `results/`. The published records are stored separately in `evidence/`.

The scale protocol fixes S/L × 25M/50M × seeds 17/43/97, with matched 4,999,680-target DAPT and 1,200-update SFT for every chain:

```bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/train.py smoke
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/train.py run
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/evaluate.py
```

See [REPRODUCING.md](docs/REPRODUCING.md) for corpus rebuilding, extension training, checkpoint selection, and analysis commands.

## Recorded QA results

The scale study uses the same 120 in-scope questions, 24 boundary questions, and 24 composite questions for all chains. The table reports complete-answer correctness on the 120 in-scope questions.

| Condition | Seed 17 | Seed 43 | Seed 97 |
|---|---:|---:|---:|
| S, 25M | 25/120 | 17/120 | 22/120 |
| L, 25M | 33/120 | 30/120 | 32/120 |
| S, 50M | 29/120 | 27/120 | 26/120 |
| L, 50M | 32/120 | 30/120 | 32/120 |

The paired L50M − S50M difference is **+3.33 percentage points**, with a source-family bootstrap interval of **[−1.11, +7.78]**. Per-question answers, score records, paired differences, and compute accounting are in [evidence/scale](evidence/scale). Main-chain LM and QA results are in [evidence/main](evidence/main).

![Paired scale-study differences](docs/figures/06_配对差值区间.png)

## Source map

| Path | Content |
|---|---|
| `model/` | GPT, attention, Transformer blocks, generation |
| `experiments/general_to_embodied/` | corpus preparation, tokenizer training, pretraining, DAPT, SFT, evaluation, cached runtime |
| `experiments/scale_attribution/` | frozen paired protocol, training orders, research questions, training and evaluation |
| `scripts/` | repository inference entry, corpus/artifact import, main-chain launch, LM extension, integrity checks |
| `tests/` | causal/padding checks, parameter counts, tiny-data fitting, save/load, SFT masking and cache equivalence |
| `evidence/` | recorded logs, configurations, outputs, scores, differences, and costs |
| `docs/` | report-to-source map, reproducibility instructions, data provenance, figures |

The chapter-by-chapter mapping is in [REPORT_SCOPE.md](docs/REPORT_SCOPE.md). Data sources, pinned revisions, and notices are in [DATA_SOURCES.md](docs/DATA_SOURCES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Radford et al., [GPT-2](https://openai.com/index/better-language-models/).
- Gururangan et al., [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556).
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- [PyTorch](https://pytorch.org/) and [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers).
