# Implementation and third-party resources

The GPT, data-processing, training, inference, and evaluation modules in this repository are project implementations. Their experiment-file hashes and publication adjustments are recorded in `docs/source_manifest.json` and `docs/REPORT_SCOPE.md`.

## Libraries used directly

| Library | Use | Source and license |
|---|---|---|
| PyTorch | tensors, autograd, SDPA, AdamW, BF16, checkpoint serialization | [pytorch/pytorch](https://github.com/pytorch/pytorch), BSD-style license |
| Hugging Face Tokenizers | Byte-Level BPE training and encode/decode | [huggingface/tokenizers](https://github.com/huggingface/tokenizers), Apache-2.0 |
| NumPy | frozen schedules, memory-mapped token streams, statistics | [numpy/numpy](https://github.com/numpy/numpy), BSD-3-Clause |
| Apache Arrow / PyArrow | Wikipedia Parquet input | [apache/arrow](https://github.com/apache/arrow), Apache-2.0 |
| Matplotlib | experimental plots | [matplotlib/matplotlib](https://github.com/matplotlib/matplotlib), Matplotlib license |

These packages are installed as dependencies. Their source distributions and license notices are maintained by their respective projects.

## Architectural and methodological references

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): scaled dot-product and multi-head attention, residual connections, feed-forward blocks.
- [GPT-2](https://openai.com/index/better-language-models/): causal decoder language modeling and autoregressive generation.
- [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch): educational reference for GPT construction, training, and sampling; repository license Apache-2.0.
- [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964): domain-adaptive continued pretraining.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556): parameter/data/compute trade-offs.

## Training documents

Document text is processed under the source-specific records in `experiments/general_to_embodied/data/general/manifest.json` and `data/domain/manifest.json`. Upstream domain license notices are retained in `data/domain/source_notices/`. See `docs/DATA_SOURCES.md` for the source index.
