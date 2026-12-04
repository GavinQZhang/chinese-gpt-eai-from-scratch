# 报告与源码对应表 / Report-to-source map

整理范围：《从零构建通用GPT及其具身智能知识微调》所述主线、累计预训练扩展及模型规模配对实验。

| 报告内容 | 实现入口 | 配置与结果 |
|---|---|---|
| GPT 与 Transformer、Embedding、位置编码、因果注意力、FFN、残差、LayerNorm | `model/gpt.py`、`model/transformer.py` | `configs/small.json`、`configs/large.json` |
| 多来源中文语料、文档分组、去重、词表 | `prepare_general.py`、`general_sources.py`、`general_sources_holdout.py` | `experiments/general_to_embodied/data/general/manifest.json`、`data/tokenizer_manifest.json` |
| 随机初始化与通用预训练 B | `train_chain.py` 的 `base()`、`lm_run()` | `evidence/main/runs/base/`、`base_evaluation.json` |
| 通用继续训练与 40/40/20 DAPT | `train_chain.py` 的 `domain()`、`prepare_domain.py` | `evidence/main/dapt_evaluation.json` |
| 问答样本与仅答案 SFT | `ai_qa.py`、`embodied_qa.py`、`build_qa.py`、`encode_qa()`、`sft_run()` | `data/qa/manifest.json`、`evidence/main/runs/sft_from_*/` |
| 同题输出、语言建模与问答评估 | `assess.py`、`lm_eval.py`、`matched_qa.py` | `evidence/main/qa_evaluation.json`、`semantic_review.jsonl` |
| 累计约 1.2 亿预测目标扩展 | `recovery/prepare_extension.py`、`recovery/verify_extension.py`、`scripts/extend_lm.py` | `data/recovery_extension/manifest.json`、`evidence/main/extension_lm.json` |
| 大小模型 × 预算 × 三种子 | `experiments/scale_attribution/train.py`、`shared.py` | `protocol.json`、`frozen/`、`evidence/scale/` |
| 独立研究题与评分 | `build_exam.py`、`cases.py`、`review_packets.py`、`record_review.py` | `research/`、`review/`、`evidence/scale/runs/*/answers.jsonl` |
| 配对差值、Bootstrap 与成本 | `analyze.py`、`details.py`、`freeze.py` | `evidence/scale/comparisons.json`、`paired_items.jsonl`、`costs.json` |
| 单题、交互和批量推理 | `scripts/ask.py` → `ask.py` → `runtime.py` | `examples/questions.jsonl` |

主线文件位于 `experiments/general_to_embodied/`；规模实验文件位于 `experiments/scale_attribution/`。

## 源码整理记录

`docs/source_manifest.json` 记录所复制文件的 SHA-256。模型实现、规模实验训练核心及其冻结协议保持实验文件字节一致。

为独立运行新增了环境依赖文件、统一命令行入口、数据导入、六片维基下载和源码校验脚本。`train_chain.py` 的旧版 50M 权重评估改为“文件存在时执行”，其训练步骤、优化器、数据顺序和主线评估不变。`scripts/extend_lm.py` 提取原扩展训练脚本中的语言建模和 DAPT 阶段，写入同样的配置与指标字段。

后续故障诊断任务、其他恢复实验和保留题卷维持在原工程中。
