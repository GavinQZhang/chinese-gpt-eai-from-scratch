# 从零构建中文 GPT：通用预训练与 AI、具身智能微调

[English](README.md) | [简体中文](README.zh-CN.md)

本项目使用 PyTorch 从随机初始化训练中文 Decoder-only GPT，随后进行 AI 与具身智能领域继续预训练和仅答案监督的指令微调。推理时加载自训模型检查点和固定的 Byte-Level BPE 词表。

仓库整理了课程报告《从零构建通用GPT及其具身智能知识微调》涉及的源码与实验记录，包括主训练链、累计预训练扩展和模型规模配对实验。

## 模型与训练

| 配置 | 小模型 S | 大模型 L（主模型） |
|---|---:|---:|
| 参数量 | 17,538,816 | 35,981,312 |
| Transformer 层数 | 8 | 10 |
| 隐藏宽度 / 注意力头数 | 384 / 6 | 512 / 8 |
| FFN 宽度 | 1,536 | 2,048 |
| 上下文 / 词表大小 | 512 / 8,192 | 512 / 8,192 |

两个模型均采用 Pre-LayerNorm、GELU、可学习绝对位置编码、基于 PyTorch SDPA 的因果多头注意力，以及输入嵌入与输出投影权重共享。代码显式处理因果和 Padding 掩码。训练使用 BF16、AdamW、学习率预热、余弦衰减和梯度裁剪。

原训练环境为 Ubuntu 24.04、Python 3.11.15、PyTorch 2.7.0+cu128，以及单张 NVIDIA RTX 4090 D（24 GB）。

| 主线阶段 | 实际预测目标数 | 配置 |
|---|---:|---|
| 通用预训练 B | 25,999,360 | 随机初始化，3,174 步，学习率 3e-4 |
| 通用继续训练对照 | 4,999,680 | 从 B 出发，611 步，学习率 1e-4 |
| 领域继续预训练 | 4,999,680 | 从 B 出发；AI 40%、具身 40%、通用回放 20% |
| B → SFT | 698,555 个答案与 EOS 目标 | 2,962 条训练样本，1,200 步 |
| B → DAPT → SFT | 698,555 个答案与 EOS 目标 | 相同样本、顺序与预算，学习率 1.5e-4 |
| 通用预训练扩展 | 新增 93,999,616 | 累计 119,998,976 个预测目标 |

数据清单分别记录独立语料规模和重复曝光。主线通用语料含 25,999,462 个预测位置；扩展完整数据流在按批次截取前，包含 61,094,996 个新增位置和 32,905,101 个回放位置。

## 安装与检查

建议使用 Python 3.11 和独立虚拟环境。在仓库根目录运行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cu128.txt
python -m unittest discover -s tests -v
python scripts/verify_sources.py
```

Windows CPU 环境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
```

源码仓库包含两版词表、冻结配置、题目、抽样顺序和实验结果。检查点与语料数据流通过实验产物单独提供，位置和校验值见 [复现说明](docs/REPRODUCING.md)。

## 使用模型

将实验检查点放在 `checkpoints/qa.pt`，检查点内的词表哈希应与主线词表一致。

```bash
# 单题
python scripts/ask.py --checkpoint checkpoints/qa.pt --question "过拟合与欠拟合有什么区别？"

# 交互式中文问答
python scripts/ask.py --checkpoint checkpoints/qa.pt

# 批量输入：UTF-8 JSONL，每行含 id 和 question
python scripts/ask.py --checkpoint checkpoints/qa.pt --batch examples/questions.jsonl

# 使用通用预训练权重续写
python scripts/ask.py --checkpoint checkpoints/base.pt --mode completion --question "机器人通过传感器"
```

在服务器上加 `--device cuda`。问答状态为 `A`（回答）、`C`（需补充）、`O`（范围外）、`invalid` 和 `input_error`。命令行采用贪心生成；`model/gpt.py` 的采样接口还实现了 Temperature、Top-k 与 Top-p。定量问答实验使用同一套带 KV Cache 的推理程序。

## 训练复现

从课程实验材料包导入原始处理结果：

```bash
python scripts/import_artifacts.py /path/to/report_materials_20261204.zip
python scripts/verify_sources.py
```

指定一张可见 GPU，运行主线：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_main.sh
```

依次执行 BF16 与断点恢复检查、通用预训练、继续训练对照、两条 SFT 分支和固定评估。新日志与检查点写入 `experiments/general_to_embodied/runs/`、`results/`；本次发布的历史记录集中在 `evidence/`。

规模配对实验固定 S/L × 25M/50M × 三个种子 17、43、97。每条训练链使用相同的 4,999,680 个 DAPT 预测目标及 1,200 步 SFT：

```bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/train.py smoke
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/train.py run
CUDA_VISIBLE_DEVICES=0 python experiments/scale_attribution/evaluate.py
```

语料重建、扩展预训练、检查点选择和统计分析命令见 [REPRODUCING.md](docs/REPRODUCING.md)。

## 实验结果

规模实验对所有训练链使用同一组 120 道范围内题、24 道边界题和 24 道综合题。下表统计范围内题的完整回答正确数。

| 条件 | 种子 17 | 种子 43 | 种子 97 |
|---|---:|---:|---:|
| S，25M | 25/120 | 17/120 | 22/120 |
| L，25M | 33/120 | 30/120 | 32/120 |
| S，50M | 29/120 | 27/120 | 26/120 |
| L，50M | 32/120 | 30/120 | 32/120 |

L50M − S50M 的配对差值为 **+3.33 个百分点**，按来源知识族 Bootstrap 得到的区间为 **[−1.11，+7.78]**。逐题输出、评分记录、配对差值和计算成本见 [evidence/scale](evidence/scale)，主线语言建模及问答结果见 [evidence/main](evidence/main)。

![规模配对差值](docs/figures/06_配对差值区间.png)

## 目录

| 路径 | 内容 |
|---|---|
| `model/` | GPT、注意力、Transformer Block 和生成接口 |
| `experiments/general_to_embodied/` | 语料处理、词表训练、预训练、DAPT、SFT、评估和缓存推理 |
| `experiments/scale_attribution/` | 冻结配对协议、数据顺序、研究题、训练与评估 |
| `scripts/` | 问答入口、数据导入、主线启动、预训练扩展和完整性检查 |
| `tests/` | 因果与 Padding、参数量、小数据拟合、保存加载、SFT 掩码和缓存一致性 |
| `evidence/` | 实测日志、配置、输出、评分、差值和成本 |
| `docs/` | 报告源码对应表、复现说明、数据来源和图表 |

报告章节与源码对应关系见 [REPORT_SCOPE.md](docs/REPORT_SCOPE.md)，资料与许可见 [DATA_SOURCES.md](docs/DATA_SOURCES.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 参考资料

- Vaswani 等，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)。
- Radford 等，[GPT-2](https://openai.com/index/better-language-models/)。
- Gururangan 等，[Don't Stop Pretraining](https://arxiv.org/abs/2004.10964)。
- Hoffmann 等，[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)。
- Sebastian Raschka，[LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)。
- [PyTorch](https://pytorch.org/) 与 [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)。
