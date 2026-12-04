# 复现说明 / Reproducing the experiments

## 环境与路径

训练使用 Python 3.11、PyTorch 2.7.0+cu128、单张 RTX 4090 D。CPU 推理可使用 `requirements-cpu.txt`。每条命令从仓库根目录运行；直接执行实验脚本前设置 `PYTHONPATH` 为仓库根目录。

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
```

## 冻结数据

课程材料包 `report_materials_20261204.zip` 的 SHA-256：

```text
1432fb6cb8af979d2347dc9ac518ecbc88f233ee8e17305aac517a4198ea22cd
```

```bash
python scripts/import_artifacts.py /path/to/report_materials_20261204.zip
python scripts/verify_sources.py
```

导入脚本核验完整包哈希，恢复主线已处理语料与规模实验冻结输入；已有文件须与包内哈希一致。它保留新的 `runs/`、`results/` 输出位置。领域原始数据重建使用的早期清洗输入也按原路径恢复。

| 输入 | 路径或清单 |
|---|---|
| 主线词表 | `experiments/general_to_embodied/data/tokenizer.json` |
| 主线词表 SHA-256 | `0c2dac9f5aba0ef64de9bcff36fa32e978daa4ed8babd85441ddbbefb7c42f22` |
| 通用训练流与文档划分 | `data/general/manifest.json` 中的 `hashes` |
| 领域训练与留出文本 | `data/domain/manifest.json` 中的 `splits` |
| 问答训练与评估 | `data/qa/manifest.json` 的 `per_split` |
| 规模实验全部冻结输入 | `experiments/scale_attribution/protocol.json` 的 `assets` |

表中主线 `data/` 路径以 `experiments/general_to_embodied/` 为基准。`data/tokenizer/bpe.json` 是历史词表，仅用于同一原始文本跨度的跨词表比较。

## 从来源重建语料

重建时使用新的仓库副本，保存原冻结清单以逐项比对。原始文件位置、下载 URL、提交版本和许可证见数据清单。

```bash
python scripts/download_wikipedia.py
python experiments/general_to_embodied/general_sources.py
python experiments/general_to_embodied/prepare_general.py --all
python experiments/general_to_embodied/general_sources_holdout.py
python experiments/general_to_embodied/prepare_domain.py
python experiments/general_to_embodied/build_qa.py
```

`prepare_general.py` 同时负责 Byte-Level BPE 训练；已存在完整通用清单时停止重建。`prepare_domain.py` 使用固定版本官方仓库及课程包中已记录的 Every-Embodied、Nav2、LeRobot 清洗输入。清洗后的精确内容与文件哈希，以课程包为重放入口。数据依赖和许可见 [DATA_SOURCES.md](DATA_SOURCES.md)。

## 主线与扩展

```bash
bash scripts/run_main.sh
python experiments/general_to_embodied/recovery/prepare_extension.py
python experiments/general_to_embodied/recovery/verify_extension.py
python scripts/extend_lm.py
```

主线依次运行 `smoke`、`base`、`domain`、`sft`、`acceptance`。通用 B 以通用开发集 BPB 选择；DAPT 比较 40/40/20 与通用继续训练对照，通用 BPB 增量超过 0.05 时再运行 30/30/40；SFT 依据开发集关键错误数、最差主题正确率和总正确数选择。每阶段保存优化器、调度器、全局步数和配置，可从 `resume.pt` 继续。

`base_selection.json`、`dapt_selection.json`、`sft_selection.json` 由当前运行生成。发布的历史 JSON 中记录原训练服务器路径；这些路径作为历史记录保留。

## 模型规模配对实验

已发布冻结协议和抽样顺序。导入语料后直接执行，不重新生成 `protocol.json`：

```bash
python experiments/scale_attribution/train.py smoke
python experiments/scale_attribution/train.py run
python experiments/scale_attribution/verify.py
python experiments/scale_attribution/evaluate.py
```

训练矩阵固定 12 条链：S/L × 25M/50M × seeds 17/43/97。SFT 最终 1,200 步作为配对比较权重。`prepare.py`、`build_exam.py` 和 `freeze.py` 记录该协议的构建方法；原协议存在时防止重新冻结。

完成当前运行评估后，可用其输出建立新的匿名评分包：

```bash
python experiments/scale_attribution/review_packets.py
```

发布时保存的原始输出、逐题判定与统计位于 `evidence/scale/`。要重算原记录的汇总，可在独立副本中将 `evidence/scale/runs/*/answers.jsonl` 放到对应实验 `runs/` 下，再执行 `analyze.py` 和 `details.py`；原 `review/` 中的样本、映射和评分用于还原原记录。新模型的评分需与新输出逐条对应。

## 检查点与推理

检查点是训练链的独立大文件。主线文件为 `runs/base/final.pt`、`runs/dapt_40_40_20/final.pt`、`runs/sft_from_dapt/step1200.pt`；所选步数以当前选择文件为准。规模实验每条链位于 `experiments/scale_attribution/runs/<S或L>_<25M或50M>_seed<种子>/<base或dapt或sft>/final.pt`。

历史校验值见 `evidence/scale/checkpoints.json` 和各阶段 `evidence/main/runs/*/summary.json`。推理加载检查点中的 `architecture`、`model`、`tokenizer` 字段，并验证词表 SHA-256。

## 指标

- CE：有效预测目标上的负对数似然，单位 nats/token；PPL = exp(CE)。
- BPB：总负对数似然 / 原始 UTF-8 字节数 / ln(2)。
- 问答完整正确：同题评分记录中的事实、边界、格式和关键错误判定。
- 配对差值：同问题、同种子、同生成条件的结果之差。
- Bootstrap：按主题内来源知识族抽样，保留同族改写和三个种子的配对关系，重复 10,000 次。
- 时间与成本：原日志分别保存训练、验证、检查点及循环墙钟时间；FLOPs 口径固定在 `protocol.json`。
