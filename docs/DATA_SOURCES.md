# 数据来源 / Data sources

## 通用中文

通用语料由中文维基百科、维基教科书、维基新闻与筛选的维基文库作品组成；维基导游作为外来源测试。下载地址、快照、文档统计、原始校验值和许可字段见 [通用清单](../experiments/general_to_embodied/data/general/manifest.json)。维基文库页面修订与留出作品另见 `wikisource_holdout_manifest.json`。

| 来源 | 固定版本 | 来源地址 |
|---|---|---|
| 中文维基百科 | `20231101.zh`，HF commit `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh) |
| 中文维基教科书 | `20261101` | [Wikibooks dump](https://dumps.wikimedia.org/zhwikibooks/20261101/) |
| 中文维基新闻 | `20261101` | [Wikinews dump](https://dumps.wikimedia.org/zhwikinews/20261101/) |
| 中文维基文库 | 逐页固定修订 | [Wikisource](https://zh.wikisource.org/) |
| 中文维基导游 | `20261101`，外来源测试 | [Wikivoyage dump](https://dumps.wikimedia.org/zhwikivoyage/20261101/) |

文本按文档与近重复关系划分，再生成序列。训练清单记录 34,092 个实际进入主训练流的文档、25,999,462 个独立预测位置，以及各来源区间。

## AI 与具身领域

13 个来源的固定提交、内容 token、许可证和通知文本集中在 [领域来源表](../experiments/general_to_embodied/data/domain/SOURCES.md)、[领域清单](../experiments/general_to_embodied/data/domain/manifest.json) 与 `source_notices/`。AI 训练为 589 篇、1,019,526 个内容 token；具身训练为 608 篇、1,817,639 个内容 token。内容 token 不含 BOS/EOS 与重复遍历。

## 指令数据与研究题

`ai_qa.py`、`embodied_qa.py` 保存知识点、问法构造和事实来源；`build_qa.py` 生成平衡的 2,962 条训练数据及独立分区。每条数据保留来源 URL 和题目族。具身训练数据继承的知识卡片与候选问法保存在 xperiments/robotics_qa/data/，供 mbodied_qa.py 重新构建训练样本。规模实验题与评分规则位于 `experiments/scale_attribution/research/`，协议内记录其哈希。

## 许可与使用记录

各来源按原清单保留 CC BY、CC BY-SA、Apache-2.0、BSD-3-Clause 等许可信息和原始通知。维基文库逐作品保存原作与页面编辑贡献的许可记录。导入课程包后，处理文本中的文档 ID、来源 URL 和修订信息继续保留。代码与外部资料的关系见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
