# AI 与具身领域文本来源

每条记录保留来源仓库、固定提交、文件路径、许可、章节、语言与 URL。选取文字说明，过滤代码围栏、媒体、Sphinx 代码及图片指令。源版本、原档或筛选档哈希、训练与留出文本哈希及完整清单见 [manifest.json](manifest.json)。独立 token 数使用本轮通用预训练专用的 8192 项词表计算，未包含 BOS、EOS 或重复曝光。

| 领域与来源 | 训练内容 token | 文本许可 |
|---|---:|---|
| AI · [《动手学深度学习》中文](https://github.com/d2l-ai/d2l-zh/tree/e6b18ccea71451a55fcd861d7b96fddf2587b09a) | 298,348 | CC BY-SA 4.0 |
| AI · [飞桨指南与实践](https://github.com/PaddlePaddle/docs/tree/5e1bc25e60487bd07cd93e4c6b61624e16f90634) | 226,933 | Apache-2.0 |
| AI · [Datawhale Self-LLM](https://github.com/datawhalechina/self-llm/tree/4da223bd0a25eeedc247696b1de51deafb58563e) | 199,009 | Apache-2.0 |
| AI · [Hugging Face LLM 课程中文](https://github.com/huggingface/course/tree/8b893f0ede6c781045692a7f892f25a0c92b4805/chapters/zh-CN) | 148,692 | Apache-2.0 |
| AI · [MMEngine 中文](https://github.com/open-mmlab/mmengine/tree/f8a8b1b3b3051175a8babe5df9c753a981919087/docs/zh_cn) | 57,678 | Apache-2.0 |
| AI · [MMDetection 中文](https://github.com/open-mmlab/mmdetection/tree/cfd5d3a985b0249de009b67d04f37263e11cdf3d/docs/zh_cn) | 44,743 | Apache-2.0 |
| AI · [PaddleNLP 中文](https://github.com/PaddlePaddle/PaddleNLP/tree/3f87dac9b719f75399f92f8bf634ae2ef0611832/docs/zh) | 44,123 | Apache-2.0 |
| 具身 · [Isaac Lab 文档](https://github.com/isaac-sim/IsaacLab/tree/d56d381a20f3e974b6fae6925b2ef438828de109/docs/source) | 462,934 | BSD-3-Clause |
| 具身 · [LeRobot 文档](https://github.com/huggingface/lerobot/tree/712d75a8ae62b1ddb9219992ad10c118241eb13a/docs/source) | 383,560 | Apache-2.0 |
| 具身 · [ROS 2 英文文档](https://github.com/ros2/ros2_documentation/tree/d7c5d3b6d62b9dd071815d204d35bbc29c05dc8b/source) | 377,823 | CC BY 4.0 |
| 具身 · [Datawhale Every-Embodied](https://github.com/datawhalechina/every-embodied/tree/e0e7fc032511155f26339163743f376d71431c55) | 313,386 | CC BY 4.0 |
| 具身 · [MoveIt 2 教程](https://github.com/moveit/moveit2_tutorials/tree/9ada45f8d1edf8449bdc30ae35920b80c32b9caa/doc) | 175,041 | BSD-3-Clause |
| 具身 · [Nav2 文档](https://github.com/ros-navigation/docs.nav2.org/tree/9ca9a28ae7019f254f4268c0e3a193821f3bc041/docs) | 104,895 | Apache-2.0 |

《动手学深度学习》按出版者的文字许可记录，并保留仓库里的原始许可证。Isaac Lab 仅取框架文档文字。Datawhale Every-Embodied、LeRobot 与 Nav2 重用同项目早期保存的清洗文字，重新划分章节和去重。[D2L 出版者许可声明](https://d2l.ai/index.html) · [CC BY-SA 4.0 文本](https://creativecommons.org/licenses/by-sa/4.0/legalcode)

## 冻结与核验

| 范围 | 训练文档 / 独立内容 token | 验证文档 / token | 测试文档 / token |
|---|---:|---:|---:|
| AI | 589 / 1,019,526 | 70 / 138,002 | 54 / 114,759 |
| 具身 | 608 / 1,817,639 | 64 / 242,565 | 63 / 260,029 |

AI 取中文文本。具身训练包含 313,386 个中文来源 token 和 1,504,253 个英文来源 token。文体和语言组成需与领域测试分开解释。每来源以完整章节为分组进行分割，优先保留留出文本。字符归一化后去掉 4 篇相同文档、1,904 个相同段落。5-gram 候选经过 15,838 次集合 Jaccard 比较，按 0.72 阈值去掉 27 篇近重复文档。另有 17 篇在段落去重后少于长度阈值。

独立检查确认组别与文件哈希一致。AI 和具身六个分区之间，以及新增领域分区与通用开发、测试及外部留出之间，归一化全文与可比长段落的完全重合数均为零。反解通用训练包中 34,092 篇实际进入训练的数据，与领域开发和测试共 251 篇的归一化全文比较，命中为零。字符规则对跨语言翻译或深度改写的召回有限。
