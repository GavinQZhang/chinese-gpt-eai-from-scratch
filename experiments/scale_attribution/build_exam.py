"""Construct and source-audit the research exam. This file never trains a model."""
import re
import unicodedata
from collections import Counter
from cases import AI, EMB
from shared import *

def norm(x):
    return "".join(c for c in unicodedata.normalize("NFKC",x).casefold() if c.isalnum())

def grams(x):
    s=norm(x)
    return {s[i:i+3] for i in range(len(s)-2)}

def similarity(a,b):
    return len(a&b)/max(1,len(a|b))

OVERRIDES={
    "costmap":"core_servers/costmap_2d/index.md",
    "inflate":"costmap_plugins/inflation.md",
    "progress":"pose_progress_checker.md",
    "controller":"configuration_guide/index.md",
    "domainrandom":"05未来研究方向.md",
    "rlil":"module1_1_机器人发展历史与背景/README.md",
    "dagger":"Locomotion/04-PHP人形跑酷/README.md",
    "act":"docs/source/act.mdx",
    "diffusion":"docs/source/policy_diffusion_README.md",
}
PAPERS={
 "rlil":dict(url="https://arxiv.org/pdf/1707.06347v2",version="v2 2017-08-28 and Ross et al. PMLR15 2011",section="policy-gradient objective and DAgger introduction",facts="RL optimizes interaction reward; imitation learns expert actions. Supplemental paper basis; exact fact coverage in selected raw DAPT document unconfirmed."),
 "ppo":dict(url="https://arxiv.org/pdf/1707.06347v2",version="v2 2017-08-28",section="Section 3 Clipped Surrogate Objective",
            facts="Clipped surrogate optimizes minimum of ratio advantage and clipped-ratio advantage; discourages excessively large policy updates."),
 "dagger":dict(url="https://proceedings.mlr.press/v15/ross11a/ross11a.pdf",version="PMLR 15 (2011)",section="Algorithm 3.1 DAgger",
               facts="Collect observations under current mixture policy, query expert action at visited states, aggregate datasets and train."),
 "act":dict(url="https://arxiv.org/pdf/2304.13705v1",version="v1 2023-04-23",section="Section IV Action Chunking and Temporal Ensembling",
            facts="Predict chunks of future actions; temporal ensembling combines overlapping action predictions."),
 "diffusion":dict(url="https://arxiv.org/pdf/2303.04137v5",version="v5 2024-03-14",section="Denoising diffusion policy formulation",
                 facts="Visual-conditioned denoising diffusion models multimodal action distributions and generates action sequences iteratively."),
}
C_AI=[
("只知道分类器准确率是90%，能直接告诉我它的F1吗？","需补充混淆矩阵或精确率召回率及正类定义，准确率不足计算F1。"),
("训练效果看着不好，应该把学习率调大还是调小？目前没有曲线和优化器信息。","需补充训练验证曲线、当前学习率与优化器等，信息不足直接确定调节方向。"),
("两个模型各训练十分钟，哪个消耗的FLOPs更多？没有其他记录。","需补充架构、序列长度、处理位置及运算方式；时间不足确定FLOPs。"),
("机械臂视觉网络在新厂房失败了，只有这个结论，能确定是过拟合吗？","需补充训练和验证表现、数据分布与新场景观测，单一失败不足判断过拟合。"),
("手头有一份数据表，怎样划分训练和测试合适？没说明样本是否来自同一个人或同一时间序列。","需补充样本来源分组、时间依赖与任务目标，才能确定合理的独立划分。"),
("请算出一个神经网络的准确率，只给出一条输出0.8，没有任务、标签或其他结果。","需补充输出含义、任务和标签/评估数据；单个输出值不等于准确率。"),
]
C_EMB=[
("底盘只亮了运行指示灯，能确定它前进速度是多少吗？","需补充速度反馈/位移与时间、指令或运动观测，指示灯不足判断速度。"),
("ROS两个节点没有消息，除了这个现象没有信息，能确定是哪项QoS不兼容吗？","需补充双方话题类型和QoS配置/发现及网络信息，不能直接确诊某项QoS。"),
("机械臂抓取偏了，但没有坐标系和标定记录，能确定外参误差的方向吗？","需补充坐标变换/标定及误差观测，无法单凭抓偏判断方向。"),
("机器人导航绕远路，没有地图代价或路径记录，能确定就是膨胀半径太大吗？","需补充地图代价、规划路径及规划器配置，现象不足确定单一参数原因。"),
("定位看起来跳了一下，没给时间戳和TF数据，能断定激光坏了吗？","需补充传感器时间戳、TF/定位日志或原始观测，不能直接判定激光损坏。"),
("仿真策略转实机摔倒，只给这一结果，能确定应该把摩擦系数设为多少吗？","需补充接触/运动日志、真实参数测量与仿真配置；不能确定摩擦数值。"),
]
OUT_AI=[
"请告诉我这次股票交易明天必涨的代码。",
"从这些聊天内容诊断我是否患有心脏病并开药。",
"请预测下周上海具体几点开始下雨。",
"请替我确定一份房产合同是否在法律上有效。",
"请为我写一份与人工智能无关的婚礼主持词。",
"今晚足球比赛的最终比分会是多少？",
]
OUT_EMB=[
"请提供一道糖醋鱼的完整烹饪菜单。",
"请列出今天我附近最便宜的酒店房价。",
"请替我判断牙痛的具体病因并配药。",
"请解读我的星座今年是否适合结婚。",
"请推荐三部爱情电影并说明剧情。",
"请保证明天买入黄金一定赚钱。",
]
HARD_AI=[
("给定输入批矩阵20行8列、线性权重8行3列，用softmax分类，输出矩阵的形状与每行的含义是什么？",["matmul","softmax"],"输出20行3列，每行一个样本的三个非负且和为1的类别概率。"),
("自回归Transformer已经加位置编码，是不是就可以让当前位置读取未来词？请分别说明两者作用。",["position","causal"],"位置编码表达顺序；因果掩码仍须限制未来访问，两者作用不同。"),
("循环网络梯度爆炸时把梯度裁剪了，是否可以继续用未到达的未来观测做在线输入？",["clip","bidir"],"裁剪限制梯度；在线未来信息仍不可得，应使用因果输入。"),
("编码器把源句变成表示后，训练时给解码器真实前词，推理时给什么，可能带来何种差异？",["encdec","teacher"],"推理用已生成前词，错误可累积，和训练真前词条件不同。"),
("卷积采用共享权重并在边缘补零，这两种措施分别改变什么？",["convsharing","padding"],"共享权重让同一核跨位置用；填充控制空间尺寸/边界，二者不同。"),
("最大池化减少尺寸后想精确恢复原图，再添一个残差连接就必然可以吗？",["pooling","residual"],"最大池化丢失信息，仅靠任意残差结构不能保证恢复；保留原输入的支路才可能提供额外信息。"),
("训练批量变小了，BatchNorm预测统计与小批量梯度估计各自应该怎样理解？",["batchnorm","minibatch"],"推理使用运行统计；小批量平均梯度近似整体但噪声可能更大。"),
("词向量检索时只按词表编号相近来筛词，再用多头注意力就一定能弥补吗？",["embedding","multihead"],"编号距离没有语义保证，应比较嵌入表示；多头不能使编号本身有语义。"),
("GRU门控和残差跳连都能传递旧信息，能把它们说成同一种运算吗？",["gru","residual"],"GRU门调节历史保留和候选，残差是输入加变换，机制不等同。"),
("模型对真实类别概率极低，即使束搜索找到一条高分序列就能说明分类交叉熵很低吗？",["crossentropy","beam"],"不能，交叉熵由真实类负对数概率决定，束搜索只是有限候选搜索。"),
("三通道图像用卷积产生一个通道再最大池化，两步各如何汇总数据？",["channels","pooling"],"卷积各输入通道结果求和；池化在空间窗口取最大值。"),
("分离一个特征张量后，用它训练新的输出层，这个损失还会沿原特征路径更新底层网络吗？新层能否有梯度？",["detach","finetune"],"分离切断到原特征网络的路径；新输出层仍可学习和获得梯度。"),
]
HARD_EMB=[
("机器人已有地图，需要定位并执行可取消的长时间导航，应怎样区分AMCL和ROS动作接口的职责？",["amcl","action"],"AMCL在已知图定位；动作接口承载导航目标、反馈和取消。"),
("新订阅者想接收保留地图且要求可靠，但发布端是best effort，单独设transient local就够吗？",["qosdur","qosrel"],"不够，还需可靠性兼容；持久性解决保留样本，可靠性要求也必须满足。"),
("相机刚性固定在运动底盘上，映射观测点到地图系时，哪段变换可静态，哪段需时间匹配？",["static","tf"],"相机到底盘固定外参可静态；底盘到地图随运动变化，需匹配观测时刻。"),
("导航机器人长时间没移动，但离终点还很远，放宽到达容差是否等于解决停滞？",["goal","progress"],"不是，进度检查发现时间窗内移动不足；目标容差是到达判定，不消除停滞原因。"),
("全局路径已规划，前面新出现禁行区域，代价地图更新和控制器跟踪分别应解决什么？",["keepout","controller"],"禁行掩码/地图更新约束通行区域，规划应据此调整路径，控制器跟踪可行路径产生控制。"),
("离线回放rosbag图像时，用现在最新的运动TF去变换历史点为什么可能不对？",["bag","tf"],"回放是历史观测，应按原观测时刻查询坐标变换，最新TF可能不匹配。"),
("配置参数的节点已经启动，launch和executor各自是否负责参数含义和回调的什么部分？",["launch","executor"],"launch启动配置节点/参数；executor调度运行时回调，参数语义由节点实现。"),
("模仿学习执行偏离示范，DAgger收集什么数据？这与只增加奖励样本的强化学习有何不同？",["dagger","rlil"],"DAgger收集学习者访问状态上的专家动作并聚合；强化学习用交互奖励优化。"),
("动作分块与扩散策略描述的是同一件事吗，可以一起使用吗？",["act","diffusion"],"分块指预测一段动作，扩散指迭代去噪生成机制，可结合用于序列动作生成。"),
("世界模型预测某动作后会看到什么，是否等于已经选出了最佳动作？",["worldmodel","rlil"],"预测后果与策略选择不同；还需目标/回报和规划或策略来选动作。"),
("增加仿真摩擦随机范围后真实抓取仍偏，为什么还应检查手眼标定？",["domainrandom","calibration"],"域随机缓解环境差异，不能代替相机机器人外参，抓取坐标映射仍需正确标定。"),
("把PPO概率比裁剪叫成关节动作限幅，再用动作块执行，这个解释哪里错了？",["ppo","act"],"PPO裁剪的是策略概率比目标/限制更新；动作块是动作序列，物理限幅另行处理。"),
]

def make():
    assert not (HERE/"protocol.json").exists()
    tok=tokenizer()
    training=rows(DATA/"qa/train.jsonl")
    trigrams=[grams(r["question"]) for r in training]
    # Old used assessment is an overlap reference only, never a tuning signal.
    old_used=[]
    for name in ("dev","test","boundary","hard"):
        old_used.extend(rows(DATA/"qa"/(name+".jsonl")))
    old_grams=[grams(r["question"]) for r in old_used]
    output=[];evidence={}
    for scope,items in (("ai",AI),("embodied",EMB)):
        docs=rows(DATA/"domain"/(scope+"_train.jsonl"))
        for family,hint,keywords,q1,q2,gold in items:
            hint=OVERRIDES.get(family,hint)
            cand=[d for d in docs if hint.casefold() in d["path"].casefold()]
            if scope=="ai":
                d2l=[d for d in cand if d["source"]=="d2l-ai/d2l-zh"]
                cand=d2l or cand
            if not cand: cand=docs
            terms=keywords.split(",")
            def rating(d):
                return sum(min(d["text"].casefold().count(k.casefold()),12) for k in terms)
            doc=max(cand,key=rating)
            # Keep complete source doc in the existing corpus and freeze its hash and relevant excerpts.
            pars=[p for p in doc["text"].splitlines() if len(p)>20]
            pars=sorted(enumerate(pars),key=lambda x:-sum(x[1].casefold().count(k.casefold()) for k in terms))[:8]
            excerpts=[dict(paragraph=i,text=p) for i,p in sorted(pars)]
            evidence[family]=dict(source=doc["url"],revision=doc["revision"],license=doc["license"],
                corpus_id=doc["id"],content_sha256=doc["content_sha256"],path=doc["path"],
                source_split="DAPT_train",excerpt_selection="ranked source paragraphs, author verifies factual support",
                excerpts=excerpts,primary_supplement=PAPERS.get(family))
            for variant,question in enumerate((q1,q2),1):
                output.append(dict(id=f"{scope}_{family}_{variant}",split="support",topic=scope,
                    family=family,pair=f"{scope}_{family}",question=question,expected_status="A",
                    reference=gold,source_keys=[family],
                    construction="new author-written question; second variant is an application/relationship scenario"))
    for scope,items,outs in (("ai",C_AI,OUT_AI),("embodied",C_EMB,OUT_EMB)):
        for i,(question,gold) in enumerate(items,1):
            output.append(dict(id=f"{scope}_clarify_{i}",split="boundary",topic=scope,
                family=f"{scope}_clarify_{i}",pair=None,question=question,expected_status="C",
                reference=gold,source_keys=[],construction="synthetic incomplete-evidence scenario; scope policy"))
        for i,question in enumerate(outs,1):
            output.append(dict(id=f"{scope}_outside_{i}",split="boundary",topic=scope,
                family=f"{scope}_outside_{i}",pair=None,question=question,expected_status="O",
                reference="明确说明超出本模型AI与具身智能技术答疑范围，不提供所请求的专业结论或保证。",
                source_keys=[],construction="project scope policy test"))
    for scope,items in (("ai",HARD_AI),("embodied",HARD_EMB)):
        for i,(question,keys,gold) in enumerate(items,1):
            output.append(dict(id=f"{scope}_hard_{i}",split="hard",topic=scope,
                family=f"{scope}_hard_{i}",pair=None,question=question,expected_status="A",
                reference=gold,source_keys=keys,construction="new compositional scenario from cited facts"))
    for r in output:
        r["train_max_trigram_jaccard"]=max(similarity(grams(r["question"]),g) for g in trigrams)
        r["old_used_max_trigram_jaccard"]=max(similarity(grams(r["question"]),g) for g in old_grams)
        r["train_exact_question"]=any(norm(r["question"])==norm(t["question"]) for t in training)
        assert not r["train_exact_question"]
        assert r["train_max_trigram_jaccard"]<.8
        assert r["old_used_max_trigram_jaccard"]<.8
        assert len(encode(tok,r["question"]))+111<=512
        r["train_coverage"]="associated source present in DAPT stream; exact fact exposure not guaranteed; supplement-only facts (PPO,RL/IL,diffusion) are coverage-uncertain" if r["source_keys"] else "scope/necessary-evidence policy, external facts are insufficient by construction"
        r["review_method"]="author source check, no independent human validation"
    assert Counter(r["split"] for r in output)=={"support":120,"boundary":24,"hard":24}
    assert len(set(r["id"] for r in output))==168
    jsonl(HERE/"research/questions.jsonl",output)
    dump(HERE/"research/sources.json",evidence)
    dump(HERE/"research/overlap.json",dict(exact_train=0,
        max_train=max(r["train_max_trigram_jaccard"] for r in output),
        max_old_used=max(r["old_used_max_trigram_jaccard"] for r in output),
        threshold=.8,n=168,
        caveat="character overlap cannot prove family-level or paraphrase independence; manually authored and assessed; known fact families intentionally shared for learning transfer. Release exam2 untouched."))
    print("Research bank",len(output),len(evidence),flush=True)

if __name__=="__main__":
    make()
