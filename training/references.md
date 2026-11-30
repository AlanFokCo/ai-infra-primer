# references.md — training 维度文献索引与术语表

本文件是 training 维度全部章节的引用唯一事实源。核心规则：**先收录后引用**——条目由各波 research pass 核实后写入本文件，章节正文才能引用；`scripts/lint-chapter.sh` 检查项 4 强制执行：正文出现的 arXiv ID 在本文件 grep 不到即 lint FAIL。写作 agent 不新增条目，只引用已有条目。

## 写入规则

- 条目只由 research pass 写入；「核实日期」= 当次核实 ID / URL 的日期（YYYY-MM-DD）。spec 中 `⟨verify⟩` 标记的条目必须经 WebFetch 复核（arXiv abs 页 / HF config / repo 路径）后才收录。
- 非 arXiv 来源（blog、官方文档、repo 文件、无 arXiv 的经典文献）在「arXiv ID / URL」字段写完整 URL 或标准出处（如「Polyak 1964, USSR Computational Mathematics」）。lint 只机械核对 arXiv ID，URL 条目的真实性由 research pass 与 evaluator 把关。
- 「证据等级」五档：[A] / [B] / [C] / [W] / 教学参照，定义见 STYLE_GUIDE §6；training 维度对方法/框架锚点的口径细化（paper + official code 即 [A]、无 paper 的官方库为教学参照）见 training spec §4.1。[W] 级找到正式 paper 后的回升判定同 STYLE_GUIDE §6。
- key 为小写 slug，全文件唯一，取论文或资源的通用短名（如 `zero`、`megatron-lm`）。
- 章节写完（或引用关系变化）后回写「被引章节」；一条目被多章引用时逗号分隔累加（如 `4.1, 4.2`）。
- 正文引用格式 `[Rafailov et al., 2023]`，链接到本文件对应条目（spec §4.6 / STYLE_GUIDE §6）。

## 条目 schema

每条目七个字段：

| 字段 | 含义 |
| --- | --- |
| key | 条目唯一 slug（小写） |
| 标题 | 论文 / 资源标题 |
| 作者 | 第一作者 et al.，或机构名 |
| arXiv ID / URL | arXiv 编号；非 arXiv 来源写完整 URL |
| 证据等级 | [A] / [B] / [C] / [W] / 教学参照 |
| 核实日期 | research pass 核实日期（YYYY-MM-DD） |
| 被引章节 | 引用本条目的章节号，逗号分隔 |

条目写法（表头 + 分隔行 + 数据行；下行示例同时是 lint grep 的格式基准）：

```
| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
```

## 条目

按 Part 分组；research pass 向对应 Part 的表追加，chapter → sources 映射体现在「被引章节」字段。

> **W1 research pass 收录说明（2026-11-16）**：下列条目的 arXiv ID↔标题经 arXiv API（export.arxiv.org）复核——大部分经 spec 预核实（2026-11-16，见 spec 附录）与 spec 四路对抗审查（A/B/C 三路）双重核实；repo 路径经 GitHub contents API 核实。W1 写作只需要 Part 1-2 组；跨波共享锚点（deepseekv3 / llama3 / olmo2 等）随本表先行收录，后续波次扩充其余 Part 组。

### Part 1 · Autograd 与反向机制

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| baydin-ad-survey | Automatic Differentiation in Machine Learning: a Survey | Baydin et al. | arXiv:1502.05767 | [B] | 2026-11-16 | 1.1 |
| pytorch-repo | pytorch/pytorch repo（torch.autograd、torch.optim、torch.utils.checkpoint、torch.nn.utils.clip_grad_norm_、torch.distributed.checkpoint） | PyTorch | https://github.com/pytorch/pytorch | 教学参照 | 2026-11-16 | 1.1, 1.2, 1.3, 1.4, 1.5, 2.1, 2.2, 2.4, 4.1, 4.3, 7.4 |
| pytorch-ddp | PyTorch Distributed: Experiences on Accelerating Data Parallel Training | Li et al. | arXiv:2006.15704 | [A] | 2026-11-16 | 1.1, 1.5, 4.1 |
| flashattention | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | Dao et al. | arXiv:2205.14135 | [A] | 2026-11-16 | 1.2, 7.1 |
| liger-kernel | Liger Kernel: Efficient Triton Kernels for LLM Training | Hsu et al.（LinkedIn） | arXiv:2410.10989 ; https://github.com/linkedin/Liger-Kernel | [A] | 2026-11-16 | 1.2, 3.1 |
| gradient-checkpointing | Training Deep Nets with Sublinear Memory Cost | Chen et al. | arXiv:1604.06174 | [B] | 2026-11-16 | 1.2, 1.4 |
| megatron-sp | Reducing Activation Recomputation in Large Transformer Models | Korthikanti et al. | arXiv:2205.05198 | [A] | 2026-11-16 | 1.4, 4.4, 5.2, 6.1 |
| mixed-precision | Mixed Precision Training | Micikevicius et al. | arXiv:1710.03740 | [B] | 2026-11-16 | 1.3 |
| fp8-formats | FP8 Formats for Deep Learning | Micikevicius et al. | arXiv:2209.05433 | [B] | 2026-11-16 | 1.3 |
| deepseekv3 | DeepSeek-V3 Technical Report | DeepSeek-AI | arXiv:2412.19437 | [A] | 2026-11-16 | 1.3, 2.2, 2.3, 2.4, 4.4, 5.1, 5.3, 5.4, 5.5, 7.1, 7.2, 7.3, 7.5 |

### Part 2 · Optimizer 与 LR 动力学

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| polyak1964 | Some Methods of Speeding up the Convergence of Iteration Methods | Polyak | USSR Computational Mathematics and Mathematical Physics 4(5):1-17（无 arXiv） | [B] | 2026-11-16 | 2.1 |
| sutskever2013 | On the Importance of Initialization and Momentum in Deep Learning | Sutskever et al. | ICML 2013（PMLR 28(3):1139-1147，无 arXiv） | [B] | 2026-11-16 | 2.1 |
| adam | Adam: A Method for Stochastic Optimization | Kingma & Ba | arXiv:1412.6980 | [B] | 2026-11-16 | 2.2 |
| adamw | Decoupled Weight Decay Regularization | Loshchilov & Hutter | arXiv:1711.05101 | [A] | 2026-11-16 | 2.2, 2.4 |
| amsgrad | On the Convergence of Adam and Beyond | Reddi et al. | arXiv:1904.09237 | [B] | 2026-11-16 | 2.2 |
| gpt3 | Language Models are Few-Shot Learners | Brown et al. | arXiv:2005.14165 | [B] | 2026-11-16 | 2.2, 2.3, 2.4, 7.2 |
| llama2 | Llama 2: Open Foundation and Fine-Tuned Chat Models | Touvron et al. | arXiv:2307.09288 | [A] | 2026-11-16 | 2.2, 4.4, 7.2 |
| llama3 | The Llama 3 Herd of Models | Grattafiori et al. | arXiv:2407.21783 | [A] | 2026-11-16 | 2.2, 2.3, 2.5, 4.3, 4.4, 5.1, 5.2, 5.5, 7.2, 7.3, 7.4, 7.5, 9.1, 9.4 |
| olmo2 | 2 OLMo 2 Furious | Team OLMo et al. | arXiv:2501.00656 | [A] | 2026-11-16 | 2.2, 2.3, 2.4, 4.4, 5.5, 7.2, 7.3 |
| critical-batch | An Empirical Model of Large-Batch Training | McCandlish et al. | arXiv:1812.06162 | [B] | 2026-11-16 | 1.5, 2.1, 2.3 |
| linear-scaling | Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour | Goyal et al. | arXiv:1706.02677 | [B] | 2026-11-16 | 2.1, 2.3 |
| minicpm | MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies | Hu et al. | arXiv:2404.06395 | [A] | 2026-11-16 | 2.3, 7.1, 7.2 |
| radam | On the Variance of the Adaptive Learning Rate and Beyond | Liu et al. | arXiv:1908.03265 | [A] | 2026-11-16 | 2.3 |
| glm-130b | GLM-130B: An Open Bilingual Pre-trained Model | Zeng et al. | arXiv:2210.02414 | [A] | 2026-11-16 | 2.4, 7.3 |
| st-moe | ST-MoE: Designing Stable and Transferable Sparse Expert Models | Zoph et al. | arXiv:2202.08906 | [B] | 2026-11-16 | 2.4, 3.1 |
| muon-blog | Muon: An optimizer for hidden layers（Keller Jordan 博客，Muon 原始出处） | Jordan | https://kellerjordan.github.io/posts/muon/ | 教学参照 | 2026-11-16 | 2.5 |
| muon-repo | KellerJordan/Muon repo（Newton-Schulz 迭代官方实现） | Jordan | https://github.com/KellerJordan/Muon | 教学参照 | 2026-11-16 | 2.5 |
| moonlight | Muon is Scalable for LLM Training（Moonlight） | Liu et al.（Moonshot AI） | arXiv:2502.16982 ; https://github.com/MoonshotAI/Moonlight | [A] | 2026-11-16 | 2.5, 7.2, 7.3 |
| kimi-k2 | Kimi K2: Open Agentic Intelligence | Kimi Team | arXiv:2507.20534 | [A] | 2026-11-16 | 2.5, 5.5, 7.3 |

### Part 3 · Loss 函数族

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| label-smoothing | Rethinking the Inception Architecture for Computer Vision（label smoothing 出处） | Szegedy et al. | arXiv:1512.00567 | [B] | 2026-11-17 | 3.1 |
| focal-loss | Focal Loss for Dense Object Detection | Lin et al. | arXiv:1708.02002 | [B] | 2026-11-17 | 3.1 |
| chameleon | Chameleon: Mixed-Modal Early-Fusion Foundation Models（z-loss 输出侧出处） | Chameleon Team | arXiv:2405.09818 | [B] | 2026-11-17 | 3.1 |
| bradley-terry | Rank Analysis of Incomplete Block Designs: The Method of Paired Comparisons | Bradley & Terry | Biometrika 39(3/4):324-345（1952，无 arXiv） | [B] | 2026-11-17 | 3.2, 9.2, 9.3 |
| christiano | Deep Reinforcement Learning from Human Preferences | Christiano et al. | arXiv:1706.03741 | [B] | 2026-11-17 | 3.2, 8.1, 9.2, 9.4 |
| dpo | Direct Preference Optimization: Your Language Model is Secretly a Reward Model | Rafailov et al. | arXiv:2305.18290 ; https://github.com/eric-mitchell/direct-preference-optimization | [A] | 2026-11-17 | 3.2, 9.3 |
| trl-repo | huggingface/trl repo（SFT/DPO/GRPO 等 trainer；TRL 无独立论文） | HuggingFace | https://github.com/huggingface/trl | 教学参照 | 2026-11-17 | 3.2, 6.3, 9.1, 9.3, 9.4 |

### Part 4 · 数据并行与显存切分

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| zero | ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Rajbhandari et al. | arXiv:1910.02054 | [A] | 2026-11-17 | 4.1, 4.2, 4.4, 5.5, 6.2 |
| zero-offload | ZeRO-Offload: Democratizing Billion-Scale Model Training | Ren et al. | arXiv:2101.06840 | [A] | 2026-11-17 | 4.2 |
| zero-infinity | ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning | Rajbhandari et al. | arXiv:2104.07857 | [A] | 2026-11-17 | 4.2 |
| zero-plusplus | ZeRO++: Extremely Efficient Collective Communication for Giant Model Training | Wang et al. | arXiv:2306.10209 | [A] | 2026-11-17 | 4.2 |
| deepspeed-repo | deepspeedai/DeepSpeed repo（ZeRO 各阶段实现；原 microsoft/DeepSpeed，组织已更名） | DeepSpeed | https://github.com/deepspeedai/DeepSpeed | [A] | 2026-11-17 | 4.2, 6.3 |
| fsdp | PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel | Zhao et al. | arXiv:2304.11277 | [A] | 2026-11-17 | 4.2, 4.3, 4.4, 5.5, 7.4 |
| torchtitan-repo | pytorch/torchtitan repo（PyTorch 原生最小训练栈） | PyTorch | https://github.com/pytorch/torchtitan | 教学参照 | 2026-11-17 | 4.3, 6.3 |
| megatron-lm | Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism | Shoeybi et al. | arXiv:1909.08053 ; https://github.com/NVIDIA/Megatron-LM | [A] | 2026-11-17 | 4.1, 5.1, 5.2, 5.3, 5.4, 5.5, 6.1, 6.2, 7.4 |
| megatron-cluster | Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Narayanan et al. | arXiv:2104.04473 | [A] | 2026-11-17 | 5.3, 5.5, 6.2 |
| gshard | GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding | Lepikhin et al. | arXiv:2006.16668 | [B] | 2026-11-17 | 5.4 |


### Part 5 · 模型并行全家桶

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| gpipe | GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism | Huang et al. | arXiv:1811.06965 | [B] | 2026-11-17 | 5.3 |
| zero-bubble | Zero Bubble Pipeline Parallelism | Qi et al. | arXiv:2401.10241 | [A] | 2026-11-17 | 5.3 |
| ring-attention | Ring Attention with Blockwise Transformers for Near-Infinite Context | Liu et al. | arXiv:2310.01889 | [A] | 2026-11-17 | 5.2 |
| striped-attention | Striped Attention: Faster Ring Attention for Causal Transformers | Brandon et al. | arXiv:2311.09431 ; https://github.com/exists-forall/striped_attention | [A]（官方 repo 在 exists-forall org——论文首页脚注出处；2026-11-17 复审核实。教训：初查 togethercomputer 系查错 org） | 2026-11-17 | 5.2 |
| ulysses | DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models | Jacobs et al. | arXiv:2309.14509 | [A] | 2026-11-17 | 5.2 |

### Part 6 · Megatron-LM 与现代训练栈

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| nemo | NVIDIA NeMo Framework（Megatron-Core 的上游封装；注意：NeMo 主仓已重组，github.com/NVIDIA/NeMo 现 301 至 NVIDIA-NeMo/Speech） | NVIDIA | https://github.com/NVIDIA-NeMo/Speech | 教学参照 | 2026-11-17 | 6.3 |
| megatron-bridge | NVIDIA-NeMo/Megatron-Bridge repo（Megatron 模型训练库 + HF 双向转换；NeMo 重组后的 LLM 训练入口） | NVIDIA | https://github.com/NVIDIA-NeMo/Megatron-Bridge | 教学参照 | 2026-11-17 | 6.3 |
| verl | HybridFlow: A Flexible and Efficient RLHF Framework（veRL 论文） | Sheng et al. | arXiv:2409.19256 ; https://github.com/verl-project/verl | [A] | 2026-11-17 | 6.3, 8.5, 9.5 |
| openrlhf | OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework | Hu et al. | arXiv:2405.11143 ; https://github.com/OpenRLHF/OpenRLHF | [A] | 2026-11-17 | 6.3, 8.3, 8.5, 9.2 |
| olmo-core | allenai/OLMo-core repo（OLMo 2 的全开放训练栈） | AllenAI | https://github.com/allenai/OLMo-core | [A] | 2026-11-17 | 5.5, 6.3 |


### Part 7 · 预训练全流程

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| fineweb | The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale | Penedo et al. | arXiv:2406.17557 | [A] | 2026-11-17 | 7.1 |
| dclm | DataComp-LM: In search of the next generation of training sets for language models | Li et al. | arXiv:2406.11794 | [A] | 2026-11-17 | 7.1 |
| doremi | DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining | Xie et al. | arXiv:2305.10429 | [B] | 2026-11-17 | 7.1 |
| tensor-programs-v | Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer（µP / µTransfer） | Yang et al. | arXiv:2203.03466 | [B] | 2026-11-17 | 7.2 |
| glm-4.5 | GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models | GLM Team | arXiv:2508.06471 | [A] | 2026-11-17 | 7.1, 7.2, 7.5 |
| qwen3 | Qwen3 Technical Report | Qwen Team | arXiv:2505.09388 | [A] | 2026-11-17 | 7.2, 9.5 |
| qwen2.5-1m | Qwen2.5-1M Technical Report | Qwen Team | arXiv:2501.15383 | [A] | 2026-11-17 | 7.5 |
| yarn | YaRN: Efficient Context Window Extension of Large Language Models | Peng et al. | arXiv:2309.00071 | [A] | 2026-11-17 | 7.5 |


### Part 8 · RL 数学详解

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| williams1992 | Simple statistical gradient-following algorithms for connectionist reinforcement learning（REINFORCE） | Williams | Machine Learning 8:229-256（1992，无 arXiv） | [B] | 2026-11-17 | 8.1 |
| sutton1999 | Policy Gradient Methods for Reinforcement Learning with Function Approximation | Sutton et al. | NeurIPS 1999（无 arXiv） | [B] | 2026-11-17 | 8.1 |
| sutton-barto | Reinforcement Learning: An Introduction（第 2 版） | Sutton & Barto | MIT Press 2018，http://incompleteideas.net/book/the-book-2nd.html | [B] | 2026-11-17 | 8.1, 8.2 |
| greensmith2004 | Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning（最优 baseline 方差最小化的标准出处） | Greensmith et al. | JMLR 5:1471-1530（2004，无 arXiv） | [B] | 2026-11-18 | 8.1 |
| gae | High-Dimensional Continuous Control Using Generalized Advantage Estimation | Schulman et al. | arXiv:1506.02438 | [B] | 2026-11-17 | 8.2, 8.3 |
| ppo | Proximal Policy Optimization Algorithms | Schulman et al. | arXiv:1707.06347 | [B] | 2026-11-17 | 8.3 |
| trpo | Trust Region Policy Optimization | Schulman et al. | arXiv:1502.05477 | [B] | 2026-11-17 | 8.3 |
| cleanrl | vwxyzjn/cleanrl repo（PPO 等单文件教学实现） | Huang et al. | https://github.com/vwxyzjn/cleanrl | 教学参照 | 2026-11-17 | 8.2, 8.3 |
| deepseekmath | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models（GRPO 出处） | Shao et al. | arXiv:2402.03300 | [A] | 2026-11-17 | 8.4, 9.5 |
| deepseek-r1 | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI | arXiv:2501.12948 | [A] | 2026-11-17 | 8.4, 9.5 |
| dapo | DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Yu et al. | arXiv:2503.14476 | [A] | 2026-11-17 | 8.4, 9.5 |
| dr-grpo | Understanding R1-Zero-Like Training: A Critical Perspective（Dr.GRPO 出处） | Liu et al. | arXiv:2503.20783 | [A] | 2026-11-17 | 8.4, 9.5 |
| gspo | Group Sequence Policy Optimization | Zheng et al. | arXiv:2507.18071 | [A] | 2026-11-17 | 8.4 |
| schulman-kl | Approximating KL Divergence（k1/k2/k3 KL 估计器出处） | Schulman | http://joschu.net/blog/kl-approx.html（2020 博客，无 arXiv） | 教学参照 | 2026-11-17 | 8.4, 9.2 |
| vllm | Efficient Memory Management for Large Language Model Serving with PagedAttention | Kwon et al. | arXiv:2309.06180 | [A] | 2026-11-17 | 8.5 |


### Part 9 · 后训练全流程

| key | 标题 | 作者 | arXiv ID / URL | 证据等级 | 核实日期 | 被引章节 |
| --- | --- | --- | --- | --- | --- | --- |
| instructgpt | Training language models to follow instructions with human feedback | Ouyang et al. | arXiv:2203.02155 | [B] | 2026-11-17 | 9.2 |
| ipo | A General Theoretical Paradigm to Understand Learning from Human Preferences（IPO / ΨPO） | Azar et al. | arXiv:2310.12036 | [B] | 2026-11-17 | 9.3 |
| kto | KTO: Model Alignment as Prospect Theoretic Optimization | Ethayarajh et al. | arXiv:2402.01306 | [A] | 2026-11-17 | 9.3 |
| simpo | SimPO: Simple Preference Optimization with a Reference-Free Reward | Meng et al. | arXiv:2405.14734 | [A] | 2026-11-17 | 9.3 |
| orpo | ORPO: Monolithic Preference Optimization without Reference Model | Hong et al. | arXiv:2403.07691 | [A] | 2026-11-17 | 9.3 |
| star | STaR: Bootstrapping Reasoning with Reasoning | Zelikman et al. | arXiv:2203.14465 | [B] | 2026-11-17 | 9.4 |
| lima | LIMA: Less Is More for Alignment | Zhou et al. | arXiv:2305.11206 | [B] | 2026-11-17 | 9.1 |
| kimi-k1.5 | Kimi k1.5: Scaling Reinforcement Learning with LLMs | Kimi Team | arXiv:2501.12599 | [A] | 2026-11-17 | 9.5 |

## 术语表

全书术语累积表：章节首现概念按「中文（English Term）」格式处理（STYLE_GUIDE §1）后在此登记——「中文处理」记录该术语的全书统一写法（译名或保留英文），保证跨章一致。各波次追加。本表覆盖 training 维度自身机制术语（autograd 与算子反向 / optimizer 与 LR / 混合精度与 FP8 / 数据并行与显存切分 / 模型并行全家桶 / Megatron 与现代训练栈 / 预训练全流程 / RL 数学 / 后训练全流程）。**列语义**：「首次出现章节」= 该术语首次进入某章自身的机制解释或数值账的章；纯前瞻指针（「X 归 N 章」）与单纯示例标签不计；首次实质引入章与正式定义章不同时在「中文处理」列注后者。recap 兄弟维度术语注源章号（正式定义在 models/inference/gpu/cluster 者注「recap models N.N」等）。符号约定（n / N / B / T / b / m / d / t / c / p / e / s / h / L / α / β / γ / η / ε / λ / κ / τ / δ / Σ 等）以 training spec §4.3 统一表为准，不在本表重复。

| 英文术语 | 中文处理 | 首次出现章节 |
| --- | --- | --- |
| computation graph / DAG | 计算图（computation graph）；算子节点 × tensor 边的有向无环图（DAG），反向按逆拓扑序执行 | 1.1 |
| autograd | 保留英文（autograd）；grad_fn 链 / AccumulateGrad / save_for_backward / 版本计数 | 1.1 |
| adjoint | 伴随量（adjoint）；x̄ = ∂L/∂x，fan-out 处沿全部路径求和（.grad += 累加的原型） | 1.1 |
| vjp / jvp | 向量-雅可比积（vjp）/ 雅可比-向量积（jvp，切线 tangent）；Jacobian 永不物化 | 1.1 |
| forward mode / reverse mode | 前向模式（forward mode）/ 反向模式（reverse mode）；n≪m 用前向、m≪n 用反向，LLM 只能反向 | 1.1 |
| automatic differentiation (AD) | 自动微分（AD）；对照符号微分（表达式膨胀）/ 数值微分（差商） | 1.1 |
| chain rule / backpropagation | 链式法则；定义 recap models 1.1，本章给出逐节点 vjp 执行形式（反向传播 = 反向模式执行） | 1.1 |
| define-by-run / graph-mode APIs | 动态图（define-by-run）；retain_graph / no_grad / inference_mode / detach 四 API 语义；编译栈归 gpu 3.3 / 5.4 | 1.1 |
| matmul backward | 保留英文（matmul）；∂L/∂A = GBᵀ、∂L/∂B = AᵀG 母式，FLOPs 比 = 2，batched 逐 batch 成立；gradcheck 数值证伪 | 1.2 |
| softmax-CE fused backward | softmax-CE 融合反向；p − e_y 消除 1/p_y 奇点；mean / sum 归约（reduction）口径 | 1.2 |
| RMSNorm / LayerNorm / GELU / SiLU / SwiGLU backward | 保留英文；前向定义 recap models 2.6 / 2.7，本章给反向闭式与 save 清单 | 1.2 |
| scatter-add / embedding backward | 保留英文（scatter-add，index_add 语义）；行稀疏梯度；weight tying 两路求和（recap models 2.2） | 1.2 |
| inverted dropout / RNG state replay | 保留英文（inverted dropout）；mask 复用或计数器型 RNG（Philox）状态重抽 | 1.2 |
| FlashAttention backward | 保留英文；前向 recap models 4.1，反向存 O + 行统计、重算 S/P，FLOPs 比 2.5；重计算（recomputation，算力换内存）思想源头 | 1.2 |
| FLCE / chunked CE | 保留英文（fused linear cross-entropy / chunked cross-entropy）；logits 永不全量物化（Liger Kernel） | 1.2 |
| mixed precision | 混合精度（mixed precision）；fp32 master + loss scaling + fp32 累加三件套 | 1.3 |
| fp32 / fp16 / bf16 / FP8 (E4M3 / E5M2) | 保留英文；位布局与范围对照表；E4M3 权重/激活、E5M2 梯度（格式论文分工） | 1.3 |
| normal / subnormal / binade | 正规数（normal）/ 次正规数（subnormal）/ 二倍程（binade）；fp16 下溢界 2^-24、machine epsilon | 1.3 |
| master weights | 主权重（fp32 master weights）；更新下溢 + 大数吃小数两机制（安全比值上限 2^p） | 1.3 |
| loss scaling / GradScaler / autocast | 保留英文；scale 恒等式 + 可行窗口 + 动态进退（2^16 起、溢出减半、2000 步翻倍）；AMP 按算子 cast 策略 | 1.3 |
| fine-grained quantization | 细粒度量化（1×128 激活 tile / 128×128 权重块）；online vs delayed quantization；per-tensor scaling 对照 | 1.3 |
| Fprop / Dgrad / Wgrad | 保留英文；Linear 三个 GEMM（V3 全 FP8）；CUDA Core 提升累加（N_C=128）与 E5M6 例外 | 1.3 |
| activation memory | 激活内存（activation memory）；源头 recap models 1.2 账二，逐算子字节账 sbh(34 + 5as/h) | 1.4 |
| gradient checkpointing | 梯度检查点（gradient checkpointing，亦称激活检查点 / re-materialization）；正式定义 recap models 1.2，√L 分段最优（+33%） | 1.4 |
| full / selective activation recomputation | 全量 / 选择性重计算；selective 只重算 attention 核心（GPT-3 省 70% 激活付 2.7% FLOPs） | 1.4 |
| torch.utils.checkpoint (use_reentrant) | 保留英文；重入 / 非重入两版，saved_tensors_hooks 占位 + early stop | 1.4 |
| RNG state stash / restore | 保留英文（preserve_rng_state / fork_rng）；重算一致性（dropout mask 逐位复现）的正确性条件 | 1.4 |
| gradient accumulation | 梯度累积（gradient accumulation）；m 个 micro-batch 累加 ≡ 大 batch（等权 / 逐样本独立 / token 口径三前提） | 1.5 |
| micro-batch | 保留英文（micro-batch）；每设备 b 条序列，激活峰值 ∝ b | 1.5 |
| effective batch (tokens) | 等效 batch（effective batch）；B_tok = b·m·d·T，配方比较只认 tokens/step | 1.5 |
| no_sync | 保留英文（DDP no_sync）；context 内关同步 hook（前向须包入），通信 ÷ m | 1.5 |
| SGD / GD | 随机梯度下降（SGD）/ 梯度下降（GD）；mini-batch 估计无偏、协方差 Σ/B | 2.1 |
| learning rate (lr) | 学习率（learning rate, lr）；正文一律记 lr | 2.1 |
| gradient noise scale / critical batch size | 梯度噪声尺度（B_simple = trΣ/‖g‖²）/ 临界 batch；一阶定义本章，精确口径与测量 2.3 | 2.1 |
| linear scaling rule | 线性缩放规则（linear scaling rule）；η ∝ B 噪声主导区近似（Goyal），失效边界 2.3 | 2.1 |
| momentum / EMA / velocity | 动量（momentum）/ 指数移动平均（EMA）/ 速度（velocity）；两形式等价 η' = η/(1−β)；CM / Nesterov（NAG）外推点求梯 | 2.1 |
| condition number / heavy ball | 条件数（condition number κ）/ 保留英文（heavy ball，Polyak 1964）；二次碗速率 κ vs √κ（Hessian / 光滑常数 L） | 2.1 |
| optimizer states | 优化器状态（optimizer states）；momentum buffer 第一份常驻账，内存账 recap models 1.2 式 (8) | 2.1 |
| Adam / AdamW | 保留英文；两阶矩 EMA + bias correction + ε；AdamW 解耦 weight decay | 2.2 |
| per-coordinate adaptivity | 逐坐标自适应（per-coordinate adaptivity）；步长除以坐标梯度尺度、缩放不变；信噪比（SNR）读法 | 2.2 |
| bias correction | 偏差校正（bias correction）；零初始化权重和 1 − β^t，首步固定 η·sign(g) | 2.2 |
| epsilon regimes | ε 两个 regime（自适应 / 线性）；分界 v̂ ≈ ε²（OLMo 2 1e-5 → 1e-8） | 2.2 |
| AMSGrad / regret | 保留英文；v̂^max 单调分母修 Adam 不收敛反例（在线凸优化 regret 框架） | 2.2 |
| weight decay / L2 regularization | 保留英文（weight decay）/ L2 正则；SGD 下等价、Adam 下不等价（四层扭曲）；param groups no-wd 名单 | 2.2 |
| foreach / fused optimizer | 保留英文；优化器算子融合变体（_multi_tensor / _fused_adam） | 2.2 |
| warmup | 保留英文（warmup）；Post-LN 梯度剖面（recap models 2.7）+ RAdam 早期 v̂ 方差两个独立论证 | 2.3 |
| lr schedule (cosine / linear / WSD) | 保留英文（lr schedule）；WSD（warmup-stable-decay）梯形 stable 段可延长、checkpoint 复用分叉 decay（MiniCPM） | 2.3 |
| RAdam | 保留英文；ρ_t ≤ 4 关自适应项，warmup = 方差截断的解析形式 | 2.3 |
| sqrt rule / noise scale | sqrt 规则（η ∝ √B，Adam 系经验）/ 噪声尺度（B_noise vs B_simple）；两 batch 梯度范数测量法 | 2.3 |
| temperature (lr/batch) | 温度（McCandlish App. C：T = ε/B，非物理温度；采样温度 recap models 1.1） | 2.3 |
| batch ramp / annealing | 保留英文（batch ramp-up）/ 退火（annealing）；ramp 步数账 7.2 §3，数据课程角色 7.1 §5 / 7.5 §2 | 2.3 |
| gradient clipping / global norm clipping | 梯度裁剪 / 全局范数裁剪；1.3 unscale 顺序、1.5 累加后顺序语义先立；全体等比缩放只缩不放（clip_grad_norm_） | 2.4 |
| per-value clipping | 逐值裁剪（per-value clipping）；ℓ∞ 盒子投影，方向扭曲（(100,1) 扭 44.4°） | 2.4 |
| grad norm / total_norm | 保留英文；分位数定阈值 + 触发率监控，spike 先行指标（7.3） | 2.4 |
| consistent clipping | 一致裁剪假设（consistent clipping）；保险丝 vs 归一化 regime，v 宿醉 ≈ 1/(1−β₂) 步 | 2.4 |
| loss spike / EGS | 保留英文（loss spike）；四类机制预告（详拆 7.3）；EGS = embedding gradient shrink（GLM-130B α=0.1） | 2.4 |
| stability primitives / DeepNorm | 稳定原语（stability primitives）placement 总图；DeepNorm 型 Post-LN 主支有界（LN 变体分析 recap models 2.7） | 2.4 |
| Muon | 保留英文；隐藏层矩阵优化器（momentum → NS 正交化 → RMS 匹配 → wd，Moonlight） | 2.5 |
| spectral norm / nuclear norm | 谱范数（spectral norm）/ 核范数（nuclear norm）；对偶范数配对，范数约束最速下降框架 | 2.5 |
| msign / Newton-Schulz | 矩阵符号函数（msign = UVᵀ，最近半正交矩阵）/ 保留英文（NS 迭代）；五次系数 (3.4445, −4.7750, 2.0315)，5 步 bf16 | 2.5 |
| RMS matching | RMS 尺度匹配；0.2·√max(A,B) 对齐 AdamW 经验 RMS（0.2–0.4） | 2.5 |
| MuonClip / QK-Clip | 保留英文；post-update 逐 head 权重缩放（τ=100），不进计算图；监控量 max attention logit | 2.5 |
| Distributed Muon | 保留英文；ZeRO-1 分片 + DP gather + 全矩阵 NS | 2.5 |
| cross-entropy (training-side) | 交叉熵（cross-entropy）；定义 recap models 1.1，per-token 平均 / mask / 归约训练侧口径 | 3.1 |
| loss mask | 保留英文（loss mask）；屏蔽监督不屏蔽计算，ignore_index = −100；定义 recap models 8.3 | 3.1 |
| logsumexp | 保留英文；max 减法 log 域对偶（recap models 2.3 §4），值域 [m, m + log V] | 3.1 |
| label smoothing / focal loss | 标签平滑（label smoothing）/ 保留英文（focal loss）；LS 有限最优 logit gap ≈ 14 nats；focal 改逐样本权重、LLM 无对应结构 | 3.1 |
| z-loss | 保留英文（z-loss）；梯度 2 log Z·p 管平移方向；谱系 recap models 4.5（ST-MoE）/ 8.5（Chameleon） | 3.1 |
| injection point / QK-norm / soft-capping | 注入点（injection point）；三手段对照，QK-norm / soft-capping 公式 recap models 2.7 | 3.1 |
| vocab-parallel CE / auxiliary loss | 词表并行交叉熵（VocabParallelCrossEntropy，三次 [B,T] all-reduce）/ 辅助 loss（加权 = 梯度量级配比） | 3.1 |
| Bradley-Terry / random utility model | 保留英文（BT）/ 随机效用模型；Gumbel 差 = logistic ⇒ P = σ(r_w − r_l)，Luce 公理路径 | 3.2 |
| reward model (RM) | 奖励模型（reward model, RM）；BT 负对数似然目标，完整训练配方 9.2 | 3.2 |
| pairwise preference / shift unidentifiability | 成对偏好（pairwise preference）/ reward 平移不可识别性（gauge）；等价类 [r] = {r + c(x)}，DPO 伏笔 9.3 | 3.2 |
| InfoNCE / contrastive objective | 保留英文（InfoNCE）/ 对比目标；推导 recap models 6.2，接口形态（anchor, positive, batch 内负样本） | 3.2 |
| on-policy / off-policy / offline | 保留英文；判据 = 目标期望号下的采样分布是谁，判据表兑现 9.4 §7 | 3.2 |
| reference policy | 参考策略（reference policy, π_ref）；被求值的固定函数，不是采样源 | 3.2 |
| TRL | 保留英文（huggingface/trl）；DPOTrainer 三键 + 对半拼批 + fused LM head；SFTTrainer 9.1 / GRPOTrainer 8.4 | 3.2 |
| data parallelism (DP) | 数据并行（data parallelism, DP）；d 副本梯度平均 = 大 batch 梯度（1.5 §4 组合式先立） | 4.1 |
| DDP | 保留英文（DistributedDataParallel）；bucket 化 / hook / overlap / 平均语义（1.1 §6.1 hook 挂接为背景） | 4.1 |
| all-reduce / ring | 保留英文；集合原语语义与消息账 recap gpu 8.1；ring = scatter-reduce + all-gather，每 rank 2(d−1)/d·M | 4.1 |
| bucket / overlap | 桶（bucket，参数注册逆序入桶，默认 25 MiB）/ 通信计算重叠（overlap）；判据：桶通信 ≤ 剩余反向时间 | 4.1 |
| asynchronous SGD / staleness | 异步 SGD（parameter server 路线）/ 陈旧度（staleness）；RL 版本错位 8.5 §5，cluster 4.3 recap | 4.1 |
| model states (16N) | 模型状态（参数 / 梯度 / 优化器态三态账）；分解 recap models 1.2 式 (8)，DDP 不省显存 ⇒ ZeRO 动机 | 4.1 |
| NCCL / Gloo | 保留英文；集合通信库，变体选择与走读 recap gpu 8.3 / 8.4 / 10.2 | 4.1 |
| ZeRO (ZeRO-1/2/3) | 保留英文；优化器态 / 梯度 / 参数逐阶切分（P_os / P_g / P_p）；1/2 通信与 DP 严格相等，3 上限 ×1.5 | 4.2 |
| reduce-scatter | 保留英文；梯度归约到 owner 分区（原语 recap gpu 8.1） | 4.2 |
| ZeRO-Offload / DPU / CPU Adam | 保留英文；CPU 卸载 4N bytes/step PCIe 下界（硬件 recap gpu 7.2 / 7.3）+ 一步延迟参数更新（DPU）+ SIMD 重写 Adam | 4.2 |
| ZeRO-Infinity | 保留英文；NVMe 第三层 + bandwidth-centric partitioning（跨设备聚合带宽）；memory-centric tiling | 4.2 |
| ZeRO++ (qwZ / hpZ / qgZ) | 保留英文；INT8 权重通信 / 节点内副本 / INT4 梯度 all-to-all，跨节点 3M → 0.75M | 4.2 |
| DeepSpeed / prefetch | 保留英文；ZeRO 原厂实现（stage 枚举 = 该阶新切什么）；trace 预取（FSDP 排序 4.3 §4） | 4.2 |
| all-to-all | 保留英文；无归约语义集合通信（每 rank / 每 peer 账 recap gpu 8.1）；EP dispatch/combine 5.4、Ulysses 5.2 | 4.2 |
| FSDP / FSDP2 | 保留英文（Fully Sharded Data Parallel）；FSDP = ZeRO-3 的 PyTorch 实现；FSDP2 per-param DTensor 重写 | 4.3 |
| FlatParameter | 保留英文；flatten-concat-chunk（padding ≤ F−1），33M 元素通信效率悬崖 | 4.3 |
| hybrid sharding (HSDP) | 混合分片（hybrid sharding）；组内分片 + 组间复制，跨机流量 ≈ 1/G | 4.3 |
| reshard_after_forward / unshard | 保留英文；前向后是否释放参数（三档 ↔ ZeRO 阶）；峰值 = 16N/d + 2P_u(2 + n_pf) + 激活 + buffer | 4.3 |
| DTensor / meta device | 保留英文（distributed tensor）；dim-0 分片、state dict 免通信；meta 上建图分片先于物化 | 4.3 |
| MixedPrecisionPolicy | 保留英文；param_dtype / reduce_dtype 分离（fp32 归约梯度字节翻倍） | 4.3 |
| TorchTitan / device mesh | 保留英文；PyTorch 原生最小栈接线样本（栈对照 6.3）；多维 mesh 组装归 5.5 / 6.3 | 4.3 |
| MFU | 算力利用率（model FLOPs utilization）；定义 recap models 1.2，四个口径开关与三家披露对照 | 4.4 |
| effective training time / GPU-hours | 有效训练时间占比 / 保留英文（GPU-hours）；Llama-3 直报 vs DeepSeek-V3 卡时反推 | 4.4 |
| NVLink / InfiniBand (IB) | 保留英文；节点内 vs 跨节点带宽量级差（硬件 recap gpu 7.1 / 9.1） | 4.4 |
| model parallelism (MP) | 模型并行（model parallelism）；TP/SP/CP/PP/EP 家族总称（组合总账 5.5） | 5.1 |
| tensor parallelism (TP) | 张量并行（tensor parallelism, TP）；沿宽度维切参数、通信搬激活，节点内度数 ≤ 8 | 5.1 |
| column / row parallel / f / g | 列切（column parallel）/ 行切（row parallel）；f 前向恒等 / 反向 all-reduce，g 相反（共轭算子） | 5.1 |
| head partitioning / GQA / MLA | 按 head 切分（head 独立性免通信，t 整除 a）；GQA KV 复制 / MLA latent 无处可切（结构 recap models 4.1） | 5.1 |
| VocabParallelEmbedding | 保留英文；词表维切分查表 + 掩码置零 + all-reduce | 5.1 |
| TP-group RNG partitioning | TP 组 RNG 分区管理；复制区段共享 / 分片区段独立（Megatron random.py） | 5.1 |
| sequence parallelism (SP) | 序列并行（sequence parallelism, SP）；复制区段沿 s 切，AG/RS 对替换 f/g 通信恒等 | 5.2 |
| context parallelism (CP) | 上下文并行（context parallelism, CP）；独立进程组沿序列切，attention 轮转 K/V（通信侧 gpu 10.4 recap） | 5.2 |
| Ring Attention | 保留英文；K/V 分块轮转 c−1 步 + online softmax 逐块累积（引理 recap models 4.1） | 5.2 |
| causal load balancing (striped / zigzag) | causal 负载均衡；倾斜比 2c/(c+1) → 2；striped 取余条带（近似）/ zigzag 2c 半块首末配对（精确） | 5.2 |
| Ulysses | 保留英文（DeepSpeed Ulysses）；all-to-all 换维，每卡 ≈ 8bsh/c，c ≤ a（GQA 下 a_kv） | 5.2 |
| pipeline parallelism (PP) / P2P | 流水线并行（pipeline parallelism, PP）；按层切 p 个 stage，P2P send/recv 边界通信与 N 无关 | 5.3 |
| pipeline bubble / GPipe | 流水线气泡（pipeline bubble）；(p−1)/(m+p−1)（GPipe）vs (p−1)/m（Megatron）两口径；GPipe 全 F 后全 B + flush | 5.3 |
| 1F1B / in-flight | 保留英文（PipeDream-Flush）；warmup / steady / cooldown 三相，气泡不变峰值 ≤ p 份；in-flight = 前向已完成反向未完成份数 | 5.3 |
| interleaved 1F1B | 保留英文（virtual stage / model chunk）；每设备 v 个不相邻层段，气泡 ÷v 通信 ×v；scatter/gather 优化跨机 ÷t | 5.3 |
| Zero Bubble (B/W split) | 保留英文；反向拆 input-grad（B）/ weight-grad（W），W 填气泡；ZB-H1/H2/1p/2p/V，post-validation 旁路同步 | 5.3 |
| DualPipe | 保留英文；双向流水线 + chunk 内计算通信重叠（DeepSeek-V3），参数 ×2 | 5.3 |
| MoE / expert parallelism (EP) | 保留英文（MoE）/ 专家并行（EP）；模型侧 recap models 2.6 / 4.5，训练系统层本章（gpu 10.3 recap） | 5.4 |
| dispatch / combine | 保留英文；两次 all-to-all（置换矩阵 P 与其加权转置）；permute / unpermute | 5.4 |
| capacity factor / dropless | 保留英文（capacity factor, CF）/ dropless（grouped GEMM 变长组批）；溢出 / 丢弃 / padding 三笔系统账（kernel recap gpu 6.2） | 5.4 |
| node-limited routing | 组限定分发（node-limited routing）；副本扇出 ≤ M 节点（V3 M=4，模型侧公式 recap models 4.5） | 5.4 |
| aux-loss-free bias / tail latency | 保留英文（aux-loss-free）/ 尾延迟（tail latency）；偏置 = 队列长度积分控制器（数学 recap models 4.5）；层时间 ∝ max_j R_j 木桶 | 5.4 |
| DeepEP / two-level forwarding | 保留英文（DeepEP）/ 两级转发内核；IB → NVLink 同序号 GPU 接力，20/132 SM 专责通信（recap gpu 9.2 / 10.3） | 5.4 |
| random routing (GShard) | 保留英文；第二 expert 按门控权重概率改派做负载平滑 | 5.4 |
| placement rules | 放置规则（topology-bandwidth matching）；TP 进节点 / PP 跨节点 / DP 最外层 / EP 折中 / CP 按需 | 5.5 |
| world size product constraint / expert grid | world size 乘积约束；world = t·c·p·d = t'·p·e·d_e，相容条件 d = e·d_e（expert 网格） | 5.5 |
| group tree (mixed-radix rank mapping) | 进程组树（group 树）；混合进制分解，内层维度组连续 rank（代码走读 6.2） | 5.5 |
| RoCE | 保留英文（RoCE, RDMA over Converged Ethernet）；K2 / Llama-3 跨节点网络（recap gpu 9.1） | 5.5 |
| Megatron-LM / Megatron-Core | 保留英文；层栈并行原语（tensor_parallel / transformer / parallel_state 三层） | 6.1 |
| dgrad async fusion (allreduce_dgrad) | 保留英文；f 的反向 all-reduce 折进 GEMM backward 异步发出（CUDA_DEVICE_MAX_CONNECTIONS=1） | 6.1 |
| per-shard RNG streams / CPU initialization | 保留英文（CudaRNGStatesTracker）；DP 副本一致 / TP 分片互异 / 默认流不污染；CPU 路径先造全量再切、与度数无关 | 6.1 |
| RoPE / norm SP attribution | 旋转位置编码（RoPE，公式 recap models 2.5）；RoPE 归 TP 区段零通信、norm 归 SP 区段权重复制；GLU stride=2 交错分片 | 6.1 |
| DP-with-CP / embedding group | 保留英文（dp-cp）；权重梯度归约域并 CP（数据加载按纯 dp）；embedding group = PP 首末 stage（tied wgrad 归约） | 6.2 |
| main_grad buffer | 保留英文；权重梯度累加进连续缓冲 view（不进 .grad），bucket 就绪触发 RS | 6.2 |
| DistributedOptimizer (dist-opt) | 保留英文；Megatron ZeRO-1 族（显存 = ZeRO-1、通信 = ZeRO-2 同形、参数不切） | 6.2 |
| overlap_grad_reduce / overlap_param_gather | 保留英文；梯度 RS 与反向重叠 / 参数 AG 与下一 step 前向重叠 | 6.2 |
| recompute config / weight rematerialization | 保留英文；full/selective × uniform/block × num_layers；gtp_remat = 权重 remat（非激活重计算） | 6.2 |
| ShardedTensor / dist-ckpt | 保留英文；key + 全局 shape/offset + 本地分片元数据，保存/加载网格解耦（7.4）；gloo 镜像组供 CPU 侧通信 | 6.2 |
| NeMo / Megatron-Bridge | 保留英文；框架封装层 / HF ↔ Megatron 双向转换（NeMo 组织拆分现状） | 6.3 |
| OLMo-core / Megatron-DeepSpeed | 保留英文；数据/代码/配置/权重四全开复现锚点 / TP-PP + ZeRO 组合仓（2025-08 后无新提交） | 6.3 |
| torch.distributed.pipelining | 保留英文；PyTorch 原生 PP schedule API（TorchTitan 用） | 6.3 |
| data pipeline / FineWeb / DCLM | 数据管线五段（来源 / 过滤 / 去重 / 配比 / tokenize+pack）；FineWeb / DCLM 开放语料与消融协议锚点 | 7.1 |
| heuristic filtering / quality classifier | 启发式过滤（heuristic rules）/ 质量分类器（fastText 族）；perplexity 过滤（recap models 1.1）退居次要 | 7.1 |
| MinHash / LSH / Jaccard | 保留英文；碰撞率 = Jaccard 系数，banding S 形曲线阈值 (1/b)^(1/r) | 7.1 |
| per-snapshot dedup / SemDedup / Bloom filter | 逐快照去重（全局去重反伤，FineWeb 消融）/ 语义级去重（GLM-4.5）/ Bloom filter（DCLM，10TB+ 扩展） | 7.1 |
| domain mixing / DoReMi | 数据配比（domain mixing）/ 保留英文（DoReMi, group DRO）；手工表（Llama-3 50/25/17/8）vs minimax 超额损失学权重 | 7.1 |
| data curriculum | 数据课程（data curriculum）；稳定段粗数据、收尾段精数据（annealing 的数据侧角色） | 7.1 |
| packing / best-fit / block-diagonal mask | 保留英文（packing，文档拼接）；η_pack ≈ 1 − E[L]/(2T)；best-fit 截断取舍；块对角 mask + position_ids 逐文档重置（FA varlen / cu_seqlens） | 7.1 |
| proxy-model ablation | 代理模型消融；FineWeb 1.71B / 双种子 / 八基准协议（数据决策证据等级） | 7.1 |
| pretraining recipe | 预训练配方（recipe）；七家全字段对照（lr / bsz / warmup / decay / wd / β / ε / clip），未披露入表 | 7.2 |
| µP / µTransfer | 保留英文（maximal update parametrization）；宽度缩放结论表（隐藏/输出 Adam lr ∝ 1/fan_in）+ 小代理零样本迁移（2.5 §8 对照先立） | 7.2 |
| standard parametrization (SP) | 标准参数化（standard parametrization）；µP 对照基线（勿与 sequence parallelism SP 混） | 7.2 |
| scaled initialization / std convention | 深度缩放初始化（scaled initialization，残差输出投影方差 ×1/(2L)）vs 平坦 std 0.02（OLMo 2）/ 0.006（DSv3）；init 是参数化选择 | 7.2 |
| inference-aware over-training | 推理感知的过训练；tokens 预算 = 训练 + 服役期推理联合账（Chinchilla / compute-optimal recap models 1.3） | 7.2 |
| spike score | 保留英文（OLMo 2）；7σ / 1000 窗滚动判据的触发率 | 7.3 |
| update ratio / param norm | 更新比（update ratio, r = ‖Δθ‖/‖θ‖ ≈ 1e-3/step）/ 保留英文（param norm）；wd 平衡准稳态 RMS(θ*) ≈ √(η/2λ)·RMS(u) | 7.3 |
| attention entropy | attention 熵；塌缩向 one-hot / 摊平向均匀的异常指向（熵 recap models 1.1） | 7.3 |
| skip batch / rewind / re-warmup | 保留英文 / 回滚重训 / 重新 warmup；干预四档（rewind 须连优化器状态回滚；干净恢复免 warmup 7.4 §5） | 7.3 |
| SDC (silent data corruption) | 静默数据损坏（SDC）；不报错、无法提前检出，间接检出 + 硬件隔离（硬件错误分类 recap gpu 11.3） | 7.3 |
| reordered norm / n-gram filtering | 保留英文（reordered norm）；RMSNorm 移子层输出侧（OLMo 2）；重复 n-gram 两层过滤（清洗 + trainer mask，spike 顺序依赖） | 7.3 |
| checkpoint (five components) / exact resumption | 检查点五分量（参数 / 优化器态含 step 计数 / 三路 RNG / 全局数据游标 / schedule 相位）/ 精确续训（状态级精确，逐位不保证）；区别于 1.4 激活 checkpoint | 7.4 |
| consumed samples | 保留英文（consumed samples）；全局样本序号游标保 exactly-once（per-rank 偏移换度数失效） | 7.4 |
| DCP / resharding | 保留英文（torch.distributed.checkpoint）/ 重分片（resharding）；保存/加载网格解耦（机制位置 6.2 §5，RL 权重侧 8.5 §4，cluster 3.3 recap） | 7.4 |
| async checkpoint (staging) | 异步 checkpoint（async_save）；staging D2H + 后台写盘，双 future（staging_completion / upload_completion）；cluster 3.3 recap | 7.4 |
| MTBF / optimal checkpoint interval | 保留英文（MTBF，平均故障间隔）/ 最优存档间隔；466 次 / 54 天 ≈ 2.8h；T* = √(2δ·MTBF)，重启成本 R 不进最优条件（cluster 3.3 recap） | 7.4 |
| straggler / NCCL flight recorder | 掉队者（straggler）/ 保留英文（NCCL flight recorder）；检测 → 定位 → 隔离替换 → 恢复闭环（cluster 3.4 recap） | 7.4 |
| elastic training (rendezvous) | 弹性训练（elastic training）；torchrun rendezvous worker 增删不终止作业 + 并行度无关格式 | 7.4 |
| mid-training | 保留英文（mid-training）；分界三判据 = loss 仍 NTP + schedule 连续 + 量级 10^9–10^12（GLM-4.5 命名） | 7.5 |
| staged long-context extension | 分阶段长上下文扩展（staged extension）；配方 recap models 4.6 §4，training 侧成本账 C_k = B_k(2N_act + 2hLW_k) | 7.5 |
| Polyak averaging / model averaging | Polyak 平均（checkpoint 平均）；Llama-3 annealing 段 / OLMo 2 mid-training（9.1 §5 同机制） | 7.5 |
| long-document upsampling / position distribution | 长文档上采样（recap models 4.6）；窗长定成本、文档长度分布定长程信号（Qwen2.5-1M 75/25 配比） | 7.5 |
| training vs extrapolation window / FIM | 训练窗长 vs 推理外推窗长（两列不混排，DCA + YaRN recap models 4.6）/ 保留英文（FIM, fill-in-the-middle，合成长数据类型） | 7.5 |
| MDP / policy / trajectory | 马尔可夫决策过程（MDP）/ 策略（policy）/ 轨迹（trajectory）；LLM 映射 P 确定 / r 末端 / γ=1（吸收态 absorbing state / 截断 truncation） | 8.1 |
| reward-to-go / discount factor | 折扣回报（reward-to-go, G_t）/ 折扣因子（discount factor）；LLM 惯例 γ=1，末端奖励下 reward-to-go 退化为常数 | 8.1 |
| log-derivative trick / score function | 对数导数技巧（log-derivative trick）/ 得分函数（score function）；score 零均值是 baseline 合法性前提 | 8.1 |
| policy gradient theorem / causality lemma | 策略梯度定理（policy gradient theorem）/ 因果引理；轨迹 / Q / 状态分布（d^γ）三形式；过去奖励项只贡献方差 | 8.1 |
| Q / V function / baseline | 动作价值函数（Q^π）/ 状态价值函数（V^π）/ 基线（baseline）；无偏性 + 最优 baseline = score 范数平方加权 Q 平均 | 8.1 |
| REINFORCE / pseudo-loss | 保留英文（REINFORCE, Williams 1992）/ 伪损失（pseudo-loss）；credit 加权 log π，credit 必须 detach | 8.1 |
| credit assignment / contextual bandit | 信用分配（credit assignment）/ 保留英文（contextual bandit）；sequence-level ≡ token-level（链式分解），per-token baseline 是唯一杠杆 | 8.1 |
| noise floor / rollout | 噪声地板（Tσ²(σ_R² + μ_R²) 随序列长线性涨）/ 保留英文（rollout）；rollout:训练 FLOPs ≈ 1:3（系统侧 8.5，inference 9.3 recap） | 8.1 |
| actor-critic / advantage | 保留英文（actor-critic）/ 优势函数（advantage, A = Q − V）；E_a[A] = 0 | 8.2 |
| Bellman equation / TD(0) / bootstrap | Bellman 方程 / 保留英文（TD(0) / bootstrap）；半梯度（semi-gradient）口径，target stop-gradient（8.1 §4.3 推导先引） | 8.2 |
| TD residual (δ) | TD 残差（Bellman residual）；V 精确时是 advantage 的一步无偏估计 | 8.2 |
| GAE / λ-return | 保留英文（generalized advantage estimation）；(γλ)^l 残差折扣和，偏差-方差旋钮 λ；critic 回归目标 R̂ = Â + V（λ-return） | 8.2 |
| entropy bonus / γ-just | 熵奖励（entropy bonus）/ 保留英文（γ-just）；维持探索（熵塌缩对策 8.4）；GAE 论文估计器无偏性框架 | 8.2 |
| CleanRL | 保留英文；单文件教学实现（cleanrl/ppo.py 走读） | 8.2 |
| importance sampling / surrogate objective | 重要性采样（importance sampling）/ 替代目标（surrogate objective）；ratio 只纠动作分布、状态失配靠邻域假设；一阶匹配（CPI 谱系） | 8.3 |
| TRPO / trust region / FIM | 保留英文（TRPO）/ 信任域（trust region）/ Fisher 信息矩阵（FIM）；单调改进界 + KL 硬约束（δ=0.01），共轭梯度 + 线搜索 | 8.3 |
| PPO clip | 保留英文（PPO）；L^CLIP = min(r·Â, clip(r, 1±ε)·Â)，悲观下界 + 梯度开关，反向永不截断 | 8.3 |
| clipfrac / approx_kl / KL early-stop | 保留英文；撞平台样本占比（双向计数上界口径）/ 新旧策略 KL 诊断 / 超 target_kl 提前终止本 epoch | 8.3 |
| value clipping / advantage normalization | 保留英文（value clipping）/ advantage 标准化；价值截断（实现层发明，非论文式 (9)）/ minibatch 级归一 | 8.3 |
| PPO-Penalty (adaptive β) | 保留英文；β 减半/加倍（1.5× 阈），clip 全面胜出（论文 Table 1）；veRL 比例控制版 9.2 §5.3 | 8.3 |
| chi-square / f-divergence | 卡方散度（χ²）/ f-散度；IS ratio 方差 = D_χ²，近端二阶等价 | 8.3 |
| termination / truncation (bootstrap) | 真终止 vs 步数上限截断；time-limit-aware 在截断处保留 bootstrap（否则长 episode return 系统性低估） | 8.3 |
| GRPO / group baseline | 保留英文（Group Relative Policy Optimization）/ 组基线；去 critic，含己均值 (G−1)/G 常数偏差，leave-one-out（RLOO）精确无偏 | 8.4 |
| outcome reward / KL placement | 结果奖励（outcome reward，对照 process reward）/ KL 两个落位（进 reward 参与 advantage vs 进 loss 解耦锚定） | 8.4 |
| k1 / k2 / k3 KL estimators | 保留英文；k3 = (r−1) − log r 无偏 + 恒正 + 低方差（Schulman 博客谱系） | 8.4 |
| iterative GRPO / Dr.GRPO | 保留英文；外层刷新 π_ref（防单步漂移 vs 防累计漂移）/ 删逐 response 长度归一与 std 两处归一化（长度 / 难度偏置） | 8.4 |
| DAPO / clip-higher | 保留英文；工业四件套 / 解耦截断 ε_low=0.2 / ε_high=0.28（上界约束的是低概率探索） | 8.4 |
| dynamic sampling / token-level aggregation / overlong | 动态采样（过采样 + 过滤全对全错组）/ token 级损失聚合（全批 token 归一，反 per-response 均值）/ overlong 软惩罚（缓冲区间 L_cache 线性） | 8.4 |
| entropy collapse | 熵塌缩（entropy collapse）；组内样本趋同；clip-higher（DAPO）vs 调度侧 entropy 控制（Qwen3）两种干预位置 | 8.4 |
| GSPO / Routing Replay | 保留英文；序列级几何平均 ratio（长度归一），clip 半径差一个量级；MoE 免 Routing Replay（固定专家分配重放）；GSPO-token sg 变体 | 8.4 |
| four-model residency / engine separation | 四模型同驻（actor/critic/reference/reward，38N + KV 账）/ rollout/train 引擎拆分（生成 ≈ 80% PPO 时间） | 8.5 |
| weight sync / 3D-HybridEngine | 权重同步（weight sync, t_sync ≥ 2N_a/B）/ 保留英文；micro-DP 组内 all-gather 零冗余 resharding（cluster 4.3 recap） | 8.5 |
| colocate / separate | 共卡时分复用（colocate）/ 分卡专用（separate）；sleep/wake 错峰 KV 与训练显存（cluster 4.2 recap） | 8.5 |
| hybrid control model / veRL | hybrid 控制模型 / 保留英文（veRL, HybridFlow）；single-controller 编排 + multi-controller 计算（6.3 §5 接口定位先立） | 8.5 |
| OpenRLHF / vLLM / Ray | 保留英文；Ray 分卡放置 + vLLM 引擎组（vLLM 内部机制 recap inference 2.1 / 4.1 / 5.x，Ray 平台 recap cluster 4.1） | 8.5 |
| truncated IS / engine numerical mismatch | 截断重要性比（r̂ = min(r, c)）/ 引擎数值差；bypass vs decoupled 重算 old logp 锚点（区别于 9.4 拒绝采样微调） | 8.5 |
| k3+ / CUDA IPC weight transfer | 保留英文；straight-through（前向 k3 反向 k2 梯度，±20/±10 clamp）/ IPC handle 权重传递省一次拷贝 | 8.5 |
| SFT | 监督微调（supervised fine-tuning，指令微调）；预训练同形 CE + response-only 掩码 | 9.1 |
| chat template | 保留英文；Jinja 模板把消息列表确定性展平；generation prompt / EOS 进 loss / BOS 单份两条纪律 | 9.1 |
| multi-turn masking (all-assistant / last-turn) | 多轮掩码策略；全轮监督（训练分布与多轮推理同构）vs 末轮监督（Llama-3 context + final response） | 9.1 |
| Superficial Alignment Hypothesis | 表层对齐假设（LIMA）；能力在预训练、对齐学形式；质量与多样性压过数量（1000 条实证） | 9.1 |
| catastrophic forgetting / replay | 灾难性遗忘（catastrophic forgetting）/ 保留英文（replay，预训练混入）；PPO-ptx γ=27.8 归 9.2 | 9.1 |
| BFD packing / padding-free | 保留英文（best-fit decreasing）；样本降序贪心填箱 + 展平 varlen；SFT 截断 keep_start 保回答端 | 9.1 |
| LoRA / PEFT | 保留英文；公式 recap models 9.4 §6，训练侧差异只在配置层（优化器态账随可训参数缩、lr 上探） | 9.1 |
| RLHF | 保留英文（reinforcement learning from human feedback）；SFT → RM → PPO 三段链（InstructGPT） | 9.2 |
| inter-annotator agreement / margin | 标注员间一致率（72.6% 是整条链精度地板）/ 保留英文（margin，偏好强度分档；Llama-2 引入、Llama-3 删除） | 9.2 |
| RM scalar head / calibration | RM 标量头（去 unembedding，末非 pad token 读分）/ 校准与分布外（OOD）泛化（数据随策略滚动重采） | 9.2 |
| reward hacking / Goodhart | 保留英文；gap 恒等式，优化器是误差 ε 的正向选择器，KL 锚把策略按在 RM 可信流形附近 | 9.2 |
| hedging / length inflation / alignment tax | 过度对冲 / 长度通胀 / 对齐税（alignment tax）；reward hacking 实证形态；PPO-ptx 预训练项是缓冲不是消除 | 9.2 |
| Helpfulness / Safety RM | 双奖励模型（Llama-2 分训）；人类偏好不可一维化的证据 | 9.2 |
| DPO / implicit reward | 保留英文（Direct Preference Optimization）/ 隐式奖励（β·log(π_θ/π_ref)）；闭式解 + 重参数化 Z(x) 相消（3.2 gauge 兑现），梯度 = 排序错误加权 | 9.3 |
| partition function / exponential tilting | 配分函数（Z(x)）/ 指数倾斜（exponential tilting）；KL 约束 RL 最优解的公共形态 | 9.3 |
| IPO (ΨPO) | 保留英文；Ψ 取恒等映射，平方回归到有界靶值 1/(2τ)（治 DPO 无界性） | 9.3 |
| KTO / HALO | 保留英文；单边 ± 标签 + 前景理论价值函数（参考点 z₀ 错配对估计）；HALO（human-aware loss）统一框架 | 9.3 |
| SimPO | 保留英文；reference-free 平均 logp 隐式 reward + margin γ（home advantage）；β 与 DPO 差一个数量级 | 9.3 |
| ORPO | 保留英文；odds ratio 惩罚折进 SFT，单阶段无 reference；1/(1−P) 把犯错程度放大进梯度 | 9.3 |
| length bias / iterative DPO | 长度偏置（sum logp 隐式偏置 vs 平均 logp 修正，length exploitation）/ 保留英文（iterative DPO，周期重采偏好对） | 9.3 |
| RFT / rejection sampling | 拒绝采样微调（rejection sampling fine-tuning）/ 拒绝采样；截断-再归一化分布 + 交叉熵投影，支撑集只缩不涨 | 9.4 |
| best-of-n / reward-weighted regression | 保留英文；k=1 特例（Llama-3 RS 取法）/ 软加权 exp(s/α) 倾斜对接 9.3 闭式解 | 9.4 |
| STaR / rationalization | 保留英文；hint 反向生成 rationale（入集去 hint）、每轮从基座重训；停滞 = p_A ≈ 0 信号枯竭 | 9.4 |
| model-as-judge | 保留英文；RS 数据质检（Llama-3 代码正确性 + 风格双判据满分过滤） | 9.4 |
| RLVR / rule-based verifier | 保留英文（Reinforcement Learning with Verifiable Rewards）/ 规则验证器；二值 reward 整组拿掉 RM，子进程超时护栏 | 9.5 |
| accuracy / format rewards | 保留英文；R1-Zero 两类规则奖励（数学等价 / 单测 + think 标签格式） | 9.5 |
| R1-Zero / cold-start SFT | 保留英文；基座直接 GRPO（AIME 15.6 → 71.0，aha moment 观测）/ 冷启动 SFT（数千条长 CoT 格式先验，压 RL 早期不稳） | 9.5 |
| language consistency reward | 语言一致性奖励；R1 阶段 2 组件（R1-Zero 无），轻微性能代价换可读性 | 9.5 |
| online policy mirror descent | 保留英文；K1.5 变体（KL 正则闭式解 → 平方代理，组均值 baseline + log-ratio ℓ₂，每轮重置优化器） | 9.5 |
| length penalty / long2short | 长度惩罚（overthinking 对策，组内线性退火 λ、错误只罚不奖）/ 保留英文（long2short 四法：merging / shortest RS / DPO / RL） | 9.5 |
| curriculum / prioritized sampling / partial rollout | 保留英文；先易后难 / 按历史通过率反比采样 / 固定 token 预算截断 + replay buffer 续算（inference 9.3 同名机制 recap） | 9.5 |
| thinking mode fusion / thinking budget | 保留英文；Qwen3 /think 与 /no_think 开关的模式融合 SFT；thinking budget 是融合副产物（非显式训练） | 9.5 |
| strong-to-weak distillation | 保留英文；R1 SFT-only 蒸馏（Distill-32B 72.6% vs 自训 RL 47.0%）vs Qwen3 off/on-policy logits KL 两相 | 9.5 |
| long CoT dynamics / test-time scaling | 长 CoT 长度动力学（能力内化 + 归一化伪影双归因，Dr.GRPO）/ 保留英文（test-time scaling）；推理预算内化为策略变量（推理侧 recap models 4.8） | 9.5 |
| pass@k / cons@k / false positive filtering | 保留英文（pass@1 / cons@64 majority voting 评估口径）/ 验证器假阳性过滤（K1.5 排除可猜题 + N=8 直接猜过滤） | 9.5 |
