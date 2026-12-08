# models 维度：目录、依赖图与进度表

models 维度讲生成式模型的数学：文本 LLM 主干、视觉表征、扩散生图、多模态 LLM、视频生成、语音音频，共 10 个 Part / 51 章。写法为公式级：关键公式完整推导不跳步、逐公式附符号表、与官方实现代码对照；数值事实（参数量 / config 字段 / benchmark 数字）全部带出处并标注证据等级 [A]/[B]/[C]/[W]（定义见 [STYLE_GUIDE.md](../STYLE_GUIDE.md)）。训练算法、serving 系统、GPU kernel 与通信全栈、平台编排（K8S/容器/Sandbox）分别归 `training/`、`inference/`、`gpu/`、`cluster/` 四个兄弟维度，交叉处只链接不展开。

本文件是全维度唯一进度事实源：逐章状态见下方进度表，各波 evaluator 审查结论追加在文末审查记录区。章节大纲与波次划分的唯一设计事实源是 [spec](../docs/superpowers/specs/2026-11-09-models-dimension-design.md)；文献索引与术语表见 [references.md](references.md)。

## 前置知识

- 线性代数：矩阵乘法与 rank、内积与投影、特征分解；张量 shape 全书统一 `[B, T, H, D]` 记法
- 概率论：条件分布与边缘化、期望、KL 散度、高斯分布、Bayes 规则；7.3 / 7.5 另需 ODE 直觉
- Python / PyTorch：能读官方 modeling 代码——代码逐行讲解锚点是 transformers、flash-attention、diffusers 等 repo 的具体文件与函数

章节自包含：每个公式附符号表；跨章前置概念给链接，不重复展开。

## 目录

### Part 1 · Foundations（`01-foundations/`，3 章，W1）

- 1.1 [语言建模的数学形式化](01-foundations/01-formulation.md)：样本空间 = token 序列、AR 分解推导、cross-entropy ↔ KL、perplexity 的陷阱
- 1.2 [参数、计算、内存的核算](01-foundations/02-compute-accounting.md)：matmul FLOPs、C≈6ND 完整推导、参数 / 激活 / KV cache / 优化器态四笔内存开销
- 1.3 [Scaling Laws（作为理论）](01-foundations/03-scaling-laws.md)：Kaplan 与 Chinchilla 幂律、compute-optimal 分配的 Lagrangian 推导、emergence 的测量学解释

### Part 2 · Transformer Anatomy（`02-transformer-anatomy/`，8 章，W1）

- 2.1 [架构总览与设计约束](02-transformer-anatomy/01-overview.md)：residual stream 形式化、12Ld² 参数核算、每层计算量 / 顺序操作 / 路径长度三指标
- 2.2 [Tokenization 与 Embedding](02-transformer-anatomy/02-tokenization-and-embeddings.md)：BPE / Unigram 算法、vocab size 三方权衡、weight tying 梯度耦合
- 2.3 [Attention 机制解剖](02-transformer-anatomy/03-attention-mechanism.md)：√d_k 方差推导、softmax Jacobian 与饱和、permutation equivariance 证明
- 2.4 [Causality 与 KV Cache](02-transformer-anatomy/04-causality-and-kv-cache.md)：mask 数学、KV 可缓存性推导、cache size 公式、prefill / decode 算术强度
- 2.5 [位置编码全谱系](02-transformer-anatomy/05-positional-encoding.md)：sinusoidal 相对位移、ALiBi、RoPE 内积不变性完整证明、外推失败模式
- 2.6 [FFN 与非线性](02-transformer-anatomy/06-ffn.md)：GELU / SwiGLU、三矩阵参数等价推导、FFN-as-key-value-memory 分解
- 2.7 [Normalization 与 Residual](02-transformer-anatomy/07-norm-and-residual.md)：RMSNorm、Pre-LN vs Post-LN 梯度分析、QK-Norm、residual 梯度流
- 2.8 [组装完整 Decoder Block](02-transformer-anatomy/08-assembly.md)：config.json ↔ 公式映射表、~150 行 minimal PyTorch、modeling_llama.py 逐行讲解

### Part 3 · Objectives & Variants（`03-objectives-and-variants/`，3 章，W2）

- 3.1 [Objective 与 Mask 的统一形式化](03-objectives-and-variants/01-objectives-and-masks.md)：CLM / MLM / prefix-LM / span corruption / UL2 统一为 attention mask + loss mask + corruption 方案
- 3.2 [Encoder-only 与 Encoder-Decoder](03-objectives-and-variants/02-encoder-architectures.md)：无法自回归生成的证明、ELECTRA RTD 目标、cross-attention 依赖结构
- 3.3 [Decoder-only 与 In-Context Learning](03-objectives-and-variants/03-decoder-only-and-icl.md)：AR 通用接口三条机制论证、ICL 三层理论（隐式 GD / induction heads / 任务识别）

### Part 4 · Modern Architectures（`04-modern-architectures/`，8 章，W2）

- 4.1 [KV 压缩与精确 Attention 加速](04-modern-architectures/01-kv-compression-and-exact-attention.md)：MQA / GQA / MLA 推导、W_UK absorption、FlashAttention online softmax 正确性
- 4.2 [Sparse Attention](04-modern-architectures/02-sparse-attention.md)：SWA 感受野、attention sinks、NSA 三分支、DSA lightning indexer、MoBA 块路由
- 4.3 [Linear Attention 与 State-Space Models](04-modern-architectures/03-linear-attention-and-ssm.md)：结合律重排、linear attention ≡ 矩阵状态 RNN、DeltaNet / GDN / KDA 状态更新、Mamba 离散化
- 4.4 [Hybrid 架构（linear + full attention 交错）](04-modern-architectures/04-hybrid-architectures.md)：交错模式对照（Qwen3-Next / Kimi Linear / Jamba）、每层固定 state vs 线性增长 KV 的内存开销
- 4.5 [Mixture-of-Experts 与 MTP](04-modern-architectures/05-moe.md)：noisy top-k gating、load balancing aux loss 推导、aux-loss-free routing、MTP 目标
- 4.6 [Long Context](04-modern-architectures/06-long-context.md)：FLOPs / KV 内存 / 熵稀释 / 位置外推四堵墙、PI / NTK / YaRN 缩放族推导、RULER 评测方法论
- 4.7 [机制可解释性基础](04-modern-architectures/07-interpretability-primer.md)：logit lens、superposition、SAE、induction head circuits、activation patching
- 4.8 [前沿方向（短篇，标注成熟度）](04-modern-architectures/08-frontier-outlook.md)：diffusion LLM、test-time scaling 与 agentic 的架构含义、MoD / differential attention / TTT

### Part 5 · Case Studies（`05-case-studies/`，6 章，W3）

- 5.1 [Llama 谱系（开源参照系）](05-case-studies/01-llama-lineage.md)：Llama-1 标准配方 → Llama-4 MoE，逐代 config diff 与每个改动的技术原因
- 5.2 [DeepSeek](05-case-studies/02-deepseek.md)：V2 / V3 / V3.2 谱系、MLA 与 aux-loss-free routing、DeepSeek-V3 config.json 逐字段精读
- 5.3 [Qwen](05-case-studies/03-qwen.md)：Qwen1.5 → Qwen3-Next hybrid 谱系、150K vocab 压缩率核算、layer_types 字段逐行讲解
- 5.4 [GLM](05-case-studies/04-glm.md)：blank infilling objective 谱系、GLM-4.5 / 4.6、无 paper 模型的事实核查方法论示范
- 5.5 [Kimi / Moonshot](05-case-studies/05-kimi-moonshot.md)：Moonlight upcycling、K2 MuonClip（QK-clip）、KDA / K3 谱系
- 5.6 [跨家对照与方法论](05-case-studies/06-cross-lab-comparison.md)：五家旗舰总表、收敛点机制分析、30 分钟拆解新模型的 checklist

### Part 6 · Vision Representations（`06-vision-representations/`，3 章，W3）

- 6.1 [Vision Transformer](06-vision-representations/01-vit.md)：patchify = conv ≡ linear、2D 位置编码、SigLIP sigmoid pairwise loss
- 6.2 [CLIP 与对比学习](06-vision-representations/02-clip-and-contrastive.md)：InfoNCE 双向 CE 推导、zero-shot 分类 = 检索、alignment & uniformity 指标
- 6.3 [Autoencoder 与 Visual Tokenizer](06-vision-representations/03-autoencoders-and-tokenizers.md)：VAE ELBO、VQ-VAE straight-through、RVQ 递推与 bitrate 核算、LFQ、DC-AE 深压缩

### Part 7 · Diffusion & Image Generation（`07-diffusion-image-generation/`，7 章，W4）

- 7.1 [生成模型家族统一对照](07-diffusion-image-generation/01-generative-model-map.md)：AR / VAE / GAN / Flow / Diffusion 的似然 / 采样步数 / mode 行为总表
- 7.2 [DDPM 完整推导](07-diffusion-image-generation/02-ddpm.md)：前向闭式解、后验 q(x_{t−1}|x_t,x_0) 配方、ELBO → L_simple
- 7.3 [Score-Based 视角与 SDE/ODE](07-diffusion-image-generation/03-score-sde.md)：denoising score matching 等价性（Vincent 定理）、probability-flow ODE
- 7.4 [采样器与 Guidance](07-diffusion-image-generation/04-sampling-and-guidance.md)：DDIM、CFG 完整推导、DPM-Solver、consistency / DMD 蒸馏族
- 7.5 [Flow Matching](07-diffusion-image-generation/05-flow-matching.md)：conditional FM 定理、rectified flow 线性路径、FM ↔ diffusion 参数化映射
- 7.6 [Latent Diffusion、DiT 与 MMDiT](07-diffusion-image-generation/06-latent-diffusion-and-dit.md)：latent token 核算、adaLN-Zero、MMDiT 联合 attention 矩阵
- 7.7 [T2I 系统拆解与 AR 生图](07-diffusion-image-generation/07-t2i-systems-and-ar-image.md)：SD3 / SDXL / Imagen、LlamaGen / VAR / Infinity、MaskGIT、Emu3 全 token 统一

### Part 8 · Multimodal LLMs（`08-multimodal-llm/`，5 章，W5）

- 8.1 [VLM 架构分类学](08-multimodal-llm/01-vlm-architecture-taxonomy.md)：input-level / cross-attention / 混合三个接入点公式、visual token 预算核算
- 8.2 [Connector 与分辨率处理](08-multimodal-llm/02-connectors-and-resolution.md)：MLP / Q-Former / Perceiver resampler、pixel shuffle、AnyRes tiling、M-RoPE 三元组
- 8.3 [VLM 训练目标与数据形式](08-multimodal-llm/03-training-objectives.md)：loss masking、多阶段配方、幻觉的形式化与缓解、评测方法论
- 8.4 [视频理解](08-multimodal-llm/04-video-understanding.md)：帧数 × token 预算、dynamic FPS 与绝对时间编码、时间压缩、temporal grounding
- 8.5 [统一理解与生成](08-multimodal-llm/05-unified-understanding-generation.md)：离散 token（Emu3 / Chameleon / Janus）vs 连续 latent（Transfusion）vs diffusion head

### Part 9 · Video Generation（`09-video-generation/`，4 章，W6）

- 9.1 [Video VAE](09-video-generation/01-video-vae.md)：3D causal conv 结构、时空压缩率预算、720p×5s 全链路内存开销
- 9.2 [时空 DiT](09-video-generation/02-spatiotemporal-dit.md)：full 3D vs factorized attention 的 FLOPs 核算、CogVideoX / HunyuanVideo / Wan 逐行讲解、Wan2.2 SNR-split MoE
- 9.3 [训练配方与加速/流式生成](09-video-generation/03-training-and-acceleration.md)：CausVid 非对称蒸馏、Diffusion Forcing、Self-Forcing、长视频三路线
- 9.4 [控制与编辑](09-video-generation/04-control-and-editing.md)：I2V 条件注入、ControlNet-for-DiT zero-conv、Plücker 相机控制、DDIM inversion 视频编辑

### Part 10 · Audio & Speech（`10-audio-speech/`，4 章，W7）

- 10.1 [音频表征：特征与 Neural Codec](10-audio-speech/01-audio-representations.md)：STFT / mel 公式、semantic vs acoustic tokens、RVQ bitrate 核算、Mimi split-RVQ
- 10.2 [语音识别](10-audio-speech/02-asr.md)：CTC 边缘化与 forward-backward 推导、RNN-T lattice、Whisper 逐行讲解
- 10.3 [语音合成](10-audio-speech/03-tts.md)：HiFi-GAN / BigVGAN vocoder、VITS、VALL-E 两阶段、CosyVoice / F5-TTS 的 FM 路线
- 10.4 [Speech LLM 与全双工](10-audio-speech/04-speech-llm-and-duplex.md)：Thinker-Talker、Moshi multi-stream 与 RQ-Transformer、full-duplex 延迟核算

## Part 依赖图

```mermaid
graph LR
    P1["P1 Foundations"] --> P2["P2 Transformer Anatomy"]
    P2 --> P3["P3 Objectives & Variants"]
    P3 --> P4["P4 Modern Architectures"]
    P4 --> P5["P5 Case Studies"]
    P2 --> P6["P6 Vision Representations"]
    P6 --> P7["P7 Diffusion & Image Generation"]
    P7 --> P8["P8 Multimodal LLMs"]
    P7 --> P9["P9 Video Generation"]
    P6 -->|"RVQ codec"| P10["P10 Audio & Speech"]
```

主干 P1→P2→P3→P4→P5 是文本 LLM 线，按序读——P2 各章是后续一切的公共前置（attention、KV cache、RoPE、RMSNorm 的推导只在那里写一遍）。支线从 P2 分出：P6 讲图像如何变成 latent / token，P7 在其上建扩散数学，P8 复用 P6 的 ViT / CLIP 与 P7 的扩散目标，P9 把 P7 的 DiT 扩到时空维，P10 直接复用 P6.3 的 RVQ 公式建音频 codec。

## 进度表

状态取值与流转：未开始 → 已写（write pass 完成）→ 审查中（evaluator 对抗审查与修复进行中）→ 已关闭（S1/S2 findings 全部修复、复审通过）。更新规则：每章状态变化即改对应行，随同该波 commit 提交（spec §6.4 / §6.5）；其他文件不重复维护进度。

### Part 1 · Foundations（W1）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 1.1 语言建模的数学形式化 | [01-formulation.md](01-foundations/01-formulation.md) | 已关闭 |
| 1.2 参数、计算、内存的核算 | [02-compute-accounting.md](01-foundations/02-compute-accounting.md) | 已关闭 |
| 1.3 Scaling Laws（作为理论） | [03-scaling-laws.md](01-foundations/03-scaling-laws.md) | 已关闭 |

### Part 2 · Transformer Anatomy（W1）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 2.1 架构总览与设计约束 | [01-overview.md](02-transformer-anatomy/01-overview.md) | 已关闭 |
| 2.2 Tokenization 与 Embedding | [02-tokenization-and-embeddings.md](02-transformer-anatomy/02-tokenization-and-embeddings.md) | 已关闭 |
| 2.3 Attention 机制解剖 | [03-attention-mechanism.md](02-transformer-anatomy/03-attention-mechanism.md) | 已关闭 |
| 2.4 Causality 与 KV Cache | [04-causality-and-kv-cache.md](02-transformer-anatomy/04-causality-and-kv-cache.md) | 已关闭 |
| 2.5 位置编码全谱系 | [05-positional-encoding.md](02-transformer-anatomy/05-positional-encoding.md) | 已关闭 |
| 2.6 FFN 与非线性 | [06-ffn.md](02-transformer-anatomy/06-ffn.md) | 已关闭 |
| 2.7 Normalization 与 Residual | [07-norm-and-residual.md](02-transformer-anatomy/07-norm-and-residual.md) | 已关闭 |
| 2.8 组装完整 Decoder Block | [08-assembly.md](02-transformer-anatomy/08-assembly.md) | 已关闭 |

### Part 3 · Objectives & Variants（W2）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 3.1 Objective 与 Mask 的统一形式化 | [01-objectives-and-masks.md](03-objectives-and-variants/01-objectives-and-masks.md) | 已关闭 |
| 3.2 Encoder-only 与 Encoder-Decoder | [02-encoder-architectures.md](03-objectives-and-variants/02-encoder-architectures.md) | 已关闭 |
| 3.3 Decoder-only 与 In-Context Learning | [03-decoder-only-and-icl.md](03-objectives-and-variants/03-decoder-only-and-icl.md) | 已关闭 |

### Part 4 · Modern Architectures（W2）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 4.1 KV 压缩与精确 Attention 加速 | [01-kv-compression-and-exact-attention.md](04-modern-architectures/01-kv-compression-and-exact-attention.md) | 已关闭 |
| 4.2 Sparse Attention | [02-sparse-attention.md](04-modern-architectures/02-sparse-attention.md) | 已关闭 |
| 4.3 Linear Attention 与 State-Space Models | [03-linear-attention-and-ssm.md](04-modern-architectures/03-linear-attention-and-ssm.md) | 已关闭 |
| 4.4 Hybrid 架构（linear + full attention 交错） | [04-hybrid-architectures.md](04-modern-architectures/04-hybrid-architectures.md) | 已关闭 |
| 4.5 Mixture-of-Experts 与 MTP | [05-moe.md](04-modern-architectures/05-moe.md) | 已关闭 |
| 4.6 Long Context | [06-long-context.md](04-modern-architectures/06-long-context.md) | 已关闭 |
| 4.7 机制可解释性基础 | [07-interpretability-primer.md](04-modern-architectures/07-interpretability-primer.md) | 已关闭 |
| 4.8 前沿方向（短篇，标注成熟度） | [08-frontier-outlook.md](04-modern-architectures/08-frontier-outlook.md) | 已关闭 |

### Part 5 · Case Studies（W3）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 5.1 Llama 谱系（开源参照系） | [01-llama-lineage.md](05-case-studies/01-llama-lineage.md) | 已关闭 |
| 5.2 DeepSeek | [02-deepseek.md](05-case-studies/02-deepseek.md) | 已关闭 |
| 5.3 Qwen | [03-qwen.md](05-case-studies/03-qwen.md) | 已关闭 |
| 5.4 GLM | [04-glm.md](05-case-studies/04-glm.md) | 已关闭 |
| 5.5 Kimi / Moonshot | [05-kimi-moonshot.md](05-case-studies/05-kimi-moonshot.md) | 已关闭 |
| 5.6 跨家对照与方法论 | [06-cross-lab-comparison.md](05-case-studies/06-cross-lab-comparison.md) | 已关闭 |

### Part 6 · Vision Representations（W3）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 6.1 Vision Transformer | [01-vit.md](06-vision-representations/01-vit.md) | 已关闭 |
| 6.2 CLIP 与对比学习 | [02-clip-and-contrastive.md](06-vision-representations/02-clip-and-contrastive.md) | 已关闭 |
| 6.3 Autoencoder 与 Visual Tokenizer | [03-autoencoders-and-tokenizers.md](06-vision-representations/03-autoencoders-and-tokenizers.md) | 已关闭 |

### Part 7 · Diffusion & Image Generation（W4）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 7.1 生成模型家族统一对照 | [01-generative-model-map.md](07-diffusion-image-generation/01-generative-model-map.md) | 已关闭 |
| 7.2 DDPM 完整推导 | [02-ddpm.md](07-diffusion-image-generation/02-ddpm.md) | 已关闭 |
| 7.3 Score-Based 视角与 SDE/ODE | [03-score-sde.md](07-diffusion-image-generation/03-score-sde.md) | 已关闭 |
| 7.4 采样器与 Guidance | [04-sampling-and-guidance.md](07-diffusion-image-generation/04-sampling-and-guidance.md) | 已关闭 |
| 7.5 Flow Matching | [05-flow-matching.md](07-diffusion-image-generation/05-flow-matching.md) | 已关闭 |
| 7.6 Latent Diffusion、DiT 与 MMDiT | [06-latent-diffusion-and-dit.md](07-diffusion-image-generation/06-latent-diffusion-and-dit.md) | 已关闭 |
| 7.7 T2I 系统拆解与 AR 生图 | [07-t2i-systems-and-ar-image.md](07-diffusion-image-generation/07-t2i-systems-and-ar-image.md) | 已关闭 |

### Part 8 · Multimodal LLMs（W5）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 8.1 VLM 架构分类学 | [01-vlm-architecture-taxonomy.md](08-multimodal-llm/01-vlm-architecture-taxonomy.md) | 已关闭 |
| 8.2 Connector 与分辨率处理 | [02-connectors-and-resolution.md](08-multimodal-llm/02-connectors-and-resolution.md) | 已关闭 |
| 8.3 VLM 训练目标与数据形式 | [03-training-objectives.md](08-multimodal-llm/03-training-objectives.md) | 已关闭 |
| 8.4 视频理解 | [04-video-understanding.md](08-multimodal-llm/04-video-understanding.md) | 已关闭 |
| 8.5 统一理解与生成 | [05-unified-understanding-generation.md](08-multimodal-llm/05-unified-understanding-generation.md) | 已关闭 |

### Part 9 · Video Generation（W6）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 9.1 Video VAE | [01-video-vae.md](09-video-generation/01-video-vae.md) | 已关闭 |
| 9.2 时空 DiT | [02-spatiotemporal-dit.md](09-video-generation/02-spatiotemporal-dit.md) | 已关闭 |
| 9.3 训练配方与加速/流式生成 | [03-training-and-acceleration.md](09-video-generation/03-training-and-acceleration.md) | 已关闭 |
| 9.4 控制与编辑 | [04-control-and-editing.md](09-video-generation/04-control-and-editing.md) | 已关闭 |

### Part 10 · Audio & Speech（W7）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 10.1 音频表征：特征与 Neural Codec | [01-audio-representations.md](10-audio-speech/01-audio-representations.md) | 已关闭 |
| 10.2 语音识别 | [02-asr.md](10-audio-speech/02-asr.md) | 已关闭 |
| 10.3 语音合成 | [03-tts.md](10-audio-speech/03-tts.md) | 已关闭 |
| 10.4 Speech LLM 与全双工 | [04-speech-llm-and-duplex.md](10-audio-speech/04-speech-llm-and-duplex.md) | 已关闭 |

## 审查记录

各波 evaluator 对抗审查的结论追加在此处（流程、severity 分级与 verification log 要求见 spec §6.3）。此处只记汇总；完整 findings 表与 verification log 存各波审查档案。

| 波次 | 日期 | 覆盖章节 | 审查轮次 | S1 | S2 | S3 | 未关闭项 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | 2026-11-19 | 全 51 章可读性改写（只改文风、不动内容；与 training R1 同规） | 15 名 fresh writer 分 Part 改写 + 保留性审查 × 1（fresh-context evaluator 对照 HEAD 逐章过） | 0 | 0 | 9（全部登记接受：冻结区词级最小替换与同义去重等已授权取舍） | 无 | 放行（机械门禁 51/51 全过 + 保留性审查：2143 行 diff 逐行人读 + 引用/arXiv/证据等级 multiset 51/51 恒等 + 冻结区扫描；完整档案见 [models-r1-preservation-review](../docs/reviews/models-r1-preservation-review.md)）。改写 spec：docs/superpowers/specs/2026-11-18-readability-rewrite-design.md |

| W1 | 2026-11-11 | P1+P2 共 11 章 | 逐章 evaluator review × 11 + 波末独立对抗审查 1 轮 | 2（全部关闭） | 2（全部关闭） | 5（波末 sweep 全部清零） | 无 | 放行（强制重推导 5 项 pass：Chinchilla Lagrangian / 2.3 √d_k / 2.4 KV cache / 2.5 RoPE / 2.7 Pre-Post-LN 梯度；完整档案见 [w1-review-report.md](../docs/reviews/w1-review-report.md)） |
| W2 | 2026-11-12 | P3+P4 共 11 章 | 逐章批量审查 × 3 批 + 波末独立对抗审查 1 轮 | 0 | 2（全部关闭） | 9（波末 sweep 全部清零） | 无 | 放行（强制重推导 3 项 pass：4.1 MLA absorption / 4.3 DeltaNet-GDN-KDA 状态更新链 / 4.5 MoE routing；完整档案见 [w2-review-report.md](../docs/reviews/w2-review-report.md)） |
| W3 | 2026-11-12 | P5+P6 共 9 章 | 逐章批量审查 × 3 批 + 波末独立对抗审查 1 轮（含修复轮复审） | 1（全部关闭） | 2（全部关闭） | 5（全部清零：修复轮 2 条 + 波末 sweep 3 条——F5/F6/F8 原按协议转 W4，提前于本波波末 sweep 清零） | 无 | 初轮有条件放行（5.1 含 S1 需复审）→ 修复后 9 章全放行（强制重推导 3 项 pass：6.2 InfoNCE 双向 CE 与温度梯度 / 6.3 VAE ELBO+STE+RVQ / 5.5 MuonClip qk-clip；完整档案见 [w3-review-report.md](../docs/reviews/w3-review-report.md)） |
| W4 | 2026-11-12 | P7 共 7 章 | 逐章批量审查 × 3 批 + 波末独立对抗审查 1 轮（含 S1/S2 修复轮复审 × 2） | 2（全部关闭：common-diffusion 作者张冠李戴、iDDPM 动机方向写反） | 2（全部关闭：SANA 归一化分母误述、LDM f 消融边界矛盾） | 8（波末 sweep 全部清零） | 无 | 初轮暂不放行 → S1/S2 修复并复审后 7 章全放行（强制重推导 3 项 pass：7.2 DDPM 全链 / 7.4 CFG + DDIM=PF-ODE / 7.5 conditional FM + rectified flow 映射；完整档案见 [w4-review-report.md](../docs/reviews/w4-review-report.md)） |
| W5 | 2026-11-13 | P8 共 5 章 | 逐章批量审查 × 3 批 + 波末独立对抗审查 1 轮 | 0 | 2（全部关闭：LLaVA-1.5 ablation 表归因、OneVision 课程阶段数） | 9（波末 sweep 全部清零） | 无 | 有条件放行 → S2 修复后 5 章全放行（强制重推导 3 项 pass：8.2 M-RoPE 三元组分解 / 8.5 Transfusion 完整 loss + mask / 8.3 loss masking；完整档案见 [w5-review-report.md](../docs/reviews/w5-review-report.md)） |
| W6 | 2026-11-13 | P9 共 4 章 | 逐章批量审查 × 2 批 + 波末独立对抗审查 1 轮（含 S1 修复复审） | 1（全部关闭：9.4 noise augmentation 张冠李戴 Wan→SVD） | 3（全部关闭：9.1 CogVideoX E 档 R 账、9.3 CausVid 训练输入构造、9.4 mask 语义） | 5（波末 sweep 全部清零） | 无 | 暂不放行 → S1/S2 修复后 4 章全放行（强制重推导 3 项 pass：9.2 时空 attention FLOPs / 9.3 Diffusion Forcing 目标 / 9.3 CausVid 非对称蒸馏；完整档案见 [w6-review-report.md](../docs/reviews/w6-review-report.md)） |
| W7 | 2026-11-13 | P10 共 4 章 | 逐章批量审查 × 2 批 + 波末独立对抗审查 1 轮（含 S1 修复复审） | 1（全部关闭：10.3 BigVGAN 抗混叠 19× 虚构数值） | 2（全部关闭：10.4 Moshi Depth 参数账口径 ×2） | 5（波末 sweep 全部清零） | 无 | 暂不放行 → S1/S2 修复后 4 章全放行（强制重推导 2 项 pass：10.2 CTC 边缘化 + forward-backward / 10.4 Moshi RQ-Transformer 两级 + multi-stream 联合分布；完整档案见 [w7-review-report.md](../docs/reviews/w7-review-report.md)） |
| R1 | 2026-11-13 | 全 51 章渲染复核（推送后 GitHub 实测） | 渲染管线逐式核对（gh api 渲染 HTML × 51 章）+ agent-browser MathJax 检视 + 临时 gist 边界探测 | 3（全部关闭：行内公式开口侧 CJK flanking 失败 4029 处、强调符冲突（`*` 与标点后 `_`）353 处、反斜杠反转义陷阱 963+ 处） | 2（全部关闭：probe 核对未闭环补账、白名单 12 个在用命令收编 + 6 个替代命令收编） | 1（4.2 标题中英文颠倒，已修） | 无 | 修复后放行：lint 51/51 过、预测失败模式清零；规则与结论回写 STYLE_GUIDE §3/§3.1 与 `docs/math-render-probe.md` 核对记录 |
| R2 | 2026-11-13 | 全 51 章渲染复核二轮（R1 修复后残差扫描） | 渲染 HTML 文本节点残差全量枚举+ 临时 gist 边界探测 ×2（P22-P25）+ 新增 `lint-math-boundary.py` 机械检查 | 4（全部关闭：开口前字符白名单收窄至空白/行首/`(`/元素边界、闭口后禁跟字母数字、backtick 形式边界豁免范围、行内矩阵/表格裸 `|`/区间/嵌套圆括号结构限制） | 0 | 0 | 无 | 修复后放行：残差全部归因修复（共 81 处改写：backtick 36 + 空格 19 + 单位收编 12 + 区间合并 7 + 结构 7），lint 51/51 过、boundary 检查 53 文件全过；规则回写 STYLE_GUIDE §3/§3.1 与 `docs/math-render-probe.md` P22-P25 |
| R3 | 2026-11-13 | 全 51 章浏览器端渲染复核（服务端检查无法覆盖的客户端失败类） | agent-browser 逐章检视 + math-renderer 组件源码分析（`#t()` 二次 HTML 解析） | 2（全部关闭：公式内 `<` 紧跟 ASCII 字母被吞作标签报 Extra open brace——113 处改 `\lt`，17 章；`\operatorname` 全系被组件禁用报 macros are not allowed——66 处改 `\mathrm`，18 章） | 0 | 0 | 无 | 修复后放行：真实组件注入验证 `<` 修复通过；51 章浏览器端复检 flash-error 清零；规则回写 STYLE_GUIDE §3 与 probe P26/P15 更正，lint-math-boundary 新增 lt/macro 检查项 |
| R2 | 2026-11-20 | 全 51 章教材笔法升级（style sheet：docs/reviews/2026-11-20-textbook-style-sheet.md——CLRS/CS:APP/OSTEP/Sipser/TAOCP + 机工黑皮书笔法传统） | 15 名 writer 分 Part 升级 + 对抗审查 × 1（fresh-context evaluator） | 1（全部关闭：5.4 残留奇数 ** 加粗泄漏） | 4（全部关闭：1.1 rank 命题与式 (11) 拉齐、8.4 校验锚失准、P10 三章练习难度序重排、10 章总结表回指补齐） | 8（5 条修复 + 3 条登记不修） | 无 | 放行（审查明示修掉 S1 即转放行；内容保留核验全过：622 删除行零丢失、46 新命题语义全对、24 新实例复算全对；每章落地评分均值 4.55。档案见 [models-r2-review](../docs/reviews/models-r2-review.md)） |

