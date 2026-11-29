// 维度 UI 配置：落地页账本行、维度索引页文案、Part 依赖图几何。
// 章节与文献数据一律从 generated/manifest.json / references.json 读；
// 本文件只放「维度级静态文案与图形几何」这类不进 manifest 的东西。
//
// 图的几何是手工调定的 SVG 坐标（models 图 2026-11-13 上线版原样抽离）；
// edges: {line: [x1,y1,x2,y2]} 或 {path: '<svg d>'}，可选 label: {x, y, text}。

export const DIMENSIONS = {
  models: {
    key: 'models',
    zh: '模型',
    orderLabel: 'DIMENSION 01 / 05',
    scope: '生成式模型的数学：文本主干、视觉、扩散、多模态、视频、语音',
    lede: '生成式模型的数学：文本 LLM 主干、视觉表征、扩散生图、多模态 LLM、视频生成、语音音频。关键公式完整推导不跳步、逐公式附符号表、与官方实现代码对照；数值事实全部带出处并标注证据等级。',
    ledgerNote: '全部已关闭',
    depNoteShort: '十个 Part，五十一章。主干 P1→P5 按序读，支线从 P2 分出。',
    depNote:
      '主干 P1→P2→P3→P4→P5 是文本 LLM 线，按序读——P2 各章是后续一切的公共前置（attention、KV cache、RoPE、RMSNorm 的推导只在那里写一遍）。支线从 P2 分出：P6 讲图像如何变成 latent / token，P7 在其上建扩散数学，P8 复用 P6 的 ViT / CLIP 与 P7 的扩散目标，P9 把 P7 的 DiT 扩到时空维，P10 直接复用 P6.3 的 RVQ 公式建音频 codec。',
    prereqs: [
      '<strong>线性代数</strong>——矩阵乘法与 rank、内积与投影、特征分解；张量 shape 全书统一 [B, T, H, D] 记法',
      '<strong>概率论</strong>——条件分布与边缘化、期望、KL 散度、高斯分布、Bayes 规则；7.3 / 7.5 另需 ODE 直觉',
      '<strong>Python / PyTorch</strong>——能读官方 modeling 代码；代码走读锚点是 transformers、flash-attention、diffusers 等 repo 的具体文件与函数',
    ],
    prereqNote: '章节自包含：每个公式附符号表；跨章前置概念给链接，不重复展开。',
    firstChapter: { slug: '01-foundations/01-formulation', label: '从 1.1 开始读' },
    graph: {
      viewBox: '0 0 960 400',
      aria: 'Part 依赖图：主干 P1 到 P5，支线 P6 到 P10',
      nodes: [
        { x: 80, y: 44, n: 1 }, { x: 260, y: 44, n: 2 }, { x: 440, y: 44, n: 3 },
        { x: 620, y: 44, n: 4 }, { x: 800, y: 44, n: 5 },
        { x: 170, y: 184, n: 6 }, { x: 440, y: 184, n: 7 },
        { x: 620, y: 184, n: 8 }, { x: 800, y: 184, n: 9 },
        { x: 300, y: 322, n: 10 },
      ],
      edges: [
        { line: [172, 70, 254, 70] }, { line: [352, 70, 434, 70] },
        { line: [532, 70, 614, 70] }, { line: [712, 70, 794, 70] },
        { path: 'M285 96 C 285 150, 225 150, 222 178' },
        { line: [262, 210, 434, 210] },
        { line: [532, 210, 614, 210] }, { line: [712, 210, 794, 210] },
        { path: 'M190 236 C 160 300, 260 296, 292 318', label: { x: 196, y: 292, text: 'RVQ codec' } },
      ],
    },
  },

  training: {
    key: 'training',
    zh: '训练',
    orderLabel: 'DIMENSION 02 / 05',
    scope: 'autograd 与 optimizer、并行全家桶（DP/TP/PP/EP/CP）、Megatron、预训练与后训练全流程、RL 数学',
    lede: '训练动力学与训练系统：autograd 与算子反向、optimizer 与 LR 动力学、混合精度与 FP8、数据/张量/流水/专家并行、Megatron-LM 系统实现、预训练配方与稳定性、RL 数学（PPO/GRPO）与后训练全流程（SFT/RLHF/DPO/RLVR）。公式级推导 + 生产训练栈文件级走读 + 显存/通信/吞吐的账。',
    ledgerNote: null, // 建设期由各章状态决定，占位为 null 时前台显示章数即可
    depNoteShort: '九个 Part，三十九章。优化线 P1→P3、并行线 P4→P6，P7 合流，P8→P9 收官。',
    depNote:
      '主干 P1→P2→P3 是优化线：反向机制 → optimizer 与 LR → loss 函数族。P4→P5→P6 是并行与系统线：数据并行（ZeRO/FSDP）→ 模型并行（TP/PP/EP/CP）→ Megatron 实现。P7 预训练全流程合流两线；P8 RL 数学详解 → P9 后训练全流程。',
    prereqs: [
      '<strong>models 维度 Part 1-2</strong>——语言建模形式化、参数/计算/内存的账、Transformer 各组件推导（attention、KV cache、RoPE、RMSNorm、SwiGLU），或同等知识',
      '<strong>线性代数与概率论</strong>——同 models 维度；P8 另需 MDP 与随机过程的直觉（章内建立）',
      '<strong>Python / PyTorch</strong>——能读训练栈源码；代码走读锚点是 pytorch、Megatron-LM、DeepSpeed、TRL、veRL 等 repo 的具体文件与函数',
    ],
    prereqNote: '章节自包含：每个公式附符号表；跨章前置概念给纯文字指引（如「models 2.3 §3.4」），不重复展开。',
    firstChapter: { slug: '01-autograd-and-backprop/01-computation-graph-and-autograd', label: '从 1.1 开始读' },
    graph: {
      viewBox: '0 0 960 400',
      aria: 'Part 依赖图：优化线 P1 到 P3，并行线 P4 到 P6，应用线 P7 到 P9',
      nodes: [
        { x: 80, y: 44, n: 1 }, { x: 300, y: 44, n: 2 }, { x: 520, y: 44, n: 3 },
        { x: 80, y: 184, n: 4 }, { x: 300, y: 184, n: 5 }, { x: 520, y: 184, n: 6 },
        { x: 520, y: 322, n: 7 }, { x: 740, y: 44, n: 8 }, { x: 740, y: 322, n: 9 },
      ],
      edges: [
        // 优化线 P1→P2→P3
        { line: [172, 70, 294, 70] }, { line: [392, 70, 514, 70] },
        // P1→P4、P2→P4（并行线的前置）
        { line: [126, 96, 126, 178] }, { path: 'M346 96 C 346 140, 200 150, 168 178' },
        // 并行线 P4→P5→P6
        { line: [172, 210, 294, 210] }, { line: [392, 210, 514, 210] },
        // P6→P7（infra → 预训练）、P2→P7（配方理论）
        { line: [566, 236, 566, 316] },
        { path: 'M346 96 C 380 250, 470 290, 514 322', label: { x: 420, y: 240, text: 'optimizer 配方' } },
        // P3→P9（偏好目标接口）
        { path: 'M566 96 C 640 200, 700 280, 782 318' },
        // P8→P9、P7→P9
        { path: 'M786 96 C 800 200, 800 280, 786 316', label: { x: 806, y: 200, text: 'RL 数学' } },
        { line: [612, 348, 734, 348] },
      ],
    },
  },

  inference: {
    key: 'inference',
    zh: '推理',
    orderLabel: 'DIMENSION 03 / 05',
    scope: '推理原理与性能账、KV cache 系统、推理算子、调度与 batching、vLLM/SGLang/DeepInfer、分布式与 PD 分离、生产全流程',
    lede: 'LLM 推理 serving 的运行时系统：请求生命周期与 SLO、prefill/decode 算力带宽账、KV cache 系统（PagedAttention/prefix caching/量化/offload）、推理算子与调度 batching、投机解码、vLLM/SGLang/DeepInfer 文件级走读、分布式与 PD 分离、容量成本与生产全流程。公式级推导 + 生产推理栈代码对照 + 吞吐/延迟/显存/成本的账。',
    ledgerNote: null, // 建设期由各章状态决定，占位为 null 时前台显示章数即可
    depNoteShort: '九个 Part，三十七章。机制线 P1→P2/P3→P4，引擎走读 P5-P7 立于机制之上，P8 收分布式，P9 合流生产。',
    depNote:
      '机制线 P1 → P2 / P3 → P4：原理与性能账分出 KV cache 系统与推理算子两条支线，合流于调度与 batching。引擎走读 P5（vLLM）/ P6（SGLang）/ P7（DeepInfer 与 DeepSeek 栈）立于机制之上——P5/P7 以 P2/P3/P4 为前置，P6 以 P2/P4 为前置（无 P3）。P8 分布式推理与 PD 分离收三引擎的分布式实现；P9 生产全流程合流 P7 的大规模部署经验与 P8 的分布式账。',
    prereqs: [
      '<strong>models 维度 Part 1-2 与 Part 4 相关章</strong>——语言建模形式化、参数/计算/内存账、Transformer 组件推导（尤其 2.4 KV cache），以及 4.1 MLA / FlashAttention、4.2 sparse attention、4.5 MoE / MTP，或同等知识',
      '<strong>training 维度 Part 5</strong>——并行算法与通信账（TP/PP/EP/CP），或同等知识',
      '<strong>线性代数与概率论</strong>——同 models 维度；采样与投机解码另需条件分布与接受-拒绝采样的直觉（章内建立）',
      '<strong>Python / PyTorch</strong>——能读推理栈源码；代码走读锚点是 vLLM、SGLang、DeepInfer、FlashInfer、TensorRT-LLM 等 repo 的具体文件与函数',
    ],
    prereqNote: '章节自包含：每个公式附符号表；对 models / training 的前置依赖一律纯文字交叉指引（如「models 2.4 §3」），不重复展开。',
    firstChapter: { slug: '01-principles-and-accounting/01-request-lifecycle-and-slos', label: '从 1.1 开始读' },
    graph: {
      viewBox: '0 0 960 400',
      aria: 'Part 依赖图：机制线 P1 到 P4，引擎走读 P5 到 P7，分布式 P8 与生产 P9 合流',
      // 五列左→右流：P1 | P2/P3 | P4 | P5/P6/P7 | P8/P9（spec §5 mermaid 18 边逐边对应）
      nodes: [
        { x: 60, y: 184, n: 1 },
        { x: 250, y: 64, n: 2 }, { x: 250, y: 304, n: 3 },
        { x: 440, y: 184, n: 4 },
        { x: 650, y: 44, n: 5 }, { x: 650, y: 184, n: 6 }, { x: 650, y: 324, n: 7 },
        { x: 830, y: 114, n: 8 }, { x: 830, y: 254, n: 9 },
      ],
      edges: [
        // P1 扇出：P1→P2、P1→P3、P1→P4
        { path: 'M152 196 C 196 196, 200 90, 244 90' },
        { path: 'M152 224 C 196 224, 200 330, 244 330' },
        { line: [152, 210, 434, 210] },
        // P2/P3 → P4（机制合流）
        { path: 'M342 94 C 396 94, 466 120, 466 178' },
        { path: 'M342 330 C 396 330, 466 300, 466 242' },
        // → P5 vLLM（P2/P3/P4 公共前置）
        { path: 'M342 76 C 450 84, 540 70, 644 70' },
        { path: 'M342 312 C 400 260, 424 112, 644 74' },
        { path: 'M532 196 C 580 196, 600 90, 644 84' },
        // → P6 SGLang（P2/P4）
        { path: 'M342 110 C 450 136, 540 180, 644 200' },
        { line: [532, 210, 644, 210] },
        // → P7 DeepInfer（P2/P3/P4）
        { path: 'M300 116 C 300 200, 420 280, 520 300 C 580 312, 610 330, 644 336', label: { x: 452, y: 322, text: 'KV 系统' } },
        { path: 'M342 348 C 450 364, 540 360, 644 356' },
        { path: 'M510 236 C 510 290, 696 280, 696 318' },
        // → P8 分布式（P5/P6/P7 三引擎合流）
        { path: 'M742 76 C 786 80, 786 130, 824 136' },
        { path: 'M742 196 C 786 192, 786 150, 824 146' },
        { path: 'M742 340 C 800 330, 810 180, 824 156' },
        // → P9 生产（P7/P8）
        { path: 'M742 360 C 786 362, 790 290, 824 284' },
        { line: [876, 166, 876, 248] },
      ],
    },
  },

  gpu: {
    key: 'gpu',
    zh: '硬件',
    orderLabel: 'DIMENSION 04 / 05',
    scope: 'GPU 微架构、内存层级与带宽账、CUDA 编程模型、kernel 访存/计算优化、低精度与注意力 kernel、NVLink/NCCL/RDMA、机间 fabric、系统集成与生产',
    lede: 'GPU 硅片与通信全栈：芯片组织与 SM 微架构、Tensor Core MMA、内存层级带宽账与 roofline、CUDA 编程模型、kernel 访存/计算优化（tiling/reduction/GEMM/融合）、低精度与注意力 kernel（FlashAttention/MLA 指令级走读）、节点内 NVLink/NVSwitch、NCCL 集合通信、RDMA 与 GPUDirect、机间 fabric 与大规模通信、系统集成与生产。公式级推导 + CUTLASS/FlashAttention/NCCL/DeepEP 代码对照 + 带宽/延迟/occupancy/显存的账。',
    ledgerNote: null, // 建设期由各章状态决定，占位为 null 时前台显示章数即可
    depNoteShort: '十一个 Part，四十一章。机制线 P1→P2→P3→P4/P5→P6，通信线 P2→P7→P8/P9→P10，P11 合流生产。',
    depNote:
      '机制线 P1→P2→P3→P4/P5→P6：微架构与内存层级打底，CUDA 编程模型分出 kernel 访存优化与计算优化两条支线，合流于低精度与注意力 kernel。通信线 P2→P7→P8/P9→P10：带宽账分出节点内互连 NVLink/NVSwitch，再分 NCCL 集合通信与 RDMA/GPUDirect 两条支线，合流于机间 fabric 与大规模通信。P11 系统集成与生产合流 P6 的 kernel 深水区与 P10 的通信全栈。',
    prereqs: [
      '<strong>models 维度 Part 1-2 与 4.1</strong>——参数/计算/内存账、Transformer 组件推导（尤其 2.4 KV cache 与算术强度 / roofline 入口），以及 4.1 FlashAttention 前向数学与 online softmax、MLA 低秩，或同等知识',
      '<strong>training 维度 Part 4-5</strong>——DDP ring all-reduce 消息量与 α-β 模型、TP/SP-CP/PP/EP 并行账，或同等知识',
      '<strong>inference 维度 Part 1/3/8</strong>——serving 性能账与 datasheet 参数表、推理算子算法与策略级、分布式并行与 KV 传输语义，或同等知识',
      '<strong>线性代数与概率论</strong>——同 models 维度',
      '<strong>C/C++/Python</strong>——能读 kernel 与通信栈源码；代码走读锚点是 CUTLASS、FlashAttention、NCCL、DeepEP、Marlin、DeepGEMM 等 repo 的具体文件与函数',
    ],
    prereqNote: '章节自包含：每个公式附符号表；对 models / training / inference 的前置依赖一律纯文字交叉指引（如「models 2.4 §6」），不重复展开。',
    firstChapter: { slug: '01-gpu-microarchitecture/01-chip-organization-and-generations', label: '从 1.1 开始读' },
    graph: {
      viewBox: '0 0 960 400',
      aria: 'Part 依赖图：机制线 P1 到 P6，通信线 P7 到 P10，P11 合流生产',
      // 六列左→右流，机制线上 / 通信线下：P1 | P2/P7 | P3 | P4/P5/P8/P9 | P6/P10 | P11
      // （spec §5 mermaid 14 边逐边对应；列距按 Noto Serif SC 700 13px 实测标题宽度定，
      //  P7 长标题尾段伸入第三列下方空档，不与任何节点框相交）
      nodes: [
        { x: 10, y: 64, n: 1 },
        { x: 150, y: 64, n: 2 }, { x: 150, y: 280, n: 7 },
        { x: 296, y: 64, n: 3 },
        { x: 432, y: 20, n: 4 }, { x: 432, y: 110, n: 5 },
        { x: 432, y: 230, n: 8 }, { x: 432, y: 320, n: 9 },
        { x: 638, y: 64, n: 6 }, { x: 638, y: 280, n: 10 },
        { x: 830, y: 180, n: 11 },
      ],
      edges: [
        // 机制线 P1→P2→P3
        { line: [102, 90, 144, 90] }, { line: [242, 90, 290, 90] },
        // P3 扇出：P3→P4、P3→P5
        { path: 'M388 76 C 410 76, 412 46, 426 46' },
        { path: 'M388 110 C 410 110, 412 124, 426 124' },
        // P1→P5（微架构原语跨列直供计算优化，从上方节点带下缘绕过）
        { path: 'M56 116 C 56 176, 130 180, 220 180 C 330 180, 380 150, 426 150', label: { x: 240, y: 172, text: 'MMA 与延迟隐藏' } },
        // P4/P5 → P6（kernel 深水区合流）
        { path: 'M524 30 C 590 30, 610 44, 632 78' },
        { path: 'M524 128 C 570 128, 590 102, 632 102' },
        // 通信线 P2→P7（带宽账 → 节点内互连）
        { line: [196, 116, 196, 274] },
        // P7 扇出：P7→P8、P7→P9
        { path: 'M242 292 C 320 292, 360 256, 426 256' },
        { path: 'M242 326 C 320 326, 360 346, 426 346' },
        // P8/P9 → P10（集合/RDMA 合流于机间 fabric）
        { path: 'M524 240 C 590 240, 600 296, 632 296' },
        { path: 'M524 346 C 570 346, 590 316, 632 316' },
        // P11 合流生产（P6 kernel 深水区 + P10 通信全栈）
        { path: 'M684 116 C 684 170, 760 196, 824 196' },
        { path: 'M730 296 C 770 296, 790 216, 824 216' },
      ],
    },
  },

  cluster: {
    key: 'cluster',
    zh: '集群',
    orderLabel: 'DIMENSION 05 / 05',
    scope: 'K8S/Ray 平台编排：GPU 资源模型与容器化、批调度与多租户、训练作业编排与容错、Ray 集群与 RL 编排、推理服务平台、AI 网关、混部与利用率、可观测性与集群可靠性、Agent Sandbox、生产合流',
    lede: 'K8S/Ray 平台编排层——workload 如何在机群上被放置、调度、编排、联动、隔离、观测：GPU 资源模型（device plugin/DRA/共享策略/GPU Operator）、批调度与多租户（gang/队列配额抢占/拓扑感知/DRF）、训练作业编排与容错（Training Operator/弹性/checkpoint/故障恢复）、Ray 集群与 RL 编排（KubeRay/weight sync/异步 RL）、推理服务平台与 AI 网关（KServe/autoscaling/PD 分离/Gateway API）、混部与利用率、可观测性与集群可靠性、Agent Sandbox、生产合流。公式级推导 + 平台官方 docs 与部署配置对照 + 资源/调度/容错/利用率/隔离开销的账；已交付公式只 recap 不重推导。',
    ledgerNote: null, // 建设期由各章状态决定，占位为 null 时前台显示章数即可
    depNoteShort: '十个 Part，三十五章。基础线 P1→P2，三条 workload 线 P3/P4/P5→P6，横切 P7/P8/P9，P10 合流。',
    depNote:
      '基础线 P1→P2（GPU 资源模型→批调度）打底。三条 workload 线从 P1/P2 分出：P1/P2→P3（训练作业编排与容错）、P1/P2→P4（Ray 集群与 RL 编排）、P1/P2→P5→P6（推理服务平台→AI 网关）。横切三件：P1/P2→P7（混部与利用率）、P3/P7→P8（可观测性与集群可靠性）、P1/P4→P9（Agent Sandbox）。P10 生产合流收 P6/P8/P9，兑现组件间怎么联动。',
    prereqs: [
      '<strong>training 维度相关章</strong>——4.1/5.x 并行算法与通信账（ring 消息量与 α-β）、7.3/7.4 中断统计与 checkpoint/MTBF/Young-Daly、8.5 RL 四模型与 weight sync resharding，或同等知识；本维度只 recap 一句 + 接 K8S/Ray 编排增量',
      '<strong>inference 维度相关章</strong>——1.3/9.1 排队账与容量成本、8.2-8.4 PD goodput/KV 传输/Dynamo 成本模型、8.5 弹性触发账、9.3 rollout 引擎 sleep/wake，或同等知识；本维度只接部署形态/网关 plumbing/伸缩接线增量',
      '<strong>gpu 维度相关章</strong>——7.x NVLink 域/NUMA、9.2 GDR 硬件路径、10.1 fabric 拓扑/收敛比、11.1-11.3 MIG 硬件分区/DCGM/XID 故障诊断，或同等知识；本维度只接平台侧策略配置/编排/放置增量',
      '<strong>K8S 基础</strong>——Pod/Deployment/CRD/controller/scheduler 概念（读者假设已会，本维度不讲基本原理；1.1 留一节最小 recap）',
      '<strong>Ray 基础</strong>——task/actor/object store/placement group 概念（同上；4.1 留一节最小 recap）',
      '<strong>线性代数与概率论 + 配置级代码</strong>——同 models 维度；能读部署配置/CRD/编排接口级代码（helm values、RayJob yaml、resource pool config、device plugin 配置、scheduler plugin 接口），不做引擎模块全量走读',
    ],
    prereqNote: '章节自包含：每个公式附符号表；对 training / inference / gpu 的前置依赖一律纯文字交叉指引 + recap 一句（如「training 7.4 §4」），不重推导已交付公式。K8S/Ray 基本原理不展开（1.1/4.1 各留一节最小 recap）。',
    firstChapter: { slug: '01-gpu-resource-model/01-device-plugin-resource-model', label: '从 1.1 开始读' },
    graph: {
      viewBox: '0 0 960 400',
      aria: 'Part 依赖图：基础线 P1 到 P2，workload 线 P3/P4/P5 到 P6，横切 P7/P8/P9，P10 生产合流',
      // 四列左→右流：P1/P2（基础，竖排）| P3/P4/P5/P7（四分支）| P8/P9/P6（二阶）| P10（合流）
      // （spec §5 mermaid 17 边逐边对应；列距按 Noto Serif SC 700 13px 实测标题宽度定：
      //  P1 标题尾端 x+148、P8 x+142 均伸入右列前空档，不与任何节点框相交；
      //  P1→P9 长线从 P3/P4 框间空档（y68-120）穿过第二列，P7→P8 长线走第二/三列间空档）
      nodes: [
        { x: 10, y: 90, n: 1 }, { x: 10, y: 250, n: 2 },
        { x: 230, y: 16, n: 3 }, { x: 230, y: 120, n: 4 },
        { x: 230, y: 224, n: 5 }, { x: 230, y: 328, n: 7 },
        { x: 480, y: 16, n: 8 }, { x: 480, y: 120, n: 9 }, { x: 480, y: 224, n: 6 },
        { x: 760, y: 120, n: 10 },
      ],
      edges: [
        // 基础线 P1→P2（资源模型→批调度，竖直）
        { line: [56, 142, 56, 250] },
        // P1 扇出（右缘出口按目标 y 单调，避免自交）
        { path: 'M102 94 C 150 68, 185 36, 230 36' },            // P1→P3
        { path: 'M102 104 C 240 94, 360 98, 480 136', label: { x: 268, y: 88, text: '沙箱前置' } }, // P1→P9（跨列长线）
        { path: 'M102 114 C 150 122, 185 138, 230 138' },        // P1→P4
        { path: 'M102 126 C 150 180, 185 242, 230 242' },        // P1→P5
        { path: 'M102 138 C 150 250, 185 346, 230 346' },        // P1→P7
        // P2 扇出（右缘出口按目标 y 单调）
        { path: 'M102 256 C 160 180, 185 56, 230 56' },          // P2→P3
        { path: 'M102 268 C 160 220, 185 158, 230 158' },        // P2→P4
        { path: 'M102 280 C 150 272, 185 260, 230 260' },        // P2→P5
        { path: 'M102 294 C 150 322, 185 366, 230 366' },        // P2→P7
        // workload 线内部（水平）
        { line: [322, 42, 480, 42] },                            // P3→P8
        { line: [322, 146, 480, 146] },                          // P4→P9
        { line: [322, 250, 480, 250] },                          // P5→P6
        // 横切长线 P7→P8（混部→观测，走第二/三列间空档）
        { path: 'M322 354 C 400 340, 420 60, 480 56', label: { x: 416, y: 190, text: '横切观测' } },
        // P10 合流（P8/P9/P6 三线收口）
        { path: 'M572 42 C 650 42, 690 132, 760 132' },          // P8→P10
        { line: [572, 146, 760, 146] },                          // P9→P10
        { path: 'M572 250 C 650 250, 690 160, 760 160' },        // P6→P10
      ],
    },
  },
};

export const DIMENSION_ORDER = ['models', 'training', 'inference', 'gpu', 'cluster'];

// 未上线维度的落地页占位文案（live=false 行）。
// 五维度均已建 DIMENSIONS.* UI 对象（gpu W0 / cluster W0 接入，live 由 manifest 章数自动翻转），
// FORTHCOMING.cluster 占位已成死代码移除；保留空导出供 index.astro 兜底引用（现无 forthcoming 维度）。
export const FORTHCOMING = {};
