# cluster 维度设计 R4：RL 训练集群编排架构证据报告

- 调查日期：2026-11-29（所有 URL 当日核实可达；repo 均记录 tag/HEAD）
- 调查范围：RL 训练集群的**平台编排层**——组件如何放置 / 联动 / 同步（Ray 编排原语、resource pool 与 placement group、colocate vs 分离部署、weight sync 的编排语义与后端选择、experience/replay buffer 放置、reward model serving 拓扑、rollout 数据流路径、K8S 部署模式、系统 landscape）
- 边界（已交付，不重复）：
  - RL 算法（PPO/GRPO/advantage/KL）→ training 8.1–8.4；四模型显存账 / 引擎拆分 / 权重同步 resharding 下界 / off-policy 两来源 / veRL hybrid 控制模型走读 / OpenRLHF 对照 → **training 8.5**（`training/08-rl-math/05-llm-rl-systems.md`）
  - vLLM sleep/wake 与 SGLang release/resume 引擎内部、colocate vs disagg 的 GPU·时间账（命题 1）、partial rollout 客户端行为（abort-retain-resume）、长 CoT KV 账、引擎接口对照、rollout 吞吐账 → **inference 9.3**（`inference/09-production/03-rl-rollout-serving.md`）
  - NCCL/RDMA/NVLink 硬件机制 → gpu 维度
  - 本报告只补编排层语义：**谁放在哪、谁广播给谁、何时同步、数据在哪个组件间走哪条路、K8S 如何承载**
- 网络通道记录：raw.githubusercontent.com 被挡（SSL reset）→ GitHub contents API（60/h 限额耗尽）→ **codeload tarball + git ls-remote + shallow clone** 为主通道；arXiv export API 批量查询首轮 HTTPS 200，后续单 ID 429（"Rate exceeded"）→ **abs/HTML fallback**；github.com 网页/git 协议间歇不可达（HTTP2 framing error / 443 超时），api.github.com 与 codeload.github.com 稳定

---

## 1. arXiv 逐字核实

### 1.1 三篇主论文（export.arxiv.org API 批量 HTTPS 200，2026-11-29）

**arXiv:2409.19256v2**
- 标题（逐字）：`HybridFlow: A Flexible and Efficient RLHF Framework`
- 作者（9 人，逐字）：Guangming Sheng; Chi Zhang; Zilingfeng Ye; Xibin Wu; Wang Zhang; Ru Zhang; Yanghua Peng; Haibin Lin; Chuan Wu
- published 2024-09-28，updated 2024-10-02（v2）
- 摘要关键句（abs 页逐字核实）：single-controller 与 multi-controller **hybrid** 组合；hierarchical APIs 解耦计算与数据依赖；**3D-HybridEngine** actor resharding「zero memory redundancy and significantly reduced communication overhead」；吞吐 **1.53×~20.57×** vs SOTA baselines
- 会议：EuroSys 2025（verl README News [2024/08] 「accepted to EuroSys 2025」一手声明）
- 归属：training refs key `verl` [A]（被引 6.3/8.5/9.5）；inference refs key `hybridflow` [A]（被引 9.3，锚引擎侧接口）。**cluster 若立自有条目，沿 inference 先例锚编排侧，算法/显存账纯文字指引 training 8.5**

**arXiv:2405.11143v6**
- 标题（逐字）：`OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework`
- 作者（15 人，逐字）：Jian Hu; Xibin Wu; Wei Shen; Jason Klein Liu; Zilin Zhu; Weixun Wang; Songlin Jiang; Haoran Wang; Hao Chen; Bin Chen; Weikai Fang; Xianyu; Yu Cao; Haotian Xu; Yiming Liu
- published 2024-05-20，updated 2025-10-09（v6，comment「update template」）
- **归属裁定核实**：该 ID 确属 OpenRLHF 论文本体，training refs key `openrlhf` [A]（被引 6.3/8.3/8.5/9.2）。inference 维度的「禁引」是**维度级 lint 白名单纪律**（该 ID 属 training refs，inference 章经 training 8.5 §7 纯文字指引），不是论文真伪问题。cluster 引用时证据等级按实际 = 论文本体 [A] 级（paper + official repo 齐）；**是否允许 cluster 章直接挂该 arXiv 条目，需 cluster spec 裁定**（先例：inference 用指针；training 拥有条目）。本报告建议：cluster 立 OpenRLHF **repo 条目**锚编排事实，论文引用走 training 8.5 §7 指针或申请白名单，二选一由 spec 定

**arXiv:2505.24298v5**
- 标题（逐字）：`AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning`
- 作者（13 人，逐字）：Wei Fu; Jiaxuan Gao; Xujie Shen; Chen Zhu; Zhiyu Mei; Chuyi He; Shusheng Xu; Guo Wei; Jun Mei; Jiashu Wang; Tongkai Yang; Binhang Yuan; Yi Wu
- published 2025-05-30，updated 2026-03-02（v5）
- 单位（论文 HTML 作者块逐字）：IIIS, Tsinghua University（Wei Fu / Jiaxuan Gao / Yi Wu）；Ant Group（Xujie Shen / Chen Zhu / Zhiyu Mei / Chuyi He / Shusheng Xu / Guo Wei / Jun Mei / Tongkai Yang）；HKUST（Jiashu Wang / Binhang Yuan）——「蚂蚁 + 清华 IIIS + HKUST」口径成立
- 摘要关键句：fully asynchronous，「completely decouples generation from training」；rollout workers 持续生成、training workers 攒够 batch 即更新；staleness 控制 + staleness-enhanced PPO variant；**up to 2.77× training speedup** 同卡数 vs 同步系统，精度持平或更好
- 归属：**三个已交付维度 refs 均无此 ID**（grep 核实）→ cluster 可立新条目，[A]（paper + repo 双核实）

### 1.2 关联论文（abs/HTML fallback 核实，API 429）

| arXiv ID | 标题（逐字） | 第一作者 | 核实通道 | 与 cluster 的关系 |
|---|---|---|---|---|
| 2507.01663 | AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training | Zhenyu Han（19 作者，Huawei 系） | abs 页 200 | **= TransferQueue 论文**（Ascend/TransferQueue README 首屏 Paper 链接同 ID）；verl V1 数据面理论基础 |
| 2607.01120 | Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents | Ran Yan（24 作者，含 Wei Fu / Yi Wu / Tongkai Yang / Binhang Yuan） | abs 页 200 | AReaL 2.0 技术报告（README News [2026/07/01] 声明）；立场文 + 系统报告，微服务架构出处 |
| 2506.06122 | Reinforcement Learning Optimization for Large-Scale Learning: An Efficient and User-Friendly Scaling Library | （ROLL 团队） | abs 页 200 | ROLL 主论文（README badge 同 ID） |
| 2510.11345 | Part II: ROLL Flash -- Accelerating RLVR and Agentic Training with Asynchrony | （ROLL 团队） | abs 页 200 | ROLL 异步篇（README News [10/14/2025]） |
| 2406.14088 | ReaLHF: optimized RLHF training for large language models through parameter reallocation | Z. Mei, W. Fu, K. Li, G. Wang, H. Zhang, Y. Wu (2024) | AReaL 论文 HTML reference [27] 逐字 | AReaL 前身（§6 「built upon the ReaLHF framework」）；parameter reallocation 路线 |
| 2412.00535 | FullStack Bench: Evaluating LLMs as Full Stack Coders | Bytedance-Seed-Foundation-Code-Team | SandboxFusion README cite 块逐字（**未独立 arXiv 核实**） | SandboxFusion 关联论文；若引用需 ⟨verify⟩ |
| 2506.10910 / 2504.15930 | Magistral / StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation | — | verl fully_async.md 引用块逐字（**未独立核实**） | verl 文档自认借鉴对象；landscape 可选 |

---

## 2. verl（verl-project/verl）

### 2.0 repo 锚点

- **repo 迁移**：`volcengine/verl` → `verl-project/verl`（api.github.com/repos/volcengine/verl 301→verl-project，2026-11-29 核实；README News [2026/01] 「migrated to the verl-project」）。旧 URL 仍可解析，正文建议写 verl-project/verl
- 最新 release：**v0.9.1**（published 2026-09-20；tag object 1876b06d0a3e4e71e06230be10af14492ca8a75b，git ls-remote）
- HEAD：**22a8903ae6e661adc19ea9f8af2b9397eb5773c9**（2026-11-28，api + ls-remote 双核实）
- stars 24390；homepage verl-project.github.io；**verl.readthedocs.io 仍 live**（200，latest 随 main 构建）
- 本报告代码锚点除注明 HEAD 外均 pin **v0.9.1 tarball**（codeload，2691560 bytes，完整解压）；HEAD tarball 亦下载核实（漂移见 §2.8）
- recipe/ 已迁 verl-recipe 独立仓 + submodule（README News [2026/01]；tarball 中 recipe/ 为空）

### 2.1 hybrid 编程模型（编排层核心）

来源：`docs/hybrid_flow.rst`（作者 Chi Zhang，Last updated 06/02/2025）+ `docs/single_controller.rst`（作者 Wang Zhang，05/21/2025）+ 论文摘要。

- RL = **两层 dataflow**：control flow（RL 算法逻辑：rollout→advantage→train 的编排）+ computation flow（NN 计算：forward/backward/optimizer）。与 NN 训练 dataflow 的对照表：node = 高层算子（rollout/model forward）而非 operator，edge = 数据搬运而非 tensor movement
- 两种设计选择：①统一 multi-controller（控制流也 SPMD，性能最优但控制/计算耦合、换 backend 需重写）；②**控制流单进程 + 计算流多进程**（verl 采用）——计算 backend 可换（FSDP↔Megatron 不动控制流）、新算法控制流易写；代价 = controller↔workers 每步数据往返
- `main_task`（verl/trainer/main_ppo.py）与 `RayPPOTrainer.fit` **均单进程**；官方建议 **main_task 不要调度到 Ray head**（driver 吃内存，head 资源少）——hybrid_flow.rst L99 逐字
- 三个 WorkerGroup：**ActorRolloutRef / Critic / Reward**。actor+rollout colocate 的理由 = 「fast weight transfer using nccl」；actor+ref colocate 的理由 = LoRA PPO（ref = base model）——hybrid_flow.rst L120 逐字
- **flexible placement**：改 WorkerGroup↔ResourcePool 映射即可换放置，不改控制流（hybrid_flow.rst Takeaways L206）
- single_controller 三件套：`WorkerGroup`（远程 worker 组统一接口）/ `ResourcePool`（资源绑进程）/ `ClassWithArgs`（延迟远程实例化）。`@register(dispatch_mode, execute_mode, blocking)` 装饰器附 MAGIC_ATTR → `_bind_worker_method` 动态生成 driver 侧方法：**dispatch_fn 切 DataProto → execute_all 远程调用 → collect_fn 拼回**。Dispatch.ONE_TO_ALL（复制 N 份）vs DP_COMPUTE_PROTO（chunk + auto padding）
- PPO 主循环（driver 视角，hybrid_flow.rst L186-201）：generate_sequences → compute_log_prob → compute_ref_log_prob → compute_values → compute_scores → **compute_advantages 在 controller 本地** → update_actor / update_critic

### 2.2 Ray resource pool 与 placement group（file:line，v0.9.1）

`verl/single_controller/ray/base.py`（1123 行）：

| 锚点 | 行号 | 语义 |
|---|---|---|
| `RayResourcePool.__init__` | L113 | process_on_nodes（每节点进程数列表）、use_gpu=True、**max_colocate_count 默认 10**、detached、accelerator_type |
| `get_placement_groups` | L131 | **strategy="STRICT_PACK" 默认**；bundle = `{"CPU": max_colocate_count, "GPU": 1}`（L146-148）；**每节点一个 PG**（pg_scheme 按 process_on_nodes 展开，L151）；`ray.get(pg.ready())` L160；按 node IP 排序 L162 |
| `SubRayResourcePool` | L166 | 从已有 PG 切子组（start_bundle_index + subgroup_world_size） |
| `ResourcePoolManager` | L185 | resource_pool_spec: dict[name, list[int]] + mapping: Role→pool；**max_colocate_count=3**（L192）；注释 L204-207：FSDP 3 = actor_critic_ref / rollout / reward；Megatron 建议 >1 分模型 WorkerGroup |
| `_check_resource_available` | L226 | 集群总 GPU ≥ 需求总量，否则 ValueError |
| `split_resource_pool` / `merge_resource_pool` | L272 / L321 | 池拆分/合并（弹性放置原语） |
| `RayClassWithInitArgs.__call__` | L369 | PlacementGroupSchedulingStrategy(pg, bundle_idx)（L398）；num_gpus 默认 1 |
| `create_colocated_worker_cls` | L984 | **WorkerDict：一个 Ray actor 内实例化全部角色类**（DISABLE_WORKER_INIT=1 延迟 init），monkey-patch 各角色方法到父类 → 单 remote class 暴露所有角色方法；省冗余 CUDA/distributed context（docs/workers/ray_trainer.rst L61-66） |
| `spawn(prefix_set)` | L714 | 从 colocated WorkerGroup 按角色前缀拆出逻辑子组 |

`verl/trainer/main_ppo_v0.py` `init_resource_pool_mgr` L68：`global_pool = [trainer.n_gpus_per_node] * trainer.nnodes`；`reward.reward_model.enable_resource_pool=True` 时另立 `reward_pool`（自己的 nnodes/n_gpus_per_node）；distillation 另立 `teacher_pool`。Role.Critic → global_pool（L65）。

**编排语义要点**（cluster 章增量，区别于 training 8.5 的 hybrid 控制模型走读）：
- bundle 的 CPU 数 = max_colocate_count = **每 GPU 可共驻的 worker 进程数上限**；GPU:1 是 Ray 逻辑资源（分数 GPU 见 OpenRLHF num_gpus_per_actor=0.25 对照）
- STRICT_PACK（硬约束，整 PG 单节点，失败即建不出）vs OpenRLHF 的 PACK（软约束，best-effort）——**两框架放置策略默认值不同**，Ray 官方语义见 §7.3
- 每节点一 PG + 按 IP 排序 → rank 分配与节点拓扑对齐（master_addr 取自 bundle 0）
- rollout 最后 init（ray_trainer.rst L92-94 逐字注释：「so that vllm can have a better estimation of kv cache memory」）——colocate 下 KV 池估计依赖训练侧先占位
- 不同角色不同 pool → 不同并行度；同 pool 合并（Megatron）→ 共享 3D 并行度（ray_trainer.rst note）

### 2.3 rollout/train colocate（hybrid engine）vs 分离部署

verl 的放置谱系（**同一框架内五档**，cluster 章核心对照表素材）：

1. **sync colocate（hybrid engine，默认）**：actor+rollout 同卡时分复用；权重同步走 3D-HybridEngine（micro-DP all-gather，零冗余——机制归 training 8.5 §4）+ rollout 引擎 sleep/wake（引擎内部归 inference 9.3 §2/§3）；checkpoint_engine `naive` 后端（torch.distributed all_gather，README 表「On-policy training, Actor/rollout colocated」）
2. **V1 colocate_async**：同卡池 + warmup batch + partial rollout（§2.5）
3. **V1 separate_async**：独立 standalone rollout 池 + trainer 节点上的 hybrid replicas；可选 **step switching**（trainer 空闲时 hybrid replicas 借给 rollout，§2.5）；`hybrid_engine=False` 退化为纯分离（v0 fully-async 语义）
4. **v0 one_step_off_policy**（experimental，美团）：显式划 rollout 卡，其余自动归训练；下一步生成与当前训练重叠，固定一步 off-policy
5. **v0 fully_async_policy**（experimental，美团）：Trainer/Rollouter 完全分离 + MessageQueue + ParameterSynchronizer，流式单样本传输，staleness 可调 0.x~多步

分离部署的官方动机（fully_async.md L16-22 逐字）：colocate 下「用更多资源做 rollout 无法解决长尾样本造成的空闲」；分离后 rollout/train 各自时间可能变长（资源少了），但**重叠降低端到端时间**。

### 2.4 weight sync 机制（编排视角：谁广播给谁、何时、走哪个后端）

**统一抽象**：`verl/checkpoint_engine/`（v0.9.1：base + nccl / nixl / mooncake / kimi / hccl / delta 六实现 + delta_sync/；README.md 三 API：`send_weights`（流式发送 named tensors）/ `receive_weights`（流式接收 generator）/ `get_weights`（各推理实例从本地 cache 独立更新））。

**后端对照表**（checkpoint_engine/README.md L15-22 逐字译）：

| 后端 | 通信库 | 拓扑 | 弹性 | 官方定位 |
|---|---|---|---|---|
| naive | torch.distributed | all_gather | NA | on-policy，actor/rollout colocated |
| nccl | NCCL | all_gather+broadcast | Low（重建 nccl group） | off-policy，disaggregated，固定集群 |
| hccl | HCCL | all_gather+broadcast | Low | 同上（Ascend） |
| nixl | NIXL | all_gather+ring p2p | **High（动态调 ring 拓扑）** | disaggregated + **elastic rollout / rollout 容错 / 异构硬件** |
| kimi_ckpt_engine | MOONCAKE+NCCL/HCCL | p2p+broadcast | Low | disaggregated，每次存 ckpt；actor 先 offload 权重到 CPU → rollout 建子通信组 → Mooncake P2P 到某一 rollout worker → broadcast 其余（README L26 逐字）；需 checkpoint-engine[p2p]≥0.4.0 |
| mooncake | Mooncake Transfer Engine | all_gather+ring p2p | High | disaggregated，固定集群 |

**官方基准**（README L55-74；Qwen3-30B-A3B-Base，actor FSDP world_size=2（Ascend 910C 64GB HBM 故 ws=4），rollout 30 实例，仅收权重不含 cuda ipc）：

| 硬件 | 后端 | 耗时 | 有效带宽 |
|---|---|---|---|
| 4×8 H100，ConnectX-7 400 Gbps IB | NCCL | ~7 s | 8.25 GB/s |
| 4×8 H100，同上 | NIXL | ~7 s | 8.25 GB/s |
| 2×16 Ascend 910C supernode | HCCL | ~11 s | 5.3 GB/s |
| 2×16 Ascend 910C | kimi | offload 7 s + update 3.5 s | 16.5 GB/s |
| 2×8 H100，CX-7 400 Gbps | mooncake | 5.93 s | 9.44 GB/s |

**delta_sharded**（docs/advance/delta_weight_sync.md，08/23/2026）：RL 更新稀疏——**>99% BF16 权重字节逐步不变**（dense 变化率 ~1–3%；235B MoE 早期 0.02–0.05%）。每 rank 只 diff **自己的 FSDP shard**（pinned-CPU 快照，bit-exact 整数视图比较），稀疏 gather (position,value) 对到 rank 0，bucket 化 NCCL broadcast，per-flush checksum，接收端 bit-exact 重建。首同步 = dense seed（values-only）。**无任何 rank 物化全模型**。实测（H100，GSM8K GRPO，V1 separate_async，SGLang rollout，稳态每步）：

| 模型（放置） | delta_sharded | nccl 全量 | 加速 |
|---|---|---|---|
| Qwen2.5-7B（1+1 节点） | 3.9–4.9 s | 5.5–6.0 s | ~1.3× |
| Qwen2.5-32B（2+2） | 11.2–11.9 s | 17.7–18.1 s | 1.55× |
| Qwen2.5-32B（2+2，offload off） | 6.2 s | 14.2 s | 2.3× |
| Qwen2.5-72B（4+4，gen TP8，offload off） | 12.0–13.0 s | 28.5–29.1 s | 2.3× |
| Qwen3-30B-A3B（veomni ep8，1+1，50 步中位） | 7.1 s | 32.2 s | 4.5× |
| Qwen3-235B-A22B（veomni ep8×fsdp8，8+2 节点，gen TP16） | 11.4–14.9 s | 246–266 s | **~21×** |

第二表（A100/A800，one_step_off_policy，TorchTitan/FSDP 引擎，不可与上表横比）：Qwen3-8B 2+2 FSDP2 dp_shard16：3.34 s vs 34.26 s（10.3×）；HSDP：2.41 vs 10.24（4.2×）；FSDP 引擎 fsdp_size16：2.24 vs 38.58（17.2×）；0.6B 节点内 NVLink：0.59 vs 0.61（1.0×，无收益）。正确性：7B 200 步 GRPO 等价（400 次 sync，零 checksum 失败）+ bit-exact round-trip。适用范围：disagg BF16；producer FSDP1/FSDP2/TorchTitan；consumer SGLang/vLLM（vLLM 路径需 CUDA IPC + dp=1 + pp=1 + 非量化）；**Megatron producer 在 roadmap**（mcore→HF converter 需重写为 to_hf_chunk + hf_slots）。

**sharded_nixl（仅 HEAD，RFC 2026-11-12）**：动机 = nccl/nixl 都是 **rank-0 单发送方**（235B 无论 trainer 16 还是 32 GPU 都 ~20 s）+ **everything-to-everyone**（rollout EP/PP/TP 只加载自己的切片却收全模型）。设计：**每个 trainer rank 把自己持有的 shard 直接 NIXL 一侧 WRITE 进 rollout worker 的 buffer**——无 trainer 侧 all-gather、无 trainer↔rollout NCCL 组、全 rank 并行发送。rollout 先报 `RolloutLayout`（TP/PP/EP rank、层范围、驻留 experts、wire 格式）→ engine 按 ownership 丢弃不需要的参数；静态 bucket layout 双端 digest 缓存（首同步后只换小 header）；ZMQ 控制 + NIXL WRITE 数据 + ACK/SN 通知；staging buffer 在 GPU（GPUDirect RDMA）或 pinned host。实测（B300，400 Gb/s RoCE，GPUDirect RDMA，NIXL 1.4.1 UCX，vLLM 0.24.0，512 MB bucket）：

| 设置 | nixl | nccl | sharded_nixl |
|---|---|---|---|
| Qwen3-235B-A22B Megatron TP4/PP2/CP2/EP8（16 GPU）→ vLLM TP16/EP16（16 GPU） | 21.1 s | 21.7 s | **6.35 s** |
| 同上，trainer TP4/PP4/CP2/EP8（32 GPU） | 19.8 s | 21.5 s | **6.36 s** |
| Qwen3-30B-A3B GRPO，Megatron TP4/PP2/EP4 → 2×vLLM TP4/EP4 | 9.3 s | 9.4 s | **7.5 s** |

代码（HEAD）：`verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py` + `sharded_nixl_layout.py` + `verl/workers/rollout/vllm_rollout/rank_local_bake.py`。HEAD 另新增 `vllm_weight_transfer.py`（「CheckpointEngine integration for vLLM's native WeightTransferEngine backends」——与 OpenRLHF 同一上游 API，见 §3.4）。

**同步频率（编排语义）**：sync colocate = 每 RL step 一次（rollout 前）；V1 separate_async = 每 `parameter_sync_step` 个 mini-batch 一次（不变式 train_batch_size = parameter_sync_step × ppo_mini_batch_size）；fully_async = 每 `trigger_parameter_sync_step` 次本地更新一次；one_step_off = 每步一次但与生成重叠。dynamic_schedule 下 hybrid replicas 的同步**可跳过**（standalone 容量够时不激活就不广播，§2.5）。

### 2.5 V1 async trainer 与动态资源调度（主线异步，官方文档）

`docs/advance/v1_async_trainer.md`（v0.9.1 内 Last updated 09/16/2026；HEAD 11/07/2026 数值不变）：

- 模式选择 `trainer.v1.trainer_mode`：sync / colocate_async / separate_async（+ switch / + hybrid_engine=False 变体），官方对照表（L17-23）：colocate_async = warmup + partial rollout 加速；separate_async = 「Separate resources without switch and offload costs. More compact and efficient rollout pool」；switch = 缓解 rollouter-trainer 配比难调时的 trainer 空闲
- 三件套：**TransferQueue + ReplayBufferAsync + FullyAsyncLLMServerClient（partial rollout 客户端）**。partial rollout = abort 保留 tokens+logprobs → LB 重试续跑 → 新版本 → 保留前缀 KV 重建（客户端行为细节归 inference 9.3 §5，此处只锚编排）
- separate_async **按 mini-batch 流式过 controller**（sync/colocate_async 整批一次）；staleness 以模型版本计：`max_off_policy_threshold=8` 默认，strategy `drop`（GRPO 整组丢）/ `wait`；监控 trajectory_spans / trajectory_staleness / staleness_worst
- replay buffer 驱逐-回填：staleness drop / DAPO 组过滤 / rollout failure 三因并集 → evict k 组 → refill_fn(k) 从 dataloader 取 k 新 prompt → TransferQueue pending → AgentLoop；wait 策略不驱逐只阻塞；threshold=null 完全关闭版本控制
- decoupled PPO 的 pi_old 保持：首个 mini-batch 存 pi_old 到 CPU；后续每 mini-batch「存当前权重→恢复 pi_old 算 old_log_prob→恢复当前权重」，N mini-batch = N 次 save + 2(N-1) 次 restore；bypass_mode=True 跳过
- **step switching（experimental）**：trainer 步末等样本的空闲窗，hybrid replicas 加入 standalone LB 帮生成；`switch_threshold_ratio=0.4` 默认（目标可采样组数 = ratio × train_batch_size，clamp 到 [one_mini_batch, train_batch_size]）；adaptive threshold（连续 2 步空闲 +0.05 / 连续 2 步不空闲 −0.03）；cost/benefit 门（switch_cost = 最近 3 次切换耗时滚动均值）；**不能与 rollout PD 分离同用**（L168 逐字）
- `hybrid_engine=False`：trainer GPU 不初始化推理引擎，纯 standalone rollout（v0 fully-async 语义），switch 钩子变 no-op
- separate_async **必须非 naive checkpoint-engine**（nccl/nixl/mooncake，L218）
- 观测：timing_s/gen（等样本 = hybrid 空闲）、update_weights（standalone 同步耗时）、switch_to_rollout（LB 注册+sticky 清理+hybrid 权重更新+恢复生成）、switch_to_trainer（LB 摘除+abort+hybrid sleep）
- **官方基准 1**（4 节点同预算，Qwen3.5-35B-A3B，Megatron TP2 PP2 CP2 EP4 + vLLM TP4，DAPO-Math-17k，2048/32768，decoupled PPO on，150 步）：

| 模式 | 资源 | 150 步时长 | 聚合 tokens/s |
|---|---|---|---|
| sync | 4 hybrid | 22.79 h | 12,053 |
| colocate_async | 4 hybrid | 14.72 h（−35.4%） | 18,852（+56.4%） |
| separate_async | 2 hybrid + 2 standalone | 14.10 h（−38.1%） | 18,829（+56.2%） |

- **官方基准 2**（3×8 H100，2 hybrid + 1 standalone，EP8，decoupled off，100 步）：no-switch 13.15 h / 14,604 tok/s / reward 0.7755；switch 11.79 h（−10.3%）/ 16,445（+12.6%）/ 0.7762

`docs/advance/dynamic_schedule.md`（美团，07/10/2026，fully_async 的动态调度）：
- **Standalone（专用 rollout 节点，常开）+ Hybrid（trainer 节点 GPU，空闲激活，训练步前 offload 权重还显存）**双模推理资源；`DynamicResourceController` 状态机 STANDALONE_ONLY ↔ HYBRID_ACTIVE
- ** deactivate 顺序（逐字 L60-63）：remove_replicas（先切路由，防 retry 回路由到将死 replica）→ abort_replicas（in-flight 请求由 LB 重分给 standalone，FullyAsyncLLMServerClient retry 透明续跑）→ sleep_replicas（释 KV + offload 权重）**；activate：add_replicas → resume_generation_replicas
- weight sync：先广播 standalone（必须）；policy 判定下一步是否激活 hybrid，**不激活则跳过对 hybrid 的第二次同步**（省通信）
- 三 policy：default（adaptive deactivate_ratio + cost/benefit 门，switch_cost 滚动 3 次均值、无历史 fallback 10 s）、static_fully_async（立即 deactivate 永不激活 = 标准 fully-async；rollout.nnodes=0 时 only_hybrid = 经典 colocate）、fixed_ratio（消融用，**未在 __init__ 注册，需手动 import**——L166 坑注）
- 参数：deactivate_ratio 0.3 默认；hybrid gpu_memory_utilization 建议 0.3–0.5 vs standalone 0.6–0.8；staleness_threshold 0.1（fully_async yaml 默认）
- 实测：Qwen3.5-35B-A3B / DAPO-Math-17K **端到端快 ~15.3%，reward 曲线与 baseline 一致**

### 2.6 v0 experimental 异步配方（美团，代码在 v0.9.1，HEAD 已迁 verl-recipe）

**fully_async_policy**（docs/advance/fully_async.md，05/25/2026；代码 verl/experimental/fully_async_policy/）：
- 四组件：Rollouter / **MessageQueue** / Trainer / ParameterSynchronizer。MessageQueue = **Ray actor**（message_queue.py L26 `@ray.remote(num_cpus=2, max_concurrency=20)`），put_sample/get_sample，满则丢（L72 「Queue full, dropped sample」）——**experience buffer 放在 CPU-only Ray actor，不占 GPU**
- 流式：单样本为最小传输单位；NCCL 参数同步参考 MoonshotAI/checkpoint-engine；partial rollout 用 sleep()/resume() 保在途样本
- 四模式（trigger_parameter_sync_step × staleness_threshold × partial_rollout 组合）：on-policy pipeline / stream off-policy / async stale / async partial
- 调参官方建议：资源配比看 rollouter/idle_ratio vs trainer/idle_ratio 互补调整；staleness_threshold 建议 <1；require_batches 越接近 1 越纯流式
- **官方基准**（H20，Qwen2.5-Math-7B，DAPO，28K response，vllm+FSDP2，rollout.n=16）：128 卡 colocate sync 400 步 1d16h48m vs fully_async 64:64 **17h22m（2.35×@400 步；2.67×@100/300 步）**；32 卡 1.72→2.66×；64 卡 ~1.9–2.09×。摘要口径「2.35x-2.67x on 128 GPUs」
- 模式消融（128 卡）：纯流式 ~1.6×，+staleness+partial → 2.35×；staleness 0/0.1/0.3/0.5 消融表（0.3 与 0.5 接近，长训练 response 长度漂移致不稳定——官方自认局限）
- 30B（Qwen3-30B-A3B-Base，GRPO，8K，vllm+Megatron，**96:32 偏斜配比**）：1.72×@400 步；官方注：8K 短于 20K 长尾效应弱 + 配比非最优 + 整除约束限制弹性
- **checkpoint-engine 消融（H20，Megatron，单步参数同步时间）**：

| 模型 | trainer rank | rollout rank | ckpt-engine off | ckpt-engine on |
|---|---|---|---|---|
| Qwen2.5-Math-7B | 4 | 4 | 0.12 s | **0.02 s** |
| Qwen3-30B-A3B | 16 | 16 | 15.76 s | **4.38 s** |
| Qwen3-235B-A22B | 64 | 64 | 58.57 s | **23.70 s** |

- use_trainer_do_validate=True：验证耗时 ~2× 改善，trainer 空闲 −40%
- 借鉴声明（L23-39 逐字）：AReaL / Magistral / StreamRL / AsyncFlow

**one_step_off_policy**（docs/advance/one_step_off.md，07/17/2025）：
- 动机数据：**DAPO 32B 训练 rollout 占总时 ~70%，加卡不缩 rollout 时长**（长尾）
- 机制：`_async_gen_next_batch`（sync_rollout_weights → rollout_wg.async_generate_sequences → Future）+ continuous iterator；当前步训练与下一步生成重叠；固定一步 off
- NCCL 同步「大多数时候 <300 ms」（7B，L134-135 逐字）
- 实测（16 H20 = 4 gen + 12 train，Qwen2.5-Math-7B DAPO）：FSDP2 19h18m → 15h34m（+23%）；Megatron 18h21m → 13h06m（+40%）

### 2.7 数据管线编排：experience buffer / reward serving / rollout 数据流

**V1 ReplayBuffer**（verl/trainer/ppo/v1/replay_buffer.py L64 docstring 逐字）：
- 用 **TransferQueue 作 kv store 存轨迹**；key = `{uid}_{session_id}_{index}`（uid = prompt 采样时生成；session_id = GRPO 组 [0,n)；index = 组内轨迹序）
- **tag（status 等元数据）存 meta server，value（messages/prompt_ids/response_ids/response_mask…）存 storage units**——控制面/数据面分离
- raw prompt 另存 key `{uid}`，status 跟踪 GRPO 组采样：pending/running/finished/failure；只有 finished/failure 进 terminal-group 处理
- 驱逐-回填矩阵（L94-114）：sync 模式 failure 组 evict k refill 2k（逻辑信用），async 一律 evict k refill k；num_warmup_batches 吸收 retry 成本

**TransferQueue**（Ascend/TransferQueue，HEAD 3727c648，verl v0.9.1 requirements.txt L28 git 依赖、pyproject 「always installed」）：
- 定位（README 逐字）：「high-performance data storage and transfer module with panoramic data visibility and streaming scheduling capabilities」；**sub-sample 级细粒度数据管理 + load-balancing**；数据网关解耦计算任务间显式数据依赖
- **控制面**：TransferQueueController 跟踪每样本生产/消费状态元数据；**某样本的全部必需字段就绪才可被下游消费**；每计算任务（generate_sequences/compute_log_prob…）独立消费历史，同字段多任务互不干扰；Sampler 可自定义；实验性 LB 把部分数据管理从 single controller 卸载
- **数据面**：StorageManager 可插拔（put_data/get_data/clear_data）；**SimpleStorage（默认）= 分布式 CPU 存储，storage units 分布在 Ray 节点上**，可选 SSD offload，2D 结构（行=样本、列=任务字段），按行数均衡（不计 payload 大小——官方自认局限）；Yuanrong（Ascend HBM/DRAM/SSD 分层，beta）；MooncakeStore（KV 分层 + GPU↔DRAM RDMA，beta）
- API 三层：KV（Redis 风格）/ StreamingDataLoader（sampler 选就绪样本）/ TransferQueueClient（BatchMeta）
- **官方数字**：verl 集成（2026-04-10，PR#5401）**128×H100 多模态后训练端到端 +49.1%**；DAPO 64 节点 1024 卡规模验证（2025-12-30）；Dressage 集成后 32 节点 GLM-5.2 **master 节点数据面峰值内存 −91%**
- 采用方：verl / ROLL（RemoteBatch）/ UniRL（腾讯混元）/ Relax / Dressage / Meshy（OpenBMB）
- 论文 = AsyncFlow（arXiv 2507.01663，§1.2）

**Reward Loop**（docs/advance/reward_loop.rst，Yuyang Ding，02/10/2026；verl 默认 reward 实现）：
- **RewardLoopManager 跑在 single controller**，RewardWorker 分布所有节点（reward.num_workers 配并行度）；batch chunk 分发 → ray.get 收集
- **流式 reward 条件**（L82-83 逐字）：rule-based reward，或 RM 有独立资源池（`reward.reward_model.enable_resource_pool`）→ reward_loop_worker_handles 直接交给 AgentLoopManager，**每条样本 rollout 完立即算 reward**
- **RM 两种放置**（Reward Model Arch Design 节逐字）：**Colocate（默认）**= RM 与 actor/rollout/ref 同池，全部 rollout 完成后唤醒 RM 推理；**Standalone** = 独立池（reward.reward_model.nnodes/n_gpus_per_node），逐样本流式
- **reward router**：每个 RM 独立 server 注册到 router，LB 转发，对用户 reward 函数暴露单一 router 地址；DisRM 走 HTTP classify（取 probs[-1]）；GenRM 走 reward_router_address chat_complete（用户自定义 prompt 模板+解析）；RewardModelManager 接收 RayResourcePool
- RewardManager 四种：naive / dapo（overlong 罚）/ **limit（外部 API 限流并发）** / **remote（独立进程跑 CPU 密集如 Math-Verify）**；官方建议外部 API/沙箱执行用 async reward 函数
- **sandbox 集成**：verl/utils/reward_score/sandbox_fusion/utils.py `call_sandbox_api(sandbox_fusion_url, compile_timeout, run_timeout)`，DEFAULT_TIMEOUT=10，MAX_RETRIES 重试，threading.Semaphore 并发闸——**SandboxFusion 的官方客户端在 verl 树内**（§5.4）

**Agent Loop / rollout 服务拓扑**（docs/advance/agent_loop.rst，v0.4.2+ alpha，07/17/2025）：
- 调用链（L85-101 逐字）：PPOTrainer 采 batch → AgentLoopManager.generate_sequences → **wake_up 全部 async LLM server（触发推理引擎↔训练引擎权重同步）** → batch chunk 给 AgentLoopWorker → worker 内跑用户 agent loop（LLM generate + tool）→ LLMServerClient.generate → **首 turn 选 least-request server，后续 turn sticky session 绑同 server** → AsyncLLMServer ipc/rpc 到 model_runner → 全部完成后 gather → **sleep 全部 server（释 KV + 权重 offload 到 CPU）**
- 进程拓扑：vLLM AsyncLLMEngine 与 server 同进程，ModelRunner 与 FSDP/Megatron worker 同进程，**engine↔runner 走 ZeroMQ**；SGLang 同 ZeroMQ，remote call worker-0
- 设计目标三条：可插拔 agent loop / 跨推理框架统一 generate API / **多推理服务器间请求级 LB**；非目标：tool 定义与调用（用户自理）
- V1 partial rollout 客户端 = FullyAsyncLLMServerClient（abort-retain-resume，inference 9.3 §5 已锚）

**rollout 数据流全路径（cluster 章图素材）**：
- sync colocate：dataloader → driver（DataProto）→ dispatch chunk → ActorRolloutRefWorker.generate_sequences（同卡 rollout）→ collect 回 driver → compute_log_prob/ref/values/scores（各 WorkerGroup，colocate 串行化）→ advantages（driver 本地）→ update_actor/critic → 权重同步（3D-HybridEngine）→ 下一步
- V1 separate_async：dataloader → ReplayBufferAsync 从 TransferQueue 采 prompt 组 → AgentLoop（standalone + hybrid replicas，LB）→ 轨迹写 TransferQueue（tag/value 分离）→ reward（流式或批量）→ trainer 按 mini-batch 采样训练 → 每 parameter_sync_step 经 checkpoint_engine 广播 standalone → 循环
- fully_async：Rollouter 逐样本产 → MessageQueue（Ray actor）→ Trainer 攒 require_batches×ppo_mini_batch_size 训练 → trigger_parameter_sync_step 次后 ParameterSynchronizer NCCL 广播 → staleness_threshold 控生产速度

### 2.8 版本漂移（v0.9.1 vs HEAD 22a8903，重要）

- **v0.9.1**：verl/experimental/{fully_async_policy, one_step_off_policy} 为**完整代码**（本报告 §2.6 锚点有效）
- **HEAD**：两目录**已移除**（experimental/ 只剩 agent_loop / reward_loop / separation / teacher_loop）；docs/advance/fully_async.md 变为 stub（11/10/2026 逐字：「This implementation has moved to verl-recipe… The recipes are pinned to verl v0.9.1 and use its V0 trainer. For mainline asynchronous training, see V1 async trainer」）——**与 inference W6 记录一致**（「fully_async/one_step_off 已迁 verl-recipe pinned v0.9.1」）。cluster 章若走读 fully_async 代码须 pin v0.9.1 或引 verl-recipe 仓
- HEAD 新增：checkpoint_engine/{sharded_nixl_checkpoint_engine.py, sharded_nixl_layout.py, vllm_weight_transfer.py} + docs/advance/sharded_nixl_weight_sync.md（RFC）
- HEAD 新增 experimental/separation/（SeparateRayPPOTrainer，资源分离场景，版权头含 ModelBest + Meituan；standalone critic TrainingWorker；reward colocate/standalone 可选）——完全分离 trainer 的新实验载体
- v1_async_trainer.md 基准数值 v0.9.1 与 HEAD 一致（22.79/14.72/14.10 h 表双版本核对）

### 2.9 K8S / 部署

- **无原生 KubeRay manifest / helm chart**（全仓 grep kuberay/RayJob/RayCluster/helm：docs 仅 multinode.rst + skypilot_examples.rst 提及 Kubernetes）
- docs/start/multinode.rst（07/29/2026，Xibin Wu / Yusheng Su）两选项：**手动 Ray 集群**（ray start --head --dashboard-host=0.0.0.0；worker ray start --address；`ray job submit --address="http://127.0.0.1:8265" --runtime-env=verl/trainer/runtime_env.yaml --no-wait -- python3 -m verl.trainer.main_ppo …`）；**SkyPilot on Kubernetes or clouds**（examples/tutorial/skypilot/{README.md, verl-ppo.yaml, verl-grpo.yaml}；`pip install "skypilot[kubernetes]"`；`sky launch -c verl-ppo …`；示例 2 节点 H100）
- **CI 一手证据**：.github/workflows/nightly_ascend_multinode.yml 用 **RayJob submitter**（SUBMITTER_URL: http://rayjob-submitter.ci-system.svc.cluster.local；「E2E Ascend RayJob multinode PPO」）——verl 官方 CI 跑在 K8S + KubeRay RayJob 上，但用户侧文档未提供 KubeRay 模板
- docker/：预构建镜像分层（v0.6.0+ 以 vllm/sglang release 镜像为 base；v0.7.0+ vllm 侧改 nvidia/cuda:12.9.1-devel-ubuntu22.04；应用层加 flash_attn/Megatron-LM/Apex/TransformerEngine/DeepEP）；Dockerfile.stable.{vllm,sglang,trtllm} + aws/ascend/rocm 变体
- Ray 依赖：requirements.txt `ray[default]`（**未 pin 版本**）

---

## 3. OpenRLHF（OpenRLHF/OpenRLHF）

### 3.0 repo 锚点

- 最新 release：**v0.12.0**（published 2026-11-27）；HEAD **83b31eca3a5cf17afb46263cb33d518f519cffb9**（2026-11-27「Update version.txt」）；version.txt = 0.12.0；stars 10189
- **docs 版本滞后**：openrlhf.readthedocs.io/en/latest 显示 **0.10.2**（页面 title 逐字），repo 已 v0.12.0——引用 docs 时须注明版本差；代码事实以 v0.12.0 tarball 为准（441751 bytes，完整）
- Ray pin：requirements.txt `ray[default]==2.59.0`；vLLM 推荐 0.34.0+（README L301/317）
- README 描述已改口径：「An Easy-to-use, Scalable and High-performance **Agentic RL** Framework based on Ray (PPO & DAPO & REINFORCE++ & VLM & TIS & vLLM & Ray & Async RL)」
- 论文归属见 §1.1（2405.11143 确属本框架，training refs 拥有条目）

### 3.1 架构：Ray + vLLM + DeepSpeed

来源：docs architecture.html（0.10.2）+ README + v0.12.0 代码。

- 分工（逐字）：Ray = distributed scheduler and controller；vLLM = 高吞吐生成（AutoTP + PP）；DeepSpeed ZeRO-3 = 内存高效训练（deepcompile / AutoTP / RingAttention 可选）；Transformers = 模型接口（原生 HF ckpt，无需转换）
- **两种放置模式**：**Distributed**（Actor/Reward/Reference/Critic + vLLM 引擎分置不同 GPU，pipeline，70B+）；**Hybrid Engine（官方推荐多数负载）**= 全部模型 + vLLM colocate 同卡，sleep mode 时分复用
- 「RLHF 训练 ~80% 墙钟时间在生成」（README L98 / architecture docs 逐字；training 8.5 §3 已引 OpenRLHF §3.2 profile，此处为同口径官方复述）
- **Hybrid Engine 时序**（hybrid_engine.html 逐字）：生成阶段 vLLM 醒（KV+权重占大头）、DeepSpeed 睡（offload/最小足迹）→ **NCCL 权重同步**（--vllm.sync_backend nccl）→ 训练阶段 vLLM 睡（--vllm.enable_sleep）、DeepSpeed 醒（--ds.enable_sleep）
- 触发旗标：`--train.colocate_all --vllm.enable_sleep --ds.enable_sleep`；细粒度：`--train.colocate_critic_reward` / `--train.colocate_actor_ref` / `--ref.offload` / `--reward.offload`
- 显存经验法则（官方表）：gpu_memory_utilization + 模型显存 < 1.0；8×A100 80GB：8B→0.6 / 13B→0.5 / 34B→0.4（考虑 distributed）/ **70B+→distributed mode**
- 启动形态：`ray start --head` + `ray job submit --address="http://127.0.0.1:8265" --runtime-env-json='{"working_dir": "/openrlhf"}' -- python3 -m openrlhf.cli.train_ppo_ray …`（与 verl 同一 Ray Job Submission 通道）

### 3.2 Ray 放置（file:line，v0.12.0）

- `openrlhf/trainer/ray/launcher.py` `PPORayActorGroup._initiate_actors` **L240**：world_size = num_nodes × num_gpus_per_node；bundles = `[{"GPU":1,"CPU":1}] × world_size`；**strategy="PACK"（L251，软约束）**——与 verl 的每节点 STRICT_PACK 形成对照；自定义资源标签（resources/num_resources_per_node）支持异构（docs multi-node：v100/h100 标签 + pg 指定 Reference 放 V100 节点）
- 分数 GPU：`num_gpus_per_actor=0.25`（colocate 时多角色共享一卡的 Ray 逻辑资源写法，docs multi-node 示例逐字）
- `ppo_actor.py` L158：`if args.train.colocate_all and not args.train.async_enable` → CUDA IPC 路径（§3.4）；**async 与 colocate_all 可共存但只 colocate DeepSpeed 模型，vLLM 保留自己的 GPU 组**（async_training.html 逐字；代码一致）

### 3.3 async pipeline 现状（v0.12.0）

- 版本线：0.8.0（2025/5）引入 `--train.async_enable` + async agent RLHF `--train.agent_func_path`（README News 逐字）；2026/9 FlashREINFORCE（critic-free 单 rollout 异步 RL，`--algo.advantage.estimator flash_reinforce`，vLLM logprobs 上 binary-KL trust region）
- 代码（`openrlhf/trainer/ppo_trainer_async.py`）：**GenerateSamplesActor（L38）+ TrainingActor（L168）两个 Ray actor，经 ray.util.queue.Queue（rollout_queue）衔接**；`--train.async_queue_size` 默认 1（bounded queue，越深吞吐越高 off-policy lag 越大）
- **VLLMLock（L20）= 跨 actor 互斥锁**，docstring 逐字：「Ensures generation and weight broadcast do not overlap on the same vLLM engines, so every sample in a batch is generated with consistent weights」——**async 默认仍保批内权重一致**；`--train.partial_rollout_enable` 才打破（pause in-flight → 换权重 → resume，单样本混新旧权重，换 off-policy 噪声）
- 兼容性硬约束：async_enable 与 vllm.enable_sleep **互斥（trainer assert）**；partial_rollout 需 async_enable；oversampling（vllm_generate_batch_size > rollout.batch_size）需 async
- off-policy 校正：`--algo.advantage.is_correction_enable --algo.advantage.is_correction_type icepop`（算法细节归 training 8.x）
- **experience buffer 放置**：`NaiveReplayBuffer`（trainer/ppo_utils/replay_buffer.py L17）在 actor trainer 进程内，**cpu_offload=True 默认**（append 即 experience.to_device(cpu)），limit≤0 = 无限；dynamic_batch_enable 时按 token 预算动态组批
- experience 编排（experience_maker.py make_experience L123）：driver 把 reward/actor/critic/ref forward 分发到各 Ray actor group；**colocate 感知串行化**——colocate_all/colocate_actor_ref 时 actor↔ref 同步条件串行；colocate_critic_reward 时 critic 等 reward 完成 + empty_cache 再发（L171-176）；advantage 在 driver 算

### 3.4 weight sync：v0.12.0 已迁 vLLM 上游 weight_transfer API（重要漂移）

**training 8.5 / inference 9.3 锚的 broadcast_to_vllm L409 手写 NCCL/IPC 双路径在 v0.12.0 已重构**：

- `ppo_actor.py` imports（L15-22）：`from vllm.distributed.weight_transfer import ParamMeta, RayVLLMWeightSyncClient, WeightSource, WeightTransferTrainerFactory` + ipc_engine.IPCTrainerInitInfo + nccl_engine.NCCLTrainerInitInfo
- `ActorWeights(WeightSource)` **L46**：全量 named tensors；metadata 与 iter_full 同源（「a disagreement hangs the transfer」注释）；**ZeRO-3/AutoTP gather 是 collective，全体 actor rank 步调一致迭代**（L60 注释逐字）
- `_init_vllm_weight_transfer` **L143** docstring 逐字：「Rank 0 is the only sender, the other ranks only take part in the ZeRO-3 / AutoTP gathers. Engines that share GPUs with the actor (hybrid engine) read the weights over CUDA IPC. Otherwise rank 0 forms an NCCL group with every vLLM worker, e.g. 3 engines with TP=4: [0, 1..12] |ds rank 0|engine-0|engine-1|engine-2|」
- 路径选择（L158-170）：colocate_all ∧ ¬async → **IPCTrainerInitInfo**（packed buffer = max(512 MiB, 最大 tensor)）；否则 **NCCLTrainerInitInfo**（master_address = rank0 节点 IP，**world_size = 1 + num_engines × tensor_parallel_size**，packed 512 MiB chunk——注释：vLLM 默认 1 GiB 在高 gpu_memory_utilization 下 headroom 太大）
- `broadcast_to_vllm` **L431**：rank0 先 reset_prefix_cache（若 enable_prefix_caching）→ `self._weight_transfer.send_weights()` → ray.get(cache_reset_refs) → barrier。**一次 send_weights 调用 = 一轮同步**（上游四阶段协议代驱动，§3.5）
- `vllm_engine.py`：update_weights **L120** / sleep **L135** / wake_up **L138**（inference W6 锚 L115/L136/L139 漂移；update_weight_cuda_ipc 独立函数已并入 weight_transfer API）
- 全 repo 仍无 sglang（v0.12.0 tarball grep 核实，沿 inference W6 口径）

**上游 API（vLLM 官方 docs，training/weight_updates/，200；旧 training/weight_transfer.html 301→此页）**：
- 两引擎对称：TrainerWeightTransferEngine（trainer 进程，WeightTransferTrainerFactory.trainer_init 构建，send_weights() 驱动）/ WeightTransferEngine（推理 worker）
- **四阶段协议**：init_weight_transfer_engine（一次性建通道）→ start_weight_update → update_weights（可多次，chunked）→ finish_weight_update
- 后端表（官方）：NCCL（broadcast，分离 GPU）/ IPC（CUDA IPC handles，colocate）/ sparse_nccl（checkpoint 坐标稀疏 patch）/ sparse_disk（共享存储）/ 另有 m2n / modelexpress / sharded_rdt / connex（nav 目录）；VLLM_RELOAD_MODE=auto/layerwise；Weight Checker SHA-256 跨 rank 校验
- **cluster 章口径**：OpenRLHF 与 verl（HEAD vllm_weight_transfer.py）正收敛到同一上游 weight-transfer 抽象；引擎内部机制归 inference（vllm-repo 条目已锚六引擎），cluster 只讲「rank0 单发送方 + NCCL 组跨全部 vLLM worker / colocate 走 IPC」的编排拓扑与 512 MiB chunk 的显存权衡

### 3.5 K8S / 部署

- **repo + docs 无 K8S/KubeRay/helm**（v0.12.0 全仓 grep 零命中）
- 官方多节点路径 = **SLURM**（docs multi-node.html 完整脚本：srun + pyxis `--container-image=nvcr.io/nvidia/pytorch:25.11-py3 --container-mounts`；node1 ray start --head，其余 --address；ray job submit；examples/scripts/train_ppo_ray_slurm.sh）+ 手动 Ray + NVIDIA Docker（可选）
- 异构放置 = Ray 自定义资源标签（§3.2）
- README 推荐 **Molt**（NVIDIA-NeMo/labs-molt，「lightweight, PyTorch/HuggingFace-native RL framework… fully asynchronous training」）为替代选项——landscape 信号（OpenRLHF 官方 README 背书 NVIDIA 新框架），cluster 章可一句注

---

## 4. AReaL（areal-project/AReaL，蚂蚁 + 清华 IIIS + HKUST）

### 4.0 repo 锚点

- **repo 迁移**：`inclusionAI/AReaL` → `areal-project/AReaL`（api.github.com 301 核实，2026-11-29）；README 论文链接与 bibtex 仍写 inclusionAI（历史口径）
- 最新 release：**v2.1.1**（published 2026-11-04）；tag = HEAD **2058d12c61d809f944501c1d437746d90bb3b674**（shallow clone 核实，commit 「chore: bump version to v2.1.1 (#1880)」2026-11-04）；pyproject version = 2.1.1；stars 5942
- homepage areal-ai.io；docs areal-project.github.io/AReaL（200）
- repo 描述已改：「The RL Bridge for LLM-based Agent Applications. Made Simple & Flexible.」——**2.x 定位从纯异步 RL 系统扩为 agent 应用 RL 桥**
- codeload tarball 两次截断（repo 大）→ shallow clone 通道成功（46 MB，~8 min）

### 4.1 论文架构（2505.24298v5，HTML 全文核实）——完全分离四组件

§4.1 System Overview（Figure 2，逐字译）：
1. **Interruptible Rollout Worker**：两类请求——generate（给 prompt 生成 response）与 **update_weights（中断所有在途生成、加载新版本参数）**；中断时**丢弃旧权重算的 KV cache、用新权重重算前缀**，随后继续解码未完成序列直到下次中断/终止；**轨迹由不同模型版本的 segment 拼成**（新算法挑战，§5 处理）
2. **Reward Service**：评 response 正确性；coding 任务 = 抽代码 + 跑单元测试
3. **Trainer Workers**：持续从 **replay buffer** 采样攒到 training batch size → PPO 更新 → **参数存 distributed storage**；**数据只用一次**（freshness）
4. **Rollout Controller**：桥接 rollout workers / reward service / model workers——读 dataset → 调 generate → response 送 reward service → 轨迹+reward 入 replay buffer → 模型更新后调 rollout worker 的 update_weight

§5.1 Staleness-Aware Training（逐字）：η = 每训练批最大允许 staleness；η=0 退化同步；**通过动态控制发往生成服务器的请求吞吐实现**：给定当前策略版本 i、已生成轨迹总数 N_r、训练批大小 B，提交新生成请求时强制 **⌊(N_r−1)/B⌋ ≤ i+η**（式 3）；rollout controller 跟踪 N_r 与 i（来自 parameter server），**拒绝违反约束的新生成请求**；优先取老轨迹组批。η 太小则超长轨迹拖慢生成吞吐（官方自认权衡）

§6 Implementation（逐字）：Python/PyTorch，**built upon ReaLHF**（2406.14088）；**SGLang v0.4.6 生成 + Megatron-Core v0.11.0 训练，SLURM 资源调度**；GPU 计算与 CPU 操作（rule-based reward 如字符串匹配/单元测试、TCP 数据传输）解耦到独立线程流水线化；asyncio 协程并发多请求；padding-free packing + 动态 microbatch 分配（Algorithm 1，固定内存约束下均衡 token）

§7.1 Experiment Setup（逐字）：R1-Distill-Qwen 1.5B–32B；**η=4（code）/ η=8（math）**；**H800 集群 64 节点×8 GPU，节点内 NVLink、节点间 RoCE 3.2 Tbps**；最小 16 节点 baseline pod，按模型规模比例扩，**32B 用 48 节点**；**推理:训练 = 75:25 固定卡数比**（早期实验优于 50:50，官方启发式）
§7.2：baselines = DeepScaleR（1.5B math）/ DeepCoder（14B code），均 verl 训练；7B/32B 用 AReaL 同步变体对照；**2.77× 端到端**（Table 1，AIME24 + LiveCodeBench，32K 生成长度）

### 4.2 当前 repo（v2.1.1）与论文的演进差

- **调度器三后端**：areal/infra/scheduler/{local.py, ray.py, slurm.py}——README quickstart `scheduler.type=local`（默认示例）/ `scheduler.type=ray`（Ray 集群）；论文时代 = SLURM。**cluster 章注意：AReaL 的 Ray 支持是 repo 现状，论文口径是 SLURM**
- **staleness 参数现名**：`rollout.max_head_offpolicyness`（docs/en/algorithms/async.md 逐字：>0 异步；=0 同步，「typically 2x slower」；典型 2–8；示例 4）；partial rollout = 单轨迹跨多策略版本分段（与论文 interruptible rollout 同机制）
- **decoupled PPO**：`actor.use_decoupled_loss=true` + `recompute_logprobs=true`（后者为前者必要条件）；官方注：与 SAPO 等新算法的异步效应「largely understudied」
- 训练后端：Megatron（ZeRO-1 DP + TP/SP/CP/PP/EP）/ PyTorch FSDP（FSDP2 + TP/SP/CP）/ **PyTorch Archon**（FSDP2 底 + TP/SP/CP/PP/EP）；推理后端 SGLang + vLLM（areal/v2/inference_service/{sglang,vllm}）
- **weight update 三模式**：`actor.weight_update_mode=disk`（v1+v2）/ `xccl`（需 actor._version=v1 + rollout._version=v1）/ **AWEX**（Qwen2/2.5 文本模型不支持，README L248-252 逐字限制表）
- AReaL-lite（2025-07-31 News）：轻量版，**代码少 80%**，原生全异步 agentic RL
- **AReaL 2.0（2026-07-01 News，v2.1.1 承载）= 微服务架构**：独立 training / inference / agent / weight-update 四服务（areal/v2/{training_service, inference_service, agent_service, weight_update}，各含 controller/gateway/router/data_proxy/guard/worker 同构组件）+ data_engineering；Hermes online RL loop（examples/hermes）+ 端到端 SWE RL（examples/swe）；技术报告 2607.01120（§1.2）
- **Agent Service 架构**（areal/v2/agent_service/README.md 逐字）：四个独立 HTTP 服务 REST 通信——**Gateway（公网入口，WebSocket + OpenResponses bridge POST /v1/responses + OpenAI chat-completions bridge POST /v1/chat/completions）→ Router（session-affine 路由，DataProxy 启动注册，新 session round-robin + 亲和保持）→ DataProxy（有状态 session 代理，与 Worker 1:1，管对话历史）→ Worker（无状态 agent 执行，AgentRunnable 协议，POST /run 单 turn）**
- 「black-box agent 应用换 base_url 即接入 RL」（README Highlights + OpenClaw 示例 2026/03/02）——**online RL / 生产 agent 持续学习**是 2.x 的编排新语义（weight_update gateway PairRegistry 管 trainer↔rollout 命名对）
- 其他：Ascend NPU 稳定支持（ascend 分支，2026/01/01）；KPop/IcePop token masking（2026/06/17）；Scaffoldings（TensorRT-LLM）集成（2026/04/23，agent 执行/reward/轨迹获取解耦）；AReaL-SEA 自进化数据合成（2601.22607）
- **论文 replay buffer 在当前 repo 无同名独立模块**（grep 无 ReplayBuffer 类；v2 走 data_service）——引用论文架构时注明版本口径（§9 不确定项）

---

## 5. Landscape 简查（各 ≤5 行）

### 5.1 slime（THUDM/slime，清华 / 智谱系）
- HEAD e3b669fd1919b12e9c30749cbb11becfd6a271ce；最新 tag v0.4.0（0b0c277d）；docs thudm.github.io/slime（200）；LMSYS blog 2025-07-09（200）
- 架构三模块：**training（Megatron）↔ Data Buffer ↔ rollout（SGLang + router）**；training 读 Data Buffer、训后同步参数到 rollout；rollout 产数据（含 reward/verifier 输出）写 Data Buffer；custom generate 函数包多轮/tool/沙箱
- **payload 传输默认 Ray object-store**；`--rollout-data-transport straw` 改用 straw（zhuzilin/straw）+ 共享 JuiceFS 存 prompt 任务/续跑/训练批，**Ray 只走控制消息与引用**——数据面/控制面分离的另一实现
- Ray 放置：slime/ray/placement_group.py；fully_async 示例；coding_agent_rl 用 sunabako 沙箱
- 生态（README 一手）：Dressage（Alibaba Accio，bwrap/E2B/K8S 沙箱）/ Miles（RadixArk）/ **vime（vLLM project 维护，slime 换 vLLM rollout + vllm-router）** / Relax（RedAI，Ray Serve + TransferQueue + DCS NCCL 广播权重同步）/ ART（AWS AgentCore）

### 5.2 ROLL（alibaba/ROLL）
- HEAD 601c24422668167398de317ab48019e50faaf6ec；最新 tag v0.4.0（581046ab）；docs alibaba.github.io/ROLL（200）
- **Ray 多角色分布式架构** + Megatron-Core / SGLang / vLLM；Strategy 抽象统一 backend，单机到千卡
- **AutoDeviceMapping**：每角色自定义 device mapping，**colocate 与 disaggregated 部署灵活管理**（README 逐字）；sample 级异步并行 rollout + 异步 reward + dynamic sampling；agentic 环境级异步 + 异步训练
- 论文：2506.06122（主）+ 2510.11345（ROLL Flash 异步篇）+ 2512.24873（Let It Flow，ALE 生态 / ROME / IPA）；TransferQueue RemoteBatch 集成（2026-06-18）
- 定位：agentic RL（游戏/多轮对话/tool use，GEM 环境对齐）+ RLVR + VLM；20+ RL 策略选项

### 5.3 NeMo-RL（NVIDIA）
- NVIDIA/NeMo-RL HEAD bcb7c90e871ce520988ca31662a28b3f1932b757（ls-remote）；最新 tag v0.8.0（5e012b45）；**仓重组已核实：NVIDIA-NeMo/RL HEAD = 同一 SHA bcb7c90e（ls-remote 2026-11-29），codeload 新路径 200——NVIDIA/NeMo-RL 与 NVIDIA-NeMo/RL 为同一仓（redirect），与 training refs nemo/megatron-bridge 条目 NeMo 重组口径一致；正文建议写 NVIDIA-NeMo/RL**
- **Ray 资源管理**；训练 backend 双轨：**Automodel**（PyTorch 原生 TP/SP/CP/EP/FSDP2）+ **Megatron-Bridge**（6D 并行）
- 生成：**vLLM + Megatron 原生推理（免权重转换）+ SGLang（分支）**；Async RL 支持；NeMo Gym agentic 训练；sequence packing
- 近期 News：Inkling 2 Small（同步 BF16 SGLang / 异步 MXFP8 vLLM）/ Muse Spark / MiniMax-M3.1-Flash / Nemotron 3.5 Super VL Day-0 支持
- 定位：NVIDIA 官方 post-training 栈，与 NeMo Gym / Automodel / Megatron-Bridge 生态绑定

### 5.4 SandboxFusion（bytedance/SandboxFusion）
- HEAD 469de0845cb7d665bc68044d541aa3aa28c5b30a；**无 tag**；docs bytedance.github.io/SandboxFusion（200）
- 定位（README 逐字）：「A secure sandbox for running and judging code generated by LLMs」；**Code Runner**（20+ 语言含 CUDA/GPU Python、Jupyter kernel）+ **Online Judge**（HumanEval/MBPP/CodeContests/MultiPL-E/CRUXEval/NaturalCodeBench/miniF2F 等）
- HTTP API：POST /run_code {code, language} → compile_result/run_result（stdout/stderr/return_code/execution_time）+ executor_pod_name 字段；镜像 volcengine/sandbox-fusion:server-20250609（+ 国内 mirror）；默认 bind 127.0.0.1:8080
- **隔离机制（docs reference/config 逐字）**：`runner.isolation: none | lite`——**lite = overlayfs + cgroups + namespace**（推荐 docker 内用，避免影响宿主机）；max_runner_concurrency 并发闸；cleanup_process（每请求后杀无关进程）；restore_bash（bash 二进制完整性校验恢复）
- RL 关联：**verl 树内官方客户端**（utils/reward_score/sandbox_fusion/，§2.7）；关联论文 FullStack Bench（2412.00535，README cite 块，未独立核实）；cluster「Agent Sandbox 隔离」scope 的一手锚点（lite 隔离 = 容器内再隔离，与 K8S Pod 级隔离分层）

### 5.5 补充 landscape（数据面 / 前身，供 spec 取舍）
- **TransferQueue（Ascend/TransferQueue）**：见 §2.7；verl V1 数据面 + ROLL/UniRL/Relax/Dressage/Meshy 采用；AsyncFlow 论文；Rust+Python 实现
- **ReaLHF（2406.14088）**：AReaL 前身，parameter reallocation 路线（训练/生成间重分配参数而非搬权重）；cluster 章可作「另一条 resharding 路线」一句注
- **MoonshotAI/checkpoint-engine**：verl fully_async NCCL 同步参考实现 + SGLang 外部 checkpoint engine（inference refs 已锚）；kimi_ckpt_engine 后端依赖 checkpoint-engine[p2p]≥0.4.0
- verl 文档自认借鉴：Magistral（2506.10910）/ StreamRL（2504.15930，disaggregated stream generation + 异构弹性）——未独立核实，若引用需 ⟨verify⟩

---

## 6. 横向对照：RL 数据管线编排（cluster 章表素材）

### 6.1 experience / replay buffer 放置

| 系统 | buffer 载体 | 位置 | 关键语义 |
|---|---|---|---|
| verl sync（v0） | DataProto batch | **driver（controller）进程内存** | 整批 dispatch/collect，无独立 buffer 组件 |
| verl V1 async | **TransferQueue**（tag→meta server，value→storage units） | 控制面在 controller；**数据面分布 Ray 节点 CPU DRAM**（SimpleStorage，可选 SSD offload / Yuanrong / MooncakeStore） | key {uid}_{session_id}_{index}；字段就绪才可消费；每任务独立消费历史；GRPO 组状态机 pending/running/finished/failure；evict k refill k |
| verl fully_async（v0） | **MessageQueue = Ray actor**（num_cpus=2, max_concurrency=20） | CPU-only actor，不占 GPU | 单样本粒度 put/get；满则丢；staleness 控生产 |
| OpenRLHF | **NaiveReplayBuffer**（actor trainer 进程内） | actor Ray actor，**cpu_offload=True 默认** | limit≤0 无限；append 即搬 CPU；dynamic_batch 按 token 组批 |
| AReaL（论文） | replay buffer + distributed storage（参数） | rollout controller 桥接 | **数据只用一次**；老轨迹优先；⌊(N_r−1)/B⌋≤i+η 准入 |
| slime | **Data Buffer** 模块 | Ray object-store 默认 / straw+JuiceFS 可选 | prompt 初始化 + custom data + rollout 方法统一接口；straw 模式 Ray 只走控制 |

### 6.2 reward model serving 拓扑

| 系统 | 模式 | 机制 |
|---|---|---|
| verl | **colocate（默认）/ standalone 双模** | colocate：RM 同池，全部 rollout 完后唤醒；standalone：enable_resource_pool 独立池，**逐样本流式 reward**；RewardLoopManager（single controller）+ 分布式 RewardWorker（reward.num_workers）；**reward router** 统一地址 LB 到多 RM server；DisRM HTTP classify / GenRM chat_complete；manager 四种 naive/dapo/limit/remote |
| OpenRLHF | Reward 独立 Ray actor group（distributed）或 colocate_critic_reward / colocate_all | make_experience 分发；colocate 时 critic 等 reward + empty_cache 串行；remote reward = --reward.remote_url 自定义函数 |
| AReaL | **Reward Service 独立组件**（论文四组件之一） | coding = 抽代码跑单元测试；CPU 操作与 GPU 解耦线程化；v2 agent_service 内 reward 经 Scaffoldings 解耦 |
| AReaL/verl 外部 | **SandboxFusion HTTP 服务** | /run_code；lite 隔离（overlayfs+cgroups+namespace）；verl 客户端 semaphore 限流 + 重试 |

### 6.3 weight sync 带宽账（官方披露数字汇总，模型大小 × 频率）

**下界公式**（training 8.5 §4 已交付，recap 不重推）：t_sync ≥ 2N_a/B；70B bf16：NVLink 域 600 GB/s ≈ 0.23 s，25 GB/s 链路 ≈ 5.6 s（HybridFlow §8.1 口径）。

| 来源（版本） | 模型 | 放置/硬件 | 后端 | 单次同步 | 频率语义 |
|---|---|---|---|---|---|
| verl ckpt-engine README（v0.9.1） | Qwen3-30B-A3B | 4×8 H100，CX-7 400Gbps IB，actor ws2→30 rollout | NCCL / NIXL | ~7 s（8.25 GB/s 有效） | 每同步轮 |
| 同上 | 同上 | 2×8 H100 同网络 | mooncake | 5.93 s（9.44 GB/s） | 每同步轮 |
| 同上 | 同上 | 2×16 910C supernode | HCCL / kimi | ~11 s / offload 7+update 3.5 s | 每同步轮 |
| verl fully_async 消融（v0.9.1） | 7B / 30B-A3B / 235B-A22B | H20，Megatron，4+4 / 16+16 / 64+64 rank | ckpt-engine on | **0.02 / 4.38 / 23.70 s**（off：0.12 / 15.76 / 58.57） | 每 trigger_parameter_sync_step 次本地更新 |
| verl one_step_off（v0.9.1） | 7B | 16 H20（4+12） | NCCL | **<300 ms**（大多数时候） | 每步（与生成重叠） |
| verl delta_weight_sync（v0.9.1） | 7B→235B | H100，V1 separate_async，SGLang | delta_sharded vs nccl | 3.9–4.9 vs 5.5–6.0（7B）… **11.4–14.9 vs 246–266（235B，~21×）** | 每步稳态 |
| verl sharded_nixl（**HEAD RFC**） | 235B / 30B | B300，400Gb/s RoCE，GPUDirect RDMA | sharded_nixl vs nixl/nccl | **6.35 vs 21.1/21.7（235B 16→16）**；6.36（32 GPU trainer，持平）；7.5 vs 9.3/9.4（30B） | 每步 |
| OpenRLHF | — | — | vLLM weight_transfer（NCCL/IPC） | **无官方时间数字**（docs 定性「low-latency」）；512 MiB chunk 设计披露 | 每训练步后 |
| AReaL 论文 | 1.5B–32B | H800 64 节点，RoCE 3.2Tbps | update_weights 中断式 | 论文未给同步时间表（系统消融在 interruptible generation / dynamic microbatch） | 每训练批后 |

**口径警告**：fully_async 消融（235B 23.70 s，64+64 rank，Megatron，H20）与 delta 表（235B nccl 246–266 s，8+2 节点 gen TP16，veomni，H100，offload on）与 sharded_nixl 表（235B nccl 21.7 s，B300 RoCE）**硬件/并行度/offload 配置均不同，不可横比**；chapter 若列表必须逐行带配置。delta 的 ~21× 与 sharded_nixl 的 ~3.4× 是不同基线（前者含 offload 的全量物化成本，后者纯传输）。

**编排层结论素材**：
- 单发送方（rank0 gather+broadcast）是 nccl/nixl 后端的共同瓶颈——trainer 扩卡不加速（sharded_nixl RFC 实测 16→32 GPU 持平 21 s）；两条破局路线 = **稀疏化（delta，payload 缩到 1–3%）** 与 **多发送方（sharded_nixl，每 rank 一侧写 + ownership 过滤）**
- colocate 下 IPC（同卡零拷贝）vs 分离下 NCCL 组（1 + num_engines×TP 个 rank）——OpenRLHF 路径选择条件（colocate_all ∧ ¬async）是编排开关决定传输机制的直接例证
- 弹性维度：nixl/mooncake ring 拓扑可动态调（elastic rollout / 容错 / 异构），nccl/hccl 需重建组（Low）——**后端选择 = 弹性需求 × 拓扑 × 硬件**，不只是带宽

---

## 7. RL 集群与 K8S 的关系

### 7.1 KubeRay（Ray 官方 docs，版本 2.60.1，2026-11-29 核实 200）

- KubeRay = K8S operator，**每个 Ray 节点 = 一个 Pod**（head Pod + worker Pods）；可选 autoscaling；支持异构节点（含 GPU）与同 K8S 集群多 Ray 版本多集群
- **四 CRD**（getting-started 逐字）：**RayCluster**（全生命周期：建/删/autoscaling/容错）；**RayJob**（自动建 RayCluster、就绪后提交 job、可配置 job 完成自动删集群）；**RayService**（RayCluster + Serve graph，零停机升级 + HA）；**RayCronJob**（cron 周期建 RayJob）
- 选型官方问答：升级不可停机→RayJob（每 job 换 Ray 版本/配置）；可停机→RayCluster（Ray 原生不支持滚动升级）；周期任务→RayCronJob；公有云成本→RayJob（用完即删）；在意建集群延迟→RayCluster（一次建多次用）
- **RayJob 结构**（rayjob-quick-start 逐字）：RayJob = RayCluster CR + **K8s Job（submitter 跑 `ray job submit`）**；rayClusterSpec（新建）或 clusterSelector（复用已有）；entrypoint / runtimeEnvYAML / jobId / entrypointNumCpus/NumGpus/Resources / backoffLimit（1.2.0+，每次 retry 新建 RayCluster）；**submissionMode：K8sJobMode（默认）/ HTTPMode / InteractiveMode（alpha）**
- **与 verl/OpenRLHF 的对接语义**：两框架的 `ray job submit --address http://…:8265 --runtime-env…` 工作流**正是 RayJob submitter 所包装的东西**；verl CI 已用 RayJob（§2.9）；用户侧模板缺失 = cluster 章可补的编排知识（RayJob CRD 包装 RL 训练 job 的映射：entrypoint = python3 -m verl.trainer.main_ppo …，runtimeEnvYAML = working_dir/pip，entrypointNumGpus = driver 资源）
- **Kueue gang scheduling**（examples/rayjob-kueue-gang-scheduling.html 逐字）：Kueue = K8S 原生 quota/准入/抢占管理；**原生支持 RayJob/RayCluster/RayService**；gang = 整组 Pod 资源齐备才启动；**Kueue suspend RayJob 直到集群/云容量可保证**，防止部分 provisioning 占而不用 GPU——对应 cluster「作业队列、抢占与弹性」scope；Ray placement group 的 gang 语义（§7.3）在 K8S 层由 Kueue 补齐（**两层 gang：Kueue 准入整集群资源 → Ray PG 原子预留 bundle**）

### 7.2 各框架 K8S 部署模式汇总

| 框架 | 官方 K8S 路径 | 官方非 K8S 路径 | 一手证据 |
|---|---|---|---|
| verl | **SkyPilot on K8S**（skypilot[kubernetes]，sky launch verl-ppo.yaml）；CI 用 KubeRay RayJob | 手动 Ray 集群 + ray job submit；docker 预构建镜像 | docs/start/multinode.rst（07/29/2026）+ examples/tutorial/skypilot/ + nightly_ascend_multinode.yml |
| OpenRLHF | **无**（repo/docs 零 K8S 命中） | SLURM（srun+pyxis 容器）+ 手动 Ray + NVIDIA Docker | docs multi-node.html + examples/scripts/train_ppo_ray_slurm.sh |
| AReaL | 无官方 K8S 文档；scheduler.type=ray 可跑在任意 Ray 集群（含 KubeRay 起的） | **scheduler.type=local / slurm**；论文 = SLURM | areal/infra/scheduler/{local,ray,slurm}.py + README quickstart |
| slime | 生态 Dressage 支持 K8S 沙箱；本体 Ray | Ray 集群 | README（Dressage 条目） |
| ROLL | Ray 多角色（K8S 承载未官方文档化） | Ray | README |
| NeMo-RL | Ray（NVIDIA 生态另有 K8S 部署线，未在本次核实范围） | Ray / SLURM（NeMo 惯例，待核） | README |

**cluster 章口径建议**：RL 框架普遍**只到 Ray 层**，K8S 承载经 KubeRay（RayCluster/RayJob）或 SkyPilot 间接完成；「RL 集群上 K8S」= 两层调度叠加（K8S/Kueue 管 Pod 准入与配额，Ray PG 管 bundle 原子预留与角色放置），框架自身不感知 K8S。SandboxFusion 的 executor_pod_name 字段暗示其内部有 K8S executor 模式但**无公开文档**（不确定项）。

### 7.3 Ray placement group 官方语义（docs.ray.io，Ray 2.60.1，200）

- PG = **跨节点原子预留资源组 = gang scheduling**；bundle = 资源集合，**必须单节点可容纳**；task/actor 经 PlacementGroupSchedulingStrategy 用预留资源
- 四策略：**STRICT_PACK**（全部 bundle 必须单节点，硬约束，不满足则建 PG 失败）/ **PACK**（best-effort 单节点，放不下散开，**默认**）/ SPREAD / STRICT_SPREAD
- 对照：verl 每节点 PG + STRICT_PACK（硬保节点内 locality，rank↔节点对齐）；OpenRLHF 整角色组一个 PG + PACK（软，允许跨节点散开）——**默认策略差异是放置语义对照的一手锚点**

---

## 8. 章节设计要点（供 cluster spec 取舍）

### 8.1 cluster 维度的增量（与已交付边界不重复）

1. **Ray 编排原语**：WorkerGroup/ResourcePool/ClassWithArgs 三件套 + @register dispatch/collect（verl single_controller）；对照 OpenRLHF PPORayActorGroup + ray.util.queue + 自定义资源标签。training 8.5 §6 已走读 hybrid 控制模型与文件地图——cluster 只讲 **Ray 资源语义层**（bundle/PG/分数 GPU/colocate 进程合并），不重推控制模型
2. **放置谱系**：verl 五档（sync colocate → colocate_async → separate_async±switch → one_step_off → fully_async）+ OpenRLHF 两档（distributed / hybrid engine）+ AReaL 完全分离 + ROLL AutoDeviceMapping + slime Data Buffer 三分。**一张「放置 × 同步 × 数据面」对照表**可作章脊
3. **weight sync 编排语义**：谁广播给谁（rank0 单发送方 vs 多 rank 一侧写）、何时（每步 / 每 parameter_sync_step / 触发式 / 可跳过）、走哪条（IPC vs NCCL 组 vs ring p2p vs 稀疏）、弹性（重建组 vs 动态 ring）。**硬件机制 recap gpu，resharding 下界 recap training 8.5 §4，引擎接收内部 recap inference 9.3**；cluster 增量 = 后端选择表 + 官方带宽账（§6.3）+ 单发送方瓶颈与两条破局路线
4. **数据面放置**：driver 内存（v0 sync）/ CPU Ray actor（MessageQueue）/ 分布式 CPU 存储 + 元数据分离（TransferQueue）/ actor 进程内 CPU offload（NaiveReplayBuffer）/ Ray object-store vs 共享文件系统（slime straw）。**控制面/数据面分离**是贯穿线（TransferQueue tag/value、slime straw、verl V1）
5. **reward serving 拓扑**：colocate 唤醒 vs standalone 流式 + router LB + 沙箱外部服务（SandboxFusion lite 隔离 = overlayfs+cgroups+namespace，接 cluster「Agent Sandbox 隔离」scope）
6. **rollout 服务编排**：AgentLoopManager wake/sleep 生命周期 + LLMServerClient least-request + sticky session + abort 重分（dynamic_schedule deactivate 顺序 remove→abort→sleep 是「先切路由再杀请求再释显存」的编排正确性边界，可与 inference 9.3 命题 4「KV 必失效」对照：引擎侧正确性 vs 编排侧顺序）
7. **K8S 承载**：KubeRay 四 CRD + RayJob submitter 语义 + Kueue 两层 gang + SkyPilot 路径 + SLURM 对照；框架不感知 K8S 的分层结论
8. **异步 staleness 的编排实现**（算法归 training 8.4/8.5）：AReaL 准入式（⌊(N_r−1)/B⌋≤i+η，controller 拒请求）vs verl V1 驱逐-回填式（threshold 8，drop/wait + refill k）vs fully_async 生产限速式（staleness_threshold）vs OpenRLHF 队列深度式（async_queue_size）+ VLLMLock 批内一致——**四种 staleness 编排机制对照**是 cluster 独有的横切面

### 8.2 证据等级建议（按 STYLE_GUIDE §6 五档 + training/inference 口径细化：paper + official code = [A]）

| 锚点 | 建议等级 | 理由 |
|---|---|---|
| HybridFlow 2409.19256 + verl-project/verl | [A] | paper + repo 双核实；training/inference 已有条目，cluster 沿先例立自有条目锚编排侧或纯文字指引（spec 定） |
| OpenRLHF 2405.11143 + repo | 论文 [A] 级事实；**条目归属待 spec 裁定** | training 拥有 arXiv 条目；inference 先例 = 指针；cluster 建议 repo 条目（编排锚）+ 论文指针，或申请白名单直引 |
| AReaL 2505.24298 + areal-project/AReaL | [A] | 三维度均无此 ID，cluster 可新立；论文 HTML + repo v2.1.1 双核实 |
| AsyncFlow 2507.01663 + Ascend/TransferQueue | [A] | paper + repo；verl V1 数据面一手 |
| AReaL 2.0 报告 2607.01120 | [A]（若深引）/ 教学参照（若一句注） | 标题作者 abs 核实；立场文 + 系统报告性质，微服务架构事实以 repo v2 代码为准 |
| ROLL 2506.06122 / ROLL Flash 2510.11345 | 教学参照（landscape）；若深引 [A] 需全文核实 | 仅 abs 标题核实 + README；未做全文/repo 深核 |
| ReaLHF 2406.14088 | [B] 候选（若引）| 标题经 AReaL 论文 reference 逐字；未独立 arXiv 核实、未走读 repo |
| slime / NeMo-RL / SandboxFusion repo | 教学参照 | 无 paper 锚定（SandboxFusion 关联 FullStack Bench 未独立核实）；官方 repo + docs 一手 |
| KubeRay / Ray PG / vLLM weight-updates / SkyPilot 官方 docs | [C]（官方披露·一手权威，沿 gpu nvidia-smi-docs 先例）或教学参照 | 非 paper；平台语义以官方 docs 为准；gpu spec 口径可参照 |
| verl readthedocs / OpenRLHF readthedocs | [C] 官方 docs（注意 OpenRLHF docs 0.10.2 滞后 repo v0.12.0） | 同上 |
| Magistral / StreamRL / FullStack Bench / Let It Flow | ⟨verify⟩ 暂不引 | 仅 repo 文档转引，未独立核实 |

### 8.3 关键数值清单（正文引用须带配置口径）

- HybridFlow：1.53–20.57×（论文摘要）；3D-HybridEngine 零冗余（training 8.5 已交付）
- verl V1：sync 22.79 h / colocate_async 14.72 h（−35.4%）/ separate_async 14.10 h（−38.1%），4 节点 Qwen3.5-35B-A3B；switch −10.3%（3×8 H100）；dynamic_schedule ~15.3%
- verl fully_async：2.35–2.67×（128 H20，7B）；ckpt-engine 0.02/4.38/23.70 s（7B/30B/235B）
- verl delta：>99% 字节不变；235B ~21×（11.4–14.9 vs 246–266 s）；sharded_nixl 235B 6.35 s（HEAD RFC）
- verl one_step_off：DAPO 32B rollout ~70%；+23%/+40%（16 H20）；NCCL <300 ms（7B）
- TransferQueue：verl 128×H100 多模态 +49.1%；Dressage 32 节点 master 数据面内存 −91%
- OpenRLHF：80% 生成时间；async_queue_size 默认 1；512 MiB chunk；NCCL world = 1 + engines×TP；70B+ 建议 distributed；gpu_mem_util 8B 0.6/13B 0.5/34B 0.4
- AReaL：2.77×；η=4 code/8 math；75:25 推理:训练；H800 64 节点 RoCE 3.2 Tbps；32B 48 节点；max_head_offpolicyness 典型 2–8，=0 同步 ~2× 慢；lite 代码 −80%
- SandboxFusion：lite = overlayfs+cgroups+namespace；默认 127.0.0.1:8080
- KubeRay：RayJob backoffLimit 默认 0（1.2.0+）；submissionMode 默认 K8sJobMode

### 8.4 走读锚点优先级建议（file:line 已核实，pin 版本）

- verl **v0.9.1**：single_controller/ray/base.py L113/L131/L146-148/L185/L192/L984；main_ppo_v0.py L68；trainer/ppo/v1/replay_buffer.py L64；experimental/fully_async_policy/message_queue.py L26；checkpoint_engine/README.md 后端表 + 基准表
- verl **HEAD 22a8903**（若讲 sharded_nixl / vllm_weight_transfer 桥）：checkpoint_engine/sharded_nixl_checkpoint_engine.py + docs/advance/sharded_nixl_weight_sync.md（RFC 性质须注明）
- OpenRLHF **v0.12.0**：trainer/ray/launcher.py L240/L251；trainer/ray/ppo_actor.py L46/L143/L158/L431；trainer/ray/vllm_engine.py L120/L135/L138；trainer/ppo_trainer_async.py L20/L38/L168；trainer/ppo_utils/replay_buffer.py L17；experience_maker.py L123
- AReaL **v2.1.1**：areal/infra/scheduler/{local,ray,slurm}.py；areal/v2/agent_service/README.md（四服务图）；docs/en/algorithms/async.md；论文 §4.1/§5.1/§6/§7.1（HTML 逐字）
- TransferQueue **HEAD 3727c648**：README 控制面/数据面节 + storage backends

---

## 9. 不确定项 / 开放问题（spec 阶段需裁定或补核）

1. **OpenRLHF arXiv 条目归属**：cluster 直引 2405.11143 还是走 training 8.5 §7 指针？inference 禁引是维度级纪律；cluster spec 需明确白名单（§1.1/§8.2）
2. ~~NeMo-RL redirect~~ **已销项**：NVIDIA-NeMo/RL ls-remote HEAD = bcb7c90e（与 NVIDIA/NeMo-RL 同 SHA）+ codeload 新路径 200，同一仓确认（§5.3）。**残留**：NeMo-RL 的 K8S/SLURM 部署文档未深查（landscape 深度所限）；GitHub API 限额（60/h）当日耗尽，release 日期等元数据未取（tag SHA 已经 ls-remote 核实）
3. **AReaL 论文 replay buffer 与 v2.1.1 代码的映射**：论文四组件之 replay buffer 在当前 repo 无同名模块（v2 走 data_service / rdataset _PrefetchBuffer）；论文架构（SGLang v0.4.6 + Megatron v0.11.0 + SLURM）与 repo 现状（多 backend + local/ray/slurm + 微服务）差距大——**cluster 章引论文架构须注明「论文口径（v5，2026-03）」，引现状须 pin v2.1.1**；interruptible rollout 在 v2 推理服务中的对应实现未逐行走读（agent/inference service 的 update_weights 路径待补核）
4. **sharded_nixl 是 HEAD RFC**（2026-11-12），未进 release；正文若引须标「RFC / main 分支」，不可当 v0.9.1 事实
5. **verl fully_async / one_step_off 代码位置双口径**：v0.9.1 在 verl/experimental/（完整），HEAD 已迁 verl-recipe（pinned v0.9.1，V0 trainer）；verl-recipe 仓本身未下载核实（submodule 空）——若 cluster 走读迁出后代码需补核 verl-recipe@main
6. **OpenRLHF docs 滞后**：readthedocs latest = 0.10.2，repo = v0.12.0；docs 中 async/hybrid 描述与 v0.12.0 代码一致性已抽查（colocate_all∧async 语义、sleep 互斥均一致），但 0.11/0.12 新增（FlashREINFORCE、Molt 推荐、weight_transfer 迁移）docs 未覆盖——**代码事实以 tarball 为准**
7. **weight sync 数字不可横比**（§6.3 口径警告）：三套 235B 数字（23.70 / 246–266 / 21.7→6.35 s）硬件/并行度/offload 各异；chapter 列表必须逐行带配置，禁止合并成「235B 同步 X 秒」式裸数字
8. **SandboxFusion K8S executor 模式**：API 响应有 executor_pod_name 字段，但公开 docs 无 K8S 部署页；lite 隔离文档明确，Pod 级 executor 编排未披露——若 cluster 沙箱章要讲 K8S 承载需另找一手（或标不确定）
9. **AReaL 2.0 微服务的部署编排细节**（服务发现/扩缩容/weight_update PairRegistry 的配对协议）仅走读 README + 模块结构，未深核 controller 代码；2607.01120 报告全文未读（仅 abs）——若 cluster 章以「微服务 RL」为卖点需补全文核实
10. **ROLL / slime / NeMo-RL 的 weight sync 与 buffer 细节**未深核（landscape ≤5 行深度所限）：slime 训后同步参数到 rollout 的具体后端（README 提及 SGLang checkpoint engine 参考 THUDM/slime，inference W6 已锚）、ROLL Flash 异步机制细节、NeMo-RL 的 Ray 放置原语——若 spec 要升格为对照锚点需二轮 research
11. **Magistral / StreamRL / FullStack Bench / Let It Flow（2512.24873）/ ReaLHF** 均未经独立 arXiv 核实（转引口径），引用前须 ⟨verify⟩ 销项
12. **verl readthedocs latest 与 v0.9.1 tarball 的文档差**：在线 latest 随 main 构建（含 sharded_nixl 页），tarball 文档 pin v0.9.1；本报告文档行号/数值除注明 HEAD 外均出自 v0.9.1 tarball，在线 URL 仅作可达性核实（§10）

---

## 10. 引用 URL 清单（全部 2026-11-29 核实可达）

### arXiv（API 或 abs/HTML）
| URL | 通道 | 状态 |
|---|---|---|
| https://export.arxiv.org/api/query?id_list=2409.19256,2405.11143,2505.24298 | API HTTPS 批量 | 200，三篇元数据逐字 |
| https://arxiv.org/abs/2505.24298 | abs | 200，摘要逐字 |
| https://arxiv.org/abs/2409.19256 | abs | 200，摘要逐字 |
| https://arxiv.org/html/2505.24298v5 | HTML 全文 | 200，§4.1/§5.1/§6/§7.1/§7.2 + ref[27] 逐字 |
| https://arxiv.org/abs/2507.01663 | abs（API 429 fallback） | 200，AsyncFlow 标题作者 |
| https://arxiv.org/abs/2607.01120 | abs（API 429 fallback） | 200，AReaL 2.0 报告标题作者 |
| https://arxiv.org/abs/2506.06122 | abs | 200，ROLL 标题 |
| https://arxiv.org/abs/2510.11345 | abs | 200，ROLL Flash 标题 |

### repo（api.github.com / codeload / git ls-remote；raw.githubusercontent.com 被挡）
| repo | 锚点 | 通道 |
|---|---|---|
| https://github.com/verl-project/verl | v0.9.1（tag 1876b06d）+ HEAD 22a8903ae6e661adc19ea9f8af2b9397eb5773c9 | API 301 自 volcengine/verl + ls-remote + codeload tarball ×2（v0.9.1 完整 2691560 B；main 完整） |
| https://github.com/OpenRLHF/OpenRLHF | v0.12.0 + HEAD 83b31eca3a5cf17afb46263cb33d518f519cffb9 | API + codeload tarball（441751 B 完整） |
| https://github.com/areal-project/AReaL | v2.1.1 = HEAD 2058d12c61d809f944501c1d437746d90bb3b674 | API 301 自 inclusionAI/AReaL + ls-remote + shallow clone（46 MB；codeload 两次截断） |
| https://github.com/THUDM/slime | HEAD e3b669fd1919b12e9c30749cbb11becfd6a271ce；tag v0.4.0（0b0c277d） | ls-remote + codeload tarball（6837501 B 完整） |
| https://github.com/alibaba/ROLL | HEAD 601c24422668167398de317ab48019e50faaf6ec；tag v0.4.0（581046ab） | ls-remote + codeload tarball（9456299 B，README 已提取，尾部 PDF 截断） |
| https://github.com/NVIDIA/NeMo-RL（= https://github.com/NVIDIA-NeMo/RL，同 HEAD） | HEAD bcb7c90e871ce520988ca31662a28b3f1932b757；tag v0.8.0（5e012b45） | ls-remote 双路径同 SHA + codeload tarball（8925217 B，README 已提取，尾部截断）+ codeload 新路径 HEAD 200 |
| https://github.com/bytedance/SandboxFusion | HEAD 469de0845cb7d665bc68044d541aa3aa28c5b30a；无 tag | ls-remote + codeload tarball（6834859 B，README/docs 已提取，数据集尾部截断） |
| https://github.com/Ascend/TransferQueue | HEAD 3727c648db0bc0cc21cd21f556c82d0d286a681e | ls-remote + codeload tarball（560101 B 完整） |

### 官方 docs（HTTP 200）
| URL | 内容 |
|---|---|
| https://verl.readthedocs.io/en/latest/ | 索引（latest 随 main） |
| https://verl.readthedocs.io/en/latest/hybrid_flow.html | 编程指南 |
| https://verl.readthedocs.io/en/latest/single_controller.html | single_controller 设计 |
| https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html | V1 异步 + 基准 |
| https://verl.readthedocs.io/en/latest/advance/fully_async.html | fully_async（在线 latest 已 stub 化，数值以 v0.9.1 tarball 为准） |
| https://verl.readthedocs.io/en/latest/advance/reward_loop.html | reward 拓扑 |
| https://verl.readthedocs.io/en/latest/advance/agent_loop.html | rollout 服务编排 |
| https://verl.readthedocs.io/en/latest/start/multinode.html | 部署（手动 Ray + SkyPilot） |
| https://openrlhf.readthedocs.io/en/latest/（architecture / async_training / hybrid_engine / multi-node .html） | **0.10.2**（滞后 repo v0.12.0） |
| https://areal-project.github.io/AReaL/ | AReaL docs 入口 |
| https://areal-ai.io/ | AReaL homepage |
| https://thudm.github.io/slime/ | slime docs |
| https://alibaba.github.io/ROLL/ | ROLL docs |
| https://bytedance.github.io/SandboxFusion/（docs/docs/get-started、docs/docs/reference/config） | 沙箱部署 + 隔离配置 |
| https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html | KubeRay 四 CRD（Ray 2.60.1） |
| https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html | RayJob 结构 |
| https://docs.ray.io/en/latest/cluster/kubernetes/examples/rayjob-kueue-gang-scheduling.html | Kueue gang |
| https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html | PG 四策略 |
| https://docs.vllm.ai/en/latest/training/weight_updates/ | vLLM 上游 weight transfer（training/weight_transfer.html 301→此页） |
| https://docs.skypilot.co/en/latest/ | SkyPilot |
| https://lmsys.org/blog/2025-07-09-slime/ | slime LMSYS blog |
| https://verl-project.github.io/ | verl 新 homepage |

### 本地已交付边界（只读核对）
- /Users/alanfok/ai-infra-primer/training/08-rl-math/05-llm-rl-systems.md（节标题 + 参考节）
- /Users/alanfok/ai-infra-primer/inference/09-production/03-rl-rollout-serving.md（节标题 + 总结表 + 参考节；任务清单中文件名 03-rl-rollout.md 实际为 03-rl-rollout-serving.md）
- /Users/alanfok/ai-infra-primer/training/references.md、inference/references.md、gpu/references.md（key 归属与等级先例）
- /Users/alanfok/ai-infra-primer/STYLE_GUIDE.md §6（五档定义）
- /Users/alanfok/ai-infra-primer/cluster/README.md（scope：K8S 调度 / 容器运行时 / Agent Sandbox 隔离 / 多租户 / 作业调度）

---

## 附：调查方法自检

- 每个引用 URL 当日核实可达（§10 状态列）；repo 全部记录 tag/HEAD（§2.0/§3.0/§4.0/§5）
- arXiv 三主篇 API 逐字（标题/全作者/日期）；关联篇 abs/HTML fallback；转引篇明确标未独立核实
- 代码锚点全部出自当日下载的 pin 版本 tarball/clone（非记忆、非在线缓存）；v0.9.1 与 HEAD 漂移逐条核对（§2.8）
- 未派 subagent；未 git commit；未修改任何已有文件；唯一产出 = 本文件
- 截断 tarball（ROLL/NeMo-RL/SandboxFusion 尾部）已提取所需 README/docs 部分，截断事实记录于 §10；不影响本报告引用内容（引用部分均在截断点前提取成功）