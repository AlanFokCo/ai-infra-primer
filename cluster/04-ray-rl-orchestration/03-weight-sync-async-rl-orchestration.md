# 4.3 Weight Sync 与异步 RL 编排（Weight Sync and Async RL Orchestration）

> 训练 worker 与 rollout worker 是不同的 Ray actor，新权重要跨进程、跨节点送过去——谁来建这个通信组、谁当发送方、一个 rollout worker 中途死了整组怎么办？本章回答四个问题：跨 Ray actor 的 NCCL group 由谁构建、rendezvous 走哪两层、广播拓扑为什么是单发送方瓶颈（bandwidth 下界回顾 training 8.5 §4 式 (2)，新讲 = 拓扑识别与多发送方破局）；weight sync 失败语义（NCCL 传输重试窗口 4.295 s × 7 ≈ 30.1 s，回顾 gpu 9.3 §6 式 (9)，新讲 = 检测→隔离→重建→重同步编排）；异步集群拓扑（AReaL interruptible generation + 2.0 四服务微服务）；版本管理 backpressure（ $Q = \bar{\Delta} \cdot b$）与 staleness 编排四机制对照 | 前置：4.1（KubeRay / placement group / Ray 最小回顾）、4.2（RL 集群组件拓扑 / colocate vs 分离）；training 8.5 §4/§5（resharding 下界 / staleness，回顾不重推）、inference 9.3 §5（threshold 8 drop/wait / partial rollout，回顾）、gpu 9.3 §6（RC 超时，回顾）、gpu 8.x（NCCL 集合，回顾）；下游 4.4（数据管线 / reward 服务）、9.3（RL 沙箱） | 锚点：AReaL（[Fu et al., 2025](../references.md)，arXiv:2505.24298，[A]）、areal-project/AReaL v2.1.1（[AReaL, repo](../references.md)，教学参照 + 官方实现）、OpenRLHF（[Hu et al., 2024](../references.md)，arXiv:2405.11143，[A]）、OpenRLHF/OpenRLHF v0.12.0（[OpenRLHF, repo](../references.md)，教学参照）、verl-project/verl v0.9.1（[verl, repo](../references.md)，教学参照）、verl 官方 docs（[verl, docs](../references.md)，[C] 官方规格披露·一手权威）、HybridFlow（[Sheng et al., 2024](../references.md)，arXiv:2409.19256，[A]）——版本 2026-11-29 一手核实

## 1. 训练侧回顾与集群编排：从「同步一次」到「编排一条边」

权重同步要多久、staleness 怎么校正，训练侧与引擎侧已经算清；集群编排层要回答的是另一组问题。先回顾已讲清的计算（不重推），再看本章讲什么。

| 前面已讲清 | 结论回顾 | 指引 |
| --- | --- | --- |
| 广播带宽下界 | $t_{\mathrm{sync}} \ge 2 N_a / \mathrm{BW}$；70B bf16：600 GB/s ≈ 0.23 s、25 GB/s ≈ 5.6 s | training 8.5 §4 式 (2) |
| 同步频率摊薄 | 每 $k$ 轮同步一次 → 同步成本 ÷ $k$、staleness 随 $k$ 涨 | training 8.5 练习 2(c) |
| resharding | 训练布局 $(t,p,d)$ ≠ 生成布局 $(t_g,p_g)$；micro-DP 组内 all-gather 零冗余 | training 8.5 §4 式 (3) |
| staleness 两来源 | 版本错位 + 引擎数值差；clip 区间外样本有效梯度下降；bypass / decoupled 校正 | training 8.5 §5 |
| staleness 阈值 | max_off_policy_threshold 默认 8 版本，strategy drop / wait | inference 9.3 §5 |
| partial rollout | abort 保留 tokens + logprobs → LB 续跑 → 新版本 + 前缀 KV 重建（≈ 284 ms vs 重采 ≈ 41 s） | inference 9.3 §5 |
| RC 传输超时 | $T_{\mathrm{timeout}} = 4.096\ \mu\mathrm{s} \times 2^{\mathrm{timeout}}$；NCCL_IB_TIMEOUT=20 → 4.295 s | gpu 9.3 §6 式 (9) |

集群编排层讲四件事：**谁建通信组**（跨 Ray actor 的 NCCL group 构建 / rendezvous / 广播拓扑，§2）；**失败怎么办**（rollout worker 中途死亡的检测→隔离→重建→重同步，§3）；**异步长什么样**（AReaL 完全解耦拓扑与 interruptible generation，§4）；**版本怎么管**（backpressure $Q = \bar{\Delta} \cdot b$ 与 staleness 编排四机制，§5–§6）。resharding 的通信量数学归 training 8.5 §4，引擎接收内部归 inference 9.3，NCCL 集合与 RDMA 硬件机制归 gpu 8.x/9.x——本章只讲这些机制**在集群上由谁发起、按什么顺序、失败如何收敛**。

**本章设定**：平台版本 verl v0.9.1（HEAD 22a8903 漂移单独注）/ OpenRLHF v0.12.0（docs 滞后 0.10.2，代码事实以 tarball 为准）/ AReaL v2.1.1（论文设定 2505.24298v5 单独注）。数值设定按 training 8.5 的 7B / 70B bf16 两档（权重字节 $2 N_a$）与 HybridFlow 测试床带宽两档（节点内 600 GB/s、节点间约 25 GB/s）；异步编排算例（版本速率 / 失败时间线）为教学构造值，逐处声明。

**符号区分**（本书符号约定 §4.3）： $n$ = rank/GPU 数（回顾 gpu/training，training $d \to n$ 翻译注）； $n_{\mathrm{GPU}}$ = fleet GPU 总数； $N_a$ = actor 参数量（按 training 8.5）； $M$ = 消息总字节、 $\alpha$ = 每消息延迟、 $\beta$ = 每字节时间（**通信语义， $\alpha$ 不是 inference 接受率**）； $B$ = batch（**training 8.5 式 (2) 的 $B$ 指带宽，本章译作 $\mathrm{BW}$；cluster 维度 $B$ 一律指 batch**）； $T$ = 序列长； $\mathrm{bytes}$ 一律写文字； $u_{\mathrm{GPU}}$ = GPU 利用率（下标写全；单字母 $u$ 在别处另有含义）； $G$ = goodput（**有效时间占比**，cluster 约定；**training 的 $G$ = GRPO 组大小，是另一个含义**——本章 GRPO 组大小写 $n_{\mathrm{grp}}$ 或文字，与 $G$ 区分）。本章局部符号： $i$ = 训练版本号； $\Delta$ = 单 batch 版本差（staleness）； $\bar{\Delta}$ = 平均 staleness（式 (2)，Little 定律的平均逗留）； $b$ = rollout 生产速率（batch/版本）； $c$ = trainer 消费速率（batch/版本）； $Q$ = 在途 + 排队 batch 数； $\eta$ = staleness 预算； $N_r$ = 累计已生成轨迹数（AReaL 论文原记号，与参数量 $N$ 无关，局部声明）。

## 2. 跨 Ray actor 的 NCCL group 构建编排

先回答一个更基本的问题：训练 worker 和 rollout worker 各是一个 Ray actor，可能在不同进程、不同节点——NCCL communicator 不是 Ray 自带的，谁来建、把谁拉进组？答案分三层：**Ray 放置层**决定哪些 actor 落在哪些节点（4.1/4.2 的 placement group / resource pool），**rendezvous 层**交换建组所需的地址与 rank 映射，**NCCL bootstrap 层**才真正初始化 communicator。rendezvous（会合）就是建组前各 rank 交换地址与 rank 映射、就「谁在组里、谁是 master」达成一致的过程（弹性训练的 rendezvous 见 3.2，此处是 NCCL 建组的会合，结构相同）。三层各司其职，缺任何一层都建不出跨 actor 的通信组。

### 2.1 谁在组里：world 组成与单发送方拓扑

OpenRLHF v0.12.0 把权重同步迁到 vLLM 上游 weight_transfer API，其 `_init_vllm_weight_transfer`（`openrlhf/trainer/ray/ppo_actor.py` L143）docstring 逐字钉死了拓扑：「Rank 0 is the only sender, the other ranks only take part in the ZeRO-3 / AutoTP gathers. Engines that share GPUs with the actor (hybrid engine) read the weights over CUDA IPC. Otherwise rank 0 forms an NCCL group with every vLLM worker, e.g. 3 engines with TP=4: [0, 1..12]」（[OpenRLHF, repo](../references.md)，教学参照，v0.12.0）。读这段：训练侧只有 rank 0 当发送方，其余训练 rank 只参与 ZeRO-3 / AutoTP 的 gather（把分片聚回 rank 0）；推理侧每个 vLLM worker 都进组。3 个引擎 × TP=4 → world size = $1 + 3 \times 4 = 13$。

```
OpenRLHF 分离部署 NCCL 广播组（world = 1 + engines × TP = 13）

  训练侧（DeepSpeed ZeRO-3）                 推理侧（vLLM 引擎组）
  ┌─────────────────────────┐               ┌──────────────────────────┐
  │ rank0 │ rank1 │ rank2 … │               │ engine0 │ engine1 │ engine2│
  │ 唯一  │ 只参与 gather    │               │ TP=4    │ TP=4    │ TP=4   │
  │ 发送方│ （聚回 rank0）   │               │ 4 worker│ 4 worker│ 4 worker│
  └───┬─────────────────────┘               └────┬────────┬────────┬─────┘
      │ ① ZeRO-3 gather：分片 → rank0 全量         │        │        │
      │ ② NCCL broadcast(src=0) ─────────────────►│────────►│────────►│
      │    world = 1 + 3×4 = 13 ranks             每个 vLLM worker 收全量
      └─ colocate ∧ ¬async 时改走 CUDA IPC（同卡零拷贝，不建跨节点 NCCL 组）
```

路径选择是编排开关直接决定传输机制的例证（L158）：`colocate_all ∧ ¬async` → CUDA IPC（packed buffer = max(512 MiB, 最大 tensor)）；否则 NCCL（master_address = rank0 节点 IP，world_size = $1 + n_{\mathrm{engine}} \times \mathrm{TP}$，512 MiB chunk——注释：vLLM 默认 1 GiB 在高 gpu_memory_utilization 下 headroom 太大）。`broadcast_to_vllm` 在 **L431**（旧锚 L409 属重构前版本）；v0.12.0 一次 `send_weights()` 调用 = 一轮同步，上游四阶段协议代驱动。

> **坑**：按旧锚 L409 读 v0.12.0 的 `broadcast_to_vllm`。触发条件：inference 9.3 §7 锚的是重构前版本（L409；training 8.5 §4 仅函数名锚无行号）；现象：L409 定位落空或读到已并入 weight_transfer API 的残段。规避：v0.12.0 以 L431 为准，手写 `_model_update_group.broadcast` / `_handle_cuda_ipc` 双路径已迁上游 `vllm.distributed.weight_transfer`（ParamMeta / RayVLLMWeightSyncClient / WeightSource / WeightTransferTrainerFactory）。

verl 侧的统一抽象是 `verl/checkpoint_engine/`（v0.9.1 六后端 naive / nccl / hccl / nixl / kimi / mooncake + delta），三 API：`send_weights`（流式发送 named tensors）/ `receive_weights`（流式接收 generator）/ `get_weights`（各推理实例从本地 cache 独立更新）（[verl, repo](../references.md)，教学参照）。nccl 后端的拓扑同样是 all_gather（训练侧聚回）+ broadcast（rank0 → 全部 rollout rank）——**单发送方是 nccl/nixl 后端的共同结构**，不是某一家实现的选择。

### 2.2 广播集群带宽：单发送方出口下界

路线：先把 training 8.5 式 (2) 的 $\mathrm{BW}$ 在单发送方拓扑下识别为 rank0 的出口带宽，再读出「训练侧扩卡不加速」的推论，最后给两条破局路线的官方实测。关键一步是认出广播的每个字节都必须从 rank0 的 NIC 出去——瓶颈在单点出口，不在组内 rank 数。

training 8.5 §4 式 (2) 给 $t_{\mathrm{sync}} \ge 2 N_a / \mathrm{BW}$（回顾，不重推）。单发送方拓扑下， $\mathrm{BW}$ 取 rank0 节点的有效出口带宽：70B bf16（ $2 N_a = 1.4 \times 10^{11}$ bytes）跨节点 25 GB/s → $t_{\mathrm{sync}} \ge 5.6$ s，与 training 8.5 §4 表同行同值。**推论**（单发送方扩卡不加速）：gather 把全量权重聚到 rank0 后，广播时间由 rank0 单点出口定，与训练侧 GPU 数无关——训练侧从 16 卡扩到 32 卡，gather 更快了，但广播出口没变，总同步时间不降。verl sharded_nixl RFC（HEAD 22a8903，2026-11-12，**RFC 非 release**）实测正是此结构：Qwen3-235B-A22B，B300 / 400 Gb/s RoCE / GPUDirect RDMA，trainer 16 GPU → nixl 21.1 s / nccl 21.7 s；trainer 32 GPU → nixl 19.8 s / nccl 21.5 s（**扩卡持平**）；sharded_nixl 6.35 s（[verl, repo](../references.md)，教学参照，HEAD RFC）。

两条破局路线，各破一个因子：

| 路线 | 破的因子 | 机制 | 官方实测（逐行带配置，不可横比） |
| --- | --- | --- | --- |
| 稀疏化 delta_sharded | payload $2 N_a$ → 1–3% | 每 rank 只 diff 自己的 FSDP shard（pinned-CPU 快照 bit-exact 整数视图），稀疏 gather (position,value) 到 rank0，bucket 化 broadcast；首同步 dense seed | 235B（H100，8+2 节点，gen TP16，veomni，offload on）：11.4–14.9 s vs nccl 246–266 s，~21× |
| 多发送方 sharded_nixl | 单点出口 → 全 rank 并行 | 每 trainer rank 把自己 shard 直接 NIXL 一侧 WRITE 进 rollout buffer；rollout 先报 RolloutLayout，engine 按 ownership 丢弃不需要的参数；无 trainer 侧 all-gather、无 trainer↔rollout NCCL 组 | 235B（B300，400 Gb/s RoCE，GDR，16→16）：6.35 s vs nixl 21.1 / nccl 21.7 s |

> **坑**：把三套 235B 数字横比成「235B 同步 X 秒」。触发条件：fully_async 消融 23.70 s（H20，64+64 rank，Megatron）、delta 表 246–266 s（H100，8+2 节点，offload on）、sharded_nixl 表 21.7 s（B300，RoCE）硬件 / 并行度 / offload 配置均不同；现象：得出错误的后端排名。规避：引用逐行带配置（上表已带）；delta 的 ~21× 基线含 offload 全量物化成本，sharded_nixl 的 ~3.4× 基线是纯传输，两者不可互推。

delta_sharded 的稀疏前提是 RL 更新稀疏：**>99% BF16 权重字节逐步不变**（dense 变化率 ~1–3%，235B MoE 早期 0.02–0.05%）（[verl, docs](../references.md)，[C]）。这解释了为什么稀疏化在 RL 权重同步上收益远大于一般 checkpoint——预训练每步全量更新，RL 每步只动一小撮。

### 2.3 后端选择 = 弹性 × 拓扑 × 硬件

verl checkpoint_engine README 的后端对照表（v0.9.1，逐字译）把弹性列单独列出——这是编排层选后端的第三维，不只是带宽：

| 后端 | 通信库 | 拓扑 | 弹性 | 官方定位 |
| --- | --- | --- | --- | --- |
| naive | torch.distributed | all_gather | NA | on-policy，actor/rollout colocated |
| nccl | NCCL | all_gather + broadcast | Low（重建 nccl group） | off-policy，disaggregated，固定集群 |
| hccl | HCCL | all_gather + broadcast | Low | 同上（Ascend） |
| nixl | NIXL | all_gather + ring p2p | **High（动态调 ring 拓扑）** | disaggregated + elastic rollout / 容错 / 异构 |
| kimi | MOONCAKE + NCCL/HCCL | p2p + broadcast | Low | disaggregated，每次存 ckpt |
| mooncake | Mooncake Transfer Engine | all_gather + ring p2p | High | disaggregated，固定集群 |

读表：**nccl/hccl 弹性 Low = 成员变化须重建组**（§3 的失败恢复要付重建成本）；**nixl/mooncake 弹性 High = ring 拓扑可动态调**（elastic rollout / rollout 容错 / 异构硬件）。所以后端选择不是「哪个带宽高」的单目标，而是弹性需求 × 拓扑 × 硬件的三目标——固定集群求带宽选 nccl，弹性 rollout 求容错选 nixl。rendezvous 的两层结构也由此定：Ray 放置层（verl 每节点一个 PG、STRICT_PACK、按 IP 排序，master_addr 取 bundle 0，4.2）先把 actor 钉到节点，NCCL bootstrap 层再在钉好的 rank 集合上建组；弹性后端把第二层做成可重协商，固定后端把第二层做成一次性。

## 3. Weight sync 失败语义：一个 rollout worker 中途死亡

广播进行到一半，一个 rollout worker 的进程没了——组里其余 rank 在算什么？答案是零：集合通信要求全部 rank 参与，缺一个，其余只能阻塞。失败语义的核心是**多久能发现、发现后怎么收敛**。

### 3.1 传输层检测下界：30.1 s 重试窗口

回顾 gpu 9.3 §6 式 (9)（不重推）：RC 可靠连接的超时按指数编码 $T_{\mathrm{timeout}} = 4.096\ \mu\mathrm{s} \times 2^{\mathrm{timeout}}$。NCCL 默认 `NCCL_IB_TIMEOUT` = 20（`net_ib/connect.cc` L26）→ $4.096 \times 2^{20}\ \mu\mathrm{s} = 4.295$ s；`NCCL_IB_RETRY_CNT` = 7（L32）→ 超时重传至多 7 次。编排层读法：**对端消失后，发送方要等完整个重试窗口才拿到传输层错误**，窗口长度

$$
t_{\mathrm{detect}} \ge 4.295 \times 7 \approx 30.1\ \mathrm{s} \qquad (1)
$$

代入： $4.294967 \times 7 = 30.065$ s ≈ 30.1 s。这 30.1 s 里整个同步组阻塞——trainer 推不了下一步，其余 rollout 收不到新权重。对照 gpu 9.3 设定：1 GB 消息正常传输 20 ms，一次超时等待 4.3 s 是它的 215 倍；7 次重试把秒级尾延迟放大到 30 s 级。**这就是失败检测的传输层下界**：想更快发现，不能靠调小 IB_TIMEOUT（过小误判拥塞丢包，gpu 9.3 坑注回顾），要靠应用层心跳 / 版本探针在传输层报错之前主动探测。

### 3.2 检测→隔离→重建→重同步时间线

路线：把失败恢复拆成四环，每环给平台时延，再求和得恢复总时间——关键一步是认出 nccl 后端弹性 Low 意味着第三环必须重建组（nixl 后端可省）。四环（教学构造值逐处声明，检测环锚式 (1)）：

| 环 | 动作 | 时延（教学设定） | 锚 |
| --- | --- | --- | --- |
| 检测 | 传输重试窗口耗尽报错，或应用层心跳先发现 | $t_{\mathrm{detect}} \ge 30.1$ s（传输下界） | 式 (1)，gpu 9.3 §6 |
| 隔离 | Ray GCS 标记 actor 死亡、释放 PG bundle、LB 摘除该 rollout | $t_{\mathrm{isolate}} = 2$ s（教学构造） | 4.1 GCS / 4.2 LB |
| 重建 | rendezvous 重新交换 rank 映射 + ncclCommInitRank 建组 | $t_{\mathrm{rebuild}} = 5$ s（教学构造） | nccl 弹性 Low（§2.3） |
| 重同步 | 对新组重新全量广播 | $t_{\mathrm{resync}} \ge 2 N_a / \mathrm{BW}$（70B@25 GB/s = 5.6 s） | training 8.5 式 (2) 回顾 |

恢复总时间 $R_{\mathrm{sync}} = t_{\mathrm{detect}} + t_{\mathrm{isolate}} + t_{\mathrm{rebuild}} + t_{\mathrm{resync}} \ge 30.1 + 2 + 5 + 5.6 = 42.7$ s（教学构造，检测环取下界）。读这个结果两条：其一，**检测环主导**（30.1 / 42.7 ≈ 70%），所以弹性 rollout 的第一优化是应用层快速探测，不是压缩重建时间；其二，nixl/mooncake 后端弹性 High，成员变化动态调 ring，可省重建环（ $t_{\mathrm{rebuild}}$ 趋零），但检测环仍在——后端选择改变的是第三环，不是第一环。

**命题 1**（单发送方单点故障）：单发送方广播拓扑下，rank0 死亡使整个同步组失效；多发送方拓扑（sharded_nixl）下，单个 trainer rank 死亡只影响其 shard 的接收方。**证明**（要点）：单发送方拓扑每个字节都经 rank0 出口（§2.2），rank0 不在则无字节可发，全组收不到任何权重；多发送方拓扑各 rank 独立 WRITE 自己的 shard，rank $j$ 死亡只缺 rank $j$ 持有的那部分参数，其余 shard 照常送达，接收方按 ownership 知道缺哪块。完整证明留作练习 3。边界反例：多发送方下若死的恰是持有某层全部 expert 的 rank，该层仍不可用——「只影响其 shard」的粒度是 shard 覆盖的参数集，不是「一定只坏一小块」。

> **坑**：把 weight sync 组与训练组当同一个 communicator。触发条件：trainer rank0 同时参与训练 all-reduce 组与权重广播组；现象：以为广播组失败不波及训练。规避：两个组是独立 communicator，广播组失败本身不拖垮训练组；但 rank0 是两组成员，rank0 进程死亡同时打击两组——单发送方拓扑把 rank0 做成跨组单点（命题 1）。

## 4. AReaL 异步集群拓扑：完全解耦与 interruptible generation

同步 RL 里 rollout 等训练、训练等 rollout；完全异步把两者解耦成独立推进的服务。AReaL 是这条路线的一手锚（[Fu et al., 2025](../references.md)，arXiv:2505.24298，[A]，论文设定 v5）。

### 4.1 论文四组件与 interruptible generation

论文 §4.1（Figure 2）的系统是四组件：**Interruptible Rollout Worker**（两类请求：generate 与 update_weights）、**Reward Service**（评 response 正确性，coding 任务抽代码跑单测）、**Trainer Workers**（持续从 replay buffer 采样攒够 batch 即更新，参数存 distributed storage，**数据只用一次**）、**Rollout Controller**（桥接三者：读 dataset → 调 generate → response 送 reward → 轨迹 + reward 入 buffer → 模型更新后调 rollout 的 update_weight）。

```
AReaL 完全异步四组件（论文 §4.1 口径，v5）

  dataset ──► Rollout Controller ──generate──► Interruptible Rollout Worker
                  │  ▲                              │ 持续生成，不等训练
                  │  └──轨迹+reward── Replay Buffer ◄┘
                  │                        │ 攒够 batch
                  │                        ▼
                  │                   Trainer Workers ──更新──► distributed storage
                  │                        │（数据只用一次）
                  └──update_weights───────►│ 中断在途生成
                                           ▼
                              丢旧权重 KV → 新权重重算前缀 → 继续解码
                              轨迹 = 跨版本 segment 拼接
```

interruptible generation 的机制（论文 §4.1 逐字译）：update_weights 请求**中断所有在途生成**、加载新版本参数；中断时**丢弃旧权重算的 KV cache、用新权重重算前缀**，随后继续解码未完成序列直到下次中断或终止；**轨迹由不同模型版本的 segment 拼成**。轨迹内版本混合的正确性后果（前缀旧版本 / 后缀新版本、采样分布非单一策略）已在 inference 9.3 §5 命题 2 讲清，回顾不重推；前缀重建比重采便宜（≈ 284 ms vs ≈ 41 s，约 144×）同章回顾。集群编排层要回答的是：**谁决定中断**（controller 在每次模型更新后）、**中断粒度**（全部在途，非选择性）、**恢复路由**（续跑请求重新入引擎，LB 按新版本分发）。

### 4.2 论文部署设定与 repo 现状的版本差

论文 §6/§7.1 的部署设定（逐字）：SGLang v0.4.6 生成 + Megatron-Core v0.11.0 训练，**SLURM 资源调度**；H800 集群 64 节点 × 8 GPU，节点内 NVLink、节点间 **RoCE 3.2 Tbps**；**推理:训练 = 75:25 固定卡数比**（早期实验优于 50:50，官方启发式）；η=4（code）/ η=8（math）；32B 用 48 节点；端到端 **2.77×** vs 同步（Table 1）。75:25 的结构理由可按 training 8.5 §1 的 80% profile（生成占 PPO 时间大头）读：rollout 是时间瓶颈，平衡流水线下卡数向 rollout 倾斜——但 75:25 本身是官方启发式值，非从 80% 精确推出，此处只作机制读法不作推导。

repo v2.1.1 与论文有三处版本差，引用须注设定（[AReaL, repo](../references.md)，教学参照）：

- **调度器三后端** `areal/infra/scheduler/{local,ray,slurm}.py`：论文时代 = SLURM，**Ray 支持是 repo 现状**（`scheduler.type=ray` 可跑在任意 Ray 集群含 KubeRay 起的）。写「AReaL 用 SLURM」是论文设定，写「AReaL 支持 Ray」是 repo 现状，两者别混。
- **staleness 参数现名** `rollout.max_head_offpolicyness`（docs/en/algorithms/async.md：>0 异步、=0 同步「typically 2x slower」、典型 2–8）——论文 η 的代码对应物。
- **weight update 三模式** `actor.weight_update_mode=disk / xccl / AWEX`（AWEX 对 Qwen2/2.5 文本模型不支持，README 限制表）。

### 4.3 AReaL 2.0：从单体 job 到四服务微服务

AReaL 2.0（v2.1.1 承载，技术报告 [Yan et al., 2026](../references.md)，arXiv:2607.01120）把单体异步系统拆成**四个独立服务**：training / inference / agent / weight_update（repo `areal/v2/{training_service,inference_service,agent_service,weight_update}`，各含 controller/gateway/router/data_proxy/guard/worker 这些结构相同的组件）。编排上看三条：

1. **独立部署 / 独立伸缩**：四服务各自是可独立扩缩的部署单元，不再是一个 Ray job 里的 actor 组——inference 服务可按 rollout 负载单独扩，training 服务按消费速率单独扩。
2. **版本配对**：weight_update gateway 的 PairRegistry 管 trainer↔rollout 的命名对——谁把哪个版本广播给谁，从「组内 rank0 → 全体」变成「服务间显式配对」。
3. **agent 服务接入**：agent_service 四 HTTP 服务 REST 通信——Gateway（公网入口，WebSocket + OpenResponses bridge）→ Router（session-affine 路由，新 session round-robin + 亲和保持）→ DataProxy（有状态 session 代理，与 Worker 1:1，管对话历史）→ Worker（无状态 agent 执行，POST /run 单 turn）。「black-box agent 应用换 base_url 即接入 RL」是 2.x 的编排新语义（online RL / 生产 agent 持续学习）。

> **提点**：微服务化把 §2 的「建一个 NCCL 组」问题升级成「服务发现 + 版本配对」问题——PairRegistry 就是跨服务的 rendezvous 层。单体 job 里 rank 映射由 PG 一次钉死，微服务里 trainer 与 rollout 各自伸缩，配对关系必须动态维护。

## 5. 版本管理与 backpressure： $Q = \bar{\Delta} \cdot b$

异步生产快于消费，多出来的轨迹去哪？背压（backpressure）就是下游消费跟不上上游生产时、向上游回传「减速」信号的机制——RL 里它落在版本管理上：轨迹积压 = staleness 涨，编排器必须决定拒生成、驱逐、还是限速。先给版本时钟下的队列计算，再给 staleness 编排四机制对照。

### 5.1 版本为时钟的 Little 定律

路线：把训练版本当时间单位，rollout 生产是到达、trainer 消费是离开，在途 batch 数由 Little 定律定——关键一步是认出 staleness 恰是 batch 在系统里的逗留时间（以版本计）。设 $b$ = 生产速率（batch/版本）、 $c$ = 消费速率（batch/版本）、 $\Delta$ = 一个 batch 从生成到消费的版本差（= staleness）、 $Q$ = 稳态在途 + 排队 batch 数。

**命题 2**（版本 backpressure 恒等式）：稳态下

$$
Q = \bar{\Delta} \cdot b \qquad (2)
$$

**证明**（路线：版本为时间单位的 Little 定律，三步）。第一步，以版本为时钟，batch 到达率 = $b$（每版本生产 $b$ 个 batch）。第二步，一个 batch 在版本 $i$ 生成、版本 $j$ 消费，逗留时间 = $j - i$ 个版本 = 其 staleness $\Delta$；平均逗留 = $\bar{\Delta}$。第三步，Little 定律 $L = \lambda W$ 代入：在途量 $Q$ = 到达率 $b$ × 平均逗留 $\bar{\Delta}$，即式 (2)。证毕。完整展开留作练习 2(a)。

代入教学构造值： $b = 1.25$ batch/版本（rollout 每版本产 1.25 个 batch）， $c = 1$（trainer 每版本消费 1 个 batch，版本定义即消费时钟）。无控制时队列每版本涨 $b - c = 0.25$ batch， $\bar{\Delta} = Q / b$ 随 $Q$ 无界涨——staleness 失控。式 (2) 的编排读法：**要压 staleness $\bar{\Delta}$，要么压 $Q$（准入 / 驱逐），要么压 $b$（限速）**；四机制（§5.3）正是分别动这两个量。

### 5.2 AReaL 准入式：直接 cap 住 $Q$

AReaL 论文 §5.1 式 (3) 的准入约束（[Fu et al., 2025](../references.md)，[A]）：给定当前策略版本 $i$、累计已生成轨迹数 $N_r$、训练批大小 $B$，提交新生成请求时强制

$$
\lfloor (N_r - 1) / B \rfloor \le i + \eta \qquad (3)
$$

**符号**： $\lfloor (N_r - 1)/B \rfloor$ = 第 $N_r$ 条轨迹所属的 batch 序号（0 起）； $i$ = 当前版本； $\eta$ = 每训练批最大允许 staleness（η=0 退化同步）。controller 跟踪 $N_r$ 与 $i$，**拒绝违反约束的新生成请求**，并优先取老轨迹组批。

读约束：batch 序号至多领先当前版本 $\eta$，所以生成至多超前 $\eta$ 个 batch。由 $N_r \le B(i + \eta + 1)$、trainer 已消费 $i B$，在途 batch 数

$$
Q \le (i + \eta + 1) - i = \eta + 1 \qquad (4)
$$

代入教学构造值（ $B = 64$、 $i = 10$、 $\eta = 4$）： $N_r \le 64 \times 15 = 960$，已消费 $640$，在途 $Q \le 5$ batch = 320 条轨迹。式 (2) 反读： $\bar{\Delta} = Q / b \le 5 / 1.25 = 4$ 版本 = $\eta$——**准入式把每条轨迹的 staleness 直接 cap 在 $\eta$**，代价是 rollout 被拒请求后空闲（§5.3 守恒）。字节计算（320 条轨迹占多少内存）归 4.4 §3。

### 5.3 staleness 编排四机制对照与守恒

四机制是 cluster 独有的横切面——同一 staleness 预算，四个框架在四个不同执行点强制：

| 机制 | 执行点 | 强制方式 | 损失形态 | 批内一致性 | 版本锚 |
| --- | --- | --- | --- | --- | --- |
| AReaL 准入 | controller 拒生成请求 | 式 (3) cap $Q \le \eta + 1$ | rollout 空闲（被拒） | 轨迹跨版本 segment（interruptible） | 论文 v5 / repo max_head_offpolicyness |
| verl V1 驱逐-回填 | replay buffer | threshold 8，drop（GRPO 整组丢）/ wait；evict k → refill k | 被驱逐轨迹的 rollout 算力浪费 | drop 整组保组内一致 | v0.9.1 V1 async |
| fully_async 限速 | 生产速率 | staleness_threshold（默认 0.1）控生产；MessageQueue 满则丢 | 满丢样本 | 单样本粒度 | v0.9.1（HEAD 迁 verl-recipe） |
| OpenRLHF 队列深度 | bounded queue | async_queue_size 默认 1，满则阻塞生产者 | 生产者阻塞（空闲） | **VLLMLock 保批内权重一致** | v0.12.0 |

verl V1 驱逐-回填的细节（[verl, docs](../references.md)，[C]）：staleness drop / DAPO 组过滤 / rollout failure 三因并集 → evict k 组 → refill_fn(k) 从 dataloader 取 k 新 prompt；wait 策略不驱逐只阻塞；threshold=null 完全关闭版本控制。OpenRLHF 的 VLLMLock（`ppo_trainer_async.py` L20）docstring 逐字：「Ensures generation and weight broadcast do not overlap on the same vLLM engines, so every sample in a batch is generated with consistent weights」——**async 默认仍保批内权重一致**，`--train.partial_rollout_enable` 才打破（pause in-flight → 换权重 → resume，单样本混新旧权重）。fully_async 的 MessageQueue 是 CPU-only Ray actor（`num_cpus=2, max_concurrency=20`），满则丢（L72「Queue full, dropped sample」）。

**命题 3**（backpressure 守恒）：当 $b > c$ 时，稳态有效产出占比 $G = c / b$，与强制机制无关；机制只改变损失出现在哪（空闲 vs 浪费）与版本差分布。**证明**（路线：流量守恒，两步）。第一步，trainer 是瓶颈，每版本消费 $c$ 个 batch，这是有效产出；rollout 每版本生产 $b$ 个。第二步，准入式把生产压到 $c$（空闲分数 $1 - c/b$），驱逐式让生产保持 $b$ 但丢弃 $b - c$（浪费分数 $(b-c)/b = 1 - c/b$）——两者有效产出都是 $c$，占比 $G = c/b$。证毕。代入 $b = 1.25$、 $c = 1$： $G = 0.8$，准入空闲 20% = 驱逐浪费 20%。

读这个结果三条。其一，**超额生产必须被空闲或浪费掉**，没有第三条路—— $G = \min(1, c/b)$ 是守恒上界，调机制不调 $b/c$ 改不了 $G$。其二，要提 $G$ 得提 $c$（训练更快）或降 $b$（rollout 更慢但更省），不是换 staleness 机制。其三，机制选择改变的是**损失形态与一致性**：准入 / 队列深度把损失变成空闲（GPU 可释放或借给别处，4.2 step switching），驱逐把损失变成已付算力的浪费；VLLMLock 保批内一致而 interruptible 允许轨迹内混版本。选型据此，不据「哪个吞吐高」（守恒下吞吐同）。

## 6. 抢占与恢复的编排顺序

异步 rollout 的抢占分两类：**主动抢占**（版本更新 / 资源切换，AReaL update_weights、verl step switching）与**被动失败**（§3）。两者的恢复都走「保留已生成部分 → 换权重 → 续跑」，但编排顺序有正确性边界。

verl dynamic_schedule 的 deactivate 顺序（docs/advance/dynamic_schedule.md L60-63 逐字）：**remove_replicas（先切路由）→ abort_replicas（in-flight 请求由 LB 重分给 standalone）→ sleep_replicas（释 KV + offload 权重）**。顺序不可换：先切路由防 retry 回路由到将死 replica，再 abort 让在途请求透明续跑，最后才释显存。activate 反向：add_replicas → resume_generation_replicas。这条「先切路由 → 再杀请求 → 再释显存」是编排侧正确性边界，与 inference 5.4 §6 命题 4（wake_up 后旧 KV 必失效）的引擎侧正确性边界对照——引擎管「KV 何时失效」，编排管「请求何时改道」，两层各司其职。

step switching（V1 separate_async，experimental）把 trainer 步末等样本的空闲窗借给 rollout：hybrid replicas 加入 standalone LB 帮生成，`switch_threshold_ratio=0.4` 默认，cost/benefit 门（switch_cost = 最近 3 次切换耗时滚动均值）；**不能与 rollout PD 分离同用**（L168 逐字）。weight sync 在此可跳过：先广播 standalone（必须），policy 判定下一步是否激活 hybrid，不激活则跳过对 hybrid 的第二次同步（省通信）。这是 §5 守恒的编排兑现——空闲窗（准入式损失的形态）被 switching 借去生成，把 $G$ 的空闲损失部分回收。

抢占成本回顾 inference 9.3 §5（不重推）：前缀重建一次 prefill ≈ 284 ms，丢弃重采 ≈ 41 s，重建便宜约 144×。编排层要权衡的是**抢占频率 × 重建成本 vs 尾部阻塞节省**：interruptible 每次版本更新都中断在途生成（频率 = 版本速率），付前缀重建；不中断则长轨迹独占资源拖住迭代（inference 9.3 命题 3 下界）。partial rollout 用 abort-续跑把迭代边界与序列完成解耦，正是用可控的重建成本换尾部阻塞的消除。

## 总结

本章的心智模型：权重同步在集群上是一条要编排的边——Ray 放置层钉住 actor、rendezvous 层交换 rank 映射、NCCL bootstrap 层建组，而单发送方拓扑让每个字节都从 rank0 的出口出去，训练侧扩卡不加速广播（235B 实测 trainer 16→32 GPU 同步时间持平）。破局有两条路，各破一个因子：delta 稀疏化把 payload 压到 1–3%（RL 每步 >99% 权重字节不变），sharded_nixl 多发送方把单点出口换成全 rank 并行 WRITE（同配置下 6.35 s 对 nccl 21.7 s）。失败语义由传输层下界主导：NCCL_IB_TIMEOUT=20 的重试窗口 4.295 s × 7 ≈ 30.1 s，恢复四环里检测占约 70%，所以弹性 rollout 的第一优化是应用层快速探测；后端弹性列决定的是重建环能不能省——nccl Low 须重建组、nixl High 动态调 ring。异步侧的版本管理有守恒律：以版本为时钟的 Little 定律给出在途量 Q = 平均 staleness × 生产速率 b，准入/驱逐/限速/队列深度四机制只改变损失形态（空闲还是浪费），有效产出占比 G = min(1, c/b) 与机制无关——b=1.25、c=1 时 G=0.8，要提 G 得动生产消费速率而非换机制。下表汇总本章论断与数值，供查阅。

| 论断 | 计算 / 证据 | 见 |
| --- | --- | --- |
| 跨 Ray actor NCCL group 三层构建：Ray 放置 → rendezvous → NCCL bootstrap；OpenRLHF rank0 单发送方，world = 1 + engines × TP | §2.1；ppo_actor.py L143 docstring（3 engines × TP4 = 13） | §2、练习 1 |
| 单发送方广播 BW = rank0 出口，训练扩卡不加速；破局 = 稀疏化（delta ~21×）/ 多发送方（sharded_nixl 6.35 s） | training 8.5 式 (2) 回顾 + sharded_nixl RFC 16→32 持平 | §2.2、练习 1 |
| 后端选择 = 弹性 × 拓扑 × 硬件；nccl Low（重建组）vs nixl High（动态 ring） | verl checkpoint_engine README 弹性列 | §2.3 |
| 失败检测传输下界 4.295 s × 7 ≈ 30.1 s；恢复四环检测主导（≈70%） | gpu 9.3 式 (9) 回顾；式 (1)；R_sync ≥ 42.7 s（教学） | §3、练习 3 |
| 单发送方 rank0 跨组单点；多发送方单 rank 死只影响其 shard | 命题 1 | §3.2、练习 3 |
| AReaL 四组件完全解耦 + interruptible generation（丢旧 KV 重算前缀，轨迹跨版本）；论文 SLURM/SGLang v0.4.6/Megatron v0.11.0/75:25/RoCE 3.2 Tbps/2.77× | 论文 §4.1/§6/§7.1；repo v2.1.1 三调度器 | §4 |
| AReaL 2.0 四服务微服务 + PairRegistry 版本配对 + agent_service 四 HTTP 服务 | repo areal/v2；报告 2607.01120 | §4.3 |
| 版本 backpressure Q = Δ̄·b（Little 版本单位）；AReaL 准入 cap Q ≤ η+1、staleness ≤ η | 命题 2、式 (2)(3)(4)；B=64/i=10/η=4 → N_r≤960/Q≤5 | §5、练习 2 |
| staleness 四机制（准入 / 驱逐-回填 / 限速 / 队列深度+VLLMLock）；守恒 G = min(1,c/b) 机制无关 | 命题 3；b=1.25/c=1 → G=0.8 | §5.3、练习 4 |
| 抢占顺序 remove→abort→sleep（先切路由再杀请求再释显存）；前缀重建 144× 回顾 | dynamic_schedule L60-63；inference 9.3 §5 | §6 |

## 练习

1.（计算 · [10]）广播下界与单发送方拓扑。(a) 用 training 8.5 式 (2) 回顾算 70B bf16 在 600 GB/s 与 25 GB/s 两档的每轮同步下界；(b) OpenRLHF 3 引擎 × TP=4 的 NCCL world size；(c) 先预测再答：rank0 NIC 25 GB/s，训练侧从 8 卡扩到 16 卡，广播下界变不变？为什么？校验：(a) 0.23 / 5.6 s（与 training 8.5 §4 表同行同值）；(b) 13；(c) 不变（单发送方出口 = rank0 NIC，§2.2 推论）。

2.（推导 · [20]）版本 backpressure。(a) **证明命题 2**（ $Q = \bar{\Delta} \cdot b$，版本为时间单位的 Little 定律，三步）；(b) AReaL 准入 $B = 64$、 $i = 10$、 $\eta = 4$，求 $N_r$ 上界与在途 batch 数；(c) $b = 1.25$、 $c = 1$，求 $G$ 与准入空闲分数 / 驱逐浪费分数，并用式 (2) 反读 $\bar{\Delta}$。校验：(b) $N_r \le 960$、 $Q \le 5$ batch = 320 轨迹（式 (4)）；(c) $G = 0.8$、空闲 = 浪费 = 20%、 $\bar{\Delta} \le 4$（命题 3）。

3.（推导 · [30]）失败传播与恢复。(a) **证明命题 1**（单发送方 rank0 单点 vs 多发送方单 rank 只影响其 shard），并给多发送方的边界反例；(b) 用 gpu 9.3 式 (9) 回顾算 NCCL_IB_TIMEOUT=20 / RETRY_CNT=7 的传输重试窗口；(c) 用 §3.2 四环（检测取式 (1) 下界，隔离 2 s / 重建 5 s 教学值，70B@25 GB/s 重同步）求 $R_{\mathrm{sync}}$ 下界，并指出哪环主导、nixl 后端能省哪环。校验：(b) $4.295 \times 7 = 30.1$ s；(c) $\ge 42.7$ s，检测环 ≈70%，nixl 省重建环（§2.3 弹性 High）。

4.（分析 · [40]）四机制选型。(a) 对长 CoT + GRPO + 弹性 rollout 负载，逐机制（AReaL 准入 / verl V1 驱逐-回填 / fully_async 限速 / OpenRLHF 队列深度+VLLMLock）列出损失形态、批内一致性、弹性支持；(b) 用命题 3 论证为什么换机制不提 $G$，要提 $G$ 该动哪个量；(c) 给一个选型判据（什么负载选准入、什么选驱逐、什么选队列深度），并指出每个假设的敏感性（提示：批内一致性需求来自 GRPO 组基线，弹性需求来自 rollout 容错，§2.3/§5.3）。校验：(a) 与 §5.3 对照表同设定；(b) $G = \min(1, c/b)$ 机制无关（命题 3）；(c) 判据须含「GRPO 整组一致 → drop 整组 / VLLMLock」「弹性 rollout → nixl + 准入或驱逐」。

## 参考

- [Fu et al., 2025](../references.md)：AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning，arXiv:2505.24298，[A]（key: areal）——四组件与 interruptible generation（§4.1）、staleness 准入式 (3)（§5.1）、部署设定 SGLang v0.4.6 / Megatron v0.11.0 / SLURM / H800 64 节点 RoCE 3.2 Tbps / 75:25 / η=4 code / 8 math / 2.77×（§6/§7）
- [AReaL, repo](../references.md)：areal-project/AReaL v2.1.1 = HEAD 2058d12c（key: areal-repo，教学参照 + 官方实现，org 漂 inclusionAI→areal-project）——三调度器 local/ray/slurm、max_head_offpolicyness、weight_update disk/xccl/AWEX、AReaL 2.0 四服务 training/inference/agent/weight_update（areal/v2/）、agent_service Gateway→Router→DataProxy→Worker、PairRegistry；技术报告 arXiv:2607.01120；论文 replay buffer 在 repo 无同名模块（v2 走 data_service），引论文架构注版本设定
- [Yan et al., 2026](../references.md)：AReaL 2.0 技术报告 Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents，arXiv:2607.01120，[A]（key: areal-2-report），2026-11-29 核实——training/inference/agent/weight_update 四独立微服务 + PairRegistry 版本配对 + agent_service Gateway→Router→DataProxy→Worker（§4.3 微服务编排；repo areal/v2/ 实证，承载 v2.1.1）
- [Hu et al., 2024](../references.md)：OpenRLHF，arXiv:2405.11143，[A]（key: openrlhf，cluster 独立注册直引）——Ray + vLLM + DeepSpeed 架构、生成 ~80% 墙钟时间
- [OpenRLHF, repo](../references.md)：OpenRLHF/OpenRLHF v0.12.0（key: openrlhf-repo，教学参照，docs 滞后 0.10.2）——ppo_actor.py L143 rank0 单发送方 docstring / L158 colocate∧¬async→IPC / L431 broadcast_to_vllm（旧锚 L409 漂移）/ NCCL world=1+engines×TP / 512 MiB chunk；ppo_trainer_async.py L20 VLLMLock / GenerateSamplesActor / TrainingActor / ray.util.queue（async_queue_size 默认 1）；NaiveReplayBuffer cpu_offload 默认；weight sync 迁 vLLM 上游 weight_transfer API
- [verl, repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo，教学参照）——checkpoint_engine 六后端 naive/nccl/hccl/nixl/kimi/mooncake + delta（README 弹性列 / 三 API send_weights/receive_weights/get_weights）；delta_sharded >99% 字节不变 / 235B ~21×；sharded_nixl HEAD RFC 235B 6.35 s / 16→32 持平；V1 max_off_policy_threshold=8 drop/wait / evict k refill k；fully_async MessageQueue CPU actor 满则丢 / staleness_threshold 0.1（HEAD 迁 verl-recipe pinned v0.9.1）；dynamic_schedule remove→abort→sleep / step switching
- [verl, docs](../references.md)：verl 官方 docs（key: verl-docs，[C] 官方规格披露·一手权威）——v1_async_trainer（threshold 8 / 驱逐-回填 / step switching switch_threshold_ratio 0.4 / 不能与 PD 分离同用）、dynamic_schedule（deactivate 顺序 L60-63）、delta_weight_sync（>99% 稀疏）、checkpoint_engine 后端表
- [Sheng et al., 2024](../references.md)：HybridFlow，arXiv:2409.19256，[A]（key: hybridflow）——3D-HybridEngine resharding（回顾 training 8.5 §4，本章不重推）；带宽测试床设定 600 / 25 GB/s
- 纯文字指引（不挂链接）：training 8.5 §4 式 (2)（广播下界）/ 式 (3)（micro-DP）/ 练习 2(c)（sync-cost÷k）/ §5（staleness 两来源与 clip）；inference 9.3 §5（threshold 8 drop/wait / partial rollout abort-retain-resume / 命题 2 轨迹版本混合 / 前缀重建 144×）；inference 5.4 §6 命题 4（KV 必失效，9.3 为回顾）；gpu 9.3 §6 式 (9)（RC 超时 4.096 μs × 2^timeout / NCCL_IB_TIMEOUT=20 / RETRY_CNT=7）；gpu 8.x（NCCL 集合）；4.1（KubeRay / PG / GCS）、4.2（组件拓扑 / colocate vs 分离 / step switching）、4.4（experience 字节计算）
