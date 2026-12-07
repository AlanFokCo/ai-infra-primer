# 3.2 弹性训练编排（Elastic Training Orchestration）

> 一块卡被抢占、一个节点被维护驱逐，训练作业一定要全停重来吗？本章回答五个问题：torch elastic 的 rendezvous / agent / scale 事件机制到底怎么工作（training 7.4 只给过一句定位）；成员变化后恢复训练的时间怎么分解、弹性比全重启省在哪一段（时间界命题）；K8S 上弹性的现成路径为什么是 v1 elasticPolicy 与 Ray Train 而**不是 Trainer v2**（torch.go:135 断层）；min/max 副本的配额、gang 准入、运行占用三个数各值多少卡（break-even 命题）；缩容时数据游标怎么保全 | 前置：3.1（Trainer 双轨 / JobSet failurePolicy / gang 注入）、2.1（gang 原子准入，本章用结论不重推）、2.2（配额与 cohort 借用）、training 7.4 §5/§6（续训语义与 elastic 一句，本章用结论不重推）；下游 3.3（checkpoint 编排与存储路径）、3.4（故障检测→编排动作）、5.2（serving 弹性对照） | 锚点：PyTorch elastic / torchrun 官方 docs 2.15（[PyTorch, elastic](../references.md)，[C] 官方规格披露·一手权威）、pytorch/pytorch v2.15.0（[PyTorch, repo](../references.md)，教学参照）、Kubeflow Trainer docs + v1.9.4/v2.4.0 repo（[Kubeflow, docs](../references.md)，[C]；[Kubeflow, repo](../references.md)，教学参照）、JobSet v0.13.1（[JobSet, repo](../references.md)，教学参照）、Ray Train docs 2.60.1（[Ray, docs](../references.md)，[C]）、Horovod v0.28.1 已归档（[Horovod, repo](../references.md)，教学参照，历史对照）、K8S HPA docs（[Kubernetes, HPA](../references.md)，[C]）——版本与 gate 状态 2026-11-29 一手核实

## 1. 一块卡被抢占，作业一定要全停吗

一块卡被抢占、一个节点被维护驱逐，作业一定要全停重来吗？training 7.4 §6 末尾给过一句弹性训练（elastic training）的定位：「PyTorch 的 elastic 配套（`torch.distributed.elastic` / torchrun 的 rendezvous 机制）支持 worker 增删不终止整个作业；它与 §3 的并行度无关格式组合才是完整闭环——成员变化后按新网格加载、全局游标不动，续训语义逐字成立。」

那句定位只有一行；rendezvous 怎么达成成员一致、agent 怎么监控 worker、scale 事件触发什么动作，本章逐层讲清。平台侧还要回答另一半：K8S 上谁来增删 Pod、按什么信号增删、增删的代价怎么算。

**本章的计算前提**：平台版本 PyTorch **2.15**（docs stable 实测重定向 2.15）/ Kubeflow Trainer v1.9.4 与 v2.4.0 / JobSet v0.13.1 / Ray **2.60.1** / Horovod v0.28.1（已归档），均 2026-11-29 核实。贯穿本章的例子是 8B 模型、bf16 + AdamW 的 PyTorch 数据并行作业，每节点 8 卡，节点数 $n_{\mathrm{node}} \in [1, 4]$，rank 数 $n = 8 n_{\mathrm{node}} \in [8, 32]$；对照 3.1 的 16 rank 即 $n_{\mathrm{node}} = 2$ 一档。池规模 $n_{\mathrm{GPU}} = 64$（8 节点）。

符号声明（本书符号约定 §4.3）： $n$ = rank/GPU 数； $n_{\mathrm{node}}$ 节点数； $n_{\mathrm{GPU}}$ 池/fleet GPU 总数； $\mathrm{MTBF}$ / $\delta$（单次存档 GPU 停顿）/ $R$（重启成本）/ $T^{\ast}$（最优存档间隔）与 training 7.4 章首声明一致，本章直接引用。

几个容易撞车的符号，先区分清楚：

- $G$ = goodput（**有效训练时间占比**；inference 的 $\mathcal{G}$ 指 per-GPU 吞吐，training 的 $G$ 指 GRPO 组大小，8.2 再区分）。
- $u_{\mathrm{GPU}}$ = GPU 利用率（有效计算占占用时间的比例，**不是分配率**；本章写带下标的形式，与裸 $u$ 区分）。
- $\tau_{\mathrm{ckpt}}$ = checkpoint 间隔（序列长仍用 $T$，两者不混）。
- $\lambda_{\mathrm{scale}}$ = 编排伸缩事件率（负载/抢占驱动，与硬件故障率 $p_{\mathrm{fail}}$ 不同源）。
- 配额记 $q_{\mathrm{quota}}$ 或写文字（裸 $q$ 在 inference 指 TTFT 预算，配额的 $q$ 带下标区分）。

先把「弹性」这个词说清楚。所谓弹性训练，是指**作业成员数可在运行中变化、且变化后训练语义仍精确续接**的能力。它不等于「自动扩缩容」——后者只是触发机制。弹性要成立，必须同时满足三件事：

1. 通信组能按新成员重建（rendezvous）。
2. checkpoint 能按新网格加载（resharding，training 7.4 §3 讲过）。
3. 数据游标在成员变化后仍保 exactly-once（training 7.4 §5 讲过）。

正例：4 节点作业被抢占 1 节点，剩 3 节点重新 rendezvous、按新网格读档、全局游标不动继续训。反例：把 Deployment 的 HPA 直接套在训练脚本上——Pod 数变了，但存活进程的 `WORLD_SIZE` 还是旧值，集合通信立刻挂死。这不是弹性，是配置错误。

## 2. torch elastic 机制：rendezvous、agent 与 worker 三层

成员数可变的作业，怎么让所有进程对「现在有谁、各自 rank 几」达成一致？固定拓扑作业靠调度器把 Pod 数定死、靠环境变量把 rank 写死；弹性作业没有这个前提，必须有一个**运行时的成员协商机制**。这就是 rendezvous。

所谓 rendezvous，是指把分布式同步原语与对等发现（peer discovery）合在一起的功能：参与者（节点）就同一份成员名单与各自角色达成一致，并对「何时可以开始/恢复训练」做出一致的集体决定（[PyTorch, elastic](../references.md)，[C] 官方规格披露·一手权威，rendezvous 页逐字）。官方给出五条关键性质，每条都对应一个编排约束：

| 性质 | 机制内容（docs 逐字摘要） | 编排含义 |
| --- | --- | --- |
| Barrier | 节点阻塞至 ≥ min 个节点加入；达 min 后还有一小段等待；**凑齐 max 立即完成**；overall timeout 不可重试 | 等待时间不对称（§4 计算）；timeout 是释放部分分配资源的 fail-safe |
| Exclusivity | 已完成 rendezvous 的组存在时，迟到节点只能声明 waiting，不能另起平行组 | 同一作业任意时刻只有一个有效成员组 |
| Consistency | 成员对名单与 rank 达成一致；**rank 不稳定**，下次 re-rendezvous 同一节点可能拿到不同 rank | 训练脚本禁硬编 rank（§3 坑） |
| Fault-tolerance | rendezvous 过程中节点崩溃/断网，自动与剩余健康节点 re-rendezvous | 协商期故障不终止作业 |
| Shared KV store | 完成后返回一个 `torch.distributed.Store`，仅组成员共享 | 控制面/数据面初始化信息的交换通道 |

三层执行结构如下（按 agent 页与 run 页的描述）：

```
job manager（K8S 控制器 / Ray / Slurm，平台层）
   │  增删节点、决定 gang 失败还是换节点（§3 failure modes）
   ▼
elastic agent（每节点一个进程，torchrun 即其入口）
   │  监控 local worker group；参与 rendezvous；worker 崩溃时重启
   │  节点离开/到达 → 通知全组 → 触发 re-rendezvous
   ▼
rendezvous backend（c10d TCPStore / etcd-v2 / etcd）
   │  成员名单 + rank 分配 + shared KV store
   ▼
local worker group（每节点 nproc-per-node 个训练进程）
      RANK / WORLD_SIZE / LOCAL_RANK / LOCAL_WORLD_SIZE 由 agent 注入
```

backend 三选一的现状要讲清（run 页逐字）：**c10d 是推荐档**，用 TCPStore，无第三方依赖；etcd-v2 与 etcd 都要求 etcd 服务器开启 v2 API（官方测试用 etcd v3.4.3）。官方对两者的措辞有明确差别：「For etcd-based rendezvous we recommend using etcd-v2 over etcd which is functionally equivalent, but uses a revised implementation. **etcd is in maintenance mode and will be removed in a future version.**」

所以在 PyTorch 2.15 里 etcd 档已标 **Legacy**，新部署不应选它。v1 elasticPolicy 的 `rdzvBackend` 枚举仍保留 `c10d` / `etcd` / `etcd-v2` 三值（`pytorch_types.go` L146-150）——这是 API 兼容性与推荐实践的落差，选型时以 docs 为准。

torchrun 的弹性 CLI 形态（run 页逐字示例）：`--nnodes=min:max` 声明区间、`--max-restarts` 声明 worker group 重启上限、`--rdzv-id` / `--rdzv-backend` / `--rdzv-endpoint` 声明协商组。固定拓扑则写 `--nnodes=N`（min = max）。

注入训练脚本的环境变量除 `RANK` / `WORLD_SIZE` / `LOCAL_RANK` / `LOCAL_WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT` 外，还有 `TORCHELASTIC_RESTART_COUNT`（已重启次数）、`TORCHELASTIC_MAX_RESTARTS`、`TORCHELASTIC_RUN_ID`。平台侧可以读这三个值做重启预算监控——与 3.1 §6 的 JobSet 预算计数器结构相同，只是一个在进程层、一个在对象层。

rendezvous 的超时参数有官方默认值，是 §4 时间计算的输入（rendezvous 页 `RendezvousTimeout` 逐字）：`join_timeout` 默认 **600 s**（整组协商的总超时）、`last_call_timeout` 默认 **30 s**（达 min 后的额外等待）、`close_timeout` 默认 30 s；keep-alive 心跳 `keep_alive_interval` 5 s、`keep_alive_max_attempt` 3 次，故心跳失效判定上界 $5 \times 3 = 15$ s。

## 3. scale 事件与 failure modes：成员变化到底触发什么

弹性作业的事件分两类——故障与伸缩。混用它们是编排错误的头号来源，因为两类事件触发的动作不同：故障走重启预算，伸缩走成员重组。官方 run 页 Failure Modes 与 Membership Changes 两节逐字如下。

**故障类**（成员数被动减少）：
- Worker failure：「For a training job with n workers, if k<=n workers fail all workers are stopped and restarted up to max_restarts.」——**任意数量 worker 失败都触发全组停止重启**，不是只补失败的那几个。
- Agent failure：agent 失败导致 local worker group 失败，「It is up to the job manager to fail the entire job (gang semantics) or attempt to replace the node.」——**平台层决定**整作业失败还是换节点，两种行为 agent 都支持。
- Node failure：同 agent failure。

**伸缩类**（成员数主动变化）：
- Node departure（scale-down）：agent 收到离开通知，**全部存量 worker 停止**，组成新 WorkerGroup，全部 worker 以**新 RANK 与新 WORLD_SIZE** 启动。
- Node arrival（scale-up）：新节点被接纳，**全部存量 worker 停止**，同样组新组、同样新 RANK/WORLD_SIZE。

> **坑**（弹性最常见的误解）：以为 scale-up 是「往现有组里加几个进程、其余不动」。触发条件：按微服务扩容的直觉理解弹性训练；现象：官方两节逐字都写「all existing workers are stopped」——**扩容与缩容一样，存量 worker 全停**。规避：把每次成员变化都当成一次「全组重启 + 重新协商 + 读档」来算成本（§4），而不是当成「只加几个进程」的局部操作。

这条全停语义直接决定了训练脚本的契约（train_script 页逐字）：「On failures or membership changes ALL surviving workers are killed immediately. Make sure to checkpoint your progress.」脚本必须按 `load_checkpoint → initialize → train → save_checkpoint` 组织，且满足三条硬约束：

1. **RANK 不稳定**：重启间同一节点可能拿到不同 rank 段，不能把 RANK 与 LOCAL_RANK 的关联写死。
2. **WORLD_SIZE 不可硬编**：弹性区间内它会变。
3. **LOCAL_WORLD_SIZE 也一样**：所有节点跑相同数量的本地 worker。

正例：脚本从环境变量读 `RANK` / `WORLD_SIZE`，每次启动先 load 再 train。反例：脚本里写 `if rank == 0: do_eval()` 且把 rank 0 当作固定节点——re-rendezvous 后 rank 0 可能落在另一台机器上，评测的本地状态（缓存、日志目录）全部错位。

平台层的分工由此清晰：**torch elastic 负责进程层的成员协商与重启，job manager 负责节点层的增删与 gang 决策**。K8S 上谁来当 job manager，就是 §5 的四条路径之争。

## 4. rendezvous 重建时间：弹性省在哪一段

成员变化后恢复训练要花多少时间？把恢复路径逐段拆开，才能看出弹性相对全重启究竟省了什么。路线：先写恢复时间的一般分解式，再按「是否新增 Pod」与「是否凑齐 max」两个开关代入三类事件，最后给出弹性的时间下界命题。

一次成员变化事件的恢复时间分解为

$$
R_{\mathrm{event}} = t_{\mathrm{stop}} + t_{\mathrm{rdzv}} + t_{\mathrm{pod}} + t_{\mathrm{load}} + t_{\mathrm{comm}} \qquad (1)
$$

**符号**： $t_{\mathrm{stop}}$ 存量 worker 全停与 agent 清理； $t_{\mathrm{rdzv}}$ re-rendezvous barrier 等待； $t_{\mathrm{pod}}$ **新增** Pod 的就绪时间（调度 + 镜像 + 容器启动；缩容与存量故障为 0）； $t_{\mathrm{load}}$ checkpoint 加载； $t_{\mathrm{comm}}$ 通信组（NCCL）重建与首次集合预热。其中加载段由存档字节数决定（ $B_{\mathrm{ckpt}} = 14N$ 来自 training 7.4 式 (1)，本章不重推）：

$$
t_{\mathrm{load}} = \frac{B_{\mathrm{ckpt}}}{\mathrm{BW}_{\mathrm{load}}} \qquad (2)
$$

代入本章例子： $N = 8 \times 10^{9}$， $B_{\mathrm{ckpt}} = 14 \times 8 \times 10^{9} = 1.12 \times 10^{11}$ bytes = 112 GB；取聚合读带宽 $`\mathrm{BW}_{\mathrm{load}} = 20`$ GB/s（**教学假设**，并行文件系统；存储路径逐跳分解与并发争用归 3.3），得 $t_{\mathrm{load}} = 112 / 20 = 5.6$ s。 $n = 16$ 时每卡分片 7 GB（DCP 按目标网格重规划读计划，training 7.4 §3 讲过，不重推）。

$t_{\mathrm{rdzv}}$ 的取值由 §2 的 Barrier 性质决定，这里有一个容易漏掉的**不对称**：凑齐 max 时 rendezvous 立即完成（ $t_{\mathrm{rdzv}} \approx 0$）；只达 min 而未凑齐 max 时，须等 `last_call_timeout`（默认 30 s）才关闭 barrier。所以「缩容到非 max 规模」比「扩容到 max」多付一段 barrier 等待。

其余各段取教学假设： $t_{\mathrm{stop}} = 5$ s、 $t_{\mathrm{comm}} = 8$ s、新 Pod 就绪 $t_{\mathrm{pod}} = t_{\mathrm{sched}} + t_{\mathrm{image}} + t_{\mathrm{start}} = 20 + 60 + 15 = 95$ s（镜像无缓存档；有缓存则 $t_{\mathrm{image}}$ 大幅下降，3.4 备机池讨论）。四类事件代入式 (1)：

| 事件 | $t_{\mathrm{stop}}$ | $t_{\mathrm{rdzv}}$ | $t_{\mathrm{pod}}$ | $t_{\mathrm{load}}$ | $t_{\mathrm{comm}}$ | $R_{\mathrm{event}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| 缩容 4→2 节点（min=1, max=4，未凑齐 max） | 5 | 30 | 0 | 5.6 | 8 | **48.6 s** |
| 扩容 2→4 节点（凑齐 max，立即） | 5 | ≈0 | 95 | 5.6 | 8 | **113.6 s** |
| 存量节点故障 4→3（弹性，不新增 Pod） | 5 | 30 | 0 | 5.6 | 8 | **48.6 s** |
| 同故障非弹性（固定 nnodes=4，整作业 Pod 全重建） | 5 | ≈0 | 95 | 5.6 | 8 | **113.6 s** |

**命题 1**（弹性恢复时间界）：对不新增 Pod 的成员变化事件，设非弹性全重启的新 Pod 就绪段为 $t_{\mathrm{pod}}$，rendezvous 额外等待上界为 $t_{\mathrm{lc}}$（`last_call_timeout`）。则

$$
R_{\mathrm{full}} - R_{\mathrm{elastic}} \ge t_{\mathrm{pod}} - t_{\mathrm{lc}} \qquad (3)
$$

**证明**（路线：两式相减消去公共段，再对 rendezvous 段取界；关键一步是「弹性不付 $t_{\mathrm{pod}}$、非弹性不付额外 barrier 等待」）：

1. 由式 (1)， $R_{\mathrm{full}} = t_{\mathrm{stop}} + t_{\mathrm{rdzv}}^{\mathrm{full}} + t_{\mathrm{pod}} + t_{\mathrm{load}} + t_{\mathrm{comm}}$， $R_{\mathrm{elastic}} = t_{\mathrm{stop}} + t_{\mathrm{rdzv}}^{\mathrm{el}} + 0 + t_{\mathrm{load}} + t_{\mathrm{comm}}$。
2. 相减得 $R_{\mathrm{full}} - R_{\mathrm{elastic}} = t_{\mathrm{pod}} + (t_{\mathrm{rdzv}}^{\mathrm{full}} - t_{\mathrm{rdzv}}^{\mathrm{el}})$。
3. 因为 $t_{\mathrm{rdzv}}^{\mathrm{full}} \ge 0$ 且 $t_{\mathrm{rdzv}}^{\mathrm{el}} \le t_{\mathrm{lc}}$，故差 $\ge t_{\mathrm{pod}} - t_{\mathrm{lc}}$。∎

代入： $t_{\mathrm{pod}} = 95$ s、 $t_{\mathrm{lc}} = 30$ s，得差 $\ge 65$ s；表中实际差恰为 $113.6 - 48.6 = 65$ s（非弹性凑齐 max 故 $t_{\mathrm{rdzv}}^{\mathrm{full}} \approx 0$，弹性未凑齐 max 故 $t_{\mathrm{rdzv}}^{\mathrm{el}} = 30$ s，界取等）。

**结论的边界要讲清**：弹性省的是「存量 Pod 不重建」这一段；扩容事件仍须为新节点付 $t_{\mathrm{pod}}$，此时弹性与全重启同量级（表中 113.6 s 对 113.6 s）。所以「弹性 = 零成本伸缩」是错的，弹性的收益集中在缩容与存量故障。

恢复时间之外还有**丢失工作**。成员变化等价一次中断，上次 checkpoint 以来的进度要重算；均匀故障位置假设下平均丢失 $\tau_{\mathrm{ckpt}} / 2$（即 training 7.4 式 (3) 的 $T/2$ 项，本章不重推）。于是事件率 $\lambda_{\mathrm{scale}}$ 下的浪费率与 goodput 为

$$
1 - G = \left( R_{\mathrm{event}} + \frac{\tau_{\mathrm{ckpt}}}{2} \right) \lambda_{\mathrm{scale}} \qquad (4)
$$

> **说明**： $\tau_{\mathrm{ckpt}}/2$ 是**墙钟进度**的平均丢失——均匀故障位置假设下上次存档以来已过时间的一半，不是 GPU·s。式 (4) 算的是时间占比，规模在分子分母同阶相消，故不显含 $n$。折成 GPU·s 时须声明取哪个规模，这就是**变规模吞吐比的计算约定**：严格的算法分两项——重算丢失工作按**变化前**规模计 $n_{\mathrm{before}} \cdot \tau_{\mathrm{ckpt}}/2$（那些 GPU·s 是在旧规模上烧掉的，换规模重算只是改变墙钟时长、不改变总 GPU·s），恢复期空转按**变化后**规模计 $n_{\mathrm{after}} \cdot R_{\mathrm{event}}$。§6 式 (6) 取单一代表规模 $n = 16$ 合并两项，是教学简化；规模变化大时须拆回两项——本章例子 4→2 节点档严格算得 $16 \times 48.6 + 32 \times 150 = 5577.6$ GPU·s，简化算法是 $16 \times 198.6 = 3177.6$ GPU·s， $k^{\ast}$ 相应从 13.6 收紧到 7.7 次/h。

代入教学假设 $\tau_{\mathrm{ckpt}} = 300$ s、 $\lambda_{\mathrm{scale}} = 1/3600$ s⁻¹（每小时 1 次编排事件；**这是负载/抢占驱动的事件率，不是硬件故障率**——32 卡作业的硬件 $\mathrm{MTBF}$ 按 training 7.4 练习 3 的规模律远大于 1 小时，两者不同源，不混用）：

- 弹性 $1-G = (48.6 + 150)/3600 = 5.52\text{％}$， $G = 94.48\text{％}$。
- 非弹性 $1-G = (113.6+150)/3600 = 7.32\text{％}$， $G = 92.68\text{％}$。
- 弹性比非弹性高 **1.81 个百分点**。

若缩容是**可预知**的（host maintenance 提前通知），编排侧先触发一次 checkpoint 再缩容，丢失工作从 $\tau_{\mathrm{ckpt}}/2 = 150$ s 降到近 0，浪费率只剩 $48.6/3600 = 1.35\text{％}$， $G = 98.65\text{％}$。这条「预知事件先存档」的规则，是弹性与 checkpoint 编排（3.3）的第一个联动点。

> **提点**：式 (4) 里 $R_{\mathrm{event}}$ 与 $\tau_{\mathrm{ckpt}}/2$ 是两项独立的成本——前者是「恢复动作占用的时间」，后者是「重算丢失进度的时间」。压 $R$ 靠免 Pod 重建（弹性）与备机池（3.4），压丢失工作靠缩短 $\tau_{\mathrm{ckpt}}$（training 7.4 式 (4) 的 $T^{\ast}$ 计算，3.3 给平台实例）。两个旋钮各管一项，不能互相替代。

## 5. K8S 弹性编排：四条路径与一个断层

节点层的增删由谁触发、按什么信号触发？torch elastic 只解决进程层，这一问是平台编排的问题。截至 2026-11-29，K8S 上有四条路径，其中一条是**断层**，选型时容易踩错。

**路径一：Trainer v1 elasticPolicy（现成的 CRD 弹性接口）**。v1.9.4 的 `ElasticPolicy` 字段（`pkg/apis/kubeflow.org/v1/pytorch_types.go` L98-137 逐字核实）：`minReplicas` / `maxReplicas`（夹逼副本数）、`rdzvBackend`（c10d/etcd/etcd-v2）、`rdzvHost` / `rdzvPort` / `rdzvId` / `rdzvConf`、`standalone`（单机 c10d TCPStore，端口 29400）、`maxRestarts`、`metrics`（`[]autoscalingv2.MetricSpec`）、`nProcPerNode`（**v1.7+ 废弃**，改用 `spec.nprocPerNode`）。三个机制细节决定它的行为：

1. **弹性区间怎么传给 torchrun**。控制器在 elasticPolicy 非空时把 `PET_NNODES` 注入为 **`min:max` 区间串**（`pkg/controller.v1/pytorch/elastic.go` L139-143 逐字：`fmt.Sprintf("%d:%d", *MinReplicas, *MaxReplicas)`），torchrun 据此走 `--nnodes=min:max` 弹性 rendezvous；非弹性时 `PET_NNODES` 是整数。
2. **HPA 怎么接**。`metrics` 非空时控制器创建 HPA（`hpa.go` L36 逐字：elasticPolicy 或 Metrics 为 nil 则不建），`scaleTargetRef` 指向 PyTorchJob 本身，min/maxReplicas 取自 elasticPolicy；PyTorchJob 的 scale 子资源 specpath 是 **`.spec.pytorchReplicaSpecs.Worker.replicas`**（`pytorch_types.go:53` kubebuilder 标记逐字）——所以 HPA 调的是 **Worker 副本数**，Master 固定。源码注释对 metrics 的约束逐字：「metrics used must decrease as the pod count is increased」，即指标须随副本数增加而下降（如 per-worker 负载），否则 HPA 会反向调节。
3. **弹性形态下 rank 由谁分配**。3.1 §3 的静态注入（`WORLD_SIZE = totalReplicas × nprocPerNode`、Master RANK=0）属于固定拓扑路径；弹性路径下 torchrun 每次 rendezvous 重新分配 RANK/WORLD_SIZE（§2 Consistency 性质，rank 不稳定），operator 注入的静态值不参与——所以弹性形态用 Worker 单角色 + elasticPolicy 声明，不靠 Master/Worker 的固定编号。

教学用弹性 PyTorchJob 片段（**教学用，非生产配置**；本章例子 $n_{\mathrm{node}} \in [1,4]$，Worker 单角色弹性形态）：

```yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: dp-elastic
spec:
  nprocPerNode: "8"
  elasticPolicy:
    minReplicas: 1                 # gang 准入下界（§6）
    maxReplicas: 4                 # 配额预留上界（§6）
    rdzvBackend: c10d              # 推荐档；etcd 已 Legacy（§2）
    maxRestarts: 100
    metrics:                       # 非空才创建 HPA；指标须随副本增而降
      - type: Resource
        resource:
          name: cpu
          target:
            type: Utilization
            targetAverageUtilization: 80
  pytorchReplicaSpecs:
    Worker:                        # scale 子资源指 Worker.replicas
      replicas: 2
      restartPolicy: OnFailure
      template:
        spec:
          containers:
            - name: pytorch
              image: pytorch/pytorch:2.15.0-cuda13.4-cudnn9-runtime
              resources:
                limits:
                  nvidia.com/gpu: "8"
```

**路径二：Trainer v2——尚不支持 PyTorch 弹性**。v2.4.0 的 torch 插件源码注释逐字（`pkg/runtime/framework/plugins/torch/torch.go:135`）：

```
// TODO (andreyvelich): Add support for PyTorch elastic when JobSet supports Elastic Jobs.
```

同一断层在 API 层还有一处（`pkg/apis/trainer/v1alpha1/trainjob_types.go:276`）：「TODO (andreyvelich): Do we want to support dynamic num of nodes in TrainJob for PyTorch elastic: `--nnodes=1:4` ?」现状是：v2 的 `trainer.numNodes` 是**固定整数**，Torch 插件注入的 `PET_NNODES` 等于该固定值，torchrun 走静态 rendezvous——**没有 min:max 区间，没有 elasticPolicy 对应物**。

底座侧的进展要如实说明，否则会把断层说成「JobSet 完全没有弹性」。JobSet v0.13.1 已有 **ElasticJobSet** feature gate（`pkg/features/features.go` L98，alpha，**默认关**），对应 KEP-463：允许 mutate 子 Job 的 `parallelism` / `completions` 做 Pod 级横向伸缩，对接 K8S Elastic Indexed Jobs（KEP-3715）；`replicas` 可变留作 future work。

KEP 的两条设计假设直接关系编排正确性（README 逐字摘要）：

- 子 Job 逐个 PATCH、**最终一致**（K8S 无多对象原子事务，控制器靠 level-triggered 调谐收敛）。
- **应用同步**——「The JobSet controller assumes that elastic workloads (like PyTorch Elastic) utilize internal rendezvous mechanisms to handle asynchronous scaling of worker groups」，即先扩的 Pod 须靠 rendezvous 等齐拓扑再开工。

KEP 的 Drawbacks 也逐字写明：「This feature is only useful if the application running inside the JobSet can handle its membership changing dynamically.」

> **坑**（v2 弹性断层，勿误植）：把 v1 elasticPolicy 的能力当成 v2 TrainJob 的能力写进选型方案。触发条件：读 v2 文档见「底层 JobSet」就推断弹性可用；现象：v2 torch 插件不注入区间 `PET_NNODES`，TrainJob 也没有 elasticPolicy 字段，写了不生效。规避：截至 2026-11-29，K8S 上 PyTorch 弹性的现成路径是 **v1 elasticPolicy 或 Ray Train**；v2 弹性须等 torch 插件接线 + JobSet ElasticJobSet 毕业（当前 alpha 默认关）。版本状态以一手核实日期为准，不凭记忆（§9 风险 1）。

**路径三：Ray Train elastic**。Ray 2.60.1 的接口是 `ScalingConfig(num_workers=(min, max))` + `FailureConfig(max_failures)`（[Ray, docs](../references.md)，[C]，elastic-training 页逐字）。三条行为规则：

1. 「Ray Train always requests max_workers ... starts when min_workers is available」——**按 max 请求、按 min 起训**。
2. 失败时「restarts with fewer workers ... attempts again to bring the worker group back up to max_workers」。
3. 健康时「the controller considers resizing every **60 seconds**」（`elastic_resize_monitor_interval_s` 默认 60，可调）。

K8S 承载经 KubeRay：workerGroupSpecs 的 `minReplicas` / `maxReplicas` 须与训练区间对齐，且集群须配 K8S 级 autoscaler（Cluster Autoscaler / Karpenter）才能为新 worker Pod 供节点；TPU 场景按整 slice 缩放（min/max 须为单 slice 主机数的倍数）。Ray Train 的弹性是**框架内建**的：resize 决策、worker 重启、rendezvous 都在 Ray 层闭环，K8S 只负责供 Pod——这与 v1「控制器注环境变量 + HPA 调副本」的分工不同。

> **坑**（Ray 弹性的默认值陷阱）：`FailureConfig.max_failures` 默认 **0**，即禁用失败重试。触发条件：只写 `num_workers=(min,max)` 就以为弹性容错已开；现象：第一次 worker 失败整个 run 直接退出，区间声明形同虚设。规避：弹性训练必须显式设 `max_failures`（正整数限次，−1 无限），官方 elastic-training 页把「You should also set max_failures」与区间声明并列为启用条件。

教学用 Ray Train 片段（**教学用，非优化实现**）：

```python
from ray.train import FailureConfig, RunConfig, ScalingConfig
scaling_config = ScalingConfig(
    num_workers=(1, 8),                    # min/max；按 max 请求、按 min 起训
    elastic_resize_monitor_interval_s=60.0,  # 默认 60 s 决策一次
)
run_config = RunConfig(failure_config=FailureConfig(max_failures=3))
```

**路径四：Horovod elastic（历史对照，不作前瞻推荐）**。`horovod/horovod` 已于 **2026-09-17 被 owner 归档（read-only）**，最新 release v0.28.1（[Horovod, repo](../references.md)，教学参照，已归档）。其弹性机制仍有对照价值：`horovodrun -np 8 --min-np 4 --max-np 12 --host-discovery-script discover_hosts.sh`；可用 slot 低于 min-np 时作业**暂停等待**，直到 `HOROVOD_ELASTIC_TIMEOUT`（默认 **600 s**）超时；失败主机进 blacklist、按 `--blacklist-cooldown-range` 指数退避冷却后重新放行；训练侧用 `hvd.elastic.run` 装饰器 + `State.commit()` 周期备份内存态，`HostsUpdatedInterrupt` / `HorovodInternalError` 触发回滚到最近 commit；依赖 Gloo。

与 torch elastic 的关键差别在状态放哪：Horovod 把状态备份放在**训练进程内存**（commit 粒度由用户定），torch elastic 把恢复交给 **checkpoint 文件**（粒度由 $\tau_{\mathrm{ckpt}}$ 定）。前者回滚快但受内存限，后者与分布式 checkpoint 生态（3.3）天然衔接。归档状态意味着它不再接收修复，新平台不应选它作弹性底座。

四条路径对比（版本状态 2026-11-29 核实）：

| 路径 | 弹性支持 | 成员协商 | 伸缩触发 | 状态恢复 | 现状 |
| --- | --- | --- | --- | --- | --- |
| Trainer v1 elasticPolicy | 支持（min:max） | torchrun c10d/etcd-v2 | HPA metrics（须随副本增而降） | checkpoint 文件 | v1.9.4 仍维护 |
| Trainer v2 TrainJob | **不支持** | 静态 PET_* | 无 | checkpoint 文件 | torch.go:135 TODO；JobSet ElasticJobSet alpha 默认关 |
| Ray Train | 支持（(min,max)） | Ray 内建 | resize 决策默认 60 s + KubeRay autoscaler | Ray Train checkpoint | ray-2.60.1 主线 |
| Horovod elastic | 支持（min-np/max-np） | Gloo + host discovery | host-discovery-script 轮询 | 内存 State.commit | **2026-09-17 归档 read-only** |

## 6. 最小/最大副本的资源占用：配额、准入与运行三段

弹性作业的副本数是一个区间——它到底占多少资源？这个问题有三个不同答案，把三个数混用是配额超卖与 gang 误配的根源。设作业 A 的节点区间为 $[a_{\min}, a_{\max}]$、每节点 $g$ 卡、当前实际 $a$ 节点，则三个数分别是：

- **配额预留**按 $a_{\max} g$：队列容量须容得下峰值，否则扩不上去。
- **gang 准入下界**按 $a_{\min} g$：凑齐 min 即可起训，2.1 的 all-or-nothing 在 min 档成立。
- **运行占用**按 $a g$：实际绑定的卡。

可借额度（配额预留减实际占用，可被 cohort 内其他作业借走，2.2 的借用机制本章不重推）为

$$
q_{\mathrm{lend}} = (a_{\max} - a) \cdot g \qquad (5)
$$

代入本章例子：池 $n_{\mathrm{GPU}} = 64$，A 区间 $[1, 4]$ 节点（8–32 卡）、B 固定 4 节点（32 卡）。配额上 A 按 max 预留 32 卡 + B 32 卡 = 64 卡，恰好等于池容量；gang 准入上 A 的 minMember 对应 1 节点 8 卡；运行态 A 当前 2 节点 16 卡、B 32 卡，合计占用 48 卡、空闲 16 卡，分配率 $48/64 = 0.75$。按式 (5)，A 的可借额度 $= (4-2) \times 8 = 16$ 卡——与池空闲量一致（因为 B 占满了自己的额度）。

**弹性在资源上的价值就是把「按 max 预留」换成「按实际占用」**：非弹性作业 A 须固定占 32 卡，即使它此刻只需要 8 卡。

这份价值可以算成利用率。设 A 的负载曲线为一半时间只需 $a_{\min}$（8 卡）、一半时间需 $a_{\max}$（32 卡），平均需求 $\bar{a} g = 20$ 卡。非弹性按 max 固定占 32 卡时， $u_{\mathrm{GPU}}(A) = 20/32 = 0.625$（有效计算占占用时间）；弹性即时跟随需求时占用等于需求， $u_{\mathrm{GPU}}(A) = 1$（这是理想即时跟随、无伸缩滞后的上界；滞后与事件成本由下面的 break-even 计入），平均释放 $32 - 20 = 12$ 卡给池。但伸缩不是免费的——每次事件要付 §4 的 $R_{\mathrm{event}}$ 与丢失工作。于是有一个 break-even。

**命题 2**（伸缩频率的 break-even）：设弹性平均释放 $\bar g_{\mathrm{rel}} = (a_{\max} - \bar{a}) g$ 卡（ $\bar{a}$ 为平均需求节点数），每次伸缩事件成本为 $n (R_{\mathrm{event}} + \tau_{\mathrm{ckpt}}/2)$ GPU·s（ $n$ 为事件时的 rank 数），事件率 $k$ 次/小时。在「释放的卡立即被其他作业用上」的满负荷池前提下，弹性净收益为正当且仅当

$$
k \lt k^{\ast} = \frac{3600 \cdot \bar g_{\mathrm{rel}}}{n \left( R_{\mathrm{event}} + \tau_{\mathrm{ckpt}} / 2 \right)} \qquad (6)
$$

**证明**（路线：把收益与成本都折成 GPU·h/h，解一次不等式；关键一步是成本按事件数线性、收益按平均释放卡数恒定）：

1. 收益 $= \bar g_{\mathrm{rel}}$ GPU·h/h（满负荷池前提）。
2. 成本 $= k \cdot n (R_{\mathrm{event}} + \tau_{\mathrm{ckpt}}/2) / 3600$ GPU·h/h。
3. 净收益为正当且仅当收益 $>$ 成本，两边乘 3600 再除以 $n(R_{\mathrm{event}} + \tau_{\mathrm{ckpt}}/2)$ 即得式 (6)。∎

代入： $\bar g_{\mathrm{rel}} = 12$ 卡、 $n = 16$、 $R_{\mathrm{event}} = 48.6$ s、 $\tau_{\mathrm{ckpt}}/2 = 150$ s，得 $k^{\ast} = 3600 \times 12 / (16 \times 198.6) = 13.6$ 次/h，即伸缩间隔须 $\ge 3600/13.6 \approx 264.8$ s（约 4.4 min）。

对照 Ray 的 resize 决策间隔默认 60 s：**若每次决策都触发伸缩**， $k = 60$ 次/h $\gg k^{\ast}$。每事件成本 16×198.6/3600 ≈ 0.8827 GPU·h（198.6 s = 48.6 s 恢复 + 150 s 丢失工作），60 次/h 的成本 $60 \times 0.8827 = 52.96$ GPU·h/h 远超收益 12 GPU·h/h，净亏 40.96 GPU·h/h。所以决策间隔不等于事件频率——平台必须用阈值/滞回（HPA 的 stabilizationWindow、Ray 的 resize 判据）把实际事件率压到 $k^{\ast}$ 以下，弹性才划算。

> **坑**（break-even 的适用边界）：式 (6) 的收益项假设「释放即被用」。触发条件：池本身空闲、没有别的作业排队；现象：释放 12 卡无人接手，收益为 0，而伸缩成本照付，弹性纯亏。规避：弹性收益只在**满负荷/有排队**的池里成立；空闲池里固定副本反而省心。这与 2.2 的 cohort 借用、7.3 的潮汐调度是同一件事的不同切面。

## 7. 缩容游标保全与弹性/gang/checkpoint 联动

缩容把 rank 数 $n$ 降下来，数据会不会被重复消费或跳过？答案取决于游标的粒度。这条语义 training 7.4 §5 已经讲过，本章只把它翻译成编排动作，不重推。

前面讲过的三条结论（training 7.4 §1/§5）：

1. dataloader 游标的正确粒度是**全局已消费样本数**（consumed samples），不是 per-rank 偏移——数据顺序是 (seed, consumed_samples) 的确定函数，续训按同一 seed 重建 sampler、按游标跳过已消费段，任何样本不重不漏。
2. **DP 度数变化时全局游标语义不变**（training 7.4 §3 的保存/加载网格解耦），per-rank 偏移则失效。
3. 优化器状态从 checkpoint 恢复即是「热」的，**免重新 warmup**；schedule 相位由全局 step 整数携带，存对全局 step 则 LR 相位自动正确。

翻译成编排侧的缩容规程，四步缺一不可：

```
预知缩容（host maintenance / HPA scale-down 决策）
  1. 触发一次 checkpoint（把丢失工作从 τ_ckpt/2 压到 ~0，§4 式(4)）
  2. 通知 agent 节点离开 → 全部存量 worker 停止（§3 全停语义）
  3. re-rendezvous 按新成员组分配新 RANK / WORLD_SIZE（§2 Barrier）
  4. 各 worker 按新网格 load checkpoint（DCP resharding，training 7.4 §3）
     全局游标不动 → exactly-once 续训；优化器热 → 免 warmup
```

第 4 步的「按新网格加载」在平台侧就是 3.3 的 checkpoint 编排系统要解决的问题（load-time resharding 让任意新并行配置免手工脚本，系统与存储路径归 3.3）。本章只说明接口依赖：**弹性缩容成立的前提是 checkpoint 格式并行度无关**。若格式是逐 rank 各存各的朴素形态，缩容后分片边界整体移动，读档直接失败——这时弹性在进程层能协商成功，在数据层却续不上，作业表现为「重启后 loss 跳变或数据重复」。

弹性与 gang 的联动有一个容易配错的点。2.1 §4 末尾讲过：minMember 小于总 Pod 数时允许部分准入，那是弹性语义。在弹性作业里，**gang 保的是 min 档准入**（凑齐 $a_{\min}$ 节点即起训），**rendezvous 保的是 min–max 区间内的成员一致**，两者分工不同层。

- 正例：v1 elasticPolicy minReplicas=1，PodGroup minMember 按 min 档声明，作业在只剩 1 节点时也能准入起训，随后 HPA 扩到 4 节点由 rendezvous 接纳。
- 反例：把 minMember 写成 max 档（4 节点），则缩容到 2 节点后若发生整组重启，gang 会要求凑齐 4 节点才准入——作业卡在 Pending，弹性退化成固定拓扑。

scale 事件本身**不触发重新 gang 准入**（存量 Pod 不删，只重启 worker 进程），这正是 §4 命题 1 里弹性免付 $t_{\mathrm{pod}}$ 的机制根源；只有扩容新增 Pod 时才走一次调度器准入。

弹性与 checkpoint 的联动除了「预知事件先存档」，还有频率耦合一条： $\tau_{\mathrm{ckpt}}$ 越短，式 (4) 的丢失工作项越小，但存档开销 $\delta / \tau_{\mathrm{ckpt}}$ 越大（training 7.4 式 (3) 的两项成本，最优间隔 $T^{\ast} = \sqrt{2 \delta \cdot \mathrm{MTBF}}$ 即 training 7.4 式 (4)，本章不重推）。弹性事件的频率 $\lambda_{\mathrm{scale}}$ 进的是「故障损失」那一侧的等效中断率——编排侧若把伸缩事件压到 $k^{\ast}$ 以下（§6），等价于降低有效中断率，从而允许更长的 $\tau_{\mathrm{ckpt}}$、更低的存档开销。两个旋钮的联合调优归 3.3 与 8.2，本章只讲耦合关系。

本章只讲弹性编排这一段，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| checkpoint 编排、存储路径与并发争用 | 3.3 |
| 故障检测、备机池与恢复总时间分解 | 3.4 |
| JobSet failurePolicy 与 gang 注入接口 | 3.1 |
| 配额、cohort 借用与抢占 | 2.2 |
| 潮汐调度与离线混部 | 7.3 |
| serving 侧弹性（HPA 1↔N）对照 | 5.2 |
| fleet goodput 聚合 | 8.2 |

## 总结

本章的心智模型：弹性训练是成员数可变而训练语义精确续接——rendezvous 重建通信组、checkpoint 按新网格 resharding、全局游标不动，三件事缺一不可；它不是「往组里加几个进程」，官方语义是扩容与缩容都全停存量 worker、以新 RANK 与新 WORLD_SIZE 重组。弹性的收益集中在免 Pod 重建这一段：恢复时间逐段分解后，不新增 Pod 的事件比全重启至少省 t_pod − t_lc = 95 − 30 = 65 s，而扩容仍要为新节点付就绪时间，与全重启同量级。资源侧三个数各管一段——配额按 max 预留、gang 准入按 min、运行占用按实际；伸缩是否划算有 break-even：算例 k* = 13.6 次/h，若像 Ray 默认 60 s 决策那样每次都触发伸缩，净亏 40.96 GPU·h/h，所以决策间隔不等于事件频率，须用阈值/滞回把实际事件率压到 k* 以下。平台路径要认版本：v1 elasticPolicy 与 Ray Train 是现成路径，Trainer v2 的 torch 插件尚不支持弹性（torch.go:135 TODO），Horovod 已归档只作历史对照。下表汇总本章论断与数值，供查阅。

| 论断 | 回指 |
| --- | --- |
| rendezvous/agent/scale 三层机制与平台侧节点增删代价 | §1 |
| 弹性 = 成员可变 + 语义精确续接，三前提：rendezvous / resharding / 全局游标；HPA 套训练脚本不是弹性 | §1 |
| rendezvous 五性质 Barrier/Exclusivity/Consistency/Fault-tolerance/Shared KV；rank 不稳定 | §2 表 |
| backend c10d 推荐；etcd-v2 可用；**etcd 标 Legacy maintenance mode 将移除**（PyTorch 2.15） | §2 |
| 超时默认 join 600 s / last_call 30 s / close 30 s；心跳 5 s × 3 → 失效判定上界 15 s | §2 |
| worker failure k≤n 全停重启至 max_restarts；agent/node failure 由 job manager 决定 gang 失败或换节点 | §3 |
| scale-up 与 scale-down **均全停存量 worker**、新 WorkerGroup、新 RANK/WORLD_SIZE | §3、坑注 |
| 脚本契约 load→initialize→train→save；禁硬编 RANK/WORLD_SIZE；LOCAL_WORLD_SIZE 同样约束 | §3 |
| $R_{\mathrm{event}} = t_{\mathrm{stop}} + t_{\mathrm{rdzv}} + t_{\mathrm{pod}} + t_{\mathrm{load}} + t_{\mathrm{comm}}$； $`t_{\mathrm{load}} = B_{\mathrm{ckpt}}/\mathrm{BW}_{\mathrm{load}}`$（14N 来自 training 7.4） | 式 (1)(2)、§4 |
| barrier 不对称：凑齐 max 立即完成，未凑齐等 last_call 30 s → 缩容比扩到 max 多付等待 | §4 表 |
| 弹性时间界 $R_{\mathrm{full}} - R_{\mathrm{elastic}} \ge t_{\mathrm{pod}} - t_{\mathrm{lc}}$；95−30=65 s；扩容不省（仍付 $t_{\mathrm{pod}}$） | 式 (3)、命题 1、练习 2 |
| 浪费率 $(R + \tau_{\mathrm{ckpt}}/2)\lambda_{\mathrm{scale}}$；弹性 G=94.48% vs 非弹性 92.68%；预知缩容先存档 G=98.65% | 式 (4)、§4、练习 1 |
| v1 elasticPolicy：min/maxReplicas + rdzvBackend + maxRestarts + metrics→HPA；PET_NNODES 注入 min:max；scale 指 Worker.replicas | §5 |
| **Trainer v2 尚不支持弹性**：torch.go:135 + trainjob_types.go:276 TODO；固定 numNodes + 静态 PET_* | §5、坑注 |
| JobSet ElasticJobSet alpha 默认关（KEP-463，parallelism/completions 可变，最终一致 + 应用同步假设） | §5 |
| Ray Train num_workers=(min,max)：按 max 请求按 min 起训；resize 默认 60 s；KubeRay + Cluster Autoscaler/Karpenter | §5 |
| Horovod v0.28.1 **2026-09-17 归档 read-only**；min-np/max-np + 600 s 超时 + 内存 State.commit；只历史对照 | §5 |
| 资源三个数：配额按 max、gang 准入按 min、占用按实际；可借额度 $(a_{\max}-a)g$ = 16 卡 | 式 (5)、§6 |
| 伸缩 break-even $k^{\ast} = 3600 \bar g_{\mathrm{rel}} / [n(R+\tau/2)]$ = 13.6 次/h（间隔 ≥ 4.4 min）；60 次/h 净亏 40.96 GPU·h/h | 式 (6)、命题 2、练习 3 |
| 缩容规程四步：先存档→全停→re-rendezvous→按新网格读档；全局游标不动、优化器热免 warmup（见 training 7.4 §5） | §7 |
| gang 保 min 档准入、rendezvous 保区间成员一致；scale 事件不触发重新 gang 准入（存量 Pod 不删） | §7 |

## 练习

1.（计算 · [10]）恢复时间与 goodput 计算。本章前提 $t_{\mathrm{stop}}=5$ s、 $t_{\mathrm{comm}}=8$ s、 $t_{\mathrm{pod}}=95$ s、 $t_{\mathrm{lc}}=30$ s、 $B_{\mathrm{ckpt}}=112$ GB、 $`\mathrm{BW}_{\mathrm{load}}=20`$ GB/s、 $\tau_{\mathrm{ckpt}}=300$ s、 $\lambda_{\mathrm{scale}}=1/3600$ s⁻¹。(a) 按式 (2) 算 $t_{\mathrm{load}}$；(b) 按式 (1) 算缩容 4→2（未凑齐 max）与扩容 2→4（凑齐 max）的 $R_{\mathrm{event}}$；(c) 按式 (4) 算弹性缩容事件的浪费率与 $G$，以及「预知缩容先存档」后的 $G$。校验：(b) 两值应为 48.6 s 与 113.6 s（与 §4 表一致）；(c) 预知档浪费率应恰为 $R_{\mathrm{event}}/3600$（丢失工作项归零）。

2.（推导 · [20]）证明命题 1（弹性恢复时间界），并讨论边界。(a) 写出 $R_{\mathrm{full}}$ 与 $R_{\mathrm{elastic}}$ 的式 (1) 分解，相减消去公共段；(b) 用 $t_{\mathrm{rdzv}}^{\mathrm{full}} \ge 0$ 与 $t_{\mathrm{rdzv}}^{\mathrm{el}} \le t_{\mathrm{lc}}$ 推出式 (3)；(c) 说明为什么扩容事件（须新增 Pod）不适用该界，并给出扩容时弹性与全重启的时间关系。校验：(b) 与式 (3) 逐字一致； $t_{\mathrm{pod}}=95$、 $t_{\mathrm{lc}}=30$ 代入得 65 s，与 §4 表实际差相等；(c) 与 §4「扩容不省」结论一致。

3.（计算 · [20]）min/max 资源占用与 break-even。池 $n_{\mathrm{GPU}}=64$，A 弹性区间 $[1,4]$ 节点（每节点 8 卡），B 固定 4 节点；A 负载一半时间 8 卡、一半 32 卡。(a) 写出配额/准入/占用三个数的卡数，按式 (5) 算 A 当前 2 节点时的可借额度；(b) 算非弹性固定 max 时 A 的 $u_{\mathrm{GPU}}$ 与弹性平均释放卡数；(c) 按式 (6) 算 $k^{\ast}$（ $n=16$、 $R_{\mathrm{event}}=48.6$ s、 $\tau_{\mathrm{ckpt}}/2=150$ s）与对应最小伸缩间隔；(d) 若 resize 每 60 s 必触发伸缩，算净收益。校验：(a) 可借额度应等于池空闲量 16 卡；(c) $k^{\ast} \approx 13.6$ 次/h、间隔 $\approx 264.8$ s；(d) 应为负值（约 −40.96 GPU·h/h，与 §6 一致）。

4.（代码 · [30]）教学用，非优化实现：纯 Python 模拟弹性伸缩事件流与游标保全。先写出你对「 $\lambda_{\mathrm{scale}}=1/3600$、跑 10000 小时」的浪费率预测（用式 (4)），再动手：(a) 模拟事件流（事件全取缩容档 $R_{\mathrm{event}} = 48.6$ s，与 §4 前提一致；再自行混入扩容档 113.6 s 观察浪费率变化），统计经验浪费率，断言与式 (4) 解析值误差 $\lt 0.002$；(b) 实现「预知缩容先存档」分支，断言丢失工作项归零、 $G$ 升到 98.65%；(c) 实现全局游标检查：设 (seed, consumed_samples) 决定数据顺序，缩容前后分别按 $n=32$ 与 $n=16$ 重建 sampler，断言已消费样本集合不重不漏（exactly-once），并对照 per-rank 偏移形态给出重复/跳过的反例。校验：(a) 与 §4 的 5.52% 一致；(c) 全局游标分支断言通过、per-rank 分支断言失败（与 training 7.4 §5 的结论一致）。

## 参考

- [PyTorch, elastic](../references.md)：PyTorch elastic / torchrun 官方 docs 2.15（key: pytorch-elastic-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——rendezvous 五性质逐字；backend c10d 推荐 / etcd-v2 / **etcd Legacy maintenance mode 将移除**；`RendezvousTimeout` join 600 s / last_call 30 s / close 30 s、keep_alive 5 s × 3；Failure Modes（worker k≤n 全停、agent/node 由 job manager 决定）；Membership Changes（scale-up/down 均全停、新 RANK/WORLD_SIZE）；train script 契约与三条硬约束；`--nnodes=min:max` CLI（§2/§3/§4）
- [PyTorch, repo](../references.md)：pytorch/pytorch v2.15.0（key: pytorch-repo），教学参照 + 官方实现，2026-11-29 核实——`torch.distributed.elastic` / torchrun / rendezvous 实现锚；弹性算法与续训语义指针 training 7.4，本维度只编排接口（§2）
- [Kubeflow, docs](../references.md)：Kubeflow Trainer 官方 docs（key: kubeflow-trainer-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——v2 尚不支持 PyTorch 弹性、K8S 弹性现成路径 = v1 elasticPolicy 或 Ray Train；双轨状态（§1/§5）
- [Kubeflow, repo](../references.md)：kubeflow/trainer v1.9.4 + v2.4.0（key: kubeflow-trainer-repo），教学参照 + 官方实现，2026-11-29 核实——v1 `pytorch_types.go` L98-137 ElasticPolicy 字段、L146-150 rdzvBackend 枚举、`:53` scale 子资源指 Worker.replicas；`elastic.go` L139-143 PET_NNODES=min:max 注入；`hpa.go` L36 metrics 非空才建 HPA；v2 `torch.go:135` 与 `trainjob_types.go:276` 弹性 TODO 逐字（§5）
- [JobSet, repo](../references.md)：kubernetes-sigs/jobset v0.13.1（key: jobset-repo），教学参照 + 官方实现，2026-11-29 核实——`pkg/features/features.go` L98 ElasticJobSet alpha 默认关；KEP-463 parallelism/completions 可变、最终一致、应用同步假设、Drawbacks 逐字（§5）
- [Ray, docs](../references.md)：Ray 官方 docs 2.60.1（key: ray-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——Ray Train elastic `ScalingConfig(num_workers=(min,max))` + `FailureConfig`；按 max 请求按 min 起训；失败 restarts with fewer workers；resize 默认 60 s（`elastic_resize_monitor_interval_s`）；KubeRay minReplicas/maxReplicas + Cluster Autoscaler/Karpenter；TPU 整 slice（§5）
- [Horovod, repo](../references.md)：horovod/horovod v0.28.1（key: horovod），教学参照 + 官方实现，**2026-09-17 owner 归档 read-only**，2026-11-29 核实——`--min-np/--max-np` + host-discovery-script；`HOROVOD_ELASTIC_TIMEOUT` 默认 600 s；blacklist + 指数退避 cooldown；`hvd.elastic.run` + `State.commit()`；需 Gloo；只作历史对照（§5）
- [Kubernetes, HPA](../references.md)：K8S Horizontal Pod Autoscaler docs（key: k8s-hpa），[C] 官方规格披露·一手权威，2026-11-29 核实——autoscaling/v2 资源/自定义指标→副本映射、behavior stabilizationWindow；HPA 1↔N（0↔1 归 KEDA，5.2 详展）；v1 elasticPolicy metrics 的 HPA 承载（§5/§6）
- training 7.4 §6 elastic 一句（逐字引用）、§5 续训语义（全局游标 exactly-once / 优化器热免 warmup / schedule 相位）、§3 保存加载网格解耦（resharding）、式 (1) $14N$ 字节数、式 (3) $T/2$ 均匀丢失项、式 (4) $T^{\ast}$、练习 3 规模律：纯文字指引，**不重推**；cluster 3.1（双轨/JobSet/gang 注入）、2.1（gang minMember 与原子准入）、2.2（cohort 借用）、3.3（checkpoint 编排与存储路径）、3.4（故障检测与备机池）、8.2（fleet goodput）：纯文字指针（§1/§4/§6/§7）
