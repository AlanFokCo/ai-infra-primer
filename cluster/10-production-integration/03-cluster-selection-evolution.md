# 10.3 集群选型与演进（Cluster Selection and Evolution）

> K8S、Ray、Slurm 常被摆成「三选一」，但它们根本不在同一层——选错层，再多比较也是错的。本章先划清三平台的层边界，再给多集群联邦的资源聚合计算、集群演进的四条趋势，最后落到一张可执行的选型决策表：workload 硬需求先做 0-1 筛，再用调度延迟/生态/弹性/隔离四轴加权打分 | 前置：10.2（三参考架构）、2.1/2.2（gang/配额）、4.1（KubeRay 两层 gang）、1.3（DRA）、6.1（GIE）、9.1/9.2（隔离/warm pool）；8.3（统计复用）、5.2（弹性接线）已讲 | 锚点：Slurm 官方 docs（[SchedMD, slurm-docs](../references.md)，[C] 官方规格披露·一手权威，version 26.11）、Ray 官方 docs（[Ray, ray-docs](../references.md)，[C]）、Kueue MultiKueue（[Kubernetes SIGs, kueue-docs](../references.md)，[C]）、K8S DRA（[Kubernetes, k8s-dra](../references.md)，[C]）、GIE（[Kubernetes SIGs, gie-docs](../references.md)，[C]）、agent-sandbox（[Kubernetes SIGs, agent-sandbox-docs](../references.md)，[C]）——平台版本与数值 2026-11-29 一手核实，Slurm/Ray 机制 2026-11-30 官方 docs 复核

## 1. K8S、Ray、Slurm 不在同一层

K8S 和 Ray 不是竞争关系。K8S 管「容器放在哪台机器」，Ray 管「Python 函数怎么分布到多台机器」——一个管资源载体，一个管计算运行时。把两者摆成二选一，就像问「该用 Kubernetes 还是该用 Python」。本节把层边界划清，后面的选型计算才有意义。

所谓资源编排层（载体），是指决定「Pod/进程/作业落到哪台机器、拿多少资源」的系统——K8S、Slurm、云 API/裸金属属此层。所谓分布式运行时层，是指决定「一个计算如何拆成 task/actor 分布执行」的系统——Ray、torchrun、MPI 属此层。**两层正交，可组合**：KubeRay = Ray on K8S，srun+pyxis = Ray on Slurm（OpenRLHF 官方多节点路径），SkyPilot = Ray on 云 API（verl 路径）。

```text
                  workload 层
  训练 (torchrun)     RL (verl driver)     serving (vLLM)
       |                   |                    |
  ┌────┴───────────────────┴────────────────────┴────┐
  │  分布式运行时层（可选）                            │
  │  Ray: task/actor/PG — Python-native, 逻辑资源     │
  │  （或 torchrun / MPI，不经 Ray）                   │
  └────┬───────────────────┬────────────────────┬────┘
       |                   |                    |
  ┌────┴───────────────────┴────────────────────┴────┐
  │  资源/容器编排层（载体，三选一）                    │
  │  K8S(+Volcano/Kueue) │ Slurm │ 云 API/裸金属      │
  │  Pod/CRD/gang/quota  │ job/TRES│ (Ray autoscaler) │
  └──────────────────────────────────────────────────┘
```

**三平台机制对照**（Slurm 机制 2026-11-30 官方 docs version 26.11 复核，[SchedMD, slurm-docs](../references.md)，[C]）：

| 轴 | K8S（+批调度器） | Ray | Slurm |
| --- | --- | --- | --- |
| 定位 | 云原生容器编排 | Python-native 分布式运行时 | HPC 批调度 |
| 调度单位 | Pod（Workload 准入） | task/actor（PG bundle） | job/step |
| 资源模型 | extended resources/DRA（物理） | **逻辑资源**（可不映射物理） | TRES/GRES（GPU/MPS/MIG） |
| gang 语义 | all-or-nothing 同启（Volcano/Kueue） | PG 原子预留 | **timeslice 超卖**（见坑注） |
| 公平 | DRF 主导份额（2.4） | 无内置多租户 | fairshare = 承诺−已用（usage-based） |
| 隔离 | namespace/cgroup/RuntimeClass | 依赖载体 | cgroup（proctrack/task/jobacct） |
| 弹性 | HPA/KEDA（服务） | autoscaler/Train elastic | 批 run-to-completion |

**Ray 逻辑资源逐字**（[Ray, ray-docs](../references.md)，[C]，resources 页）：「Ray resources are logical and don't need to have 1-to-1 mapping with physical resources ... Resource requirements of tasks or actors do NOT impose limits on actual physical resource usage.」翻译：Ray 的 `num_cpus=1` 只是准入计数，不限制进程实际用多少核——**隔离须靠载体**（K8S Pod 的 cgroup 或 Slurm 的 cgroup）。正例：OpenRLHF 分数 GPU `num_gpus_per_actor=0.25`（4.2 已讲）——物理卡不能切 0.25，这只能是逻辑计数。边界反例：若把 Ray 逻辑资源当硬隔离，两个 actor 各报 0.5 GPU 却都打满整卡，互相干扰（7.2 已讲）。

**层边界的实践含义是两层独立选**：载体层由团队技能与规模定——HPC/MPI 团队选 Slurm 迁移成本低，云原生团队选 K8S；运行时层由 workload 定——Python-native 的 RL 选 Ray，传统分布式训练选 torchrun/MPI。两层不互相绑定：K8S 上可以跑 torchrun 不经 Ray（10.2 训练架构），Slurm 上可以跑 Ray（OpenRLHF 路径）。**选型最常见的错误是把「K8S vs Ray」当成一个决策，它是两个独立决策**——先定载体，再定运行时，分别用各自的硬需求筛（§4）。

**Slurm fairshare 与 DRF 不同算法**：Slurm multifactor 的 fairshare 因子逐字是「the difference between the portion of the computing resource that has been promised and the amount of resources that has been consumed」（承诺份额 − 已用份额，usage-based），按 association 历史用量调优先级；DRF 是主导份额 max-min（2.4 已讲）。**同叫「公平」，算法不同**——Slurm 惩罚历史多用者，DRF 均衡当前主导份额。Slurm 优先级评估序：可抢占作业 → 高级预留 → partition PriorityTier → 作业优先级 → 提交时间 → job ID（multifactor 页逐字）。

> **坑**：把 Slurm 的「gang scheduling」当成 K8S 的 all-or-nothing gang。触发条件：跨平台迁移时照搬 gang 语义；现象：Slurm gang 实为 **timeslice 超卖**——两个作业分到同一资源、交替 suspend 让一方独占一个 SchedulerTimeslice（官方 docs 逐字），与 K8S「凑齐整组才同启」完全不同。规避：Slurm 作业默认等资源全部分配才启动（批语义，这才是 all-or-nothing），其「gang」特性专指 timeslice 超卖； heterogeneous 作业还被排除在 gang 外。选型表中的「gang」需带平台限定。

**符号区分**（本书符号约定 §4.3）： $n_{\mathrm{GPU}}$ = fleet GPU 总数（全书 $n$ 表示 rank 数）； $\lambda$ = 沙箱 claim 到达率（req/s，本章局部）； $\alpha$ = 每消息延迟（ $\alpha\text{-}\beta$ 通信模型，gpu 8.1 已讲，**非 inference 接受率**）； $M_1$ = 单卡等效故障间隔（GPU·s，8.2 已讲）。本章局部： $f_i$ = worker 集群 $i$ 空闲 GPU、 $k$ = gang 作业 GPU 需求、 $U(k)$ = 跨集群可用容量（式 (1)）。配额写 $q_{\mathrm{quota}}$（加下标，与裸 $q$ 区分）、GPU 利用率 $u_{\mathrm{GPU}}$（与裸 $u$ 区分）、集群容量 $C_{\mathrm{cap}}$（与裸 $C$ 区分）。

## 2. 多集群联邦：整作业派发与 gang 碎片

单集群撞了容量墙，下一步是联邦。但把三个集群的资源加起来，并不等于能跑更大的 gang 作业——gang 作业不能跨集群切分，联邦的聚合红利会被 gang 不可分性吃掉一部分。本节给 MultiKueue 机制与聚合计算。

**MultiKueue 机制**（[Kubernetes SIGs, kueue-docs](../references.md)，[C]，multikueue 页，**beta since v0.9 非 GA**）：manager 集群 + 若干 worker 集群，manager 配额 ≈ worker 总配额。流程：QuotaReservation → dispatcher 在候选 worker 建远程 Workload 副本 → **某个 worker 先 admit → 删其余副本 + 建 Job** → 状态同步 → Finished 清理。Dispatcher 三档（since v0.13）：AllAtOnce（默认，全候选并发）/ Incremental（批次默认 3、5 min 轮询）/ External。支持 Job/JobSet/Kubeflow/KubeRay/MPIJob/LWS/Deployment 等。限制：manager 不能兼作自身 worker。

```text
MultiKueue 整作业派发（gang 不跨集群）
  manager 集群                 worker A      worker B      worker C
  ┌──────────────┐            free=48      free=24      free=8
  │ Workload k=32 │─副本──────> [admit?]
  │ dispatcher    │─副本──────────────────> [admit?]
  │ AllAtOnce     │─副本────────────────────────────────> [admit?]
  └──────────────┘
   只有 free≥k 的 worker 能 admit；A(48≥32)先 admit → 删 B/C 副本
   → 32-GPU gang 整体落 A，B/C 的 24+8 用不上
```

**命题 1**（跨集群 gang 可用容量上界）：设 $m$ 个 worker 集群空闲 GPU 为 $f_i\ge 0$，gang 作业需 $k$ GPU。因 MultiKueue 整作业派发（first-admit-wins），作业只能整体落入单个集群，可用容量为

$$
U(k) = \sum_{i=1}^{m} f_i \thinspace \mathbf{1}[f_i \ge k] \qquad (1)
$$

则 $U(k)\le\sum_i f_i$，等号当且仅当每个 $f_i=0$ 或 $f_i\ge k$。**证明**（两步）：其一，逐项 $f_i\mathbf{1}[f_i\ge k]\le f_i$（指示函数 $\le 1$），求和得 $U(k)\le\sum f_i$。其二，等号成立当且仅当每项取等，即 $f_i=0$ 或 $\mathbf{1}[f_i\ge k]=1$（ $f_i\ge k$）。证毕。∎

**代入**（三集群 $f=(48,24,8)$， $\sum f=80$）：

| gang 需求 $k$ | 可用 $U(k)$ | 损失 $(\sum f-U)/\sum f$ |
| --- | --- | --- |
| 32 | 48（仅 A） | 40% |
| 16 | 72（A+B） | 10% |
| 8 | 80（全部） | 0% |

**读数**：gang 越大，联邦碎片损失越重—— $k=32$ 时 B/C 的 32 GPU 完全用不上。**这与 8.3 统计复用是两种相反的力**：统计复用（8.3 命题 1，方差合并 $\sigma_{\mathrm{tot}}=\sqrt{\sum\sigma_i^2}$）让独立需求错峰、聚合省容量；gang 不可分性却让大作业无法利用分散的空闲。联邦的净收益 = 统计复用红利 − gang 碎片损失，须按作业 gang 尺寸分布估，不能只算前者。

**跨 DC 边界**：gang 作业的集合通信走 $\alpha\text{-}\beta$ 模型（gpu 8.1/training 4.1 已讲），跨 DC 使每消息延迟 $\alpha$ 从同 DC 的亚毫秒跳到数十毫秒量级（教学量级），ring all-reduce 时间随之膨胀——所以 **gang 作业须单 DC 放置**，MultiKueue 整作业派发天然满足。serving 跨集群路由走 GIE `InferencePoolImport`（**alpha since v1.1.0**，实验组），但跨 DC RTT 进 TTFT 的 $t_{\mathrm{gw}}$ 预算（10.2 命题 2），故只适合 failover/overflow，不适合延迟敏感主路径。RL weight sync 跨 DC 带宽骤降撞穿 staleness 预算（10.2 §3 提到的跨 DC 带宽问题在这里同样出现）——weight_update 服务也须单 DC。

> **提点**：联邦不是「把资源池变大」，而是「把作业派到合适的池」。MultiKueue 的价值在跨集群配额借用与故障切换，不在把一个大 gang 摊到多个集群——后者物理上做不到（集合通信跨 DC 不可行）。

## 3. 四条演进线：现在押注什么、等什么

选型要看未来三年往哪走。本节给四条有官方版本锚的演进线，每条落到「现在该押注什么、该等什么」。

**趋势一：DRA 替代 device plugin**。DRA（Dynamic Resource Allocation）**GA 1.34、v1.35 起 gate 固定为开**（[Kubernetes, k8s-dra](../references.md)，[C]），`resource.k8s.io/v1` 四 kinds（ResourceClaim/DeviceClass/ResourceClaimTemplate/ResourceSlice）提供结构化分配，表达力远超 extended resources 的整数计数（1.3 已讲）。`DRAExtendedResource` **GA 1.37** 桥接存量 `nvidia.com/gpu`。**但两个限制决定不能盲目切**：scheduler 尚不支持 DRA 资源抢占；NVIDIA DRA driver v0.5.1 的 DynamicMIG/MPS 仍 alpha（ComputeDomains/全 GPU/静态 MIG 已 GA）。GPU Operator 双轨互斥（ClusterPolicy device-plugin 轨 vs GPUCluster DRA 轨，一集群只能其一，1.4 已讲）。**押注**：新集群可评估 DRA 轨；**等**：批抢占依赖重的工作负载暂留 device-plugin 轨。

**趋势二：Gateway API 标准化**。GIE `InferencePool` **v1 GA since v1.0.0**（[Kubernetes SIGs, gie-docs](../references.md)，[C]），且官方迁移计划：API + conformance → Gateway API repo，EPP + scoring 插件 → llm-d-router（6.1 已讲）。`InferenceModel` 已移除、由 llm-d `InferenceObjective` 承接。**押注**：路由 API 押 InferencePool/HTTPRoute 标准；**等**：EPP 实现可换（生产 scoring 在 llm-d-router，lwepp 仅 round-robin 参考），不必绑死单一平台。

**趋势三：sandbox 标准化**。agent-sandbox（SIG Apps，**v1.0.12 / API v1beta1**）把 Sandbox/SandboxTemplate/SandboxClaim/**SandboxWarmPool** 做成一等 CRD，**它是 orchestrator 非隔离实现**——隔离经 RuntimeClass 委托 gVisor/Kata（9.2 已讲）。但 K8S PSS FAQ 逐字「无 API 标准定义 sandboxed runtime、无单一推荐 profile」（[Kubernetes, k8s-pod-security](../references.md)，[C]），说明隔离实现仍差异化。**押注**：沙箱生命周期接口押 agent-sandbox CRD；**等**：Auto Suspend/Resume 仍在 roadmap（Planned 非已实现），别把期望特性当已落地。

**趋势四：原生 gang 上游化**。K8S 原生 Workload/PodGroup **beta v1.37、GenericWorkload gate 默认关**，CompositePodGroup 层级 gang alpha（[Kubernetes, k8s-native-gang](../references.md)，[C]）。「原生无 gang」的旧叙事须改写为「原生 gang 上游化中（beta 默认关）」——但批调度器仍提供配额/队列/公平/多集群完整能力，短期不可替代。**押注**：gang 语义会逐步进原生；**等**：配额/DRF/MultiKueue 仍是批调度器的护城河。

> **坑**：把 beta/alpha 特性当 GA 押注。触发条件：见 DRA GA 就以为全特性可用、见 MultiKueue 默认开就以为 GA；现象：DRA 抢占缺失导致批作业无法让路、MultiKueue 生产事故无 GA 保障。规避：版本状态逐条对官方 feature-gate 表（DRA GA 1.34 但抢占不支持；MultiKueue/TAS beta 非 GA；InferencePoolImport alpha），押注前分清「API GA」与「特性 GA」。

## 4. 选型两步：硬需求先筛，再加权打分

选型不是拍脑袋，是两步决策：先用 workload 硬需求做 0-1 筛（不满足直接出局），再对幸存者用四轴加权打分。本节给可执行的决策表。**权重与打分为教学设定**，锚点来自前文机制。

**第一步：硬需求 0-1 筛**。以 agent sandbox workload 为例（不可信代码、claim 率 100/s、boot 预算 ≤200 ms）：

| 硬需求 | K8S+agent-sandbox | Ray（裸） | Slurm |
| --- | --- | --- | --- |
| 不可信代码隔离（VM/app-kernel） | ✓ RuntimeClass gVisor/Kata（9.1） | ✗ 逻辑资源无隔离 | ✗ cgroup 共享内核（9.1） |
| boot ≤200 ms | ✓ warm p50 92 ms（9.2） | 依赖载体 | ✗ 无 warm pool 编排 |
| claim 吞吐 100/s | ✓ 分片 2 池（9.2） | ✗ 无沙箱生命周期 | ✗ 非高频短作业设计 |

**K8S 全过，Ray/Slurm 各至少一条不过——硬筛已定胜负，无需打分**。沙箱 claim 吞吐计算见 9.2：sustained ~70–85/s/pool， $\lambda=100$ /s 需 $\lceil 100/85\rceil=2$ 池（分片经验律：超过 30 claims/s 须多池）；kube-scheduler qps 50 上限是单池瓶颈的机制来源。

**第二步：四轴加权打分**（硬筛全过的 workload 才进这一步）。以 **RL 团队选载体**为例（批 RL 作业，三载体都过 gang/隔离硬筛），四轴 = 生态/弹性/隔离/调度延迟，权重教学 $(0.30,0.25,0.25,0.20)$，打分 0–5 带锚点：

| 载体 | 生态 0.30 | 弹性 0.25 | 隔离 0.25 | 调度延迟 0.20 | 加权分 |
| --- | --- | --- | --- | --- | --- |
| K8S+KubeRay | 4（verl SkyPilot+CI RayJob） | 5（HPA/KEDA+潮汐 7.3） | 5（quota+RuntimeClass） | 3（两层 gang 部署路径秒级） | **4.30** |
| Slurm+Ray | 4（OpenRLHF/AReaL 论文路径） | 2（批 run-to-completion） | 3（cgroup+account QOS） | 4（批调度成熟） | 3.25 |
| 裸金属 Ray | 3（手动 multinode） | 2（autoscaler 需云 API） | 1（逻辑资源无隔离） | 5（无 K8S 准入层） | 2.65 |

**读数**：K8S+KubeRay 4.30 领先 Slurm 3.25 达 1.05——**权重 ±0.1 扰动不翻排名**（差距远大于单轴权重×分差）。调度延迟轴须分清路径：KEDA polling 30 s、JobSet 290 pods/s@15k 节点、Ray Train resize 决策周期默认 60 s（3.2 已讲）都是**部署路径**（秒级），不是请求路径（毫秒级，10.2 §6）；批 RL 作业对部署路径秒级不敏感，故该轴权重低。**生态轴的最硬证据是框架原生路径**：verl=SkyPilot+CI RayJob、OpenRLHF=SLURM srun+pyxis、AReaL=local/ray/slurm 三后端——RL 框架的原生层是 Ray，K8S/Slurm 是载体，框架已经用脚投票。

**选型决策表**（workload × 团队 × 规模）：

| workload | 小团队/小规模 | 大团队/大规模 | 关键硬需求 |
| --- | --- | --- | --- |
| 大规模预训练 | Slurm（HPC 现成）或 K8S+Volcano | K8S+Kueue+Trainer+NVSentinel | gang + 故障编排（3.4） |
| RL 后训练 | 裸金属 Ray / Slurm+Ray | K8S+KubeRay+verl | 两层 gang + 沙箱隔离 |
| 在线 serving | K8S+production-stack | K8S+KServe llmisvc+GIE+EPP | 请求路径 SLO + 弹性 |
| agent sandbox | 托管（E2B） | K8S+agent-sandbox+warm pool | 不可信隔离 + boot 预算 |

**规模轴的机制理由**：小规模时控制面成本占比虽 <2%（10.2 §5）但运维人力是固定成本，托管/现成 HPC 省人；大规模时故障率随规模线性升（$`\mathrm{MTBF}_{\mathrm{fleet}}=M_1/n_{\mathrm{GPU}}`$，8.2 已讲）、多租户配额与混部利用率（7.x）成为刚需，K8S 生态的编排/观测/隔离栈才摊得薄。代入 8.2 规模律 $M_1\approx 1.64\times 10^{8}$ GPU·s：128 卡作业 $\mathrm{MTBF}\approx 1.28\times 10^{6}$ s（约 15 天），16384 卡 fleet $\mathrm{MTBF}\approx 10^{4}$ s（约 2.8 h）——**规模扩 128 倍、故障间隔缩 128 倍**，故障编排从「可选」变「刚需」，这正是大规模必须上 NVSentinel/JobSet 自动恢复（3.4）而非人工的理由。**团队轴**：已有 HPC/MPI 经验的团队选 Slurm 迁移成本低，云原生团队选 K8S——这是生态打分的现实锚。

## 总结

本章的心智模型：K8S、Ray、Slurm 不在同一层——Ray 是分布式运行时、K8S 与 Slurm 是资源载体，两层正交可组合，「K8S vs Ray」其实是两个独立决策，先定载体再定运行时；跨平台比较要带机制限定，Ray 的逻辑资源只是准入计数、不限制物理用量（隔离靠载体），Slurm 的 gang 是 timeslice 超卖而非 K8S 的 all-or-nothing，fairshare 是承诺减已用而非 DRF 主导份额。联邦也不是把资源池变大：MultiKueue 整作业派发 first-admit-wins，gang 不能跨集群切分，可用容量 U(k) 只计空闲够 k 的集群，算例 k=32 时 80 卡空闲只用得上 48 卡、损失 40%——这与统计复用是相反的两种力，净收益须按作业 gang 尺寸分布估。选型是两步决策：workload 硬需求先做 0-1 筛（agent sandbox 的不可信隔离一条就把裸 Ray 与 Slurm 筛出局），幸存者再按生态/弹性/隔离/调度延迟四轴加权，RL 载体算例 K8S+KubeRay 4.30 领先 Slurm 3.25，权重 ±0.1 扰动不翻排名；规模轴的理由是故障率随卡数线性升，故障编排从可选变刚需。演进押注要分清 API GA 与特性 GA：DRA GA 1.34 但抢占缺失、MultiKueue 与原生 gang 仍 beta、InferencePoolImport alpha，四条演进线各给「现在押什么、等什么」。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| K8S/Ray/Slurm 不同层：Ray 是运行时，K8S/Slurm 是载体，两层正交可组合 | §1 层边界 | §1 |
| Ray 资源是逻辑计数不限制物理用量，隔离靠载体（逐字） | §1 | §1 |
| Slurm gang = timeslice 超卖 ≠ K8S all-or-nothing；fairshare = 承诺−已用 ≠ DRF | §1 坑注 | §1 |
| MultiKueue 整作业派发 first-admit-wins，beta v0.9 非 GA | §2 | §2 |
| 跨集群 gang 可用容量 $U(k)=\sum f_i\mathbf{1}[f_i\ge k]\le\sum f_i$，等号当且仅当非零空闲皆 $\ge k$ | 命题 1、式 (1) | §2、练习 3 |
| gang 碎片损失： $f=(48,24,8)$、 $k=32$ 损失 40%；与 8.3 统计复用是相反的力 | §2 表 | §2、练习 1 |
| gang/weight sync 须单 DC（ $\alpha\text{-}\beta$，gpu 8.1 已讲）；InferencePoolImport alpha 仅 failover | §2 | §2 |
| 四条演进线：DRA GA 1.34（抢占缺失）/ Gateway API 标准化 / sandbox CRD / 原生 gang beta | §3 | §3 |
| 选型两步：硬需求 0-1 筛先于四轴加权；agent sandbox K8S 全过 | §4 | §4、练习 4 |
| RL 载体加权 K8S+KubeRay 4.30 > Slurm 3.25 > 裸金属 2.65，权重 ±0.1 不翻 | §4 表 | §4、练习 4 |
| 沙箱 claim 100/s 需 2 池（sustained 70–85/s/pool 见 9.2） | §4 | §4、练习 2 |
| 规模轴：故障率随规模线性升、多租户/混部刚需 → 大规模 K8S 摊薄控制面 | §4 | §4 |

## 练习

1.（计算 · [10]）跨集群 gang 聚合直代（式 (1)）。三 worker 集群空闲 $f=(48,24,8)$。(a) 求 $k=32/16/8$ 的可用容量 $U(k)$ 与损失百分比；(b) 先预测「 $k$ 越大损失越大还是越小」再算。校验：(a) $U=48/72/80$、损失 40%/10%/0%，与 §2 表逐数一致；(b) 越大损失越大（更多集群的零散空闲够不着 gang 门槛）。

2.（计算 · [20]）调度延迟分类与沙箱池数。(a) 把 KEDA polling 30 s、JobSet 290 pods/s、kube-scheduler qps 50、warm p50 92 ms、Firecracker boot 125 ms、Ray Train resize 决策周期 60 s 分别归入请求路径/部署路径/编排吞吐三类；(b) claim 率 $\lambda=100$ /s、sustained 70–85/s/pool（9.2 已讲），求最少池数；(c) 先预测「单池能否扛 100/s」再算。校验：(a) 请求路径无（这些都是部署/编排侧），warm 92 ms 与 FC 125 ms 是沙箱 boot（部署路径），JobSet/qps 是编排吞吐，KEDA/resize 是部署路径；(b) $\lceil 100/85\rceil=2$ 池；(c) 单池 sustained 上限 $85\lt 100$，不能。

3.（推导 · [30]）跨集群 gang 聚合命题（式 (1)，命题 1）。(a) 证明 $U(k)\le\sum f_i$ 及等号条件；(b) 反例： $f=(48,24,8)$、 $k=32$ 时哪些集群的空闲用不上，损失多少；(c) 解释 MultiKueue AllAtOnce 为何不能把 32-GPU gang 拆到 A+B（48+24）凑齐。校验：(a) 逐项指示函数 $\le 1$、等号当且仅当 $f_i=0$ 或 $\ge k$；(b) B/C 的 24+8 用不上、损失 40%；(c) first-admit-wins 整作业派发 + 集合通信跨集群不可行（§2），gang 须整体落单集群。

4.（计算 · [30]）选型决策计算（§4）。RL 团队选载体，权重教学 $(0.30,0.25,0.25,0.20)$，打分见 §4 表。(a) 重算三载体加权分；(b) 把生态权重从 0.30 降到 0.20、弹性升到 0.35（其余不变，总和仍 1），判断排名是否翻转；(c) 若 workload 换成 agent sandbox（不可信代码），说明为何四轴加权不再适用、硬筛如何直接定胜负。校验：(a) 4.30/3.25/2.65；(b) K8S 仍第一（弹性 5 最高，升弹性权重反而拉大差距），排名不翻；(c) Ray/Slurm 隔离硬需求不过，0-1 筛出局，无需打分（§4 第一步）。

## 参考

- [SchedMD, slurm-docs](../references.md)：Slurm Workload Manager 官方 docs（key: slurm-docs），[C] 官方规格披露·一手权威，version 26.11，2026-11-29 核实（gang/timeslice、multifactor fairshare、cgroup、GRES 机制 2026-11-30 官方页复核）——§1 三平台对照
- [Ray, ray-docs](../references.md)：Ray 官方 docs（key: ray-docs），[C]，Ray 2.60.1，2026-11-29 核实——逻辑资源逐字、KubeRay、Train elastic（§1/§4）
- [Kubernetes SIGs, kueue-docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C]，v0.20.8，2026-11-29 核实——MultiKueue manager/worker、dispatcher AllAtOnce/Incremental、beta v0.9（§2）
- [Kubernetes, k8s-dra](../references.md)：K8S DRA 官方 docs（key: k8s-dra），[C]，GA 1.34，2026-11-29 核实——四 kinds、DRAExtendedResource GA 1.37、抢占不支持（§3）
- [Kubernetes SIGs, gie-docs](../references.md)：GIE 官方 docs（key: gie-docs），[C]，v1.6.2，2026-11-29 核实——InferencePool v1 GA、迁移计划、InferencePoolImport alpha（§3/§2）
- [Kubernetes SIGs, agent-sandbox-docs](../references.md)：K8S Agent Sandbox 官方 docs（key: agent-sandbox-docs），[C]，v1.0.12，2026-11-29 核实——warm p50 92 ms、sustained 70–85/s/pool、分片经验律、roadmap Auto Suspend/Resume Planned（§3/§4）
- [Kubernetes, k8s-pod-security](../references.md)：K8S Pod Security Standards / Admission / seccomp docs（key: k8s-pod-security），[C]，2026-11-29 核实——PSS FAQ「无 API 标准定义 sandboxed runtime、无单一推荐 profile」逐字（§3 趋势三）
- [Kubernetes, k8s-native-gang](../references.md)：K8S 原生 gang/PodGroup docs（key: k8s-native-gang），[C]，beta v1.37，2026-11-29 核实——Workload/PodGroup beta 默认关、CompositePodGroup alpha（§3）
- 纯文字指引（无独立链接的交叉引用）：cluster 10.2（三参考架构/SLO 分解/控制面成本）、1.3（DRA 结构化分配）、1.4（GPU Operator 双轨）、2.1（gang all-or-nothing）、2.4（DRF 主导份额）、3.2（弹性训练编排/Ray Train resize 决策周期）、4.1（KubeRay 两层 gang）、4.2（verl 放置/OpenRLHF 分数 GPU）、4.3（weight sync staleness）、5.2（弹性接线/KEDA）、6.1（GIE/EPP 收敛）、7.2（干扰隔离）、7.3（潮汐）、8.2（$`\mathrm{MTBF}_{\mathrm{fleet}}`$ 规模律）、8.3（统计复用命题 1）、9.1（隔离强度谱系/cgroup 减面不减内核）、9.2（warm pool/分片）；gpu 8.1（ $\alpha\text{-}\beta$ 通信模型）、training 4.1（ring all-reduce）；OpenRLHF/AReaL/verl 载体路径见 cluster/references.md 对应条目
