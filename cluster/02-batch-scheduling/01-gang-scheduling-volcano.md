# 2.1 Gang Scheduling 与 Volcano（Gang Scheduling and Volcano）

> 一个 16 rank 的训练作业，15 个 Pod 已经绑到卡上、第 16 个还 Pending——那 15 张卡此刻在算什么？答案是零：集合通信要求全部 rank 就绪，缺一个，其余只能空等。本章回答三个问题：逐 Pod 调度为什么能让整个 GPU 池陷入死锁（死锁构造命题， $\sum (k_i - 1) \ge C_{\mathrm{cap}}$）；gang 原子准入凭什么消除死锁、又为什么消除不了饥饿；K8S v1.37 原生 gang 已经上游化（beta 默认关），Volcano v1.16.1 的 actions/plugins 两层调度循环如何把 gang 做成生产可用 | 前置：1.1（extended resources 整数语义、allocatable=健康通告设备数）、training 4.1/5.x（DP/TP/PP 并行语义，只取结论不重推）；下游 2.2（队列配额抢占）、2.3（拓扑感知放置）、3.1（作业编排 PodGroup 注入） | 锚点：Volcano 官方 docs（[Volcano, docs](../references.md)，[C] 官方规格披露·一手权威）、volcano-sh/volcano v1.16.1（[Volcano, repo](../references.md)，教学参照 + 官方实现）、K8S 原生 gang/PodGroup docs（[Kubernetes, podgroup-scheduling](../references.md)，[C]）、scheduler framework（[Kubernetes, scheduling-framework](../references.md)，[C]）、Kueue docs（[Kueue, docs](../references.md)，[C]，对照）——版本与 GA 状态 2026-11-29 一手核实

## 1. 逐 Pod 调度的缺口与 all-or-nothing

训练作业为什么不能像微服务那样「起几个算几个」？因为它的通信语义是 all-or-nothing：要么全部 rank 一起跑，要么一个都别跑。

三种并行都把这条语义写进了通信模式。training 4.1 算过：数据并行（data parallelism, DP）每个 optimizer step 做一次 all-reduce，ring 方案每 rank 发送 $2(n-1)/n \cdot M$ bytes（training 4.1 式 (2)；该章记作 $d$，本书统一记作 $n$，符号区分： $n$ = rank/GPU 数）。training 5.1 讲过：张量并行（tensor parallelism, TP）每层前向 2 次 all-reduce。training 5.3 §1 讲过：流水线并行（pipeline parallelism, PP）相邻 stage 之间点对点 send/recv 传激活。

三者的共同点是一条硬约束：**集合通信与流水线要求全部 rank 就绪，缺一个，其余 rank 只能空等**。ring 消息量与 $\alpha\text{-}\beta$ 通信时间的推导归 training 4.1 / gpu 8.1，本章不重推，只取「all-or-nothing」这一条需求作为平台调度的输入。

所谓组调度（gang scheduling），是指把一个作业的若干 Pod 当作一个不可分的准入单元：要么整组拿到资源一起启动，要么一个都不启动。正例：一个 $n = 16$ 的作业声明 minMember=16，调度器凑齐 16 张卡才一次性 bind 全部 16 个 Pod。反例：逐 Pod 调度先 bind 了 15 个、第 16 个 Pending，此时 15 张卡被占住却产不出任何有效梯度——这不是「跑了一大半」，而是「零产出还占着资源」。

K8S 默认调度器（kube-scheduler）的决策单元是单个 Pod。它逐 Pod 走 Filter/Score/Bind，每个 Pod 独立判断「这张卡放不放得下」，没有任何跨 Pod 的作业级原子性（scheduler framework 的扩展点见 §4）。读者已会 K8S 基础，这里只点出缺口：**逐 Pod 最优 $\neq$ 作业级可行**。15 个 Pod 各自都「放得下」，合起来却把作业卡死。

**本章设定**。平台版本 K8S v1.37.2 / Volcano v1.16.1 / Kueue v0.20.8（对照），均 2026-11-29 核实。贯穿数值例取同构 GPU 池，每 rank = 1 Pod、每 Pod 请求 1 GPU；死锁构造取 $C_{\mathrm{cap}} \in \lbrace 2, 3 \rbrace$ 的小池，大作业例取 $k = 16$（2 节点 × 8 卡）。

符号声明（本书符号约定 §4.3）： $n$ = rank/GPU 数（按 training 的约定， $d \to n$ 符号对应）； $k_i$ = 作业 $i$ 的 rank 数（每 rank 1 Pod 1 GPU）； $C_{\mathrm{cap}}$ = 池/集群 GPU 容量（带下标以区别于裸字母 $C$：inference 9.1 的 $C$ 指并发数）； $m$ = 作业数； $a_i$ = 作业 $i$ 当前持有的 GPU 数； $f$ = 空闲 GPU 数； $p_{\mathrm{prio}}$ = 优先级（区别于作业故障率 $p_{\mathrm{fail}}$）； $u_{\mathrm{GPU}}$ = GPU 利用率（指有效计算占比，非分配率）。多资源公平（DRF）归 2.4，拓扑放置归 2.3，本章只讲单资源 GPU 的 gang 机制。

## 2. Gang 死锁命题：部分分配如何让整池死锁

部分分配不只是浪费，它能让整个池陷入死锁。问题是：逐 Pod 调度在什么条件下会进入「所有卡被占满、所有作业都不完整、互相等待」的死锁？下面给出充要条件并证明。

**假设**（三条缺一不可）：(A1) work-conserving（工作守恒）——只要 $f > 0$ 且存在放得下的 pending Pod，调度器迟早会 bind 它，不故意空转；(A2) 不完整不释放——不完整的训练作业无限期持有已占的卡（等所有 rank 就绪，无超时驱逐），只有完整的作业才运行并最终释放；(A3) 每 Pod 请求 1 GPU。所谓死锁状态，是指 $f = 0$ 且每个作业都不完整（ $a_i \le k_i - 1$）的状态：没有空卡可 bind，也没有作业肯释放。

资源守恒是推导的支点。任何时刻，已占的卡加空闲的卡等于池容量：

$$
\sum_{i=1}^{m} a_i + f = C_{\mathrm{cap}} \qquad (1)
$$

**符号**： $a_i$ 作业 $i$ 持有 GPU 数； $f$ 空闲 GPU 数； $C_{\mathrm{cap}}$ 池容量； $m$ 作业数。代入本章算例： $C_{\mathrm{cap}} = 2$、两作业各持 1 卡，则 $1 + 1 + f = 2$，得 $f = 0$——池已满。

**命题 1**（死锁见证，充要条件）：在 (A1)-(A3) 下，死锁状态（ $f = 0$ 且所有作业不完整）可被某个合法逐 Pod 调度序列到达，当且仅当

$$
\sum_{i=1}^{m} (k_i - 1) \ge C_{\mathrm{cap}} \qquad (2)
$$

**证明**（路线：充分性用构造——给每个作业至多 $k_i - 1$ 张卡直到填满池；必要性用守恒 (1) + 不完整上界；关键一步是「不完整 $\Rightarrow a_i \le k_i - 1$」）。

充分性（构造见证）：设 $\sum (k_i - 1) \ge C_{\mathrm{cap}}$。按轮转顺序给各作业分卡，每个作业封顶 $k_i - 1$ 张。因为总封顶 $\sum (k_i - 1) \ge C_{\mathrm{cap}}$，这个分配能填满全部 $C_{\mathrm{cap}}$ 张卡，同时保持每个 $a_i \le k_i - 1$。终态 $f = 0$、所有作业不完整。

这个分配顺序对逐 Pod work-conserving 调度器合法：每次 bind 都落在一个放得下的 pending Pod 上，选哪个作业的 Pod 是调度器的自由。由 (A2) 无作业释放，由 (A1) 无空卡可 bind，死锁成立。最小见证： $C_{\mathrm{cap}} = 2$、两作业各需 $k_1 = k_2 = 2$， $\sum (k_i - 1) = 1 + 1 = 2 = C_{\mathrm{cap}}$，各持 1 卡、各缺 1 卡、互等。

```
C_cap = 2 GPU，两作业各需 2（死锁见证）

  GPU0 ── job-A rank0 (Running, 等 rank1)
  GPU1 ── job-B rank0 (Running, 等 rank1)

  job-A: a=1, 缺 1 ──┐
                     ├── 互等：无空卡，(A2) 不释放
  job-B: a=1, 缺 1 ──┘
  f = 0，有效 u_GPU = 0，等待时间无上界
```

必要性：设死锁状态存在， $f = 0$ 且所有作业不完整。由守恒 (1)， $C_{\mathrm{cap}} = \sum a_i + f = \sum a_i$。每个不完整作业满足 $a_i \le k_i - 1$，所以 $C_{\mathrm{cap}} = \sum a_i \le \sum (k_i - 1)$，即式 (2)。∎

把条件落到三组数字上（均已独立 Python 重算，见练习 4）： $C_{\mathrm{cap}} = 3$、三作业各需 2， $\sum (k_i - 1) = 3 \ge 3$，各持 1 卡死锁； $C_{\mathrm{cap}} = 2$、两作业各需 2， $\sum = 2 \ge 2$，死锁； $C_{\mathrm{cap}} = 4$、两作业各需 3， $\sum = 4 \ge 4$，各持 2 卡死锁。

> **坑**（gang 死锁构造，勿重犯）：旧构造「 $C_{\mathrm{cap}} = 3$、两作业各需 2、各占 1」声称死锁，是错的。触发条件： $\sum (k_i - 1) = 2 \lt 3 = C_{\mathrm{cap}}$；现象：各占 1 后只占 2 卡、余 1 卡空闲，由 (A1) work-conserving 这张空卡必被某个作业的第 2 个 Pod 分走，该作业凑齐 2 卡完成——无死锁。规避：构造死锁必须先验式 (2)， $\sum (k_i - 1) \ge C_{\mathrm{cap}}$ 不满足就换实例（如三作业各需 2）。

**gang 原子准入不变式**。gang 调度把准入单元从 Pod 抬到作业，维持一条不变式：

$$
a_i \in \lbrace 0, k_i \rbrace \qquad (3)
$$

即每个作业要么持有全部 $k_i$ 张卡（已准入），要么一张不持（等待），部分分配永不持有资源。正例： $k = 16$ 的作业， $a$ 只能是 0 或 16，不会出现 15。反例：逐 Pod 调度下 $a = 15$ 合法，正是死锁的温床。

**命题 2**（gang 消除死锁）：在不变式 (3) + 作业粒度 work-conserving（若 $f \ge k_i$ 则准入等待作业 $i$）+ 完整作业最终释放下，不存在死锁状态。

**证明**（反证，三步）：假设存在 $f = 0$ 且所有作业不完整的状态。由不变式 (3)，任何持有卡的作业必有 $a_i = k_i$，即完整。于是「持有卡」与「不完整」矛盾——占着卡的作业都完整，不完整的作业都没占卡。故 $f = 0$ 时必有完整作业在运行，它将释放资源，死锁不成立。∎

不变式 (3) 按准入事件归纳，三段声明：**基例**——初始所有 $a_i = 0 \in \lbrace 0, k_i \rbrace$。**保持**——一次准入把一个等待作业从 $a_i = 0$ 原子地置为 $a_i = k_i$；一次完成把 $a_i = k_i$ 置回 0；两种事件都保持 $a_i \in \lbrace 0, k_i \rbrace$。**终止**——任意有限事件序列后不变式成立，故任何可达状态都无死锁。

> **提点**：命题 2 的支点不是「调度器更聪明」，而是「把部分分配这个状态从状态空间里删掉」。死锁需要「占着资源又不完整」的作业；不变式 (3) 让这种作业不存在，死锁就失去了载体。这是机制层结论，与具体调度算法无关。

**注：免死锁 $\neq$ 免饥饿**。gang 消除了「互相卡死」，但没保证「每个作业终会准入」。

**命题 3**（饥饿见证存在）： $C_{\mathrm{cap}} = 4$，一个大作业 $k = 4$，外加无穷多个 $k = 1$ 的小作业流；在 work-conserving gang 准入、且无 aging/优先级保障大作业的条件下，存在一个准入序列使大作业永不被准入。**证明留作练习 3**。直觉：只要任意时刻至少 1 个小作业在跑，就有 $f \le 3 \lt 4$，大作业永远凑不齐 4 张空卡。独立重算（horizon=1000 个小作业事件）确认大作业准入次数为 0。饥饿的解法是优先级 / aging / 为大作业预留（backfill Reservation），归 2.2 抢占与公平调度，不在 gang 本身。

**gang 的等待时间：用排队换死锁消除**。gang 把「无限互等」换成「有限排队 + 碎片空闲」，两方面都要算。死锁见证态： $C_{\mathrm{cap}}$ 张卡被占、有效 $u_{\mathrm{GPU}} = 0$、等待无上界。gang 串行化： $C_{\mathrm{cap}} = 2$、两作业各需 2、各跑 $t_{\mathrm{job}} = 5$ 时间单位，完成时刻分别为 5 与 10，运行期间 $u_{\mathrm{GPU}} = 1$，总 makespan $= 2 t_{\mathrm{job}} = 10$（独立重算确认）。

原子性的代价是碎片空闲：同构池里 $k$ 卡作业最多并行 $\lfloor C_{\mathrm{cap}} / k \rfloor$ 个，结构性空闲

$$
f_{\mathrm{idle}} = C_{\mathrm{cap}} - k \left\lfloor \frac{C_{\mathrm{cap}}}{k} \right\rfloor \qquad (4)
$$

代入： $C_{\mathrm{cap}} = 3$、 $k = 2$， $\lfloor 3/2 \rfloor = 1$ 个作业在跑， $f_{\mathrm{idle}} = 3 - 2 = 1$ 卡空闲（占 $1/3$，约 33.3%）； $C_{\mathrm{cap}} = 20$、 $k = 16$， $f_{\mathrm{idle}} = 20 - 16 = 4$ 卡（占 $4/20 = 0.2$，即 20%）。所以 gang 不是免费午餐：它用「碎片空闲 + 排队等待」换「死锁消除」。碎片空闲的进一步压低靠拓扑感知放置与回填（2.3 / backfill），排队等待的公平性靠配额与抢占（2.2）。

## 3. K8S v1.37 原生 gang：上游化中，beta 默认关

「原生 K8S 没有 gang，必须装批调度器」——这个旧叙事截至 v1.37.2 已经不准确。事实：K8S v1.37 引入原生 `scheduling.k8s.io/v1beta1` 的 Workload/PodGroup API 与 GangScheduling 插件，**beta since v1.37，`GenericWorkload` feature gate 默认关闭**（[Kubernetes, podgroup-scheduling](../references.md)，[C] 官方规格披露·一手权威，2026-11-29 核实）。原生 gang 正在上游化，但生产主流仍是 Volcano / Kueue。

原生 API 是一条三层链：Workload（策略模板，含 PodGroupTemplate）→ PodGroup（运行时实例）→ Pod 通过 `spec.schedulingGroup.podGroupName` 挂到组；gang 最小成员写在 `spec.schedulingPolicy.gang.minCount`。

GangScheduling 插件的机制分两步：第一，PreEnqueue 扩展点把 Pod 持住，直到 quorum 满足（PodGroup 存在且已创建 Pod 数 $\ge$ minCount）；第二，整组快照 → 找可行放置 → **原子决策**——满足 minCount 才 bind，否则整组标记 unschedulable，并由 PodGroupPostFilter 触发 workload-aware preemption（PodGroup 可作抢占发起者或受害者）。多级 gang 由 CompositePodGroup 承载（alpha v1.37，minGroupCount，quorum 自底向上分层满足）；拓扑感知放置 TopologyAwareWorkloadScheduling 是 alpha v1.36（详 2.3）。

原生 gang 的边界要讲清，否则选型会误判。其一，**beta 默认关**：不开 `GenericWorkload` gate 就没有原生 gang。其二，**内置集成窄**：Job controller 是唯一内置遵循 PodGroup 模式的控制器，Training Operator / Ray 等还要各自接线。其三，**能力不全**：原生 gang 只解决「整组准入」，不提供队列、配额、cohort 借用、公平共享、多集群——这些是 Volcano / Kueue 的完整批能力。所以正确的选型叙事是：原生 gang 把「all-or-nothing」标准化进了上游 API，但「多租户批调度平台」仍由 Volcano / Kueue 提供。

| 维度 | K8S 原生（v1.37.2） | Volcano v1.16.1 | Kueue v0.20.8 |
| --- | --- | --- | --- |
| gang 状态 | beta，GenericWorkload 默认关 | 生产可用，gang plugin | 生产可用，四层互补 |
| 决策单元 | PodGroup（整组快照原子 bind） | 会话式 actions + plugins | Workload 准入（不替换 kube-scheduler） |
| gang 机制 | PreEnqueue quorum + 原子决策 | gang plugin 查 minMember | 配额 admission + TAS + waitForPodsReady + ProvisioningRequest |
| 队列/配额/公平 | 无 | Queue + capacity/proportion + DRF | ClusterQueue + cohort + Fair Sharing |
| 多级 gang | CompositePodGroup alpha v1.37 | SubGroupPolicy 自 v1.14 | Workload Slices beta v0.18 |
| 集成路线 | 上游内置 | 替换调度循环 | kube-scheduler 之上 admission gate |

Kueue 的 gang 路径与 Volcano 不同，值得对照一句：Kueue 不用单一 gang 插件，而是四层互补——配额 admission（所有 podSet 配额一次性预留才 unsuspend）、TAS 放置校验（admission 前确认物理节点/拓扑域放得下）、waitForPodsReady（超时驱逐 + backoff requeue）、ProvisioningRequest（autoscaler 容量校验）（[Kueue, docs](../references.md)，[C]，all_or_nothing 页）。Volcano 是单会话内 gang plugin 查 minMember，Kueue 是准入控制器在 kube-scheduler 之上做 gate——两条路径，同一个 all-or-nothing 目标。

## 4. Volcano v1.16.1 架构与调度循环

Volcano 与 kube-scheduler 的根本区别是什么？它替换调度循环本身，用会话式（session-based）调度取代逐 Pod framework。四组件（[Volcano, docs](../references.md)，[C]，architecture 页）：scheduler（会话式调度）、controllermanager（Queue/PodGroup/VCJob 等 CRD 生命周期）、admission（CRD API 校验 webhook）、vcctl（命令行客户端）。CNCF incubating 项目，v1.16.1 发布于 2026-11-26（教学参照 + 官方实现，2026-11-29 核实）。

```
Volcano 架构与会话调度循环

  vcctl ──> admission(webhook) ──> controllermanager
                                      │ Queue CM / PodGroup CM / VCJob CM
                                      ▼
   ┌──────────────── scheduler（每会话）────────────────┐
   │ open session → snapshot 集群状态                    │
   │   actions 按配置顺序执行：                          │
   │   enqueue → allocate → preempt → reclaim → backfill │
   │      │         │          │         │        │      │
   │      └── plugins 提供算法细节（tiers 分层）──┘      │
   │        gang / drf / priority / predicates /         │
   │        nodeorder / proportion / binpack / ...       │
   │ close session                                       │
   └─────────────────────────────────────────────────────┘
```

**actions 是调度阶段，plugins 是算法细节——两层，别混**。这是 Volcano 最容易被旧材料写错的地方。actions 共五个，每会话按配置顺序执行：enqueue（过滤满足条件的 job 入待调度队列，pending→inqueue）、allocate（预测 + 优化选节点并 bind）、preempt（**同队列内**高优抢占低优）、reclaim（**跨队列**按 queue weight/capacity 回收超出 deserved 的资源）、backfill（回填 pending 任务最大化利用）。默认配置是 `actions: "enqueue, allocate, backfill"`——preempt 与 reclaim 需显式加入才生效。

> **坑**（Volcano actions/plugins，勿混淆）：把 allocate/preempt/reclaim/backfill 当成 plugins、或声称存在「share plugin」，都是错的。触发条件：照搬旧版文档/博客的措辞；现象：混淆调度阶段与算法插件，配置写错。规避：allocate/backfill/preempt/reclaim 是 **actions**；公平由 drf/proportion/capacity/fairshare 等 plugin 承担，**没有名为 share 的 plugin**。v1.16.1 repo `pkg/scheduler/plugins/` 共 **26 个注册 plugin**（factory.go L25-50 的 RegisterPluginBuilder 列）+ util 辅助目录，合计 27 个子目录（教学参照核实；util 不在注册列，勿把子目录数当 plugin 数），常用的是 gang / conformance / DRF / nodeorder / predicates / priority / proportion / binpack。

plugins 为 actions 提供算法细节，按 tiers 分层。与本章相关的几个：gang plugin 检查队列已分配资源能否满足作业运行 minMember 个 Pod（Binding/Bound/Running/Allocated/Succeed/Pipelined 都计入 ready），不足则 evict/回收——这正是 §2 不变式 (3) 的实现侧；conformance plugin 保护 kube-system namespace 的任务不被抢占；priority plugin 在 job 层比 `job.spec.priorityClassName`、task 层比 priorityClassName→createTime→id；DRF/proportion 管多资源公平与队列份额（归 2.2 / 2.4）。

> **坑**（enqueue 与 reclaim/preempt 冲突）：enqueue 拒绝某 PodGroup 入队时，controller 不会为它创建 pending Pod，于是 reclaim/preempt 无 Pod 可操作。触发条件：队列 capacity 不足导致 enqueue gate 拦截；现象：以为开了 reclaim 就能抢回资源，实际作业连 pending Pod 都没有。规避：排查「抢不到资源」先看 enqueue 是否放行，再看 reclaim/preempt 配置（[Volcano, docs](../references.md)，[C]，queueresourcemanagement 页）。

Volcano 与 scheduler framework 的关系要对照清楚。kube-scheduler 的 framework 暴露 PreEnqueue/Filter/Score/Reserve/Permit/Bind 等扩展点（[Kubernetes, scheduling-framework](../references.md)，[C]）；Volcano 的 predicates plugin 约对应 PreFilter/Filter、nodeorder 约对应 Score，但 Volcano 跑的是自己的会话循环，不是 kube-scheduler 的逐 Pod 循环。三条集成路线由此分开：Volcano 替换调度循环；Koordinator 走 scheduler-framework 插件（不替换 kube-scheduler，归 7.1）；Kueue 走 admission 控制器（在 kube-scheduler 之上做准入 gate，§3）。选型时「替不替换 kube-scheduler」是一条硬分界。

**PodGroup CRD 与 gang 声明**。PodGroup 属 `scheduling.volcano.sh/v1beta1`，关键字段（repo `staging/.../scheduling/v1beta1/types.go` L174-231 @v1.16.1 逐字核实，教学参照）：minMember（int32，运行该组的最小成员数，资源不足则一个都不启动——all-or-nothing）、minTaskMember（map，每 task 最小 Pod 数，**已被 subGroupPolicy 覆盖能力并推荐替代**）、queue（默认 `default`，队列不存在则不调度）、priorityClassName、minResources（gang 最小资源量）、networkTopology（配合 HyperNode，归 2.3）、subGroupPolicy（二级分组 gang + 拓扑亲和，subGroupSize 默认 1，多级 gang 自 v1.14）、topologyAffinity（组间拓扑亲和/反亲和）。Job CRD（ `batch.volcano.sh/v1alpha1`）用 `spec.minAvailable` 声明 gang 最小成员。

教学用 PodGroup 片段（教学用，非生产配置；本章算例 $k = 16$ 作业，2 节点 × 8 卡）：

```yaml
apiVersion: scheduling.volcano.sh/v1beta1
kind: PodGroup
metadata:
  name: train-16rank
spec:
  minMember: 16            # 凑齐 16 个 Pod 才整组启动（all-or-nothing）
  minResources:
    nvidia.com/gpu: "16"   # gang 最小资源量：16 GPU
  queue: team-a            # 挂到 team-a 队列（2.2）
  subGroupPolicy:          # 二级分组：2 组各 8（多级 gang 自 v1.14）
    - subGroupSize: 8
```

minMember 与总 Pod 数的关系要讲清：严格 gang 取 minMember = 全部 Pod 数（本章命题 2 的设定）；minMember 小于总 Pod 数时允许部分准入，是弹性作业的语义（弹性编排归 3.2，本章不展开）。代入本章算例： $k = 16$、minMember=16、minResources 16 GPU，池 $C_{\mathrm{cap}} = 20$，准入后 $f = 20 - 16 = 4$；下一个 $k = 16$ 的作业凑不齐 16 张空卡，排队等待，4 卡碎片空闲（ $4/20 = 0.2$，即 20%，式 (4)）——这正是 §2 末「原子性代价」的生产实例。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 队列配额与抢占、饥饿的解法 | 2.2 |
| 拓扑感知放置与碎片空闲 | 2.3 |
| 多资源公平 DRF | 2.4 |
| 作业编排 PodGroup 注入 | 3.1 |
| 弹性作业编排 | 3.2 |
| DP/TP/PP 并行语义 | training 4.1 / 5.1 / 5.3 |
| ring 消息量与通信时间 | gpu 8.1 |

## 总结

本章的心智模型：训练作业的通信语义是 all-or-nothing——集合通信缺一个 rank，其余只能空等，所以准入单元必须是作业而不是 Pod。逐 Pod 调度下死锁可达的充要条件是 Σ(k_i - 1) ≥ C_cap：每个作业各持 k_i - 1 张卡就能填满整池、互相等待；gang 把不变式 a_i ∈ {0, k_i} 加进准入，等于把「占着资源又不完整」这个状态从状态空间里删掉，死锁失去载体。但免死锁不等于免饥饿：4 卡池里 k=4 的大作业可以被 k=1 的小作业流永远挤在门外，解法在优先级/aging/预留而不在 gang 本身；原子性还要付碎片空闲，20 卡池跑 16 卡作业结构性空闲 4 卡（20%）。平台侧，K8S v1.37 原生 gang 已上游化但 beta 默认关且无队列配额，Volcano 用会话式 actions（enqueue/allocate/preempt/reclaim/backfill）加 plugins 两层循环提供完整批能力。下表汇总本章论断与数值，供查阅。

| 论断 | 回指 |
| --- | --- |
| DP/TP/PP 通信语义要求全部 rank 就绪，缺一个其余空等（all-or-nothing）；ring 消息量只取结论不重推 | §1、training 4.1 式 (2)/5.1/5.3 §1 |
| 资源守恒 $\sum a_i + f = C_{\mathrm{cap}}$ 是死锁推导支点 | 式 (1)、§2 |
| 死锁状态可达当且仅当 $\sum (k_i - 1) \ge C_{\mathrm{cap}}$（work-conserving + 不完整不释放） | 式 (2)、命题 1、§2 |
| $C_{\mathrm{cap}} = 3$ 两作业各需 2 无死锁（ $\sum = 2 \lt 3$，空卡必被分走）——旧构造纠正 | §2 坑注、练习 1 |
| gang 原子准入不变式 $a_i \in \lbrace 0, k_i \rbrace$ 消除死锁（反证 + 三段归纳） | 式 (3)、命题 2、§2 |
| 免死锁 $\neq$ 免饥饿： $C_{\mathrm{cap}} = 4$ 大作业 $k = 4$ 对 $k = 1$ 小作业流可永不准入 | 命题 3、练习 3、§2 |
| gang 用碎片空闲 + 排队换死锁消除； $f_{\mathrm{idle}} = C_{\mathrm{cap}} - k \lfloor C_{\mathrm{cap}}/k \rfloor$ | 式 (4)、§2 |
| K8S v1.37 原生 gang beta 默认关（GenericWorkload），生产仍 Volcano/Kueue；原生无队列/配额/公平 | §3 |
| Volcano actions=enqueue/allocate/preempt/reclaim/backfill（非 plugins），无 share plugin | §4 坑注 |
| PodGroup minMember/minResources/subGroupPolicy 声明 gang；多级 gang 自 v1.14 | §4 |

## 练习

1.（计算 · [10]）死锁阈值判定。对下列每组实例，先算 $\sum (k_i - 1)$，再按式 (2) 判断死锁状态是否可达；可达的给出一个分配见证（各 $a_i$）。(a) $C_{\mathrm{cap}} = 4$，作业 $k = (2, 2, 2)$；(b) $C_{\mathrm{cap}} = 4$，作业 $k = (3, 3)$；(c) $C_{\mathrm{cap}} = 3$，作业 $k = (2, 2)$。校验：每组用守恒式 (1) 核对 $\sum a_i + f = C_{\mathrm{cap}}$；(c) 应判「不可达」（ $\sum = 2 \lt 3$，与 §2 坑注一致）。

2.（推导 · [20]）证明命题 1 的必要性方向（gang 死锁命题），再推广。(a) 设死锁状态存在（ $f = 0$ 且所有作业不完整），用守恒式 (1) 写出 $C_{\mathrm{cap}}$ 与 $\sum a_i$ 的关系；(b) 用「不完整 $\Rightarrow a_i \le k_i - 1$」证明 $\sum (k_i - 1) \ge C_{\mathrm{cap}}$；(c) 推广到每 Pod 请求 $g$ GPU（ $g \ge 1$ 整数）：推导满占死锁（ $f = 0$）的必要条件 $\sum (k_i - 1) \cdot g \ge C_{\mathrm{cap}}$，并验证 $g = 1$ 退化为式 (2)。**caveat（必要非充分）**： $g > 1$ 时若 $g$ 不整除 $C_{\mathrm{cap}}$，占用必为 $g$ 的倍数、填不满 $C_{\mathrm{cap}}$， $f = 0$ 不可达——反例 $C_{\mathrm{cap}} = 5$、 $g = 2$、 $k = (2,2,2)$： $\sum (k_i - 1) \cdot g = 6 \ge 5$ 但最多占 4 卡、 $f = 1$；此时死锁判据须推广为 $f \lt g$（碎片不足以容纳任一 Pod）， $g \mid C_{\mathrm{cap}}$ 时充分性才恢复。校验：(b) 与式 (2) 逐字一致；(c) $g = 1$ 特例相等； $g \mid C_{\mathrm{cap}}$ 例 $C_{\mathrm{cap}} = 6$、 $g = 2$、 $k = (2,2,2)$ 见证各持 1 Pod（2 卡）、 $f = 0$（独立 Python 枚举确认反例与正例）。

3.（推导 · [30]）证明命题 3（饥饿见证）。 $C_{\mathrm{cap}} = 4$，大作业 $k = 4$，无穷 $k = 1$ 小作业流，work-conserving gang 准入、无 aging/优先级保障。(a) 构造一个准入序列：任意时刻至少 1 个小作业在跑（小作业时长 2，一个完成立即补一个）；(b) 证明该序列下恒有 $f \le 3 \lt 4$，故大作业永不被准入；(c) 指出哪种机制（优先级 / aging / 为大作业预留）能打破构造，并说明它为何不违反命题 2 的不变式 (3)。校验：(b) 与命题 2 一致——饥饿态里占卡的作业都完整（ $a_i \in \lbrace 0, k_i \rbrace$ 仍成立），死锁消除不变式不被破坏；独立重算 horizon=1000 大作业准入 0 次。

4.（代码 · [30]）教学用，非优化实现：纯 Python 模拟逐 Pod work-conserving 调度与 gang 原子准入。先写出你对 $C_{\mathrm{cap}} = 2$、两作业各需 2 的预测（逐 Pod 是否死锁、gang 完成时刻），再实现：(a) 逐 Pod 轮转分配（每作业封顶 $k_i - 1$）+ work-conserving 回填，断言死锁态 $f = 0$ 且所有作业不完整；(b) gang 准入（ $a_i \in \lbrace 0, k_i \rbrace$，作业跑完释放），断言无死锁、 $t_{\mathrm{job}} = 5$ 时完成时刻为 5 与 10；(c) 对 $C_{\mathrm{cap}} \in \lbrace 2,3,4 \rbrace$、 $k_i \in \lbrace 2,3 \rbrace$ 枚举，断言死锁可达 $\Longleftrightarrow \sum (k_i - 1) \ge C_{\mathrm{cap}}$。校验：(c) 与命题 1 逐实例一致；(a) 见证满足式 (1) 守恒。

## 参考

- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——架构 scheduler/controllermanager/admission/vcctl；actions=enqueue/allocate/preempt/reclaim/backfill（非 plugins）、默认 enqueue,allocate,backfill；plugins gang/conformance/DRF/nodeorder/predicates/priority/proportion/binpack 等 26 个注册 plugin（+util 辅助共 27 子目录）、无 share；gang plugin minMember 检查与 ready 计数；enqueue 与 reclaim/preempt 冲突（§3/§4）
- [Volcano, repo](../references.md)：volcano-sh/volcano v1.16.1（key: volcano-repo），教学参照 + 官方实现，2026-11-26 发布、2026-11-29 核实——PodGroup `scheduling.volcano.sh/v1beta1` types.go L174-231 字段逐字（minMember/minTaskMember/queue/priorityClassName/minResources/networkTopology/subGroupPolicy/topologyAffinity）；多级 gang SubGroup 自 v1.14； `pkg/scheduler/plugins/` 26 注册 plugin（factory.go L25-50）+ util 共 27 子目录；CNCF incubating（§4）
- [Kubernetes, podgroup-scheduling](../references.md)：K8S 原生 gang/PodGroup/Workload API docs（key: k8s-native-gang），[C] 官方规格披露·一手权威，2026-11-29 核实—— `scheduling.k8s.io/v1beta1` Workload/PodGroup beta since v1.37、GenericWorkload gate 默认关；GangScheduling PreEnqueue quorum + 原子决策 + PodGroupPostFilter；CompositePodGroup alpha v1.37；TopologyAwareWorkloadScheduling alpha v1.36；Job controller 唯一内置集成；workload-aware preemption（§3）
- [Kubernetes, scheduling-framework](../references.md)：K8S Scheduler Framework docs（key: k8s-scheduler-framework），[C] 官方规格披露·一手权威，2026-11-29 核实——kube-scheduler 逐 Pod 循环 + 扩展点 PreEnqueue/Filter/Score/Reserve/Permit/Bind；Volcano predicates≈PreFilter/Filter、nodeorder≈Score 对照（§1/§4）
- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——all_or_nothing 四层互补（配额 admission + TAS 放置 + waitForPodsReady + ProvisioningRequest）；与 Volcano gang plugin 路径对照（§3）
- training 4.1（DP/ring all-reduce 式 (2)， $d \to n$ 符号对应）、training 5.1（TP 每层前向 2 次 all-reduce）、training 5.3 §1（PP 相邻 stage 点对点）：纯文字指引，all-or-nothing 并行语义来源，不重推 ring 消息量与 $\alpha\text{-}\beta$ 通信时间（§1）
