# 2.2 队列、配额与抢占（Queues, Quota, and Preemption）

> 两个团队共享 16 张卡，A 队闲着、B 队想借——B 最多能借走几张？A 事后要用，能不能不打招呼就拿回去？本章回答三个问题：配额为什么分层（namespace ResourceQuota 管创建、ClusterQueue 管准入），Volcano 的 guarantee/deserved/capability 与 Kueue 的 cohort 借用各算各的；cohort 借用的守恒律是什么（ $\sum a_i \le \sum q_{\mathrm{quota},i}$，借用零和不创造容量），borrowingLimit/lendingLimit 各卡哪一端；抢占为什么必须整组而非逐 Pod（逐 Pod 抢一个 gang 作业会搁浅 $k-1$ 张卡），以及抢占的 SLO 代价 | 前置：2.1（gang/PodGroup/queue 概念、原子准入不变式）、1.1（extended resources）；下游 2.4（DRF 公平性质）、6.3（限流配额治理）、7.1（混部 reclaim） | 锚点：Kueue 官方 docs（[Kueue, docs](../references.md)，[C] 官方规格披露·一手权威）、kubernetes-sigs/kueue v0.20.8（[Kueue, repo](../references.md)，教学参照 + 官方实现）、Volcano docs（[Volcano, docs](../references.md)，[C]）、K8S Priority/Preemption docs（[Kubernetes, pod-priority-preemption](../references.md)，[C]）、ResourceQuota docs（[Kubernetes, resource-quotas](../references.md)，[C]）——版本与 GA 状态 2026-11-29 一手核实

## 1. 配额层级：从 namespace 到 cohort

ResourceQuota 已经限制了 namespace 的资源请求，为什么还要 ClusterQueue？因为两层管的不是同一件事：ResourceQuota 是**创建时**准入（这个 namespace 还能不能创建 Pod），ClusterQueue 是**调度时**准入（这个作业能不能拿到配额运行）。前者不懂借用、不懂队列公平；后者不阻止 Pod 创建、只 gate 准入。两层叠加，才是多租户配额的完整图景。

配额层级自底向上是一条链（Kueue 侧）：namespace ResourceQuota（创建 gate）→ LocalQueue（namespaced，用户提交入口，指向一个 ClusterQueue）→ ClusterQueue（cluster-scoped 资源池）→ Cohort（ClusterQueue 的借用组）。Volcano 侧对应：PodGroup 通过 `spec.queue` 挂到 Queue，Queue 是 PodGroup 集合与资源划分单位。所谓配额（quota），是指一个租户/队列被允许使用的资源上限；本章用 $q_{\mathrm{quota}}$ 表配额（带下标以区别于裸字母 $q$：inference 9.1 的 $q$ 指 TTFT 预算）。

Kueue 的核心对象有五个（[Kueue, docs](../references.md)，[C]，concepts 页，API 统一 `kueue.x-k8s.io/v1beta2`）：
- Workload：准入单位， `spec.podSets[]` 每项 count+name+template，配额需求 = $\sum$ podSet requests × count。
- LocalQueue：namespaced 入口。
- ClusterQueue：资源池， `resourceGroups[]` 含 coveredResources + flavors，每 flavor/resource 配 nominalQuota/borrowingLimit/lendingLimit。
- ResourceFlavor：资源风味，nodeLabels/nodeTaints/tolerations 映射节点子集，admission 时注入 nodeSelector+tolerations；空 flavor = 同构集群；spot/on-demand/GPU 型号各是一个 flavor。
- Cohort：独立 CRD，借用组，层级 CohortTree 用 parentName。

版本注：v1beta2 在 v0.15 供 serving、v0.16 转 storage、v0.17 停 v1beta1；Cohort CRD 与 LendingLimit 均 GA v0.17；安装推荐 K8S 1.34+（教学参照 + 官方实现，2026-11-29 核实）。

Workload 的配额需求按 podSet 逐项累加。以一个 16 rank 训练作业为例：podSets 两项——leader（count=1，每 Pod 请求 1 GPU）与 worker（count=15，每 Pod 请求 1 GPU），配额需求 = $1 \times 1 + 15 \times 1 = 16$ GPU。准入时 Kueue 为全部 podSet 一次性预留配额，预留成功才 unsuspend 作业——这是 Kueue 四层 gang 的第一层（2.1 §3）；Partial Admission 须显式开启才允许缩容准入，默认不允许「先起一半」。

**本章设定**。平台版本 K8S v1.37.2 / Volcano v1.16.1 / Kueue v0.20.8，均 2026-11-29 核实。贯穿数值例：cohort 借用取两队列、各 nominalQuota 8 GPU、合计 $C_{\mathrm{cap}} = 16$ GPU 的同构池，单资源 GPU（多资源主导份额 DRF 归 2.4）；优先级例取 $p_{\mathrm{prio}}$ 1000（高）/100（低）。

符号声明（本书符号约定 §4.3）： $q_{\mathrm{quota},i}$ = 队列 $i$ 的 nominalQuota； $b_i$ = borrowingLimit（未设 = 可借 cohort 全部，记 $+\infty$）； $\ell_i$ = lendingLimit（未设 = 可借出全部）； $a_i$ = 队列 $i$ 当前已准入用量； $w_i$ = 队列 weight（proportion，式 (1)）； $\Delta$ = 单次准入增量（命题 1 证明局部量，与 weight $w_i$ 区分）； $C_{\mathrm{cap}}$ = 集群总资源（带下标以区别于裸字母 $C$：inference 9.1 的 $C$ 指并发；另注意 7.1/7.3 混部章的 $C_{\mathrm{cap}}$ 指在线 request 容量，与本章含义不同，跨章不可互代）； $p_{\mathrm{prio}}$ = 优先级值（区别于故障率 $p_{\mathrm{fail}}$）； $k$ = gang 作业 rank 数； $m$ = 队列数。官方 docs 的 CPU 例（9+12）随文引用作机制锚，不与本章 GPU 算例混算。

## 2. Volcano queue：guarantee / deserved / capability

一个队列到底能拿到多少资源？Volcano 的 Queue 用三级资源刻画份额，三级满足 guarantee $\le$ deserved $\le$ capability（[Volcano, docs](../references.md)，[C]，concepts/queue 页）。所谓 guarantee，是指预留量，他队不可用；所谓 deserved，是指期望量，超出部分可被他队 reclaim；所谓 capability，是指硬上限，未设则等于 realCapability = 集群总量 − 他队 guarantee 之和。正例：队列 guarantee 4、deserved 8、capability 12，则它保底 4 卡、期望 8 卡、最多 12 卡。反例：把 deserved 当硬上限——deserved 之上的资源可被 reclaim，不是保证。代入本章算例算 realCapability： $C_{\mathrm{cap}} = 16$ 卡、他队 guarantee 4 卡、本队 capability 未设，则 capability = $16 - 4 = 12$ 卡——硬上限随他队预留自动收缩，无需手工维护。

deserved 怎么定？两个互斥的 plugin 各给一套算法。capacity plugin 显式配 deserved，按资源类型标量（异构集群友好）；proportion plugin 按 weight 比例自动算：

$$
\mathrm{deserved}_i = \frac{w_i}{\sum_{j=1}^{m} w_j} \cdot C_{\mathrm{cap}} \qquad (1)
$$

**符号**： $w_i$ 队列 $i$ 的 weight； $C_{\mathrm{cap}}$ 集群总资源； $m$ 队列数。代入本章算例： $C_{\mathrm{cap}} = 16$、两队列 weight 1:3，则 deserved 分别为 $16 \times 1/4 = 4$ 与 $16 \times 3/4 = 12$。proportion 随集群伸缩自动重算，且若算出的 deserved 大于队列待调度 PodGroup 总请求，则取请求量（避免过预留）。capacity 与 proportion **互斥**，不能同用。版本史（GitHub release notes 核实）：弹性队列容量调度（deserved）v1.9 引入，**v1.10.0 起 capacity 为默认队列管理插件**，升级须为 queue 设 deserved。

capacity 的标量优势在异构集群一眼可见。设 A100 共 8 卡、ORG1:ORG2 按 1:3 分，V100 共 8 卡、按 1:1 分：capacity 直接配 A100 deserved 2/6、V100 deserved 4/4，两种资源各按各的比例。proportion 只有一个 weight 百分比，无法表达「A100 按 1:3 但 V100 按 1:1」——这正是 capacity 从 proportion 解耦的设计动机（repo `docs/design/capacity-scheduling.md` @v1.16.1，教学参照）。

reclaim 与 preempt 是 Volcano 回收资源的两个 action（2.1 §4），作用域不同：preempt 在**同队列内**高优抢低优；reclaim **跨队列**回收超出 deserved 的资源。代入：队列 A deserved 8 却用了 12（超 4），队列 B 待调度，reclaim 把 A 超出的 4 卡回收给 B。层级队列约束：子队 deserved 之和 = 父队 deserved，子 capability $\le$ 父 capability。v1.16 新增 NamespaceQueue（命名空间级队列， `spec.allowedNamespaces` 授权挂到 cluster Queue， `parent: cluster/<name>`，初始仅 hierarchical capacity 支持、不可与 proportion 同用）与 fairshare plugin（按 namespace 累计 resource-seconds、指数衰减半衰期默认 240min，影响 pending 排序/enqueue gate，**不抢占运行中 job**，补 DRF「当前资源公平」之不足）。

教学用 Queue 片段（教学用，非生产配置；本章算例 16 GPU 池）：

```yaml
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata:
  name: team-a
spec:
  weight: 1                # proportion 用；与 capacity 互斥
  guarantee:
    resource:
      nvidia.com/gpu: "4"  # 预留 4 卡，他队不可用
  capability:
    nvidia.com/gpu: "12"   # 硬上限 12 卡
  reclaimable: true        # 超出 deserved 可被他队 reclaim
```

## 3. Kueue cohort 借用：守恒与两端上限

B 队闲着、A 队想扩容，A 最多能借走多少？答案受三个约束同时管：cohort 总量守恒、A 自己的 borrowingLimit、B 的 lendingLimit。下面先立守恒命题，再算两端上限。

Kueue 的借用语义（[Kueue, docs](../references.md)，[C]，cluster_queue 页）：一个 Workload 能准入，当且仅当它 (i) 用本队未用的 nominalQuota 就放得下；或 (ii) 用 cohort 未用 nominalQuota 之和也放得下，且不超过本队未用 nominalQuota + borrowingLimit。borrowingLimit 未设 = 可借 cohort 全部 nominal 之和；lendingLimit 限制本队借出量（stable since v0.17）。要强调一句：无论走 (i) 还是 (ii)，cohort 守恒（下式 (2)）都是硬约束——本队 nominal 若已被他队借走，「用本队未用 nominal 放得下」也须先经 reclaim 腾回，不能把 cohort 总量撑超。借用是零和转移，不是额外容量。

**命题 1**（cohort 守恒与借用上限）：在无抢占的准入模型下，任何可达准入状态满足两条不变式——

$$
\sum_{i=1}^{m} a_i \le \sum_{i=1}^{m} q_{\mathrm{quota},i} \qquad (2)
$$

$$
a_i \le q_{\mathrm{quota},i} + b_i \qquad (3)
$$

即 cohort 总用量不超过总 nominal（借用零和，不创造容量），且每队用量不超过自身 nominal 加 borrowingLimit。**证明**（对准入事件归纳，三段）：**基例**——初始所有 $a_i = 0$，式 (2)(3) 显然成立。**保持**——一次准入给某队 $i$ 增加用量 $\Delta$，准入检查要求 $\Delta$ 放得进 cohort 剩余（ $\sum a + \Delta \le \sum q_{\mathrm{quota}}$，保持式 (2)）且 $a_i + \Delta \le q_{\mathrm{quota},i} + b_i$（保持式 (3)）；不满足则拒绝准入，状态不变。**终止**——任意有限准入序列后两式成立。∎ 代入本章算例：两队列各 nominal 8， $\sum q_{\mathrm{quota}} = 16$；无论怎么借， $\sum a_i \le 16$ 恒成立——B 借走 A 的 4 卡，A 的可用就少 4 卡，总量不变。

> **提点**：式 (2) 是「借用」与「超卖」的分界。借用是 cohort 内的零和转移（A 多用 = B 少用），不增加总容量；超卖（混部 reclaim，7.1）才把在线未用资源额外释放给离线。两者含义不同，本章只算借用。

lendingLimit 卡的是借出端，且是**准入时**的上限，不是状态不变式。官方例（[Kueue, docs](../references.md)，[C]，docs 原例）：team-a nominal 9 CPU、team-b nominal 12 CPU 同 cohort；team-b 设 lendingLimit=1，则 team-a 最多准入 $9 + 1 = 10$ CPU——即使 team-b 全闲，也只能借出 1 CPU。lendingLimit 未设则可借出全部（team-a 可达 $9 + 12 = 21$ CPU）。borrowingLimit 卡借入端：team-a 设 borrowingLimit=1，则 team-a 最多 $9 + 1 = 10$ CPU。两端上限独立生效，取更紧的那个。

那借出方的 nominal 怎么保障？靠**准入排序 + reclaim**，而非一条「已借 $\le$ 当前可借池」的状态不变式。官方机制（docs 转述）：若 team-b 有 pending Workload 且 team-a 已用尽自身 nominal，Kueue 会先准入 team-b 的 Workload、再准入 team-a 的新 Workload——以此保证 team-b 的 nominalQuota 被满足。换言之，lendingLimit 在准入时限制借出量，借出方事后要用时靠排序优先与 reclaimWithinCohort 拿回，而不是禁止借入方持有。

**推论**（lendingLimit=0 禁借用）：若所有队列 $\ell_i = 0$，则任何队列只能使用自身 nominalQuota，借用不可能。**证明留作练习 2**。

把两端上限落到本章算例的两阶段（均已独立 Python 重算）。设队列 A nominal 8、 $\ell_A = 2$；队列 B nominal 8、 $b_B = 4$。

```
cohort team-ab（16 GPU = nominal 8 + 8）

  team-a-cq                    team-b-cq
  nominal 8                    nominal 8
  lendingLimit = 2             borrowingLimit = 4
  （最多借出 2，留 6 给自己）   （最多借入 4）

  phase1: a_A = 0, a_B = 8 + min(4, 2) = 10
          B 借 2（受 ℓ_A=2 限，非 b_B=4）
  phase2: A 提交 6 卡作业，自有可用 8 − 2 = 6
          a_A = 6, a_B = 10 → Σa = 16 = Σq_quota 守恒饱和
          A 无需 reclaim 直接准入
```

阶段一：A 闲（ $a_A = 0$），B 想扩容。B 的上限 = 自身 nominal 8 + 可借量；可借量 = $\min(b_B, \text{A 的可借出}) = \min(4, \min(\ell_A, 8 - a_A)) = \min(4, 2) = 2$。所以 B 最多准入 $8 + 2 = 10$，不是 12——lendingLimit 替 A 保留了 6 卡。阶段二：A 提交 6 卡作业，A 自有可用 $8 - 2 = 6$（已借出 2），cohort 用量 $10 + 6 = 16 \le 16$，A 直接准入、无需 reclaim， $\sum a = 16$ 守恒饱和。对照：若 $\ell_A$ 未设，B 可借 $\min(4, 8) = 4$、准入 12；此时 A 的 6 卡作业会使 cohort 用量 $12 + 6 = 18 > 16$，被守恒式 (2) 挡住，A 必须 reclaim（reclaimWithinCohort）从 B 拿回 2 卡（B $12 \to 10$）才能准入。**lendingLimit 的价值正是用准入时的借出上限，换借出方事后免 reclaim 的确定性**。

另有四件独立特性，各管一段：
- queueingStrategy 决定排队序：StrictFIFO（旧 Workload 阻塞新）/ BestEffortFIFO（默认，不阻塞放得下的新 Workload），均先 priority 后 creationTimestamp。
- flavorFungibility 的 preference 默认 BorrowingOverPreemption（先借再抢）。
- Cohort 层级（CohortTree，parentName，GA v0.17）支持嵌套借用，cohort 级 nominalQuota 是额外共享池。
- Elastic Workloads / Workload Slices（beta v0.18）允许动态扩缩不重排队（弹性编排归 3.2 / 4.1）。

借用按资源逐项独立计算。上面 16 卡池只有 GPU 单资源；多资源 cohort 里 GPU 与 CPU 各有自己的 nominalQuota 与 borrowing/lending 上限，一个 Workload 须**所有资源同时放得下**才准入——GPU 借得到不等于 CPU 借得到，任一资源触顶即整体阻塞。多资源下「谁的份额说了算」的公平问题正是 DRF 的主导份额（dominant share），性质与证明归 2.4，本章只立单资源守恒。

## 4. 优先级与抢占：从逐 Pod 到整组

抢占的优先级从哪来？K8S PriorityClass 是一个非命名空间对象，值为 32-bit 整数（范围 $[-2147483648, 1000000000]$），Pod 通过 `priorityClassName` 引用（[Kubernetes, pod-priority-preemption](../references.md)，[C]，stable since v1.14）。两个系统级关键字：system-cluster-critical=2000000000、system-node-critical=2000001000（v1.37 值），高于一切用户优先级。globalDefault 全局唯一（未显式设 priority 的 Pod 取它）；preemptionPolicy: Never（stable since v1.24）让 Pod 排队优先但不抢占别人。优先级与 QoS 正交——高优先级不等于 Guaranteed。

原生抢占流程分四步：pending Pod P 找不到可调度节点 → 找一个「移除若干低优 Pod 后 P 可调度」的节点 → 优雅驱逐那些低优 Pod（graceful termination，terminationGracePeriodSeconds 默认 30s）→ 把 P 的 `status.nominatedNodeName` 设为该节点（**不保证**最终落该节点）。限制要记牢：PDB 是 best-effort（可被违反）；**无跨节点抢占**；inter-pod affinity 指向低优 Pod 时不抢占。ResourceQuota 的 PriorityClass scope 可限制高优 Pod 创建（多租户防滥用，[Kubernetes, resource-quotas](../references.md)，[C]）。

**逐 Pod 抢占撞上 gang 会搁浅资源**。这是本章与 2.1 的关键交互。原生 kube-scheduler 逐 Pod 抢占：从一个 $k$ rank 的 gang 作业里驱逐 1 个 Pod，作业立刻不完整，剩下 $k-1$ 个 Pod 仍占着卡却跑不动（集合通信等所有 rank，2.1 §1）。搁浅分数

$$
\frac{k-1}{k} \qquad (4)
$$

代入： $k = 8$，驱逐 1 个 Pod 搁浅 $7/8 = 0.875$（87.5%）的作业资源； $k = 2$ 搁浅 $1/2$（50%）。若 controller 在 $t_{\mathrm{recreate}} = 60$ s 后重建该 Pod，搁浅的 GPU·时间 = $(k-1) \cdot t_{\mathrm{recreate}} = 7 \times 60 = 420$ GPU·s——7 张卡白等 60 秒。

**命题 2**（整组抢占无搁浅）：gang 感知的抢占以整组为受害者单元（或驱逐到低于 minMember 触发 gang 回滚），维持 2.1 不变式 $a_i \in \lbrace 0, k_i \rbrace$，则抢占后不存在部分持有， $k$ 张卡一次性释放。**证明**（要点）：由不变式，任何作业要么持有全部 $k$ 卡、要么 0 卡；整组驱逐把 $a_i$ 从 $k_i$ 置 0，释放全部 $k$ 卡，无 $k-1$ 张搁浅；逐 Pod 驱逐产生 $a_i = k_i - 1 \notin \lbrace 0, k_i \rbrace$，违反不变式，正是搁浅的来源。∎

三个平台的抢占粒度由此分开：Kueue 的抢占单元是 Workload（整个准入单位，含全部 podSet），**天然 gang 一致**；Volcano 的 preempt/reclaim 驱逐 task，但 gang plugin 会把跌破 minMember 的组回滚（2.1 §4），净效果整组释放；原生 kube-scheduler 逐 Pod，需 workload-aware preemption（v1.37 PodGroup 可作抢占发起者/受害者，2.1 §3）才 gang 一致。选型时「抢占粒度是不是整组」是一条硬指标。

Kueue 的抢占三算法（[Kueue, docs](../references.md)，[C]，preemption 页）：Classic Preemption（同队低优，或 cohort 内超 nominal 的队；候选排序借用队→最低 priority→最近 admitted；反向贪心最小化受害者集合）、Fair Sharing（按 Dominant Resource Share 加权，stable since v0.7，文档附「两 workload 不会互相抢占」证明——DRF 理论直接落地，性质归 2.4）、Configurable Preemptions（alpha v0.20，PreemptionConfig CRD 自定义触发与候选）。ClusterQueue 的 preemption 字段：reclaimWithinCohort（Never/LowerPriority/Any，决定能否抢 cohort 内超 nominal 的队）、borrowWithinCohort（policy+maxPriorityThreshold，仅 Classic）、withinClusterQueue（Never/LowerPriority/LowerOrNewerEqualPriority）。WorkloadPriorityClass 独立于 Pod priority（label `kueue.x-k8s.io/priority-class`），让准入优先级与调度优先级解耦。

**抢占的 SLO 代价**。被抢作业的成本 = grace 等待 + 重新排队 + 重启 + 丢失最近 checkpoint 之后的进度（checkpoint 间隔数学归 training 7.4，本章不展开）。inference 8.5 §4 讲过：serving 侧的 grace period 是同类缓冲窗口——DeepInfer decode 实例收到 shutdown 通知后进入 1 min grace 窗口，窗口末把未完成请求连同 KV 一次性转发，暴露 downtime 随剩余序列长线性增长（inference 8.5 式 (6)，不重推）；K8S 的 terminationGracePeriodSeconds 是平台侧的对应窗口。代入量级：一个 $k = 8$ 的训练作业被抢，grace 30s + 重排队 + 重启分钟级，SLO 缺口远超 inference 8.5 的 TPOT 20ms 量级——**抢占是吞吐/公平工具，不是延迟工具**。在线 serving 应靠 PDB + 优先级保护避免被抢，而非依赖抢占后恢复。

两个 grace 窗口含义不同，别混用：terminationGracePeriodSeconds（默认 30s）是平台侧驱逐缓冲，给受害进程保存状态、退出的时间；DeepInfer 的 1 min 是 serving 侧请求迁移缓冲，用来把未完成请求连同 KV 转发续跑。前者保「退出体面」，后者保「请求不丢」，数值与目的都不可互换。

整组抢占的释放过程（本章算例 16 GPU 池，独立重算确认）：B 队 $p_{\mathrm{prio}} = 1000$ 需 8 卡，A 队 $p_{\mathrm{prio}} = 100$ 持有 12 卡（nominal 8 + 借 4）。cohort 空闲 $16 - 12 = 4$，B 需 8 还差 4；reclaimWithinCohort=Any 允许从超 nominal 的 A 回收 4 卡（A $12 \to 8$），B 准入 8， $\sum a = 8 + 8 = 16$ 守恒。整组释放 4 卡、无搁浅；若逐 Pod 从 A 的某个 gang 作业抢 1 卡，则搁浅该作业 $k-1$ 卡（式 (4)），释放效果反而更差。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| gang 原子准入与不变式 | 2.1 |
| 多资源主导份额 DRF 公平性质 | 2.4 |
| 混部 reclaim 与超卖 | 7.1 |
| 弹性作业编排 | 3.2 / 4.1 |
| serving 侧 grace 窗口与迁移 | inference 8.5 |
| checkpoint 间隔数学 | training 7.4 |

## 总结

本章的心智模型：多租户配额是分层准入——ResourceQuota 管创建、ClusterQueue 管调度准入，而 cohort 借用只是零和转移：Σa_i ≤ Σq_quota,i 恒成立，借来的卡不是新容量。两端上限各卡一头：borrowingLimit 限借入、lendingLimit 限借出，算例里 A 队 lendingLimit=2 让 B 队最多准入 8 + 2 = 10 卡而非 12，换来的是 A 事后 6 卡作业免 reclaim 直接准入。抢占必须整组：逐 Pod 从 k=8 的 gang 作业抢 1 个 Pod，剩下 7 张卡搁浅 87.5%，重建等 60 s 就是 420 GPU·s 的空转；整组驱逐维持 a_i ∈ {0, k_i} 不变式，k 张卡一次性释放。机制上这是因为集合通信的 all-or-nothing 让部分持有等于零产出，所以「抢占粒度是不是整组」是选型硬指标，而抢占本身是吞吐/公平工具、不是延迟工具。下表汇总本章论断与数值，供查阅。

| 论断 | 回指 |
| --- | --- |
| 配额分层：ResourceQuota 管创建、ClusterQueue 管准入；前者不懂借用 | §1 |
| Kueue 五对象 Workload/LocalQueue/ClusterQueue/ResourceFlavor/Cohort，API v1beta2，LendingLimit GA v0.17 | §1 |
| Volcano 三级 guarantee $\le$ deserved $\le$ capability；capacity 与 proportion 互斥，capacity v1.10 默认 | §2、式 (1) |
| proportion deserved 按 weight 比例；capacity 按资源标量（异构 A100 1:3 / V100 1:1） | 式 (1)、§2 |
| cohort 守恒 $\sum a_i \le \sum q_{\mathrm{quota},i}$ + 借用上限 $a_i \le q_{\mathrm{quota},i} + b_i$（准入归纳证明） | 式 (2)(3)、命题 1、§3 |
| lendingLimit 是准入时借出上限（非状态不变式）；借出方 nominal 靠准入排序 + reclaim 保障 | §3、官方 9/12 例 |
| lendingLimit=0 禁借用（证明留作练习 2）； $\ell_A=2$ 使 B 最多 10、A 免 reclaim | §3 推论、练习 2 |
| 逐 Pod 抢 gang 作业搁浅 $(k-1)/k$； $k=8$ 搁浅 87.5%、420 GPU·s | 式 (4)、§4 |
| 整组抢占维持 $a_i \in \lbrace 0, k_i \rbrace$ 无搁浅；Kueue Workload 粒度天然 gang 一致 | 命题 2、§4 |
| 抢占是吞吐/公平工具非延迟工具；grace 窗口见 inference 8.5 §4 不重推 | §4 |

## 练习

1.（计算 · [10]）借用上限直代。cohort 两队列各 nominal 8 GPU（ $\sum q_{\mathrm{quota}} = 16$），A 闲（ $a_A = 0$）。(a) $\ell_A = 2$、 $b_B = 4$，求 B 最多准入几卡；(b) $\ell_A$ 未设、 $b_B = 4$，求 B 最多准入几卡；(c) $\ell_A = 2$、 $b_B$ 未设，求 B 最多准入几卡。校验：每问用守恒式 (2) 核对 $\sum a_i \le 16$；(a) 应得 10（受 $\ell_A$ 限而非 $b_B$），与 §3 阶段一一致。

2.（推导 · [20]）证明 §3 推论（lendingLimit=0 禁借用）。设所有队列 $\ell_i = 0$。(a) 写出队列 $i$ 准入时的可借量表达式（借入端受 $\min(b_i, \sum_{j \ne i} \min(\ell_j, \max(0, q_{\mathrm{quota},j} - a_j)))$ 限）；(b) 代入 $\ell_j = 0$ 证明可借量恒为 0，故 $a_i \le q_{\mathrm{quota},i}$；(c) 说明此时命题 1 的式 (3) 退化为 $a_i \le q_{\mathrm{quota},i}$（ $b_i$ 失效）。校验： $\ell_j = 0 \Rightarrow \min(\ell_j, \cdot) = 0$，可借池为 0；与练习 1(a) 的 $\ell_A = 2$ 情形对照（可借量随 $\ell$ 单调）。

3.（推导 · [30]）整组 vs 逐 Pod 抢占搁浅计算。一个 $k$ rank gang 作业占 $k$ 卡。(a) 推导逐 Pod 驱逐 1 个 Pod 的搁浅分数 $(k-1)/k$；(b) 设 controller 在 $t_{\mathrm{recreate}}$ 后重建该 Pod，推导搁浅 GPU·时间 $(k-1) \cdot t_{\mathrm{recreate}}$，代入 $k = 8$、 $t_{\mathrm{recreate}} = 60$ s；(c) 用命题 2 说明 Kueue 的 Workload 粒度抢占为何结构性消除搁浅。校验：(a) $k = 2$ 退化为 $1/2$（50%）；(b) $7 \times 60 = 420$ GPU·s；(c) 整组驱逐后 $a_i = 0 \in \lbrace 0, k_i \rbrace$，无部分持有。

4.（代码 · [30]）教学用，非优化实现：纯 Python 模拟 cohort 准入。先写出你对 §3 阶段一 B 最大准入的预测，再实现准入检查（cohort 守恒 $\sum a + \Delta \le \sum q_{\mathrm{quota}}$ + 借用上限 $a_i + \Delta \le q_{\mathrm{quota},i} + b_i$ + 可借池 $\sum_{j \ne i} \min(\ell_j, \max(0, q_{\mathrm{quota},j} - a_j))$， $\Delta$ 为单次准入增量），重放 §3 两阶段（ $\ell_A = 2$、 $b_B = 4$），断言每次准入后守恒式 (2) 成立、阶段二 A 准入 6 无需 reclaim。校验：阶段一 B 最大 10、阶段二 $\sum a = 16$；与命题 1 逐事件一致。

## 参考

- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——ClusterQueue nominalQuota/borrowingLimit/lendingLimit（GA v0.17）+ 层级 CohortTree；借用三条件与官方 9/12 CPU 例（lendingLimit=1→10、borrowingLimit=1→10、未设→21）；借出方 nominal 靠准入排序保障（docs 转述）；preemption 三算法 Classic/Fair Sharing/Configurable + reclaimWithinCohort/borrowWithinCohort/withinClusterQueue；WorkloadPriorityClass；queueingStrategy StrictFIFO/BestEffortFIFO；API v1beta2（v0.15 serving/v0.16 storage/v0.17 停 v1beta1）；Elastic Workloads beta v0.18（§1/§3/§4）
- [Kueue, repo](../references.md)：kubernetes-sigs/kueue v0.20.8（key: kueue-repo），教学参照 + 官方实现，2026-11-26 发布、2026-11-29 核实——Cohort CRD/LendingLimit GA v0.17、HierarchicalCohorts GA v0.17；Configurable Preemptions alpha v0.20；CHANGELOG-0.15/0.16.md v1beta2 版本史（§1/§3）
- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——Queue guarantee/deserved/capability 三级、realCapability、weight/reclaimable/priority/parent；capacity v1.9 引入/v1.10 默认、与 proportion 互斥；proportion 动态重算与过预留截断；NamespaceQueue v1.16、fairshare 半衰期 240min；reclaim 跨队列/preempt 同队列（§2）
- [Volcano, repo](../references.md)：volcano-sh/volcano v1.16.1（key: volcano-repo），教学参照 + 官方实现，2026-11-26 发布、2026-11-29 核实—— `docs/design/capacity-scheduling.md` capacity 从 proportion 解耦、按资源标量配 deserved（A100/V100 异构例）；Queue CRD 字段（§2）
- [Kubernetes, pod-priority-preemption](../references.md)：K8S Pod Priority/Preemption docs（key: k8s-priority-preemption），[C] 官方规格披露·一手权威，2026-11-29 核实——stable v1.14；PriorityClass 32-bit int、system-cluster-critical=2000000000/system-node-critical=2000001000；globalDefault 唯一；preemptionPolicy Never stable v1.24；抢占四步流程 nominatedNodeName 不保证落点；PDB best-effort、无跨节点抢占、priority 与 QoS 正交（§4）
- [Kubernetes, resource-quotas](../references.md)：K8S ResourceQuota docs（key: k8s-resource-quotas），[C] 官方规格披露·一手权威，2026-11-29 核实——namespace 级配额、PriorityClass scope 限制高优 Pod 创建（多租户防滥用）；配额层级 namespace ResourceQuota → ClusterQueue（§1/§4）
- [Kubernetes, podgroup-scheduling](../references.md)：K8S 原生 gang/workload-aware preemption docs（key: k8s-native-gang），[C] 官方规格披露·一手权威，2026-11-29 核实——v1.37 PodGroup 可作抢占发起者/受害者，逐 Pod 抢占需 workload-aware 才 gang 一致（§4，2.1 §3 互证）
- inference 8.5 §4（grace period 1 min 一次性转发剩余 KV、暴露 downtime 随剩余序列长线性增长，式 (6)）：纯文字指引，抢占 SLO 代价的 serving 侧对照，不重推迁移时间（§4）；training 7.4（checkpoint 间隔数学）：纯文字指针，被抢作业丢失进度的成本来源（§4）
