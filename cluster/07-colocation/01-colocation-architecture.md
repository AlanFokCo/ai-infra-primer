# 7.1 在离线混部架构（Online-Offline Colocation Architecture）

> 在线推理白天满载、深夜空转，离线训练恰好相反：同一批机器能不能白天跑推理、深夜填训练，把利用率从两成拉到六成？本章讲单机混部的平台机制：Koordinator v1.8.0 的 QoS 五类与 batch-cpu/mid-cpu 扩展资源、可超卖量的守恒计算（命题 1）、N-sigma 峰值预测，Katalyst v0.5.52 的动态超卖比与整机潮汐对照，在线优先的分级让渡，以及利用率提升数字各自测的是什么 | 前置：1.1（extended resources 整数语义）、1.2（GPU 共享策略）、2.2（优先级与抢占）、inference 8.5 §7（训推共调度，集群间配额视角，本章只引用不重推）；下游 7.2（干扰隔离）、7.3（利用率与潮汐）、8.3（容量成本） | 锚点：[Koordinator, docs](../references.md)（[C] 官方规格披露·一手权威，v1.8）、[Koordinator, repo](../references.md)（教学参照·官方实现，v1.8.0）、[Katalyst, docs](../references.md)（[C]）、[Katalyst, repo](../references.md)（教学参照，v0.5.52）、[ByteDance, Katalyst 博客](../references.md)（[C] 企业披露）、[Alibaba, 混部博客](../references.md)（[C] 企业披露）、[Bashir et al., 2021](../references.md)（[B] 无 arXiv）、[Verma et al., 2015](../references.md)（[B] 无 arXiv）、[Weng et al., 2022](../references.md)（[B] 无 arXiv）、[Li et al., 2026](../references.md)（[B] 无 arXiv）——repo@tag 与官方 docs 2026-11-29 一手核实

## 1. 三个问题与本章设定

一台 96 核的机器，在线推理 request 了 80 核，实际只用掉 20 核。剩下的 60 核能不能交给离线训练，又不把在线的 P99 延迟拖垮？这就像包下一整层会议室却只坐了一个角落：空位可以让给外面排队的人，但原来的主人随时回来，就得让座。混部要解决的正是「让座规则怎么写」。

第二个问题是两条平台路线的分歧：Koordinator 把这部分资源记成 `kubernetes.io/batch-cpu`，Katalyst 却直接把节点 allocatable 放大 2.5 倍——同一份闲置，为什么记法不同？第三个问题更实际：混部宣称把利用率从 23% 拉到 60%，这究竟是「在线 + 离线叠加」，还是把同一份资源算了两遍？

三个问题分别落在 §3（QoS 与扩展资源）、§4（可超卖量怎么算）、§5（Katalyst 对照），利用率数字各自测什么在 §7 逐条说清。本章主线：混部把什么资源、以什么名义超卖出去（§3-§5），超卖量怎么算才守恒（§4 命题 1），在线优先怎么兜底（§6），利用率提升怎么记才不重复计算（§7）。

**本章设定**（混部架构对比章，多平台参数在此一次说清，全章都用这一组数字）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台版本 | K8S v1.37（stable 1.37.2）；Koordinator v1.8.0（CNCF Sandbox）；Katalyst v0.5.52（需 KubeWharf enhanced K8S） | [Koordinator, repo](../references.md) + [Katalyst, repo](../references.md)，2026-11-29 核实 |
| 算例节点（CPU 混部） | 单节点 allocatable 96 核；在线 request 容量 $C_{\mathrm{cap}}$ = 80 核；在线 CPU 利用率 $u_{\mathrm{CPU}}$ = 0.25（usage 20 核）；安全系数 $s_{\mathrm{safe}}$ = 0.8 | 教学假设（显式标注，非披露值） |
| 算例节点（GPU 利用率） | 在线 GPU request 容量 $C_{\mathrm{cap}}$ = 100 GPU；在线 GPU 利用率 $u_{\mathrm{GPU}}$ = 0.06（ASI 在线推理 SM 中位 6%） | [Li et al., 2026](../references.md)（SM 中位，§4.3） |
| 预测参数 | usage 均值 20 核、标准差 $\sigma$ = 5 核、N-sigma 倍数 $z$ = 3 | 教学假设（§4.2） |
| 利用率一手数字 | ByteDance 23%→60% / Alibaba 10%→45% / 混部 CPU >50% / Google 可用 CPU +10-16% / Borg ~20% 工作负载在 reclaimed | §7 逐条标明各自测什么，不能直接相比 |

符号区分（本书符号约定 §4.3）： $u_{\mathrm{GPU}}$ = 在线 GPU 利用率，指 GPU 忙碌时间占比（0-1）； $u_{\mathrm{CPU}}$ = 在线 CPU 利用率（CPU usage / request，0-1），与 $u_{\mathrm{GPU}}$ 结构相同、只是资源不同。同一字母 $u$ 在不同章指不同的量，下标把它们分开：inference 8.5 的 quota 利用率是 $u_{\mathrm{quota}}$ 、9.1 的时价是 $u_P/u_D$ ，与本章的 GPU/CPU 利用率各是各的量。 $C_{\mathrm{cap}}$ = 在线 request 容量，指在线 Pod 的 request 之和，不是 inference 9.1 的并发 $C$ ；cap 下标把容量与并发 $C$ 分开。CPU/GPU 实例在各自小节注明资源类型。2.2/8.2/8.3/10.2 的 $C_{\mathrm{cap}}$ 则指集群总容量，与本章的在线 request 容量不是一个意思，不能互相代入。 $s_{\mathrm{safe}}$ = 安全系数（0-1，reclaim 折扣）； $\sigma$ = usage 标准差； $z$ = N-sigma 倍数（官方文档记 $N$ ，全书 $N$ 已表示参数量，所以这里写 $z$ ）； $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet GPU 总数 / 节点数。全书 $n$ 表示 rank 数，所以这里的计数都带下标； $\rho$ 表示排队利用率、 $q_{\mathrm{quota}}$ 表示配额、 $G$ 表示 goodput 时间占比，沿用全书统一含义；字节数直接写「字节」。

> **说明**：训推共调度的 serving 侧视角（推理昼夜摆动、ready 机池缓冲）inference 8.5 §7 已经讲过，本章不重推弹性触发与 SLO 伸缩；GPU 共享的硬件切分与算力守恒见 1.2（命题 1-3），MIG 硬件机制归 gpu 11.1；优先级抢占的原生机制见 2.2，本章只讲混部侧的在线优先接线。代码只到配置级（Koordinator ColocationProfile / SLO ConfigMap / Katalyst NodeOvercommitConfig 片段）。数值全部来自官方披露或显式标注的教学假设（本书验证约定 §6.2）；「实测」项讲机制、引官方披露，不是新跑 benchmark。教学配置都标「教学用，非生产配置」。

## 2. 混部动机：在线昼夜摆动与离线填空

为什么不直接给在线和离线各买一批机器？因为两类负载的忙时恰好错开。在线推理跟着用户作息走：白天高峰、深夜低谷；离线训练对延迟不敏感，什么时候跑都行。分池部署的结果是在线池深夜空转、离线池白天排队——两批机器都在为对方的空闲付钱。

inference 8.5 §7 讲过集群间的做法：训练与推理集群统一管理，资源分配随流量动态调整，推理低谷时把 GPU 让给训练、高峰时收回，ready 机池与在线余量（ $u_{\mathrm{quota}} \le 0.8$ 不做 scale-in）正是让这种调整可行的缓冲。本章把同一件事落到单机：同一个节点上同时跑在线 Pod 与离线 Pod，用 QoS 分级与干扰隔离保证在线优先（§3-§6）。

```
在线推理负载（昼夜摆动）与离线训练填空（教学示意，非实测曲线）
利用率
 1.0 |          ┌──┐  在线高峰
     |        ┌─┘  └─┐
 0.6 |      ┌─┘      └─┐        ← 混部后离线填谷（阴影区被离线占用）
     |    ┌─┘  ░░░░░░  └─┐
 0.2 |──┬─┘░░░░░░░░░░░░░░└─┬──  在线低谷（深夜）
     | ░░░░░░░░░░░░░░░░░░░░░░
 0.0 +──────────────────────────→ 时间
     0h   6h   12h   18h   24h
     分池：在线池深夜 0.2 以下空转；混部：离线把谷填到 0.6 以上
```

所谓在离线混部（colocation），是指把延迟敏感的在线 workload（latency-sensitive，LS）与吞吐导向的离线 workload（best-effort，BE）调度到同一节点，用 QoS 分级保证在线资源优先、离线只吃在线用剩的资源。正例：在线推理 LS Pod request 80 核只用 20 核，离线训练 BE Pod 吃回 48 核（怎么算见 §4）。边界反例：把两个在线推理服务塞进同一节点不叫混部——两者都是 LS，没有「在线用剩给离线」的级差，只有争用（干扰隔离归 7.2）。

混部的收益来自**级差**而非单纯密度：离线吃的是在线的闲置，不是在线的份额。把两个都满载的在线服务叠在一起，只会互相拖慢，不会多出算力。

混部值多少？先看企业披露的一手数字（非独立测量，各自测什么见 §7）：ByteDance 核心集群整体利用率 23%→60%（[ByteDance, Katalyst 博客](../references.md)，[C]）；Alibaba 混部使平均集群资源利用率 10%→45%（[Alibaba, 混部博客](../references.md)，[C]），混部 CPU 利用率 >50%（Koordinator 1.0 博客，同条目）；Google 用峰值预测超卖，机器可用 CPU 多出 10-16%（[Bashir et al., 2021](../references.md)，[B]）；Borg 中位 cell 约 20% 的工作负载跑在 reclaimed 资源上，prod/non-prod 分池则要多 20-30% 机器（[Verma et al., 2015](../references.md)，[B]）。

GPU 侧的闲置更夸张。Alibaba MLaaS 6000+ GPU 两月 trace 里，实例 SM 中位只有 0.042 GPU（[Weng et al., 2022](../references.md)，[B]）；ASI 155410 GPU trace 里在线推理 SM 中位 6%（[Li et al., 2026](../references.md)，[B]）。request 了整卡却只用掉零头，这正是 GPU 混部（共享策略，1.2）的动机。

> **说明**：混部与「训推共调度」是同一件事的两个粒度。inference 8.5 §7 讲集群间配额随流量调整（平台层，机器在池间迁移），本章讲单机内在线离线共驻（节点层，Pod 在同机分级）：前者靠 ready 机池缓冲，后者靠 QoS 级差 + 干扰隔离。引擎内训推混跑（RL rollout 的 colocate）是第三件事，归 inference 9.3 / training 8.5，别混在一起。

## 3. Koordinator 架构：QoS 五类与扩展资源

Koordinator 怎么把「在线用剩的资源」变成可以调度的对象？它不替换 kube-scheduler，而是在 scheduler-framework 上挂插件，节点侧用 DaemonSet 做隔离（[Koordinator, docs](../references.md)，[C]，v1.8 架构 overview）。

控制面三组件各管一段：Koord-Scheduler 负责 QoS 感知与负载感知调度、资源超卖、细粒度 CPU 编排、差异化 SLO；Koord-Descheduler 做负载感知重调度；Koord-Manager 管 ColocationProfile webhook 注入、SLO Controller 的超卖模型与水位抑制、Recommender。节点侧是 Koordlet（DaemonSet：资源 profiling 与 reclaim、资源隔离、干扰检测、QoS Manager 水位仲裁）加 Koord-RuntimeProxy（拦截 CRI 请求，按 priority 设 cgroup）。项目属 CNCF Sandbox（v1.5 博客入 sandbox）。

**QoS 五类**（[Koordinator, docs](../references.md)，[C]，qos 页逐字）。QoS 分级是按「资源确定性」给 Pod 打的标签，决定节点侧隔离与抢占的待遇，五类从高到低：

| QoS | 全称 | 资源语义 | K8S QoS 映射 | 典型 workload |
| --- | --- | --- | --- | --- |
| SYSTEM | system process | 系统进程，延迟须保但限用量上限 | ---（无映射） | DaemonSet 等系统服务 |
| LSE | Latency Sensitive Exclusive | 预留资源、独立资源池，极少用 | Guaranteed | 中间件类 |
| LSR | Latency Sensitive Reserved | 预留资源求确定性，CPU 绑核 | Guaranteed | 延迟极敏感在线 |
| LS | Latency Sensitive | 共享资源求弹性，抗突发 | Guaranteed/Burstable | 微服务 / 在线推理 |
| BE | Best Effort | 共享 LSE 之外的资源，极端情况可被杀 | BestEffort | 离线批处理 / 训练 |

正例：在线推理 Pod 标 `koordinator.sh/qosClass: LS`，离线训练标 `BE`——LS 吃 request 份额，BE 只吃 reclaim。边界反例：把离线训练标成 LSR 不会让它更快。LSR 要绑核预留，离线没有确定性需求，标错只会挤占在线的预留池。

QoS 与 Priority 是两个维度：priority 管调度排队位置，QoS 管运行时隔离待遇，不是所有组合都合法。Priority 四档（priority 页）：koord-prod [9000,9999] / koord-mid [7000,7999] / koord-batch [5000,5999] / koord-free [3000,3999]，细粒度经 `koordinator.sh/priority` label 指定。

**扩展资源**（[Koordinator, repo](../references.md)，教学参照，apis/extension/resource.go L26-31 @v1.8.0 逐字）：reclaim 出来的资源记成独立的 extended resources，而不是放大原生 allocatable——

| 扩展资源名 | 单位 | 语义 |
| --- | --- | --- |
| `kubernetes.io/batch-cpu` | milli-core | 短期 reclaim（在线瞬时闲置），给短命 BE Pod |
| `kubernetes.io/batch-memory` | bytes | 短期 reclaim 内存 |
| `kubernetes.io/mid-cpu` | milli-core | 长期预测 reclaim（N-sigma），给较长命 mid Pod |
| `kubernetes.io/mid-memory` | bytes | 长期预测 reclaim 内存 |

旧前缀 `koordinator.sh/batch-cpu` 已 deprecated（deprecated.go）。batch 与 mid 的区别在于这份资源能稳定多久：batch 是「在线此刻没用」的短期资源，随时可能被在线收回；mid 是「预测在线长期不会用」的稳定资源，用 N-sigma 保守预测（§4.2）。

ColocationProfile（ClusterColocationProfile CRD，config.koordinator.sh/v1alpha1）经 webhook 把 BE Pod 的原生 cpu/memory request 转成 batch-cpu/batch-memory（示例 1 core → "1000" milli），并注入 qosClass/priorityClassName/schedulerName。配置片段（教学用，非生产配置）：

```yaml
apiVersion: config.koordinator.sh/v1alpha1
kind: ClusterColocationProfile
metadata:
  name: colocation-profile
spec:
  qosClass: BE
  priorityClassName: koord-batch
  schedulerName: koord-scheduler
  # webhook 把 cpu/memory request 转为 batch-cpu/batch-memory
```

节点侧的隔离手段本章只列定位，细节与计算归 7.2：Group Identity（Alibaba Cloud Linux / Anolis 内核，LSR/LS groupIdentity=2、BE=−1，范围 [−1,2]，让在线在 CFS 调度里优先）、RDT/resctrl（LLC way 容量分配 + MBA 内存带宽节流，BE catRangeEndPercent 默认 30）、PSI（Pressure Stall Information）/ CPI（Cycles Per Instruction）干扰检测。这些是「在线优先」在节点侧的兑现。

## 4. 能超卖多少：reclaim 的计算

reclaim 到底能超卖多少，才不会把在线拖垮？先给结论：**可超卖量 = 在线 request 减去在线（预测）用量，再乘一个安全系数**。这是守恒结论，不是经验值。推导分三步：先定义在线用量与闲置，再推闲置如何变成离线可调度的量，最后给安全系数与阈值上限。关键一步是分清「request 是预留、usage 是实占」，两者之差才是可以超卖的闲置。

### 4.1 简化算法：闲置乘安全系数

设在线 request 容量 $C_{\mathrm{cap}}$ （CPU 实例：在线 CPU request 之和）、在线利用率 $u_{\mathrm{CPU}}$ （usage/request），则在线实占 $u_{\mathrm{CPU}} C_{\mathrm{cap}}$ ，闲置 $(1-u_{\mathrm{CPU}}) C_{\mathrm{cap}}$ 。乘安全系数 $s_{\mathrm{safe}}$ 折扣后：

$$
R_{\mathrm{batch}} = (1 - u_{\mathrm{CPU}}) \cdot C_{\mathrm{cap}} \cdot s_{\mathrm{safe}} \qquad (1)
$$

**符号**： $R_{\mathrm{batch}}$ = 可超卖给离线的 CPU 量（核）； $C_{\mathrm{cap}}$ = 在线 CPU request 容量（核）； $u_{\mathrm{CPU}}$ = 在线 CPU 利用率； $s_{\mathrm{safe}}$ = 安全系数（0-1，吸收用量抖动）。

代入算例节点： $C_{\mathrm{cap}}$ = 80 核、 $u_{\mathrm{CPU}}$ = 0.25（实占 20 核）、 $s_{\mathrm{safe}}$ = 0.8 → 闲置 60 核、 $R_{\mathrm{batch}} = 0.75 \times 80 \times 0.8 = 48$ 核 = 48000 milli（`kubernetes.io/batch-cpu: 48000`）。换句话说：request 80 − usage 20 = 60 核闲置，打 0.8 折得 48 核给离线。

> **说明**（简化式与实现式的差别）：本书 $(1 - u_{\mathrm{CPU}}) \cdot C_{\mathrm{cap}} \cdot s_{\mathrm{safe}}$ 是教学简化式；Koordinator 实现为 **limit − reservation**（[Koordinator, docs](../references.md)，[C]，resource-model 页逐字：limit = 高优 Pod 的 request，reservation = 基于历史 usage 对未来用量的预测，reclaim 即两者之差「the difference between reservation and limit is the allocated unused」）。简化式以 request 代 limit、以瞬时 usage 代预测 reservation、以乘性 $s_{\mathrm{safe}}$ 代安全余量——量级一致，但测的不是同一个量：实现式的 reservation 是预测量（短期 batch / 长期 mid，§4.2 的 N-sigma 就是长期预测），不是瞬时 usage。references 里「reclaim = request − usage」的写法是此实现式的简写（usage 指预测 reservation）；实现另受 `cpuReclaimThresholdPercent` 60 节点级阈值截断（下段）。

**命题 1**（reclaim 守恒与超卖上界）。混部后节点承诺量 = 在线 request + 离线 reclaim，物理用量 = 在线 usage + 离线 usage。只要离线 usage ≤ reclaim 且在线 usage ≤ request，物理用量就不超过「在线 request + 闲置折扣」——超卖承诺可以超过物理容量，而物理用量不越界。

**证明**（承诺量与物理量分开算，三步）：

1. **承诺量**： $C_{\mathrm{cap}} + R_{\mathrm{batch}} = 80 + 48 = 128$ 核 > 物理 96 核（超卖比 128/96 ≈ 1.33）。这是调度层的准入计数，不是机器真多了核。
2. **物理用量**：在线 usage 20 + 离线 usage ≤ 48 = 68 核 ≤ 96 核。离线只吃闲置折扣、在线实占远低于 request，所以物理上装得下。
3. **条件**：若在线用量回升到 request（ $u_{\mathrm{CPU}} \to 1$ ），闲置归零、reclaim 必须收回（§6 抢占），否则物理越界。所以 reclaim 是**条件超卖**，条件是「在线持续低载」。∎

超卖改变的是准入计数，不是物理供给——这与 1.2 time-slicing「advertise 是策略层、算力是机制层」是同一件事。

> **坑**：把 reclaim 当成凭空多出的资源。触发条件：见 batch-cpu 48000 就以为节点多了 48 核物理算力；现象：在线用量回升时离线被抢占/驱逐，作业反复重启；规避：reclaim 是在线闲置的**条件让渡**，在线优先（§6）随时收回，离线作业必须可抢占/可续跑（checkpoint 编排归 3.3）。

reclaim 还受节点级阈值约束。SLO ConfigMap 的 `cpuReclaimThresholdPercent` 默认 60（[Koordinator, docs](../references.md)，[C]，slo-config 页）——reclaim 不能超过节点 allocatable 的 60%。算例节点 96 × 0.6 = 57.6 核 ≥ 48 核，故 48 核放行；若算出 reclaim 70 核则被截到 57.6。memory 侧 `memoryReclaimThresholdPercent` 默认 65，`memoryCalculatePolicy` 默认 usage（可选 request：只回收未分配内存、不回收已分配）。

### 4.2 N-sigma 峰值预测：给长命 Pod 的保守量

瞬时 usage 抖动大，直接拿它超卖会过头。Koordinator 用 N-sigma 预测在线未来峰值，给 mid-tier（较长命 Pod）一个更保守的 reclaim（[Koordinator, docs](../references.md)，[C]，node-prediction 设计页逐字）。设节点 usage 均值 $\mathrm{mean}$ 、标准差 $\sigma$ ，N-sigma 倍数 $z$ （官方记 $N$ ）：

$$
\mathrm{Peak_{v1}} = \mathrm{mean} + z \cdot \sigma \qquad (2)
$$

$$
\mathrm{Reclaimable}[\mathrm{Mid}] = \max(0,\ \mathrm{reclaimRatio} \cdot \mathrm{Allocated}[\mathrm{Prod}] - \mathrm{Peak}[\mathrm{Prod}]) \qquad (3)
$$

$$
\mathrm{Allocatable}[\mathrm{Mid}] = \min(\mathrm{Reclaimable}[\mathrm{Mid}],\ \mathrm{NodeAllocatable} \cdot \mathrm{thresholdRatio}) \qquad (4)
$$

**符号**： $\mathrm{Peak_{v1}}$ = 节点级预测峰值； $\mathrm{Allocated}[\mathrm{Prod}]$ = 在线（Prod）已分配 request（即 $C_{\mathrm{cap}}$ ）； $\mathrm{reclaimRatio}$ = 回收比例； $\mathrm{thresholdRatio}$ = mid 占节点 allocatable 上限比例。式 (2) 假设节点 usage 服从高斯分布，用均值加 $z$ 倍标准差估峰值；v2 再取「节点级 v1」与「逐 Pod 级 N-sigma 之和」的较大者（更保守）。

代入算例节点：均值 20 核、 $\sigma$ = 5 核、 $z$ = 3 → $\mathrm{Peak_{v1}} = 20 + 3 \times 5 = 35$ 核； $\mathrm{reclaimRatio}$ = 1、 $\mathrm{Allocated}[\mathrm{Prod}]$ = 80 → $\mathrm{Reclaimable}[\mathrm{Mid}] = 80 - 35 = 45$ 核； $\mathrm{thresholdRatio}$ = 0.6 → 上限 57.6 核， $\mathrm{Allocatable}[\mathrm{Mid}] = \min(45, 57.6) = 45$ 核 = `kubernetes.io/mid-cpu: 45000`。

对比式 (1) 的 batch 48 核：mid 45 核 < batch 48 核——**长期预测比瞬时闲置更保守**。原因是命长：mid Pod 要扛在线峰值回升，batch Pod 命短、可随时收回。式 (1) 的安全系数 0.8 与式 (2) 的 $z$ = 3 在此例恰好都折到 45-48 核区间，但机制不同：前者是乘性折扣，后者是峰值预留。Google「Take it to the Limit」（[Bashir et al., 2021](../references.md)，[B]）正是峰值预测超卖的生产验证（可用 CPU +10-16%），Koordinator node-prediction 设计页引此文与 Resource Central（SOSP'17）为理论锚。

### 4.3 GPU 实例：形式相同，兑现路径不同

GPU 能不能也按式 (1) 超卖？形式上可以，兑现路径不同。把资源换成 GPU： $C_{\mathrm{cap}}$ = 在线 GPU request 容量、 $u_{\mathrm{GPU}}$ = 在线 GPU 利用率，则

$$
R_{\mathrm{GPU}} = (1 - u_{\mathrm{GPU}}) \cdot C_{\mathrm{cap}} \cdot s_{\mathrm{safe}} \qquad (5)
$$

代入算例： $C_{\mathrm{cap}}$ = 100 GPU、 $u_{\mathrm{GPU}}$ = 0.06（ASI 在线推理 SM 中位 6%，[Li et al., 2026](../references.md)，[B]）、 $s_{\mathrm{safe}}$ = 0.8 → $R_{\mathrm{GPU}} = 0.94 \times 100 \times 0.8 = 75.2$ GPU 的闲置算力。MLaaS 实例 SM 中位 0.042（[Weng et al., 2022](../references.md)，[B]）更低——request 整卡只用 4.2%。

> **坑**：把 GPU reclaim 兑现成 `batch-gpu` 扩展资源。触发条件：照搬 CPU 的 batch-cpu 路径给 GPU 立 batch-gpu；现象：GPU extended resource 是整数、requests=limits、不可 overcommit（1.1 逐字），没有 batch-gpu 这种可超卖计数；规避：GPU 闲置的兑现走**共享策略**（1.2：time-slicing replicas 超卖 / MIG 切片 / MPS 配额），受 1.2 命题 2 无争用条件 $\sum_i u_{\mathrm{GPU},i} \le 1$ 与显存约束，不是 reclaim 计数。式 (5) 给的是「理论上有多少 GPU 时间可让渡」，不是「能通告多少个 batch-gpu」。CPU 走 reclaim 计数、GPU 走共享策略——这个分叉来自两类资源的整数语义差异（1.1）。

## 5. Katalyst 对照：超卖比与整机潮汐

Katalyst 为什么不立 batch-cpu，而是直接放大 allocatable？两条路线的根本差异在「超卖的资源记在哪」。Katalyst（ByteDance，KubeWharf，[Katalyst, docs](../references.md)，[C]，gokatalyst.io）以 CPU 为主导资源命名 QoS 四级（[Katalyst, repo](../references.md)，教学参照，docs/concepts.md @v0.5.52）：

| QoS | 语义 | K8S QoS |
| --- | --- | --- |
| dedicated_cores | 独占绑核 | Guaranteed |
| shared_cores | 共享池 | Guaranteed/Burstable |
| reclaimed_cores | 超卖回收，可被抑制/驱逐 | BestEffort |
| system_cores | 系统预留 | Burstable |

enhancement：numa_binding（仅 dedicated）/ cpuset_pool（仅 shared）。reclaimed 扩展资源 `katalyst.kubewharf.io/reclaimed_millicpu` / `reclaimed_memory`，CNR/KCNR CRD 报节点资源。

**动态超卖比**（[Katalyst, docs](../references.md)，[C]，dynamic-overcommitment 页，≥v0.5.0）。动态超卖是指按节点实时负载调整超卖比，而不是固定一个静态比例。NodeOvercommitConfig CRD（overcommit.katalyst.kubewharf.io/v1alpha1）配 `resourceOvercommitRatio` cpu/memory（示例 "2.5" 是配置上限），实际比例按负载算：target load 0.6、estimated cpuload 0.4（usage/request 估计，影响超卖比上界）、sync 周期 10s。官方示例：配置 2.5，实算 cpu 比例 1.54 / memory 1.93（低于配置值，防过载），**直接放大 node allocatable**（KCNR 注解 `cpu_overcommit_ratio`）。reclaim 公式（repo tutorial）：空闲 `reclaimed = total − reserve`，随负载波动（示例 44k→42k→40k millicpu）。配置片段（教学用，非生产配置）：

```yaml
apiVersion: overcommit.katalyst.kubewharf.io/v1alpha1
kind: NodeOvercommitConfig
metadata:
  name: overcommit-demo
spec:
  nodeOvercommitSelectorVal: overcommit-demo
  resourceOvercommitRatio:
    cpu: "2.5"      # 配置上限，实算按负载下调
    memory: "2.5"
```

**QRM 与 KubeWharf enhanced K8S**（关键依赖）。Katalyst 节点侧的 QRM（QoS Resource Manager）是 kubelet 扩展框架内的 hint provider（类 Device Manager，管 cpu/memory 这类非离散资源，动态周期调整，CRI 下发），**在 KubeWharf enhanced Kubernetes 内**。这是与 Koordinator「兼容原生 kubelet + RuntimeProxy/NRI」路线的关键差异：Katalyst 要换增强版 K8S 发行版，Koordinator 装在原生 K8S 上即可。

**整机潮汐（Tidal Colocation，≥v0.4.0）**。整机潮汐是指节点分 online/offline 池、**整机粒度独占**——一个节点同一时刻只跑 online 或 offline，不是单机混部。TideNodePool CRD（tide.katalyst.kubewharf.io/v1alpha1），HPA/CronHPA 夜间释放在线节点转入 offline（reserve offline 25% / online 10% 示例）。这是低运维成本路线：不做单机干扰隔离（§7.2 那套细粒度计算在这里省掉），代价是切换粒度粗（整机）、在线离线不能同机共驻。潮汐切换的迁移成本见 7.3。

| 维度 | Koordinator | Katalyst |
| --- | --- | --- |
| QoS 分级 | SYSTEM/LSE/LSR/LS/BE（五类） | dedicated/shared/reclaimed/system_cores（CPU 主导四级） |
| 超卖资源 | 独立扩展资源 batch/mid-cpu/memory | 放大 node allocatable（动态 ratio）+ reclaimed 扩展资源 |
| kubelet | 兼容原生 + RuntimeProxy/NRI | QRM 扩展（需 KubeWharf enhanced K8S） |
| 混部粒度 | 单机混部 + 干扰检测抑制 | 单机混部 + 整机潮汐独占 |
| 隔离 | Group Identity/RDT/resctrl/PSI/CPI | cgroup/RDT/iocost/tc |
| 调度 | scheduler-framework 插件 | scheduler v2 framework |
| 出身 | Alibaba（CNCF Sandbox） | ByteDance（KubeWharf） |

## 6. 在线优先：分级让渡与调度器扩展

离线吃了在线的闲置，在线用量回升时谁让路？在线优先是混部的硬约束，兑现分两层。

调度层靠 PriorityClass：在线（koord-prod [9000,9999]）在排队与抢占上都压过离线（koord-batch [5000,5999]）。原生抢占机制 2.2 讲过：pending 的高优 Pod 找到「移除低优后可调度」的节点 → evict → nominatedNodeName，PDB 对 best-effort 可违反，无跨节点抢占。

节点层靠 Koordlet 水位仲裁，两条水位线：CPU Suppress（节点 CPU 超 `cpuSuppressThresholdPercent` 默认 65 时动态缩 BE cpuset，policy cpuset|cfsQuota）、Memory Evict（超 `memoryEvictThresholdPercent` 默认 70 时按 priority 升序 + usage 降序驱逐 BE 至安全水位）。这两条的延迟保护命题与计算见 7.2，本章只给触发阈值与动作。

混部调度器扩展：Koord-Scheduler 基于 scheduler-framework（不替换 kube-scheduler），挂四类能力——负载感知调度（按节点真实 usage 而非 request 打分，避免「request 满但 usage 空」的节点被误判满载）、细粒度 CPU 编排（NodeNUMAResource 插件，FullPCPUs 绑核 + NUMA 局部性）、差异化 SLO（cfs/LLC/mem bw/net bw/blkio）、job 调度（elastic quota/gang/异构）。Katalyst Scheduler 走 scheduler v2 framework，混部 + 拓扑感知。

两者都把「在线 request 容量」与「在线实际用量」分开看：前者管准入守恒（§4 命题 1），后者管负载感知放置与 reclaim 计算。

> **说明**：在线优先不是「离线随时可杀」的粗暴抢占，而是分级让渡——水位内离线安心吃闲置（reclaim 守恒），水位外先抑制（CPU Suppress 缩 cpuset）、再驱逐（Memory Evict），最后才抢占（PriorityClass）。抑制与驱逐的细粒度计算见 7.2，抢占的原生机制见 2.2。

## 7. 利用率提升怎么算才不重复

利用率从 23% 到 60%，这个数字怎么记才不是「把同一份资源算两遍」？先给结构：**混部利用率 = (在线 usage + 离线 usage) / 物理容量**。分子是两类负载实占之和，分母是物理容量，不是 request 之和。计算分三步：先算分池部署的利用率，再算混部叠加的利用率，最后对照一手数字并说清各自测什么。关键一步是分母用物理容量——超卖的 request 承诺（128 核）不进分母，否则利用率被人为压低。

代入算例节点（§4 的计算）：分池时在线独占节点，usage 20 核 / 96 核 ≈ 20.8%；混部后离线填 48 核，(20 + 48) / 96 ≈ 70.8%。提升 3.4 倍（20.8%→70.8%）。离线吃的正是在线闲置 60 核里的 48 核（安全折扣后），没有挤占在线实占的 20 核。

这是节点级的教学计算。集群级一手数字如下，**各自测的不是同一个量，不能直接相比**：

| 来源 | 数字 | 测的是什么（必注） | 等级 |
| --- | --- | --- | --- |
| ByteDance Katalyst 博客 | 23%→60% | 核心集群整体利用率，K8S+Yarn 联合管控混部，企业披露非独立测量 | [C] |
| Alibaba Cluster Data 博客 | 10%→45% | 平均集群资源利用率，在离线混部，企业披露 | [C] |
| Alibaba Koordinator 1.0 博客 | 混部 CPU >50% | 混部 CPU 利用率（非整体），2021 双11 超千万核、省 >50% 成本 | [C] |
| Google EuroSys'21 | 可用 CPU +10-16% | 峰值预测超卖让机器**可用 CPU** 多出这么多（vs 不超卖），不是利用率绝对值 | [B] |
| Borg EuroSys'15 | ~20% 工作负载在 reclaimed | median cell 工作负载占比（非利用率）；分池需 +20-30% 机器 | [B] |
| Alibaba ASI OSDI'26 | GPU 分配率 68%→93% | **分配率 ≠ 有效利用率**（SpotGPU HP/LP 两级 + Standby），155410 GPU | [B] |

> **坑**：把不同来源的数字硬放在一起比，或当成利用率绝对值。触发条件：见「23→60」「10→45」「+10-16%」「68→93」就排成一张「混部收益排行榜」；现象：ByteDance 60% 是核心集群整体利用率、Alibaba 45% 是平均集群利用率、Google +10-16% 是可用 CPU 多出的量（不是利用率）、ASI 68→93 是 GPU **分配率**（不是 SM 有效利用率，ASI 在线推理 SM 中位才 6%）；规避：每个数字带上「测的是什么」一列（上表），企业披露标「非独立测量」，分配率与利用率严格分开（ASI 论文明确高需求 ≠ 高有效利用率，stranded/CPU 不匹配/拓扑约束/headroom 吃掉分配）。

P90 不等于平均：MLaaS 8-GPU 机 P90 GPU 利用率 82%（[Weng et al., 2022](../references.md)，[B]）是 P90 分位，与实例 SM 中位 0.042 不矛盾——少数实例满载拉高 P90，多数实例极闲。demo 数字也不是生产证据：ACK 教程 nginx+ffmpeg 的 CPU 28%→86% 出自演示环境。

混部收益的结构是「在线闲置 × 离线可填比例 × 安全折扣」，不是魔法。式 (1) 的 $s_{\mathrm{safe}}$ 与 §6 的在线优先正是「填多少才安全」的两个旋钮，干扰隔离（7.2）决定这个旋钮能拧多大。

本章只讲混部架构与超卖计算，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| 干扰通道与隔离旋钮的计算 | 7.2 |
| 利用率指标族与潮汐调度 | 7.3 |
| GPU 共享策略与算力守恒 | 1.2 |
| 优先级与抢占的原生机制 | 2.2 |
| checkpoint 编排（离线可续跑） | 3.3 |
| fleet 容量与成本 | 8.3 |

## 总结

本章的心智模型：混部是 LS 与 BE 同机分级、离线只吃在线用剩的闲置，收益来自级差而非密度；可超卖量是守恒计算 R_batch = (1−u_CPU)·C_cap·s_safe，算例 80 核 request、20 核实占、0.8 安全系数得 48 核——承诺量 128 核超过物理 96 核，物理用量 68 核却不越界，因为超卖改变的是准入计数不是物理供给，条件是「在线持续低载」。长命 Pod 用更保守的 N-sigma 预测：峰值 mean + 3σ = 35 核，mid reclaim 45 核小于 batch 48 核；GPU 形式相同但兑现路径不同——整数 extended resource 不可超卖，闲置只能走共享策略而非 batch-gpu 计数。两条平台路线的分歧在超卖记在哪：Koordinator 立独立扩展资源 batch/mid-cpu、兼容原生 K8S，Katalyst 直接放大 allocatable（配 2.5 实算 1.54）、QRM 需 KubeWharf 增强发行版，另有整机潮汐独占路线。利用率数字要带「测的是什么」读：节点算例 (20+48)/96 从 20.8% 升到 70.8%，而 ByteDance 23%→60% 是核心集群整体利用率、Google +10-16% 是可用 CPU 增量、ASI 68%→93% 是 GPU 分配率，不能排成收益排行榜。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 见 |
| --- | --- | --- |
| 混部 = LS/BE 同机分级，离线吃在线闲置（级差收益），非单纯密度；训推共调度的集群间视角见 inference 8.5 §7 | §2 定义 + 正反例 | §2、inference 8.5 §7 |
| Koordinator QoS 五类 SYSTEM/LSE/LSR/LS/BE，K8S 映射 LSE/LSR→Guaranteed、LS→Guaranteed/Burstable、BE→BestEffort | §3 QoS 表 | §3、练习 1 |
| reclaim 记独立扩展资源 batch-cpu/mid-cpu（milli-core），非放大 allocatable；旧 koordinator.sh 前缀 deprecated | §3 扩展资源表 | §3、练习 1 |
| reclaim 守恒：R_batch=(1−u_CPU)·C_cap·s_safe=0.75×80×0.8=48 核；承诺 128>物理 96 但物理用量 68≤96 | 式 (1)，命题 1 | §4.1、练习 2 |
| reclaim 阈值 cpuReclaimThresholdPercent 60（96×0.6=57.6≥48）；memory 65、policy usage | §4.1 阈值段 | §4.1 |
| N-sigma mid 保守量：Peak=mean+z·σ=20+3×5=35，Reclaimable[Mid]=80−35=45<batch 48 | 式 (2)-(4) | §4.2、练习 3 |
| GPU reclaim 形式 R_GPU=(1−u_GPU)·C_cap·s_safe=0.94×100×0.8=75.2；兑现走共享（1.2）非 batch-gpu（整数不可超卖） | 式 (5) + 坑注 | §4.3、1.1/1.2 |
| Katalyst 四级 dedicated/shared/reclaimed/system_cores；动态超卖比放大 allocatable（配 2.5 实算 1.54）；QRM 需 KubeWharf enhanced K8S；整机 Tidal 独占 | §5 对照表 | §5、练习 4 |
| 在线优先两层：调度层 PriorityClass 抢占（见 2.2）+ 节点层 CPU Suppress 65/Memory Evict 70（计算见 7.2） | §6 | §6、2.2/7.2 |
| 混部利用率=(在线 usage+离线 usage)/物理容量；节点 20.8%→70.8%（3.4×）；一手数字各自测什么不同，不能直接相比 | §7 计算 + 数字表 | §7、练习 4 |

## 练习

1.（计算 · [10]）QoS 与扩展资源代入（§3）：(a) 在线推理 Pod 与离线训练 Pod 各标什么 qosClass 与 priorityClassName（koord-prod/mid/batch/free 区间）？(b) 离线 BE Pod request 2 核，经 ColocationProfile webhook 转成 batch-cpu 是多少 milli？(c) batch-cpu 与 mid-cpu 的语义差在哪（短期 vs 长期预测）？(d) 把离线标成 LSR 会发生什么。校验：(a) 在线 LS（或 LSR）、离线 BE，priority 在线 koord-prod [9000,9999]、离线 koord-batch [5000,5999]（§3 表）；(b) 2000 milli（1 core→"1000" 示例同理）；(c) batch 瞬时闲置随时收回、mid N-sigma 长期预测更保守（§4.2）；(d) LSR 绑核预留挤占在线池（§3 边界反例）。

2.（推导 · [20]）证命题 1（reclaim 守恒与超卖上界）并代入：(a) 写出承诺量（在线 request + reclaim）与物理用量（在线 usage + 离线 usage）两个量；(b) 代入算例节点 C_cap=80、u_CPU=0.25、s_safe=0.8、节点 96 核，算承诺量、超卖比、物理用量上界；(c) 说明为什么超卖承诺可超物理容量而物理用量不越界，关键条件是什么；(d) 若 u_CPU→1，reclaim 须如何变，否则发生什么。先预测 (b) 的物理用量上界再算。校验：(b) 承诺 128 核、超卖比 128/96≈1.33、物理用量 ≤68 核（Python 重算一致）；(c) 条件是「离线只吃闲置折扣 + 在线持续低载」（命题 1 第三步）；(d) 闲置归零、reclaim 收回（§6 抢占），否则物理越界。

3.（计算 · [30]）N-sigma mid-tier 计算与阈值截断（§4.1-§4.2）：(a) 均值 20 核、σ=5、z=3，由式 (2) 算 Peak_v1；(b) reclaimRatio=1、Allocated[Prod]=80，由式 (3) 算 Reclaimable[Mid]；(c) thresholdRatio=0.6、节点 96 核，由式 (4) 算 Allocatable[Mid]，并核对是否被阈值截断；(d) 若 σ 升到 8（抖动更大），Peak 与 mid reclaim 各变多少，与 batch 48 核的差距如何变；(e) 若 cpuReclaimThresholdPercent 改成 40，batch 48 核会被截到多少。校验：(a) 35 核；(b) 45 核；(c) min(45,57.6)=45，未截断；(d) Peak=20+3×8=44、mid=80−44=36，与 batch 48 差距拉大（更保守）；(e) 96×0.4=38.4<48，截到 38.4 核（§4.1 阈值）。

4.（论证 · [40]）混部路线选型与利用率数字论证：(a) 对比 Koordinator（独立扩展资源 + 兼容原生 K8S + 单机干扰隔离）与 Katalyst（放大 allocatable + QRM 需 KubeWharf enhanced K8S + 整机 Tidal），给出「已有原生 K8S 集群、要细粒度单机混部」与「可换发行版、要低运维整机潮汐」两种情形各选哪条路线及理由；(b) 用 §7 数字表论证为什么 ByteDance 60%、Google +10-16%、ASI 68→93 不能排成「收益排行榜」——逐条指出各自测什么（整体利用率 / 可用 CPU 多出的量 / GPU 分配率）；(c) 设计一个节点级混部利用率计算（用本章算例节点），说明分母为什么用物理容量而非 request 之和，若误用 request 之和（128 核）利用率会被压到多少；(d) 论证 GPU 混部为什么不能照搬 CPU 的 batch-cpu 路径（式 (5) 坑注），给出 GPU 闲置兑现的正确平台路径与约束。校验：(a) 与 §5 对照表两路线差异一致；(b) 与 §7 坑注一致（分配率 ≠ 利用率、多出的量 ≠ 绝对值）；(c) 68/128≈53.1% vs 68/96≈70.8%（分母误用压低）；(d) 与 §4.3 坑注 + 1.1 整数语义 + 1.2 命题 2 一致。

## 参考

- [Koordinator, docs](../references.md)：Koordinator 官方 docs（key: koordinator-docs），[C] 官方规格披露·一手权威，v1.8，2026-11-29 核实——架构 overview 五组件；qos 页 SYSTEM/LSE/LSR/LS/BE 五类定义与 K8S 映射逐字；priority 页 koord-prod/mid/batch/free 区间；resource-model 页 limit/usage/short-term/long-term reservation 四线；slo-config 页 cpuReclaimThresholdPercent 60/memory 65/cpuSuppressThresholdPercent 65/memoryEvictThresholdPercent 70/resctrlQOS BE catRangeEndPercent 30；node-prediction 设计页 N-sigma v1/v2 与 Reclaimable[Mid]/Allocatable[Mid] 公式逐字（§3-§6）
- [Koordinator, repo](../references.md)：koordinator-sh/koordinator repo（key: koordinator-repo），教学参照·官方实现，v1.8.0（2026-04-16），2026-11-29 核实——apis/extension/resource.go L26-31 扩展资源 kubernetes.io/batch-cpu/batch-memory/mid-cpu/mid-memory（milli-core，旧 koordinator.sh 前缀 deprecated）；CNCF Sandbox；不替换 kube-scheduler 路线（§3/§5）
- [Katalyst, docs](../references.md)：Katalyst 官方 docs（key: katalyst-docs），[C] 官方规格披露·一手权威，gokatalyst.io，2026-11-29 核实——core-concepts QoS 四级 dedicated/shared/reclaimed/system_cores + numa_binding/cpuset_pool；dynamic-overcommitment 页 NodeOvercommitConfig resourceOvercommitRatio 2.5/target load 0.6/estimated cpuload 0.4/sync 10s/实算 1.54 放大 allocatable；tidal-colocation 页 TideNodePool 整机独占（§5）
- [Katalyst, repo](../references.md)：kubewharf/katalyst-core repo（key: katalyst-repo），教学参照·官方实现，v0.5.52（2026-09-02），2026-11-29 核实——docs/concepts.md QoS 四级；QRM 需 KubeWharf enhanced K8S；reclaimed = total − reserve（repo tutorial）；reclaimed_millicpu/reclaimed_memory 扩展资源（§5）
- [ByteDance, Katalyst 博客](../references.md)：ByteDance Katalyst 官方工程博客（key: katalyst-blog），[C] 开放技术博客·企业披露非独立测量，2023-12-06，2026-11-29 核实——核心集群整体利用率 23%→60%，K8S+Yarn 联合管控混部（§2/§7）
- [Alibaba, 混部博客](../references.md)：Alibaba 混部官方工程博客两篇（key: alibaba-colocation-blog），[C] 开放技术博客·企业披露，2026-11-29 核实——Cluster Data 博客平均集群利用率 10%→45%；Koordinator 1.0 博客混部 CPU >50%、2021 双11 超千万核省 >50% 成本（§2/§7）
- [Bashir et al., 2021](../references.md)：Take it to the Limit: Peak Prediction-driven Resource Overcommitment in Datacenters（key: google-eurosys21），EuroSys 2021，pp 556-573，DOI 10.1145/3447786.3456259，[B] 无 arXiv 标 ACM DOI 原始出处，2026-11-29 核实——峰值预测超卖生产可用 CPU +10-16%；本文不自称 Protean（§4.2/§7）
- [Verma et al., 2015](../references.md)：Large-scale cluster management at Google with Borg（key: borg），EuroSys 2015，[B] 无 arXiv 标 EuroSys 原始出处（PDF 官方镜像），2026-11-29 核实——~20% 工作负载在 reclaimed（median cell）、prod/non-prod 分池 +20-30% 机器、reservation 衰减向 usage+safety margin（§2/§7）
- [Weng et al., 2022](../references.md)：MLaaS in the Wild（key: mlaas），NSDI 2022，[B] 无 arXiv 标 USENIX 原始出处，2026-11-29 核实——6000+ GPU 两月 trace、实例 SM 中位 0.042 GPU、8-GPU 机 P90 GPU 82%（P90 非平均）（§2/§4.3/§7）
- [Li et al., 2026](../references.md)：Heterogeneity at Hyperscale（ASI，key: asi），OSDI 2026，pp 2187-2203，[B] 无 arXiv 标 USENIX 原始出处，2026-11-29 核实——155410 GPU/81 部门/6 月 trace、在线推理 SM 中位 6%、SpotGPU 分配率 68%→93%（分配率非有效利用率）（§2/§4.3/§7）
- [Kubernetes, device plugins](../references.md)：K8S device plugins / extended resources docs（key: k8s-device-plugins），[C] 官方规格披露·一手权威，2026-11-29 核实——extended resources 整数、requests=limits、不可 overcommit（§4.3 GPU 坑注，1.1 已讲）
- [Kubernetes, priority/preemption](../references.md)：K8S Pod Priority/Preemption docs（key: k8s-priority-preemption），[C] 官方规格披露·一手权威，2026-11-29 核实——抢占流程 nominatedNodeName/PDB best-effort/无跨节点抢占（§6，原生机制见 2.2）
