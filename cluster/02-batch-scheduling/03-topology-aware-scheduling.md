# 2.3 拓扑感知调度（Topology-Aware Scheduling）

> 一个 8 rank 的训练作业，调度器把 4 个 rank 放在节点 A、4 个放在节点 B，每张卡都「放得下」——可一次 1 GB 的 all-reduce 却比全放一个节点慢 7.4 倍。卡数一样、gang 也凑齐了，慢在哪？慢在放置：跨机的那两条环边只能走 50 GB/s 的 NIC，而域内边能走 370.8 GB/s 的 NVLink。本章回答三个问题：fabric 拓扑与 NVLink 域的带宽差怎么取成放置的输入（§2，不重推带宽计算）；Kueue TAS（beta 非 GA）/ Volcano HyperNode（v1.12 alpha）/ LWS 怎么把「拓扑域」建模成平台对象、把作业映射进去（§3-4）；放置目标函数怎么写、域内放置凭什么最小化跨机流量（§5 命题，收窄到满 packing / 作业大于域 / swap 局部最优三种边界） | 前置：2.1（gang 原子准入）、2.2（队列配额）、gpu 10.1（fabric/rail-optimized/收敛比）、gpu 7.1/7.2（NVLink 域几何与带宽数值，数值来源）；下游 3.1（JobSet exclusive-topology）、5.3（多机 PD 拓扑放置） | 锚点：Kueue TAS docs（[Kueue, docs](../references.md)，[C] 官方规格披露·一手权威，TAS beta since v0.14 非 GA）、Volcano network-topology docs（[Volcano, docs](../references.md)，[C]，HyperNode v1.12 alpha）、kubernetes-sigs/lws v1.0.0（[LWS, repo](../references.md)，教学参照 + 官方实现）、K8S 原生拓扑调度 docs（[Kubernetes, podgroup-scheduling](../references.md)，[C]，alpha v1.36）——版本与 GA 状态 2026-11-29 一手核实

## 1. 三个问题与本章设定

gang 调度（2.1）已经保证「整组拿到卡才启动」，为什么还需要拓扑感知？因为 gang 只管「凑齐」，不管「凑在哪」。8 个 rank 凑齐了，但 4+4 拆在两台机器上，集合通信的跨机边就被迫走 NIC——而 NIC 比 NVLink 慢一个数量级。放置（placement）决定每条通信边落在哪条物理路径上，从而决定通信代价。本章的平台增量是：**把 gpu 维度算好的拓扑带宽差，翻译成调度器可执行的放置约束与目标函数**，不重推带宽计算本身。

**本章设定**。平台版本 K8S v1.37.2 / Kueue v0.20.8（TAS beta since v0.14，默认开，非 GA）/ Volcano v1.16.1（network-topology-aware v1.12 alpha）/ LWS v1.0.0，均 2026-11-29 核实。贯穿数值例取 gpu 7.2/10.1 的结论：**HGX H100 8-GPU 节点**（NVLink4 + NVSwitch），每 GPU 一张 ConnectX-7 NDR NIC（线速 50 GB/s 单向），NVLink 每 GPU 单向 raw 450 GB/s、NCCL 模型有效 370.8 GB/s；贯穿实例 $n = 8$ rank、 $M = 1$ GB $= 10^{9}$ B 的 ring all-reduce。

符号声明（本书符号约定 §4.3）： $n$ = rank/GPU 数（取 gpu/training 的约定，本章 $n$ 专指 rank 数）； $M$ = 消息总字节； $\alpha$ = 每消息延迟（本章 $\alpha$ 指消息延迟，不是 inference 的接受率）； $\beta$ = 每字节传输时间 = 有效带宽倒数； $\mathrm{BW}$ = 带宽（GB/s， $10^{9}$ B/s）。局部符号： $C_{\mathrm{dom}}$ = 单拓扑域的 GPU 槽容量（带下标以区别于裸字母 $C$：裸 $C$ 在 inference 9.1 指并发数，与 2.1/2.2 的 $C_{\mathrm{cap}}$ 同一区分方式）； $k$ = 作业触及的拓扑域数； $r_{\mathrm{sub}}$ = 收敛比（oversubscription ratio；本书 $\rho$ 专指排队利用率，收敛比与 $\rho$ 区分开、记作 $r_{\mathrm{sub}}$，两者不混）； $n_{\mathrm{node}}$ = 节点数； $u_{\mathrm{GPU}}$ = GPU 利用率。**边界**：fabric 物理层级/收敛比带宽计算/rail 集合带宽推导归 gpu 10.1，NVLink 域几何与 P2P 带宽计算归 gpu 7.1/7.2，ring 消息量 $2(n-1)/n \cdot M$ 归 training 4.1 / gpu 8.2——本章一律取数值、不重推；本章只讲平台侧的拓扑建模、放置映射与放置目标函数。

## 2. 放置的输入：fabric 拓扑与 NVLink 域的带宽差

放置的输入是「哪两个槽之间通信快、哪两个慢」。这个答案 gpu 维度已经算好，本节只取结论。

**收敛比与全二分**（取 gpu 10.1 §3 结论，不重推）：fat-tree 的收敛比 $r_{\mathrm{sub}} = k_{\mathrm{down}}/k_{\mathrm{up}}$（leaf 下行/上行端口数比）。 $r_{\mathrm{sub}} = 1$（1:1）时全二分带宽成立——一半 NIC 同时向另一半线速发送不卡； $r_{\mathrm{sub}} = 3$（3:1）时割容量只有注入需求的 1/3，集合带宽被割容量封顶。AI factory 推荐 1:1 fat-tree（gpu 10.1 官方逐字）。**对放置的含义**：即便 fabric 是 1:1，跨机流量仍要下 NIC、过交换机，单 NIC 线速 50 GB/s 是硬上限；收敛比再优也抹不平「域内 NVLink vs 跨机 NIC」的数量级差。

**rail-optimized**（取 gpu 10.1 §4 结论，不重推）：每 GPU 的 rail（IB 网络接口）接到不同的 leaf 交换机。同号 GPU 跨机（编号 $i$ 的 GPU 对编号 $i$ 的 GPU）走各自 rail 的 leaf，1 交换跳；跨 rail 直接走要 3 跳，配 NVSwitch + PXN 可压回「域内搬运 + 1 跳」。各 rail 是独立 leaf-spine 平面，节点出口聚合 $`n_{\mathrm{NIC}} \times \mathrm{BW}_{\mathrm{NIC}} = 8 \times 50 = 400`$ GB/s。**对放置的含义**：跨机环边若对齐到同号 rail，只 1 跳且各 rail 并行；放置让每节点的 rank 占连续本地 GPU 编号，NCCL 才能构造出同号 rail 的跨域环（环构建的逐步推导归 gpu 10.2，本章只算放置侧）。

**NVLink 域与数量级差**（取 gpu 7.1/7.2 结论，不重推）：HGX H100 的 8 GPU 经 4 颗 NVSwitch 全互连成一个 NVLink 域；域内每 GPU 单向 raw 450 GB/s、NCCL 模型有效 370.8 GB/s（18 links × 20.6 GB/s）。跨机每 NIC 50 GB/s。比值：按 raw 带宽 $450/50 = 9\times$；**按有效带宽 $370.8/50 = 7.4\times$**（本章时间计算用有效带宽）。节点聚合：域内注入 $8 \times 450 = 3600$ GB/s vs 节点出口 400 GB/s，仍 9×。

```
节点 A（NVLink 域，8 GPU 全互连）          节点 B（NVLink 域）
GPU0─NIC0 ─┐                            ┌─ NIC0─GPU0
GPU1─NIC1 ─┤  NVSwitch   rail 0 leaf    ├─ NIC1─GPU1
GPU2─NIC2 ─┤  370.8 GB/s ───────────────├─ NIC2─GPU2
GPU3─NIC3 ─┘  域内有效    rail 3 leaf    └─ NIC3─GPU3
（每 GPU 一张 NIC 各挂独立 rail；域内走 NVSwitch，跨机同号 rail 1 跳）
```

数值汇总（放置目标函数的系数来源）：

| 路径 | 单向带宽 | 每字节时间 $\beta$ | 出处（取结论，不重推） |
| --- | --- | --- | --- |
| NVLink 域内（有效） | 370.8 GB/s | $1/370.8$ s/GB | gpu 7.2 式 (2) |
| 跨机 NIC（CX7 线速） | 50 GB/s | $1/50$ s/GB | gpu 10.1 §4 / 7.2 §7 |
| 域内/跨机比值（有效） | 7.4× | — | gpu 7.2 §7（raw 9×） |

## 3. 平台增量：把拓扑域建模成平台对象

gpu 维度讲的是「物理上哪条路径快」；平台要回答「调度器怎么知道、怎么约束」。两套主流批调度器各给一个拓扑 CRD。

**Kueue Topology CRD**（[Kueue, docs](../references.md)，[C]，TAS beta since v0.14 非 GA）：用节点 label 的层级建模拓扑。`Topology` 对象（`kueue.x-k8s.io/v1beta2`）的 `spec.levels[]` 从粗到细列每一级的 nodeLabel，hostname 只能放最低级；`ResourceFlavor.spec.topologyName` 引用它。典型三级 block/rack/host（教学用，非生产配置）：

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: Topology
metadata:
  name: default
spec:
  levels:
  - nodeLabel: cloud.provider.com/topology-block   # 粗：block
  - nodeLabel: cloud.provider.com/topology-rack    # 中：rack
  - nodeLabel: kubernetes.io/hostname              # 细：host（仅最低级）
```

label 值允许跨级重名（不同 block 下可有同名 rack），TAS 按层级路径区分。容量计算方式：每个拓扑域的自由容量 = ready + schedulable 节点的 allocatable − 已 admit 的 TAS workload − 非 TAS pod。

**Volcano HyperNode CRD**（[Volcano, docs](../references.md)，[C]，network-topology-aware v1.11 preview / v1.12 alpha）：用树形性能域建模。`HyperNode`（`topology.volcano.sh/v1alpha1`）的 `spec.tier` 越低通信越快；`spec.members[]` 列子成员，type 为 Node（叶）或 HyperNode（非叶），selector 支持 exactMatch/regexMatch/labelMatch（regex/label 仅叶节点可用）。自动发现接 UFM（IB）/ node label，RoCE 标注 currently not supported；HyperNode controller 自 v1.16 可独立部署供他调度器复用。

| 维度 | Kueue TAS | Volcano network-topology |
| --- | --- | --- |
| 拓扑对象 | Topology CRD（levels nodeLabel 层级） | HyperNode CRD（tier 树） |
| 成熟度 | beta since v0.14，默认开，非 GA | v1.12 alpha |
| 约束粒度 | PodSet 注解 required/preferred/unconstrained | Job/PodGroup networkTopology hard/soft |
| 域内优先 | preferred 逐级向上回退 | soft 尽力同域 |
| 硬约束 | required 必须同域 | hard + highestTierAllowed |
| 自动发现 | 节点 label（管理员打） | UFM / label discoverer |

K8S 原生也在上游化：TopologyAwareWorkloadScheduling 是 alpha v1.36（[Kubernetes, podgroup-scheduling](../references.md)，[C]），放置算法三阶段 PlacementGenerate → Pod 级 filter/feasibility → PlacementScore。与原生 gang（2.1）一样，alpha/beta 默认关，生产仍靠 Kueue/Volcano 的完整能力。

## 4. 作业放置到拓扑的映射

有了拓扑对象，下一步是把作业的通信结构映射进去。两条原则：**NVLink 域内优先**（高频集合留域内）、**rail 对齐**（跨机边对齐同号 rail）。

**Kueue TAS 注解**（PodTemplate 级，[Kueue, docs](../references.md)，[C]）：`kueue.x-k8s.io/podset-required-topology` 要求整 PodSet 落在注解所指级的同一域（如一个 rack）；`podset-preferred-topology` 是偏好而非硬约束——从所指级逐级向上试，放不下就升到上一级，最高级也放不下则分散 admit；`podset-unconstrained-topology` 只要求「任意节点放得下」、不管拓扑，用来填小缝隙降碎片。`podset-group-name` 把多个 PodSet 绑成一组、同域放置（须配 required/preferred）。slice 注解（`podset-slice-required-topology` + `podset-slice-size`）把 PodSet 切成定长 slice、每 slice 同域；多层 slice（≤3 层，TASMultiLayerTopology beta v0.19）用 `podset-slice-required-topology-constraints`。

**Volcano networkTopology**（Job/PodGroup 级）：`mode: hard` + `highestTierAllowed: 2` 表示作业只能落在 tier ≤ 2 的 HyperNode 内，否则 Pending；`mode: soft` 尽力同域。插件 network-topology-aware 打分：tier 越低分越高、同 tier 已调度 pod 多者优先（紧凑）。v1.16 的 group-topology-affinity 插件做拓扑**反**亲和（required/preferred 把不同实例分散到不同 HyperNode），服务推理副本的故障域分散——与本章「训练作业紧凑」方向相反，按 workload 选。

**LWS 拓扑约束**（[LWS, repo](../references.md)，教学参照 + 官方实现，v1.0.0）：LeaderWorkerSet 以 pod group（leader + workers）为副本单元。注解 `leaderworkerset.sigs.k8s.io/exclusive-topology` 定义副本与拓扑域的 **1:1 映射**：controller 给同一副本的 pod 配 affinity/anti-affinity，使整副本落同一域实例（如一个 rack），且不同副本不共享域实例（互斥，防 noisy-neighbor）。常用 topology key：`kubernetes.io/hostname`、`topology.kubernetes.io/zone`、自定义 rack/block label。子组互斥用 `leaderworkerset.sigs.k8s.io/subgroup-exclusive-topology`（如 worker 占 GPU rack、leader 跑 CPU 节点）。LWS 的 exclusive-topology 与 gang 调度器组合，兑现「整副本同域 + 整组准入」。

**放置目标函数**。设作业通信图 $G=(V,E)$，边 $e=(i,j)$ 的流量 $V_e$（字节），放置 $\pi$ 把 rank 映到 GPU 槽。每字节代价 $\beta(\pi(i),\pi(j))$ 按两槽的拓扑关系取：同 NVLink 域 $\beta_{\mathrm{in}} = 1/370.8$，跨机 $\beta_{\mathrm{out}} = 1/50$（s/GB）。放置目标：

$$
\min_{\pi} \hspace{5mu} \mathrm{Cost}(\pi) = \sum_{e=(i,j)\in E} V_e \cdot \beta(\pi(i),\pi(j)) \qquad (1)
$$

**符号**： $V_e$ = 边 $e$ 的通信字节； $\beta_{\mathrm{in}}/\beta_{\mathrm{out}}$ = 域内/跨机每字节时间（§2 数值）。因为 $\beta_{\mathrm{out}} > \beta_{\mathrm{in}}$（7.4×），各边流量均匀时最小化 Cost 等价于**最小化跨域边数**（流量非均匀时等价于最小化跨域加权字节）。对 ring all-reduce，各边流量均匀 $V_e = 2(n-1)/n \cdot M$（取 training 4.1 式 (2)，不重推），且各边并行——环的墙上时间由最慢边决定：

$$
T_{\mathrm{ring}}(\pi) = \max_{e\in E} V_e \cdot \beta(\pi(i),\pi(j)) \qquad (2)
$$

只要有一条跨域边， $T_{\mathrm{ring}} = 2(n-1)/n \cdot M \cdot \beta_{\mathrm{out}}$；全域内则降到 $\beta_{\mathrm{in}}$。所以求和形式（式 (1)，网络总负载）与取最慢边形式（式 (2)，环墙上时间）都被「最小化跨域边数」驱动，理想是 0 条跨域边。代入 §5 数值例：全域内 $T = 1.75/370.8 \approx 4.72$ ms；4+4 拆分 $T = 1.75/50 = 35$ ms。

## 5. 关键推导：域内放置最小化跨机流量（命题，收窄）

域内放置凭什么最小化跨机流量？先给数值例，再给两条命题与三个边界反例——**全称论断「任意跨域放置都能靠域内 swap 降低跨机流量」过宽**，必须收窄。

**数值例**（ $n = 8$、 $M = 1$ GB，本章算例）。ring 每边流量 $2(n-1)/n \cdot M = 2 \times 7/8 \times 1 = 1.75$ GB（取结论）。两种放置：

- **域内放置**：8 rank 全在一个 NVLink 域。环边全走 NVSwitch， $T = 1.75/370.8 \approx 4.72$ ms（带宽项；延迟项 $2(n-1)\alpha$ 在 $\alpha = 2$ μs 教学假设下仅 0.028 ms，带宽主导，取 gpu 7.2 §3 结论）。
- **4+4 拆分**：4 rank 在节点 A、4 在节点 B。rail 对齐环 A0→A1→A2→A3→B3→B2→B1→B0→A0 有 **2 条跨域边**（A3→B3 走 rail 3、B0→A0 走 rail 0），各 1.75 GB，跨域总字节 $2 \times 1.75 = 3.5$ GB。两条边在不同 rail 并行，每条 $1.75/50 = 35$ ms，墙上时间 35 ms。

比值 $35/4.72 = 7.4\times$，恰等于有效带宽比 $370.8/50$。**放置没多要一张卡，只换了位置，通信时间差 7.4 倍**——这就是拓扑感知调度的算术价值。

**命题 1**（域内放置零跨域，满 packing 前提）：设作业 $n$ rank、ring 通信、每拓扑域容量 $C_{\mathrm{dom}}$ 槽。**若 $n \le C_{\mathrm{dom}}$ 且存在某域 $D$ 空闲槽 $\ge n$**，则把全部 $n$ rank 放入 $D$ 使跨机流量为 0（全局最小）；任何把作业拆到 $\ge 2$ 域的放置跨机流量严格大于 0。

**证明**（路线：构造达下界 + 拆分必产生跨域边，两步）。其一，构造——全放 $D$，环的每条边两端都在 $D$ 内，跨域边数 0，跨机字节 0；流量非负，故 0 是全局最小。其二，拆分——若 rank 分布在 $\ge 2$ 域，环是闭合回路，必须至少一次离开 $D$、至少一次回到 $D$，故跨域边 $\ge 2$，每边载 $2(n-1)/n \cdot M > 0$，跨机字节 $> 0$。交换论证：从任何拆分放置出发，把整组搬入 $D$（前提保证放得下），跨机字节从 $>0$ 降到 0，严格改进。证毕。

**命题 2**（contiguous packing 最小化跨域边，作业大于域）：设 $n > C_{\mathrm{dom}}$，作业必须触及 $k \ge 2$ 个域（各域空闲 $C_{\mathrm{dom}}$ 时 $k_{\min} = \lceil n/C_{\mathrm{dom}} \rceil$）。给定触及 $k$ 域，环的跨域边数 $\ge k$，等号成立当且仅当每域的 rank 在环上构成一段连续弧（contiguous packing）。

**证明**（路线：弧计数下界 + 连续构造达界，两步）。其一，下界——每域的 rank 在环上形成 $m_i \ge 1$ 个极大连续弧，每个弧恰有一条出边指向域外（环的下一条边），故跨域边总数 $= \sum_{i=1}^{k} m_i \ge k$。其二，构造——contiguous packing 让每域 rank 连成一段， $m_i = 1$，跨域边 $= k$，达下界。跨域字节 $=$ 跨域边数 $\times 2(n-1)/n \cdot M$，故最小化跨域边等价于最小化跨域字节。证毕。

代入： $n = 16$、 $C_{\mathrm{dom}} = 8$， $k_{\min} = 2$，contiguous packing（每节点 8 rank 连成一段）跨域边 2；若把 16 rank 交错放两域，跨域边可多达 16。§5 数值例的 4+4 拆分正是 $k = 2$ 的 contiguous 情形（跨域边 2）。

**三个边界反例**（收窄全称论断，逐一可判定）：

> **坑**（满 packing 前提）：命题 1 的「存在域空闲 $\ge n$」不可省。触发条件：碎片化集群，2 域各空闲 4 槽、作业 $n = 8$；现象：没有单域容得下 8，任何放置跨域边 $\ge 2$，swap 也降不到 0。规避：谈「域内放置零跨域」先验满 packing 可行；不可行时退到命题 2（最小化触及域数 + contiguous）。

> **坑**（作业大于域）： $n > C_{\mathrm{dom}}$ 时「最小化跨机流量」不等于 0。触发条件： $n = 16$、 $C_{\mathrm{dom}} = 8$；现象：必触 $\ge 2$ 域，跨域边 $\ge 2 > 0$，宣称「域内放置消除跨机流量」为假。规避：作业大于域时论断改为命题 2（跨域边 $\ge k$，contiguous 达界）。

> **坑**（swap 局部最优）：成对 swap 局部搜索不等于全局最优。触发条件：放置 AABBAABB（8 rank、2 域 4+4，环上域标签序列）；现象：跨域边 4，全局最优 contiguous AAAABBBB 只有 2，但**穷举所有单对 swap 无一能降低**（Python 重算验证，§练习 3）——成对 swap 卡在局部最优。规避：交换论证用「整块搬移」（命题 1/2 的构造）而非「成对 swap」；对照 ABABABAB 跨域边 8，存在改进 swap（位置 0↔3 降到 4），说明局部最优是否卡死依赖放置形态。

三个反例合起来划定命题的适用域：**满 packing 可行 + 作业不大于域**时域内放置零跨域（命题 1）；作业大于域时 contiguous packing 最小化跨域边（命题 2）；求解算法不能只靠成对 swap（局部最优反例）。Kueue TAS 的 balanced placement（alpha v0.15）正是对「贪心 packing 末域只塞几个 pod」的修正：12 pod 放容量 (10,10) 的两域，贪心得 (10,2)，balanced 得 (6,6)，利 all-to-all 跨域流量均衡——与命题 2 的 contiguous 紧凑方向互补（紧凑利 ring，均衡利 all-to-all）。

## 6. 放置算法与调度器接线

放置约束怎么进入调度循环？Kueue 与 Volcano 路径不同，但都卡在 admission/allocate 阶段。

**Kueue TAS 的 admission 校验**（[Kueue, docs](../references.md)，[C]）：TAS 在 admission 前校验物理节点/拓扑域可容纳，否则一个 8-GPU PodSet 跨两 4-GPU 节点会卡死在 kube-scheduler 层——文档明确此 fragmentation 陷阱。这与 2.1 的 gang 互补：gang 保证「配额凑齐」，TAS 保证「拓扑放得下」，二者都在 unsuspend 前校验。Kueue 的 all-or-nothing 是四层（配额 admission + TAS 放置 + waitForPodsReady + ProvisioningRequest），TAS 是其中拓扑层。热替换（TASFailedNodeReplacement beta v0.14）在节点故障时按拓扑重新分配，接 3.4 故障编排。代价：TAS 增内存与调度延迟（官方 Drawbacks 披露）。

**Volcano 的会话式放置**：network-topology-aware 作为 plugin 在 allocate action 里打分（tier 越低分越高），与 gang plugin 同会话——gang 检查 minMember 满足，topology plugin 决定放哪个 HyperNode。hard 约束不满足则整组 Pending（与 gang 的 all-or-nothing 一致）。

**与 gang 的交互**：拓扑约束收紧了可行放置空间，可能加剧 2.1 的碎片空闲——一个 $n = 8$ 作业要求同域，集群有 8 张空闲卡但分散在 2 域，gang 凑得齐配额却放不下拓扑，作业排队。所以拓扑感知不是免费午餐：它用「更严的可行域 + 可能的排队」换「更低的通信代价」。定量地看：域内省下的通信时间（§5 的 7.4×）vs 排队等待，作业越通信密集（TP 逐层 all-reduce）越值得收紧拓扑。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| gang 原子准入与碎片空闲 | 2.1 |
| 队列配额与 cohort 借用 | 2.2 |
| fabric 收敛比与 rail-optimized | gpu 10.1 |
| NVLink 域几何与 P2P 带宽 | gpu 7.1 / 7.2 |
| ring 消息量与分层 ring 环构建 | training 4.1 / gpu 8.2 / 10.2 |
| JobSet exclusive-topology 编排 | 3.1 |
| 多机 PD 拓扑放置 | 5.3 |
| 节点故障编排 | 3.4 |

## 总结

本章的心智模型：gang 只管凑齐、不管凑在哪，拓扑感知调度把放置变成通信代价的决策变量——每条环边落在 NVLink 域内还是跨机 NIC 上，每字节时间差 7.4 倍（有效带宽 370.8 vs 50 GB/s）。同一份 8 rank、1 GB 的 ring all-reduce，全域内 4.72 ms，4+4 拆到两节点 35 ms：没多要一张卡，只换了位置。结论有明确边界：作业不大于域且存在足够空闲域时，域内放置跨机流量为 0（命题 1）；作业大于域时 contiguous packing 把跨域边数压到触及域数 k 的下界（命题 2），而 AABBAABB 这类放置穷举单对 swap 无一改进——求解要靠整块搬移而非成对交换。平台侧 Kueue TAS 用 Topology CRD 加 required/preferred 注解、Volcano 用 HyperNode tier 树、LWS 用 exclusive-topology 做副本与域 1:1 映射；拓扑约束收紧可行域，可能加剧碎片空闲，本质是用排队换通信代价。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 收敛比 $r_{\mathrm{sub}} = k_{\mathrm{down}}/k_{\mathrm{up}}$，1:1 全二分、3:1 割容量 1/3；rail 对齐同号跨机 1 跳、节点出口 400 GB/s（取结论，不重推） | gpu 10.1 §3/§4 | §2 |
| 域内有效 370.8 GB/s vs 跨机 NIC 50 GB/s = 7.4×（raw 9×）；放置目标系数来源 | gpu 7.2 式 (2)/§7 | §2 |
| Kueue Topology CRD levels（block/rack/host）+ TAS 注解 required/preferred/unconstrained；TAS beta since v0.14 非 GA | §3 yaml + 注解 | §3、§4 |
| Volcano HyperNode tier 树 + networkTopology hard/soft；v1.12 alpha；LWS exclusive-topology 副本:域 1:1 | §3 对照表 | §3、§4 |
| 放置目标 $\min \sum V_e \beta$（式 1）与环取最慢边形式（式 2）都被最小化跨域边驱动 | 式 (1)(2) | §4、§5 |
| $n=8$、 $M=1$ GB：域内 4.72 ms vs 4+4 拆分 35 ms（2 跨域边 × 1.75 GB = 3.5 GB），7.4× | §5 数值例 | §5、练习 1 |
| 命题 1 域内零跨域（须满 packing + $n \le C_{\mathrm{dom}}$）；命题 2 contiguous 跨域边 $\ge k$ 达界 | 命题 1/2 | §5、练习 2/3 |
| 三反例收窄：满 packing 不可行 / 作业大于域 / swap 局部最优（AABBAABB 无改进单 swap） | §5 坑注 | §5、练习 3 |
| TAS admission 校验 fragmentation；拓扑收紧加剧碎片空闲，用排队换通信代价 | §6 | §6、2.1 |

## 练习

1.（计算 · [10]）放置代价代入（式 (1)(2)，§2 数值）： $n = 8$、 $M = 1$ GB。

   (a) ring 每边流量多少 GB；(b) 全域内放置的带宽项多少 ms；(c) 4+4 拆分的跨域边数、跨域总字节、墙上时间各多少；(d) 两者比值。

   校验：(a) 1.75 GB；(b) 4.72 ms；(c) 2 边、3.5 GB、35 ms；(d) 7.4×，与 §5 数值例逐数一致（容差 1%）。
2.（推导 · [20]）证明命题 2 的下界（跨域边 $\ge k$）：(a) 说明每域 rank 在环上形成 $m_i \ge 1$ 个极大连续弧；(b) 证每弧恰一条跨域出边，总跨域边 $= \sum m_i$；(c) 推出 $\ge k$ 并给 contiguous 达界构造；(d) 代入 $n = 16$、 $C_{\mathrm{dom}} = 8$ 算 $k_{\min}$ 与最小跨域边。校验：(d) $k_{\min} = 2$、最小跨域边 2，与 §5 一致；(c) 等号 iff 每域单弧。
3.（代码 · [30]）swap 局部最优反例重算（§5 坑注）：(a) 写函数统计环上域标签序列的跨域边数（相邻不同标签计数，含首尾）；(b) 穷举 AABBAABB 的所有单对 swap，验证无一降低跨域边（局部最优）；(c) 对比 contiguous AAAABBBB 的跨域边，确认全局最优更小；(d) 对 ABABABAB 找一个改进 swap。先预测 (b) 能否找到改进 swap 再跑。校验：(b) AABBAABB 跨域边 4、无改进单 swap；(c) AAAABBBB 跨域边 2；(d) ABABABAB 跨域边 8、swap 位置 0↔3 降到 4，与 §5 逐数一致。
4.（推导 · [30]）命题 1 的边界与交换论证：(a) 陈述命题 1 的两个前提（ $n \le C_{\mathrm{dom}}$、存在域空闲 $\ge n$）；(b) 构造 2 域各空闲 4、 $n = 8$ 的反例说明前提不可省；(c) 用交换论证说明从拆分放置整组搬入空闲域严格降低跨机字节；(d) 解释为什么成对 swap 不能替代整块搬移（引练习 3 反例）。校验：(b) 任何放置跨域边 $\ge 2$；(c) 跨机字节从 $>0$ 降到 0；(d) AABBAABB 无改进单 swap 但整块搬移可达 2。

## 参考

- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——TAS beta since v0.14 非 GA、Topology CRD levels 1-16（hostname 仅最低级）、ResourceFlavor.topologyName、required/preferred/unconstrained/group/slice 注解、balanced placement alpha v0.15（(10,10)→(6,6)）、热替换 beta v0.14、admission fragmentation 校验、Drawbacks 内存/延迟（§3/§4/§6）
- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——HyperNode CRD tier/members/selector、networkTopology hard/soft + highestTierAllowed、network-topology-aware v1.11 preview/v1.12 alpha、UFM 自动发现（RoCE not supported）、group-topology-affinity 反亲和 v1.16（§3/§4/§6）
- [LWS, repo](../references.md)：kubernetes-sigs/lws（key: lws-repo），教学参照 + 官方实现，v1.0.0，2026-11-29 核实——exclusive-topology 注解副本:域 1:1、affinity/anti-affinity 同域互斥、subgroup-exclusive-topology、常用 topology key（§4）
- [Kubernetes, podgroup-scheduling](../references.md)：K8S 原生 gang/拓扑调度 docs（key: k8s-native-gang），[C] 官方规格披露·一手权威，2026-11-29 核实——TopologyAwareWorkloadScheduling alpha v1.36、放置三阶段 PlacementGenerate/filter/PlacementScore（§3）
- gpu 10.1 / 7.1 / 7.2 / 8.2 / 10.2、training 4.1（纯文字指引，不挂链接）：fabric 收敛比与 rail-optimized（gpu 10.1 §3/§4）、NVLink 域几何与 P2P 带宽（gpu 7.1/7.2）、ring 消息量 $2(n-1)/n \cdot M$（training 4.1 式 (2) / gpu 8.2）、分层 ring 与 rail 环构建（gpu 10.2）——取数值不重推
