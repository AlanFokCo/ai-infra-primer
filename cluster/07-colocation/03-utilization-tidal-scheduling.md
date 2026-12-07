# 7.3 利用率开销核算与潮汐调度（Utilization Accounting and Tidal Scheduling）

> 监控大盘说 GPU 利用率 90%，财务大盘说一半机器在空转——谁在撒谎？都没撒谎，测的不是同一个量：分配率、SM activity、有效算力是三个量。本章把「利用率」拆成可判定的指标族，推出 fleet 聚合的时间×空间两层加权计算，算清昼夜训推潮汐切换的迁移成本与 break-even 窗口，再给利用率提升的 ROI 与「必要空闲」headroom 的边界 | 前置：7.1（混部架构与 reclaim）、7.2（干扰隔离）、1.2（GPU 共享策略）、5.2（serving 弹性与冷启动）；引用 gpu 11.2 §9（DCGM 指标语义）、inference 8.5 §5/§7（冗余 quota 与训推共调度）、inference 9.1 §2/§7（排队余量与成本）、training 7.4（checkpoint $\delta$），均不重推；下游 8.1（指标采集与 fleet 观测）、8.2（fleet goodput）、8.3（fleet 容量成本） | 锚点：NVIDIA DCGM docs（[NVIDIA, DCGM](../references.md)，[C] 官方规格披露·一手权威）、Koordinator docs（[Koordinator, koordinator-docs](../references.md)，[C]）、Katalyst docs/repo（[KubeWharf, katalyst-docs](../references.md)，[C]；[KubeWharf, katalyst-repo](../references.md)，教学参照）、MLaaS（[Weng et al., 2022](../references.md)，[B]）、FGD（[Weng et al., 2023](../references.md)，[B]）、ASI（[Li et al., 2026](../references.md)，[B]）、ByteDance/Alibaba/Google 利用率一手（[ByteDance, katalyst-blog](../references.md)、[Alibaba, alibaba-colocation-blog](../references.md)，[C] 企业披露；[Bashir et al., 2021](../references.md)、[Verma et al., 2015](../references.md)，[B]）——版本与数值 2026-11-29 一手核实

## 1. 三个问题与本章设定

为什么「利用率 90%」和「一半机器空转」可以同时为真？因为前者可能是显存容量占用（权重常驻就占满），后者可能是 SM activity（计算引擎大部分周期没活干）。两个读数测的不是同一个量，把它们当同一个量做决策，就会一边买卡一边空转。

本章把利用率拆成指标族（§2）、聚合成 fleet 数字（§3）、再用潮汐与混部把空闲换成有效算力（§4-§7），最后划清「必要空闲」与「浪费空闲」的边界（§8）。三个问题：

1. **利用率到底测什么**——SM activity / 显存占用 / 功耗三个量各回答什么问题，fleet 聚合该怎么加权（§2-§3）；
2. **潮汐切换值不值**——昼夜训推切换的迁移成本由哪几环组成，空闲窗口要多长才划算（§4-§5）；
3. **提升利用率赚多少**——混部/共享/弹性三条路径的 ROI 怎么算，headroom 为什么不能压到零（§6-§8）。

**本章设定**：fleet 取 $n_{\mathrm{GPU}} = 4096$ 、 $n_{\mathrm{node}} = 512$ （每节点 8 卡，H100 SXM5），在线推理池 1024 卡 + 离线训练池 3072 卡。GPU 时价 $u_P = u_D = 2$ USD/GPU-hour（**教学假设**，与 inference 9.1 同一取值，非市场报价）。平台版本：K8S v1.37 / Koordinator v1.8.0 / Katalyst v0.5.52 / dcgm-exporter 4.9.0，2026-11-29 核实。**教学假设显式标注**：昼夜利用率曲线、切换各环节时延、ROI 的工程成本均为教学取值；凡一手数字（MLaaS SM 中位 0.042、ASI 分配率 68%→93%、ByteDance 23%→60% 等）一律引出处并标明测什么，不与教学算例混算。

符号区分（本书符号约定 §4.3）： $u_{\mathrm{GPU}}$ = GPU 利用率（下标标明资源，与全书其他章的 $u$ 系列区分；本章默认 SM activity，换量处显式声明）； $\bar{u}$ = 本章时间平均利用率（ $u_{\mathrm{GPU}}$ 对窗口取平均，§3 式 (1)；带横线表示时间平均，不带横线的 $u$ 指瞬时值）； $n_{\mathrm{GPU}} / n_{\mathrm{node}}$ = fleet GPU/节点数（全书 $n$ 表示 rank 数，所以 fleet 规模写 $n$ 加下标）； $G$ = goodput 有效时间占比（**区别于 inference $\mathcal{G}$ = per-GPU 吞吐 req/s/GPU**，fleet 聚合展开见 8.2）； $\rho$ = 排队利用率（见 inference 1.3/9.1，本章只给排队语义，不重推 M/M/1/Kingman）； $u_{\mathrm{quota}}$ = quota 利用率（inference 8.5 的 $u$ 指 quota 利用率，8.5 原文 $u = n_{\mathrm{demand}} / n_{\mathrm{online}}$ ；本书写 $u_{\mathrm{quota}}$ 与资源利用率区分；8.5 没有时间平均符号 $\bar{u}$ ， $\bar{u}$ 是本章的时间平均）； $u_P / u_D$ = GPU 时价 USD/GPU-hour（见 inference 9.1，保留原记号）； $C_{\mathrm{cap}}$ = 在线 request 容量（见 7.1，**不是 inference 9.1 的并发 $C$** ；2.2/8.2/8.3/10.2 的 $C_{\mathrm{cap}}$ 指集群总容量，与本章含义不同，不能互相代入）； $\delta$ = 单次存档 GPU 停顿、 $T^{\ast}$ = 最优存档间隔（见 training 7.4，不重推）。本章局部： $H$ = 潮汐空闲窗口（小时）、 $D$ = 有效算力需求（GPU·h/天）、 $n_{\mathrm{tide}}$ = 潮汐切换卡数、 $K$ = 利用率提升实施成本（USD/天）。

> **说明**：DCGM 指标语义与采样纪律（gpu 11.2 §9）、训推共调度的 serving 侧视角与冗余 quota（inference 8.5 §5/§7）、排队余量三上界与 USD/M 成本模型（inference 9.1 §2/§7）、checkpoint 停顿 $\delta$ 与续训（training 7.4）、reclaim 的计算（7.1）前面都已讲清，本章直接引用，不重推。本章讲的是：指标判别 + fleet 两层加权聚合 + 潮汐迁移成本 + 利用率 ROI + headroom 边界。数值全部来自官方披露或显式标注的教学假设；教学配置与算例都标「教学用」。

## 2. GPU 利用率指标族：三个量三个读数

「显存占了 90%」和「显存带宽用了 90%」是一回事吗？不是。前者是容量占用（状态量，字节比字节），后者是接口活跃（速率量，周期比周期）。把两者混为一谈，会把「权重常驻但计算空闲」的训练卡误判成满载。本节给三个量的指标族，语义见 gpu 11.2 §9（不重推），本章补的是判别方法与 fleet 决策含义。

| 量 | 测什么 | DCGM field（ID） | 量纲 | 决策含义 |
| --- | --- | --- | --- | --- |
| SM activity | 计算引擎活跃周期占比 | PROF_SM_UTIL_RATIO（1002）/ GR_ENGINE_UTIL_RATIO（1001） | 时间比 | 算力是否真在干活 |
| 显存容量占用 | 已用显存 / 总容量 | FB_USED_BYTES（1627）/ FB_CAPACITY_BYTES（1625） | 字节比 | 还能装多少（权重/KV） |
| 显存接口活跃 | 显存接口收发活跃周期占比 | PROF_DRAM_UTIL_RATIO（1005）/ MEMORY_UTIL_RATIO（1614） | 时间比 | 访存是否瓶颈 |
| 功耗 | 板级功率 / 累计能耗 | BOARD_POWER_WATTS（155）/ GPU_ENERGY_JOULES_TOTAL（1611） | W / J | 供电散热与能效 |

所谓 SM activity，是指 SM 至少驻留一条 warp 的周期占比（field 1002，见 gpu 11.2 §9）；所谓显存容量占用，是指已用帧缓冲字节除以总容量字节（1627/1625）。两者一个测时间、一个测空间，量纲不同，不可互换。

> **坑**：把 MEMORY_UTIL_RATIO（1614）当显存容量占用。触发条件：见「memory utilization」就以为是「显存用了多少」；现象：1614 是显存接口活跃周期占比（时间比，NVML 的访存忙碌度），不是已用字节比——一张权重占满显存但不算的卡，1614 可以接近 0 而容量占用接近 1；规避：容量占用读 1627/1625（字节比），接口活跃读 1005/1614（时间比），两者分开报。

看一个具体读数（H100 SXM5 80 GB，教学取值）：某训练卡 FB_USED = 72 GiB、FB_CAPACITY = 80 GiB，容量占用 $72/80 = 0.9$ ；SM activity = 0.35；板级功率 350 W（TDP 700 W 的 0.5）。三个读数讲三个故事：显存快满了（装不下更多权重/KV）、计算引擎大部分周期空闲（算力没用满）、功耗只到一半（没撞供电墙）。

这张卡正是 reclaim 的典型候选——容量被权重常驻占住，但算力有大量空闲可超卖（§6）。若只看容量占用 0.9 就判「满载」，会错失这块空闲算力。

> **说明**：本章 $u_{\mathrm{GPU}}$ 默认取 SM activity（1002）；§3 聚合、§5 潮汐、§7 ROI 全部用这个量，换量处一句话声明。分配率（allocated/total）是第四个量——它测「卡被分出去多少」，不测「分出去的卡干了多少活」，两者差额正是混部与潮汐的空间。

一手证据把「分配 ≠ 使用」钉死。MLaaS（[Weng et al., 2022](../references.md)，[B]，6000+ GPU 两月 trace）：实例 SM 中位 **0.042 GPU**，而请求中位 0.5 GPU——分出去的卡只有约 1/12 的算力真在干活；8-GPU 机 P90 GPU 利用率 82%（**P90 非平均**，均值远低于此）。ASI（[Li et al., 2026](../references.md)，[B]，155410 GPU / 81 部门 / 6 月 trace）：在线推理 SM 中位仅 **6%**，SpotGPU 把 GPU **分配率**从 68% 提到 93%——注意 93% 是分配率不是有效利用率，高需求不等于高有效利用率（stranded / CPU 不匹配 / 拓扑约束 / headroom 都会吃掉分配）。两源共同结论：fleet 里大量卡「被占着但没干活」，这正是利用率计算要量化的对象。

> **说明**：「利用率」不是一个量，是一族指标。报利用率前先问三件事：测的是时间还是空间（SM activity vs 容量占用）？是分配还是使用（allocated vs active）？是均值还是分位（mean vs P90）？三问不对齐，两个「利用率」数字不可比。

## 3. fleet 利用率聚合：时间加权 × 空间加权

单卡利用率怎么聚成 fleet 利用率？分三步：先定义单卡的时间平均，再定义 fleet 的空间加权，最后证明卡等权聚合等于「busy GPU·时间占比」并给出节点等权的偏差反例。关键一步是权重选择——按卡加权还是按节点加权，异构 fleet 下结果不同。

**定义**（单卡时间平均）：卡 $i$ 在窗口 $[0, \Delta]$ 的时间平均利用率

$$
\bar{u}_i = \frac{1}{\Delta} \int_0^{\Delta} u_{\mathrm{GPU},i}(t) \thinspace dt \qquad (1)
$$

**符号**： $u_{\mathrm{GPU},i}(t)$ = 卡 $i$ 在 $t$ 时刻的 SM activity； $\Delta$ = 聚合窗口； $`\bar{u}_i`$ = 卡 $i$ 的时间平均利用率（下文无下标 $\bar{u}$ 泛指时间平均利用率，取 SM activity）。时间加权的意思是窗口内每个时刻等权。DCGM 固定间隔采样给出的正是窗口平均（gpu 11.2 §9 的采样纪律：低于采样间隔的瞬时尖峰不可见），所以式 (1) 的积分在实践中用采样均值近似。正例：15 s 采样、窗口 1 h，240 个样本的算术平均即 $`\bar{u}_i`$ 的估计。反例：只在「忙时」采样会系统性高估——时间加权要求采样在时间上均匀，不能挑忙时采。

**定义**（fleet 空间加权）：fleet 利用率

$$
\bar{u}_{\mathrm{fleet}} = \sum_{i=1}^{n_{\mathrm{GPU}}} w_i \thinspace \bar{u}_i, \qquad \sum_i w_i = 1 \qquad (2)
$$

**符号**： $w_i$ = 卡 $i$ 的空间权重。权重怎么选？

**命题 1**（卡等权聚合 = busy GPU·时间占比）：取 $w_i = 1/n_{\mathrm{GPU}}$ （每卡等权），则 $`\bar{u}_{\mathrm{fleet}}`$ 等于 fleet 总 busy GPU·时间除以总可用 GPU·时间。

**证明**（代入式 (1)(2) → 交换求和与积分 → 认出分子分母的物理量，三步）。代入：

$$
\bar{u}_{\mathrm{fleet}} = \frac{1}{n_{\mathrm{GPU}}} \sum_i \frac{1}{\Delta} \int_0^{\Delta} u_{\mathrm{GPU},i}(t) \thinspace dt = \frac{\sum_i \int_0^{\Delta} u_{\mathrm{GPU},i}(t) \thinspace dt}{n_{\mathrm{GPU}} \thinspace \Delta} \qquad (3)
$$

分子是全部卡的 busy GPU·时间之和（SM activity 对时间积分即 busy 时间），分母 $n_{\mathrm{GPU}} \Delta$ 是 fleet 总可用 GPU·时间。故 $`\bar{u}_{\mathrm{fleet}}`$ = busy 占比，量纲为 GPU·时间 / GPU·时间 = 无量纲。∎ 这个量回答「fleet 的算力时间有多少在干活」，是利用率计算里最权威的一个。

**反例**（节点等权偏差）：若先按节点取均值再对节点简单平均，节点卡数不等时结果偏离卡等权。设节点 A 有 8 卡、 $\bar{u} = 0.9$ ，节点 B 有 4 卡、 $\bar{u} = 0.1$ 。节点等权： $(0.9 + 0.1)/2 = 0.5$ 。卡等权（式 (3)）： $(8 \times 0.9 + 4 \times 0.1)/12 = 7.6/12 = 0.6333$ 。偏差 $0.5 - 0.6333 = -0.1333$ ——节点等权低估了 13 个百分点，因为它把 4 卡的小节点和 8 卡的大节点当等权。所以异构 fleet（节点卡数不同、或混代际）聚合必须按卡（或按算力）加权，不能按节点简单平均。

代入本章设定：推理池 1024 卡，昼 12 h $\bar{u} = 0.5$ 、夜 12 h $\bar{u} = 0.1$ ；训练池 3072 卡全天 $\bar{u} = 0.85$ （教学曲线）。按式 (3) 先时间后空间：

- 昼 busy = $1024 \times 0.5 \times 12 + 3072 \times 0.85 \times 12 = 6144 + 31334.4 = 37478.4$ GPU·h；
- 夜 busy = $1024 \times 0.1 \times 12 + 3072 \times 0.85 \times 12 = 1228.8 + 31334.4 = 32563.2$ GPU·h；
- 日 busy $D = 70041.6$ GPU·h，总可用 $4096 \times 24 = 98304$ GPU·h；
- $`\bar{u}_{\mathrm{fleet}} = 70041.6 / 98304 = 0.7125`$ 。

这个 0.7125 是 SM activity 的 fleet 日平均。它不是 goodput $G$ ——利用率计「忙」，goodput 计「有效」：故障重启期间卡可能仍在「忙」（重载、重建连接），但不产出有效训练。利用率与 goodput 的分解聚合归 8.2，本章只立边界： $`\bar{u}_{\mathrm{fleet}}`$ 高不等于 $G$ 高。

同理 $`\bar{u}_{\mathrm{fleet}}`$ 也不等于 MFU——SM activity 是时间量（warp 驻留周期），MFU 是算力量（有效 FLOPs / 峰值，见 training 4.4 §5）；通信 kernel 占 SM 但不产模型 FLOPs，会让 SM activity 高而 MFU 低（MFU fleet 聚合归 8.1）。

## 4. 潮汐调度：两种粒度

推理负载为什么夜里把卡让给训练？因为在线请求有昼夜摆动，低谷时推理容量过剩；训练队列里却堆着跑不完的离线作业。inference 8.5 §7 讲过 serving 侧视角（DeepInfer 官方部署 QA doc L119 经 inference 8.5 转引，官方披露）：「Training and inference clusters are managed together, and the resource allocation between them can be adjusted dynamically.」训推集群统一管理，资源分配随流量动态调整。本节讲的是平台侧的两种潮汐粒度与选型。

> **坑**：把「训推共调度」读成单引擎内混跑训推（inference 8.5 §7 坑注）。触发条件：见「资源动态分配」就以为一个引擎同时跑训练和推理；现象：doc L119 讲的是**集群间**配额随流量调整（平台层），不是引擎内 colocate（那是 RL rollout，归 inference 9.3 / training 8.5）；规避：本章潮汐是集群间/节点池间的卡归属切换，不是引擎内混跑。

所谓潮汐调度（tidal scheduling），是指按负载的昼夜节律把 GPU 在在线池与离线池之间重新分配。平台侧有两种粒度：

| 粒度 | 机制 | 隔离 | 代价 | 锚 |
| --- | --- | --- | --- | --- |
| 单机混部 | 在线 unused 超卖给离线（reclaim） | 软隔离，须干扰抑制（7.2） | 干扰风险 + 抑制开销 | Koordinator（[Koordinator, koordinator-docs](../references.md)，[C]） |
| 整机潮汐 | 节点整机在 online/offline 池间切换 | 独占，无混部干扰 | 切换迁移成本（§5） | Katalyst TideNodePool（[KubeWharf, katalyst-docs](../references.md)，[C]） |

单机混部见 7.1：reclaim = request − usage，在线没用完的资源超卖成 batch/mid 扩展资源给离线（简化式「闲置 × 安全系数」与 N-sigma 实现式的关系——乘性折扣 vs 峰值预留——见 7.1 §4）。它不切换卡归属，在线离线同卡共存，所以无迁移成本，但要付干扰隔离成本（7.2 的干扰-利用率权衡）。

整机潮汐走另一条路：Katalyst Tidal Colocation（≥v0.4.0）用 TideNodePool CRD（tide.katalyst.kubewharf.io/v1alpha1）把节点分成 online/offline 两池，**整机粒度独占**——一个节点同一时刻只跑 online 或 offline，不是单机混部；HPA/CronHPA 夜间把推理缩容、释放节点进 offline 池（[KubeWharf, katalyst-docs](../references.md)，[C]；[KubeWharf, katalyst-repo](../references.md)，教学参照）。独占避免了混部干扰，代价是每次切换要迁移作业（§5）。Katalyst 教程示例 reserve offline 25% / online 10%——切换不切满，留缓冲（§8 headroom）。

```text
昼夜潮汐（整机粒度，本章统一锚点设定 4096 卡 = 推理 1024 + 训练 3072）

  卡归属
   ^
   |  推理池 1024 ────────────┐         ┌──────────── 推理池 1024
   |                         │ 夜间释放 │
   |  训练池 3072 ──────┐    │ 768 卡   │    ┌────── 训练池 3072
   |                    │    ▼         ▼    │
   |  训练池 3840 ──────┴──────────────────┴────── 训练池 3840
   |                    夜间训练池扩到 3840
   +----------------------------------------------------> 时间
        08:00              20:00        08:00
        |<--- 昼 12h --->|<--- 夜 12h --->|
        推理 u_GPU=0.5    推理 u_GPU=0.1（缩到 256 卡，u_GPU 升到 0.4）
        训练 u_GPU=0.85   训练 u_GPU=0.85（3840 卡）
```

选型判据：干扰敏感、SLO 严的在线负载倾向整机潮汐（独占无干扰）；切换频繁、窗口短的场景倾向单机混部（免迁移）。两者的成本计算分别在 7.2（干扰）与 §5（迁移），决策时并排比较。ASI 的 SpotGPU（[Li et al., 2026](../references.md)，[B]）是潮汐 + 抢占的一手实例：HP/LP 两级优先级 + Standby + 抢占成本感知，把 GPU 分配率从 68% 提到 93%，午夜空闲 standby 峰值约 10000 GPU-hours——夜间确实有大量空闲可填，且填的时候要考虑抢占成本（§6）。

## 5. 潮汐切换迁移成本

夜间释放 768 卡给训练，赚多少、付多少？分三步：先算收益（空闲卡变 busy 的 GPU·时间），再算成本（切换各环节的 GPU·时间开销），最后给 break-even 窗口。关键一步是区分计划切换与意外故障——计划切换可以先存档再停，丢失工作约零，只付停顿；意外故障要付丢失工作 + 重启（training 7.4），两者不可混算。

**收益**。设夜间窗口 $H$ 小时、 $n_{\mathrm{tide}}$ 卡从推理释放给训练，训练在这些卡上的 SM activity 为 $u_{\mathrm{train}}$ 。释放的推理负载集中到剩余卡（不丢失），所以 fleet 净增 busy GPU·时间

$$
\Delta B = n_{\mathrm{tide}} \thinspace u_{\mathrm{train}} \thinspace H \qquad (4)
$$

**符号**： $\Delta B$ = 净增 busy GPU·h/天； $u_{\mathrm{train}}$ = 训练 SM activity（本章默认量）； $H$ = 夜间窗口（h）。式 (4) 假设释放卡上的推理负载被剩余卡完全吸收（集中后仍满足 SLO），且训练队列有足够 pending 作业填满窗口——两者都是教学假设，缺一收益打折。

代入本章设定： $n_{\mathrm{tide}} = 768$ 、 $u_{\mathrm{train}} = 0.85$ 、 $H = 12$ h， $\Delta B = 768 \times 0.85 \times 12 = 7833.6$ GPU·h/天。推理侧守恒核对：夜间推理 busy 总量 $1024 \times 0.1 \times 12 = 1228.8$ GPU·h，集中到 256 卡后 $\bar{u} = 1228.8/(256 \times 12) = 0.4$ ，busy 总量不变——收益全部来自训练侧新增，不来自推理侧压缩。

**成本**。一次切换（一个方向）的 GPU·时间开销分三环：

$$
C_{\mathrm{switch}} = \delta_{\mathrm{ckpt}} + t_{\mathrm{drain}} + t_{\mathrm{reload}} \qquad (5)
$$

**符号**： $\delta_{\mathrm{ckpt}}$ = 存档暴露停顿（即 training 7.4 的 $\delta$ ，计划切换先存档再停，丢失工作约零）； $t_{\mathrm{drain}}$ = 排空 grace（推理优雅终止，inference 8.5 grace 1 min 官方披露）； $t_{\mathrm{reload}}$ = 重载 + 预热（训练加载 checkpoint 重建 rendezvous，或推理加载权重，见 5.2 冷启动分解与 3.2 弹性 rendezvous）。教学取值： $\delta_{\mathrm{ckpt}} = 60$ s、 $t_{\mathrm{drain}} = 60$ s、 $t_{\mathrm{reload}} = 240$ s，单向 $C_{\mathrm{switch}} = 360$ s = 6 min。昼夜一个往返（夜切训练、晨切回推理）付 $2 C_{\mathrm{switch}} = 720$ s = 0.2 h。

**命题 2**（潮汐 break-even 窗口）：潮汐净收益为正（按 GPU·时间计）当且仅当夜间窗口 $H$ 满足 $u_{\mathrm{train}} H > 2 C_{\mathrm{switch}} / 3600$ ，即 $H > 2 C_{\mathrm{switch}} / (3600 \thinspace u_{\mathrm{train}})$ 。**证明留作练习 3**（路线提示：收益式 (4) 是 busy GPU·h，成本是往返开销 GPU·h $n_{\mathrm{tide}} \cdot 2C_{\mathrm{switch}}/3600$ ，两者同量纲可直接比；令收益 > 成本解出 $H$ ）。代入： $H > 720/(3600 \times 0.85) = 0.2353$ h = **14.1 min**。本章夜间窗口 12 h 远大于 14.1 min，潮汐划算；若低谷只有 10 min（短摆动），切换开销吃掉收益，不该切——这时单机混部（免迁移）更合适。

命题 2 是 GPU·时间的 break-even：收益计「新增 busy 时间」、成本计「切换开销时间」，两者同量纲，不做货币换算（货币 ROI 在 §7）。它忽略 SLO 风险与工程成本，是上界判据；真实决策还要加这两项（§7 的 $K$ ）。

> **说明**：计划切换与意外故障的成本结构不同。计划潮汐可以先触发 checkpoint 再停作业，丢失工作约零，只付 $\delta_{\mathrm{ckpt}}$ ；意外故障来不及存档，要付「上次存档以来的丢失工作 + 重启 $R$ 」（training 7.4）。所以潮汐迁移成本比故障恢复低一个量级——这正是「计划性重分配」相对「被动容错」的优势。

货币化（教学取值， $u_P = 2$ USD/GPU-hour）：768 卡每日往返切换开销 $768 \times 0.2 \times 2 = 307.2$ USD/天。收益的货币价值不在此处简单乘 $u_P$ ——busy 时间的价值取决于它替代了多少租赁，§7 在固定需求下统一算。

## 6. 资源回收与再分配

reclaim 出来的资源给谁？7.1 已经讲过：Koordinator reclaim = request − usage，短期空闲超卖成 batch-cpu/batch-memory、长期预测空闲成 mid-cpu/mid-memory（[Koordinator, koordinator-docs](../references.md)，[C]）；N-sigma 峰值预测 Peak = mean + z·stdev（ $z$ = N-sigma 倍数，官方文档记 $N$ ； $N$ 在全书表示参数量，所以这里写 $z$ ）决定超卖安全水位；简化式与实现式的关系（乘性折扣 vs 峰值预留）见 7.1 §4。本节讲的是再分配的优先级决策——回收的资源该喂哪类 workload。

判据是**抢占成本**。reclaim 资源随时可能被在线收回（在线优先），所以跑在上面的离线作业必须能低成本被抢占。抢占成本 = 上次存档以来的丢失工作 + 重启，于是：

| workload 特征 | 抢占成本 | 适配资源层 | 理由 |
| --- | --- | --- | --- |
| 频繁 checkpoint、可续训 | 低（丢失 ≤ 存档间隔的一半） | batch（短期 reclaim） | 被收回只丢少量进度 |
| 长 checkpoint 间隔、重启贵 | 高 | mid（长期预测）或不超卖 | 频繁被抢占会反复丢进度，每次平均丢半个存档间隔（均匀位置假设，见 training 7.4），间隔越长单次损失越大 |
| 无状态、可重跑 | 极低 | batch / free | 重跑即可，无进度损失 |
| 在线 SLO 敏感 | 不可抢占 | prod（独占） | 不参与 reclaim |

Koordinator 优先级 koord-prod / mid / batch / free 与 QoS SYSTEM/LSE/LSR/LS/BE 正是这套分层的平台实现（见 7.1，[Koordinator, koordinator-docs](../references.md)，[C]）。核心论断：**reclaim 资源优先喂 checkpoint-friendly 的离线作业**——它们的抢占成本低，超卖才可持续。把重启贵的作业放 batch 层，会被在线反复收回、反复丢进度，利用率没提反而吞吐降。

ASI SpotGPU（[Li et al., 2026](../references.md)，[B]）把「抢占成本感知」做成调度一等公民：HP/LP 两级 + Standby + 抢占成本感知，分配率 68%→93%。它的教训与上表一致——超卖不是无脑填，要按抢占成本排序填充。Borg（[Verma et al., 2015](../references.md)，[B]）的一手数字：约 20% 工作负载跑在 reclaimed 资源上，prod/non-prod 分池需多 20-30% 机器——reclaim 把分池浪费的机器找了回来。

## 7. 利用率优化决策与 ROI

混部、共享、弹性三条路径怎么选，提升利用率到底赚多少？先给决策表，再推 ROI 闭式。

| 路径 | 机制 | 主要成本项 | 一手锚 |
| --- | --- | --- | --- |
| 混部 | 在线 unused 超卖给离线（7.1） | 干扰 SLO 损失 + 抑制开销（7.2） | ByteDance 23%→60%、Alibaba 10%→45%（企业披露） |
| 共享 | 单卡多 workload（MIG/time-slicing/MPS，1.2） | 碎片 + 隔离边界 | FGD 减未分配 GPU 至多 49%（[B]） |
| 弹性 | 按负载增减副本（5.2） | 冷启动 + 冗余 quota | inference 8.5 冗余 0.8（前面已讲） |

共享路径有个反直觉的坑：**GPU sharing 提利用率，却可能制造碎片**。FGD（[Weng et al., 2023](../references.md)，[B]，6200+ GPU 仿真）：GPU sharing 导致碎片，数百 GPU 不可分配；FGD 把未分配 GPU 减少至多 49%（约多利用 290 GPU）。碎片是「每卡都剩一点零头，但凑不出一张整卡」——共享把整卡打散，零头无法满足整卡请求。

ASI（[Li et al., 2026](../references.md)，[B]）则给出相反侧证：其 fleet 里 fractional-GPU 碎片已 negligible（GPU sharing 少用，整卡调度为主）。两源结论相反，因为 workload 形态不同——sharing-heavy 的 fleet 碎片严重，整卡为主的 fleet 碎片可忽略。所以「共享是否值得」取决于 workload 形态，不能一概而论。

**ROI 闭式推导**。分三步：先给同构 fleet 固定需求的成本-利用率关系，再指出潮汐改 workload mix 时该关系的误用，最后用边际成本算潮汐净 ROI。关键一步是「新增工作按它所在 tier 的利用率估边际成本，不按 fleet 平均」。

设有效算力需求 $D$ （busy GPU·h/天，workload 决定、视为固定），一支**同构** fleet 以利用率 $\bar{u}$ 服务它，所需 fleet $n_{\mathrm{GPU}} = D/(24 \bar{u})$ ，日租赁成本

$$
C(\bar{u}) = 24 \thinspace u_P \thinspace n_{\mathrm{GPU}} = \frac{D \thinspace u_P}{\bar{u}} \qquad (6)
$$

**符号**： $C(\bar{u})$ = 日成本 USD/天； $u_P$ = GPU 时价（见 inference 9.1，同价取值）； $D$ = 有效需求 GPU·h/天； $\bar{u}$ = 该同构 fleet 服务 $D$ 的利用率。量纲核对：[GPU·h/天] × [USD/GPU·h] ÷ [无量纲] = USD/天 ✓。式 (6) 是 inference 9.1 式 (12)「成本 ∝ GPU 数」的利用率改写（不重推 USD/M）：需求固定、fleet 同构时，利用率越高、所需卡越少、成本越低。

> **坑**：把潮汐后的 fleet 平均利用率代入式 (6) 却仍用原需求 $D$ 。触发条件：潮汐后 $`\bar{u}_2 = (D+\Delta B)/98304 = 0.7921875`$ （§5，含新增训练需求 $\Delta B$ ），直接算 $`D \thinspace u_P/\bar{u}_2`$ 当「同需求 $D$ 的成本」；现象： $\Delta B$ 既被算成额外服务、又被算成节省（双重计），且纯训练工作被按 fleet 平均 $`\bar{u}_2`$ （含低利用率推理）估值，节省高估；规避：潮汐改的是 workload mix（卡从低 $u_{\mathrm{GPU}}$ 推理挪到高 $u_{\mathrm{GPU}}$ 训练），式 (6) 的「同构、同需求」前提已破，须改用边际成本（下式）。

**潮汐边际成本**。潮汐新增服务的是训练 busy 时间 $\Delta B$ （§5 式 (4)， $= n_{\mathrm{tide}} \thinspace u_{\mathrm{train}} \thinspace H$ ）。固定需求的做法：把 $\Delta B$ 这份训练需求单独取出，反事实是用一支利用率 $u_{\mathrm{train}}$ 的专用训练 fleet 服务它。由式 (6) 的结构（服务 busy 量 $B$ 需 rental $B/\bar{u}$ ），所需 rental $= \Delta B / u_{\mathrm{train}}$ ，潮汐省下的就是这笔专用 fleet 租赁：

$$
\Delta C_{\mathrm{tidal}} = \frac{\Delta B}{u_{\mathrm{train}}} \cdot u_P \qquad (7)
$$

**符号**： $\Delta C_{\mathrm{tidal}}$ = 潮汐日节省 USD/天； $\Delta B$ = 新增训练 busy GPU·h/天（§5）； $u_{\mathrm{train}}$ = 训练 SM activity。这里的固定需求是新增训练需求 $\Delta B$ （不是 §3 的 $D$ ）；省下的卡数基准 $= \Delta B/(u_{\mathrm{train}} \times 24)$ 是专用训练卡，fleet 4096 本身不变（潮汐复用而非缩容）。净 ROI 再减实施成本 $K$ （干扰 SLO 损失 + 迁移开销 + 工程投入）： $\mathrm{ROI} = \Delta C_{\mathrm{tidal}} - K$ 。

代入本章设定： $\Delta B = 7833.6$ GPU·h/天、 $u_{\mathrm{train}} = 0.85$ 、 $u_P = 2$ 。所需 rental $= 7833.6/0.85 = 9216$ GPU·h/天 $= 384$ 卡 $\times 24$ h；日节省 $\Delta C_{\mathrm{tidal}} = 9216 \times 2 = 18432$ USD/天。卡数基准：省 384 张专用训练卡，card-equivalent fleet $4096 \to 3712$ 。减实施成本：切换开销 $K_{\mathrm{switch}} = 307.2$ USD/天（§5）+ 工程与干扰 $K_{\mathrm{other}} = 2000$ USD/天（教学假设），净 ROI $= 18432 - 307.2 - 2000 = 16124.8$ USD/天。

> **说明**：fleet 平均利用率与边际利用率不是一回事。新增工作该按它所在 tier 的利用率估边际成本——训练工作只在训练卡上跑（ $u_{\mathrm{train}} = 0.85$ ），不按含低利用率推理的 fleet 平均（ $`\bar{u}_2 = 0.7922`$ ）估。若误按 fleet 平均 $`\bar{u}_2`$ 除（ $`\Delta B \cdot u_P/\bar{u}_2 = 19777.1`$ ），会高估节省 1345.1 USD/天（7.30%）；若把含 $\Delta B$ 的总需求 $D+\Delta B = 77875.2$ 当固定需求、no-tidal 也按 fleet 平均 $`\bar{u}_1 = 0.7125`$ 服务（4554 卡 vs 潮汐 4096 卡），则省 21989——同样高估，因为新增训练工作在 no-tidal 基线里也被按低 fleet 平均估值。本章采边际算法（18432）：新增训练需求按 $u_{\mathrm{train}}$ 估，与 §5 收益计算一致。

> **坑**：把企业披露的利用率数字直接换算成省卡数。触发条件：拿「ByteDance 23%→60%」直接算「省 61.7% 的卡」；现象：23%→60% 是核心集群**整体利用率**的企业披露（[ByteDance, katalyst-blog](../references.md)，[C]，非独立测量），含 CPU/GPU 混合、含 workload 增长、测什么未明，不是固定需求下的纯利用率提升；规避：式 (6)/(7) 的换算只在「需求固定、量一致、同价」假设下成立，企业数字只作方向性一手证据，不代入式 (6)/(7) 算省卡。同理 Alibaba 10%→45%（[Alibaba, alibaba-colocation-blog](../references.md)，[C]）、Google 可用 CPU +10-16%（[Bashir et al., 2021](../references.md)，[B]）都是各自测各自的量，不能直接相比。

## 8. 容量 headroom：必要的空闲

利用率能不能压到 100%？不能——有一部分空闲是买 SLO 与可用性的，压掉它就违约。本节划清「必要空闲」与「浪费空闲」。

inference 9.1 §2 讲过（不重推）：排队利用率 $\rho$ 有三个上界（均值余量 / Kingman 修正 / attainment），取最小；percentile 约束比均值约束紧——本章 attainment 上界 0.722 远低于均值上界 0.877，多出的 GPU 是为尾延迟买的单。inference 8.5 §5 讲过：quota 利用率 $u_{\mathrm{quota}} > 0.8$ 不做 scale-in，即在线至少多备 25% 余量（ $n_{\mathrm{online}} \ge 1.25 \thinspace n_{\mathrm{demand}}$ ），这 25% 既是伸缩缓冲也是故障落点。

把 headroom 拆成四项，每项都是「必要空闲」：

| headroom 项 | 买什么 | 量级锚 | 出处 |
| --- | --- | --- | --- |
| 排队余量 | SLO 尾延迟（attainment） | $\rho_P = 0.72$ → 28% 余量 | inference 9.1 §2（前面已讲） |
| 冗余 quota | 流量摆动 + 故障落点 | $u_{\mathrm{quota}} \le 0.8$ → ≥25% | inference 8.5 §5（前面已讲） |
| 故障备机 | 坏卡替换、恢复 SLO | 备机池容量 | 8.2（下游） |
| 潮汐缓冲 | 切换不切满、回切有库存 | Katalyst reserve offline 25%/online 10% | [KubeWharf, katalyst-docs](../references.md)，[C] |

所谓必要空闲，是指为 SLO / 可用性 / 切换缓冲而保留的、不可被 reclaim 的容量；所谓浪费空闲，是指超出必要 headroom 的、可被混部/潮汐/共享填掉的空闲。利用率优化的目标不是把 $`\bar{u}_{\mathrm{fleet}}`$ 推到 1，而是**把浪费空闲压到零、把必要空闲留住**。ASI（[Li et al., 2026](../references.md)，[B]）明确把 headroom 列为「高需求 ≠ 高有效利用率」的原因之一——headroom 是结构性必要空闲，不是调度失误。

边界：本章只立 headroom 的结构；fleet 级容量聚合（多作业峰值叠加 vs 统计复用）、TCO 分解与采购决策归 8.3，备机池容量与恢复 SLO 归 8.2。

本章只讲利用率判别、聚合与潮汐决策，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| DCGM 指标语义与采样纪律 | gpu 11.2 §9 |
| 指标采集与 fleet 观测（含 MFU 聚合） | 8.1 |
| fleet goodput 分解聚合 | 8.2 |
| fleet 容量聚合与 TCO/采购 | 8.3 |
| 排队余量三上界与 USD/M 成本 | inference 9.1 §2/§7 |
| 冗余 quota 与训推共调度 | inference 8.5 §5/§7 |
| checkpoint 停顿与续训 | training 7.4 |

## 总结

本章的心智模型：利用率不是一个量而是一族指标——SM activity 测时间、显存容量占用测空间、分配率测卡分出去多少，量纲不同不可互换；「利用率 90%」与「一半机器空转」可以同时为真，MLaaS 实例 SM 中位 0.042 与 ASI 分配率 68%→93% 正是分配不等于使用的两个一手读数。fleet 聚合要按卡等权：先时间平均再空间加权，等于总 busy GPU·时间除以总可用 GPU·时间，异构 fleet 按节点简单平均会低估（算例 0.5 对 0.6333）。潮汐切换值不值有 break-even 窗口：往返迁移开销 720 s 对训练 SM activity 0.85，夜间窗口须长于 14.1 min 才划算，12 h 低谷远够、10 min 短摆动不该切；计划切换先存档、丢失工作约零，这是它比意外故障便宜的原因。ROI 要按边际算而非 fleet 平均：新增训练 busy 时间按 u_train 估专用 fleet 租赁，算例日省 18432 USD（384 卡）、净 16124.8，误按含低利用率推理的 fleet 平均除会高估 7.30%；而利用率也不能压到 1——排队余量、冗余 quota、备机与潮汐缓冲是买 SLO 与可用性的必要空闲，目标是压浪费空闲、留必要空闲。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 见 |
| --- | --- | --- |
| 利用率是一族指标 | SM activity（时间）/ 容量占用（空间）/ 接口活跃（时间）/ 功耗，量纲不同不可互换 | §2；gpu 11.2 §9 |
| 分配 ≠ 使用 | MLaaS SM 中位 0.042（请求 0.5）；ASI 在线推理 SM 中位 6%、分配率 68→93 是分配率 | §2；[B] |
| fleet 聚合 = busy 占比 | 卡等权 $`\bar{u}_{\mathrm{fleet}}`$ = 总 busy GPU·时间 / 总可用 GPU·时间（式 (3)）；节点等权异构有偏（0.5 vs 0.6333） | 式 (3)；命题 1 |
| 利用率 ≠ goodput ≠ MFU | 利用率计忙、 $G$ 计有效、MFU 计算力；聚合分别归 8.2/8.1 | §3 |
| 潮汐两粒度 | 单机混部（软隔离免迁移）vs 整机潮汐（独占付迁移） | §4；koordinator/katalyst |
| 潮汐 break-even | $H > 2C_{\mathrm{switch}}/(3600 \thinspace u_{\mathrm{train}})$ ；本章算例 14.1 min | 式 (5)；命题 2；练习 3 |
| 计划切换 ≠ 故障 | 计划先存档丢失约零，只付 $\delta$ ；故障付丢失工作 + $R$ | §5；training 7.4 |
| reclaim 喂低抢占成本 | checkpoint-friendly 离线优先 batch；重启贵的放 mid | §6；ASI SpotGPU |
| 共享可能造碎片 | FGD 减未分配至多 49%；ASI 整卡为主碎片 negligible（形态依赖） | §7；[B] |
| 成本反比利用率（同构） | $C(\bar{u}) = D u_P / \bar{u}$ ；潮汐改 mix 须用边际算法 | 式 (6)；§7 坑注 |
| 潮汐边际 ROI | 省 $\Delta B \cdot u_P / u_{\mathrm{train}} = 18432$ USD/天（384 卡），净 16124.8；按 fleet 平均除高估 7.30% | 式 (7)；§7 说明 |
| 企业数字不能直接相比 | 23→60 / 10→45 / +10-16% 各自测各自的量，不代入式 (6)/(7) | §7 坑注 |
| headroom 是必要空闲 | 排队 28% + 冗余 25% + 备机 + 潮汐缓冲；压浪费空闲留必要空闲 | §8；inference 9.1/8.5 |

## 练习

1.（计算 · [10]）指标判别（§2）：某卡读数 FB_USED = 72 GiB、FB_CAPACITY = 80 GiB、SM activity = 0.35、MEMORY_UTIL_RATIO = 0.2、板级功率 350 W（TDP 700 W）。(a) 算容量占用与功耗占比；(b) 指出哪个读数回答「还能装多少权重」、哪个回答「算力是否用满」；(c) 判断该卡是否 reclaim 候选并说明理由。校验：(a) 容量占用 = 字节比无量纲（0.9），功耗占比 0.5；(b) 容量占用答空间、SM activity 答时间，两者不可互换。

2.（计算 · [20]）fleet 聚合与偏差（式 (3)）：节点 A 8 卡 $\bar{u} = 0.9$ 、节点 B 4 卡 $\bar{u} = 0.1$ 。(a) 算节点等权均值与卡等权均值；(b) 求偏差并判断节点等权高估还是低估；(c) 若两节点卡数相同（各 6 卡），偏差是否消失。先预测 (c) 再算。校验：(a) 卡等权 = 总 busy GPU·时间 / 总 GPU·时间（式 (3)）；(c) 卡数相同时节点等权 = 卡等权（偏差零）。

3.（推导 · [30]）证明命题 2（潮汐 break-even）：(a) 写出收益式 (4) 与往返成本（GPU·h）；(b) 令收益 > 成本解出 $H$ 的下界；(c) 代入 $\delta_{\mathrm{ckpt}} = 60$ s、 $t_{\mathrm{drain}} = 60$ s、 $t_{\mathrm{reload}} = 240$ s、 $u_{\mathrm{train}} = 0.85$ 求 break-even 分钟数；(d) 说明为何计划切换丢失工作约零、而意外故障要另计（提示：training 7.4 的 $\delta$ 与丢失工作项）。校验：(b) 量纲为小时；(c) 约 14 min 量级，与 §5 一致；(d) 计划可先存档。

4.（代码 · [30]）潮汐 ROI 重算（教学用，非优化实现）：用 Python 复算本章潮汐数字。(a) 按式 (3) 算无潮汐与潮汐后的 fleet 日利用率（推理 1024 昼 0.5 夜 0.1、训练 3072 全天 0.85，夜间释放 768 卡、推理集中到 256 卡），并算新增训练 busy $\Delta B$ ；(b) 按式 (7) 边际算法算日节省 $\Delta B \cdot u_P/u_{\mathrm{train}}$ 与净 ROI（ $K_{\mathrm{switch}} = 307.2$ 、 $K_{\mathrm{other}} = 2000$ ），再对比误按 fleet 平均 $`\bar{u}_2`$ 除的 $`\Delta B \cdot u_P/\bar{u}_2`$ 高估多少；(c) 验证推理 busy 守恒（集中前后夜间推理 busy 总量不变）。先写出你对 (a) 潮汐后利用率的预测再跑。校验：(a) 无潮汐 0.7125、潮汐后 0.7921875、 $\Delta B = 7833.6$ GPU·h；(c) 集中前后均 1228.8 GPU·h（守恒）；(b) 边际省 18432、净 ROI 16124.8 USD/天（384 卡），fleet 平均高估 1345.1（7.30%）。

## 参考

- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——field-ID 主键、PROF 族语义（1001/1002/1005）、FB 字节字段、功耗/能耗字段、采样纪律（§2-§3，语义见 gpu 11.2 §9）
- [Koordinator, koordinator-docs](../references.md)：Koordinator 官方 docs（key: koordinator-docs），[C]，2026-11-29 核实——reclaim = request − usage、batch/mid 扩展资源、N-sigma 预测、优先级 prod/mid/batch/free、QoS 五类（§4/§6，见 7.1）
- [KubeWharf, katalyst-docs](../references.md)：Katalyst 官方 docs（key: katalyst-docs），[C]，2026-11-29 核实——Tidal Colocation 整机独占、TideNodePool、HPA/CronHPA 夜间释放、reserve offline 25%/online 10%（§4/§8）
- [KubeWharf, katalyst-repo](../references.md)：kubewharf/katalyst-core v0.5.52（key: katalyst-repo），教学参照+官方实现，2026-11-29 核实——TideNodePool CRD tide.katalyst.kubewharf.io/v1alpha1、需 KubeWharf enhanced K8S（§4）
- [Weng et al., 2022](../references.md)：MLaaS in the Wild（NSDI 2022，key: mlaas），[B] 无 arXiv 标 USENIX 原始出处，2026-11-29 核实——实例 SM 中位 0.042 GPU、请求 0.5 GPU、8-GPU 机 P90 82%（P90 非平均）（§2）
- [Weng et al., 2023](../references.md)：Beware of Fragmentation（ATC 2023，key: fgd），[B] 无 arXiv，2026-11-29 核实——GPU sharing 碎片、FGD 减未分配至多 49%（约 290 GPU，6200+ 仿真）（§7）
- [Li et al., 2026](../references.md)：Heterogeneity at Hyperscale（OSDI 2026，key: asi），[B] 无 arXiv，2026-11-29 核实——155410 GPU、SpotGPU 分配率 68→93（分配率非有效利用率）、在线推理 SM 中位 6%、午夜 standby 约 10000 GPU-hours、headroom/碎片 negligible（§2/§4/§6/§7/§8）
- [ByteDance, katalyst-blog](../references.md)：ByteDance Katalyst 官方工程博客（key: katalyst-blog），[C] 企业披露非独立测量，2026-11-29 核实——核心集群整体利用率 23%→60%（§7）
- [Alibaba, alibaba-colocation-blog](../references.md)：Alibaba 混部官方工程博客（key: alibaba-colocation-blog），[C] 企业披露，2026-11-29 核实——平均集群利用率 10%→45%、混部 CPU >50%（§7）
- [Bashir et al., 2021](../references.md)：Take it to the Limit（EuroSys 2021，key: google-eurosys21），[B] 无 arXiv 标 ACM DOI，2026-11-29 核实——生产可用 CPU +10-16%（§7）
- [Verma et al., 2015](../references.md)：Large-scale cluster management at Google with Borg（EuroSys 2015，key: borg），[B] 无 arXiv，2026-11-29 核实——约 20% 工作负载跑 reclaimed、分池 +20-30% 机器（§6）
- inference 8.5 / 9.1 / 1.1、training 7.4、gpu 11.2 / 1.1、7.1 / 7.2 / 1.2 / 5.2 / 3.2 / 8.1 / 8.2 / 8.3（纯文字指引，不挂链接）：训推共调度与冗余 quota（inference 8.5 §5/§7）、排队余量与成本（inference 9.1 §2/§7）、goodput 语义（inference 1.1）、checkpoint $\delta$（training 7.4）、DCGM 语义（gpu 11.2 §9）、峰值算力（gpu 1.1）、reclaim/干扰（7.1/7.2）、共享策略（1.2）、冷启动（5.2）、弹性 rendezvous（3.2）、指标采集（8.1）、fleet goodput（8.2）、容量成本（8.3）——本章只点边界不展开
