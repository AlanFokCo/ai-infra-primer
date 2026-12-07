# 3.3 Checkpoint 编排（Checkpoint Orchestration）

> training 7.4 已经算清「一份续训级存档有多大（ $14N$ ）、多久存一次最划算（ $T^{\ast}=\sqrt{2\delta\cdot\mathrm{MTBF}}$ ）、异步 staging 把 GPU 停顿压到哪一段」；本章回答平台侧的三个新问题：这些字节由谁搬、走哪条路径搬（存储路径逐跳分解）、多个作业同时搬会发生什么（并发 I/O 争用窗口与可持续性），以及故障后 K8S 怎么把存档读回来续训（JobSet restart + checkpoint 加载） | 前置：3.1（JobSet failurePolicy / restartStrategy）、2.1（gang 原子准入）、2.2（配额准入）；training 7.4 §2/§4/§6 + 练习 2(a)/练习 3、inference 2.4 §7（3FS CRAQ 存储侧）的结论本章直接引用；下游 3.4（恢复总时间 $R$ 逐环分解）、8.2（fleet goodput） | 锚点：ByteCheckpoint（[Wan et al., 2024](../references.md)，arXiv:2407.20143，[A] NSDI 2025 + ByteDance-Seed/ByteCheckpoint v0.0.3）、NVIDIA/nvidia-resiliency-ext v0.7.1（[NVIDIA, nvrx](../references.md)，教学参照+官方实现）、JIT checkpointing（[Gupta et al., 2024](../references.md)，[B] EuroSys 2024，DOI 10.1145/3627703.3650085，无 arXiv）、JobSet v0.13.1（[Kubernetes SIGs, jobset](../references.md)，教学参照）、Llama3 herd（[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]，存储数字）、MegaScale（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]，HDFS 两阶段）——版本与数值 2026-11-29 一手核实

## 1. 三个问题与本章前提

training 7.4 已经把 checkpoint 的数学讲完了，平台层还有什么可算的？有，而且都是「单作业、存储无限」假设下看不见的量。training 7.4 的计算默认只有一份作业在写盘、存储带宽随取随用；真实机群上，存档字节要穿过一条多跳物理路径（GPU 显存 → 主机内存 → 存储 fabric → 盘），而且几十份作业共享同一套存储后端。于是三个平台问题浮出来：

1. **谁来搬**——staging 与 upload 由哪个系统执行、怎么和训练框架解耦（§3 编排系统）。
2. **走哪条路径搬、每跳多快**——逐跳带宽分解决定瓶颈在哪一跳（§4 逐跳分解）。
3. **同时搬会怎样**——并发作业的写盘争用窗口多大、什么条件下可持续（§5 争用窗口）。

最后，故障之后怎么把存档读回来续训，是 K8S 编排问题（§7）。

**本章的计算前提**：例子与 training 7.4 的设定一致——**Llama-3 405B、16384 卡（ $n_{\mathrm{GPU}}=16384$ 、 $n_{\mathrm{node}}=2048$ ，每节点 8 卡）、bf16 混合精度 + AdamW**；全量存档 $B_{\mathrm{ckpt}}=14N\approx 5.67\times 10^{12}$ bytes（按 SI 单位约 5.7 TB），每卡分片约 0.35 GB，每 step 约 5.9 s。存储按 herd 披露的 Tectonic 数字：可持续吞吐 2 TB/s、峰值 7 TB/s（[Grattafiori et al., 2024](../references.md)，[A]，§3.3.1）。故障间隔 $\mathrm{MTBF}\approx 10^{4}$ s（约 2.8 h，见 training 7.4 式 (2)）。平台版本：K8S v1.37 / JobSet v0.13.1 / nvidia-resiliency-ext v0.7.1 / ByteCheckpoint v0.0.3，2026-11-29 核实。

**本章数字分两类**：实测值引官方/论文；教学假设就地注明——pinned D2H 有效带宽取 50 GB/s（PCIe Gen5 x16 理论 64 GB/s 的工程折扣，教学值非披露值），并发作业数 $J$ 与逐环时延同为教学值。

符号声明（本书符号约定 §4.3）： $\mathrm{MTBF}$ = 平均故障间隔、 $\delta$ = 单次存档 GPU 停顿成本（ $\delta_0$ = GPU 可见停顿、 $\delta_1$ = 不占 GPU 的后台写盘成本）、 $R$ = 重启成本、 $T^{\ast}$ = 最优存档间隔——四者来自 training 7.4 式 (2)-(4) 与练习 2(a)，**本章不重推**。

其余符号按用途区分：

- $n$ = rank/GPU 数（training 记 $d$ ，本书统一记 $n$ ）； $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ = fleet GPU/节点总数（fleet 规模记带下标形式，裸 $n$ 专指 rank）。
- $B_{\mathrm{ckpt}}$ = 单份存档字节、 $B_j$ = 作业 $j$ 的存档字节； $`\mathrm{BW}_{\mathrm{store}}`$ = 存储可持续写带宽、 $`\mathrm{BW}_{\mathrm{D2H}}`$ = 每卡 device-to-host 拷贝带宽。
- $W$ = 并发争用窗口、 $J$ = 并发写盘作业数、 $\tau_{\mathrm{ckpt}}$ = 存档间隔（ $T$ 留给序列长，间隔与最优间隔记 $\tau_{\mathrm{ckpt}}/T^{\ast}$ ）。
- $p_{\mathrm{fail}}/\lambda_{\mathrm{fail}}$ = 作业故障率/故障到达率（与 gpu 11.3 的 per-flit 误码率 $p$ 不是一回事）。
- GB/s 按 $10^{9}$ 、TB 按 $10^{12}$ （SI）。

> **说明**：字节数 $14N$ 、MTBF 式、浪费率 $C(T)$ 、Young-Daly $T^{\ast}$ 、**§4 staging 两段 $\delta_0/\delta_1$ 与写盘下界**、练习 3 的作业级 MTBF 规模律 $\approx M_1/d$ 全部来自 training 7.4，本章直接引用并代入平台数字，不重推。

## 2. 存档字节数、最优间隔与 staging 两段

一份续训级 checkpoint 有多大？training 7.4 §2 的字节数公式（bf16 参数 + fp32 master + fp32 两阶矩）给出

$$
B_{\mathrm{ckpt}} = 14N \thinspace \text{bytes} \qquad (1)
$$

**符号**： $N$ = 参数量。这个公式来自 training 7.4 式 (1)，本章不重推。代入本章例子 405B： $14\times 405\times 10^{9} = 5.67\times 10^{12}$ bytes ≈ 5.7 TB；16384 卡分片下每卡 $5.67\times 10^{12}/16384 \approx 3.46\times 10^{8}$ bytes ≈ 0.35 GB，落在 herd「每 GPU 模型状态 1 MB 到 4 GB」的披露带内（[A]，§3.3.1）。

多久存一次？training 7.4 §6 的浪费率与最优间隔（前面推导过，本章不重推）：

$$
C(T) = \frac{\delta}{T} + \frac{T/2 + R}{\mathrm{MTBF}} \qquad (2)
$$

$$
T^{\ast} = \sqrt{2\thinspace \delta\cdot\mathrm{MTBF}} \qquad (3)
$$

**符号**： $\delta$ = 单次存档 GPU 停顿、 $R$ = 重启成本、 $\mathrm{MTBF}$ = 平均故障间隔（herd 54 天 466 次中断 ⇒ 约 $10^{4}$ s）。

**符号区分**（本书符号约定 §4.3）：式 (2)(3) 按 training 7.4 的记号用 $T$ 表示 checkpoint 间隔，与本章的 $\tau_{\mathrm{ckpt}}$ 是同一个量；后文推导写 $\tau_{\mathrm{ckpt}}$ ， $T$ 留给序列长。

式 (2) 第一项是存档开销、第二项是故障损失（均匀故障位置下平均丢失 $T/2$ 工作 + 重启 $R$ ）；式 (3) 是对 $T$ 求导的极小点， $R$ 只抬总损失、不进最优条件。代入两组 $\delta$ （按 training 7.4 §6 表的取值）：

| 模式 | $\delta$ | $T^{\ast}$ | 单作业带宽需求 $B_{\mathrm{ckpt}}/T^{\ast}$ |
| --- | --- | --- | --- |
| 阻塞写（写盘下界 2.8 s） | 2.8 s | 236.6 s（约 4 分钟） | 24.0 GB/s |
| 异步（staging 暴露 0.3 s，training 7.4 估计值） | 0.3 s | 77.5 s | 73.2 GB/s |

**这张表是本章的枢纽**：右列「单作业带宽需求」把「存档频率」翻译成「存储带宽占用」，是平台容量规划的输入。异步把 $\delta$ 压低一个量级， $T^{\ast}$ 缩到约 1/3，带宽需求涨到约 3 倍（§5 频率-容量耦合）。73.2 GB/s 远小于 Tectonic 可持续 2 TB/s，单作业看起来毫无压力；压力来自并发（§5）。

异步 staging 的两段结构（training 7.4 §4 与练习 2(a) 讲过，**本章不重推**）：DCP `async_save` 先把 state_dict 拷进主机内存（staging），再由后台线程/进程落盘（upload）；返回值带两个 future——`staging_completion`（本地拷贝完成，此后 GPU 侧张量可安全复写）与 `upload_completion`（落盘完成）。据此把单次存档成本拆成两段：

$$
\delta = \delta_0 + \delta_1 \qquad (4)
$$

**符号**： $\delta_0$ = GPU 可见停顿（staging 的 D2H 拷贝段，占 GPU 关键路径）； $\delta_1$ = 不占 GPU 的后台写盘成本（upload 段）。training 7.4 练习 2(a) 的结论是**只有 $\delta_0$ 进最优间隔** $T^{\ast}=\sqrt{2\delta_0\cdot\mathrm{MTBF}}$ ， $\delta_1$ 不进——因为 $\delta_1$ 期间 GPU 在继续训练，不算停顿。

符号说明：本章 $\delta$ 无下标时默认指 $\delta_0$ （GPU 停顿，与 training 7.4 一致）；式 (3) 的 $\delta$ 就是 $\delta_0$ 。

写盘下界（training 7.4 §2 算过）：5.7 TB 全量按 2 TB/s 可持续吞吐写，下界约 $5.67/2 \approx 2.8$ s。这是 $\delta_1$ 的集群级量级，也是 §4 逐跳分解的终点、§5 争用窗口的单作业项。

> **提点**：training 7.4 的计算前提是「单作业 + 存储无限」；平台侧的新问题全部来自放松这两个假设——路径有限（§4）、存储共享（§5）。数学骨架（式 (1)-(4)）不动，动的是 $\delta_0/\delta_1$ 的物理来源与带宽约束。

## 3. 分布式 checkpoint 编排系统

谁来执行 staging 与 upload、怎么和训练框架解耦？两个一手系统给出两种形态：ByteCheckpoint 走「共享存储 + 异步并行 I/O + 加载期 resharding」，NVRx 走「节点本地 + 复制 + 作业内重启」。

### 3.1 ByteCheckpoint：统一存档系统

ByteCheckpoint（[Wan et al., 2024](../references.md)，arXiv:2407.20143，[A]，NSDI 2025；官方 repo ByteDance-Seed/ByteCheckpoint v0.0.3，无 git tag、版本取自 version.py，HEAD 2026-02-02）建于 PyTorch DCP 之上（论文 §3 注明 commit 80c07df），部署于「数万 GPU 的工业 AI 平台」。它的四个能力（README 逐字）：

- **framework-agnostic API**：`bytecheckpoint.save/load` 统一接口，不绑定单一训练框架。
- **load-time checkpoint resharding**：加载时按任意新并行配置重切分片，免手工 resharding 脚本。论文 §2.2 给出 6 个月的 resharding 需求分布——1,870 次来自预训练续训、13,080 次来自跨 stage 重配置、19,844 次来自评测任务。这三类正是平台编排的高频场景（§7 续训、跨 stage 切换、评测加载）。
- **优化 I/O**：async + parallel I/O、pinned memory D2H、load-balanced、decomposed tensor representation。
- **工具集**：merge / convert / modify / inspect。

关键数值（论文逐字，[A]）：runtime checkpoint stall 平均降 **54.20×**（范围 12.13×–161.50×）；save 最高 9.96×、load 最高 8.80×；端到端 save 平均 6.05×、load 3.88×。

机制读法：stall = GPU 可见停顿，阻塞式 save 的 stall 是整次写盘时间，async + pinned D2H + parallel I/O 把 stall 压到 staging 拷贝段——54.20× 是论文实测的 stall 压缩比。它定义的 ETTR（effective time to train ratio）= productive training time / wallclock time（按 MegaScale 的定义），即集群级 goodput 的时间占比形态（→ 8.2）。

resharding 的数学（逻辑张量 + 全局 offset 元数据、保存/加载网格解耦）已在 training 7.4 §3 推导过，本章不重推。ByteCheckpoint 的平台价值是把「按任意新网格加载」做成系统能力而非手工脚本：续训换卡数、跨 stage 换并行度、评测只取参数子集，三个场景直接消费同一接口（§7）。

54.20× 的范围（12.13×–161.50×）怎么读？压缩比的下界对应「存档本来就小、阻塞写盘占比低」的配置——stall 基数小，异步能省的绝对量有限；上界对应「大模型 + 慢存储」的配置——阻塞写盘 stall 基数大，异步把整段写盘移出 GPU 关键路径，省得最多。

所以这个倍数不是常数，是「阻塞 stall 基数」的函数：存储越慢、模型越大，异步红利越大。这与 §5 的频率-容量耦合一致——慢存储下阻塞 $\delta$ 大、 $T^{\ast}$ 长，异步压 $\delta_0$ 后频率提得最猛。

decomposed tensor representation 的编排价值另在一处：把张量的元数据与数据块分开存放，使「只读元数据即可检视清单」「按 key 子集加载」成为可能（training 7.4 §3 讲过该机制），评测加载与部分恢复不必搬全量字节。

### 3.2 NVIDIA nvidia-resiliency-ext：本地存档与作业内重启

NVRx v0.7.1（[NVIDIA, nvrx](../references.md)，教学参照+官方实现，2026-11-25 发布，实验性项目快速演进）四组件（README 逐字）：

| 组件 | 机制 | 编排语义 |
| --- | --- | --- |
| Local Checkpointing | `LocalCheckpointManager` + `TensorAwareStateDict`，每节点存本地 SSD/RAM disk；可选 `CliqueReplicationStrategy` 复制（replication_factor + replication_jump）抗节点故障；`find_latest`/`load` 自动取回缺失 part | 存档落节点本地而非共享存储， $\delta_1$ 路径短（无 fabric 跳）；故障域 = 节点，复制是平台级冗余决策 |
| Async Checkpointing | `save_state_dict_async_plan → PendingSave → save_state_dict_async_finalize`；persistent async worker（spawn 替 fork） | staging/upload 解耦， $\delta_0$ 压到 D2H |
| Fault Tolerance | InJob restart（`ft_launcher`），section-based hang detection + coordinated worker restart | 作业内重启，不必整组重建 Pod（§7 restartStrategy 对照） |
| Straggler Detection | `attribution.straggler`，监控各 rank GPU/CPU 性能 | 慢 rank 信号 → 3.4 平台动作 |

本地存档的编排权衡值得说清：写本地 SSD 省掉 fabric 跳（ $\delta_1$ 小），但**节点故障即本地存档丢失**——所以 NVRx 用 clique 复制把 part 冗余到对等节点。对照共享存储：本地 + 复制用「复制流量 + 副本容量」换「网络跳数」，共享存储用「fabric 带宽」换「故障域无关」。两者不是优劣关系，是故障域与带宽的取舍（§6 存储拓扑）。

> **坑**：把「just-in-time checkpointing」当成 NVRx 特性。触发条件：按旧教程/博客或记忆把 JIT 归到 nvidia-resiliency-ext；现象：NVRx v0.3.0/v0.7.1 全树 grep 无此术语（仅 categories.json 的 JIT-compiler 故障分类，与 checkpoint 无关），引用张冠李戴。规避：JIT checkpointing 实为 Microsoft Research India 的 EuroSys 2024 论文（[Gupta et al., 2024](../references.md)，[B]，DOI 10.1145/3627703.3650085，**无 arXiv**）——其思路是故障发生时即时存档受影响状态、以低成本恢复，属「故障时降 $\delta$ 」路线，与周期性异步存档互补；NVRx 的对应特性是 local + async + InJob + straggler 四件，勿误挂。

版本漂移注意（NVRx v0.7.x，release-notes 逐字）：**inprocess restart 移除**（`nvidia_resiliency_ext.inprocess` 包删除，改 InJob via `ft_launcher`）、`ptl_resiliency` 移除、YAML config 移除（`--ft-cfg-path` 不再接受）；要求 Python ≥ 3.11、PyTorch ≥ 2.9.0、CUDA ≥ 12.8。旧教程的 inprocess/YAML 写法已失效。另注：v0.7.1 release-notes 头部标「(Unreleased)」但 GitHub release 元数据 prerelease=False、published 2026-11-25——以元数据为准，notes 头部滞后。

## 4. 存储路径逐跳分解

存档字节从 GPU 显存到持久盘，究竟穿过几跳、每跳多快？本节把 upload 路径拆成串行跳逐跳算。**路线**：逐跳写带宽与时间，再用「每卡并行 vs 集群共享」区分哪些跳能并行摊薄、哪些跳是共享瓶颈——关键一步是认出 D2H 是每卡专属链路（可并行），存储 fabric 是全 fleet 共享（不可并行）。

```
GPU HBM ──(跳1: PCIe D2H, pinned)──► CPU pinned buffer ──(跳2: NIC/存储客户端)──► 存储 fabric ──(跳3: 盘)──► SSD
  每卡 0.35 GB        每卡专属 x16            staging 暂存           节点 2.8 GB          全 fleet 共享 2 TB/s      条带/副本
  └──────────── δ0：GPU 可见停顿 ────────────┘   └──────────────────── δ1：后台写盘，不占 GPU ────────────────────┘
```

**跳 1：D2H（staging 拷贝， $\delta_0$ 的物理来源）**。每卡 0.35 GB 经 PCIe Gen5 x16 拷进 pinned 主机内存。理论带宽 64 GB/s（gpu 7.2 / cluster 1.3 式 (1) 算过），pinned 有效带宽取教学值 50 GB/s：

$$
t_{\mathrm{D2H}} = \frac{B_{\mathrm{ckpt}}/n_{\mathrm{GPU}}}{\mathrm{BW}_{\mathrm{D2H}}} \qquad (5)
$$

**符号**： $B_{\mathrm{ckpt}}/n_{\mathrm{GPU}}$ = 每卡分片字节（0.35 GB）； $`\mathrm{BW}_{\mathrm{D2H}}`$ = 每卡 D2H 有效带宽。代入： $0.35/50 \approx 7$ ms（理论 64 GB/s 下约 5.4 ms）。

**两个数不要混**：7 ms 是纯拷贝下界；training 7.4 §6 取的 $\delta_0=0.3$ s 是工程估计值，含序列化、planner 元数据、集合 synchronization 等开销——两者差约 40×，差额来自拷贝之外的编排开销，不是带宽不够。这个区分很重要：优化 $\delta_0$ 的空间在序列化与同步，不在 PCIe。

**跳 2：节点上传（NIC → 存储 fabric）**。每节点 8 卡共 2.8 GB，经 NIC 上传。教学假设取每节点聚合 50 GB/s（相当于单 400 Gbps NIC；herd 披露 RoCE 400 Gbps [A]，实际每节点 NIC 聚合可能更高，此处从保守），节点级下界 $2.8/50 \approx 56$ ms。NIC 带宽是每节点专属，2048 节点可并行——教学假设下聚合上传能力 $2048\times 50$ GB/s ≈ 102 TB/s，远超存储侧。

**跳 3：存储落盘（共享瓶颈）**。全 fleet 16384 卡同时写 5.7 TB，存储可持续吞吐 2 TB/s 是全 fleet 共享的：

$$
t_{\mathrm{store}} = \frac{B_{\mathrm{ckpt}}}{\mathrm{BW}_{\mathrm{store}}} \qquad (6)
$$

**符号**： $`\mathrm{BW}_{\mathrm{store}}`$ = 存储可持续写带宽（2 TB/s）。代入： $5.67/2 \approx 2.8$ s——这正是 training 7.4 §2 的集群级写盘下界，本章把它定位到路径的最后一跳。

**命题 1**（瓶颈跳）：串行存储路径的稳态吞吐不超过最慢一跳的服务率；当各跳可流水时，端到端延迟下界由最慢跳决定，而非各跳之和。**证明（要点）**：每个字节必须穿过全部跳，故稳态吞吐 $\le \min_i r_i$ （ $r_i$ 为第 $i$ 跳服务率，字节守恒）；充分流水时各跳重叠，完成时间趋于最慢跳的 $B/r_{\min}$ 。关键一步是区分并行度：跳 1/跳 2 每卡/每节点专属，聚合率随 $n_{\mathrm{GPU}}$ 线性放大；跳 3 共享，聚合率恒为 $`\mathrm{BW}_{\mathrm{store}}`$ 。

代入本章例子看瓶颈在哪：聚合 D2H 能力 $16384\times 50$ GB/s = 819 TB/s，聚合 NIC 能力约 102 TB/s，存储只有 2 TB/s。**瓶颈跳是存储，比 D2H 聚合能力低约 400×**。

这解释了两件事：其一，为什么 $\delta_0 \ll \delta_1$ （D2H 每卡并行 7 ms，存储共享 2.8 s）；其二，为什么异步 staging 有效——它把 GPU 从共享瓶颈跳（存储）上解绑，只留在并行跳（D2H）上。平台含义：扩容存储带宽直接压 $\delta_1$ 与争用窗口（§5），扩 PCIe 对 fleet 写盘几乎无感。

staging buffer 的容量约束：每节点 8 卡 × 0.35 GB = 2.8 GB pinned 缓冲；若要流水两份存档（双缓冲）则需 5.6 GB。pinned 内存页锁定不可换出，是稀缺资源——编排必须为 staging 预留主机内存预算，否则 `async_save` 因缓冲不足退化为阻塞（§5 争用反馈）。

缓冲的 NUMA 亲和是另一条平台纪律（gpu 7.2 的 NUMA 取小规则 / cluster 1.3 讲过，不重推）：staging buffer 应绑到 GPU 本地 NUMA node。若缓冲落在远端 socket，D2H 要跨 socket 互连，有效带宽取「PCIe 与跨 socket 互连的较小者」（取小规则，gpu 7.2 机制）。

本书教学例（跨 socket 互连 40 GB/s vs PCIe Gen5 64 GB/s）下跨 socket 只剩本地的 62.5%（ $40/64$ ，教学值，非 gpu 7.2 披露结论）。平台侧把这条纪律变成机器强制：Topology Manager 的 single-numa-node 策略（cluster 1.3）保证 GPU 与 staging 缓冲同 NUMA，否则 admission 失败。所以 $\delta_0$ 的 7 ms 下界有个隐含前提——缓冲本地绑定；编排没绑对，D2H 这一段就悄悄变慢。

## 5. 并发 I/O 争用窗口与可持续性

单作业 73.2 GB/s 远小于 2 TB/s，为什么还会出问题？因为机群上不止一份作业。本节算并发争用窗口与可持续条件，再推频率-容量耦合。

### 5.1 争用窗口与可持续命题

设 $J$ 份训练作业共享同一存储后端，作业 $j$ 单份存档 $B_j$ 、间隔 $\tau_j$ 。所有作业一轮存档全部落盘所需时间（带宽共享、work-conserving 的流体近似）：

$$
W = \frac{\sum_{j=1}^{J} B_j}{\mathrm{BW}_{\mathrm{store}}} \qquad (7)
$$

**符号**： $W$ = 并发争用窗口（一轮存档清空时间）； $\sum_j B_j$ = 一轮注入存储的总字节； $`\mathrm{BW}_{\mathrm{store}}`$ = 存储可持续写带宽。同样取 $\tau_j=\tau$ 、 $B_j=B$ 时 $`W = J B/\mathrm{BW}_{\mathrm{store}}`$ 。

**命题 2**（可持续性）：各作业间隔同为 $\tau$ 时，异步后台写盘可持续（staging 队列不发散）当且仅当 $W \le \tau$ ，即 $`\sum_j B_j \le \mathrm{BW}_{\mathrm{store}} \cdot \tau`$ 。**证明（路线）**：速率守恒——每 $\tau$ 窗口注入 $\sum_j B_j$ 字节、服务能力 $`\mathrm{BW}_{\mathrm{store}} \cdot \tau`$ 字节；注入 > 服务则每轮净增 $`\sum_j B_j - \mathrm{BW}_{\mathrm{store}} \cdot \tau > 0`$ ，队列单调发散（必要性）；注入 $\le$ 服务则 work-conserving 下每轮可清空（充分性）。完整证明留作练习 3。

**边界反例**： $W=\tau$ 是临界——队列每轮恰好清空但零余量，任何抖动（某轮存档偏大、带宽瞬时下降）都会累积； $W>\tau$ 则每轮净增，发散。所以工程上取 $W$ 明显小于 $\tau$ （留余量），不是顶到等号。

代入本章例子（ $B=5.7$ TB、 $\tau=T^{\ast}=77.5$ s、 $`\mathrm{BW}_{\mathrm{store}} = 2`$ TB/s）：单作业窗口 $W_1 = 5.67/2 \approx 2.84$ s；临界作业数

$$
J^{\ast} = \frac{\tau}{W_1} = \frac{\mathrm{BW}_{\mathrm{store}} \cdot \tau}{B} \qquad (8)
$$

代入： $J^{\ast} = 77.5/2.84 \approx 27.3$ ，即 **27 份同规模作业可持续、28 份发散**。逐点： $J=20$ 时 $W=56.7$ s $\le 77.5$ s（可持续）； $J=30$ 时 $W=85.1$ s $>77.5$ s（发散）。这就是「单作业毫无压力、并发就崩」的定量形态：存储带宽被 $J$ 份作业瓜分，每份的有效写盘带宽降到 $`\mathrm{BW}_{\mathrm{store}}/J`$ ，窗口拉长 $J$ 倍。

### 5.2 频率-容量耦合

可持续条件 $W\le\tau$ 把「存档频率」和「存储容量」绑在一起。把 $\tau_j$ 取到最优间隔 $`T^{\ast}_j=\sqrt{2\delta_{0,j}\cdot\mathrm{MTBF}_j}`$ （式 (3)），所需存储带宽：

$$
\mathrm{BW}_{\mathrm{req}} = \sum_{j} \frac{B_j}{T^{\ast}_j} = \sum_j \frac{B_j}{\sqrt{2\thinspace \delta_{0,j}\cdot\mathrm{MTBF}_j}} \qquad (9)
$$

**符号**： $`\mathrm{BW}_{\mathrm{req}}`$ = fleet 存档所需存储带宽；可持续 ⇔ $`\mathrm{BW}_{\mathrm{req}} \le \mathrm{BW}_{\mathrm{store}}`$ 。式 (9) 是频率-容量耦合的解析形态： $\delta_0$ 越小（异步越激进）、 $\mathrm{MTBF}$ 越小（作业越大）， $T^{\ast}$ 越短、带宽需求越高。

两条耦合链，各代入本章例子：

- **异步压 $\delta_0$** ： $\delta_0$ 从 2.8 s（阻塞）降到 0.3 s（异步）， $T^{\ast}$ 缩 $\sqrt{2.8/0.3}\approx 3.06$ 倍，单作业带宽需求从 24.0 GB/s 涨到 73.2 GB/s（同 3.06 倍）。**异步的红利不是免费的——它把 GPU 停顿换成存储带宽需求**。
- **作业规模放大**： $n_{\mathrm{GPU}}$ 扩 8 倍（16384 → 131072），作业级 $\mathrm{MTBF}$ 缩到 1/8（training 7.4 练习 3 的规模律 $\approx M_1/d$ ，本章不重推）， $T^{\ast}$ 缩 $\sqrt{8}\approx 2.83$ 倍（77.5 s → 27.4 s），单作业带宽需求从 73.2 GB/s 涨到 207 GB/s（同 2.83 倍）。注意 $B_{\mathrm{ckpt}}=14N$ 不变（总参数不变，每卡分片变小但总量不变），涨的是频率。

两条叠加（异步 + 8 倍规模），相对阻塞基线带宽需求涨 $3.06\times 2.83 \approx 8.64$ 倍（24.0 → 207 GB/s）。平台容量规划必须按 $`\mathrm{BW}_{\mathrm{req}}=\sum_j B_j/T^{\ast}_j`$ 预算存储，而不是按单作业峰值——否则作业数或规模一涨，存储先于 GPU 成为瓶颈。

### 5.3 争用反馈与编排对策

$W>\tau$ 的后果不止「存档变旧」。upload 迟迟不完成 ⇒ `upload_completion` 延迟 ⇒ staging buffer 不能释放 ⇒ 双缓冲耗尽 ⇒ 下一次 `async_save` 阻塞等缓冲 ⇒ $\delta_0$ 膨胀、停顿回归。机制根源是 training 7.4 §4 的正确性约束（staging 完成前禁改被存张量，缓冲复用要等落盘）：**争用把异步红利吃回去**。所以可持续条件不是「存档新鲜度」的软约束，是「异步是否还成立」的硬约束。

编排对策三条：

1. **错峰（stagger）**：给 $J$ 份作业的存档相位加偏移，避免同一瞬间一起写。瞬时带宽需求从 $J\cdot B/t_{\mathrm{burst}}$ 降到单作业级；Tectonic 峰值 7 TB/s 可吸收短突发，可持续 2 TB/s 才是长期能力。式 (7) 的 $W$ 按可持续带宽算（保守的流体近似），错峰把突发摊成可持续。
2. **存储 QoS / 带宽隔离**：per-job 写带宽配额，防单作业饿死他人（接 2.2 配额准入）。
3. **准入约束**：把 $`\sum_j B_j/\tau_j \le \mathrm{BW}_{\mathrm{store}}`$ 作为作业准入条件——新作业入队前先算它把 $`\mathrm{BW}_{\mathrm{req}}`$ 抬到多少，超存储容量则不准入或降频。这是 gang 准入（2.1）之外的一条存储维度准入。

## 6. Checkpoint 存储拓扑

存档落在哪种存储上？三类后端：并行文件系统（Tectonic / Lustre）、对象存储（S3 兼容）、3FS 式 CRAQ 分布式文件系统。选择取决于 checkpoint 的读写不对称。

**3FS 的结论**（inference 2.4 §7，存储侧，本章不重推）：3FS 四组件（cluster manager / metadata service（FoundationDB）/ storage service / client），RDMA 网络，文件切 chunk 跨 replication chain 条带化；冗余机制是 **CRAQ 链式复制**——write-all（写操作逐节点传播、全节点确认后提交）、read-any（读落任意节点）。

读写代价：write-all 使写延迟逐跳累积、付全副本容量；read-any 使读吞吐随链长线性扩展。开源 repo 只有 CRAQ、无 erasure coding（EC 是 DeepInfer 生产 kvcache-store 的另一套做法，见 inference 2.4 §8）。FUSE 路径实测上限约 400K 4KiB reads/s ≈ 1.64 GB/s，USRBIO（Iov 零拷贝 + Ior 批量提交）绕过 FUSE 瓶颈。

**checkpoint 与 KV 的读写不对称**：KV cache 是读多写少（写一次、命中读多次），恰好贴合 CRAQ read-any 的读扩展红利；checkpoint 是**写多读少**（周期性写、只在故障时读一次）。所以 CRAQ 的读扩展红利 checkpoint 消费不到，write-all 的全副本容量 + 链写延迟却全付。

结论：3FS 式 CRAQ 对 checkpoint 不是最优（但可用，ByteCheckpoint 多后端抽象不挑存储）；checkpoint 更常见落在并行文件系统条带（Lustre / Tectonic，写聚合带宽高）或对象存储（multipart 并行上传、按对象寻址）。

| 后端 | 接口 | 写路径 | 一致性 | checkpoint 适配 |
| --- | --- | --- | --- | --- |
| 并行文件系统（Tectonic/Lustre） | POSIX | 条带跨多 OST/服务器，聚合写带宽高 | 强一致 | 写多读少贴合；herd Tectonic 2 TB/s 可持续即此数字 |
| 对象存储（S3 兼容） | PUT/GET/multipart | 每对象 multipart 并行上传 | 最终一致（读-after-write 一致性视实现） | 容量弹性、按对象寻址；元数据 ops 与一致性窗口是编排注意点 |
| 3FS 式 CRAQ | FUSE/USRBIO | write-all 逐节点传播，全副本 | 强一致 | 读扩展红利闲置、付全副本；KV 更贴合（inference 2.4） |

herd 披露的存储数字（[A]，§3.3.1）：Tectonic 240 PB、7500 台 SSD 服务器、可持续 2 TB/s、峰值 7 TB/s；checkpoint 写入「highly bursty」、短时 saturate 存储 fabric。这组数字是本章 $`\mathrm{BW}_{\mathrm{store}}`$ 与峰值取值的来源。

对象存储后端的编排注意点（教学说明，机制级）：multipart upload 把一份存档切成多 part 并行 PUT，聚合写带宽随 part 并发数放大——这与并行 FS 的条带异曲同工，都是「把一份大对象摊到多个后端」。但对象存储有两处编排陷阱：

1. 读-after-write 一致性视实现而定，故障恢复读档若落在一致性窗口内可能读到旧版本，续训编排须确认存档已可见再加载（§7）。
2. 元数据 ops（LIST/HEAD）有速率限制，恢复时若逐 part 轮询会撞限流，应批量确认。

这两处不是带宽问题，是接口语义问题——选对象存储就得把一致性确认与批量元数据做进加载编排。

恢复侧的读放大削减（MegaScale [B]，§4.4）：两阶段存档（GPU → pinned host → 后台异步写 HDFS）之外，恢复时**同一 DP group 共享 partition，指定单个 worker 从 HDFS 读共享状态再广播给组内**，读负载随 DP 度线性下降。这是 §7 续训加载的读侧编排——写侧争用（§5）之外，读侧也有放大问题，单读广播是它的对策。

「线性下降」的定量形态：同一 TP/PP 分片被 DP 维的多个 rank 持有相同副本。以 herd 16384 卡配置（TP8×PP16×DP128，见 training 7.4 §2）为例，DP=128 意味着同一份共享分片有 128 个 rank 需要它；若各 rank 各自从 HDFS 读，存储被重复读 128 次，单读广播把它压到 1 次，HDFS 读负载降到 1/128。广播本身走节点间网络（NCCL，gpu 8.x 讲过），代价远小于 128 次存储读——这是用「一次读 + 一次广播」换「DP 度次读」的编排套利。

## 7. 续训 K8S 编排：JobSet restart + checkpoint 加载

故障之后，K8S 怎么把存档读回来续训？JobSet 的 failurePolicy / restartStrategy 语义已在 3.1 讲过，本章直接用它，并把 checkpoint 加载嵌进重启时间线。

```
故障发生
  │
  ▼
JobSet failurePolicy 匹配（onJobFailureReasons / podFailurePolicy）
  │  五动作：FailJobSet / RestartJobSet / ...（3.1）
  ▼
restartStrategy 执行 ── Recreate：删 Pod 重建（可能换节点）
  │                     BlockingRecreate：先全删再建
  │                     InPlaceRestart：健康 Pod 原地重启（节点不变，需 feature gate）
  ▼
gang 调度（2.1，all-or-nothing）── JobSet 恢复吞吐 290 pods/s @ 15k 节点
  │                              2048 Pod 调度吞吐下界 ≈ 7 s
  ▼
容器启动 ──► checkpoint 加载（存储读 → H2D → resharding）──► rendezvous/NCCL 重建 ──► 续训
             读 5.7 TB @ 2 TB/s ≈ 2.8 s 下界 + H2D + 按新网格 resharding
```

加载侧的带宽计算与写侧对称：从存储读 5.7 TB，按 2 TB/s 读带宽算下界约 2.8 s；H2D 与 D2H 对称（PCIe Gen5 64 GB/s，每卡 0.35 GB 约 5–7 ms）；resharding 按目标网格重切（ByteCheckpoint load-time，§3.1）。MegaScale 的 DP-group 单读广播（§6）把 HDFS 读负载线性压低，是加载侧的争用对策。续训语义（五分量、全局数据游标、优化器热态免 warmup）见 training 7.4 §1/§5，本章不重推——编排只负责「把正确的存档按正确的网格搬到正确的节点」。

**restartStrategy × 存档位置组合矩阵**（本章的编排决策）：

| | 共享存储（Tectonic/对象存储） | 节点本地（NVRx local） | 本地 + clique 复制 |
| --- | --- | --- | --- |
| Recreate（可能换节点） | 标准路径：新节点从共享存储读，故障域无关 | 本地存档随旧节点丢失，不可用 | 从对等节点取回缺失 part（`find_latest`/`load`） |
| InPlaceRestart（节点不变） | 可用，但走 fabric 读 | **最快**：节点未变，直接读本地 SSD，无 fabric 往返 | 可用，本地优先 |
| BlockingRecreate（先全删再建） | 标准路径，整组重建 | 本地存档全丢，不可用 | 从对等节点取回 |

读法：InPlaceRestart + 本地存档是恢复最快组合（节点不变、无 fabric 读），但只适用于「进程挂、节点健康」的故障（如 hang / app 级错误）；节点级硬件故障必须 Recreate 换节点，此时本地存档失效，得靠共享存储或 clique 复制。**存档位置的选择必须和 restartStrategy 的故障域假设匹配**——这就是 §3.2 本地 vs 共享的权衡在编排层的具体体现。

配置片段（教学用，非生产配置；只到编排接口级）：

```yaml
# JobSet failurePolicy + restartStrategy（教学用，非生产配置）
apiVersion: jobset.x-k8s.io/v1alpha2
kind: JobSet
metadata:
  name: pretrain-405b
spec:
  failurePolicy:
    maxRestarts: 5
    restartStrategy: Recreate          # 节点级故障换节点；InPlaceRestart 需 feature gate
    rules:
      - action: RestartJobSet
        onJobFailureReasons: ["BackoffLimitExceeded", "PodFailurePolicy"]
  replicatedJobs:
    - name: workers
      replicas: 2048                   # 每节点一个 Pod（8 GPU/Pod）
      template:
        spec:
          template:
            spec:
              containers:
                - name: trainer
                  resources:
                    limits:
                      nvidia.com/gpu: 8
```

```python
# ByteCheckpoint 统一 save/load 接口（教学用，非优化实现；编排接口级）
import bytecheckpoint as bc
# 异步存档：staging（δ0）+ 后台 upload（δ1），双 future
bc.save(state_dict, path="tectonic://ckpt/step-12000", async_mode=True)
# 加载期 resharding：按任意新并行配置读回，免手工脚本
bc.load(path="tectonic://ckpt/step-12000", target_parallel_config=new_cfg)
```

数据游标与五分量（参数/优化器态/三路 RNG/全局游标/schedule 相位）的续训正确性归 training 7.4 §1/§5；本节只保证编排把存档搬到位，搬到位之后「接得上」由 training 侧语义保证。弹性伸缩（成员变化 → 新网格加载 → 全局游标不动）的编排接口归 3.2。

本章只讲 checkpoint 的平台编排，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 字节数 14N、最优间隔与续训语义的推导 | training 7.4 |
| JobSet failurePolicy 与 restartStrategy 的完整语义 | 3.1 |
| 弹性伸缩的成员协商与缩容规程 | 3.2 |
| 恢复总时间逐环分解与备机池 | 3.4 |
| 3FS CRAQ 与 KV cache 存储侧 | inference 2.4 |
| gang 原子准入与配额准入 | 2.1 / 2.2 |
| fleet goodput 聚合 | 8.2 |

## 总结

本章的心智模型：checkpoint 编排是把存档数学放进「路径有限、存储共享」的真实机群——字节由谁搬、走哪条路径搬、同时搬会怎样，三个问题都在单作业加存储无限的假设之外。逐跳分解给出瓶颈的位置：D2H 是每卡专属链路（聚合 819 TB/s），存储 fabric 是全 fleet 共享（可持续 2 TB/s），瓶颈跳是存储、比 D2H 聚合能力低约 400 倍——异步 staging 有效正是因为它把 GPU 从共享瓶颈跳解绑、只留在并行跳上。并发把单作业的毫无压力变成硬约束：可持续当且仅当争用窗口 W ≤ 存档间隔 τ，405B 算例的临界作业数约 27，28 份同规模作业就发散；且异步压 δ0 会缩短最优间隔、抬高带宽需求（×3.06），规模扩 8 倍再抬 ×2.83——频率与容量耦合，存储预算须按各作业 B_j/T*_j 之和而非单作业峰值。编排决策落在故障域匹配：restartStrategy 与存档位置要配对，InPlaceRestart 加节点本地存档最快但只适用节点健康的故障，节点级故障必须换节点、靠共享存储或 clique 复制取回。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 字节数与最优间隔（引用） | $B_{\mathrm{ckpt}}=14N$ （405B ≈ 5.7 TB）； $T^{\ast}=\sqrt{2\delta_0\cdot\mathrm{MTBF}}$ ；只有 $\delta_0$ 进 $T^{\ast}$ | 式 (1)(3)(4)；training 7.4 §2/§4/§6 |
| 单作业带宽需求 | 异步 $\delta_0=0.3$ s ⇒ $T^{\ast}=77.5$ s ⇒ 73.2 GB/s ≪ 2 TB/s；阻塞 24.0 GB/s | §2 表；式 (3) 代入 |
| 编排系统两形态 | ByteCheckpoint 共享存储 + async + load-time resharding（stall 降 54.20×）；NVRx 本地 + 复制 + InJob | §3；[A] / 教学参照 |
| JIT 归属 | just-in-time checkpointing = Microsoft EuroSys'24 [B]，非 NVRx 特性 | §3.2 坑注 |
| 瓶颈跳是存储 | 聚合 D2H 819 TB/s ≫ 存储 2 TB/s； $\delta_0\ll\delta_1$ 因 D2H 每卡并行、存储共享 | 式 (5)(6)；命题 1 |
| 并发可持续条件 | $`W=\sum_j B_j/\mathrm{BW}_{\mathrm{store}} \le \tau`$ ；本章例子 $J^{\ast}\approx 27$ | 式 (7)(8)；命题 2；练习 3 |
| 频率-容量耦合 | $`\mathrm{BW}_{\mathrm{req}}=\sum_j B_j/T^{\ast}_j`$ ；异步 ×3.06、规模 8× ×2.83、叠加 ×8.64 | 式 (9)；§5.2 |
| 存储拓扑读写不对称 | checkpoint 写多读少，CRAQ read-any 红利闲置；并行 FS/对象存储更贴合 | §6；inference 2.4 §7 |
| 续训编排 | restartStrategy × 存档位置匹配故障域；InPlaceRestart + 本地最快（节点健康故障） | §7 矩阵；3.1 |

## 练习

1.（计算 · [10]）逐跳代入（式 (5)(6)）：本章例子 405B / 16384 卡，每卡分片 0.35 GB。

   - (a) pinned D2H 教学值 50 GB/s 下每卡 D2H 下界；
   - (b) 每节点 8 卡 2.8 GB、NIC 400 Gbps（ = 50 GB/s）下节点上传下界；
   - (c) 集群写盘下界（5.7 TB / 2 TB/s）。

   校验：(c) 应与 training 7.4 §2 写盘下界约 2.8 s 一致（特例锚）；(a) 量纲为 ms、(c) 量纲为 s。

2.（计算 · [20]）争用窗口与频率-容量耦合（式 (7)(8)(9)）： $B=5.7$ TB、 $\tau=77.5$ s、 $`\mathrm{BW}_{\mathrm{store}} = 2`$ TB/s。(a) 单作业窗口 $W_1$ 与临界作业数 $J^{\ast}$ ；(b) $J=20$ 与 $J=30$ 的 $W$ 并判定可持续；(c) $\delta_0$ 从 2.8 s 降到 0.3 s，单作业带宽需求涨几倍；(d) $n_{\mathrm{GPU}}$ 扩 8 倍（ $\mathrm{MTBF}$ 缩 1/8，用练习 3 规模律），异步带宽需求再涨几倍。先预测 (b) 哪个发散再算。校验：守恒锚 $`W\cdot\mathrm{BW}_{\mathrm{store}} = \sum_j B_j`$ ；(c)(d) 倍数应分别等于 $\sqrt{2.8/0.3}$ 与 $\sqrt{8}$（式 (9) 特例）。

3.（推导 · [30]）证明命题 2（可持续性 $W\le\tau$ ）：(a) 写出每 $\tau$ 窗口的注入字节与服务字节（速率守恒）；(b) 设 $W>\tau$ ，构造队列每轮净增、证明单调发散（必要性）；(c) 设 $W\le\tau$ ，用 work-conserving 证明每轮可清空（充分性）；(d) 分析 $W=\tau$ 临界为何零余量、抖动会累积。校验：(b) 净增量 $`\sum_j B_j-\mathrm{BW}_{\mathrm{store}} \cdot\tau>0`$ 与式 (7) 一致；(d) 退化为单作业 $W_1=\tau$ 时恰好清空（特例锚）。

4.（代码 · [30]）流体仿真验证可持续阈值（教学用，非优化实现）：用 Python 模拟 $J$ 份作业每 $\tau$ 注入 $B$ 字节、存储以 $`\mathrm{BW}_{\mathrm{store}}`$ work-conserving 排空，跟踪 staging 队列长度随轮数演化。先写出预测—— $J=27$ 与 $J=28$ 队列各会怎样——再跑。(a) $J=27$ 跑 200 轮，队列是否有界；(b) $J=28$ 跑 200 轮，队列是否线性增长、斜率是否等于每轮净增 $`B-\mathrm{BW}_{\mathrm{store}} \cdot\tau/J`$ ；(c) 把 $\tau$ 从 77.5 s 缩到 27.4 s（规模 8×），观察临界 $J^{\ast}$ 如何移动。校验：(b) 斜率与式 (7) 净增一致（容差为流体离散步长误差）；(a) 有界、(b) 发散，与命题 2 判定一致。

## 参考

- [Wan et al., 2024](../references.md)：ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development，arXiv:2407.20143，[A]（key: bytecheckpoint），NSDI 2025 + ByteDance-Seed/ByteCheckpoint v0.0.3（无 git tag，version.py，HEAD 2026-02-02），2026-11-29 核实——framework-agnostic save/load、load-time resharding（6 个月 1870/13080/19844）、async/pinned D2H/parallel I/O、stall 降 54.20×（12.13×–161.50×）、save 9.96×/load 8.80×、端到端 6.05×/3.88×、建于 DCP commit 80c07df、ETTR 定义（§3.1）
- [NVIDIA, nvrx](../references.md)：NVIDIA/nvidia-resiliency-ext v0.7.1（key: nvrx），教学参照+官方实现，2026-11-25 发布，2026-11-29 核实——Local Checkpointing（CliqueReplicationStrategy）/ Async / InJob ft_launcher / Straggler 四组件、v0.7.x 移除 inprocess/ptl_resiliency/YAML、Python≥3.11/PyTorch≥2.9.0/CUDA≥12.8、release-notes 头部滞后注（§3.2）
- [Gupta et al., 2024](../references.md)：Just-In-Time Checkpointing: Low Cost Error Recovery from Deep Learning Training Failures（key: jit-checkpointing），[B] 无 arXiv，EuroSys 2024，DOI 10.1145/3627703.3650085，Microsoft Research India，2026-11-29 核实——JIT 概念正确归属（非 NVRx 特性）（§3.2 坑注）
- [Kubernetes SIGs, jobset](../references.md)：kubernetes-sigs/jobset v0.13.1（key: jobset-repo），教学参照+官方实现，2026-11-29 核实——failurePolicy 五动作 + restartStrategy 三档（Recreate/BlockingRecreate/InPlaceRestart）、podFailurePolicy DisruptionTarget、恢复吞吐 290 pods/s @ 15k 节点（§7；CRD 语义详见 3.1）
- [Grattafiori et al., 2024](../references.md)：The Llama 3 Herd of Models，arXiv:2407.21783，[A]（key: llama3），2026-11-29 核实——§3.3.1 存储数字（Tectonic 240 PB/7500 SSD 服务器/2 TB/s 可持续/7 TB/s 峰值、每 GPU 1 MB–4 GB、bursty writes）、RoCE 400 Gbps（§2/§4/§6）
- [Jiang et al., 2024](../references.md)：MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs，arXiv:2402.15627，[B]（key: megascale），无官方 repo，2026-11-29 核实——§4.4 两阶段 GPU→pinned host→后台异步写 HDFS + DP-group 单读广播（§6/§7）
- training 7.4 / inference 2.4 / 3.1 / 3.2 / 2.1 / 2.2 / 3.4 / 8.2（纯文字指引，不挂链接）：字节数 14N / MTBF / Young-Daly / staging 两段 δ0/δ1 / 练习 3 规模律（training 7.4）、3FS CRAQ 存储侧（inference 2.4 §7）、JobSet CRD 语义（3.1）、弹性编排接口（3.2）、gang 准入（2.1）、配额准入（2.2）、恢复总时间 R 逐环分解（3.4）、fleet goodput（8.2）——本章只点边界不展开
