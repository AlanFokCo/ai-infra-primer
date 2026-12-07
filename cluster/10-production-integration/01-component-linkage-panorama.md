# 10.1 组件联动全景（Component Linkage Panorama）

> 前九 Part 各讲一个组件——device plugin、调度器、Training Operator、KubeRay、KServe、Gateway、混部、DCGM、沙箱；但生产集群不是把组件堆在一起，而是把它们接对线。本章回答三个问题：控制面与数据面怎么接线（scheduler→device plugin→operator→gateway→observability）、组件间的接口数据流怎么构成「资源分配→作业编排→服务路由→监控告警→故障恢复」闭环、跨组件联动（故障 / 弹性 / RL）的闭环时延与故障传播怎么算 | 前置：前九 Part 全部（各章接口前面已讲，这里只接线、不重新推导）；重点接着用 3.4（R 六环）、4.4（RL 数据管线）、5.2（KEDA 弹性）、9.3（RL 沙箱）；下游 10.2（端到端集群构建）、10.3（选型与演进） | 锚点：kubernetes-sigs/jobset v0.13.1（[JobSet, repo](../references.md)，教学参照）、NVIDIA/NVSentinel v1.33.0（[NVIDIA, NVSentinel](../references.md)，教学参照）、kubernetes/node-problem-detector v1.37.0（[Kubernetes, npd](../references.md)，教学参照）、NVIDIA DCGM（[NVIDIA, DCGM](../references.md)，[C]）、KEDA v2.21.1（[KEDA, docs](../references.md)，[C]）、PyTorch elastic（[PyTorch, elastic](../references.md)，[C]）、verl-project/verl v0.9.1（[verl, repo](../references.md)，教学参照）——版本 2026-11-29 一手核实

## 1. 组件装齐了，集群为什么不收敛

把前九 Part 的组件装进同一个集群，为什么不等于一个能跑的集群？因为组件之间还要接线：device plugin 通告的健康设备数要流到 scheduler 的 allocatable，DCGM 的故障信号要流到 NVSentinel 的 cordon 动作，KEDA 的 metrics 要流到 HPA 的副本数、再流到 rendezvous 的重建。每条接线都是一个接口（gRPC / CRD watch / HTTP / ext_proc / PromQL）。接错一条或漏接一条，单个组件再正确，集群也收敛不到想要的状态。

本章回答三个问题：

1. **接线全景**——控制面 / 数据面怎么分层，scheduler→device plugin→operator→gateway→observability 怎么联动（§2-3）；
2. **联动案例**——故障 / 弹性 / RL 三条跨组件闭环各走哪些接口（§4）；
3. **闭环时延与故障传播**——联动闭环要多久（3.4 的 R 六环加上跨组件传播）、组件依赖图里故障怎么传、控制面凭什么最终一致（§5-6）。

**本章设定**：平台版本 K8S v1.37 / JobSet v0.13.1 / NVSentinel v1.33.0 / NPD v1.37.0 / KEDA v2.21.1 / verl v0.9.1（与前九 Part 各章一致）。fleet 数值照 3.4 的教学设定： $n_{\mathrm{GPU}} = 16384$、 $n_{\mathrm{node}} = 2048$（每节点 8 卡）、 $\mathrm{MTBF} \approx 10^{4}$ s、 $R = 295$ s（教学六环）。控制面吞吐取官方披露：kube-scheduler 默认 `--kube-api-qps=50` → 绑定约 70 pods/s（agent-sandbox docs 同一测量条件披露）、JobSet 故障恢复调度吞吐 290 pods/s @ 15k 节点（[JobSet, repo](../references.md)）。本章实测数字均引官方披露；跨组件传播 hop 的 watch lag / reconcile 周期为教学构造值，表中已注明。

**符号区分**（本书符号约定 §4.3）： $R$ = 恢复总成本、 $R_{\mathrm{detect}} \ldots R_{\mathrm{rebuild}}$ = 六个恢复环（3.4 式 (2) 已推导，这里直接用）； $\mathrm{MTBF}$ = 平均故障间隔、 $T^{\ast}$ = 最优存档间隔（training 7.4 已讲）； $n_{\mathrm{GPU}} / n_{\mathrm{node}}$ = fleet 的 GPU / 节点数（全书 $n$ 表示 rank 数，fleet 规模加下标，与裸 $n$ 区分）； $u_{\mathrm{GPU}}$ = GPU 利用率（加下标，与裸 $u$ 区分）； $G$ = goodput 有效时间占比（与 inference 的 $\mathcal{G}$ = per-GPU 吞吐不同）； $p_{\mathrm{fail}} / \lambda_{\mathrm{fail}}$ = 作业故障率 / 故障到达率（与 gpu 11.3 的 per-flit 误码率 $p$ 不是一回事）； $\lambda$ = 到达率、 $\rho$ = 排队利用率（inference 1.3/9.1 已讲，这里是排队语义，M/M/1 不重推）；容量写 $C_{\mathrm{cap}}$、配额写 $q_{\mathrm{quota}}$，加下标，与裸 $C$、裸 $q$ 区分。

本章另用几个局部符号： $n_{\mathrm{comp}}$ = 控制面组件数；本书 $N$ 表示参数量，「HPA 1↔N」里的 N 是 K8S 副本区间的记法，不是数学符号； $r_i$ = 第 $i$ 个控制面组件的处理率； $T_{\mathrm{loop}}$ = 联动闭环总时延； $T_{\mathrm{wire}}$ = 跨组件传播附加时延； $L$ = watch lag； $p_{\mathrm{rec}}$ = reconcile 周期； $a$ = 单 hop 动作时间。

前九 Part 的组件接口与公式前面都已讲过，本章只接线、不重新推导：device plugin allocatable（1.1）、gang all-or-nothing（2.1）、Kueue 配额准入（2.2）、JobSet failurePolicy（3.1）、rendezvous membership change（3.2）、checkpoint 加载（3.3）、R 六环（3.4 式 (2)）、KubeRay 四 CRD（4.1）、weight sync 编排（4.3）、RL 数据管线 min 吞吐（4.4 §6）、KServe 双轨 CRD（5.1）、KEDA 0↔1 / HPA 1↔N（5.2）、GIE EPP ext_proc（6.1）、混部 reclaim（7.1）、DCGM 观测流水线（8.1）、fleet goodput 聚合（8.2）、warm pool（9.2）、RL 沙箱吞吐（9.3）。本章要算的是接线全景、接口数据流闭环、三条跨组件联动案例，以及闭环时延的串联瓶颈、跨组件传播、依赖图故障传播与控制面最终一致收敛。

## 2. 控制面与数据面：谁决策、谁执行

一个集群有哪些组件、谁管控制谁管数据？先分层。控制面（control plane）是做决策、存元数据、发指令的组件集合——etcd（desired state 存储）、kube-apiserver（唯一入口）、kube-scheduler（绑定决策）、kube-controller-manager 与各 operator（reconcile 循环）。数据面（data plane）是真正执行负载、搬载荷的组件集合——kubelet、container runtime、GPU、推理引擎、沙箱、网络转发。这个分离全书反复出现：4.4 的 TransferQueue tag→meta / value→storage、E2B 的「control plane and data plane never mix」，都是同一原则在不同层的实例。

```
集群组件 wiring 全景（控制面 ── 数据面分层，箭头 = 接口数据流）

  控制面（决策 / 元数据 / reconcile）
  ┌──────────────────────────────────────────────────────────────┐
  │  etcd ◄── kube-apiserver（唯一入口，所有组件经此 watch/写）       │
  │    ▲            │                                             │
  │    │   ┌────────┼─────────┬──────────┬───────────┐            │
  │    │   ▼        ▼         ▼          ▼           ▼            │
  │  scheduler  Volcano/   Training   KubeRay    KServe/         │
  │  (绑定)     Kueue      Operator/  (RayCluster) Gateway+EPP   │
  │             (配额准入)  JobSet                   (路由)        │
  │    ▲                                   ▲                      │
  │    │ CRD watch                         │ ext_proc gRPC        │
  │  NVSentinel/NPD ◄── DCGM exporter ◄── Prometheus ◄── metrics  │
  │  (cordon/drain)      (8.1)            (告警)                  │
  └──────────────────────────────────────────────────────────────┘
       │ Allocate gRPC          │ bind / PodSpec        │ endpoint
       ▼                        ▼                      ▼
  数据面（执行 / 载荷）
  ┌──────────────────────────────────────────────────────────────┐
  │  device plugin ──► kubelet ──► container runtime ──► GPU/引擎  │
  │  (1.1 健康通告)     (CRI)       (gVisor/Kata/FC, 9.x)  /沙箱    │
  │  GPU Operator（1.4 驱动/toolkit/DCGM 部署）                    │
  └──────────────────────────────────────────────────────────────┘
```

读图有两条结构线。其一，**所有控制面组件经 apiserver 接线，不点对点直连**：scheduler 不直接问 device plugin，而是读 apiserver 里 node 对象的 allocatable（device plugin 经 ListAndWatch 把健康设备数 PATCH 上去，1.1 已讲）；NVSentinel 不直接改 JobSet，而是 cordon node（写 node 对象），JobSet controller watch 到 node 不可用再触发 restart。这是 K8S 声明式接线的核心——组件间通过共享的 etcd 状态间接联动，而非 RPC 直连。其二，**数据面只接收指令、不参与决策**：kubelet 拿 PodSpec 起容器，container runtime 按 RuntimeClass 选隔离（9.x），推理引擎按 EPP 给的 endpoint 接流量。控制面故障不直接杀数据面（§5.2 解耦命题）。

资源层到观测层的纵向接线（各章接口前面已讲）：device plugin（1.1）通告设备 → GPU Operator（1.4）部署驱动 / toolkit / DCGM → scheduler（2.x）按 allocatable 与配额绑定 → Training Operator / JobSet（3.1）或 KubeRay（4.1）编排作业 → KServe / Gateway（5.1 / 6.1）路由服务 → DCGM exporter（8.1）采 metrics → Prometheus 告警 → NPD / NVSentinel（3.4）治理 → 回到 scheduler 的 allocatable。这条纵向链就是「资源分配→作业编排→服务路由→监控告警→故障恢复」闭环的组件骨架（§3）。

## 3. 五段接口接成一个闭环

闭环各段走什么接口？把 §2 的纵向链拆成五段，逐段钉住接口形态（来源章见表）：

| 段 | 上游→下游 | 接口形态 | 载荷 | 来源章 |
| --- | --- | --- | --- | --- |
| 资源分配 | device plugin→kubelet→container | Allocate gRPC + CDI 注入 | 设备节点 / env / mount | 1.1 / 1.4 |
| 作业编排 | JobSet/KubeRay→scheduler→kubelet | CRD watch + bind + PodSpec | desired replicas / 角色拓扑 | 3.1 / 4.1 |
| 服务路由 | Gateway→EPP→endpoint | ext_proc gRPC 双向流 | x-gateway-destination-endpoint header | 6.1 |
| 监控告警 | DCGM exporter→Prometheus→alert | PromQL scrape + alert rule | field-ID 指标族 | 8.1 |
| 故障恢复 | NPD/NVSentinel→cordon/drain→JobSet restart | node condition + CEL + maintenance CR | NodeCondition / GPUReset | 3.4 |

```
接口数据流闭环（五段，控制面经 etcd 间接联动）

  ① 资源分配                ② 作业编排               ③ 服务路由
  device plugin ─Allocate─► kubelet      JobSet ─CRD─► scheduler ─bind─► kubelet     Gateway ─ext_proc─► EPP ─endpoint─► 引擎
       │                        │             │                                          │
       │ allocatable PATCH      │ Pod 运行    │ 流量                                     │ metrics
       ▼                        ▼             ▼                                          ▼
  ⑤ 故障恢复 ◄── cordon/drain ◄── NVSentinel ◄── alert ◄── Prometheus ◄── DCGM exporter ── ④ 监控告警
       │
       └── JobSet restart ──► checkpoint 加载（3.3）──► rendezvous 重建（3.2）──► 回 ②
```

闭环的关键接口是 **CRD + watch + reconcile**——控制面的通用接线范式。desired state 写进 etcd（JobSet spec.replicas、SandboxWarmPool spec.replicas），controller 经 informer watch 变更，reconcile 循环驱动 actual state 向 desired 收敛，status 写回 etcd 供下游 watch。组件间没有强一致事务（§6），靠这条范式达成最终一致。

两个接口细节值得钉住。其一，GIE EPP 经 Envoy ext_proc gRPC 双向流，`x-gateway-destination-endpoint` header 与 dynamic_metadata 须一致，否则 503/429（6.1 已讲）——这是服务路由段的正确性边界。其二，NVSentinel 直连 DCGM standalone（需 GPU Operator `dcgm.enabled=true`），**而非 dcgm-exporter**（3.4 已讲）——观测面（exporter 搬 metrics 进 Prometheus）与治理面（NVSentinel 直连 DCGM 做隔离）是两条不同的接线，混用会接错。

## 4. 三条闭环：故障、弹性、RL

三条闭环各走哪些组件？故障、弹性、RL——分别接着用 3.4、5.2 + 3.2、4.4 + 9.3 + 4.3 的结论，本章只把它们接成跨组件时序。

### 4.1 故障闭环：从坏卡信号到作业重启

```
故障联动时序（recap 3.4 全链，环→组件映射）

  DCGM poll 15s ──► NVSentinel health monitor ──► fatal=action≠NONE
       │ R_detect                                        │
       ▼                                                 ▼
  flight recorder / XID 154 定界 ──► fault quarantine（CEL cordon + 熔断）
       │ R_locate                          │ R_isolate
       ▼                                   ▼
  node drainer（allow-completion 等 checkpoint）──► maintenance CR
       │                                          │ GPUReset 秒级 / reboot 分钟级
       ▼                                          ▼
  JobSet failurePolicy restart ──► scheduler 绑定备机 ──► checkpoint 加载 ──► rendezvous 重建
       │ R_replace                    │ R_reload              │ R_rebuild
       └──────────────────── R = 295 s（教学六环，3.4 式 (2) recap）────────┘
```

各环映射到组件（3.4 §7 已讲）： $R_{\mathrm{detect}}$ = DCGM/NVSentinel poll、 $R_{\mathrm{locate}}$ = flight recorder + XID 154、 $R_{\mathrm{isolate}}$ = NVSentinel cordon/drain、 $R_{\mathrm{replace}}$ = scheduler + JobSet、 $R_{\mathrm{reload}}$ = checkpoint 存储（3.3）、 $R_{\mathrm{rebuild}}$ = rendezvous + NCCL（3.2）。

编排时序有两条正确性边界（3.4 已讲）：drain 前须等 checkpoint upload 完成（allow-completion 模式），否则丢档；熔断防大规模误隔离（5 min 窗 cordon 达 50% 节点跳闸）。而这条链的速率受最慢组件限，不是 JobSet 创建吞吐说了算——§5 展开。

### 4.2 弹性闭环：指标到副本数，再到整组重建

弹性闭环（5.2 + 3.2 已讲）：推理引擎 metrics（inflight / queue / saturation）→ Prometheus → KEDA ScaledObject（Prometheus scaler 直查，无需 adapter）→ 生成并拥有 HPA → 副本数变更 → 新 Pod 调度 → 训练侧 rendezvous 重建。

两个接口分工必注（5.2 已讲）：**KEDA 管 0↔1（activation phase，scaler IsActive），HPA 管 1↔N**；CPU/memory trigger 不支持 scale-to-zero（源码 always-active）。KEDA 默认 pollingInterval 30 s、cooldownPeriod 300 s（仅 scale-to-0）——这两个周期是弹性闭环的决策环时延来源（§5）。

训练侧弹性的关键边界（3.2 已讲）：torch elastic **membership change（scale up/down）均全 worker 停止、新 WorkerGroup、新 RANK/WORLD_SIZE**——所以弹性不是「加一个 Pod 就完事」，而是触发整组 rendezvous 重建（ $R_{\mathrm{rebuild}}$ 环）。KEDA 把副本从 N 调到 N+1，下游不是平滑扩容而是一次全停重启。

编排含义：弹性决策须把 rendezvous 重建成本算进闭环时延，频繁伸缩会被重建开销吃掉收益（5.2 的 stabilizationWindow / cooldown 正是为此）。

### 4.3 RL 闭环：生成、打分、训练、同步权重

RL 闭环（4.4 + 9.3 + 4.3 已讲）：rollout 引擎池生成轨迹 → reward 服务打分（RM GPU / 规则 CPU / 沙箱 CPU，4.4 §4.1）→ code reward 经 SandboxFusion 沙箱执行（9.3）→ trainer 消费就绪 batch 训练 → weight sync 广播新权重回 rollout（4.3）。verl AgentLoop 的 wake/sleep 是这条闭环的编排接口（9.3 §3 已讲）：generate_sequences 前 wake_up 全部 async LLM server（**触发推理引擎↔训练引擎权重同步**），完成后 sleep（释 KV + 权重 offload）。

```
RL 联动闭环（recap 4.4 数据管线 + 9.3 沙箱 + 4.3 weight sync）

  rollout 引擎池 ──轨迹──► replay buffer（TransferQueue tag/value）
       ▲                        │ 采就绪 batch
       │                        ▼
       │                   reward 服务 ──code──► SandboxFusion 沙箱（9.3）
       │                        │ score              │ 远程 CPU 池
       │                        ▼                     │
       │                   trainer 训练池 ◄───────────┘
       │                        │ 新权重
       └──── weight sync 广播（4.3）◄┘
              wake/sleep 触发（AgentLoop）
```

这条闭环把前九 Part 的多个组件接在一起——KubeRay（4.1）承载 Ray 集群、Kueue（2.2）管配额准入、沙箱（9.x）跑不可信代码、weight sync（4.3）同步权重、观测（8.1）监控各级速率。闭环吞吐 = $\min(r_{\mathrm{roll}}, r_{\mathrm{rew}}, r_{\mathrm{train}})$（4.4 §6 已讲），沙箱 reward 速率 $r_{\mathrm{sbx}} = n_{\mathrm{sbx}} / t_{\mathrm{exec}}$（9.3 式 (1)）——沙箱池太小则 reward 成瓶颈（9.3 命题 1）。10.2 将把这条闭环落成端到端 RL 集群参考架构。

## 5. 闭环要多久：串联瓶颈与故障传播

闭环要多久、故障怎么传？路线：先用 3.4 的 R 六环（数据面恢复时间），再揭示控制面串联吞吐瓶颈（§5.1）；然后画组件依赖图，钉住故障传播范围与控制面/数据面解耦（§5.2）——关键一步是认出创建侧吞吐与绑定侧吞吐是两个不同的闸，串联取 min。

### 5.1 恢复六环，与最慢组件决定的重调度速率

3.4 式 (2)（已推导，直接用）： $R = R_{\mathrm{detect}} + R_{\mathrm{locate}} + R_{\mathrm{isolate}} + R_{\mathrm{replace}} + R_{\mathrm{reload}} + R_{\mathrm{rebuild}}$，教学六环 15/30/60/120/10/60 s，合 $R = 295$ s ≈ 4.9 min； $R/\mathrm{MTBF} = 2.95\text{％}$、 $2R/T^{\ast} \approx 7.6$（R 主导故障损失，3.4 式 (3)）。这是数据面恢复时间。而控制面组件链的**串联吞吐瓶颈**决定重调度环的实际速率。

**命题 1**（控制面串联吞吐瓶颈）： $n_{\mathrm{comp}}$ 个控制面组件串联成联动链，各组件处理率 $r_i$，则稳态闭环处理率 $r_{\mathrm{loop}} = \min_i r_i$；重调度 $n_{\mathrm{pod}}$ 个 Pod 的时间下界 $T \ge n_{\mathrm{pod}} / \min_i r_i$。**证明**（路线：串联队列稳态各级速率相等，否则队列无界涨或饿死，关键一步是认出瓶颈级定整链速率）：稳态下相邻组件间队列长度有界，故进入率 = 离开率逐级相等，整链速率 = 最慢级速率 $\min_i r_i$； $n_{\mathrm{pod}}$ 个 Pod 以该速率通过，时间下界 $n_{\mathrm{pod}} / \min_i r_i$。证毕。完整展开留作练习 3。

串联瓶颈原理与 4.4 §6 数据管线结构相同（稳态各级速率相等），只是对象换成控制面组件链；这里新揭示的是创建侧与绑定侧两个吞吐闸取 min。

代入故障案例的 $R_{\mathrm{replace}}$ 环：JobSet controller 创建 Pod 吞吐 290 pods/s（[JobSet, repo](../references.md)，@15k 节点），但 kube-scheduler 绑定受 `--kube-api-qps=50` 限约 70 pods/s（agent-sandbox docs 同一测量条件）。串联取 min：

$$
r_{\mathrm{loop}} = \min(290, 70) = 70 \text{ pods/s} \qquad T \ge \frac{2048}{70} = 29.3 \text{ s} \qquad (1)
$$

> **坑**：把 JobSet 创建吞吐当成重调度速率。触发条件：见 3.4 取 JobSet 290 pods/s 得 2048 Pod ≈ 7 s 下界，就以为重调度 7 s 完成；现象：忽略 kube-scheduler 绑定侧 qps 限（~70 pods/s），实际绑定环下界 29.3 s。规避：创建快不等于绑定快——JobSet controller 把 Pod 对象写进 etcd 是创建侧（290/s），kube-scheduler 把 Pod 绑到 node 是绑定侧（qps 50 → ~70/s），串联取 min。三个数不矛盾：3.4 的 7 s 是 JobSet 创建侧下界、 $R_{\mathrm{replace}}$ 教学值 120 s 已含备机调度 + 容器启动，29.3 s 只是绑定环下界（不同环 / 不同侧）。agent-sandbox sustained ~70–85/s/pool 同受此 qps 与 per-pool workqueue 串行限（9.2 已讲）。

### 5.2 依赖图：一个组件挂了，影响谁

故障怎么传？画依赖图，钉住每个组件故障的影响域。

```
组件依赖图（箭头 = 依赖方向，A→B 表 B 依赖 A）

  etcd ──► apiserver ──► scheduler ──► kubelet ──► container runtime ──► 数据面负载
              │              ▲            │
              │              │            └──► （本地 PodSpec 缓存，独立维持已运行容器）
              ├──► controller-manager / 各 operator（JobSet/KubeRay/NVSentinel）
              ├──► device plugin（allocatable 通告）
              └──► DCGM exporter ──► Prometheus ──► NVSentinel（治理）
```

**命题 2**（控制面 / 数据面解耦）：控制面组件（etcd / apiserver / scheduler / controller-manager）故障时，已绑定运行的 Pod 数据面不被终止，只阻塞新调度 / 重调度 / 状态更新。**证明**（要点）：kubelet 本地缓存 PodSpec 并独立经 CRI 维持已运行容器，不依赖控制面在线；container runtime 与 GPU / 引擎的执行不经控制面；故控制面故障切断的是「决策→指令」通路（新 bind、reconcile），不是「已运行容器」的执行通路。证毕。

故障传播表（影响域 = 依赖该组件的未完成操作，不含已运行数据面，命题 2）：

| 故障组件 | 直接影响 | 传播到 | 已运行数据面 |
| --- | --- | --- | --- |
| device plugin | allocatable 降（健康通告减） | 新调度 GPU 失败 / Pending | 不受影响 |
| kube-scheduler | 新 Pod 不绑定 | 作业扩容 / 重调度停 | 不受影响 |
| etcd / apiserver | 控制面停（watch/写断） | 全部 reconcile / 新调度停 | 继续（kubelet 缓存） |
| DCGM / exporter | 观测盲区 | NVSentinel 检测环失效 | 不受影响（probe watchdog 兜底） |
| 沙箱运行时 | 该沙箱 workload 终止 | 隔离边界内（9.x） | 边界内终止，不扩散 host |

深层传播（命题 2 的另一面）：控制面故障虽不杀数据面，却**阻断故障恢复闭环**—— $R_{\mathrm{replace}}$ 依赖 scheduler 绑定备机、 $R_{\mathrm{isolate}}$ 依赖 NVSentinel 写 node condition，etcd 不可用时这些环全停。所以「控制面故障不影响已运行负载」不等于「控制面故障无代价」：代价是恢复能力丧失，正在跑的负载一旦再故障就无法自愈。这是组件依赖图揭示的运维优先级——控制面可用性是恢复闭环的前提。

## 6. 没有强一致事务：状态靠最终一致收敛

组件间没有强一致事务，状态怎么收敛？答案是最终一致（eventual consistency）：desired state 写进 etcd，各 controller 经 watch + reconcile 独立驱动 actual 向 desired 收敛，中间态可见且短暂不一致是设计常态。Pod 从 Pending→ContainerCreating→Running 的相位序列就是中间态——scheduler 已 bind 但 kubelet 还没起容器，这一瞬间「desired 已调度、actual 未运行」是合法中间态，不是 bug。

收敛时间怎么算（教学构造，hop 值标注）：信号跨组件传播每 hop 含 watch lag $L$（etcd watch 延迟）、reconcile 周期 $p_{\mathrm{rec}}$（controller 处理间隔）、动作时间 $a$。信号到达均匀分布在 watch/reconcile 周期内，期望等待半周期，故

$$
T_{\mathrm{wire}} = \sum_{\mathrm{hop}} \left( \frac{L}{2} + \frac{p_{\mathrm{rec}}}{2} + a \right) \qquad (2)
$$

代入故障案例的控制面传播 hop（教学值，单位 s）：

| hop | $L$ | $p_{\mathrm{rec}}$ | $a$ | $E[\mathrm{hop}]$ |
| --- | --- | --- | --- | --- |
| node condition→NVSentinel quarantine | 0.5 | 1.0 | 1.0 | 1.75 |
| quarantine→drain 决策 | 0.5 | 1.0 | 2.0 | 2.75 |
| drain→JobSet restart | 1.0 | 2.0 | 5.0 | 6.50 |

$T_{\mathrm{wire}}$ 期望 = $1.75 + 2.75 + 6.50 = 11.0$ s（上界 $\sum(L + p_{\mathrm{rec}} + a) = 14.0$ s）。

**注意**： $T_{\mathrm{wire}}$ 是控制面状态收敛的跨组件传播附加，与 §5.1 的数据面恢复时间 $R$ 是两个视角—— $R$ 含各环动作时间（3.4 已计）， $T_{\mathrm{wire}}$ 计组件间异步等待（watch/reconcile 队列），两者部分重叠（如 $R_{\mathrm{isolate}}$ 的 cordon 决策含 watch），不可简单相加得总时延；联动闭环总时延 $T_{\mathrm{loop}}$ 须按关键路径取重叠环的并集，本章给两视角各自的计算，精确合并留作练习 4 讨论。

watch lag 不是零：agent-sandbox 的 watch-lag 公式（9.2 已讲）effective per-pool refill ≈ min(rate, batchSize)/L，每 Sandbox 对象 ~10 KB（inlined podTemplate + managedFields），高密度 batch create 会 spike MVCC/watch ring——这是收敛时间随规模涨的来源。

> **坑**：把控制面中间态当 bug、把 watch lag 当零。触发条件：见 Pod 短暂 Pending 就判调度失败，或假设 etcd 写后所有组件瞬时可见；现象：误报故障 / 低估闭环时延。规避：中间态是最终一致的合法相位（Pending→ContainerCreating→Running），判失败须看 reconcile 是否持续收敛而非瞬时状态；watch 有 lag（高密度下 spike），收敛时间（式 (2)）须计 $L/2 + p_{\mathrm{rec}}/2$，informer relist 兜底丢事件。

最终一致的收敛条件（可判定论断）：reconcile 持续运行且 watch 不丢事件（informer 周期性 relist 兜底），则 actual 终收敛到 desired；若 reconcile 停止（controller 故障）或事件永久丢失且无 relist，则停在中间态。这接回 §5.2 命题 2：控制面故障阻断收敛，数据面虽继续但状态不再更新——最终一致的「最终」以控制面在线为前提。

## 总结

本章的心智模型：生产集群不是把组件堆在一起而是把它们接对线——控制面组件一律经 apiserver/etcd 间接联动、不点对点直连，数据面只接收指令不参与决策，五段接口（Allocate gRPC、CRD watch+bind、ext_proc、PromQL、node condition+CEL）接成「资源分配→作业编排→服务路由→监控告警→故障恢复」闭环，故障/弹性/RL 三条联动各走这些接口的不同组合。闭环的速率由最慢组件定：控制面串联吞吐取各级处理率的 min，JobSet 创建侧 290 pods/s 快不过 kube-scheduler 绑定侧约 70 pods/s，重调度 2048 Pod 的下界是 29.3 s 而非 7 s——创建快不等于绑定快。控制面与数据面解耦是有代价的解耦：etcd/scheduler 故障不杀已运行的 Pod（kubelet 本地缓存 PodSpec 独立维持容器），却阻断恢复闭环，正在跑的负载一旦再故障就无法自愈。组件间没有强一致事务，状态靠 watch + reconcile 最终一致收敛，跨组件传播附加时延按每 hop 半周期等待求和（教学三 hop 期望 11 s、上界 14 s），它与数据面恢复时间 R 部分重叠、不可简单相加；Pending→ContainerCreating→Running 的中间态是合法相位不是 bug。下表汇总本章论断与数值，供查阅。

| 论断 | 计算 / 证据 | 回指 |
| --- | --- | --- |
| 控制面经 apiserver/etcd 间接联动，不点对点直连；数据面只执行不决策 | wiring 全景图；声明式接线 | §2 |
| 闭环五段接口：Allocate gRPC / CRD watch+bind / ext_proc / PromQL / node condition+CEL | 接口表；EPP header 一致否则 503/429；NVSentinel 直连 DCGM 非 exporter | §3 |
| 故障链 DCGM→NVSentinel→drain→JobSet restart→checkpoint→rendezvous | R 六环→组件映射；3.4 已讲 | §4.1 |
| 弹性 KEDA 0↔1 / HPA 1↔N；membership change 全停重启新 WorkerGroup | 5.2 / 3.2 已讲；pollingInterval 30 s / cooldown 300 s | §4.2 |
| RL 闭环 rollout→reward→sandbox→train→weight sync；wake/sleep 触发权重同步 | 4.4 / 9.3 / 4.3 已讲；吞吐 min | §4.3 |
| 控制面串联吞吐 = min_i r_i；重调度下界 n_pod/min r_i；scheduler 70 vs JobSet 290 → 29.3 s | 式 (1)；命题 1；创建侧≠绑定侧 | §5.1、练习 3 |
| 控制面/数据面解耦：控制面故障不杀已运行数据面，但阻断恢复闭环 | 命题 2；故障传播表 | §5.2、练习 4 |
| 最终一致收敛 T_wire = Σ(L/2 + p_rec/2 + a)；教学 E=11 s / 上界 14 s；中间态合法 | 式 (2)；watch lag 非零；informer relist 兜底 | §6、练习 2 |

## 练习

1.（计算 · [10]）接口与来源。(a) 闭环五段各走什么接口形态（资源分配 / 作业编排 / 服务路由 / 监控告警 / 故障恢复）？(b) KEDA 与 HPA 各管哪段副本区间？(c) 先预测再答：NVSentinel 直连 DCGM 还是 dcgm-exporter？为什么观测面与治理面是两条接线？校验：(a) Allocate gRPC / CRD watch+bind / ext_proc gRPC / PromQL / node condition+CEL（§3 表）；(b) KEDA 0↔1、HPA 1↔N（5.2 已讲）；(c) 直连 DCGM standalone（需 dcgm.enabled=true），exporter 只搬 metrics 进 Prometheus 不做治理（§3）。

2.（计算 · [20]）闭环时延计算（式 (1)(2)）。(a) 用式 (1) 算 scheduler 70 pods/s 与 JobSet 290 pods/s 串联的重调度 2048 Pod 下界，并说明为何取 min 而非 290；(b) 用式 (2) 算 §6 表三 hop 的 $T_{\mathrm{wire}}$ 期望与上界；(c) 先预测再答： $T_{\mathrm{wire}}$ 与 $R = 295$ s 能否直接相加得闭环总时延？为什么？校验：(a) $\min(290,70)=70$、 $2048/70=29.3$ s（创建侧≠绑定侧，§5.1）；(b) 期望 11.0 s / 上界 14.0 s（§6 表）；(c) 不能简单相加，两视角部分重叠（ $R_{\mathrm{isolate}}$ 含 watch），须按关键路径取并集（§6 注意）。

3.（推导 · [30]）证明命题 1（控制面串联吞吐瓶颈）。(a) 把 $n_{\mathrm{comp}}$ 组件串联链写成相邻组件间队列，论证稳态下各级进入率 = 离开率（否则队列无界涨或饿死）；(b) 推出整链速率 $= \min_i r_i$，重调度 $n_{\mathrm{pod}}$ Pod 下界 $n_{\mathrm{pod}} / \min_i r_i$；(c) 用故障案例数值验证（scheduler 70 / JobSet 290 → 29.3 s），并说明这与 4.4 §6 数据管线 min 吞吐是结构相同的原理、不同对象；(d) 若某组件可并行处理（如多 pool 分片，9.2）， $r_i$ 怎么变、瓶颈是否转移（提示：并行提升该级 $r_i$，瓶颈移到下一最慢级）。校验：(b) 与式 (1) 一致；(c) 29.3 s（§5.1），对象是控制面组件链非 RL 数据管线；(d) 分片提升 $r_i$ 后 min 取下一最慢级（agent-sandbox 多 pool 分片，9.2 已讲）。

4.（分析 · [40]）故障传播与一致性。(a) 用 §5.2 依赖图与命题 2，分析 etcd 不可用时哪些环停、哪些数据面继续，并说明为何「不杀已运行负载」不等于「无代价」；(b) 用故障传播表，对比 device plugin 故障与 scheduler 故障的影响域差异（提示：allocatable 降 vs 新绑定停，已运行均不受影响）；(c) 用式 (2) 讨论 watch lag $L$ 随沙箱密度涨（每对象 ~10 KB、MVCC/watch ring spike）对收敛时间的影响，并给 informer relist 兜底的作用；(d) 设计一个验证「控制面中间态合法」的实验：先预测 Pod 从 bind 到 Running 的相位序列，再观察 Pending→ContainerCreating→Running，解释为何短暂 Pending 不是调度失败。校验：(a) 恢复闭环停（ $R_{\mathrm{replace}}$ / $R_{\mathrm{isolate}}$ 依赖控制面）、数据面继续（kubelet 缓存），代价是恢复能力丧失（§5.2）；(b) 影响域均不含已运行数据面（命题 2）；(c) $L$ 涨推高 $T_{\mathrm{wire}}$（式 (2)），relist 兜底丢事件（§6）；(d) 相位序列与 §6 一致，中间态是最终一致合法相位。

## 参考

- [JobSet, repo](../references.md)：kubernetes-sigs/jobset v0.13.1（key: jobset-repo，教学参照）——failurePolicy 五动作 + restartStrategy 三档；故障恢复调度吞吐 290 pods/s @ 15k 节点（§5.1 创建侧吞吐）
- [NVIDIA, NVSentinel](../references.md)：NVIDIA/NVSentinel v1.33.0（key: nvsentinel-repo，教学参照）——health monitors→quarantine（CEL+熔断）→drainer→remediation（GPUReset/reboot）→回服务；DCGM poll 15 s、fatal=action≠NONE、直连 DCGM 非 exporter（§3-4）
- [Kubernetes, npd](../references.md)：kubernetes/node-problem-detector v1.37.0（key: npd-repo，教学参照，org 纠正 kubernetes-sigs 404）——Problem API NodeCondition/Event、只报不治、Remedy Systems（§4.1）
- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs，[C] 官方规格披露·一手权威）——health 分层、field-ID 指标族、dcgm-exporter 仅导出 metrics 治理需上层（§3-4）
- [KEDA, docs](../references.md)：KEDA 官方 docs v2.21.1（key: keda-docs，[C] 官方规格披露·一手权威）——activation 0↔1 vs HPA 1↔N、CPU/mem 不支持 scale-to-zero、pollingInterval 30 s / cooldownPeriod 300 s、Prometheus scaler 直查（§4.2）
- [PyTorch, elastic](../references.md)：PyTorch elastic / torchrun 官方 docs（key: pytorch-elastic-docs，[C] 官方规格披露·一手权威）——membership change 全 worker 停止 / 新 WorkerGroup / 新 RANK/WORLD_SIZE、rendezvous 五性质（§4.2）
- [verl, repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo，教学参照）——AgentLoop wake/sleep 触发权重同步、RewardManager、TransferQueue 数据面（§4.3）
- [agent-sandbox, docs](../references.md)：K8S Agent Sandbox docs（key: agent-sandbox-docs，[C] 官方规格披露·一手权威，9.2 已讲）——sustained ~70–85/s/pool（kube-scheduler qps 50 上限）、watch-lag 公式 refill≈min(rate,batchSize)/L、每 Sandbox ~10 KB（§5-6）
- 纯文字指引（无独立链接的交叉引用，前九 Part 接口前面已讲）：1.1（device plugin allocatable / Allocate gRPC / CDI）、1.4（GPU Operator / DCGM exporter）、2.1（gang all-or-nothing）、2.2（Kueue 配额准入）、3.1（JobSet failurePolicy）、3.2（rendezvous membership change）、3.3（checkpoint 加载）、3.4 式 (2)(3)（R 六环 / R 主导）、4.1（KubeRay 四 CRD）、4.3（weight sync 编排）、4.4 §6（RL 数据管线 min 吞吐 / 背压）、5.1（KServe 双轨 CRD）、5.2（KEDA 0↔1 / HPA 1↔N / stabilizationWindow）、6.1（GIE EPP ext_proc / header 一致）、7.1（混部 reclaim）、8.1（DCGM 观测流水线）、8.2（fleet goodput 聚合）、9.2（warm pool / watch-lag）、9.3 式 (1) / 命题 1（RL 沙箱吞吐 / 瓶颈判据）；training 7.4（MTBF / T*）；inference 1.3/9.1（排队语义 ρ/λ）；gpu 11.3（XID 硬件诊断）；10.2（端到端集群构建）、10.3（选型与演进）
