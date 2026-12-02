# 5.3 PD 分离部署（PD Disaggregation Deployment）

> 原理前面已经算清：分离消干扰、xPyD 配比随 workload 定、KV 传输比重算便宜（inference 8.2/8.3）。可同一套原理落到 K8S 上，为什么 llm-d、Dynamo、AIBrix、LWS 长出四套互不相同的 CRD？prefill 池与 decode 池各自伸缩时配比会漂，RDMA 没配对时 TTFT 能差两个数量级——这两件事都由平台配置决定。本章讲 PD 分离的平台侧：四种 K8S 部署形态对照、Dynamo operator 的三通信平面与多机 gang 编排、部署格点上的集群资源计算、KV 传输的网络编排与 TTFT 计算、xPyD 运行态调节接口 | 前置：inference 8.2（PD goodput / xPyD / 传输 vs 重算阈值）、inference 8.3（KV 传输语义 / 暴露时间 / egress 带宽计算）、inference 8.4 §4（Dynamo PrefillRouter / KV-aware 成本模型式 (1) / 命题 1-2 / planner 双模）、gpu 9.2（GDR 硬件路径与带宽计算）已讲过，本章不重推；cluster 2.1（gang / all-or-nothing）、2.3（拓扑感知放置）、1.1（device plugin / extended resources）；下游 5.4（production-stack 与多模型）、6.1/6.2（Gateway API / 路由） | 锚点：[llm-d, docs](../references.md)（[C] 官方规格披露·一手权威，v1.0）、[llm-d, repo](../references.md)（教学参照·官方实现，v1.0.0）、[LWS, repo](../references.md)（教学参照，kubernetes-sigs/lws v1.0.0，DisaggregatedSet KEP-766）、[Dynamo, docs](../references.md)（[C]，v1.7.0 独立路径）、[Dynamo, repo](../references.md)（教学参照，ai-dynamo/dynamo v1.7.0）、[AIBrix, docs](../references.md)（[C]）、[AIBrix, repo](../references.md)（教学参照，v0.8.0）、[Grove, repo](../references.md)（教学参照，ai-dynamo/grove v0.2.1-beta1）、[KAI, repo](../references.md)（教学参照，kai-scheduler/KAI-Scheduler v0.19.0）——repo@tag 与 docs 2026-11-29 一手核实

## 1. 哪些前面已算清，本章讲什么

PD 分离的原理层与编排层代码在 inference 8.2/8.3/8.4 已讲，GDR 硬件路径在 gpu 9.2 已讲，本章只取结论、不重推。本章讲平台侧的四件事：**部署形态、operator 编排、集群资源计算、网络配置**——同一个 PD 分离在 K8S 上由谁承载、Pod 怎么互相发现、配比怎么在运行态维持、网络怎么配才不拖垮 TTFT。

| 前面已讲（不重推） | 结论一句 | 指引 |
| --- | --- | --- |
| colocated goodput 受更严 SLO 约束 | $`\mathcal{G}_{\mathrm{co}} = \min(\mathcal{G}_{\mathrm{TTFT}}, \mathcal{G}_{\mathrm{TPOT}})`$，决策耦合致 over-provision | inference 8.2 式 (1)、命题 1 |
| 稳态瓶颈与平衡配比 | $R_{\mathrm{sys}} = \min(n_P g_P, n_D g_D)$；连续最优平衡两池， $\mathcal{G}^{\ast}$ 调和形 | inference 8.2 式 (2)(3)、命题 2 |
| xPyD 配比双重无关性 | 按 KV 流量计时配比与 $\lambda$、TPOT 无关，只依赖 workload 形状 + 硬件 | inference 8.2 式 (8)、命题 4 |
| KV 传输时间 | $t_{\mathrm{xfer}} = \kappa L (T - T_{\mathrm{hit}}) / \mathrm{BW}$ | inference 8.3 式 (1) |
| TTFT 预算约束暴露时间 | $`\mathrm{BW}_{\mathrm{req}} = \kappa L T / t_{\mathrm{budget}}`$；layer-wise 把暴露压到末层尾巴 | inference 8.3 式 (4)(5)、命题 1 |
| 传输 vs 重算临界 | 带宽阈值 $\mathrm{BW}^{\ast} = \kappa L F_{\mathrm{eff}} / (2 N_{\mathrm{act}})$，非临界长度 | inference 8.2 式 (11)、命题 5 |
| Dynamo KV-aware 成本模型 | cost 三项（prefill 命中折减 + decode 负载 + 活跃请求）；cache-hot 不保证选中 | inference 8.4 §4 式 (1)、命题 1-2 |
| Dynamo planner 双模 | throughput 设副本下界 + load 实时调整；伸缩接线归 5.2 | inference 8.4 §4.3 |
| GDR 单 NIC 带宽 | $`\mathrm{BW}_{\mathrm{GDR}} = \min(\mathrm{BW}_{\mathrm{NIC}}, \mathrm{BW}_{\mathrm{PCIe}})`$；GDR 免 host bounce、不占 SM | gpu 9.2 式 (1)、§3 |

**本章设定**：平台版本 llm-d v1.0.0 / llm-d-router v1.0.0 / LWS v1.0.0（DisaggregatedSet KEP-766，需 controller v0.11.1+ 且 enableDisaggregatedSet）/ Dynamo v1.7.0（docs latest=v1.6.2 滞后，引用用 v1.7.0 独立路径）/ AIBrix v0.8.0 / Grove v0.2.1-beta1 / KAI v0.19.0 / KEDA v2.21.1，K8S 1.37，均 2026-11-29 核实。数值沿用两套既有设定，随文说明为什么换：PD goodput 与部署格点计算沿用 inference 8.2 的 13B / A100 论文设定（ $g_P = 5.6$、 $g_D = 10$ rps/GPU，便于核对论文原文）；KV 几何与传输计算沿用 inference 8.3 的 8B dense GQA bf16 @ H100（ $\kappa L = 131072$ B/token、 $T = 32768$ 时 KV 4.295 GB、400 Gbps 单 NIC = 50 GB/s，按 $10^9$ B/s）。部署形态例取 llm-d 官方 gpt-oss-120b xPyD 示例（8 个 TP=1 prefill + 2 个 TP=4 decode，16 GPU）。其余数值为教学构造值或官方披露，逐处声明。

符号声明（本书符号约定 §4.3）： $n$ = rank/GPU 数（gpu/training 的约定）； $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet GPU 总数 / 节点数； $n_P$ / $n_D$ = prefill / decode 两池 GPU 数、 $a_P$ / $a_D$ = 每实例 GPU 数、 $g_P$ / $g_D$ = 两池 per-GPU goodput、 $x$ / $y$ = 两池实例数（本章局部， $n_P = x a_P$、 $n_D = y a_D$）； $\mathcal{G}$ = per-GPU goodput（req/s/GPU，inference 的定义；**与 cluster goodput $G$ = 有效时间占比是两回事**）； $\lambda$ = 到达率、 $\rho$ = 排队利用率（inference 1.3/9.1 已讲，这里是排队语义；inference 8.2 式 (5)(7) 的 $\rho_P/\rho_D$ 是利用率余量 headroom，与这里的排队语义不同）； $\kappa$ / $L$ / $T$ = 每 token 每层 KV 字节 / 层数 / 序列长（inference 1.2/8.3 已讲）； $\mathrm{BW}$ = 带宽（GB/s， $10^9$ B/s）； $M$ = 消息总字节、 $\alpha$ = 每消息延迟（**不是 inference 的接受率**）、 $\beta$ = 每字节时间（通信模型，gpu 8.1 / training 4.1 已讲）； $u_{\mathrm{GPU}}$ = GPU 利用率； $q_{\mathrm{quota}}$ = 配额；bytes 一律用文字写出。

符号区分：GPU 利用率 $u_{\mathrm{GPU}}$ 与配额 $q_{\mathrm{quota}}$ 都带下标—— $q$ 在 inference 9.1 是 TTFT 排队分量预算，下标把本章的 $q_{\mathrm{quota}}$ 与它区分开。

PD goodput / xPyD 配比推导 / 传输 vs 重算阈值在 inference 8.2，KV 传输语义 / 暴露时间 / egress-ingress 公式在 inference 8.3，Dynamo PrefillRouter 流程 / KV-aware 成本模型式 (1) / 命题 1-2 / planner 双模结构在 inference 8.4 §4（本章只取结论与指针，**不重推成本模型**）；GDR 的 PCIe 直连机制 / peer memory / BAR1 / NIC-PCIe 带宽计算在 gpu 9.2（本章只讲 K8S 侧网络配置）；NIXL agent / descriptor 语义在 inference 8.3 §3。planner 的 K8S 伸缩接线（PlannerConfig / ScaledObject）在 5.2，Gateway API / EPP 接线在 6.1/6.2，本章只讲部署形态与 operator 承载。代码只到**配置级**（CRD / helm values / 网络配置片段）。数值全部为官方披露（[C] 标注）或显式教学假设，全部数值计算经独立 Python 重算（本书验证约定 §6.2）；教学配置一律标「教学用，非生产配置」。

## 2. 四种 K8S 部署形态：同一原理，四套 CRD

PD 分离看起来就是「prefill 一组 Pod、decode 一组 Pod」，为什么需要专门的 CRD？因为两组 Pod 不是独立的——它们要按配比耦合伸缩、要按版本协同升级、要在请求级互相发现并交接 KV。普通 Deployment 各管各的副本数，表达不了「P:D 比例锁定」「整组原子升级」「role 级路由」这三件事。四个平台各自长出一套 CRD 来补这个表达力缺口（[llm-d, docs](../references.md)，[C]；[LWS, repo](../references.md)，教学参照；[Dynamo, repo](../references.md)，教学参照；[AIBrix, docs](../references.md)，[C]）。

| 平台 | 承载 CRD / 形态 | role 区分 | 配比调节 | KV 传输接线 |
| --- | --- | --- | --- | --- |
| LWS DisaggregatedSet | `disaggregatedset.x-k8s.io/v1`，每 role 映射一个子 LWS | role 名（prefill/decode） | per-role RoleScaler `/scale`；ratio-preserving lockstep rollout | 由上层（llm-d 等）接 NIXL |
| llm-d v1.0 | 单 InferencePool + DisaggregatedSet（或 2 LWS） | `llm-d.ai/role` 标签 + decode routing sidecar | per-role replicas / patch-prefill / patch-decode | NIXL（TCP 5600 side-channel）/ SGLang bootstrap 8998 |
| Dynamo | DynamoGraphDeployment（DGD）`nvidia.com/v1beta1` | `ComponentType` 严格 enum（prefill/decode 一等值） | prefill/decode 独立 replicas + planner 自动 | NIXL VRAM→VRAM；多机 Grove/LWS |
| AIBrix | StormService→RoleSet→PodSet 三层 | role（prefill/decode）+ standard pod overflow | Pooled Mode role 独立伸缩（设计意图，autoscaling 未落地 #1260）/ Replica Mode 整 RoleSet | LMCache / NIXL（kvRole producer/consumer） |

四形态的共同底座是 LWS（LeaderWorkerSet）：把一组 Pod 当作一个 replication unit（leader + workers），提供组级滚动升级与 all-or-nothing 重启（2.3 / 5.2 已讲，[LWS, repo](../references.md)，教学参照）。DisaggregatedSet 是 LWS 之上的多 role 编排层（KEP-766）：一个 DisaggregatedSet 编排多个子 LWS，每个 role 一个，子 LWS 命名 `<ds>-<slice>-<rev>-<role>`（用 label 选，勿硬编码名）。它补的三件事正是普通 Deployment 缺的：

其一，**ratio-preserving lockstep rollout**。2–10 个 role 按锁定比例协同滚动升级——升级期间 P:D 配比保持不变，且各 role 版本同步推进（revision-aware）。lockstep 是必须的：prefill 与 decode 交接 KV，若 P 已升新版、D 还是旧版，KV 布局 / 传输协议可能不兼容；配比漂移则会让一池过载另一池闲置（§4 算这个损失）。rolloutStrategy 默认 maxSurge 0 / maxUnavailable 1（v1.0 设定）。

其二，**per-role 独立伸缩 via RoleScaler**。DisaggregatedSetRoleScaler（KEP-849）给每个 role 暴露 `/scale` 子资源，HPA / KEDA 可直接 target 某个 role 的 scaler（scaling.mode=External 时 controller 自动建 per-role scaler）。这是 xPyD 运行态调节的平台接口（§4.3）。

其三，**slices 与 subRoles**。slices 把整套拓扑复制成独立副本；subRoles（KEP-960）支持 Ordinal / Hash 两种 group identity，做 routing pool 分区。scaling during rollout（KEP-1022，Deferred / Immediate）允许升级途中伸缩。

```
DisaggregatedSet（KEP-766，role→子 LWS，ratio-preserving lockstep）

  DisaggregatedSet  spec.roles = [prefill, decode]   slices = 1
        │  orchestrates（每 role 一个子 LWS，label 选）
        ├──────────────────────────────┐
        ▼                              ▼
  子 LWS  <ds>-<slice>-<rev>-prefill   子 LWS  <ds>-<slice>-<rev>-decode
  ┌─────────────────────────┐        ┌─────────────────────────┐
  │ leader + workers (a_P)  │        │ leader + workers (a_D)  │
  │ Pod  Pod  ...  TP=1     │        │ Pod  Pod  ...  TP=4     │
  └───────────┬─────────────┘        └───────────┬─────────────┘
              │ RoleScaler /scale (prefill)      │ RoleScaler /scale (decode)
              │  HPA/KEDA target                 │  HPA/KEDA target
              └──────────────┬───────────────────┘
                             ▼
              lockstep rollout：P:D 比例锁定 + 版本同步推进
              KV 交接：prefill ──NIXL──► decode（§5 网络编排）
```

llm-d v1.0 的落地形态是**单 InferencePool + role 标签 + decode routing sidecar**（[llm-d, docs](../references.md)，[C]）：prefill 与 decode Pod 同属一个 InferencePool（Gateway API 的 backend，6.1 已讲），靠 `llm-d.ai/role=prefill|decode|prefill-decode` 标签区分；decode Pod 带一个 routing proxy sidecar，读 `x-llm-d-prefiller-host-port` header 把请求转给选中的 prefill。disagg-profile-handler 先跑 decode-profile 选 D，decider 判断 D 上 cached 多少、是否值得 disagg，若 uncached suffix 大再跑 prefill-profile 选 P，返回 P+D 对。vLLM nixlv2 默认两阶段（prefill 请求带 kv_transfer_params + max_tokens=1 抑制输出，取 transfer params 注入 decode 请求）；SGLang 并发（bootstrap_host/port/room 注入两请求）。工作负载底座用 DisaggregatedSet 或两个 LWS。

Dynamo 用 DGD 的 `ComponentType` 严格 enum（prefill/decode 一等值）区分 role（§3 详）；AIBrix 用 StormService→RoleSet→PodSet 三层，Replica Mode（RoleSet 独立副本，已知 P/D ratio）vs Pooled Mode（role 独立伸缩为设计意图，spec.mode=Pooled 时 replicas=1；autoscaling 尚未落地 Issue #1260，§4.3），另有 standard pod 作 overflow 安全阀 + prompt-length bucketing（[AIBrix, docs](../references.md)，[C]）。KServe LLMInferenceService 的 `spec.prefill` 建在 llm-d 层之上（5.1 已讲），production-stack 用 helm modelSpec prefill/decode + router `--prefill/decode-model-labels`（在 5.4）。

> **提点**：四形态不是互斥竞争，而是同一抽象的不同实现层——LWS/DisaggregatedSet 是工作负载底座（K8S SIG 标准），llm-d/Dynamo/AIBrix 是其上的编排与路由。选型先定底座（要不要 DisaggregatedSet 的 lockstep/RoleScaler），再定编排（路由 / planner / KV 管理）。GIE InferencePool（GA）+ LWS/DisaggregatedSet 正在成为事实标准底座（6.1 展开）。

## 3. Dynamo operator：三通信平面与多机 gang

一个 DGD 提交上去，operator 要把它变成一组会互相发现、能收请求、能报指标的 Pod。Dynamo 是引擎之上的编排层（不替换 vLLM/SGLang/TRT-LLM，inference 8.4 §4 已讲），其 K8S 承载由 Dynamo Operator + 一组 CRD 完成（[Dynamo, docs](../references.md)，[C]；[Dynamo, repo](../references.md)，教学参照）。

CRD 族（均 `nvidia.com` 组）：**DynamoGraphDeployment**（DGD，`v1beta1`，一张推理图 = frontend + 若干 component）/ **DynamoComponentDeployment**（DCD，单组件）/ **DynamoGraphDeploymentRequest**（DGDR，`v1beta2` experimental，simulation-backed 搜索 + candidate flow，intent-based 部署）/ **DynamoWorkerMetadata**（K8S discovery 载体）/ **DynamoPoolRelay**（v1.7，cross-pool 路由，每 graph 2 个 active Relay pod）。operator 为图创建 `<name>-frontend` ClusterIP Service:8000 作入口。DGD 里 prefill/decode 组件以 `ComponentType` 严格 enum 区分（v1beta1 一等值，pod label `nvidia.com/dynamo-component-type`），operator + router 按此路由。

> **坑**：把 `subComponentType` 当 v1beta1 字段写。触发条件：照 disaggregated-serving/overview.md 示例抄 `subComponentType: prefill/decode`；现象：版本混用——该 docs 页示例仍是 `nvidia.com/v1alpha1`（`spec.services` map），`subComponentType` 是 v1alpha1 的 disaggregated serving workaround。事实（common.go@v1.7.0 L27-42 逐字）：**v1beta1 的 `ComponentType` 是严格 enum**（frontend/worker/prefill/decode/planner/epp/lpx），prefill/decode 是一等值，`spec.components` 是 list（每组件带 podTemplate）；v1alpha1 才用 `spec.services` map + `subComponentType`。规避：v1beta1 写 `ComponentType` enum，勿混 v1alpha1 workaround；docs overview 页滞后，以 deploy-with-dgd.md（v1beta1）+ 源码为准。

**三通信平面**是 Dynamo 区别于「一组 Deployment」的关键——它把发现、请求、事件三类流量分到三条独立通道（[Dynamo, docs](../references.md)，[C]，architecture）：

| 平面 | 职责 | K8S + operator 后端 | local / bare-metal 后端 | 环境变量 |
| --- | --- | --- | --- | --- |
| Discovery | worker 注册 / 发现 / 剔 stale | DynamoWorkerMetadata + EndpointSlice | etcd（lease 剔 stale） | `DYN_DISCOVERY_BACKEND=kubernetes` |
| Request | 请求转发（frontend→worker） | tcp（默认）/ nats | tcp / nats | `DYN_REQUEST_PLANE`，codec msgpack/json |
| Event | KV events / telemetry / FPM | zmq（默认）/ nats | zmq / nats | `DYN_EVENT_PLANE` |

```
Dynamo 三平面（K8S + operator 后端）

  control plane: Dynamo Operator（watch DGD → reconcile DCD/Pod）
        │ 创建 <name>-frontend ClusterIP Service:8000
        ▼
  ┌──────────────┐   discovery: DynamoWorkerMetadata + EndpointSlice
  │   Frontend   │◄──────────────────────────────────────────┐
  │  (router)    │   request plane: tcp(默认)/nats            │
  └──────┬───────┘──────────────────────┐                   │
         │                              ▼                   │
         │                     ┌─────────────────┐  ┌─────────────────┐
         │                     │ prefill worker  │  │ decode worker   │
         │                     │ ComponentType   │  │ ComponentType   │
         │                     │ =prefill        │  │ =decode         │
         │                     └────────┬────────┘  └────────┬────────┘
         │   event plane: zmq(默认)/nats  │  KV events/FPM     │
         └────────────────────────────────┴───────────────────┘
              KV 数据面：NIXL VRAM→VRAM 直传（不经三平面，§5）
```

三平面分离的设计动机：discovery 是小字节控制面（worker 元数据），request 是请求热路径，event 是高频遥测（KV create/release、ForwardPassMetrics）——三者带宽 / 延迟 / 可靠性诉求不同，混在一条通道会互相干扰。K8S 后端用原生 API 对象（DynamoWorkerMetadata + EndpointSlice）做发现，避免额外部署 etcd；bare-metal 才用 etcd。**KV 数据面不走三平面**——它走 NIXL VRAM→VRAM 直传（§5），三平面只传控制 / 请求 / 事件。这与 inference 8.3 §3 NIXL metadata「控制路径非数据路径」、8.4 §4 bootstrap「纯控制面」是同一条设计原则。

**多机编排须 gang，operator 硬报错**。单组件跨多节点（multinode.nodeCount > 1）时，Dynamo 要求底层有 gang 调度与组编排，二选一（[Dynamo, docs](../references.md)，[C]，multinode-orchestration）：

- **Grove（默认）+ KAI Scheduler**：Grove（ai-dynamo/grove，「Network Topology Aware Gang Scheduling & Autoscaling」）做组编排，KAI（kai-scheduler/KAI-Scheduler）做 gang 调度。Dynamo 1.7.0 要求 Grove v0.2.0-beta1（grove.io/v1beta1 storage + v1alpha1 served + conversion webhook）；1.6.x 要求 KAI ≥ v0.17.0。
- **LWS + Volcano**：LWS 做组编排，Volcano 做 gang（2.1 已讲）。LWS 版本双路径：DisaggregatedSet（DS）路径需 LWS v0.10.0+（当前 Dynamo operator 依赖，serves `disaggregatedset.x-k8s.io/v1`）；标准 DCD 路径支持 LWS v0.7.0+（[Dynamo, docs](../references.md)，[C]，multinode-orchestration）。

无 Grove / LWS 时 operator 对多节点组件**硬报错**（不是静默降级）——因为多机 TP/PP 要求全部 rank 原子就绪（2.1 的 gang 死锁命题），逐 Pod 调度会死锁。rank 标识用可移植别名 `DYNAMO_RANK` / `DYNAMO_LEADER_ADDRESS`（Grove 映射 `GROVE_PCSG_POD_INDEX`、LWS 映射 `LWS_WORKER_INDEX`）。引擎接线各异：vLLM 用 Ray、SGLang 用 `--dist-init-addr`/`--nnodes`、TRT-LLM 用 MPI。

> **坑**：把 Dynamo 多节点当普通 Deployment 部署。触发条件：multinode.nodeCount > 1 但集群没装 Grove+KAI 或 LWS+Volcano；现象：operator 直接报错拒绝 reconcile，组件起不来。规避：多机 PD 先装 gang 底座（Grove+KAI 或 LWS+Volcano），再提交 DGD；org 已迁出 NVIDIA（grove→ai-dynamo/grove、KAI→kai-scheduler/KAI-Scheduler），引用须用新 org。

planner 与 operator 的联动：planner 更新 desired worker counts → operator reconcile 增删 Pod（planner 双模结构见 inference 8.4 §4.3，K8S 伸缩接线 / PlannerConfig 字段在 5.2，本章不展开）。**scale-down 限制**：worker 终止不等 in-flight 请求，靠 min_endpoint / prefill_min_endpoint / decode_min_endpoint 兜底（请求迁移 / 容错见 §6）。

## 4. PD 部署的集群资源计算：格点上的配比

配比在 inference 8.2 算清了（式 (8)：由 workload 形状 + 硬件定，与 $\lambda$、TPOT 无关），为什么落到 K8S 还是阶梯函数？因为部署的最小单位不是 GPU 而是**实例**（一个 LWS group / 一个 TP 域），实例粒度 $a_P$/ $a_D$ 把连续配比量子化到格点。本节把这个部署损失算到数。

### 4.1 部署格点命题

路线：先写整数实例的 ceil sizing，再证它给出最小 GPU 部署，最后对连续下界读取整损失——关键一步是认出可行 $(n_P, n_D)$ 被实例粒度锁在格点上。

**命题 1**（gang 量子化部署的最小 GPU 数）。设目标系统率 $R$，P/D 每实例 GPU 数 $a_P$/ $a_D$，per-GPU goodput $g_P$/ $g_D$（inference 8.2 已讲），每实例 goodput $h_P = a_P g_P$、 $h_D = a_D g_D$。满足容量 $\ge R$ 的最小整数实例部署为 $x^{\ast} = \lceil R / h_P \rceil$、 $y^{\ast} = \lceil R / h_D \rceil$，对应 GPU 数 $n_{\mathrm{GPU}}^{\ast} = x^{\ast} a_P + y^{\ast} a_D$；任何可行整数部署 GPU 数 $\ge n_{\mathrm{GPU}}^{\ast}$，且 $n_{\mathrm{GPU}}^{\ast} \ge R / \mathcal{G}^{\ast}$（连续下界， $\mathcal{G}^{\ast} = g_P g_D / (g_P + g_D)$，inference 8.2 式 (3)）。

**证明**（路线：ceil 最小性 → 单调求和 → 对连续下界，三步）。其一， $x^{\ast} = \lceil R / h_P \rceil$ 是使 $x h_P \ge R$ 的最小整数 $x$（ceil 定义）， $y^{\ast}$ 同理；两池容量须各自 $\ge R$ 才能串联服务 $R$（8.2 式 (2) 的流量守恒），故 $(x^{\ast}, y^{\ast})$ 是逐分量最小可行整数解。其二， $a_P, a_D > 0$， $n_{\mathrm{GPU}} = x a_P + y a_D$ 对 $x, y$ 单调增，逐分量最小 → 总和最小，任何可行部署 $\ge n_{\mathrm{GPU}}^{\ast}$。其三， $x^{\ast} \ge R / h_P$、 $y^{\ast} \ge R / h_D$，故 $n_{\mathrm{GPU}}^{\ast} \ge (R / h_P) a_P + (R / h_D) a_D = R / g_P + R / g_D = R / \mathcal{G}^{\ast}$。等号仅当 $R / h_P$、 $R / h_D$ 皆整数（ceil 不放大）且配比恰平衡。证毕。

正例（inference 8.2 论文设定， $g_P = 5.6$、 $g_D = 10$、 $R = 10$ rps，单卡实例 $a_P = a_D = 1$）： $x^{\ast} = \lceil 10 / 5.6 \rceil = 2$、 $y^{\ast} = \lceil 10 / 10 \rceil = 1$， $n_{\mathrm{GPU}}^{\ast} = 3$， $R_{\mathrm{sys}} = \min(2 \times 5.6, 10) = 10$ rps，$`\mathcal{G}_{\mathrm{dep}} = 10 / 3 = 3.33`$ rps/GPU。连续下界 $R / \mathcal{G}^{\ast} = 10 / 3.59 = 2.79$ GPU——取整把 2.79 抬到 3，损失约 7%（与 8.2 §2 同一计算）。

边界反例（粒度放大）：同 $R = 10$，改 TP=4 实例 $a_P = a_D = 4$，则 $h_P = 22.4$、 $h_D = 40$， $x^{\ast} = \lceil 10 / 22.4 \rceil = 1$、 $y^{\ast} = \lceil 10 / 40 \rceil = 1$， $n_{\mathrm{GPU}}^{\ast} = 8$， $R_{\mathrm{sys}} = \min(22.4, 40) = 22.4$ rps，$`\mathcal{G}_{\mathrm{dep}} = 22.4 / 8 = 2.8`$ rps/GPU。连续下界仍是 2.79 GPU，部署却要 8 GPU——**provisioning 开销 2.87×**，goodput 损失 22%。机制：实例粒度越大，格点越稀疏，ceil 把配比推离平衡线越远。所以 gang 量子（实例 GPU 数）是部署成本里的隐藏项：大 TP 域省了实例数，却可能因取整浪费更多 GPU。

> **说明**：本计算假设 per-GPU goodput $g_P$/ $g_D$ 不随实例并行度变（隔离取整效应）。实际 TP=4 的通信折损会改 $g_P$/ $g_D$（inference 8.1 的并行计算），须 profiling 定；这里只演示粒度→取整的结构效应，不是 TP 效率计算。

### 4.2 KV 网络带宽需求

两池配比定的是 GPU 数，KV 传输定的是网络带宽需求。实例级聚合计算见 inference 8.2 §2（OPT-66B 单条 512-token KV ≈ 1.13 GB，10 rps → 11.3 GB/s = 90 Gbps 使传输开销不可见）。写成平台带宽需求式：每请求 P→D 传 $\kappa L T_{\mathrm{in}}$ 字节（inference 8.3 式 (1) 的分子，取 $T_{\mathrm{hit}} = 0$ 全 miss 情形），到达率 $\lambda$ 下 P 池聚合 egress 需求

$$\mathrm{BW}_{\mathrm{KV}} = \lambda \cdot \kappa L T_{\mathrm{in}} \qquad (1)$$

符号表：$`\mathrm{BW}_{\mathrm{KV}}`$ = P 池聚合 KV egress 带宽需求（GB/s）； $\lambda$ = 到达率； $\kappa L$ = 每 token KV 字节； $T_{\mathrm{in}}$ = 输入长。代入 8B 设定（ $\kappa L = 131072$ B/token、 $T_{\mathrm{in}} = 4096$、 $\lambda = 10$）：每请求 KV 0.537 GB，聚合 5.37 GB/s = 42.9 Gbps；若 $n_P = 2$，每 P-GPU 份额 2.68 GB/s。这个份额必须由集群网络配置提供（§5）——RDMA 单 NIC 50 GB/s 远高于此，TCP fallback 则可能不够。

per-GPU 完全隐藏的 egress 需求恒等于 $\mathrm{BW}^{\ast}$（inference 8.3 命题 2，**算力饱和情形**：prefill 处理率打满、与 $\lambda$ 无关）。式 (1) 与 $\mathrm{BW}^{\ast}$ 含义不同，勿混：式 (1) 是到达率驱动的**实际聚合 egress**（网络须承载的持续负载，随 $\lambda$）， $\mathrm{BW}^{\ast}$ 是算力饱和时完全隐藏所需的 **per-GPU 峰值 egress**；仅当 P 池持续算力饱和（到达率 = P 池满负荷处理率、无空闲）时，式 (1) 除以 $n_P$ 才等于 $\mathrm{BW}^{\ast}$。本例 per-P-GPU 2.68 GB/s $\lt \mathrm{BW}^{\ast}$ 4.05 GB/s（8B 设定，inference 8.3 §6.2），即 P 池未持续饱和——网络容量按式 (1) 聚合负载配，完全隐藏判据按 $\mathrm{BW}^{\ast}$ 核，两者勿混。

### 4.3 xPyD 运行态调节的平台接口

配比不是部署时定死（inference 8.2 §4：workload 漂移触发 replan）。运行态调节的平台接口四形态各异：

- **DisaggregatedSet RoleScaler**：per-role `/scale` 子资源，HPA / KEDA target 某 role 独立伸缩（§2）；ratio-preserving lockstep 保证升级期配比不漂。
- **Dynamo runtime xPyD**：worker 运行时加入（register discovery + 发布 RuntimeConfig 含 KV capacity）/ 移除（drain 活跃请求 + deregister），router 经 discovery 自动发现（inference 8.4 §4.1）；planner 按 SLA 自动调 desired counts（§3）。
- **AIBrix Pooled Mode**：role 独立伸缩是**设计意图**（spec.mode=Pooled），**autoscaling 尚未落地（官方 Warning：Issue #1260，spec.replicas>1 被拒）**——现只能手动调 RoleSet spec 各 role replicas 作替代；Replica Mode 则整 RoleSet 按已知 ratio 复制。
- **llm-d**：per-role replicas 或 patch-prefill / patch-decode；官方 xPyD 示例 gpt-oss-120b 5k ISL / 250 OSL → 8 个 TP=1 prefill + 2 个 TP=4 decode（16 GPU，[llm-d, repo](../references.md)，教学参照）。

两池不能各按本地指标随便伸缩：配比偏离平衡线时 $R_{\mathrm{sys}} = \min(n_P g_P, n_D g_D)$ 受短板限制，长板池容量闲置（8.2 命题 2）。ratio-preserving lockstep（DisaggregatedSet）或中心化 rate-matching（Dynamo planner / Beyond-the-Buzz integer solver，inference 8.2 §4）就是维持平衡的平台机制。独立伸缩接口（RoleScaler）须配 ratio 约束或外部控制器，否则配比漂移浪费容量。

## 5. KV 传输的集群网络编排：TTFT 的两个数量级

同样的 KV 字节，换个网络配置 TTFT 能差两个数量级，原因在 $t_{\mathrm{xfer}} = \kappa L T / \mathrm{BW}$（inference 8.3 式 (1)）里的 $\mathrm{BW}$ 不是自由参数——它由 K8S 网络编排决定：Pod 拿不拿得到 RDMA 设备、NIC 能不能直访 HBM（GDR），全看平台配置。配错了，NIXL/UCX 静默 fallback 到 TCP，有效带宽掉两个数量级，传输项主导 TTFT。

### 5.1 网络配置决定走哪条路

KV 走 RDMA GDR 直传还是 TCP host 中转，取决于三层配置（[llm-d, repo](../references.md)，教学参照；[llm-d, docs](../references.md)，[C]）：

| 层 | 配置 | 资源 / 接口 | 缺省后果 |
| --- | --- | --- | --- |
| RDMA 设备暴露 | RDMA device plugin | `rdma/ib`（每 Pod 一个） | Pod 拿不到 RDMA 设备 |
| | SR-IOV VF | `nvidia.com/sriov-rdma-vf` | 无 VF 可分配 |
| | DRA DeviceClass | `dranet-rdma`（NIC 对齐 GPU PCIe root） | 无结构化 RDMA 分配 |
| GDR 可行性 | nvidia-peermem / BAR1 / IOMMU / GPU-NIC 同 root complex | gpu 9.2 §3/§7 已讲 | GDR 静默退回 bounce |
| 传输后端选择 | UCX_TLS / NIXL backend | UCX（IB/RoCE）/ UCCL / libfabric（EFA） | fallback TCP（仅测试） |

device plugin / extended resources 的整数语义见 1.1；DRA 结构化分配见 1.3；GPU-NIC PCIe root 对齐由 Topology Manager / DRA 标准属性（pcieRoot）保证（[K8S, topology-manager](../references.md)，[C]）。GDR 的硬件前提——同 upstream root complex、IOMMU 1:1、BAR1 容量、nvidia-peermem 手动 modprobe——在 gpu 9.2 §3/§7 已讲，本章不重推，只强调**这些是平台侧须配对的项**：任一缺失，GDR 不成立，KV 退回 host bounce 或 TCP。**NVLink 不能跨 Pod 边界**（K8S 不可用），所以跨机 KV 只能走 RDMA / TCP，不能走 NVLink（[llm-d, docs](../references.md)，[C]）。NIXL side-channel 握手走 TCP 5600（控制面小字节），SGLang bootstrap port 8998——控制面 TCP 无妨，数据面必须 RDMA。

### 5.2 RDMA vs TCP fallback：披露与机制

Dynamo 官方 install docs 披露的对照数字（特定部署场景，[Dynamo, docs](../references.md)，[C]）：同一 PD 分离部署，RDMA 路径 TTFT 约 200–500 ms，TCP fallback 约 98 s——退化约 200–500×（ $98 / 0.5 = 196$、 $98 / 0.2 = 490$）。

机制：传输主导时 TTFT 的传输项 $\approx t_{\mathrm{xfer}} = S_{\mathrm{KV}} / \mathrm{BW}$（ $S_{\mathrm{KV}}$ = KV 字节），故 TTFT 比反推有效带宽比约 196 至 490 倍。RDMA GDR 路径 NIC 直访 HBM、免 host bounce（gpu 9.2：单口 400G = 50 GB/s 级、host DRAM 零流量）；TCP fallback 走内核协议栈 + host 内存中转，有效带宽可低至 0.1 GB/s 级——两个数量级的带宽差直接折成两个数量级的 TTFT 差。

教学带宽计算（显式教学假设，非官方测量）：8B 设定 $T = 32768$ 的 KV 4.295 GB，RDMA 50 GB/s 下 $t_{\mathrm{xfer}} = 85.9$ ms；若 TCP fallback 有效带宽 0.2 GB/s（教学值，依 NIC/CPU/内核参数）， $t_{\mathrm{xfer}} = 21.5$ s——比值 250×，与披露 ~200–500× 同量级。披露的 98 s 对应更大 KV / 更慢 TCP 路径的特定场景，本章不反推其精确几何，只引其量级。

> **坑**：以为「PD 分离部署成功 = KV 传输走 RDMA」。触发条件：Pod 起来了、请求能路由，但 RDMA device plugin 没装 / GDR 前提没配对；现象：NIXL/UCX 静默 fallback TCP，功能正常但 TTFT 暴涨两个数量级，SLO 全违约。规避：部署后核 KV 路径（UCX_TLS / NIXL backend 日志 + 带宽实测），确认走 RDMA GDR 而非 TCP；把 `rdma/ib` 资源请求与 GDR 前提（gpu 9.2 §7）进部署 checklist。

### 5.3 多机 PD 拓扑放置

跨机 KV 传输的带宽还受放置影响：P 实例与 D 实例若放在不同 rail / 不同 leaf switch 下，KV 流量跨 rail 多跳，有效带宽降（gpu 10.1 rail-optimized / 2.3 拓扑感知放置已讲）。平台侧要做的是把「P/D 对尽量同拓扑域」变成调度约束——Kueue TAS / Volcano network-topology-aware plugin / LWS exclusive topology（2.3 已讲）。GKE 的 DRANET RoCE 支持 hairpin + cross-rail（[llm-d, repo](../references.md)，教学参照）。多机 PD 的 gang 底座（Grove+KAI / LWS+Volcano，§3）同时承载拓扑约束。放置目标函数与跨域代价计算在 2.3，本章只指针。

## 6. rollout、容错与形态选型

PD 分离的运维难点在「两池协同变更」与「请求级容错」。四平台的机制对照（[llm-d, docs](../references.md)，[C]；[Dynamo, docs](../references.md)，[C]；[AIBrix, docs](../references.md)，[C]；[LWS, repo](../references.md)，教学参照）：

| 关注点 | 机制 | 平台 |
| --- | --- | --- |
| 升级期配比保持 | ratio-preserving lockstep + revision-aware routing（screener pin 单 revision） | DisaggregatedSet / llm-d |
| 缩容不丢请求 | drain-before-delete（`aibrix.ai/draining=true` + drain-start-time + timeoutSeconds） | AIBrix |
| scale-down 杀 in-flight | worker 终止不等 in-flight，min_endpoint 兜底 | Dynamo planner |
| 请求级容错 | Frontend `--migration-limit N`（默认 0 off）迁移 in-flight；sidecar 引擎死自动重启重注册 | Dynamo |
| 整组重启 | all-or-nothing restart（RecreateGroupOnPodRestart）+ maxGroupRestarts / restartBackoff（KEP-820） | LWS / DisaggregatedSet |

grace period / 请求迁移的弹性理论见 inference 8.5，本章只列各平台的 K8S 实现。Dynamo 请求迁移另有 `--migration-max-seq-len` 与 local worker inhibition（`DYN_RUNTIME_INHIBITED_DURATION_SECS` 默认 5 s）。

选型论断（可判定，每行回指）：

| 场景 | 选 | 依据 |
| --- | --- | --- |
| 要 K8S SIG 标准底座 + lockstep/RoleScaler | LWS DisaggregatedSet + llm-d | KEP-766 一等公民 CRD，GIE InferencePool 集成（§2） |
| 多引擎混合 fleet + SLA planner + 请求迁移 | Dynamo operator | 三平面 + Grove/LWS 多机 + planner（§3/§6） |
| ByteDance 栈 + KV offloading + gateway plugins | AIBrix StormService | Pooled Mode + standard overflow + L1/L2 KV（5.4） |
| 多机 TP/PP 组件 | 必装 Grove+KAI 或 LWS+Volcano | operator 硬报错，gang 原子准入（§3，2.1 已讲） |
| 跨机 KV 低 TTFT | RDMA device plugin + GDR 配对 | TCP fallback ~200–500× 退化（§5） |

一条边界论断：**部署形态选型与引擎选型正交**——DisaggregatedSet/llm-d/Dynamo/AIBrix 是编排层，底下引擎仍是 vLLM/SGLang/TRT-LLM（inference 8.4 的六系统对照）。先按本章定编排底座与网络，再按 inference 8.4 定引擎，两层不混。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| KServe 双轨 CRD 与存储编排 | 5.1 |
| autoscaling 接线与冷启动盈亏平衡 | 5.2 |
| production-stack 与多模型编排 | 5.4 |
| Gateway API / EPP 路由 | 6.1/6.2 |
| PD goodput 与 xPyD 配比数学 | inference 8.2 |
| KV 传输语义与暴露时间 | inference 8.3 |
| GDR 硬件路径与带宽 | gpu 9.2 |
| gang 死锁与拓扑放置 | 2.1 / 2.3 |

## 总结

本章的心智模型是「同一原理、四套承载」：PD 分离的数学前面已算清，落到 K8S 上还要回答谁承载、怎么发现、配比怎么维持、网络怎么配。LWS/DisaggregatedSet 提供组级底座与 lockstep/RoleScaler，llm-d/Dynamo/AIBrix 在其上做编排与路由；多机组件没有 gang 底座就直接报错，不是静默降级。

两个数量级的教训值得记住：部署粒度把连续配比量子化到格点，TP=4 实例让 provisioning 开销到 2.87×；网络配置决定 KV 走 RDMA GDR 还是 TCP fallback，TTFT 从几百毫秒变到几十秒。前者靠选型与配比约束防，后者靠部署后实测 KV 路径防。

下表汇总本章论断与数值，供查阅。

| 论断 | 依据 | 回指 |
| --- | --- | --- |
| PD 分离四形态：DisaggregatedSet（role→子 LWS）/ llm-d（单 InferencePool+role 标签+sidecar）/ Dynamo（DGD ComponentType enum）/ AIBrix（StormService→RoleSet→PodSet） | §2 对照表 | §2 |
| DisaggregatedSet 补三件事：ratio-preserving lockstep rollout / per-role RoleScaler `/scale` / slices+subRoles | KEP-766/849/960/1022 | §2 |
| Dynamo 三平面：discovery（DynamoWorkerMetadata+EndpointSlice vs etcd）/ request（tcp-nats）/ event（zmq-nats）；KV 数据面不走三平面 | §3 表 | §3 |
| 多机组件须 Grove+KAI 或 LWS+Volcano，无则 operator 硬报错；rank 别名 DYNAMO_RANK | §3 | §3、2.1 已讲 |
| 整数部署最小 GPU 数 $n_{\mathrm{GPU}}^{\ast} = x^{\ast} a_P + y^{\ast} a_D$（ceil sizing）， $\ge R / \mathcal{G}^{\ast}$；粒度越大取整损失越大 | 命题 1、式 ceil | §4.1、练习 1/2 |
| $a=1$ 部署 3 GPU（损失 7%）vs $a=4$ 部署 8 GPU（损失 22%、provisioning 2.87×） | 命题 1 数值例 | §4.1 |
| KV 聚合 egress 需求 $`\mathrm{BW}_{\mathrm{KV}} = \lambda \kappa L T_{\mathrm{in}}`$；8B 4096/10rps → 5.37 GB/s = 42.9 Gbps | 式 (1) | §4.2、练习 3 |
| xPyD 运行态调节四接口：RoleScaler / Dynamo runtime / AIBrix Pooled（设计意图，autoscaling 未落地 #1260）/ llm-d patch；须配 ratio 约束防漂移 | §4.3 | §4.3 |
| RDMA vs TCP fallback TTFT ~200–500 ms vs ~98 s（~200–500×）；GDR 免 bounce vs TCP 内核栈+host 中转 | §5.2 披露 + 机制 | §5.2、练习 4 |
| KV 走 RDMA 须三层配置：RDMA 设备（rdma/ib / SR-IOV / DRA）+ GDR 前提（gpu 9.2）+ UCX_TLS；NVLink 不跨 Pod | §5.1 表 | §5.1 |
| 升级 lockstep / 缩容 drain / scale-down 杀 in-flight / 请求迁移四机制各平台实现 | §6 表 | §6 |
| 部署形态选型与引擎选型正交；编排层底座 + 引擎两层不混 | §6 边界论断 | §6、inference 8.4 已讲 |

## 练习

1.（计算 · [10]）部署格点代入（命题 1，inference 8.2 论文设定 $g_P = 5.6$、 $g_D = 10$、 $R = 10$）：(a) $a_P = a_D = 1$ 时求 $x^{\ast}$、 $y^{\ast}$、 $n_{\mathrm{GPU}}^{\ast}$、$`\mathcal{G}_{\mathrm{dep}}`$；(b) 求连续下界 $R / \mathcal{G}^{\ast}$ 与取整损失百分比。校验：(a) 2、1、3 GPU、3.33 rps/GPU；(b) 2.79 GPU、约 7%，与 §4.1 正例一致。

2.（推导 · [20]）命题 1 证明闭环 + 粒度效应：(a) 补全 ceil 最小性 → 单调求和 → 连续下界三步，注明等号条件；(b) 代入 $a_P = a_D = 4$ 求 $n_{\mathrm{GPU}}^{\ast}$、$`\mathcal{G}_{\mathrm{dep}}`$、provisioning 开销；(c) 解释为什么粒度放大反而浪费更多 GPU（格点稀疏 → 离平衡线远）。校验：(b) 8 GPU、2.8 rps/GPU、2.87×，与 §4.1 边界反例一致；(a) 等号需 $R/h_P$、 $R/h_D$ 皆整数且配比平衡。

3.（计算 · [20]）KV 网络带宽需求（式 (1)，8B 设定 $\kappa L = 131072$ B/token）：(a) $T_{\mathrm{in}} = 4096$、 $\lambda = 10$ 求每请求 KV 与聚合 egress（GB/s 与 Gbps）；(b) $n_P = 2$ 求每 P-GPU 份额；(c) 若 TCP fallback 有效带宽 0.2 GB/s（教学值），判断单 NIC 是否够、RDMA 50 GB/s 是否够。先预测 (c) 再算。校验：(a) 0.537 GB、5.37 GB/s = 42.9 Gbps；(b) 2.68 GB/s；(c) TCP 0.2 不够（聚合 5.37 远超）、RDMA 50 够，与 §4.2/§5 一致。

4.（计算 · [30]）RDMA vs TCP 的 TTFT 计算（§5.2，8B 设定 $T = 32768$ KV 4.295 GB）：(a) RDMA 50 GB/s 求 $t_{\mathrm{xfer}}$；(b) TCP fallback 0.2 GB/s（教学值）求 $t_{\mathrm{xfer}}$ 与比值；(c) 由披露 TTFT 对（200–500 ms vs 98 s）反推有效带宽比区间；(d) 说明为什么控制面 TCP 5600 无妨、数据面必须 RDMA。校验：(a) 85.9 ms；(b) 21.5 s、250×；(c) 196–490×，与 §5.2 披露一致；(d) 控制面小字节、数据面大 KV（inference 8.3 §3 的控制/数据分离）。

## 参考

- [llm-d, docs](../references.md)：[C]（key: llmd-docs，官方规格披露·一手权威，v1.0，2026-11-29）——单 InferencePool + `llm-d.ai/role` 标签 + decode routing sidecar（`x-llm-d-prefiller-host-port`，vLLM nixlv2 两阶段 max_tokens=1 / SGLang bootstrap 并发）；disagg-profile-handler decider；NIXL TCP 5600 side-channel、NVLink 不跨 Pod；GKE DRANET RoCE hairpin+cross-rail
- [llm-d, repo](../references.md)：教学参照·官方实现（key: llmd-repo，v1.0.0，2026-11-29）——DisaggregatedSet 需 LWS v0.11.1+ enableDisaggregatedSet；RDMA device plugin `rdma/ib` / SR-IOV `nvidia.com/sriov-rdma-vf` / DRA `dranet-rdma` DeviceClass；xPyD 示例 gpt-oss-120b 8P(TP1)+2D(TP4) 16 GPU；guides/env.sh pin LWS 1.0.0 / ROUTER v1.0.0
- [LWS, repo](../references.md)：教学参照·官方实现（key: lws-repo，kubernetes-sigs/lws v1.0.0，2026-11-29）——DisaggregatedSet KEP-766（role→子 LWS、2-10 role ratio-preserving lockstep rollout、rolloutStrategy maxSurge 0/maxUnavailable 1）；DisaggregatedSetRoleScaler KEP-849（per-role `/scale`）；subRoles KEP-960 / scaling during rollout KEP-1022 / maxGroupRestarts KEP-820；LWS 组级滚动 + all-or-nothing restart
- [Dynamo, docs](../references.md)：[C]（key: dynamo-docs，官方规格披露·一手权威，v1.7.0 独立路径，docs latest=v1.6.2 滞后，2026-11-29）——三通信平面 discovery（DynamoWorkerMetadata+EndpointSlice vs etcd）/ request（tcp 默认/nats）/ event（zmq 默认/nats）；multinode 须 Grove+KAI 或 LWS+Volcano（无则硬报错）；DGD `nvidia.com/v1beta1` `ComponentType` 严格 enum（prefill/decode 一等值，pod label `nvidia.com/dynamo-component-type`；`subComponentType` 是 v1alpha1 workaround，disagg overview docs 页示例仍 v1alpha1 滞后）；RDMA vs TCP disagg ~200–500 ms vs ~98 s TTFT（~200–500×）；planner scale-down 杀 in-flight（min_endpoint 兜底）；请求迁移 `--migration-limit`
- [Dynamo, repo](../references.md)：教学参照·官方实现（key: dynamo-repo，ai-dynamo/dynamo v1.7.0，2026-11-29）——DGD/DCD/DGDR（v1beta2 experimental）/DynamoWorkerMetadata/DynamoPoolRelay CRD；operator 建 `<name>-frontend` ClusterIP Service:8000；DYNAMO_RANK/DYNAMO_LEADER_ADDRESS 别名；引擎兼容矩阵 vLLM/SGLang/TRT-LLM 独立版本
- [AIBrix, docs](../references.md)：[C]（key: aibrix-docs，官方规格披露·一手权威，2026-11-29）——StormService→RoleSet→PodSet 三层（Replica/Pooled Mode、drain-before-delete `aibrix.ai/draining=true`、Volcano gang 集成）；**Pooled Mode autoscaling 尚未支持（Warning Issue #1260，spec.replicas>1 被拒，role 独立伸缩为设计意图，替代=手动调 RoleSet 各 role replicas）**；PD routing prefill/decode + standard pod overflow + prompt-length bucketing
- [AIBrix, repo](../references.md)：教学参照·官方实现（key: aibrix-repo，v0.8.0，2026-11-29）——orchestration.aibrix.ai（StormService/RoleSet/PodSet）v1alpha1
- [Grove, repo](../references.md)：教学参照·官方实现（key: grove-repo，ai-dynamo/grove v0.2.1-beta1，org 迁 NVIDIA/grove→ai-dynamo/grove，2026-11-29）——Network Topology Aware Gang Scheduling & Autoscaling；grove.io/v1beta1 storage + v1alpha1 served；Dynamo 1.7.0 req v0.2.0-beta1
- [KAI, repo](../references.md)：教学参照·官方实现（key: kai-scheduler-repo，kai-scheduler/KAI-Scheduler v0.19.0，org 迁 NVIDIA/KAI-Scheduler→kai-scheduler/KAI-Scheduler，2026-11-29）——K8S-native AI 大规模调度器；Dynamo 1.6.x req ≥v0.17.0；Grove+KAI 承载多机 gang
- [K8S, topology-manager](../references.md)：[C]（key: k8s-topology-manager，官方规格披露·一手权威，2026-11-29）——Topology Manager / DRA 标准属性 pcieRoot 做 GPU-NIC affinity（§5.1）
- [K8S, DRA](../references.md)：[C]（key: k8s-dra，官方规格披露·一手权威，2026-11-29）——DRA 结构化分配（dranet-rdma DeviceClass 底座，1.3 已讲）
- [KEDA, docs](../references.md)：[C]（key: keda-docs，官方规格披露·一手权威，v2.21.1，2026-11-29）——RoleScaler `/scale` 的 HPA/KEDA target（§2/§4.3，伸缩接线详 5.2）
- inference 8.2 / 8.3 / 8.4 §4、gpu 9.2、cluster 1.1 / 1.3 / 2.1 / 2.3 / 5.1 / 5.2 / 6.1 / 6.2（纯文字指引，不挂链接）：PD goodput/xPyD/传输阈值（8.2）、KV 传输语义/暴露时间/egress 计算（8.3）、Dynamo PrefillRouter/成本模型式 (1)/命题 1-2/planner 双模（8.4 §4，不重推）、GDR 硬件路径/带宽计算/BAR1（gpu 9.2，不重推）、device plugin 整数语义（1.1）、DRA（1.3）、gang 死锁（2.1）、拓扑放置（2.3）、KServe llmisvc（5.1）、planner 伸缩接线（5.2）、Gateway API/EPP（6.1/6.2）
