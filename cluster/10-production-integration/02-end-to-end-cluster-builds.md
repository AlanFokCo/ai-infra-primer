# 10.2 端到端集群构建（End-to-End Cluster Builds）

> 前九 Part 把组件逐个讲透了，但把一堆组件装进一个集群、让它端到端跑起来并守住 SLO，是另一件事：组件之间的资源预算怎么分、成本怎么摊、延迟怎么逐跳分解？本章给三套可落地的参考架构——训练集群、RL 集群、serving 集群——每套都给出组件 wiring、部署清单（helm/CRD）、资源/成本账与容量 SLO 验证，并把端到端 TTFT SLO 分解到每个组件的延迟预算 | 前置：10.1（组件联动全景）、1.4（GPU Operator）、2.1/2.2（gang/配额）、3.1/3.3/3.4（训练编排/checkpoint/故障）、4.1/4.2/4.4（KubeRay/RL 架构/reward）、5.1/5.2/5.3（KServe/弹性/PD）、6.1/6.3（GIE/限流）、8.2/8.3（goodput/容量成本）、9.2/9.3（沙箱编排/RL 沙箱）；recap inference 9.1（TTFT 预算与 USD/M）、training 7.4（checkpoint 间隔） | 锚点：Kubeflow Trainer（[Kubeflow, kubeflow-trainer-docs](../references.md)，[C] 官方规格披露·一手权威）、Kueue（[Kubernetes SIGs, kueue-docs](../references.md)，[C]）、Volcano（[Volcano, volcano-docs](../references.md)，[C]）、KubeRay（[KubeRay, kuberay-repo](../references.md)，教学参照+官方实现）、verl（[verl, verl-repo](../references.md)，教学参照）、KServe（[KServe, kserve-docs](../references.md)，[C]）、llm-d（[llm-d, llmd-docs](../references.md)，[C]）、GIE（[Kubernetes SIGs, gie-docs](../references.md)，[C]）、KEDA（[KEDA, keda-docs](../references.md)，[C]）、NVSentinel（[NVIDIA, nvsentinel-repo](../references.md)，教学参照）、agent-sandbox（[Kubernetes SIGs, agent-sandbox-repo](../references.md)，教学参照）——平台版本与数值 2026-11-29 一手核实

## 1. 三套参考架构与本章口径

组件清单能背下来，不等于集群能跑起来。一个 144 卡的训练集群、一个 128 卡的 RL 集群、一个 192 卡的 serving 集群，各自要把调度器、operator、网关、观测栈装进同一个控制面，再让 GPU 数据面按 workload 分池——这一节先钉死三套架构的几何与版本，后面所有账都落在这组口径上。

**本章口径**（R2-2 章脊锁定）：三套参考架构均取 **HGX H100 8-GPU 节点**（recap gpu 11.1 几何），K8S **v1.37**。节点几何与单位成本沿用 8.3 章脊，**本章不重推 TCO 五项与容量聚合**，只把结果应用到三套架构：

| 参考架构 | $n_{\mathrm{node}}$ | $n_{\mathrm{GPU}}$ | GPU 分池 | workload 口径 |
| --- | --- | --- | --- | --- |
| 训练 T | 18 | 144 | train 128 + spare 8 + headroom 8 | 70B dense，2 个 64-GPU gang 作业 |
| RL R | 16 | 128 | rollout 64 + train 48 + spare 16 | verl separate_async，RLVR 代码 reward |
| serving S | 24 | 192 | online 176 + spare 16 | recap 8.3 章脊，两租户 PD 分离 |

单位成本 recap 8.3： $c_{\mathrm{TCO}}=13564.5$ USD/年/GPU（式 (3) 五项分解）、 $u_{\mathrm{eff}}=1.5485$ USD/GPU-hour（式 (4)）。**CPU 节点年成本 $c_{\mathrm{cpu}}=4000$ USD/年为教学假设**（购置 12000 USD 折旧 4 年 + 电力运维分摊，非市场报价），用于控制面成本账（§5）。凡实测数字一律引官方/论文并标口径。

平台版本（全部 2026-11-29 一手核实，引用 pin tag）：Volcano **v1.16.1** / Kueue **v0.20.8** / Kubeflow Trainer **v2.4.0**（v1.9.4 legacy）/ JobSet **v0.13.1** / KubeRay **v1.8.0** / Ray **2.60.1** / verl **v0.9.1** / KServe **v0.21.0** / llm-d **v1.0.0** / GIE **v1.6.2** / KEDA **v2.21.1** / NVSentinel **v1.33.0** / GPU Operator **v26.7.3** / agent-sandbox **v1.0.12**。

符号约定（cluster spec §4.3，混场章声明）： $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ = fleet GPU/节点数（ $n$ 专归 rank）； $C_{\mathrm{cap}}$ = 集群总容量、 $C_{\mathrm{online}}$ = 在线可分配（**禁裸 $C$**，inference 9.1 $C$ = 并发；**跨章双语义注**：7.1/7.3 混部章的 $C_{\mathrm{cap}}$ = 在线 request 容量，与本章义不同，跨章不可互代）； $u_{\mathrm{GPU}}$ = GPU 利用率（**禁裸 $u$**）； $u_{\mathrm{eff}}$ = 自建全成本有效时价、 $u_P/u_D$ = GPU 租金时价（recap 8.3/inference 9.1）； $G$ = goodput 时间占比（recap 8.2，区别于 inference $\mathcal{G}$ = per-GPU goodput）； $q$ = TTFT 排队分量预算（inference 9.1 语义）、 $q_{\mathrm{quota}}$ = 配额（**禁裸 $q$ 表配额**）； $\rho$ = 排队利用率（recap inference 1.3）。本章新增局部符号： $t_{\mathrm{gw}}/t_{\mathrm{epp}}/t_{\mathrm{prefill}}/t_{\mathrm{kv}}$ = 网关/EPP/prefill/KV 传输延迟分量（§6）， $c_{\mathrm{cpu}}$ = CPU 节点年成本， $n_{\mathrm{sbx}}$ = 沙箱并发数（4.4 的 $C$ 译此，沿 9.3）。

**recap 边界声明**（合流章，前九 Part 只 recap + 应用，不重推）：

| 来源 | recap 的接口 | 本章消费点 |
| --- | --- | --- |
| 1.1/1.4 | extended resources 整数语义、GPU Operator 双轨、CPU allocatable | §2 部署清单、§5 控制面预算 |
| 2.1/2.2 | gang all-or-nothing、cohort 守恒与借用 | §2/§3 准入、§5 容量验证 |
| 3.1/3.3/3.4 | TrainJob→JobSet、checkpoint 存储带宽、故障检测→恢复 | §2 wiring |
| 4.1/4.2/4.4 | KubeRay 两层 gang、verl 放置、reward 三路径与沙箱并发 | §3 wiring |
| 5.1/5.2/5.3 | KServe 双轨 CRD、autoscaling 接线、PD 四形态 | §4 wiring |
| 6.1/6.3 | InferencePool/EPP、 $t_{\mathrm{epp}}/t_{\mathrm{hop}}$、token 限流 | §4/§6 SLO 分解 |
| 8.2/8.3 | goodput 分解、fleet 容量聚合、TCO 五项、break-even | §5 资源/成本账 |
| 9.2/9.3 | warm pool、沙箱 reward 吞吐 | §3 sandbox 池 |
| inference 9.1 | TTFT SLO 0.5 s、排队预算 $q=0.2$ s、USD/M | §6 SLO 分解 |

**本章增量** = 三套架构的组件 wiring 与部署清单 + 组件级资源预算（控制面/数据面分账）+ 端到端 SLO 逐跳分解。TCO、容量聚合、checkpoint 带宽、weight sync、PD goodput 等已交付公式一律 recap 代入，不重推。

## 2. 训练集群参考架构

先回答一个更基本的问题：训练集群的控制面和数据面各装什么？数据面是 gang 调度的训练 Pod，控制面是「准入 + 编排 + 容错 + 观测」四件套。本节给 wiring 与部署清单，资源账留到 §5 统一算。

**wiring**（控制面→数据面，recap 3.1/3.3/3.4 接口）：

```text
训练集群 T（18 节点 / 144 GPU）
  控制面（CPU 节点 ×2）                     数据面（GPU 节点 ×16 + spare/headroom）
  ┌─────────────────────────┐
  │ Kueue ClusterQueue       │  配额准入（2.2 recap）
  │  q_quota=128 (train)     │──────────┐
  │ Volcano gang scheduler   │  gang    │
  │ Trainer v2 controller    │          v
  │ JobSet controller        │   ┌──────────────────────────┐
  │ NVSentinel (故障编排)     │   │ TrainJob (70B, n=64) ×2   │
  │ Prometheus + DCGM 聚合    │   │  → JobSet → 64 Pod/作业    │
  └─────────────────────────┘   │  → device plugin 分 GPU    │
        ^                        │  → checkpoint 异步 staging  │
        │ DCGM exporter/NPD      └──────────────────────────┘
        └── 每节点 DaemonSet（0.4 CPU/节点，§5）
```

准入链 recap 2.2/3.1：Kueue 按 $q_{\mathrm{quota}}$ 准入整作业（Workload 粒度天然 gang 一致），Volcano 负责 Pod 级 gang 放置与拓扑（2.3）。Trainer v2 把 TrainJob 调谐成 JobSet + LWS，JobSet 的 failurePolicy 管重启预算（3.1 recap）。checkpoint 走异步 staging（3.3 recap：GPU→pinned host→并行文件系统， $\delta_0\ll\delta_1$），故障检测走 NVSentinel（DCGM poll→cordon→drain→GPUReset/reboot，3.4 recap）。

**部署清单**（配置级，**教学用，非生产配置**；TrainJob schema recap 3.1 已核）：

```yaml
# helm：GPU 使能 + 批调度 + 编排（顺序 = 依赖拓扑序，recap 1.4 命题 2）
# helm install gpu-operator nvidia/gpu-operator --set dcgm.enabled=true
# helm install kueue kueue/kueue --version 0.20.8
# helm install volcano volcano/volcano --version 1.16.1
# helm install trainer kubeflow/trainer --version 2.4.0
---
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: pretrain-70b
  labels:
    kueue.x-k8s.io/queue-name: train-lq   # Kueue 准入唯一增量（3.1 recap）
spec:
  runtimeRef:
    apiGroup: trainer.kubeflow.org
    kind: ClusterTrainingRuntime
    name: torch-distributed
  trainer:
    numNodes: 8                  # 64 GPU = 8 节点 × 8，gang 粒度
    numProcPerNode: 8
    resourcesPerNode:
      limits:
        nvidia.com/gpu: "8"      # extended resource 整数语义（1.1 recap）
    command: ["torchrun", "train.py"]
```

**选型判断句**：所谓训练集群控制面，是指「Kueue 管准入、Volcano 管 gang 放置、Trainer/JobSet 管作业生命周期、NVSentinel 管故障」的四件套，而不是把四个调度器叠起来。正例：Kueue + Volcano 分工（配额 vs 放置）是 2.2/2.1 的两层。边界反例：若只用 kube-scheduler 逐 Pod 调度，64-GPU gang 会部分分配互等死锁（2.1 recap），所以批调度器不可省。

**部署路径延迟是另一组预算**：TrainJob 提交到真正开训 = Kueue 准入 + Volcano gang 放置 + 镜像拉取 + checkpoint 加载，这是秒–分钟级的部署路径，不是请求路径。故障恢复延迟 recap 3.4 六环 $R\approx 295$ s（教学口径），它决定 spare 与 headroom 预算（8.2 recap），不进 TTFT。checkpoint 存储带宽 recap 3.3：405B@16384 卡 $T^{\ast}\approx 77.5$ s、73.2 GB/s；本架构 70B@64 卡规模小得多，存储远未撞瓶颈（练习 4 重算）。**两组预算分开管**：部署路径靠 spare/headroom 与快速加载兜底，请求路径靠 §6 的逐跳预算兜底。

> **坑**：把 NVSentinel 的故障治理当成「装上就自动驱逐」。触发条件：只开 health monitoring（默认）不开 quarantine/drain/remediation；现象：检测到 fatal XID 但节点不隔离，作业反复撞坏卡。规避：NVSentinel Helm 渐进开启 quarantine/drain/remediation，且需 GPU Operator `dcgm.enabled=true` + cert-manager（3.4 recap）。

## 3. RL 集群参考架构

RL 集群比训练集群多两类组件：rollout 引擎池与 reward 沙箱池。先回答一个更基本的问题：reward 为什么要单独一个池，而不是塞进训练 Pod？因为 code-execution reward 是 CPU 密集 + 不可信代码，与 GPU 训练的资源画像和安全边界都不同（recap 4.4/9.3）。

**wiring**（recap 4.1/4.2/4.4/9.2 接口）：

```text
RL 集群 R（16 GPU 节点 / 128 GPU + CPU 沙箱池）
  控制面（CPU 节点 ×2）          GPU 数据面                 CPU 沙箱池（×4 节点）
  ┌──────────────────┐
  │ Kueue (两层 gang) │   ┌────────────────────┐
  │ KubeRay operator  │──>│ RayCluster          │      ┌──────────────────┐
  │ verl driver       │   │  rollout pool 64 GPU│      │ SandboxFusion /   │
  │ reward router     │   │  train pool 48 GPU  │─────>│ agent-sandbox     │
  │ Prometheus        │   │  (separate_async)   │ reward│ warm pool 预启动   │
  └──────────────────┘   └────────────────────┘  请求   └──────────────────┘
        Kueue 准入整集群资源 → Ray PG 原子预留 bundle（4.1 两层 gang recap）
```

两层 gang recap 4.1：Kueue 准入整个 RayCluster 的资源，Ray placement group 再原子预留 bundle——两层都 all-or-nothing，缺一层就会部分分配。verl 放置 recap 4.2：`RayResourcePool` + `ray.util.placement_group`（STRICT_PACK 默认，每节点一 PG），rollout/train 分池走 separate_async（官方基准 sync 22.79 h → separate_async 14.10 h，4.2 recap，不重推）。

**reward 选型**（recap 4.4 三路径）：RM GPU scoring / 规则 CPU / 沙箱 CPU。本参考架构取 **RLVR 代码 reward → 沙箱 CPU 池**，省掉 RM 的 GPU（4.4 recap：规则/沙箱路径省 11 卡）。沙箱并发账 recap 4.4 式 (5)： $n_{\mathrm{sbx}}=\lambda_{\mathrm{code}}\cdot t_{\mathrm{exec}}$（4.4 的并发 $C$ 译 $n_{\mathrm{sbx}}$，沿 9.3，避与容量 $C_{\mathrm{cap}}$ 混），章脊 $n_{\mathrm{sbx}}=6.1\ll 256$ 闸（max_concurrent），吞吐上界 = 闸/ $t_{\mathrm{exec}}$。**沙箱池用 CPU 节点而非 GPU**，因为 code execution 不吃 GPU（9.3 recap）；warm pool 预启动摊薄启动开销（9.2 recap：warm p50 92 ms（kops 1.35.6）vs cold 42–50 s（GKE 1.36.2），跨环境量级示意）。

**weight sync wiring**（recap 4.3）：train 池每步把新权重广播给 rollout 池，走 NCCL group（verl checkpoint_engine）。7B bf16 权重 $2N_a=14$ GB/步，节点间带宽 25 GB/s 下界 0.56 s（recap training 8.5 式 (2)，不重推）。separate_async 模式 weight sync 与 rollout 重叠，版本 staleness 预算 recap 4.3（verl V1 threshold 8）。**这决定 rollout/train 池须同 DC 放置**——跨 DC 带宽骤降使 sync 时间膨胀、撞穿 staleness 预算（10.3 多集群边界的伏笔）。

**部署清单**（配置级，**教学用，非生产配置**；RayJob schema recap 4.1 已核）：

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: rl-rlvr
  labels:
    kueue.x-k8s.io/queue-name: rl-lq
spec:
  entrypoint: python3 -m verl.trainer.main_ppo
  submissionMode: K8sJobMode
  rayClusterSpec:
    rayVersion: "2.60.1"
    headGroupSpec:
      rayStartParams: {num-cpus: "0"}   # head 不跑 actor（4.1 recap）
      template:
        spec:
          containers:
          - name: ray-head
            image: rayproject/ray:2.60.1
            resources: {limits: {cpu: "4", memory: "16Gi"}}
    workerGroupSpecs:
    - groupName: rollout
      replicas: 8                     # 64 GPU
      template:
        spec:
          containers:
          - name: ray-worker
            image: rayproject/ray:2.60.1
            resources: {limits: {nvidia.com/gpu: 8, cpu: "96", memory: "512Gi"}}
```

沙箱侧配置 recap 9.2/9.3：agent-sandbox 的 `SandboxWarmPool` CRD 预启动 + SandboxFusion `max_concurrent=256`/`memory_limit_mb=1024`（verl 官方配置键）。**安全边界注**（recap 9.3）：SandboxFusion lite = overlayfs + chroot + cgroup v1 + netns + pid ns，**无 seccomp**，弱隔离，须 privileged 前提；多租户不可信代码应选 gVisor/Kata RuntimeClass（9.1 隔离强度谱系）。

> **提点**：RL 集群的「GPU 池 + CPU 沙箱池」分账，本质是把「算力密集」与「不可信 CPU 密集」两种资源画像分开调度——混在一个池里会让沙箱的 CPU 尖峰挤占训练的数据加载 CPU（7.2 干扰隔离 recap）。

## 4. serving 集群参考架构

serving 集群的组件最多，但骨架是「标准 API + 差异化 EPP/autoscaler」（recap 6.1 收敛叙事）。先回答一个更基本的问题：为什么 KServe、production-stack、llm-d 三套平台最后都落到同一个 InferencePool + EPP？因为 GIE 把路由 API 标准化了，平台差异收敛到 scoring 插件与 autoscaler（6.1 recap）。

**wiring**（recap 5.1/5.3/6.1/5.2 接口）：

```text
serving 集群 S（24 节点 / 192 GPU，recap 8.3 章脊）
  控制面（CPU 节点 ×3）              GPU 数据面（online 176）
  ┌──────────────────────┐
  │ KServe controller     │    ┌─────────────────────────────┐
  │ Gateway API + GIE     │    │ InferencePool                │
  │ EPP (llm-d-router)    │───>│  prefill pool (role=prefill) │
  │ KEDA + Prometheus     │    │  decode pool (role=decode)   │
  │ NVSentinel            │    │  + decode routing sidecar    │
  └──────────────────────┘    └─────────────────────────────┘
     请求路径：Gateway → ext_proc → EPP(Filter→Score→Pick) → prefill/decode
     KV 传输：RDMA（rdma/ib / SR-IOV / DRA，5.3 recap）
     弹性：EPP metrics → Prometheus → KEDA → HPA（5.2 recap）
```

PD 分离 recap 5.3：单 InferencePool + `llm-d.ai/role` 标签 + decode routing sidecar，KV 走 RDMA（TCP fallback 慢 ~200–500×，5.3 披露 recap）。平台选型三选一：KServe `LLMInferenceService`（声明式，自动建 Gateway+InferencePool+EPP，5.1 recap）/ production-stack（helm，routerSpec.routingLogic）/ llm-d 原生（well-lit path）。**选型判据**：要 CRD 一站式 → KServe llmisvc；要 vLLM 原生 helm 细控 → production-stack；要最深路由定制 → llm-d + llm-d-router。三者都收敛到 GIE InferencePool + EPP（6.1）。

**部署清单**（配置级，**教学用，非生产配置**；llmisvc 七字段 recap 5.1 已核）：

```yaml
apiVersion: serving.kserve.io/v1alpha2
kind: LLMInferenceService
metadata:
  name: llama-3-8b-pd
spec:
  model: {name: llama-3-8b}
  template: {}          # decode 池
  worker: {}            # 多节点 → LWS
  prefill: {}           # PD 分离 prefill 池
  router:
    gateway: {}
    route: {}
    scheduler: {}       # EPP，自动建 InferencePool
  scaling: {}           # KEDA/EPP autoscaling
```

弹性接线 recap 5.2：EPP metrics（inflight/queue/saturation）→ Prometheus → KEDA Prometheus scaler → KEDA-owned HPA → Deployment/LWS。KEDA 默认 pollingInterval 30 s、cooldownPeriod 300 s（仅 scale-to-0），0↔1 归 activation、1↔N 归 HPA（5.2 recap）。

## 5. 参考架构资源/成本账（recap 8.3）

组件装好了，钱花在哪？这一节把三套架构的资源预算与成本算清。先给分池守恒命题，再算控制面开销，最后把 8.3 的 TCO 应用到每套架构。**TCO 五项分解与容量聚合 recap 8.3，不重推**。

**路线**（三步）：先证 GPU 分池守恒（命题 1），确定每套架构的 GPU 预算；再算控制面 CPU/内存开销与成本占比；最后代入 $c_{\mathrm{TCO}}$ 得年成本。关键一步是**把控制面（CPU 侧）与数据面（GPU 侧）分账**——控制面不吃 GPU，它的成本是 CPU 节点，占比很小。

**命题 1**（GPU 分池守恒 + gang 量子化）：设参考架构的 workload 池、spare、headroom 两两不相交，则

$$
C_{\mathrm{cap}} = \sum_{p} n_{\mathrm{GPU},p} + n_{\mathrm{spare}} + n_{\mathrm{headroom}} \qquad (1)
$$

且 gang 作业的池分配须按节点粒度向上取整： $n$ GPU 的 gang 作业占 $8\lceil n/8\rceil$ GPU。**证明**（两步）：其一，不相交集合的并的基数等于各集合基数之和，即式 (1)。其二，GPU 按节点交付（8 卡/节点，1.1 recap），gang 作业须整节点分配，故 $n$ GPU 需 $\lceil n/8\rceil$ 节点、实占 $8\lceil n/8\rceil$。证毕。∎

代入三套架构验证守恒：训练 $128+8+8=144$；RL $64+48+16=128$；serving $176+16=192$（online 176 内部再分 prefill/decode，recap 8.3 统计复用峰值 160 + headroom 16）。**gang 量子化实例**： $n=60$ 的作业需 $\lceil 60/8\rceil=8$ 节点、实占 64 GPU，**量子化损失 4 GPU**； $n=64$ 恰好整节点、损失 0。读数：gang 粒度越粗，取整损失越大（recap 5.3 命题 1 同思路）。

> **坑**：把 spare 算进 reclaim 池导致重复计数。触发条件：spare 既留在故障替换预算、又被 7.1 reclaim 当空闲借给离线；现象：故障发生时没有卡可替换， $R_{\mathrm{eff}}$ 暴涨（8.2 recap）。规避：spare 与 reclaim 池不相交，式 (1) 的分池必须两两 disjoint。另一个重复计数坑：colocate 双角色（rollout+train 同卡）把同一 GPU 算两次——verl WorkerDict 单 actor 多角色（4.2 recap），GPU 只计一次。

**控制面资源预算**（教学值，非官方默认）。控制面分两类：**每节点 DaemonSet**（device plugin/DCGM exporter/NPD/NVSentinel monitor）与**集中式 Deployment**（scheduler/operator/Prometheus/gateway）。

| 控制面组件 | 形态 | CPU/内存（教学） | 落在哪 |
| --- | --- | --- | --- |
| device plugin + DCGM + NPD + NVSentinel monitor | DaemonSet | 0.4 CPU / 768 Mi 每节点 | GPU 节点 CPU 余量 |
| scheduler + operator + Prometheus + gateway | Deployment | 12 CPU / 32 Gi 每集群 | 专用 CPU 节点 |

每节点 DaemonSet 0.4 CPU 落在 GPU 节点的 CPU allocatable 余量里（recap 1.1：96 core 节点 allocatable 94，数据加载之余仍够），**边际硬件成本为 0**——这部分 CPU 已含在整机折旧 $c_{\mathrm{TCO}}$ 里。集中式控制面需专用 CPU 节点（Prometheus 存储 + scheduler HA），训练/RL 各 2 节点、serving 3 节点。

**成本账**（代入 $c_{\mathrm{TCO}}=13564.5$、 $c_{\mathrm{cpu}}=4000$，教学）：

| 架构 | GPU 年成本 $n_{\mathrm{GPU}}c_{\mathrm{TCO}}$ | CPU 节点年成本 | 总年成本 | 控制面占比 |
| --- | --- | --- | --- | --- |
| 训练 T（144 GPU + 2 CPU） | 1,953,288 USD | 8,000 USD | 1,961,288 USD | 0.41% |
| RL R（128 GPU + 6 CPU） | 1,736,256 USD | 24,000 USD | 1,760,256 USD | 1.36% |
| serving S（192 GPU + 3 CPU） | 2,604,384 USD | 12,000 USD | 2,616,384 USD | 0.46% |

（serving GPU 年成本 2,604,384 = 2.60 M USD，recap 8.3 §3 逐数一致；RL 的 6 CPU 节点 = 2 控制面 + 4 沙箱池。）

**读数**：三套架构控制面成本占比都 **<2%**，RL 最高（1.36%）只因沙箱池用了 4 个 CPU 节点。**所以 TCO 的主杠杆是 GPU 利用率，不是控制面优化**——recap 8.3 命题 4 反比律：固定成本下 USD/M $\propto 1/u_{\mathrm{GPU}}$，利用率从 0.8 掉到 0.4 单位成本涨 2.0 倍（ $=0.8/0.4$；1.0→0.4 才是 2.5 倍），远超控制面那 1% 的优化空间。serving 架构的 break-even 利用率 recap 8.3 式 (10)：fleet 口径 0.8446（含备机/headroom overhead 1.0909），纯 GPU 口径 0.7742——自建须把利用率推到 84.5% 以上才比教学租金 2 USD/GPU-hour 划算。

**容量验证**（recap 8.3 命题 2 双约束，不重推）：准入量 $\sum a_i\le\min(\sum q_{\mathrm{quota}},C_{\mathrm{online}})$。serving 章脊 $q_{\mathrm{quota},A}=100,q_{\mathrm{quota},B}=80$， $\sum q_{\mathrm{quota}}=180>C_{\mathrm{online}}=176$，物理约束绑定、超卖 4 GPU（2.27%），撞穿概率独立 0.41%/相关 2.97%（8.3 recap）。训练/RL 的 $\sum q_{\mathrm{quota}}$ 设为不超过各自 train/rollout+train 池，物理约束不绑定。**批侧排队与在线排队差 5 个数量级**（recap 8.3 §4：批可接受 $W_q=16$ h，在线排队预算 $q=0.2$ s）——这是三套架构必须分池、不能混用一个 quota 的数学理由。

## 6. 端到端 SLO 分解：各组件延迟预算

serving 的 TTFT SLO 是 0.5 s，但这 0.5 s 要穿过网关、EPP、引擎队列、prefill、KV 传输好几个组件。先回答一个更基本的问题：每个组件分到多少预算，总和才不超 SLO？这一节把 SLO 逐跳分解，给每个组件一个延迟预算，并证明「排队预算是残差」。

**路线**（三步）：先把请求路径的串行组件列全，写出 TTFT 分解式；再代入各组件预算（recap 6.1/inference 9.1），解出排队残差；最后看网关开销占比，判定哪个组件是绑定约束。关键一步是**排队预算 = SLO 减去所有固定分量**——固定分量（网关/EPP/prefill/KV）由机制决定，排队是唯一能靠容量调节的残差。

请求路径（§4 wiring）：client → ingress/LB → Gateway（Envoy）→ ext_proc → EPP（Filter→Score→Pick）→ 引擎队列 → prefill 计算 → KV 传输（RDMA）→ decode 首 token。串行路径，延迟相加：

$$
t_{\mathrm{TTFT}} = t_{\mathrm{gw}} + t_{\mathrm{epp}} + t_{\mathrm{queue}} + t_{\mathrm{prefill}} + t_{\mathrm{kv}} \qquad (2)
$$

**符号**： $t_{\mathrm{gw}}$ = ingress + Gateway 路由 + ext_proc 往返（含 $t_{\mathrm{hop}}$）； $t_{\mathrm{epp}}$ = EPP 决策； $t_{\mathrm{queue}}$ = 引擎准入排队； $t_{\mathrm{prefill}}$ = prefill 计算； $t_{\mathrm{kv}}$ = PD 分离 KV 传输。首 decode step 计入 prefill/KV 预算余量（教学口径）。

**命题 2**（排队预算残差）：设 $`\mathrm{SLO}_{\mathrm{TTFT}}`$ 为目标，固定分量之和 $\Sigma_{\mathrm{fixed}}=t_{\mathrm{gw}}+t_{\mathrm{epp}}+t_{\mathrm{prefill}}+t_{\mathrm{kv}}$，则排队预算为残差

$$
q_{\mathrm{budget}} = \mathrm{SLO}_{\mathrm{TTFT}} - \Sigma_{\mathrm{fixed}} \qquad (3)
$$

SLO 可满足当且仅当 $q_{\mathrm{budget}}\ge 0$；且固定分量每省 1 ms，排队预算恰增 1 ms（1:1 转移）。**证明**（两步）：其一，由式 (2)， $t_{\mathrm{queue}}\le q_{\mathrm{budget}}$ 且其余分量取预算值时 $`t_{\mathrm{TTFT}}=\Sigma_{\mathrm{fixed}}+q_{\mathrm{budget}}=\mathrm{SLO}_{\mathrm{TTFT}}`$，故 $q_{\mathrm{budget}}\ge 0$ 是可行充要条件。其二，式 (3) 对任一固定分量求偏导为 $-1$，故该分量减 $\Delta$ 则 $q_{\mathrm{budget}}$ 增 $\Delta$，1:1 转移。证毕。∎

**代入预算**（ $t_{\mathrm{gw}}/t_{\mathrm{epp}}$ recap 6.1，prefill/KV 为教学分配，排队残差待解）：

| 组件 | 预算 | 来源 |
| --- | --- | --- |
| $t_{\mathrm{gw}}$（ingress 2 + Gateway 1 + hop 1） | 4 ms | 教学 + 6.1 $t_{\mathrm{hop}}=1$ ms recap |
| $t_{\mathrm{epp}}$（Filter→Score→Pick） | 2 ms | 6.1 recap |
| $t_{\mathrm{prefill}}$ | 250 ms | 教学分配（9.1 计算+传输合并 0.3 s 份额内的拆分） |
| $t_{\mathrm{kv}}$（RDMA） | 50 ms | 教学分配（同一合并份额内拆分，250+50=300 ms） |
| $\Sigma_{\mathrm{fixed}}$ | 306 ms | 上四项和 |
| $q_{\mathrm{budget}}$（残差） | **194 ms** | 式 (3)， $500-306$ |

$`\mathrm{SLO}_{\mathrm{TTFT}}=500`$ ms、计算 + 传输份额 300 ms、排队预算 $q=0.2$ s 均 recap inference 9.1（经 8.3 §4）。本章装配的残差 194 ms $\le$ 200 ms，与 9.1 口径相容——**装配账没有突破单负载 sizing 的预算**。

**读数**：网关 + EPP 开销共 6 ms，仅占 SLO 的 **1.2%**——智能路由的延迟代价可忽略，真正的权衡在 prefill+KV（300 ms）与排队（194 ms）之间。**若 prompt 变长使 prefill 涨到 300 ms**，则 $q_{\mathrm{budget}}=500-(4+2+300+50)=144$ ms，排队预算收紧 50 ms——这直接压低可接受的 $\rho$（recap inference 9.1 attainment 上界），须扩容量或限流（6.3 recap）。**SLO 分解因此反馈到容量 sizing**：不是先定容量再碰运气守 SLO，而是先分解 SLO 得排队预算，再反解容量。

**TPOT/ITL 预算是另一本账**：TTFT 只管首 token，之后的逐 token 间隔（ITL/TPOT）由 decode 引擎主导。EPP 参与的是每请求一次的路由决策，不是逐 token 转发（6.1 recap ext_proc 请求级语义），所以网关/EPP 开销进 TTFT 预算、**不进 TPOT 预算**。ITL SLO 50 ms（recap 5.2 Dynamo PlannerConfig itl_ms）由引擎侧保障（inference P5），平台层的责任是不引入逐 token 开销——这正是 wiring 里 token 流从 decode 引擎经 Gateway 直接回 client、不再过 EPP 的原因。若把 EPP 串进逐 token 路径，每 token 加 2 ms，50 ms 的 ITL 预算立刻被吃掉 4%，这是 wiring 设计必须避开的。

> **坑**：把 Kueue 准入等待算进 TTFT 预算。触发条件：混淆部署路径（作业准入/调度/冷启动，秒–分钟级）与请求路径（网关/引擎，毫秒级）；现象：用批排队的 $W_q$ 去卡在线 TTFT，得出「永远不达标」的错误结论。规避：Kueue 队列在部署路径，不在请求路径；TTFT 预算只含式 (2) 的串行请求分量。部署路径延迟（冷启动 recap 5.2、故障恢复 $R$ recap 3.4）决定 headroom 与 spare，是另一组预算。

## 7. 容量与 SLO 验证清单

部署完成不等于达标。本节给三套架构的验证清单——每项对应一个可独立重算的账或可对照的官方字段。**本机无集群，教学配置验证 = Python 重算数值账 + yaml 结构核对**（教学验证口径，不要求真实集群部署）；真实部署须 kubectl dry-run + 监控对账。

| 架构 | 验证项 | 方法 | recap 源 |
| --- | --- | --- | --- |
| 训练 T | 分池守恒 $128+8+8=144$ | 式 (1) 重算 | §5 |
| 训练 T | gang 量子化损失 | $8\lceil n/8\rceil-n$ | 命题 1、5.3 |
| 训练 T | checkpoint 存储可持续 $W\le\tau$ | recap 代入 | 3.3 命题 2 |
| 训练 T | goodput $G\ge 0.95$ 杠杆排序 | recap | 8.2 §8 |
| RL R | 两层 gang（Kueue+PG） | 配置核对 | 4.1 |
| RL R | 沙箱并发 $n_{\mathrm{sbx}}\ll 256$ 闸 | recap 代入 | 4.4 式 (5) |
| RL R | weight sync 带宽下界 | recap | 4.3 |
| serving S | 双约束撞穿概率 0.41%/2.97% | recap 重算 | 8.3 命题 2 |
| serving S | SLO 预算闭合 $\Sigma=500$ ms | 式 (2)(3) 重算 | §6 |
| serving S | break-even 利用率 0.8446 | recap | 8.3 式 (10) |
| 三套 | 控制面成本占比 <2% | §5 表重算 | §5 |

**验证纪律**：凡 recap 数字（TCO、撞穿概率、break-even、沙箱并发）只代入不重推，重算时用 8.3/4.4 的精确值口径（舍入注 recap 8.3 §3）；凡教学配置（yaml/helm values）标「教学用，非生产配置」，结构核对对照已核 CRD schema（3.1/4.1/5.1）。

## 总结

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 三套参考架构几何 | 训练 18 节点/144 GPU、RL 16 节点/128 GPU、serving 24 节点/192 GPU（recap 8.3） | §1 表 |
| GPU 分池守恒 $C_{\mathrm{cap}}=\sum n_{\mathrm{GPU},p}+n_{\mathrm{spare}}+n_{\mathrm{headroom}}$，gang 按节点量子化 | 命题 1、式 (1) | §5、练习 1 |
| gang 量子化损失： $n=60$ 损失 4 GPU、 $n=64$ 损失 0 | 命题 1 数值例 | §5、练习 1 |
| 控制面分账：DaemonSet 0.4 CPU/节点落 GPU 节点余量（边际成本 0），集中式落专用 CPU 节点 | §5 预算表 | §5 |
| 控制面成本占比：训练 0.41%/RL 1.36%/serving 0.46%，均 <2% | §5 成本表 | §5、练习 2 |
| TCO 主杠杆是 GPU 利用率非控制面（反比律 recap 8.3 命题 4） | §5 读数 | §5 |
| serving break-even 利用率 fleet 0.8446/纯 GPU 0.7742（recap 8.3） | §5 | §5 |
| 容量双约束 $\sum a_i\le\min(\sum q_{\mathrm{quota}},C_{\mathrm{online}})$，serving 超卖 4 GPU 撞穿 0.41%/2.97%（recap） | §5 | §5、练习 2 |
| TTFT 分解 $t_{\mathrm{TTFT}}=t_{\mathrm{gw}}+t_{\mathrm{epp}}+t_{\mathrm{queue}}+t_{\mathrm{prefill}}+t_{\mathrm{kv}}$ | 式 (2) | §6、练习 3 |
| 排队预算残差 $q_{\mathrm{budget}}=\mathrm{SLO}-\Sigma_{\mathrm{fixed}}$，固定分量省 1 ms 排队增 1 ms | 命题 2、式 (3) | §6、练习 3 |
| 装配预算： $\Sigma_{\mathrm{fixed}}=306$ ms、 $q_{\mathrm{budget}}=194$ ms $\le$ 9.1 的 200 ms；网关+EPP 仅占 1.2% | §6 表 | §6、练习 3 |
| prefill 涨到 300 ms → $q_{\mathrm{budget}}=144$ ms，反馈容量 sizing | §6 读数 | §6 |
| 部署路径 vs 请求路径两组预算不可混（Kueue 等待不进 TTFT） | §6 坑注 | §6 |
| EPP 每请求非逐 token，网关开销进 TTFT 不进 TPOT；ITL 50 ms 引擎侧保障 | §6 TPOT 段 | §6 |
| RL reward 取 RLVR 沙箱 CPU 省 GPU；沙箱并发 $n_{\mathrm{sbx}}=6.1\ll 256$（recap 4.4，译 $n_{\mathrm{sbx}}$） | §3 | §3 |

## 练习

1.（计算 · [10]）分池守恒与 gang 量子化（式 (1)，命题 1）。(a) 验证三套架构的分池守恒；(b) 求 $n=60$ 与 $n=100$ 的 gang 作业的节点数、实占 GPU 与量子化损失；(c) 先预测「 $n=64$ 的损失比 $n=60$ 大还是小」再算。校验：(a) 训练 144/RL 128/serving 192，与 §1 表逐数一致；(b) $n=60$ 8 节点 64 GPU 损失 4、 $n=100$ 13 节点 104 GPU 损失 4；(c) $n=64$ 损失 0 **更小**（恰整节点）。

2.（计算 · [20]）控制面成本账（§5）。教学口径 $c_{\mathrm{TCO}}=13564.5$ USD/年/GPU（recap 8.3）、 $c_{\mathrm{cpu}}=4000$ USD/年/CPU 节点。(a) 算三套架构的 GPU 年成本、CPU 年成本、总年成本与控制面占比；(b) 先预测「哪套架构控制面占比最高」再算，并解释原因；(c) 若 serving 利用率 $u_{\mathrm{GPU}}=0.6$，recap 8.3 反比律判断自建是否仍比租金 2 USD/GPU-hour 划算。校验：(a) 训练 1,961,288/RL 1,760,256/serving 2,616,384 USD，占比 0.41%/1.36%/0.46%；(b) RL 最高（沙箱池 4 CPU 节点）；(c) $0.6\lt 0.8446$ break-even，租更划算（recap 8.3 §6 表）。

3.（推导 · [30]）SLO 排队预算残差（式 (2)(3)，命题 2）。(a) 证明命题 2（残差公式 + 可行充要条件 + 1:1 转移）；(b) 若 EPP 升级到 precise prefix index 使 $t_{\mathrm{epp}}$ 从 2 ms 涨到 10 ms，求新 $q_{\mathrm{budget}}$，并给出一个保持 500 ms 闭合的预算再分配；(c) 反例：若把 Kueue 准入等待 2 s 算进 TTFT 预算，式 (3) 给出什么，说明为何荒谬。校验：(a) $q_{\mathrm{budget}}\ge 0$ 充要、偏导 $-1$；(b) $q_{\mathrm{budget}}=500-(4+10+250+50)=186$ ms，再分配如 prefill 250→242 ms 保持闭合；(c) $q_{\mathrm{budget}}=500-2000-\Sigma_{\mathrm{fixed}}<0$，不可行——Kueue 等待在部署路径非请求路径（§6 坑注）。

4.（计算 · [30]）训练集群容量验证（recap 3.3/8.2/8.3，不重推）。70B dense（ $N=7\times 10^{10}$）、2 个 64-GPU gang 作业、异步 $\delta_0=0.3$ s、存储可持续 2 TB/s（recap 3.3 Tectonic 口径）、 $M_1\approx 1.64\times 10^{8}$ GPU·s（recap 8.2）。(a) 算 $B_{\mathrm{ckpt}}=14N$；(b) 用 $`\mathrm{MTBF}_{\mathrm{job}}=M_1/n_{\mathrm{GPU}}`$ 与 $T^{\ast}=\sqrt{2\delta_0\thinspace\mathrm{MTBF}}$（recap training 7.4 式 (4)）算单作业最优间隔；(c) 算单作业带宽需求与 2 作业并发争用窗口 $`W=\sum B/\mathrm{BW}_{\mathrm{store}}`$，判断 $W\le T^{\ast}$；(d) 若 $q_{\mathrm{quota}}$ 总和扩到 160（超过 train 池 128），recap 8.3 命题 2 判断哪条约束绑定、超卖多少。校验：(a) $9.8\times 10^{11}$ B = 980 GB；(b) $\mathrm{MTBF}=2.5625\times 10^{6}$ s、 $T^{\ast}\approx 1240$ s；(c) 单作业 0.79 GB/s、 $W=0.98$ s $\ll 1240$ s 可持续；(d) 物理约束绑定（ $160>128$ ）、超卖 32 GPU。

## 参考

- [Kubeflow, kubeflow-trainer-docs](../references.md)：Kubeflow Trainer 官方 docs（key: kubeflow-trainer-docs），[C] 官方规格披露·一手权威，v2.4.0/v1.9.4，2026-11-29 核实——TrainJob/TrainingRuntime/ClusterTrainingRuntime，Kueue 集成 queue-name label（§2 部署清单，schema recap 3.1）
- [Kubernetes SIGs, kueue-docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C]，v0.20.8，2026-11-29 核实——ClusterQueue 配额准入、两层 gang、MultiKueue（§2/§3/§5，守恒 recap 2.2）
- [Volcano, volcano-docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C]，v1.16.1，2026-11-29 核实——gang 调度、queue（§2，recap 2.1）
- [KubeRay, kuberay-repo](../references.md)：kuberay-project/kuberay v1.8.0（key: kuberay-repo），教学参照+官方实现，2026-11-29 核实——RayJob/RayCluster CRD、Kueue 两层 gang（§3，recap 4.1）
- [verl, verl-repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo），教学参照，2026-11-29 核实——RayResourcePool/PG 放置、separate_async（§3，recap 4.2）
- [KServe, kserve-docs](../references.md)：KServe 官方 docs（key: kserve-docs），[C]，v0.21.0，2026-11-29 核实——LLMInferenceService 七字段、自动建 Gateway+InferencePool+EPP（§4，recap 5.1）
- [llm-d, llmd-docs](../references.md)：llm-d 官方 docs（key: llmd-docs），[C]，v1.0.0，2026-11-29 核实——单 InferencePool+role 标签+decode sidecar、KEDA+EPP autoscaling（§4，recap 5.3/5.2）
- [Kubernetes SIGs, gie-docs](../references.md)：GIE 官方 docs（key: gie-docs），[C]，v1.6.2，2026-11-29 核实——InferencePool v1 GA、EPP ext_proc、 $t_{\mathrm{epp}}/t_{\mathrm{hop}}$（§4/§6，recap 6.1）
- [KEDA, keda-docs](../references.md)：KEDA 官方 docs（key: keda-docs），[C]，v2.21.1，2026-11-29 核实——ScaledObject pollingInterval/cooldownPeriod、0↔1 activation（§4，recap 5.2）
- [NVIDIA, nvsentinel-repo](../references.md)：NVIDIA/NVSentinel v1.33.0（key: nvsentinel-repo），教学参照，2026-11-29 核实——DCGM poll→cordon→drain→remediation、Helm 渐进开启（§2，recap 3.4）
- [Kubernetes SIGs, agent-sandbox-repo](../references.md)：kubernetes-sigs/agent-sandbox v1.0.12（key: agent-sandbox-repo），教学参照，2026-11-29 核实——SandboxWarmPool CRD、RuntimeClass 委托（§3，recap 9.2）
- 纯文字指引（不挂链接）：cluster 10.1（组件联动全景）、1.1（extended resources/CPU allocatable）、1.4（GPU Operator 双轨/依赖拓扑序）、2.1（gang 死锁）、2.2（cohort 守恒）、2.3（拓扑放置）、3.1（TrainJob→JobSet）、3.3（checkpoint 存储带宽/并发争用）、3.4（故障检测→恢复）、4.1（KubeRay 两层 gang）、4.2（verl 放置/separate_async）、4.3（weight sync 带宽）、4.4（reward 三路径/沙箱并发）、5.1（KServe 双轨）、5.2（autoscaling 接线/冷启动）、5.3（PD 四形态/RDMA）、6.1（InferencePool/EPP）、6.3（token 限流）、7.1（reclaim）、7.2（干扰隔离）、8.2（goodput 分解/备机）、8.3（TCO 五项/容量聚合/双约束/break-even/反比律）、9.1（隔离强度谱系）、9.2（warm pool）、9.3（RLVR 沙箱）；inference 9.1（TTFT SLO 0.5 s/排队预算 $q=0.2$ s/USD/M）、inference 1.3（ $W_q$ 排队）、training 7.4（ $T^{\ast}$ 式 (4)）、gpu 11.1（H100 节点几何）——本章只 recap + 应用，不重推已交付公式