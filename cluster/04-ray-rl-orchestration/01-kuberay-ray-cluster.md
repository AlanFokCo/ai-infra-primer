# 4.1 KubeRay 与 Ray 集群 on K8S（KubeRay and Ray Clusters on Kubernetes）

> head Pod 里的 GCS 进程崩了，worker 上正在跑的 actor 会不会被一起杀掉？一个要 16 张卡的 placement group，在每节点 8 卡的池里用 STRICT_PACK 能不能建出来？Ray autoscaler 看到 16 张卡的 pending 需求，会加几个 worker Pod？本章把 Ray 集群落到 K8S 上的平台机制讲清：KubeRay 四 CRD 与 RayJob submitter 语义、head/worker Pod 拓扑与 service 网络、placement group 四策略到 K8S 节点的映射约束、K8S-aware autoscaler 的伸缩决策、GCS FT 的恢复时间，以及 Kueue 两层 gang 与 Ray 逻辑资源对 K8S extended resource 的翻译 | 前置：1.1（extended resources 整数语义、allocatable=健康通告设备数）、2.1（gang 原子准入不变式）、2.2（Kueue 配额准入）；下游 4.2（RL 集群架构）、4.3（weight sync 编排）、3.2（Ray Train 弹性） | 锚点：[Ray, docs](../references.md)（[C] 官方规格披露·一手权威，Ray 2.60.1）、[KubeRay, repo](../references.md)（教学参照·官方实现，kuberay-project/kuberay v1.8.0）、[Kueue, docs](../references.md)（[C]，两层 gang）、[Kubernetes, device plugins](../references.md)（[C]，extended resource 回顾）——官方 docs 与 repo@tag 2026-11-29 一手核实，autoscaler/GCS FT/PG 页本轮 fresh fetch 复核

## 1. 三个问题与本章设定

head Pod 里的 GCS 进程崩了，worker Pod 上正在跑的 actor 会不会被一起杀掉？一个要 16 张卡的 placement group，在每节点 8 卡的池里用 STRICT_PACK 能不能建出来？Ray autoscaler 看到 16 张卡的 pending 需求，会加几个 worker Pod？本章回答这三个问题，对应 Ray on K8S 的三层：**承载层**（CRD/Pod/Service，§3/§4）、**放置层**（PG/bundle/逻辑资源，§5）、**韧性层**（autoscaler/GCS FT/Kueue gang，§6/§7/§8）。资源不够与 head 故障是两类不同的事件，分别由 autoscaler 和 GCS FT 处理。

**本章设定**（平台版本与节点几何在此一次说清，后文算例都用这套）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| K8S 版本 | v1.37（stable 1.37.2） | 按 cluster 1.1 |
| KubeRay | kuberay-project/kuberay v1.8.0（org 漂 ray-project→kuberay-project） | [KubeRay, repo](../references.md)，教学参照 |
| Ray | 2.60.1（docs latest） | [Ray, docs](../references.md)，[C] |
| 节点几何 | 8×H100 SXM 80 GB（见 cluster 1.1 / gpu 11.1，硬件几何不重推）；对照 CPU 节点 96 core | cluster 1.1 §5；CPU 数值教学假设 |
| 池规模 | $n_{\mathrm{node}} = 4$、 $n_{\mathrm{GPU}} = 32$（各节点规格相同，每节点 8 卡）；PG/autoscaler 例在此池上代入 | 本章 §5/§6，教学构造 |

符号区分（本书符号约定 §4.3）： $n_{\mathrm{node}}$ = 节点数； $n_{\mathrm{GPU}}$ = fleet GPU 总数； $A_{\mathrm{gpu}}$ = 单节点 allocatable GPU 计数（见 cluster 1.1 式 (1)，健康通告设备数）； $F_{\mathrm{gpu}}$ = 单节点空闲 GPU 数（ $= A_{\mathrm{gpu}} - U_{\mathrm{used}}$）； $U_{\mathrm{used}}$ = 节点已被其他 actor/PG 预留的 GPU 数； $b$ = placement group 的 bundle 数； $g$ = 单 bundle 的 GPU 需求量； $D$ = pending 资源需求（GPU 数）； $r$ = workerGroup 当前 replicas； $g_{\mathrm{pod}}$ = 单 worker Pod 提供的 GPU 数。字母 $n$ 在 4.2/4.3 表示 rank 数， $N$（参数量）、 $B$（batch）、 $T$（序列长）、 $\rho$（排队利用率）、 $u_{\mathrm{GPU}}$（GPU 利用率）在各章各有固定含义；bytes 一律用文字写出。

**边界**：Ray task/actor/object store 的通用原理不展开（读者已会，§2 只作最小回顾）；RL 四模型/两引擎/weight sync 数学归 training 8.5（4.2 回顾）；rollout 引擎 sleep/wake 归 inference 9.3（4.2 回顾）；NVLink 域/NCCL 硬件机制归 gpu 7.x/8.x（本章 §5 topology_strategy 只回顾域事实）；gang 死锁构造与原子准入不变式归 cluster 2.1（本章回顾不重推）；Kueue 配额/cohort 借用归 cluster 2.2（本章只讲 Ray 集成）。代码只到配置级（RayCluster/RayJob yaml / placement group 配置 / autoscalerOptions），不做 Ray core 模块逐行讲解。本章数值全部为官方披露（[C] 标注）或显式标注的教学假设；教学配置片段一律标「教学用，非生产配置」（本书约定 §6.2）。

## 2. Ray 四个概念回顾

Ray 集群凭什么能被 K8S 承载？先把四个概念过一遍（原理不展开，读者已会）：task 是无状态的远程函数调用，actor 是有状态的远程对象（常驻进程、方法调用串行执行），object store 是节点级共享内存对象存储（`ray.put`/`ray.get` 传对象引用、同节点零拷贝读），placement group 是跨节点原子预留的资源组（gang 语义，§5 详展）。Ray 用逻辑资源（CPU/GPU/memory + 自定义标签）做调度准入，逻辑量与物理量不必一一对应（§4）。本章的问题正是：这些 Ray 抽象如何落到 K8S 的 Pod/Service/CRD 上，资源不够与 head 故障两类事件分别由谁处理。KubeRay 就是承载层的答案。

## 3. KubeRay 四 CRD 与 RayJob submitter 语义

KubeRay 是把 Ray 集群生命周期编码成 K8S 自定义资源的 operator：它把每个 Ray 节点跑成一个 K8S Pod——head 节点是 head Pod，worker 节点是 worker Pods（[Ray, docs](../references.md)，[C]，getting-started 页逐字）。KubeRay 提供四个 CRD（同页列举；该页 prose 写「3 CRDs」但列表实为四项，以列表为准）：

| CRD | 管理对象 | 关键语义 |
| --- | --- | --- |
| RayCluster | 一个 Ray 集群的全部 Pod | 全生命周期：建/删/autoscaling/容错 |
| RayJob | RayCluster + 一个 Ray job | 自动建集群、就绪后提交 job、可配置 job 完成自动删集群 |
| RayService | RayCluster + Ray Serve 部署图 | 零停机升级 + 高可用 |
| RayCronJob | 周期性 RayJob | 按 cron 表达式自动创建 RayJob |

选型官方问答（getting-started 页逐字）：升级不可停机→RayJob（每 job 换 Ray 版本/配置）；可停机→RayCluster（**Ray 原生不支持滚动升级**，须手动关旧建新）；周期任务→RayCronJob；公有云成本→RayJob（用完即删）；在意建集群延迟→RayCluster（一次建多次用）。RL 训练作业是「跑完即走」的批负载，天然落在 RayJob（RL 部署编排见 §4.2）。

**RayJob 的双资源结构**。RayJob 不是一种新集群，而是「RayCluster CR + 一个 K8s Job」的组合（[Ray, docs](../references.md)，[C]，rayjob-quick-start 页逐字）：RayCluster 管 Pod，K8s Job（称为 submitter）跑 `ray job submit` 把 Ray job 提交进集群。submitter 就是 KubeRay operator 创建的、执行 `ray job submit --address ... --submission-id ... -- $entrypoint` 的 K8s Job Pod。关键字段：

- `rayClusterSpec`（新建集群）或 `clusterSelector`（复用已有 RayCluster）；
- `entrypoint`（提交命令）、`runtimeEnvYAML`（依赖/文件/环境变量，KubeRay 1.0.0+）、`jobId`（提交 ID，缺省自动生成）、`entrypointNumCpus`/`entrypointNumGpus`/`entrypointResources`（driver 资源）；
- `backoffLimit`（1.2.0+，默认 0）：RayJob 失败重试次数，**每次 retry 新建一个 RayCluster**；
- `submissionMode`：默认 `K8sJobMode`（operator 建 submitter K8s Job），另有 `HTTPMode`（operator 直接向集群发请求）、`InteractiveMode`（alpha，等用户提交）、`SidecarMode`（往 head Pod 注入 submitter 容器，需 head `restartPolicy: Never`，不支持 clusterSelector/submitterPodTemplate）；
- `shutdownAfterJobFinishes`（默认 false）+ `ttlSecondsAfterFinished`（默认 0）：job 完成后是否回收集群及延迟；
- `suspend`：true 时 KubeRay 删除 RayCluster 与 submitter——**Kueue 正是通过改写这个字段实现调度**（§8），用 Kueue 时不要手动改它。

> **坑**：把两个 backoffLimit 混为一谈。触发条件：照搬「backoffLimit 默认 2」或「默认 0」其一；现象：RayJob spec 级 `backoffLimit` 默认 **0**（每次 retry 新建 RayCluster），而 `submitterConfig.backoffLimit` 默认 **2**（submitter Pod 自身的重试），两者层级与默认值都不同。规避：spec 级管「job 失败重建集群」，submitterConfig 级管「提交动作重试」，排查重试行为先分清是哪一级（[Ray, docs](../references.md)，[C]，rayjob-quick-start 页）。

submitter 的连接地址由 operator 注入：环境变量 `RAY_DASHBOARD_ADDRESS` = `$HEAD_SERVICE:$DASHBOARD_PORT`，`RAY_JOB_SUBMISSION_ID` = RayJob 的 jobId（[Ray, docs](../references.md)，[C]）。所以 submitter 实际跑的是 `ray job submit --address=http://$RAY_DASHBOARD_ADDRESS --submission-id=$RAY_JOB_SUBMISSION_ID ...`。**verl/OpenRLHF 的 `ray job submit --address http://…:8265 --runtime-env…` 工作流，正是 RayJob submitter 所包装的东西**（4.2 把这条映射落到 RL 作业）。

教学用 RayJob 片段（教学用，非生产配置；本章算例池 $n_{\mathrm{GPU}} = 32$，driver 不占卡）：

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: rl-ppo-job
spec:
  entrypoint: python3 -m verl.trainer.main_ppo trainer.nnodes=4
  shutdownAfterJobFinishes: true      # 跑完即删集群（公有云成本考量）
  ttlSecondsAfterFinished: 60
  backoffLimit: 0                     # spec 级：失败不自动重建集群
  submissionMode: K8sJobMode          # 默认：operator 建 submitter K8s Job
  rayClusterSpec:
    rayVersion: "2.60.1"
    headGroupSpec:
      rayStartParams:
        num-cpus: "0"                 # head 不跑 task/actor（§7）
      template:
        spec:
          containers:
          - name: ray-head
            image: rayproject/ray:2.60.1
            resources:
              limits: {cpu: "4", memory: "16Gi"}
    workerGroupSpecs:
    - groupName: gpu-group
      replicas: 4
      minReplicas: 4
      maxReplicas: 4
      template:
        spec:
          containers:
          - name: ray-worker
            image: rayproject/ray:2.60.1
            resources:
              limits: {nvidia.com/gpu: 8, cpu: "96", memory: "512Gi"}
```

## 4. head/worker Pod 拓扑与 service 网络

一个 Ray 集群在 K8S 里长什么样？head Pod 跑 GCS（Global Control Service，集群级元数据服务）+ dashboard + （开 autoscaling 时）autoscaler sidecar；worker Pods 各跑一个 raylet + 若干 worker 进程。KubeRay 为 head 建一个 Service，命名 `<raycluster-name>-head-svc`，默认 ClusterIP（[KubeRay, repo](../references.md)，教学参照，v1.8.0 `ray-cluster.complete.yaml`；[Ray, docs](../references.md)，[C]，raycluster-quick-start 页 `kubectl get service` 输出）。head 容器暴露三个核心端口（complete.yaml 逐字）：

| 端口 | 名 | 用途 |
| --- | --- | --- |
| 6379 | gcs | GCS server（集群元数据/调度） |
| 8265 | dashboard | dashboard + job submission API（submitter 连这个） |
| 10001 | client | Ray client server |

worker Pod 经 head Service 的 DNS 名连 head（`ray start --address=<head-svc>:6379`），不直连 Pod IP——Pod 重建后 IP 变，Service 名不变。这就是「head/worker 拓扑经 Service 解耦」的平台含义：head Pod 可以被重建（§7 GCS FT），worker 经同一个 Service 名重连。

```
KubeRay RayCluster 拓扑（head/worker Pod + Service 网络）

  RayJob submitter (K8s Job Pod)
     │ ray job submit --address=http://<name>-head-svc:8265
     ▼
  ┌──────────────── head Pod ────────────────┐
  │  GCS (:6379)  dashboard (:8265)          │
  │  client (:10001)  [autoscaler sidecar]   │
  └───────────────┬──────────────────────────┘
                  │ <name>-head-svc (ClusterIP)
        ┌─────────┼─────────┐
        ▼         ▼         ▼
   worker Pod  worker Pod  worker Pod   …（每 Pod 一个 Ray 节点）
   raylet+8GPU raylet+8GPU raylet+8GPU
        └── ray start --address=<head-svc>:6379 ──┘
```

**Ray 逻辑资源 vs K8S extended resource**。这是承载层最容易混的一对概念。K8S extended resource（`nvidia.com/gpu`）是整数计数、requests=limits、不可 overcommit（见 cluster 1.1 §3，不重推）；Ray 资源是**逻辑**键值对，量是 float，与物理量不必一一对应（[Ray, docs](../references.md)，[C]，resources 页逐字「Ray resources are logical and don't need to have 1-to-1 mapping with physical resources」）。三条差异：

1. **分数 vs 整数**。K8S 请求 0.5 张 GPU 在 API 层即被拒（cluster 1.1）；Ray 支持分数资源（`num_gpus=0.5`，精度 0.0001），两个 `num_gpus=0.5` 的 actor 可共享一张物理 GPU。正例：OpenRLHF colocate 时 `num_gpus_per_actor=0.25`，四个角色 actor 共享一卡（4.2）；边界反例：K8S Pod 的 `nvidia.com/gpu: 0.25` 不合法。
2. **隔离边界**。Ray 逻辑资源只做调度准入，不限制物理用量——`num_cpus=1` 的 task 仍可开多线程吃满物理 CPU，Ray 不做 CPU 隔离；GPU 隔离仅靠自动设置 `CUDA_VISIBLE_DEVICES`（可见设备），不是显存/算力硬隔离（[Ray, docs](../references.md)，[C]）。K8S 侧的硬隔离由 device plugin 独占分配 + 容器运行时承担（cluster 1.1/1.2）。
3. **默认量来源**。Ray 节点默认逻辑 CPU/GPU = 机器/容器物理量自动探测，memory = 可用内存 70%、object_store_memory = 30%（后者不是逻辑资源、不可用于调度）；KubeRay 经 `rayStartParams` 的 `num-cpus`/`num-gpus`/`resources` 覆盖（resources 页）。**Ray 启动后不允许动态改资源容量**（同页 Warning）。

翻译关系：KubeRay 把 Pod 的 K8S 资源请求（`nvidia.com/gpu: 8`）翻译成该 Ray 节点的逻辑 GPU 量（`num-gpus=8`）。一个 8 卡 Pod = 一个提供 8 逻辑 GPU 的 Ray 节点；Ray 在这 8 个逻辑单位上再做 actor/task/PG 的细粒度放置。**K8S 管「Pod 拿到几张卡」，Ray 管「卡内/卡间怎么放 actor」**——两层资源各算各的，§5 的 PG 映射就是第二层。

> **提点**：逻辑资源与物理资源分离，是「准入与隔离解耦」的资源版——Ray 用逻辑量做调度准入（机制），物理隔离交给 K8S/device plugin/运行时（另一层）。分数 GPU 提高的是准入灵活性（多角色共卡），不是隔离强度；共卡的显存争用仍须上层（sleep/wake、offload）自己管（4.2 / inference 9.3）。

## 5. placement group 四策略到 K8S 节点的映射

一个要 16 张卡的 PG，在每节点 8 卡的池里用 STRICT_PACK 能建出来吗？不能——这不是 bug，是 STRICT_PACK 的硬约束。placement group（PG，放置组）是跨节点原子预留一组资源的 gang 单元：bundle 是预留单位（一个资源集合，如 `{"CPU":1,"GPU":4}`），**每个 bundle 必须能被单节点容纳**；PG 原子创建——只要有一个 bundle 放不下，整个 PG 不预留任何资源（[Ray, docs](../references.md)，[C]，placement-group 页逐字）。这正是 cluster 2.1 gang 原子准入不变式 $a_i \in \lbrace 0, k_i \rbrace$ 在 Ray 层的对应物（回顾，不重推死锁构造）。

四策略（placement-group 页逐字，默认 PACK）：

| 策略 | 约束 | 硬/软 | 放不下时 |
| --- | --- | --- | --- |
| STRICT_PACK | 全部 bundle 必须单节点 | 硬 | 建 PG 失败（infeasible/pending） |
| PACK | 尽量单节点 | 软（best-effort，默认） | 散到其他节点 |
| SPREAD | 尽量每 bundle 独立节点 | 软 | 允许节点重叠 |
| STRICT_SPREAD | 每 bundle 必须独立节点 | 硬 | 建 PG 失败 |

**命题 1**（STRICT_PACK 节点容量约束）：一个含 $b$ 个 bundle、每 bundle 需 $g$ 张 GPU 的 PG，在 STRICT_PACK 下可建，当且仅当存在某节点其**空闲** GPU 数 $F_{\mathrm{gpu}}$ 满足

$$
b \cdot g \le F_{\mathrm{gpu}} \qquad (1)
$$

**符号**： $F_{\mathrm{gpu}} = A_{\mathrm{gpu}} - U_{\mathrm{used}}$ = 节点空闲 GPU 数； $A_{\mathrm{gpu}}$ = allocatable 健康通告设备数（见 cluster 1.1 式 (1)）； $U_{\mathrm{used}}$ = 该节点已被其他 actor/PG 预留的 GPU 数（按 Ray 逻辑资源预留计，§4；空节点 $U_{\mathrm{used}} = 0$、 $F_{\mathrm{gpu}} = A_{\mathrm{gpu}}$）。**证明**（路线：STRICT_PACK 定义 → 同节点资源叠加 → 原子性，三步）：其一，STRICT_PACK 要求全部 $b$ 个 bundle 落在同一节点（策略定义）；其二，同节点上 $b$ 个 bundle 各预留 $g$ 张 GPU，共需 $b \cdot g$ 张，节点能容纳当且仅当 $b \cdot g \le F_{\mathrm{gpu}}$——**判据用空闲数而非总设备数 $A_{\mathrm{gpu}}$**，已预留的卡不能再被新 PG 预留；其三，PG 原子创建——不存在满足式 (1) 的节点时，整个 PG pending、不预留任何资源（原子性）。三步合并即充要条件。∎

代入本章算例（空节点， $F_{\mathrm{gpu}} = A_{\mathrm{gpu}} = 8$）： $b = 8$、 $g = 1$ → $8 \times 1 = 8 \le 8$ ✓，一个 PG 恰好占满一节点——**这正是 verl 的「每节点一个 PG」放置**（4.2：`get_placement_groups` 按 `process_on_nodes` 每节点展开一个 STRICT_PACK PG）。 $b = 16$、 $g = 1$ → $16 > 8$ ✗，STRICT_PACK 建不出（须跨 2 节点，但硬约束禁止）；改 PACK（软）则 16 个 bundle 散到 2 节点——**这正是 OpenRLHF 整角色组一个 PACK PG 的放置**（4.2：`launcher.py` strategy=PACK）。两框架默认策略不同，建出的拓扑 locality 不同：verl 硬保节点内（rank↔节点对齐），OpenRLHF 允许跨节点散开。

> **坑**：用总设备数 $A_{\mathrm{gpu}}$ 而非空闲数 $F_{\mathrm{gpu}}$ 判可建。触发条件：节点 allocatable=8 但已被其他 actor/PG 占 6 卡（ $F_{\mathrm{gpu}} = 8 - 6 = 2$），建 $b = 8, g = 1$ 的 PG；现象： $8 \le A_{\mathrm{gpu}} = 8$ 看似满足，但 $8 > F_{\mathrm{gpu}} = 2$，PG 实际 pending 建不出——iff 的充分性在占用节点失效。规避：判据一律用空闲数 $F_{\mathrm{gpu}} = A_{\mathrm{gpu}} - U_{\mathrm{used}}$（式 (1)）；verl 每节点一 PG 的放置隐含「该节点 GPU 尚未被其他池预留」前提（4.2 §3 ResourcePoolManager 池间互斥）。

> **坑**：以为 PG bundle 序 = 物理 GPU rank 序。触发条件：按 bundle index 推断 NVLink 亲和；现象：placement-group 页 Note 逐字「adjacent bundles don't necessarily map to adjacent physical GPUs」——相邻 bundle 未必映射到相邻物理 GPU。规避：节点内 GPU 拓扑亲和须另靠拓扑标签（下文 topology_strategy）或框架自排（verl 按 node IP 排序 PG，4.2），不能假设 bundle 序携带物理 rank 信息。

**多节点 GPU 域：topology_strategy（alpha）**。四策略都只在「单节点」粒度操作；对 GB200/GB300 NVL 机架这类多节点共享快互连的 GPU 域，原生四策略无法保证全部 bundle 落同一域（placement-group 页 [Alpha] Topology strategy scheduling 节）。新增接口 `topology_strategy={"ray.io/gpu-domain": "STRICT_PACK"}`：Ray 按拓扑标签值分组候选节点，选一个能容纳全部 bundle 的值（如某机架），再在值内套用节点级策略（`ray.io/node-id` 键，默认 PACK）。拓扑标签须节点自设（`ray start --labels`），Ray 不自动打；K8S 上可经 Downward API 把 GPU Feature Discovery 的 `nvidia.com/gpu.clique` 节点标签（NVLink 域标识，见 cluster 1.4 / gpu 7.1 域事实，不重推硬件）注入成 `ray.io/gpu-domain`。该特性 alpha、API 可能变，且拓扑标签级目前只支持 STRICT_PACK。这是 cluster 2.3 拓扑感知放置在 Ray 层的对应接口。

## 6. Ray autoscaler：K8S-aware 的伸缩决策

Ray autoscaler 凭什么决定加几个 worker Pod？它读的是**逻辑资源需求**，不是物理利用率（[Ray, docs](../references.md)，[C]，configuring-autoscaling 页逐字「utilizes logical resource requests … not the physical machine utilization」）。task/actor/PG 资源不够时请求入队，autoscaler 按队列需求调节点数、并删空闲节点。

**三层 autoscaling 分工**（同页「3 levels」节）：Ray actor/task 级（如 Ray Serve 按请求量调 replica 数）、Ray node 级（Ray Autoscaler 按资源需求调 Pod 数）、K8S node 级（K8S Autoscaler 按新 Pod 需求扩节点，**须自行配置**）。所谓 K8S-aware，是指 Ray Autoscaler 不直接建 Pod，而是改 RayCluster CR 的 `replicas` 字段，由 KubeRay operator 据此建/删 Pod——伸缩决策在 Ray 层，执行在 K8S 层。

扩容事件序列（同页逐字）：用户提交负载 → head 容器聚合资源需求传给 autoscaler sidecar → autoscaler 决定加 worker Pod → **递增 RayCluster CR 的 replicas** → KubeRay operator 建新 worker Pod → Ray scheduler 把负载放上新 Pod。缩容：发现空闲 worker Pod → 递减 replicas + 把 Pod 名写入 `workersToDelete` 字段 → operator 删这些 Pod。

**命题 2**（伸缩决策，Default 模式）：设 pending GPU 需求为 $D$、单 worker Pod 提供 $g_{\mathrm{pod}}$ 张 GPU、当前 replicas 为 $r$、workerGroup 的 bounds 为 $[\mathrm{minReplicas}, \mathrm{maxReplicas}]$，则无速率限制（Default/Aggressive）下目标 replicas 为

$$
r^{\ast} = \min\lbrace \mathrm{maxReplicas}, \thinspace \max\lbrace \mathrm{minReplicas}, \thinspace r + \lceil D / g_{\mathrm{pod}} \rceil \rbrace \rbrace \qquad (2)
$$

**证明**（路线：需求折 Pod → 叠加当前 → 截断到 bounds，三步）：其一， $D$ 张卡的需求按每 Pod $g_{\mathrm{pod}}$ 张折算，需新增 $\lceil D / g_{\mathrm{pod}} \rceil$ 个 Pod（向上取整，Pod 不可分）；其二，目标 = 当前 $r$ + 新增；其三，截断到 workerGroup 的 $[\mathrm{minReplicas}, \mathrm{maxReplicas}]$。∎

代入本章算例（ $g_{\mathrm{pod}} = 8$、 $r = 0$、bounds $[0, 10]$）： $D = 16$ → $\lceil 16/8 \rceil = 2$， $r^{\ast} = \min\lbrace 10, \max\lbrace 0, 0 + 2 \rbrace \rbrace = 2$，加 2 个 worker Pod（16 卡）。 $D = 100$ → $\lceil 100/8 \rceil = 13$，但 $\mathrm{maxReplicas} = 10$ 截断 → $r^{\ast} = 10$（80 卡），余 20 卡需求仍 pending——**maxReplicas 是硬上限，超出部分排队而非无限扩**。

配置要点（configuring-autoscaling 页）：`enableInTreeAutoscaling: true` 让 operator 给 head Pod 注入 autoscaler sidecar（head 变两容器）；每 workerGroup 设 `minReplicas`/`maxReplicas`/`replicas`（初始 replicas=minReplicas）；`autoscalerOptions.upscalingMode` 控扩容速率——`Conservative`（pending worker Pod 数 ≤ 已连接 worker Pod 数，速率受限）、`Default`（不限速）、`Aggressive`（Default 别名）；`idleTimeoutSeconds`（默认 60s）控缩容——节点无 active task/actor/被引用对象（含 spill 到盘的）即判空闲。autoscaler 读 `rayStartParams` 或 Ray 容器 resource limits 确定 Pod 资源需求，**CPU 数缺失会报错且启动失败**。`AUTOSCALER_UPDATE_INTERVAL_S` 控检查频率。

**Autoscaler V2（alpha）**：Ray 2.10.0 引入、KubeRay ≥1.4.0 经 `autoscalerOptions.version: v2` 启用（同页）。新增在可观测性（instance 级生命周期追踪 + 每节点 idle/active 原因）与稳定性（V1 可能误杀终止过程中变 active 的节点，V2 用 graceful draining 安全停空闲节点）。本章设定 v1.8.0 支持 V2，但 alpha 须显式开启。

> **坑**：以为 autoscaler 看物理 GPU 利用率伸缩。触发条件：按 `nvidia-smi` 利用率预期伸缩；现象：负载逻辑需求为 0 但物理占用高（或反之）时伸缩行为与预期不符。规避：autoscaler 只认 `@ray.remote` 声明的逻辑资源需求与 `ray status` 的 pending demands，物理利用率不参与决策；要按物理指标伸缩须另接 K8S HPA/KEDA（cluster 5.2）。

## 7. GCS FT：head 故障的恢复时间

head Pod 挂了，worker 上的 actor 是不是全死？取决于有没有开 GCS FT。GCS 管集群级元数据，默认全存内存、无容错——GCS 死则整集群死（[Ray, docs](../references.md)，[C]，kuberay-gcs-ft 页逐字「fate-sharing」）。

**无 GCS FT 的故障链**（同页逐字）：GCS 进程死 → head Pod 在 `RAY_gcs_rpc_server_reconnect_timeout_s` 秒后死（head 默认 60）→ head 按 restartPolicy 重启 → worker 尝试重连新 head → **新 head 把 worker 当「unknown workers」终止**（集群状态已丢）→ 整集群重建。

**有 GCS FT（Redis）**：GCS 状态持久化到高可用 Redis；GCS 重启时从 Redis 取回全部数据恢复职能，worker 重连后**不被终止**（同页）。关键超时约束：KubeRay 给 worker Pod 注入 `RAY_gcs_rpc_server_reconnect_timeout_s=600`，head 用默认 60——**worker 超时必须长于 head，否则 worker 在 head 重启完成前先退出，FT 失效**（同页逐字）。

**恢复时间**（教学分解，数值为教学假设；机制与超时值为官方披露）：把 head 故障到集群恢复拆成检测、head 重启、GCS 重载、worker 重连四环，逐环代入。

$$
R_{\mathrm{gcs}} = t_{\mathrm{detect}} + t_{\mathrm{head}} + t_{\mathrm{reload}} + t_{\mathrm{reconnect}} \qquad (3)
$$

**符号**： $t_{\mathrm{detect}}$ = 故障检测； $t_{\mathrm{head}}$ = head Pod 重调度 + 容器启动； $t_{\mathrm{reload}}$ = GCS 从 Redis 读回元数据； $t_{\mathrm{reconnect}}$ = worker 重连。代入教学值（ $t_{\mathrm{detect}} = 5$ s、 $t_{\mathrm{head}} = 30$ s、 $t_{\mathrm{reload}} = 5$ s、 $t_{\mathrm{reconnect}} = 2$ s）： $R_{\mathrm{gcs}} = 5 + 30 + 5 + 2 = 42$ s。对照无 FT：集群状态丢失、worker 全终止、作业须从 checkpoint 重建（分钟级，checkpoint 恢复见 cluster 3.3）。**GCS FT 把「集群致命故障」降为「几十秒级 head 恢复」**，前提是 worker 超时（600 s）> head 恢复时间（式 (3) 的 42 s ≪ 600 s，worker 等得起）。

> **坑**：worker reconnect 超时设得比 head 恢复短。触发条件：自定义 `RAY_gcs_rpc_server_reconnect_timeout_s` 时把 worker 值设 ≤ head 重启耗时；现象：head 还没恢复，worker 先超时退出，GCS FT 形同虚设。规避：保持 KubeRay 默认注入（worker 600 > head 60），自定义时须保证 worker 超时 > head 最坏恢复时间（式 (3)）。

**配置与边界**（kuberay-gcs-ft 页，KubeRay 1.3.0+）：`gcsFaultToleranceOptions` 字段启用；`redisAddress`（如 `redis:6379`）+ `redisPassword`（从 Secret 取）；`externalStorageNamespace` 缺省自动取 RayCluster UID（注入 `RAY_external_storage_namespace`）。Redis 清理：v1.0.0 用 finalizer 强制清理，v1.1.0+ 改 best-effort（`ENABLE_GCS_FT_REDIS_CLEANUP` gate 可关）。**官方推荐**：GCS FT 推荐用于 RayService（高可用）；**其他负载「不推荐、兼容性不保证」**（同页 Use cases 逐字）——RL 训练作业开 GCS FT 须自行验证，不是开箱即用的容错承诺。

**RocksDB 后端（alpha）**：免 Redis，把 GCS 状态持久化到 head Pod 挂载的 K8S PersistentVolume 上的本地 RocksDB（[Ray, docs](../references.md)，[C]，kuberay-gcs-rocksdb-ft 页）。前提：KubeRay v1.7+、Ray 2.57.0+、Linux 节点、可重 attach 的 StorageClass；operator feature gate `GCSFaultToleranceEmbeddedStorage` 默认关，须显式开。机制：`gcsFaultToleranceOptions.backend: rocksdb` → KubeRay 建 PVC `{cluster}-gcs-pvc`、挂 head `/data/gcs`、自动设 `RAY_gcs_storage=rocksdb`/`RAY_gcs_storage_path`；每次写操作 sync 到盘；head 重调度后重 attach 同一卷、从盘读回元数据，worker 重连（同样注入 600 s 超时）。**单写者约束**：RocksDB 嵌入 GCS 进程、单写者，默认 ReadWriteOnce + 单 head 副本保证；两个并发写者会损坏数据库。卷要按吞吐而非仅容量 sizing（云盘 IOPS/吞吐随 provisioned size 涨，GCS 每写 sync，卷太小会拖慢写延迟）。Redis vs RocksDB 的取舍：Redis 是外部高可用服务（多一个组件要运维），RocksDB 免外部服务但 alpha + 单写者 + 卷依赖。

## 8. Kueue 两层 gang：Ray PG 之上的配额准入

Ray PG 已经是 gang（§5），为什么还要 Kueue？因为两层 gang 管的是不同粒度：**Kueue 准入整集群的 Pod 资源（K8S 层），Ray PG 原子预留 bundle（Ray 层）**（[Ray, docs](../references.md)，[C]，rayjob-kueue-gang-scheduling 页；[Kueue, docs](../references.md)，[C]）。Kueue 原生支持 RayJob/RayCluster/RayService。

机制（rayjob-kueue-gang-scheduling 页逐字）：Kueue 防止 RayJob 部分 provisioning「占而不用」GPU——**suspend RayJob 直到 K8S 集群与底层云能保证所需容量**。事件序列：GPU 不足 → Kueue suspend RayJob（`jobDeploymentStatus: Suspended`，经 `kueue.x-k8s.io/queue-name` label 挂队列）→ Kueue 建 ProvisioningRequest 声明 GPU 需求 → K8S node autoscaler 监控 ProvisioningRequest 按需加 GPU 节点 → 容量满足（ACCEPTED + PROVISIONED 均 True）→ Kueue admit RayJob → K8S scheduler 把 head/worker 放上新节点 → 作业开始。GPU 一直不足则一直 suspend，node autoscaler 也不部分扩节点（避免占而不用）。

两层 gang 的分工对照（回顾 cluster 2.1 gang 不变式 / 2.2 Kueue 准入，不重推）：

| 层 | 单元 | 机制 | 防的事 |
| --- | --- | --- | --- |
| Kueue（K8S） | 整 RayJob 的 Pod 组 | 配额 admission + suspend + ProvisioningRequest | 部分 provisioning 占而不用 GPU |
| Ray PG（Ray） | bundle 组 | 原子预留（式 (1) 容量约束） | 部分 bundle 预留导致 actor 起不齐 |

**RayJob 的 `suspend` 字段是 Kueue 的抓手**（§3：Kueue 通过改写它调度，勿手动改）。这与 cluster 2.2 Kueue 对 Job 的 suspend/admit 路径结构相同，只是对象换成 RayJob。RL 作业上 K8S 的完整准入链由此闭合：Kueue 配额准入（整集群资源）→ KubeRay 建 Pod → Ray PG 原子预留（角色放置）→ actor 起跑（4.2 展开 RL 组件拓扑）。

> **提点**：两层 gang 不是冗余，是粒度互补——Kueue 在「集群要不要起」的粒度做配额准入（防占而不用），Ray PG 在「actor 放哪」的粒度做原子预留（防起不齐）。只有 Kueue 没有 PG，集群起了但角色放置可能碎片；只有 PG 没有 Kueue，PG 可能部分 provisioning 占着配额不放。两层各管一段，RL 集群的 all-or-nothing 才完整。

## 总结

本章的心智模型：Ray on K8S 是三层各管一段——承载层把每个 Ray 节点跑成一个 Pod、经 head Service 解耦网络，放置层用 placement group 在逻辑资源上做原子预留，韧性层由 autoscaler 与 GCS FT 分别处理「资源不够」和「head 故障」两类事件。两层资源各算各的：K8S extended resource 是整数计数、管 Pod 拿到几张卡，Ray 逻辑资源是 float、支持 num_gpus=0.5 的共卡准入，但只做调度准入不做物理隔离。放置与伸缩都有可算的判据：STRICT_PACK 可建当且仅当某节点空闲 GPU 数 ≥ b·g（8 bundle×1 卡恰占满一节点，16 bundle 在 8 卡节点建不出、须改 PACK），autoscaler 读逻辑需求而非物理利用率，D=16 卡需求折成 2 个 8 卡 worker Pod、D=100 被 maxReplicas=10 截断后余 20 卡排队。GCS 默认内存态、head 死整集群 fate-sharing，开 Redis FT 后恢复时间教学分解为 42 s，前提是 worker 重连超时 600 s 长于 head 恢复；Kueue 再在整集群粒度做配额准入，与 Ray PG 的 bundle 粒度互补成两层 gang。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 见 |
| --- | --- | --- |
| KubeRay 每 Ray 节点 = 一个 Pod；四 CRD RayCluster/RayJob/RayService/RayCronJob（prose「3」列表四项，以列表为准） | §3 表 | §3 |
| RayJob = RayCluster CR + submitter K8s Job 跑 ray job submit；spec backoffLimit 默认 0（每次 retry 新建集群）vs submitterConfig 默认 2 | §3 + 坑注 | §3、练习 3 |
| head Service `<name>-head-svc` ClusterIP；端口 gcs 6379/dashboard 8265/client 10001；worker 经 Service DNS 连 head | §4 表 + 图 | §4 |
| Ray 逻辑资源 float/分数（精度 0.0001）/CUDA_VISIBLE_DEVICES GPU 隔离/无 CPU 隔离；K8S extended resource 整数/requests=limits；KubeRay 翻译 Pod 资源→Ray 逻辑量 | §4 三差异 | §4、练习 1 |
| PG bundle 须单节点容纳、原子创建；STRICT_PACK 硬/PACK 软（默认）/SPREAD 软/STRICT_SPREAD 硬 | §5 表 | §5 |
| STRICT_PACK 可建当且仅当 ∃ 节点 $b \cdot g \le F_{\mathrm{gpu}}$（空闲数 = allocatable − 已占，非总设备数）；空节点 8 bundle×1 GPU 占满 8 卡（verl），16 bundle 须 PACK 散 2 节点（OpenRLHF）；占用节点反例见坑注 | 式 (1)、命题 1 | §5、练习 2 |
| bundle 序 ≠ 物理 GPU rank 序；多节点 GPU 域靠 topology_strategy（alpha）+ nvidia.com/gpu.clique 标签 | §5 坑注 + topology 段 | §5、2.3 |
| autoscaler 读逻辑需求非物理利用率；改 replicas 由 operator 建 Pod；Default 目标 $r^{\ast} = \min\lbrace \max, \max\lbrace \min, r + \lceil D/g_{\mathrm{pod}} \rceil \rbrace \rbrace$ | 式 (2)、命题 2 | §6、练习 3 |
| 三层 autoscaling（actor/node/K8S node）；upscalingMode Conservative/Default/Aggressive；idleTimeoutSeconds 默认 60；V2 alpha（Ray 2.10/KubeRay 1.4） | §6 | §6 |
| GCS 默认内存无 FT、head 死整集群死；FT（Redis）head 重启从 Redis 恢复、worker 不终止；worker 超时 600 > head 60 | §7 | §7、练习 4 |
| GCS FT 恢复 $R_{\mathrm{gcs}} = t_{\mathrm{detect}} + t_{\mathrm{head}} + t_{\mathrm{reload}} + t_{\mathrm{reconnect}}$（教学 42 s）；官方推荐 RayService，其他负载兼容性不保证 | 式 (3) | §7、练习 4 |
| RocksDB 后端 alpha（KubeRay 1.7+/Ray 2.57+/gate 默认关）；PVC 单写者 ReadWriteOnce；按吞吐 sizing 卷 | §7 | §7 |
| Kueue 两层 gang：Kueue 准入整集群 Pod（suspend + ProvisioningRequest）→ Ray PG 原子预留 bundle；suspend 字段是 Kueue 抓手 | §8 表 | §8、2.1/2.2 |

## 练习

1.（计算 · [10]）逻辑资源与 extended resource 翻译（§4）。(a) 一个 `nvidia.com/gpu: 8` 的 worker Pod，KubeRay 翻译成多少逻辑 GPU？(b) 两个 `num_gpus=0.5` 的 Ray actor 能否共享一张物理 GPU？K8S Pod 请求 `nvidia.com/gpu: 0.5` 是否合法？(c) Ray 节点默认 memory 与 object_store_memory 各占可用内存的百分比，后者能否用于调度？校验：(a) 8 逻辑 GPU（§4 翻译关系）；(b) Ray 可共享（分数资源）、K8S 0.5 非法（cluster 1.1 整数约束）；(c) 70%/30%，object_store_memory 非逻辑资源不可调度（resources 页）。

2.（推导 · [20]）证明命题 1（STRICT_PACK 容量约束，空闲判据）并代入。(a) 从 STRICT_PACK 定义与 PG 原子性推出式 (1) 的充要条件，说明为什么判据用空闲数 $F_{\mathrm{gpu}}$ 而非总设备数 $A_{\mathrm{gpu}}$；(b) 空节点 $F_{\mathrm{gpu}} = A_{\mathrm{gpu}} = 8$ 下，判断 $b = 8, g = 1$ 与 $b = 16, g = 1$ 各能否建出；(c) 占用节点反例： $A_{\mathrm{gpu}} = 8$、 $U_{\mathrm{used}} = 6$（ $F_{\mathrm{gpu}} = 2$）， $b = 8, g = 1$ 用总设备数判与用空闲数判各得什么结论、哪个对；(d) 边界反例 $b = 4, g = 3$ 能否建出；(e) 改 PACK 后 (b) 的 16 bundle 如何放置。校验：(b) 8✓/16✗（式 (1)）；(c) 总设备数 $8 \le 8$ 误判可建、空闲数 $8 > 2$ 正确判不可建（§5 坑注）；(d) $4 \times 3 = 12 > 8$ ✗；(e) PACK 软约束散 2 节点（§5）；与 verl 每节点 PG / OpenRLHF 整组 PACK 对照（4.2）。

3.（计算 · [20]）autoscaler 伸缩决策（式 (2)）。本章算例 $g_{\mathrm{pod}} = 8$、bounds $[0, 10]$、 $r = 0$。先写出你对 (b) 的预测再算。(a) $D = 16$ 时目标 replicas；(b) $D = 100$ 时目标 replicas 与仍 pending 的 GPU 数；(c) 若 upscalingMode=Conservative 且当前已连接 worker Pod 为 0，扩容受什么限制；(d) 区分 RayJob spec `backoffLimit` 与 `submitterConfig.backoffLimit` 的默认值与语义。校验：(a) 2；(b) $r^{\ast} = 10$（80 卡）、余 20 卡 pending（maxReplicas 截断）；(c) Conservative pending Pod ≤ 已连接 Pod（§6）；(d) spec 默认 0/每次新建集群，submitterConfig 默认 2/提交重试（§3 坑注）。

4.（推导 · [30]）GCS FT 恢复时间（式 (3)）。(a) 写出无 GCS FT 时 head 故障的完整故障链（为什么 worker 被终止）；(b) 用式 (3) 代入教学值算 $R_{\mathrm{gcs}}$，并论证 worker 超时 600 s 为什么必须 > head 恢复时间；(c) 若把 worker 超时误设为 30 s（< head 重启 30 s + 重载），会发生什么；(d) 对照 RocksDB 后端：恢复路径与 Redis 有何不同，单写者约束为什么要求 ReadWriteOnce + 单 head。校验：(a) unknown workers 终止（kuberay-gcs-ft 页）；(b) 42 s ≪ 600 s；(c) worker 先退出、FT 失效（§7 坑注）；(d) RocksDB 重 attach PVC 从盘读回、单写者防损坏（kuberay-gcs-rocksdb-ft 页）。

## 参考

- [Ray, docs](../references.md)：Ray 官方 docs（key: ray-docs），[C] 官方规格披露·一手权威，Ray 2.60.1，2026-11-29 核实 + 本轮 fresh fetch 复核——getting-started 四 CRD 与选型问答；rayjob-quick-start RayJob 双资源结构/submitter/submissionMode 四值/backoffLimit 两级/suspend；raycluster-quick-start head-svc 命名与端口；placement-group bundle 单节点约束/原子创建/四策略（STRICT_PACK 硬/PACK 软默认）/bundle 序非物理 rank Note/topology_strategy alpha（ray.io/gpu-domain + nvidia.com/gpu.clique）；configuring-autoscaling 逻辑需求伸缩/三层 autoscaling/replicas 机制/upscalingMode/idleTimeoutSeconds 60/V2 alpha；kuberay-gcs-ft fate-sharing/Redis FT/worker 600 head 60/推荐 RayService 其他不保证；kuberay-gcs-rocksdb-ft alpha 前提/PVC 单写者/按吞吐 sizing；resources 逻辑资源/分数 0.0001/CUDA_VISIBLE_DEVICES/无 CPU 隔离/memory 70% object store 30%（§2-§8）
- [KubeRay, repo](../references.md)：kuberay-project/kuberay v1.8.0（key: kuberay-repo），教学参照·官方实现，org 漂 ray-project→kuberay-project，2026-11-29 核实——`ray-cluster.complete.yaml` head 端口 gcs 6379/dashboard 8265/client 10001、serviceType ClusterIP、workerGroupSpecs replicas/minReplicas/maxReplicas/workersToDelete；GCS FT Redis + RocksDB alpha；Kueue 原生支持 RayJob/RayCluster/RayService（§3/§4/§7）
- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——all_or_nothing 准入路径、suspend/admit、ProvisioningRequest（§8 两层 gang，配额/cohort 详 2.2）
- [Kubernetes, device plugins](../references.md)：K8S device plugins 与 extended resources docs（key: k8s-device-plugins），[C]，2026-11-29 核实——extended resource 整数/requests=limits/不可 overcommit（§4 Ray 逻辑资源对照，回顾 cluster 1.1 不重推）
- cluster 1.1（allocatable=健康通告设备数，式 (1)）、cluster 2.1（gang 原子准入不变式 $a_i \in \lbrace 0, k_i \rbrace$）、cluster 2.2（Kueue 配额准入）、cluster 1.4（GFD nvidia.com/gpu.clique 标签）、gpu 7.1（NVLink 域事实）：纯文字回顾指引，不重推（§4/§5/§8）
