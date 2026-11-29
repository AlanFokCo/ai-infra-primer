# cluster 维度设计 R2 — 批调度器与混部系统证据报告

访问日期：**2026-11-29**（所有 URL 当日核实）。research agent 产出，供 cluster（第5维，K8S/Ray 平台编排层）章节设计取证。
边界：只覆盖平台调度/混部/隔离机制。GPU 硬件分区（MIG 机制）归 gpu 11.1；训练并行算法归 training；通信硬件/网络拓扑物理层归 gpu P7-P10。gang scheduling 的「为什么 AI 作业需要 all-or-nothing」可引训练并行语义但不展开算法。

证据等级建议沿用 gpu 管线口径并扩展（见 §11）：官方 docs/规格 = [C]；同行评审论文 = [A]；经典无 arXiv = [B] 标原始出处；企业官方工程博客一手披露 = [C-blog]（低于官方 docs，高于媒体转述）；repo 源码 = 官方实现锚。

---

## 0. 影响章节设计的关键发现（摘要）

1. **K8S 原生正在补齐 gang/拓扑调度**（重大边界变化）：K8S v1.37 引入原生 `scheduling.k8s.io/v1beta1` Workload/PodGroup API + GangScheduling 插件（`GenericWorkload` feature gate，**beta since v1.37，默认关闭**）；CompositePodGroup 多级 gang（alpha v1.37）；TopologyAwareWorkloadScheduling 放置算法（alpha v1.36）。→「原生 K8S 无 gang，必须装批调度器」的旧叙事须改写为「原生 gang 正在上游化（beta/默认关），批调度器仍提供配额/队列/公平/多集群等完整能力」。
2. **Kueue TAS 仍是 beta，未 GA**（纠正预设）：TopologyAwareScheduling alpha v0.9 → **beta v0.14，截至 v0.20.8 仍 beta**（默认开启）。MultiKueue 同样 beta since v0.9 未 GA。章节不可写「TAS 已 GA」。
3. **Kueue API 已升 v1beta2**（`kueue.x-k8s.io/v1beta2`），并新增 Cohort CRD（层级 cohort，HierarchicalCohorts GA v0.17）、LendingLimit（GA v0.17）、Elastic Workloads/Workload Slices（beta v0.18）、Configurable Preemptions（alpha v0.20）、DRA 集成（beta v0.18+）。
4. **Volcano v1.16**（2026-10-14 发布博客）新增 NamespaceQueue（命名空间级队列层级）、fairshare 插件（Slurm 式历史用量衰减公平，半衰期默认 4h，补 DRF 的「当前资源公平」）、PodGroup 拓扑反亲和、HyperNode controller 独立部署。多级 gang 自 v1.14。CNCF **incubating**。
5. **利用率账（一手披露，见 §8）**：ByteDance 核心集群混部 **23%→60%**（Katalyst 官方博客）；Alibaba 混部 **10%→45%**（clusterdata 博客）/ 混部 CPU **>50%**（Koordinator 1.0 博客）；Google「Take it to the Limit」(EuroSys'21) 生产 **+10-16% 可用 CPU**；Borg 论文 **~20% 工作负载跑在 reclaimed 资源**、prod/non-prod 分池需 **+20-30% 机器**；Alibaba ASI(OSDI'26) SpotGPU 把 GPU 分配率 **68%→93%**。
6. **混部资源模型两条路线**：Koordinator = 独立扩展资源（`kubernetes.io/batch-cpu/batch-memory` 短期 reclaim + `mid-cpu/mid-memory` 长期预测）；Katalyst = 节点 allocatable 超卖比（动态 ratio）+ 整机潮汐（Tidal）独占。两者 QoS 分级不同（Koordinator LSE/LSR/LS/BE/SYSTEM；Katalyst dedicated/shared/reclaimed/system_cores）。
7. **DRF 是公平调度的理论锚**（NSDI'11，Ghodsi et al.，无 arXiv，[B] 标 USENIX 原始出处）；Kueue Fair Sharing 文档直接用 Dominant Resource Share (DRS) 并给出「两 workload 不会互相抢占」证明——理论↔实现的天然教学链。

---

## 1. 版本锚点（repo@version，GitHub API releases/latest + commits/HEAD，2026-11-29 核实）

| repo | latest release tag | release published | HEAD commit (main) | HEAD date |
| --- | --- | --- | --- | --- |
| volcano-sh/volcano | **v1.16.1** | 2026-11-26 | 2006640ed8 | 2026-11-23 |
| kubernetes-sigs/kueue | **v0.20.8** | 2026-11-26 | dc38cc2427 | 2026-11-28 |
| koordinator-sh/koordinator | **v1.8.0** | 2026-04-16 | 1e65d0173a | 2026-11-23 |
| kubewharf/katalyst-core | **v0.5.52** | 2026-09-02 | 9475d06f71 | 2026-11-24 |

- API 调用：`https://api.github.com/repos/<owner>/<repo>/releases/latest` 与 `/commits/HEAD`，均 HTTP 200。
- K8S 当前版本（kubernetes.io/releases，200）：**1.37.2**（2026-10-13），支持分支 1.37/1.36/1.35。
- 源码 tarball 锚（codeload，当日下载解压核实）：katalyst-core v0.5.52、koordinator v1.8.0、**volcano v1.16.1** 均已解压（.release-version=v1.16.1）。
- 网络 note：raw.githubusercontent.com / github.com / jsDelivr 本环境被挡（000）；GitHub core API 触发限流（60/h，reset epoch 1795935046）；codeload tarball 可达但慢；research.google 被挡（000），Borg/Omega/Protean PDF 走 static.googleusercontent.com / storage.googleapis.com 镜像（200）；ACM dl.acm.org 403；arXiv export API 用 https（http 301）。

---

## 2. Volcano（volcano-sh/volcano @ v1.16.1）

官方 docs 站已重构：旧 `/en/docs/` 301 → `https://volcano.sh/docs/home/introduction/`。导航以 `/docs/Home/Architecture`、`/docs/Scheduler/Overview`、`/docs/Concepts/Queue`、`/docs/KeyFeatures/*` 为主。

### 2.1 架构（[C] /docs/home/architecture/，200）
四组件：**scheduler / controllermanager / admission / vcctl**。
- Scheduler：基于 actions + plugins 的会话式调度（区别于 kube-scheduler 的逐 Pod framework）。
- ControllerManager：管理 CRD 生命周期（Queue CM / PodGroup CM / VCJob CM）。
- Admission：CRD API 校验（webhook）。
- vcctl：命令行客户端。

### 2.2 调度循环：actions vs plugins（[C] /docs/scheduler/overview/，200）
**Actions（每会话按配置顺序执行）**：`enqueue → allocate → preempt → reclaim → backfill`。
- enqueue：过滤满足条件的 job 入待调度队列（pending→inqueue）。
- allocate：预测+优化选节点。
- preempt：**同队列内**高优抢占低优。
- reclaim：**跨队列**按 queue weight 回收超出 deserved 的资源。
- backfill：回填 pending 任务最大化利用。
- 默认配置 `actions: "enqueue, allocate, backfill"`；preempt/reclaim 需显式加入。
- 重要约束（/docs/keyfeatures/queueresourcemanagement/）：**enqueue 与 reclaim/preempt 冲突**——enqueue 拒绝 podgroup 入队则 controller 不建 pending pod，reclaim/preempt 不执行。

**Plugins（提供 action 算法细节，tiers 分层）**：文档列出 gang / conformance / DRF / nodeorder / predicates / priority；配置示例另含 proportion / binpack；v1.16 博客新增 fairshare / group-topology-affinity / capacity / network-topology-aware / usage / NodeGroup / numatopology。
- gang：检查 queue 已分配资源能否满足 task 运行 **minavailable** 个 pod（含 Binding/Bound/Running/Allocated/Succeed/Pipelined 视为 Ready），不足则 evict/回收。
- conformance：kube-system namespace 任务不被抢占。
- DRF：资源占用少者优先（多维公平）。
- priority：job 比 `job.spec.priorityClassName`；task 比 priorityClassName→createTime→id。
- ⚠️ 任务清单中「allocate/backfill/preempt/reclaim/share plugins」措辞需纠正：allocate/backfill/preempt/reclaim 是 **actions**，非 plugins；无名为「share」的 plugin（公平由 drf/proportion/capacity/fairshare 承担）。
- **完整 plugin 目录**（repo pkg/scheduler/plugins/ @v1.16.1 核实，27 个）：binpack / capacity / cdp / conformance / deviceshare / drf / extender / fairshare / gang / group-topology-affinity / network-topology-aware / nodegroup / nodeorder / numaaware / overcommit / pdb / predicates / priority / proportion / rescheduling / resource-strategy-fit / resourcequota / sla / task-topology / tdm / usage（+ defaults/factory/util 脚手架）。

### 2.3 PodGroup 与 gang（[C] 文档 + repo types.go @v1.16.1 核实）
- Job（`batch.volcano.sh/v1alpha1`）用 `spec.minAvailable` 声明 gang 最小成员（示例见 NetworkTopologyAware 页 `minAvailable: 3`）。
- PodGroup CRD（`scheduling.volcano.sh/v1beta1`）字段（repo staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go L174-231 @v1.16.1 逐字核实）：
  - `minMember`（int32）：运行 pod group 的最小成员/任务数，资源不足则一个都不启动（all-or-nothing）。
  - `minTaskMember`（map[string]int32）：每 task 最小 pod 数；**SubGroupPolicy 覆盖其全部能力并推荐替代**。
  - `queue`（string，默认 `default`，pattern 允许 `namespace/` 前缀对接 NamespaceQueue）；queue 不存在则不调度。
  - `priorityClassName`（string，system-node-critical/system-cluster-critical 特殊关键字）。
  - `minResources`（*v1.ResourceList）：gang 最小资源量。
  - `networkTopology`（*NetworkTopologySpec，配合 HyperNode）；`subGroupPolicy`（[]SubGroupPolicySpec，二级分组 gang+拓扑亲和，subGroupSize 默认 1）；`topologyAffinity`（*TopologyAffinitySpec，组间拓扑亲和/反亲和）。
- 多级 gang（SubGroup/SubGroupPolicy）自 **v1.14**；Grove/KubeRay 已集成（v1.16 博客明确「multi-level gang since v1.14，非 v1.16 独有」）。

### 2.4 Queue / capacity 调度（[C] /docs/concepts/queue/ + /docs/keyfeatures/queueresourcemanagement/，200）
- Queue = PodGroup 集合，FIFO，资源划分单位。三级资源：**guarantee ≤ deserved ≤ capability**。
  - guarantee：预留，他队不可用。
  - deserved：期望量，超出可被他队 reclaim；capacity plugin 专用字段。
  - capability：硬上限；未设则 = realCapability（集群总量 − 他队 guarantee 之和）。
  - weight：proportion plugin 专用，软约束；reclaimable 默认 true；priority；parent（层级队列，root queue）。
- **capacity plugin**：显式配 deserved；**proportion plugin**：`deserved = (weight/total_weight) × total_resource`，自动随集群伸缩重算。两者**互斥**。版本史（GitHub release notes v1.10.0 核实）：**v1.9 引入弹性队列容量调度（deserved）；v1.10.0 起 capacity 为默认队列管理插件**，并扩展按 GPU 型号（A100/T4）上报配额；升级 v1.10.0 须为 queue 设 deserved。
- capacity 设计动机（repo docs/design/capacity-scheduling.md @v1.16.1）：从 proportion 解耦，支持**按资源类型标量**配 deserved（而非 weight 百分比）——异构集群如 A100 在 ORG1:ORG2 = 1:3 但 V100 = 1:1；capability/guarantee/deserved 三字段；层级弹性管理初版 Out of Scope（后由 hierarchical-queue-on-capacity-plugin 补）。
- proportion 动态调整：若计算 deserved > 队列待调度 PodGroup 总请求，则取请求量（避免过预留）。
- 层级队列：子队 deserved 之和 = 父队 deserved；子 capability ≤ 父 capability。
- **NamespaceQueue（v1.16 新增）**：命名空间级队列，`spec.allowedNamespaces` 授权挂到 cluster Queue（`parent: cluster/<name>`），租户自管层级；初始仅 hierarchical capacity 支持，不可与 proportion 同用。
- **fairshare 插件（v1.16）**：按 namespace 累计 resource-seconds，指数衰减半衰期默认 240min；影响 pending 排序/enqueue gate，**不抢占运行中 job**；补 DRF 当前公平之不足（Slurm 启发）。

### 2.5 网络拓扑感知（[C] /docs/keyfeatures/networktopologyaware/，200）
- 版本史（GitHub release notes v1.12.0 核实）：**v1.11 preview 引入，v1.12 Alpha**（HyperNode CRD + UFM/IB 自动发现）。
- **HyperNode CRD**（`topology.volcano.sh/v1alpha1`）：树形性能域，`spec.tier`（越低通信越快）+ `spec.members`（type Node/HyperNode，selector exactMatch/regexMatch/labelMatch；regex/label 仅叶节点）。
- Job/PodGroup `spec.networkTopology`：`mode: hard|soft` + `highestTierAllowed`（hard 专用）。hard=必须同 HyperNode（否则 Pending）；soft=尽力。
- 插件 `network-topology-aware`：tier 越低分越高；同 tier 已调度 pod 多者优先。
- 自动发现：UFM（IB）/ RoCE（标注 currently not supported）/ node label（Ascend A2/A3 示例）；HyperNode controller v1.16 可独立部署供他调度器复用。
- **PodGroup 拓扑反亲和（v1.16，group-topology-affinity 插件）**：required/preferred 把不同实例分散到不同 HyperNode 域（推理副本故障域分散），与 networkTopology 组合。
- 边界：此为**平台侧拓扑感知放置**；网络物理层级/带宽账归 gpu P10。

### 2.6 GPU 共享 / 统一调度 / 混部（[C]）
- GPUVirtualization（/docs/keyfeatures/gpuvirtualization/，200）：两模式 **HAMI-core（vCUDA 软件切片，CUDA API hijacking）+ Dynamic MIG（硬件切片）**；volcano-vgpu-device-plugin；扩展资源 `volcano.sh/vgpu-memory`、`volcano.sh/vgpu-number`；节点级模式可异构。→ device plugin/vGPU 调度归 cluster；MIG 硬件机制归 gpu 11.1。
- UnifiedScheduling（/docs/keyfeatures/unifiedscheduling/，200）：predicates≈PreFilter/Filter，nodeorder≈Score；支持 DRA（`predicate.DynamicResourceAllocationEnable`，需 containerd CDI + apiserver resource.k8s.io/v1beta1）；PredicateWithCache 节点过滤缓存；nodeorder 并行打分。
- Introduction 列在线离线混部（动态超卖/CPU burst/隔离）、多集群（volcano-global）、descheduler。
- v1.16 其他：usage 插件负载感知（shadow load cache，estimator request_ratio 0.7/be_cpu 250m）、NodeGroup nodegroup-resource-limits、Numatopology spec.podAllocations、DRA scoring、K8S 1.36 支持。

---

## 3. Kueue（kubernetes-sigs/kueue @ v0.20.8）

官方 docs `https://kueue.sigs.k8s.io/docs/`（200）。API 统一 **`kueue.x-k8s.io/v1beta2`**。版本史（CHANGELOG-0.15/0.16.md @main 逐字核实，#7304）：**v0.15 expose v1beta2 供 CRD serving**（v1beta1 仍 storage）→ **v0.16 v1beta2 转 storage**（TopologyAssignment 内部表示优化，TAS 最大 workload 规模 ~20k→~60k 节点）→ **v0.17 停 v1beta1**。安装推荐 K8S **1.34+**（DRA 集成需 1.34+，DRA API v1）；manifests `releases/download/v0.20.8/manifests.yaml`。

### 3.1 核心对象（[C]）
- **Workload**（/docs/concepts/workload/）：admission 单位，`spec.podSets[]`（count+name+template），quota = Σ(podSet requests × count)；`spec.active`、`queueName`、priority；Dynamic Reclaim（`status.reclaimablePods`）；maximumExecutionTimeSeconds；指数 backoff requeue。
- **LocalQueue**（/docs/concepts/local_queue/）：namespaced，指向一个 ClusterQueue；用户提交入口。
- **ClusterQueue**（/docs/concepts/cluster_queue/）：cluster-scoped 资源池；`resourceGroups[]`（coveredResources + flavors）；每 flavor/resource 配 **nominalQuota / borrowingLimit / lendingLimit**；namespaceSelector；queueingStrategy。
- **ResourceFlavor**（/docs/concepts/resource_flavor/）：nodeLabels/nodeTaints/tolerations 映射节点子集（spot/on-demand、GPU 型号）；admission 时注入 nodeSelector+tolerations；空 flavor=同构集群；topologyName 关联 TAS。
- **Cohort**（/docs/concepts/cohort/，独立 CRD）：ClusterQueue 借配额组；**层级 CohortTree**（parentName）；cohort 级 nominalQuota = 额外共享池；fairSharing.weight。

### 3.2 借用/归还语义（[C] cluster_queue）
- 借用三条件：fit 本队 unused nominalQuota；或 fit cohort unused 之和 且 ≤ unused nominalQuota + borrowingLimit。
- borrowingLimit 空 = 可借 cohort 全部 nominal 之和；**lendingLimit**（stable since v0.17）限制本队借出量。
- queueingStrategy：**StrictFIFO**（旧 workload 阻塞新）/ **BestEffortFIFO**（默认，不阻塞能 fit 的新 workload）；均先 priority 后 creationTimestamp。
- flavorFungibility：whenCanBorrow/whenCanPreempt（MayStopSearch/TryNextFlavor）+ preference（BorrowingOverPreemption 默认 / PreemptionOverBorrowing）。
- StopPolicy：Hold / HoldAndDrain / None。

### 3.3 抢占（[C] /docs/concepts/preemption/）
三算法：
- **Classic Preemption**：同队低优；或 cohort 内超 nominal 的队。候选排序：借用队→最低 priority→最近 admitted。目标最小化（反向贪心移除）。
- **Fair Sharing**（stable since v0.7）：按 **Dominant Resource Share (DRS)** 加权（`spec.fairSharing.weight`，`status.fairSharing.weightedShare`）；preemptionStrategies = LessThanOrEqualToFinalShare / LessThanInitialShare（仅支持特定组合）；层级 cohort 用 AlmostLCA 比较。**文档附「两 workload 不会互相抢占」证明**（DRS_A_admitted < DRS_B_admitted 矛盾）——DRF 理论直接落地。
- **Configurable Preemptions**（alpha v0.20，PreemptionConfig CRD）：自定义触发（如 TAS 拓扑不足）+候选选择。
- ClusterQueue preemption 字段：reclaimWithinCohort（Never/LowerPriority/Any）、borrowWithinCohort（policy+maxPriorityThreshold，仅 Classic）、withinClusterQueue（Never/LowerPriority/LowerOrNewerEqualPriority）。

### 3.4 All-or-nothing / gang（[C] /docs/concepts/all_or_nothing/）
Kueue 用**多机制互补**近似 gang（非单一 gang 插件）：
1. **配额 admission**（第一道）：默认所有 podSet 配额一次性预留才 unsuspend（Partial Admission 显式开启才允许缩容）。
2. **TAS 放置校验**：admission 前校验物理节点/拓扑域可容纳（否则 8-GPU Pod 跨两 4-GPU 节点会卡死在 kube-scheduler 层——文档明确此 fragmentation 陷阱）。
3. **waitForPodsReady**：超时驱逐+backoff requeue；blockAdmission（逐个 admit 防死锁）、recoveryTimeout、unscheduledTimeout。
4. **ProvisioningRequest**：autoscaler 容量校验（check-capacity / best-effort-atomic-scale-up）。
→ 教学要点：Kueue gang = 配额+放置+超时+容量四层，与 Volcano gang 插件（单会话 minMember）路径不同。

### 3.5 TAS（[C] /docs/concepts/topology_aware_scheduling/ + /docs/concepts/topology/）
- **状态：beta since v0.14，默认开启，截至 v0.20.8 未 GA**（installation feature-gate 表：alpha 0.9→beta 0.14）。
- 节点 label 层级模型；**Topology CRD**（`spec.levels[]` nodeLabel，1-16 级，hostname 仅最低级）；ResourceFlavor.spec.topologyName 引用。
- 容量计算：ready+schedulable 节点 allocatable − 已 admit TAS workload − 非 TAS pod。
- PodTemplate 注解：podset-preferred-topology / podset-required-topology / podset-unconstrained-topology / podset-group-name / podset-slice-required-topology+slice-size / podset-slice-required-topology-constraints（多层 ≤3，TASMultiLayerTopology beta v0.19）/ podset-topology-spreading（alpha v0.20，推理副本跨故障域分散）。
- 热替换：TASFailedNodeReplacement（beta v0.14）/ ReplaceNodeOnPodTermination（beta v0.14）/ FailFast（beta v0.14）/ ReplaceNodeOnNodeTaints（beta v0.17）/ SkipReassignmentForPodOwnedWorkloads（beta v0.19）。
- Balanced placement（alpha v0.15）：(10,10) 域放 12 pod → (6,6) 而非 (10,2)，利 all-to-all。
- DRA 设备可行性（KueueDRADeviceFeasibility，alpha v0.20）。
- 代价：内存↑、调度延迟↑。

### 3.6 MultiKueue（[C] /docs/concepts/multikueue/）
- **beta since v0.9，默认开启，未 GA**。manager + worker 集群；manager 配额≈worker 总配额。
- 流程：QuotaReservation→dispatcher 建远程 Workload→某 worker admit→删其余+建 Job（prebuilt-workload-name 标签）→状态同步→Finished 清理。
- Dispatcher（since v0.13）：AllAtOnce（默认）/ Incremental（批次默认 3，5min 轮询，MultiKueueIncrementalDispatcherRespectConfigOrder beta v0.19）/ External。
- 支持 Job/JobSet/Kubeflow/KubeRay/MPIJob/AppWrapper/Pod/StatefulSet/LWS/Deployment。
- 限制：manager 不能兼作自身 worker；StatefulSet/LWS 状态可见性受限。

### 3.7 其他（[C]）
- WorkloadPriorityClass（独立于 Pod priority，label `kueue.x-k8s.io/priority-class`）。
- Elastic Workloads / Workload Slices（beta v0.18，ElasticJobsViaWorkloadSlices）：动态扩缩不重排队；仅 batch/Job + RayJob/RayCluster/RayService；**不支持 TAS**。
- AdmissionFairSharing（beta v0.15）：按 LocalQueue 历史用量排序。
- DRA 集成（beta v0.18/v0.19，alpha v0.20 扩展）。
- feature-gate-removed 页（/docs/reference/components-tools/feature-gate-removed/）给历史 graduating 表（LendingLimit GA 0.17、HierarchicalCohorts GA 0.17、MultiplePreemptions GA 0.10 等）。

---

## 4. K8S 原生调度机制（kubernetes.io，当前 1.37.2）

### 4.1 PriorityClass / Preemption（[C] /docs/concepts/scheduling-eviction/pod-priority-preemption/，200）
- PodPriority/Preemption **stable since v1.14**。
- PriorityClass：非命名空间，32-bit int ∈ [-2147483648, 1000000000]；system-cluster-critical=2000000000、system-node-critical=2000001000（v1.37 值）；globalDefault（唯一）；preemptionPolicy: Never（**stable since v1.24**，排队优先但不抢占）。
- 抢占流程：pending Pod P 找不到节点→找移除低优 Pod 后可调度的节点→evict（graceful termination 默认 30s）→`status.nominatedNodeName`（不保证最终落该节点）。
- 限制：PDB **best-effort**（可违反）；inter-pod affinity 指向低优 Pod 则不抢占；**无跨节点抢占**；priority 与 QoS 正交；kubelet node-pressure eviction 用 priority 排序（usage≤request 不驱逐）。
- ResourceQuota PriorityClass scope（/docs/concepts/policy/resource-quotas/，200）限制高优 Pod 创建（多租户防滥用）。
- **v1.37 新增**：in-place resize 抢占（alpha，InPlacePodVerticalScalingSchedulerPreemption，节点级 disableResizePreemption）。

### 4.2 原生 PodGroup / Workload API（[C]，重大发现）
- /docs/concepts/scheduling-eviction/podgroup-scheduling/（200）：**beta since v1.37，GenericWorkload gate 默认关**，依赖 `scheduling.k8s.io/v1beta1`。
- PodGroup 调度循环：整组快照→找可行放置→**原子决策**（满足 minCount 才 bind，否则整组 unschedulable + PodGroupPostFilter 触发 workload-aware preemption）。
- /docs/concepts/workloads/podgroup-api/（200）：Workload（策略模板 PodGroupTemplate）→PodGroup（运行时实例）→Pod `spec.schedulingGroup.podGroupName`；`spec.schedulingPolicy.gang.minCount`；Job controller 是唯一内置遵循此模式的控制器；DRA resourceClaims for PodGroup（DRAWorkloadResourceClaims beta v1.37）。
- /docs/concepts/scheduling-eviction/gang-scheduling/（200）：GangScheduling 插件 PreEnqueue 持 Pod 至 quorum（PodGroup 存在 + 创建数≥minCount）；PlacementFeasible 扩展点；**CompositePodGroup 层级 gang**（alpha v1.37，minGroupCount，hierarchical quorum 自底向上）。
- /docs/concepts/scheduling-eviction/topology-aware-scheduling/（200）：**TopologyAwareWorkloadScheduling alpha v1.36**；放置算法三阶段（PlacementGenerate→Pod 级 filter/feasibility→PlacementScore）；TopologyPlacement/NodeResourcesFit(MostAllocated)/PodGroupPodsCount 插件；多级拓扑（CompositePodGroup，alpha v1.37）。
- /docs/concepts/scheduling-eviction/workload-aware-preemption/（200）：PodGroup 可作抢占发起者/受害者。
→ 章节须设「原生 vs 批调度器」对照节：原生 gang beta/默认关、无配额/队列/公平/多集群；Volcano/Kueue 仍提供完整批能力。

### 4.3 DRA（[C] /docs/concepts/resource-management/dynamic-resource-allocation/，200，旧 scheduling-eviction 路径 301）
- **DynamicResourceAllocation stable since v1.35**（首现 v1.30，gate 锁定不可关）。→ device plugin 章须讲 DRA 已 GA（ResourceClaim/DeviceClass），与 Volcano/Kueue DRA 集成衔接。

---

## 5. Koordinator（koordinator-sh/koordinator @ v1.8.0）

官方 docs `https://koordinator.sh/docs/`（/docs/ 根 404，但 /docs/architecture/overview 等子页 200；sitemap.xml 200 列全量）。当前 docs 标 Version v1.8；/docs/next 为 v1.9 未发布。**CNCF Sandbox**（v1.5 博客，vote cncf/sandbox#51）。

### 5.1 架构（[C] /docs/architecture/overview，200）
两控制面 + 一 DaemonSet + 节点 proxy：
- **Koord-Scheduler**（Deployment）：QoS 感知/负载感知调度、资源超卖、细粒度 CPU 编排、差异化 SLO（cfs/LLC/mem bw/net bw/blkio）、job 调度（elastic quota/gang/异构）、Reservation CRD。基于 scheduler-framework（非替换 kube-scheduler）。
- **Koord-Descheduler**（Deployment）：框架 + 负载感知重调度。
- **Koord-Manager**（Deployment，主备）：Colocation Profile（webhook 注入）、SLO Controller（超卖模型/水位/抑制动态调整）、Recommender（coming soon，直方图预测/VPA）。
- **Koordlet**（DaemonSet）：Resource Profiling（reclaim）、Resource Isolation、Interference Detection（CPU 调度/内存分配延迟/网络/磁盘 IO/PSI）、QoS Manager（水位+抑制仲裁）、Resource Tuning。
- **Koord-RuntimeProxy**（systemd）：拦截 CRI 请求按 priority 设 cgroup/新隔离策略。

### 5.2 资源模型与优先级/QoS（[C]）
- Resource Model（/docs/architecture/resource-model）：四线 limit/usage/short-term reservation/long-term reservation；reclaim = limit − reservation；短期→batch，长期→mid。
- Priority（/docs/architecture/priority）：**koord-prod [9000,9999] / koord-mid [7000,7999] / koord-batch [5000,5999] / koord-free [3000,3999]**；细粒度 `koordinator.sh/priority` label。
- QoS（/docs/architecture/qos）：**SYSTEM / LSE / LSR / LS / BE**；映射 K8S QoS：LSE/LSR→Guaranteed，LS→Guaranteed/Burstable，BE→BestEffort。
- 扩展资源（repo apis/extension/resource.go L26-31 @v1.8.0 核实）：`kubernetes.io/batch-cpu`（milli-core）/`batch-memory`/`mid-cpu`/`mid-memory`；旧前缀 koordinator.sh/batch-cpu 已 deprecated（deprecated.go）。
- Colocation Profile（/docs/user-manuals/colocation-profile）：ClusterColocationProfile CRD（config.koordinator.sh/v1alpha1）webhook 注入 qosClass/priorityClassName/schedulerName，把 cpu/memory 转 batch-cpu/batch-memory（示例 1 core→"1000"）。

### 5.3 超卖与 reclaim（[C]）
- SLO Config（/docs/user-manuals/slo-config）：ConfigMap `slo-controller-config`（colocation-config / resource-threshold-config / resource-qos-config / cpu-burst-config / system-config）；NodeSLO CRD（slo.koordinator.sh/v1alpha1）。
  - colocation-config：cpuReclaimThresholdPercent 60 / memoryReclaimThresholdPercent 65 / memoryCalculatePolicy usage|request / degradeTimeMinutes 15。
  - resource-threshold-config：cpuSuppressThresholdPercent 65（policy cpuset|cfsQuota）/ memoryEvictThresholdPercent 70（lower=threshold−2）/ cpuEvictBESatisfactionLower 60/Upper 90。
- Node Prediction 设计（/docs/designs/node-prediction）：**N-sigma 峰值预测** Peak_v1=mean+N·stdev（节点级），Peak_v2=max(v1, Σ pod 级)；Mid Allocatable=min(Reclaimable[Mid], NodeAllocatable×thresholdRatio)，Reclaimable[Mid]=max(0, reclaimRatio×Allocated[Prod]−Peak[Prod])；NodeMetric CRD；引 Google EuroSys'21（Take it to the Limit）+ Resource Central SOSP'17。
- CPU Suppress（/docs/user-manuals/cpu-suppress）：节点 CPU 超阈值动态缩 BE cpuset.cpus（默认 65%）。
- Memory QoS（/docs/user-manuals/memory-qos）：memcg memory.min/low/high/wmark_high/wmark_min_adj；wmarkRatio 默认 95，wmarkMinAdj LS/LSR −25 / BE +50；memory.high 公式 v1.3.0 PR#1455 改（随 K8S 1.27）；CgroupReconcile gate；**官方 redis+stress 实测：延迟 51.32→47.25ms（−7.9%），吞吐 149.0→161.9MB/s（+8.7%）**（8vCPU/32GB ECS，K8S 1.20）。
- Memory Evict（/docs/user-manuals/memory-evict）：BEMemoryEvict/MemoryEvict/MemoryAllocatableEvict gate（默认关）；秒级检测，按 priority 升序+usage 降序驱逐至安全水位。
- CPU Burst（/docs/user-manuals/cpu-burst）：cpuBurstPercent 默认 1000（limit 1→10），cfsQuotaBurstPercent 300，sharePoolThresholdPercent 50。

### 5.4 干扰检测与隔离（[C]）
- Performance Collector（/docs/user-manuals/performance-collector）：**CPI（Cycles Per Instruction，perf PMU）+ PSI（Pressure Stall Information，Anolis OS）**；默认关；**官方开销披露**：koordlet RSS 341→366MiB、CPU 0.5→0.6 core；节点 sys 0.94→0.96%、user 24.51→25.19%（ACK ecs.ebmg6.26xlarge 104vCPU/384GiB，K8S 1.24.6-aliyun.1，100 nginx+50 system pod）。
- CPU QoS（/docs/user-manuals/cpu-qos）：**Group Identity**（Alibaba Cloud Linux 2/Anolis，groupIdentity LSR/LS=2、BE=−1，范围[−1,2]）+ Core Scheduling（防 SCA 侧信道）。
- **LLC/MBW 隔离（RDT/resctrl）**：slo-config resource-qos-config.resctrlQOS（catRangeStartPercent/catRangeEndPercent/mbaPercent）；LSR/LS catRange 0-100，**BE catRangeEndPercent 30**（限 30% LLC way），mbaPercent 100。Koordinator 1.0 博客有「Isolation Between L3 Cache and MBA」专节。⚠️ 旧 user-manuals/l3-cache-and-mba-isolation 页 404（内容并入 slo-config/cpu-qos）。
- Fine-grained CPU Orchestration（/docs/user-manuals/fine-grained-cpu-orchestration）：NodeNUMAResource 插件，defaultCPUBindPolicy FullPCPUs（或 SpreadByPCPUs），NUMA 局部性+CPU 独占（≥v0.6.0）。
- Koordlet 设计（/docs/designs/koordlet-overview）：Metrics Advisor（干扰检测）/Storage/States Informer/QoS Manager（插件仲裁）/Metrics Reporter/Runtime Hooks（CRI proxy，LLC 隔离注入 Pod 生命周期）。

### 5.5 job 调度（[C]）
- Gang（/docs/user-manuals/gang-scheduling）：PodGroup CRD（**scheduling.sigs.k8s.io/v1alpha1**，社区 sig API，minMember/scheduleTimeoutSeconds）或注解（gang.scheduling.koordinator.sh/name+min-available）；**Strict（默认，失败回滚）/NonStrict（增量累积）**；**两级 gang**（groups 注解捆绑多 gang，全满足才 bind）；Coscheduling 插件。
- Hierarchical Elastic Quota（/docs/user-manuals/capacity-scheduling + /docs/designs/multi-hierarchy-elastic-quota-management）：ElasticQuota CRD（scheduling.sigs.k8s.io/v1alpha1，min/max，parent/is-parent label，MultiQuotaTree gate）；min=保证/max=上限/runtime=实际；借用/归还+公平。
- Network Topology Aware（/docs/user-manuals/network-topology-aware-scheduling，≥v1.7.0）：**ClusterNetworkTopology CRD**（scheduling.koordinator.sh/v1alpha1，ClusterTopologyLayer→SpineLayer→BlockLayer→NodeTopologyLayer）；节点 label network.topology.nvidia.com/spine|block（NVIDIA topograph）；PodGroup 注解 network-topology-spec gatherStrategy（**MustGather/PreferGather**）+Binpack；拓扑感知抢占（nominatedNode）。
- GPU & RDMA Joint Allocation（/docs/user-manuals/gpu-and-rdma-joint-allocation，v1.5.0+，v1.6.0 端到端）：Device CR→koord-manager 同步 node.status.allocatable→scheduler 按 PCIe 拓扑同 switch 分配 GPU+RDMA→Multus-CNI+SRIOV-CNI+PodResources Proxy+NRI。→ 平台侧设备拓扑分配（gpu 9.2 GDR 的平台对应）。

---

## 6. Katalyst（kubewharf/katalyst-core @ v0.5.52，ByteDance）

官方 docs **https://gokatalyst.io**（kubewharf.io/katalyst 404；kubewharf.io 根 200 列 Katalyst/KubeAdmiral/Gödel 等）。repo tarball v0.5.52 已解压核实 docs/concepts.md、docs/tutorial/colocation.md。

### 6.1 架构（[C] gokatalyst.io/docs/overview/architecture/ + repo docs/concepts.md）
- 中心侧（Deployment）：Katalyst Controllers/Webhooks（service profiling/弹性推荐/CRD 生命周期/集中驱逐 backstop；webhook 校验 QoS+按画像 mutate requests）、Katalyst Scheduler（scheduler v2 framework，混部+拓扑感知）、Custom Metrics API。
- 节点侧（DaemonSet）：**QRM（QoS Resource Manager，kubelet 扩展框架，KubeWharf enhanced K8S 内，类 Device Manager 的 hint provider，管 cpu/memory 非离散资源，动态周期调整，CRI 下发）**；Katalyst Agent（Eviction Manager/Resource Reporter/SysAdvisor[统计/指标/ML 推荐]/QRM Plugin）；**Malachite**（out-of-tree 统一指标，node/numa/pod/container 级）。
- **依赖 KubeWharf enhanced Kubernetes**（QRM 在其中）——与 Koordinator「不替换 kube-scheduler/兼容原生」路线的关键差异。

### 6.2 QoS 模型（[C] repo docs/concepts.md + gokatalyst core-concepts）
以 **CPU 为主导资源**命名四级：**dedicated_cores（独占绑核，Guaranteed）/ shared_cores（共享池，Guaranteed/Burstable）/ reclaimed_cores（超卖回收，BestEffort，可被抑制/驱逐）/ system_cores（系统预留，Burstable）**。
- Pool：shared_cores 共享 cpuset/mem limit；enhancement：**numa_binding（仅 dedicated）/ cpuset_pool（仅 shared）**。
- KCC（KatalystCustomConfig）动态配置。
- CNR/KCNR CRD 报节点资源；reclaimed 扩展资源 `katalyst.kubewharf.io/reclaimed_millicpu`、`reclaimed_memory`。

### 6.3 超卖（[C] gokatalyst dynamic-overcommitment + repo tutorial）
- 静态超卖比 vs **动态超卖**（≥v0.5.0）：NodeOvercommitConfig CRD（overcommit.katalyst.kubewharf.io/v1alpha1，resourceOvercommitRatio cpu/memory 如 2.5）；实时按负载调 ratio（target load 0.6，estimated cpuload 0.4/memload 0.6，sync 10s）；KCNR 注解 cpu_overcommit_ratio；**直接放大 node allocatable**（区别于 Koordinator 独立扩展资源）。
- reclaim 公式（repo tutorial）：空闲 `reclaimed = total − reserve`；随负载波动（示例 44k→42k→40k millicpu）。
- **Tidal Colocation（潮汐，≥v0.4.0）**：TideNodePool CRD（tide.katalyst.kubewharf.io/v1alpha1）；节点分 online/offline 池，**整机粒度独占**（一节点同一时刻只跑 online 或 offline，非单机混部）；HPA/CronHPA 夜间释放→offline；reserve offline 25%/online 10% 示例。低运维成本路线。

### 6.4 与 Koordinator 差异（教学对照）
| 维度 | Koordinator | Katalyst |
| --- | --- | --- |
| QoS 分级 | LSE/LSR/LS/BE/SYSTEM | dedicated/shared/reclaimed/system_cores（CPU 主导） |
| 超卖资源 | 独立扩展资源 batch/mid-cpu/memory | 放大 node allocatable（动态 ratio）+ reclaimed 扩展资源 |
| kubelet | 兼容原生 + RuntimeProxy/NRI | QRM 扩展（需 KubeWharf enhanced K8S） |
| 混部粒度 | 单机混部 + 干扰检测抑制 | 单机混部 + **整机潮汐独占** |
| 隔离 | Group Identity/RDT/resctrl/PSI/CPI | cgroup/RDT/iocost/tc |
| 调度 | scheduler-framework 插件 | scheduler v2 framework |
| 出身 | Alibaba（CNCF Sandbox） | ByteDance（KubeWharf） |

---

## 7. DRF 与调度理论背景

### 7.1 DRF（[B] 经典无 arXiv，标原始出处）
- **Ghodsi, Zaharia, Hindman, Konwinski, Shenker, Stoica（UC Berkeley）. "Dominant Resource Fairness: Fair Allocation of Multiple Resource Types." NSDI 2011（8th USENIX NSDI，Boston，2011-03）.**
- USENIX landing 200：https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types
- PDF 200（634KB）：https://www.usenix.org/legacy/event/nsdi11/tech/full_papers/Ghodsi.pdf（/events/ 与 /legacy/events/ 变体均 200）。
- 核心：多资源 max-min 公平推广；**dominant share = 用户各资源份额的最大值**；DRF 最大化最小 dominant share。四性质：**sharing incentive / strategy-proof / envy-free / Pareto efficient**。Mesos 实现。
- worked example（论文 §4，逐字核实）：9 CPUs + 18 GB RAM；A 任务〈1 CPU,4 GB〉（主导内存 2/9），B 任务〈3 CPUs,1 GB〉（主导 CPU 1/3）；DRF → A 3 任务〈3 CPU,12 GB〉、B 2 任务〈6 CPU,2 GB〉，各 dominant share 2/3。
- 教学链：DRF（理论）→ Volcano drf 插件 / Kueue Fair Sharing DRS（实现，§3.3 含无抢占环证明）。

### 7.2 Borg / Omega（背景线索，[B]/[A]）
- **Borg**：Verma et al. "Large-scale cluster management at Google with Borg." EuroSys 2015. research.google landing 被挡（000）；PDF 镜像 200（856KB）：https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/43438.pdf
  - 一手数值（§5-6 逐字核实）：prod/non-prod 分池需 **+20-30% 机器**；**~20% 工作负载跑在 reclaimed 资源**（median cell）；resource reclamation：reservation 初始=limit，300s 后衰减向 usage+safety margin，usage 超则快速上调；prod 用 limit 调度、non-prod 用 reservation；50% 机器跑≥9 任务，P90 机器~25 任务/~4500 线程；LS vs batch appclass。
- **Omega**：Schwarzkopf et al. "Omega: flexible, scalable schedulers for large compute clusters." EuroSys 2013. PDF 镜像 200（4.3MB）：https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/41684.pdf
  - 摘要核实：**shared state + lock-free optimistic concurrency control** 并行调度（对照 monolithic/two-level）。仅作调度架构背景。

---

## 8. 在离线混部利用率账（只收一手）

| 来源（一手） | 等级 | 关键数值（逐字核实） | URL/状态 |
| --- | --- | --- | --- |
| **ByteDance Katalyst 官方博客**（2023-12-06） | [C-blog] | 核心集群整体利用率 **23%→60%**（K8S+Yarn 联合管控混部实践，Katalyst 开源前身）；2016 起统一 K8S；抖音/头条潮汐验证 | https://gokatalyst.io/blog/2023/12/06/katalyst-a-qos-based-resource-management-system-for-workload-colocation-on-kubernetes/ 200 |
| **Alibaba Cluster Data 博客** | [C-blog] | 混部使平均集群资源利用率 **10%→45%**；2015 起在离线混部计划 | https://www.alibabacloud.com/blog/594340 200 |
| **Alibaba Koordinator 1.0 博客**（2022-12-01） | [C-blog] | 混部 CPU 利用率 **>50%**；2016 起研发，2022 三轮架构升级+双11；2021 双11 混部规模**超千万核**、省**>50%** 资源成本；2022-04 开源 | https://www.alibabacloud.com/blog/koordinator-1-0-the-industrys-first-production-available-open-source-co-location-system-for-large-scale-scenarios_599547 200 |
| **Google "Take it to the Limit"（EuroSys'21）** | [A] | peak oracle 理论；生产部署使机器**可用 CPU +10-16%**（vs 不超卖）；Google cluster trace 仿真。⚠️ 系统名 Protean 属 OSDI'20 VM 分配论文，**本文不自称 Protean**（grep 全文无 Protean） | PDF https://storage.googleapis.com/gweb-research2023-media/pubtools/6074.pdf 200；DOI 10.1145/3447786.3456259（ACM 403） |
| **Borg 论文（EuroSys'15）** | [B] | ~20% 工作负载在 reclaimed；分池 +20-30% 机器（§7.2） | static.googleusercontent 43438.pdf 200 |
| **Azure Harvest VM（OSDI'20，Ambati et al.）** | [A] | Harvest VM 随未分配资源伸缩；存活率 SLO 示例 **65% 活过 1 周**；短期预测误差 **<2%**、长期 **<6%**；Hadoop 成本 **−91%**（vs 常规 VM）/ **−47%**（vs spot）；Azure 生产内部负载 | landing https://www.usenix.org/conference/osdi20/presentation/ambati 200；PDF https://files.usenix.org/s3fs-public/cdn/osdi20-paper-ambati.pdf 200 |
| **Alibaba MLaaS（NSDI'22，Weng et al.）** | [A] | 6000+ GPU 两月 trace；实例 SM 中位 **0.042 GPU**；中位用量 1.4 vCPU/0.042 GPU/3.5GiB（vs 请求 6 vCPU/0.5 GPU/29GiB）；8-GPU 机 P90 GPU **82%**/CPU 77%，2-GPU 机 P90 GPU 77%/CPU 42%；~9% 短实例排队>半完成时间；V100 排队中位 113s/P90 13709s | https://www.usenix.org/conference/nsdi22/presentation/weng 200；PDF nsdi22-paper-weng.pdf 200 |
| **Alibaba FGD（ATC'23，Weng et al.）** | [A] | GPU sharing 致碎片，数百 GPU 不可分配；FGD 减未分配 GPU **至多 49%**（≈多利用 290 GPU，6200+ GPU 仿真）；引文献 GPU 利用率 25%-50%（二手范围，慎用） | https://www.usenix.org/conference/atc23/presentation/weng 200；PDF atc23-weng.pdf 200 |
| **Alibaba ASI（OSDI'26，Li/Suyi et al.）** | [A] | **155,410 GPU**/81 部门/6 月 trace；高需求≠高有效利用率（stranded/CPU 不匹配/拓扑约束/headroom）； fractional-GPU 碎片已 negligible（GPU sharing 少用）；IPC  defrag 减 slack 节点 **20.2%**；**SpotGPU（HP/LP 两级+Standby+抢占成本感知）GPU 分配率 68%→93%**；午夜空闲 standby 峰值~10,000 GPU-hours；在线推理 SM 中位 **6%** | https://www.usenix.org/conference/osdi26/presentation/li-suyi 200；PDF osdi26-li-suyi.pdf 200 |
| **C-Koordinator（arXiv 2507.18005，2025-07-24）** | [A] | Alibaba 大规模混部微服务干扰管理；**CPI 作干扰度量**+多维预测；干扰预测准确率 **>90.3%**；P50/P90/P99 RT 改善 **16.7%-36.1%**（vs SOTA）；Song/Xu/.../Yu Ding/Ye/Xu（SIAT+Alibaba） | export.arxiv.org api 200 |
| Alibaba IWQoS'19 trace 论文 | [B] | Guo/Chang/Wang/Ding/Feng/Mao/Bao. "Who Limits the Resource Efficiency of My Datacenter: An Analysis of Alibaba Datacenter Traces." IWQoS 2019. DOI 10.1145/3326285.3329074。**全文 CLOSED（ACM 403，S2 openAccessPdf CLOSED）**，数值未取，仅标出处 | crossref/S2 metadata 200 |
| Alibaba clusterdata README | [C] | trace 谱系：v2017（1300 机/12h，首混部）/v2018（4000 机/8d/DAG）/gpu-v2020/microservices-v2021/AMTrace-v2022/gpu-v2023/gpu-v2025/gpu-v2026（155410 GPU）；**Sigma（在线）+Fuxi（批）协作** | codeload alibaba/clusterdata master tarball 200 |

- ⚠️ SoCC'21 microservices 论文 PDF（cloud.siat.ac.cn/pdca/socc2021-AlibabaTraceAnalysis.pdf）**404 死链**（clusterdata README 所引）；如需引该文须另寻可达源。
- 媒体转述（Medium/InfoQ/researchgate 等）一律不作事实来源。
- ACK 产品化锚：ack-koordinator（原 ack-slo-manager）https://help.aliyun.com/zh/ack/product-overview/ack-koordinator-fka-ack-slo-manager 200（中心侧 Manager 主备+单机侧 agent；无具体利用率数字）。ACK 教程 document_detail/2862790 有 nginx+ffmpeg demo CPU 28%→86%（**演示非生产，慎用**）。

---

## 9. URL 核实状态表（2026-11-29，curl -sL）

### Volcano
| URL | code |
| --- | --- |
| volcano.sh/en/docs/ | 200→301 /docs/home/introduction/ |
| volcano.sh/docs/home/introduction/ | 200 |
| volcano.sh/docs/home/architecture/ | 200 |
| volcano.sh/docs/scheduler/overview/ | 200 |
| volcano.sh/docs/concepts/queue/ | 200 |
| volcano.sh/docs/keyfeatures/queueresourcemanagement/ | 200 |
| volcano.sh/docs/keyfeatures/networktopologyaware/ | 200 |
| volcano.sh/docs/keyfeatures/unifiedscheduling/ | 200 |
| volcano.sh/docs/keyfeatures/gpuvirtualization/ | 200 |
| volcano.sh/blog/volcano-1.16.0-release/ | 200 |
| volcano.sh/（CNCF incubating 句） | 200 |
| api.github.com/repos/volcano-sh/volcano/releases/tags/v1.10.0 / v1.12.0 | 200（capacity/network-topology 版本史） |
| codeload volcano-sh/volcano tar.gz v1.16.1 | 200（解压核 types.go/plugins/CHANGELOG.md） |

### Kueue
| URL | code |
| --- | --- |
| kueue.sigs.k8s.io/docs/concepts/ | 200 |
| .../cluster_queue/ /local_queue/ /resource_flavor/ /cohort/ | 200 |
| .../preemption/ /all_or_nothing/ /workload/ /fair_sharing/ | 200 |
| .../topology_aware_scheduling/ /topology/ /multikueue/ | 200 |
| .../workload_priority_class/ /elastic_workload/ /dynamic_resource_allocation/ | 200 |
| .../admission/ | 200 |
| kueue.sigs.k8s.io/docs/getting-started/installation/ | 200（/docs/installation/ 301→此） |
| .../reference/components-tools/feature-gate-removed/ | 200 |
| kueue.sigs.k8s.io/docs/reference/feature-gates/ | **404**（正确路径 getting-started/installation#feature-gates） |
| kueue.sigs.k8s.io/v0.19/ 与 /v0.20/ docs/concepts/cluster_queue/ | 200（均 v1beta2）；/v0.13-v0.16/ 404（仅留两版） |
| api.github.com/repos/kubernetes-sigs/kueue/contents/CHANGELOG/CHANGELOG-0.15.md / 0.16.md | 200（v1beta2 版本史） |
| codeload koordinator-sh/koordinator v1.8.0 / kubewharf/katalyst-core v0.5.52 | 200（解压核 resource.go / docs） |

### K8S
| URL | code |
| --- | --- |
| kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/ | 200 |
| .../podgroup-scheduling/ /gang-scheduling/ /workload-aware-preemption/ | 200 |
| .../topology-aware-scheduling/（workload TAS） | 200 |
| kubernetes.io/docs/concepts/workloads/podgroup-api/ | 200 |
| kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/ | 200（scheduling-eviction 路径 301） |
| kubernetes.io/docs/concepts/policy/resource-quotas/ | 200 |
| kubernetes.io/releases/ | 200 |

### Koordinator
| URL | code |
| --- | --- |
| koordinator.sh/docs/（根） | **404** |
| koordinator.sh/docs/architecture/overview /resource-model /priority /qos /job | 200 |
| koordinator.sh/docs/user-manuals/colocation-profile /cpu-suppress /memory-qos /slo-config /performance-collector /cpu-qos /cpu-burst /memory-evict /gang-scheduling /capacity-scheduling /fine-grained-cpu-orchestration /network-topology-aware-scheduling /gpu-and-rdma-joint-allocation | 200 |
| koordinator.sh/docs/user-manuals/l3-cache-and-mba-isolation | **404**（并入 slo-config/cpu-qos） |
| koordinator.sh/docs/designs/koordlet-overview /node-prediction /multi-hierarchy-elastic-quota-management | 200 |
| koordinator.sh/sitemap.xml | 200 |
| koordinator.sh/blog/release-v1.5.0（CNCF Sandbox） | 200 |

### Katalyst
| URL | code |
| --- | --- |
| kubewharf.io/katalyst/ | **404** |
| kubewharf.io/（根） | 200 |
| gokatalyst.io/docs/overview/architecture/ /core-concepts/ | 200 |
| gokatalyst.io/docs/user-guide/resource-overcommitment/dynamic-overcommitment/ /tidal-colocation/ | 200 |
| gokatalyst.io/blog/2023/12/06/katalyst-.../ | 200 |
| gokatalyst.io/sitemap.xml | 200 |

### 论文 / 利用率
| URL | code |
| --- | --- |
| usenix.org NSDI'11 DRF landing + Ghodsi.pdf（event/legacy/events 变体） | 200 |
| static.googleusercontent.com Borg 43438.pdf / Omega 41684.pdf | 200 |
| research.google/pubs/...（Borg/Omega/Protean landing） | **000 被挡** |
| storage.googleapis.com/gweb-research2023-media/pubtools/6074.pdf（Take it to the Limit） | 200 |
| usenix.org OSDI'20 ambati landing + files.usenix.org osdi20-paper-ambati.pdf | 200 |
| usenix.org NSDI'22 weng / ATC'23 weng / OSDI'26 li-suyi landing + PDF | 200 |
| dl.acm.org IWQoS'19 / Protean | **403** |
| api.crossref.org / api.semanticscholar.org（IWQoS/Protean 元数据） | 200 |
| export.arxiv.org api 2507.18005（C-Koordinator） | 200（http 301→https） |
| alibabacloud.com/blog/594340 / 599547 | 200 |
| codeload alibaba/clusterdata master | 200 |
| cloud.siat.ac.cn SoCC'21 PDF | **404 死链** |
| help.aliyun.com ack-koordinator overview | 200 |
| raw.githubusercontent.com / github.com / cdn.jsdelivr.net | **000 被挡** |

---

## 10. 章节设计要点（供 spec 大纲取证）

1. **「原生 K8S 调度边界」节**：PriorityClass/Preemption（stable v1.14）+ v1.37 原生 PodGroup/gang（beta 默认关）+ DRA（GA v1.35）。明确「原生缺什么」（配额/队列/公平/多集群/完整 gang 生态）→ 引出 Volcano/Kueue。
2. **「批调度器双雄」对照节**：Volcano（会话式 actions+plugins，gang 插件 minMember，queue/capacity/proportion，CNCF incubating）vs Kueue（admission 控制器，Workload/ClusterQueue/LocalQueue/ResourceFlavor/Cohort，配额+TAS+waitForPodsReady 多层 gang，不替换 kube-scheduler）。两者哲学：Volcano 替代调度循环；Kueue 在 kube-scheduler 之上做 admission gate。
3. **「公平调度理论→实现」链**：DRF（NSDI'11，dominant share，四性质，9CPU/18GB 例）→ Volcano drf 插件 + fairshare（历史衰减）→ Kueue Fair Sharing DRS（含无抢占环证明）。Borg/Omega 作架构背景（monolithic/two-level/shared-state）。
4. **「拓扑感知放置」节**：Volcano HyperNode（tier/hard-soft）vs Kueue TAS（Topology CRD levels/required-preferred/slice/热替换，beta）vs Koordinator ClusterNetworkTopology（Spine/Block/Node，MustGather/PreferGather）vs K8S 原生 TopologyAwareWorkloadScheduling（alpha v1.36）。平台侧放置；物理带宽账指针 gpu P10。GPU+RDMA 同 PCIe switch 联合分配（Koordinator）接 gpu 9.2 GDR。
5. **「在离线混部」节**：资源模型（limit/usage/reservation/reclaim）；Koordinator（batch/mid 扩展资源 + N-sigma 预测 + QoS LSE/LSR/LS/BE + Group Identity/RDT/PSI/CPI + CPU Suppress/Memory QoS/Evict）vs Katalyst（dedicated/shared/reclaimed/system_cores + 动态超卖比 + QRM + 整机潮汐）。利用率账用 §8 一手数字（ByteDance 23→60、Alibaba 10→45/>50、Google +10-16%、ASI 68→93）。
6. **「干扰检测与隔离」节**：CPI/PSI（Koordinator Performance Collector，开销披露）；RDT/resctrl LLC/MBA（BE catRange 30%）；Group Identity（Anolis）；cgroup v2 memcg（memory.min/low/high/wmark）；C-Koordinator（CPI 预测>90.3%）。
7. **「多集群/弹性」节**：Kueue MultiKueue（manager/worker，AllAtOnce/Incremental，beta）；Volcano volcano-global；Kueue Elastic Workloads（Workload Slices，beta v0.18）；K8S 原生 CompositePodGroup 多级 gang。
8. **GPU 共享平台侧**：Volcano HAMI-core/dynamic MIG + volcano-vgpu-device-plugin（device plugin 章）；MIG 硬件机制指针 gpu 11.1，零展开。

---

## 11. 证据等级建议

- **[C] 官方 docs/规格**：Volcano/Kueue/Koordinator/Katalyst/K8S 官方 docs 机制描述（最高权威，机制事实据此）。
- **[C-blog] 企业官方工程博客一手披露**：利用率数字（ByteDance/Alibaba 官方博客）——一手但带宣传语境，须标「企业披露」非独立测量；优先级低于 [C] docs、高于媒体。
- **[A] 同行评审论文**：DRF 除外（无 arXiv 归 [B]）；Borg/EuroSys'15、Take it to the Limit/EuroSys'21、Harvest VM/OSDI'20、MLaaS/NSDI'22、FGD/ATC'23、ASI/OSDI'26、C-Koordinator/arXiv。
- **[B] 经典无 arXiv**：DRF（NSDI'11，标 USENIX 原始出处）；Borg/Omega 若按经典处理亦标 EuroSys 原始出处（PDF 走 Google 镜像，注镜像）。
- **官方实现锚（repo@version）**：扩展资源名/CRD 字段/公式以源码逐字核实（Koordinator resource.go 已核；Volcano types.go/plugins 待核 §12）。
- 数值纪律：P90≠平均（MLaaS 82% 是 P90 非均值）；分配率≠有效利用率（ASI 68→93 是 allocation ratio）；demo 数字（ACK 28→86）非生产；二手范围（FGD 引 25-50%）不作一手。

---

## 12. 不确定项 / 待办（开放问题）

1. ~~Volcano PodGroup CRD 字段~~ **已核实**（tarball v1.16.1，staging/.../scheduling/v1beta1/types.go L174-231）：minMember/minTaskMember/queue/priorityClassName/minResources/networkTopology/subGroupPolicy/topologyAffinity（见 §2.3）。注：无 matchPolicy 字段（任务清单预设误）。
2. ~~Volcano 完整 plugin 目录~~ **已核实**（pkg/scheduler/plugins/ @v1.16.1，27 个，见 §2.2）；「share plugin」不存在，已纠正。
3. ~~Volcano 特性引入版本~~ **已核实**（GitHub release notes v1.10.0/v1.12.0，API 200）：capacity plugin **v1.9 引入 / v1.10.0 默认**；network-topology-aware **v1.11 preview / v1.12 alpha**；multi-level gang **v1.14**（v1.16 博客）。repo CHANGELOG.md 陈旧（仅到 v0.4.2），版本史以 GitHub release notes 为准。
4. ~~Kueue v1beta2 API 引入版本~~ **已核实**（CHANGELOG-0.15/0.16.md，#7304）：v0.15 serving / v0.16 storage / v0.17 停 v1beta1（见 §3）。
5. **Koordinator v1.8.0 是否最新**：release v1.8.0（2026-04-16），docs/next 标 v1.9 未发布；HEAD 2026-11-23 活跃。v1.8 为当前稳定版（已核）。
6. **IWQoS'19 Alibaba trace 论文全文不可达**（ACM 403/S2 CLOSED）：利用率数值未取，仅标 DOI+出处；若章节需该文具体数字须另寻可达一手源（如 ICT CAS 作者页）。
7. **SoCC'21 microservices 论文死链**（cloud.siat.ac.cn 404）：clusterdata README 所引 PDF 失效，需替代源。
8. **Protean 命名**：EuroSys'21「Take it to the Limit」全文不自称 Protean（Protean 是 OSDI'20 VM 分配论文）；章节引用须用准确标题，避免混淆。
9. **K8S 原生 PodGroup 生态成熟度**：beta/默认关，Job controller 唯一内置集成；生产可用性待观察，章节须标 feature gate 状态。
10. **Koordinator l3-cache-and-mba-isolation 独立页 404**：内容并入 slo-config（resctrlQOS）/cpu-qos；引用须用现行页。

---

*报告完。所有 URL 当日核实可达性并记录状态；版本取自 GitHub API/release notes 而非记忆；源码锚标注 repo@version（volcano/koordinator/katalyst tarball 已解压逐字核）。§12.1-4 待办已于 GitHub API 限流解除后全部补全核实；余 §12.5-10 为设计须知的开放项/死链记录。*
