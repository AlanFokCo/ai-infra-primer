# cluster W1 research pass — P1/P2 证据记录（2026-11-29）

任务：cluster 维度 W1（P1 GPU 资源模型 1.1-1.4 + P2 批调度多租户 2.1-2.4，共 8 章）research pass。汇设计期 r1/r2 报告关键锚点 + W1 补核销 P1/P2 章级 ⟨verify⟩（六指定项：DRA resource.k8s.io/v1 四 kinds API 形态 / CDI 四注入策略 / Volcano plugins 全列 / Kueue cohort borrowing/lending API v1beta2 / DRF NSDI'11 出处逐字 / GPU Operator 双轨组件）。

- 主来源：`docs/research/cluster-design-r1-gpu-resource-stack.md`（328 行）/ `cluster-design-r2-scheduling-colocation.md`（435 行），均 2026-11-29 一手核实；spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 P1/P2 大纲 + 附录 verified 锚点汇总。
- **W1 补核日期统一 2026-11-29**：六指定项全部 fresh 一手重核（GitHub API releases/latest + contents API 源码逐字 / 官方 docs curl + 原文提取 / USENIX citation meta + PDF zlib 文本逐字），不凭记忆、不只看报告转述。
- **Ruling（ledger 2026-11-29）**：writer 阶段（T2-T5 并行）**不改 `cluster/references.md`**（避 race）；本 pass 全部锚点已在 W0 种入 102 条，**无需新增条目**，修正/增补 flag 列表留 T7 closeout 回写（§5）。
- 产出：本文件（唯一）。parse-check 只读复核 groups=10 entries=102 ✓（§7）。

## 1. r1/r2 关键锚点汇总（W1 范围）

### 1.1 repo@version（W1 当日 GitHub API releases/latest 重核，除注明外）

| repo | tag | release 发布 | W1 核实通道 | 备注 |
| --- | --- | --- | --- | --- |
| NVIDIA/k8s-device-plugin | **v0.20.2** | 2026-11-17 | API 200 | r1 HEAD c22b0c89（2026-11-25 main）；MIG none/single/mixed、time-slicing×MPS 互斥、CDI 四注入、v0.20.0 packed/distributed+Rubin |
| kubernetes-sigs/dra-driver-nvidia-gpu | **v0.5.1** | 2026-10-12 | API 200 | NVIDIA/k8s-dra-driver 与 k8s-dra-driver-gpu 均 301 改名（r1）；ComputeDomains/全 GPU/静态 MIG GA |
| NVIDIA/gpu-operator | **v26.7.3** | 2026-11-17 | API 200 | 版本系 25.x→26.7.x；GPUCluster/ClusterPolicy 双轨互斥；K8S 1.33-1.37 |
| NVIDIA/nvidia-container-toolkit | **v1.20.2** | 2026-11-17 | API 200 | 与 device-plugin v0.20.2 CHANGELOG 耦合（r1） |
| NVIDIA/dcgm-exporter | **4.9.0** | 2026-11-06 | API 200 | 独立版本系；docs 并入 DCGM 站；field-ID 主键 |
| NVIDIA/DCGM | **v4.7.0** | — | **releases/latest 404（无 GitHub releases）→ codeload tag tarball HEAD 200** | r1 经 tags.atom；W1 github.com tags.atom 被挡（000），codeload HEAD 确认 tag 存在 |
| cncf-tags/container-device-interface | **v1.1.2** | 2026-11-12 | API 200 + codeload tarball 完整（gzip -t OK） | **spec 版本 1.1.0 ≠ repo tag**（SPEC.md L11 逐字，§2.2） |
| volcano-sh/volcano | **v1.16.1** | 2026-11-26 | API 200 | CNCF incubating；HEAD 2006640ed8（r2）；**26 注册 plugins + util 目录（§2.3 纠正）** |
| kubernetes-sigs/kueue | **v0.20.8** | 2026-11-26 | API 200 | API v1beta2；TAS/MultiKueue beta 非 GA；HEAD dc38cc2427（r2） |
| kubernetes-sigs/lws | **v1.0.0** | 2026-10-16 | API 200 | 2.3 ⟨verify lws⟩ 销；DisaggregatedSet KEP-766 细节见 refs lws-repo（r5/W0） |
| Project-HAMi/HAMi | **v2.11.0** | 2026-11-04 | API 200（W1 复核） | W0 已销 ⟨verify HAMi repo⟩，W1 确认仍当前 |

r1/r2 已核、W1 未重复拉取的同日锚点（采信报告）：k8s-device-plugin HEAD c22b0c89、volcano HEAD 2006640ed8、kueue HEAD dc38cc2427、NPD v1.37.0（W2 范围）、koordinator v1.8.0 / katalyst v0.5.52（P7/W4 范围，2.4 仅 koordinator-docs 公平调度对照引用）。

### 1.2 官方 docs URL + HTTP（W1 curl 当日重核，全 200）

| URL | code | 用途 |
| --- | --- | --- |
| https://kubernetes.io/releases/ | 200 | stable **1.37.2**（支持窗 1.37.2/1.36.6/1.35.10） |
| https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/ | 200 | DRA/CDI/gang gate 版本矩阵唯一权威锚（§2.1/§3） |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/ | 200 | DRA 概念页（banner 措辞差，§4-1） |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/dra-api/ | 200 | 四 kinds 逐字（§2.1） |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-claim-v1/ | 200 | apiVersion resource.k8s.io/v1 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/device-class-v1/ | 200 | 同上（cluster-scoped） |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-slice-v1/ | 200 | 同上 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-claim-template-v1/ | 200 | 同上 |
| https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/ | 200 | 框架 Stable 1.26 / CDI GA 1.31 逐字（§2.2） |
| https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/ | 200 | Stable 1.27 + 四 policy（1.3） |
| https://kubernetes.io/docs/concepts/scheduling-eviction/podgroup-scheduling/ | 200 | 原生 gang Beta 1.37 默认关（§3 2.1） |
| https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/ | 200 | Stable 1.14 + v1.37 优先级值（2.2） |
| https://kubernetes.io/docs/concepts/policy/resource-quotas/ | 200 | namespace 配额（2.2/2.4） |
| https://volcano.sh/docs/scheduler/overview/ | 200 | actions vs plugins 逐字（§2.3） |
| https://volcano.sh/docs/concepts/queue/ | 200 | guarantee/deserved/capability yaml（2.2） |
| https://volcano.sh/docs/keyfeatures/networktopologyaware/ | 200 | HyperNode tier/hard/soft（2.3） |
| https://volcano.sh/blog/volcano-1.16.0-release/ | 200 | v1.16 NamespaceQueue/fairshare（r2 已核内容） |
| https://kueue.sigs.k8s.io/docs/concepts/cohort/ | 200 | Cohort CRD（§2.4） |
| https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/ | 200 | borrowing/lending 语义逐字（§2.4） |
| https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/ | 200 | DRS + 无抢占环证明标题（2.4） |
| https://kueue.sigs.k8s.io/docs/getting-started/installation/ | 200 | feature-gate 表：TAS beta 0.14– / MultiKueue beta 0.9–（§2.4） |
| https://kueue.sigs.k8s.io/docs/reference/components-tools/feature-gate-removed/ | 200 | LendingLimit/HierarchicalCohorts GA 0.17 权威表（§2.4） |
| https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/ | 200 | TAS 注解/放置（2.3） |
| https://kueue.sigs.k8s.io/docs/concepts/topology/ | 200 | Topology CRD v1beta2 levels 1-16（§2.4） |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html | 200 | 14 组件许可表（§2.6） |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html | 200 | 双轨互斥逐字 + maturity 表（§2.6） |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/platform-support.html | 200 | K8S 1.33—1.37 矩阵（§2.6） |
| https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/concepts/compute-domains/ | 200 | ComputeDomain 编排链（1.3，r1 已核内容） |
| https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/reference/feature-gates/ | 200 | driver gate 权威表（§4-3 分歧裁定） |
| https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types | 200 | DRF citation meta 逐字（§2.5） |
| https://www.usenix.org/legacy/event/nsdi11/tech/full_papers/Ghodsi.pdf | 200 | DRF PDF 634335 bytes，文本逐字（§2.5） |

r1/r2 同日已核、W1 采信的 URL（不重复拉取）：IMEX guide 全链（r1 §3.3）、MPS docs（W0 200）、DCGM field-identifiers/feature-overview（r1）、koordinator 子页（r2 §9）、kubernetes.io manage-resources-containers / extended-resource-node / dra-standard-device-attributes / cpu-management-policies / gang-scheduling / podgroup-api / topology-aware-scheduling（workload）/ workload-aware-preemption（r1/r2）、volcano queueresourcemanagement / gpuvirtualization / unifiedscheduling（r2）。**旧路径漂移**（r1/r2，引用必须用新路径）：DRA 旧 scheduling-eviction 路径 301、旧 API 参考 resource-resources 404、volcano 旧 /en/docs/ 301、kueue /docs/installation/ 301→getting-started/installation、kueue /docs/reference/feature-gates/ 404、koordinator /docs/ 根 404（子页 200）。

### 1.3 file:line 锚点（W1 contents API fresh 核，repo@version pin）

| repo@version | 文件 | 行 | 内容 |
| --- | --- | --- | --- |
| volcano-sh/volcano@v1.16.1 | pkg/scheduler/plugins/factory.go | **L25-50** | 26 个 plugin 包 import 全列（§2.3） |
| volcano-sh/volcano@v1.16.1 | staging/src/volcano.sh/apis/pkg/apis/scheduling/v1beta1/types.go | **L174-231** | PodGroupSpec：MinMember L180 / MinTaskMember L188 / Queue L196（pattern 允许 namespace/ 前缀）/ PriorityClassName L206 / MinResources L212 / NetworkTopology L216 / SubGroupPolicy L226 / TopologyAffinity L230（r2 锚重核吻合） |
| kubernetes-sigs/kueue@v0.20.8 | apis/kueue/v1beta2/groupversion_info.go | **L30** | `SchemeGroupVersion = schema.GroupVersion{Group: "kueue.x-k8s.io", Version: "v1beta2"}` |
| kubernetes-sigs/kueue@v0.20.8 | apis/kueue/v1beta2/cohort_types.go | **L24/36/65/71/100** | CohortSpec / ParentName（层级）/ ResourceGroups（≤16）/ FairSharing / Cohort kind |
| kubernetes-sigs/kueue@v0.20.8 | apis/kueue/v1beta2/clusterqueue_types.go | **L68/98/331/343/355/607/614/630** | ClusterQueueSpec / CohortName / NominalQuota / BorrowingLimit / LendingLimit / ReclaimWithinCohort / BorrowWithinCohort / WithinClusterQueue |
| NVIDIA/k8s-device-plugin@v0.20.2 | README.md | **L251-265** | MIG_STRATEGY [none/single/mixed]，mixed 资源名 nvidia.com/mig-<slice_count>g.<memory_size>gb |
| NVIDIA/k8s-device-plugin@v0.20.2 | README.md | **L308-330** | DEVICE_LIST_STRATEGY 四策略 + 逐策略语义（§2.2） |
| NVIDIA/k8s-device-plugin@v0.20.2 | README.md | **L365/367-372/374-377** | time-slicing×MPS 互斥 NOTE / time-slicing 无隔离同 fault domain / MPS 空间分区 |
| NVIDIA/k8s-device-plugin@v0.20.2 | README.md | **L518/521** | MPS 自 v0.15.0 实验性 / MIG 开启卡不支持 MPS |
| NVIDIA/k8s-device-plugin@v0.20.2 | README.md | **L857-859/866-868** | configmap migStrategy / deviceListStrategy 枚举（helm 配置面） |
| NVIDIA/k8s-device-plugin@v0.20.2 | docs/cdi.md | **L17-27/32** | CDI 前提（containerd≥1.7/CRI-O≥1.24、nvidia 非 default runtime、RuntimeClass）/ cdi-annotations helm 配置 |
| cncf-tags/container-device-interface@v1.1.2 | SPEC.md | **L11** | 「This is CDI **spec** version **1.1.0**.」 |

r1/r2 已核 file:line（采信）：koordinator apis/extension/resource.go L26-31@v1.8.0（batch/mid-cpu，P7 范围）；volcano docs/design/capacity-scheduling.md@v1.16.1（capacity 设计动机）。

## 2. W1 补核：六指定项逐字证据

### 2.1 DRA resource.k8s.io/v1 四 kinds API 形态（销 1.3 ⟨verify GA 版本与 API 形态⟩ + ⟨verify URL/GA⟩）

**gate 版本矩阵**（feature-gates 页当日提取，权威表）：

| gate | alpha | beta | stable/GA |
| --- | --- | --- | --- |
| DynamicResourceAllocation | 1.30-1.31 off | 1.32-1.33 off | **Stable 1.34；1.35 起锁死（Since 1.35 Until –）** |
| DRAPartitionableDevices | 1.33-1.35 | **1.36 on** | — |
| DRAConsumableCapacity | 1.34-1.35 | **1.36 on** | — |
| DRADeviceTaints | 1.33-1.35 | 1.36 on | **1.37** |
| DRAExtendedResource | 1.34-1.35 | 1.36 on | **1.37** |
| DRAResourceClaimDeviceStatus | 1.32 | 1.33-1.36 on | **1.37** |
| DRADerivedAttributes | **1.37 off** | — | — |
| DRAWorkloadResourceClaims | 1.36 | 1.37 off | — |

**四 kinds 逐字**（dra-api 页）：「All of these API kinds are included in the **resource.k8s.io/v1** API group.」
- **DeviceClass**：「Defines a category of devices that can be claimed and how to select specific device attributes in claims.」cluster-scoped（API 参考页）；可设 extendedResourceName 桥接（页内示例 `apiVersion: resource.k8s.io/v1` + example.com/gpu）。
- **ResourceClaim**：「Describes a request for access to attached resources, such as devices, in the cluster.」namespaced；可由 operator 建或经 template 生成。
- **ResourceClaimTemplate**：「Defines a template that Kubernetes uses to create per-Pod ResourceClaims for a workload. ... When the Pod terminates, Kubernetes deletes the corresponding ResourceClaim.」
- **ResourceSlice**：「Represents one or more resources that are attached to nodes, such as devices. Drivers create and manage ResourceSlices in the cluster.」

四个 API 参考页（resource-claim-v1 / device-class-v1 / resource-slice-v1 / resource-claim-template-v1）当日均 200，apiVersion 均 `resource.k8s.io/v1`。**概念页 banner 措辞差**：「Feature state: Stable since Kubernetes v1.35 ... first available in the v1.30 release」——锁死口径，与 gate 表 GA=1.34 并存（§4-1 双引裁定沿 r1）。scheduler 不支持 DRA 资源抢占（Operator docs 逐字「Kubernetes does not support preemption for DRA resources.」，§2.6）。

### 2.2 CDI 四注入策略（销 1.1 ⟨verify CDI GA⟩ + CDI spec ⟨verify⟩）

**K8S 侧 GA**（device-plugins 概念页逐字）：「This was added as an alpha feature in Kubernetes v1.28, graduated to beta in v1.29 and to **GA in v1.31**.」（DevicePluginCDIDevices gate，kubelet+apiserver 双开）；框架「Feature state: Stable since Kubernetes v1.26」；AllocateResponse 注入面「Annotations / device nodes / environment variables / mounts / fully-qualified CDI device names」。

**device-plugin 四策略**（README@v0.20.2 L311 逐字）：`[envvar | volume-mounts | cdi-annotations | cdi-cri ] (default 'envvar')`，可逗号分隔多选（L313 Note）。逐策略语义（L318-330）：
- `envvar`（默认）：NVIDIA_VISIBLE_DEVICES 环境变量，NVIDIA Container Runtime 注入；
- `volume-mounts`：设备列表以 volume mounts 传递，仍由 NVIDIA Container Runtime 注入；
- `cdi-annotations`：CDI annotations 选设备，**不需 NVIDIA Container Runtime**，需 CDI-enabled 容器引擎；
- `cdi-cri`：CRI `CDIDevices` 字段选设备，需 K8S 转发 CRI 到 CDI-enabled 引擎。

前提（docs/cdi.md L17-27）：containerd ≥1.7 / CRI-O ≥1.24；nvidia runtime **不得为 default runtime**（仍须安装可用）+ RuntimeClass nvidia；DCGM exporter 等 utility pod 同样走 RuntimeClass。解决容器更新后丢设备（NVML: Unknown error）。

**CDI 规范本体**（SPEC.md@v1.1.2 L11 逐字）：「This is CDI **spec** version **1.1.0**.」——repo tag v1.1.2 ≠ spec version（v1.1.1/v1.1.2 仅 specs-go API 变更，r1）。DRA 设备注入强制 CDI（dra-driver 前提，r1）。

### 2.3 Volcano plugins 全列（销 2.1 volcano ⟨verify⟩；**纠正「27 plugins」计数**）

**W1 contents API @v1.16.1 精确核实**：`pkg/scheduler/plugins/` 共 **27 个子目录 = 26 个注册 plugin + util 辅助目录**（另 OWNERS/defaults.go/defaults_test.go/factory.go 为文件）。factory.go **L25-50 恰 import 26 个 plugin 包**，util 不在注册列。**r2「27 个」与 spec 附录「27 plugins」把 util 目录计入 plugin 数——writer 须写「26 个注册插件（factory.go L25-50）+ util 辅助目录，共 27 子目录」**（T7 flag F1）。

26 注册 plugins 全列（factory.go import 序）：
**binpack / capacity / cdp / conformance / deviceshare / drf / extender / fairshare / gang / group-topology-affinity / network-topology-aware / nodegroup / nodeorder / numaaware / overcommit / pdb / predicates / priority / proportion / rescheduling / resource-strategy-fit / resourcequota / sla / task-topology / tdm / usage**。**无 share plugin**（公平由 drf/proportion/capacity/fairshare 承担，A-S2-1/R2 纠正维持）。

**actions vs plugins**（docs/scheduler/overview 逐字）：「Actions define the action that should be executed in every step. Plugins provide the action algorithm details in different scenarios.」会话循环「Executes **enqueue, allocate, preempt, reclaim, and backfill** actions in the order they are defined」——五者皆 actions 非 plugins（默认配置 enqueue,allocate,backfill；preempt/reclaim 显式加入，r2）。preempt=同队列内高优抢低优、reclaim=跨队列按 weight 回收（r2 docs 核）。

**PodGroup**（types.go L174-231 重核吻合 r2）：minMember（all-or-nothing 逐字「if there's not enough resources to start all tasks, the scheduler will not start anyone」）/ minTaskMember（SubGroupPolicy 覆盖其全部能力并推荐替代，L185-186 逐字）/ queue（默认 default，pattern `^(namespace/)?...` 对接 NamespaceQueue）/ minResources / networkTopology / subGroupPolicy / topologyAffinity。多级 gang 自 v1.14（r2 release notes）。Queue 三级资源 guarantee≤deserved≤capability（docs/concepts/queue yaml 逐字：deserved 注释「only used by capacity plugin」、weight 注释「only used by proportion plugin」）；capacity v1.9 引入/v1.10 默认、与 proportion 互斥（r2 release notes 核）。

### 2.4 Kueue cohort borrowing/lending API v1beta2（销 2.2 ⟨verify version/GA⟩ + 2.3 TAS ⟨verify GA⟩）

**API group/version 源码逐字**（groupversion_info.go L30@v0.20.8）：`Group: "kueue.x-k8s.io", Version: "v1beta2"`。版本史 v0.15 serving / v0.16 storage / v0.17 停 v1beta1（r2 CHANGELOG 核）。

**Cohort CRD**（cohort_types.go@v0.20.8）：CohortSpec L24；`ParentName CohortReference` L36（层级 CohortTree）；`ResourceGroups []ResourceGroup` L65（注释「There may be up to 16 ResourceGroups」）；`FairSharing *FairSharing` L71；Cohort kind L100。ClusterQueue 经 `CohortName CohortReference`（clusterqueue_types.go L98）入 cohort。

**borrowing/lending 字段源码 doc comment 逐字**（clusterqueue_types.go）：
- NominalQuota L331：「If the ClusterQueue belongs to a cohort, the sum of the quotas for each (flavor, resource) combination defines the maximum quantity that can be allocated by a ClusterQueue in the cohort.」
- BorrowingLimit L343：「the maximum amount of quota ... allowed to borrow from the unused quota of other ClusterQueues in the same cohort. In total, at a given time, Workloads in a ClusterQueue can consume a quantity of quota equal to **nominalQuota+borrowingLimit** ... If null ... no borrowing limit ... must be null if spec.cohortName is empty.」
- LendingLimit L355：「the maximum amount of unused quota ... can lend to other ClusterQueues ... ClusterQueue reserves for its exclusive use a quantity of quota equals to **nominalQuota - lendingLimit**. If null ... all the nominalQuota can be borrowed ... must be null if spec.cohortName is empty.」（comment 末句「This field is in beta stage and is enabled by default」为 stale，GA 0.17 为准，§4-4）

**GA 状态权威表**（feature-gate-removed 页当日提取）：**LendingLimit alpha 0.6-0.8 / beta 0.9-0.16 / GA 0.17**（0.18 移除）；**HierarchicalCohorts beta 0.11-0.16 / GA 0.17**（0.19 移除）；MultiplePreemptions GA 0.10。**installation feature-gate 表**：**TopologyAwareScheduling alpha 0.9-0.14 / beta 0.14–（默认开，仍 beta 非 GA）**；**MultiKueue alpha 0.6-0.9 / beta 0.9–（非 GA）**；ElasticJobsViaWorkloadSlices alpha 0.13-0.18 / beta 0.18–。

**借用语义 docs 逐字**（cluster_queue 页）：「borrowingLimit is the maximum amount of quota that this ClusterQueue is allowed to borrow from the unused nominal quota of other ClusterQueues in the same cohort. lendingLimit is the maximum amount of quota that this ClusterQueue allows other ClusterQueues in the cohort to borrow when this ClusterQueue is not using its nominal quota.」queueingStrategy StrictFIFO（旧阻塞新）/ BestEffortFIFO（默认，不阻塞能 fit 的新 workload）。借用三条件与 flavorFungibility/StopPolicy 细节见 r2 §3.2（同日核）。

**Topology CRD**（docs/concepts/topology 页）：`apiVersion: kueue.x-k8s.io/v1beta2, kind: Topology`；spec.levels 约束「Minimum items: 1 / Maximum items: 16」，kubernetes.io/hostname 仅最低级；示例层级 zone→block→rack→hostname（2.3 block/rack/host 教学锚）。TAS 注解族（podset-required/preferred-topology、slice 多层 ≤3）见 r2 §3.5 + TAS 页当日 200。

**Fair Sharing DRS**（fair_sharing 页）：节标题「**Proof that two workloads won't preempt each other**」+ DRS 变量定义（DRS_A_pending / DRS_A_admitted / DRS_B_pending / DRS_B_admitted，引 fair_sharing.go）——2.4 DRF→Kueue 教学链实现端锚（r2 §3.3 证明细节同日核）。

### 2.5 DRF NSDI'11 出处逐字（销 2.4 ⟨verify NSDI'11 出处⟩）

**USENIX landing citation meta 逐字**（当日 200）：
- citation_title = 「**Dominant Resource Fairness: Fair Allocation of Multiple Resource Types**」
- citation_author ×6 = **Ali Ghodsi / Matei Zaharia / Benjamin Hindman / Andy Konwinski / Scott Shenker / Ion Stoica**（institution 均 University of California, Berkeley）
- citation_conference_title = 「**8th USENIX Symposium on Networked Systems Design and Implementation (NSDI 11)**」，citation_publication_date = 2011
- PDF（Ghodsi.pdf，634335 bytes，200）首页逐字吻合标题 + 六作者 + Berkeley。**无 arXiv**（[B] 标 USENIX 原始出处）。

**PDF 文本逐字**（python3 -I zlib stream 提取，72132 字符；关键词按 PDF 排版连写匹配）：
- **四性质**（§1）：「Four such properties are **sharing incentive, strategy-proofness, Pareto efficiency, and envy-freeness**.」（论文原序；sharing incentive 居首，A 路 S3 补维持）
- **dominant share 定义**：「the allocation of a user should be determined by the user's **dominant share, which is the maximum share that the user has been allocated of any resource**. In a nutshell, DRF seeks to **maximize the minimum dominant share** across all users.」
- **worked example**（§4.1 An Example）：「a system consisting of **9 CPUs and 18 GB RAM** ... user A runs tasks with demand vector ⟨1 CPU, 4 GB⟩, and user B runs tasks with demand vector ⟨3 CPUs, 1 GB⟩」→「each user ends up with the same dominant share, i.e., **user A gets 2/3 of RAM, while user B gets 2/3 of the CPUs**」（A 3 任务〈3 CPU,12 GB〉/B 2 任务〈6 CPU,2 GB〉，r2 核）。
- **Algorithm 1**：「DRF pseudo-code R=⟨r1,...,rm⟩ total resource capacities / C=⟨c1,...,cm⟩ consumed resources, initially 0 / s_i (i=1..n) user i's dominant share, initially 0 ...」——2.4 $s_i=\max_r(a_{ir}/c_r)$ 教学伪代码原文锚。
- **定理编号全核**（spec/refs 引用的 Thm 13/Thm 7 逐字确认）：
  - **Theorem 13**：「Given **strictly positive demand vectors**, DRF guarantees that every user gets the same dominant share, i.e., every DRF allocation ensures **s_i = s_j**, for all users i and j.」（均衡条件注）
  - **Theorem 7**：「In the discrete scenario, it is possible to allocate resources such that the difference between the allocations of any two users is **bounded by one max-task** compared to the continuous allocation scenario.」（离散整数 GPU 桥）
  - Theorem 9：DRF is Pareto efficient；Theorem 10：DRF satisfies the sharing incentive and bottleneck fairness properties；Theorem 11：Every DRF allocation is envy-free；Theorem 12：（Strategy-proofness）A user cannot increase her dominant share in DRF by altering her true demand vector。
  - **Theorem 6**：「No allocation policy that satisfies the sharing incentive and Pareto efficiency properties can also satisfy **resource monotonicity**.」（DRF 不满足 resource monotonicity 的论文根据：DRF 满足 SI+PE→由 Thm 6 不可能性推出；Thm 3 是 Asset Fairness 违反 resource monotonicity，勿混）
  - Theorem 14：Given strictly positive demands, DRF satisfies population monotonicity。
- 实现：「We have implemented DRF in the **Mesos** cluster resource manager」（组件级实现，[B] nuance 沿 spec A 路 S3）；progressive filling 理想化算法（Appendix A.1，证明路线用）。

### 2.6 GPU Operator 双轨组件（销 1.4 ⟨verify 组件清单当前版本⟩）

**版本**：v26.7.3（API 2026-11-17，§1.1）。

**双轨互斥逐字**（dra-intro-install.html）：「The GPU Operator manages DRA components through the **GPUCluster** custom resource. GPUCluster is a **cluster-scoped singleton and its name must be gpu-cluster**. The Helm chart creates this resource when you set **gpuCluster.deployCR=true**. A cluster can have **either a GPUCluster or a ClusterPolicy resource, but not both**.」ClusterPolicy=device-plugin 轨、GPUCluster=DRA 轨。

**14 组件许可表**（overview.html 当日提取，逐项）：NVIDIA GPU Operator（Helm chart Apache-2.0 + image）/ NVIDIA GPU Driver / NVIDIA Container Toolkit / NVIDIA Kubernetes Device Plugin / NVIDIA MIG Manager for Kubernetes / Validator for NVIDIA GPU Operator / NVIDIA DCGM / NVIDIA DCGM Exporter / NVIDIA Driver Manager for Kubernetes / NVIDIA KubeVirt GPU Device Plugin / NVIDIA vGPU Device Manager / NVIDIA GDS Driver / NVIDIA Confidential Computing Manager for Kubernetes / NVIDIA GDRCopy Driver。正文另提 GFD 自动节点标签（NFD 依赖，r1）。

**DRA driver maturity 表**（dra-intro-install.html，引 driver v0.5.1）：ComputeDomains=**Generally Available / Enabled**（draDriver.computeDomains.enabled）；Full GPU and existing MIG device allocation=**GA / Always enabled**；ComputeDomainCliques / CrashOnNVLinkFabricErrors / IMEXDaemonsWithDNSNames=表标 GA Enabled（**driver feature-gates 页标 Beta true，分歧裁定见 §4-3**）；ConsumableShares / DeviceMetadata / DynamicMIG / MPSSupport / NVMLDeviceHealthCheck / PassthroughSupport / TimeSlicingSettings=**Alpha / Disabled**。页内明示「Refer to the DRA driver v0.5.1 overview and feature-gate definitions for the **authoritative** support status」。

**限制逐字**：「Kubernetes does not support preemption for DRA resources.」「The managed gpu.nvidia.com DeviceClass does not set spec.extendedResourceName to nvidia.com/gpu.」Ampere（A100/A30）MIG 模式切换需 GPU reset→DynamicMIG 下 validator/DCGM Exporter pending（Issue #1580）。

**平台支持**（platform-support.html）：Ubuntu 26.04/24.04/22.04 等 **K8S 1.33—1.37**（OpenShift/VKS/RKE2/K3s/k0s/MicroK8s/NKP 列）。

**ComputeDomain 编排链**（1.3，r1 同日核 + W1 docs site 200）：ComputeDomain CR（resource.nvidia.com/v1beta1——W1 closeout errata：compute-domain.nvidia.com 是 DRA driver 名非 CR group，章 1.3 据 v0.5.1 api.go:27 纠正，r1 原记已同步修）→ per-domain DaemonSet（nvidia-imex）→ ComputeDomainClique CR → per-channel ResourceClaimTemplate（DeviceClass compute-domain-default-channel.nvidia.com）→ kubelet plugin 注入 /dev/nvidia-caps-imex-channels/chan* + /imexd socket；IMEX channel mknod 重启不持久（IMEX guide，r1）；GB200 NVL72=36 Grace+72 Blackwell（r1）。

## 3. P1/P2 章级 ⟨verify⟩ 销项表（spec §5 全量 19 标记 / 13 项，全销）

| 章 | ⟨verify⟩ 标记 | 销项结果 | 证据 |
| --- | --- | --- | --- |
| 1.1 | CDI GA（内容） | **DevicePluginCDIDevices alpha 1.28→beta 1.29→GA 1.31** | device-plugins 页逐字（§2.2） |
| 1.1 | device-plugin version（锚） | **v0.20.2**（2026-11-17） | API 200（§1.1） |
| 1.1 | CDI spec [C]（锚） | **spec 1.1.0 / repo tag v1.1.2** | SPEC.md L11 逐字（§2.2） |
| 1.2 | HAMi repo（内容+锚，2 标记） | **Project-HAMi/HAMi v2.11.0**（W0 销，W1 API 复核仍当前） | §1.1 |
| 1.3 | DRA GA 版本与 API 形态（内容） | **GA 1.34 / 锁死 1.35；resource.k8s.io/v1 四 kinds ResourceClaim/DeviceClass/ResourceClaimTemplate/ResourceSlice**（spec 内容行仅列三 kinds，第四 ResourceClaimTemplate 以 dra-api 页为准） | gate 表 + dra-api 页 + 四 API 参考页（§2.1） |
| 1.3 | NVIDIA dra-driver（内容+锚，2 标记） | **kubernetes-sigs/dra-driver-nvidia-gpu v0.5.1**（NVIDIA/k8s-dra-driver 301 改名） | API 200 + r1 301 链（§1.1） |
| 1.3 | DRA docs URL/GA（锚） | 新路径 concepts/resource-management/dynamic-resource-allocation/ 200（旧 scheduling-eviction 301） | §1.2 |
| 1.4 | GPU Operator 组件清单当前版本（内容） | **v26.7.3 双轨 GPUCluster/ClusterPolicy 互斥 + 14 组件 + K8S 1.33-1.37** | API + 三 docs 页逐字（§2.6） |
| 2.1 | volcano（锚） | **v1.16.1**；actions 五 / 26 注册 plugins + util（无 share） | API + factory.go L25-50 + docs 逐字（§2.3） |
| 2.2 | Kueue version/GA（内容+锚，2 标记） | **v0.20.8；API v1beta2；Cohort/LendingLimit GA v0.17；TAS/MultiKueue beta 非 GA** | API + 源码 + gate 表（§2.4） |
| 2.3 | Kueue TAS GA（内容+锚，2 标记） | **beta since v0.14，截至 v0.20.8 未 GA**（默认开）；Topology CRD v1beta2 levels 1-16 | installation gate 表 + topology 页（§2.4） |
| 2.3 | lws（内容+锚，2 标记） | **kubernetes-sigs/lws v1.0.0**（2026-10-16）；拓扑约束细节见 refs lws-repo（r5/W0 核） | API 200（§1.1） |
| 2.4 | DRF NSDI'11 出处（内容+锚，2 标记） | **Ghodsi 等六作者 / NSDI 11 / 2011 / 无 arXiv [B]**；四性质 + Thm 13/7 + Algorithm 1 + 9CPU/18GB 例全逐字 | citation meta + PDF 文本（§2.5） |

**六指定补核项状态**：DRA 四 kinds ✓ / CDI 四注入 ✓ / Volcano plugins 全列 ✓（含 26+util 纠正）/ Kueue cohort v1beta2 ✓ / DRF 逐字 ✓ / GPU Operator 双轨 ✓。

## 4. 版本漂移注与跨源分歧（writer 必读）

1. **DRA GA 措辞差**：gate 表 Stable 1.34（1.35 锁死）vs 概念页 banner「Stable since v1.35 / first available v1.30」。章节表述「resource.k8s.io/v1 于 v1.34 GA，v1.35 起 gate 锁死」，双引 gate 表与概念页（r1 §5-1 裁定维持，W1 重核两源仍并存）。
2. **Volcano plugin 计数**：r2/spec 附录「27 plugins」→ **26 注册 plugins（factory.go L25-50）+ util 辅助目录 = 27 子目录**。refs volcano-docs「27 个」措辞 T7 修正（F1）。r2 枚举的 26 名字本身无误。
3. **ComputeDomain 三 gate maturity 分歧**：Operator docs maturity 表标 ComputeDomainCliques/CrashOnNVLinkFabricErrors/IMEXDaemonsWithDNSNames「GA Enabled」，**driver docs feature-gates 页（W1 当日核）标 Beta true**；Operator 页明示 driver docs 为 authoritative。**writer 用「Beta 默认开（driver feature-gates 权威）；Operator maturity 表标 GA，两源措辞差」**；ComputeDomains 编排特性本身两源一致 GA 默认开。
4. **Kueue lendingLimit comment stale**：clusterqueue_types.go L355 doc comment 末句「beta stage and enabled by default」vs feature-gate-removed 表 **GA 0.17**（0.18 移除 gate）。以 gate 表为准，comment 未随 graduation 更新（源码注释滞后先例，沿 dra-driver README 滞后模式）。
5. **dra-driver README 滞后**（r1 §5-2）：v0.5.1 README 仍写 GPU 侧非官方支持/默认禁用，与 docs site + Operator docs（GA 常开）冲突——以 docs site + Operator docs 为准，不引 README 该句。
6. **CDI repo tag ≠ spec version**：v1.1.2（repo）/ 1.1.0（spec），引用须区分（SPEC.md L11 逐字）。
7. **DCGM 名字两系并存**（r1 §5-4）：field-ID 稳定主键（profiling 1001-1012 等），4.x 名带单位后缀漂移；exporter 别名映射逐行留 W4。DCGM repo 无 GitHub releases（W1 releases/latest 404），版本锚走 tags/codeload。
8. **K8S docs 2026-07 重组**（r1）：DRA 概念旧 scheduling-eviction 路径 301、API 参考旧 resource-resources 路径 404——引用一律新路径（§1.2）。
9. **PodResources Get banner 滞后**（r1 §5-5）：device-plugins 页「Beta since v1.34」vs gate 表 KubeletPodResourcesGet **Stable 1.36**（W1 重核 gate 表确认）——gate 表为准。ResourceHealthStatus beta 1.36 默认开（W1 概念页 + gate 表双核）。
10. **Kueue docs 版本窗**：仅留 v0.19/v0.20 两版（r2），main≈v0.20.8；安装推荐 K8S 1.34+（DRA 集成需 1.34+）。
11. **GPU Operator 版本系过渡**（r1 §5-8）：dra-driver prerequisites 引「Operator v25.10.0+」而当前 v26.7.3，25.10→26.7 切换细节未核（不影响 K8S 1.33-1.37 结论）。
12. **原生 gang 叙事**（r2 A 路纠正维持）：K8S v1.37 原生 PodGroup/Workload（scheduling.k8s.io/v1beta1）**Beta 默认关**（GenericWorkload gate，W1 gate 表 alpha 1.35-1.36/beta 1.37 off + 概念页「Beta since Kubernetes v1.37; disabled by default」双核）；CompositePodGroup alpha 1.37 / TopologyAwareWorkloadScheduling alpha 1.36（W1 gate 表核）。「原生无 gang」旧叙事禁写。

## 5. T7 closeout flag 列表（references.md 回写准备，本 pass 未改 refs）

**无需新增条目**：W1 全部锚点（11 repo + 31 docs URL + DRF paper）已在 W0 种入 102 条对应条目。以下为修正/增补 flag（T7 执行，7 字段禁竖线规则不变）：

| flag | 条目 | 动作 | 依据 |
| --- | --- | --- | --- |
| **F1（修正，必做）** | volcano-docs / volcano-repo | 「27 个 plugins」→「**26 注册 plugins（factory.go L25-50）+ util 辅助目录，共 27 子目录**」；volcano-repo 增 factory.go 锚 | §2.3 W1 contents API 精确核 |
| **F2（增补 URL，建议）** | kueue-docs | 补 /docs/concepts/cohort/ 、/docs/concepts/topology/ 、/docs/getting-started/installation/（feature-gate 表）、/docs/reference/components-tools/feature-gate-removed/（LendingLimit/HierarchicalCohorts GA 0.17 权威锚）四 URL | §2.4 |
| **F3（增补锚+注，建议）** | kueue-repo | 增 apis/kueue/v1beta2 file:line（groupversion_info.go L30 / cohort_types.go L24,36,65,71 / clusterqueue_types.go L98,331,343,355）；注 lendingLimit comment stale beta（GA 0.17 为准） | §2.4 / §4-4 |
| **F4（增补 URL，可选）** | k8s-dra | 补四 API 参考页 URL（resource-claim-v1 / device-class-v1 / resource-slice-v1 / resource-claim-template-v1） | §2.1 |
| **F5（分歧注，建议）** | dra-driver-nvidia-gpu / gpu-operator-docs | 注 CD 三 gate driver Beta true vs Operator maturity 表 GA（driver feature-gates 权威） | §4-3 |
| **F6（增补，可选）** | drf | 定理地图增补 Thm 6（SI+PE⇒¬resource monotonicity）/9/10/11/12/14 + Algorithm 1（Thm 13/7 已在条目） | §2.5 |
| **F7（增补锚，可选）** | k8s-device-plugin-repo | README file:line 锚（L251-265 MIG / L308-330 CDI 四策略 / L365,518,521 MPS 约束 / L866-868 configmap） | §2.2 / §1.3 |
| **F8（增补 URL，可选）** | volcano-docs | 补 /docs/keyfeatures/queueresourcemanagement/（enqueue×reclaim/preempt 冲突约束，2.1 用） | r2 §2.2 |

「被引章节」精炼回写：T7 按 T2-T5 实际引用执行（W0 按 spec Sources 意图预填）。spec 附录「27 plugins」措辞与 §5 1.3 内容行三 kinds 枚举：spec 已锁定且 gitignored，**不改 spec**，以本记录 + refs 修正为准（writer brief 已含四 kinds 全列）。

## 6. Writer 交接要点（T2-T5 证据侧）

- **1.1（T2）**：allocatable=健康通告设备数、capacity 静态、GPU extended resource 无系统预留项（A-S1-2，spec 锁定）；extended resources 整数约束/requests=limits/不可 overcommit（r1 §2.1 manage-resources-containers 页）；CDI 四注入 + GA 1.31（§2.2）；健康上报 ListAndWatch unhealthy + ResourceHealthStatus beta 1.36（→3.4 前瞻）。数值脊柱：8 GPU×10 replicas=80 advertise（README L418/443 例）。
- **1.2（T2）**：MIG strategy none/single/mixed（README L251-265 + Operator gpu-operator-mig 页，r1）；single 假设同尺寸分区（8×7=56 GFD 例，r1）；time-slicing 无隔离同 fault domain 逐字（L367-372）；MPS 空间分区（L374-377）、v0.15.0 实验性（L518）、MIG 卡不支持（L521）、×time-slicing 互斥（L365）；HAMi v2.11.0（W0 销）。MIG 硬件切分 recap gpu 11.1 不重推。
- **1.3（T3）**：四 kinds + GA 1.34/锁 1.35 双引（§2.1/§4-1）；gate 矩阵（§2.1 表）；dra-driver v0.5.1 DeviceClass gpu.nvidia.com/mig.nvidia.com/vfio.gpu.nvidia.com + 前提矩阵（r1 §2.3）；ComputeDomain 编排链（§2.6）+ CD 三 gate Beta 默认开措辞（§4-3）；Topology Manager Stable 1.27 四 policy、restricted/single-numa-node admission failure 不重调度（W1 页核）；GPU-NIC affinity DRA 标准属性 numaNode/pciBusID/pcieRoot + DRADerivedAttributes alpha 1.37（r1 §2.4）。NUMA min 账 recap gpu 7.2 不重推。
- **1.4（T3）**：双轨互斥逐字 + 14 组件 + maturity 表 + K8S 1.33-1.37（§2.6）；toolkit v1.20.2 / dcgm-exporter 4.9.0 / DCGM v4.7.0（§1.1）；DCGM field-ID 主键 + 默认 5 DCP 指标（r1 §2.7）；DRA 无抢占 + 托管 DeviceClass 不设 extendedResourceName（§2.6 逐字）。
- **2.1（T4）**：原生 gang Beta 1.37 默认关双核（§4-12）；actions 五非 plugins + 26 plugins 全列无 share（§2.3）；PodGroup types.go L174-231（§1.3）；**死锁构造 C=2 两作业各需 2（Σ(k_i−1)≥C）+ work-conserving/不完整不释放假设 + 原子准入不变式 + 免死锁≠免饥饿**（A-S1-1 spec 锁定，数学不在本 pass 范围）。
- **2.2（T4）**：cohort borrowing/lending 源码逐字（nominalQuota±limit，§2.4）+ 借用三条件（r2 §3.2）；LendingLimit/HierarchicalCohorts GA 0.17；StrictFIFO/BestEffortFIFO；PriorityClass Stable 1.14 + v1.37 值 2000000000/2000001000 + 用户范围 [-2147483648,1000000000]（W1 页核）；抢占 nominatedNodeName 不保证落点/PDB best-effort/无跨节点抢占（r2 §4.1）；Volcano queue guarantee≤deserved≤capability + capacity×proportion 互斥（§2.3）。
- **2.3（T5）**：TAS beta 非 GA（禁写「已 GA」）+ Topology CRD levels 1-16 hostname 最低级 + zone→block→rack→hostname 例（§2.4）；Volcano HyperNode tier/hard/soft/highestTierAllowed（W1 页核）+ network-topology v1.11 preview/v1.12 alpha（r2 release notes）；lws v1.0.0；**swap 命题收窄（满 packing/作业>域反例，A 路 S3 spec 锁定）**；收敛比禁 ρ 写文字或 r_sub（spec §4.3）。
- **2.4【重】（T5）**：DRF 五性质重推（sharing incentive 居首）+ 定理地图（§2.5：Thm 13 均衡需 strictly positive demands / Thm 7 离散≤1 max-task / Thm 6 不满足 resource monotonicity 的根据 / Thm 9-12 四性质）+ Algorithm 1 + 9CPU/18GB 例（A 3 任务 B 2 任务各 2/3）；DRF→Volcano drf 插件→Kueue Fair Sharing DRS 教学链（无抢占环证明标题 W1 核，证明细节 r2 §3.3）；namespace/ResourceQuota/LimitRange（W1 页 200 + r2）；koordinator 公平调度对照（koordinator-docs，r2 同日核）。

## 7. 网络 fallback 实录 + 验证

- **WebFetch 被挡**（kueue.sigs.k8s.io「Unable to verify if domain is safe to fetch」）→ **curl 直连全通**（沿 brief fallback 链与 r1/r2 先例）；逐字核实需 raw HTML/源码，curl + /usr/bin/grep + python3 -I 正则提取为主通道。
- **GitHub core API 当日可用**（releases/latest ×11 + contents ×13 含 3 次 404 路径探测〔kueue API 实在 apis/kueue/v1beta2/ 非 apis/kueue.x-k8s.io/v1beta2/〕，无 403 限流；r1/r2 会话曾限流，本轮窗口宽松）。raw.githubusercontent.com 未使用（r1/r2 被挡记录）。
- **github.com HTML/tags.atom 间歇被挡**：DCGM tags.atom curl 000（exit 28）→ **codeload tag tarball HEAD 200** 确认 v4.7.0；git ls-remote 无输出（被挡）。NVIDIA/DCGM releases/latest **404**（无 GitHub releases，非限流）——版本锚通道注记。
- **codeload tarball**：CDI v1.1.2（82KB 级）完整下载 gzip -t OK + SPEC.md 提取；大 tarball 未拉（源码锚全部经 contents API 单文件 base64，避 r1 截断坑）。
- kubernetes.io / volcano.sh / kueue.sigs.k8s.io / docs.nvidia.com / dra-driver docs site / usenix.org curl 直连均 200（§1.2 表）。
- DRF PDF 文本：python3 -I zlib 解压 stream + Tj/TJ 括号串提取（与下载内容隔离，未运行任何下载代码）；PDF 排版连写，关键词按去空白匹配。
- grep 一律 /usr/bin/grep（-F/-n/-E）。下载物隔离 /tmp/cluster-w1-dl/（新目录，非 repo 内）。
- **parse-check（只读）**：`cd site && node -e "import('./scripts/lib/references.mjs')…parseReferences(fs.readFileSync('../cluster/references.md'))"` → **groups 10 entries 102** ✓（≥102；refsMin 50 地板 ✓）。**references.md 本 pass 零修改**（ruling）。

## 8. 产出与合规

- 唯一产出文件：本文件（新建）。**未修改 cluster/references.md**（writer 阶段避 race，ruling）；未修改其他已有文件。
- 未派 subagent；未 commit audio-speech 4 文件与 gitignored spec/.superpowers；commit 仅 add 本文件，尾 Co-Authored-By: Claude Code <noreply@anthropic.com>。
- 新锚 flag：无新增条目需求；F1-F8 修正/增补留 T7 closeout（§5）。
