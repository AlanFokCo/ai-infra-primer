# cluster 设计 R1 — K8S GPU 资源栈证据报告（2026-11-29）

任务：cluster 维度（第5维，K8S/容器/Agent Sandbox 平台编排层）设计阶段 research。核实 K8S GPU 资源栈权威一手来源（7 项调查清单）。边界：只调查平台编排层（K8S 如何暴露/分配/隔离 GPU）；MIG/vGPU 硬件分区机制归 gpu 11.1，NCCL/RDMA/NVLink 硬件机制归 gpu P7-P10，本报告只覆盖 K8S 侧策略配置与接口。

**访问日期统一 2026-11-29。所有 URL 均经 curl 核实（状态码见 §3）。版本号全部来自 live 源（GitHub API / tags.atom / codeload tarball / 官方 docs），不凭记忆。**

## 0. 结果摘要（影响章节设计的关键发现）

1. **K8S docs 已重组（2026-07）**：DRA 文档从 `scheduling-eviction/` 移到 `concepts/resource-management/dynamic-resource-allocation/`（旧 URL 301）；API 参考从 `kubernetes-api/resource-resources/` 移到 `kubernetes-api/resource/`（旧路径 404）。章节引用必须用新路径。当前 docs 版本 v1.37；最新 stable **1.37.2（2026-10-13 发布）**，支持窗 1.35/1.36/1.37。
2. **DRA 已 GA**：feature-gates 权威表 `DynamicResourceAllocation true Stable 1.34`（v1.35 起 gate 锁死）；`resource.k8s.io/v1` 四 kinds（DeviceClass/ResourceClaim/ResourceClaimTemplate/ResourceSlice）。NVIDIA driver 文档同证「Kubernetes 1.34+ / DRA enabled by default in v1.34 and later」。注意概念页 banner 写「Stable since v1.35」（锁死版本口径），与 gate 表 GA=1.34 存在措辞差，见 §5-1。
3. **NVIDIA DRA driver 已迁回 kubernetes-sigs 并改名**：`NVIDIA/k8s-dra-driver` 与 `NVIDIA/k8s-dra-driver-gpu` 均 301 → **`kubernetes-sigs/dra-driver-nvidia-gpu`**，当前 **v0.5.1**。双 kubelet plugin：gpu-kubelet-plugin + compute-domain-kubelet-plugin。**ComputeDomains（MNNVL/IMEX 编排）GA 默认启用；全 GPU + 静态 MIG 分配 GA**（docs site + GPU Operator docs 一致；repo README 滞后仍写「GPU 侧非官方支持/默认禁用」，见 §5-2）。DynamicMIG/MPSSupport/TimeSlicingSettings/PassthroughSupport/NVMLDeviceHealthCheck/ConsumableShares 均 Alpha 默认关。
4. **GPU Operator 双轨制**：当前 **v26.7.3**（版本系已从 25.x 换到 26.7.x）。**GPUCluster CR（DRA 轨，cluster-scoped singleton 名必须 `gpu-cluster`）与 ClusterPolicy CR（device-plugin 轨）互斥，一集群只能其一**。GPUCluster 管 DRA driver + ComputeDomain + DRA validator + DCGM Exporter（默认开）+ standalone DCGM（默认关）；ClusterPolicy 管 toolkit/GFD/MIG Manager/sandbox device plugin/Kata/KubeVirt/vGPU Manager。平台支持矩阵 K8S **1.33—1.37**。
5. **device-plugin 当前 v0.20.2（2026-11-17）**：MIG 策略 none/single/mixed；time-slicing 与 MPS 互斥、节点级统一、MPS 自 v0.15.0 实验性且不支持 MIG 开启的卡；v0.20.0 新增 packed/distributed 分配策略 + MIG profile 后缀（`-me`/`+me.all`/`+gfx`）独立资源化 + **Rubin 架构支持**。CDI 注入四策略（envvar/volume-mounts/cdi-annotations/cdi-cri）。
6. **GPU 健康检查三条路径**：① device-plugin ListAndWatch unhealthy + ResourceHealthStatus（beta 1.36，pod status `allocatedResourcesStatus`）；② DRA driver `NVMLDeviceHealthCheck`（alpha，v0.4.0+）→ NVML event → **device taint**（`gpu.nvidia.com/xid` fatal=NoSchedule/non-fatal=None、`gpu-lost`=NoSchedule、`unmonitored`=None；从不 NoExecute，驱逐须 admin DeviceTaintRule）；③ **node-problem-detector v1.37.0 上游无原生 GPU/XID problem daemon**（负结果：config/ 仅 kernel/docker/containerd/ntp/dns/network 等；GPU 检查须 vendor custom-plugin 脚本）。
7. **DCGM 命名/ID 漂移**：field ID 稳定（profiling 1001-1012…），但 4.x 官方名全面改带单位后缀（`DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`=1001 等；`FB_FREE/USED`(251/252) 弃用→`FB_FREE_BYTES/USED_BYTES`(1626/1627)；`SM_CLOCK_HERTZ`=1603；`GPU_ENERGY_JOULES_TOTAL`=1611）。feature-overview 页仍用旧名（PROF_GR_ENGINE_ACTIVE），exporter 4.9.0 CSV 用新名但 PCIe 字段名与 field-identifiers 页不一致（§5-4）。**dcgm-exporter 当前 4.9.0**（独立版本系，文档已并入 DCGM docs）；DCGM 当前 v4.7.0。
8. **GPU-NIC affinity 的 DRA 标准机制**：`resource.kubernetes.io/numaNode`（scalar 或 SLIT 距离 list）/`pciBusID`/`pcieRoot` 标准属性 + `matchAttribute`/`distinctAttribute` 约束；alpha 1.37 `DRADerivedAttributes` 官方示例即 gpu-nic-numa-alignment。device-plugin 时代机制 = Topology Manager（GA 1.27）hint 对齐。
9. **IMEX/GB200 NVL72 编排链完整核实**：ComputeDomain CR（`resource.nvidia.com/v1beta1`——W1 closeout errata：原记 `compute-domain.nvidia.com` 是 DRA driver 名非 CR group，章 1.3 据 v0.5.1 api.go:27 纠正）→ per-domain DaemonSet 跑 `nvidia-imex` → ComputeDomainClique CR 发布 IP/clique/readiness → per-channel ResourceClaimTemplate（DeviceClass `compute-domain-default-channel.nvidia.com`）→ kubelet plugin 注入 `/dev/nvidia-caps-imex-channels/chan*` + `/imexd` socket mount。IMEX 官方指南：channel 字符设备须 admin mknod、重启不持久、`NVreg_CreateImexChannel0` 模块参数。GB200 NVL72 = 36 Grace + 72 Blackwell，72-GPU NVLink domain。
10. **CDI**：spec 版本 **1.1.0**（repo tag v1.1.2，v1.1.1/v1.1.2 仅 API 变更无 spec 变更——repo tag ≠ spec version）；K8S DevicePluginCDIDevices gate alpha 1.28→beta 1.29→**GA 1.31**；DRA 强制 CDI。toolkit 当前 **v1.20.2**（JIT-CDI 注入 MIG 管理 capability 设备、CUDA memory limits CDI hook 等）。

## 1. 核实通道与网络注记

- **GitHub core API**：会话初期可用（取得 k8s-device-plugin release/repo/HEAD），随后共享 IP 限流 403（`API rate limit exceeded for 120.245.76.148`）。fallback 成功。
- **raw.githubusercontent.com**：被挡（curl 000）。按预案未使用。
- **codeload.github.com tarball**：可用（HTTP 200），但 >~2.5MB 下载间歇性截断（k8s-device-plugin 2.4MB/dra-driver 2.5MB/gpu-operator 4.1MB 均 gzip unexpected EOF；**前置成员 README/CHANGELOG/docs/site 完整提取**，本报告引用内容均来自完整提取的前置文件；dcgm-exporter 1.9MB / CDI 82KB / NPD 2.7MB 完整 gzip -t 通过）。未执行任何下载代码。
- **github.com tags.atom / releases/latest 重定向**：可用，作为 release tag 与 repo 改名核实通道（API 限流替代）。commits.atom 本轮无输出（未取到除 device-plugin 外 HEAD；按任务要求 release tag 已足够）。
- **kubernetes.io / docs.nvidia.com**：curl 直连可达（HTML 属性无引号，链接提取用 `/usr/bin/grep -E`；正文提取 python3 -I 正则去标签）。
- **docs.google.com**：被挡（000）——device-plugin README 引用的 MIG 设计 Google Doc 不可达，MIG 策略语义以 README + GPU Operator 官方 docs 为准。
- 下载物隔离于 /tmp/cluster-r1-dl/（新目录），未运行其中任何代码。

## 2. 逐项证据

### 2.1 K8S device plugin 框架与 extended resources [C]

来源：kubernetes.io device-plugins 概念页 + manage-resources-containers + extended-resource-node + device-plugin-api-versions（均 200，2026-11-29）。

**框架 feature state**：device plugin 框架 Stable since v1.26（概念页 banner）。API 版本 v1beta1（兼容矩阵页）。

**注册/分配流程**（概念页原文要点）：
- kubelet 导出 `Registration` gRPC service；plugin 注册时发送：Unix socket 名、Device Plugin API 版本、ResourceName（须遵循 extended resource 命名 scheme，例 `nvidia.com/gpu`）。
- socket 硬编码路径 `/var/lib/kubelet/device-plugins`；kubelet 重启删除全部 socket，plugin 须监测 socket 删除并重新注册。
- serving 模式：`ListAndWatch(Empty) returns (stream ListAndWatchResponse)`（设备状态变化/消失时推送）；`Allocate(AllocateRequest) returns (AllocateResponse)`（容器创建时调用）；`GetPreferredAllocation`（可选，preferred 设备集）；`PreStartContainer`（注册期声明才调用）。
- AllocateResponse 含 0..n 个 ContainerAllocateResponse：annotations / device nodes / envvars / mounts / **fully-qualified CDI device names**。CDI 名处理需 `DevicePluginCDIDevices` gate（kubelet+apiserver）：alpha 1.28 → beta 1.29 → **GA 1.31**。
- unhealthy 设备：plugin 经 ListAndWatchResponse 上报，kubelet 减 allocatable 计数；已分配设备故障经 PodResources API 暴露。

**extended resources 规则**（manage-resources-containers 页）：
- 完全限定名，`kubernetes.io` 域保留；替代 Opaque Integer Resources。
- **只支持整数量**（3/3000m/3Ki 合法；0.5/1500m 非法）；**不可 overcommit，requests=limits**（只写 limits 即可）；不满足则 Pod PENDING。
- 节点级 advertise 两通道：device plugin，或 **PATCH `/api/v1/nodes/<node>/status`**，JSON-Patch `{"op":"add","path":"/status/capacity/example.com~1foo","value":"5"}`（`~1` = `/` 的 RFC 6901 JSON-Pointer 编码）；`status.allocatable` 由 kubelet 异步更新，scheduler 用 allocatable → patch 后有短暂调度延迟。
- 集群级 extended resources 由 scheduler extender 管理（`managedResources` + `ignoredByScheduler`）。
- **新增桥接**：「Extended resources allocation by DRA」——DeviceClass 设 `extendedResourceName` 后，匹配设备可用 pod extended resource 请求（DRAExtendedResource gate，见 §2.3）。

**PodResources API（监控/拓扑集成）**：
- `List`：Stable since v1.28；`GetAllocatableResources`：Stable since v1.28（含 topology info，CPU 对齐用法示例）；`Get`：概念页写 Beta since v1.34（gate 表 KubeletPodResourcesGet 已 Stable 1.36，见 §5-5）。
- `ResourceHealthStatus` gate：alpha 1.31–1.35，**beta 1.36 默认开**：pod container status 增 `allocatedResourcesStatus`（设备健康，如 over-temperature 事件）。
- KubeletPodResourcesDynamicResources（DRA 设备进 PodResources）：alpha 1.27–1.33 → beta 1.34–1.35 → **stable 1.36**。
- Topology Manager 集成：device plugin 经 GetAllocatableResources/TopologyInfo 提供 NUMA hint（§2.4）。

### 2.2 NVIDIA k8s-device-plugin [教学参照·官方实现 repo + C 官方 docs]

**锚**：`NVIDIA/k8s-device-plugin@v0.20.2`（release 2026-11-17，GitHub API）；HEAD `c22b0c894ebfdb779b6285ee980377032f28de3c`（2026-11-25，main）。README/CHANGELOG/docs 提取自 codeload tag tarball。

**MIG 策略**（README + GPU Operator gpu-operator-mig.html [C]）：
- `migStrategy: [none | single | mixed]`，默认 `none`。
- **none**：只暴露全 GPU。
- **single**：每个 MIG 设备暴露为 `nvidia.com/gpu`；**假设节点所有 GPU 切成相同尺寸分区**（GFD README：8 GPU×7 分区=56，`nvidia.com/gpu.count=56`，`gpu.product` 覆写为 `A100-SXM4-40GB-MIG-1g.5gb`，`nvidia.com/mig.strategy=single`）。
- **mixed**：按 profile 暴露 `nvidia.com/mig-<slice_count>g.<memory_size>gb`（如 `nvidia.com/mig-1g.10gb`）。
- Operator 侧经 ClusterPolicy `spec.mig.strategy`（JSON-patch 切换）+ **mig-parted** ConfigMap（all-disabled/all-enabled/all-1g.10gb/all-balanced，device-filter 支持混合卡型）。MIG 几何配置先于分配（MIG Manager）。
- v0.20.0：MIG profile 后缀 `-me`/`+me.all`/`+gfx` 暴露为独立 K8S 资源（#1807）；**packed/distributed 分配策略可配**（replicated 与 MIG 资源，#1621；distributed 平局优先不同物理 GPU，#1788）。

**time-slicing**（README）：
- `sharing.timeSlicing.resources[].replicas`：每 GPU 共享访问份数；8 GPU×replicas 10 → advertise 80 `nvidia.com/gpu`。
- `renameByDefault=true` → 资源名 `<name>.shared`；`failRequestsGreaterThanOne=true` 推荐（默认 false 保兼容）：请求 >1 失败 `UnexpectedAdmissionError`，pod 须手动删重建。
- **无隔离**：共享 GPU 的 workload 交错执行，各自可见全部 GPU 显存、同一 fault domain（一个 crash 全 crash）。
- 节点级统一（不可 per-GPU 配置）；可 time-slice 资源 = `nvidia.com/gpu` + mixed MIG 策略产生的资源（A100 40GB：mig-1g.5gb/2g.10gb/3g.20gb/7g.40gb；80GB：1g.10gb/2g.20gb/3g.40gb/7g.80gb）。

**MPS**（README）：
- **自 v0.15.0 实验性**；与 time-slicing **互斥**；**MIG 开启的设备不支持 MPS**；仅 `nvidia.com/gpu` 全 GPU。
- control daemon 管理：**空间分区**，显存按 replica 等分 + 计算容量限额（对比 time-slicing 无隔离）。repo 含 `cmd/mps-control-daemon`。
- 节点标签 `nvidia.com/gpu.sharing-strategy`（none/mps/time-slicing）、`nvidia.com/mps.capable`。

**CDI 支持**（README + docs/cdi.md）：
- `deviceListStrategy: [envvar | volume-mounts | cdi-annotations | cdi-cri]`，默认 envvar（NVIDIA_VISIBLE_DEVICES）。
- cdi-annotations：不需 NVIDIA Container Runtime，需 CDI-enabled 引擎；cdi-cri：走 CRI `CDIDevices` 字段。
- 前提：containerd ≥1.7 / CRI-O ≥1.24；**nvidia runtime 不得为 default runtime**（仍须安装可用）+ RuntimeClass `nvidia`；DCGM exporter 等 utility pod 同样须走 RuntimeClass。
- 解决容器更新后丢设备（`NVML: Unknown error`）问题。

**其他**：不请求 GPU 时容器暴露节点全部 GPU（README WARNING）；GFD（同 repo cmd/gpu-feature-discovery）经 NFD 打标签：`nvidia.com/gpu.{product,family,architecture?,count,memory,compute.major/minor,machine,replicas}` + **`nvidia.com/gpu.clique` = GPUFabric ClusterUUID + CliqueID**（例 `7b968a6d-c8aa-45e1-9e07-e1e51be99c31.1`，ComputeDomain 前提标签）；GFD 自称 beta until v1.0.0。CHANGELOG v0.20.2：toolkit bump v1.20.2、go-nvml v0.13.4-1；v0.20.0：Rubin 架构支持（#1909）、NFD chart v0.19.0。

### 2.3 DRA（Dynamic Resource Allocation）[C]

**版本矩阵（feature-gates 参考页权威表，逐行摘录）**：

| gate | alpha | beta（默认） | stable/GA |
| --- | --- | --- | --- |
| DynamicResourceAllocation | 1.30–1.31（off） | 1.32–1.33（off） | **1.34**；1.35 起锁死 |
| DRAAdminAccess | 1.32–1.33 | 1.34–1.35（on） | 1.36 |
| DRAPrioritizedList | 1.33 | 1.34–1.35（on） | 1.36 |
| DRAResourceClaimDeviceStatus | 1.32 | 1.33–1.36（on） | 1.37 |
| DRADeviceTaints | 1.33–1.35 | 1.36（on） | **1.37**（概念页：first available 1.33） |
| DRADeviceTaintRules | 1.35 | 1.36（off） | 1.37 |
| DRAExtendedResource | 1.34–1.35 | 1.36（on） | **1.37** |
| DRAPartitionableDevices | 1.33–1.35 | **1.36（on）** | — |
| DRAConsumableCapacity | 1.34–1.35 | **1.36（on）** | — |
| DRADeviceBindingConditions | 1.34–1.35 | 1.36（on） | — |
| DRAResourceClaimGranularStatusAuthorization | — | 1.36（on） | — |
| DRAListTypeAttributes | **1.36（off）** | — | — |
| DRANodeAllocatableResources / DRAResourcePoolStatus | 1.36（off） | — | — |
| DRAWorkloadResourceClaims | 1.36 | 1.37（off） | — |
| DRADerivedAttributes / DRADeviceCompatibilityGroups / DRAOptionalNodeOperations / DRAPartitionableDevicesType | **1.37（off）** | — | — |
| DRASchedulerFilterTimeout | 1.34（off） | — | — |

**API**（dra-api 页 + API 参考，均 200）：核心四 kinds 全在 **`resource.k8s.io/v1`**：
- **DeviceClass**（cluster-scoped，admin/driver 定义设备类别 + CEL 选择器；可设 `extendedResourceName` 桥接 extended resource）。
- **ResourceClaim**（namespaced，请求设备；可多 Pod/容器共享引用；`status.allocation` 由 scheduler 写）。
- **ResourceClaimTemplate**（per-Pod 自动生成 claim，生命周期绑定 Pod；PodGroup 变体需 DRAWorkloadResourceClaims）。
- **ResourceSlice**（driver 发布节点设备池：`spec.devices[]` attributes/capacity + `pool{name,generation,resourceSliceCount}`；partitionable 用 `sharedCounters`/`consumesCounters`）。
- 另有 DeviceTaintRule v1、ResourceClaimTemplate v1、ResourcePoolStatusRequest v1alpha3 API 参考页（200）。
- CEL 过滤 device.attributes/capacity；**first-fit + pool/slice 名字典序**评估（driver 可用命名控制优先级；kubeletplugin helper 自动处理）。
- **限制**：scheduler **不支持 DRA 资源抢占**（高优先级 Pod pending 等设备释放）；list-type/高级特性下 ResourceSlice ≤64 设备、每设备属性值总数 ≤48、derivedAttributes ≤32/request。
- adminAccess：须 namespace 标签 `resource.kubernetes.io/admin-access: "true"`（1.34 起新标签名）。

**流程**（how-dra-works 页）：driver 建 ResourceSlice → resourceclaim-controller 从 template 生成 claim → scheduler 过滤 slice/分配（写 claim.status.allocation）→ 调度 Pod → kubelet↔driver gRPC **NodePrepareResources / NodeUnprepareResources**（CDI 注入）；pre-scheduled Pod（spec.nodeName）绕过 scheduler 的坑与 KCM 补救。kubeletplugin 无缝升级（双版本共存）需 kubelet ≥1.33。

**与 device plugin 关系/迁移路径**：
- 概念页 benefits：CEL 细粒度过滤 / 设备共享（claim 引用）/ per-workload 设备配置 / DeviceClass 集中分类 / Pod 免写数量——对比 device plugin「per-container 请求、无共享、无表达式过滤」。
- **DRAExtendedResource（GA 1.37）**：DeviceClass.extendedResourceName → 存量 `nvidia.com/gpu` 请求语义可由 DRA 后端满足（向后兼容桥）。NVIDIA driver 侧：Operator docs「With Kubernetes v1.36, the driver also supports the extended resource names」；但**托管 gpu.nvidia.com DeviceClass 默认不设 extendedResourceName=nvidia.com/gpu**。
- Operator 层面迁移 = ClusterPolicy → GPUCluster 双轨互斥切换（§2.6）。

**运维/规模**（cluster-administration/dra 页 [C]）：RBAC 分 persona（DeviceClass/ResourceSlice 限 admin+driver；claim/template 给 workload operator）；driver DaemonSet liveness gRPC probe；drain 时 DRA driver 最后撤；**规模实测数字：100 节点、720 长驻 Pod（90% 饱和）+80 churn Pod（10%×10 轮）、job QPS 10 下 KCM QPS 75/Burst 150 可达非 DRA 同等指标**；监控 workqueue_adds_total{name="resource_claim"} 等。

**NVIDIA DRA driver**（`kubernetes-sigs/dra-driver-nvidia-gpu@v0.5.1`；docs site dra-driver-nvidia-gpu.sigs.k8s.io [C]）：
- 改名链：NVIDIA/k8s-dra-driver → NVIDIA/k8s-dra-driver-gpu → **kubernetes-sigs/dra-driver-nvidia-gpu**（两跳均 301 核实）。Helm OCI：`registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu`。
- 驱动名 `gpu.nvidia.com`，一节点一 pool；DeviceClass：**gpu.nvidia.com（全 GPU）/ mig.nvidia.com（MIG slice）/ vfio.gpu.nvidia.com（VFIO 直通）**，按 `type` 属性选择。
- ResourceSlice 属性：architecture/brand/productName/uuid/cudaComputeCapability(version)/cudaDriverVersion/driverVersion/addressingMode(HMM)/`resource.kubernetes.io/pciBusID`/`pcieRoot`；MIG 加 parentUUID/profile（如 1g.5gb）；capacity：memory（40Gi），MIG-capable 卡加 multiprocessors/copyEngines/decoders/encoders/jpegEngines/ofaEngines。
- **前提矩阵**（prerequisites.md）：GPU 分配 K8S **≥v1.34.2**；ComputeDomains ≥v1.32（推荐 1.34.2+；1.32/1.33 须手开 gate+API group）；driver 直装 ≥565（GPU）/≥570.158.01（CD），Operator v25.10.0+ 用 ≥580；toolkit ≥1.18.0；**CDI 必须**（containerd ≥2.0 / CRI-O ≥1.27 默认开）；NFD ≥0.18.2、GFD ≥0.18.0（CD 需 `nvidia.com/gpu.clique` 标签）。硬件：全 GPU/time-slicing/VFIO=数据中心卡；MPS multiUser=V100+；MIG=Ampere+；**ComputeDomains=Grace Blackwell MNNVL（HGX GB200 NVL72 / GB300 NVL72）**。
- **driver feature gates**（reference/feature-gates.md）：TimeSlicingSettings/MPSSupport/PassthroughSupport/DynamicMIG/NVMLDeviceHealthCheck/DeviceMetadata/FabricManagerPartitioning=Alpha off；IMEXDaemonsWithDNSNames/ComputeDomainCliques/CrashOnNVLinkFabricErrors=Beta on。互斥：DynamicMIG×{Passthrough,NVMLHealth,MPS}；Passthrough×NVMLHealth。DynamicMIG 在 K8S 1.34–1.35 需 DRAPartitionableDevices（1.36+ 默认开）。FabricManagerPartitioning：单节点 NVL 系统 FM 分区管理，FABRIC_MODE=1，Prepare 要求分配 GPU 集精确匹配 FM 分区（`gpu.nvidia.com/partitionN` matchAttribute）。
- **maturity（Operator docs 表，引 driver v0.5.1）**：ComputeDomains=GA 启用；全 GPU+既有 MIG 分配=GA 常开；ConsumableShares/DeviceMetadata/DynamicMIG/MPSSupport/NVMLDeviceHealthCheck/PassthroughSupport/TimeSlicingSettings=Alpha 禁用。
- ConsumableShares：实现 K8s consumable capacity（scheduler 记账共享），需 env `CONSUMABLE_SHARES`=memory|unlimited|正整数；与 MPS 互斥；K8S 1.34/1.35 需 DRAConsumableCapacity gate。
- 已知问题：Ampere（A100/A30）MIG 模式切换需 GPU reset → DynamicMIG 下 DRA validator/DCGM Exporter pod pending（issue #1580）。

### 2.4 Topology Manager / NUMA / CPU pinning / GPU-NIC affinity [C]

**Topology Manager**（tasks/administer-cluster/topology-manager/，200）：
- **Stable since v1.27**；kubelet 组件，协调 Hint Providers（CPU Manager/Device Manager/Memory Manager）的 NUMA bitmask + preferred  hint。
- scope：`container`（默认）/`pod`（topologyManagerScope；pod 全容器对齐单 NUMA 或公共 NUMA 集，按 effective requests/limits 公式）。
- policy（`--topology-manager-policy`）：**none（默认）/best-effort/restricted/single-numa-node**。restricted/single-numa-node 不满足 → **pod admission failure，Terminated，scheduler 不重调度**（须 Deployment/ReplicaSet 或外部控制环重建）。
- policy options（TopologyManagerPolicyOptions gate stable 1.32）：**prefer-closest-numa-nodes**（GA 1.32；1.37 起默认可见；best-effort/restricted 偏好 NUMA 距离短的集合）、max-allowable-numa-nodes。
- 对齐所有 QoS class 的 Pod；CPU 对齐需 CPU Manager static，内存/hugepages 对齐需 Memory Manager。Windows 支持 alpha 1.32（WindowsCPUAndMemoryAffinity）。

**CPU Manager**（cpu-management-policies/，200）：
- **Stable since v1.26**；policy none（默认，CFS quota）/static。
- static：共享池=全 CPU−kube-reserved/system-reserved（**--reserved-cpus 显式列表优先**）；**Guaranteed Pod + 整数 CPU request** 的容器获独占 CPU（按物理核升序分配）；fractional Guaranteed 与 Burstable/BestEffort 留共享池；state file `cpu_manager_state`；reconcile 周期默认=node-status-update-frequency。
- static options（live docs）：full-pcpus-only（GA，1.33+）、distribute-cpus-across-numa（beta，1.33+）、align-by-socket（alpha，1.25+）、distribute-cpus-across-cores（alpha，1.31+）、strict-cpu-reservation（GA，1.35+）、prefer-align-cpus-by-uncorecache（GA，1.36+）。
- CPUManagerPolicyOptions gate stable 1.33；Memory Manager gate stable 1.32。

**GPU-NIC affinity 两代机制**：
- device-plugin 时代：Topology Manager hint 对齐（device plugin GetAllocatableResources 返回 TopologyInfo）+ GFD 标签 nodeSelector。
- **DRA 时代（标准属性页 [C]，200）**：`resource.kubernetes.io/numaNode`（scalar=sysfs numa_node；list 形式需 DRAListTypeAttributes：物理 NUMA + 同 socket 最小 ACPI SLIT 距离节点，EPYC 例 [5,4,6,7]；matchAttribute 做集合交；numa_node=-1 不发布）、`pciBusID`（扩展 BDF）、`pcieRoot`（`pci<domain>:<bus>`，同 PCIe root 共置最低延迟）。helper 库 `k8s.io/dynamic-resource-allocation/deviceattribute`（GetNUMANodeAttributeByPCIBusID 等）。
- **DRADerivedAttributes（alpha 1.37）官方示例即 GPU-NIC NUMA 对齐**：gpu driver 发 `numa`、nic driver 发 `numaNode`，claim 内 CEL 派生 `derived/numa` 虚拟属性 + matchAttribute 跨 driver 对齐（无需 driver 约定同名）。
- DistinctAttribute 约束（consumable capacity 引入）：多设备按属性分散（官方例：跨 NUMA 分布优化内存带宽）。
- 相邻新方向（仅登记，不展开）：TopologyAwareWorkloadScheduling（alpha 1.36，Workload 拓扑感知调度）、GenericWorkload（beta 1.37 off）/CompositePodGroup（alpha 1.37）/PodGroup API + DRAWorkloadResourceClaims（beta 1.37 off，PodGroup 级 claim 共享）——gang scheduling 与 DRA 的合流，cluster 维度调度章候选素材。PodLevelResources beta 1.34；PodLevelResourceManagers alpha 1.36/beta 1.37 off（新 resource-managers 概念页 200）。

### 2.5 GB200 NVL72 / IMEX / ComputeDomain 编排 [C]

**NVIDIA Multi-Node NVLink Systems docs**（docs.nvidia.com/multi-node-nvlink-systems/index.html，200）：
- GB200 NVL72：**36 Grace CPU + 72 Blackwell GPU，72-GPU NVLink domain，rack-scale 液冷**。
- 子文档：NVIDIA IMEX Guide、GB200 NVL Partition User Guide v1.2/v1.0。

**IMEX Guide**（imex-guide/index.html + gettingstarted/deployment/connections/imexchannels.html，均 200）：
- IMEX = Internode Memory Exchange：NVLink 多节点部署中跨 OS domain 的 GPU memory export/import（NVLink P2P）与共享内存操作。
- `nvidia-imex` systemd daemon + `nvidia-imex-ctl` 查询工具；**CUDA 13.5 / driver 620.* 起 nvidia-imex 独立版本系 2.0.0.***（libnvidia-imex.so.*），此前版本随 driver。
- 配置：`/etc/nvidia-imex/config.cfg`（安装器建）+ `nodes_config.cfg`（**不自动建**，admin 填 IMEX domain 内每节点 IP/hostname）。
- 支持平台：GB200 NVL72（x86_64/aarch64）；DGX OS 预装，HGX 须从 CUDA 网络仓库装 `nvidia-imex-<driver-branch>`；启动时校验内核 driver 栈兼容性，不兼容即 abort。
- **IMEX channels**（imexchannels.html）：IMEX domain 内多用户显存隔离的 GPU driver 特性；字符设备 `nvidia-caps-imex-channels`，节点 `/dev/nvidia-caps-imex-channels/channelN`（N=minor）；**默认不创建**，admin mknod（major 从 /proc/devices 查，例 234）；**重启不持久**；`NVreg_CreateImexChannel0`=1 时 open kernel module 加载自动建 channel0（默认 0）；无 channel 则依赖的 CUDA API 报 insufficient permission。

**K8S 编排 = ComputeDomain**（dra-driver v0.5.1 docs site concepts/compute-domains.md + architecture.md [C]）：
- CR group `resource.nvidia.com`（v1beta1；W1 closeout errata：`compute-domain.nvidia.com` 是 channel 设备的 DRA driver 名，非 CR group，章 1.3 据 api.go:27 核实）；CD 保证域内 Pod MNNVL 可达 + 域外隔离；**CD 生命周期随 workload（ephemeral），placement 跟随 workload**。
- 流程：compute-domain-controller watch CD → **per-domain DaemonSet**（每节点 daemon pod 跑 nvidia-imex）→ daemon 经 **ComputeDomainClique CR** 发布 IP/clique 成员/readiness → controller 建 **per-channel ResourceClaimTemplate** → workload pod claim channel（DeviceClass `compute-domain-default-channel.nvidia.com`）→ compute-domain-kubelet-plugin 注入 `/dev/nvidia-caps-imex-channels/chan*` + `/imexd` socket mount。
- 「If you've heard about IMEX: this DRA driver orchestrates IMEX primitives (daemons, domains, channels) under the hood.」（README）
- 相关 gate：IMEXDaemonsWithDNSNames（Beta on，DNS 名替代裸 IP）、ComputeDomainCliques（Beta on）、CrashOnNVLinkFabricErrors（Beta on，fabric 错误时 crash 而非降级非 fabric 模式）。
- 边界注：NVLink/MNNVL 硬件机制本身归 gpu P7/P10；此处只覆盖 K8S CR/daemon/channel 编排。compute-domains.md 提及「H100 NVLink configurations」与 prerequisites 的 Grace Blackwell 限定不一致（§5-3）。

### 2.6 nvidia-container-toolkit / CDI / GPU Operator [C + 教学参照 repo]

**CDI 规范**（`cncf-tags/container-device-interface@v1.1.2` tarball SPEC.md，完整提取）：
- **spec 版本 1.1.0**（repo tag v1.1.2；v1.1.1/v1.1.2 无 spec 变更仅 specs-go API 变更——**引用时区分 repo tag 与 spec version**）。
- 机制：vendor JSON（well-known path `/etc/cdi/vendor.json`）描述对容器 OCI spec 的 edits（deviceNodes/mounts/env/hooks/annotations/AdditionalGIDs/NetDevices…）；runtime 读 JSON 校验并变换 OCI spec；两流程：设备安装写 JSON / runtime `--device vendor.com/class=name` 注入。
- 版本史：v0.3.0 初版 → v0.5.0 HostPath → v0.6.0 Annotations → v0.7.0 IntelRdt+AdditionalGIDs → v1.0.0 minimum-version 逻辑移 specs-go → **v1.1.0 NetDevices + IntelRdt Schemata/EnableMonitoring**。spec 加载遇未知字段/高于声明的 minimum version 即失败。
- CNCF TAG-Runtime 项目页 tags.cncf.io/container-device-interface 301 → GitHub repo。
- K8S 侧：DevicePluginCDIDevices GA 1.31（§2.1）；DRA 设备注入强制 CDI（driver 前提）；containerd ≥1.7/CRI-O ≥1.24 CDI-capable（device-plugin docs），containerd ≥2.0/CRI-O ≥1.27 默认启用（dra-driver prerequisites）。

**nvidia-container-toolkit**（`NVIDIA/nvidia-container-toolkit@v1.20.2`，tags.atom）：
- 组成：libnvidia-container 库 + runtime 工具链（README）；官方 docs overview/install-guide 200。
- CHANGELOG v1.20.x：JIT-CDI 注入 MIG 管理 capability 设备；CUDA memory limits CDI hook；R615 ucode_*.bin firmware 进 CDI spec；nvidia-cdi-refresh.service 排序；driver params 只读挂载；go-nvml v0.13.4-1。
- 与 device-plugin 版本耦合：k8s-device-plugin v0.20.2 CHANGELOG bump toolkit v1.20.2。

**GPU Operator**（`NVIDIA/gpu-operator@v26.7.3`，tags.atom；docs overview/platform-support/dra-intro-install/gpu-operator-mig 均 200）：
- 定位：operator framework 自动化 GPU 节点软件栈 lifecycle，**一切容器化（含 driver）**，标准 OS 镜像 + 容器换组件。
- **组件清单（overview 许可表，14 项）**：GPU Operator（Helm chart Apache-2.0 + image）、NVIDIA GPU Driver、NVIDIA Container Toolkit、NVIDIA Kubernetes Device Plugin、NVIDIA MIG Manager for Kubernetes（mig-parted）、Validator for NVIDIA GPU Operator、NVIDIA DCGM、NVIDIA DCGM Exporter、NVIDIA Driver Manager for Kubernetes、NVIDIA KubeVirt GPU Device Plugin、NVIDIA vGPU Device Manager、NVIDIA GDS Driver、NVIDIA Confidential Computing Manager for Kubernetes、NVIDIA GDRCopy Driver。正文另提 GFD 自动节点标签（NFD 依赖）。
- **双轨**：ClusterPolicy（device-plugin 轨）vs **GPUCluster（DRA 轨，cluster-scoped singleton，名必须 `gpu-cluster`，Helm `gpuCluster.deployCR=true`）互斥**。GPUCluster 管：gpu/mig/vfio DeviceClass 分配能力（常开；VFIO 需 alpha gate）、ComputeDomain controller+kubelet plugin（默认开可关）、**DRA validator（用 ResourceClaim 分配 GPU 验证可用性）**、DCGM Exporter（默认开）、standalone DCGM（默认关）。
- DRA vs device-plugin 能力对比表（dra-intro-install.html）：CEL 属性选择 vs 计数+标签；DynamicMIG（alpha）按 claim 建 MIG vs MIG Manager 预配置；ConsumableShares/time-slicing/MPS（alpha）vs replicas advertise；**ComputeDomain API 仅 DRA 轨有**；健康：alpha NVMLDeviceHealthCheck vs Device Plugin API unhealthy 上报。
- 平台支持（platform-support.html）：**K8S 1.33—1.37**（Ubuntu 26.04/24.04、OpenShift、VKS、RKE2、K3s、k0s、MicroK8s、NKP 等）。
- Roadmap（README）：NVIDIADriver CRD 升 GA；DRA driver 深度集成（v26.7.3 已落地 GPUCluster 轨）。
- 限制（dra-intro-install）：DRA 无抢占；CDI runtime 前提；托管 DeviceClass 默认不设 extendedResourceName；Ampere DynamicMIG reset 问题（#1580）。

### 2.7 DCGM exporter 指标族 / GPU 健康检查 [C + 教学参照 repo]

**dcgm-exporter**（`NVIDIA/dcgm-exporter@4.9.0` tarball 完整；docs 已并入 DCGM 文档站）：
- etc/default-counters.csv（179 行）+ dcp-metrics-included.csv + **1.x-compatibility-metrics.csv**（旧名兼容）。
- **默认启用的 profiling（DCP）指标 5 个**：`DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`、`DCGM_FI_PROF_TENSOR_UTIL_RATIO`、`DCGM_FI_PROF_DRAM_UTIL_RATIO`、`DCGM_FI_PROF_PCIE_TX_BYTES`、`DCGM_FI_PROF_PCIE_RX_BYTES`（gauge）；注释掉：SM_UTIL_RATIO/SM_OCCUPANCY_RATIO/FP64/FP32/FP16/NVLINK_TX/RX 及 *_TOTAL counter 族。
- 新命名带单位后缀：SM_CLOCK_HERTZ/MEMORY_TEMP_CELSIUS/GPU_TEMP_CELSIUS/BOARD_POWER_WATTS/GPU_ENERGY_JOULES_TOTAL（counter，driver reload 以来焦耳）。
- 版本耦合：须与配对 DCGM 版本运行（docs version-compatibility 节）；NGC 镜像 nvcr.io/nvidia/k8s/dcgm-exporter。

**DCGM field IDs**（docs.nvidia.com/datacenter/dcgm/latest/reference/field-identifiers.html，200；`NVIDIA/DCGM@v4.7.0` tags.atom）：
- **profiling 1001-1012**：1001 GR_ENGINE_UTIL_RATIO / 1002 SM_UTIL_RATIO / 1003 SM_OCCUPANCY_RATIO / 1004 TENSOR_UTIL_RATIO / 1005 DRAM_UTIL_RATIO / 1006 FP64_UTIL_RATIO / 1007 FP32_UTIL_RATIO / 1008 FP16_UTIL_RATIO / 1009 PCIE_TX_BYTES_PER_SECOND / 1010 PCIE_RX_BYTES_PER_SECOND / 1011 NVLINK_TX_BYTES_PER_SECOND（弃用）/ 1012 NVLINK_RX_BYTES_PER_SECOND（弃用）；1013 IMMA / 1014 HMMA / 1015 DFMA / 1016 INT_UTIL_RATIO；1017-1024 NVDEC0-7、1025+ NVJPG。
- **NVLink per-link 迁移**：L0-L17 固定字段保留历史 ID 但弃用；改用 `DCGM_FI_PROF_NVLINK_TX/RX_BYTES` + `DCGM_FE_LINK` 实体（单链路）或 GPU 实体（聚合）。
- 设备字段：140 MEMORY_TEMP_CELSIUS / 150 GPU_TEMP_CELSIUS / 155 BOARD_POWER_WATTS / 250 FB_TOTAL / 251 FB_FREE（弃用→1626 FB_FREE_BYTES）/ 252 FB_USED（弃用→1627 FB_USED_BYTES）/ 254 FB_USED_RATIO / 311 ECC_DBE_VOL_TOTAL / 393-396 ROW_REMAP_{UNCORRECTABLE_TOTAL,CORRECTABLE_TOTAL,FAILED,PENDING} / 1603 SM_CLOCK_HERTZ / 1611 GPU_ENERGY_JOULES_TOTAL。
- **profiling 机制**（user-guide/feature-overview.html，200）：DCGM 1.7 起生产支持；**默认采样 1Hz，最小 100ms**；dcgmproftester 测试负载；**admin 权限**（driver 418.43+，nv-hostengine 须 superuser）；**multiplexing**：硬件限制只能分组共采（例组 A.1=1002/1003/1004/1007，A.2=1006，A.3=1008，B.0=1005，C.0=1009/1010；V100 上 SM Activity|Occupancy 与 Tensor 不可共采，T4 可），高频采集会出 0；`dcgmi profile -l -i 0` 查分组；与 Nsight 等开发者 profiling 工具冲突，须 pause/resume 共存。
- 注意：feature-overview 页仍用旧字段名（PROF_GR_ENGINE_ACTIVE ID 1001），field-identifiers 页用新名——**ID 稳定、名字两系并存**（§5-4）。

**GPU 健康检查现状**：
- **node-problem-detector**（`kubernetes/node-problem-detector@v1.37.0` tarball 完整；最新 tag v1.38.0-alpha.1）：上游**无 GPU/NVML/XID 原生 problem daemon**（config/ 全列：kernel-monitor（无 Xid/NVRM 规则）、docker/containerd/kubelet health-checker、custom-plugin-monitor（ntp 示例，invoke_interval 30s/timeout 5s/concurrency 3）、network/iptables/system-stats 等；pkg 内 nvidia 命中仅 vendor 无关代码）。GPU 检查 = vendor 自供 custom plugin 脚本路径；NPD 报 NodeCondition（永久）/Event（临时），GKE/AKS 默认启用。
- **device-plugin 路径**：ListAndWatch unhealthy → allocatable 减；ResourceHealthStatus（beta 1.36）→ pod `allocatedResourcesStatus`。
- **DRA 路径**（driver docs gpu-health-checking.md [C]）：`NVMLDeviceHealthCheck`（Alpha，driver v0.4.0+，默认关）→ NVML event monitor → ResourceSlice **device taint**：XID fatal `gpu.nvidia.com/xid` NoSchedule / XID non-fatal None / `gpu.nvidia.com/gpu-lost` NoSchedule / `gpu.nvidia.com/unmonitored` None；**只用 None/NoSchedule，从不 NoExecute**；驱逐须 admin DeviceTaintRule（K8S DRADeviceTaintRules GA 1.37）。前提 DRADeviceTaints gate（1.34/1.35 默认关，1.36 默认开）。与 DynamicMIG/Passthrough/MPS 互斥。XID 码语义锚 docs.nvidia.com/deploy/xid-errors/（200；码表本身归 gpu 11.3）。
- Operator 路径：nvidia-operator-validator（ClusterPolicy 轨）/ DRA validator（GPUCluster 轨）做节点级分配验证；gRPC liveness probe 只报 kubelet plugin 可用性，DCGM 只报遥测——**均不提供 DRA 分配健康**（Operator docs 明示限制）。

## 3. 已核实锚点清单

### 3.1 repo@version（tag 核实通道：GitHub API / github.com tags.atom / releases 重定向；2026-11-29）

| repo | 当前 tag | 核实通道 | 备注 |
| --- | --- | --- | --- |
| NVIDIA/k8s-device-plugin | **v0.20.2**（2026-11-17） | API releases/latest 200 | HEAD c22b0c894ebfdb779b6285ee980377032f28de3c（2026-11-25，main）；tarball 部分截断但 README/CHANGELOG/docs 完整 |
| kubernetes-sigs/dra-driver-nvidia-gpu | **v0.5.1** | tags.atom | NVIDIA/k8s-dra-driver 与 NVIDIA/k8s-dra-driver-gpu 均 301 → 此 repo；VERSION 文件=v0.5.1 |
| NVIDIA/gpu-operator | **v26.7.3** | tags.atom | 版本系 26.7.x；tarball 截断但 README 完整 |
| NVIDIA/nvidia-container-toolkit | **v1.20.2** | tags.atom | CHANGELOG 完整提取 |
| NVIDIA/dcgm-exporter | **4.9.0** | tags.atom | tarball 完整（gzip -t OK） |
| NVIDIA/DCGM | **v4.7.0** | tags.atom | |
| cncf-tags/container-device-interface | **v1.1.2**（spec 1.1.0） | tags.atom | tarball 完整；specs-go/v1.1.1 子 tag |
| kubernetes/node-problem-detector | **v1.37.0**（最新 tag v1.38.0-alpha.1） | tags.atom | tarball 完整 |

### 3.2 K8S 官方 docs URL（curl 状态，2026-11-29）

| URL | code |
| --- | --- |
| https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/ | 200 |
| https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/ | 200 |
| https://kubernetes.io/docs/tasks/administer-cluster/extended-resource-node/ | 200 |
| https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/（旧） | 301 → 下行 |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/ | 200 |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/dra-api/ | 200 |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/dra-features/ | 200 |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/how-dra-works/ | 200 |
| https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/device-taints/ | 200 |
| https://kubernetes.io/docs/concepts/cluster-administration/dra/ | 200 |
| https://kubernetes.io/docs/concepts/security/hardening-guide/dynamic-resource-allocation/ | 200 |
| https://kubernetes.io/docs/tasks/configure-pod-container/assign-resources/allocate-devices-dra/ | 200 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-claim-v1/ | 200 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/device-class-v1/ | 200 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-slice-v1/ | 200 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource/resource-claim-template-v1/ | 200 |
| https://kubernetes.io/docs/reference/kubernetes-api/resource-resources/resource-claim-v1/（旧路径） | 404 |
| https://kubernetes.io/docs/reference/node/dra-standard-device-attributes/ | 200 |
| https://kubernetes.io/docs/reference/node/device-plugin-api-versions/ | 200 |
| https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/ | 200 |
| https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/ | 200 |
| https://kubernetes.io/docs/tasks/administer-cluster/cpu-management-policies/ | 200 |
| https://kubernetes.io/docs/tasks/administer-cluster/memory-manager/ | 200 |
| https://kubernetes.io/docs/concepts/resource-management/resource-managers/ | 200 |
| https://kubernetes.io/releases/ | 200（1.37.2 latest，2026-10-13；EOL 2027-10-28；1.36.6） |
| https://kubernetes.io/blog/2025/05/01/kubernetes-v1-33-dra-updates/ | 200 |

### 3.3 NVIDIA 官方 docs URL

| URL | code |
| --- | --- |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/platform-support.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-driver-configuration.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/imex.html（猜测路径） | 404 |
| https://docs.nvidia.com/multi-node-nvlink-systems/index.html | 200 |
| https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/index.html | 200 |
| https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/gettingstarted.html | 200 |
| https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/deployment.html | 200 |
| https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/connections.html | 200 |
| https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/imexchannels.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/overview.html | 200 |
| https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html | 200 |
| https://docs.nvidia.com/datacenter/dcgm/latest/reference/field-identifiers.html | 200 |
| https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-identifiers.html（旧路径） | 404 |
| https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html | 200 |
| https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html | 200 |
| https://docs.nvidia.com/deploy/xid-errors/index.html | 200 |
| https://docs.nvidia.com/deploy/nvml-api/index.html | 200 |
| https://docs.nvidia.com/deploy/nvml-api/group__nvmlEvents.html（driver docs 所引） | 404 |
| https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/ | 200 |
| https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/install/ | 200 |
| https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/concepts/compute-domains/ | 200 |
| https://tags.cncf.io/container-device-interface | 301 → github.com/cncf-tags/container-device-interface |
| https://docs.google.com/document/d/1mdgMQ8g7WmaI_XVVRrCvHPFPOMCm5LQD5JefgAh6N8g（MIG 设计 doc） | 000（被挡） |

## 4. 章节设计相关要点（建议）

1. **章节切分候选**（平台编排层内部 seam）：① extended resources + device plugin 框架（注册/Allocate/ListAndWatch/PodResources，整数资源账）；② NVIDIA device-plugin 策略面（MIG none/single/mixed、time-slicing/MPS 共享、CDI 注入、GFD 标签）；③ DRA（API 四 kinds + CEL + scheduler 流程 + gate 版本矩阵 + driver 生态）；④ 节点拓扑对齐（Topology/CPU/Memory Manager + DRA 标准属性 GPU-NIC affinity）；⑤ GPU Operator lifecycle（容器化组件栈 + ClusterPolicy/GPUCluster 双轨）；⑥ MNNVL/IMEX 编排（ComputeDomain CR 全链）；⑦ 可观测与健康（DCGM 指标族 + field ID + 三条健康路径 + NPD 负结果）。
2. **与 gpu 维度的指针 seam**（纯指针零展开）：MIG GI/CI 硬件分区 → gpu 11.1；XID 码表/ECC/row-remap 硬件语义 → gpu 11.3（本章只讲 K8S taint 映射与 DCGM 字段暴露）；NVLink/MNNVL 硬件 → gpu 7.x/10.x（本章只讲 IMEX daemon/channel/CR 编排）；DCGM profiling 的 roofline/profiling 方法论 → gpu 11.2（本章只讲 exporter 指标族与采集限制）。
3. **版本 pin 建议**：K8S docs v1.37（stable 1.37.2）；k8s-device-plugin v0.20.2；dra-driver-nvidia-gpu v0.5.1；gpu-operator v26.7.3；toolkit v1.20.2；CDI spec 1.1.0（repo v1.1.2）；dcgm-exporter 4.9.0 / DCGM v4.7.0；NPD v1.37.0。
4. **数值脊柱候选**：8 GPU×10 replicas=80 advertise；single 策略 8×7=56 MIG 设备；extended resource 整数约束（1500m 非法）；DRA 限额 48 属性值/64 设备/32 derived；规模实测 100 节点/720+80 Pod/QPS 75/Burst 150；profiling 1Hz 默认/100ms 最小；field ID 1001-1012 与 1626/1627/1603/1611 新旧映射；GB200 NVL72=36 Grace+72 Blackwell。
5. **叙事主线建议**：「计数式分配（device plugin）→ 声明式结构化分配（DRA）」演进，以 DRAExtendedResource（GA 1.37）+ GPUCluster/ClusterPolicy 双轨为迁移桥；健康路径从「节点级 NPD/custom plugin」到「设备级 device taint」的粒度细化。
6. **证据分级建议**（沿 gpu W0 约定）：kubernetes.io docs / docs.nvidia.com / dra-driver docs site = [C]；CDI SPEC.md@tag = [C]（规范文本）；NVIDIA/k8s-device-plugin、gpu-operator、dcgm-exporter、NPD 等 repo（README/CHANGELOG/CSV@pinned tag）= 教学参照·官方实现；feature-gates 表为版本断言唯一权威锚（banner 措辞冲突时以表+概念页 first-available 互证）。

## 5. 不确定项 / 开放问题

1. **DRA GA 版本措辞差**：概念页 banner「Stable since v1.35」（锁死口径）vs feature-gates 表「Stable 1.34」+ dra-driver 文档「Kubernetes 1.34+ / enabled by default in v1.34」。建议章节表述「resource.k8s.io/v1 于 v1.34 GA，v1.35 起 gate 锁死」，双引 gate 表与 driver docs。
2. **dra-driver README 滞后**：v0.5.1 tarball README 仍写「GPU 分配侧非官方支持、GPU kubelet plugin Helm 默认禁用」，与同 tag docs site（全 GPU/静态 MIG 默认启用）及 Operator docs（GA、always enabled）冲突。裁定建议：以 docs site + Operator docs 为准，README 视为 stale；章节不引 README 该句。
3. **ComputeDomain 硬件范围措辞**：compute-domains.md 写「GB200 NVL72 or H100 NVLink configurations」，prerequisites 表限定 Grace Blackwell MNNVL（GB200/GB300 NVL72）。以 prerequisites 为准；H100 句存疑待 NVIDIA 澄清。
4. **DCGM 名字两系并存**：field-identifiers 页新名（*_UTIL_RATIO/*_PER_SECOND）vs feature-overview 页旧名（*_ACTIVE）vs exporter CSV（PROF_PCIE_TX_BYTES，而 field-identifiers 称该名弃用→PER_SECOND）。**field ID 是稳定锚**；章节建议以 ID 为主键、新旧名对照表呈现，并注 exporter 别名映射待核（未逐行核 exporter 源码映射表）。
5. **PodResources Get banner 滞后**：device-plugins 页「Beta since v1.34」vs gate 表 KubeletPodResourcesGet Stable 1.36。以 gate 表为准。
6. **DRADeviceTaints gate 表行重叠**：beta 行 Until=1.37 与 stable Since=1.37 重叠（表印刷瑕疵）；概念页明确 GA 1.37、first available 1.33。以概念页为准。
7. **网络/核实缺口**：GitHub API 共享 IP 限流（除 device-plugin 外 repo 元数据/HEAD 未取，release tag 已足）；codeload 大 tarball 截断（引用文件均完整提取，但未逐行核 vendor 深层代码）；MIG 设计 Google Doc 被挡；NVML events API 页 404（index 200 可替代）；commits.atom 无输出。
8. **GPU Operator 版本系过渡**：dra-driver prerequisites 引「Operator v25.10.0+」而当前 tag v26.7.3——25.10→26.7 版本系切换细节未核（不影响 K8S 1.33–1.37 支持矩阵结论）。
9. **未展开项（边界外/后续波次）**：TopologyAwareWorkloadScheduling/GenericWorkload/PodGroup gang-DRA 合流（调度章素材）；sandbox device plugin/Kata/KubeVirt/vGPU Manager（Sandbox 章素材，本轮仅登记组件名）；NFD repo 版本（dra prereq ≥0.18.2、device-plugin chart v0.19.0 已录，未独立核 NFD tag）；dcgm-exporter 与 DCGM 4.7.0 的精确配对表（docs version-compatibility 节未逐行核）。

## 6. 产出与合规

- 唯一产出文件：本文件（新建）。未修改任何已有文件，未 git commit，未派 subagent。
- 下载物 /tmp/cluster-r1-dl/（会话临时目录，非 repo 内）；未运行下载代码；grep 一律 /usr/bin/grep。
