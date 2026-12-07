# 1.3 DRA 与拓扑感知分配（DRA and Topology-Aware Allocation）

> 「2 张同 NUMA node 的 GPU，配 2 张同 PCIe root 的 NIC」——这句话能写进 K8S 资源请求吗？本章在 1.1（device plugin 整数资源模型）与 gpu 7.1/7.2（NVLink 域事实 / NUMA min 计算，不重推）的基础上讲五块平台内容：DRA 结构化分配 API 与流程（GA 1.34 / 1.35 起常开，resource.k8s.io/v1 四 kinds）、NVIDIA dra-driver v0.5.1 能力成熟度与前提矩阵、Topology Manager NUMA 准入不变式、GPU-NIC affinity 标准属性（numaNode/pciBusID/pcieRoot + matchAttribute）、IMEX ComputeDomain 编排链（GB200 NVL72） | 前置：1.1（extended resources / Allocate / CDI）、1.2（MIG strategy）、gpu 7.1 §4（NVLink 域）、gpu 7.2 §5（NUMA min 计算出处）；下游 1.4（Operator 双轨）、2.1（gang）、2.3（跨节点拓扑放置）、3.4（device taint → 故障编排） | 锚点：K8S DRA docs（[Kubernetes, k8s-dra](../references.md)，[C] 官方规格披露·一手权威）、dra-driver-nvidia-gpu v0.5.1（[Kubernetes SIGs / NVIDIA, dra-driver-nvidia-gpu](../references.md)，教学参照 + 官方实现）、Topology Manager 与标准属性 docs（[Kubernetes, k8s-topology-manager](../references.md)，[C]）、IMEX guide（[NVIDIA, imex-guide](../references.md)，[C]）、GPU Operator docs（[NVIDIA, gpu-operator-docs](../references.md)，[C]）——官方 docs 与 repo tag 2026-11-29 一手核实

## 1. 三个问题与本章设定

device plugin 的请求语言是一个整数：`nvidia.com/gpu: 2`（1.1）。这个整数能表达「要 2 张卡」，但能表达「这 2 张卡必须在同一个 NUMA node、且与容器绑定的 CPU 同 socket」吗？DRA（Dynamic Resource Allocation，动态资源分配）GA 之后，分配决策由谁写、写在哪、容器怎么拿到设备？GB200 NVL72 的 72-GPU NVLink 域跨了节点，workload 在 K8S 上怎么获得跨节点显存直通？本章回答这三个问题：请求语言的表达力边界在哪、结构化分配的 API 与流程是什么、节点内拓扑对齐与跨节点 NVLink 域各由哪个平台机制承载。

**本章设定**：K8S **1.37**（docs v1.37，最新 stable 1.37.2）；NVIDIA DRA driver **v0.5.1**（kubernetes-sigs/dra-driver-nvidia-gpu）；GPU Operator **v26.7.3**。节点主平台 **HGX H100 8-GPU 双 socket NUMA（Non-Uniform Memory Access，非一致内存访问）**（gpu 7.2 已讲：PCIe Gen5 x16 单向 64 GB/s，inter-socket 有效带宽取教学假设 40 GB/s）；MNNVL（Multi-Node NVLink，多节点 NVLink）平台取 **GB200 NVL72**（36 Grace CPU + 72 Blackwell GPU，72-GPU NVLink 域，[NVIDIA, imex-guide](../references.md)，[C]）。workload 设定：每 rank 1 GPU 的训练作业，H2D（host-to-device，host 内存到 GPU 显存）数据加载密集。

符号区分（本书符号约定 §4.3）： $n$ = rank/GPU 数（本章 $n$ 就是 rank 数）； $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet GPU 总数 / 节点数（fleet 计数带下标，与 rank 数 $n$ 区分）； $n_{\mathrm{job}}$ = 作业需求 GPU 数（每 rank 1 GPU 时等于 $n$）； $\mathrm{BW}$ = 带宽（GB/s，按 $10^{9}$ B/s），下标 local / cross 标本地 / 跨 socket NUMA； $f$ = 本地对齐时 H2D 时间占比； $r_{\mathrm{H2D}}$ = 跨 socket 与本地 H2D 有效带宽之比——它是带宽比，不是 gpu 10.1 的收敛比（收敛比记 $r_{\mathrm{sub}}$，见 2.3）； $R_{\mathrm{slow}}$ = 错配后总时间比（training 7.4 的 $R$ 指重启成本，两个 $R$ 含义不同，这里的带 slow 下标）。全书 $N$ 表示参数量、 $B$ 表示 batch、 $T$ 表示序列长，沿用统一含义。

> **说明**：gpu 7.1 §4 的 NVLink 域事实（HGX 8-GPU 域 / NVL72 72-GPU 域）与 gpu 7.2 §5 的 NUMA min 计算（gpu 7.2 式 (4)，本章式 (1) 引用它）只核对引用，不重推。本章讲的是**分配策略**——把「避开跨 socket」从运维约定变成调度器/准入层可执行的约束，以及跨节点 NVLink 域的 CR 编排。

> **说明**：MIG 硬件切分见 gpu 11.1、平台 MIG strategy 见 1.2；NVLink/MNNVL 硬件机制见 gpu 7.x/10.x；XID 码语义见 gpu 11.3；跨节点拓扑放置（Kueue TAS / Volcano network-topology）见 2.3；gang 调度见 2.1。yaml 片段均标教学用；数值来自官方披露或显式教学假设（本书验证约定 §6.2），「实测」项讲机制、引官方披露，不是新跑 benchmark。

## 2. 从计数到声明：DRA API 与分配流程

device plugin 的整数请求缺的是**设备身份与属性**：整数只回答「几张」，不回答「哪几张、什么关系」；DRA 把设备属性发布成 API 对象，把约束写进请求本身。所谓 DRA，是指 K8S 以 `resource.k8s.io` API group 暴露设备池、以 CEL（Common Expression Language）表达式做设备选择与约束的结构化分配机制（[Kubernetes, k8s-dra](../references.md)，[C]）。

版本事实（feature-gates 参考页权威表，2026-11-29 核实）：**DynamicResourceAllocation gate 于 v1.34 GA（Stable），v1.35 起常开（不再可关）**；GA 的 API 是 `resource.k8s.io/v1` 四 kinds。概念页 banner 写「Stable since v1.35」，说的是 gate 常开的版本，与 gate 表 GA=1.34 存在措辞差——本书表述「v1.34 GA、v1.35 起常开」，双引 gate 表与 driver docs（「DRA enabled by default in v1.34 and later」）。GA 不等于全部子特性 GA，子特性各有自己的 gate 时间线：

| 子特性 gate | alpha | beta | GA |
| --- | --- | --- | --- |
| DynamicResourceAllocation（核心） | 1.30–1.31 | 1.32–1.33（默认关） | **1.34**，1.35 起常开 |
| DRAAdminAccess | 1.32–1.33 | 1.34–1.35（默认开） | 1.36 |
| DRAPrioritizedList | 1.33 | 1.34–1.35（默认开） | 1.36 |
| DRAPartitionableDevices | 1.33–1.35 | **1.36（默认开）** | — |
| DRAConsumableCapacity | 1.34–1.35 | **1.36（默认开）** | — |
| DRADeviceTaints | 1.33–1.35 | 1.36（默认开） | **1.37** |
| DRADeviceTaintRules | 1.35 | 1.36（默认关） | 1.37 |
| DRAExtendedResource | 1.34–1.35 | 1.36（默认开） | **1.37** |
| DRAResourceClaimDeviceStatus | 1.32 | 1.33–1.36（默认开） | 1.37 |
| DRADerivedAttributes / DRAListTypeAttributes | 1.37 / 1.36（默认关） | — | — |

四 kinds 的分工（定义即配例，API 参考页 2026-11-29 核实）：

- **DeviceClass**（cluster-scoped）：admin/driver 定义的设备类别 + CEL 选择器。正例：`gpu.nvidia.com` 类选择 `device.driver == "gpu.nvidia.com"` 的全 GPU；边界：workload 不能自建 DeviceClass（RBAC 限 admin/driver，§7）。
- **ResourceSlice**：driver 发布的节点设备池，`spec.devices[]` 带 attributes/capacity，`pool{name,generation,resourceSliceCount}` 组织。正例：一个 slice 列 8 张 H100，每张带 uuid/productName/pciBusID/numaNode 属性与 memory capacity。
- **ResourceClaim**（namespaced）：workload 的设备请求，可被多 Pod/容器共享引用；`status.allocation` 由 scheduler 写。正例：「2 张同 numaNode 的 GPU」（§5 yaml）。
- **ResourceClaimTemplate**：per-Pod 自动生成 claim 的模板，生命周期绑定 Pod。正例：Deployment 每副本各得一张独立 GPU，互不共享。

分配流程六步（how-dra-works 页，[Kubernetes, k8s-dra](../references.md)，[C]）：

```
┌────────────────┐  ┌─────────────────────┐  ┌──────────────────┐
│ DRA driver     │  │ resourceclaim-      │  │ kube-scheduler   │
│ (DaemonSet)    │  │ controller          │  │                  │
└───────┬────────┘  └──────────┬──────────┘  └────────┬─────────┘
        │ ① 发布 ResourceSlice  │ ② template → claim   │
        │   (设备池/属性/容量)   │   (per-Pod 生成)      │
        ▼                      ▼                      │
┌─────────────────────────────────────────────────┐   │
│ apiserver                                       │   │
│ ResourceSlice / ResourceClaim / DeviceClass     │◄──┘
└───────────────────────┬─────────────────────────┘ ③ CEL 过滤 slice
                        │                            ④ 分配，写
                        │                               claim.status.allocation
                        │ ⑤ Pod bind（spec.nodeName）
                        ▼
┌─────────────────────────────────────────────────┐
│ kubelet ⇄ driver gRPC                           │
│ ⑥ NodePrepareResources → CDI 注入设备节点/挂载   │
│    → 容器启动；删除时 NodeUnprepareResources 释放 │
└─────────────────────────────────────────────────┘
```

与 device plugin 的关键差异在 ④：**分配结果写在 claim 对象上**（scheduler 写 `status.allocation`），而不是 kubelet 本地 Allocate 响应；设备选择因此可以跨容器、跨 Pod 共享与约束。⑥ 的 CDI（Container Device Interface，容器设备接口）注入机制见 1.1/1.4——DRA 强制走 CDI。CEL 过滤按 **first-fit + pool/slice 名字典序**评估——driver 可用命名控制优先级（kubeletplugin helper 自动处理）。规模限制（docs 为准）：list-type 等高级特性下每 ResourceSlice ≤64 设备、每设备属性值总数 ≤48、derivedAttributes ≤32/request。

表达力边界在 1.1 命题 2 已以「两请求同一计数表示、合法分配集合不同」的见证证明（1.1 已证，不重做）；这里给它的**结构化重述**——把「表示碰撞」改写成「满足性对设备置换不变」，作为讨论 DRA 表达力的基线：

**命题 1**（计数语义的置换不变性，1.1 命题 2 的结构化重述）：extended resource 请求的满足性只依赖设备计数，对设备身份的任意置换不变；因此任何含设备属性约束的请求（如「2 张同 NUMA node 的 GPU」）都不能在 extended resource 请求语言中表达。

**证明**（三步：满足条件 → 置换不变 → 见证构造）：

1. **满足条件**：请求 $k$ 单位 `nvidia.com/gpu` 的 Pod 在节点可调度当且仅当 allocatable ≥ $k$（1.1 已讲），条件中不含设备身份/属性变量。
2. **置换不变**：对设备集合的任意双射 $\sigma$，allocatable 计数不变，故满足性不变。
3. **见证**：节点 2 NUMA node × 2 GPU，请求 2 GPU；分配 A = NUMA0 的 2 张，分配 B = 两 NUMA 各 1 张，两者都满足计数 2，请求语言无法区分 A/B；而属性约束「同 NUMA」对 A 成立、对 B 不成立，所以该约束不在请求语言的表达力内。∎

边界注（命题的另一侧）：命题 1 针对**请求语言**，不针对生态能力——device plugin 时代拓扑对齐靠带外机制（Topology Manager hint，§4）与节点标签 nodeSelector，`GetPreferredAllocation` 只表达偏好（advisory，不保证）；DRA 的做法是把约束搬进请求语言本身（CEL + matchAttribute，§5）。

> **坑**：以为 DRA 资源参与抢占。触发条件：高优先级 Pod 请求已被占用的 DRA 设备，期望像 CPU/memory 那样抢占低优 Pod；现象：scheduler **不支持 DRA 资源抢占**，高优 Pod 只能 pending 等设备释放（[Kubernetes, k8s-dra](../references.md)，[C]）；规避：DRA 设备的优先级治理走配额/准入层（2.2），或等 DRAPrioritizedList 类特性在请求内表达备选，不与原生抢占混用。

> **坑**：pre-scheduled Pod 绕过分配。触发条件：Pod 直接写 `spec.nodeName` 跳过 scheduler；现象：claim 无人写 `status.allocation`，kubelet 拿不到分配结果（how-dra-works 页明示此坑，KCM 有补救路径）；规避：DRA workload 一律走正常调度路径。

## 3. NVIDIA DRA driver v0.5.1：成熟度与前提矩阵

v0.5.1、两个 kubelet plugin（gpu-kubelet-plugin + compute-domain-kubelet-plugin）、驱动名 `gpu.nvidia.com`、一节点一 pool——这是 NVIDIA DRA driver 的当前版本事实（[Kubernetes SIGs / NVIDIA, dra-driver-nvidia-gpu](../references.md)，教学参照 + 官方实现，tag 2026-11-29 核实）。repo 改过两次名：NVIDIA/k8s-dra-driver → NVIDIA/k8s-dra-driver-gpu → **kubernetes-sigs/dra-driver-nvidia-gpu**，旧地址会重定向到新 org。

能力成熟度（GPU Operator docs maturity 表，明确引 driver v0.5.1，[NVIDIA, gpu-operator-docs](../references.md)，[C]）：

| 能力 | 状态 | 默认 |
| --- | --- | --- |
| ComputeDomains（MNNVL/IMEX 编排，§6） | **GA** | 启用（可关） |
| 全 GPU + 既有（静态）MIG（Multi-Instance GPU）设备分配 | **GA** | 常开 |
| ComputeDomainCliques / CrashOnNVLinkFabricErrors / IMEXDaemonsWithDNSNames | Beta（driver 参考页）/ GA enabled（Operator 表） | 启用 |
| DynamicMIG / MPSSupport / TimeSlicingSettings / PassthroughSupport / NVMLDeviceHealthCheck / ConsumableShares / DeviceMetadata | **Alpha** | 禁用 |

三个默认开的 CD 相关 gate 在两页官方文档里阶段标注不一致（Beta vs GA），但「默认开」一致；gate 阶段以 driver reference/feature-gates.md 为准（Operator docs 自身声明以 driver 参考页为权威）。alpha 项有互斥约束：DynamicMIG × {PassthroughSupport, NVMLDeviceHealthCheck, MPSSupport}、PassthroughSupport × NVMLDeviceHealthCheck、MPSSupport × NVMLDeviceHealthCheck（feature-gates.md 互斥表）。

> **坑**：拿 repo README 当成熟度事实源。触发条件：v0.5.1 tarball README 仍写「GPU 分配侧非官方支持、GPU kubelet plugin Helm 默认禁用」；现象：与同 tag docs site（全 GPU/静态 MIG 默认启用）及 Operator docs（GA、always enabled）直接冲突；规避：README 视为 stale，成熟度以 docs site + Operator docs 为准（本书核实，2026-11-29）。

前提矩阵（prerequisites.md，v0.5.1 tarball 逐行核实）：

| 前提 | GPU 分配 | ComputeDomains |
| --- | --- | --- |
| K8S | ≥v1.34.2 | ≥v1.32（推荐 1.34.2+；1.32/1.33 须手开 gate + API group） |
| NVIDIA driver（直装） | ≥565 | ≥570.158.01（Operator v25.10.0+ 用 ≥580） |
| container toolkit | ≥1.18.0 | ≥1.18.0 |
| CDI runtime | 必须（containerd ≥2.0 / CRI-O ≥1.27 默认开） | 同左 |
| NFD（Node Feature Discovery）/ GFD（GPU Feature Discovery） | NFD ≥0.18.2 | GFD ≥0.18.0，须产 `nvidia.com/gpu.clique` 标签 |
| 硬件 | 数据中心卡 | **Grace Blackwell MNNVL**（HGX GB200 NVL72 / GB300 NVL72） |

DeviceClass 三类按 `type` 属性选择：`gpu.nvidia.com`（全 GPU）/ `mig.nvidia.com`（MIG slice）/ `vfio.gpu.nvidia.com`（VFIO 直通，需 alpha PassthroughSupport）。ResourceSlice 携带的属性：architecture / brand / productName / uuid / cudaComputeCapability / driverVersion / addressingMode（HMM）/ `resource.kubernetes.io/pciBusID` / `pcieRoot`；MIG 设备加 parentUUID / profile（如 1g.5gb）；capacity 有 memory（如 40Gi），MIG-capable 卡加 multiprocessors/copyEngines 等计数。

静态 MIG 与 DynamicMIG 的分界正好接上 1.2：**静态** = MIG Manager 预配置几何（1.2），DRA 只分配已存在的 slice（GA）；**DynamicMIG**（alpha）= 按 claim 现场建 MIG 几何。Ampere（A100/A30）MIG 模式切换需 GPU reset，DynamicMIG 下会连带 DRA validator / DCGM Exporter pod pending（issue #1580，Operator docs 明示）——所以「动态」不是免费午餐，reset 窗口要算进运维成本。

请求全 GPU 的最小模板（driver v0.5.1 guide 形态，教学用，非生产配置）：

```yaml
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  namespace: training
  name: single-gpu
spec:
  spec:
    devices:
      requests:
        - name: gpu
          exactly:
            deviceClassName: gpu.nvidia.com
```

`requests[].exactly` 是当前 v1 API 形态（docs v1.37 与 driver v0.5.1 guide 一致）；DRAPrioritizedList（GA 1.36）另提供 `firstAvailable` 优先列表子请求——scheduler 按列表顺序尝试，第一个可满足的子请求胜出（DRA 尚无 scoring）。Pod 侧经 `spec.resourceClaims[].resourceClaimTemplateName` 引用模板、容器经 `resources.claims[].name` 消费（§5 完整例）。

## 4. Topology Manager：NUMA 对齐的准入不变式

跨 socket 的 H2D 拷贝慢在带宽取路径最小值。gpu 7.2 §5 已给出 min 瓶颈计算（本章只引用，不重推）：H2D 路径 = host DRAM → CPU 内存控制器 → root complex → PCIe x16 → GPU，host buffer 若分配在另一 socket 的 NUMA node，路径多一跳 inter-socket link，带宽取路径各段最小值：

$$
\mathrm{BW}_{\mathrm{H2D}} = \min\left(\mathrm{BW}_{\mathrm{PCIe}},\ \mathrm{BW}_{\mathrm{inter\text{-}socket}}\right) \qquad (1)
$$

**符号**： $`\mathrm{BW}_{\mathrm{PCIe}}`$ = GPU 所挂 x16 单向带宽（Gen5 = 64 GB/s）； $`\mathrm{BW}_{\mathrm{inter\text{-}socket}}`$ = 跨 socket 互连有效单向带宽。代入 gpu 7.2 教学假设（inter-socket 40 GB/s）：本地绑定理论上限 64 GB/s，跨 socket $\min(64, 40) = 40$ GB/s，只剩本地的 62.5%。gpu 7.2 的结论是运维约定——「H2D 密集负载要把 host buffer 绑到 GPU 本地 NUMA node」；本节回答平台问题：**这条约定怎么变成机器强制的准入条件？**

Topology Manager（stable v1.27）是 kubelet 组件，协调三个 Hint Provider——CPU Manager / Device Manager / Memory Manager——各自报 NUMA bitmask + preferred hint，取交集对齐（[Kubernetes, k8s-topology-manager](../references.md)，[C]）。policy 四档（`--topology-manager-policy`）：

| policy | 语义 | 不满足时 |
| --- | --- | --- |
| none（默认） | 不对齐 | — |
| best-effort | 尽力对齐 | 仍准入（可能错配） |
| restricted | 必须对齐 | **admission failure** |
| single-numa-node | 全部资源落单 NUMA node | **admission failure** |

scope 两档：`container`（默认）/ `pod`（全容器对齐单 NUMA 或公共 NUMA 集）。CPU 对齐的前提是 CPU Manager static policy：**Guaranteed Pod + 整数 CPU request** 的容器获独占 CPU（共享池 = 全 CPU − kube-reserved/system-reserved，`--reserved-cpus` 显式列表优先）；内存/hugepages 对齐需 Memory Manager（gate stable 1.32）。policy option `prefer-closest-numa-nodes`（GA 1.32）让 best-effort/restricted 偏好 NUMA 距离短的集合。

> **坑**：以为 admission failure 会触发重调度。触发条件：restricted/single-numa-node 下 Pod 资源请求在该节点无对齐解；现象：Pod 直接 Terminated（admission failure），**scheduler 不重调度**——它已经 bind 成功了，失败发生在 kubelet 准入；规避：靠 Deployment/ReplicaSet 或外部控制环重建 Pod，让它有机会落到别的节点（docs 明示此行为）。

错配的性能代价值多少？把 gpu 7.2 的带宽比翻译成端到端时间（min 式本身不重推）：

**命题 2**（错配端到端代价）：设 workload 在本地 NUMA 对齐时 H2D 时间占比为 $f$（ $0 \le f \lt 1$ ），跨 socket 与本地 H2D 有效带宽之比 $r_{\mathrm{H2D}} = 40/64 = 0.625$（gpu 7.2 教学假设），则全部 H2D 错配到跨 socket 后总时间比

$$
R_{\mathrm{slow}}(f) = (1-f) + \frac{f}{r_{\mathrm{H2D}}} = 1 + f\left(\frac{1}{r_{\mathrm{H2D}}} - 1\right) = 1 + 0.6\thinspace f \qquad (2)
$$

**证明**（两步：时间分解 → 带宽比代入）：

1. **时间分解**：总时间 = 计算时间 + H2D 时间。错配不改变计算时间，也不改变传输字节数，而时间 = 字节 ÷ 带宽，所以 H2D 时间乘 $1/r_{\mathrm{H2D}}$，占比 $f$ 变 $f/r_{\mathrm{H2D}}$，计算占比 $1-f$ 不变。
2. **带宽比代入**：代入 $r_{\mathrm{H2D}} = 0.625$： $1/r_{\mathrm{H2D}} - 1 = 0.6$，得式 (2)。∎

全数字代入： $f = 0.25$ 时 $R_{\mathrm{slow}} = 1.15$（慢 15%）； $f = 0.5$ 时 1.3（慢 30%）。算一个具体传输：传 10 GB（ $10^{10}$ B），本地 $10^{10}/(64 \times 10^{9}) = 0.15625$ s，跨 socket $10^{10}/(40 \times 10^{9}) = 0.25$ s，多 93.75 ms。（说明： $f$ 按本地对齐时的时间占比计； $r_{\mathrm{H2D}} = 0.625$ 取 gpu 7.2 教学假设，非官方披露值；式 (2) 算的是分配策略的收益，不是 min 式的重推。）

平台后果正是准入不变式的价值：best-effort 下错配是概率事件，作业「能跑但慢 15%」，监控难归因；single-numa-node 把错配概率压成 0-1 决策——**要么对齐（ $R_{\mathrm{slow}} = 1$ ），要么拒绝**，没有「可调度但慢」的中间态。代价是准入失败率上升（坑注：不重调度），所以策略选择是「性能确定性 vs 可调度性」的权衡，H2D 密集训练负载偏前者。

kubelet 配置片段（教学用，非生产配置）：

```yaml
apiVersion: kubelet.config.k8s.io/v1beta1
kind: KubeletConfiguration
topologyManagerPolicy: single-numa-node
topologyManagerScope: pod
cpuManagerPolicy: static
reservedSystemCPUs: "0-1"
```

## 5. DRA 拓扑属性：GPU-NIC affinity 的结构化表达

Topology Manager 对齐的是「容器资源落哪个 NUMA」；「2 张 GPU + 2 张 NIC，每对同 PCIe root」这种**设备间配对约束**，则靠 DRA 的标准设备属性 + 约束原语写进一个 claim（[Kubernetes, k8s-topology-manager](../references.md)，[C]，标准属性页 2026-11-29 核实）。

三个标准属性（domain `resource.kubernetes.io`）：

- **numaNode**：设备所属 NUMA node（scalar，来自 sysfs `numa_node`；`numa_node = -1` 不发布）。list 形式（物理 NUMA + 同 socket 最小 ACPI SLIT（System Locality Information Table）距离节点集，EPYC 例 [5,4,6,7]）需 DRAListTypeAttributes（alpha 1.36，默认关），matchAttribute 对 list 做集合交。
- **pciBusID**：扩展 BDF（Bus/Device/Function）地址，标识设备 PCIe 位置。
- **pcieRoot**：`pci<domain>:<bus>` 形式的 root complex 标识——**同 pcieRoot 共置 = 最低延迟路径**（GPU↔NIC 不经跨 root 跳转，gpu 7.2 §5 PCIe switch 段的平台侧表达）。

两个约束原语：**matchAttribute** 要求被约束设备集合的该属性类型与值全同（「同 NUMA」「同 PCIe root」）；**distinctAttribute** 要求值互异（官方例：跨 NUMA 分布优化内存带宽）。helper 库 `k8s.io/dynamic-resource-allocation/deviceattribute` 提供 GetNUMANodeAttributeByPCIBusID 等标准属性读取。

教学例：2 张同 NUMA node 的 GPU（教学用，非生产配置；形态对 v0.5.1 guide 与 v1 API 参考核实）：

```yaml
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: two-gpus-same-numa
  namespace: training
spec:
  spec:
    devices:
      requests:
        - name: gpus
          exactly:
            deviceClassName: gpu.nvidia.com
            count: 2
      constraints:
        - requests: ["gpus"]
          matchAttribute: "resource.kubernetes.io/numaNode"
---
apiVersion: v1
kind: Pod
metadata:
  name: trainer
  namespace: training
spec:
  resourceClaims:
    - name: gpus
      resourceClaimTemplateName: two-gpus-same-numa
  containers:
    - name: worker
      image: ubuntu:22.04
      command: ["bash", "-c", "nvidia-smi -L; sleep 9999"]
      resources:
        claims:
          - name: gpus
```

对照命题 1：计数语言下「2 GPU」无法区分同 NUMA 与跨 NUMA 分配；这里一行 `matchAttribute` 把约束写进请求，scheduler 在 ④（§2 流程）只产生满足约束的分配。收益量化即式 (2)：H2D 占比 $f = 0.25$ 的作业避免 15% 错配惩罚。

GPU-NIC 跨 driver 配对是同一原语的延伸：GPU driver 与 NIC driver 各自发布拓扑属性，claim 用 matchAttribute 对齐。两 driver 属性名不必相同——**DRADerivedAttributes**（alpha 1.37，默认关）允许 claim 内用 CEL 派生虚拟属性（如 `derived/numa`），官方示例恰是 gpu-nic-numa-alignment：gpu driver 发 `numa`、nic driver 发 `numaNode`，派生后 matchAttribute 跨 driver 对齐。device-plugin 时代的对应机制是 Topology Manager hint 对齐 + GFD 标签 nodeSelector（§4），表达力止于节点级标签，写不出 per-device 配对。

分层说明：本节是**节点内**设备级对齐（kubelet/scheduler 设备分配层）；**跨节点**的域/rail 放置（NVLink 域内优先、rail 对齐）归 2.3（Kueue TAS / Volcano network-topology-aware），两层约束叠加使用。

## 6. IMEX ComputeDomain：72-GPU NVLink 域的编排

GB200 NVL72 = 36 Grace CPU + 72 Blackwell GPU，一个 72-GPU NVLink 域（gpu 7.1 域事实；[NVIDIA, imex-guide](../references.md)，[C]）。域内任意 GPU 对走 NVLink，但跨节点显存访问要跨 OS domain——硬件机制（MNNVL/NVLink）归 gpu 7.x/10.x，本节只讲 K8S 怎么把「域内可达 + 域外隔离」编排出来。

所谓 IMEX（Internode Memory Exchange，节点间显存交换），是指 NVLink 多节点部署中跨 OS domain 的 GPU memory export/import 与共享内存操作（[NVIDIA, imex-guide](../references.md)，[C]）。

裸机形态的运维负担有三件：`nvidia-imex` daemon 每节点跑、`nodes_config.cfg` 须 admin 手填域内每节点 IP/hostname（安装器不自动建）、IMEX channel 字符设备 `/dev/nvidia-caps-imex-channels/channelN` **默认不创建**须 admin mknod 且**重启不持久**（`NVreg_CreateImexChannel0=1` 模块参数可让 open kernel module 加载时自动建 channel0）。多租户还要 channel 隔离显存——无 channel 则依赖的 CUDA API 报 insufficient permission。

K8S 编排 = **ComputeDomain** CR（driver v0.5.1，GA 默认开）。五步链（v0.5.1 tarball concepts/compute-domains.md 逐字核实）：

```
ComputeDomain CR（resource.nvidia.com/v1beta1）
      │ compute-domain-controller watch
      ▼
per-domain DaemonSet ── 每节点一个 nvidia-imex daemon pod
      │ daemon 发布 IP / clique 成员 / readiness
      ▼
ComputeDomainClique CR（driver namespace）
      │ controller 建 per-channel ResourceClaimTemplate
      ▼
workload Pod claim channel
（DeviceClass: compute-domain-default-channel.nvidia.com）
      │ compute-domain-kubelet-plugin NodePrepareResources
      ▼
容器注入 /dev/nvidia-caps-imex-channels/chan* + /imexd socket mount
      │ CUDA 跨节点显存 export/import
      ▼
域内 MNNVL 可达 + 域外隔离（生命周期随 workload，ephemeral）
```

两个 driver 名勿混（v0.5.1 api.go:27 与 helm 模板核实）：**CR API group 是 `resource.nvidia.com`**（ComputeDomain/ComputeDomainClique，v1beta1）；`compute-domain.nvidia.com` 是 **DRA driver 名**（channel 设备的 `device.driver`），`gpu.nvidia.com` 是 GPU driver 名。channel DeviceClass 的 CEL 选择器即 `device.driver == 'compute-domain.nvidia.com' && type == 'channel' && id == 0`。

ComputeDomain 最小例（v0.5.1 guide 形态，教学用，非生产配置）：

```yaml
apiVersion: resource.nvidia.com/v1beta1
kind: ComputeDomain
metadata:
  name: training-domain
spec:
  numNodes: 0
  channel:
    resourceClaimTemplate:
      name: imex-channel-0
```

三个 API 细节（computedomain.go 注释逐字，v0.5.1）：spec **immutable**（CEL 校验 `self == oldSelf`）；`numNodes` **已弃用**（下一 API 版本移除），默认 0；`channel.allocationMode` 取 Single（默认，恰一个 channel）/ All（域内全部 channel）。

> **坑**：以为 ComputeDomain 会等齐域内全部节点才放 Pod。触发条件：默认 `IMEXDaemonsWithDNSNames=true` 下 `numNodes: 0`；现象：各 IMEX daemon 立即启动、不等 peer，workload Pod 在本地 daemon 就绪后即放行——**域完整性不由平台保证**，workload 须自己实现并查询「多少 worker 在线」的 source of truth 再触发跨节点显存共享（api 注释逐字）；规避：成员完整性交给 gang 调度（2.1）/ rendezvous（3.2）层，ComputeDomain 只管 fabric 可达。`numNodes` 非零仅用于自动更新全局 Status（ready daemon 数 = numNodes 时 Ready），不 gate daemon 启动。

前提标签：ComputeDomain 要求 GFD 产 `nvidia.com/gpu.clique` 节点标签（= GPUFabric ClusterUUID + CliqueID，如 `7b968a6d-c8aa-45e1-9e07-e1e51be99c31.1`，k8s-device-plugin repo GFD 为准），workload 以 nodeAffinity 选域内节点。硬件范围以 prerequisites 为准：**Grace Blackwell MNNVL**（GB200/GB300 NVL72）；concepts 页「or H100 NVLink configurations」句与前提矩阵不一致，存疑待 NVIDIA 澄清（本书核实）。

域规模计算（放置决策的算术依据）：

$$
n_{\mathrm{domain}} = \left\lceil \frac{n_{\mathrm{job}}}{n_{\mathrm{GPU,domain}}} \right\rceil \qquad (3)
$$

**符号**： $n_{\mathrm{job}}$ = 作业需求 GPU 数； $n_{\mathrm{GPU,domain}}$ = 单 NVLink 域 GPU 数（HGX H100 = 8，NVL72 = 72）。全数字代入：NVL72 域是 HGX 8-GPU 域的 $72/8 = 9$ 倍；128-GPU 作业需 $\lceil 128/72 \rceil = 2$ 个域（144 槽位，利用率 $128/144 \approx 88.9\text{％}$）；144-GPU 作业恰 2 域满配。跨域流量只能走 NIC——域内 NVLink 与 NIC 线速的数量级差（H100 上 9×）见 gpu 7.2 §7，不重推；所以「作业尽量落单域」是 2.3 拓扑放置的目标函数输入，本节讲的是域本身的 CR 编排。

## 7. 规模、RBAC 与迁移路径

DRA 的控制面开销有官方规模实测（cluster-administration/dra 页，[Kubernetes, k8s-dra](../references.md)，[C]）：100 节点、720 长驻 Pod（90% 饱和）+ 80 个频繁创删的 Pod（占 10%，轮转 10 轮）、job QPS 10 下，KCM（kube-controller-manager）QPS 75 / Burst 150 可达非 DRA 同等指标——claim 控制环不是免费午餐，但官方调参设定下不劣于存量路径。监控抓 `workqueue_adds_total{name="resource_claim"}` 等队列指标。

RBAC（Role-Based Access Control）按角色划分（docs 为准）：DeviceClass/ResourceSlice 限 admin + driver；claim/template 给 workload operator。adminAccess 请求须 namespace 标签 `resource.kubernetes.io/admin-access: "true"`（1.34 起新标签名，DRAAdminAccess GA 1.36）。运维顺序：drain 节点时 **DRA driver 最后撤**（先撤 workload 再撤 driver，否则 NodeUnprepareResources 无人应答）；driver DaemonSet 配 gRPC liveness probe。

迁移桥（存量 device plugin 生态怎么过渡）：**DRAExtendedResource**（GA 1.37）允许 DeviceClass 设 `extendedResourceName`，存量 `nvidia.com/gpu` 整数请求可由 DRA 后端满足——请求语义不变、分配后端换轨。但 NVIDIA 托管 `gpu.nvidia.com` DeviceClass **默认不设** `extendedResourceName=nvidia.com/gpu`（Operator docs 明示），所以 Operator 层面的迁移不是原地混跑，而是 **ClusterPolicy → GPUCluster 双轨互斥切换**（1.4 详展）；选型演进归 10.3。

> **提点**：本章三层机制各管一段——Topology Manager 管「容器资源落哪个 NUMA」（kubelet 准入），DRA 属性约束管「设备之间什么关系」（scheduler 分配），ComputeDomain 管「跨节点 fabric 可达」（driver CR 编排）。三层可叠加：一个 NVL72 训练作业可以同时用 matchAttribute 对齐节点内 GPU-NIC、用 ComputeDomain 拿跨节点 NVLink、用 single-numa-node 锁 CPU-GPU 同 socket。

本章只讲分配策略与域编排，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| device plugin 整数模型与 CDI | 1.1 |
| MIG strategy 平台配置 | 1.2 |
| GPU Operator 双轨切换 | 1.4 |
| gang 调度与域成员完整性 | 2.1 |
| 跨节点拓扑放置（Kueue TAS / Volcano） | 2.3 |
| device taint → 故障编排 | 3.4 |

## 总结

本章的心智模型：拓扑对齐是三层机制各管一段——Topology Manager 在 kubelet 准入管容器资源落哪个 NUMA，DRA 属性约束在 scheduler 分配管设备之间什么关系，ComputeDomain 在 driver CR 编排管跨节点 fabric 可达。整数计数的满足性对设备置换不变，「2 张同 NUMA 的 GPU」写不进请求语言；DRA 用 CEL 加 matchAttribute 把约束搬进 claim，分配结果写在 claim.status.allocation 上而非 kubelet 本地响应。错配的代价可以定量：跨 socket H2D 带宽 min(64, 40) = 40 GB/s，总时间比 R_slow = 1 + 0.6f，H2D 占比 0.25 的作业慢 15%——single-numa-node 把这个概率事件压成要么对齐、要么拒绝的 0-1 准入决策，代价是 admission failure 不触发重调度。跨节点一层，NVL72 的 72-GPU NVLink 域靠 ComputeDomain 五步链编排 IMEX channel，128-GPU 作业需 2 个域、槽位利用率 88.9%，且默认 numNodes=0 不等齐域成员——成员完整性归 gang/rendezvous 层。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| DRA v1.34 GA、v1.35 gate 常开；resource.k8s.io/v1 四 kinds（DeviceClass/ResourceSlice/ResourceClaim/ResourceClaimTemplate）；分配结果写 claim.status.allocation（scheduler），CDI 注入（kubelet ⇄ driver NodePrepareResources） | §2 流程六步 + gate 表 | §2、1.1、1.4 |
| 计数语义置换不变 ⇒ 属性约束不可表达（命题 1，1.1 命题 2 的结构化重述）；DRA 表达力 = CEL + matchAttribute 把约束写进请求语言 | 命题 1 见证：2 NUMA × 2 GPU | §2、练习 3、1.1 §8 |
| DRA 无抢占；pre-scheduled Pod 绕过分配；first-fit + 字典序；限额 64 设备/48 属性值/32 derived | §2 两坑注 | §2、2.2 |
| dra-driver v0.5.1：ComputeDomains GA 默认开、全 GPU + 静态 MIG GA；DynamicMIG/MPS/健康检查 alpha 关；README stale 以 docs site 为准 | §3 成熟度表 + 前提矩阵 | §3、1.4 |
| NUMA min 计算（gpu 7.2，不重推）：min(64, 40) = 40 GB/s = 本地 62.5%（教学假设）；错配端到端代价 R_slow = 1 + 0.6f（本章给出） | 式 (1) 引用、式 (2)；f=0.25 → 1.15 | §4、练习 2、gpu 7.2 §5 |
| Topology Manager stable 1.27；single-numa-node 把错配压成 0-1 准入决策；admission failure 不重调度须控制环重建 | §4 policy 表 + 坑注 | §4、练习 2 |
| GPU-NIC affinity：numaNode/pciBusID/pcieRoot 标准属性 + matchAttribute/distinctAttribute；DRADerivedAttributes alpha 1.37 跨 driver 对齐 | §5 yaml + 属性清单 | §5、2.3 |
| ComputeDomain CR（resource.nvidia.com/v1beta1）→ DaemonSet → Clique CR → channel claim → /dev/nvidia-caps-imex-channels 注入；compute-domain.nvidia.com 是 driver 名非 CR group | §6 五步链 | §6、练习 4 |
| 默认 numNodes=0 不等齐域成员，完整性归 gang/rendezvous；numNodes 弃用、spec immutable | §6 坑注 | §6、2.1、3.2 |
| 域规模计算 n_domain = ceil(n_job/72)：128 GPU → 2 域 88.9% 槽位利用率；跨域走 NIC（9× 数量级差，见 gpu 7.2） | 式 (3) | §6、练习 1、2.3 |
| 规模实测 100 节点/720+80 Pod/KCM QPS 75 Burst 150；DRAExtendedResource GA 1.37 桥接存量请求，托管 DeviceClass 默认不设桥 | §7 | §7、1.4、10.3 |

## 练习

1.（计算 · [10]）NVLink 域规模计算（式 (3)）：(a) NVL72 域是 HGX 8-GPU 域的几倍；(b) 128-GPU 作业最少几个 NVL72 域、槽位利用率多少；(c) 144-GPU 作业需要几个域；(d) 72-GPU 作业在 HGX H100 集群（8-GPU 域）要几个域？校验：(a) 72/8 = 9；(b) ceil(128/72) = 2、128/144 ≈ 88.9%；(c) 恰 2 域满配；(d) ceil(72/8) = 9，与 §6 代入一致。
2.（计算 · [20]）错配代价（式 (2)，教学假设 r_H2D = 0.625）：(a) f = 0.2 与 f = 0.4 的总时间比各多少；(b) 传 10 GB（10^10 B）本地 64 GB/s vs 跨 socket 40 GB/s 各多少秒、差多少 ms；(c) 先预测 f 多大时错配惩罚超过 20%，再解不等式验证。校验：(a) 1.12 / 1.24；(b) 0.15625 s / 0.25 s、差 93.75 ms；(c) 0.6f > 0.2 ⇒ f > 1/3，与式 (2) 线性一致；min(64,40)=40 见 gpu 7.2 式 (4)。
3.（推导 · [30]）证明命题 1（计数语义置换不变性，1.1 命题 2 的结构化重述）：(a) 写出 extended resource 请求的满足条件（1.1 allocatable 语义）；(b) 构造 2 NUMA × 2 GPU 见证节点，给出两种计数相同但拓扑不同的分配，说明请求语言为何不可区分；(c) 解释 GetPreferredAllocation 与 Topology Manager 为何不构成反例（advisory / 带外机制）；(d) 写出 DRA 侧区分这两种分配的约束（matchAttribute 字段与值）。校验：(b) 请求 2 GPU、A/B 两分配计数均为 2；(d) matchAttribute: resource.kubernetes.io/numaNode，与 §5 yaml 一致。
4.（代码 · [30]）ComputeDomain 配置逐步讲解（§6）：(a) 写出创建 ComputeDomain + workload Pod claim channel 的 yaml 骨架（CR group、DeviceClass 名、注入设备路径三处须正确）；(b) 指出 numNodes: 0 默认模式下域完整性由谁保证、平台不保证什么；(c) 说明 `compute-domain.nvidia.com` 与 `resource.nvidia.com` 各是什么。校验：(a) CR apiVersion resource.nvidia.com/v1beta1、DeviceClass compute-domain-default-channel.nvidia.com、注入 /dev/nvidia-caps-imex-channels/chan*，与 v0.5.1 guide 逐字一致；(b) workload 自查询 worker 在线数（api 注释）；(c) 前者 driver 名、后者 CR API group（api.go:27）。

## 参考

- [Kubernetes, k8s-dra](../references.md)：K8S DRA docs（key: k8s-dra），[C] 官方规格披露·一手权威，2026-11-29——GA 1.34/1.35 起常开 gate 表、resource.k8s.io/v1 四 kinds、CEL first-fit 字典序、无抢占、pre-scheduled 坑、限额 64/48/32、规模实测 100 节点/720+80 Pod/QPS 75 Burst 150、RBAC 角色、adminAccess 标签、DRAExtendedResource 桥（§2/§7）
- [Kubernetes SIGs / NVIDIA, dra-driver-nvidia-gpu](../references.md)：kubernetes-sigs/dra-driver-nvidia-gpu repo（key: dra-driver-nvidia-gpu），教学参照 + 官方实现，v0.5.1 tag tarball 2026-11-29 完整核实——api/nvidia.com/resource/v1beta1/api.go:27 GroupName、computedomain.go spec immutable/numNodes 弃用/allocationMode、concepts/compute-domains.md 五步链、guides allocating-gpus.md exactly 形态、feature-gates.md 成熟度与互斥表、prerequisites.md 版本矩阵、helm channel DeviceClass 模板（§3/§5/§6）
- [Kubernetes, k8s-topology-manager](../references.md)：Topology Manager / CPU Manager / DRA 标准设备属性 docs（key: k8s-topology-manager），[C] 官方规格披露·一手权威，2026-11-29——stable 1.27、policy 四档与 admission failure 不重调度、scope container/pod、CPU Manager static Guaranteed 整数独占、prefer-closest-numa-nodes GA 1.32、numaNode/pciBusID/pcieRoot、matchAttribute/distinctAttribute、DRADerivedAttributes alpha 1.37 gpu-nic-numa-alignment 官方例（§4/§5）
- [NVIDIA, imex-guide](../references.md)：NVIDIA Multi-Node NVLink Systems / IMEX docs（key: imex-guide），[C] 官方规格披露·一手权威，2026-11-29——GB200 NVL72 = 36 Grace + 72 Blackwell、IMEX 定义、nodes_config.cfg admin 填、channel mknod 重启不持久、NVreg_CreateImexChannel0（§1/§6）
- [NVIDIA, gpu-operator-docs](../references.md)：GPU Operator docs（key: gpu-operator-docs），[C] 官方规格披露·一手权威，2026-11-29——dra-intro-install maturity 表（引 driver v0.5.1）、ComputeDomains GA 默认开、静态 MIG GA、DynamicMIG alpha 与 #1580、托管 DeviceClass 默认不设 extendedResourceName、gRPC probe/DCGM 不提供分配健康（§3/§7）
- [Kubernetes, k8s-device-plugins](../references.md)：device plugins 框架与 extended resources docs（key: k8s-device-plugins），[C] 官方规格披露·一手权威，2026-11-29——整数请求/allocatable 语义（命题 1 满足条件）、GetPreferredAllocation advisory（§2，1.1 详展）
- [Kubernetes SIGs / NVIDIA, k8s-device-plugin-repo](../references.md)：NVIDIA/k8s-device-plugin repo（key: k8s-device-plugin-repo），教学参照 + 官方实现，v0.20.2 2026-11-29——GFD nvidia.com/gpu.clique = ClusterUUID.CliqueID 标签（§6）
