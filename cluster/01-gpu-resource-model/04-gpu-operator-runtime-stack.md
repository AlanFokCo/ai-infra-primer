# 1.4 GPU Operator 与运行时栈（GPU Operator and the Container Runtime Stack）

> `kubectl apply` 之后、容器里 CUDA 可用之前，平台做了哪几件事、各花多少时间？14 个组件谁依赖谁、升级按什么顺序？DRA 来了之后 GPU Operator 为什么有两条互斥的轨？本章在 1.1（device plugin / CDI 基础）、1.3（DRA API）与 gpu 11.2 §9（DCGM 三能力 / PROF 族语义，不重推）的基础上讲四块平台内容：GPU 容器启动路径分解（命题 1 串行分解）、容器运行时栈两代注入（OCI hook / CDI）、GPU Operator v26.7.3 双轨互斥（GPUCluster vs ClusterPolicy）与 14 组件 lifecycle（命题 2 依赖图拓扑序）、DCGM exporter 部署（field-ID 主键 / 名漂移 / 基数计算） | 前置：1.1（Allocate / CDI）、1.3（DRA 四 kinds / ComputeDomain）、gpu 11.2 §9（DCGM 出处）、gpu 11.1（MIG 硬件，经 1.2 平台策略）；下游 3.4（故障治理编排）、8.1（fleet 观测）、5.1/5.2（镜像与模型加载编排）、10.3（选型演进） | 锚点：GPU Operator v26.7.3（[NVIDIA, gpu-operator-repo](../references.md)，教学参照 + 官方实现；[NVIDIA, gpu-operator-docs](../references.md)，[C] 官方规格披露·一手权威）、nvidia-container-toolkit v1.20.2（[NVIDIA, nvidia-container-toolkit](../references.md)，教学参照）、CDI spec 1.1.0（[CNCF TAG-Runtime, cdi-spec](../references.md)，[C]）、dcgm-exporter 4.9.0（[NVIDIA, dcgm-exporter-repo](../references.md)，教学参照）、DCGM docs（[NVIDIA, dcgm-docs](../references.md)，[C]）——官方 docs 与 repo tag 2026-11-29 一手核实

## 1. 三个问题与本章设定

一个 GPU Pod 从 bind 到容器里 `nvidia-smi` 能跑，中间隔着驱动、运行时注入、设备挂载几层——每层各花多少时间，瓶颈在哪一层？GPU Operator 把 14 个组件全部容器化，升级驱动时谁必须先动、谁必须后动？v26.7.3 同时提供 ClusterPolicy 与 GPUCluster 两个 CR，为什么一集群只能选一个？本章回答这三个问题：启动路径的时间怎么分解、组件依赖图长什么样、双轨各管什么以及怎么切换。

**本章设定**：GPU Operator **v26.7.3**（版本系已从 25.x 换到 26.7.x）、container toolkit **v1.20.2**、k8s-device-plugin **v0.20.2**、dcgm-exporter **4.9.0**（独立版本系）、DCGM **v4.7.0**、CDI spec **1.1.0**（repo tag v1.1.2）；平台支持矩阵 K8S **1.33–1.37**。fleet 设定： $n_{\mathrm{node}} = 100$ 节点 × 8 GPU = $n_{\mathrm{GPU}} = 800$（基数计算的教学参照）。启动路径各 stage 时长为**教学假设**（本书验证约定 §6.2），机制与组件关系以官方 docs 为准。

符号区分（本书符号约定 §4.3）： $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet GPU 总数 / 节点数； $t_{\mathrm{boot}}$ 及各 stage 下标（sched/pull/inject/runtime/start/driver/advertise）= 启动路径各段时间（单位 s）； $S$ = 指标序列基数； $k_{\mathrm{fields}}$ = 启用 field 数； $t_{\mathrm{scrape}}$ = Prometheus 抓取间隔； $u_{\mathrm{GPU}}$ = GPU 利用率（下标用来区分不同利用率——inference 8.5 的 quota 利用率是 $u_{\mathrm{quota}}$、9.1 的时价是 $u_P/u_D$，裸字母 $u$ 在全书另有所指）。全书 $N$ 表示参数量、 $B$ 表示 batch、 $T$ 表示序列长，沿用统一含义。

> **说明**：1.1 已讲 device plugin 注册/ListAndWatch/Allocate 与 CDI 基础、1.3 已讲 DRA 四 kinds 与 ComputeDomain 编排，本章只引用不重述；gpu 11.2 §9 已讲 DCGM（Data Center GPU Manager）三能力（Field Value Watches / Active Health Checks / Policy Notification）、PROF field 族语义与「active 周期占比 ≠ 按字节算的带宽利用率」的坑、diag r1–r4 分级，本章只引结论，重点是 **exporter 部署形态与指标主键约定**。XID 码语义见 gpu 11.3；故障信号 → cordon/drain 治理编排见 3.4；指标聚合 / fleet goodput 见 8.1/8.2；MIG（Multi-Instance GPU）strategy 配置见 1.2；DRA API 细节见 1.3；镜像预热 / 模型加载编排见 5.1/5.2。

## 2. GPU 容器启动路径：从 bind 到 CUDA 可用

容器默认看不到 `/dev/nvidia*` 设备节点，也没有驱动用户态库，所以不能直接用 GPU——注入这两样东西的机制有两代，时间分解必须按代际拆开。所谓容器运行时栈，是指 kubelet 经 CRI（Container Runtime Interface）调用 containerd/CRI-O、后者经 OCI（Open Container Initiative）runtime（runc）启动容器的链路；GPU 注入发生在 OCI spec 生成/应用环节（[NVIDIA, nvidia-container-toolkit](../references.md)，教学参照 + 官方实现；[CNCF TAG-Runtime, cdi-spec](../references.md)，[C]）：

```
kubelet
  │ CRI（gRPC）
  ▼
containerd / CRI-O
  │ 两代注入：
  ├─  legacy：nvidia-container-runtime（OCI prestart hook）
  │     NVIDIA_VISIBLE_DEVICES envvar → libnvidia-container
  │     → 挂载设备节点 / 驱动库进容器
  └─  CDI：runtime 读 /etc/cdi/ 下 vendor JSON/YAML
        → 对 OCI spec 施加 containerEdits（deviceNodes/mounts/env/hooks 等七项）
  │ OCI runtime spec
  ▼
runc → 容器进程（CUDA init：设备节点 + 驱动库就绪）
```

legacy 路径的注入清单由 device plugin 的 `deviceListStrategy` 决定（v0.20.2，四策略）：`envvar`（默认，NVIDIA_VISIBLE_DEVICES）/ `volume-mounts` / `cdi-annotations` / `cdi-cri`（走 CRI `CDIDevices` 字段）。

CDI（Container Device Interface，容器设备接口）的机制：vendor JSON（well-known path `/etc/cdi/vendor.json`）描述对容器 OCI spec 的 edits——containerEdits 按 SPEC.md@v1.1.2 schema 共七项：**env / deviceNodes / mounts / hooks / intelRdt / additionalGIDs / netDevices**（与 1.1 §6 一致；intelRdt/additionalGIDs 自 v0.7.0、netDevices 自 v1.1.0 加入）。annotations 是 CDI spec 顶层/设备级元数据，**不属于 containerEdits**；SPEC.md prose 的四类列举「env, devices, mounts and hooks」滞后于 schema，设备节点字段名是 deviceNodes 非 devices（schema 核实见 1.1 §6 坑注）；runtime 读 JSON、校验、变换 OCI spec，注入经 `--device vendor.com/class=name` 触发（[CNCF TAG-Runtime, cdi-spec](../references.md)，[C]，SPEC.md 逐字）。

K8S 侧 DevicePluginCDIDevices gate **GA 1.31**（alpha 1.28 → beta 1.29）；**DRA 设备注入强制 CDI**（1.3）。版本门槛两档勿混：device-plugin docs 的 containerd ≥1.7 / CRI-O ≥1.24 为 CDI-capable；DRA driver 前提的 containerd ≥2.0 / CRI-O ≥1.27 为**默认启用**。

> **坑**：CDI spec 版本与 repo tag 混用。触发条件：引用 CDI 时写「v1.1.2 规范」；现象：repo tag v1.1.2 的 **spec 版本是 1.1.0**（v1.1.1/v1.1.2 仅 specs-go API 变更、无 spec 变更）；规避：规范引用写 spec 1.1.0，repo 版本写 tag v1.1.2，两者分列（本书核实）。

> **坑**：cdi-annotations/cdi-cri 模式下把 nvidia runtime 设为 default runtime。触发条件：照 legacy 习惯把 nvidia-container-runtime 配成容器引擎默认；现象：与 CDI 注入路径冲突（device-plugin docs 明示 nvidia runtime **不得为 default runtime**，仍须安装可用）；规避：CDI 模式经 RuntimeClass `nvidia` 显式选择，**DCGM exporter 等 utility pod 同样须走 RuntimeClass**（v0.20.2 README CDI 节）。

> **坑**：不请求 GPU 的容器看到全节点 GPU。触发条件：legacy envvar 路径下容器未设 NVIDIA_VISIBLE_DEVICES 限制；现象：容器暴露节点全部 GPU（README WARNING）；规避：注入清单显式限定设备，多租户节点尤其如此（隔离策略归 1.2）。

toolkit v1.20.2 的组成 = libnvidia-container 库 + runtime 工具链；v1.20.x 起 CDI 路径接管 MIG 管理 capability 设备与固件注入，并新增 CUDA memory limits 的 CDI hook（CHANGELOG 为准）。与 device-plugin 版本耦合：v0.20.2 CHANGELOG bump toolkit v1.20.2。

启动路径时间分解（**教学假设**，各 stage 时长非官方披露；机制分解依据上述注入链路；以 device-plugin 轨为例，DRA 轨把 advertise 段换成 ResourceSlice 发布，串行结构相同）：

| stage | 内容 | 时长（教学假设） | 冷/热节点 |
| --- | --- | --- | --- |
| t_sched | scheduler 决策 + bind | 0.2 s | 两者 |
| t_pull | 镜像拉取（大 CUDA 基础镜像） | 20 s | 两者 |
| t_inject | CDI spec edits 施加（OCI spec 变换） | 0.05 s | 两者 |
| t_runtime | runc 应用 spec / 设备挂载 | 0.3 s | 两者 |
| t_start | 进程启动 → CUDA 可用 | 0.5 s | 两者 |
| t_driver | driver 容器加载 + 内核模块初始化 | 60 s | 仅冷节点 |
| t_advertise | device-plugin 注册 → allocatable 通告（DRA 轨为 ResourceSlice 发布） | 2 s | 仅冷节点 |

**命题 1**（启动路径串行分解）：热节点（驱动常驻）上，GPU 容器从 bind 到 CUDA 可用经历 sched → pull → inject → runtime → start 五段，相邻段存在数据依赖（前段输出是后段输入），故总时间等于各段时间之和：

$$
t_{\mathrm{boot,warm}} = t_{\mathrm{sched}} + t_{\mathrm{pull}} + t_{\mathrm{inject}} + t_{\mathrm{runtime}} + t_{\mathrm{start}} \qquad (1)
$$

且若 $t_{\mathrm{pull}}$ 大于其余各段之和，则镜像拉取占比超过 50%。冷节点（驱动未加载）在热路径前串接 driver → advertise 两段：

$$
t_{\mathrm{boot,cold}} = t_{\mathrm{driver}} + t_{\mathrm{advertise}} + t_{\mathrm{boot,warm}} \qquad (2)
$$

**证明**（三步：依赖链 → 区间可加 → 不等式）：

1. **依赖链**：未 bind 则 kubelet 不拉镜像，镜像未就绪则无 OCI spec 可应用，注入未完成则设备节点/驱动库不齐，挂载不齐则 CUDA init 失败；冷节点另须驱动就绪才有设备可通告、allocatable 非零才可调度。相邻段不可重叠。
2. **区间可加**：串行区间可加得式 (1)(2)。
3. **不等式**：占比 = $t_{\mathrm{pull}}/t_{\mathrm{boot,warm}}$；若 $t_{\mathrm{pull}}$ 大于其余之和，则分母小于 $2\thinspace t_{\mathrm{pull}}$，占比大于 1/2。∎

全数字代入（教学假设）：热节点 $0.2 + 20 + 0.05 + 0.3 + 0.5 = 21.05$ s，拉取占比 $20/21.05 \approx 95.0\text{％}$；冷节点 $60 + 2 + 21.05 = 83.05$ s。结论：**热节点的启动杠杆在镜像不在注入**——注入是毫秒级 OCI spec 编辑，拉取是秒级的网络/磁盘开销；镜像预热、模型加载编排（modelcar / LocalModelCache 类机制）归 5.1/5.2。冷节点杠杆在驱动容器化（Operator 把驱动也容器化，节点用标准 OS 镜像 + 容器换组件，§3）。

## 3. GPU Operator 双轨：GPUCluster vs ClusterPolicy

v26.7.3 的 Helm chart 能部署两个互斥的 CR，不能共存的原因是两轨管理**同一套节点软件栈的两种分配后端**（device-plugin 计数式 vs DRA 结构化，1.3 命题 1 的表达力差），同时运行会在同一节点上产生两套设备注入与 allocatable 计数。官方 docs 逐字：「A cluster can have either a GPUCluster or a ClusterPolicy resource, but not both」（[NVIDIA, gpu-operator-docs](../references.md)，[C]，dra-intro-install 页 2026-11-29 核实）。

| 维度 | ClusterPolicy（device-plugin 轨） | GPUCluster（DRA 轨） |
| --- | --- | --- |
| 命名约束 | 无单例名约束 | **cluster-scoped singleton，名必须 `gpu-cluster`** |
| 分配后端 | k8s-device-plugin（nvidia.com/gpu 计数） | DRA driver（gpu/mig/vfio DeviceClass） |
| 区分性组件 | toolkit / GFD / MIG Manager / sandbox device plugin / Kata / KubeVirt / vGPU Manager | DRA driver + ComputeDomain controller/kubelet plugin（默认开可关）+ DRA validator + DCGM Exporter（默认开）+ standalone DCGM（默认关） |
| 拓扑/域能力 | Topology Manager hint + 标签（1.3 §4） | CEL 属性选择 + matchAttribute + **ComputeDomain API（仅此轨有）** |
| MIG | MIG Manager 预配置几何（1.2） | 静态 MIG GA；DynamicMIG alpha 按 claim 建几何 |
| 健康 | ListAndWatch unhealthy 上报 | NVMLDeviceHealthCheck alpha → device taint（1.3 §3） |

表中「区分性组件」是两轨的差异项而非全集：driver 与 DCGM/exporter 双轨均有，但形态与默认值不同（GPUCluster 轨 standalone DCGM 默认关、exporter 默认开、NVIDIADriver CRD 路径可选；ClusterPolicy 轨组件形态见官方 docs）。

切换命令（官方 docs 逐字形态，教学用，非生产配置）：

```bash
helm upgrade --install gpu-operator nvidia/gpu-operator \
  --version=v26.7.3 --namespace gpu-operator --create-namespace \
  --set clusterPolicy.deployCR=false \
  --set gpuCluster.deployCR=true
```

驱动侧另有两键：`driver.nvidiaDriverCRD.enabled=true`（NVIDIADriver CRD 路径，README roadmap 升 GA 中）或 `driver.enabled=false`（驱动自管）。运维细节：helm uninstall 时 GPUCluster 因 resource policy **保留不删**（docs 逐字「These resources were kept due to the resource policy: [GPUCluster] gpu-cluster」）——切轨/卸载前须显式处理该 CR。

14 组件清单（overview 许可表逐项，[NVIDIA, gpu-operator-docs](../references.md)，[C]；角色列核心六件 + validator 为本章讲解对象，其余只列名目）：

| 组件 | 角色 | 备注 |
| --- | --- | --- |
| GPU Operator | controller + Helm chart | 双轨共同 |
| NVIDIA GPU Driver | 容器化内核模块 + 用户态库 | 一切容器化的核心 |
| NVIDIA Container Toolkit | CDI spec / hook 注入 | DRA 轨前提 ≥1.18.0 |
| NVIDIA Kubernetes Device Plugin | 计数式分配 | ClusterPolicy 轨 |
| NVIDIA MIG Manager（mig-parted） | MIG 几何预配置 | 先于分配（1.2） |
| Validator | 节点级分配验证 | 双轨各有（§4） |
| NVIDIA DCGM | nv-hostengine 遥测 | GPUCluster 轨 standalone 默认关 |
| NVIDIA DCGM Exporter | Prometheus 指标导出 | GPUCluster 轨默认开（§5） |
| NVIDIA Driver Manager | 驱动管理组件 | 许可表条目，细节见官方 docs |
| NVIDIA KubeVirt GPU Device Plugin | KubeVirt 虚机 GPU | ClusterPolicy 轨 |
| NVIDIA vGPU Device Manager | vGPU 管理 | ClusterPolicy 轨 |
| NVIDIA GDS Driver | GPUDirect Storage 驱动 | 可选 |
| NVIDIA Confidential Computing Manager | 机密计算管理 | 可选 |
| NVIDIA GDRCopy Driver | GDRCopy 低延迟拷贝驱动 | 可选 |

GFD 自动节点标签（依赖 NFD）见 §6。定位（overview 逐字）：GPU Operator 用 operator framework 自动化 GPU 节点全部 NVIDIA 软件组件的 lifecycle，**一切容器化（含 driver）**——标准 OS 镜像 + 容器换组件，驱动升级因此变成 DaemonSet 滚动更新问题（§4）。平台支持矩阵 K8S 1.33–1.37（platform-support 页）。

迁移桥（1.3 §7 已讲）：DRAExtendedResource（GA 1.37）可让存量 `nvidia.com/gpu` 请求由 DRA 后端满足，但 NVIDIA 托管 DeviceClass 默认不设该桥——所以 Operator 层迁移 = 双轨切换，不是原地混跑；选型演进归 10.3。

## 4. 组件 lifecycle：依赖图与升级顺序

14 个组件不能同时升级：device-plugin 先于 driver 重启的话，NVML（NVIDIA Management Library）初始化失败、allocatable 归零，全节点 GPU Pod pending。升级顺序不是运维偏好，是依赖图的结构性质。组件依赖图（边 A → B = B 消费 A 的接口/输出；核心六件 + NFD/GFD/validator）：

```
NVIDIA driver（内核模块 + 用户态库，容器化）
  ├─► container toolkit（消费驱动库；产 CDI spec）
  ├─► device-plugin（消费 NVML/设备节点；CDI 注入依赖 toolkit）
  │      └─► validator（消费分配结果做验证）
  ├─► DCGM / nv-hostengine（消费驱动）
  │      └─► dcgm-exporter（消费 DCGM field）
  ├─► MIG Manager / mig-parted（调驱动 API 改几何，先于分配）
  └─► GFD（消费 NVML 产标签）
NFD（节点特征发现，不依赖 driver）
  └─► GFD ──► 节点标签 nvidia.com/gpu.* / clique ──► scheduler nodeSelector
```

**命题 2**（升级顺序 = 拓扑序）：上述组件依赖图是无环图（DAG，directed acyclic graph），有效升级顺序存在且必为该图的一个拓扑序；特别地，driver 升级须先于 toolkit / device-plugin / DCGM / GFD / MIG Manager，NFD 须先于 GFD。

**证明**（三步：边的语义 → 拓扑序见证证无环 → 有效序必尊边）：

1. **边的语义**：每条边是接口消费关系——device-plugin 消费驱动的 NVML 与设备节点、toolkit 消费驱动用户态库、DCGM 消费驱动、GFD 消费 NVML 与 NFD 标签框架、dcgm-exporter 消费 DCGM field、validator 消费分配结果。
2. **见证证无环**：给出显式顶点序 $\sigma$ = (NFD, driver, toolkit, device-plugin, DCGM, MIG Manager, GFD, dcgm-exporter, validator)，逐边核验尾先于头：driver → toolkit / device-plugin / DCGM / GFD / MIG Manager、toolkit → device-plugin、device-plugin → validator、DCGM → dcgm-exporter、NFD → GFD 九边全部前向；若图含有向环，则环上必有一条边在 $\sigma$ 中后向，矛盾，故图无环。（注意：逐边「消费单向」本身不排除长度 ≥3 的有向环，无环性由 $\sigma$ 见证成立，不由单边非对称推出。）
3. **有效序必尊边**：升级若违反某条边，消费方在提供方接口缺失/失效期间不可用，所以有效升级顺序必尊重全部边，即必为拓扑序；存在性由 $\sigma$ 见证。∎

$\sigma$ 的分层写法（教学例）：NFD ∥ driver → toolkit → {device-plugin, DCGM, MIG Manager, GFD} → dcgm-exporter → validator。反例见证：device-plugin 先、driver 后——plugin 启动时 NVML init 失败，节点 allocatable = 0，GPU Pod 全部 pending（命题 2 的违反边后果）。

驱动 lifecycle 的机制约束：容器化驱动升级 = 换容器 + 内核模块重载；Linux 内核模块卸载要求无进程引用，所以**已有 CUDA 进程占用的节点不能原地重载模块**——生产实践是先 cordon/drain 再升级（教学运维建议；drain/备机/重调度编排归 3.4）。MIG Manager 侧同理：MIG 几何切换在 Ampere 卡需 GPU reset（1.2/1.3 §3），mig-parted ConfigMap（all-disabled / all-enabled / all-1g.10gb / all-balanced，device-filter 支持混合卡型）经节点标签触发，**几何配置先于分配**；ClusterPolicy 轨经 `spec.mig.strategy` JSON-patch 切换策略。

validator 双轨：ClusterPolicy 轨 nvidia-operator-validator、GPUCluster 轨 DRA validator（用 ResourceClaim 实际分配 GPU 验证可用性）。官方明示的限制（dra-intro-install 页）：gRPC liveness probe 只报 kubelet plugin 可用性、DCGM 只报遥测，**两者均不提供 DRA 分配健康状态**——健康治理须走上层编排（3.4）。

## 5. DCGM exporter 部署：field-ID 为主键

4.x 把指标名全面改成带单位后缀，硬编码旧名的 dashboard 会静默缺指标——看起来像 GPU 坏了，实际是名字漂了。本节讲 exporter 的部署形态与主键约定。gpu 11.2 §9 已讲（不重推）：DCGM 三能力 = Field Value Watches / Active Health Checks / Policy Notification；PROF 族语义（1001 graphics/compute engine 活跃时间比、1004 tensor pipe 活跃周期占比等）；**active 周期占比 ≠ 按字节算的带宽利用率**（坑注见 gpu 11.2 §9）；diag r1–r4 分级、r3 内嵌 nvbandwidth/nccl_tests。exporter 的定位边界（dcgm-docs 为准）：**仅导出 metrics，治理需上层**——故障动作编排归 3.4，fleet 聚合归 8.1。

部署形态：Operator 以 DaemonSet 每节点一 Pod 部署 dcgm-exporter（GPUCluster 轨默认开）；NGC（NVIDIA GPU Cloud）镜像 `nvcr.io/nvidia/k8s/dcgm-exporter`；**须与配对 DCGM 版本运行**（docs version-compatibility 节；当前版本 exporter 4.9.0 / DCGM v4.7.0）。指标清单由 CSV 配置：`etc/default-counters.csv`（179 行）+ `dcp-metrics-included.csv` + `1.x-compatibility-metrics.csv`（旧名兼容）。默认启用的 DCP（Data Center Profiling）profiling 指标 5 个（gauge）：

| field-ID | exporter CSV 名（4.9.0） | 语义（gpu 11.2 §9 已讲） |
| --- | --- | --- |
| 1001 | DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO | graphics/compute engine 活跃时间比 |
| 1004 | DCGM_FI_PROF_TENSOR_UTIL_RATIO | tensor pipe 活跃周期占比 |
| 1005 | DCGM_FI_PROF_DRAM_UTIL_RATIO | 显存接口活跃周期占比 |
| 1009 | DCGM_FI_PROF_PCIE_TX_BYTES | PCIe 活跃发送字节 |
| 1010 | DCGM_FI_PROF_PCIE_RX_BYTES | PCIe 活跃接收字节 |

SM_UTIL_RATIO / SM_OCCUPANCY_RATIO / FP64/FP32/FP16 / NVLINK_TX/RX 及 *_TOTAL counter 族默认注释掉——启用更多 field 要付 multiplexing 与基数两项代价（下文）。

**field-ID 是稳定主键，名字随版本漂移**（本书核实）：

| ID | 旧名 / 弃用名 | 4.x 名 | 注 |
| --- | --- | --- | --- |
| 1001 | PROF_GR_ENGINE_ACTIVE（feature-overview 页仍用） | PROF_GR_ENGINE_UTIL_RATIO | 两系官方页并存 |
| 251 / 252 | FB_FREE / FB_USED（弃用） | 1626 / 1627 FB_FREE_BYTES / FB_USED_BYTES | 新 ID 非改名 |
| 1603 | SM_CLOCK | SM_CLOCK_HERTZ | 单位后缀 |
| 1611 | — | GPU_ENERGY_JOULES_TOTAL | counter，driver reload 以来焦耳 |

gpu 11.2 §9 表的 PROF 族已用 4.x 新名（UTIL_RATIO 命名，2026-11-26 核实）；其设备 field 156（TOTAL_ENERGY_CONSUMPTION，mJ）与 1611（GPU_ENERGY_JOULES_TOTAL，J）是**两个不同 field**，单位差 1000 倍，勿混。exporter 4.9.0 CSV 的 PCIe 字段名与 field-identifiers 页也不完全一致（CSV 用 PROF_PCIE_TX_BYTES，field-identifiers 页称该名弃用 → PER_SECOND）——**核对一律以 ID 为准**，别名映射见 8.1。

> **坑**：告警规则硬编码旧 field 名。触发条件：DCGM 3.x → 4.x 升级后规则仍写 DCGM_FI_PROF_GR_ENGINE_ACTIVE；现象：序列静默缺失，误判 GPU 故障；规避：规则/ dashboard 以 field-ID 为主键生成，或挂 1.x-compatibility-metrics.csv 过渡（repo 提供旧名兼容清单）。

采集限制（dcgm-docs feature-overview 页，采样约定见 gpu 11.2 §9）：profiling 默认采样 **1 Hz、最小 100 ms**；硬件计数器 **multiplexing 分组共采**（例组 A.1 = 1002/1003/1004/1007，A.2 = 1006，A.3 = 1008，B.0 = 1005，C.0 = 1009/1010；V100 上 SM Activity|Occupancy 与 Tensor 不可共采，T4 可），组内计数器轮流采样、采样窗口错开时读到 0，所以高频采集会出 0；`dcgmi profile -l -i 0` 查分组。采集须 admin 权限（nv-hostengine superuser）；与 Nsight 等开发者 profiling 工具冲突，须 pause/resume 共存。所以「启用全部 field + 100 ms 采样」不是免费选项——分组冲突与基数增长都要算进成本。

基数计算（教学参照）：设备 × field 的序列下界

$$
S = n_{\mathrm{GPU}} \cdot k_{\mathrm{fields}}, \qquad \mathrm{rate} = \frac{S}{t_{\mathrm{scrape}}} \qquad (3)
$$

**符号**： $S$ = 序列基数下界； $k_{\mathrm{fields}}$ = 每设备启用 field 数； $t_{\mathrm{scrape}}$ = 抓取间隔。（说明： $S$ 是设备 × field 下界，pod/namespace 等 label 维度会再乘； $u_{\mathrm{GPU}}$ 的监控约定与聚合见 8.1。）全数字代入： $n_{\mathrm{GPU}} = 800$、 $k_{\mathrm{fields}} = 30$（教学假设）、 $t_{\mathrm{scrape}} = 15$ s： $S = 24000$ 序列、 $\mathrm{rate} = 1600$ samples/s；field 数翻倍则 48000 序列 / 3200 samples/s。fleet 扩大或加密采样前，先按式 (3) 核对 Prometheus 容量（8.1/8.3）。

## 6. NFD/GFD 标签与健康路径入口

scheduler 靠节点标签链知道哪个节点有 H100、哪些节点在同一个 NVLink clique：NFD（Node Feature Discovery，节点特征发现）发现硬件特征，GFD（GPU Feature Discovery，k8s-device-plugin repo 的 cmd/gpu-feature-discovery）经 NFD 打 GPU 标签——`nvidia.com/gpu.{product,family,count,memory,compute.major/minor,machine,replicas}` + `nvidia.com/gpu.clique`（= GPUFabric ClusterUUID + CliqueID，ComputeDomain 前提标签，1.3 §6）。版本事实：DRA driver 前提 NFD ≥0.18.2 / GFD ≥0.18.0；device-plugin chart 带 NFD v0.19.0。nodeSelector 教学例（教学用，值以 GFD 实际输出为准）：

```yaml
nodeSelector:
  nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
```

健康检查三条路径（粒度从节点级到设备级；治理动作全部归 3.4，本节只列入口）：

| 路径 | 机制 | 粒度 / 现状 |
| --- | --- | --- |
| device-plugin | ListAndWatch unhealthy → allocatable 减；ResourceHealthStatus（beta 1.36）→ pod `allocatedResourcesStatus` | 设备级，GA 路径（1.1） |
| DRA driver | NVMLDeviceHealthCheck（alpha，默认关）→ NVML event → device taint：`gpu.nvidia.com/xid` fatal = NoSchedule / non-fatal = None、gpu-lost = NoSchedule、unmonitored = None | 设备级；**从不 NoExecute**，驱逐须 admin DeviceTaintRule（GA 1.37） |
| NPD v1.37.0 | 上游**无原生 GPU/XID problem daemon**（config/ 仅 kernel/docker/containerd/ntp/network 等），GPU 检查须 vendor custom-plugin 脚本；只报 Event/NodeCondition 不治 | 节点级；治理靠 Descheduler/NHC 等上层（3.4） |

XID 码语义归 gpu 11.3；「taint 从不 NoExecute」意味着 DRA 健康路径只挡新分配、不驱逐在跑 Pod——驱逐决策是 admin/上层编排的事（3.4 的 NVSentinel/NPD 治理链）。

本章只讲运行时栈与组件编排，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| device plugin 与 CDI 基础 | 1.1 |
| MIG strategy 配置 | 1.2 |
| DRA API 与 ComputeDomain | 1.3 |
| 故障治理编排 | 3.4 |
| fleet 观测与 goodput | 8.1/8.2 |
| 镜像预热 / 模型加载编排 | 5.1/5.2 |

## 总结

本章的心智模型：GPU Operator 把 14 个组件一切容器化（含 driver），运维问题因此变成可计算的结构——启动时间是串行依赖链各段之和、升级顺序是组件依赖图的拓扑序、指标基数是设备数乘 field 数；ClusterPolicy 与 GPUCluster 双轨互斥，因为两轨管理的是同一套节点软件栈的两种分配后端。热节点启动 21.05 s 里镜像拉取占 95.0%，注入只是毫秒级 OCI spec 编辑，冷节点再串接 driver 与 advertise 两段到 83.05 s——启动杠杆在镜像不在注入。升级顺序不是运维偏好而是依赖图的结构性质：device-plugin 先于 driver 重启则 NVML 初始化失败、allocatable 归零、全节点 GPU Pod pending；内核模块重载要求无进程引用，又推出驱动升级须先 cordon/drain。观测侧 field-ID 是稳定主键、4.x 指标名漂移，硬编码旧名的告警会静默缺指标；800 GPU × 30 field = 24000 序列、15 s 抓取 1600 samples/s，扩 fleet 或加密采样前先按这个乘积核对 Prometheus 容量。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 运行时栈两代注入：legacy OCI prestart hook（NVIDIA_VISIBLE_DEVICES → libnvidia-container）vs CDI（vendor JSON edits 施加 OCI spec）；deviceListStrategy 四策略；DRA 强制 CDI | §2 栈图 + 策略表 | §2、1.1、1.3 |
| CDI spec 1.1.0 ≠ repo tag v1.1.2；DevicePluginCDIDevices GA 1.31；containerd ≥1.7 CDI-capable vs ≥2.0 默认开两档勿混 | §2 坑注 | §2 |
| 启动路径串行分解（命题 1）：热节点 21.05 s、拉取占 95.0%；冷节点 +62 s = 83.05 s（教学假设）；热节点杠杆在镜像不在注入 | 式 (1)(2) | §2、练习 1、5.1/5.2 |
| 双轨互斥：ClusterPolicy（device-plugin）vs GPUCluster（DRA，cluster-scoped singleton 名必须 gpu-cluster）；ComputeDomain API 仅 DRA 轨；uninstall 保留 GPUCluster | §3 对照表 + helm 三键 | §3、练习 4、1.3 |
| 14 组件一切容器化（含 driver）；K8S 支持 1.33–1.37；toolkit v1.20.2 / device-plugin v0.20.2 版本耦合 | §3 组件表 | §3、1.1 |
| 升级顺序 = 依赖图拓扑序（命题 2）：driver 先于 toolkit/device-plugin/DCGM/GFD/MIG Manager，NFD 先于 GFD；违反边 → allocatable 0 全 pending | §4 依赖图 + 反例 | §4、练习 3 |
| 内核模块重载须无进程引用 → 驱动升级先 cordon/drain；MIG 几何先于分配、Ampere 切换需 reset；validator/gRPC probe/DCGM 均不提供 DRA 分配健康 | §4 机制段 | §4、3.4、1.2 |
| exporter 仅导出 metrics 治理需上层；DaemonSet 每节点一 Pod；须配对 DCGM 版本（4.9.0 ↔ v4.7.0）；默认 5 个 DCP field | §5 部署段 + 表 | §5、8.1、3.4 |
| field-ID 稳定主键、4.x 名漂移（1001 旧 ACTIVE → UTIL_RATIO；251/252 → 1626/1627；1611 J vs 156 mJ 差 1000×）；硬编码旧名 → 静默缺失 | §5 漂移表 + 坑注 | §5、练习 4、gpu 11.2 §9 |
| 采集限制：1 Hz 默认 / 100 ms 最小、multiplexing 分组共采、admin 权限、Nsight 冲突 pause/resume | §5 限制段 | §5、gpu 11.2 §9 |
| 基数计算 S = n_GPU × k_fields：800 × 30 = 24000 序列、15 s 抓取 1600 samples/s（教学参照）；label 维度再乘 | 式 (3) | §5、练习 2、8.1/8.3 |
| 健康三路径：device-plugin unhealthy（GA）/ DRA device taint（alpha，从不 NoExecute）/ NPD 无原生 GPU 检查（vendor custom plugin） | §6 表 | §6、3.4、8.1 |

## 练习

1.（计算 · [10]）启动路径时间（式 (1)(2)，教学假设）：(a) 热节点五段各 0.2/20/0.05/0.3/0.5 s，总时间多少；(b) 镜像拉取占比多少；(c) 冷节点加 driver 60 s + advertise 2 s，总时间多少。校验：(a) 21.05 s；(b) 20/21.05 ≈ 95.0%；(c) 83.05 s，与 §2 代入逐数一致。
2.（计算 · [20]）指标基数（式 (3)，教学参照）：n_node = 100、每节点 8 GPU、k_fields = 30、t_scrape = 15 s。(a) 序列下界 S 多少；(b) samples/s 多少；(c) field 数翻倍后 S 与 rate 各多少；(d) 抓取间隔放宽到 30 s，rate 变多少？先预测 (c)(d) 的方向再算。校验：(a) 800 × 30 = 24000；(b) 1600/s；(c) 48000 / 3200/s（线性）；(d) 800/s（反比），与式 (3) 一致。
3.（推导 · [30]）证明命题 2（升级顺序 = 拓扑序）：(a) 写出 driver → toolkit → device-plugin → validator 链上每条边的接口消费语义；(b) 用 §4 给出的显式顶点序 σ 逐边核验前向，据此证无环（含有向环则环上必有后向边，矛盾；注意逐边消费单向本身不排除长度 ≥3 的有向环）；(c) 说明有效升级顺序为何必为拓扑序、存在性由谁见证；(d) 反例：device-plugin 先于 driver 升级，节点会发生什么、为什么。校验：(a) 边集与 §4 依赖图一致（九边）；(b) σ = (NFD, driver, toolkit, device-plugin, DCGM, MIG Manager, GFD, dcgm-exporter, validator) 九边全前向；(d) NVML init 失败 → allocatable 0 → GPU Pod pending，与 §4 见证一致。
4.（代码 · [30]）双轨与 exporter 配置逐步讲解（§3/§5）：(a) 写出 ClusterPolicy → GPUCluster 切换的 helm 命令（version 与两个 deployCR 键须正确）；(b) 说明 GPUCluster 的 scope/命名单例约束、ComputeDomain API 在哪轨、uninstall 时该 CR 的命运；(c) 写出 dcgm-exporter DaemonSet 骨架（CSV 配置挂载 + runtimeClassName），解释 utility pod 为何也须走 RuntimeClass nvidia。校验：(a) --version=v26.7.3、clusterPolicy.deployCR=false、gpuCluster.deployCR=true，与官方 docs 逐字一致；(b) cluster-scoped、名必须 gpu-cluster、仅 DRA 轨、resource policy 保留；(c) CDI 模式 nvidia runtime 不得为 default（device-plugin README CDI 节）。

## 参考

- [NVIDIA, gpu-operator-repo](../references.md)：NVIDIA/gpu-operator repo（key: gpu-operator-repo），教学参照 + 官方实现，v26.7.3 tag 2026-11-29——双轨 GPUCluster/ClusterPolicy 互斥、14 组件、K8S 1.33–1.37、NVIDIADriver CRD roadmap（§1/§3）
- [NVIDIA, gpu-operator-docs](../references.md)：GPU Operator docs（key: gpu-operator-docs），[C] 官方规格披露·一手权威，2026-11-29——overview 14 组件许可表与 operator framework 定位、dra-intro-install 双轨逐字/ helm 切换命令/maturity 表/限制（gRPC probe 与 DCGM 不提供分配健康）、platform-support 1.33–1.37、gpu-operator-mig mig-parted ConfigMap（§3/§4）
- [NVIDIA, nvidia-container-toolkit](../references.md)：NVIDIA/nvidia-container-toolkit repo + docs（key: nvidia-container-toolkit），教学参照 + 官方实现，v1.20.2 tag 2026-11-29——libnvidia-container + runtime 工具链、OCI hook/prestart、JIT-CDI MIG capability/CUDA memory limits hook/R615 固件/nvidia-cdi-refresh、与 device-plugin v0.20.2 版本耦合（§2）
- [CNCF TAG-Runtime, cdi-spec](../references.md)：CDI 规范（key: cdi-spec），[C] 官方规格披露·一手权威，2026-11-29——spec 1.1.0（repo tag v1.1.2）、vendor JSON edits 清单、--device 注入、DevicePluginCDIDevices GA 1.31、containerd ≥1.7/CRI-O ≥1.24 CDI-capable（§2）
- [NVIDIA, k8s-device-plugin-repo](../references.md)：NVIDIA/k8s-device-plugin repo（key: k8s-device-plugin-repo），教学参照 + 官方实现，v0.20.2 2026-11-29——deviceListStrategy 四策略、CDI 模式 RuntimeClass 要求与 nvidia runtime 非 default、不请求 GPU 暴露全卡 WARNING、GFD 标签族 + clique（§2/§6）
- [NVIDIA, dcgm-exporter-repo](../references.md)：NVIDIA/dcgm-exporter repo（key: dcgm-exporter-repo），教学参照 + 官方实现，4.9.0 tag tarball 2026-11-29 完整——default-counters.csv 179 行、默认 5 DCP field、1.x-compatibility-metrics.csv、NGC 镜像、版本配对（§5）
- [NVIDIA, dcgm-docs](../references.md)：DCGM docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29——field-identifiers 页 ID 主键（1001–1012/1626/1627/1603/1611）、feature-overview 旧名并存与 multiplexing 分组/1 Hz/100 ms/admin/Nsight 冲突、exporter 仅导出治理需上层（§5）
- [Kubernetes, k8s-device-plugins](../references.md)：device plugins 框架 docs（key: k8s-device-plugins），[C] 官方规格披露·一手权威，2026-11-29——ListAndWatch unhealthy/ResourceHealthStatus beta 1.36、DevicePluginCDIDevices GA 1.31（§2/§6，1.1 详展）
- [Kubernetes SIGs / NVIDIA, dra-driver-nvidia-gpu](../references.md)：dra-driver-nvidia-gpu repo（key: dra-driver-nvidia-gpu），教学参照 + 官方实现，v0.5.1 2026-11-29——CDI 强制/containerd ≥2.0/CRI-O ≥1.27 默认开、NFD ≥0.18.2/GFD ≥0.18.0、device taint 从不 NoExecute（§2/§6，1.3 详展）
- [Kubernetes, npd-repo](../references.md)：kubernetes/node-problem-detector repo（key: npd-repo），教学参照 + 官方实现，v1.37.0 2026-11-29——上游无原生 GPU/XID daemon、只报 Event/NodeCondition 不治（§6，3.4 详展）
