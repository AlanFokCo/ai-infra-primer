# 1.1 Device Plugin 与 GPU 资源模型（Device Plugin and the GPU Resource Model）

> 一个 8 卡节点坏了 2 张卡，scheduler 眼里还剩几张 GPU？Pod 为什么请求不了半张卡？请求到 1 张卡的容器，拿到的究竟是什么？本章讲清 K8S GPU 资源模型的三层：extended resources 整数语义、device plugin 注册/通告/分配 gRPC 框架、节点 GPU 计数（allocatable = 健康通告设备数）与 Allocate 容器注入路径（CDI 四策略） | 前置：K8S 基础（Pod/CRD/controller/scheduler 概念，本章 §2 速览）；gpu 11.1（MIG 硬件分区，1.2 再讲平台策略，本章不展开）；下游 1.2（共享策略）、1.3（DRA 与拓扑）、1.4（GPU Operator 与运行时栈）、3.4（故障编排） | 锚点：[Kubernetes, device plugins](../references.md)（[C] 官方规格披露·一手权威）、[NVIDIA, k8s-device-plugin](../references.md)（教学参照·官方实现，v0.20.2）、[CNCF, CDI spec](../references.md)（[C] 官方规格披露·一手权威，spec 1.1.0）、[Kubernetes, DRA](../references.md)（[C]，定位对比前瞻）、[Kubernetes, scheduler framework](../references.md)（[C]，概念锚）——官方 docs 与 repo@tag 2026-11-29 一手核实

## 1. 三个问题与本章设定

8 卡节点有 2 张卡被 device plugin 报为 unhealthy：scheduler 看到的 GPU 数是 8、6，还是别的数？Pod 请求 0.5 张卡会在哪一步被拒绝？请求到 1 张卡的容器，拿到的是设备文件、环境变量，还是一个 CDI 名字？

本章回答三个问题：extended resources（§3）如何把 GPU 编码成整数计数，device plugin 框架（§4）如何发现、分配、上报设备健康，Allocate 的注入路径（§6，含 CDI）如何把设备送进容器。这三个问题对应资源模型的三层：**计数层**（scheduler 看什么）、**框架层**（kubelet 与 plugin 说什么）、**注入层**（容器拿什么）。

**本章设定**（平台版本与节点几何在此一次说清，全章都用这一组数字）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| K8S 版本 | v1.37（stable 1.37.2，2026-10-13 发布；docs v1.37，支持窗 1.35/1.36/1.37） | [Kubernetes, device plugins](../references.md)，[C] |
| device plugin | NVIDIA/k8s-device-plugin v0.20.2（2026-11-17 release） | [NVIDIA, k8s-device-plugin](../references.md)，教学参照 |
| CDI | spec 版本 1.1.0（repo tag v1.1.2——repo tag ≠ spec version）；DevicePluginCDIDevices gate GA 1.31 | [CNCF, CDI spec](../references.md)，[C] |
| 节点几何 | 8×H100 SXM 80 GB（gpu 11.1 的主平台，硬件几何不重推）；对照 CPU 节点 96 core | gpu 11.1 §2（指引）；CPU 数值为教学假设 |
| 负载设定 | 请求 3 GPU 的训练 Pod、请求 1 GPU 的推理 Pod（整数请求）；unhealthy 数取 2（教学假设） | 本章 §5 |

符号区分（本书符号约定 §4.3）： $C_{\mathrm{gpu}}$ = 节点 `nvidia.com/gpu` capacity（通告设备数，静态）； $A_{\mathrm{gpu}}$ = 节点 allocatable（健康通告设备数）； $U_{\mathrm{bad}}$ = unhealthy 设备数； $g_{\mathrm{req}}$ = 单 Pod 的 GPU 请求量（正整数）； $n_{\mathrm{node}}$ = 节点数； $n_{\mathrm{GPU}}$ = fleet GPU 总数（同 inference 9.1 的记号）。全书用 $n$ 表示 rank 数，所以这里的 GPU 计数都带下标； $N$ （参数量）、 $B$ （batch）、 $T$ （序列长）、 $\rho$ （排队利用率）、 $u_{\mathrm{GPU}}$ （GPU 利用率，1.2 起用）沿用全书统一含义；字节数直接写「字节」。

> **说明**：本章只讲 K8S 侧的资源模型与注入机制，代码只到配置级（device plugin 配置 / CDI spec 片段 / Pod spec 片段）。MIG/vGPU 硬件分区机制见 gpu 11.1（1.2 讲平台策略）；DRA 四 kinds 与拓扑感知分配见 1.3（本章 §8 只给定位对比）；nvidia-container-toolkit 与 GPU Operator 组件栈见 1.4；XID/ECC 硬件诊断语义见 gpu 11.3（本章只讲 K8S 侧健康上报通道）；故障检测→cordon/drain 编排见 3.4。本章数值全部来自官方披露（[C] 标注）或显式标注的教学假设（本书验证约定 §6.2）；教学配置片段一律标「教学用，非生产配置」。

## 2. K8S 四个平台概念速览

scheduler 知道节点有几张 GPU，靠的是节点 status 的 allocatable 字段。先把四个平台概念摆出来（原理不展开，细节见 K8S 文档）：

- **Pod**：最小调度单位，一组共享网络命名空间与存储卷的容器。
- **Deployment**：声明期望副本数，controller 以调谐循环（reconcile loop）把实际状态驱向期望状态。
- **CRD**（Custom Resource Definition，自定义资源定义）：把自定义资源类型注册进 API，配套 controller watch 这些自定义资源的实例——本维度的平台组件（GPU Operator、批调度器、device plugin 配置）都经此机制接入 K8S。
- **kube-scheduler**：对未绑定 Pod 逐个执行「过滤→打分」，资源计算的依据就是节点 status 的 allocatable 字段。

本章的问题正是：allocatable 里的 GPU 计数从哪来、按什么规则增减。device plugin 框架就是 kubelet 侧的答案。

## 3. Extended resources：整数计数的语义

`nvidia.com/gpu` 在 K8S API 里属于扩展资源。所谓扩展资源（extended resources），是指 CPU/memory/ephemeral-storage 之外、由节点自行通告的完全限定名资源：名字形如 `<domain>/<resource>`，`kubernetes.io` 域为保留域，资源内容对 K8S 完全 opaque——K8S 不知道它是什么，只知道节点有若干个（[Kubernetes, device plugins](../references.md)，[C]，2026-11-29 核实）。正例：`nvidia.com/gpu: 8` 表示节点通告 8 个 GPU 计数单位；`example.com/foo: 4` 是 docs 的 dongle 示例。边界反例：`kubernetes.io/gpu: 8` 不合法——保留域不允许自定义；`nvidia.com/gpu: 4.5` 不合法——整数约束（下文）。

整数约束有三条（docs 逐字「Extended resources are only supported as integer resources and cannot be overcommitted. Devices cannot be shared between containers.」）：

1. **只支持整数量**。通告侧「must be advertised in integer amounts」（4 个 dongle 合法，4.5 个非法）；请求侧同理，0.5 或 1500m（= 1.5）不是合法请求量，在 API 校验层被拒（must be an integer），到不了 scheduler。3000m 合法——它等于整数 3，毫单位只是记法。
2. **不可 overcommit，requests = limits**。两者都写时必须相等；只写 limits 即可（requests 自动取同值）。所以 GPU 没有 Burstable 语义：请求 1 卡就是独占 1 卡的计数，不存在「请求半卡、上限一卡」。
3. **设备不可在容器间共享**（device plugin 分配语义）。一个设备分给一个容器后不再分给另一个容器——1.2 的 time-slicing 不是打破这条，而是让 plugin 把同一物理 GPU 通告成多个计数单位，每个单位仍独占分配。

Pod 请求片段（教学用，非生产配置）：

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: gpu-pod
spec:
  containers:
  - name: trainer
    image: registry.example/trainer:v1
    resources:
      limits:
        nvidia.com/gpu: 1     # 只写 limits；requests 自动等于 1
```

节点级通告有两条通道（[Kubernetes, device plugins](../references.md)，[C]）：其一，device plugin 经 kubelet 通告（本章 §4，GPU 走这条）；其二，直接 PATCH 节点 status——`PATCH /api/v1/nodes/<node>/status`，JSON-Patch 形如 `{"op":"add","path":"/status/capacity/example.com~1foo","value":"5"}`，其中 `~1` 是 `/` 的 RFC 6901 JSON-Pointer 编码。第二条通道适合无 plugin 的静态资源（如 dongle 计数）。

> **坑**：PATCH capacity 后立刻调度。触发条件：脚本 PATCH 节点 status 后马上创建 Pod；现象：`status.allocatable` 由 kubelet 异步更新，PATCH 只改 capacity，scheduler 读的是 allocatable——短暂窗口内新资源不可调度，Pod 暂留 Pending；规避：等 kubelet 同步 allocatable 后再提交负载，或以 allocatable 实际值为准做准入判断。

## 4. Device plugin 框架：注册、ListAndWatch、Allocate

kubelet 不内置任何 GPU 知识，发现节点上的 8 张 H100 靠的是 device plugin 框架：kubelet 导出一个 gRPC 注册服务，厂商 plugin 主动注册自己的资源名与 Unix socket，之后 kubelet 经该 socket 拉设备列表、收健康推送、发分配请求（[Kubernetes, device plugins](../references.md)，[C]；框架 feature state Stable since v1.26，API 版本 v1beta1）。

所谓 device plugin，是指实现 device plugin API（v1beta1）、以 DaemonSet 等形式跑在节点上、向 kubelet 注册并服务某类 extended resource 的厂商进程。正例：NVIDIA/k8s-device-plugin 注册资源名 `nvidia.com/gpu`；边界反例：一个只监听 TCP 端口、不在 `/var/lib/kubelet/device-plugins` 下建 Unix socket 的进程注册不上——socket 路径是硬编码的。

框架的 gRPC 接口分两侧：kubelet 导出 Registration，plugin 导出 ListAndWatch 与 Allocate（必需）及 GetPreferredAllocation 与 PreStartContainer（可选）：

| 接口 | 方向 | 语义 | 必需性 |
| --- | --- | --- | --- |
| Registration（kubelet 导出） | plugin → kubelet | 注册：socket 名、API 版本、ResourceName（须遵循 extended resource 命名 scheme） | 必需 |
| ListAndWatch | kubelet → plugin（server stream） | 返回设备列表；设备状态变化/消失时持续推送 | 必需 |
| Allocate | kubelet → plugin | 容器创建时调用，返回注入指令（§6） | 必需 |
| GetPreferredAllocation | kubelet → plugin | 从可用设备集中给出优选子集（如拓扑对齐） | 可选 |
| PreStartContainer | kubelet → plugin | 容器启动前钩子，注册期声明才调用 | 可选 |

注册与分配全流程（据 docs 概念页重绘，[Kubernetes, device plugins](../references.md)，[C]）：

```
kubelet                                    NVIDIA device plugin（DaemonSet）
  │                                              │
  │  ① Registration（plugin 主动发起）            │
  │◄─────────────────────────────────────────────│
  │    socket 名 + API v1beta1                    │
  │    + ResourceName = nvidia.com/gpu            │
  │                                              │
  │  ② ListAndWatch（server stream，长连接）      │
  │◄═════════════════════════════════════════════│
  │    设备列表（8×H100，healthy）                 │
  │    状态变化即推送（unhealthy / 设备消失）       │
  │                                              │
  │  ③ Allocate（容器创建时，逐容器调用）          │
  │─────────────────────────────────────────────►│
  │◄─────────────────────────────────────────────│
  │    AllocateResponse：env / device nodes /     │
  │    mounts / annotations / CDI 名（§6）        │
  ▼                                              │
node status 更新：capacity / allocatable ──► scheduler 过滤打分
```

两个生命周期细节决定运维行为。其一，kubelet 重启时删除 `/var/lib/kubelet/device-plugins` 下全部 Unix socket，plugin 必须监测自己 socket 的删除事件并重新注册——否则 kubelet 重启后节点 GPU 计数归零。其二，ListAndWatch 是推送式而非轮询式：设备健康变化由 plugin 主动上报，kubelet 据此减 allocatable（§5/§7），所以「坏了卡但 allocatable 没变」的第一排查点是 plugin 的健康检查路径而非 scheduler。

## 5. 节点 GPU 计数：allocatable 从哪里来

2 张卡 unhealthy 之后，scheduler 看到的是 6 还是 8？先给结论：**allocatable = 健康通告设备数，capacity 静态不变，GPU 没有系统预留项**。这是 K8S 资源模型里 GPU 与 CPU/memory 的关键差异，下面按定义逐项推。

**命题 1**（节点 GPU 计数）。设节点通告 $C_{\mathrm{gpu}}$ 个 GPU 计数单位、其中 $U_{\mathrm{bad}}$ 个被 plugin 报为 unhealthy，则

$$
A_{\mathrm{gpu}} = C_{\mathrm{gpu}} - U_{\mathrm{bad}} \qquad (1)
$$

且 $C_{\mathrm{gpu}}$ 不因 unhealthy 变化；GPU extended resource 不存在 kube-reserved/system-reserved 减项。**证明**（三步：capacity 定义 → unhealthy 扣减 → 预留项排查）：

1. capacity 是 plugin 注册时通告的设备计数，docs 逐字「Capacity count for the resource will not change」——设备故障不改 capacity。
2. docs 逐字「Once a device is marked as unhealthy, the kubelet will decrease the allocatable count for this resource on the Node」——allocatable 的唯一扣减项是 unhealthy 设备，每报一个减一。
3. K8S 系统预留（kube-reserved/system-reserved/eviction-threshold）只作用于 CPU/memory/ephemeral-storage 三类内置资源，extended resource 无预留配置项，故无第三个减项。

三步合并即式 (1)。∎

全数字代入（本章设定：8×H100 节点，2 卡 unhealthy，教学假设）： $C_{\mathrm{gpu}} = 8$ 、 $U_{\mathrm{bad}} = 2$ ， $A_{\mathrm{gpu}} = 8 - 2 = 6$ 。kubectl describe node 会显示 Capacity `nvidia.com/gpu: 8` 、Allocatable `nvidia.com/gpu: 6` ——两个数不相等是正常状态，不是配置错误。对照 CPU 侧（96 core 节点，kube-reserved 1 core + system-reserved 1 core，教学假设）：CPU allocatable = 96 − 1 − 1 = 94，减项来自系统预留；GPU 的减项只来自 unhealthy。**同一个 allocatable 字段，两类资源的减法来源不同**——把 CPU 的预留直觉搬到 GPU 上，会凭空多扣一个不存在的预留项。

一组 Pod 装不装得下，是式 (1) 的直接推论。只算 GPU 一项时，一组 Pod 可同时调度到节点，当且仅当整数请求之和不超过 allocatable：

$$
\sum_{j} g_{\mathrm{req},j} \le A_{\mathrm{gpu}} \qquad (2)
$$

**符号**： $g_{\mathrm{req},j}$ = 第 $j$ 个 Pod 的 GPU 请求量（正整数，requests = limits）。式 (2) 对完整调度是必要条件；在「只算 GPU 一项」的设定内是充要条件（完整调度还须满足亲和/污点等其他约束）。代入： $A_{\mathrm{gpu}} = 6$ 时，请求 3 GPU 的 Pod 最多落 $\lfloor 6/3 \rfloor = 2$ 个，余量 0；第 3 个 Pod 因资源不满足保持 Pending（docs 逐字「The Pod remains in the PENDING state as long as the resource request cannot be satisfied」）。证明留作练习 2。

fleet 总数是各节点计数的求和（设定：各节点独立通告，无跨节点设备池）：

$$
A_{\mathrm{GPU}}^{\mathrm{fleet}} = \sum_{i=1}^{n_{\mathrm{node}}} A_{\mathrm{gpu},i} = n_{\mathrm{GPU}} - \sum_{i} U_{\mathrm{bad},i} \qquad (3)
$$

**符号**： $n_{\mathrm{GPU}}$ = fleet GPU 总数（= $n_{\mathrm{node}} \times$ 每节点通告数，同构节点）； $A_{\mathrm{GPU}}^{\mathrm{fleet}}$ = fleet 可调度 GPU 计数。代入：4 节点 × 8 卡 = $n_{\mathrm{GPU}} = 32$ ，1 个节点坏 2 卡 → fleet allocatable = 32 − 2 = 30。容量规划（8.3）与 fleet goodput（8.2）用的都是这个 30 而非 32——**铭牌卡数与可调度卡数之差，就是故障影响的入口**。

> **坑**：以为 unhealthy 会驱逐已分配 Pod。触发条件：看到 allocatable 减少就预期坏卡上的 Pod 被重调度；现象：docs 逐字「Pods that were assigned to the failed devices will continue be assigned to this device」——已分配 Pod 继续绑在故障设备上，allocatable 扣减只挡新 Pod；规避：存量 Pod 的迁移要靠上层故障编排（cordon/drain/重调度，归 3.4），device plugin 健康上报本身不做驱逐。

## 6. Allocate 注入路径：容器拿到什么

Allocate 返回之后，容器里的进程才打得开 GPU——靠的是 AllocateResponse 里的注入指令。AllocateResponse 含 0 到多个 ContainerAllocateResponse，每个描述对一个容器的注入指令，字段共五类（[Kubernetes, device plugins](../references.md)，[C]）：annotations、device nodes（设备节点，host 路径 → 容器路径 + 权限）、environment variables、mounts、fully-qualified CDI device names。NVIDIA device plugin 用 `deviceListStrategy` 配置选择哪条注入路径，四策略（[NVIDIA, k8s-device-plugin](../references.md)，教学参照，v0.20.2 README 逐字）：

| 策略 | 注入载体 | 消费方 | 前提 |
| --- | --- | --- | --- |
| envvar（默认） | `NVIDIA_VISIBLE_DEVICES` 环境变量 | NVIDIA Container Runtime（OCI hook 读 env 注入设备） | nvidia runtime 可用（机制归 1.4） |
| volume-mounts | 设备列表以 volume mounts 传递 | NVIDIA Container Runtime | 同上 |
| cdi-annotations | CDI annotations | CDI-enabled 容器引擎（不需 NVIDIA Container Runtime） | containerd ≥1.7 / CRI-O ≥1.24 |
| cdi-cri | CRI `CDIDevices` 字段 | CDI-enabled 容器引擎（K8S 转发 CRI 字段） | 同上 |

两条 CDI 路的完全限定名处理都要求 DevicePluginCDIDevices gate 在 kubelet 与 kube-apiserver 两侧启用（alpha 1.28 → beta 1.29 → GA 1.31，[Kubernetes, device plugins](../references.md)，[C]）。

所谓 CDI（Container Device Interface，容器设备接口），是指用 vendor JSON 描述「对容器 OCI spec 做哪些编辑」的规范：设备安装软件把 JSON 写到 well-known 路径（`/etc/cdi/vendor.json`），runtime 读 JSON、校验设备存在、按 `containerEdits` 变换 OCI spec（[CNCF, CDI spec](../references.md)，[C]，spec 1.1.0）。containerEdits 按 SPEC.md@v1.1.2 的 schema 共七项：env / deviceNodes / mounts / hooks / intelRdt / additionalGIDs / netDevices（intelRdt 与 additionalGIDs 自 v0.7.0、netDevices 自 v1.1.0 加入）。

设备以完全限定名引用，格式 `vendor.com/class=name`——K8S docs 的示例是 `vendor.com/gpu=gpudevice1`，NVIDIA 场景即 `nvidia.com/gpu=<设备名>`。正例：CDI JSON 声明 kind `nvidia.com/gpu`、设备 `0` 的 containerEdits 挂 `/dev/nvidia0`，runtime 收到 `nvidia.com/gpu=0` 即执行该编辑；边界反例：引用一个 JSON 里不存在的设备名，runtime 必须报错而非静默跳过（CDI spec 逐字「Container runtimes should surface an error when a non-existent kind is requested」）。

> **坑**：按 SPEC prose 的四类列举实现 containerEdits。触发条件：读 SPEC.md@v1.1.2 prose L223「env, devices, mounts and hooks」当作完整字段集；现象：漏 intelRdt/additionalGIDs/netDevices 三项（schema 实含七项），且设备节点字段名误写 devices（schema 为 deviceNodes）；规避：以同文件 schema 为准——prose L223 四类列举滞后，本书与 1.4 一律按 schema 七项；另注意 annotations 是 CDI spec 顶层/设备级字段（AllocateResponse 的 annotations 是 K8S 侧注入字段，同名不同层），**不属于 containerEdits**。

CDI 注入路径示意（envvar 与 cdi-cri 两条路对照）：

```
AllocateResponse
  ├─ envvar 路：NVIDIA_VISIBLE_DEVICES=GPU-<uuid>
  │     └─► nvidia-container-runtime hook 读 env
  │           └─► 挂 /dev/nvidia* + 驱动库 mount ──► 容器
  └─ cdi-cri 路：CDIDevices = [nvidia.com/gpu=0]
        └─► kubelet 经 CRI 转发 ──► containerd/CRI-O
              └─► 读 /etc/cdi/nvidia.json
                    └─► containerEdits（deviceNodes/mounts/env/hooks 等七项）──► 容器
```

教学 CDI spec 片段（教学用，非生产配置；字段名据 CDI spec 1.1.0）：

```json
{
  "cdiVersion": "1.1.0",
  "kind": "nvidia.com/gpu",
  "devices": [
    {
      "name": "0",
      "containerEdits": {
        "deviceNodes": [
          {"path": "/dev/nvidia0", "hostPath": "/dev/nvidia0"}
        ]
      }
    }
  ],
  "containerEdits": {
    "deviceNodes": [
      {"path": "/dev/nvidiactl", "hostPath": "/dev/nvidiactl"},
      {"path": "/dev/nvidia-uvm", "hostPath": "/dev/nvidia-uvm"}
    ]
  }
}
```

逐字段读：kind 是 vendor 前缀 + 设备类（两段，`/` 分隔）；devices[].name 是类内设备名；设备级 containerEdits 只对该设备生效，顶层 containerEdits 对引用该 kind 下任何设备的容器都生效——`/dev/nvidiactl` 与 `/dev/nvidia-uvm` 是所有 GPU 容器共需的控制设备，放顶层。deviceNodes 的 `path` 是容器内路径（必填）、`hostPath` 是 host 路径（缺省取 path）——勿与 mounts 的 hostPath/containerPath 字段名混用。实际 NVIDIA CDI spec 由 nvidia-container-toolkit 生成（含驱动库 mount 与 hook，归 1.4），此处只示意结构。

CDI 路径的三条前提（v0.20.2 docs/cdi.md 逐字）：containerd ≥1.7 / CRI-O ≥1.24；**nvidia runtime 不得为 default runtime**（仍须安装并配置为可用 runtime）；创建关联 nvidia runtime 的 RuntimeClass，device plugin 与 DCGM exporter 等 utility pod 都经 `runtimeClassName: nvidia` 显式选择。配置侧对应 `flags.plugin.deviceListStrategy: cdi-cri`（注意嵌套在 `plugin` 段内——配置文件是 plugin 与 GFD 共享的，`plugin` 段内选项专属 plugin）。

> **坑**：容器更新后丢设备。触发条件：走 envvar 路且容器运行时更新/重建容器；现象：容器内报 `NVML: Unknown error`，设备访问丢失（docs/cdi.md 明示此问题）；规避：切 CDI 路（cdi-annotations/cdi-cri），设备注入由 runtime 按 CDI spec 重放，不依赖 hook 的一次性 env 注入。

> **坑**：不请求 GPU 的容器看见全部 GPU。触发条件：nvidia runtime 为 default runtime 且容器未请求 `nvidia.com/gpu`；现象：README WARNING——容器暴露节点全部 GPU，资源计数与实际可见设备脱节；规避：GPU 负载显式请求资源，或按 CDI 前提把 nvidia runtime 移出 default、经 RuntimeClass 显式选择。

## 7. 健康上报与故障标记：从设备到编排的接口

一张卡坏没坏，由 device plugin 的健康检查判定——这是厂商实现（NVIDIA plugin 经 NVML 事件/健康查询判定），框架只规定上报通道：ListAndWatchResponse 把设备标为 unhealthy，kubelet 减 allocatable（§5 命题 1）。框架之外，K8S 提供两条读侧接口（[Kubernetes, device plugins](../references.md)，[C]）：

- **PodResources API**（kubelet 本地 gRPC，`pod-resources/kubelet.sock`）：`List` 返回已分配设备与 Pod/容器的对应关系（Stable since v1.28）；`GetAllocatableResources` 返回节点可分配设备含 TopologyInfo（NUMA hint，Stable since v1.28，拓扑对齐用法归 1.3）；`Get` 按 Pod/容器查分配（gate 表 KubeletPodResourcesGet Stable 1.36；概念页 banner 写 Beta 1.34，以 gate 表为准）。已分配设备的故障信息经此 API 暴露——监控组件（8.1）与故障编排（3.4）从这里读「哪个 Pod 绑着坏卡」。
- **ResourceHealthStatus**（gate beta 1.36 默认开）：Pod container status 增 `allocatedResourcesStatus` 字段，暴露设备健康事件（如 over-temperature）——健康信息从节点级计数细化到 Pod 级状态。

三条 GPU 健康路径的平台分工（本章只列出接口，不展开机制）：device plugin ListAndWatch unhealthy（本章，计数级）；DRA driver NVMLDeviceHealthCheck → device taint（alpha，归 1.3）；node-problem-detector 上游无原生 GPU 检查、须 vendor custom plugin（归 3.4）。XID 码的硬件语义（什么码可恢复、什么码须换卡）归 gpu 11.3；K8S 侧拿到信号之后的 cordon/drain/重调度编排归 3.4。**本章讲到「信号进入 K8S API」为止；信号之后的动作链，由后续章节展开**。

## 8. 表达力边界：整数计数 vs DRA 结构化分配

整数计数表达不了「2 张同 NUMA 的 GPU」——这不是实现缺陷，是计数模型的表达力上界。

**命题 2**（整数计数的表达力边界）。extended resource 请求只能表达设备数量，不能表达设备身份与属性组合：存在两个语义不同的设备请求，其 extended resource 表示完全相同。**证明**（三步：构造见证 → 计数同一 → 语义分歧）：

1. **构造见证**：请求 A =「任意 2 张 GPU」、请求 B =「2 张 GPU 且同 NUMA node」。
2. **计数同一**：两者的 extended resource 表示都是 `nvidia.com/gpu: 2`——计数不携带设备身份，scheduler 无从区分。
3. **语义分歧**：A 与 B 的合法分配集合不同——8 卡分挂两个 NUMA node（每 socket 4 卡，gpu 11.1 §5 拓扑），跨 NUMA 的两卡满足 A 不满足 B，故 B 的合法分配集合是 A 的真子集；同一计数表示对应不同语义，计数模型表达力不足。∎

推论：凡需要「设备属性过滤」（型号/显存/NUMA/PCIe 拓扑）、「多设备组合约束」（GPU-NIC 对齐）、「设备共享声明」（多 Pod 引用同一设备）的请求，整数计数都表达不了。这正是 DRA（Dynamic Resource Allocation，动态资源分配）要补上的能力：以 ResourceClaim 声明结构化设备请求，driver 经 ResourceSlice 发布带属性的设备池，scheduler 用 CEL 表达式过滤分配（四 kinds 与流程归 1.3）。版本事实（[Kubernetes, DRA](../references.md)，[C]，feature-gates 表核实）：DRA GA 1.34、v1.35 起 gate 常开（不再可关）；DRAExtendedResource GA 1.37——DeviceClass 设 `extendedResourceName` 后，存量 `nvidia.com/gpu` 请求可由 DRA 后端满足，这是计数模型向结构化模型迁移的向后兼容桥。NVIDIA 侧对应 dra-driver-nvidia-gpu（v0.5.1）与 GPU Operator 双轨（ClusterPolicy/GPUCluster），均归 1.3/1.4。

> **提点**：计数模型与结构化模型的分工，是「机制与策略分离」的资源版——device plugin 把设备抽象成可数单位（机制），放置策略（同 NUMA、同 rail、同 NVLink 域）是上层自由度。计数模型够用时（整卡训练、单卡推理）它最简单；策略需要设备身份时，才值得为结构化分配付 API 复杂度。

本章只讲资源模型与注入机制，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| MIG/vGPU 硬件分区机制 | gpu 11.1 |
| 共享策略（MIG strategy / time-slicing / MPS） | 1.2 |
| DRA 四 kinds 与拓扑感知分配 | 1.3 |
| GPU Operator 与运行时栈 | 1.4 |
| XID/ECC 硬件诊断语义 | gpu 11.3 |
| 故障检测→cordon/drain 编排 | 3.4 |

## 总结

本章的心智模型：K8S 把 GPU 当作 opaque 的整数计数，资源模型分三层——计数层（scheduler 读 allocatable）、框架层（kubelet 与 device plugin 经 gRPC 注册、通告、分配）、注入层（Allocate 把设备送进容器）。整数语义是硬约束：0.5 卡请求在 API 校验层即被拒，requests = limits 不可 overcommit；allocatable = 健康通告设备数，8 卡坏 2 卡时 capacity 仍是 8、allocatable 变 6，且 unhealthy 只挡新 Pod、不驱逐已分配 Pod。容器拿到什么由 deviceListStrategy 四策略决定，CDI 路用 vendor JSON 描述对 OCI spec 的编辑，不依赖一次性 env 注入。计数不携带设备身份，「2 张同 NUMA 的 GPU」这类请求因此表达不了——这不是实现缺陷而是计数模型的表达力上界，DRA 的结构化分配正是为此而补。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| extended resources 三条规则：整数量（0.5/1500m 非法、3000m=3 合法）、requests=limits 不可 overcommit、设备不跨容器共享 | §3 规则清单 | §3、练习 1 |
| 通告双通道：device plugin（GPU）或 PATCH node status（`~1` = `/` 编码）；allocatable 异步更新有调度窗口 | §3 + 坑注 | §3 |
| device plugin 框架 Stable v1.26 / API v1beta1；Registration + ListAndWatch + Allocate 必需，GetPreferredAllocation/PreStartContainer 可选；socket 路径硬编码，kubelet 重启须重注册 | §4 接口表 + 流程图 | §4 |
| 节点 GPU 计数：allocatable = 健康通告设备数，capacity 静态，GPU 无系统预留项（预留仅 CPU/memory/ephemeral-storage） | 式 (1)，命题 1 | §5、练习 1/2 |
| 8 卡坏 2 → capacity 8 / allocatable 6；3 卡 Pod 落 2 个余 0；CPU 对照 96−2=94 减项来源不同 | 式 (1)(2) 代入 | §5、练习 1 |
| 只算 GPU 一项：调度得下当且仅当 Σg_req ≤ allocatable；fleet allocatable = n_GPU − ΣU_bad（32−2=30） | 式 (2)(3) | §5、练习 2 |
| unhealthy 不驱逐已分配 Pod（docs 逐字）；迁移靠 3.4 故障编排 | §5 坑注 | §5、3.4 |
| Allocate 注入五类字段；deviceListStrategy 四策略 envvar/volume-mounts/cdi-annotations/cdi-cri；CDI spec 1.1.0 vendor JSON → OCI edits（containerEdits schema 七项，prose 四类列举滞后），GA 1.31 | §6 策略表 + 注入图 + 坑注 | §6、练习 3 |
| CDI 三前提：containerd ≥1.7 / CRI-O ≥1.24、nvidia runtime 非 default、RuntimeClass 显式选择；配置嵌套 flags.plugin 段 | §6 前提段 | §6、1.4 |
| 健康读侧：PodResources List/GetAllocatableResources Stable 1.28、Get Stable 1.36（gate 表为准）、ResourceHealthStatus beta 1.36 | §7 接口清单 | §7、3.4/8.1 |
| 整数计数不能表达设备身份/属性组合（命题 2 反例）；DRA GA 1.34/1.35 起常开，DRAExtendedResource GA 1.37 桥接 | 命题 2 | §8、练习 4、1.3 |

## 练习

1.（计算 · [10]）资源计数代入（式 (1)(3)）：(a) 8 卡节点 2 卡 unhealthy，capacity 与 allocatable 各是多少；(b) allocatable 6 时请求 3 GPU 的 Pod 最多落几个、余量多少；(c) 请求量 1500m 与 3000m 哪个合法、为什么；(d) 4 节点 × 8 卡、仅 1 节点坏 2 卡的 fleet allocatable。校验：(a) capacity 8 不变（docs「Capacity count … will not change」）、allocatable 6；(b) 2 个余 0；(c) 1500m = 1.5 非整数非法、3000m = 3 合法；(d) 32 − 2 = 30，式 (3)。
2.（推导 · [20]）证明调度可行性推论（式 (2)）：(a) 必要性——从设备独占分配与整数计数出发，论证 Σg_req > A_gpu 时必有 Pod 分不到设备；(b) 充分性——只算 GPU 一项时，论证整数请求之和 ≤ A_gpu 则存在可行分配（提示：kubelet 逐容器 Allocate，设备计数逐一扣减）；(c) 构造反例说明若允许分数请求（如 0.5），「计数扣减」论证在哪一步失效；(d) 写出 U_bad = 0 的特例并说明其含义。校验：(d) 退化为 A_gpu = C_gpu（式 (1) 特例）；(c) 与 §3 整数约束互证——分数请求在 API 层即被拒，到不了 Allocate；(a)(b) 与 docs「PENDING state as long as the resource request cannot be satisfied」一致。
3.（代码 · [30]）CDI 注入路径逐步讲解（§6）：给定教学配置 `flags.plugin.deviceListStrategy: cdi-cri` 与 §6 的 CDI JSON 片段，(a) 写出容器请求设备 0 时的完全限定名；(b) 列出 runtime 将执行的 OCI edits（设备级与顶层各哪些设备节点）；(c) 对照 envvar 路：同一分配在 NVIDIA_VISIBLE_DEVICES 里是什么形式的值、由谁消费；(d) 解释为什么 cdi-cri 路要求 nvidia runtime 不得为 default runtime，而 device plugin 自身仍须 runtimeClassName: nvidia。校验：(a) 格式 vendor.com/class=name（K8S docs 示例 vendor.com/gpu=gpudevice1）；(b) containerEdits schema 七项 env/deviceNodes/mounts/hooks/intelRdt/additionalGIDs/netDevices（SPEC.md@v1.1.2 schema；prose L223 四类列举滞后，§6 坑注），/dev/nvidiactl 与 /dev/nvidia-uvm 在顶层；(d) 与 docs/cdi.md 三前提逐条对照。
4.（推导 · [30]）表达力边界构造（命题 2）：(a) 复述命题 2 的见证构造（请求 A/B 的计数表示与合法分配集合）；(b) 构造第三个请求 C =「2 张 GPU 且显存各 ≥40 GB 且同 NUMA」，说明 extended resources 为什么表达不了、nodeSelector + 标签能部分绕过但缺什么（提示：标签是节点级而非设备级）；(c) 用 DRA 标准属性名（resource.kubernetes.io/numaNode 等）写 DeviceClass CEL 选择器的骨架（只写属性引用与约束形式，完整 API 归 1.3）；(d) 说明 DRAExtendedResource（GA 1.37）如何让存量 nvidia.com/gpu: 2 请求由 DRA 后端满足。校验：(c) 属性名与 K8S DRA 标准设备属性页一致（numaNode/pciBusID/pcieRoot）；(d) DeviceClass.extendedResourceName 字段（[Kubernetes, DRA](../references.md)）；版本事实 GA 1.34/1.35 起常开/DRAExtendedResource GA 1.37。

## 参考

- [Kubernetes, device plugins](../references.md)：K8S device plugins 框架与 extended resources docs（key: k8s-device-plugins），[C] 官方规格披露·一手权威，2026-11-29 一手核实——框架 Stable v1.26 / API v1beta1；Registration/ListAndWatch/Allocate/GetPreferredAllocation/PreStartContainer 接口语义；socket 硬编码路径与 kubelet 重启重注册；unhealthy 逐字（allocatable 减、capacity 不变、已分配 Pod 不驱逐）；extended resources 整数/requests=limits/不可 overcommit/设备不跨容器共享逐字；PATCH node status 通告通道与 ~1 编码；PodResources API（List/GetAllocatableResources Stable 1.28、Get Stable 1.36 gate 表为准）与 ResourceHealthStatus beta 1.36；DevicePluginCDIDevices alpha 1.28 → beta 1.29 → GA 1.31；CDI 完全限定名示例 vendor.com/gpu=gpudevice1（§2-§8）
- [NVIDIA, k8s-device-plugin](../references.md)：NVIDIA/k8s-device-plugin repo（key: k8s-device-plugin-repo），教学参照·官方实现，v0.20.2（2026-11-17 release），2026-11-29 核实（README/docs/cdi.md/docs/gpu-feature-discovery/README.md 经 GitHub contents API 逐字核对）——deviceListStrategy 四策略与 flags.plugin 嵌套结构；CDI 三前提与 NVML Unknown error 问题；不请求 GPU 暴露全部 GPU 的 WARNING；MIG strategy 与共享策略（1.2 主用）（§4/§6）
- [CNCF, CDI spec](../references.md)：CDI 规范（key: cdi-spec），[C] 官方规格披露·一手权威，spec 版本 1.1.0 / repo tag v1.1.2（SPEC.md 逐字「This is CDI spec version 1.1.0」），2026-11-29 核实——vendor JSON well-known 路径 /etc/cdi/vendor.json；kind 两段命名；containerEdits schema 七项 env/deviceNodes/mounts/hooks/intelRdt/additionalGIDs/netDevices（prose L223 四类列举滞后，以 schema 为准；deviceNodes 字段 path/hostPath）；annotations 属 spec 顶层/设备级非 containerEdit；不存在 kind 须报错逐字；设备安装/runtime 注入两流程（§6）
- [Kubernetes, DRA](../references.md)：K8S DRA docs（key: k8s-dra），[C] 官方规格披露·一手权威，2026-11-29 核实——DRA GA 1.34、v1.35 gate 常开（feature-gates 表）；DRAExtendedResource GA 1.37 桥接 extendedResourceName；四 kinds 与 CEL 过滤（1.3 详展，本章 §8 定位对比）（§8）
- [Kubernetes, scheduler framework](../references.md)：K8S Scheduler Framework docs（key: k8s-scheduler-framework），[C] 官方规格披露·一手权威，2026-11-29 核实——kube-scheduler 逐 Pod 调度循环与扩展点（§2 概念速览的锚，原理不展开）（§2）
