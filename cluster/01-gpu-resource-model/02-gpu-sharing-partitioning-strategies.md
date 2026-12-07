# 1.2 GPU 共享与分区策略（GPU Sharing and Partitioning Strategies）

> 一张 H100 要跑 10 个 8 GB 的开发服务：MIG、time-slicing、MPS 三个开关怎么配，隔离与利用率各差多少？replicas=10 把通告数变成 10 倍，算力是多了 10 倍还是每个只剩 1/10？本章在 gpu 11.1 MIG 硬件分区的基础上讲平台策略：MIG strategy none/single/mixed 的调度语义、time-slicing 超卖的算力守恒与争用计算（命题 1-3）、MPS 配额边界与隔离-利用率权衡 | 前置：1.1（extended resources 整数语义与 device plugin 框架）、gpu 11.1（MIG 硬件切分，本章只引用不重推）；下游 1.3（DRA 侧共享）、2.4（多租户配额）、7.2（干扰隔离）、8.1（利用率观测） | 锚点：[NVIDIA, k8s-device-plugin](../references.md)（教学参照·官方实现，v0.20.2）、[NVIDIA, GPU Operator docs](../references.md)（[C] 官方规格披露·一手权威）、[NVIDIA, MPS docs](../references.md)（[C]）、[HAMi, HAMi repo](../references.md)（教学参照，v2.11.0）、[Kubernetes, device plugins](../references.md)（[C]，整数语义）——repo@tag 与官方 docs 2026-11-29 一手核实

## 1. 三个问题与本章设定

一张 H100 要跑 10 个各需 8 GB 显存的开发服务：配成 MIG 的 7 个实例装不下，配成 time-slicing 的 10 个 replica 又怕互相踩——隔离与密度能不能兼得？replicas=10 让节点通告 80 个 `nvidia.com/gpu`，物理算力是多了 10 倍，还是每个 replica 只剩 1/10？MPS 号称「空间分区」，它与 time-slicing 的隔离边界差在哪一格？

三个开关的精确定义分别在 §3（MIG strategy）、§4（time-slicing）、§5（MPS），MIG 硬件事实先速览（§2）。本章回答三个问题：三种共享策略各自把什么资源切给谁（§3-§6），超卖的算力怎么算（§4 命题 1-3），隔离-利用率权衡怎么量化（§7）。

**本章设定**（共享策略对比章，多平台参数在此一次说清，全章都用这一组数字）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台版本 | K8S v1.37（stable 1.37.2）；NVIDIA/k8s-device-plugin v0.20.2；MPS 支持自 v0.15.0 实验性 | [Kubernetes, device plugins](../references.md) + [NVIDIA, k8s-device-plugin](../references.md)，2026-11-29 核实 |
| 节点几何 | 8×H100 SXM 80 GB（132 SM / 3.35 TB/s / L2 50 MB），MIG profile 几何见 gpu 11.1 §6 | gpu 11.1（指引，不重推） |
| 示例负载（全章代入用的同一组负载） | 小型推理/开发服务：常驻显存 8 GB、活跃时占满所分配算力的时间占比 $u_{\mathrm{GPU},i} = 0.08$ （占空比：活跃时间占比）；饱和吞吐 $`\mathrm{TP}_{\mathrm{solo}}`$ = 100 req/s | 教学假设（显式标注，非披露值） |
| 共享配置 | time-slicing replicas=10（README 示例值）；MIG single 7×1g.10gb；MPS replicas=4 | [NVIDIA, k8s-device-plugin](../references.md) README |
| 异构共享对照 | HAMi v2.11.0（2026-11-04，§6） | [HAMi, HAMi repo](../references.md)，教学参照 |

符号区分（本书符号约定 §4.3）： $n_{\mathrm{replica}}$ = 每 GPU 的共享访问份数（通告乘数）； $k$ = 单 GPU 上并发活跃的 replica 数； $u_{\mathrm{GPU}}$ = 物理 GPU 利用率（GPU 忙碌时间占比，0-1；下标用来区分不同利用率——inference 8.5 的 quota 利用率是 $u_{\mathrm{quota}}$ 、9.1 的时价是 $u_P/u_D$ ，裸字母 $u$ 在全书另有所指）； $u_{\mathrm{GPU},i}$ = replica i 单独运行所需的 GPU 时间占比（需求）； $`\mathrm{TP}_{\mathrm{solo}}`$ = 单 replica 独占时的饱和吞吐（req/s）； $`\mathrm{TP}_{i}`$ = 共享下 replica i 的实际吞吐； $`\mathrm{Mem}_{\mathrm{gpu}}`$ = 单 GPU 显存容量（GB，按 $10^{9}$ B）； $`\mathrm{Mem}_{\mathrm{req}}`$ = 单 replica 常驻显存需求； $C_{\mathrm{gpu}}$ / $C_{\mathrm{adv}}$ = 共享前物理 GPU 计数 / 共享后通告计数（同 1.1 的 capacity 语义）。

$f_{\mathrm{SM}}$ 、 $f_{\mathrm{mem}}$ = MIG 切片分数（见 gpu 11.1 式 (3)，本章只引用不重推）。全书 $n$ 表示 rank 数、 $n_{\mathrm{GPU}}$ 表示 fleet GPU 总数； $\rho$ 是排队利用率、 $q_{\mathrm{quota}}$ 是配额、 $G$ 是 goodput，都沿用全书统一含义；字节数直接写「字节」。

> **说明**：MIG 的 GI/CI/切片几何与实例上界是硬件机制，gpu 11.1 §6 已讲，作已知事实，本章不重推硬件切分；vGPU/SR-IOV 硬件虚拟化见 gpu 11.1 §7；MPS 的 CUDA 层机制（control daemon/server 架构、SM 百分比限额）只给指针（[NVIDIA, MPS docs](../references.md)，[C]）；DRA 侧共享声明（ConsumableShares，alpha）见 1.3；共享后的干扰隔离与 SLO 达标率见 7.2，利用率指标采集见 8.1。代码只到配置级（device plugin ConfigMap / MIG strategy / Pod spec 片段）；数值全部来自官方披露或显式教学假设（本书验证约定 §6.2），「实测」项讲机制、引官方披露，不是新跑 benchmark；教学配置一律标「教学用，非生产配置」。

## 2. MIG 硬件分区速览（gpu 11.1，不重推）

平台策略建立在硬件切分之上（gpu 11.1 §6 已讲，本节只列结论与指针，切片计数与 profile 表不重推）。所谓 MIG（Multi-Instance GPU，多实例 GPU），是指 Ampere 起（compute capability 8.0+）GPU 的硬件分区机制，本章直接用它的四条结论：

1. **两类切片**：SM slice 每片约 1/7（官方印法 roughly），memory slice 每片 1/8（容量 + 带宽 + 内存控制器 + cache 一起切）；L2 随 memory slice 方向切分，逐 profile 数值以官方表为准（gpu 11.1 §6 坑注）。
2. **两级实例**：GI（GPU Instance）= 切片 + 引擎，是内存保护与带宽 QoS 的边界；CI（Compute Instance）= GI 内 SM 切片的子集，共享所属 GI 的显存与引擎。
3. **实例上界与空闲显存**（gpu 11.1 命题 2，作已知事实）：GI 数 ≤ min(SM 切片数, memory 切片数) = 7（A30 = 4）；7×1g 组合用满 SM 而显存只用 7/8——第 8 个 memory slice 必然空闲（H100 为 10 GB）。
4. **隔离等级**（gpu 11.1 Table 3 已列）：MIG 有 SM 性能隔离、内存保护、带宽 QoS、错误隔离；MPS 只有内存保护（SM 按百分比逻辑共享、无错误隔离）；streams 全无。

H100 80 GB 的 profile 数值（gpu 11.1 §6 式 (3) 代入，不重推）：1g.10gb 得 SM 132/7 ≈ 18.9、容量 10 GB、带宽 418.75 GB/s；4g.40gb + 3g.40gb 双实例组合 SM 7/7、显存 8/8 同时用满。平台侧的问题从「硬件怎么切」变成「切好的（或未切的）设备怎么暴露成 K8S 可调度资源」，这正是本章要讲的平台内容。

## 3. MIG strategy：none / single / mixed 的调度语义

硬件切好之后，scheduler 看到的「小 GPU」数量由 device plugin 的 `migStrategy` 配置决定，三值（[NVIDIA, k8s-device-plugin](../references.md)，教学参照，v0.20.2 README + GFD README 逐字，2026-11-29 核实）：

| strategy | 暴露的资源名 | 计数语义 | 节点几何假设 |
| --- | --- | --- | --- |
| none（默认） | `nvidia.com/gpu` | 1 计数 = 1 全 GPU | 不切分（或忽略 MIG 设备） |
| single | `nvidia.com/gpu` | 1 计数 = 1 MIG 设备 | **所有 GPU 切成相同尺寸分区**（GFD 逐字假设） |
| mixed | `nvidia.com/mig-<slice_count>g.<memory_size>gb` | 1 计数 = 1 指定 profile 的 MIG 设备 | 允许异构几何 |

全数字代入（本章设定 8×H100）：none 通告 `nvidia.com/gpu: 8`；single 且每卡 7×1g.10gb 通告 `nvidia.com/gpu: 56`（8×7，GFD README 的 A100 示例结构相同：8 GPU × 7 分区 = 56，`nvidia.com/gpu.count=56`、`nvidia.com/gpu.product` 覆写为 `A100-SXM4-40GB-MIG-1g.5gb`、`nvidia.com/mig.strategy=single`）；mixed 且每卡 4g.40gb + 3g.40gb 通告 `nvidia.com/mig-4g.40gb: 8` 与 `nvidia.com/mig-3g.40gb: 8`，共 16 个设备计数（切片守恒核对：SM 4+3 = 7/7、显存 4+4 = 8/8，gpu 11.1 §6 组合）。

调度语义的差异在请求侧：single 复用 1.1 的整数计数——Pod 写 `nvidia.com/gpu: 1` 拿到的是 1 个 MIG 设备而非全卡，capacity/allocatable 按设备数计（1.1 式 (1) 的 $C_{\mathrm{gpu}}$ 变为 56），1.1 命题 1 原样适用；mixed 则按 profile 名请求（`nvidia.com/mig-1g.10gb: 1`），不同 profile 是不同资源名、各自独立计数，节点可同时存在多种 profile 的 allocatable。正例：mixed 节点上推理 Pod 请求 1g.10gb、训练 Pod 请求 3g.40gb，各扣各的计数；边界反例：single 节点上请求 `nvidia.com/mig-1g.10gb` 不会命中——该资源名只在 mixed 下存在。

配置片段（教学用，非生产配置；v0.20.2 配置文件结构）：

```yaml
version: v1
flags:
  migStrategy: "mixed"     # none | single | mixed，默认 none
  plugin:
    deviceListStrategy: "envvar"
    deviceIDStrategy: "uuid"
```

部署侧两条接线。其一，per-node 配置：ConfigMap 装多份命名配置，节点标签 `nvidia.com/device-plugin.config` 指向其一，标签变更即触发 plugin 重配置（README 逐字语义）——异构集群里 MIG 节点与非 MIG 节点各用各的配置。

其二，Operator 轨：GPU Operator 经 ClusterPolicy `spec.mig.strategy` 切换策略，MIG 几何由 mig-parted ConfigMap 预置（all-disabled / all-enabled / all-1g.10gb / all-balanced 等预设，device-filter 支持混合卡型），MIG Manager 先把几何配好、device plugin 再暴露已存在的设备（[NVIDIA, GPU Operator docs](../references.md)，[C]，gpu-operator-mig 页）。**几何配置先于资源通告**——plugin 不创建 MIG 实例，只暴露；Ampere 切分需 GPU reset 而 Hopper+ 免 reset 的代际差异见 gpu 11.1 §6 坑注，不重述。

版本注（v0.20.0 新增，[NVIDIA, k8s-device-plugin](../references.md) CHANGELOG）：MIG profile 后缀 `-me` / `+me.all` / `+gfx`（媒体引擎扩展）暴露为独立 K8S 资源；replicated 与 MIG 资源可配 packed/distributed 分配策略——distributed 在平局时优先不同物理 GPU，是设备级放置策略的入口（拓扑感知放置归 1.3/2.3）。

## 4. time-slicing：replicas 超卖与算力守恒

不切硬件也能共享：time-slicing 让多个 workload 在同一张卡上交错执行，plugin 把每张卡通告成 $n_{\mathrm{replica}}$ 个计数单位（[NVIDIA, k8s-device-plugin](../references.md)，教学参照，README 逐字）。所谓超卖（oversubscription：通告计数超过物理设备数，不是算力增加），是指通告层把 1 张物理 GPU 记成多份可调度资源：

$$
C_{\mathrm{adv}} = C_{\mathrm{gpu}} \times n_{\mathrm{replica}} \qquad (1)
$$

**符号**： $C_{\mathrm{adv}}$ = 共享后通告计数； $C_{\mathrm{gpu}}$ = 物理 GPU 数； $n_{\mathrm{replica}}$ = 每 GPU 份数。代入 README 示例：8 GPU × replicas 10 → 通告 80 个 `nvidia.com/gpu`（kubectl describe node 的 Capacity 显示 80）。配置（教学用，非生产配置）：

```yaml
version: v1
sharing:
  timeSlicing:
    renameByDefault: true            # 资源名改为 nvidia.com/gpu.shared
    failRequestsGreaterThanOne: true # 请求 >1 即失败（推荐，默认 false 保兼容）
    resources:
    - name: nvidia.com/gpu
      replicas: 10
```

两个开关的语义：`renameByDefault=true` 把资源名改为 `<name>.shared`，让共享资源与非共享资源在请求侧可区分；`failRequestsGreaterThanOne=true` 时请求超过 1 个共享资源的容器 Allocate 失败，Pod 报 `UnexpectedAdmissionError`、须手动删除重建（README 逐字）。为什么推荐后者？因为请求 2 个共享 GPU **不等于**拿到 2 份算力——README 逐字「requesting more than one shared GPU does not imply that you will get guaranteed access to a proportional amount of compute power」，把请求 1 当作访问权而非独占资源，才是共享资源的正确语义。

### 4.1 算力守恒：超卖不产生算力

10 个 replica 都满载时，每个能拿到多少吞吐？先给界：**总吞吐不超过单 replica 独占时的饱和吞吐，公平分时每个至多其 1/k**——这是守恒结论，不是经验值。

**命题 1**（算力守恒上界）。 $k$ 个计算饱和（始终有请求积压）的 replica 共享 1 GPU，则

$$
\sum_{i=1}^{k} \mathrm{TP}_{i} \le \mathrm{TP}_{\mathrm{solo}} \qquad (2)
$$

且 CUDA 公平分时 $`\mathrm{TP}_{i} = \mathrm{TP}_{\mathrm{solo}}/k`$ 。**证明**（三步：每请求工作量固定 → GPU 时间供给守恒 → 公平分时代入）：

1. 设每请求消耗固定 GPU 时间 $w$ （秒/请求）。饱和意味着 GPU 始终忙碌，每墙钟秒供给 1 GPU·秒，故 $`\sum_i \mathrm{TP}_i \cdot w = 1`$ ，即 $`\sum_i \mathrm{TP}_i = 1/w = \mathrm{TP}_{\mathrm{solo}}`$ ，上界取等。
2. CUDA 对共享 GPU 上的进程给平等时间片（README 逐字「CUDA will simply give an equal share of time to all of the GPU processes across all of the clients」）。教学假设每 replica 单进程，则每 replica 得 $1/k$ 的 GPU 时间， $`\mathrm{TP}_i = \mathrm{TP}_{\mathrm{solo}}/k`$ 。
3. 非饱和或不等分时各方吞吐只减不增，式 (2) 上界不变。∎

全数字代入（示例负载 $`\mathrm{TP}_{\mathrm{solo}}`$ = 100 req/s，教学假设）： $k = 4$ 饱和 replica 各得 ≤ 25 req/s、总和 ≤ 100； $k = 10$ 各得 ≤ 10 req/s。**$n_{\mathrm{replica}}$ 不出现在上界里**——通告 80 个计数与物理吞吐上界无关，超卖改变的是调度层的准入计数，不是机制层的算力供给。

> **提点**：通告是策略层、算力是机制层——time-slicing 只动前者。这与 1.1 §8「计数模型与结构化模型的分工」是同一件事的两面：计数可以任意放大，物理资源守恒不动。

### 4.2 争用计算：什么时候超卖是赚的

饱和是坏情况；开发服务多数时间空闲，超卖才有收益。设 replica i 单独运行时需 $u_{\mathrm{GPU},i}$ 的 GPU 时间占比（占空比），流体近似下（忽略上下文切换开销与瞬时抖动，吞吐与分得 GPU 时间成正比）：

**命题 2**（无争用条件）。 $k$ 个需求为 $u_{\mathrm{GPU},i}$ 的 replica 共享 1 GPU，全部需求可同时满足，当且仅当

$$
\sum_{i=1}^{k} u_{\mathrm{GPU},i} \le 1 \qquad (3)
$$

**证明**（两步：必要性用时间供给守恒，充分性用流体加权公平分配）：

1. **必要性**：若 $\sum_i u_{\mathrm{GPU},i} > 1$ ，每墙钟秒需求超过 1 GPU·秒供给，积压随时间线性增长，故必有 replica 的需求得不到满足。
2. **充分性**：若 $\sum_i u_{\mathrm{GPU},i} \le 1$ ，取权重为 $u_{\mathrm{GPU},i}$ 的流体公平分配，每 replica 恰分得 $u_{\mathrm{GPU},i}$ 的 GPU 时间（供给 1 足够覆盖），需求全部满足。∎

同构需求下式 (3) 即 $k \le 1/u_{\mathrm{GPU},i}$ 。代入示例负载： $u_{\mathrm{GPU},i} = 0.08$ 、 $k = 10$ 得 $\sum_i u_{\mathrm{GPU},i} = 0.8 \le 1$ ，无争用； $u_{\mathrm{GPU},i} = 0.3$ 得 $\sum_i u_{\mathrm{GPU},i} = 3.0 > 1$ ，必有争用——同一 replicas=10，是否划算由负载占空比决定。

争用发生时（ $\sum_i u_{\mathrm{GPU},i} > 1$ ），公平分给每 replica $1/k$ 的 GPU 时间，吞吐按比例折减：

$$
\mathrm{TP}_{i} = \mathrm{TP}_{\mathrm{solo},i} \cdot \min\left(1, \frac{1}{k \cdot u_{\mathrm{GPU},i}}\right) \qquad (4)
$$

**符号**： $`\mathrm{TP}_{\mathrm{solo},i}`$ = replica i 独占时的吞吐（需求受限时）。全数字代入（示例负载）： $u_{\mathrm{GPU},i} = 0.08$ 、 $k = 10$ 无争用，物理利用率 $u_{\mathrm{GPU}} = 0.8$ ——10 个各占 8% 时间的服务把一张卡填到 80%，这是统计复用收益； $u_{\mathrm{GPU},i} = 0.3$ 、 $k = 10$ 争用，每 replica 分得 0.1 而需求 0.3，吞吐比 $0.1/0.3 = 1/3$ ，完成时间变为 3 倍。**超卖的收益与代价都由负载需求定量决定，配置只决定准入份数**。

### 4.3 replica 设计上界

replicas 该配多少？两个独立约束取小：

**命题 3**（replica 设计上界）。同构 replica（需求 $u_{\mathrm{GPU},i}$ 、显存 $`\mathrm{Mem}_{\mathrm{req}}`$）下，无争用且显存需求不超物理容量的份数上界为

$$
n_{\mathrm{replica}} \le \min\left(\left\lfloor \frac{1}{u_{\mathrm{GPU},i}} \right\rfloor, \left\lfloor \frac{\mathrm{Mem}_{\mathrm{gpu}}}{\mathrm{Mem}_{\mathrm{req}}} \right\rfloor\right) \qquad (5)
$$

**证明留作练习 3**（路线：争用项由命题 2、显存项由需求预算计数，两项独立取 min）。全数字代入（示例负载 $u_{\mathrm{GPU},i} = 0.08$ 、 $`\mathrm{Mem}_{\mathrm{req}}`$ = 8 GB、H100 $`\mathrm{Mem}_{\mathrm{gpu}}`$ = 80 GB）：争用项 $\lfloor 1/0.08 \rfloor = 12$ ，显存项 $\lfloor 80/8 \rfloor = 10$ ，上界 min(12, 10) = 10——README 示例的 replicas=10 恰是示例负载的显存受限最优值。若 $u_{\mathrm{GPU},i} = 0.3$ ，争用项 $\lfloor 1/0.3 \rfloor = 3$ ，上界降到 3。

> **坑**：把显存项当隔离保证。触发条件：按式 (5) 配 replicas=10 后以为每 replica 有 8 GB 显存配额；现象：time-slicing **无任何显存强制**——每 replica 可见全部 80 GB（README 逐字「each workload has access to the GPU memory」），10×8 = 80 GB 只是需求预算，任一 replica 超分到 16 GB 就把邻居推向 OOM；规避：显存项只用于需求侧预算，要硬配额走 MPS（§5）或 MIG；另注意共享卡是同一 fault domain——GPU 级致命错误（XID 重置等，语义归 gpu 11.3）波及卡上全部 replica（README 逐字「if one workload crashes, they all do」，这里指 GPU 级致命错误，不是单进程普通退出）。

> **坑**：以为公平分按 replica 计。触发条件：一个 replica 容器内跑多个 CUDA 进程；现象：CUDA 平等时间片分给**所有 GPU 进程**（README 逐字「across all of the clients」），多进程 replica 拿到更大份额，单进程 replica 被挤占——time-slicing 没有 per-replica 公平保证；规避：共享卡上约束每 replica 单进程，或把公平性需求交给 MPS/MIG 的配额机制。

共享的节点级约束：同一 sharing 方法作用于节点全部 GPU，**不可 per-GPU 配置**（README 逐字）；可 time-slice 的资源 = `nvidia.com/gpu` + mixed MIG 策略产生的资源（如 `nvidia.com/mig-1g.10gb` 再超卖）——MIG 与 time-slicing 可组合：先硬件切 1/7，再在切片上时间超卖，隔离边界仍是 MIG 切片。节点标签 `nvidia.com/gpu.sharing-strategy=time-slicing` 与 `nvidia.com/<resource>.replicas` 供 nodeSelector 区分共享/非共享节点（GFD 标签，renameByDefault=false 时 product 标签追加 `-SHARED` 后缀）。

## 5. MPS：空间共享与配额边界

time-slicing 无隔离，MIG 要硬件支持，中间档位是 MPS（Multi-Process Service，多进程服务）：它让多个进程的 CUDA kernel 在同一 GPU 上**空间并发**（不同进程的 kernel 同时占 SM，而非 time-slicing 的时间交错），device plugin 自 v0.15.0 起实验性支持（[NVIDIA, k8s-device-plugin](../references.md)，教学参照，README WARNING 逐字「As of v0.15.0 of the device plugin, MPS support is considered experimental」；CUDA 层机制归 [NVIDIA, MPS docs](../references.md)，[C]）。

device plugin 的 MPS 由 control daemon 管理，与 time-slicing 的关键差异是**配额强制**（README 逐字语义）：显存按 replica 等分——每 client 上限为总显存的 $1/n_{\mathrm{replica}}$ ；计算容量同样按 replica 限额。代入示例负载：H100 80 GB、replicas=4 → 每 client 显存上限 80/4 = 20 GB、计算上限 1/4 = 25%。配置（教学用，非生产配置）：

```yaml
version: v1
sharing:
  mps:
    renameByDefault: true
    resources:
    - name: nvidia.com/gpu
      replicas: 4
```

三条边界（README NOTE/WARNING 逐字，版本 v0.20.2）：

1. **与 time-slicing 互斥**——「Time-slicing and MPS are mutually exclusive」，一节点只能其一。
2. **MIG 开启的设备不支持 MPS**——「Sharing with MPS is currently not supported on devices with MIG enabled」，所以 MPS 与 MIG 不能组合（对照 §4：time-slicing 可叠在 mixed MIG 资源上）。
3. **仅 `nvidia.com/gpu` 全 GPU**——MPS 不作用于 MIG profile 资源。

隔离等级对照 gpu 11.1 Table 3（MIG User Guide 为准，不重推）：MPS 有内存保护（每 client 显存上限由 control daemon 强制；MPS docs 披露其提供 memory 与 SM partitioning 能力，SM 侧是百分比限额而非物理切片），**无带宽 QoS、无错误隔离**——一个 client 的致命错误仍可能波及共享者。所以 MPS 的「空间分区」是配额意义的分区（显存/算力上限强制），不是 MIG 意义的物理隔离（性能与错误边界）。节点标签 `nvidia.com/gpu.sharing-strategy=mps` 、 `nvidia.com/mps.capable` 标识配置状态。实验性意味着生产采用须自担版本风险——DRA 轨的 MPS 支持（MPSSupport gate）同样是 alpha 默认关（归 1.3），两条轨都未 GA。

## 6. HAMi：平台侧异构共享

没有 MIG 硬件（消费级卡、Ampere 之前的数据中心卡）时，细粒度共享靠平台软件：HAMi（Heterogeneous AI Computing Virtualization Middleware，异构 AI 计算虚拟化中间件）以软件层 vGPU 切片实现显存与算力配额，不依赖硬件分区（[HAMi, HAMi repo](../references.md)，教学参照，Project-HAMi/HAMi v2.11.0，2026-11-04 核实）。其核心 HAMI-core（vCUDA）经 CUDA API 拦截（hijacking）在调用层限制每容器的显存分配与算力使用——隔离发生在软件 API 层而非硬件层，所以能作用于不支持 MIG 的卡，也能给出比 MIG profile 更细的粒度（教学例：30% 算力 + 3 GB 显存的请求）。Volcano 的 GPUVirtualization 特性集成 HAMI-core 做调度侧配额统计（[Volcano, docs](../references.md)，[C]；调度统计见 2.4）。边界注：vGPU/SR-IOV 的**硬件**虚拟化机制见 gpu 11.1 §7，HAMi 是纯平台软件方案，两者隔离强度不可混同——API 拦截挡不住绕过 CUDA API 的直接硬件访问，信任边界弱于 MIG 物理分区。本章只给定位与版本事实，配置与调度细节不在此展开。

## 7. 隔离-利用率权衡

三种策略的差距可以逐格量化：把示例负载（8 GB 常驻、 $u_{\mathrm{GPU},i} = 0.08$ 占空比、活跃时占满所分配算力，教学假设）放到 8×H100 节点上，四种配置逐格算：

```
同一张 H100（132 SM / 80 GB），三种平台策略的设备视图
MIG single（7×1g.10gb）      time-slicing（replicas=10）    MPS（replicas=4）
┌──────┬──────┬─────┬──────┐ ┌─────────────────────────┐  ┌─────────────────────────┐
│ GI0  │ GI1  │ ... │ GI6  │ │ replica0 ... replica9   │  │ client0 ... client3     │
│1/7 SM│1/7 SM│     │1/7 SM│ │ 同一算力时间轴交错执行   │  │ 空间并发，各占算力上限   │
│10 GB │10 GB │     │10 GB │ │ 无隔离：全显存可见、     │  │ 显存上限 20 GB/client   │
└──────┴──────┴─────┴──────┘ │ 同一 fault domain       │  │ 算力上限 25%/client     │
 硬件物理分区：SM/显存/带宽/  └─────────────────────────┘  └─────────────────────────┘
 错误四重隔离；第 8 个 memory    统计复用：利用率可填满，     配额强制：显存/算力有界，
 slice 空闲（gpu 11.1 命题 2）   隔离为零                     无错误隔离（gpu 11.1 Table 3）
```

| 配置 | 密度（replica/节点） | 物理利用率（示例负载） | 显存使用 | 隔离（SM/显存/带宽/错误） |
| --- | --- | --- | --- | --- |
| 独占全卡（none） | 8 | $u_{\mathrm{GPU}} = 0.08$ /卡 | 8×8 = 64 GB / 640 GB = 10% | 全（整卡独占） |
| MIG single 7×1g.10gb | 56（7×） | SM 侧 0.08（占空比保持，空间隔离） | 7×8 = 56 GB/卡 = 70%；搁浅 24 GB/卡 = 30% | 有/有/有/有 |
| time-slicing r=10 | 80（10×） | $u_{\mathrm{GPU}} = 0.80$（统计复用） | 需求 10×8 = 80 GB/卡 = 100%，**无强制** | 无/无/无/无 |
| MPS r=4 | 32（4×） | $u_{\mathrm{GPU}} = 0.32$ | 上限 20 GB/client，需求 8 GB 留余量 | 逻辑/有/无/无 |

逐行读表。MIG 行：密度 56 = 8×7，每 replica 拿 1/7 SM + 10 GB 切片；显存需求 8 GB 对 10 GB profile 每切片搁浅 2 GB，7 切片共 14 GB，加空闲的第 8 个 memory slice 10 GB（gpu 11.1 命题 2），每卡搁浅 24 GB = 30%；节点级 56×8 = 448 GB / 640 GB = 70%，192 GB 不可用。SM 侧利用率仍是 0.08——占空比负载在专属切片上活跃 8% 时间，物理 SM 忙碌占比不变；MIG 买到的是**隔离与确定性**（带宽 QoS、错误边界），不是利用率。

time-slicing 行：10 个占空比 0.08 的 replica 在时间轴上串接， $\sum_i u_{\mathrm{GPU},i} = 0.8$ 无争用（命题 2），利用率从独占的 0.08 升到 0.80——**10 倍统计复用收益**，代价是零隔离与显存无强制（§4 坑注）。MPS 行：4 client 空间并发， $\sum_i u_{\mathrm{GPU},i} = 0.32$ ，显存/算力有硬上限但无错误隔离，密度与利用率都居中。

权衡的结构：**隔离强度与统计复用收益反向**。MIG 用物理切片换四重隔离，代价是 profile 粒度搁浅（本例 30% 显存）与占空比负载的低 SM 利用率；time-slicing 用零隔离换满统计复用（利用率上界由 $\sum_i u_{\mathrm{GPU},i}$ 而非切片几何决定）；MPS 居中——配额强制但无错误边界。选型没有唯一正确答案，是带数值的工程权衡，给三条决策规则：

1. **不可信多租户 / 延迟 SLO 敏感** → MIG：带宽 QoS 与错误隔离是硬需求，30% 显存搁浅是隔离的价格；profile 粒度不合时换 mixed 几何（§3）而非放弃隔离。
2. **可信批处理 / 开发机 / 突发轻载** → time-slicing：replicas 按式 (5) 取 min(争用项, 显存项)，示例负载得 10；接受零隔离与 GPU 级 fault domain 共担。
3. **可信进程、需显存硬上限、卡不支持 MIG** → MPS（实验性自担风险）或 HAMi（软件配额，§6）；要错误隔离则回到 MIG 或整卡。

利用率数字的观测约定（DCGM GR_ENGINE 族字段、采样限制）见 8.1，共享后的干扰抑制与 SLO 达标率见 7.2——本章算到配置侧的理论上界为止，不替代实测。

本章只讲共享策略的配置侧机制，相关细节的去处：

| 想深入的方向 | 章节 |
| --- | --- |
| MIG 硬件切分几何与 vGPU/SR-IOV | gpu 11.1 |
| DRA 侧共享声明（ConsumableShares） | 1.3 |
| 多租户配额 | 2.4 |
| 干扰隔离与 SLO 达标率 | 7.2 |
| 利用率观测 | 8.1 |

## 总结

本章的心智模型：共享策略是隔离强度与统计复用收益反向的三档权衡——MIG 用物理切片换 SM/显存/带宽/错误四重隔离，time-slicing 用零隔离换时间轴上的统计复用，MPS 居中做配额强制但无错误边界。超卖不产生算力：replicas=10 把通告计数放大到 80，k 个饱和 replica 的总吞吐仍不超过单 replica 独占的 100 req/s，公平分时各得 1/k；replica 数上界由争用项与显存项取 min，示例负载得 min(12, 10) = 10，且显存项只是需求预算、不是隔离保证。同一组占空比 0.08 的开发服务，独占利用率 0.08、time-slicing 填到 0.80，MIG 的 SM 侧却仍是 0.08 还要搁浅 30% 显存——隔离买的是确定性，不是利用率。机制上这是因为通告是策略层、算力是机制层：计数可以任意放大，每墙钟秒 1 GPU·秒的时间供给守恒不动。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| MIG 硬件速览：SM slice 1/7、memory slice 1/8、GI/CI 两级、实例上界 7、7×1g 空闲 1/8 显存（gpu 11.1 命题 2 作已知，不重推） | §2 四条结论 | §2、gpu 11.1 §6 |
| MIG strategy：none 全卡 / single 同构 MIG 设备复用 nvidia.com/gpu（8×7=56）/ mixed 按 profile 名独立计数（4g+3g → 8+8=16） | §3 策略表 | §3、练习 1 |
| 几何先于通告：MIG Manager/mig-parted 配几何，plugin 只暴露；per-node 配置经 nvidia.com/device-plugin.config 标签 | §3 部署段 | §3、1.4 |
| 超卖通告计数：C_adv = C_gpu × n_replica（8×10=80）；renameByDefault → .shared；failRequestsGreaterThanOne=true 推荐 | 式 (1) + 配置 | §4、练习 1 |
| 算力守恒：k 饱和 replica 总吞吐 ≤ TP_solo，公平分各 1/k（100 req/s → k=4 各 25）；n_replica 不在上界中 | 式 (2)，命题 1 | §4.1、练习 2 |
| 无争用当且仅当 Σu_GPU,i ≤ 1（流体近似）；u_GPU=0.08×10=0.8 无争用，u_GPU=0.3×10=3.0 → 吞吐 1/3、减速 3× | 式 (3)(4)，命题 2 | §4.2、练习 3/4 |
| replica 设计上界 = min(floor(1/u_GPU,i), floor(Mem_gpu/Mem_req)) = min(12,10) = 10；显存项是需求预算非隔离保证 | 式 (5)，命题 3 | §4.3、练习 3 |
| time-slicing 零隔离：全显存可见、同一 fault domain（GPU 级错误共担）、公平分按进程非按 replica、节点级统一不可 per-GPU | §4 坑注 ×2 + 节点约束 | §4、7.2 |
| MPS：v0.15.0 起实验性；与 time-slicing 互斥、MIG 卡不支持、仅全 GPU；显存等分 + 算力限额（80/4=20 GB、25%）；有内存保护无错误隔离 | §5 三边界 + 配额 | §5、练习 4、gpu 11.1 Table 3 |
| HAMi v2.11.0：CUDA API 拦截的软件 vGPU 配额，不依赖 MIG 硬件；信任边界弱于物理分区 | §6 | §6 |
| 权衡对比：密度 8/56/80/32，MIG 显存搁浅 24 GB/卡（30%）、SM 利用率 0.08；TS 利用率 0.80 零隔离；MPS 居中 0.32 | §7 对比表 | §7、练习 4 |
| 选型三规则：不可信/延迟敏感 → MIG；可信轻载 → TS 按式 (5)；需显存硬上限无 MIG → MPS/HAMi | §7 决策规则 | §7 |

## 练习

1.（计算 · [10]）通告计数代入（式 (1)、§3）：(a) 8 GPU 节点 time-slicing replicas=10 的通告计数与资源名（renameByDefault=true 时）；(b) MIG single 每卡 7×1g.10gb 的通告计数与三个 GFD 标签值（strategy/count/product 形式）；(c) mixed 每卡 4g.40gb+3g.40gb 的资源名与各自计数，并核对切片守恒；(d) single 节点上请求 nvidia.com/mig-1g.10gb 会发生什么。校验：(a) 80、nvidia.com/gpu.shared（README 示例）；(b) 56，标签形式对照 GFD README 的 A100 示例（count=56、product 含 MIG-1g.5gb、strategy=single）；(c) SM 4+3=7/7、显存 4+4=8/8（gpu 11.1 §6 组合）；(d) 资源名不存在、不命中（§3 边界反例）。
2.（推导 · [20]）证明命题 1（算力守恒）：(a) 写出每请求 GPU 时间 w 与饱和吞吐的关系 TP_solo = 1/w；(b) 用 GPU 时间供给守恒推导式 (2)，说明上界何时取等；(c) 代入 TP_solo=100 req/s、k=4 与 k=10 的每 replica 上界；(d) 解释为什么 n_replica 不出现在上界中、k=1 时退化为独占。校验：(c) 25 与 10 req/s、总和 100；(b) 公平分依据 README「equal share of time to all of the GPU processes」逐字；(d) k=1 时式 (2) 取等 TP_1 = TP_solo。
3.（推导 · [30]）证明命题 3（replica 设计上界）并代入：(a) 由命题 2 推争用项 floor(1/u_GPU,i)；(b) 论证显存项 floor(Mem_gpu/Mem_req) 是需求预算上界（无强制）；(c) 说明两项独立、取 min 的构造（任一项越界即违反对应约束），代入 u_GPU=0.08、Mem_req=8 GB、Mem_gpu=80 GB；(d) u_GPU=0.3 时上界变多少、哪一项成为瓶颈；(e) 对照 MPS：显存项的语义从预算变成硬配额，式 (5) 哪部分不变、哪部分加强。校验：(c) min(12,10)=10 与 README 示例 replicas=10 一致；(d) floor(1/0.3)=3，争用项瓶颈；(e) §5 配额强制逐字（等分上限）。
4.（计算 · [30]）隔离-利用率权衡（§7，示例负载教学假设）：(a) 四种配置的每节点密度与倍数；(b) MIG single 的每卡显存使用率、搁浅量（profile 圆整 + 空闲切片两项）与节点级 unused；(c) time-slicing 与独占的物理利用率对比（u_GPU），并说明 MIG 的 SM 侧利用率为什么仍是 0.08；(d) MPS replicas=4 的显存/算力上限与 sum_u；(e) 为「不可信多租户推理」与「内部开发机」各选一种策略，用 (b)(c) 的数值说明理由。先预测 (c) 中哪种配置利用率最高再算。校验：(a) 8/56/80/32；(b) 56/80=70%、搁浅 7×2+10=24 GB/卡（30%）、节点 640−448=192 GB；(c) 0.80 vs 0.08（10 倍），MIG 占空比保持（§7 读表）；(d) 20 GB、25%、0.32；(e) 与 §7 决策规则一致。

## 参考

- [NVIDIA, k8s-device-plugin](../references.md)：NVIDIA/k8s-device-plugin repo（key: k8s-device-plugin-repo），教学参照·官方实现，v0.20.2（2026-11-17 release），2026-11-29 核实（README / docs/gpu-feature-discovery/README.md 经 GitHub contents API 逐字核对）——migStrategy none/single/mixed 与 mixed 资源名格式；single 同构假设与 GFD 标签覆写示例（8×7=56）；time-slicing replicas 超卖（8×10=80 示例）、renameByDefault/failRequestsGreaterThanOne 语义与 UnexpectedAdmissionError 逐字、无隔离/全显存可见/同一 fault domain 逐字、equal share of time 逐字、节点级统一约束、可 time-slice 资源含 mixed MIG；MPS 实验性（v0.15.0 WARNING）/互斥 NOTE/MIG 卡不支持 NOTE/仅全 GPU、显存等分 + 算力限额逐字；sharing-strategy/mps.capable/device-plugin.config 标签；v0.20.0 -me/+me.all/+gfx 与 packed/distributed（§2-§5/§7）
- [NVIDIA, GPU Operator docs](../references.md)：NVIDIA GPU Operator 官方 docs（key: gpu-operator-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——gpu-operator-mig 页：ClusterPolicy spec.mig.strategy 切换、mig-parted ConfigMap 预设（all-disabled/all-enabled/all-1g.10gb/all-balanced）与 device-filter、MIG Manager 几何先于分配（§3）
- [NVIDIA, MPS docs](../references.md)：NVIDIA MPS 官方 docs（key: nvidia-mps-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——多进程共享 GPU 的 CUDA 层机制（空间并发、地址空间）指针；device-plugin 侧配额语义以 README 为准（§5）
- [HAMi, HAMi repo](../references.md)：Project-HAMi/HAMi repo（key: hami），教学参照·官方实现，v2.11.0（2026-11-04，GitHub API 核实），2026-11-29——异构 GPU 共享、HAMI-core（vCUDA）CUDA API 拦截、Volcano GPUVirtualization 集成；vGPU/SR-IOV 硬件机制指针 gpu 11.1（§6）
- [Kubernetes, device plugins](../references.md)：K8S device plugins 框架 docs（key: k8s-device-plugins），[C] 官方规格披露·一手权威，2026-11-29 核实——extended resources 整数语义与设备不跨容器共享（1.1 已讲，本章 §4 超卖与其关系）；allocatable/capacity 语义（§3/§4）
- [Kubernetes, DRA](../references.md)：K8S DRA docs（key: k8s-dra），[C] 官方规格披露·一手权威，2026-11-29 核实——DRA 侧共享与 ConsumableCapacity（beta 1.36）定位指针，NVIDIA driver MPSSupport/TimeSlicingSettings alpha 归 1.3（§5/§1 边界）
- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——GPUVirtualization 特性集成 HAMI-core（§6 指针；调度统计见 2.4）
