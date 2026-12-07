# 7.2 干扰隔离与抑制（Interference Isolation and Suppression）

> 离线 BE 把 LLC 占满、把内存带宽吃光，在线推理的 P99 延迟凭什么不被拖垮？CAT 切的是 cache 空间（way 容量），MBA 节的是内存带宽（时间），两者怎么耦合？隔离拧得越紧在线越稳、离线越饿——这道干扰与利用率的权衡怎么算出 Pareto 前沿？本章在 7.1 混部架构与 1.2 GPU 共享之上讲平台侧的隔离机制：干扰通道分类、cgroup v2 隔离原语、Intel RDT/resctrl 的 CAT 容量 way 计算（命题 1）与 MBA 节流计算（命题 2）及耦合、干扰-利用率权衡（命题 3）、CPU suppress 在线延迟保护（命题 4）、GPU 共享干扰、干扰检测-抑制闭环与 SLO 保障 | 前置：7.1（QoS 五类/reclaim/在线优先）、1.2（GPU 共享策略，本章只引用不重推）、2.2（抢占）；下游 7.3（利用率与潮汐）、8.1（干扰指标观测） | 锚点：[Linux kernel, resctrl](../references.md)（[C] 官方规格披露·一手权威）、[Linux kernel, cgroup v2](../references.md)（[C]）、[Koordinator, docs](../references.md)（[C]，v1.8）、[Koordinator, repo](../references.md)（教学参照，v1.8.0）、[Song et al., 2025](../references.md)（[B]，C-Koordinator）、[NVIDIA, k8s-device-plugin](../references.md)（教学参照，v0.20.2）——kernel docs 与官方 docs 2026-11-29/30 一手核实

## 1. 三个问题与本章设定

离线 BE 作业把 16 MiB 的 LLC 占满、把 100 GB/s 的内存带宽吃到 80 GB/s，同机在线推理的 P99 延迟从 10 ms 飙到 23 ms。隔离该拧哪几个旋钮，各拧多少？这是第一个问题。

第二个问题：CAT 给 BE 4 个 way、MBA 给 BE 50% 带宽，这两个数字一个管空间一个管时间，为什么必须一起配？第三个问题：隔离越紧在线 SLO 达标率越高、离线可用资源越少，有没有一组配置能同时最大化两者？

三个问题分别落在 §3（CAT way 怎么分）、§4（MBA 怎么节）、§5（权衡怎么算），CPU 与内存侧的延迟保护在 §6，GPU 共享干扰在 §7，检测-抑制闭环在 §8。本章回答：干扰从哪几条通道进来（§2），每条通道用什么原语隔离、量怎么算（§3-§6），隔离强度与利用率怎么权衡（§5 命题 3），干扰怎么检出并抑制（§8）。

**本章设定**（干扰隔离推导重章，数值在此一次说清，全章都用这一组数字）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台版本 | K8S v1.37；Koordinator v1.8.0；Linux cgroup v2 / resctrl（kernel docs）；NVIDIA/k8s-device-plugin v0.20.2 | [Koordinator, repo](../references.md) + [Linux kernel, resctrl](../references.md)，2026-11-29/30 核实 |
| 算例节点 | 单 socket 16 物理核（在线 8 核 + BE 8 核）；LLC 16 way × 1 MiB = 16 MiB；每核最大内存带宽 $B_{\mathrm{core}}$ = 10 GB/s；内存控制器 / L3 external 峰值 $B_{\mathrm{peak}}$ = 100 GB/s | 教学几何（way 数与每核带宽取 kernel resctrl docs 的 SKL 示例量级，显式标注教学用） |
| 算例负载 | 在线 LS 推理：working set $\omega_{\mathrm{on}}$ = 12 MiB、基线延迟 $L_0$ = 10 ms、P99 预算 $L_{\mathrm{SLO}}$ = 15 ms；离线 BE 批：working set $\omega_{\mathrm{BE}}$ = 16 MiB | 教学假设（显式标注，非披露值） |
| 隔离旋钮 | CAT：BE way 数 $w_{\mathrm{BE}}$（在线 $w_{\mathrm{on}} = 16 - w_{\mathrm{BE}}$）；MBA：BE 节流比例 $f_{\mathrm{MBA}}$；CPU suppress 阈值 $\mathrm{thr}$ = 0.65 | Koordinator 默认 BE catRangeEndPercent 30 / cpuSuppressThresholdPercent 65（§3/§6） |
| 官方披露数字 | memory QoS redis 51.32→47.25 ms / 149.0→161.9 MB/s；Performance Collector RSS 341→366 MiB；C-Koordinator 干扰预测 >90.3% / RT 改善 16.7-36.1% | §6/§8 标明各自测什么 |

符号区分（本书符号约定 §4.3）： $W_{\mathrm{LLC}}$ = LLC 总 way 数（16）； $w_{\mathrm{on}}$ / $w_{\mathrm{BE}}$ = 在线 / BE 分得 way 数； $\ell_{\mathrm{way}}$ = 每 way 容量（1 MiB）； $\omega_{\mathrm{on}}$ / $\omega_{\mathrm{BE}}$ = 在线 / BE working set（MiB）； $m_{\mathrm{on}}$ / $m_{\mathrm{BE}}$ = 在线 / BE cache miss 比例（0-1）； $B_{\mathrm{core}}$ = 每核最大内存带宽（GB/s，按 $10^9$ B/s 计）； $B_{\mathrm{peak}}$ = 内存控制器峰值带宽； $B_{\mathrm{BE}}$ = BE 聚合带宽上限； $n_{\mathrm{on}}$ / $n_{\mathrm{BE}}$ = 在线 / BE 核数； $f_{\mathrm{MBA}}$ = MBA 节流比例（0-1）； $L_{\mathrm{on}}$ / $L_0$ / $L_{\mathrm{SLO}}$ = 在线实际 / 基线 / SLO 预算延迟（ms）； $A_{\mathrm{on}}$ = 在线 SLO 达标率（0-1，区别于 inference 9.1 的 attainment 目标 $\theta$ ）； $k$ = 延迟惩罚系数（教学假设）； $k_{\mathrm{rep}}$ = 共享 GPU 并发 replica 数（§7 引用 1.2 的 $k$ ，与本章延迟惩罚系数 $k$ 不是一回事）； $\mathrm{TP_{BE}}$ = 离线吞吐（归一化）； $C_{\mathrm{node}}$ = 节点核数； $D_{\mathrm{on}}$ = 在线 CPU 用量（核）； $\mathrm{thr}$ = CPU suppress 阈值比例。 $u_{\mathrm{GPU}}$ = GPU 利用率（§7 引用 1.2 的记号， $u$ 加下标标明资源）； $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet 规模。全书 $n$ 表示 rank 数，所以这里的 fleet 计数都带下标； $\rho$ 表示排队利用率； $C_{\mathrm{cap}}$ 在 7.1/7.3 两章指在线 request 容量，在 2.2/8.2/8.3/10.2 指集群总容量，同一个符号不同章含义不同，不能互相代入；字节数直接写「字节」。

> **说明**：MIG 硬件切分（GI/CI/SM slice/memory slice）与 GPU 共享算力守恒见 1.2（命题 1-3）与 gpu 11.1，本章不重推硬件机制；reclaim 的计算与 QoS 五类见 7.1，本章只讲隔离与干扰；抢占原生机制见 2.2；干扰指标（CPI/PSI）的采集与 fleet 观测归 8.1，本章讲检测-抑制闭环的平台动作。代码只到配置级（resctrl schemata / cgroup v2 接口 / Koordinator SLO ConfigMap 片段）。数值全部来自官方披露或显式标注的教学假设（本书验证约定 §6.2）；「实测」项讲机制、引官方披露，不是新跑 benchmark。教学配置都标「教学用，非生产配置」。

## 2. 混部干扰通道与 cgroup v2 隔离原语

干扰从哪几条通道进来？同机在线离线共享的不是「CPU」这一个抽象资源，而是五条物理通道，每条的隔离原语不同：

```
混部干扰通道与隔离原语（脊节点 16 核 / 16 MiB LLC / 100 GB/s）
┌─────────────────────────────────────────────────────────────┐
│ 在线 LS（8 核）          │ 离线 BE（8 核）                    │
│  ┌──────────┐            │  ┌──────────┐                     │
│  │ CPU 时间 │←─通道1─→  │  │ CPU 时间 │  cgroup cpu.max/weight│
│  └──────────┘            │  └──────────┘  + Group Identity   │
│  ┌──────────┐            │  ┌──────────┐                     │
│  │ LLC 容量 │←─通道2─→  │  │ LLC 容量 │  RDT CAT（way 空间）  │
│  └──────────┘            │  └──────────┘                     │
│  ┌──────────┐            │  ┌──────────┐                     │
│  │ 内存带宽 │←─通道3─→  │  │ 内存带宽 │  RDT MBA（时间节流）  │
│  └──────────┘            │  └──────────┘                     │
│  ┌──────────┐            │  ┌──────────┐                     │
│  │ 网络/IO  │←─通道4─→  │  │ 网络/IO  │  cgroup io / tc       │
│  └──────────┘            │  └──────────┘                     │
│  ┌──────────┐            │  ┌──────────┐                     │
│  │ GPU 共享 │←─通道5─→  │  │ GPU 共享 │  MIG/time-slicing(1.2)│
│  └──────────┘            │  └──────────┘                     │
└─────────────────────────────────────────────────────────────┘
通道1 CPU 调度延迟 / 通道2 LLC 容量驱逐 / 通道3 内存带宽饱和
通道4 网络带宽与包率 / 通道5 GPU SM 与显存带宽争用
```

所谓干扰（interference），是指同机 workload 经共享物理通道相互拖慢的现象，与「资源不够」的容量问题不同：容量问题靠 reclaim（7.1）解决，干扰问题靠隔离原语解决。正例：BE 把 LLC 占满，在线 working set 被驱逐、miss 率升、延迟涨（通道 2）。边界反例：在线自己 request 80 核只用 20 核造成的「闲置」不是干扰，那是 reclaim 的来源（7.1 §4）——干扰是「你用了我也要用的物理通道」，不是「你预留了没用」。

**cgroup v2 隔离原语**（[Linux kernel, cgroup v2](../references.md)，[C]，cgroup-v2.html + K8S cgroups 页）。cgroup v2 限的是**量**（CPU 时间 / 内存字节 / IO / pids），不是内核面（内核面隔离归 9.1 沙箱）：

| 接口 | 语义 | 混部用途 |
| --- | --- | --- |
| `cpu.max` = `"$MAX $PERIOD"` | CFS 带宽限（每 PERIOD 至多 MAX 微秒），默认 max 100000 | BE CPU 上限（cfsQuota 策略） |
| `cpu.max.burst` | 突发累积额度 | 在线抗突发（CPU Burst） |
| `cpu.weight` | 按权重分 CPU 时间（竞争时） | 在线权重压 BE |
| `memory.min` / `memory.low` | 硬保护 / 软保护，回收时优先保 | 在线内存保护 |
| `memory.high` | 超阈值节流回收（不 OOM kill） | BE 内存节流 |
| `io` | 块 IO 带宽 / IOPS 限 | BE 磁盘 IO 限 |

cgroup v2 有 **no internal process constraint**（进程只能挂叶节点，内部节点不能同时有进程与子控制器），`cgroup.controllers` 列可用控制器、`subtree_control` 启停。Koordinator 节点侧经 Koordlet + RuntimeProxy 按 QoS 设这些接口：LSR/LS 设 `memory.min`/`low` 保护、BE 设 `memory.high` 节流（§6 memory QoS）。

cgroup 管 CPU 时间与内存字节，但**管不了 LLC 容量与内存带宽**——这两条通道（通道 2/3）要靠 Intel RDT（§3-§4），因为 cache way 与内存控制器不在 cgroup 的计量对象里。

> **说明**：cgroup 与 RDT 是互补而非替代——cgroup 限「CPU 时间片 / 内存字节 / IO 量」（可计量的消耗），RDT 限「cache 空间 way / 内存带宽节流」（硬件 QoS 寄存器）。一个 BE Pod 可以同时被 `cpu.max` 限时间、被 CAT 限 way、被 MBA 限带宽，三者互不干扰。

## 3. CAT 切的是空间：LLC way 怎么分

CAT 怎么把 LLC 切给在线和 BE？所谓 CAT（Cache Allocation Technology，缓存分配技术），是指 Intel RDT 里按 capacity bitmask（CBM）给每个资源组（CLOS）分配 LLC way 容量的机制——**它切的是空间**（哪些 way 归谁填），不是时间（[Linux kernel, resctrl](../references.md)，[C]，resctrl.html）。

LLC 是 way 组相联： $W_{\mathrm{LLC}}$ 个 way，每 way 容量 $\ell_{\mathrm{way}}$ ，总容量 $W_{\mathrm{LLC}} \cdot \ell_{\mathrm{way}}$ 。CBM 是一个 $W_{\mathrm{LLC}}$ 位掩码，`info/L3/cbm_mask` 等于 100%（全 way），每个置位 bit 对应一个 way。

**way 分配的计算**。设在线分 $w_{\mathrm{on}}$ 个 way、BE 分 $w_{\mathrm{BE}}$ 个 way，则各自容量：

$$
K_{\mathrm{on}} = w_{\mathrm{on}} \cdot \ell_{\mathrm{way}}, \qquad K_{\mathrm{BE}} = w_{\mathrm{BE}} \cdot \ell_{\mathrm{way}} \qquad (1)
$$

**命题 1**（CAT 容量守恒与 exclusive 划分）。exclusive 模式下各 CLOS 的 CBM 互不重叠，故 $w_{\mathrm{on}} + w_{\mathrm{BE}} \le W_{\mathrm{LLC}}$ ，容量守恒 $K_{\mathrm{on}} + K_{\mathrm{BE}} \le W_{\mathrm{LLC}} \cdot \ell_{\mathrm{way}}$ ；shareable（默认）模式允许 CBM 重叠，重叠 way 被多组共享填。

**证明**（CBM 位计数 → 重叠语义，两步）：

1. 每个 way 对应 CBM 一个 bit，exclusive 模式禁止两组 CBM 有公共置位 bit（`echo exclusive > mode` 时若重叠报 `schemata overlaps`），故置位 bit 总数 ≤ $W_{\mathrm{LLC}}$ ，即 $w_{\mathrm{on}} + w_{\mathrm{BE}} \le W_{\mathrm{LLC}}$ 。
2. shareable 模式无此约束，两组 CBM 可重叠，重叠 way 双方都能填（共享），故容量和不守恒（可超总容量，但物理 way 仍只有 $W_{\mathrm{LLC}}$ 个，重叠是共享不是凭空多出）。∎

代入算例节点（ $W_{\mathrm{LLC}}$ = 16、 $\ell_{\mathrm{way}}$ = 1 MiB）：exclusive 划分 $w_{\mathrm{on}}$ = 12、 $w_{\mathrm{BE}}$ = 4 → $K_{\mathrm{on}}$ = 12 MiB、 $K_{\mathrm{BE}}$ = 4 MiB，12 + 4 = 16 = $W_{\mathrm{LLC}}$ 守恒。CBM（16 位）：在线 `0x0fff`（bit 0-11）、BE `0xf000`（bit 12-15），按位或 `0x0fff | 0xf000 = 0xffff`（= cbm_mask 100%）、按位与 `0x0fff & 0xf000 = 0`（无重叠，exclusive）。resctrl schemata 写法（教学用，非生产配置）：

```bash
# mount -t resctrl resctrl /sys/fs/resctrl
# 在线组 p_on：低 12 way；BE 组 p_be：高 4 way
echo "L3:0=0fff" > /sys/fs/resctrl/p_on/schemata
echo "L3:0=f000" > /sys/fs/resctrl/p_be/schemata
# 默认组收回其余 way（exclusive 须先缩默认组避免重叠）
```

Koordinator 的 percent 接口（[Koordinator, docs](../references.md)，[C]，slo-config resctrlQOS）：`catRangeStartPercent` / `catRangeEndPercent` 按百分比映射 way，LSR/LS 默认 0-100（全 way），**BE 默认 catRangeEndPercent 30**（限约 30% way）。算例节点 16 way × 0.30 = 4.8 way——平台按整数 way 圆整（本章教学取干净的 4 way = 25% 便于计算，官方默认 30% 是百分比，圆整到具体 way 数依平台 `min_cbm_bits` 与 `sparse_masks`）。`min_cbm_bits` 是掩码最少连续置位数，`sparse_masks=0` 时只支持连续 1（多数 Intel 平台），故 way 分配是连续区间而非任意散点。

**miss 率：空间怎么变成时间**。分到的 way 少于 working set 就 miss。教学容量模型（显式标注：均匀访问近似，非实测）：miss 比例 $m = \max(0, 1 - K/\omega)$ ， $K$ 为分得容量、 $\omega$ 为 working set。代入算例负载：BE $K_{\mathrm{BE}}$ = 4 MiB、 $\omega_{\mathrm{BE}}$ = 16 MiB → $m_{\mathrm{BE}} = 1 - 4/16 = 0.75$ ；在线 $K_{\mathrm{on}}$ = 12 MiB、 $\omega_{\mathrm{on}}$ = 12 MiB → $m_{\mathrm{on}} = 1 - 12/12 = 0$（恰好装下）。

**BE 的 75% miss 就是它向内存带宽通道（通道 3）注入流量的来源**——这是 CAT（空间）与 MBA（时间）耦合的起点（§4）。

> **坑**：把 CAT 当带宽隔离。触发条件：见 BE 只分 4 way 就以为 BE 的内存带宽也被限到 25%；现象：BE miss 率 0.75 反而把大量流量灌进内存通道，带宽不降反升；规避：CAT 限的是 cache 容量（空间），miss 升→内存访问升→带宽需求升，带宽要靠 MBA 单独节（§4）。少给 way 不等于少给带宽，两者方向相反。

## 4. MBA 节的是时间：每核带宽与 CAT 的耦合

MBA 怎么限内存带宽，为什么它和 CAT 必须一起配？所谓 MBA（Memory Bandwidth Allocation，内存带宽分配），是指 Intel RDT 里按百分比节流核心内存带宽的机制——**它节的是时间**（核心访存被插入延迟），不是空间（[Linux kernel, resctrl](../references.md)，[C]，resctrl.html）。

关键语义：MBA 百分比是**每核节流**，不是全局带宽帽。`info/MB/bandwidth_gran` 给出节流粒度（百分比圆整到最近硬件步长），`delay_linear` 标延迟刻度线性与否（纯信息），`thread_throttle_mode` 标同物理核多线程取 max 还是 per-thread。

**MBA 聚合带宽的计算**。设 BE 跑 $n_{\mathrm{BE}}$ 核、节流比例 $f_{\mathrm{MBA}}$ 、每核最大带宽 $B_{\mathrm{core}}$ ，则 BE 聚合带宽上限：

$$
B_{\mathrm{BE}} = n_{\mathrm{BE}} \cdot f_{\mathrm{MBA}} \cdot B_{\mathrm{core}}, \qquad B_{\mathrm{BE}} \le B_{\mathrm{peak}} \qquad (2)
$$

**命题 2**（MBA 每核语义与聚合上界）。MBA 百分比作用于单核，聚合上限随核数线性放大，且受内存控制器峰值 $B_{\mathrm{peak}}$ 硬顶；故「同一百分比、不同核数」给出不同聚合带宽，百分比不是全局帽。

**证明**（每核节流 → 核数聚合 → 峰值硬顶，三步）：

1. 每核被节流到 $f_{\mathrm{MBA}} \cdot B_{\mathrm{core}}$ （kernel docs 逐字：MBA 是 core specific mechanism）。
2. $n_{\mathrm{BE}}$ 核聚合 $n_{\mathrm{BE}} \cdot f_{\mathrm{MBA}} \cdot B_{\mathrm{core}}$ ，核数越多聚合越大（docs 示例：单线程 10% 与 4 线程 10% 聚合带宽不同）。
3. 聚合再大也超不过内存控制器 / L3 external 峰值 $B_{\mathrm{peak}}$ （docs 示例：20 线程各 50% 每核 5 GB/s = 100 GB/s 恰好打满 L3 external 100 GB/s，再升百分比也无更多带宽）。∎

代入算例节点（ $B_{\mathrm{core}}$ = 10 GB/s、 $B_{\mathrm{peak}}$ = 100 GB/s、 $n_{\mathrm{BE}}$ = 8、 $f_{\mathrm{MBA}}$ = 0.5）：每核帽 0.5 × 10 = 5 GB/s，聚合 $B_{\mathrm{BE}} = 8 \times 5 = 40$ GB/s ≤ 100 GB/s。在线 8 核 100% → 聚合 80 GB/s。两者帽和 40 + 80 = 120 GB/s > 100 GB/s 峰值——**若在线离线同时饱和，物理带宽仍争用**（MBA 帽和可超峰值，因为每核节流是上限不是保证）。kernel docs 的 SKL 示例（24 核、L2 external 每核 10 GB/s 聚合 240 GB/s、L3 external 100 GB/s）正是此理：20 线程 50% 各 5 GB/s = 100 GB/s 打满 L3 external，百分比才 50% 却已无更多带宽。

**CAT-MBA 耦合**。CAT 与 MBA 不是独立旋钮，而是经 miss 率耦合的一对：

```
CAT（空间）与 MBA（时间）经 miss 率耦合
  CAT 给 BE 少 way ──→ BE miss 率 m_BE 升 ──→ BE 内存带宽需求升
                                              │
                                              ▼
  MBA 给 BE 低百分比 ──→ BE 聚合带宽帽 B_BE 降 ──→ BE 访存被节流 stall
                                              │
  两者须共配：少 way + 高 MBA = BE 容量受限（miss 多但带宽够，stall 在 cache）
              多 way + 低 MBA = BE 带宽受限（miss 少但带宽不够，stall 在内存）
```

耦合怎么算（算例负载）：BE 带宽需求 $\approx m_{\mathrm{BE}} \times$ 饱和访问率。设 BE 饱和访问率折合 100 GB/s（教学），则 $m_{\mathrm{BE}}$ = 0.75 时需求 75 GB/s，而 MBA 帽 $B_{\mathrm{BE}}$ = 40 GB/s < 75 → BE 被节流 stall（带宽受限）。若 CAT 给 BE 多 way（ $w_{\mathrm{BE}}$ = 12 → $m_{\mathrm{BE}}$ = 1 − 12/16 = 0.25），需求降到 25 GB/s < 40 帽 → BE 不再带宽受限（转为容量宽松）。

**所以 CAT 决定 miss 率（带宽需求），MBA 决定实际拿到的带宽（供给），两者共同决定 BE stall 在哪一侧**。在线侧：CAT 保 $w_{\mathrm{on}}$ = 12 → $m_{\mathrm{on}}$ = 0 → 在线带宽需求低 → 在线延迟稳，这正是隔离保护在线的机制。

resctrl 还有 MBA 软件控制器（mount 选项 `mba_MBps`）：用 MBM 计数器读实际带宽、反馈调百分比，保证「actual bandwidth < user specified bandwidth」，把百分比接口换成 MiBps 绝对值接口（[Linux kernel, resctrl](../references.md)，[C]）。Koordinator slo-config 的 `mbaPercent` 默认 100（LSR/LS/BE 均 100，即默认不节 MBA，只节 CAT），生产按需下调 BE 的 mbaPercent。

> **坑**：把 MBA 百分比当全局带宽帽。触发条件：见 mbaPercent 50 就以为 BE 总带宽被限到峰值的 50%（50 GB/s）；现象：BE 核数从 8 扩到 16，聚合帽从 40 GB/s 翻到 80 GB/s，在线被挤；规避：MBA 是每核节流（命题 2），聚合 = 核数 × 百分比 × 每核带宽，扩核须同步下调百分比才能守住聚合帽；要绝对带宽帽用 mba_MBps 软件控制器。

## 5. 隔离拧多紧：在线达标率与离线吞吐的反向关系

隔离该拧多紧？先给结论：**隔离越紧（BE way 越少、MBA 越低），在线 SLO 达标率越高、离线可用资源越少；不存在同时最大化两者的配置**。这是结构结论，不是经验值。推导分四步：先建在线 miss→延迟→达标率链，再建离线资源→吞吐链，然后证两条链对隔离旋钮单调反向，最后扫旋钮得 Pareto 前沿。关键一步是「在线 miss 率随 BE way 增而升、离线吞吐随 BE way 增而升」——同一个旋钮对两边方向相反。

**在线链**。exclusive 划分 $w_{\mathrm{on}} = W_{\mathrm{LLC}} - w_{\mathrm{BE}}$ ，在线 miss 率（§3 容量模型）：

$$
m_{\mathrm{on}} = \max\left(0,\ 1 - \frac{(W_{\mathrm{LLC}} - w_{\mathrm{BE}}) \cdot \ell_{\mathrm{way}}}{\omega_{\mathrm{on}}}\right) \qquad (3)
$$

在线延迟随 miss 率线性涨（教学模型， $k$ 为惩罚系数），达标率按预算截断：

$$
L_{\mathrm{on}} = L_0 (1 + k \cdot m_{\mathrm{on}}), \qquad A_{\mathrm{on}} = \begin{cases} 1 & L_{\mathrm{on}} \le L_{\mathrm{SLO}} \\ L_{\mathrm{SLO}} / L_{\mathrm{on}} & L_{\mathrm{on}} > L_{\mathrm{SLO}} \end{cases} \qquad (4)
$$

**离线链**。离线吞吐受「cache 容量 fraction」与「带宽 fraction」中较紧的一侧限（教学 min 模型，显式标注）：

$$
\mathrm{TP_{BE}} = \min\left(\frac{w_{\mathrm{BE}}}{W_{\mathrm{LLC}}},\ f_{\mathrm{MBA}}\right) \cdot \mathrm{TP_{max}} \qquad (5)
$$

**命题 3**（干扰-利用率单调权衡）。在式 (3)-(5) 模型下， $A_{\mathrm{on}}$ 对 $w_{\mathrm{BE}}$ 非增、 $\mathrm{TP_{BE}}$ 对 $w_{\mathrm{BE}}$ 与 $f_{\mathrm{MBA}}$ 非减；故在线达标率与离线吞吐不可同时最大化，Pareto 前沿由 $(w_{\mathrm{BE}}, f_{\mathrm{MBA}})$ 扫出。

**证明**（逐链单调性，三步）：

1. **在线侧**： $w_{\mathrm{BE}}$ 增 → $w_{\mathrm{on}} = W_{\mathrm{LLC}} - w_{\mathrm{BE}}$ 减 → 式 (3) $m_{\mathrm{on}}$ 非减 → 式 (4) $L_{\mathrm{on}}$ 非减 → $A_{\mathrm{on}}$ 非增（达标率随延迟升而降）。
2. **离线侧**： $w_{\mathrm{BE}}$ 增 → $w_{\mathrm{BE}}/W_{\mathrm{LLC}}$ 增， $f_{\mathrm{MBA}}$ 增 → 带宽 fraction 增，式 (5) min 的两项各非减 → $\mathrm{TP_{BE}}$ 非减。
3. **方向相反**：两者对同一旋钮 $w_{\mathrm{BE}}$ 方向相反（ $A_{\mathrm{on}}$ 非增、 $\mathrm{TP_{BE}}$ 非减），故前沿上再增 $w_{\mathrm{BE}}$ 则 $A_{\mathrm{on}}$ 不增、再减则 $\mathrm{TP_{BE}}$ 不增，没有同时改进两者的方向，Pareto 前沿成立。∎

单调是非严格的： $w_{\mathrm{BE}} \le 7$ 平台区 $L_{\mathrm{on}} \le L_{\mathrm{SLO}}$ 、 $A_{\mathrm{on}} \equiv 1.0$ 平坦，区内 $w_{\mathrm{BE}} < 7$ 的配置被 $w_{\mathrm{BE}} = 7$ 支配（同达标率、更高离线吞吐），前沿从平台区右端 $w_{\mathrm{BE}} = 7$ 起算（full-grid 见下）。

代入算例节点（ $W_{\mathrm{LLC}}$ = 16、 $\omega_{\mathrm{on}}$ = 12 MiB、 $L_0$ = 10 ms、 $L_{\mathrm{SLO}}$ = 15 ms、 $k$ = 2、 $\mathrm{TP_{max}}$ = 100），扫四组配置：

| $w_{\mathrm{BE}}$ | $f_{\mathrm{MBA}}$ | $w_{\mathrm{on}}$ | $m_{\mathrm{on}}$ | $L_{\mathrm{on}}$ (ms) | $A_{\mathrm{on}}$ | $\mathrm{TP_{BE}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 30% | 14 | 0 | 10.0 | 1.000 | 12.5 |
| 4 | 50% | 12 | 0 | 10.0 | 1.000 | 25.0 |
| 8 | 70% | 8 | 0.333 | 16.67 | 0.900 | 50.0 |
| 12 | 100% | 4 | 0.667 | 23.33 | 0.643 | 75.0 |

逐行读表：

- $w_{\mathrm{BE}}$ = 2/4：在线 $w_{\mathrm{on}}$ = 14/12 ≥ $\omega_{\mathrm{on}}$ = 12，working set 装得下、 $m_{\mathrm{on}}$ = 0、延迟 10 ms、达标率 1.0——在线满 SLO，但离线吞吐只有 12.5/25（隔离紧、离线饿）。
- $w_{\mathrm{BE}}$ = 8：在线 $w_{\mathrm{on}}$ = 8 < 12， $m_{\mathrm{on}}$ = 1 − 8/12 = 0.333、延迟 16.67 ms > 15 预算、达标率 15/16.67 = 0.9，离线吞吐升到 50。
- $w_{\mathrm{BE}}$ = 12：在线 $w_{\mathrm{on}}$ = 4， $m_{\mathrm{on}}$ = 0.667、延迟 23.33 ms、达标率 0.643，离线吞吐 75。

**在线达标率从 1.0 非增到 0.643，离线吞吐从 12.5 非减到 75**（2 → 4 达标率平坦，非严格单调）——命题 3 的权衡逐格兑现。

工程选点要扫全网格（full-grid $w_{\mathrm{BE}}$ = 0..16，不是表中四个点）： $A_{\mathrm{on}} = 1.0$ 平台一直延续到 $w_{\mathrm{BE}}$ = 7（ $w_{\mathrm{on}}$ = 9、 $m_{\mathrm{on}}$ = 0.25、 $L_{\mathrm{on}}$ = 15.0 ms 恰触预算）。所以在线 SLO 硬约束（ $A_{\mathrm{on}}$ ≥ 0.99）的 $w_{\mathrm{BE}}$ 上界是 **7 而非 4**，离线吞吐封顶 $\min(7/16, 1) \times 100$ = **43.75**（ $f_{\mathrm{MBA}}$ = 100%）；若在线可容忍 10% 违约（ $A_{\mathrm{on}}$ ≥ 0.9），可取 $w_{\mathrm{BE}}$ = 8（ $A_{\mathrm{on}}$ = 0.9 恰达）、离线吞吐 50。

表中 {2,4,8,12} 只是示意网格点，4 → 8 之间还有 5/6/7 三个满达标点，不可从 off-grid 表格泛化「只有 ≤4 满 SLO」。这组数字是教学模型（min 吞吐 + 线性延迟惩罚），不是实测；实测的干扰-延迟关系由 CPI/PSI 检测（§8）标定，模型给的是结构与方向。

两个旋钮的分工并不对称。CAT（ $w_{\mathrm{BE}}$ ）主要经 LLC 驱逐影响在线（通道 2），MBA（ $f_{\mathrm{MBA}}$ ）主要经带宽争用影响在线（通道 3）：式 (5) 的 min 模型里两者都限离线吞吐，但式 (3)-(4) 的在线链只含 $w_{\mathrm{BE}}$ （miss 率）、不含 $f_{\mathrm{MBA}}$ 。

这是因为算例负载假设在线 working set 装得下时 miss 为零、在线带宽需求低，MBA 对在线的边际影响小。若在线本身带宽敏感（working set 远超 LLC、miss 率高），MBA 也会经通道 3 拖慢在线，式 (4) 须补一项带宽争用惩罚。这是教学模型的适用边界：单通道（LLC）主导时 CAT 是主旋钮，双通道（LLC + 带宽）都紧时 CAT/MBA 须共配（§4 耦合），不能只拧一个。

> **说明**：这个权衡的结构与 1.2 §7 GPU 共享「隔离强度与统计复用收益反向」相同——MIG 用物理切片换四重隔离、代价是显存搁浅与低 SM 利用率；CAT/MBA 用 way/带宽隔离换在线 SLO、代价是离线吞吐。隔离不是免费的，价格写在离线可用资源里。

## 6. CPU suppress 与 memory QoS：在线延迟保护

LLC/带宽之外，CPU 时间与内存怎么保在线？Koordinator 节点侧有两条水位机制：CPU Suppress（CPU 通道）与 Memory QoS（内存通道）。

**CPU Suppress**（[Koordinator, docs](../references.md)，[C]，cpu-suppress 页）。所谓 CPU Suppress，是指节点 CPU 利用率超阈值时动态缩 BE 的 CPU 可用量（cpuset 或 cfsQuota），把节点利用率压回阈值下，保在线 CPU。阈值 `cpuSuppressThresholdPercent` 默认 65（helm 默认开启），policy cpuset（缩 BE 绑核范围）或 cfsQuota（缩 BE `cpu.max`）。官方逐字：「maintain the resource utilization of a node below a specified threshold and limit the amount of CPU resources that can be used by BE pods」，且建议 CPU Threshold 与超卖模型的 reserved CPU watermark 同值。

**命题 4**（CPU suppress 在线延迟保护）。设节点 $C_{\mathrm{node}}$ 核、阈值比例 $\mathrm{thr}$ 、在线用量 $D_{\mathrm{on}}$ ，BE 被限到 $C_{\mathrm{BE}} = \max(0,\ \mathrm{thr} \cdot C_{\mathrm{node}} - D_{\mathrm{on}})$ 。若 $D_{\mathrm{on}} \le \mathrm{thr} \cdot C_{\mathrm{node}}$ ，则在线用量不被 BE 挤占（BE 先被压）；若 $D_{\mathrm{on}} > \mathrm{thr} \cdot C_{\mathrm{node}}$ ，BE 已压到 0 仍无法保在线（在线自身超阈值）。

**证明**（BE 限额公式 → 在线保留条件 → 边界反例，三步）：

1. BE 限额 $C_{\mathrm{BE}} = \max(0, \mathrm{thr} \cdot C_{\mathrm{node}} - D_{\mathrm{on}})$ ，节点总用量 ≤ $D_{\mathrm{on}} + C_{\mathrm{BE}} \le \mathrm{thr} \cdot C_{\mathrm{node}}$ （阈值守住）。
2. 若 $D_{\mathrm{on}} \le \mathrm{thr} \cdot C_{\mathrm{node}}$ ，则 $C_{\mathrm{BE}} \ge 0$ 且在线 $D_{\mathrm{on}}$ 全额保留（BE 吃的是阈值减在线的余量），在线不被 BE 挤占。
3. 若 $D_{\mathrm{on}} > \mathrm{thr} \cdot C_{\mathrm{node}}$ ，则 $\mathrm{thr} \cdot C_{\mathrm{node}} - D_{\mathrm{on}} < 0$ 、 $C_{\mathrm{BE}} = 0$ ，BE 已无可压，在线自身超阈值产生的争用 suppress 管不了（须在线扩容或降载）。∎

代入算例节点（ $C_{\mathrm{node}}$ = 16、 $\mathrm{thr}$ = 0.65 → 阈值 10.4 核）： $D_{\mathrm{on}}$ = 8 → $C_{\mathrm{BE}} = 10.4 - 8 = 2.4$ 核（在线 8 核全保，BE 限 2.4）； $D_{\mathrm{on}}$ = 10 → $C_{\mathrm{BE}} = 0.4$ 核； $D_{\mathrm{on}}$ = 12 > 10.4 → $C_{\mathrm{BE}} = 0$（BE 已压尽，在线 12 核自身超阈值，命题 4 边界反例）。

**命题 4 的保障是有条件的**：它保「在线不超阈值时不被 BE 挤」，不保「在线超阈值时仍达标」——后者是在线容量问题（7.1 reclaim / 8.3 容量），不是干扰隔离能解决的。

**Memory QoS**（[Koordinator, docs](../references.md)，[C]，memory-qos 页）。节点侧按 QoS 设 memcg 水位：`memory.min`/`low`（保护）、`memory.high`（节流）、`wmarkRatio`（默认 95，异步回收水位）、`wmarkMinAdj`（LS/LSR −25 / BE +50，调全局 min 水位偏移，影响回收优先级——BE +50 让 BE 内存先被回收）。

官方 redis（LS）+ stress（BE）内存超卖实测（8 vCPU/32 GB ECS，K8S 1.20，企业披露）：开 memory QoS 后 redis 延迟 51.32→47.25 ms（−7.9%）、吞吐 149.0→161.9 MB/s（+8.7%）。机制是 BE 内存被 `memory.high` 节流 + 水位偏移先回收，在线 redis 的内存不被 BE 挤占，延迟降、吞吐升。Memory Evict（超 `memoryEvictThresholdPercent` 默认 70）按 priority 升序 + usage 降序驱逐 BE 至安全水位，是水位机制的兜底（秒级检测）。

> **坑**：把 CPU suppress 当在线容量的万能保险。触发条件：见命题 4 就以为在线延迟永远不被混部拖垮；现象：在线自身用量超阈值（ $D_{\mathrm{on}}$ > 10.4）时 BE 已压到 0，在线仍因自身争用延迟涨；规避：suppress 只保「在线不超阈值时不被 BE 挤」（命题 4 条件），在线超阈值须扩容/降载（容量计算归 8.3），干扰隔离不替代容量规划。

## 7. GPU 共享干扰：MIG 硬隔离与 time-slicing 软隔离

GPU 混部的干扰通道（通道 5）怎么隔离？1.2 已经讲过平台策略与算力计算（硬件切分归 gpu 11.1，本章不重推）：MIG 硬件分区有 SM 性能隔离 / 内存保护 / 带宽 QoS / 错误隔离四重边界；time-slicing 零隔离（全显存可见、同一 fault domain、公平分按进程）；MPS 有内存保护无错误隔离。1.2 §7 权衡表（算例负载 8 GB 常驻、 $u_{\mathrm{GPU},i}$ = 0.08 占空比，教学假设）：

| 配置 | 密度（replica/节点） | 物理利用率 | 隔离（SM/显存/带宽/错误） |
| --- | --- | --- | --- |
| MIG single 7×1g.10gb | 56 | SM 侧 0.08（占空比保持） | 有/有/有/有 |
| time-slicing r=10 | 80 | $u_{\mathrm{GPU}}$ = 0.80（统计复用） | 无/无/无/无 |
| MPS r=4 | 32 | $u_{\mathrm{GPU}}$ = 0.32 | 逻辑/有/无/无 |

GPU 共享干扰有两条子通道。**SM 争用**：time-slicing 公平分每进程 $1/k_{\mathrm{rep}}$ （ $k_{\mathrm{rep}}$ = 1.2 的并发 replica 数，与本章延迟惩罚系数 $k$ 不同），1.2 命题 1 算力守恒 $`\sum_i \mathrm{TP}_i \le \mathrm{TP}_{\mathrm{solo}}`$ 。**显存带宽争用 + 共担 fault domain**：GPU 级致命错误波及卡上全部 replica（1.2 坑注）。

MIG 把这两条子通道用物理切片隔断（每 GI 独立 SM slice + memory slice + 带宽 QoS），代价是 profile 粒度搁浅（1.2 §7：MIG single 显存搁浅 24 GB/卡 = 30%）；time-slicing 不隔断，换满统计复用（利用率 0.08→0.80）。

**这与 §5 的 CAT/MBA 权衡结构相同**：硬隔离（MIG / CAT exclusive）保确定性、代价是搁浅或离线饿；软隔离（time-slicing / CAT shareable）保利用率、代价是干扰。GPU 侧的干扰检测（DCGM SM activity / 显存带宽）归 8.1，本章只给隔离边界与权衡结构，1.2 的守恒命题不重推。

## 8. 干扰检测-抑制闭环与 SLO 保障

隔离旋钮配好了，干扰还是发生了怎么办？靠检测-抑制闭环。Koordinator 的干扰检测面是 CPI + PSI（[Koordinator, docs](../references.md)，[C]，performance-collector 页）：CPI（Cycles Per Instruction，perf PMU 采集，每指令周期数——干扰使访存 stall 升、CPI 升）+ PSI（Pressure Stall Information，Anolis OS，CPU/内存/IO 压力停滞时间占比）。

采集开销官方披露（ACK ecs.ebmg6.26xlarge 104 vCPU/384 GiB，K8S 1.24.6，100 nginx + 50 system pod，企业披露）：Koordlet RSS 341→366 MiB（+25 MiB，+7.3%）、CPU 0.5→0.6 core（+20%），节点 sys/user 无显著升；CPI 每 60 s 采 10 s 窗、PSI 每 10 s。默认关（按需开）。

```
干扰检测-抑制闭环（Koordinator Koordlet QoS Manager）
  ┌──────────┐   CPI/PSI 异常   ┌──────────┐  仲裁   ┌──────────┐
  │ 检测     │────────────────→│ 决策     │────────→│ 抑制     │
  │ Perf     │  在线 CPI 升 /  │ QoS      │ 按 QoS  │ CPU Supp │
  │ Collector│  PSI pressure   │ Manager  │ 优先级  │ Mem Evict│
  └──────────┘                 └──────────┘         │ resctrl  │
       ▲                                            │ 收紧     │
       │                                            └────┬─────┘
       │              在线 SLO 恢复                      │
       └─────────────────────────────────────────────────┘
                     验证（CPI/PSI 回落 + 在线延迟回预算）
```

闭环四环：检测（CPI/PSI 异常）→决策（QoS Manager 按 priority/QoS 仲裁该压谁）→抑制（CPU Suppress 缩 BE cpuset / Memory Evict 驱逐 BE / resctrl 收紧 BE way 与 MBA）→验证（CPI/PSI 回落 + 在线延迟回预算）。抑制动作正是 §3-§6 的旋钮，闭环把它们从「静态配置」变成「动态反馈」。

C-Koordinator（[Song et al., 2025](../references.md)，[B]，arXiv:2507.18005）把 CPI 作干扰度量 + 多维预测，干扰预测准确率 >90.3%、P50/P90/P99 RT 改善 16.7-36.1%（vs SOTA，论文自报数字）——预测式抑制比纯反应式（水位触发）提前一步，减少在线延迟尖峰。

闭环本身有时延预算。检测环（CPI 每 60 s 采 10 s 窗、PSI 每 10 s）决定干扰多久被发现，决策与抑制环（Koordlet QoS Manager 周期仲裁 + cgroup/resctrl 写入）决定多久压下去。若检测周期 10 s、抑制生效秒级，则从干扰发生到在线被保护约 10 s 量级——这段时间在线延迟已尖峰，故纯反应式闭环保的是「持续干扰不累积」，不是「瞬时尖峰不发生」。C-Koordinator 的预测式抑制（>90.3% 准确率）正是把检测环从「事后测 CPI」前移到「事前预测干扰」，压缩这 10 s 暴露窗。闭环时延怎么进 goodput 见 8.2，本章只给结构。

**SLO 保障的结构**。混部 SLO 保障不是「在线永远满 SLO」，而是「在线 SLO 达标率 ≥ 目标，代价是离线可用资源受限」——这正是 §5 命题 3 的权衡：选 $A_{\mathrm{on}}$ 目标（如 0.99）→ 反推隔离旋钮上限（ $w_{\mathrm{BE}}$ ≤ 7，full-grid §5）→ 离线吞吐封顶（43.75）。检测-抑制闭环的作用是在负载抖动时把 $A_{\mathrm{on}}$ 拉回目标（动态收紧 BE），而非静态配置一次定死。SLO 目标的容量侧（在线该 request 多少、headroom 多少）归 8.3，干扰侧（隔离旋钮与闭环）归本章，两者合起来才是完整的混部 SLO 保障。

> **说明**：检测-抑制闭环与 3.4 故障检测-恢复闭环结构相同（检测→决策→动作→验证），但对象不同——3.4 治「硬件故障」（GPU 掉卡/XID），本章治「性能干扰」（CPI 升/PSI pressure）；前者动作是 cordon/drain/重启，后者动作是 suppress/evict/收紧 resctrl。干扰不杀节点，只压离线。

## 总结

本章的心智模型：干扰是同机 workload 经五条共享物理通道相互拖慢，与「资源不够」的容量问题不同——cgroup 限可计量的量（CPU 时间/内存字节/IO），LLC 容量与内存带宽不在它的计量对象里，要靠 RDT 的 CAT 与 MBA。两个旋钮一个切空间一个节时间，且经 miss 率耦合：CAT 少给 way 会推高 BE 的 miss 率（4 MiB 容量对 16 MiB working set → 0.75），把更多流量灌进内存通道，所以少 way 不等于少带宽；MBA 是每核节流，聚合帽 = 核数 × 百分比 × 每核带宽（8×0.5×10 = 40 GB/s），扩核须同步下调百分比才守得住。隔离强度与离线吞吐单调反向，不存在同时最大化两者的配置：full-grid 下在线硬 SLO（A_on ≥ 0.99）的 w_BE 上界是 7 而非示意表的 4，离线吞吐封顶 43.75。CPU suppress 的保护是有条件的——它保「在线用量不超阈值（16×0.65 = 10.4 核）时不被 BE 挤」，在线自身超阈值时 BE 已压到 0 也救不了，那是容量问题；配置之外还有 CPI/PSI 检测-抑制闭环把静态旋钮变成动态反馈。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 见 |
| --- | --- | --- |
| 干扰五通道：CPU 时间 / LLC 容量 / 内存带宽 / 网络 IO / GPU 共享；cgroup 限量（时间/字节/IO）、RDT 限硬件 QoS（way/带宽），互补且互不干扰 | §2 通道图 + 原语表 | §2、练习 1 |
| CAT 切空间：K=w·ℓ_way，exclusive 守恒 w_on+w_BE≤W_LLC（12+4=16）；CBM 0x0fff/0xf000 无重叠；BE 默认 catRangeEndPercent 30 | 式 (1)，命题 1 | §3、练习 2 |
| miss 率 m=max(0,1−K/ω)：BE 4/16→0.75、在线 12/12→0；CAT 少 way→miss 升→带宽需求升（非带宽隔离） | §3 miss 计算 + 坑注 | §3、练习 2 |
| MBA 节时间（每核）：B_BE=n_BE·f_MBA·B_core=8×0.5×10=40 GB/s≤100 峰值；聚合随核数线性，百分比非全局帽 | 式 (2)，命题 2 | §4、练习 3 |
| CAT-MBA 经 miss 率耦合：CAT 定需求、MBA 定供给，少 way+高 MBA=容量受限、多 way+低 MBA=带宽受限 | §4 耦合图 + 计算 | §4、练习 3 |
| 干扰-利用率单调权衡（非严格）：A_on 对 w_BE 非增、TP_BE 非减；网格 2/4/8/12 → A_on 1/1/0.9/0.643、TP_BE 12.5/25/50/75；full-grid 硬 SLO（A_on≥0.99）w_BE≤7、TP 封顶 43.75（平台区 w_BE<7 被 7 支配） | 式 (3)-(5)，命题 3 | §5、练习 4 |
| CPU suppress 保在线有条件：D_on≤thr·C_node 时 BE 先压（16×0.65=10.4，D_on=8→BE 2.4）；D_on>阈值则 BE 压尽仍不保在线 | 命题 4 | §6、练习 4 |
| memory QoS：wmarkMinAdj LS/LSR −25 / BE +50；redis 51.32→47.25 ms（−7.9%）/149.0→161.9 MB/s（+8.7%）企业披露 | §6 | §6 |
| GPU 共享干扰（见 1.2）：MIG 四重隔离（搁浅 30%）vs time-slicing 零隔离（util 0.80）；与 CAT/MBA 权衡结构相同 | §7 表 | §7、1.2 |
| 检测-抑制闭环：CPI/PSI→QoS Manager 仲裁→suppress/evict/resctrl 收紧→验证；开销 RSS+25 MiB；C-Koordinator 预测 >90.3%/RT 改善 16.7-36.1% | §8 闭环图 | §8、8.1 |

## 练习

1.（计算 · [10]）干扰通道与原语匹配（§2）：(a) LLC 容量驱逐、内存带宽饱和、CPU 时间争用各属哪条通道、用哪个隔离原语（cgroup cpu.max / CAT / MBA）？(b) 为什么 cgroup 管不了 LLC 与内存带宽？(c) `memory.high` 与 `memory.min` 的语义差（节流 vs 保护）？(d) 一个 BE Pod 同时被 cpu.max、CAT、MBA 限，三者互不干扰吗。校验：(a) 通道 2 CAT、通道 3 MBA、通道 1 cgroup cpu.max（§2 表）；(b) cache way 与内存控制器不在 cgroup 计量对象（§2）；(c) high 超阈值节流回收不 OOM、min 硬保护（§2 表）；(d) 互不干扰（§2 说明：时间/空间/带宽三轴）。

2.（推导 · [20]）证命题 1（CAT 容量守恒）并代入：(a) 由 CBM 位计数证 exclusive 模式 w_on+w_BE≤W_LLC；(b) 说明 shareable 模式为什么容量和不守恒（重叠共享）；(c) 代入 W_LLC=16、ℓ_way=1 MiB、w_on=12、w_BE=4，算 K_on/K_BE 与 CBM 按位或/与；(d) 由 miss 模型算 BE（ω=16）与在线（ω=12）的 miss 率，并说明 BE miss 升为什么不是带宽降。先预测 (c) 的按位与再算。校验：(a) 置位 bit 总数 ≤16（命题 1 第一步）；(b) 重叠 way 共享填（命题 1 第二步）；(c) K_on=12/K_BE=4 MiB，或 0xffff、与 0（Python 重算一致）；(d) m_BE=0.75、m_on=0，miss 升→内存访问升→带宽需求升（§3 坑注）。

3.（计算 · [30]）MBA 聚合计算与 CAT-MBA 耦合（§4）：(a) B_core=10 GB/s、n_BE=8、f_MBA=0.5，由式 (2) 算 B_BE，核对 ≤B_peak=100；(b) 在线 8 核 100% 的聚合帽，两者帽和与峰值的关系（同时饱和会怎样）；(c) 若 BE 扩到 16 核、f_MBA 不变，B_BE 变多少，要守住 40 GB/s 聚合帽 f_MBA 须调到多少；(d) BE 饱和访问率折合 100 GB/s，w_BE=4（m_BE=0.75）与 w_BE=12（m_BE=0.25）时带宽需求各多少，对照 B_BE=40 判断 BE stall 在哪侧。校验：(a) 40 GB/s≤100；(b) 80 GB/s，帽和 120>100 同时饱和争用（命题 2）；(c) 16×0.5×10=80 GB/s，守 40 须 f_MBA=40/(16×10)=0.25；(d) 需求 75/25 GB/s，75>40 带宽受限 stall、25<40 容量宽松（§4 耦合计算）。

4.（推导 · [40]）干扰-利用率权衡与在线保护综合：(a) 证命题 3（A_on 对 w_BE 非增、TP_BE 非减、Pareto 前沿），逐链写单调性；(b) 用 §5 full-grid 论证为什么在线 SLO 硬约束（A_on≥0.99）时 w_BE 上界是 7（非 4）、离线吞吐封顶 43.75，若容忍 10% 违约（A_on≥0.9）离线吞吐可到多少；(c) 证命题 4（CPU suppress 在线保护）并代入 C_node=16、thr=0.65、D_on=8/10/12，指出边界反例；(d) 综合：设计一个「在线 A_on≥0.99 + CPU 不超阈值」的混部配置（w_BE/f_MBA/thr），说明 §5 权衡与 §6 保护如何同时满足，若在线用量 D_on 从 8 升到 12 配置须如何变。校验：(a) 与命题 3 三步证明一致；(b) w_BE≤7→TP_BE 43.75（f_MBA=100%，full-grid Python 重算），A_on≥0.9→w_BE=8→TP_BE 50（§5）；(c) BE 限额 2.4/0.4/0，D_on=12>10.4 边界反例（命题 4）；(d) 与 §5 选点 + §6 条件一致，D_on 升须扩容或降载（容量归 8.3）。

## 参考

- [Linux kernel, resctrl](../references.md)：Linux kernel resctrl 官方 docs（key: intel-rdt），[C] 官方规格披露·一手权威，2026-11-30 核实（docs.kernel.org/filesystems/resctrl.html，旧 arch/x86/resctrl.html 404→现行路径）——CAT capacity bitmask/cbm_mask=100%/min_cbm_bits/sparse_masks/shareable vs exclusive（schemata overlaps）；MBA core specific/bandwidth_gran/delay_linear/thread_throttle_mode/min_bandwidth；MBA 每核语义与聚合示例（20 线程 50% 各 5 GB/s=100 GB/s 打满 L3 external、单线程 vs 4 线程 10% 聚合不同）；mba_MBps 软件控制器（actual<specified）；schemata L3/MB 格式（§3/§4）
- [Linux kernel, cgroup v2](../references.md)：Linux cgroup v2 / K8S cgroups 官方 docs（key: cgroup-v2-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——cpu.max `"$MAX $PERIOD"`/cpu.max.burst/cpu.weight；memory.min/low/high；io/pids；no internal process constraint/cgroup.controllers/subtree_control；cgroup 限量不限内核面（§2）
- [Koordinator, docs](../references.md)：Koordinator 官方 docs（key: koordinator-docs），[C] 官方规格披露·一手权威，v1.8，2026-11-29/30 核实——slo-config resctrlQOS catRangeStartPercent/EndPercent/mbaPercent（BE catRangeEndPercent 30/mbaPercent 100）+ cpuSuppressThresholdPercent 65/memoryEvictThresholdPercent 70；cpu-suppress 页 elastic resource limit 逐字 + cpuset|cfsQuota policy；memory-qos 页 wmarkRatio 95/wmarkMinAdj LS/LSR −25/BE +50 + redis 51.32→47.25 ms/149.0→161.9 MB/s；performance-collector 页 CPI 10s 窗/60s + PSI 10s + RSS 341→366 MiB/CPU 0.5→0.6 core（§3/§6/§8）
- [Koordinator, repo](../references.md)：koordinator-sh/koordinator repo（key: koordinator-repo），教学参照·官方实现，v1.8.0，2026-11-29 核实——koordlet 干扰检测 CPI/PSI + Group Identity（LSR/LS=2/BE=−1）+ RDT/resctrl + QoS Manager 水位仲裁（§2/§8）
- [Song et al., 2025](../references.md)：C-Koordinator: Interference-aware Management for Large-scale and Co-located Microservice Clusters（key: c-koordinator），arXiv:2507.18005，2025-07-24，[B]（官方 code 对应未核实，保守 [B]），2026-11-29 核实——CPI 作干扰度量 + 多维预测、干扰预测准确率 >90.3%、P50/P90/P99 RT 改善 16.7-36.1%（vs SOTA，论文自报数字）（§8）
- [NVIDIA, k8s-device-plugin](../references.md)：NVIDIA/k8s-device-plugin repo（key: k8s-device-plugin-repo），教学参照·官方实现，v0.20.2，2026-11-29 核实——MIG/time-slicing/MPS 隔离边界与算力守恒见 1.2（命题 1-3），本章 §7 不重推（§7）
- [Koordinator, QoS docs](../references.md)：Koordinator QoS / priority docs（key: koordinator-docs），[C]，2026-11-29 核实——QoS 五类与 Group Identity 范围 [−1,2]、priority 四档（§2/§6，见 7.1）
