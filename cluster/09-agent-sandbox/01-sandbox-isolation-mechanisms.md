# 9.1 沙箱隔离机制（Sandbox Isolation Mechanisms）

> 模型生成的代码不可信，隔离边界画在哪一层，决定了它离 host 内核有多远、每次 syscall 多付多少纳秒、每个沙箱多占多少内存。本章讲清四条路线的边界与代价：原语组合减面不减内核（命题 1）、gVisor 应用内核的拦截开销（命题 2）、Kata VM-per-pod 双层边界、Firecracker microVM 与 jailer/快照安全边界，再把隔离强度-开销权衡落成密度计算（命题 3）与 K8S PSS/PSA/RuntimeClass 接线 | 前置：1.1（device plugin/CDI）、1.2（GPU 共享策略）、7.2（cgroup v2 限量原语）已讲过；下游 9.2（warm pool 编排）、9.3（RL 沙箱选型） | 锚点：[gVisor, docs](../references.md)（[C] 官方规格披露·一手权威）、[gVisor, repo](../references.md)（教学参照，release-20261123.2）、[Kata Containers, docs](../references.md)（[C]）、[Kata Containers, repo](../references.md)（教学参照，4.4.0）、[Agache et al., 2020](../references.md)（[A]，NSDI'20 pp419-434，无 arXiv）、[Firecracker, repo](../references.md)（教学参照，v1.18.0）、[Firecracker, docs](../references.md)（[C]）、[Kubernetes, pod-security](../references.md)（[C]）、[Kubernetes, runtime-class](../references.md)（[C]）、[Linux man-pages](../references.md)（[C]）、[Linux kernel, cgroup v2](../references.md)（[C]）——版本与数值 2026-11-29 一手核实

## 1. 三个问题与本章设定

一段模型生成的 Python 代码要在你的节点上跑起来，它和 host 内核之间隔着什么？这层间隔不是「看起来像不像独立机器」，而是三个可以算清的问题：

1. 只套 namespaces + seccomp，这段代码离 host 内核有几个 syscall 的距离（§2，命题 1）？
2. 换成 gVisor，每次 syscall 多付多少纳秒、每个沙箱多占多少 MiB（§3，命题 2）？
3. 换成 Firecracker microVM，启动要多少毫秒、单 host 能塞多少个（§5、§6，命题 3）？

Kata 的 VM-per-pod 边界在 §4，Firecracker 三个来源的数字在 §5，K8S 接线在 §6。本章回答三件事：隔离边界由什么构成（§2-§5），每种边界的开销怎么算（§3/§5/§6），平台怎么把开销接进调度器（§6）。

**内容边界**：本章只讲隔离边界如何构成、开销多大、怎么选——syscall 可达面怎么缩减、白名单怎么设、责任怎么划分。**不讲任何攻击与逃逸技术**：不展开利用路径、不给攻击 syscall 序列、不描述绕过步骤。引用的官方文档措辞（如 gVisor 双内核表述）一律作为边界构成的防御性描述，读者应把它读成「边界有几层、各层共享什么」，而不是操作指南。

**本章设定**（多平台对比 + 开销推导，数值条件在此一次声明，后文不再重复）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台版本 | gVisor release-20261123.2（systrap 默认）；Kata Containers 4.4.0；Firecracker v1.18.0；K8S v1.37（PSS/PSA/RuntimeClass） | [gVisor, repo](../references.md) + [Kata Containers, repo](../references.md) + [Firecracker, repo](../references.md)，2026-11-29 核实 |
| 算例节点 | 48 核 / 384 GiB（ $m_{\mathrm{node}}$ = 393216 MiB） | 教学设定（量级参照 Firecracker paper 评估环境 m5d.metal 48 核 / 384 GB，显式标注教学用） |
| 算例沙箱 | 1 vCPU + 128 MiB working set（ $m_{\mathrm{w}}$ = 128 MiB） | Firecracker 默认 1 vCPU / 128 MiB（[Firecracker, repo](../references.md) design.md）；gVisor/runc 对照取同 working set |
| gVisor 开销数据 | 两张表分开读：perf guide CSV（n1-standard-4 broadwell / Debian 9 kernel 4.19 / ptrace 时代）与 systrap blog（n2-standard-4 / debian-11） | [gVisor, docs](../references.md)，**两表平台不同，不能跨表混算比值**（§3） |
| Firecracker 数值 | 三个来源分开读：paper（v0.20.0 / 2020 条件）vs homepage vs SPECIFICATION.md（CI-enforced 现状） | [Agache et al., 2020](../references.md) + [Firecracker, docs](../references.md)（§5） |
| 教学参数 | 密度计算取整、syscall 频率 $f_{\mathrm{s}}$ 网格、RuntimeClass overhead 圆整值 | 显式标注教学用，非披露值 |

符号声明（本书符号约定 §4.3）： $t_{\mathrm{boot}}$ = 沙箱启动时间（各平台的测量条件见 §5，ms）； $m_{\mathrm{overhead}}$ = 每沙箱隔离层常驻内存开销（MiB）； $m_{\mathrm{w}}$ = 沙箱 workload working set（MiB）； $m_{\mathrm{node}}$ = 节点内存容量（MiB）； $D$ = 单节点沙箱密度（个/节点）； $f_{\mathrm{s}}$ = workload syscall 频率（次/s）； $\Delta t$ = 单次 syscall 拦截延迟增量（ns）； $\eta_{\mathrm{ov}}$ = 运行时开销占比（0-1）； $S_{\mathrm{app}}$ / $S_{\mathrm{allow}}$ / $S_{\mathrm{jail}}$ = workload 需要的 / seccomp 放行的 / jailer 白名单的 host syscall 集合（§2）。

符号区分（本书符号约定 §4.3）：全书 $n$ 表示 rank 数、 $\rho$ 表示排队利用率、 $u_{\mathrm{GPU}}$ 表示 GPU 利用率、 $C_{\mathrm{cap}}$ 表示在线 request 容量（7.1）。同一字母在不同章指不同的量，下标把它们分开： $u$ 加下标标明是哪种资源的利用率，fleet 规模也因此写 $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ ；配额直接用文字 quota，字节数直接写「字节」。

与相邻章节的分工：cgroup v2 的接口细节（cpu.max/memory.high/no internal process constraint）在 7.2 §2 讲过，本章只取「限量不限量内核面」这一结论来对比边界，不重列接口表；GPU 共享策略（MIG/time-slicing/MPS）在 1.2 讲过，MIG/vGPU 硬件切分机制见 gpu 11.1，本章只讲 GPU 沙箱的运行时边界（nvproxy/passthrough）；device plugin/CDI 编排见 1.1/1.4。代码只到机制片段级（RuntimeClass / seccomp profile / PSA label 配置）。

数值来源：全部为官方披露或显式标注的教学假设；书中「实测」指讲机制并引官方披露，不是新跑 benchmark（本书验证约定 §6.2）。教学配置一律标「教学用，非生产配置」。

## 2. 容器隔离原语：减的是面，不是内核

namespaces + cgroups + seccomp + capabilities 这套原语组合，到底把 workload 和 host 隔开了没有？要看四个原语各自限的是什么对象（[Linux man-pages](../references.md)，[C]；[Linux kernel, cgroup v2](../references.md)，[C]）：

| 原语 | 限的对象 | 语义 | 内核面变了吗 |
| --- | --- | --- | --- |
| namespaces | 资源视图 | 8 类：IPC/net/uts（3.0）、mnt/user/pid（3.8）、cgroup（4.6）、time（5.6）——**这些版本是 /proc/pid/ns/* handle 版本号（man7），非 namespace 引入版本**（如 mnt 实 2.4.19 引入）；各自隔离 IPC/网络栈/挂载点/PID/时钟/UID 映射/主机名 | 否，仍同一个 host 内核 |
| cgroups v2 | 资源用量 | cpu.max 限 CPU 时间、memory 限字节、io 限带宽、pids 限进程数（7.2 讲过） | 否 |
| seccomp | syscall 可达面 | filter 按 syscall 号 + 参数放行/拒绝，return action 含 ALLOW/ERRNO/TRAP/KILL_PROCESS 等 | 否，放行的 syscall 仍进 host 内核 |
| capabilities | 特权操作类 | root 特权拆成 per-thread 能力集（CAP_SYS_ADMIN 等） | 否 |

所谓隔离边界（isolation boundary），是指 workload 能触及的 host 内核接口的集合——边界由「哪些 syscall 号、带什么参数、以什么特权可达」定义，而不是由「看起来像独立机器」定义。

正例：seccomp filter 拒掉 mount/ptrace 等高危 syscall，workload 的可达面从全量缩到白名单。边界反例：一个被 namespaces 包得严严实实、但 seccomp 放行了全部 syscall 的容器，它的边界和裸进程几乎一样宽——视图隔离不等于接口隔离。user namespace 自 kernel 3.8 起非特权可建，它把容器内 root 映射成 host 非特权 UID，缩的是特权面，仍不是内核面。

打个比方：原语组合是给同一栋楼里的房间换门锁、封窗户——房间看起来独立了，承重墙（host 内核）还是共用的；gVisor 是给访客配一名全程陪同的翻译，每句话都经翻译转述（§3）；VM 是在院子里另盖一间独立小屋，只有小屋自己的管线接进主管道（§4/§5）。三种画法的边界宽度与代价，就是本章要算清的东西。

seccomp 的配置形态有两种：RuntimeDefault（运行时自带的 sane 默认集）与 Localhost（节点上的自定义 profile JSON）。自定义 profile 的结构是「默认动作 + 白名单」——defaultAction 设 SCMP_ACT_ERRNO（未列出的 syscall 一律返回错误），再按名字放行 workload 需要的集合（教学用，非生产配置；白名单内容依 workload 而定，此处只示意结构）：

```json
{
  "defaultAction": "SCMP_ACT_ERRNO",
  "syscalls": [
    { "names": ["read", "write", "exit", "exit_group", "brk", "mmap"],
      "action": "SCMP_ACT_ALLOW" }
  ]
}
```

这个结构正是命题 1 下界的来源：白名单必须覆盖 workload 的必需集合，否则 defaultAction 把它拒掉、workload 跑不起来。K8S 里经 securityContext.seccompProfile.type: Localhost + localhostProfile 字段挂到容器；注意 privileged: true 的容器 always Unconfined，seccomp profile 不生效（§6）。

四个原语组合起来的效果，gVisor 官方文档给了一句精确的边界描述（[gVisor, docs](../references.md)，[C]，intro 页逐字）：

> "the attack surface of the sandboxed applications is reduced, but that enforcement is still done by the single monolithic Linux kernel that the sandboxed application can still talk to. This means the workload is only one system call away from host compromise."

翻译成人话：原语组合**减面不减内核**——可达面缩了，但执行隔离的仍是那个 workload 能直接对话的单体内核，边界宽度有一个随 workload 需求增长的下界。这个下界可以写成命题。

**命题 1**（host 可达面的两种缩法）。设 $S_{\mathrm{app}}$ 为 workload 正常运行所需的 host syscall 集合， $S_{\mathrm{allow}}$ 为 seccomp 放行集合， $S_{\mathrm{jail}}$ 为 VM 路线 VMM 自身的 host syscall 白名单。则：(i) 原语组合路线 $S_{\mathrm{allow}} \supseteq S_{\mathrm{app}}$ ，可达面下界随 workload 需求增长；(ii) VM 路线 host 可达面 = $S_{\mathrm{jail}}$ ，与 guest workload 需求解耦（常量上界）；(iii) gVisor 路线 workload 的 host 可达面为空集（syscall 全部由 Sentry 处理；**例外 scope：nvproxy GPU ioctl 经 allowlist 放行到 host 内核模块，§3**）。

$$
S_{\mathrm{allow}} \supseteq S_{\mathrm{app}}, \qquad |S_{\mathrm{jail}}| = 24 \text{ syscalls} + 30 \text{ ioctls} \qquad (1)
$$

**证明**（三步：seccomp 下界 → VM 解耦 → gVisor 空集）：

1. seccomp filter 若拒掉 $S_{\mathrm{app}}$ 中任一 syscall，workload 即无法运行，故放行集合必须包含 $S_{\mathrm{app}}$ ， $|S_{\mathrm{allow}}| \ge |S_{\mathrm{app}}|$ ——减面有下界，下界由 workload 定。
2. VM 路线 guest workload 的 syscall 由 guest 内核处理，到 host 只剩 VMM 自身的接口需求；Firecracker jailer 的 seccomp-bpf 白名单固定为 24 syscalls + 30 ioctls（其中 22 个是 KVM ioctl API 所需，[Agache et al., 2020](../references.md)，[A]，§3.4.1 逐字），guest 里跑什么 workload 都不改变这个数。
3. gVisor 的 no-passthrough 原则使 workload 的每个 syscall 都在 Sentry 内处理（§3 逐字引），workload 自身不产生任何 host syscall（GPU workload 例外：nvproxy 把 allowlisted ioctl 放行到 host 内核模块，无 DMA 校验，§3——空集结论限非 GPU 路径）。∎

代入具体数字（条件注：224 来自 Tsai et al. EuroSys'16 对 Ubuntu 15.04 的调查，24 来自 jailer 白名单，两数不同源、同单位「syscall 个数」，作量级对照而非同机实测）：一个典型 Ubuntu 安装正常运行需要 **224 syscalls + 52 ioctls**，一个平凡 Linux 应用也要 15 syscalls（paper §2.1.1 引）；原语组合路线的放行面至少 224 起步，jailer 路线 host 只看到 24——可达面缩减 224/24 ≈ **9.3×**。QEMU 路线 VMM 自身可达 270 unique syscalls（paper §2.1.1），比 Firecracker 的 24 宽一个量级，这正是「VMM 代码面也是边界的一部分」的量化体现。

```
隔离边界层栈（同一 workload，三种边界画法）
 workload（不可信代码）
 ┌──────────────────────────────────────────────────────────┐
 │ A 原语组合          B gVisor           C Kata/FC VM       │
 │ namespaces          Sentry             guest kernel       │
 │ cgroups v2          (Go 应用内核)      (完整 syscall 面)  │
 │ seccomp             syscall 全拦截     VM 内 ns/cgroup    │
 │ capabilities        Gofer 管文件系统   第二层边界         │
 │      │                   │                  │            │
 │      │ 仍直达本内核      │ 仅 Sentry 自身   │ KVM 边界     │
 │      │ S_allow⊇S_app    │ 最小子集         │ S_jail=24+30 │
 │      ▼                   ▼                  ▼            │
 │ ┌──────────────────────────────────────────────────────┐ │
 │ │ host Linux 内核（A 宽面直达；B/C 只见运行时自身面）    │ │
 │ └──────────────────────────────────────────────────────┘ │
 └──────────────────────────────────────────────────────────┘
 A 减面不减内核 / B workload host 面=∅（除 nvproxy ioctl） / C host 面=常量白名单
```

> **说明**：命题 1 的三种缩法对应三种安全假设——A 假设「内核没有可利用缺陷」（面再窄也在同一内核里），B 假设「Sentry 与 host 内核不同时被攻破」（两层不共享代码），C 假设「KVM 边界 + jailer 白名单守得住」。假设越强（越不依赖单内核无缺陷），开销越大（§3/§5/§6），这就是隔离强度-开销权衡的结构来源。沙箱不是安全架构的替代品：gVisor 官方明确列出不保护范围——沙箱之前的高层组件、Spectre 类 CPU 侧信道（"gVisor only intercepts system calls and page faults"）、workload 自身内部 exploit（[gVisor, docs](../references.md)，[C]，intro 页）。

## 3. gVisor：应用内核与 syscall 拦截开销

gVisor 把 syscall 拦到哪里去了？所谓 gVisor，是指一个用内存安全 Go 写的**应用内核（application kernel）**——它不是 hypervisor，也不是 syscall filter，而是在用户态重新实现了一层内核（[gVisor, docs](../references.md)，[C]，intro 页逐字："it is an application kernel, not a virtual machine hypervisor or a system call filter"）。核心组件三个，**Sentry** 拦截并处理 workload 的 syscall 与 page fault，官方逐字边界声明：

> "gVisor never passes through any system call to the host. Therefore, if a kernel feature isn't reimplemented in gVisor, then the sandboxed workload cannot use it."

- **Gofer**：稍高特权的 sidecar 进程，管容器文件系统、按请求递 fd（Sentry 自身在 empty mount namespace 里）。
- **platform**：syscall 拦截的底层机制，当前两个受支持平台——**systrap（默认）** 经 seccomp SECCOMP_RET_TRAP → SIGSYS → 共享内存通知 Sentry；**KVM** 让 Sentry 兼 guest OS 与 VMM（bare-metal 最佳，nested VM 下通常慢于 systrap）。

ptrace 平台已于 2023 年中被 systrap 取代默认地位，官方逐字："it is no longer supported and is expected to eventually be removed entirely"（[gVisor, docs](../references.md)，[C]，platforms 页）。runsc 是 OCI runtime，setup 阶段需要特权（建 userspace 网络栈），setup 完成后 re-exec 丢弃全部特权——"This takes place before any untrusted code runs"（[gVisor, repo](../references.md)，教学参照）。双内核边界官方表述（防御性引用，只读边界构成）：

> "In order to break out of a gVisor sandbox, an attacker would need to simultaneously exploit the gVisor Sentry kernel and the host Linux kernel, which do not share any code."

Sentry 自身对 host 的可达面也收得很窄（[gVisor, docs](../references.md)，[C]，security 页）：sandbox 对 host 只有三类高层操作——与 Gofer 的 connected socket、最小子集的 host syscall（不含新建 socket/打开文件，除非 hostnet/directfs 模式）、虚拟 ethernet 设备收发包。defense-in-depth 三原则：no passthrough / only common universal functionality / minimized host surface。资源耗尽防御依赖 host cgroups（Sentry 不管用量限额），网络策略应在容器层施加——这两条责任划分在 9.2 的配额与 egress 编排里兑现。

边界构成清楚了，开销怎么算？分三步：先拆开销的三个来源（启动/常驻/运行时），再对运行时项建「拦截延迟 × 频率」的计算，最后用官方 workload 数据验证结构。关键一步是**运行时开销只来自 syscall 拦截，CPU 指令执行本身零额外开销**——gVisor 不模拟 CPU 指令（官方逐字："there is no runtime cost imposed for CPU operations"）。

**命题 2**（隔离开销分解与 workload 结构）。gVisor 沙箱的总开销 = 启动开销（一次性）+ 常驻内存开销（每沙箱 $m_{\mathrm{overhead}}$ ）+ 运行时开销（每秒 $f_{\mathrm{s}} \cdot \Delta t$ ）；CPU 指令执行本身无第四项。故运行时开销占比 $\eta_{\mathrm{ov}}$ 随 syscall 频率线性增长，syscall-heavy workload 承担运行时项大头，CPU-bound workload 只剩启动 + 常驻两项。

$$
\eta_{\mathrm{ov}} = f_{\mathrm{s}} \cdot \Delta t \cdot 10^{-9} \qquad (2)
$$

**符号**： $\eta_{\mathrm{ov}}$ = 运行时开销占墙钟比例（0-1）； $f_{\mathrm{s}}$ = syscall 频率（次/s）； $\Delta t$ = 单次 syscall 拦截延迟增量（ns，= 沙箱内 syscall 延迟 − native 延迟）； $10^{-9}$ = ns→s 换算。

**证明**（要点）：隔离层介入 workload 的路径只有三条——创建路径（启动）、内存路径（Sentry/Gofer 常驻）、syscall 路径（拦截）；CPU 指令直接在硬件上执行、不经过 Sentry（官方逐字），故无第四项；syscall 路径每秒介入 $f_{\mathrm{s}}$ 次、每次多付 $\Delta t$ ，占比即式 (2)。∎

快速代入： $f_{\mathrm{s}}$ = 50000、 $\Delta t$ = 778 ns（systrap-opt）→ $\eta_{\mathrm{ov}}$ = 50000 × 778 × 10⁻⁹ = 0.0389 = 3.89%（完整频率网格见下）。

$\Delta t$ 取多少？官方给了**两张平台不同的表，必须分开读**（[gVisor, docs](../references.md)，[C]）：

| 通道 | 平台 / 内核 | 数据（ns） |
| --- | --- | --- |
| perf guide syscall.csv | n1-standard-4 broadwell / Debian 9 / 4.19（ptrace 时代） | runc 1939 / runsc-ptrace 38219 / runsc-kvm 763 |
| systrap blog getpid | n2-standard-4 / debian-11 | native 239 / ptrace 15400 / systrap 2376 / systrap-opt 1017 |

条件注：CSV 是单 syscall 微基准（syscall_time_ns），blog 是 getpid tight-loop；**两表机器与内核不同，不能跨表混算比值**（如拿 38219 除 239）。

表内比值：CSV ptrace/runc = 38219/1939 ≈ **19.7×**；blog ptrace/native = 15400/239 ≈ **64.4×**、systrap/native = 2376/239 ≈ **9.9×**、systrap-opt/native = 1017/239 ≈ **4.3×**。systrap 把 ptrace 的上下文切换开销砍掉一个量级，这是它取代 ptrace 的量化理由。runsc-kvm 763 ns 低于 runc 1939 ns 是单微基准数字，不作「KVM 平台全面更快」的泛化。

代入式 (2) 算完整频率网格（教学频率网格； $\Delta t$ 取 blog 表内增量：ptrace 15161 / systrap 2137 / systrap-opt 778 ns；条件注：getpid 是最便宜的 syscall，真实文件/网络 syscall 经 Gofer/VFS 更贵，此计算是下界量级估计）：

| $f_{\mathrm{s}}$（次/s） | ptrace $\eta_{\mathrm{ov}}$ | systrap $\eta_{\mathrm{ov}}$ | systrap-opt $\eta_{\mathrm{ov}}$ |
| --- | --- | --- | --- |
| 10000 | 15.16% | 2.14% | 0.78% |
| 50000 | 75.81% | 10.69% | 3.89% |
| 100000 | 151.61%（不可持续） | 21.37% | 7.78% |

逐行读： $f_{\mathrm{s}}$ = 50000 时，systrap-opt 每秒多付 50000 × 778 ns = 38.9 ms，占墙钟 3.89%；ptrace 同频率要付 758 ms（75.81%），到 100000 次/s 需 1.516 s/s——超过 100% 意味着该平台撑不住这个 syscall 速率（tight-loop 上限 ≈ $10^9/15400$ ≈ 64.9k 次/s）。

所以 **syscall-heavy 服务（Redis/编译）在 ptrace 时代开销占墙钟七成以上（50k 次/s 时 75.81%），systrap-opt 把同一负载压到个位数百分比**。官方 workload 数据验证了这个结构（blog Sample Workloads，native/ptrace/systrap，ms）：

| workload | native | ptrace | systrap | systrap/native |
| --- | --- | --- | --- | --- |
| Build ABSL（编译，syscall-heavy） | 21744 | 49316 | 33277 | 1.53× |
| Redis SET 250000×5（syscall-heavy） | 17250 | 58750 | 24750 | 1.43× |
| Tensorflow（CPU-bound） | 86056 | 110461 | 100233 | 1.16× |
| ffmpeg（CPU-bound） | 74331 | 82084 | 78970 | 1.06× |

编译与 Redis 的 systrap 开销（1.53×/1.43×）显著高于 ffmpeg（1.06×）——命题 2 的「开销结构由 syscall 频率决定」逐行兑现。对 AI infra 的直接读数：**CPU-bound 的数值计算沙箱（跑 numpy/torch 算子）运行时开销小，syscall-heavy 的 agent 工具沙箱（频繁文件/网络/process 操作）才是拦截开销的主要承担者**。

常驻内存怎么算？官方 density.csv（每容器平均内存，bytes，ptrace 时代）：empty 容器 runc 4092149.76 vs runsc 23695032.32，差值即 Sentry 固定开销：

$$
m_{\mathrm{overhead}} = m_{\mathrm{runsc}} - m_{\mathrm{runc}} \qquad (3)
$$

**符号**： $m_{\mathrm{runsc}}$ / $m_{\mathrm{runc}}$ = 同 workload 下 runsc/runc 容器平均内存（bytes）。代入：23695032.32 − 4092149.76 = 19602882.56 B ≈ **19.6 MB ≈ 18.7 MiB**——这是 empty 容器的差值，即 Sentry 固定开销（结构性成本，与 workload 大小无关）。

有 workload 时差值更大：node 容器 76.7→124.1 MB（差 47.4 MB）、ruby 45.7→106.1 MB（差 60.4 MB），多出的是 VFS/页缓存等实现成本（官方区分 structural cost 与 implementation cost）；redis ~1 GB 数据时差值 21.4 MB、占比摊薄到 **2.0%**——workload 越大，固定开销占比越小。

启动反而不是主项：startup.csv empty 容器 runc 1193 ms vs runsc 1144 ms，官方注 "most of the time overhead above is associated Docker itself"——**gVisor 的开销主项是 syscall 拦截 + Sentry 常驻，不是启动**。

GPU 沙箱边界（与 gpu 维度的接口，硬件机制见 gpu 11.1）。gVisor 经 **nvproxy** 支持 CUDA：沙箱内实现代理驱动，ioctl 经 seccomp-bpf allowlist 放行到 host 内核模块。官方逐字边界（[gVisor, docs](../references.md)，[C]，gpu 页）："There is no validation of things like DMA buffers. The only checks are done in seccomp-bpf rules to ensure ioctl(2) calls are made on supported and allowlisted ioctls."——**nvproxy 不校验 DMA buffer，GPU 驱动自身的漏洞面仍在**（"gVisor is much less effective at mitigating vulnerabilities within the NVIDIA GPU drivers themselves"）。

限制：KVM platform 上 cudaMallocManaged 不稳；GPU checkpoint/restore 经 cuda-checkpoint，**arm64 不支持**（官方逐字 Limitation）。checkpoint/restore 另有 application-driven 模式：workload 自触发（/proc/gvisor/checkpoint），官方建议快照点选在「warmup 后/初始化完成」——这是 9.2 warm pool 快照点选择的官方依据。

> **坑**：拿 perf guide CSV 的 38219 ns 当 gVisor 现状开销。触发条件：引用开销数字时不注平台与年代；现象：把 ptrace 时代（n1-standard-4 / 4.19 内核）的数字套到 systrap 默认的现状，高估开销一个量级（38219 vs 2376/1017 ns）；规避：两表分引、各带平台条件，现状引用 systrap blog 或自测，不能跨表混算比值。

## 4. Kata Containers：VM-per-pod 的第二层边界

Kata 把边界画在哪？所谓 Kata Containers，是指用轻量 VM 给容器加**第二层硬件虚拟化边界**的运行时（OpenInfra Foundation 项目，4.4.0；[Kata Containers, docs](../references.md)，[C]，homepage 逐字："The speed of containers, the security of VMs" / "stronger workload isolation using hardware virtualization technology as a second layer of defense"）。官方架构页逐字："In Kubernetes, the sandbox is implemented at the pod level using VMs."——**VM-per-pod**：一个 Pod 一个 VM，Pod 内多容器共享这个 VM。

判定机制走 CRI annotation：`io.kubernetes.cri-o.ContainerType` = `sandbox` → 建新 VM 并在其内起容器；= `container` → 不建新 VM、进既有 pod VM（[Kata Containers, docs](../references.md)，[C]，architecture 页 CRI-O annotation 表）。

组件链：containerd-shim-kata-v2（shimv2，**one shim per Pod**，此前是 2N+1 shims）→ virtcontainers 核心库 → hypervisor 进程（独立 cgroup + 独立 netns）→ VM 内 **kata-agent**（Rust，每 VM 单进程，ttRPC over VSOCK 与 runtime 通信）。CRI 映射表：

| CRI 概念 | Kata 实现 |
| --- | --- |
| Pod Sandbox | VM（Hypervisor/VMM） |
| Container | VM 内进程（guest 内 namespace/cgroup） |
| Network | virtio-net / vhost-net / physical |
| Storage | virtio-block / virtio-scsi / virtio-fs |
| Compute | vCPU / Memory（KVM，ACPI hotplug） |

**双层隔离**是 Kata 的关键教学点：guest 内核里仍用 namespace/cgroup 做容器间隔离（第一层），VM 边界是第二层——不是替代第一层。host 可达面 = hypervisor 进程自身的接口面（命题 1 的 C 路线），guest workload 的 syscall 困在 guest 内核里。

shimv2 的进程数可以算一下：一个含 N = 3 容器的 Pod，旧架构每容器一个 containerd-shim + 一个 kata-shim、再加 pod sandbox 自身，共 2N+1 = **7 个 shim 进程**；shimv2 是 one shim per Pod，**1 个**（单 runtime binary 实例服务任意数量容器）。进程数从 7 降到 1，节点侧管理开销随 Pod 数线性缩——这是 VM-per-pod 路线在控制面的密度收益（数据面的内存密度计算归 §6 命题 3）。

hypervisor 矩阵决定能力边界（docs/hypervisors.md 逐字表）：

| Hypervisor | 语言 | GPU | Intel TDX | AMD SEV-SNP |
| --- | --- | --- | --- | --- |
| QEMU | C | ✓ | ✓ | ✓ |
| Cloud Hypervisor | Rust | ✗ | ✗ | ✗ |
| Firecracker | Rust | ✗ | ✗ | ✗ |
| Dragonball | Rust | ✗ | ✗ | ✗ |
| StratoVirt | Rust | ✗ | ✗ | ✗ |

官方逐字："QEMU is the best supported hypervisor for NVIDIA-based GPUs and for confidential computing use-cases (such as Intel TDX and AMD SEV-SNP). Runtimes that use this are normally named `kata-qemu-nvidia-gpu-*`."——**GPU passthrough 与机密计算（TDX/SEV-SNP）只有 QEMU 路线**；Firecracker/Cloud Hypervisor 路线无 GPU（与 Firecracker 最小设备模型一致，§5）。每 runtime 配置绑定单一 hypervisor（configuration.toml）。Dragonball（Ant Group + Alibaba Cloud）与 Rust shim 同进程（built-in VMM）。

K8S 接线：RuntimeClass 自 K8S 1.12 alpha 支持、containerd 自 v1.2.0；旧 `io.kubernetes.cri.untrusted-workload` annotation 已弃用，官方建议改用 RuntimeClass（§6）。

> **说明**：Kata 与 gVisor 的边界哲学相反——gVisor 在用户态**重写**一层内核（Sentry，不共享 host 内核代码），Kata 在硬件虚拟化上**复用**一个完整 guest 内核（guest 内仍是 Linux）。前者 host 面极窄但 syscall 要重新实现（兼容性代价），后者 guest 兼容性好但边界宽到整个 hypervisor 设备模型（QEMU >40 emulated devices vs Firecracker 5 个，§5）。选型不是「谁更安全」，是「你愿意把信任放在哪层代码上」。

## 5. Firecracker：microVM、jailer 与三个来源的数字

Firecracker 的启动与内存数字为什么有三个版本？因为三个来源量的是三个不同对象——引用前必须分清来源（[Agache et al., 2020](../references.md)，[A]，NSDI'20 pp419-434，8 作者全 AWS，无 arXiv；[Firecracker, docs](../references.md)，[C]）：

| 来源 | 数值 | 量的是什么 | 条件 |
| --- | --- | --- | --- |
| paper §1 | <5 MB / <125 ms / 150 microVMs/s/host | minimal guest kernel 配置下每容器整体承诺（含 guest 侧） | v0.20.0，2020，m5d.metal |
| homepage | <5 MiB / <125 ms / 150/s/host | 每 VM 开销（营销说法） | 现状 homepage |
| SPECIFICATION.md | VMM threads ≤5 MiB；InstanceStart→/sbin/init ≤125 ms；VMM 启动 ≤8 CPU ms；compute-only guest CPU >95% bare-metal | **VMM 侧**开销与启动（CI-enforced，每 PR/main merge 集成测试强制） | 1 vCPU + 128 MiB + FC-tuned kernel |
| paper §5.2 实测 | FC ~3 MB / CH ~13 MB / QEMU ~131 MB | VMM 进程内存（pmap 非共享段合计，不含 binary） | v0.20.0 评估 |
| design.md | 5 microVMs per host core per second | **per-core 创建速率**（设计速率，36 核例 180/s） | 现状 repo docs |

**三个来源必须分开读**：paper "<5 MB per container"（整体承诺）≠ SPECIFICATION "≤5 MiB"（VMM threads 侧）≠ paper §5.2 "~3 MB"（实测 VMM 进程）；homepage "150/s/host"（单 host 上限）≠ design.md "5/core/s"（per-core 速率）。**不能把 150/s 与 5/core/s 互相换算**——前者是 paper 时代实测上限，后者是设计速率，机器与条件都不同。125 ms 是 minimal config（serial console 关、最小 kernel+rootfs），production kernel+userland 是 **150 ms**（paper §5.4 逐字）。

启动时间用官方增量项做加减（不虚构绝对分解）：minimal 125 ms → production 150 ms（+25 ms）；换 Ubuntu 18.04 发行 kernel +900 ms → 125 + 900 = 1025 ms；关 serial logging 省至多 70 ms → 125 − 70 = 55 ms；静态网络配置 +~20 ms（FC/CH）/+~35 ms（QEMU）；kernel 解压 +~40 ms。

并发 boot p99（paper §5.1）：50 并发 FC-pre 146 ms vs CH 158 ms，100 并发 FC-pre 153 ms——**boot 延迟对并发数不敏感**（50→100 并发 p99 只 +7 ms），这是 microVM 路线相对传统 VM 的启动结构优势。

设备模型与代码面（paper §2/§3）：Firecracker ~50k 行 Rust（比 QEMU >1.4M 行少 96%），设备模型极小——homepage 数字 **5 emulated devices**，paper §3.1 列 network and block devices、serial ports、partial i8042；QEMU >40 emulated devices、可达 270 unique syscalls。代码面小 = 边界窄 = 可审计面小，这是「最小设备模型」的安全收益。

**jailer** 是第二道防线（[Firecracker, repo](../references.md)，教学参照，jailer.md；paper §3.4.1）。所谓 jailer，是指在 Firecracker 进程启动 guest 之前把它关进限制沙箱的 wrapper：chroot + pid/net namespaces + 丢特权 + seccomp-bpf。chroot 里只有 Firecracker binary、/dev/net/tun、cgroup 控制文件与该 microVM 需要的资源。seccomp 白名单逐字（paper §3.4.1）：

> "The seccomp-bpf profile whitelists 24 syscalls, each with additional argument filtering, and 30 ioctls (of which 22 are required by KVM ioctl-based API)."

homepage 逐字定位："The jailer provides a second line of defense in case the virtualization barrier is ever compromised."——即使虚拟化边界被突破，jailer 的 24-syscall 面仍限制其在 host 能做什么（防御性边界构成，不展开突破路径）。

jailer 操作序列：验路径→关 fd→清 env→建 chroot→copy binary（不共享内存）→setrlimit→建 cgroup 写 tasks→unshare mount ns + pivot_root→mknod /dev/net/tun 与 /dev/kvm→join netns→setsid→CLONE_NEWPID→drop uid/gid→exec。cgroup-version 默认 1、支持 2。**jail 创建延迟随 host mount points 超线性**（jailer.md 逐字：10 jails 并行、0 mount points 时 2×，500 mount points 时 10×）——高密度 host 的 mount 数是启动时间的隐藏变量（9.2 密度计算复用）。

**egress 责任外置**（[Firecracker, repo](../references.md)，design.md 逐字）：

> "Firecracker does not perform any network traffic filtering. All egress traffic from a guest is therefore considered untrusted, and should be filtered at the host-level."

Firecracker 只管 TAP 后端与 rate limiter（双 token bucket：ops + bandwidth），**不做任何网络过滤**——egress 控制是 host 的责任（9.2 §7 讲平台怎么接这个责任）。

**快照与唯一性税**（[Firecracker, repo](../references.md)，snapshot-support.md；paper 无快照章节，快照锚只引 repo docs）。snapshot = guest memory file + microVM state file + 用户自管 disk；restore 用 **MAP_PRIVATE mapping + CoW anonymous**，on-demand page load——官方逐字 "very fast snapshot loading times, but comes with the cost of having to keep the guest memory file around for the entire lifetime of the resumed microVM"。安全边界逐字：

> "Without a strong mechanism that enables users to guarantee that unique things stay unique across snapshot restores, we consider resuming execution from the same state more than once insecure."

**多次 resume 同一快照 = insecure**。VMGenID（16-byte 随机 ID，resume 时更新通知 guest）只救内核 PRNG：Linux ≥5.18（ACPI）/6.10（DeviceTree）检测变化后 reseed 内核熵池。官方逐字 "State other than the guest kernel entropy pool, such as unique identifiers, cached random numbers, cryptographic tokens, etc **will** still be replicated across multiple microVMs resumed from the same snapshot."——应用层的唯一标识/缓存随机数/token 仍会复制，唯一性要应用层自己保（9.2 fork 计算复用）。

其余约束：resume 须同 hw/sw 配置（有限例外表）；cgroup v1 restore 高延迟、强烈建议 v2；diff snapshots 是 developer preview；state file 仅 64-bit CRC（防误损坏非安全），snapshot files 属 trusted 边界、用户须自做认证/加密。

> **坑**：把 Firecracker 三个内存数字当同一个量混引。触发条件：写「Firecracker 开销 5 MB」不注来源；现象：paper <5 MB（整体承诺）、SPECIFICATION ≤5 MiB（VMM threads）、§5.2 ~3 MB（实测 VMM 进程）三个数互相打架，读者无法判定哪个对；规避：每个数字带来源 + 量的对象 + 条件（v0.20.0/2020 vs CI-enforced 现状），三个来源的表（本节）一次声明。

## 6. 隔离强度-开销权衡与 K8S 接线

隔离越强越贵。贵多少，先算密度。设节点内存 $m_{\mathrm{node}}$ 、每沙箱 working set $m_{\mathrm{w}}$ 、隔离层常驻开销 $m_{\mathrm{overhead}}$ ，单节点密度：

$$
D = \left\lfloor \frac{m_{\mathrm{node}}}{m_{\mathrm{w}} + m_{\mathrm{overhead}}} \right\rfloor \qquad (4)
$$

**符号**： $D$ = 单节点沙箱密度（个/节点）； $\lfloor \cdot \rfloor$ = 下取整（内存按承诺算，不可超分）。代入算例节点（ $m_{\mathrm{node}}$ = 393216 MiB、 $m_{\mathrm{w}}$ = 128 MiB）：

| 路线 | $m_{\mathrm{overhead}}$（MiB） | 每沙箱（MiB） | $D$（个/节点） | vs runc |
| --- | --- | --- | --- | --- |
| runc（原语组合） | 3.9（empty 基线） | 131.9 | 2981 | — |
| Firecracker | ≤5（VMM threads） | 133 | 2956 | −0.84% |
| gVisor | 18.7（Sentry） | 146.7 | 2680 | −10.10% |

**命题 3**（密度损失由开销/working set 比决定）。密度损失 $1 - D_{\mathrm{iso}}/D_{\mathrm{runc}}$ 随 $m_{\mathrm{overhead}}/m_{\mathrm{w}}$ 增大而增大；working set 越小，固定开销的密度代价越大。

**证明**（要点）：

1. 由式 (4) 取连续近似（忽略下取整）， $D \approx m_{\mathrm{node}}/(m_{\mathrm{w}} + m_{\mathrm{overhead}})$ ，损失比的**精确式**为 $1 - D_{\mathrm{iso}}/D_{\mathrm{runc}} \approx (m_{\mathrm{overhead}} - m_{\mathrm{runc}})/(m_{\mathrm{w}} + m_{\mathrm{overhead}})$ —— $m_{\mathrm{runc}}$ = runc empty 基线 3.9 MiB（式 (3) 的 $m_{\mathrm{runc}}$ 折 MiB），**基线减项不可省**。
2. 分子是正常数、分母随 $m_{\mathrm{w}}$ 增，故损失比对 $m_{\mathrm{w}}$ 单调减。
3. 若再忽略 $m_{\mathrm{runc}}$ 简化成 $m_{\mathrm{overhead}}/(m_{\mathrm{w}} + m_{\mathrm{overhead}})$ ，会**高估**损失（128 MiB：12.74% vs 精确 10.08%；32 MiB：36.88% vs 29.18%，误差方向恒正）。∎

代入式 (4) 下取整： $m_{\mathrm{w}}$ = 128 MiB 损失 10.10%、 $m_{\mathrm{w}}$ = 32 MiB runc $D$ = 10952、gVisor $D$ = 7756，损失放大到 **29.18%**（下取整结果；连续精确式 10.08%/29.18%，差 <0.02 个百分点）。

> **说明**：舍入注——密度值按精确 overhead（3.9026/18.6948 MiB）重算；若用表中圆整显示值 3.9/18.7 重算，32 MiB 行得 10953/7755（与 10952/7756 差 1，圆整所致），128 MiB 行不变（2981/2680）。

读数：128 MiB 粒度下三条路线内存密度差 ≤10.1%——**隔离的价格主要不在内存密度，而在 syscall 延迟（§3）与启动路径（§5）**；但细粒度沙箱（32 MiB）会把 Sentry 固定开销放大成近三成密度损失，agent 沙箱若做得很小，gVisor 的常驻项要重新掂量。条件注：此计算按内存承诺算（FC demand fault paging 默认开，实际物理占用可低于承诺；paper §5.4 内存超卖实测 >20×、生产 10×），CPU 侧密度与超卖见 9.2 §6。

K8S 怎么把这些边界与开销接进平台？三个机制（[Kubernetes, pod-security](../references.md) + [Kubernetes, runtime-class](../references.md)，[C]）：

所谓 Pod Security Standards（PSS，Pod 安全标准），是指 K8S 定义的三档 Pod 安全 profile，由 Pod Security Admission 在 namespace 级执行。**三 profile**（cumulative）：

- **Privileged**："Unrestricted policy... allows for known privilege escalations"。
- **Baseline**："Minimally restrictive policy which prevents known privilege escalations"（禁 host namespaces/privileged，capabilities.add 仅限默认集）。
- **Restricted**："Heavily restricted policy, following current Pod hardening best practices"（allowPrivilegeEscalation=false、runAsNonRoot、seccompProfile 必须 RuntimeDefault/Localhost、capabilities drop ALL 仅可 add NET_BIND_SERVICE、volume 白名单）。

**Pod Security Admission（PSA）** 经 namespace label 执行：`pod-security.kubernetes.io/<MODE>: <LEVEL>`，MODE = enforce/audit/warn，LEVEL = privileged/baseline/restricted；enforce 只作用于 Pod 对象，exemptions 须显式枚举。教学配置（教学用，非生产配置）：

```yaml
# namespace 级 PSA：沙箱命名空间强制 restricted
apiVersion: v1
kind: Namespace
metadata:
  name: agent-sandboxes
  labels:
    pod-security.kubernetes.io/enforce: restricted
    pod-security.kubernetes.io/audit: restricted
    pod-security.kubernetes.io/warn: restricted
```

**sandboxed Pods 没有统一 profile**——官方 FAQ 逐字："There is currently no API standard that controls whether a Pod is considered sandboxed or not. Sandbox Pods may be identified by the use of a sandboxed runtime (such as gVisor or Kata Containers), but there is no standard definition of what a sandboxed runtime is." / "the need to restrict privileged permissions is lessened when the workload is isolated from the underlying kernel." / "no single recommended profile is recommended for all sandboxed workloads."

读数：换了内核边界（gVisor/Kata）后，PSS 的某些特权限制可以放宽（因为 workload 够不到 host 内核），但**放宽哪些、放宽多少由部署方按威胁模型定，平台不给统一答案**。另注意 seccomp tutorial 逐字：privileged 容器 always Unconfined——privileged: true 会绕过 seccomp profile。

**RuntimeClass** 是边界选型的一等公民：node.k8s.io API group、non-namespaced；name + handler（DNS label，映射 CRI 配置：containerd config.toml runtimes 段 / CRI-O crio.conf）；Pod 写 spec.runtimeClassName；handler 不存在 → Pod 直接 Failed（terminal phase）。**Scheduling**（beta 1.16）：runtimeclass.scheduling.nodeSelector 与 pod nodeSelector 在 admission 期合并取交集（冲突 reject），tolerations 取并集。

**Pod Overhead**（**stable 1.24**）：overhead 字段声明沙箱自身资源开销，官方逐字 "allows the cluster (including the scheduler) to account for it when making decisions about Pods and resources"——**这是把 §3/§5 的开销数字接进调度器的官方机制**。教学配置（教学用，非生产配置；overhead 取 Sentry 18.7 MiB 圆整 20 Mi + 教学 CPU 值）：

```yaml
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: gvisor
handler: runsc          # CRI 配置里映射到 runsc
overhead:
  podFixed:
    memory: "20Mi"      # Sentry ~18.7 MiB 圆整（教学值）
    cpu: "10m"          # 教学值，非披露
scheduling:
  nodeSelector:
    sandbox-runtime: gvisor   # 与 pod nodeSelector 取交集
```

调度器怎么计入：Pod 有效 request = 自身 request + overhead。算例沙箱 request 128 Mi → 有效 128 + 20 = **148 Mi**；不声明 overhead 则调度器按 128 Mi 算，节点实际被 Sentry 多占的部分无人计入，密度计算（命题 3）会在调度层失真。官方选型句逐字："You can set a different RuntimeClass between different Pods to provide a balance of performance versus security."

选型决策表（每格挂本章锚点；GPU 硬件分区机制见 gpu 11.1，RL 沙箱吞吐计算见 9.3）：

| 维度 | 原语组合（runc+PSS） | gVisor | Kata（QEMU） | Firecracker |
| --- | --- | --- | --- | --- |
| host 可达面 | ⊇ S_app（224 起步） | workload 面 = ∅（除 nvproxy ioctl） | hypervisor 面 | jailer 24+30 |
| syscall 开销 | native | systrap-opt ~4.3×（getpid） | guest native + VM exit | guest native + VM exit |
| 常驻内存 | ~3.9 MiB 基线 | +18.7 MiB Sentry | guest kernel+agent（未披露统一值） | VMM ≤5 MiB |
| 启动 | 容器级 | 容器级（Docker 主导） | VM 级 | ≤125 ms minimal / 150 ms production |
| GPU | 直通 | nvproxy（无 DMA 校验） | QEMU passthrough（仅 QEMU） | 无 GPU |
| 快照 | 无原生 | ckpt/restore（GPU arm64 不支持） | 依 hypervisor | snapshot（多次 resume insecure） |
| 适用 | 可信内网/低开销 | 不可信代码 + CPU-bound | 不可信 + GPU/机密计算 | 不可信 + 高密度 + 快启动 |

逐列读表：

- 原语组合列的「224 起步」是命题 1 的下界——它不是配置失误，是 workload 需求的函数，换更严的 profile 也只能压到下界为止。
- gVisor 列的「~4.3×」是 getpid 微基准条件，真实 syscall 更贵（§3 条件注），但 CPU-bound 部分零开销，所以混合 workload 的实际倍率落在 1.06×（ffmpeg）到 1.53×（编译）之间。
- Kata 列的常驻内存没有统一披露值（guest kernel + agent 随配置变），本章不虚构数字，密度计算只列有官方锚点的三路线。
- Firecracker 列的「无 GPU」是设备模型决定的硬边界（§5），不是配置可开的开关——需要 GPU 的不可信 workload 只能在 gVisor nvproxy 与 Kata QEMU 之间选，再按 DMA 校验边界与 syscall 开销掂量（练习 4(d)）。

> **说明**：隔离强度-开销权衡与 1.2 §7 GPU 共享、7.2 §5 CAT/MBA 权衡同构——硬边界（VM/应用内核/MIG exclusive）保确定性、代价是开销与密度，软边界（原语组合/time-slicing/CAT shareable）保开销与密度、代价是更宽的可达面。三章的 Pareto 结构一样，只是旋钮不同：这里拧的是「边界画在哪层内核」。

本章只讲隔离边界的构成、开销计算与 K8S 接线，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| warm pool 编排、快照恢复与配额/egress 落地 | 9.2 |
| RL 沙箱吞吐、启动摊薄与选型决策 | 9.3 |
| cgroup v2 限量接口细节 | 7.2 |
| GPU 共享策略（MIG/time-slicing/MPS） | 1.2 |
| MIG/vGPU 硬件切分机制 | gpu 11.1 |
| device plugin/CDI 编排 | 1.1/1.4 |

## 总结

本章的心智模型是「边界画在哪层内核」：原语组合把可达面收窄，但执行隔离的仍是同一个 host 内核；gVisor 在用户态重写一层内核，workload 的 syscall 全部由 Sentry 处理；Kata/Firecracker 用硬件虚拟化把 guest 内核整个包起来，host 只看到 VMM 自身的常量白名单。边界越不依赖「单内核无缺陷」这个假设，开销越大。

开销落在三处：syscall 拦截延迟（随频率线性增长，CPU 指令零开销）、常驻内存（Sentry 18.7 MiB / VMM ≤5 MiB）、启动路径（microVM 125 ms 级）。128 MiB 粒度下三条路线内存密度差 ≤10.1%——隔离的价格主要在 syscall 延迟与启动；沙箱做得越小，固定开销的密度代价越大。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 原语组合减面不减内核：S_allow ⊇ S_app（224 起步）；VM 路线 host 面 = jailer 常量 24 syscalls + 30 ioctls（22 KVM）；gVisor workload host 面 = ∅（除 nvproxy GPU ioctl）；缩减 224/24 ≈ 9.3× | 式 (1)，命题 1 | §2、练习 2 |
| gVisor 开销三项分解：启动 + 常驻 + f_s·Δt；CPU 指令零额外开销；systrap-opt η_ov = 50000×778ns = 3.89%；ptrace 100k/s 不可持续（151.61%） | 式 (2)，命题 2 | §3、练习 3 |
| gVisor 两表不能跨混：CSV 1939/38219/763 ns（ptrace 时代）vs blog 239/15400/2376/1017 ns（systrap）；blog 内比值 64.4×/9.9×/4.3× | §3 双表 | §3、练习 3 |
| Sentry 固定开销 19602882.56 B ≈ 18.7 MiB；启动非主项（Docker 主导）；workload 结构：编译 1.53× / Redis 1.43× / TF 1.16× / ffmpeg 1.06× | 式 (3) | §3、练习 3 |
| Kata VM-per-pod 双层边界：guest 内仍 ns/cgroup；GPU/TDX/SEV-SNP 仅 QEMU；shimv2 one shim per Pod | §4 矩阵 | §4 |
| Firecracker 三个来源分开读：paper <5MB/125ms/150/s（v0.20.0）vs SPECIFICATION ≤5MiB/≤125ms/8CPU ms/>95%（CI-enforced）vs design.md 5/core/s；125 minimal/150 production | §5 三来源表 | §5、练习 1 |
| jailer 第二道防线 24+30；egress 责任外置 host；快照多次 resume = insecure，VMGenID 只 reseed 内核 PRNG | §5 逐字 | §5、9.2 |
| 密度 D = ⌊m_node/(m_w+m_overhead)⌋：128 MiB 算例 runc 2981/FC 2956/gVisor 2680（−10.10%）；32 MiB 放大到 −29.18%；损失精确式 (m_ov−m_runc)/(m_w+m_ov)，忽略 m_runc 高估（12.74%/36.88%）；价格主项不在内存密度 | 式 (4)，命题 3 | §6、练习 4 |
| K8S 接线：PSS 三 profile + PSA enforce/audit/warn；sandboxed 无统一 profile；RuntimeClass overhead stable 1.24 进调度器（128+20=148 Mi） | §6 yaml | §6、练习 4 |

## 练习

1.（计算 · [10]）三个来源与启动时间（§5）：(a) Firecracker paper §1、SPECIFICATION.md、paper §5.2 三个内存数字各量的是什么对象？(b) minimal 125 ms 换 Ubuntu 发行 kernel（+900 ms）后是多少？关 serial（省至多 70 ms）后是多少？(c) design.md 5/core/s 在 36 核 host 是多少，能不能和 homepage 150/s/host 互相换算？校验：(a) 整体承诺 / VMM threads / 实测 VMM 进程（§5 三来源表）；(b) 1025 ms / 55 ms（Python 重算一致）；(c) 180/s，不能换算（来源条件不同，§5）。

2.（推导 · [20]）证命题 1（host 可达面两种缩法）并代入：(a) 由「seccomp 拒掉 workload 必需 syscall 则无法运行」证 S_allow ⊇ S_app；(b) 说明 jailer 白名单为什么与 guest workload 解耦（guest syscall 去哪了）；(c) 代入典型 Ubuntu 224 syscalls vs jailer 24，算缩减倍数；(d) 给一个边界反例：为什么「namespaces 包严 + seccomp 全放行」的容器边界几乎和裸进程一样宽。先预测 (c) 的倍数再算。校验：(a) 命题 1 第一步；(b) guest 内核处理、host 只见 VMM 自身面（命题 1 第二步）；(c) 224/24 ≈ 9.33（Python 重算一致）；(d) 视图隔离 ≠ 接口隔离（§2 边界反例）。

3.（计算 · [30]）gVisor 拦截开销计算（§3）：(a) 由式 (2) 算 f_s = 10000/50000/100000 次/s 在 systrap-opt（Δt = 778 ns）下的 η_ov；(b) 同频率 ptrace（Δt = 15161 ns）的 η_ov，指出哪个频率不可持续、tight-loop 上限约多少；(c) 由式 (3) 算 Sentry 开销（23695032.32 − 4092149.76 bytes），折 MiB；(d) 用 blog workload 表说明为什么 ffmpeg 开销（1.06×）远小于 Redis（1.43×），并指出两张开销表为什么不能跨表混算比值。校验：(a) 0.78%/3.89%/7.78%（Python 重算一致）；(b) 15.16%/75.81%/151.61%，100k 不可持续，上限 1e9/15400 ≈ 64.9k/s；(c) 19602882.56 B ≈ 18.7 MiB；(d) syscall 频率结构（命题 2），两表平台/内核不同（§3 条件注）。

4.（推导 · [40]）密度计算与 K8S 接线综合：

   (a) 证命题 3（密度损失随 m_overhead/m_w 增大），代入 m_w = 128/32 MiB 算 gVisor 密度损失（10.10%/29.18%）；(b) 由式 (4) 算算例节点 runc/FC/gVisor 三路线密度（2981/2956/2680），说明为什么「隔离的价格主要不在内存密度」。

   (c) 设计一个 gVisor 沙箱命名空间的 PSA label + RuntimeClass（含 overhead）配置，算 Pod 有效 request（128+20=148 Mi），说明不声明 overhead 调度层会怎样失真；(d) 综合选型：一个「不可信 agent 代码 + 需要 GPU + 高频文件操作」的 workload，在 gVisor nvproxy / Kata QEMU / Firecracker 三条路线里怎么选，逐条用本章边界与开销计算论证（提示：GPU 路线排除谁、syscall 开销谁承担、DMA 校验边界在哪）。

   校验：(a) 命题 3 单调性 + Python 重算；(b) 式 (4) 三行（§6 表）；(c) overhead stable 1.24 进调度器（§6），失真 = Sentry 占用无人计入；(d) Firecracker 无 GPU 排除、Kata QEMU 有 GPU passthrough、gVisor nvproxy 无 DMA 校验（§3/§4/§5），高频文件操作承担 syscall 拦截项（命题 2）。

## 参考

- [gVisor, docs](../references.md)：gVisor 官方 docs（key: gvisor-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——intro 逐字（never passes through / 双内核 / 不保护范围 / 减面不减内核）；platforms systrap 默认/ptrace 弃；performance 双通道（syscall.csv 1939/38219/763 ns、density.csv Sentry 差值、startup.csv Docker 主导）+ CPU 零开销；systrap blog getpid 239/15400/2376/1017 ns + workload 四组；security 三类 host 操作；gpu nvproxy 无 DMA 校验 + KVM cudaMallocManaged flaky；checkpoint_restore cuda-checkpoint arm64 不支持 + application-driven（§2/§3）
- [gVisor, repo](../references.md)：gvisor/gvisor repo（key: gvisor-repo），教学参照·官方实现，release-20261123.2，2026-11-29 核实——org 漂 google→gvisor；CNCF sandbox 级；systrap README seccomp trap→SIGSYS→共享内存机制；runsc setup 后 re-exec 丢特权（§3）
- [Kata Containers, docs](../references.md)：Kata 官方 docs（key: kata-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——VM-per-pod 逐字 + CRI annotation 表 + CRI 映射；shimv2 one shim per Pod（此前 2N+1）；kata-agent Rust ttRPC over VSOCK；hypervisors.md GPU/TDX/SEV-SNP 仅 QEMU 矩阵 + kata-qemu-nvidia-gpu-* 逐字；RuntimeClass 1.12 alpha/containerd 1.2.0/untrusted annotation 弃；双层隔离（§4）
- [Kata Containers, repo](../references.md)：kata-containers/kata-containers repo（key: kata-repo），教学参照·官方实现，4.4.0，2026-11-29 核实——OpenInfra；virtcontainers + containerd-shim-kata-v2（§4）
- [Agache et al., 2020](../references.md)：Firecracker: Lightweight Virtualization for Serverless Applications（key: firecracker-paper），NSDI 2020 pp419-434，8 作者全 AWS（含 Andreea Florescu，USENIX BibTeX 漏、以 PDF 为准），无 arXiv，[A]，2026-11-29 核实——§1 <5MB/125ms/150/s 逐字；§2.1.1 15/224+52/270 syscalls + 50k vs 1.4M LOC；§3.4.1 jailer 24+30（22 KVM）逐字；§5.1 boot p99 146/158/153 + 增量项；§5.2 VMM ~3/13/131 MB；§5.4 150ms production + 超卖 >20×/10×（§2/§5）
- [Firecracker, repo](../references.md)：firecracker-microvm/firecracker repo（key: firecracker-repo），教学参照·官方实现，v1.18.0，2026-11-29 核实——design.md 默认 1vCPU/128MiB + demand fault paging + egress 外置逐字；jailer.md 操作序列 + cgroup v1 默认 + mount-point 2×/10×；snapshot-support.md MAP_PRIVATE+CoW + 多次 resume insecure 逐字 + VMGenID 只 reseed 内核 PRNG + resume 同 hw/sw + cgroup v2 建议（§5/§6）
- [Firecracker, docs](../references.md)：Firecracker homepage + SPECIFICATION.md（key: firecracker-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——homepage <5MiB/125ms/150/s/5 devices + jailer second line 逐字；SPECIFICATION CI-enforced 8 CPU ms/≤5MiB/≤125ms/>95%；design.md 5/core/s（36 核 180/s）；三个来源分开读（§5）
- [Kubernetes, pod-security](../references.md)：K8S PSS/PSA/seccomp docs（key: k8s-pod-security），[C] 官方规格披露·一手权威，2026-11-29 核实——三 profile 逐字 + Restricted 增量；PSA enforce/audit/warn label + enforce 只作用 Pod；sandboxed FAQ 无统一 profile 三句逐字；privileged always Unconfined（§6）
- [Kubernetes, runtime-class](../references.md)：K8S RuntimeClass docs（key: k8s-runtime-class），[C] 官方规格披露·一手权威，2026-11-29 核实——handler 映射 CRI + 不存在 Failed；scheduling beta 1.16 交集/并集；overhead stable 1.24 进调度器逐字 + 选型句（§6）
- [Linux man-pages](../references.md)：Linux 隔离原语 man pages（key: linux-isolation-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——namespaces.7 八类 + **/proc/pid/ns/* handle 版本号（非引入版本，mnt 实 2.4.19 引入）** + user ns 3.8 起非特权可建；seccomp.2 return actions；capabilities.7 per-thread + CAP_SYS_ADMIN overloaded（§2）
- [Linux kernel, cgroup v2](../references.md)：Linux cgroup v2 / K8S cgroups docs（key: cgroup-v2-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——cgroup 限量不限量内核面（7.2 讲过，本章 §2 只取结论）
