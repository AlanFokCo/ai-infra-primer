# cluster 维度设计 r6 research pass — Agent Sandbox 与容器隔离证据记录（2026-11-29）

任务：cluster 维度（第 5 维，K8S/Ray 平台编排层）设计阶段调查清单 8 项的一手来源核实。防御性安全/基础设施教学语境：只讲隔离边界如何构成、开销账、选型与沙箱编排，不讲攻击/逃逸技术细节。GPU 硬件分区归 gpu 11.1，RL 算法归 training；本 pass 只覆盖平台隔离机制与沙箱编排。

## 0. 结果摘要

- 8 项调查清单全部完成一手核实；唯一产出文件 = 本文件。未修改任何已有文件，未 commit，未派 subagent。
- **版本锚（全部经 releases.atom + tag 页直接 curl 200 核实，非记忆）**：gVisor `release-20261123.2`；Kata Containers `4.4.0`；Firecracker `v1.18.0`；kubernetes-sigs/agent-sandbox `v1.0.12`；E2B SDK `e2b@2.66.0`（infra repo 已更名 `e2b-dev/runtime`，301 核实）；verl `v0.9.1`（**volcengine/verl → verl-project/verl 迁移已核实**，curl url_effective）；Daytona `v0.190.0`（docs 站标 v2.1，两套版本号）。
- **repo@HEAD 锚（commits.atom 核实，2026-11-29 取）**：google/gvisor master `d6bc91f79b8f`（2026-11-29）；kata-containers/kata-containers main `712ea6f26a32`（2026-11-27）；firecracker-microvm/firecracker main `e9783a0434ca`（2026-11-27）；kubernetes-sigs/agent-sandbox main `bc731ac9751b`（2026-11-28）；e2b-dev/runtime main `75d4fae5065c`（2026-11-27）；bytedance/SandboxFusion main `469de0845cb7`（2026-07-14）。docs@main 引用均对应上述 HEAD。
- **paper 逐字核实**：Firecracker NSDI '20 paper 标题/8 作者/venue/pages/ISBN 全中（USENIX 页 + PDF 双通道）；发现 USENIX BibTeX 漏 Andreea Florescu 的 discrepancy（§3.1）。
- **关键数值逐字引**：Firecracker `<125ms`/`<5 MiB`/`150 microVMs/s/host`（homepage）vs paper `less than 5MB`/`150 MicroVMs per second per host` vs design.md `5 microVMs per host core per second`（三口径分离，§3.3）；SPECIFICATION.md CI-enforced 规格（§3.4）；gVisor getpid 239/15400/2376/1017 ns（blog SVG 图 rasterize 读值）+ perf guide CSV 原始数据（§1.4）；agent-sandbox warm-pool benchmark（§4.4）；jailer seccomp `24 syscalls + 30 ioctls (22 KVM)`（paper §3.4.1）。
- **证据等级建议**（沿 gpu W0 裁定⑦）：[A]=paper+repo 双锚；[C]=官方 docs/spec/官方博客披露（一手权威）；教学参照=repo 代码实现锚（无 paper）；第三方 benchmark 经官方博客转引者注明转引链。
- **网络 fallback 实录**：raw.githubusercontent.com SSL reset → github.com blob 页 `react-app.embeddedData.rawLines` 精确源文提取（脚本 `/tmp/cluster-r6-scripts/extract_blob.py`）；GitHub core API 限流（共享 IP 60/h 耗尽）→ releases.atom/commits 通道；gVisor blog 图为 path-only SVG → `qlmanage` rasterize + 视觉读值；perf guide 数字在 `/performance/*.csv` 原始数据；USENIX PDF 直接 Read。github.com 会话后半段间歇 reset（§10 开放项）。
- **不可达 URL（不入已核实引用表，单列待复核）**：developers.openai.com（curl 000 + WebFetch 挡）、opensource.googleblog.com（000）、learn.chatgpt.com（000）、docs.docker.com/ai/sandboxes/security/isolation/（子页 000，父页 security/ 200 已核）。

## 1. gVisor（google/gvisor）

### 1.1 repo 与版本

- repo：`google/gvisor`（atom feed 自链 `gvisor/gvisor`，组织内重定向），默认分支 master。
- 最新 release：`release-20261123.2`（atom entry title "gVisor 20261123.2"，updated 2026-11-28T23:22:15Z；tag URL `https://github.com/gvisor/gvisor/releases/tag/release-20261123.2` 核实）。日期式版本方案（release-YYYYMMDD.N）。
- 项目状态：gvisor.dev 全站 footer 逐字："gVisor is a Cloud Native Computing Foundation sandbox project."（CNCF **sandbox** 级，非 incubating/graduated）；"gVisor was originally created by Google."
- 证据等级：docs [C]；repo 教学参照（官方实现）。

### 1.2 架构（Sentry / Gofer / platform）— gvisor.dev/docs/architecture_guide/intro/ 逐字

- "gVisor is an open-source workload isolation solution to safely run untrusted code, containers and applications. It fundamentally differs from other isolation solutions in that it is an application kernel, not a virtual machine hypervisor or a system call filter."
- Sentry："Like a kernel, gVisor intercepts and handles system calls and page faults from the sandboxed workload. This handling logic happens entirely within gVisor code, written in memory-safe Go. This kernel-like component is called the 'gVisor Sentry'." / "gVisor never passes through any system call to the host. Therefore, if a kernel feature isn't reimplemented in gVisor, then the sandboxed workload cannot use it."
- getpid 例：Sentry 自有 PID 表，"no host system call was made"；pipe 例：Sentry/Go runtime 可能调 host `futex(2)`，"they do not map 1-to-1 to the system calls made by the sandboxed processes"。
- Gofer："For requests that cannot be serviced from within this restricted environment, there is a sidecar process called the Gofer which is a slightly-more-trusted companion process running in a slightly-more-privileged context."（Security Model 页补充：Gofer 管容器文件系统、按请求递 fd；sandbox 自身在 empty mount namespace；directfs 开启时 Sentry 可直接 open 文件。）
- 双内核类比："In order to break out of a gVisor sandbox, an attacker would need to simultaneously exploit the gVisor Sentry kernel and the host Linux kernel, which do not share any code."（防御性表述：隔离边界构成。）
- platform（/docs/architecture_guide/platforms/）："There are currently two supported platforms:"（intro 页）——**Systrap（默认）**：seccomp `SECCOMP_RET_TRAP` → SIGSYS → stub signal handler 经共享内存通知 Sentry；**KVM**：Sentry 兼 guest OS 与 VMM，bare-metal 最佳，nested VM 下通常慢于 systrap。**ptrace 已弃**："systrap replaced ptrace as the default gVisor platform in mid-2023. While ptrace continues to exist in the codebase, it is no longer supported and is expected to eventually be removed entirely."（ptrace 用 `PTRACE_SYSEMU`，context switch 开销高。）
- systrap 机制细节（repo `pkg/sentry/platform/systrap/README.md`@master 提取）：seccomp trap 所有 user syscall；alternate signal stack 与 Sentry 共享；sysmsg handler 处理 SIGSYS/SIGSEGV/SIGBUS/SIGFPE/SIGTRAP/SIGILL；signal frame 存共享内存供 Sentry 读写线程状态。
- blog 披露的 systrap 优化（2023-04-28，Konstantin Bogomolov）：x86_64 上把 `mov sysno,%eax; syscall`（5+2 字节）改写为 `jmp *%gs:offset` trampoline，syscall 号编码进 offset；ARM 当时无此优化。
- runsc：OCI-compliant runtime；setup 需 privilege（userspace 网络栈），setup 完成后 re-exec 丢全部 privilege，"This takes place before any untrusted code runs"；`--rootless --network=none` 可无 sudo。
- **不保护范围**（intro 逐字摘要）：① sandbox 之前的高层组件（如 containerd 被 exploit 导致不用 gVisor 启动容器）；② Spectre 类 CPU 侧信道（"gVisor only intercepts system calls and page faults"）；③ workload 自身内部 exploit（nginx+PHP 例）。→ 教学点：沙箱不是安全架构的替代品。
- Security Model（/docs/architecture_guide/security/）：sandbox 对 host 仅三类高层操作——① 与 Gofer 的 connected socket；② 最小子集 host syscall（不含新建 socket/开文件，除非 hostnet/directfs）；③ 虚拟 ethernet 设备收发包。defense-in-depth 三原则：no passthrough / only common universal functionality / minimized host surface；工程约束：unsafe 代码隔离于 `*.unsafe.go`、Sentry 纯 Go 禁 CGo、core 包限制外部 import。资源耗尽防御依赖 host cgroups；网络策略应在容器层施加。

### 1.3 GPU 支持（nvproxy）— /docs/user_guide/gpu/（cluster↔gpu seam 关键）

- "gVisor supports running most CUDA applications on preselected versions of NVIDIA's open source driver. To achieve this, gVisor implements a proxy driver inside the sandbox, henceforth referred to as nvproxy."；`runsc --nvproxy` 开关；环境：nvidia-container-runtime legacy shim / **CDI**（runsc fully CDI-compatible，k8s-device-plugin `DEVICE_LIST_STRATEGY=cdi-cri` 模式支持）/ Docker `--gpus`。
- 安全边界逐字："gVisor is much less effective at mitigating vulnerabilities within the NVIDIA GPU drivers themselves, because gVisor passes through calls to be handled by the kernel module." / "There is no validation of things like DMA buffers. The only checks are done in seccomp-bpf rules to ensure ioctl(2) calls are made on supported and allowlisted ioctls."（ioctl allowlist 按 driver 版本对齐；`runsc nvproxy list-supported-drivers`。）
- platform 限制："All nvproxy functionality is supported on systrap and ptrace platforms. cudaMallocManaged() is currently flaky on the KVM platform due to limitations regarding virtual memory layout."
- 教学 seam：GPU 沙箱 = gVisor nvproxy（ioctl allowlist，无 DMA 校验）vs Kata QEMU passthrough（§2.3）；MIG/vGPU 硬件分区机制归 gpu 11.1，device plugin/CDI 编排归 cluster。

### 1.4 官方性能开销数字（双通道：perf guide CSV + systrap blog 图）

**通道 A：Performance Guide（/docs/architecture_guide/performance/）原始 CSV**（图由 d3 渲染，数据文件公开）：
- 方法学逐字：GCE `n1-standard-4 (broadwell)`、Debian 9 stretch kernel 4.19.0-0；"Except where specified, all tests below are conducted with the ptrace platform."（**ptrace 时代数据，非 systrap 现状**——引用须带此 caveat）；benchmark 工具 repo `github.com/gvisor/gvisor/tree/master/test/benchmarks`。
- `https://gvisor.dev/performance/syscall.csv`：`runc,syscall_time_ns,1939.0` / `runsc,syscall_time_ns,38219.0` / `runsc-kvm,syscall_time_ns,763.0`。
- `https://gvisor.dev/performance/startup.csv`（Docker 端到端）：empty runc 1193.10768 ms vs runsc 1144.1775 ms；node 2557.95336 vs 2441.90284；ruby 2530.12624 vs 2455.69882。guide 注："most of the time overhead above is associated Docker itself."
- `https://gvisor.dev/performance/density.csv`（每容器平均内存，bytes）：empty runc 4092149.76 vs runsc 23695032.32（**Sentry 固定开销 ≈ 19.6 MB ≈ 18.7 MiB**）；node 76709888.0 vs 124076605.44；ruby 45737000.96 vs 106141777.92；redis(~1GB 数据) 1055323750.4 vs 1076686028.8。
- 定性逐字："gVisor does not introduce any additional costs with respect to raw memory accesses." / "gVisor does not perform emulation or otherwise interfere with the raw execution of CPU instructions by the application. Therefore, there is no runtime cost imposed for CPU operations."（CPU-bound ML workload 开销小的官方依据）；structural cost vs implementation cost 二分；文件系统小固定开销经 Gofer（Security Model 要求）+ VFS implementation cost。

**通道 B：systrap announcement blog（https://gvisor.dev/blog/2023/04/28/systrap-release/，2023-04-28）**，getpid tight-loop benchmark，GCE `n2-standard-4`、`debian-11-bullseye-v20230306`；图为 path-only SVG，rasterize 后读值（图内数字逐字）：
- Linux native (no sandbox) **239 ns**；gvisor ptrace platform **15,400 ns**；gvisor Systrap platform **2,376 ns**；gvisor Systrap platform (with optimizations) **1,017 ns**。
- Sample Workloads 图（ms，native/ptrace/Systrap）：Build ABSL 21,744/49,316/33,277；ffmpeg 74,331/82,084/78,970；Tensorflow 86,056/110,461/100,233；Redis SET 250,000x5 17,250/58,750/24,750。
- blog 逐字："Systrap will replace the ptrace platform by September 2023 and become the default."（与 platforms 页 mid-2023 口径互证）。
- 教学账：syscall 拦截延迟 native→ptrace ≈64×、native→systrap-opt ≈4.3×；syscall-heavy（redis/编译）开销大、CPU-bound（ffmpeg/TF）开销小——与 perf guide 定性一致。

### 1.5 Checkpoint/Restore（快照复用锚）— /docs/user_guide/checkpoint_restore/

- runsc checkpoint/restore 经 state file；`--image-path` 唯一目录；优化：compression / exclude committed zero pages / direct I/O / background restore。
- GPU："gVisor supports checkpointing and restoring containers that use GPUs by leveraging cuda-checkpoint."；`--cuda-checkpoint-path`；pause 前并行 cuda-checkpoint 所有 CUDA 进程；**Limitation 逐字："GPU checkpoint/restore is not supported on the arm64 architecture due to lack of support in cuda-checkpoint."**
- Application-Driven Checkpoint/Restore：workload 自触发 checkpoint（`/proc/gvisor/checkpoint`）、restore 时读 `/proc/gvisor/spec_environ`——"useful for applications that want to checkpoint at a specific, self-determined point (for example, after warming up a cache or finishing initialization)"（warm pool 快照点选择的官方依据）。

## 2. Kata Containers（kata-containers/kata-containers）

### 2.1 repo 与版本

- 最新 release `4.4.0`（atom title "Kata Containers 4.4.0"，updated 2026-11-17；tag URL `releases/tag/4.4.0` 核实）。**4.x 系列**（勿凭记忆写 3.x）。
- 治理：OpenInfra Foundation 项目（homepage 逐字 "An OpenInfra Foundation Project" / "The Kata Containers community is stewarded by the Open Infrastructure Foundation"），Apache 2。
- homepage（https://katacontainers.io/）逐字："The speed of containers, the security of VMs"；"Kata Containers is an open source container runtime, building lightweight virtual machines that seamlessly plug into the containers ecosystem."；"stronger workload isolation using hardware virtualization technology as a second layer of defense"；2017-12 启动 = Intel Clear Containers + Hyper.sh RunV 合并；架构 AMD64/ARM/IBM p-series/z-series；hypervisors "QEMU, Cloud-Hypervisor and Firecracker"；containerd 集成；生产用户例 Baidu（Function Computing/Cloud Container Instances/Edge）。

### 2.2 VM-per-pod 架构（repo docs@main 提取）

- `docs/design/architecture/README.md`：shimv2（"runs a single instance of the runtime binary (for any number of containers)"）；runtime = `containerd-shim-kata-v2`，核心库 `virtcontainers`；**kata-agent（Rust）每 VM 单进程**，ttRPC over **VSOCK** 与 runtime 通信（含 stdio 转发）；hypervisor 进程跑在独立 cgroup + 独立 netns（OCI SELinux label 作用于 hypervisor 进程而非 workload）。
- VM-per-pod 判定机制（CRI-O OCI annotation 表逐字）：`io.kubernetes.cri-o.ContainerType` = `sandbox` → 建新 VM + 其内 container；= `container` → 不建新 VM、进既有 pod VM。
- `docs/design/virtualization.md` 逐字："In Kubernetes, the sandbox is implemented at the pod level using VMs."；CRI 映射表：Pod Sandbox→VM（Hypervisor/VMM）；Container→VM 内进程（guest 内 namespace/cgroup）；Network→virtio-net/vhost-net/physical；Storage→virtio-block/virtio-scsi/virtio-fs；Compute→vCPU/Memory（KVM、ACPI hotplug）。
- RuntimeClass："Since Kubernetes 1.12, the Kubernetes RuntimeClass has been supported"（arch 页）；`docs/how-to/containerd-kata.md`@main 补充逐字：RuntimeClass "first introduced in Kubernetes 1.12 as alpha"、containerd 支持 since **v1.2.0**；前史 = Frakti 按 host network 判 trusted + containerd annotation `io.kubernetes.cri.untrusted-workload: "true"`（since v1.0，**deprecated**，"We suggest that users with multiple runtimes use RuntimeClass instead of the deprecated annotations"）；shimv2 = "**one shim per Pod**"，此前 "2N+1 shims"（每 container 一个 containerd-shim + kata-shim，加 pod sandbox 自身）+ 无独立 kata-proxy。
- 双层隔离教学表述：guest kernel 内仍用 namespace/cgroup 做容器间隔离 → VM 边界是第二层，不是替代第一层。

### 2.3 hypervisor 矩阵（docs/hypervisors.md@main 逐字表）

| Hypervisor | 语言 | 架构 | GPU | Intel TDX | AMD SEV-SNP |
|---|---|---|---|---|---|
| Cloud Hypervisor | rust | aarch64,x86_64 | ✗ | ✗ | ✗ |
| Firecracker | rust | aarch64,x86_64 | ✗ | ✗ | ✗ |
| QEMU | C | all | ✓ | ✓ | ✓ |
| Dragonball | rust | aarch64,x86_64 | ✗ | ✗ | ✗ |
| StratoVirt | rust | aarch64,x86_64 | ✗ | ✗ | ✗ |

- 逐字："QEMU is the best supported hypervisor for NVIDIA-based GPUs and for confidential computing use-cases (such as Intel TDX and AMD SEV-SNP). Runtimes that use this are normally named `kata-qemu-nvidia-gpu-*`. The Kata project focuses primarily on QEMU runtimes for GPU support."
- Dragonball：Ant Group + Alibaba Cloud，**与 Rust shim 同进程**（built-in VMM）。
- 每 runtime 配置绑定单一 hypervisor（configuration.toml / configuration-clh.toml 例）。
- **cluster↔gpu seam**：Kata GPU passthrough 仅 QEMU 路线；confidential computing（TDX/SEV-SNP）亦仅 QEMU；Firecracker 路线无 GPU（与 FC 最小设备模型一致）。
- 证据等级：docs [C]；repo 教学参照。

## 3. Firecracker（firecracker-microvm/firecracker）

### 3.1 NSDI 2020 paper 逐字核实（[A] 双通道：USENIX 页 + PDF）

- URL：https://www.usenix.org/conference/nsdi20/presentation/agache（200）；PDF：https://www.usenix.org/system/files/nsdi20-paper-agache.pdf（200，16 页全读）。
- 标题逐字：**"Firecracker: Lightweight Virtualization for Serverless Applications"**。
- 作者逐字（PDF 封面与首页作者栏一致，8 人，全部 Amazon Web Services）：**Alexandru Agache, Marc Brooker, Andreea Florescu, Alexandra Iordache, Anthony Liguori, Rolf Neugebauer, Phil Piwonka, and Diana-Maria Popa**。
- **Discrepancy 记录**：USENIX 页 "Authors:" 行含 8 人（含 Andreea Florescu）；同页 BibTeX `author` 字段仅 7 人（漏 Andreea Florescu）。以 PDF 作者栏为准；引用 BibTeX 时须补。
- venue 逐字（BibTeX + PDF 封面）：**17th USENIX Symposium on Networked Systems Design and Implementation (NSDI 20)**，2020 年 2 月 25–27 日，Santa Clara, CA, USA；pages **419–434**；ISBN **978-1-939133-13-7**；publisher USENIX Association；month feb。
- abstract 逐字要点："We have deployed Firecracker in two publically-available serverless compute services at AWS (Lambda and Fargate), where it supports millions of production workloads, and trillions of requests per month."（原文拼写 publically 保留）。
- 配套数据 repo（paper 脚注 7）：`https://github.com/firecracker-microvm/nsdi2020-data`。

### 3.2 paper 内关键机制与数值（逐字，页码为 proceedings 页）

- p.420 §1："With the provided minimal Linux guest kernel configuration, it offers memory overhead of **less than 5MB** per container, boots to application code in **less than 125ms**, and allows creation of **up to 150 MicroVMs per second per host**."；"We released Firecracker as open source software in December 2018, under the Apache 2 license. Firecracker has been used in production in Lambda since 2018."
- p.420/422：QEMU "> 1.4 million LOC as of QEMU 4.2"、"can require up to 270 unique syscalls"；"The KVM code in Linux adds another 120,000 lines"；Firecracker "approximately 50k lines of Rust code (96% fewer lines than QEMU)"。
- p.421 §2.1.1（隔离面账，防御性引用）："A trivial Linux application requires 15 unique syscalls. Tsai et al. [57] found that a typical Ubuntu Linux 15.04 installation requires 224 syscalls and 52 unique ioctl calls to run without problems, along with the /proc and /sys interfaces of the kernel."（[57]=Tsai et al. EuroSys'16；[38]=LightVM SOSP'17；[15]=gVisor；[14]=Kata。）
- p.423 §3.1 设备模型："network and block devices, serial ports, and partial i8042 (PS/2 keyboard controller) support"；QEMU "> 40 emulated devices"；i8042 driver <50 行 Rust、serial ~250 行；virtio block 全实现 ~1400 行 Rust；选 block 而非 filesystem passthrough 出于安全考虑。
- p.423 §3.2：REST API over Unix socket；§3.3 rate limiter = 双 token bucket（ops + bandwidth），"significantly less flexible and powerful than Linux cgroups"。
- p.424 §3.4.1 **Jailer 逐字**："The jailer implements a wrapper around Firecracker which places it into a restrictive sandbox before it boots the guest, including running it in a chroot, isolating it in pid and network namespaces, dropping privileges, and setting a restrictive seccomp-bpf profile. The sandbox's chroot contains only the Firecracker binary, /dev/net/tun, cgroups control files, and any resources the particular MicroVM needs access to (such as its storage image). The seccomp-bpf profile whitelists **24 syscalls**, each with additional argument filtering, and **30 ioctls (of which 22 are required by KVM ioctl-based API)**."
- p.425-426 §4.1：Lambda worker = 数百至数千 microVM（每 VM 一个 slot）；shim 经 TCP/IP socket 跨 VM 边界与 MicroManager 通信；Worker Manager <10ms p99.9、Placement <20ms；slot 状态 initializing/busy/idle/dead；**slot 最长 12h 回收**。
- p.426 §4.1.2 **warm pool / Little's law 逐字**："The MicroManager also keeps a small pool of pre-booted MicroVMs, ready to be used when Placement requests a new slot. While the 125ms boot times offered by Firecracker are fast, they are not fast enough for the scale-up path of Lambda... The required mean pool size can be calculated with Little's law [35]: the pool size is the product of creation rate and creation latency. Alternatively, **at 125ms creation time, one pooled MicroVM is required for every 8 creations per second**."（[35]=Little 1961 proof。）
- p.426 §4.2：内存约占现代服务器资本成本 40% → idle slot 成本目标 = busy 的 40%；不相关 workload 数 N 时多租户收益约 √N 下降；oversubscription 合规目标 X（如 99.99%）。
- p.427 §5 评估环境：EC2 **m5d.metal**，2× Intel Xeon Platinum 8175M，48 cores（HT disabled），384GB RAM，840GB local NVMe；Ubuntu 18.04.2 kernel 4.15.0-1044-aws；**Firecracker v0.20.0** vs QEMU v4.2.0 vs Cloud Hypervisor。
- p.428 §5.1：50 并发 boot 99th percentile **146ms (FC-pre) vs 158ms (CH)**；100 并发 FC-pre 99th 153ms；kernel 解压 +~40ms；Ubuntu 18.04 发行 kernel +900ms；关 serial logging 省至多 70ms；静态网络配置 +~20ms（FC/CH）/+~35ms（QEMU）；QEMU qboot BIOS 省 ~20ms。
- p.429 §5.2：**VMM 进程内存开销 FC ~3MB / Cloud Hypervisor ~13MB / QEMU ~131MB**（pmap 非共享段合计，不含 VMM binary；与 §1 的 "<5MB per container" 口径不同：后者含 guest 侧最小配置整体承诺）。
- p.429 §5.3：4kB read 仅比 native 慢 49µs；128kB write 延迟翻倍以上；FC/CH 当时 ~13,000 IOPS（52MB/s@4kB）上限 vs 硬件 340,000 read IOPS；无 flush-to-disk；iperf3 Table 1（Gb/s，1RX/1TX/10RX/10TX）：loopback 44.14/44.14/46.92/46.92；FC 15.61/14.15/15.13/14.87；Cloud HV 23.12/20.96/22.53/N/A；Qemu 23.76/20.43/19.30/30.43；至多 16 并发 microVM 网络带宽不降。
- p.430 §5.4："overhead as low as 3% on memory and negligible overhead on CPU"；"boot with a production kernel configuration and userland in as little as 150ms"；"tested memory and CPU oversubscription ratios of over 20x, and run in production with ratios as high as 10x, with no issues."
- paper **无 snapshot/restore 章节**（快照为 2020 后 repo 功能）→ 快照锚只能引 repo docs（§3.5），不得挂 paper。

### 3.3 官方 homepage 数字（https://firecracker-microvm.github.io/，200）逐字

- "Boot in **<125ms**. Create up to **150 microVMs per second per host**."
- "**<5 MiB** overhead per VM. Pack thousands on a single server with built-in rate limiters."
- "Only **5 emulated devices**. Minimal attack surface with KVM-based isolation."
- "Firecracker runs in user space and uses the Linux Kernel-based Virtual Machine (KVM) to create microVMs."
- jailer："Each Firecracker microVM is further isolated with common Linux user-space security barriers by a companion program called 'jailer'. The jailer provides a second line of defense in case the virtualization barrier is ever compromised."
- 出身：crosvm（Chromium OS VMM，Rust）→ rust-vmm 社区；集成名单（alphabetical）：containerd via firecracker-containerd, **E2B**, Fly.io, **Kata Containers**, Koyeb, Northflank, OpenNebula, PandastackAI, Qovery, UniK, webapp.io, microvm.nix。
- **新 managed 产品披露**："AWS Lambda MicroVMs"——"Built on the same Firecracker virtualization powering **15 trillion+ monthly Lambda function invocations**"；"state persistence for up to **8 hours**"；"Purpose-built for AI agents, developer platforms, and multi-tenant workloads."（agent sandbox 语境的一手商业锚。）
- **口径分离表（教学必注）**：paper §1 "less than 5MB per container"（整体承诺）≠ SPECIFICATION "VMM threads <=5 MiB"（VMM 侧）≠ paper §5.2 "~3MB"（实测 VMM 进程）；homepage "150 microVMs/s/host" ≠ design.md "5 microVMs per host core per second（36 核例 180/s）"（per-core 速率 vs 单 host 营销上限）。

### 3.4 SPECIFICATION.md（repo@main，CI-enforced 官方规格，[C] 最高档）

逐字要点（M5D.metal HT-off 与 M6G.metal，资源充足前提）：
- Stability：VMM 启动（至 API socket 可用）within **8 CPU ms**；wall-clock "spanning 6 ms to 60 ms, with typical durations around 12 ms"。
- Overhead（1 vCPU + 128 MiB RAM + FC-tuned kernel）：VMM threads 内存开销 **<= 5 MiB**（workload 依赖，如多 vsock 连接可超；不含 MMDS data store；CI memory cop 测试）。
- Boot：InstanceStart API 调用 → guest `/sbin/init` 启动 **<= 125 ms**（serial console 关、最小 kernel+rootfs；CI test_boottime.py）。
- compute-only guest CPU **> 95%** bare-metal `[integration test pending]`。
- IO（专用 emulation core）：**14.5 Gbps**@<=80% core；**25 Gbps**@100% core；平均 +**0.06ms** 延迟；存储 **1 GiB/s**@<=70% core（均 `[integration test pending]`）。
- "These specifications are enforced by integration tests (that run for each PR and main branch merge)."

### 3.5 repo docs@main 机制锚（design.md / jailer.md / snapshotting/snapshot-support.md / README.md）

- design.md：每 Firecracker 进程 = 1 microVM；线程 API/VMM/vCPU(s)；VMM 单 epoll event loop；Paused 态 vCPU 与设备模型停跑；vCPU 上限 64；默认 1 vCPU/128 MiB（README）；"Demand fault paging and CPU oversubscription enabled by default."
- **egress 逐字（网络 egress 控制章核心锚）**："Firecracker does not perform any network traffic filtering. All egress traffic from a guest is therefore considered untrusted, and should be filtered at the host-level."（TAP backing；rate limiter 在 I/O thread 拷贝点施加。）
- jailer.md：`--cgroup-version` 默认 **1**、支持 2；`--cgroup <file>=<value>`、`--parent-cgroup`、`--netns`、`--new-pid-ns`、`--resource-limit`（默认 no-file 2048）、`--daemonize`；操作序列：验路径→关 fd（留 stdin/out/err）→清 env→建 chroot dir→**copy binary（不共享内存）**→setrlimit→建 cgroup 写 tasks→unshare mount ns + pivot_root + chroot→mknod /dev/net/tun 与 /dev/kvm（有 nitro_enclaves 亦建）→chown→join netns→setsid→CLONE_NEWPID→drop uid/gid→exec。
- jailer 已知限制逐字（启动账）："2x when 10 jails are created in parallel with 0 mount points in the system"；"10x when 10 jails are created in parallel with 500 mount points in the system."（mount point 数是 jail 创建延迟主因 → 高密度 host 设计约束。）
- snapshot-support.md：snapshot = guest memory file + microVM state file + 用户自管 disk files；restore 用 **MAP_PRIVATE mapping + CoW anonymous**，on-demand page load（"very fast snapshot loading times, but comes with the cost of having to keep the guest memory file around for the entire lifetime of the resumed microVM"）；resume 网络/vsock 丢包不保证连接存活（vsock listen socket 保留）；**diff snapshots = developer preview**；cgroup v1 restore 高延迟 → 强烈建议 v2（issue #2129）；GICv2↔v3 不可跨 restore；snapshot 格式版本 MAJOR.MINOR.PATCH；state file 仅 64-bit CRC（防误损坏非安全）；snapshot files 属 trusted 边界 → 用户须自做认证/加密。
- **快照复用唯一性（warm pool 克隆安全章核心锚）逐字**："Without a strong mechanism that enables users to guarantee that unique things stay unique across snapshot restores, we consider resuming execution from the same state more than once insecure."；三个 usage example（secure：A 建快照后终止、仅 B resume；insecure：A resume 后 B 再 resume / B、C 同快照多 resume）；**VMGenID**：16-byte 随机 ID，resume 时更新并通知 guest；Linux >=5.18（ACPI）/6.10（DeviceTree）检测变化后 reseed 内核 PRNG；"State other than the guest kernel entropy pool, such as unique identifiers, cached random numbers, cryptographic tokens, etc **will** still be replicated across multiple microVMs resumed from the same snapshot."
- resume 兼容："Snapshots must be resumed on an software and hardware configuration which is identical to what they were generated on."；有限例外表：{m5n,m6i,m6a} host kernel 5.10 → 6.1 可（反向不可、跨实例族不可）。
- README 新特性：**Nitro Sandbox**（"isolated by the AWS Nitro System instead of KVM"，optional attestation）；memory hotplug；device hotplug `[Developer Preview]`；pmem/entropy/vsock；tested platforms 至 Graviton 5 / Granite Rapids（8i 仅 6.1/6.18 host kernel）；集成 Kata + Flintlock。
- 版本：`v1.18.0`（2026-11-09）。

## 4. K8S Agent Sandbox（kubernetes-sigs/agent-sandbox）

### 4.1 项目状态与版本

- 最新 release `v1.0.12`（2026-11-20；tag URL 核实）；CRD API 版本 **`agents.x-k8s.io/v1beta1`**（README quickstart YAML）→ release 1.0.x 但 API 仍 v1beta1，教学表述"controller 1.0.x / API v1beta1"。
- 归属：**SIG Apps** 子项目（README + k8s blog 双证）。k8s blog（2026-03-20，作者 Janet Kuo, Justin Santa Barbara）逐字："the new Agent Sandbox project (currently in development under SIG Apps)"。
- 启动锚：**repo created_at = 2025-08-12T04:55:05Z**（GitHub API repos/kubernetes-sigs/agent-sandbox，限流 reset 后核实；stars 4758、branch main 同取）；公开宣布 = 2025-11 KubeCon NA（Atlanta）Google Open Source Blog（URL 见 §10 不可达表；WebSearch snippet 佐证标题 "Unleashing autonomous AI agents: Why Kubernetes needs a new standard for agent execution"）；kubernetes-dev announce thread 提及 releases up to v0.4.3 + blog post。→ "2025 启动"成立：repo 2025-08 建、2025-11 公开宣布。
- **roadmap.md@main（2026 路线图）状态锚**（原文状态标记 Planned/In Progress）：Auto Suspend/Resume = **Planned**（"Automatically suspend inactive sandboxes and resume them upon traffic or API invocation"）；Smart Warmpool Selection = **In Progress**（#491）；SandboxTemplate/WarmPool Rolling Updates = In Progress（#323）；Decouple API from Runtime（portable proto backend）= In Progress（KEP #597/#747）；1st Class Router（Go）= Planned；Multi-Sandbox per Pod = Planned；MCP server = Planned。→ 教学表述：pause/resume 为 core 已有 lifecycle，**自动** suspend/resume 与 hibernation 归档仍 roadmap；勿把 desired characteristics 当已实现。
- 安装要求逐字：Kubernetes **1.25+**（CRD CEL validation），1.25–1.28 须保持 `CustomResourceValidationExpressions` gate；**1.29+ recommended**；Gateway API v1.5.0 bundle 需 **1.31+**。
- SDK：Go `sigs.k8s.io/agent-sandbox/clients/go/sandbox`（root module tag 即 SDK 版本）；Python `pip install k8s-agent-sandbox`（docs 站 quickstart：`SandboxClient().create_sandbox(warmpool=..., namespace=...)`）。
- **Sandbox Router**（optional）：HTTP reverse proxy，"useful for ... runtime environments (like Kata Containers and gVisor) where direct pod port-forwarding is unavailable"。

### 4.2 与 gVisor/Kata 的关系（README Scope note 逐字 — 清单第 4 项核心答案）

> "**Scope:** Agent Sandbox is a *sandbox orchestrator*. It delegates low-level container isolation to secure 'Sandbox Runtimes' (like gVisor or Kata Containers) by managing Pods configured to use these runtimes (via `RuntimeClass`)."

- 核心 CRD `Sandbox`：single stateful pod + stable identity（hostname/网络）+ persistent storage + lifecycle（creation/scheduled deletion/**pausing and resuming**）。
- Extensions 三 CRD：`SandboxTemplate`（可复用模板）、`SandboxClaim`（从 WarmPool 认领）、`SandboxWarmPool`（pre-warmed pool）；CRD 全名 `sandboxclaims.extensions.agents.x-k8s.io` 等。
- 动机逐字（RL 锚）："**Reinforcement Learning (RL) & Evaluation:** High-throughput, isolated execution sandboxes for training and evaluation loops (e.g., SWE-bench, R2E-Gym, Ray/RLlib) with low-latency warm-pool claims."
- desired characteristics：deep hibernation（state 存 persistent storage）、automatic resume on network connection、memory sharing across sandboxes（runtime 能力）、dual user/sandbox identity。
- 定位教学点：agent-sandbox ≠ 隔离实现；隔离 = RuntimeClass 指向的 gVisor/Kata；agent-sandbox 提供编排原语（identity/lifecycle/warm pool/claim）。

### 4.3 Threat Model（docs/security/threat_model.md@main）— 防御性教学直接可用

- 信任边界 5 条：user→API（RBAC）；control plane（controller/router）trusted vs workload untrusted；cross-tenant 隔离；workload→host/node；workload→control plane（默认禁 API 访问）。
- Container Escape 缓解逐字："**Recommendation:** Use secure container runtimes (e.g., gVisor, Kata Containers) via `RuntimeClass` in the `PodTemplate`. Agent Sandbox itself does not implement isolation but supports configuring these runtimes."；enforcement 经 SandboxTemplate 预置 runtimeClassName。
- **Managed NetworkPolicy（default mode）逐字**："ingress is restricted to the Sandbox Router, and egress is restricted to the public Internet (blocking internal RFC1918 networks and cloud metadata endpoints)"；warning：default-deny 会挡 sidecar 端口（健康检查须显式放行）。
- `automountServiceAccountToken` 经 SandboxTemplate 默认 **false**（bare Sandbox 须 admission 强制）。
- DoS：PodTemplate resources.limits/requests + namespace LimitRange + Template 默认/上限。
- Router：`X-Sandbox-ID` 校验 + 严格目标格式 `<id>.<namespace>.svc.<cluster-domain>`；SSRF：`X-Sandbox-Pod-IP` 须 IP literal 且禁 local/restricted 类（含 `169.254.169.254`）；**caveat 逐字**：default authorizer = `AllowAll`（Python client 兼容），IP-class check 是当时唯一 SSRF 防线，建议自定义 authorizer；Go router 无 connection-level limits/WebSocket timeouts（roadmap）。
- 系统 label 保护：`agents.x-k8s.io/sandbox-name-hash`（Service selector，FNV-1a）等 reserved key 禁止用户 template 注入（create/adoption 双路径过滤 + scrub）；威胁 = cross-tenant traffic hijack via selector spoofing（防御性描述边界构成，不展开攻击步骤）。

### 4.4 Warm pool / 启动账 benchmark（docs/performance-tuning.md@main，[C] 官方披露）

- **两 regime 表逐字**：Burst warm adoption（drain 已 Ready pool）critical path = optimistic-lock claim binding + status update → "**~300 claims/s** per cluster at **p90 ≤ 200 ms** (e.g., 3,600 claims over a 12 s burst into a pre-warmed 3,700-replica pool)"；Sustained（claim + 并发 refill）→ "**~70–85 sandboxes/s per `SandboxWarmPool`**"（per-pool workqueue 串行 + expectations gate + kube-scheduler 默认 `--kube-api-qps=50` → pod scheduling ~70/s 上限）。
- 冷启动对照：GKE live 集群（k8s 1.36.2，20× e2-standard-16）"Pod cold-start was ~42–50 s p50"。
- PR-level（kops，k8s 1.35.6，e2-standard-16 control plane；45/s Poisson、4 pools）：sustained-tuned **p50 92 ms / p90 182 ms / p99 376 ms**；burst-tuned 前 ~10s ~57ms 后 ~1.4s cold、steady p90 2.28s。
- 分片经验律：sustained >~30 claims/s 或 pool >~500–1,000 replicas → 多 pool 分片（4×450 优于 1×1800）+ `--sandbox-warm-pool-concurrent-workers` 匹配 pool 数 + `--sandbox-warm-pool-max-refill-rate`（50–100/pool）。
- watch lag 公式逐字：effective per-pool refill ≈ min(rate, batchSize)/L；rate ≥ claims/s × L / pools（例 rate=100、L=15s → ~7/s，低于 unpaced 300/15=20/s）。
- etcd 账：每 Sandbox object ~10 KB（inlined podTemplate + managedFields）；默认 batch 300 并行 create 会 spike MVCC/watch ring。
- warm adoption 失效条件：claim 设 `spec.env` 或 `spec.volumeClaimTemplates` → 必冷启动（无法对已运行 warm pod 施加）。
- write-behind window=250ms：409 conflicts −44%（5447→3077）、burst p50 −13%、sustained p50 +58%（trade-off 表）。
- GKE A/B：refill-rate=80/100 → p50/p90 −15%；replenish-delay 单独中性、组合下一次 transient timeout 致 pool drain → p90 205s（"Do not enable this flag unless you can guarantee zero claim creation failures under load."）。
- k8s blog 冷启动口径逐字："Starting a new pod adds about a second of overhead."（与 GKE 实测 42–50s 差异 = 集群/镜像条件；引用须带条件。）

## 5. E2B（e2b-dev/E2B + e2b-dev/runtime）

### 5.1 repo 与版本

- SDK repo `e2b-dev/E2B`：最新 tag `e2b@2.66.0`（2026-11-26）。JS `npm i e2b` / Python `pip install e2b`。
- **infra repo 更名**：`https://github.com/e2b-dev/infra` 301→ `https://github.com/e2b-dev/runtime`（curl url_effective 核实）。新名 "E2B Runtime"，Go 实现（badge go 1.27），Apache-2.0。
- docs 站：https://e2b.dev/docs → docs.e2b.dev（llms.txt 索引可用）；runtime repo docs/ARCHITECTURE.md。

### 5.2 架构（runtime README@main 逐字要点）

- 定位："The open-source runtime behind E2B, the AI agent cloud. **Firecracker microVMs that resume from a snapshot**, run untrusted agent code, and pause when the agent stops."
- "**A sandbox is a resumed snapshot.** Templates are pre-booted VMs (memory, disk, and machine state) stored in object storage. 'Creating' a sandbox means restoring one, not booting a kernel. Memory pages are served lazily on page fault through **userfaultfd**, and the root filesystem is a **copy-on-write overlay** over a read-only image."
- "**Control plane and data plane never mix.**" orchestrator 每 node 拥有 Firecracker process/netns/block device/cgroup；sandbox 流量 edge→node 不经 API。
- 隔离与 egress 逐字："One Firecracker microVM per sandbox, in its own cgroup and network namespace, with a **per-sandbox nftables egress firewall and SNI/Host-inspecting domain allow and deny lists**."
- pause/resume：pause = memory+disk diff against template → object storage；resume 优先有缓存的 node；idle auto-pause；流量透明唤醒。
- **fork**："Fork checkpoints a live sandbox in place and starts new sandboxes from that snapshot, **up to a hundred per request**, while the original keeps running untouched."
- envd（VM 内 agent）：processes/PTY/filesystem/watchers/port-forward over Connect RPC + REST；可 live-upgrade 不丢 workload。
- 自托管：**E2B Embed** = 单机全栈（Linux+KVM，docker compose 两文件一命令）；Terraform GCP/AWS/Azure + K8s manifest；enterprise dedicated deployment。
- 服务表：API（control plane）/Orchestrator（每 node）/Template manager（build nodes）/Client proxy（edge）/Envd（VM 内）；PostgreSQL/Redis/ClickHouse。
- 与 Firecracker 官方集成名单互证（§3.3 homepage 列 E2B）。

### 5.3 官方 lifecycle/配额数字（docs.e2b.dev .md 直取）

- persistence：paused sandbox **indefinitely** 保存（无 TTL、不自动删）；pause/resume 保留 memory+filesystem（running processes/loaded variables 存活）。
- lifecycle：continuous runtime 上限 **Hobby 1h / Pro 24h**；pause+resume 重置窗口；timeout 到期可 auto-pause。
- billing/limits：默认资源 **2 vCPU, 512 MiB RAM**；max vCPUs 8（Pro 8+）；concurrent sandboxes Hobby 10 / Pro 100–1,100（add-on 500 slots/$500/月）；concurrent builds 20。
- 证据等级：docs [C]；runtime repo 教学参照（官方实现）。

## 6. 容器隔离原语平台账（namespaces / cgroups v2 / seccomp / capabilities / PSS / RuntimeClass）

### 6.1 Linux 原语（man7 + kernel.org，[C]）

- **namespaces**（https://man7.org/linux/man-pages/man7/namespaces.7.html）：8 类与内核版本——IPC/net/uts **3.0**；mnt/user/pid **3.8**；cgroup **4.6**；time **5.6**（/proc/pid/ns/* 链接版本同表；pid_for_children 4.12）。user namespace 自 3.8 起非特权可建（"since Linux 3.8, no privilege is required"）。隔离对象表：cgroup root / System V IPC+POSIX mq / 网络设备栈+端口 / mount points / PID / boot+monotonic clocks / UID+GID 映射 / hostname+NIS domain。
- **cgroup v2**（https://docs.kernel.org/admin-guide/cgroup-v2.html）：`cgroup.controllers` 列出可用 controller（示例 `cpu io memory`）；"No controller is enabled by default"，经 `cgroup.subtree_control` 启停；**no internal process constraint**（domain controller 非叶禁进程；threaded subtree 例外）；`cpu.max` = "$MAX $PERIOD" 带宽限（默认 "max 100000"）、`cpu.max.burst`、`cpu.weight`；memory/io/pids 控制器同页。→ 资源配额账：cgroup 限的是**量**（CPU 时间/内存字节/IO/pids），不是**内核面**。
- **seccomp**（https://man7.org/linux/man-pages/man2/seccomp.2.html）：filter return actions `SECCOMP_RET_KILL_PROCESS`(4.14)/`KILL_THREAD`/`TRAP`/`ERRNO`/`TRACE`/`USER_NOTIF`/`ALLOW`；未知 action 按 KILL_PROCESS。→ seccomp 限的是 **syscall 面**（哪些号+参数可达），与 cgroup 正交。
- **capabilities**（https://man7.org/linux/man-pages/man7/capabilities.7.html）：root 特权拆分为 per-thread capability 集；CAP_SYS_ADMIN "overloaded"（新能力如 CAP_BPF 从其拆出）；CAP_NET_ADMIN 等。→ capabilities 限的是**特权操作类**，仍在本内核内执行。
- **边界账教学结论**（gVisor intro 逐字佐证）："the attack surface of the sandboxed applications is reduced, but that enforcement is still done by the single monolithic Linux kernel that the sandboxed application can still talk to. This means the workload is only one system call away from host compromise."（原语组合 = 减面不减内核；VM/application-kernel = 换内核边界。）ioctl/io_uring 类宽 syscall 使 workload-specific filter 难以收紧（intro 逐字例）。

### 6.2 K8S Pod Security Standards（https://kubernetes.io/docs/concepts/security/pod-security-standards/，[C]）

- 三 profile 逐字：Privileged "Unrestricted policy, providing the widest possible level of permissions. This policy allows for known privilege escalations."；Baseline "Minimally restrictive policy which prevents known privilege escalations. Allows the default (minimally specified) Pod configuration."；Restricted "Heavily restricted policy, following current Pod hardening best practices."（cumulative。）
- Baseline 控制项（表）：HostProcess 禁；host namespaces（hostNetwork/hostPID/hostIPC）禁；privileged 禁；capabilities.add 仅限默认集（AUDIT_WRITE, CHOWN, DAC_OVERRIDE, FOWNER, FSETID, KILL, MKNOD, NET_BIND_SERVICE, SETFCAP, SETGID, SETPCAP, SETUID, SYS_CHROOT）；hostPath/procMount 等后续表项。
- Restricted 增量（v1.8+/v1.19+/v1.22+/v1.23+ 标注）：allowPrivilegeEscalation=false；runAsNonRoot=true；runAsUser≠0；seccompProfile.type 必须 **RuntimeDefault 或 Localhost**（Unconfined 与缺省均禁）；capabilities **drop ALL**、仅可 add back **NET_BIND_SERVICE**；volume 类型白名单（configMap/downwardAPI/emptyDir/ephemeral/persistentVolumeClaim/projected/secret）。
- **sandboxed Pods FAQ 逐字（选型章核心）**："There is currently no API standard that controls whether a Pod is considered sandboxed or not. Sandbox Pods may be identified by the use of a sandboxed runtime (such as gVisor or Kata Containers), but there is no standard definition of what a sandboxed runtime is." / "the need to restrict privileged permissions is lessened when the workload is isolated from the underlying kernel." / "no single recommended profile is recommended for all sandboxed workloads."
- User namespaces：Linux-only 增强隔离，与 PSS 关系另页（userns Pods 文档）。
- **Pod Security Admission**（https://kubernetes.io/docs/concepts/security/pod-security-admission/）：namespace label `pod-security.kubernetes.io/<MODE>: <LEVEL>`，MODE=**enforce/audit/warn**，LEVEL=privileged/baseline/restricted；`<MODE>-version` 钉版本；**enforce 只作用于 Pod 对象**，audit/warn 亦作用于 workload template；exemptions 须显式枚举（username/runtimeClass/namespace 维度）。PSP 2021-07 弃用→PSA。
- **seccomp tutorial**（https://kubernetes.io/docs/tutorials/security/seccomp/）逐字："It is not possible to apply a seccomp profile to a container running with privileged: true set in the container's securityContext. Privileged containers always run as Unconfined."；RuntimeDefault = runtime 默认 sane 集；`seccompDefault` gate 开启后缺省 RuntimeDefault 否则 Unconfined；Localhost profile 经节点文件。

### 6.3 RuntimeClass（https://kubernetes.io/docs/concepts/containers/runtime-class/，[C]）

- `node.k8s.io` API group、**non-namespaced**；两关键字段 name + `handler`（DNS label，CRI 配置映射：containerd `/etc/containerd/config.toml` runtimes 段 / CRI-O `crio.conf`）；Pod `spec.runtimeClassName`；handler 不存在 → Pod **Failed** terminal phase；缺省 = default RuntimeHandler。
- 逐字选型句："You can set a different RuntimeClass between different Pods to provide a balance of performance versus security. For example, if part of your workload deserves a high level of information security assurance, you might choose to schedule those Pods so that they run in a container runtime that uses hardware virtualization."
- **Scheduling**（beta since 1.16）：`runtimeclass.scheduling.nodeSelector` 与 pod nodeSelector **admission 期合并取交集**（冲突 reject）；tolerations 取并集。
- **Pod Overhead**（**stable since 1.24**）：RuntimeClass `overhead` 字段声明沙箱自身资源开销，"allows the cluster (including the scheduler) to account for it when making decisions about Pods and resources"。→ **开销账进调度器的官方机制**：gVisor Sentry ~18.7MiB（§1.4）/ FC VMM <=5MiB（§3.4）/ Kata guest kernel+agent 应经此字段入账。

## 7. Sandbox 用于 RL/agent：rollout 编排、egress、配额、快照复用账

### 7.1 verl sandbox-fusion（verl docs，[C]；repo 教学参照）

- https://verl.readthedocs.io/en/latest/examples/sandbox_fusion_example.html（Last updated 05/17/2026）逐字："Sandbox Fusion is a remote code sandbox service that provides a secure environment for running and evaluating code generated by Large Language Models (LLMs)." / "**By leveraging a remote code sandbox service with greater CPU resources for concurrent code verification, you can reduce the reward stage time by 10-30%, depending on the quality of the generated code.**"（RL reward 阶段官方量化锚。）
- 配置键逐字：`reward_model.sandbox_fusion.url='<API-endpoint>'`（须以 /run_code 结尾）；`reward_model.sandbox_fusion.max_concurrent=256`；`reward_model.sandbox_fusion.memory_limit_mb=1024`（默认 1024MB）；`reward_model.reward_manager=prime`（多子进程并发验证）。
- 部署：local Docker 或 Volcengine FaaS instance；tool-integration 页 https://verl.readthedocs.io/en/latest/sglang_multiturn/sandbox_fusion.html（SGLang multi-turn rollout 中 tool call）。
- **SandboxFusion**（https://github.com/bytedance/SandboxFusion + https://bytedance.github.io/SandboxFusion/）："A secure sandbox for running and judging code generated by LLMs."；docs home 逐字："Sandbox Fusion is optimized for cloud infrastructure deployment and **offers built-in security isolation when privileged container is available**."（隔离依赖 privileged container 内建机制）；语言 ~22 种含 **CUDA (GPU)/Python (GPU)**、Verilog；online-judge 数据集 HumanEval/MBPP/CodeContests 等；引用 = FullStack Bench（arXiv **2412.00535**，README BibTeX 逐字）。
- **隔离机制一手核实（repo@main `469de0845cb7`，第三次 fetch 成功）**：`sandbox/configs/run_config.py` 逐字：`isolation: Literal['none', 'lite']`；docstring "**none: no isolation**, cleanup_process and restore_bash are best effort for correctness" / "**lite: handcrafted overlayfs + chroot + cgroups isolation, fast (< 100 ms overhead)**"（**官方开销数字 <100ms**）；`set_uid` 可选；`max_concurrency`（注释 "overselling is key to reduce cost"）。
- `sandbox/runners/isolation.py`：`tmp_overlayfs` = overlayfs **lowerdir=/**（host root 作 lower）+ upper/work 在 tmpfs + merged 内挂 proc/sysfs/rbind dev + copy hosts/resolv.conf；`tmp_cgroup` = **cgroup v1**（`cgcreate -g memory:/cpu:`、`memory.limit_in_bytes`、`cpu.cfs_quota_us`/`cfs_period_us=100000`；cpuset 段 commented out）；`tmp_netns` = 每 sandbox netns（scripts/create_net_namespace.sh，subnet 池 172.16–172.31.x.x，`--no-bridge` 可选）；全部经 **sudo**（mount/cgcreate/chroot）→ 与 docs "privileged container" 句互证。
- `sandbox/runners/base.py` L162-171（'lite' 组合逐字结构）：`cgexec -g <cgroups>` + （除非 `disable_pid_isolation`）`unshare --pid --fork --mount-proc` + `ip netns exec <netns>` + `chroot <overlay root>`；默认 `mem_limit='4G', cpu_limit=1`。**无 nsjail、无 seccomp**（isolation.py/base.py 全文 grep 零命中）。
- 教学定位：SandboxFusion 'lite' = **Linux 原语组合层**（overlayfs+chroot+cgroup v1+netns+pid ns），隔离强度 tier 低于 gVisor/Kata/FC（§6 账：仍共享 host kernel）；开销 <100ms 官方披露 vs FC 125ms boot vs gVisor Sentry 内存账 → 选型矩阵"原语组合 vs 换内核"行的量化对照。'none' 模式存在 = 信任内网/评测场景的显式取舍。
- 编排教学点：rollout 侧 sandbox 是**远程服务**（CPU 池与 GPU 训练解耦）→ 并发上限/内存配额经 reward_model 配置传入；与 agent-sandbox（K8S 内编排）形成两种部署形态对照。

### 7.2 OpenAI code interpreter 类公开披露

- **可达一手**：Azure OpenAI docs（https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/code-interpreter，200）逐字："Code Interpreter allows the Assistants API to write and run Python code in a **sandboxed execution environment**."；session 数字逐字："Each session is active by default for **1 hour** with an idle timeout of **30 minutes**."（页首 banner：Assistants API retired → Microsoft Foundry Agents；引用须注 retired 状态。）等级 [C]（Microsoft 官方 docs，Azure OpenAI 服务披露，非 OpenAI 本体）。
- OpenAI 本体 blog（https://openai.com/index/new-tools-for-building-agents/，200）：Responses API 内置 tools（web search / code interpreter / file search）；Assistants API 目标 sunset mid-2026；**该页提取文本未含 code interpreter 沙箱细节段**（JS tab 渲染）→ 沙箱措辞以 developers.openai.com 为准（下条）。
- **不可达待复核**：https://developers.openai.com/api/docs/guides/tools-code-interpreter 与 .../agents-api/environments/openai-hosted（curl 000 + WebFetch 挡）。WebSearch snippet 佐证官方措辞："a fully sandboxed virtual machine that the model can run Python code in"（container 概念）与 OpenAI-hosted Linux sandbox workspaces（Python/Node.js/CLI）。**不入已核实表；章节若引须先复核可达**（§10）。
- 教学结论：code-interpreter 类 = 托管沙箱服务（session 生命周期 + 文件上传/下载 + 沙箱内执行），隔离实现细节官方不公开 → 教材以 gVisor/Kata/FC 自建路线讲机制，托管路线只讲接口与生命周期账。

### 7.3 网络 egress 控制账（跨源对照表）

| 平台 | 默认 egress 姿态 | 机制 | 来源 |
|---|---|---|---|
| Firecracker | 不过滤；guest egress 全 untrusted | host-level 过滤责任外置；TAP + rate limiter | design.md 逐字（§3.5） |
| E2B | per-sandbox firewall | nftables egress + SNI/Host domain allow/deny | runtime README（§5.2） |
| agent-sandbox | Managed NetworkPolicy default | ingress 仅 Router；egress 仅 public Internet（禁 RFC1918 + metadata） | threat_model.md（§4.3） |
| Cloudflare Containers | **enableInternet: false 默认** | Worker outbound handler 拦截代注入 credential | concepts/security（§8） |
| Docker Sandboxes | deny-by-default | outbound TCP 经 host proxy；ICMP 禁；UDP experimental | security model（§8） |
| gVisor | 网络策略容器层施加 | netstack 在 Sentry 内；host 策略外置 | security model（§1.2） |

### 7.4 快照复用 / warm pool 启动账（跨源对照）

- FC paper Little's law：pool = creation rate × creation latency；125ms → 每 8 creations/s 需 1 pooled VM（§3.2）。
- FC snapshot：MAP_PRIVATE+CoW on-demand（load 快、memory file 须留存全生命周期）；多次 resume 同快照 = insecure（VMGenID 只救内核 PRNG）；resume 须同 hw/sw（§3.5）。
- gVisor：application-driven checkpoint（warmup 后自定快照点）；GPU ckpt 经 cuda-checkpoint、arm64 不支持（§1.5）。
- agent-sandbox：warm adoption p50 92ms vs cold 42–50s（GKE 条件）；burst ~300 claims/s vs sustained ~70–85/s/pool（§4.4）。
- E2B：create=resume snapshot；userfaultfd lazy + CoW rootfs；fork ≤100/request；paused 无限期（§5）。
- Daytona：warm pool 匹配五条件（同 snapshot/region/默认资源/默认 OS user/无自定义 env/volumes/secrets）+ 自动 replenish（§8）。
- Cloudflare：image/snapshot 本地缓存优先调度；median startup 648ms（ComputeSDK 独立 benchmark，经官方博客转引）（§8）。
- SandboxFusion 'lite'：官方 "< 100 ms overhead"（run_config.py docstring 逐字）= 原语组合层沙箱的创建开销锚，与 FC 125ms boot / gVisor Sentry 内存账同表对照（§7.1）。
- 教学命题素材：warm pool 尺寸 = λ×L（Little）；refill 速率受控制面串行点限制（agent-sandbox per-pool workqueue / kube-scheduler qps）；快照克隆的熵/唯一性税（VMGenID 边界）；jail 创建延迟随 mount points 超线性（FC 2x/10x）。

## 8. 其他 landscape 简查（各≤3 行机制摘要 + 官方 URL）

- **Daytona**（https://www.daytona.io/docs/en/isolation + /docs/en/warm-pools，200；repo v0.190.0）：三边界（runtime/network/organization）；sandbox classes = Container（dedicated namespaces + hard limits，内 root）/ VM（Linux+Windows，own kernel，pause/resume/fork/hot snapshots 仅 VM）/ GPU（**exclusive GPU allocation，never shared**）；warm pool 五条件匹配 + 自动补足。
- **Modal**（https://modal.com/docs/guide/sandbox，200）：Sandbox = "secure containers for executing untrusted code"；双 runtime **gVisor**（默认多数 workload）/ **VM**（own Linux kernel，Docker-in-sandbox/FUSE/nested cgroups 须 VM）；"**GPU Sandboxes are only supported with runtime='gvisor'**"；计费 max(request, actual)；memory snapshots 冷启动优化另页。
- **Cloudflare**（https://developers.cloudflare.com/sandbox/ + /sandbox/concepts/security/ + https://blog.cloudflare.com/faster-agent-sandboxes，200）：两环境 Containers / Dynamic Workers；"The sandbox is therefore the smallest unit of trust"；Container 默认 enableInternet:false + Worker outbound handler；blog：durable_object scheduling policy、Containers start 6x faster、**median startup 4s→648ms（ComputeSDK 独立 benchmark，官方 blog 转引）**、filesystem snapshots public beta。legacy Sandbox SDK 0.x 单独文档轨。
- **（bonus）Docker Sandboxes**（https://docs.docker.com/ai/sandboxes/security/，200）：microVM 隔离五层（hypervisor 独立 kernel / network deny-by-default host proxy / 独立 Docker Engine 无 host daemon 路径 / workspace mountless|clone|direct / credential host-side proxy 注入不进 VM）；agent 在 microVM 内有 sudo；子页 isolation/ 本轮不可达（§10）。

## 9. 章节设计要点（对 cluster/README.md 五 scope 的映射建议）

1. **"Agent Sandbox 隔离" Part 建议三章骨架**：① 隔离原语平台账（§6：namespaces/cgroup v2/seccomp/caps 各限什么、内核面仍在 → PSS 三 profile + PSA + sandboxed-Pods FAQ"无统一 profile"）；② 沙箱运行时机制对照（gVisor application-kernel/Sentry/Gofer/platform vs Kata VM-per-pod/shimv2/agent vs FC microVM/jailer；开销账 §1.4/§3.3/§3.4 三口径分离表）；③ Agent Sandbox 编排层（CRD/claim/warm pool/router/threat model；"orchestrator 不做隔离"Scope note 逐字）。
2. **RuntimeClass 作为缝合一等公民**：handler 映射 CRI、scheduling 交集/并集、**overhead stable 1.24 进调度器**——把 §1.4/§3.4 的实测开销数字接到 overhead 字段做数值例（教学算例：Sentry ~18.7MiB + FC VMM <=5MiB 入账前后调度差异）。
3. **GPU 沙箱 seam（对 gpu 11.1 纯指针）**：Kata GPU 仅 QEMU（kata-qemu-nvidia-gpu-*）vs gVisor nvproxy（ioctl allowlist、无 DMA 校验、KVM platform cudaMallocManaged flaky、GPU ckpt arm64 不支持）vs Daytona GPU class exclusive vs Modal GPU 仅 gvisor；MIG/vGPU/SR-IOV 硬件机制指针 gpu 11.1 不展开。
4. **warm pool/快照章数值脊柱**：Little's law λ×L（FC paper 逐字 8 creations/s 例）；agent-sandbox burst 300/s vs sustained 70–85/s/pool + watch-lag 公式；E2B create=resume + userfaultfd；快照唯一性税（VMGenID 只 reseed 内核 PRNG）；jail mount-point 2x/10x；CF 648ms 转引链注明。
5. **egress/配额章**：§7.3 六行对照表 + FC "host-level 过滤责任"逐字 + agent-sandbox managed NetworkPolicy（RFC1918/metadata 禁）+ CF credential-outside-sandbox 模式；配额 = cgroup 量限 + LimitRange + E2B/Daytona 硬预留对照。
6. **RL rollout 章接口**：verl sandbox_fusion 配置键 + 10–30% reward-stage 官方数字（recap training RL 算法不重推）；SandboxFusion 远程 CPU 池形态 vs agent-sandbox K8S 形态；OpenAI 托管路线只讲生命周期（Azure 1h/30min 数字带 retired 注）。
7. **选型矩阵素材**：隔离强度（VM≈gVisor 双内核 > 原语组合）× 开销（FC <=5MiB/125ms vs gVisor Sentry ~18.7MiB/syscall 4.3× vs Kata guest kernel）× GPU 路线 × 快照能力 × 编排成熟度（agent-sandbox v1beta1 API）；每格挂 §1–§8 锚。
8. **版本/状态表述纪律**：gVisor CNCF sandbox 级；Kata OpenInfra；agent-sandbox SIG Apps "currently in development"（2026-03 blog）+ API v1beta1；FC paper 数字带 v0.20.0/2020 条件、现状引 SPECIFICATION；gVisor perf guide 带 ptrace 时代 caveat。

## 10. 不确定项 / 开放问题（⟨verify⟩ 残留）

1. **developers.openai.com 两页不可达**（curl 000/WebFetch 挡）：code-interpreter "fully sandboxed virtual machine" 措辞仅 WebSearch snippet 佐证 → 章节引用前须复核可达或改引 Azure [C]。
2. **opensource.googleblog.com 2025-11 宣布文不可达**（000）：~~created_at 待补~~ **已销项**——API 核实 created_at=2025-08-12T04:55:05Z（§4.1）；宣布文 URL 本身仍不可达，章节若引该 blog 须先复核或改引 k8s blog 2026-03 [C]。
3. **learn.chatgpt.com 不可达**（000）：ChatGPT 侧 code interpreter 帮助文未核。
4. **docs.docker.com/ai/sandboxes/security/isolation/ 子页不可达**（多次 000；父页 200）：五层摘要已核，hypervisor 具体实现（FC/CH/其他）未一手确认 → 不入断言。
5. ~~SandboxFusion 隔离原语未一手核实~~ **已销项**：isolation.py/base.py/run_config.py 三文件@main 核实（§7.1）；'lite' = overlayfs+chroot+cgroup v1+netns+pid ns，无 nsjail/seccomp；官方 <100ms overhead。残留小项：'lite' 之外无第三模式（Literal['none','lite'] 已穷举）；major.py 走 base.run_commands 组合已核。
6. ~~verl org 迁移待确认~~ **已销项**：curl -L url_effective = `https://github.com/verl-project/verl`（200）；引用锚 verl-project/verl@v0.9.1（volcengine/verl 为旧名重定向）。
7. ~~HEAD SHA 待补~~ **已销项**：六 repo HEAD 经 commits.atom 核实（§0 表）；gvisor 默认分支 master（main.atom 404/reset、master.atom 200 区分核实）。
8. **Daytona 双版本号**：docs 站 v2.1 vs repo release v0.190.0（2026-06-25，atom 首条）→ 引用时注明口径；daytona 更新 release 可能晚于 atom 首条缓存（atom 按 updated 排序，首条即最新 release）。
9. **E2B runtime 版本**：per-package conventional-commit releases（README 逐字），无单一 repo tag → 锚 SDK e2b@2.66.0 + runtime@main HEAD `75d4fae5065c`（已核，§0）。
10. **gVisor perf guide 与 blog 数字平台不同**（n1-standard-4/4.19/ptrace vs n2-standard-4/debian-11/systrap）→ 禁止混算比值跨表。
11. **agent-sandbox "about a second" pod overhead（blog）vs GKE 实测 42–50s cold p50**：条件差异（镜像/集群/是否含调度）未披露 → 引用带条件。
12. **Kata 4.4.0 guest assets 默认 kernel/image 版本**未核（guest-assets.md 未取）→ 若章节需具体 guest kernel 版本待补。

## 11. 网络 fallback 与核实通道记录

- raw.githubusercontent.com：SSL_connect reset（curl 35）→ **github.com blob 页 embeddedData.rawLines 提取**（精确源文，非渲染近似）；脚本 `/tmp/cluster-r6-scripts/extract_blob.py`（python3 -I）。
- GitHub core API：共享 IP 60/h 耗尽（rate_limit remaining 9→0）→ **releases.atom** 取 tag/updated + **commits.atom** 取 HEAD sha/日期（零 API 成本）；tag 页后续直接 curl 全 200；reset 14:50:46 CST 后 API 补 agent-sandbox created_at=2025-08-12（已完成）。
- OpenAI cookbook 镜像核查：`openai/openai-cookbook` `examples/Assistants_API_overview_python.ipynb` blob 提取 1768 行，**全文无 "sandbox" 措辞** → 不能作 code-interpreter 沙箱披露锚（排除）。
- gVisor blog 图：path-only SVG（无 text 元素）→ `qlmanage -t -s 1400` rasterize + Read 视觉读值（239/15400/2376/1017 ns 与 workload 四组）。
- gVisor perf guide：d3 图数据公开于 `/performance/*.csv` → 直取原始 CSV（syscall/startup/density）。
- USENIX：presentation 页 200 + PDF 200 全 16 页 Read（标题/作者/venue/数值逐字）。
- github.com 会话中段间歇 connection reset（000/503）：kata how-to、SandboxFusion runners/isolation/base/run_config、openai-cookbook blob 均经**重试后 200 + rawLines 成功**（重试 2–3 次模式）；仅 kata guest-assets.md 一次 503 未取（开放项 12，可选锚）。
- E2B docs：`.md` 直取（docs.e2b.dev/sandbox/persistence.md 等）+ llms.txt 索引发现页。
- 抓取存档：/tmp/cluster-r6-fetch-20261129/（HTML/CSV/SVG/PDF/atom/blob 提取 md）。

## 12. 引用 URL 总表（访问日期均 2026-11-29；code 为 curl -L 终态）

| # | URL | code | 等级 | 锚点 |
|---|---|---|---|---|
| 1 | https://gvisor.dev/docs/architecture_guide/intro/ | 200 | [C] | Sentry/Gofer/双内核/不保护范围 |
| 2 | https://gvisor.dev/docs/architecture_guide/platforms/ | 200 | [C] | systrap/KVM/ptrace 弃 |
| 3 | https://gvisor.dev/docs/architecture_guide/performance/ | 200 | [C] | 方法学+structural/implementation |
| 4 | https://gvisor.dev/performance/syscall.csv | 200 | [C] | 1939/38219/763 ns |
| 5 | https://gvisor.dev/performance/startup.csv | 200 | [C] | Docker 端到端 startup |
| 6 | https://gvisor.dev/performance/density.csv | 200 | [C] | Sentry ~19.6MB 固定 |
| 7 | https://gvisor.dev/docs/architecture_guide/security/ | 200 | [C] | 三类 host 操作/defense-in-depth |
| 8 | https://gvisor.dev/blog/2023/04/28/systrap-release/ | 200 | [C] | getpid 239/15400/2376/1017 ns + workloads |
| 9 | https://gvisor.dev/docs/user_guide/gpu/ | 200 | [C] | nvproxy/CDI/DMA 不校验 |
| 10 | https://gvisor.dev/docs/user_guide/checkpoint_restore/ | 200 | [C] | cuda-checkpoint/arm64 限/app-driven |
| 11 | https://github.com/google/gvisor/releases/tag/release-20261123.2 | 200 | 教学参照 | 版本锚 |
| 12 | https://github.com/google/gvisor/blob/master/pkg/sentry/platform/systrap/README.md | 200 | 教学参照 | systrap 机制 |
| 13 | https://katacontainers.io/ | 200 | [C] | 定位/2017-12/OpenInfra |
| 14 | https://github.com/kata-containers/kata-containers/releases/tag/4.4.0 | 200 | 教学参照 | 版本锚 |
| 15 | https://github.com/kata-containers/kata-containers/blob/main/docs/design/architecture/README.md | 200 | [C] | shimv2/agent/CRI annotation 表 |
| 16 | https://github.com/kata-containers/kata-containers/blob/main/docs/design/virtualization.md | 200 | [C] | VM-per-pod/CRI 映射 |
| 17 | https://github.com/kata-containers/kata-containers/blob/main/docs/hypervisors.md | 200 | [C] | GPU/TDX/SEV 仅 QEMU |
| 18 | https://www.usenix.org/conference/nsdi20/presentation/agache | 200 | [A] | 标题/作者/venue/BibTeX discrepancy |
| 19 | https://www.usenix.org/system/files/nsdi20-paper-agache.pdf | 200 | [A] | pp419-434 全数值逐字 |
| 20 | https://firecracker-microvm.github.io/ | 200 | [C] | <125ms/<5MiB/150/s/5 devices/Lambda MicroVMs |
| 21 | https://github.com/firecracker-microvm/firecracker/releases/tag/v1.18.0 | 200 | 教学参照 | 版本锚 |
| 22 | https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md | 200 | [C] | CI-enforced 8CPU ms/5MiB/125ms/95%/IO |
| 23 | https://github.com/firecracker-microvm/firecracker/blob/main/docs/design.md | 200 | [C] | 5/core/s/egress 外置/线程模型 |
| 24 | https://github.com/firecracker-microvm/firecracker/blob/main/docs/jailer.md | 200 | [C] | 操作序列/cgroup v1 默认/2x-10x |
| 25 | https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md | 200 | [C] | CoW/唯一性/VMGenID/Resume 兼容 |
| 26 | https://github.com/firecracker-microvm/firecracker/blob/main/README.md | 200 | [C] | Nitro Sandbox/hotplug/tested platforms |
| 27 | https://github.com/kubernetes-sigs/agent-sandbox/releases/tag/v1.0.12 | 200 | 教学参照 | 版本锚 |
| 28 | https://github.com/kubernetes-sigs/agent-sandbox/blob/main/README.md | 200 | [C] | Scope note/CRD/extensions/SDK |
| 29 | https://github.com/kubernetes-sigs/agent-sandbox/blob/main/docs/performance-tuning.md | 200 | [C] | 300/s、70-85/s、92/182/376ms |
| 30 | https://github.com/kubernetes-sigs/agent-sandbox/blob/main/docs/security/threat_model.md | 200 | [C] | NetworkPolicy/automount/SSRF/label |
| 31 | https://agent-sandbox.sigs.k8s.io/ | 200 | [C] | quickstart warmpool SDK |
| 32 | https://kubernetes.io/blog/2026/03/20/running-agents-on-kubernetes-with-agent-sandbox/ | 200 | [C] | SIG Apps/~1s pod overhead/作者日期 |
| 33 | https://github.com/e2b-dev/E2B/releases/tag/e2b%402.66.0 | 200 | 教学参照 | SDK 版本锚 |
| 34 | https://github.com/e2b-dev/runtime/blob/main/README.md（e2b-dev/infra 301→） | 200 | [C] | snapshot-resume/userfaultfd/nftables/fork/Embed |
| 35 | https://github.com/e2b-dev/runtime/blob/main/docs/ARCHITECTURE.md | 200 | [C] | 控制/数据面分离/服务表 |
| 36 | https://docs.e2b.dev/sandbox/persistence.md | 200 | [C] | paused 无限期/memory 保留 |
| 37 | https://docs.e2b.dev/sandbox.md | 200 | [C] | 1h/24h continuous |
| 38 | https://docs.e2b.dev/billing.md | 200 | [C] | 2vCPU/512MiB 默认/并发限额 |
| 39 | https://kubernetes.io/docs/concepts/security/pod-security-standards/ | 200 | [C] | 三 profile/restricted/sandboxed FAQ |
| 40 | https://kubernetes.io/docs/concepts/security/pod-security-admission/ | 200 | [C] | enforce/audit/warn label |
| 41 | https://kubernetes.io/docs/concepts/containers/runtime-class/ | 200 | [C] | handler/scheduling/overhead 1.24 |
| 42 | https://kubernetes.io/docs/tutorials/security/seccomp/ | 200 | [C] | privileged=Unconfined/RuntimeDefault |
| 43 | https://man7.org/linux/man-pages/man7/namespaces.7.html | 200 | [C] | 8 namespace+版本 |
| 44 | https://man7.org/linux/man-pages/man7/capabilities.7.html | 200 | [C] | CAP_SYS_ADMIN overloaded |
| 45 | https://man7.org/linux/man-pages/man2/seccomp.2.html | 200 | [C] | RET_* actions |
| 46 | https://docs.kernel.org/admin-guide/cgroup-v2.html | 200 | [C] | controllers/cpu.max/no internal process |
| 47 | https://verl.readthedocs.io/en/latest/examples/sandbox_fusion_example.html | 200 | [C] | 10-30% reward stage/配置键 |
| 48 | https://verl.readthedocs.io/en/latest/sglang_multiturn/sandbox_fusion.html | 200 | [C] | multi-turn tool 集成 |
| 49 | https://github.com/bytedance/SandboxFusion/blob/main/README.md | 200 | 教学参照 | 语言/FullStack Bench 2412.00535 |
| 50 | https://bytedance.github.io/SandboxFusion/ | 200 | [C] | privileged container isolation 句 |
| 51 | https://bytedance.github.io/SandboxFusion/docs/docs/get-started/ | 200 | [C] | 两功能/语言表 |
| 52 | https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/code-interpreter | 200 | [C] | sandboxed execution environment/1h/30min |
| 53 | https://openai.com/index/new-tools-for-building-agents/ | 200 | [C] | Responses API tools/Assistants sunset |
| 54 | https://www.daytona.io/docs/en/isolation | 200 | [C] | 三边界/classes/GPU exclusive |
| 55 | https://www.daytona.io/docs/en/warm-pools | 200 | [C] | 五条件匹配/replenish |
| 56 | https://github.com/daytonaio/daytona/releases/tag/v0.190.0 | 200 | 教学参照 | 版本锚 |
| 57 | https://modal.com/docs/guide/sandbox | 200 | [C] | gvisor/vm runtime/GPU 仅 gvisor |
| 58 | https://developers.cloudflare.com/sandbox/ | 200 | [C] | Containers+Dynamic Workers |
| 59 | https://developers.cloudflare.com/sandbox/concepts/security/ | 200 | [C] | smallest unit of trust/enableInternet false |
| 60 | https://blog.cloudflare.com/faster-agent-sandboxes | 200 | [C] | 648ms(ComputeSDK 转引)/snapshots beta |
| 61 | https://docs.docker.com/ai/sandboxes/security/ | 200 | [C] | microVM 五层/deny-by-default |
| 62 | https://github.com/volcengine/verl/releases/tag/v0.9.1 | 200 | 教学参照 | 版本锚（旧名；301→verl-project/verl） |
| 63 | https://github.com/kata-containers/kata-containers/blob/main/docs/how-to/containerd-kata.md | 200 | [C] | RuntimeClass 1.12 alpha/containerd 1.2.0/untrusted annotation 弃/shimv2 1-per-Pod |
| 64 | https://github.com/verl-project/verl | 200 | 教学参照 | org 迁移终态（volcengine/verl 301→） |
| 65 | https://github.com/kubernetes-sigs/agent-sandbox/blob/main/roadmap.md | 200 | [C] | 2026 roadmap/Auto Suspend-Resume Planned |
| 66 | https://github.com/bytedance/SandboxFusion/tree/main/sandbox/runners | 200 | 教学参照 | isolation.py 存在定位 |
| 67 | https://github.com/bytedance/SandboxFusion/blob/main/sandbox/runners/isolation.py | 200 | 教学参照 | overlayfs/cgroup v1/netns 机制 |
| 68 | https://github.com/bytedance/SandboxFusion/blob/main/sandbox/runners/base.py | 200 | 教学参照 | 'lite' 组合 cgexec+unshare+ip netns+chroot |
| 69 | https://github.com/bytedance/SandboxFusion/blob/main/sandbox/configs/run_config.py | 200 | 教学参照 | none/lite 模式 + <100ms overhead 逐字 |

注：版本锚行（11/14/21/27/33/56/62）= releases.atom entry + tag 页直接 curl 200 双通道；HEAD SHA 行见 §0（commits.atom 通道，URL 形如 `https://github.com/<repo>/commits/<branch>.atom`）。

**不可达（待复核，不入上表）**：developers.openai.com/api/docs/guides/tools-code-interpreter；developers.openai.com/api/docs/guides/agents-api/environments/openai-hosted；opensource.googleblog.com/2025/11/unleashing-autonomous-ai-agents-...；learn.chatgpt.com/docs/agent-approvals-security；docs.docker.com/ai/sandboxes/security/isolation/。（github.com/volcengine/verl 重定向与 SandboxFusion runners/isolation.py 已于会话内恢复后核实销项，见 §10-5/6。）
