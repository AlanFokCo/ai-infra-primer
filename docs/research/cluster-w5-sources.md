# cluster W5 research pass — P9/P10 证据记录（2026-11-30）

任务：cluster 维度 W5（P9 Agent Sandbox 9.1-9.3，9.1【重】 + P10 生产合流 10.1-10.3，共 6 章）research pass。汇设计期 r6（沙箱）+ r4（RL 数据管线/reward/SandboxFusion，9.3 范围）报告关键锚点 + W5 补核销 P9/P10 章级 ⟨verify⟩（指定项：gVisor systrap 默认 ptrace 弃/Sentry never passes through syscall/getpid 239-15400ns 开销/Sentry~19.6MB/nvproxy 无 DMA 校验/GPU ckpt arm64 不支持、Kata 4.4.0 VM-per-pod CRI annotation/GPU/TDX/SEV-SNP 仅 QEMU、Firecracker v1.18.0 NSDI'20 8 作者 pp419-434 数值三口径 + SPECIFICATION.md CI-enforced + jailer seccomp 24 syscalls+30 ioctls 22 KVM + 快照多次 resume=insecure/VMGenID 只 reseed 内核 PRNG + egress 责任外置 host、**Firecracker snapshot restore 延迟数字 W5 补核**、agent-sandbox v1.0.12 orchestrator 非隔离/SandboxWarmPool/Auto Suspend Resume roadmap、E2B userfaultfd/CoW/nftables/fork≤100、SandboxFusion lite 无 seccomp <100ms + verl reward 降 10-30%、Slurm docs 26.11、PSS 三 profile/PSA/RuntimeClass overhead stable 1.24）。

- 主来源：`docs/research/cluster-design-r6-sandbox.md`（427 行）+ `cluster-design-r4-rl-cluster.md`（634 行，§2.7/§5.4/§6.2/§8.3 为 9.3 范围），均 2026-11-29 一手核实。spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 P9/P10 大纲 + §4.1 证据分级 + §6.3 W5 抽查（9.2 warm pool Little's law/快照恢复/并发密度 + 9.3 reward 吞吐）+ 附录 verified 锚点汇总 + D 路审查记录（D-S2-2 W5 抽查补、9.1 systrap 注、warm pool break-even 归 9.2）。
- **W5 补核日期统一 2026-11-30**：指定项全部 fresh 一手重核（GitHub API releases/latest ×6 + commits/main ×1 + commits.atom HEAD ×5 + contents API 源码逐字 ×13 + 官方 docs/blog curl 24 页 200 + USENIX landing + PDF pdftotext 逐字 + arXiv export API 1 篇 + gVisor blog path-only SVG ×4 qlmanage rasterize 视觉读值），不凭记忆、不只看报告转述。r6/r4 同日已核的非指定项（机制细节/landscape）明确标注「采信 r6/r4」。
- **Ruling（ledger 2026-11-30）**：W5 T1 research **先于 writer commit**；writer 阶段（T2-T4 并行）**不改 `cluster/references.md`**（避 race）；P9/P10 全部既有锚点已在 W0 种入（§4 清单），**新锚与修正 flag 列表留 closeout 回写（T6）**。task-1-brief 行文「flag T7」与 ledger ruling/plan Task 6（closeout refs 回写 + T1 新锚）不一致，**以 ledger ruling T6 为准**（W4 同型歧义先例：brief 口径 T7 / plan closeout T6，controller 裁定）。
- **W0/r6 残留延迟项本波清偿**（`cluster-w0-sources.md` §4 + r6 §10）：① Firecracker snapshot restore 延迟数字（§2.4，FC 本体无数字披露 + AWS SnapStart/E2B Vera 两官方条件数字）；② SandboxFusion 关联论文 FullStack Bench arXiv 2412.00535 独立核实（§2.7，v6 标题/作者/日期逐字）；③ Kata guest assets 默认 kernel/image 版本（§2.2，versions.yaml@main）。三项全部 W5 核实关闭。
- 产出：本文件（唯一）。未派 subagent；未改任何已有文件；未 git commit --amend。

## 1. r6/r4 关键锚点汇总（W5 范围）

### 1.1 repo@version（W5 当日 GitHub API releases/latest + commits.atom 重核）

| repo | tag | release 发布 | HEAD（W5 复核） | 备注 |
| --- | --- | --- | --- | --- |
| gvisor/gvisor | **release-20261123.2** | 2026-11-28T23:22:15Z | **d6bc91f79b8f**（master，2026-11-29，与 r6 一致无漂） | 日期式版本 release-YYYYMMDD.N；**org 漂 google→gvisor**（atom 自链）；CNCF sandbox 级；prerelease=False |
| kata-containers/kata-containers | **4.4.0** | 2026-11-17T22:03:51Z | **712ea6f26a32**（main，2026-11-27，无漂） | **4.x 系列勿凭记忆写 3.x**；OpenInfra Foundation；prerelease=False |
| firecracker-microvm/firecracker | **v1.18.0** | 2026-11-09T14:08:01Z | **e9783a0434ca**（main，2026-11-27，无漂） | Nitro Sandbox（README）；prerelease=False |
| kubernetes-sigs/agent-sandbox | **v1.0.12** | 2026-11-20T19:59:57Z | **bc731ac9751b**（main，2026-11-28，无漂） | **API agents.x-k8s.io/v1beta1**（controller 1.0.x / API v1beta1）；SIG Apps；prerelease=False |
| e2b-dev/E2B（SDK） | **e2b@2.66.0** | 2026-11-26T16:28:24Z | — | per-package conventional-commit releases（无单一 repo tag）；同批 @e2b/python-sdk@2.66.0 / cli@2.26.0 |
| e2b-dev/runtime（infra 更名） | 无单一 tag | — | **3706b2d95827**（main，2026-11-29T18:24Z，**W5 漂自 r6 75d4fae5065c**） | README 关键句在新 HEAD 重核无实质漂（§2.6）；Go 实现 |
| verl-project/verl | **v0.9.1** | 2026-09-20T07:24:43Z | —（W2 已 pin 1876b06d / HEAD 22a8903） | 9.3 sandbox_fusion 客户端在树内；org 漂 volcengine→verl-project |
| bytedance/SandboxFusion | **无 tag** | — | **469de0845cb7**（main，2026-07-14，与 r4/r6/W2 一致无漂） | lite 隔离；verl 树内官方客户端 |

### 1.2 官方 docs URL + HTTP（W5 curl 当日重核，全 200）

| URL | code | 用途 |
| --- | --- | --- |
| https://gvisor.dev/docs/architecture_guide/intro/ | 200 | Sentry「never passes through any system call to the host」逐字（§2.1） |
| https://gvisor.dev/docs/architecture_guide/platforms/ | 200 | systrap mid-2023 默认 + ptrace 弃逐字（§2.1） |
| https://gvisor.dev/docs/architecture_guide/performance/ | 200 | 方法学 n1-standard-4/Debian 9/4.19 + **ptrace 时代 caveat 逐字**（§2.1） |
| https://gvisor.dev/docs/architecture_guide/security/ | 200 | sandbox 对 host 三类操作（Gofer socket/最小 syscall 子集/virtual ethernet）（§2.1） |
| https://gvisor.dev/performance/syscall.csv | 200 | runc 1939 / runsc 38219 / runsc-kvm 763 ns（§2.1） |
| https://gvisor.dev/performance/density.csv | 200 | empty runc 4092149.76 / runsc 23695032.32 bytes → Sentry ≈19.6MB（§2.1） |
| https://gvisor.dev/performance/startup.csv | 200 | Docker 端到端 startup（r6 采信，W5 可达性复核） |
| https://gvisor.dev/blog/2023/04/28/systrap-release/ | 200 | getpid 四值 + workloads 四组（SVG rasterize 读值，§2.1） |
| https://gvisor.dev/docs/user_guide/gpu/ | 200 | nvproxy 无 DMA 校验 + driver 漏洞缓解弱逐字（§2.1） |
| https://gvisor.dev/docs/user_guide/checkpoint_restore/ | 200 | GPU ckpt arm64 不支持逐字 + application-driven（§2.1） |
| https://katacontainers.io/ | 200 | 定位/OpenInfra（r6 采信，W5 未重拉首页；repo docs 重核见下） |
| https://github.com/kata-containers/kata-containers/blob/main/docs/hypervisors.md | 200 | **GPU/TDX/SEV-SNP 仅 QEMU** 逐字 + 五行矩阵（§2.2） |
| https://github.com/kata-containers/kata-containers/blob/main/docs/design/virtualization.md | 200 | VM-per-pod 逐字 L5（§2.2） |
| https://github.com/kata-containers/kata-containers/blob/main/docs/design/architecture/README.md | 200 | CRI annotation L400-402 + shimv2 2N+1（§2.2） |
| https://github.com/kata-containers/kata-containers/blob/main/versions.yaml | 200 | **guest kernel v6.18.62 / rootfs Ubuntu resolute 26.04**（§2.2，W0 残留销项） |
| https://www.usenix.org/conference/nsdi20/presentation/agache | 200 | 标题/可见 Authors 8 人/pp419-434；**citation_author meta 7 人漏 Florescu**（§2.3） |
| https://www.usenix.org/system/files/nsdi20-paper-agache.pdf | 200 | pdftotext 全数值逐字（§2.3） |
| https://firecracker-microvm.github.io/ | 200 | <125ms/150/s/<5MiB/5 devices + Lambda MicroVMs near-instant（定性）（§2.3/§2.4） |
| https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md | 200 | CI-enforced 8 CPU ms/<=5MiB/<=125ms/>95%（§2.3） |
| https://github.com/firecracker-microvm/firecracker/blob/main/docs/design.md | 200 | 5/core/s（180/s 例）L27-28 + egress 不过滤 L100（§2.3） |
| https://github.com/firecracker-microvm/firecracker/blob/main/docs/jailer.md | 200 | jail 创建延迟 2x/10x mount points L311-312（§2.3） |
| https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md | 200 | CoW/very fast/insecure/VMGenID/resume 兼容表；**无 restore 延迟数字**（§2.3/§2.4） |
| https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/random-for-clones.md | 200 | VMGenID Linux 5.18 ACPI/6.10 DT reseed CSPRNG L104-116（§2.3） |
| https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/handling-page-faults-on-snapshot-resume.md | 200 | userfaultfd 权限机制；**无延迟数字**（§2.4） |
| https://docs.aws.amazon.com/lambda/latest/dg/snapstart.html | 200 | **SnapStart sub-second（optimal）+ FC snapshot 逐字**（§2.4，新锚 F-1） |
| https://docs.aws.amazon.com/lambda/latest/dg/snapstart-best-practices.html | 200 | 无额外数字（§2.4 排查记录） |
| https://aws.amazon.com/lambda/lambda-microvms/ | 200 | Lambda MicroVMs near-instant launch/resume + 8h state（定性，§2.4） |
| https://e2b.dev/resources/nvidia-vera-brings-faster-compute-to-e2b-sandboxes | 200 | **warm sandbox start 50ms + 1,400-1,550 loaded/server**（§2.4，新锚 F-2） |
| https://github.com/kubernetes-sigs/agent-sandbox/blob/main/README.md | 200 | Scope orchestrator 逐字 L20 + 四 CRD + v1beta1 L211 + K8S 1.25+ L89（§2.5） |
| https://github.com/kubernetes-sigs/agent-sandbox/blob/main/docs/performance-tuning.md | 200 | burst ~300/s p90≤200ms L42 / sustained ~70-85/s/pool L43 / cold 42-50s L102 / 92/182/376ms L173（§2.5） |
| https://github.com/kubernetes-sigs/agent-sandbox/blob/main/roadmap.md | 200 | **Auto Suspend/Resume = Planned** L17-18（§2.5） |
| https://github.com/kubernetes-sigs/agent-sandbox/blob/main/docs/security/threat_model.md | 200 | Managed NetworkPolicy RFC1918/metadata L65 + automount false L66 + AllowAll caveat L75（§2.5） |
| https://github.com/e2b-dev/runtime/blob/main/README.md | 200 | resumed snapshot/userfaultfd/CoW/nftables/fork≤100 @3706b2d9（§2.6） |
| https://docs.e2b.dev/sandbox/persistence.md | 200 | paused indefinitely + **filesystem-only snapshot mode 新增**（§2.6） |
| https://github.com/bytedance/SandboxFusion/blob/main/sandbox/configs/run_config.py | 200 | L75/76/78 none/lite + <100ms overhead（§2.7） |
| https://verl.readthedocs.io/en/latest/examples/sandbox_fusion_example.html | 200 | reward stage 降 10-30% L127 + max_concurrent=256/memory_limit_mb=1024 L141-142（§2.7） |
| https://export.arxiv.org/api/query?id_list=2412.00535 | 200 | FullStack Bench v6 标题/作者/日期（§2.7，W0 残留销项） |
| https://kubernetes.io/docs/concepts/security/pod-security-standards/ | 200 | 三 profile 逐字 + sandboxed Pods FAQ（§2.8） |
| https://kubernetes.io/docs/concepts/security/pod-security-admission/ | 200 | enforce/audit/warn 三 mode 逐字（§2.8） |
| https://kubernetes.io/docs/concepts/containers/runtime-class/ | 200 | stable 1.20 / scheduling beta 1.16 / **overhead stable 1.24**（§2.8） |
| https://kubernetes.io/docs/tutorials/security/seccomp/ | 200 | privileged=Unconfined 逐字（§2.8） |
| https://slurm.schedmd.com/documentation.html | 200 | **Version 26.11**（§2.9，销 10.3 ⟨verify⟩） |
| https://kueue.sigs.k8s.io/docs/concepts/multikueue/ | 200 | MultiKueue beta since v0.9 默认开 + manager/worker（§2.9） |
| https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html | 200 | 10.3 Ray docs 锚可达性复核（机制 W2 采信） |

r6/r4 同日已核、W5 采信的 URL（不重复拉取）：man7 namespaces.7/capabilities.7/seccomp.2、docs.kernel.org cgroup-v2、gVisor systrap README（repo）、kata how-to/containerd-kata.md、FC README（Nitro Sandbox）、agent-sandbox docs 站/k8s blog 2026-03-20、e2b docs sandbox.md/billing.md、SandboxFusion runners/isolation.py+base.py（W2 已核 L162-171）、verl sglang_multiturn/sandbox_fusion.html、Daytona/Modal/Cloudflare/Docker landscape（9.3 选型表素材，r6 §8）。

### 1.3 file:line 锚点（W5 contents API fresh 核，repo@HEAD pin）

| repo@HEAD | 文件 | 行 | 内容 |
| --- | --- | --- | --- |
| kata-containers@712ea6f26a32 | docs/design/architecture/README.md | **L400-402** | CRI-O 必加 `io.kubernetes.cri-o.ContainerType` annotation，`sandbox` → 建新 VM / `container` → 进既有 pod VM（r6 表逐字重核）；L65 shimv2 single instance、L85 one shim per Pod 而非 2N+1 |
| kata-containers@712ea6f26a32 | docs/design/virtualization.md | **L5** | 「In Kubernetes, the sandbox is implemented at the pod level using VMs.」逐字 |
| kata-containers@712ea6f26a32 | docs/hypervisors.md | **L19/L49** | 五行矩阵（Cloud Hypervisor/Firecracker/QEMU/Dragonball/StratoVirt × GPU/TDX/SEV-SNP）；「QEMU is the best supported hypervisor for NVIDIA-based GPUs and for confidential computing use-cases (such as Intel TDX and AMD SEV-SNP)... kata-qemu-nvidia-gpu-*」逐字 |
| kata-containers@712ea6f26a32 | versions.yaml | **L211-214/L110-170** | guest kernel `v6.18.62`（cdn.kernel.org v6.x）；guest rootfs image ubuntu `resolute`（26.04 LTS）全架构含 nvidia-gpu/nvidia-gpu-confidential 变体，substrate debian trixie-slim（**W5 新 pin，r6 开放项 12 销项**；@main 移动靶，引用须带 HEAD） |
| firecracker@e9783a0434ca | SPECIFICATION.md | **L5/L14/L28/L37/L44** | CI-enforced（每 PR/main merge）；VMM 启动 within `8 CPU ms`；VMM threads 内存 `<= 5 MiB`；InstanceStart→guest /sbin/init `<= 125 ms`；compute-only guest CPU `> 95%` bare-metal |
| firecracker@e9783a0434ca | docs/design.md | **L27-28/L100** | 「steady mutation rate of 5 microVMs per host core per second (e.g., one can create 180 microVMs per second on a host...)」；「Firecracker does not perform any network traffic filtering. All egress traffic...」逐字 |
| firecracker@e9783a0434ca | docs/jailer.md | **L306-312** | jail 创建延迟随 mount points：10 jails 并行 0 mount **2x** / 500 mount **10x** |
| firecracker@e9783a0434ca | docs/snapshotting/snapshot-support.md | **L85-92/L128/L150-154/L611-616/L748-756/L760-775** | MAP_PRIVATE + CoW anonymous on-demand；「very fast snapshot loading times」但 memory file 须留存全生命周期；**cgroup v1 high snapshot restoration latency 强烈建议 v2**；「Resuming from a snapshot is optimized for speed」；多次 resume「more than once insecure」逐字；VMGenID 16-byte 更新+中断注入（早 boot 快照可能 crash，建议 boot 完成后快照）；resume 须同 hw/sw + {m5n,m6i,m6a} 5.10→6.1 单向兼容表 |
| firecracker@e9783a0434ca | docs/snapshotting/random-for-clones.md | **L104-116** | VMGenID Linux **>=5.18 ACPI / >=6.10 DeviceTree**；guest 内核以 VMGenID 值 reseed CSPRNG（elixir v5.18.19 vmgenid.c/random.c 链接）；**应用层熵池/unique identifiers/tokens 仍复制** |
| kubernetes-sigs/agent-sandbox@bc731ac9751b | README.md | **L17/L20/L38-40/L89/L211** | SIG Apps；Scope「sandbox orchestrator... delegates low-level container isolation... via RuntimeClass」逐字；SandboxTemplate/SandboxClaim/SandboxWarmPool 三 extension CRD；K8S 1.25+（1.25-1.28 须 CustomResourceValidationExpressions gate）；quickstart `apiVersion: agents.x-k8s.io/v1beta1` |
| kubernetes-sigs/agent-sandbox@bc731ac9751b | docs/performance-tuning.md | **L42/L43/L102/L173** | burst ~300 claims/s p90≤200ms（3,600 claims/12s into 3,700-replica pool）；sustained ~70-85 sandboxes/s/pool（per-pool workqueue 串行 + expectations gate + kube-scheduler --kube-api-qps=50）；cold-start ~42-50s p50（GKE 1.36.2，L100-102）；sustained-tuned warm p50 92ms/p90 182ms/p99 376ms（kops 1.35.6，L96/L168/L173）；warm/cold 跨环境比值仅量级示意 |
| kubernetes-sigs/agent-sandbox@bc731ac9751b | roadmap.md | **L17-18** | 「Auto Suspend/Resume 📅 Planned — Automatically suspend inactive sandboxes and resume them upon traffic or API invocation」（**非已实现**） |
| kubernetes-sigs/agent-sandbox@bc731ac9751b | docs/security/threat_model.md | **L65/L66/L75** | Managed NetworkPolicy default：ingress 仅 Router、egress 仅 public Internet（禁 RFC1918 + cloud metadata）；automountServiceAccountToken 默认 false（bare Sandbox 须 admission）；Router SSRF IP-class check 是默认 AllowAll 下唯一防线 |
| e2b-dev/runtime@3706b2d95827 | README.md | **L39/L45/L47** | 「A sandbox is a resumed snapshot」+ userfaultfd lazy pages + CoW rootfs overlay；**「Fresh creates, resumes after a pause, and forks all take the same path」（新 HEAD 增句）**；per-sandbox nftables egress + SNI/Host allow/deny；fork up to a hundred per request |
| bytedance/SandboxFusion@469de0845cb7 | sandbox/configs/run_config.py | **L75/L76/L78** | 「none: no isolation...」/「lite: handcrafted overlayfs + chroot + cgroups isolation, fast (< 100 ms overhead)」/ `isolation: Literal['none', 'lite']`（与 W2 L75-78 一致） |

r6/r4 已核 file:line（采信，同 HEAD 无漂）：SandboxFusion runners/base.py L162-171（cgexec + unshare --pid --fork --mount-proc + ip netns exec + chroot，默认 mem 4G/cpu 1）+ isolation.py（overlayfs lowerdir=/ + cgroup v1 + netns 172.16-172.31 池，**无 nsjail/seccomp 全文零命中**）；verl utils/reward_score/sandbox_fusion/utils.py call_sandbox_api（DEFAULT_TIMEOUT=10 + Semaphore 并发闸）。

## 2. W5 补核销项（逐题）

### 2.1 gVisor 开销数字（销 9.1 ⟨verify 开销数字⟩）

- **版本/状态**：release-20261123.2（API 200，published 2026-11-28）；gvisor/gvisor org（google 重定向）；CNCF **sandbox** 级（r6 footer 逐字采信）。
- **systrap 默认/ptrace 弃**（platforms 页 fresh 逐字）："systrap replaced ptrace as the default gVisor platform in mid-2023. While ptrace continues to exist in the codebase, it is no longer supported and is expected to eventually be removed entirely." ptrace 用 PTRACE_SYSEMU、context switch 开销高；systrap = seccomp SECCOMP_RET_TRAP → SIGSYS → 共享内存 sysmsg（repo README，r6 采信）。
- **Sentry 边界**（intro fresh 逐字）："gVisor never passes through any system call to the host. Therefore, if a kernel feature isn't reimplemented in gVisor, then the sandboxed workload cannot use it."；security 页三类 host 操作（Gofer connected socket / 最小 host syscall 子集 / virtual ethernet 收发包）fresh 复核。
- **开销双通道（禁跨表混算）**：
  - perf guide CSV fresh：syscall runc **1939** / runsc(ptrace) **38219** / runsc-kvm **763** ns；density empty runc 4092149.76 / runsc 23695032.32 bytes → **Sentry 固定开销 ≈19.6MB ≈18.7MiB**（差 19602882.56 bytes）。方法学 fresh 逐字："Except where specified, all tests below are conducted with the ptrace platform."（n1-standard-4 broadwell/Debian 9/4.19）——**ptrace 时代数据 caveat 必带**；"there is no runtime cost imposed for CPU operations"（CPU-bound 开销小官方依据）。
  - systrap blog（2023-04-28，n2-standard-4/debian-11）四 SVG path-only → W5 重新 rasterize 视觉读值：**native 239 / ptrace 15,400 / systrap 2,376 / systrap-opt 1,017 ns**；workloads（ms，native/ptrace/systrap）：Build ABSL 21,744/49,316/33,277；ffmpeg 74,331/82,084/78,970；Tensorflow 86,056/110,461/100,233；Redis SET 250,000x5 17,250/58,750/24,750。与 r6 读值全一致。
  - 教学账：native→ptrace ≈64×、native→systrap-opt ≈4.3×（同表内比值）；syscall-heavy 开销大、CPU-bound 小。
- **nvproxy**（gpu 页 fresh 逐字）："There is no validation of things like DMA buffers. The only checks are done in seccomp-bpf rules to ensure ioctl(2) calls are made on supported and allowlisted ioctls."；"gVisor is much less effective at mitigating vulnerabilities within the NVIDIA GPU drivers themselves, because gVisor passes through calls to be handled by the kernel module."；ioctl allowlist 按 driver 版本对齐；KVM platform cudaMallocManaged flaky（r6 采信）。
- **GPU ckpt**（checkpoint_restore 页 fresh 逐字）："GPU checkpoint/restore is not supported on the arm64 architecture due to lack of support in cuda-checkpoint."；application-driven checkpoint（/proc/gvisor/checkpoint，warmup 后自定快照点 = warm pool 快照点官方依据）。
- **销项结论**：9.1 ⟨verify 开销数字⟩ **销**。引用纪律：两平台两表禁混算；ptrace 时代 caveat；systrap 现状用 blog 表。

### 2.2 Kata 4.4.0（9.1 机制锚 + W0/r6 残留 guest assets 销项）

- **版本**：4.4.0（API 200，2026-11-17）；HEAD 712ea6f26a32 无漂。
- **VM-per-pod**：virtualization.md L5 逐字 fresh；CRI annotation 判定（architecture README L400-402）fresh：`io.kubernetes.cri-o.ContainerType=sandbox` 建新 VM、`=container` 进既有 pod VM；shimv2 one shim per Pod（此前 2N+1）fresh L65/L85。双层隔离（guest kernel 内仍 namespace/cgroup，VM 是第二层）r6 采信。
- **hypervisor 矩阵**：hypervisors.md L19 表 + L49 逐字 fresh——**GPU/Intel TDX/AMD SEV-SNP 仅 QEMU**（kata-qemu-nvidia-gpu-*）；Cloud Hypervisor/Firecracker/Dragonball/StratoVirt 均无 GPU/TDX/SEV-SNP。cluster↔gpu seam：Kata GPU passthrough 仅 QEMU 路线；MIG/vGPU 硬件机制指针 gpu 11.1 不展开。
- **guest assets（W5 新 pin，r6 开放项 12 / W0 残留销项）**：versions.yaml@main（HEAD 712ea6f26a32）L211-214 guest kernel **v6.18.62**；L110-170 rootfs image **ubuntu resolute（26.04 LTS）** 全架构（含 nvidia-gpu / nvidia-gpu-confidential 变体），substrate debian trixie-slim。**@main 移动靶**：引用须带 HEAD/核实日期；release 4.4.0 自带 assets 版本可能异于 main（未核 release tarball 内 versions.yaml，若章节需 4.4.0 pin 值留 T6 条件补）。
- RuntimeClass since K8S 1.12 alpha / containerd v1.2.0 / 旧 untrusted-workload annotation deprecated（how-to/containerd-kata.md，r6 采信）。

### 2.3 Firecracker 三口径 + SPECIFICATION + jailer + 快照安全（销 9.1 ⟨verify 启动/内存数字⟩）

- **paper 逐字（W5 pdftotext fresh）**：标题 "Firecracker: Lightweight Virtualization for Serverless Applications"；PDF 作者栏 **8 人全 AWS：Alexandru Agache, Marc Brooker, Andreea Florescu, Alexandra Iordache, Anthony Liguori, Rolf Neugebauer, Phil Piwonka, and Diana-Maria Popa**；NSDI '20（17th USENIX NSDI，2020-02-25–27 Santa Clara）pp **419–434**，ISBN 978-1-939133-13-7。
  - **Discrepancy 扩展（W5 新发现）**：USENIX landing 可见 "Authors:" 行 8 人（含 Florescu），但 **citation_author meta 仅 7 人（漏 Andreea Florescu）**——与 r6 发现的 BibTeX author 漏人同源；**以 PDF 作者栏为准**，引用 BibTeX/meta 须补。
  - §1（p.420）："memory overhead of **less than 5MB** per container, boots to application code in **less than 125ms**, and allows creation of **up to 150 MicroVMs per second per host**"（minimal Linux guest kernel 口径）。
  - §3.4.1（p.424）：jailer seccomp-bpf "whitelists **24 syscalls**, each with additional argument filtering, and **30 ioctls (of which 22 are required by KVM ioctl-based API)**"。
  - §4.1.2（p.426）：warm pool Little's law "the pool size is the product of creation rate and creation latency... at 125ms creation time, **one pooled MicroVM is required for every 8 creations per second**"（9.2 推导脊柱）。
  - §5.2（p.429）：VMM 进程内存 **FC ~3MB / Cloud Hypervisor ~13MB / QEMU ~131MB**（pmap 口径）；§5.4（p.430）production kernel+userland "**as little as 150ms**"、oversubscription 测试 >20x/生产 10x。
  - **paper 无 snapshot/restore 章节**——快照锚只能引 repo docs，不得挂 paper（r6 裁定重申）。
- **三口径分离（教学必注，W5 全通道 fresh 互证）**：paper §1 "<5MB per container"（整体承诺）≠ SPECIFICATION "VMM threads <=5 MiB"（VMM 侧 CI-enforced）≠ paper §5.2 "~3MB"（实测 VMM 进程）；homepage "150 microVMs/s/host"（营销上限）≠ design.md L27-28 "**5 microVMs per host core per second**（36 核例 180/s）"（per-core 稳态速率）。homepage fresh：Boot <125ms / 150/s / <5 MiB / **Only 5 emulated devices**。
- **SPECIFICATION.md CI-enforced fresh**（L5/L14/L28/L37/L44）：VMM 启动 within **8 CPU ms**（wall-clock 6-60ms 典型 12ms，r6 采信）；VMM threads 内存 **<=5 MiB**（1 vCPU+128MiB+FC-tuned kernel，workload 依赖可超）；InstanceStart→/sbin/init **<=125 ms**（serial 关、最小 kernel+rootfs）；compute-only guest CPU **>95%** bare-metal；"enforced by integration tests (that run for each PR and main branch merge)"。**125ms = minimal config / 150ms = production config**（paper §5.4）。
- **jailer**（jailer.md fresh）：chroot/pid+net ns/drop privileges/seccomp-bpf（paper 24/30 数字）；操作序列 r6 采信；**jail 创建延迟 2x（10 jails 并行 0 mount）/10x（500 mount）** L311-312 fresh → 高密度 host 设计约束；--cgroup-version 默认 1（r6 采信）。
- **快照安全/唯一性**（snapshot-support.md fresh）：MAP_PRIVATE + CoW anonymous on-demand（L85-92）；**多次 resume 同快照 = insecure**（L611-616 逐字 "we consider resuming execution from the same state more than once insecure"）；**VMGenID 16-byte 只 reseed 内核 PRNG**（random-for-clones.md L104-116：Linux >=5.18 ACPI/>=6.10 DT；应用层 unique identifiers/cached randoms/crypto tokens **仍复制**）；resume 须同 hw/sw（{m5n,m6i,m6a} host kernel 5.10→6.1 单向例外表）；diff snapshots developer preview、cgroup v1 restore 高延迟建议 v2（L128）；state file 仅 64-bit CRC、snapshot files 属 trusted 边界用户自做认证/加密（r6 采信）。
- **egress 责任外置**（design.md L100 fresh 逐字）："Firecracker does not perform any network traffic filtering. All egress traffic from a guest is therefore considered untrusted, and should be filtered at the host-level."（9.2/9.3 egress 章核心锚）。
- **销项结论**：9.1 ⟨verify 启动/内存数字⟩ **销**（paper+homepage+SPECIFICATION+design.md 四通道 fresh）。

### 2.4 Firecracker snapshot restore 延迟数字（W0 残留 W5 补核 —— 本波核心新调查）

**结论：Firecracker 本体官方 docs 无 restore 延迟数字披露（只有定性锚）；数字须引外部官方条件披露（AWS SnapStart / E2B Vera），且不得归因 FC 本体裸 resume。**

- **FC 本体定性锚（fresh）**：snapshot-support.md L90 "very fast snapshot loading times"（代价 memory file 留存全生命周期）、L150 "Resuming from a snapshot is optimized for speed"（taking snapshot 同步写页额外 CPU）、L128 cgroup v1 high restoration latency；handling-page-faults-on-snapshot-resume.md 全文仅 userfaultfd 权限机制（/dev/userfaultfd）**无数字**；homepage Lambda MicroVMs "near-instant launch and resume speeds"（定性）；aws.amazon.com/lambda/lambda-microvms/ "near-instant"/8h state/15 trillion+ 月调用（定性+规模）。
- **新锚 F-1：AWS Lambda SnapStart 官方 docs [C]**（https://docs.aws.amazon.com/lambda/latest/dg/snapstart.html，200）逐字：
  - "Lambda SnapStart can provide **as low as sub-second startup performance**, typically with no changes to your Event Function code."
  - "Lambda takes a **Firecracker MicroVM snapshot of the memory and disk state** of the initialized execution environment, encrypts the snapshot, and intelligently caches it to optimize retrieval latency."
  - "Use SnapStart to reduce this latency **from several seconds to as low as sub-second, in optimal scenarios**."（infrequently invoked 函数收益不保证）
  - 对照锚："Provisioned concurrency keeps Event Function initialized and ready to respond in **double-digit milliseconds**"（**warm 常驻路线，非 snapshot restore**，选型对照用）。
  - uniqueness warning 与 FC insecure 注同源（"If your applications depend on uniqueness of state, you must evaluate your function code..."）；网络连接状态 resume 后不保证。
  - 口径注：SnapStart 数字含 Lambda 缓存/加密/运行时层，**非 FC 裸 resume 微基准**；optimal scenarios 条件必带。snapstart-best-practices.html 复核无额外数字。
- **新锚 F-2：E2B × NVIDIA Vera 官方评估博客 [C]（开放技术博客、企业披露口径）**（https://e2b.dev/resources/nvidia-vera-brings-faster-compute-to-e2b-sandboxes，2026-11-09，Frost Li，200）逐字/逐数：
  - 前提："Our runtime has no cold start. **Every sandbox begins by resuming a snapshot**, with memory loaded only as needed"（E2B = Firecracker-based，§2.6）→ 其 start 数字即 snapshot-resume 路径数字。
  - **Warm sandbox start 50 ms**（Vera bare metal，**warm、sequential**，低负载；"These are not fleet-load latencies"）；command round trip **3.8 ms**（低负载）。
  - memory population（2 MiB hugepages、2 GiB region）：Vera **62.8 GB/s** vs AMD EPYC 9B45 **17.4 GB/s** = **3.61×**；"This measures memory population, **not complete sandbox startup**"。
  - single-thread compute：7,759 vs 5,131 events/s = 1.51×。
  - **并发密度（9.2 密度账新官方数）**：单台 dual-socket Vera（176 physical cores / 1,479 GiB RAM）mixed load（10% always busy）**1,400–1,550 loaded sandboxes**（四轮 tuned runs 区间；每 sandbox 512 MiB reservation）；all-busy **550**；@1,550 command RT **p95 255 ms**；配置梯 320（default host settings）→1,000（network tuned，1,024-device limit）→1,400–1,550（fully tuned）——**配置对比非 Vera-vs-x86 加速**。
  - 条件/限制逐字：pre-production evaluation；tests 2026-10-09–13；E2B × NVIDIA evaluation 2026-10-15 报告页码引用（p.6/9/11/14-15）；"**Some restore paths remain faster on the x86 references**"；nested virtualization 待完善；cost/power 未测；"They do not establish equivalent end-to-end agent speedups or a fleet-capacity advantage over AMD"。
- **教学用法（9.2 快照恢复时间账）**：FC 本体定性（on-demand CoW → load 快但 memory file 留存）+ SnapStart sub-second（optimal、含平台层）+ E2B 50ms warm sequential（Vera 条件）+ agent-sandbox warm adoption p50 92ms（K8S 编排层，§2.5）四层口径分离；**禁把 50ms/sub-second 写成「Firecracker snapshot restore = X ms」裸数字**；冷启动对照 FC 125ms boot（minimal）/agent-sandbox cold 42-50s（GKE 条件）。
- **销项结论**：W0 残留「snapshot restore 延迟数字留 W5」**销**（答案 = FC 无数字 + 两官方条件数字 + 四层口径表）；新锚 F-1/F-2 flag T6。

### 2.5 agent-sandbox 成熟度（销 9.2 ⟨verify 成熟度⟩）

- **版本/归属**：v1.0.12（API 200，2026-11-20）；**API v1beta1**（README L211 quickstart 逐字）；**SIG Apps**（L17 逐字）；repo created 2025-08-12 / 2025-11 KubeCon NA 公开宣布（r6 API 采信）；k8s blog 2026-03-20 "currently in development under SIG Apps"（r6 采信）→ 教学表述「controller 1.0.x / API v1beta1 / SIG Apps 发展中」。
- **orchestrator 非隔离**（README L20 fresh 逐字）："Agent Sandbox is a *sandbox orchestrator*. It delegates low-level container isolation to secure 'Sandbox Runtimes' (like gVisor or Kata Containers) by managing Pods configured to use these runtimes (via `RuntimeClass`)."
- **四 CRD**：Sandbox（single stateful pod + stable identity + persistent storage + pausing/resuming）+ SandboxTemplate / SandboxClaim / **SandboxWarmPool**（L38-40 fresh；extensions.agents.x-k8s.io CRD 全名 L176-178）；warm pool first-class。
- **安装**：K8S **1.25+**（CRD CEL validation；1.25-1.28 须 gate），1.29+ recommended（r6 采信）。
- **warm pool 两 regime（performance-tuning.md fresh）**：burst warm adoption **~300 claims/s per cluster p90≤200ms**（3,600 claims/12s into 3,700-replica pool，L42）；sustained **~70-85 sandboxes/s per SandboxWarmPool**（per-pool workqueue 串行 + expectations gate + kube-scheduler --kube-api-qps=50，L43）；**cold-start ~42-50s p50**（GKE 1.36.2 20×e2-standard-16，L100-102）；sustained-tuned **warm p50 92ms / p90 182ms / p99 376ms**（kops k8s 1.35.6，e2-standard-16 control plane，45/s Poisson、4 pools，L96/L168/L173）；**warm/cold 跨环境（kops 1.35.6 vs GKE 1.36.2），比值仅量级示意非严格同环境对比**。分片经验律 >30 claims/s 或 >500-1,000 replicas 多 pool + watch-lag 公式 refill≈min(rate,batchSize)/L（r6 采信）。**blog「about a second」pod overhead vs GKE 42-50s 条件差异必带**（r6 开放项 11 重申）。
- **roadmap（fresh）**：**Auto Suspend/Resume = Planned**（L17-18）；Smart Warmpool Selection In Progress（#491）；pause/resume 是 core 已有 lifecycle，**自动** suspend/resume 仍 roadmap——勿把 desired characteristics 当已实现。
- **threat model（fresh）**：Managed NetworkPolicy default（ingress 仅 Router / egress 仅 public Internet，**禁 RFC1918 + cloud metadata**，L65）；automountServiceAccountToken 默认 false（L66）；Router X-Sandbox-ID + SSRF IP-class check（default authorizer AllowAll caveat，L75）；系统 label 保护（r6 采信）。
- **销项结论**：9.2 ⟨verify 成熟度⟩ **销**。

### 2.6 E2B（销 9.2 ⟨verify⟩；HEAD 漂移重核）

- **repo/版本**：e2b-dev/infra 301→**e2b-dev/runtime**（r6 核实采信）；SDK **e2b@2.66.0**（API 200，2026-11-26，仍最新）；**runtime HEAD W5 漂 75d4fae5065c→3706b2d95827（2026-11-29T18:24Z）**——README 关键句在新 HEAD 重核（contents API ref=main）无实质漂。
- **架构（README@3706b2d9 fresh 逐字）**："A sandbox is a resumed snapshot."；templates 预 boot VM 存对象存储；create=restore 非 boot kernel；**userfaultfd lazy page load + CoW rootfs overlay**（L39）；**新 HEAD 增句："Fresh creates, resumes after a pause, and forks all take the same path."**；one FC microVM per sandbox + 独立 cgroup/netns + **per-sandbox nftables egress firewall + SNI/Host domain allow/deny**（L45）；**fork ≤100/request**（原 sandbox 继续运行，L47）；控制面/数据面永不混合（r6 采信）。
- **persistence（docs fresh）**：paused sandbox **indefinitely**（无 TTL 不自动删）；pause/resume 保留 memory+filesystem；**W5 新增事实：filesystem-only snapshot mode（`mode:'filesystem'` JS / `mode="filesystem"` Python；旧 keepMemory:false 形式 deprecated）+ resume-without-memory 页**（lighter snapshot，resume 时 reboot）——9.2 快照形态对照可加一行（flag T6 F-6）。
- lifecycle Hobby 1h/Pro 24h、默认 2 vCPU/512MiB、并发限额（r6 docs 采信）。
- **销项结论**：9.2 E2B ⟨verify⟩ **销**；HEAD 漂移 + 新句 + filesystem-only mode flag T6（F-5/F-6）。

### 2.7 SandboxFusion lite + FullStack Bench（9.3 锚；W0 残留销项）

- **lite 隔离（run_config.py@469de084 fresh L75/76/78）**：`isolation: Literal['none','lite']`；"lite: handcrafted overlayfs + chroot + cgroups isolation, fast (**< 100 ms overhead**)"；组合 = cgexec + unshare --pid --fork --mount-proc + ip netns exec + chroot（base.py L162-171，W2/r6 采信）；overlayfs lowerdir=/ + **cgroup v1** + netns（isolation.py，r6 采信）；**无 nsjail/seccomp**（全文零命中，r6/W2 采信）→ 弱隔离边界注：仍共享 host kernel，tier 低于 gVisor/Kata/FC；none 模式 = 信任内网显式取舍。
- **verl 量化锚（docs fresh L127/L141-142）**："reduce the **reward stage time by 10-30%**, depending on the quality of the generated code"；`reward_model.sandbox_fusion.max_concurrent=256` / `memory_limit_mb=1024`（默认 1024MB）/ url 须 /run_code 结尾；reward_manager=prime（r6 采信）。9.3 reward 吞吐账脊柱：并发沙箱数×执行时间→reward 速率（spec §6.3 W5 抽查）。
- **FullStack Bench 独立核实（W0 残留销项）**：export.arxiv.org API 200 → **arXiv 2412.00535v6**，标题 "**FullStack Bench: Evaluating LLMs as Full Stack Coders**"，published **2024-11-30T16:58:42Z**，作者 **Bytedance-Seed-Foundation-Code-Team**（团体署名 + 个人名单 Yao Cheng/Jianfeng Chen/Jie Chen/... 逐字 API）。与 SandboxFusion README cite 块 ID 一致 → **⟨verify W5⟩ 销**。等级建议：9.3 一句注 → sandboxfusion-repo 条目内补逐字核实信息即可；若深引独立条目 **[B]**（有 paper；SandboxFusion 为关联沙箱服务、paper 基准 harness 官方代码对应未独立核实，不满足 [A] paper+official code 双锚）。
- K8S executor 模式无公开文档（executor_pod_name 字段暗示，r4 开放项 8 重申：9.3 讲 K8S 承载须标不确定或改引 agent-sandbox 形态）。
- **销项结论**：9.3 SandboxFusion 锚 **销**（W2 已销 4.4 同项，W5 重核一致）；FullStack Bench W0 残留 **销**。

### 2.8 PSS/PSA/RuntimeClass/seccomp（9.1 平台账）

- **PSS 三 profile（fresh 逐字）**：Privileged "Unrestricted policy, providing the widest possible level of permissions..."；Baseline "Minimally restrictive policy which prevents known privilege escalations..."；Restricted "Heavily restricted policy, following current Pod hardening best practices."（cumulative）。Restricted 增量（drop ALL 仅 add NET_BIND_SERVICE / seccomp RuntimeDefault|Localhost / runAsNonRoot / volume 白名单）r6 采信。
- **sandboxed Pods FAQ（fresh 逐字，选型章核心）**："There is currently no API standard that controls whether a Pod is considered sandboxed or not..." / "no single recommended profile is recommended for all sandboxed workloads."
- **PSA（fresh）**：namespace label `pod-security.kubernetes.io/<MODE>: <LEVEL>`，MODE=**enforce/audit/warn** 三 mode 逐字表（enforce reject / audit annotation / warn user-facing）；`<MODE>-version` 钉版本；enforce 只作用 Pod 对象（r6 采信）。
- **RuntimeClass（fresh）**：资源 **stable since v1.20**；**Scheduling beta since v1.16**（nodeSelector admission 交集/tolerations 并集）；**Pod Overhead stable since v1.24** 逐字："Declaring overhead allows the cluster (including the scheduler) to account for it when making decisions about Pods and resources." → **开销账进调度器官方机制**：Sentry ~18.7MiB / FC VMM <=5MiB / Kata guest kernel+agent 经 overhead 字段入账（9.1 数值例脊柱）。
- **seccomp tutorial（fresh 逐字）**："It is not possible to apply a seccomp profile to a container running with privileged: true... Privileged containers always run as Unconfined."
- Linux 原语（namespaces 8 类/cgroup v2 限量/seccomp 限 syscall 面/caps 限特权类；**原语组合=减面不减内核**）man7/kernel.org r6 采信（历史内容不漂）。

### 2.9 Slurm 26.11 + MultiKueue + Ray（销 10.3 ⟨verify Slurm 官方 docs⟩）

- **Slurm（fresh）**：slurm.schedmd.com/documentation.html 200，页内 "**Version 26.11**" 字串 fresh 复核（W0 已销同项，W5 重核无漂）→ 10.3 K8S 云原生/Ray Python-native/Slurm HPC 边界对照锚 [C]。OpenRLHF/AReaL 论文官方多节点路径 = SLURM（r4 采信）。
- **MultiKueue（fresh）**：kueue.sigs.k8s.io/docs/concepts/multikueue/ 200，"**Feature state beta since Kueue v0.9**... enabled by default"；manager cluster + ≥1 worker cluster；manager quota 应≈worker 总 quota（过低 underutilized/过高 dispatch 难 admit）——10.3 多集群资源聚合账锚（与 W1 kueue v0.20.8 锚一致）。
- **Ray docs（fresh 可达性）**：docs.ray.io KubeRay getting-started 200（机制 W2 采信：四 CRD/RayJob submitter/Kueue 两层 gang）。
- 10.3 演进趋势锚：DRA GA 1.34/锁死 1.35（W1）、Gateway API Inference Extension GA v1.0.0（W3）、sandbox 标准化 = agent-sandbox SIG Apps API v1beta1（§2.5）——均前波已核，recap 不重推。

### 2.10 P10 合流 recap 锚点盘点（10.1/10.2，无新 ⟨verify⟩）

10.1/10.2 为前九 Part 合流 recap，**无章级 ⟨verify⟩**；全部组件锚点已在 W0-W4 种入 refs（本波不新增）：1.1-1.4 device plugin/DRA/GPU Operator（W1）、2.1-2.4 Volcano/Kueue/DRF（W1）、3.1-3.4 Trainer/JobSet/ByteCheckpoint/NVSentinel/NPD（W2）、4.1-4.4 KubeRay/verl/weight sync/TransferQueue/SandboxFusion（W2）、5.1-5.4 KServe/llm-d/Dynamo/KEDA（W3）、6.1-6.3 GIE/llm-d-router/Agent Router（W3）、7.1-7.3 Koordinator/Katalyst（W4）、8.1-8.3 DCGM exporter/fleet goodput/容量账（W4）。10.1 联动闭环时延账 recap 3.4（DCGM poll 15s/NVSentinel 链）+ 8.1；10.2 三参考架构部署清单锚各组件官方 deployment docs（前波 URL 采信）；**10.1 补 recap 3.4 声明**（D 路 S3 接受留 brief）。9.3 recap 源：training 9.5 RLVR + cluster 4.4（W2 已交付）+ 9.1/9.2（本波 T2）。

## 3. ⟨verify⟩ 销项汇总

| 章 | spec 标记 | W5 结论 | 锚点 |
| --- | --- | --- | --- |
| 9.1 | 内容 ⟨verify 开销数字⟩（gVisor） | **销** | §2.1：systrap blog 239/15400/2376/1017 ns（W5 rasterize 重读）+ perf CSV 1939/38219/763 + density Sentry ≈19.6MB；ptrace caveat + 禁跨表混算 |
| 9.1 | 内容 NSDI'20 ⟨verify 启动/内存数字⟩ | **销** | §2.3：paper pdftotext <5MB/<125ms/150/s + 三口径分离 + SPECIFICATION CI-enforced + 125 minimal/150 production |
| 9.2 | 内容 项目状态 ⟨verify 成熟度⟩（agent-sandbox） | **销** | §2.5：v1.0.12/API v1beta1/SIG Apps/orchestrator 非隔离/四 CRD/Auto Suspend Planned |
| 9.2 | 内容 E2B 架构 ⟨verify⟩ | **销** | §2.6：runtime@3706b2d9 resumed snapshot/userfaultfd/CoW/nftables/fork≤100 |
| 10.3 | 内容 ⟨verify Slurm 官方 docs⟩ + 锚点 Slurm docs [C] ⟨verify⟩（同项两标记） | **销** | §2.9：Version 26.11 fresh（W0 已销，W5 重核） |
| 9.3/4.4 | sandbox-fusion ⟨verify⟩（W2 已销，W5 重核） | **销（重核一致）** | §2.7：run_config L75-78 + base L162-171 + verl 10-30% |
| W0 残留 | Firecracker snapshot restore 延迟数字（W5） | **销** | §2.4：FC 本体无数字（定性锚）+ SnapStart sub-second（optimal）+ E2B Vera 50ms warm sequential（条件必带） |
| W0 残留 | FullStack Bench 2412.00535 转引未独立核实（W5） | **销** | §2.7：v6 标题/作者/日期 API 逐字 |
| r6 开放 12 | Kata guest assets 默认 kernel/image（W5 可选） | **销** | §2.2：versions.yaml kernel v6.18.62 / ubuntu resolute 26.04（@main 带 HEAD） |

计：**spec 章级 ⟨verify⟩ 6 标记 / 5 distinct 项全销**（9.1×2、9.2×2、10.3×1 项两标记）+ W2 项重核 1 + **W0/r6 残留延迟项 3 清偿** = 9 销项。

## 4. 新锚 / 修正 flag 列表（留 T6 closeout 回写 refs；writer 阶段不改 refs）

- **F-1 新条目 aws-snapstart-docs [C]（官方规格披露·一手权威）**：https://docs.aws.amazon.com/lambda/latest/dg/snapstart.html（2026-11-30 核）——SnapStart sub-second startup（optimal scenarios）/FC MicroVM snapshot memory+disk 加密缓存/several seconds→sub-second/uniqueness warning/provisioned concurrency double-digit ms（warm 对照非 restore）。被引 9.2（快照恢复时间账）。
- **F-2 新条目 e2b-vera-blog [C]（开放技术博客、企业披露口径）**：https://e2b.dev/resources/nvidia-vera-brings-faster-compute-to-e2b-sandboxes（2026-11-09 发布，2026-11-30 核；**E2B blog 现走 /resources/<slug> 路径非 /blog/**）——warm sequential sandbox start 50ms（Vera bare metal，非 fleet-load）/command RT 3.8ms/memory population 62.8 vs 17.4 GB/s 3.61×（非完整 startup）/1,400-1,550 loaded mixed vs 550 all-busy（dual-socket Vera 176 cores/1479GiB，512MiB/sandbox）/@1550 p95 255ms/配置梯 320→1000→1400-1550/pre-production + some restore paths faster on x86 caveats。被引 9.2（恢复延迟 + 并发密度账）。
- **F-3 firecracker-docs / firecracker-repo 条目增补**：FC 本体 snapshot restore **无官方延迟数字**（定性锚 snapshot-support L90/L150/L128 + handling-page-faults 页无数字）；恢复延迟数字归 F-1/F-2 外部条件披露，**禁归因 FC 本体裸 resume**；9.2 四层口径表（FC 定性/SnapStart sub-second/E2B 50ms/agent-sandbox 92ms）。
- **F-4 kata-repo 条目增补（guest assets 销项）**：versions.yaml@main（HEAD 712ea6f26a32）guest kernel v6.18.62 / rootfs ubuntu resolute 26.04 LTS（substrate debian trixie-slim；nvidia-gpu 变体同）；@main 移动靶须带 HEAD；4.4.0 release pin 值未核（条件留 T6）。
- **F-5 e2b-runtime-repo 条目 HEAD 漂移**：75d4fae5065c→**3706b2d95827**（2026-11-29）；README 增句 "Fresh creates, resumes after a pause, and forks all take the same path"；关键机制句无实质漂。
- **F-6 e2b-docs 条目增补**：filesystem-only snapshot mode（mode:'filesystem'，keepMemory 旧形式 deprecated）+ resume-without-memory 页（lighter snapshot resume 时 reboot）；persistence indefinitely 无漂。
- **F-7 sandboxfusion-repo 条目 ⟨verify W5⟩ 移除 + 增补**：FullStack Bench **2412.00535v6**「FullStack Bench: Evaluating LLMs as Full Stack Coders」Bytedance-Seed-Foundation-Code-Team，published 2024-11-30（API 逐字）；深引若立独立条目建议 [B]（paper 有、官方 harness 代码对应未核）。
- **F-8 firecracker-paper 条目 discrepancy 扩展**：USENIX **citation_author meta 亦 7 人漏 Andreea Florescu**（r6 仅记 BibTeX）；可见 Authors 行与 PDF 作者栏 8 人；以 PDF 为准。

## 5. 残留 / 开放项（非本波阻塞）

1. **Kata 4.4.0 release pin 的 guest assets 版本**：versions.yaml 取 @main；release tarball 内值未核（章节若需 4.4.0 pin 值条件补，T6）。
2. **E2B Vera 50ms 不可外推**：warm sequential + pre-production Vera + 非 fleet-load；x86 restore 某些路径更快（官方自认）；9.2 引用必带全条件。
3. **SnapStart sub-second 含 Lambda 平台层**（缓存/加密/运行时），非 FC 裸 resume 微基准；optimal scenarios + 低频函数收益不保证。
4. **agent-sandbox blog ~1s vs GKE 42-50s cold p50** 条件差异未披露（镜像/集群/是否含调度）——引用带条件（r6 开放 11 重申）。
5. **gVisor perf guide（ptrace 时代 n1-standard-4）与 systrap blog（n2-standard-4）禁跨表混算**（r6 开放 10 重申）。
6. **SandboxFusion K8S executor 模式无公开文档**（executor_pod_name 暗示）——9.3 讲 K8S 承载标不确定或对照 agent-sandbox 形态（r4 开放 8 重申）。
7. **r6 不可达 URL 维持不入已核实表**：developers.openai.com 两页 / opensource.googleblog.com 宣布文 / learn.chatgpt.com / docs.docker.com isolation 子页（9.3 托管路线只讲生命周期，Azure [C] 1h/30min 带 retired 注）。
8. **Daytona 双版本号**（docs v2.1 vs repo v0.190.0）/ Modal GPU 仅 gvisor / Cloudflare 648ms 转引链（r6 §8/§10 采信，9.3 选型表素材引用带口径）。

## 6. 网络 fallback 与核实通道记录

- GitHub core API：releases/latest ×6 + commits/main ×1 + contents raw ×13 全 200（当日配额内，约 25 calls）；HEAD ×5 走 **commits.atom**（零 API 成本）。
- raw.githubusercontent.com 未试（r6/W2/W4 记录 SSL reset）→ contents API `Accept: application/vnd.github.raw` 直取源码逐字。
- gVisor blog 四图 path-only SVG（0 text 元素）→ `qlmanage -t -s 1400` rasterize + Read 视觉读值（239/15400/2376/1017 + workloads 四组，与 r6 全一致）。
- USENIX PDF：pdftotext -layout 全 16 页文本 grep 逐字（作者栏/§1/§3.4.1/§4.1.2/§5.2/§5.4）。
- HTML 正文提取：python3 -I 自写 tag-stripper（/tmp/cluster-w5-scripts/html2txt.py）；HTML 断行致 grep 整句失败时改上下文 grep（intro「never passes」跨行）。
- 一次 while-read+curl 组合瞬时「command not found: curl」（sandbox 瞬时故障）→ 改逐条 curl 全 200；无持续阻断。
- E2B blog 索引 href 结构 /resources/<slug>（非 /blog/）；Vera 文 slug 自索引提取。
- 抓取存档：/tmp/cluster-w5-fetch-20261130/（HTML/CSV/SVG/PDF/atom/contents md/py）。

## 7. 引用 URL 总表（W5 fresh，访问日期 2026-11-30）

见 §1.2 表（44 行全 200）+ repo 版本锚 §1.1（API/atom 通道）。r6 §12 总表 69 行中 W5 未重拉者标「采信 r6」（§1.2 末段）；新增 URL 4：AWS SnapStart docs/best-practices、Lambda MicroVMs 产品页、E2B Vera 博客（F-1/F-2 + 排查记录）。