# cluster 维度设计 Spec 对抗审查 — D 路（P9-P10 沙箱/合流 + 设计合理性 + 边界纪律 + 站点/lint 方案）

- 日期：2026-11-29
- 审查对象：`docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` 全文（602 行；重点 §5 Part 9/10 + §1-4/§6-10 设计）
- 审查者：fresh adversarial spec evaluator（D 路，不继承写作上下文，不派 subagents，不 git commit，不改 spec/他人文件）
- 输入：STYLE_GUIDE.md、R2 style sheet（2026-11-20）、rubric（2026-11-15）、site/scripts/build-content.mjs、site/src/lib/dimensions.mjs、site/src/pages/index.astro、site/src/pages/[dim]/index.astro、site/src/components/DependencyGraph.astro、site/scripts/qa-shots.mjs、scripts/lint-chapter.sh、gpu spec（2026-11-24 先例）、training/09-post-training/05-rlvr-and-reasoning.md、兄弟维已发布章（本地逐行核）、一手网络来源（curl；WebFetch 被挡）
- research 报告状态：`docs/research/cluster-design-r6-sandbox.md` **不存在**（research 目录仅 r1 落地）→ P9-P10 事实核查全部由本审查独立一手完成（§3 种子表可直接供 r6/附录/W5 销项）

## 0. 总判定

| 项 | 结论 |
| --- | --- |
| S1（事实性致命） | **0** |
| S2（实质问题） | **2**（S2-1 符号修复传播残留；S2-2 W5 数值抽查枚举缺口） |
| S3（minor） | **6** |
| 设计算术（章节/波次/断言/合流/依赖图） | **全 PASS**（V1-V9） |
| §8 站点计划 vs 代码 | **逐条吻合**（V11-V18） |
| §4.5 lint/STYLE_GUIDE 泛化计划 | **与文件结构吻合**（V19-V21） |
| builder-check 5 修复落地 | **4/5 干净落地 + 1 部分落地**（issue 2 在 §5 7.1 有传播残留 → S2-1；issue 1/3/4/5 全落地且本地逐行核实） |
| P9 数学独立重推导（9.1/9.2/9.3） | **结构 PASS**（§4；大纲两处措辞需收紧，见 S3-1/S3-2） |
| 边界纪律（防御性教学/recap-not-re-derive/P10 合流） | **PASS**（§5；10.1 一处 recap 声明建议 → S3-3） |
| 指针预盘点（§2，16 行） | **完整且行号全部准确**（V24-V25；广扫无额外活指针） |

spec 可进 W0，条件：S2-1/S2-2 修复（均为 spec 文本最小修订，不动大纲结构）。

---

## 1. Findings 表

| # | severity | 位置 | 断言 | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| S2-1 | S2 | spec §5 7.1 关键推导 L365；§9 风险 7 L546 | **builder-check issue 2 符号修复未全量传播**：§4.3 L135/L143 已立硬规则「GPU 利用率用 $u_{\mathrm{GPU}}$，**禁裸 $u$**」，但 §5 7.1 大纲仍写「reclaim 资源账（在线利用率 $u$→可超卖量 $(1-u)\times C\times$ 安全系数）」——裸 $u$ 直接违反本 spec 硬规则，且撞 inference 8.5 $u$=quota 利用率（$u_{\max}=0.8$）/ 9.1 $u_P/u_D$=时价（本地核实 inference 8.5 L86/L112-116、9.1 L16/L226-232）。writer 按 §5 大纲写 7.1 必产 convention 冲突。附带：该式 $C$（节点容量）未在 §4.3 符号表登记。§9 风险 7 描述仍用「$u$ GPU 利用率」旧措辞 | spec L365 逐字 vs L135/L143 逐字；inference 8.5/9.1 本地行号见 V32/V33；builder-check 附录 issue 2 自述修复范围仅 §4.3 | §5 7.1 改「在线利用率 $u_{\mathrm{GPU}}$→可超卖量 $(1-u_{\mathrm{GPU}})\times C\times$ 安全系数」，$C$ 章首局部声明（或入 §4.3 表）；§9 风险 7 措辞同步 $u_{\mathrm{GPU}}$。W4 brief 按修正后大纲 |
| S2-2 | S2 | spec §6.3 数值重算抽查枚举 L485；§4.4 L147 | **W5 数值抽查枚举为空（协议缺口）**：抽查枚举列 2.3（W1）/4.3（W2）/6.3（W3）/7.1+8.3（W4），W1-W4 每波至少一章，**W5（P9+P10）零章入列**。9.2 的 warm pool 命中率/snapshot 恢复/并发密度账与 9.3 的沙箱 reward 吞吐账是 W5 核心新增数值推导（非【重】章、不在强制重推导清单），§9 风险 5 的泛化规则（「非【重】章数值推导入 evaluator 数值重算抽查」）名义覆盖，但 W5 brief 若按枚举子集构建则 9.2/9.3 数值账漏检。本审查已独立重推导（§4），W5 evaluator 应有显式抽查锚 | spec L485 枚举逐字（无 9.2/9.3/10.x）；L147 同；§6.3「每波按覆盖章节指定子集」L477；9.2/9.3 关键推导 L418/L425 均为新数值账 | §6.3 抽查枚举补「9.2 warm pool 容量/命中率（Little's law 锚 Firecracker NSDI'20 §4）+ snapshot 恢复时间 + 并发密度 / 9.3 沙箱 reward 吞吐（并发×执行时间→reward 速率）」；§4.4 抽查列同步。10.1 联动闭环时延账建议同列（recap 3.4 R 后的增量部分） |
| S3-1 | S3 | spec §5 9.1 关键推导 L411 | **warm pool break-even  placed 在 9.1**：9.1 是隔离机制章（开销账+边界命题），warm pool 是 9.2 的主题（L417-418 容量/命中率/快照/密度）；且 break-even 结构与 5.2 scale-to-zero break-even 同型（冷启动损失×频率 vs 常驻成本）。9.1 末项「warm pool break-even」与 9.2 重叠，易产章内重推 | spec L411 vs L417-418 vs L319（5.2 break-even） | 9.1 关键推导删「warm pool break-even」（或改「隔离开销→warm pool 成本输入」一句），break-even 归 9.2 并声明 recap 5.2 结构（平台增量=沙箱池化 vs serving 副本） |
| S3-2 | S3 | spec §5 8.2 关键推导 L395 | **goodput 分解式量纲/互斥性待收紧**：大纲写 $G = 1 -$ 故障损失 $-$ checkpoint 开销 $-$ straggler 损失 $-$ 重启。$G$ 是时间占比（§4.3），各减项必须同为占比；「重启」是时间量（$R$ 秒），须归一化（如 $R/\mathrm{MTBF}_{\mathrm{fleet}}$）；且 3.4 的 $R$ 已含「检测+定位+隔离+替换+重载+重建连接」全链——「故障损失」与「重启」并列有 double-count 风险 | spec L395 逐字；3.4 $R$ 定义 L273；training 7.4 式 (3) 浪费率两项账（本地 L133-152） | 大纲改写为互斥占比分解（如 $G = 1 - \delta/\tau_{\mathrm{ckpt}} - R/\mathrm{MTBF}_{\mathrm{fleet}} - L_{\mathrm{straggler}}$，故障 downtime 与重启合并进 $R$ 项或显式声明不重叠），写作时按 §6.3 强制重推导落实 |
| S3-3 | S3 | spec §5 10.1 关键推导 L434 | **10.1「联动闭环时延账（检测→决策→动作各环节）」与 3.4 故障恢复总时间账 $R$ 同型**：故障案例的闭环时延即 3.4 已交付的 $R$ 分解。10.1 锚点已写「前九 Part 综合（recap 各章接口）」，但关键推导行未声明 recap 源，P10 合流章有重推风险 | spec L434 vs L273（3.4 $R$ 账）；§2 seam 规则 L45 | 10.1 关键推导行补「闭环时延 recap 3.4 $R$/8.1 流水线，增量=跨组件 wiring/控制面一致性视角」，与 10.2「recap 8.3」同式 |
| S3-4 | S3 | spec 状态行 L4；§3 L70 | **状态行文 stale**：L4「待 builder-check + 用户批准 → W0」，但 builder-check 附录（L583-596）已记录 2026-11-29 完成 5/5 自决修复；L4「6 路 research pass 进行中」实际仅 r1 落地（r6 缺）。§3 注「cluster/README.md …（W0 建）」——该文件已存在（gpu W0 建的占位，本地核实 23 行），W0 是重写非新建 | spec L4 vs L583-596；`cluster/README.md` 本地存在（占位「状态：未开工」）；docs/research/ 目录仅 cluster-design-r1 | L4 改「builder-check 已完成（5/5 自决修复）；待四路对抗审查 + 用户批准 → W0」；§3 注改「W0 重写（gpu W0 占位已在）」 |
| S3-5 | S3 | spec §6.1 L461；§2 L47 | **「先收录后引用」的 lint 机械覆盖对 cluster 偏弱 + W0 扫描过滤器坑**：lint 检查项 4 只 grep `arXiv:NNNN.NNNNN` 格式 ID（lint-chapter.sh L21），cluster 锚点主体是无 arXiv 的官方 docs/会议论文（Firecracker NSDI'20、DRF NSDI'11、K8S/gVisor/Kata docs）→ 机械强制近乎空转，refs 覆盖须 evaluator 人工核（gpu 先例已有此局限，cluster 更甚）。另 W0 指针扫描须用**文件级**排除（`--exclude=references.md --exclude=README.md`），不可用行内容 `grep -v references.md`——gpu 9.3 L204 行内含 references.md 链接会被误丢（本审查实测复现 gpu W0 已记录的坑）；gpu 10.2 L150 是混合行（前半活指针「作业编排（K8S 调度）归 cluster」+ 后半历史重判注），排除「重判」行会误丢活指针 | lint-chapter.sh L21 逐字；本审查扫描实测：行内容过滤丢 gpu 9.3 L204，文件级过滤 + 混合行处理复现 16 行全量（V24/V25） | §6.1 补一句「cluster 非 arXiv 锚点的 refs 覆盖由 evaluator 人工 forward-reverse 核（lint 仅覆盖 arXiv ID）」；§2 扫描模式补「文件级排除 + 混合行（活指针+历史注同行）只收窄活指针部分、保留历史注」 |
| S3-6 | S3 | spec §5 9.1 内容 L410；§4.1 L101 | **gVisor 版本漂移注缺失**：9.1 列「platform ptrace/KVM/systrap」未注状态——官方 Platform Guide 逐字「systrap replaced ptrace as the default gVisor platform in mid-2023」「ptrace … no longer supported and is expected to eventually be removed entirely」；§4.1 教学参照列「gvisor」repo 已从 google/gvisor 迁移到 **gvisor/gvisor**（本审查 curl 重定向实测），且 gVisor 是 CNCF sandbox 项目（docs 页脚逐字）。W5 写作若按 spec 字面把 ptrace 当现役平台或引 google/gvisor 旧 org 会产版本漂移 | gvisor.dev/docs/architecture_guide/platforms/ 逐字（V45）；github.com/google/gvisor/releases/latest → 301 → gvisor/gvisor/releases/tag/release-20261123.2（V46） | 9.1 内容行补「systrap 2023 年中起默认，ptrace 已弃用」一句；§4.1/refs 用 gvisor/gvisor（原 google/gvisor）；版本锚 release-20261123.2 供 W5 research pass 复核 |

---

## 2. P9-P10 事实核查（一手，curl；WebFetch 被挡）

核查纪律：版本/性能数字不凭记忆，全部一手 fetch。逐字引文见 verification log V41-V56。

### 2.1 Firecracker（NSDI 2020 paper + 官方 repo/site）

- **paper 逐字**（USENIX 页 + PDF 双核）：标题 "Firecracker: Lightweight Virtualization for Serverless Applications"；作者 **Alexandru Agache, Marc Brooker, Andreea Florescu, Alexandra Iordache, Anthony Liguori, Rolf Neugebauer, Phil Piwonka, and Diana-Maria Popa**（Amazon Web Services，8 人；注意 USENIX 页 BibTeX 漏 Andreea Florescu，以 PDF 署名为准）；venue **NSDI '20**（17th USENIX Symposium on Networked Systems Design and Implementation），February 25–27, 2020, Santa Clara, CA, pp 419–434, ISBN 978-1-939133-13-7。spec §4.1 [A]（paper + official code）分级正确。
- **启动**：paper §1 逐字 "boots to application code in less than 125ms"（**minimal Linux guest kernel configuration** 前提）；结论节逐字 "boot with a production kernel configuration and userland in as little as 150ms"。→ 125ms 与 150ms 是两种配置口径，W5 写作须带配置前提，不可裸引「启动 125ms」。
- **内存**：paper §1 逐字 "memory overhead of less than **5MB** per container"；§5.2 实测 "Firecracker has the smallest overhead (around **3MB**) … Cloud Hypervisors overhead is around 13MB per VM. QEMU has the highest overhead of around 131MB per MicroVM"。**官方 site（firecracker-microvm.github.io）逐字 "<5 MiB overhead per VM"**。→ **paper 写 MB、site 写 MiB，两处一手口径不同**；W5 引用须各照逐字（paper「<5MB」/ site「<5 MiB」），禁混写「paper 说 <5 MiB」。spec ⟨verify 启动/内存数字⟩ 可以此销项。
- **密度/创建率**：paper §1 逐字 "allows creation of up to 150 MicroVMs per second per host"；结论逐字 "able to run thousands of MicroVMs on the same hardware, with overhead as low a 3% on memory and negligible overhead on CPU"；site 逐字 "Create up to 150 microVMs per second per host … Pack thousands on a single server"。
- **warm pool（9.2 的直接一手锚）**：paper §4 逐字 "The required mean pool size can be calculated with Little's law [35]: the pool size is the product of creation rate and creation latency. Alternatively, at 125ms creation time, one pooled MicroVM is required for every 8 creations per second." → 9.2 warm pool 容量账有 paper 级锚，非纯教学构造。
- **超卖**：paper 结论逐字 "tested memory and CPU oversubscription ratios of over 20x, and run in production with ratios as high as 10x"。
- **jailer/seccomp**：docs/design.md 逐字 "In production environments, Firecracker should be started only via the `jailer`"、"Seccomp filters are used by default to limit the host system calls Firecracker [can make]"。
- **版本**：最新 release **v1.18.0**（github releases/latest 重定向实测，2026-11-29）。
- **snapshot**：docs/snapshotting/ 目录存在（snapshot-support.md / handling-page-faults-on-snapshot-resume.md / versioning.md / snapshot-editor.md，tree 页实测）；**restore 延迟具体数字本次未取到**（GitHub blob 通道 Unicorn/SSL 超时，多次重试失败）→ 留 W5 research pass 从 snapshot-support.md 一手取；snapshot 存在性与机制已由 E2B infra README 交叉证实（§2.4）。NSDI'20 paper 全文无 snapshot 字样（grep 空）——snapshot 是 paper 后特性，9.2 引 snapshot 须锚 docs 而非 paper。

### 2.2 gVisor（gvisor.dev 官方 docs + repo）

- **组件**：architecture_guide/intro 逐字 "This kernel-like component is called the 'gVisor Sentry'"、"gVisor intercepts and handles system calls and page faults from the sandboxed workload … written in memory-safe Go"、Gofer "a slightly-more-trusted companion process"、runsc 为 OCI runtime。**边界命题关键逐字："gVisor never passes through any system call to the host. Therefore, if a kernel feature isn't reimplemented in gVisor, then the sandboxed workload cannot use it."** → 9.1 隔离边界命题（哪些 syscall 可达/逃逸面缩减）有一手锚。
- **platform**：Platform Guide 逐字——KVM "allow the Sentry to act as both guest OS and VMM … runs best on bare-metal"；systrap "relies on seccomp's SECCOMP_RET_TRAP feature … SIGSYS"；**"systrap replaced ptrace as the default gVisor platform in mid-2023"**；ptrace "no longer supported and is expected to eventually be removed entirely"。→ S3-6。
- **开销**：Performance Guide 区分 **structural costs**（Sentry 层 + Go 实现）vs **implementation costs**（子系统未优化，如网络栈）；逐字 "This cost will principally impact applications that are system call bound … the impact of system call interception will be lower the more work an application does"；内存开销 "fixed component, plus an amount that varies with the usage of operating system resources"；基准图以 ptrace 平台测（"suffers from the highest structural costs by far … users should use Systrap for best performance"）。**官方 guide 正文无裸 syscall 延迟数字（数字在图内）**→ 9.1「拦截延迟×频率」账的 $\Delta t$ 取教学假设口径并显式标注（§6.2 允许），或引官方 benchmark tools repo；禁引自媒体 benchmark（§4.1）。
- **版本/repo**：最新 release **release-20261123.2**；**repo 已迁移 google/gvisor → gvisor/gvisor**（重定向实测）；CNCF sandbox 项目（docs 页脚）。

### 2.3 Kata Containers

- 最新 release **4.4.0**（2026-11-17 发布，release 页标题逐字 "Release Kata Containers 4.4.0"）。
- 官方 site 逐字 "The speed of containers, the security of VMs … building lightweight virtual machines that seamlessly plug into the containers ecosystem … stronger workload isolation using hardware virtualization technology as a second layer of defense"；支持多 hypervisor。Firecracker README 逐字 "Firecracker has also been integrated in container runtimes, for example Kata Containers and Flintlock" → Kata+Firecracker 组合有一手互证。9.1「VM-per-pod、runtime class」表述与官方架构一致。

### 2.4 kubernetes-sigs/agent-sandbox（9.2 核心锚）

- repo 存在，README 逐字 "This project is developing a Sandbox Custom Resource Definition (CRD) and controller for Kubernetes, **under the umbrella of SIG Apps**"。→ spec「agent-sandbox SIG 成熟度」销项：**SIG Apps 伞下项目**（不是独立 SIG），v1.0.x release 阶段、API 仍在发展（"is developing"）。
- **CRD 族**：核心 **Sandbox**（stable identity / persistent storage / lifecycle 含 pause/resume）；extensions **SandboxTemplate / SandboxClaim / SandboxWarmPool**。SandboxWarmPool 逐字 "Manages a pool of pre-warmed Sandboxes that can be quickly allocated to users, reducing the time it takes to get a new Sandbox up and running" → **9.2 warm pool 有 first-class CRD 锚**，大纲「warm pool 与预启动」可直接走读 SandboxWarmPool 配置。
- **架构定位逐字**："Agent Sandbox is a sandbox orchestrator. It delegates low-level container isolation to secure 'Sandbox Runtimes' (like gVisor or Kata Containers) by managing Pods configured to use these runtimes (via RuntimeClass)." → 9.1（隔离机制）↔9.2（编排）的 seam 与官方定位完全一致。
- **版本/门槛**：最新 release **v1.0.12**；要求 K8S **1.25+**（CRD CEL validation），推荐 **1.29+**；CRD group `agents.x-k8s.io`；另有 Sandbox Router（HTTP 反向代理，供 Kata/gVisor 等无法直接 port-forward 的 runtime）。

### 2.5 E2B（9.2 对照锚）

- e2b-dev/E2B：open-source AI code sandbox infra，JS/Python SDK；最新 monorepo tag **@e2b/python-sdk@2.66.0**（v2.x 线）。
- **e2b-dev/infra（E2B Runtime）README 逐字**："Firecracker microVMs that resume from a snapshot, run untrusted agent code, and pause when the agent stops"；架构 = control-plane API + per-node orchestrator（drives Firecracker）+ in-VM agent + edge router + template builder；"A sandbox is a resumed snapshot … 'Creating' a sandbox means restoring one, not booting a kernel. Memory pages are served lazily on page fault through **userfaultfd**, and the root filesystem is a **copy-on-write overlay** over a read-only image"；"One Firecracker microVM per sandbox, in its own cgroup and network namespace, with a per-sandbox **nftables egress firewall** and SNI/Host-inspecting domain allow and deny lists"；pause = memory/disk diff 对 template 存 object storage，resume 优先缓存节点，idle auto-pause；fork 一次至多 100。→ spec 9.2「E2B 架构（Firecracker-based agent sandbox）⟨verify⟩」销项；snapshot 恢复机制（lazy page fault + CoW）与 egress 控制均有官方 repo 一手披露，可作 [C] 官方规格披露引用。

### 2.6 SandboxFusion（4.4/9.3 锚）

- **bytedance/SandboxFusion 存在**：README 逐字 "Code Sandbox — A secure sandbox for running and judging code generated by LLMs"；Code Runner（Python/C++/Go/Java/Rust/CUDA(GPU) 等 20+ 语言）+ Online Judge（HumanEval/MBPP/CodeContests/CRUXEval 等 RL/eval 数据集）；完整 docs at bytedance.github.io/SandboxFusion；关联论文 FullStack Bench（Bytedance-Seed）。spec 教学参照分级合理（沙箱本体无独立论文）。

### 2.7 Slurm（10.3 对照锚）

- **slurm.schedmd.com/documentation.html 可达、官方**（SchedMD），页面标 **Version 26.11**（2026-11-29 核实）。spec 10.3「Slurm 仅作选型对照」+ [C] 官方 docs 分级正确。

### 2.8 Pod Security Standards / RuntimeClass（9.1 K8S 侧）

- PSS 页逐字："The Pod Security Standards define three different policies … cumulative and range from highly-permissive to highly-restrictive"；**Privileged** "Unrestricted policy … allows for known privilege escalations"；**Baseline** "Minimally restrictive policy which prevents known privilege escalations"；**Restricted** "Heavily restricted policy, following current Pod hardening best practices"；内置 PodSecurity admission controller（namespace label 强制）；FAQ 含 "What about sandboxed Pods?"（PSS 与 sandbox runtime 互补——9.1 可引）。
- RuntimeClass 页逐字："**Feature state: Stable since Kubernetes v1.20**"，API group `node.k8s.io/v1`；动机逐字 "provide a balance of performance versus security … hardware virtualization … extra isolation … at the expense of some additional overhead" → 9.1 隔离强度-开销权衡的官方 docs 锚。
- K8S docs 当前版本 v1.37（页头版本列）→ §4.6 章脊「K8S 1.3x」可 pin 1.37（W5 research pass 复核）。

### 2.9 DRF（2.4 交叉核，A 路主责）

- USENIX NSDI'11 页逐字：标题 "Dominant Resource Fairness: Fair Allocation of Multiple Resource Types"；作者 Ali Ghodsi, Matei Zaharia, Benjamin Hindman, Andy Konwinski, Scott Shenker, Ion Stoica（UC Berkeley）；无 arXiv → spec §4.1 [B] 老经典无 arXiv 子类正确。

---

## 3. 研究种子表（供 r6 报告/spec 附录/W5 refs 销项）

| ⟨verify⟩ 项 | 核实结果（2026-11-29） | 一手来源 |
| --- | --- | --- |
| Firecracker NSDI'20 逐字 | 标题/8 作者/NSDI'20 pp419-434（§2.1） | usenix.org/conference/nsdi20/presentation/agache + PDF |
| Firecracker 启动数字 | <125ms（minimal config，to app code）；150ms（production kernel+userland） | paper §1/结论；site |
| Firecracker 内存数字 | paper「<5MB」（实测 ~3MB）；site「<5 MiB」——两口径各照逐字 | paper §1/§5.2；firecracker-microvm.github.io |
| Firecracker 密度 | 150 microVMs/s/host 创建率；thousands/host；内存开销低至 3%；超卖测试 20x/生产 10x | paper §1/结论；site |
| Firecracker version | v1.18.0 | github releases/latest |
| Firecracker snapshot | docs/snapshotting/ 存在；restore 数字留 W5（本次网络未取到）；paper 无 snapshot | github tree；E2B infra 交叉 |
| gVisor 开销数字 | 官方 guide 给结构（structural/implementation）无正文裸数字；Δt 取教学假设或官方 benchmark repo | gvisor.dev performance guide |
| gVisor platform 状态 | systrap 默认（2023 年中起）；ptrace 弃用将移除；KVM 裸机最优 | gvisor.dev platform guide |
| gVisor repo/version | gvisor/gvisor（原 google/gvisor）；release-20261123.2；CNCF sandbox | github 重定向 + docs 页脚 |
| Kata version | 4.4.0（2026-11-17） | github release 页 |
| agent-sandbox 成熟度 | SIG Apps 伞下；v1.0.12；Sandbox/SandboxTemplate/SandboxClaim/SandboxWarmPool CRD；K8S 1.25+/1.29+ 推荐；orchestrator 经 RuntimeClass 委托 gVisor/Kata | github README + releases |
| E2B version/架构 | python-sdk 2.66.0；Firecracker microVM + snapshot resume + userfaultfd lazy pages + CoW rootfs + nftables egress；pause/resume/fork | e2b-dev/infra README |
| SandboxFusion | bytedance/SandboxFusion 存在；Code Runner + Online Judge；docs bytedance.github.io/SandboxFusion | github README |
| Slurm 官方 docs | slurm.schedmd.com 可达；Version 26.11 | slurm.schedmd.com/documentation.html |
| Pod Security Standards | 三档 Privileged/Baseline/Restricted 逐字；内置 PodSecurity admission | kubernetes.io PSS 页 |
| RuntimeClass | Stable since v1.20；node.k8s.io/v1 | kubernetes.io RuntimeClass 页 |
| DRF NSDI'11 | 标题/6 作者逐字；无 arXiv | usenix.org NSDI'11 页 |

---

## 4. P9 数学独立重推导（§6.3 9.1 + 9.2/9.3 抽查）

口径：数值凡引官方/论文者标来源；凡教学构造者显式标「教学假设」。符号沿 §4.3（$t_{\mathrm{boot}}/m_{\mathrm{overhead}}$ 章首局部声明）。

### 4.1 9.1 隔离开销账

**(a) gVisor syscall 拦截延迟×频率。** 设应用 syscall 速率 $f$（calls/s），每次拦截附加处理时间 $\Delta t$（platform 切换进 Sentry + Go 模拟 + 返回）。syscall-bound 单线程负载每秒附加墙钟 $\approx f\cdot\Delta t$；吞吐退化因子 $1/(1+f\cdot\Delta t)$（native 每 syscall $t_{\mathrm{native}}$，拦截后 $t_{\mathrm{native}}+\Delta t$，负载 syscall 主导时）。结构对照官方 Performance Guide 逐字「cost principally impact applications that are system call bound … lower the more work an application does」✓。数值实例（**教学假设**：$\Delta t$ 官方 guide 正文无裸数字）：$f=10^5$/s、$\Delta t=2\,\mu$s（systrap 档教学值）→ $f\Delta t=0.2$ → 吞吐 ≈83%；$\Delta t=10\,\mu$s（ptrace 档，官方明言最高 structural cost）→ $f\Delta t=1$ → 吞吐 50%。结论：开销 ∝ $f\cdot\Delta t$，platform 选择改 $\Delta t$ 数倍，compute-bound（$f$ 小）几乎无感——与官方 redis 基准「小操作开销大、LRANGE 大操作开销小」定性一致。内存账：Sentry 固定分量 + 随资源用量可变分量（官方逐字），密度 $N=M_{\mathrm{host}}/(m_{\mathrm{app}}+m_{\mathrm{Sentry}})$。

**(b) Firecracker 启动·内存·密度。** $t_{\mathrm{boot}}<125$ms（minimal config，paper §1）/ 150ms（production config，结论）；$m_{\mathrm{overhead}}<5$MB（paper）/ <5 MiB（site），实测 ~3MB，对照 QEMU ~131MB / Cloud Hypervisor ~13MB（paper §5.2）→ VMM 开销差 ~40×。密度上界 $N_{\max}=\lfloor M_{\mathrm{host}}/(m_{\mathrm{guest}}+m_{\mathrm{overhead}})\rfloor$；实例（教学构造）：$M_{\mathrm{host}}=512$ GiB、$m_{\mathrm{guest}}=128$ MiB、$m_{\mathrm{overhead}}=5$ MiB → $N\approx 524288/133\approx 3942$，开销占比 $5/133\approx 3.8\%$——与 paper 结论「overhead as low a 3% on memory」相容 ✓。VM vs 容器密度：runc 无 guest kernel/VMM 分量，密度优势 ≈ $(m_{\mathrm{guest}}+m_{\mathrm{overhead}})/m_{\mathrm{container}}$；创建率约束 $N_{\mathrm{create}}\le 150$/s/host（paper/site）→ 突发扩容须 warm pool 承接（接 9.2）。

**(c) 隔离边界命题（防御性）。** 命题（逃逸面缩减）：runc 下应用代码直达 host 内核全 syscall 表（~300+，seccomp profile 可滤）；gVisor 下应用 syscall 全部由 Sentry 模拟，**「never passes through any system call to the host」**（官方逐字），host 内核仅见 Sentry 自身的受限 host syscall 集（seccomp 过滤）+ Go 内存安全实现 → 可达 host 攻击面从全表缩到 allowlist；Kata/Firecracker 下应用 syscall 落在 per-pod/per-VM guest 内核，host 仅见 VMM 的 KVM ioctl + jailer/seccomp 受限 VMM syscall（design.md 逐字），Firecracker 仅 5 个模拟设备（site 逐字）进一步缩 VMM 面。隔离强度序 runc < gVisor < Kata/Firecracker（硬件虚拟化边界），开销序大致反向——RuntimeClass 官方动机逐字「balance of performance versus security」即此权衡。**边界合规**：全程讲边界如何构成与攻击面缩减，不讲 exploit 技术（gVisor security 页的 Dirty Cow 例不入教材）✓。

### 4.2 9.2 warm pool 命中率 / snapshot 恢复 / 并发密度

**warm pool 容量（Little's law，paper 级锚）。** 请求到达率 $\lambda$，每个请求消费一个 warm sandbox，补充 lead time $t_{\mathrm{replenish}}$（冷创建 $t_{\mathrm{boot}}$ 或快照恢复 $t_{\mathrm{restore}}$）。稳态全命中条件：补充吞吐 ≥ $\lambda$ 且池深 $W\ge \lambda\cdot t_{\mathrm{replenish}}$（lead time 内需求量 = 安全库存；in-flight 补充数期望 = $\lambda t_{\mathrm{replenish}}$，Little's law）。$W<\lambda t_{\mathrm{replenish}}$ 时流体近似命中率 $\approx W/(\lambda t_{\mathrm{replenish}})$。**校验锚（paper §4 逐字）**：125ms 创建 → 「one pooled MicroVM is required for every 8 creations per second」，即 $\lambda=8, t=0.125$ → $W=1$ ✓ 与公式一致。数值实例（教学构造）：$\lambda=50$/s、$t_{\mathrm{boot}}=0.125$s → $W\ge 6.25$ → 7 槽稳态全命中；若 $t_{\mathrm{restore}}=0.01$s（**教学假设**，官方数字留 W5）→ $W\ge 0.5$ → 1 槽，池深需求缩 ~12×。大纲「预启动数×请求到达率→冷启动避免率」措辞不准（池深×到达率不是避免率）——正确关系是 $W$ vs $\lambda t_{\mathrm{replenish}}$ 的比较，W5 brief 按此收紧（并入 S2-2 抽查锚）。

**snapshot 恢复时间账。** $t_{\mathrm{restore}}$ = 读 memory image（$m_{\mathrm{image}}/\mathrm{BW}_{\mathrm{storage}}$ 下界，full load）+ resume vCPU；lazy restore（userfaultfd 按页 fault 取，E2B infra 逐字）把 resume 延迟压到 ms 档、代价是恢复后 page-fault 尾延迟；CoW rootfs 只取实际触达数据。vs 冷启动省 kernel boot + init + app start。结构有一手锚（E2B infra + FC docs/snapshotting/handling-page-faults-on-snapshot-resume.md 存在）；具体数字 W5 一手取。

**并发密度账。** $N_{\max}=\min\big(M_{\mathrm{host}}/(m_{\mathrm{guest}}+m_{\mathrm{overhead}}),\ \mathrm{vCPU}_{\mathrm{host}}/\mathrm{vCPU}_{\mathrm{vm}},\ \text{创建率}\times\text{生命周期}\big)$；<5 MiB 开销下密度由 guest RAM 主导（paper「goal is to sell all the memory we buy」）✓。

**break-even（建议归 9.2，S3-1）**：idle 成本 $W\times m_{\mathrm{warm}}\times$价 vs 冷启动损失 $\lambda(1-h)\times t_{\mathrm{boot}}\times$延迟代价——与 5.2 scale-to-zero 同型，recap 结构、增量=沙箱池化。

### 4.3 9.3 沙箱 reward 吞吐账

RL iteration（GRPO 式，recap training 8.4/9.5）：$B$ prompts × $G$ samples = $B\cdot G$ 次代码执行/iteration。每次占 sandbox $t_{\mathrm{exec}}$（跑单测）+ 冷启动摊薄 $(1-h)\cdot t_{\mathrm{boot}}$。$S$ 并发 sandbox → reward 吞吐 $= S/(t_{\mathrm{exec}}+(1-h)t_{\mathrm{boot}})$ completions/s（Little's law）；reward 相时长 $\approx (B G/S)\cdot(t_{\mathrm{exec}}+(1-h)t_{\mathrm{boot}})$ + 尾项（timeout 护栏 recap training 9.5：verl 30s 超时/子进程化，本地 L39 核实）。瓶颈判据：reward 相 > rollout 相 + train 相 → RL iteration 被沙箱卡住；所需并发 $S^{\ast} = B G\cdot t_{\mathrm{exec,eff}}/T_{\mathrm{reward,budget}}$。数值实例（**教学构造**）：$B=512, G=8$ → 4096 执行；$t_{\mathrm{exec}}=2$s、$S=256$ → reward 相 ≈32s；全冷启动附加 $4096\times0.125/256=2$s（6.25%），$h=0.99$ warm pool → +0.02s。若 $t_{\mathrm{exec}}=10$s（重测试）、budget 60s → $S^{\ast}\ge 4096\times10/60\approx 683$；密度核对 $683\times133$ MiB ≈ 89 GiB → 单 512 GiB host 可容（或 2×64 GiB 节点）✓ 可行。沙箱复用 vs 每次新建：复用省 $t_{\mathrm{boot}}$ 但有状态残留风险（防御性边界），per-execution snapshot restore（$t_{\mathrm{restore}}$）是中间路线——接 9.2。

**结论**：9.1/9.2/9.3 三笔账结构良设、可独立重推导、有一手锚（paper Little's law / 官方机制披露）；大纲公式两处措辞收紧（S3-1/S3-2 + 9.2 命中率措辞并入 S2-2）。数学 PASS。

---

## 5. 边界纪律审查

- **P9 防御性教学**：9.1「隔离边界与逃逸面，**防御性教学**：隔离边界如何构成，不讲攻击技术」✓；9.3「沙箱安全边界（网络 egress/文件系统/资源限制，防御性）」✓；9.1 隔离边界命题表述为「哪些 syscall 可达、逃逸面缩减」——防御侧 ✓。E2B nftables egress/SNI allowlist 可作防御性配置实例。
- **9.3 recap training 9.5 RLVR**：§5 9.3 锚点声明「training 9.5（recap RLVR）」✓；本地核实 training 9.5 §1 确含 RLVR 规则验证器/代码沙箱单测（「代码题：把模型补全放进沙箱跑预定义单测，全过为 1」）/verl math_verify 走读/30s 超时护栏 → recap 源实存，cluster 增量（沙箱编排/吞吐/选型）不重推 RLVR 算法 ✓。
- **P10 合流 recap 前九 Part 不重推**：10.1/10.2/10.3 锚点均声明「前九 Part（recap/指引）」✓；10.2「参考架构资源/成本账（recap 8.3）」✓；10.3 选型决策账为新增（K8S/Ray/Slurm 边界对照，Slurm 仅对照不展开 HPC 机制，§2 out-of-scope 一致）✓。唯一建议：10.1 联动闭环时延账补 recap 3.4 声明（S3-3）。
- **recap-not-re-derive 全网**：§4.2 强制清单逐条对本地源章核实（V26-V38），§6.3 越界 S2 规则明确（重推 Young-Daly/resharding/M/M/1/Dynamo 成本模型/ring 下界、重做 veRL 走读、展开硬件机制/训练 serving 算法均 S2；展开 K8S/Ray 基本原理 S3）✓。P1/P4 最小 recap 节（≤300 字）裁定落地 ✓。
- **seam 双向**：gpu 11.1/11.2/11.3/10.1/10.2/9.3 punt 指针 16 行全量核实（V24）；inference 8.5 L162 训练侧弹性编排归属句收窄方案（弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster 3.1/3.2）与本地原文一致 ✓。

---

## 6. Builder-check 5 修复落地审计（防传播）

| issue | 落地判定 | 证据 |
| --- | --- | --- |
| 1（8.2 flagship 已交付→recap 练习 3） | **✓ 干净落地** | §4.2 L110 / §5 8.2 L394-395 / §6.3 L483 三处一致「规模律 recap training 7.4 练习 3（关系不重推），增量=min-of-independent-exponentials 形式证明+相关故障/fault domain+goodput 分解」；本地核实 training 7.4 练习 3 [30] 逐字给 $\mathrm{MTBF}\approx M_1/d$ 关系 + 16384→131072 八倍缩放校验锚（L176），**关系已给、证明未给** → 8.2 增量命题确为新书内容 ✓ |
| 2（符号冲突） | **◐ 部分落地** | §4.3 L135/L143 修复完整（$u_{\mathrm{GPU}}$/禁裸 $u$/$r_{\mathrm{sub}}$/$p_{\mathrm{fail}}$/$G$ vs $\mathcal{G}$/混场章列 2.3/5.2/7.1/8.2/8.3/6.3）；**但 §5 7.1 L365 仍裸 $u$、§9 风险 7 L546 旧措辞** → S2-1。冲突源本地核实：inference 8.5 $u_{\max}=0.8$（L86/L112-116）、9.1 $u_P/u_D$（L16/L226-232）、gpu 10.1 $\rho$=收敛比（L11）、gpu 11.3 $E[K]=1/(1-p)$ per-flit（命题 3，L189-197）全部属实 |
| 3（straggler/MFU 源章号） | **✓ 干净落地** | §4.2 L111 / §5 3.4 L272 / §5 8.1 L387 纠正一致；本地核实：straggler 闭环在 **training 7.4 §6**（L121 节标题「容错：MTBF 账与最优 checkpoint 间隔」，L129 straggler 侦测、L131 检测→定位→隔离→恢复闭环）✓；**gpu 9.3 §7** L194 max 语义 straggler 账（16 rank 37.5→75ms）✓；**MFU 定义 training 4.4 §5**（L100 节标题、L105 式 (2)）✓；training 7.3 grep straggler 空 ✓ |
| 4（17 边非 18） | **✓ 干净落地** | mermaid 实数 **17**（V5 逐边枚举）；§5 L186「17 边（builder-check issue 4 纠正：mermaid 实数 17，原误写 18）」+ §8 L531「17 边」同步 ✓；分解 1+8+1+2+2+3=17 与 mermaid 逐边吻合 |
| 5（行级 recap 边界） | **✓ 干净落地** | §6.3 L485 逐行枚举 recap-only 行；本地核实全部引用行实存：inference 9.3 §4 命题 1 $2r<s$（L97-103）/§5 staleness 阈值 max_off_policy_threshold=8（L146）；training 8.5 §4 式 (2) broadcast 下界（L81-87）/练习 2(c) sync-cost÷k（L209）；training 7.4 §4 staging 两段 δ/写盘下界 2.8s（L88-107）✓ |

**判定：5/5 已处理，4/5 干净落地，issue 2 有 §5 传播残留（S2-1，修一行即闭合）。**

---

## 7. Verification log（强制；无 log 的确认视为未审查）

### 设计算术与结构（V1-V10）

| # | 抽查项 | 证据 | 结论 |
| --- | --- | --- | --- |
| V1 | 10 Part sum=35 | §5 各 Part 头：P1-P5 各 4 章（1.1-1.4/2.1-2.4/3.1-3.4/4.1-4.4/5.1-5.4），P6-P10 各 3 章（6.1-6.3/7.1-7.3/8.1-8.3/9.1-9.3/10.1-10.3）；4×5+3×5=35；§3 目录注 4/4/4/4/4/3/3/3/3/3 一致 | PASS |
| V2 | 波次 8+8+7+6+6=35 | §7 表：W1=P1+P2=8、W2=P3+P4=8、W3=P5+P6=4+3=7、W4=P7+P8=3+3=6、W5=P9+P10=3+3=6；sum=35 | PASS |
| V3 | 滚动断言精确吻合 | 累计章/Part：W1{8,2}、W2{8+8=16,4}、W3{16+7=23,6}、W4{23+6=29,8}、W5{29+6=35,10}；§8 L529 逐字一致；W6 锁死{35,10,50} | PASS |
| V4 | W6 五维合流 203/49 | 51+39+37+41+35=203；10+9+9+11+10=49；现 168=51+39+37+41、39=10+9+9+11（build-content asserts L56/72/88/107 逐字）；gpu spec W7 记录「168章/39Part … cluster落地时168章计数须 revisit」实存（L571）；og-card.astro L29 读 manifest.stats → W6 自动 203/49 | PASS |
| V5 | mermaid 实数 17 边 | §5 L167-183 逐边枚举：P1→P2; P1→P3; P2→P3; P1→P4; P2→P4; P1→P5; P2→P5; P5→P6; P1→P7; P2→P7; P3→P8; P7→P8; P1→P9; P4→P9; P6→P10; P8→P10; P9→P10 = **17**；builder-check 分解 1+8+1+2+2+3=17 吻合 | PASS |
| V6 | 无环（Kahn） | 全部 17 边 P_i→P_j 满足 i<j（严格递增）→ 拓扑序 P1,P2,P3/P4/P5/P7,P6/P8/P9,P10 存在；Kahn 入度消去无残留 | PASS |
| V7 | 零边违反波次序 | 波映射 W1={1,2}/W2={3,4}/W3={5,6}/W4={7,8}/W5={9,10}；逐边 wave(u)≤wave(v)：跨波边全前向（P1/P2→P3/P4 W1→W2；P1/P2→P5 W1→W3；P1/P2→P7 W1→W4；P3→P8 W2→W4；P1→P9 W1→W5；P4→P9 W2→W5；P6→P10 W3→W5；P8→P10 W4→W5）；波内边 4 条（P1→P2/P5→P6/P7→P8/P9→P10）由 writer brief 固定（gpu/inference 先例）；章级前瞻 1.1→3.4/2.1→3.1/4.4→9.3/1.4→8.1/3.4→8.2/5.2→7.3 全前向；recap 回指（9.3→4.4/5.3→2.3/6.2→5.3/7.2→1.2/8.3→6.3/10.2→8.3）全后向合法 | PASS |
| V8 | §6.3 覆盖全 6【重】章 | §4.4 列 2.4/3.3/5.2/7.2/8.2/9.1；§6.3 强制清单含 2.4 DRF/3.3 checkpoint/5.2 break-even/7.2 干扰/8.2 fleet/9.1 隔离（+2.1 gang 命题）→ 6/6 覆盖 | PASS |
| V9 | §5【重】标注恰 6 处 | grep【重】：L241(2.4)/L264(3.3)/L317(5.2)/L370(7.2)/L393(8.2)/L409(9.1)，无多无少；§4.4/§4.6 事实密集章列两处一致（1.1/1.4/3.1/4.1/5.1/5.4/6.1/8.1/9.2/10.x） | PASS |
| V10 | §4.3 符号表内部一致 | 逐行核：$N$ 参数量/$n$ rank/$n_{\mathrm{GPU}},n_{\mathrm{node}}$ fleet/$\rho$ 排队独占（收敛比→$r_{\mathrm{sub}}$ 或文字）/$u_{\mathrm{GPU}}$（禁裸 $u$；$u_{\mathrm{quota}}$/$u_P,u_D$ recap 分别声明）/$q$ TTFT 预算（配额→$q_{\mathrm{quota}}$）/$T$ 序列长（checkpoint→$T^{\ast}/\tau_{\mathrm{ckpt}}$）/$G$ 时间占比 vs $\mathcal{G}$ 吞吐/$p_{\mathrm{fail}},\lambda_{\mathrm{fail}}$（禁混 gpu per-flit $p$）/$p_{\mathrm{prio}}$/$s_i$ DRF/$M,\alpha,\beta$ 通信章首声明/bytes 不占字母/$t_{\mathrm{boot}},m_{\mathrm{overhead}},t_{\mathrm{load}}$ 局部——表内无双重赋值；混场章列 2.3/5.2/7.1/8.2/8.3/6.3 含 issue 2 要求扩的 4 章。**表外残留**：§5 7.1 裸 $u$（S2-1） | PASS（表内）/ S2-1（表外） |

### 站点/lint/STYLE_GUIDE（V11-V23）

| # | 抽查项 | 证据 | 结论 |
| --- | --- | --- | --- |
| V11 | refsMin:50 地板抛错 | build-content.mjs L239-240 `if (refCount < dim.asserts.refsMin) throw`；W0 {0,0,refsMin:50} 需 references ≥50 条（gpu W0 种 59 先例：gpu-w0-sources.md L7「groups 11 entries 59」） | 吻合 |
| V12 | references 硬读无 try-catch | L229 `readFileSync(path.join(SRC,'references.md'))` 裸读 → 须先于 DIMENSIONS 条目存在（spec §8 逐字一致） | 吻合 |
| V13 | Part 目录缺失跳过 | L129-135 try/catch readdirSync + L136 `files.length===0 continue` → W0 0 章 0 Part 可过 | 吻合 |
| V14 | live=chapterCount>0 无开关 | index.astro L26-28 `chapterCount(key)>0`；[dim]/index.astro getStaticPaths L9-11 filter chapters>0 → W1 自动上线 | 吻合 |
| V15 | DIMENSION_ORDER 已含 cluster | dimensions.mjs L211 `['models','training','inference','gpu','cluster']` | 吻合 |
| V16 | FORTHCOMING.cluster 移除成死代码 | index.astro L29 `DIMENSIONS[key] ?? FORTHCOMING[key]…` → DIMENSIONS.cluster 存在后 fallback 不触发；现 FORTHCOMING.cluster scope「K8S、容器、Agent Sandbox：平台编排层」（L215-217）与 spec 现状描述一致 | 吻合 |
| V17 | UI 12 字段三处 astro 硬读 | gpu 对象 12 字段（key/zh/orderLabel/scope/lede/ledgerNote/depNoteShort/depNote/prereqs/prereqNote/firstChapter/graph）；硬读三处：index.astro L134（liveDims 内，W1 起）、[dim]/index.astro L15、DependencyGraph.astro L10 → 缺失 W1 TypeError（spec 断言准确；W0 cluster 非 live 不触发 L134） | 吻合 |
| V18 | figure-kit dim-agnostic | build-content L14-21 自动 import figures/*.mjs、L29 `f.dim ?? 'models'` 注册 sceneByBlock；figure-kit.mjs 无 dim 引用（grep 空）→ cluster-pNN.mjs dim:'cluster' 零 registry 工作 | 吻合 |
| V19 | lint cluster 分支计划 | lint-chapter.sh L12-18 case 四维度 + `*) refs=""`；usage L2 `<models\|training\|inference\|gpu>` → 加 `cluster/*) refs="cluster/references.md"` + usage 同步即完成（spec §4.5 逐字吻合）；注意未加分支时 cluster 落 `*) refs=""` 致检查 4 静默跳过 | 吻合 |
| V20 | STYLE_GUIDE 泛化计划 | 现文件四维度行文：标题 L1「四维度适用」、序言 L3 豁免句列 training/inference/gpu、适用范围 L5、§10 L152 四 spec 指针、§11 L168 usage → spec §4.5 五处泛化点逐一对应（gpu W0「恰 5 行」先例：gpu spec L564） | 吻合 |
| V21 | 168 章回归 | 51+39+37+41=168（build-content asserts）；spec §4.5「168 章回归通过才算改造完成」✓ | 吻合 |
| V22 | R2 规则吻合 | R2 sheet §3 表 R2-1…R2-12 逐条对 spec §4.6 描述一致；§4 习题四档[10]/[20]/[30]/[40]、≥1[10]/[20]、≤1[40]带(a)(b)(c)、难度非递减、校验锚、≥1 题证命题（§4.3 规则 4）——spec §1/§4.6 逐字吻合 | 吻合 |
| V23 | rubric severity | rubric A/B/C = S1/S2/S3；STYLE_GUIDE §10 L159 定义（S2 含 convention 冲突/协议缺口）→ 本报告 S2-1/S2-2 定级依据 | 吻合 |

### 指针盘点与兄弟维源（V24-V40）

| # | 抽查项 | 证据 | 结论 |
| --- | --- | --- | --- |
| V24 | 预盘点 16 行行号逐行核 | gpu 11.1 L22/L261/L306、gpu 11.2 L21、gpu 11.3 L21/L45/L48/L295/L335、gpu 10.1 L13、gpu 10.2 L134/L150、gpu 9.3 L13/L204、inference 5.3 L405 —— sed 逐行输出含「归 cluster」指针 ✓；inference 8.5 L162「训练侧弹性编排…归 training 维度」（无 cluster 字样，spec 单列特殊项正确）✓ | 16/16 准确 |
| V25 | 广扫完整性 | `grep -rn cluster --exclude=references.md --exclude=README.md` 全兄弟维 34 文件命中分类：CUDA thread block cluster（gpu 1.x/2.3/3.x/4.4/5.2/6.3/7.2 等）/论文标题 key megatron-cluster/系统描述 cluster manager（inference 8.4/8.5/9.1/2.4）/历史重判注（gpu 7.2/8.3/9.2/10.4、inference 7.4）——**无预盘点外活指针**；行内容过滤会误丢 gpu 9.3 L204（含 refs 链接）与 gpu 10.2 L150（混合行）→ S3-5 执行注 | 完整 |
| V26 | training 7.4 练习 3 | L176 逐字「3.（计算 · [30]）MTBF 的规模律…作业级 MTBF ≈ M_1/d…(b) 外推到 d=131072（8 倍）…校验：(b) 的作业级间隔应恰好缩到八分之一」 | 实存 |
| V27 | training 7.4 §6 straggler | L121 节标题「## 6. 容错：MTBF 账与最优 checkpoint 间隔」；L129 straggler 侦测、L131「检测→定位→隔离替换→恢复…每一环的时延都直接进 R」 | 实存 |
| V28 | training 4.4 §5 MFU | L100「## 5. MFU：定义与三家口径」、L105 式 (2) MFU=6N·tok/s÷dense 峰值 | 实存 |
| V29 | gpu 9.3 §7 straggler | L188 节标题「## 7. GPU 侧影响账」、L194 max 语义 16 rank 37.5→75ms | 实存 |
| V30 | gpu 10.1 ρ=收敛比 | L11 符号声明逐字「ρ = 收敛比（oversubscription ratio）」 | 实存 |
| V31 | gpu 11.3 per-flit p | 命题 3（L189-197）E[K]=1/(1-p)、BW_eff=BW(1-p)，p=每 flit 独立出错概率 | 实存 |
| V32 | inference 8.5 u=quota | L86 命题 2（u_max<1）、L112-116「quota 利用率高于 0.8 时禁止 scale-in」（doc L257 逐字） | 实存 |
| V33 | inference 9.1 u_P/u_D | L16「GPU 时价 u_P=u_D=2 USD/GPU-hour（教学假设）」、L226-232 式 (12) | 实存 |
| V34 | inference 9.3 §4/§5 | L97-103 命题 1「2r<s」GPU·时间判据 + 式 (4)；L146 max_off_policy_threshold 默认 8 | 实存 |
| V35 | training 8.5 §4/练习 2/§5/§6 | L79 节标题「## 4. 权重同步」、L81-87 式 (2) 同步下界命题；L209 练习 2(c)「同步成本÷k、staleness 随 k 涨」；L138 §5 off-policy、L152 §6 veRL 走读 | 实存 |
| V36 | training 7.4 §4 staging | L86 节标题「## 4. 写盘 stall 与异步 checkpoint」、L88-107 两段（D2H 阻塞段+后台 upload）、写盘下界 2.8s | 实存 |
| V37 | training 7.3 中断统计 | L65「466 次…47 次计划内…419 次意外…约 78% 硬件…90% 以上有效训练时间」、L203 总结行 | 实存 |
| V38 | training 9.5 RLVR | §1 规则验证器/代码沙箱单测/verl math_verify 走读/L39 30s 超时护栏 | 实存 |
| V39 | gpu W0 refs 59 先例 | gpu-w0-sources.md L7-8「groups 11 entries 59 … P1=9/…=59」 | 实存 |
| V40 | gpu seam 抽查 | gpu 11.2 §9 DCGM（L274 节标题 + field 1001）/11.1 供电（10.2kW/120kW）/7.2 §5 NUMA min（L79）/inference 2.4 CRAQ（L137） | 实存 |

### 一手网络核查（V41-V56；curl，WebFetch 被挡；raw.githubusercontent SSL reset/api.github.com 限流 → GitHub HTML/tree/releases 通道）

| # | 项 | 来源 | 关键逐字/结果 |
| --- | --- | --- | --- |
| V41 | Firecracker paper 标题/作者/venue | usenix.org/conference/nsdi20/presentation/agache + nsdi20-paper-agache.pdf（pdftotext） | 标题/8 作者/NSDI'20 pp419-434（§2.1）；BibTeX 漏 Florescu 以 PDF 为准 |
| V42 | Firecracker 启动/内存/密度 | paper §1 L125-127 / 结论 L1316-1331 / §5.2 L1150-1153 | "<5MB"/"<125ms"/"150 MicroVMs per second per host"/"around 3MB"/QEMU 131MB/CH 13MB/"thousands … 3% on memory"/"20x … 10x" |
| V43 | Firecracker warm pool Little's law | paper §4 L777-787 | "pool size is the product of creation rate and creation latency … one pooled MicroVM … every 8 creations per second" |
| V44 | Firecracker site + version + jailer | firecracker-microvm.github.io；github releases/latest；docs/design.md（rawLines） | "<125ms"/"150 … per second per host"/"<5 MiB overhead per VM"/"5 emulated devices"；v1.18.0；jailer/seccomp 逐字 |
| V45 | gVisor 组件/platform/开销 | gvisor.dev architecture_guide intro/platforms/performance/security | "Sentry"/"never passes through any system call to the host"/systrap 默认 mid-2023/ptrace 弃用/structural vs implementation costs |
| V46 | gVisor version/repo 迁移 | github.com/google/gvisor/releases/latest 重定向 | gvisor/gvisor release-20261123.2；CNCF sandbox（docs 页脚） |
| V47 | Kata version/架构 | github releases/tag/4.4.0；katacontainers.io | 4.4.0（2026-11-17）；"speed of containers, security of VMs"/"second layer of defense" |
| V48 | agent-sandbox | github kubernetes-sigs/agent-sandbox README + releases/latest | SIG Apps；Sandbox/SandboxTemplate/SandboxClaim/SandboxWarmPool；v1.0.12；K8S 1.25+/1.29+；RuntimeClass 委托 |
| V49 | E2B | github e2b-dev/E2B + e2b-dev/infra README；releases/latest | python-sdk 2.66.0；Firecracker snapshot resume/userfaultfd/CoW/nftables egress/pause/fork≤100 |
| V50 | SandboxFusion | github bytedance/SandboxFusion README | Code Runner + Online Judge；docs bytedance.github.io/SandboxFusion |
| V51 | Slurm | slurm.schedmd.com/documentation.html | 官方 SchedMD；Version 26.11 |
| V52 | PSS | kubernetes.io/docs/concepts/security/pod-security-standards/ | 三档逐字；内置 PodSecurity admission；FAQ sandboxed Pods |
| V53 | RuntimeClass | kubernetes.io/docs/concepts/containers/runtime-class/ | "Stable since Kubernetes v1.20"；node.k8s.io/v1；perf-vs-security 动机逐字 |
| V54 | DRF | usenix.org NSDI'11 页 | 标题 + Ghodsi/Zaharia/Hindman/Konwinski/Shenker/Stoica（Berkeley）；无 arXiv |
| V55 | FC snapshot docs | github tree docs/snapshotting | snapshot-support.md/handling-page-faults-on-snapshot-resume.md/versioning.md/snapshot-editor.md 存在；**restore 数字未取到（blob Unicorn/SSL 超时）→ 留 W5**；paper grep snapshot 空 |
| V56 | K8S docs 版本 | kubernetes.io 页头 | v1.37（章脊 pin 候选） |

### 其余（V57-V60）

| # | 项 | 证据 | 结论 |
| --- | --- | --- | --- |
| V57 | 35 章文件名 regex | 全部文件名匹配 build-content L131 `/^\d{2}-[\da-z-]+\.md$/`（小写/数字/连字符，逐一目检）；Part 目录名 §3↔§5 一致 | PASS |
| V58 | commit gate 4 文件 | git status 恰 4 个 models/10-audio-speech 修改（other-session）+ spec §6.5「不 commit」一致；spec gitignored（不在 status）✓ | 吻合 |
| V59 | 根 README 现状 | L15 cluster 占位行、L38 项目状态逐维计数（51/39/37/41）；聚合 168/39 在 manifest/og（og-card L29）→ W6 更新路径可行 | 吻合 |
| V60 | cluster/README.md | 已存在占位（gpu W0 建，23 行，scope 平台编排层）→ W0 重写（S3-4 措辞） | 吻合 |

**覆盖率**：spec 全文 602 行逐节读；P9-P10 三章大纲逐行核 + 全部 ⟨verify⟩ 项一手核（除 FC snapshot restore 数字留 W5，已显式登记）；设计算术 10 项全核；站点代码 8 文件逐条对；兄弟维 recap 源 15 处本地逐行核；指针 16 行全核 + 广扫 34 文件分类。数学重推导 9.1(a/b/c)/9.2(三账)/9.3 全独立做。

---

## 8. 修复清单（供 controller）

1. **S2-1**：§5 7.1 L365 裸 $u$ → $u_{\mathrm{GPU}}$（两处），$C$ 章首声明；§9 风险 7 措辞同步。
2. **S2-2**：§6.3 L485 + §4.4 L147 抽查枚举补 9.2（warm pool Little's law/snapshot/密度）+ 9.3（reward 吞吐）；9.2 大纲「预启动数×请求到达率→冷启动避免率」改「池深 $W$ vs $\lambda\cdot t_{\mathrm{replenish}}$（Little's law，锚 Firecracker NSDI'20 §4）」。
3. **S3-1**：9.1 删/移 warm pool break-even → 9.2（recap 5.2 结构）。
4. **S3-2**：8.2 goodput 分解改互斥占比项（重启归一化、与故障损失不重叠）。
5. **S3-3**：10.1 闭环时延账补 recap 3.4/8.1 声明。
6. **S3-4**：状态行 L4 更新（builder-check 已完成）；§3「W0 建」→「W0 重写」。
7. **S3-5**：§6.1 补非 arXiv 锚点人工 refs 核句；§2 扫描补文件级排除 + 混合行处理。
8. **S3-6**：9.1 补 systrap 默认/ptrace 弃用注；refs 用 gvisor/gvisor。
9. **研究种子**（§3 表）灌入 spec 附录/r6 报告，销 9.1/9.2/10.3 相关 ⟨verify⟩；FC snapshot restore 数字 + gVisor Δt 官方数字留 W5 research pass（本次网络通道受限已登记）。

—— D 路 evaluator，2026-11-29（fresh context，独立一手核查，无 subagents，无 commit，spec 只读）
