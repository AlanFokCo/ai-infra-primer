# 9.2 K8S Sandbox 编排（K8S Sandbox Orchestration）

> 隔离边界画好了（9.1），接下来的问题是批量运营：沙箱怎么在 K8S 上被批量创建、认领、快照、恢复、销毁。本章讲清 agent-sandbox 为什么是 orchestrator 而不是隔离实现、SandboxWarmPool 怎么用 Little's law 定尺寸、burst 300 claims/s 与 sustained 70-85/s/pool 为什么差一个量级、温池什么时候比冷启动划算，并给出快照恢复时间、并发密度、配额与 egress 控制、K8S 调度/运行时接线的完整计算 | 前置：9.1（隔离机制/RuntimeClass/快照安全边界）、5.2（冷启动分解与 break-even 方法）、2.2（配额准入）已讲过；下游 9.3（RL 沙箱吞吐）、10.2（RL 参考架构） | 锚点：[Kubernetes SIGs, agent-sandbox-repo](../references.md)（教学参照，v1.0.12 / API v1beta1）、[Kubernetes SIGs, agent-sandbox-docs](../references.md)（[C] 官方规格披露·一手权威）、[E2B, docs](../references.md)（[C]）、[E2B, runtime-repo](../references.md)（教学参照）、[Agache et al., 2020](../references.md)（[A]，NSDI'20）、[Firecracker, repo](../references.md)（教学参照，v1.18.0）、[AWS, SnapStart](../references.md)（[C]）、[E2B, Vera blog](../references.md)（[C] 企业披露）、[Kubernetes, runtime-class](../references.md)（[C]）、[Kubernetes, resource-quotas](../references.md)（[C]）——版本与数值 2026-11-29/30 一手核实

## 1. 三个问题与本章设定

一个 RL 训练循环每秒要 45 个代码执行沙箱，冷启动一个 Pod 要 42-50 s——等不起。等不起就要预启动，于是有三个可以算清的问题：

1. 预启动多少个沙箱放在池里才够，Little's law 怎么定尺寸（§3，命题 1）？
2. 池子每秒补货 70-85 个、认领却可能突发 300 个，这两个速率为什么差一个量级、各受什么限制（§3.2）？
3. 预启动的池子闲着也烧资源，什么条件下它比「来一个冷启动一个」更划算（§5，命题 2）？

本章回答：沙箱生命周期由谁编排（§2），池子怎么定尺寸、怎么补货（§3），快照怎么把恢复移出冷启动关键路径（§4），池子的经济性怎么算（§5），单 host 塞多少、配额与 egress 怎么管（§6/§7），K8S 怎么接线（§8）。

**内容边界**：本章只讲编排原语、容量计算、配额与 egress 的防御性配置——NetworkPolicy 禁哪些网段、token 怎么不进沙箱、快照唯一性怎么保。**不讲任何攻击与逃逸技术**，威胁模型只读边界构成与责任划分。

**本章设定**（数值条件在此一次声明，换设定处另给一句原因）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台版本 | agent-sandbox v1.0.12（controller 1.0.x）/ API agents.x-k8s.io/v1beta1；K8S v1.37；Firecracker v1.18.0；E2B SDK e2b@2.66.0 | [Kubernetes SIGs, agent-sandbox-repo](../references.md) + [E2B, runtime-repo](../references.md)，2026-11-29 核实 |
| 池计算设定 | $\lambda$ = 45 claims/s； $t_{\mathrm{boot}}$ = 46 s（官方 cold 42-50 s p50 区间中点，教学中点声明）；沙箱 request 0.1 vCPU（教学值） | [Kubernetes SIGs, agent-sandbox-docs](../references.md) performance-tuning.md（45/s Poisson 为 kops 1.35.6 PR-level；cold 42-50 s 为 GKE 1.36.2） |
| 成本设定 | $c_{\mathrm{idle}}$ 由教学价 0.05 USD/vCPU-hour × 0.1 vCPU 折每秒； $P_{\mathrm{cold}}$ = 0.0001 USD/次（教学货币化，方法见 5.2 的 $P$ ） | 教学假设，显式标注，非市场报价 |
| 密度计算 | 另取 E2B 默认 2 vCPU / 512 MiB 与 Firecracker 默认 1 vCPU / 128 MiB（官方默认规格；§6 换设定的原因：密度计算量的是官方默认沙箱规格，不是池计算设定的 0.1 vCPU）；算例节点 48 核 / 384 GiB（与 9.1 一致） | [E2B, docs](../references.md) + [Firecracker, repo](../references.md) |
| 恢复计算 | $t_{\mathrm{state}}$ / $t_{\mathrm{map}}$ / $N_{\mathrm{crit}}$ / $t_{\mathrm{fault}}$ 取教学参数（§4 逐处标注）；冷启动锚 125 ms 为 Firecracker minimal boot 官方值 | [Firecracker, repo](../references.md) + 教学构造 |

符号声明（本书符号约定 §4.3）： $\lambda$ = claim 到达率（claims/s，排队到达语义在 inference 1.3/9.1 讲过，本章只用 Little's law 恒等式，不重推 M/M/1/Kingman）； $t_{\mathrm{boot}}$ = 沙箱创建延迟（s，9.1 已定义；**条件注：本章取 K8S Pod 冷启动 42-50 s，区别于 9.1 §5 Firecracker microVM boot 125 ms——前者含调度+拉镜像+运行时+ready，后者只是 microVM 创建，同公式不同层**）； $K_{\mathrm{pool}}$ = 温池（warm pool）尺寸（个）； $h$ = 命中率（0-1）； $r_{\mathrm{refill}}$ = 补货速率（个/s）； $B_{\mathrm{batch}}$ = 补货批大小； $L_{\mathrm{watch}}$ = watch 滞后（s）； $n_{\mathrm{pools}}$ = 池数（区别于 rank 数 $n$ ）； $c_{\mathrm{idle}}$ = 每沙箱每秒闲置资源成本（USD/s）； $P_{\mathrm{cold}}$ = 每次冷启动罚（USD，教学货币化，方法见 5.2 的 $P$ ）； $o$ = CPU 超卖比； $C_{\mathrm{node}}$ = 节点核数（记法与 7.2 一致）； $v_{\mathrm{cpu}}$ / $m_{\mathrm{sandbox}}$ = 每沙箱 vCPU / 内存（MiB）； $m_{\mathrm{node}}$ / $D$ = 节点内存 / 密度（9.1 已定义）； $t_{\mathrm{state}}$ / $t_{\mathrm{map}}$ / $N_{\mathrm{crit}}$ / $t_{\mathrm{fault}}$ = 恢复分解四项（§4）； $t_{\mathrm{cold}}$ / $t_{\mathrm{restore}}$ = 冷启动 / 恢复时间（5.2 已定义）。

符号区分（本书符号约定 §4.3）：全书 $\rho$ 表示排队利用率、 $u_{\mathrm{GPU}}$ 表示 GPU 利用率、 $C_{\mathrm{cap}}$ 表示在线 request 容量（7.1）、 $q_{\mathrm{quota}}$ 表示配额。同一字母在不同章指不同的量，下标把它们分开： $u$ 加下标标明是哪种资源的利用率， $C$ 加下标标明是容量而不是并发。本章配额直接用文字 quota，字节数直接写「字节」。

与相邻章节的分工：9.1 的隔离边界命题、三个来源的数值、快照安全边界（多次 resume insecure / VMGenID 只 reseed 内核 PRNG）本章直接引用，不重推；5.2 的冷启动分解 $t_{\mathrm{cold}} = t_{\mathrm{sched}} + t_{\mathrm{image}} + t_{\mathrm{load}} + t_{\mathrm{warm}}$ 与 break-even 的 per-cycle 成本对比方法也只引用结论；inference 1.3 的排队计算只取 Little 恒等式。本章的重点是 warm pool 的 Little 定尺寸、两 regime break-even 与快照恢复分解。代码只到配置级（Sandbox CRD / WarmPool / NetworkPolicy 片段）。

数值来源：全部为官方披露或显式标注的教学假设；书中「实测」指讲机制并引官方披露（本书验证约定 §6.2）。教学配置一律标「教学用，非生产配置」。

## 2. agent-sandbox：orchestrator，不是隔离实现

agent-sandbox 自己实现隔离吗？不。README Scope note 逐字（[Kubernetes SIGs, agent-sandbox-repo](../references.md)，教学参照，v1.0.12）：

> "Agent Sandbox is a sandbox orchestrator. It delegates low-level container isolation to secure 'Sandbox Runtimes' (like gVisor or Kata Containers) by managing Pods configured to use these runtimes (via RuntimeClass)."

所谓沙箱编排器（sandbox orchestrator），是指管沙箱的身份、生命周期、池化与认领的控制面，**隔离本身委托给 RuntimeClass 指向的运行时**（9.1 §6 的接线）。项目状态：SIG Apps 子项目，controller 1.0.x / API 仍 v1beta1（agents.x-k8s.io/v1beta1）；K8S 1.25+（CRD CEL validation），1.25-1.28 须保持 CustomResourceValidationExpressions gate，1.29+ recommended。四个 CRD 分工：

| CRD | 职责 | 关键语义 |
| --- | --- | --- |
| Sandbox | 核心：single stateful pod + stable identity | hostname/网络稳定 + persistent storage + 生命周期（创建/scheduled deletion/**pausing/resuming**） |
| SandboxTemplate | 可复用模板 | 预置 runtimeClassName / resources / securityContext，enforcement 入口 |
| SandboxClaim | 从温池认领 | claim 绑定一个已 Ready 的 warm pod |
| SandboxWarmPool | 预启动池（first-class） | 维护一组 pre-warmed 副本供 claim 认领 |

所谓温池（warm pool），是指由 controller 预启动并维护的一组 Ready 沙箱副本：claim 到来时直接绑定一个、再异步补货一个，把创建延迟移出认领关键路径。**温池是 first-class CRD**，不是「自己写个 Deployment 预启动」的民间方案——池的尺寸、补货、认领绑定都由 controller 调谐。

RL 动机官方逐字："Reinforcement Learning (RL) & Evaluation: High-throughput, isolated execution sandboxes for training and evaluation loops (e.g., SWE-bench, R2E-Gym, Ray/RLlib) with low-latency warm-pool claims."（9.3 的 RL 沙箱吞吐计算在此接口上展开）。

生命周期四态：创建（冷启动或 warm adoption）→ 运行 → pause/resume（core 已有，state 存 persistent storage）→ 销毁（scheduled deletion）。**自动** suspend/resume 是 roadmap Planned（§8），勿把 desired characteristics 当已实现。

Sandbox Router（optional）是 HTTP 反向代理，官方定位："useful for ... runtime environments (like Kata Containers and gVisor) where direct pod port-forwarding is unavailable"——换了内核边界后直接 port-forward 不可用，Router 补这条数据路径。

防御性配置（只读校验规则，不展开攻击）：X-Sandbox-ID 校验 + 严格目标格式 `<id>.<namespace>.svc.<cluster-domain>`；X-Sandbox-Pod-IP 须 IP literal 且禁 local/restricted 类（含 169.254.169.254）；caveat：default authorizer 是 AllowAll（Python client 兼容），v1.0.12 里 IP-class check 是唯一 SSRF 防线，生产建议自定义 authorizer。SDK：Go sigs.k8s.io/agent-sandbox/clients/go/sandbox；Python pip install k8s-agent-sandbox（SandboxClient().create_sandbox(warmpool=..., namespace=...)）。

> **说明**：orchestrator 与 runtime 的分工是「策略与机制分离」的沙箱版——agent-sandbox 管「要几个、什么时候要、给谁」（策略），gVisor/Kata 管「怎么隔开」（机制，9.1）。所以换隔离强度不改编排代码，只改 SandboxTemplate 的 runtimeClassName；反过来，编排层的池化/认领也不因运行时不同而变。

## 3. 温池容量与命中率：Little's law

预启动多少个才够？先给结论：**稳态下温池尺寸 = 到达率 × 创建延迟**，这是 Little's law 在池子系统上的直接应用，不是经验值。分三步：把温池看成一个「进入（补货）→ 离开（认领）」的子系统，用 residence 下界 + Little 恒等式定尺寸，再分 burst/sustained 两 regime 读官方 benchmark。关键一步是「每个沙箱在池里至少待满一个创建延迟」。

```
温池认领-补货流水线（steady state，Little's law）
 claim 到达 λ ──→ ┌─────────────────┐ ──绑定──→ 沙箱在用
                  │ Ready 池 K_pool │
                  └────────┬────────┘
                           │ drain 一个 → 触发补货一个
                           ▼
                  ┌─────────────────┐
                  │ 补货流水线      │  创建 t_boot（冷启动 42-50 s）
                  │ 在制 = λ×t_boot │
                  └────────┬────────┘
                           └──→ 回 Ready 池
 burst regime：只 drain 不补货，h = min(1, K_pool/B_burst)
 sustained regime：补货须跟上，r_eff × n_pools ≥ λ（式 (2)）
```

**命题 1**（温池定尺寸，Little's law）。设 claim 到达率 $\lambda$ （steady state，补货速率匹配），沙箱创建延迟 $t_{\mathrm{boot}}$ ，则支撑温路径吞吐 $\lambda$ 所需的最小平均池尺寸（按平均值算；突发命中需另加安全库存，§3.1）：

$$
K_{\mathrm{pool}} = \lambda \cdot t_{\mathrm{boot}} \qquad (1)
$$

**证明**（三步：residence 下界 → Little → 取等条件）：

1. 每个沙箱从补货开始到可被认领，必须经历完整创建 $t_{\mathrm{boot}}$ ，故其在池子系统的平均停留 $W \ge t_{\mathrm{boot}}$ （创建不可跳过）。
2. steady state 下池子系统吞吐 = $\lambda$ （每个 claim 消耗一个、触发一次补货），由 Little's law 恒等式 $K = \lambda W$ （排队论恒等式，inference 1.3 排队计算的前提），得 $K_{\mathrm{pool}} = \lambda W \ge \lambda t_{\mathrm{boot}}$ 。
3. 当补货节奏恰好匹配认领（ready 等待 → 0）时 $W = t_{\mathrm{boot}}$ ，取等。∎

代入具体数字（Firecracker paper §4.1.2 原文例，[Agache et al., 2020](../references.md)，[A]，逐字）："at 125ms creation time, one pooled MicroVM is required for every 8 creations per second"—— $\lambda$ = 8/s、 $t_{\mathrm{boot}}$ = 0.125 s → $K_{\mathrm{pool}}$ = 8 × 0.125 = **1**。这就是 paper 的「每 8 creations/s 需 1 pooled VM」。

代入本章设定（ $\lambda$ = 45/s、 $t_{\mathrm{boot}}$ = 46 s）： $K_{\mathrm{pool}}$ = 45 × 46 = **2070** 个。条件注：两个例子的 $t_{\mathrm{boot}}$ 差 368×（125 ms microVM 创建 vs 46 s K8S Pod 冷启动），叠加到达率 8→45/s，池尺寸从 1 涨到 2070——**创建延迟是池尺寸的主导因子**，这正是快照/预启动要攻的量（§4）。

### 3.1 两 regime：burst 与 sustained

burst 300 claims/s 与 sustained 70-85/s/pool 为什么差一个量级？官方 benchmark 把温池路径分成两个 regime（[Kubernetes SIGs, agent-sandbox-docs](../references.md)，[C]，performance-tuning.md 逐字）：

| regime | 关键路径 | 官方数字 | 限制来源 |
| --- | --- | --- | --- |
| Burst warm adoption | 认领绑定（optimistic-lock claim binding + status update），**只 drain 不补货** | ~300 claims/s per cluster，p90 ≤ 200 ms（3600 claims / 12 s burst into 3700-replica pool） | etcd 写冲突 + watch 传播 |
| Sustained | 认领 + 并发补货 | ~70-85 sandboxes/s **per SandboxWarmPool** | per-pool workqueue 串行 + expectations gate + kube-scheduler 默认 --kube-api-qps=50（pod scheduling ~70/s 上限） |

burst 命中率计算（只 drain）： $h = \min(1, K_{\mathrm{pool}}/B_{\mathrm{burst}})$ ， $B_{\mathrm{burst}}$ = burst claim 数。代入官方例：3600/3700 = **97.30%**，池剩 100。burst 速率 3600/12 = 300/s 与官方 ~300 claims/s 互证。

sustained 的天花板不在认领而在补货：每池 workqueue 串行 + scheduler qps 50 → 单池 ~70-85/s，**要更高 sustained 吞吐只能分片多池**（§3.2）。

冷启动对照（GKE live 集群，k8s 1.36.2，20× e2-standard-16）：Pod cold-start ~42-50 s p50；warm adoption p50 **92 ms**（sustained-tuned，p90 182 / p99 376 ms；**kops k8s 1.35.6，e2-standard-16 control plane，45/s Poisson、4 pools**）——warm/cold 加速 42000/92 ≈ **456×** 到 50000/92 ≈ **543×**。

条件注：cold 42-50 s 含调度+拉镜像（GKE 1.36.2 条件），warm 92 ms 只是认领绑定（kops 1.35.6 条件），**两者跨环境，比值仅量级示意、非严格同环境对比**；k8s blog 另有「about a second」pod overhead 数字，条件不同（镜像/集群/是否含调度），**不能与 42-50 s 横比**。

> **坑**：把 burst ~300 claims/s 当 sustained 容量。触发条件：见官方 300/s 就以为单池能持续每秒补 300 个；现象：burst 是 drain 已 Ready 的池（不补货），sustained 受 per-pool workqueue + scheduler qps 限到 ~70-85/s，持续 300/s 会迅速 drain 池、后续 claim 撞 42-50 s 冷启动；规避：容量规划按 sustained 条件分片多池，burst 条件只用于「预蓄多少池扛突发」（命题 1 的 $B_{\mathrm{burst}}$ 用法）。

### 3.2 补货约束：watch-lag 与分片

补货速率不是设了就有效。官方 watch-lag 公式逐字（performance-tuning.md）：effective per-pool refill ≈ $\min(r_{\mathrm{refill}}, B_{\mathrm{batch}}) / L_{\mathrm{watch}}$ ，且要维持 $\lambda$ 须 $r_{\mathrm{refill}} \ge \lambda \cdot L_{\mathrm{watch}} / n_{\mathrm{pools}}$ ：

$$
r_{\mathrm{eff}} = \frac{\min(r_{\mathrm{refill}},\ B_{\mathrm{batch}})}{L_{\mathrm{watch}}} \qquad (2)
$$

**符号**： $r_{\mathrm{eff}}$ = 每池有效补货速率（个/s）； $r_{\mathrm{refill}}$ = 设定补货速率； $B_{\mathrm{batch}}$ = 批大小； $L_{\mathrm{watch}}$ = watch 滞后（s）。

代入官方例（ $r_{\mathrm{refill}}$ = 100、 $L_{\mathrm{watch}}$ = 15 s）： $r_{\mathrm{eff}}$ = 100/15 ≈ **6.67/s/pool**，4 池合计 26.67/s < 设定 $\lambda$ = 45/s → **池被 drain**。要维持 45/s、4 池、 $L_{\mathrm{watch}}$ = 15 s，须 $r_{\mathrm{refill}} \ge 45 \times 15 / 4$ = **168.75**/pool（对照不限速的情形：300/15 = 20/s，仍低于 45/s）。

分片经验律（官方）：sustained >~30 claims/s 或 pool >~500-1000 replicas → 多 pool 分片（**4×450 优于 1×1800**）+ --sandbox-warm-pool-concurrent-workers 匹配池数 + --sandbox-warm-pool-max-refill-rate（50-100/pool）。

两个失效条件要记住：

- **warm adoption 失效**：claim 设 spec.env 或 spec.volumeClaimTemplates → 必冷启动（无法对已运行 warm pod 施加这些字段）——模板化要把 env/volume 预置进 SandboxTemplate，别在 claim 时改。
- **write-behind 权衡**：window=250 ms 时 409 conflicts 5447→3077（官方 −44%）、burst p50 −13%、但 sustained p50 **+58%**——调优一个 regime 会伤另一个。GKE A/B 另给一个坑：replenish-delay 单独中性，组合下一次 transient timeout 致 pool drain → p90 205 s，官方逐字 "Do not enable this flag unless you can guarantee zero claim creation failures under load."

etcd 占用：每 Sandbox object ~10 KB（inlined podTemplate + managedFields），3700 池 ≈ 37 MB；默认 batch 300 并行 create 会 spike MVCC/watch ring——大池分批建，别一次 300 并行。

## 4. 快照恢复时间：把加载移出关键路径

冷启动 42-50 s 花在哪、快照怎么省？5.2 的分解 $t_{\mathrm{cold}} = t_{\mathrm{sched}} + t_{\mathrm{image}} + t_{\mathrm{load}} + t_{\mathrm{warm}}$ （调度+拉镜像+加载+预热）里，大头是加载与预热。快照路线把这两段**预先做完存成快照**，恢复时跳过。E2B 把这条路线走到底——创建即恢复，不再启动内核（[E2B, runtime-repo](../references.md)，教学参照，逐字）：

> "A sandbox is a resumed snapshot." ... "Creating a sandbox means restoring one, not booting a kernel."

所谓快照恢复（snapshot/restore），是指把预启动 VM 的 memory + disk + machine state 存成模板，创建沙箱时恢复它而非启动内核。E2B 架构四件套：

- **userfaultfd lazy pages**：内存页按 page fault 懒加载。
- **CoW rootfs**：copy-on-write overlay over read-only image。
- **控制面/数据面永不混合**："Control plane and data plane never mix"，orchestrator 每 node 拥有 Firecracker process/netns/block/cgroup，sandbox 流量 edge→node 不经 API。
- **per-sandbox nftables egress firewall + SNI/Host domain allow/deny**（§7）。

pause = memory+disk diff against template → 对象存储；resume 优先有缓存的 node；idle auto-pause；流量透明唤醒。官方逐字："Fresh creates, resumes after a pause, and forks all take the same path."——创建/恢复/fork 同一条路径。**fork**：从活沙箱原地 checkpoint 起新沙箱，**每请求至多 100 个**，原沙箱继续运行。快照形态两种：memory+filesystem（默认，resume 保留进程与变量）与 **filesystem-only mode**（更轻的快照，resume 时 reboot；旧 keepMemory:false 形式已弃用，[E2B, docs](../references.md)，[C]）。

恢复时间怎么算？分三步：拆恢复关键路径三项，对比冷启动，再算懒加载的总页成本去哪了。关键一步是 **MAP_PRIVATE + CoW 使映射建立与 guest 内存大小无关**（9.1 §5 讲过：Firecracker restore 用 MAP_PRIVATE mapping + CoW anonymous，on-demand page load）——地址空间映射是 O(1) 的 VMA 建立，页内容按需填。

$$
t_{\mathrm{restore}} = t_{\mathrm{state}} + t_{\mathrm{map}} + N_{\mathrm{crit}} \cdot t_{\mathrm{fault}} \qquad (3)
$$

**符号**： $t_{\mathrm{state}}$ = state file 加载（ms）； $t_{\mathrm{map}}$ = 地址空间映射建立（ms）； $N_{\mathrm{crit}}$ = 关键路径触达页数； $t_{\mathrm{fault}}$ = 单页填充延迟（ms）。

教学代入（逐处标注： $t_{\mathrm{state}}$ = 5 ms、 $t_{\mathrm{map}}$ = 1 ms、 $N_{\mathrm{crit}}$ = 50 页、 $t_{\mathrm{fault}}$ = 20 µs（page cache 源）均为教学参数；冷启动锚 125 ms 为 Firecracker minimal boot 官方值，init 200 ms / warm 500 ms 为教学加项）： $t_{\mathrm{cold}}$ = 125 + 200 + 500 = **825 ms**； $t_{\mathrm{restore}}$ = 5 + 1 + 50×0.020 = **7 ms** → 加速 825/7 ≈ **117.9×**。若页源是 NVMe（ $t_{\mathrm{fault}}$ ≈ 70 µs，量级参照 paper §5.3 「4kB read 仅比 native 慢 49 µs」）， $t_{\mathrm{restore}}$ = 5 + 1 + 50×0.070 = 9.5 ms → 86.8×。

**懒加载的代价不是消失了，是摊到执行期**：128 MiB guest = 32768 个 4 KiB 页，全触达总页成本 32768×20 µs = 655.36 ms（page cache 源），但这 655 ms 分散在沙箱整个执行期、不在创建关键路径上——官方代价是「memory file 须留存整个 resumed 生命周期」（9.1 §5 逐字）。

跨域结构印证（5.2 §6 讲过，不重推）：llm-d Pod Snapshot Qwen3-32B/H100 冷启动 277.4 s → restore 18.0 s（15.4×），大头 download+load 129.8 s + engine init 72.4 s 被快照跳过——GPU serving 与 microVM 两个域同一结构。

式 (3) 是教学结构模型，官方披露的恢复延迟数字则**必须按层分离**——Firecracker 本体没有 restore 延迟数字披露，数字来自外部平台的条件披露（[Firecracker, repo](../references.md)，snapshot-support.md 只有定性锚）：

| 层 | 数字 | 条件 | 来源 |
| --- | --- | --- | --- |
| Firecracker 本体 | 无数字披露 | 定性："very fast snapshot loading times"，memory file 留存全生命周期 | [Firecracker, repo](../references.md) snapshot-support.md |
| AWS Lambda SnapStart | sub-second（optimal） | 逐字 "from several seconds to as low as sub-second, in optimal scenarios"；含 Lambda 缓存/加密/运行时层，**非 FC 本体直接 resume**；provisioned concurrency double-digit ms 是 warm 常驻对照、非 restore | [AWS, SnapStart](../references.md)（[C]） |
| E2B × NVIDIA Vera | warm start 50 ms | Vera bare metal、**warm、sequential、低负载**（逐字 "These are not fleet-load latencies"）；command RT 3.8 ms；memory population 62.8 GB/s（逐字 "not complete sandbox startup"） | [E2B, Vera blog](../references.md)（[C] 企业披露） |
| agent-sandbox | warm adoption p50 92 ms | K8S 编排层 claim 绑定（**kops k8s 1.35.6 条件**，§3.1），非 microVM resume；与 GKE cold 42-50 s 跨环境，比值仅量级示意 | [Kubernetes SIGs, agent-sandbox-docs](../references.md) |

四层各量不同对象：FC 本体是机制（无数字）、SnapStart 是托管平台端到端（含平台层、optimal 条件）、Vera 50 ms 是特定硬件 warm sequential 低负载、agent-sandbox 92 ms 是 K8S 认领绑定。**冷启动对照也要同层**：FC 125 ms boot（minimal，9.1 §5）对 microVM 层，agent-sandbox cold 42-50 s（GKE）对 K8S Pod 层。

> **坑**：把 50 ms / sub-second 写成不带条件的「Firecracker snapshot restore = X ms」。触发条件：引恢复延迟不注层与条件；现象：Vera 50 ms 是 warm sequential 低负载企业披露、SnapStart sub-second 含 Lambda 平台层且限 optimal，两者都不是 FC 本体直接 resume 的微基准，把别层数字直接归给 FC 会误导选型（以为任何 host 直接 resume 都 50 ms）；规避：四层条件表（本节）逐数带层 + 条件，FC 本体只引定性锚。

fork 的时间对比与唯一性税。100 个沙箱从同一快照 fork vs 100 次冷启动：冷启动串行 100×825 ms = 82.5 s（教学），fork 串行 100×7 ms = 0.7 s（教学）——但**唯一性税**随之而来（9.1 §5 讲过）：Firecracker 官方「多次 resume 同一快照 = insecure」，VMGenID 只 reseed 内核 PRNG，应用层 unique identifiers/cached random numbers/cryptographic tokens 仍复制。所以 fork 出的 100 个沙箱若各自要唯一 token/随机种子，**应用层必须自己重生成**，不能靠快照机制保唯一。E2B fork 的「原沙箱继续运行」不豁免这条税。

> **说明**：快照恢复与温池是同一问题的两种解法——温池把创建**提前**（预启动等着认领），快照把创建**变短**（恢复代替启动）。E2B 两者都用（create=resume + idle auto-pause + 流量唤醒），agent-sandbox 温池预启动的是完整 Pod。创建延迟 $t_{\mathrm{boot}}$ 越小，命题 1 的池尺寸越小、命题 2 的池成本越低——这是两个命题共同的杠杆。

## 5. 温池 break-even：什么时候预启动比冷启动划算

池子闲着也烧资源，凭什么值得？方法来自 5.2（per-cycle 成本对比），但决策相反：5.2 问「要不要把闲置资源释放」（scale-to-zero），本章问「要不要预付闲置资源」（warm pool）——**互为镜像**。分四步：先算每 claim 摊到的池成本，再分 pipeline/sparse 两 regime 解 break-even，然后证边界连续，最后代入设定数值。关键一步是 **pipeline regime 里 $\lambda$ 会消掉**——break-even 是每 claim 比较，与到达率无关（只要补货跟得上）。

设每沙箱每秒闲置成本 $c_{\mathrm{idle}}$ （USD/s），每次冷启动罚 $P_{\mathrm{cold}}$ （USD，教学货币化）。pipeline regime（ $\lambda t_{\mathrm{boot}} \ge 1$ ）：池尺寸 $K = \lambda t_{\mathrm{boot}}$ （命题 1），每秒池成本 $K c_{\mathrm{idle}}$ ，每秒避免的冷启动罚 $\lambda P_{\mathrm{cold}}$ （全命中），每 claim 摊到的池成本：

$$
c_{\mathrm{claim}} = \begin{cases} t_{\mathrm{boot}} \cdot c_{\mathrm{idle}} & \lambda t_{\mathrm{boot}} \ge 1 \text{（pipeline）} \\ c_{\mathrm{idle}} / \lambda & \lambda t_{\mathrm{boot}} \lt 1 \text{（sparse，} K=1 \text{）} \end{cases} \qquad (4)
$$

快速代入（成本设定 $t_{\mathrm{boot}}$ = 46 s、 $c_{\mathrm{idle}}$ = 1.389×10⁻⁶ USD/s）：pipeline 每 claim 成本 46 × 1.389×10⁻⁶ = 6.389×10⁻⁵ USD；sparse 在 $\lambda$ = 0.005/s 时每 claim 成本 1.389×10⁻⁶/0.005 = 2.778×10⁻⁴ USD——流量越稀，单个温沙箱摊到每 claim 的闲置成本越高。

**命题 2**（温池 break-even 两 regime）。温池比全冷启动划算的条件：pipeline regime 为 $P_{\mathrm{cold}} \gt t_{\mathrm{boot}} \cdot c_{\mathrm{idle}}$ （与 $\lambda$ 无关）；sparse regime 为 $\lambda \gt c_{\mathrm{idle}} / P_{\mathrm{cold}}$ （最小池 $K=1$ ）；两 regime 在 $\lambda = 1/t_{\mathrm{boot}}$ 处连续。

**证明**（三步：每 claim 净收益 → 两 regime 判据 → 边界连续）：

1. pipeline regime 每秒净收益 $\lambda P_{\mathrm{cold}} - K c_{\mathrm{idle}} = \lambda(P_{\mathrm{cold}} - t_{\mathrm{boot}} c_{\mathrm{idle}})$ ， $\lambda \gt 0$ 故符号由 $P_{\mathrm{cold}} - t_{\mathrm{boot}} c_{\mathrm{idle}}$ 定， $\lambda$ 消掉。
2. sparse regime $\lambda t_{\mathrm{boot}} \lt 1$ ，池最小取 $K=1$ （不能持有分数个沙箱），每秒净收益 $\lambda P_{\mathrm{cold}} - c_{\mathrm{idle}}$ ，正 iff $\lambda \gt c_{\mathrm{idle}}/P_{\mathrm{cold}}$ 。
3. 边界 $\lambda = 1/t_{\mathrm{boot}}$ 处，pipeline 每 claim 成本 $t_{\mathrm{boot}} c_{\mathrm{idle}}$ = sparse 每 claim 成本 $c_{\mathrm{idle}}/\lambda = c_{\mathrm{idle}} t_{\mathrm{boot}}$ ，两式相等，连续。∎

代入设定数值（成本设定： $c_{\mathrm{idle}}$ = 0.05 USD/vCPU-hour × 0.1 vCPU / 3600 = **1.389×10⁻⁶ USD/s**； $P_{\mathrm{cold}}$ = 0.0001 USD； $t_{\mathrm{boot}}$ = 46 s）：

| 量 | 数值 | 读数 |
| --- | --- | --- |
| pipeline 每 claim 池成本 $t_{\mathrm{boot}} c_{\mathrm{idle}}$ | 6.389×10⁻⁵ USD | 一个沙箱温一个创建时长的资源钱 |
| $P_{\mathrm{cold}}$ / 每 claim 成本 | 1.565× | 罚 > 成本，pipeline 划算 |
| sparse 阈值 $c_{\mathrm{idle}}/P_{\mathrm{cold}}$ | 0.01389/s = **50/h** | 到达率高于 50/h 才值得持 1 个温沙箱 |
| regime 边界 $1/t_{\mathrm{boot}}$ | 0.02174/s = **78.26/h** | 边界处两式连续 |
| $\lambda$ = 45/s：池成本 / 避免 / 净 | 10.35 / 16.2 / **5.85 USD/h** | 2070 池，净正 |
| $\lambda$ = 0.005/s（18/h）：净 | **−0.0032 USD/h** | 18/h < 50/h，sparse 不划算 |

逐行读： $\lambda$ = 45/s 远在 pipeline regime（45×46 = 2070 ≥ 1），每 claim 池成本 6.389×10⁻⁵ USD < 罚 0.0001 USD，净收益 5.85 USD/h——值得池。 $\lambda$ = 18/h 落在 sparse regime 且低于 50/h 阈值，持一个温沙箱的成本（ $c_{\mathrm{idle}}$ ）超过它避免的罚（ $\lambda P_{\mathrm{cold}}$ ），净负——不值得池，来一个冷启动一个。

条件注（全命中近似）：命题 2 按全命中算避免罚（ $\lambda P_{\mathrm{cold}}$ ），是收益上界。sparse regime 真实命中率受「补货是否赶在下一个 claim 前完成」影响，Poisson 到达下约 $e^{-\lambda t_{\mathrm{boot}}}$ ： $\lambda$ = 18/h 时 $e^{-0.23}$ ≈ 0.79，真实净收益比表中更负（「不划算」结论加强）；sparse 阈值 50/h 是乐观下界，真实阈值更高。pipeline regime 池尺寸充足（ $K = \lambda t_{\mathrm{boot}}$ ），全命中近似按平均值算成立。

**创建延迟的杠杆**：若 $t_{\mathrm{boot}}$ 是 Firecracker 125 ms 而非 46 s，pipeline 每 claim 成本降到 0.125×1.389×10⁻⁶ = 1.736×10⁻⁷ USD，阈值降 368×——**快启动让温池几乎总是划算**，这正是 microVM 路线对温池经济性的结构贡献（命题 1 池尺寸小 + 命题 2 每 claim 成本低，双重红利）。

> **坑**：以为「到达率越高越该池」是无条件结论。触发条件：把 pipeline regime 的「 $\lambda$ 消掉」误读成「任何 $\lambda$ 都划算」；现象：sparse regime（ $\lambda t_{\mathrm{boot}} \lt 1$ ）下池最小是 1 个整沙箱， $\lambda$ 太低时每秒摊到的成本 $c_{\mathrm{idle}}/\lambda$ 反而超过罚；规避：先判 regime（ $\lambda$ 对 $1/t_{\mathrm{boot}}$ ），sparse 用 $\lambda \gt c_{\mathrm{idle}}/P_{\mathrm{cold}}$ 判据（命题 2），别用 pipeline 判据套稀疏流量。

## 6. 沙箱并发密度：单 host 塞多少

单 host 能塞多少沙箱，受什么限？CPU 与内存两条约束取紧，再叠加创建速率约束。设节点 $C_{\mathrm{node}}$ 核、 $m_{\mathrm{node}}$ MiB，每沙箱 $v_{\mathrm{cpu}}$ 核 / $m_{\mathrm{sandbox}}$ MiB，CPU 超卖比 $o$ ：

$$
D = \min\left(\frac{o \cdot C_{\mathrm{node}}}{v_{\mathrm{cpu}}},\ \frac{m_{\mathrm{node}}}{m_{\mathrm{sandbox}}}\right) \qquad (5)
$$

**符号**： $D$ = 单 host 沙箱密度（9.1 式 (4) 是内存单约束，本章扩为 CPU/内存双约束）； $o$ = CPU 超卖比（ $o=1$ 不超卖）。

条件注（内存项忽略 overhead 的条件）：内存项 $m_{\mathrm{node}}/m_{\mathrm{sandbox}}$ 未另加隔离层常驻开销（VMM ≤5 MiB / Sentry 18.7 MiB，9.1 §3/§5）——本条件下 CPU 是紧约束（内存项 non-binding），加 overhead 使内存项变化 <4%（FC 5/128）到 <15%（gVisor 18.7/128），不改 min 结果；若内存转为紧约束（大内存沙箱或高超卖），内存项须加 $m_{\mathrm{overhead}}$ （9.1 式 (4) 条件）。

代入算例节点（48 核 / 393216 MiB，与 9.1 一致）与官方默认规格（换设定的原因见 §1：密度计算量官方默认沙箱）：

| 沙箱规格 | CPU 约束（ $o=1$ ） | 内存约束 | $D$（ $o=1$ ） | $D$（ $o=10$ ） |
| --- | --- | --- | --- | --- |
| E2B 默认 2 vCPU / 512 MiB | 48/2 = 24 | 393216/512 = 768 | 24 | min(240, 768) = 240 |
| Firecracker 默认 1 vCPU / 128 MiB | 48/1 = 48 | 393216/128 = 3072 | 48 | min(480, 3072) = 480 |

读数：不超卖时 **CPU 是紧约束**（24/48 ≪ 内存 768/3072），沙箱密度由核数定；超卖 10×（Firecracker paper §5.4 生产条件，测试 >20×）把 CPU 约束抬到 240/480，仍低于内存约束——**CPU 超卖是沙箱密度的主杠杆**，内存超卖（demand fault paging，9.1 §6）是第二杠杆。

创建速率约束：Firecracker 150 microVMs/s/host（9.1 §5 条件），填满 480 槽需 480/150 = **3.2 s**——密度再高，创建速率限了「多快塞满」。两个隐藏变量（9.1 §5 讲过）：jail 创建延迟随 host mount points 超线性（0 mount 2× / 500 mount 10×），高密度 host 要控 mount 数；cgroup v1 restore 高延迟、建议 v2。

E2B 托管侧配额对照（[E2B, docs](../references.md)，[C]）：默认 2 vCPU/512 MiB、max 8 vCPU、并发 Hobby 10 / Pro 100-1100、continuous runtime Hobby 1 h / Pro 24 h、paused 无限期保存——托管路线把密度计算封装成并发配额，自建路线才需要自己算式 (5)。

官方并发密度披露（[E2B, Vera blog](../references.md)，[C] 企业披露，pre-production evaluation）：单台 dual-socket Vera（176 physical cores / 1479 GiB RAM），mixed load（10% always busy）、每 sandbox 512 MiB reservation，**1400-1550 loaded sandboxes**（四轮 tuned runs 区间）；all-busy **550**；@1550 command RT p95 255 ms。

配置梯 320（default host settings）→ 1000（network tuned，1024-device limit）→ 1400-1550（fully tuned）——**这是配置对比，不是 Vera-vs-x86 加速**；官方 caveat 逐字 "Some restore paths remain faster on the x86 references"，且不构成端到端 agent 加速或对 AMD 的 fleet 容量优势。

读数：内存侧理论上限 1479 GiB / 512 MiB = 2958，loaded 1400-1550 约占其半（mixed load reservation 条件）；176 物理核承载 1400+ loaded 沙箱，CPU 重度超卖——正是式 (5) 的 $o \gg 1$ 情形，印证「CPU 超卖是密度主杠杆」。条件注：此数是 loaded（含 idle）mixed-load 计数，与 all-busy 550 不同条件，不能横比；教学算例（48 核 / 384 GiB）与此官方披露机器不同，各带条件。

## 7. 资源配额与网络 egress 控制

沙箱的用量与网络谁来管？三层责任划分（防御性配置，只讲边界构成）：

**资源配额（限量）**。cgroup v2 限 CPU 时间/内存字节/IO/pids（9.1 §2 / 7.2 讲过），K8S 侧经 PodTemplate resources.limits/requests + namespace LimitRange + ResourceQuota（[Kubernetes, resource-quotas](../references.md)，[C]）；agent-sandbox threat model 的 DoS 缓解正是这条链（Template 默认/上限 + LimitRange）。RuntimeClass overhead 把隔离层自身开销也接进调度器（9.1 §6：128+20=148 Mi），配额计算不含 overhead 会失真。

**网络 egress（限面）**。三个平台的默认姿态对照（每行挂锚点）：

| 平台 | 默认 egress 姿态 | 机制 | 来源 |
| --- | --- | --- | --- |
| Firecracker | 不过滤，guest egress 全 untrusted | host-level 过滤责任外置（9.1 §5 逐字） | [Firecracker, repo](../references.md) design.md |
| agent-sandbox | Managed NetworkPolicy default | ingress 仅 Router；egress 仅 public Internet（**禁 RFC1918 + cloud metadata**） | [Kubernetes SIGs, agent-sandbox-docs](../references.md) threat_model.md |
| E2B | per-sandbox firewall | nftables egress + SNI/Host domain allow/deny | [E2B, runtime-repo](../references.md) |

agent-sandbox managed NetworkPolicy 逐字："ingress is restricted to the Sandbox Router, and egress is restricted to the public Internet (blocking internal RFC1918 networks and cloud metadata endpoints)"——**禁 RFC1918 是防沙箱触达内网服务，禁 metadata 是防沙箱读云凭证**（防御性边界构成）。warning：default-deny 会挡 sidecar 端口，健康检查须显式放行。

**automountServiceAccountToken 经 SandboxTemplate 默认 false**（bare Sandbox 须 admission 强制）——沙箱内不挂 K8S API token，workload→control plane 默认禁 API 访问（threat model 五信任边界之一）。教学配置（教学用，非生产配置）：

```yaml
# SandboxTemplate 片段：runtime 委托 + 配额 + token 不进沙箱（pod 模板沿 K8S PodSpec 约定）
apiVersion: extensions.agents.x-k8s.io/v1beta1
kind: SandboxTemplate
metadata:
  name: agent-sandbox-tpl
spec:
  podTemplate:
    spec:
      runtimeClassName: gvisor        # 隔离委托（9.1），orchestrator 不实现隔离
      automountServiceAccountToken: false
      containers:
      - name: sandbox
        resources:
          requests: { cpu: "100m", memory: "512Mi" }
          limits:   { cpu: "1",      memory: "512Mi" }
```

**快照唯一性（限克隆）**。9.1 §5 讲过：多次 resume 同快照 insecure，VMGenID 只 reseed 内核 PRNG；编排层 fork/温池复用快照时，应用层唯一标识须重生成（§4 fork 计算）。三层合起来：配额限量、egress 限面、唯一性限克隆——沙箱安全边界由这三条加上 9.1 的内核边界共同构成，缺一条都不是完整边界。

> **坑**：以为 managed NetworkPolicy 默认放行所有出站。触发条件：见「egress restricted to public Internet」误读成「随便出」；现象：沙箱访问内网 RFC1918 服务或 169.254.169.254 metadata 被默认策略挡掉，业务报错；规避：默认就是禁内网+禁 metadata（防御性设计），确需内网访问要显式改策略并评估边界，别把默认 deny 当 bug 关掉。

## 8. K8S 调度/运行时集成与 roadmap

编排层怎么落到 K8S 调度与运行时？四条接线（9.1 §6 讲过，不重推）：RuntimeClass 委托隔离（handler 映射 CRI，不存在 → Pod Failed）；overhead stable 1.24 进调度器（沙箱自身开销计入）；scheduling nodeSelector admission 期取交集（沙箱只落装了运行时的节点）；tolerations 并集。温池补货受 kube-scheduler 默认 --kube-api-qps=50 限（§3.1 sustained ~70/s 上限的来源），分片多池 + concurrent-workers 匹配是平台侧对策。

roadmap 状态（[Kubernetes SIGs, agent-sandbox-docs](../references.md)，[C]，roadmap.md 原文标记，勿把 Planned 当已实现）：

| 特性 | 状态 | 含义 |
| --- | --- | --- |
| Auto Suspend/Resume | **Planned** | 自动挂起不活跃沙箱、流量/API 唤醒（core 已有手动 pause/resume，自动是 roadmap） |
| Smart Warmpool Selection | In Progress（#491） | 智能选池 |
| Template/WarmPool Rolling Updates | In Progress（#323） | 模板/池滚动更新 |
| Decouple API from Runtime | In Progress（KEP #597/#747） | portable proto backend |
| 1st Class Router / Multi-Sandbox per Pod / MCP server | Planned | 一等 Router / 单 Pod 多沙箱 / MCP |

读数：pause/resume 是 core 已有 lifecycle（§2），**自动** suspend/resume 与 hibernation 归档仍 roadmap——E2B 的 idle auto-pause + 流量透明唤醒（§4）是已实现的对照，agent-sandbox 的对应能力还在 Planned。选型时「自动挂起省闲置」这条经济性（命题 2 的 sparse regime 延伸）在 agent-sandbox 上暂不能默认享有。

> **说明**：本章四个计算（Little 定尺寸 / 恢复分解 / break-even / 密度）共用一个杠杆——创建延迟 $t_{\mathrm{boot}}$ 。它进命题 1 的池尺寸（ $\lambda t_{\mathrm{boot}}$ ）、进式 (3) 的冷启动对照、进命题 2 的每 claim 成本（ $t_{\mathrm{boot}} c_{\mathrm{idle}}$ ）；创建吞吐（150/s/host，9.1 §5）则限了式 (5) 的密度多快塞满（§6 填满时间）。所以沙箱平台的核心优化目标是把创建延迟打下来：预启动（温池）把它移出关键路径，快照把它变短，microVM 把它做到 125 ms——三条路线同一目标。

本章只讲编排与容量/经济性计算，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 隔离边界构成、开销数字与 RuntimeClass 机制 | 9.1 |
| RL 沙箱吞吐、启动摊薄与选型决策 | 9.3 |
| 冷启动分解与 scale-to-zero 盈亏 | 5.2 |
| 配额准入 | 2.2 |
| RL 参考架构全景 | 10.2 |
| 排队论基础（Little 恒等式之外） | inference 1.3 |

## 总结

本章的心智模型是「把创建延迟移出关键路径」：温池提前创建（预启动等认领），快照把创建变短（恢复代替启动），microVM 把创建做快（125 ms 级）——三条路线攻的都是同一个量 t_boot。它进命题 1 的池尺寸、进式 (3) 的冷启动对照、进命题 2 的每 claim 成本；创建吞吐则限了密度多快塞满。

运营侧记住两个速率和一个边界：burst ~300 claims/s 只 drain 不补货，sustained ~70-85/s/pool 受补货限制，容量规划按 sustained 分片多池；温池值不值，先判 regime（到达率对 1/t_boot），再按对应判据算。配额限量、egress 限面、唯一性限克隆，加上 9.1 的内核边界，才是完整边界。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| agent-sandbox 是 orchestrator 非隔离：RuntimeClass 委托 gVisor/Kata；四 CRD Sandbox/Template/Claim/WarmPool（warm pool first-class）；controller 1.0.x / API v1beta1 | §2 Scope 逐字 | §2、9.1 |
| 温池定尺寸 K=λ·t_boot（Little，residence 下界）：FC 8/s×125ms=1；设定 45/s×46s=2070；t_boot 是主导因子 | 式 (1)，命题 1 | §3、练习 2 |
| 两 regime：burst drain ~300 claims/s p90≤200ms（h=3600/3700=97.30%）vs sustained ~70-85/s/pool（workqueue+scheduler qps 50）；warm p50 92ms（kops 1.35.6）vs cold 42-50s（GKE 1.36.2），跨环境比值 456-543× 仅量级示意 | §3.1 表 | §3、练习 1 |
| 补货 watch-lag：r_eff=min(rate,batch)/L=100/15=6.67/s/pool，4 池 26.67<45 drain；须 rate≥168.75；分片 4×450>1×1800；env/volumeClaim 致 warm 失效 | 式 (2) | §3.2、练习 3 |
| 恢复分解 t_restore=t_state+t_map+N_crit·t_fault：教学 825/7=117.9×（page cache）/86.8×（NVMe）；懒加载总页成本 655ms 摊执行期；E2B create=resume+userfaultfd+CoW；fork≤100 唯一性税；恢复延迟四层条件分离（FC 定性/SnapStart sub-second optimal/Vera 50ms warm sequential/agent-sandbox 92ms），不能把别层数字直接归给 FC | 式 (3) | §4、练习 4 |
| 温池 break-even 两 regime：pipeline P_cold>t_boot·c_idle（λ 消掉，margin 1.565×）；sparse λ>c_idle/P_cold=50/h；边界 78.26/h 连续；45/s 净 5.85 USD/h、18/h 净负 | 式 (4)，命题 2 | §5、练习 4 |
| 密度双约束 D=min(o·C_node/v_cpu, m_node/m_sandbox)：E2B 24（10×→240）/FC 48（10×→480），CPU 紧约束；填满 480@150/s=3.2s；jail mount 2×/10×；Vera 官方 1400-1550 loaded mixed / 550 all-busy（176 核/1479 GiB，512 MiB，配置梯非硬件加速） | 式 (5) | §6、练习 4 |
| 三层边界：配额限量（cgroup+LimitRange+overhead）/ egress 限面（managed NetworkPolicy 禁 RFC1918+metadata，automount=false）/ 唯一性限克隆（VMGenID 只 reseed 内核 PRNG） | §7 表 + yaml | §7、9.1 |
| K8S 接线见 9.1 + scheduler qps 50；Auto Suspend/Resume = Planned 非已实现（core 有手动 pause/resume） | §8 roadmap 表 | §8 |

## 练习

1.（计算 · [10]）Little 定尺寸与命中率（§3）：(a) FC paper 例 λ=8/s、t_boot=125 ms，算 K_pool；(b) 设定 λ=45/s、t_boot=46 s，算 K_pool；(c) burst 3600 claims into 3700 pool，算命中率与剩余；(d) warm p50 92 ms vs cold 42 s 的加速倍数。校验：(a) 1（paper §4.1.2 逐字「one pooled MicroVM per 8 creations per second」）；(b) 2070（Python 重算一致）；(c) 97.30%、剩 100；(d) 42000/92 ≈ 456.5（跨环境量级示意：warm kops 1.35.6 / cold GKE 1.36.2，§3.1 条件注）。

2.（推导 · [20]）证命题 1（温池定尺寸）并讨论失效：(a) 证每沙箱在池停留 W ≥ t_boot（创建不可跳过）；(b) 由 Little K=λW 推 K_pool ≥ λ·t_boot，说明取等条件；(c) 证 burst 命中率 h=min(1, K_pool/B_burst)（只 drain 不补货），代入 3600/3700；(d) 边界反例：若补货速率跟不上 λ（r_eff×n_pools < λ），池会怎样，命题 1 的「全温路径」前提还成立吗。先预测 (b) 的取等条件再证。校验：(a) 命题 1 第一步；(b) ready 等待→0 取等（命题 1 第三步）；(c) 97.30%（§3.1）；(d) 池 drain、后续 claim 撞冷启动，前提不成立（§3.2 watch-lag 例）。

3.（计算 · [30]）补货约束与 break-even（§3.2/§5）：

   (a) r_refill=100、L_watch=15 s，由式 (2) 算 r_eff，4 池合计能否维持 λ=45/s；(b) 要维持 45/s、4 池、L=15 s，r_refill 至少多少；(c) c_idle=1.389×10⁻⁶ USD/s、t_boot=46 s，算 pipeline 每 claim 池成本，P_cold=0.0001 USD 时 margin 多少；(d) 算 sparse 阈值（c_idle/P_cold，折每小时）与 regime 边界（1/t_boot，折每小时），判断 λ=18/h 该不该池。

   校验：(a) 6.67/s/pool、26.67<45 drain（Python 重算一致）；(b) 168.75；(c) 6.389×10⁻⁵ USD、margin 1.565×；(d) 50/h、78.26/h，18<50 不划算（命题 2 sparse）。

4.（推导 · [40]）温池经济性、密度与恢复综合：

   (a) 证命题 2（两 regime break-even + 边界连续），代入设定数值验证 45/s 净 5.85 USD/h、18/h 净负；(b) 由式 (5) 算 E2B 默认规格 o=1/10 的密度（24/240）与 FC 默认（48/480），说明为什么 CPU 是紧约束、超卖是主杠杆；(c) 由式 (3) 算教学恢复计算 825/7=117.9×，并算 128 MiB 全触达页成本 655 ms 为什么不在关键路径。

   (d) 设计一个 agent-sandbox 沙箱方案（SandboxTemplate runtimeClassName + WarmPool 尺寸 + managed NetworkPolicy），针对「λ=45/s、不可信 agent 代码、需访问 public Internet 但禁内网」逐条论证：orchestrator 怎么委托隔离、池尺寸怎么定、egress 怎么配、fork 复用时唯一性税怎么保。

   校验：(a) 命题 2 三步 + Python 重算（§5 表）；(b) 式 (5) 双约束（§6 表）；(c) 式 (3) + 32768×20µs=655.36 ms（§4）；(d) RuntimeClass 委托（§2）+ K=2070（命题 1）+ 禁 RFC1918/metadata（§7）+ 应用层重生成唯一标识（§4 fork 计算）。

## 参考

- [Kubernetes SIGs, agent-sandbox-repo](../references.md)：kubernetes-sigs/agent-sandbox repo（key: agent-sandbox-repo），教学参照·官方实现，v1.0.12 / API agents.x-k8s.io/v1beta1，2026-11-29 核实——Scope note orchestrator 逐字 + RuntimeClass 委托；四 CRD Sandbox/SandboxTemplate/SandboxClaim/SandboxWarmPool；SIG Apps；K8S 1.25+/1.29+ recommended；Router optional + SDK；RL & Evaluation 动机逐字（§2/§8）
- [Kubernetes SIGs, agent-sandbox-docs](../references.md)：agent-sandbox 官方 docs/blog（key: agent-sandbox-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——performance-tuning.md 两 regime（burst ~300 claims/s p90≤200ms / sustained ~70-85/s/pool）+ **warm p50 92ms（kops k8s 1.35.6，L96/L168/L173）vs cold 42-50s（GKE 1.36.2，L100-102），跨环境比值仅量级示意** + watch-lag 公式 + 分片经验律 + write-behind 250ms 权衡 + etcd ~10KB/object + warm adoption 失效（env/volumeClaimTemplates）；threat_model.md managed NetworkPolicy（禁 RFC1918+metadata）+ automount=false + Router SSRF 校验 + AllowAll caveat；roadmap.md Auto Suspend/Resume Planned；k8s blog「about a second」条件（§3/§7/§8）
- [E2B, docs](../references.md)：E2B 官方 docs（key: e2b-docs），[C] 官方规格披露·一手权威，2026-11-29/30 核实——persistence paused 无限期 + memory/filesystem 保留 + filesystem-only snapshot mode（resume 时 reboot，keepMemory 旧形式弃用）；lifecycle Hobby 1h/Pro 24h；billing 默认 2vCPU/512MiB、max 8、并发 Hobby 10/Pro 100-1100（§4/§6）
- [E2B, runtime-repo](../references.md)：e2b-dev/runtime repo（key: e2b-runtime-repo），教学参照·官方实现，SDK e2b@2.66.0，2026-11-29/30 核实——「A sandbox is a resumed snapshot」逐字 + create=restore 非 boot + 「Fresh creates, resumes after a pause, and forks all take the same path」；userfaultfd lazy pages + CoW rootfs；控制/数据面永不混合；per-sandbox nftables egress + SNI/Host allow/deny；pause diff→对象存储 + resume 优先缓存 node + idle auto-pause；fork ≤100/request 原沙箱继续；envd Connect RPC+REST；Embed 单机（§4/§7）
- [AWS, SnapStart](../references.md)：AWS Lambda SnapStart 官方 docs（key: aws-snapstart-docs），[C] 官方规格披露·一手权威，2026-11-30 核实——「from several seconds to as low as sub-second, in optimal scenarios」逐字 + FC MicroVM snapshot memory+disk 加密缓存；provisioned concurrency double-digit ms（warm 常驻对照、非 restore）；数字含 Lambda 平台层、非 FC 本体直接 resume，optimal 条件必带（§4 四层条件表）
- [E2B, Vera blog](../references.md)：E2B × NVIDIA Vera 官方评估博客（key: e2b-vera-blog），[C] 开放技术博客·企业披露，2026-11-09 发布、2026-11-30 核实——warm sequential sandbox start 50 ms（Vera bare metal，「These are not fleet-load latencies」）+ command RT 3.8 ms + memory population 62.8 vs 17.4 GB/s（3.61×，「not complete sandbox startup」）+ 1400-1550 loaded mixed / 550 all-busy（dual-socket Vera 176 cores/1479 GiB，512 MiB/sandbox）+ @1550 p95 255 ms + 配置梯 320→1000→1400-1550 + pre-production / 「Some restore paths remain faster on the x86 references」caveat（§4/§6）
- [Agache et al., 2020](../references.md)：Firecracker NSDI'20 paper（key: firecracker-paper），[A]，pp419-434，无 arXiv，2026-11-29 核实——§4.1.2 warm pool Little's law 逐字「125ms creation time, one pooled MicroVM per 8 creations per second」；§5.4 超卖测试 >20×/生产 10×；§5.3 4kB read +49µs（§3/§4/§6）
- [Firecracker, repo](../references.md)：firecracker-microvm/firecracker repo（key: firecracker-repo），教学参照·官方实现，v1.18.0，2026-11-29 核实——snapshot-support.md MAP_PRIVATE+CoW on-demand + memory file 留存全生命周期 + 多次 resume insecure + VMGenID 只 reseed 内核 PRNG（9.1 已讲）+ **本体无 restore 延迟数字披露**（定性锚，数字归 SnapStart/Vera 条件披露）；design.md egress 外置逐字 + 默认 1vCPU/128MiB；jailer.md mount-point 2×/10× + cgroup v2 建议（§4/§6/§7）
- [Kubernetes, runtime-class](../references.md)：K8S RuntimeClass docs（key: k8s-runtime-class），[C] 官方规格披露·一手权威，2026-11-29 核实——handler 映射 CRI + 不存在 Failed；overhead stable 1.24 进调度器；scheduling 交集/并集（9.1 §6 已讲，§8）
- [Kubernetes, resource-quotas](../references.md)：K8S ResourceQuota/LimitRange docs（key: k8s-resource-quotas），[C] 官方规格披露·一手权威，2026-11-29 核实——namespace 级配额 + LimitRange 默认/上限（§7）
