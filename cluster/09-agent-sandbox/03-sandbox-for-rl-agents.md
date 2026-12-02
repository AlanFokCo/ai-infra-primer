# 9.3 RL 与 Agent 沙箱（Sandbox for RL and Agent Workloads）

> 代码题的 reward 要把模型生成的代码跑一遍，agent 的 tool call 要在隔离环境里执行再回填 observation——这些不可信代码放哪跑、并发开多少才不拖停 RL 管线、隔离要多强才够？本章回答四个问题：code execution reward 与 agent tool use 的沙箱编排形态、沙箱安全边界（网络 egress / 文件系统 / 资源限制）如何构成、沙箱 reward 吞吐与启动开销怎样接回 RL iteration、gVisor / Kata / Firecracker 怎么选 | 前置：9.1（隔离机制与开销）、9.2（warm pool 与快照）、4.4（RL 数据管线与 reward 服务，并发计算）、training 9.5 §1（RLVR 规则验证器）已讲过；下游 10.1（组件联动全景，RL rollout→reward→sandbox→train 闭环） | 锚点：bytedance/SandboxFusion（[SandboxFusion, repo](../references.md)，教学参照，HEAD 469de084 无 tag）、verl-project/verl v0.9.1（[verl, repo](../references.md)，教学参照）、verl 官方 docs（[verl, docs](../references.md)，[C] 官方规格披露·一手权威）、gVisor（[gVisor, docs](../references.md)，[C]）、Kata Containers（[Kata, docs](../references.md)，[C]）、Firecracker NSDI'20（[Agache et al., 2020](../references.md)，[A]）、kubernetes-sigs/agent-sandbox v1.0.12（[agent-sandbox, docs](../references.md)，[C]）——版本 2026-11-29 一手核实

## 1. 四个问题与本章设定

RL 训练需要沙箱，因为有两类 reward 与交互必须执行不可信代码——代码题的奖励要把模型补全放进隔离环境跑预定义单测（training 9.5 §1 讲过：全过为 1），agent 的 tool call 要把模型生成的命令真正执行再把 observation 回填 context。这两类负载的共同点是「运行模型产出的、未经审计的代码」，所以平台侧的核心矛盾是隔离强度与执行吞吐的权衡：隔离越强开销越大，而 RL 管线对 reward 速率敏感。

本章四个问题：

1. **编排形态**——code execution reward 沙箱（verl sandbox-fusion）与 agent tool use 沙箱的数据流怎么接进 RL 管线（§2-3）；
2. **安全边界**——网络 egress、文件系统、资源限制三条边界如何构成，多租户隔离凭什么（§4，防御性教学：只讲边界如何构成，不讲攻击与逃逸技术）；
3. **吞吐与启动开销**——并发沙箱数 × 执行时间怎样决定 reward 速率、何时成为 RL 管线瓶颈，启动开销对 iteration 的影响与 warm pool 摊薄（§5）；
4. **选型**——gVisor / Kata / Firecracker 在安全等级 × 开销 × 启动三维上怎么取舍（§6）。

**本章设定**：数值与 4.4 一致（不另立）——平台版本 verl v0.9.1 V1 async，rollout 聚合 decode 吞吐 $\Theta = 2 \times 10^{5}$ tokens/s、平均 response 长 $\bar T_{\mathrm{out}} = 4096$、训练批 $B = 512$ 轨迹、代码轨迹占比 $f_{\mathrm{code}} = 0.25$（教学）、执行时间 $t_{\mathrm{exec}} = 0.5$ s（教学，含编译 + 跑单测）、并发闸 max_concurrent = 256。沙箱平台版本：SandboxFusion HEAD 469de084（无 tag）/ gVisor release-20261123.2 / Kata 4.4.0 / Firecracker v1.18.0 / agent-sandbox v1.0.12（API v1beta1），2026-11-29 核实。凡实测数字（lite < 100 ms、reward 阶段降 10–30%、warm p50 92 ms / cold 42–50 s、Sentry ~19.6 MB、FC <= 5 MiB / 125 ms）一律引官方披露或 paper，教学构造值（ $f_{\mathrm{code}}$、 $t_{\mathrm{exec}}$、创建并发 $n_{\mathrm{create}}$）逐处标注。

符号区分（本书符号约定 §4.3）： $n_{\mathrm{sbx}}$ = provisioned 并发沙箱数（执行侧）、 $n_{\mathrm{pool}}$ = warm pool 预启动数、 $n_{\mathrm{create}}$ = 创建并发（教学）； $t_{\mathrm{exec}}$ = 单沙箱执行时间、 $t_{\mathrm{boot}}$ = 冷启动时间、 $t_{\mathrm{claim}}$ = warm 认领时间、 $m_{\mathrm{overhead}}$ = 单沙箱内存开销； $\lambda_{\mathrm{code}}$ = 代码轨迹到达率（req/s）、 $r_{\mathrm{roll}} / r_{\mathrm{rew}} / r_{\mathrm{train}}$ = 管线三级速率（4.4 §6 讲过）； $B_{\mathrm{code}} = f_{\mathrm{code}} B$ = 每 iteration 代码轨迹数、 $T_{\mathrm{iter}}$ = 同步 RL iteration 时长、 $T_{\mathrm{reward}}$ = reward 阶段时长。fleet 规模 $n_{\mathrm{GPU}} / n_{\mathrm{node}}$、GPU 利用率 $u_{\mathrm{GPU}}$、goodput $G$（有效时间占比，区别于 inference $\mathcal{G}$ = per-GPU 吞吐）；配额写 $q_{\mathrm{quota}}$、容量写 $C_{\mathrm{cap}}$。同一字母在不同章指不同的量，下标把它们分开： $u$ 系列是利用率、 $q$ 系列是配额、 $C$ 系列是容量。并发沙箱数在 4.4 §5.2 记作 $C$（Little 需求侧），本章记作 $n_{\mathrm{sbx}}$，是同一个量；引 4.4 式 (5) 时保留原记号 $C$，本章自己的计算一律写 $n_{\mathrm{sbx}}$（§5.1）。

与相邻章节的分工：以下结论前面章节已讲过，本章直接引用、不重推——RLVR 规则验证器（training 9.5 §1 式 (1)，verify pass → 1，ProcessPoolExecutor 4 worker / 30 s 超时）；code reward 并发计算（4.4 §5.2 式 (5)： $C = \lambda_{\mathrm{code}} t_{\mathrm{exec}}$，吞吐上界 = 闸 / $t_{\mathrm{exec}}$，启动占比 16.7%）；warm pool 命中率 / break-even / 快照恢复时间（9.2）；隔离开销与隔离边界命题（9.1）；experience 数据流与背压（4.4 §2-3 / §6）。本章的重点是：沙箱 reward 吞吐接回 RL iteration 的瓶颈判据、启动开销的 iteration 摊薄、agent tool use 沙箱编排、安全边界与多租户、选型决策表。

## 2. Code execution reward 沙箱编排

代码题的 reward 怎么给？training 9.5 §1 讲过 RLVR 形态：reward 不由学习出来的模型打分，而由确定性验证程序判定， $r(x, o) = 1$ 当且仅当 $\mathrm{verify}(o, y^{\ast}) = \mathrm{pass}$（式 (1)，不重推）。数学题用符号等价判定，代码题用沙箱跑单测——把模型补全放进隔离环境执行预定义测试用例，全过为 1。编排层要回答的是：沙箱用什么隔离、并发开多少、启动开销怎么摊（并发与启动计算 §5，隔离选型 §6）。

### 2.1 verl sandbox-fusion：远程 CPU 池形态

verl 把 code execution reward 接到一个远程沙箱服务（[verl, docs](../references.md)，[C]，sandbox_fusion_example）。所谓远程沙箱服务，是指沙箱执行不在 GPU 训练节点上、而在独立 CPU 池里以 HTTP 服务形态提供——rollout 侧把代码 POST 过去，拿回执行结果判分。配置键（官方逐字）：`reward_model.sandbox_fusion.url`（须以 /run_code 结尾）、`reward_model.sandbox_fusion.max_concurrent=256`、`reward_model.sandbox_fusion.memory_limit_mb=1024`（默认 1024 MB）、`reward_model.reward_manager=prime`（多子进程并发验证）。SandboxFusion 服务端（[SandboxFusion, repo](../references.md)，教学参照）暴露 `POST /run_code {code, language}` → compile_result / run_result（stdout / stderr / return_code / execution_time），支持 20+ 语言含 CUDA / GPU Python。

官方披露的量化锚（[verl, docs](../references.md)，[C]）：「By leveraging a remote code sandbox service with greater CPU resources for concurrent code verification, you can reduce the reward stage time by 10-30%, depending on the quality of the generated code.」机制读法（4.4 §5.2 讲过）：把沙箱执行从 rollout 关键路径移到独立 CPU 池流式并行，GPU 不再等代码跑完——reward 阶段降 10–30% 不是沙箱本身变快，而是编排形态把串行等待换成并行就绪（4.4 §4.1 流式条件：rule-based reward 或 RM 有独立资源池）。

```
code execution reward 数据流（远程 CPU 池形态，verl sandbox-fusion）

  rollout 引擎池（GPU）
       │ 生成代码补全
       ▼
  抽代码 + 组装单测 ──HTTP POST /run_code──► SandboxFusion 服务（独立 CPU 池）
       │                                        │ lite 隔离：overlayfs+chroot
       │                                        │ +cgroup v1+netns+pid ns
       │                                        ▼
       │                                   编译 + 跑单测（t_exec）
       │                                        │ compile_result/run_result
       │  reward score（全过=1，RLVR）◄─────────┘
       ▼
  replay buffer（TransferQueue，4.4 §2）──► trainer
```

编排收益两条。其一，**CPU 池与 GPU 训练解耦**：沙箱并发上限与内存配额经 reward_model 配置传入，沙箱池可独立扩缩，不占 GPU 显存。其二，**并发闸 + 超时重试**：verl 树内官方客户端（`utils/reward_score/sandbox_fusion/utils.py` `call_sandbox_api`）用 threading.Semaphore 限流、DEFAULT_TIMEOUT=10、MAX_RETRIES 重试——这是把「不可信代码可能死循环 / 超时」挡在 reward 关键路径外的护栏（与 training 9.5 §1 规则验证器的 30 s 超时同构）。

### 2.2 SandboxFusion lite 的弱隔离边界注

SandboxFusion 的隔离两档 `isolation: Literal['none', 'lite']`（run_config.py）。**lite = handcrafted overlayfs + chroot + cgroups isolation**，官方 docstring 逐字「fast (< 100 ms overhead)」。五原语组合（isolation.py / base.py L162-171，逐字机制与配置键详见 4.4 §5.1，本章不重复）：overlayfs（**lowerdir = /**，host root 作 lower）+ chroot + cgroup **v1** + 每 sandbox netns + pid ns；默认 mem_limit=4G / cpu_limit=1，全部经 sudo → **privileged container 前提**（docs「built-in security isolation when privileged container is available」互证）；**无 nsjail、无 seccomp**。

> **坑**：把 lite 当成强隔离沙箱用于多租户不可信代码。触发条件：见「< 100 ms overhead」与「secure sandbox」字样就以为隔离强度等同 gVisor/Kata；现象：lite 仍共享 host kernel，五原语（overlayfs/chroot/cgroup v1/netns/pid ns）只减面不减内核（9.1 的边界结论：原语组合 = 减面不减内核，workload 仍 one syscall away from host compromise），且无 seccomp 收 syscall 面。规避：lite 的定位是**信任内网 / 评测场景的显式取舍**（'none' 模式存在即此取舍的极端），多租户不可信代码须换内核边界（gVisor/Kata/FC，§6）；隔离强度 tier 与完整边界命题见 9.1，本章直接引用结论。

正例与反例：lite 的正例是「内部评测平台跑自家模型生成的代码、网络可信、租户单一」——此时 < 100 ms 创建开销换吞吐是合理取舍；边界反例是「公有云多租户 agent 平台跑任意用户代码」——共享内核 + 无 seccomp 使一个租户的代码与 host 内核之间只隔一层原语组合，不满足跨租户隔离要求，必须升级到换内核方案。

## 3. Agent tool use 沙箱：tool call → sandbox → observation

单轮 code reward 是「生成代码 → 跑 → 判分」；多轮 agent RL 是「生成 tool call → 沙箱执行 → observation 回填 context → 继续生成」。数据流差异三条（4.4 §5.3 讲过，不重推）：其一，observation 追加进 context，序列随轮数增长，KV 与 experience 字节同步涨（4.4 §3 容量计算的 $T$ 项随轮数漂移）；其二，沙箱从一次性判分器变成多轮交互环境，session 要保状态；其三，路由要 session-affine。

```
多轮 agent tool use 数据流（verl AgentLoop / AReaL agent_service）

  ┌─────────────────────────────────────────────────────┐
  │  AgentLoopWorker（每 session 一个 agent loop）        │
  │                                                       │
  │   LLM generate ──► tool call ──► sandbox 执行         │
  │       ▲                              │                │
  │       │                              ▼                │
  │       └──── observation 回填 context ◄┘               │
  │              （序列 T 随轮数增长）                     │
  └─────────────────────────────────────────────────────┘
        │ 首 turn：least-request 选 server
        │ 后续 turn：sticky session 绑同 server（session-affine）
        ▼
  AsyncLLMServer 池（推理引擎，wake/sleep 生命周期）
```

编排接口的两个一手锚。verl AgentLoop（[verl, docs](../references.md)，[C]，agent_loop）：AgentLoopManager.generate_sequences 先 wake_up 全部 async LLM server（触发推理引擎↔训练引擎权重同步，4.3），batch chunk 给 AgentLoopWorker，worker 内跑用户 agent loop（LLM generate + tool）；LLMServerClient **首 turn 选 least-request server、后续 turn sticky session 绑同 server**；全部完成后 gather，sleep 全部 server（释 KV + 权重 offload 到 CPU）。AReaL agent_service（[AReaL, repo](../references.md)，教学参照，v2.1.1）：Gateway → Router（新 session round-robin + 亲和保持）→ DataProxy（session 状态，与 Worker 1:1 管对话历史）→ Worker。

沙箱侧要解决的是 **session 保活与多轮占用**：多轮把 §5 的一次性并发计算改成「session 数 × 每 session 轮数 × 每轮沙箱占用」。一个 agent session 跨多轮持有同一个沙箱（文件系统状态、已加载变量、运行中进程要存活），所以沙箱不能每轮销毁重建——这正是 warm pool 与 pause/resume 的用武之地（9.2：E2B pause/resume 保留 memory + filesystem，running processes / loaded variables 存活；fork ≤ 100/request 从活快照克隆）。observation 回填使 experience 字节随轮数涨，接回 4.4 §3 容量计算（ $T$ 漂移）与 §6 背压（在途 $Q$ 涨 → staleness 涨 → 准入拒绝）。

> **说明**：tool 定义与调用本身是用户自理（verl AgentLoop 的设计目标三条是可插拔 agent loop / 跨推理框架统一 generate API / 多推理服务器间请求级 LB，非目标含 tool 定义与调用）。平台编排只管「tool call 路由到哪个沙箱、session 怎么保活、observation 怎么回填」，不管 tool 语义——这是编排层与算法层的缝。

## 4. 沙箱安全边界：egress / 文件系统 / 资源限制

不可信代码的边界由什么构成？三条正交的边界：网络 egress（能连哪）、文件系统（能读改哪）、资源限制（能用多少）。本节防御性教学——只讲边界如何构成与责任落在哪层，不讲攻击与逃逸技术。

### 4.1 网络 egress：责任落在哪层

各平台的默认 egress 姿态差异极大，编排时必须知道过滤责任在谁（跨源对照，各引官方）：

| 平台 | 默认 egress 姿态 | 机制 | 锚 |
| --- | --- | --- | --- |
| Firecracker | 不过滤；guest egress 全 untrusted | host-level 过滤责任外置；TAP + rate limiter | [Firecracker, repo](../references.md) design.md 逐字 |
| E2B | per-sandbox firewall | nftables egress + SNI/Host domain allow/deny | [E2B, runtime](../references.md) |
| agent-sandbox | Managed NetworkPolicy default | ingress 仅 Router；egress 仅 public Internet（禁 RFC1918 + cloud metadata） | [agent-sandbox, docs](../references.md) threat_model |
| gVisor | 网络策略容器层施加 | netstack 在 Sentry 内；host 策略外置 | [gVisor, docs](../references.md) security model |

Firecracker 的逐字边界（design.md）：「Firecracker does not perform any network traffic filtering. All egress traffic from a guest is therefore considered untrusted, and should be filtered at the host-level.」——microVM 自身不做 egress 过滤，责任外置到 host。agent-sandbox 的 managed NetworkPolicy 则把这条责任产品化：默认 egress 只放行 public Internet，禁 RFC1918 内网段与 cloud metadata 端点（169.254.169.254），ingress 只放行 Sandbox Router。编排含义：**选了 microVM 不等于有了 egress 边界**，host 侧 NetworkPolicy / nftables 是必须另接的一环；多租户场景这条边界是跨租户隔离的网络面。

### 4.2 文件系统与资源限制

文件系统边界的通用结构是「只读 lower + 可写 upper」：E2B 的 CoW rootfs overlay over read-only image、gVisor 的 Gofer sidecar 管文件系统按请求递 fd（sandbox 自身在 empty mount namespace）、lite 的 overlayfs lowerdir=/ + tmpfs upper、Kata/FC 的 virtio-fs / virtio-block。

可写层隔离了租户对 host 文件系统的直接改写，但 lower 的可见范围由配置定：lite lowerdir=/ 把 host root 作 lower，可见面宽；E2B read-only image 只含模板内容，可见面窄。

资源限制与 syscall 面是两条正交的边界（9.1 讲过，不重推）：cgroup 限的是**量**（CPU 时间 / 内存字节 / IO / pids），seccomp 限的是 **syscall 面**（哪些号 + 参数可达），capabilities 限的是**特权操作类**。三者组合才构成完整边界——只配 cgroup 不配 seccomp，量受限但内核面仍宽。K8S 侧的编排接口：Pod resources.limits/requests + namespace LimitRange + SandboxTemplate 默认/上限（agent-sandbox threat_model 的 DoS 缓解），PSS Restricted profile 强制 seccompProfile RuntimeDefault/Localhost + capabilities drop ALL（9.1 讲过）。

### 4.3 多租户沙箱隔离

多租户的核心论断（可判定）：**跨租户运行不可信代码，隔离边界必须换内核（gVisor application kernel / Kata·FC 硬件虚拟化），原语组合（lite）不够**。证明要点：原语组合仍由单一 host Linux kernel 执行所有 syscall（9.1 的边界结论），租户代码与 host 内核之间无独立内核边界；gVisor 的 Sentry 与 host kernel 不共享代码（双内核），Kata/FC 的 guest kernel 跑在硬件虚拟化边界内——跨租户隔离要求一个租户的 exploit 不能直达 host 内核，换内核方案才满足。完整隔离边界命题见 9.1，本章直接引用结论。

agent-sandbox 的多租户编排接口（[agent-sandbox, docs](../references.md)，[C]，threat_model）：经 RuntimeClass 委托 gVisor/Kata 做隔离（orchestrator 自身不做隔离，9.2 讲过）、automountServiceAccountToken 默认 false（禁 workload 访问控制面 API）、系统 label 保护（reserved key 禁用户 template 注入，防 cross-tenant traffic hijack via selector spoofing）、Router X-Sandbox-ID 校验 + SSRF IP-class check。这些是「编排层把隔离边界落到 K8S 对象」的具体接口。

> **坑**：以为沙箱是安全架构的替代品。触发条件：装了 gVisor/Kata 就撤掉其他防线；现象：gVisor 官方明示三类不保护范围——sandbox 之前的高层组件（如 containerd 被 exploit 导致不用 gVisor 启动容器）、Spectre 类 CPU 侧信道（只拦截 syscall 与 page fault）、workload 自身内部 exploit。规避：沙箱是 defense-in-depth 的一层，egress 边界（§4.1）、资源限制（§4.2）、控制面 RBAC 与准入仍须各自接好；隔离强度再高也不覆盖这三类。

## 5. 沙箱 reward 吞吐与启动开销

沙箱要开多少、启动开销怎么摊？分两步：先把并发沙箱数与执行时间折成 reward 速率（4.4 式 (5) 讲过），接回 RL iteration 得瓶颈判据（§5.1）；再把每 iteration 的启动开销折成 stage 时间，对比 warm 认领得摊薄效果（§5.2）——关键一步是认出沙箱吞吐上界由 provisioned 并发定、与到达率无关，而启动开销在 microVM 冷启动下可主导整个 iteration。

### 5.1 reward 吞吐：从并发到 iteration 瓶颈

4.4 §5.2 讲过（不重推）：需求侧并发 $C = \lambda_{\mathrm{code}} \cdot t_{\mathrm{exec}}$（Little，式 (5)），吞吐上界 = 闸 / $t_{\mathrm{exec}}$。代入本章设定： $r_{\mathrm{roll}} = \Theta / \bar T_{\mathrm{out}} = 2 \times 10^{5} / 4096 = 48.83$ traj/s， $\lambda_{\mathrm{code}} = f_{\mathrm{code}} \cdot r_{\mathrm{roll}} = 0.25 \times 48.83 = 12.21$ req/s， $n_{\mathrm{sbx}} = 12.21 \times 0.5 = 6.1$ 个并发沙箱（条件注：这个需求下界在 4.4 记作 $C$，本章记作 $n_{\mathrm{sbx}}$，是同一个量）；闸满吞吐上界 = $256 / 0.5 = 512$ req/s。

接下来把供给速率接回 iteration。设 provisioned 并发沙箱数 $n_{\mathrm{sbx}}$，则沙箱 reward 供给速率

$$
r_{\mathrm{sbx}} = \frac{n_{\mathrm{sbx}}}{t_{\mathrm{exec}}} \qquad (1)
$$

每 iteration 有 $B_{\mathrm{code}} = f_{\mathrm{code}} B = 0.25 \times 512 = 128$ 条代码轨迹要判分，reward 阶段时长（执行侧，pool-bound）

$$
T_{\mathrm{reward}} = \frac{B_{\mathrm{code}} \cdot t_{\mathrm{exec}}}{n_{\mathrm{sbx}}} \qquad (2)
$$

代入 $n_{\mathrm{sbx}} = 256$： $T_{\mathrm{reward}} = 128 \times 0.5 / 256 = 0.25$ s。对照 rollout 阶段 $T_{\mathrm{rollout}} = B / r_{\mathrm{roll}} = 512 / 48.83 = 10.49$ s（4.4 §6 $\tau_t$ 讲过）——reward 0.25 s 远小于 rollout 10.49 s，沙箱不是瓶颈。但缩小池子结论反转：

| $n_{\mathrm{sbx}}$ | $T_{\mathrm{reward}}$（s） | 与 $T_{\mathrm{rollout}} = 10.49$ s 比 | 瓶颈？ |
| --- | --- | --- | --- |
| 6 | 10.67 | > | 是 |
| 7 | 9.14 | < | 否 |
| 64 | 1.00 | < | 否 |
| 256 | 0.25 | < | 否 |

**命题 1**（沙箱 reward 瓶颈判据）：同步 RL iteration 中，sandbox reward 成为管线瓶颈当且仅当 $n_{\mathrm{sbx}} < \lambda_{\mathrm{code}} \cdot t_{\mathrm{exec}}$。**证明**（路线：比较 $T_{\mathrm{reward}}$ 与 $T_{\mathrm{rollout}}$，代入 $B_{\mathrm{code}} = f_{\mathrm{code}} B$ 与 $\lambda_{\mathrm{code}} = f_{\mathrm{code}} \Theta / \bar T_{\mathrm{out}}$，关键一步是认出 $f_{\mathrm{code}} B$ 与 $B$ 约去后只剩 Little 需求）： $T_{\mathrm{reward}} > T_{\mathrm{rollout}}$ 当且仅当 $f_{\mathrm{code}} B \cdot t_{\mathrm{exec}} / n_{\mathrm{sbx}} > B \bar T_{\mathrm{out}} / \Theta$，约去 $B$ 得 $n_{\mathrm{sbx}} < f_{\mathrm{code}} \Theta \cdot t_{\mathrm{exec}} / \bar T_{\mathrm{out}} = \lambda_{\mathrm{code}} t_{\mathrm{exec}}$。证毕。完整展开留作练习 3。

代入： $\lambda_{\mathrm{code}} t_{\mathrm{exec}} = 6.1$，故 $n_{\mathrm{sbx}} \le 6$ 时 reward 拖停 rollout（ $T_{\mathrm{reward}} > T_{\mathrm{rollout}}$）， $n_{\mathrm{sbx}} \ge 7$（向上取整）时沙箱退出关键路径。这正是 Little 需求 $n_{\mathrm{sbx}} = 6.1$ 的 iteration 级读法：**provisioned 并发低于 Little 需求，reward 就成瓶颈**；高于需求，reward 藏在 rollout 里（4.4 §4.1 流式形态）。难题条件（ $t_{\mathrm{exec}} = 2$ s，4.4 讲过）：需求下界升到 $n_{\mathrm{sbx}} = 24.4$、上界降到 128 req/s， $\lambda_{\mathrm{code}} > 128$ 时闸成瓶颈——执行时间涨既推高需求并发又压低吞吐上界，双向收紧。

### 5.2 启动开销对 RL iteration 的影响与 warm pool 摊薄

启动开销怎么进 iteration？路线：每 iteration 冷启动 $B_{\mathrm{code}}$ 个沙箱，创建并发 $n_{\mathrm{create}}$ 受限，把启动折成 stage 时间，再对比 warm 认领——关键一步是认出 microVM 冷启动（秒到数十秒级）与 lite 原语组合（< 100 ms）差几个数量级，前者可主导 iteration。冷启动 stage 时间

$$
T_{\mathrm{boot}} = \frac{B_{\mathrm{code}} \cdot t_{\mathrm{boot}}}{n_{\mathrm{create}}} \qquad (3)
$$

两种设定代入（ $n_{\mathrm{create}}$ 教学标注）：

- **lite 原语组合**（ $t_{\mathrm{boot}} < 100$ ms，取 0.1 s 官方上界； $n_{\mathrm{create}} = 256$）： $T_{\mathrm{boot}} = 128 \times 0.1 / 256 = 0.05$ s。reward 阶段合计 = 执行 0.25 + 启动 0.05 = 0.30 s，启动占比 $0.05 / 0.30 = 16.7\text{％}$（与 4.4 §5.2 每请求占比 $0.1 / (0.5 + 0.1) = 16.7\text{％}$ 同条件互证）。
- **microVM 冷启动**（ $t_{\mathrm{boot}} = 46$ s，9.2 讲过：agent-sandbox **GKE 1.36.2** cold p50 42–50 s 中点； $n_{\mathrm{create}} = 64$）： $T_{\mathrm{boot}} = 128 \times 46 / 64 = 92$ s。

microVM 冷启动的 92 s 远超 rollout 10.49 s——reward 阶段主导整个 iteration。warm pool 把 create 换成 claim（ $t_{\mathrm{claim}} = 92$ ms，9.2 讲过：agent-sandbox warm p50 92 ms，**kops k8s 1.35.6** PR-level 条件）： $T_{\mathrm{claim}} = 128 \times 0.092 / 64 = 0.184$ s。同步 iteration 时长 $T_{\mathrm{iter}} = T_{\mathrm{rollout}} + T_{\mathrm{reward}} + T_{\mathrm{train}}$（教学假设：训练阶段与 rollout 等长， $T_{\mathrm{train}} = T_{\mathrm{rollout}} = 10.49$ s；执行侧 0.25 s）：

| 设定 | 启动 stage（s） | $T_{\mathrm{iter}}$（s） | reward 占 iteration |
| --- | --- | --- | --- |
| microVM 冷启动 | 92.0 | 113.2 | 81.5％ |
| microVM warm 认领 | 0.184 | 21.4 | 2.0％ |
| lite（ $n_{\mathrm{create}} = 256$） | 0.05 | 21.3 | 1.4％ |

冷启动 microVM 的 iteration 113.2 s 是 warm 21.4 s 的 5.3 倍，reward 占 81.5%——**warm pool 摊薄把启动开销从 iteration 关键路径移到后台 refill**，这是 RL 沙箱必须预启动的定量理由。

**跨环境条件注**：本表 warm 认领 92 ms 出自 kops k8s 1.35.6 PR-level 测试（45/s Poisson、4 pools），cold 46 s 出自 GKE 1.36.2 live 集群（20× e2-standard-16）——两者是不同测试环境的官方披露，本表把两个条件组合成教学对比以显摊薄量级，非同一环境实测；同环境精确摊薄须取同集群 warm/cold 对（9.2）。

摊薄判据（启动节省 × 请求率 vs 预启动持有成本）与 warm pool 容量 / 命中率 / break-even 见 9.2（不重推）；本章做的是把 9.2 的 warm/cold 时间差接回 RL iteration 时长。verl reward 阶段降 10–30% 的官方数字（§2.1）是同一机制的另一兑现：流式并行 + 独立 CPU 池把沙箱执行移出 GPU 关键路径。

> **坑**：把不同条件的启动时间混比。触发条件：把 lite < 100 ms、Firecracker 125 ms boot、agent-sandbox cold 42–50 s 放同一列直接比大小；现象：得出「lite 比 FC 快所以更好」的错误选型。规避：三者条件不同——lite < 100 ms 是容器内原语组合创建开销（无 kernel boot），FC 125 ms 是 microVM boot（minimal config，production 150 ms），agent-sandbox cold 42–50 s 含 K8S 调度 + 镜像拉取 + pod 启动（GKE 1.36.2 条件）。选型矩阵须按「隔离边界 × 同条件启动 × 开销」三维比（§6），三个来源分离见 9.1。

## 6. 沙箱选型决策：gVisor vs Kata vs Firecracker

选哪个沙箱？三维取舍：安全等级（隔离边界强度）× 开销（内存 + syscall）× 启动时间。隔离开销与隔离边界命题已在 9.1 讲过（不重推），本节用其结论做选型决策表。

| 方案 | 隔离边界 | 安全等级 | 内存开销 | 启动（同条件） | GPU 路线 | 快照 | 适用 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lite 原语组合 | 共享 host kernel | 低 | 小（无独立内核） | < 100 ms 创建 | 经 privileged | 无 | 信任内网评测 |
| gVisor | application kernel 双内核 | 高 | Sentry ~19.6 MB 固定 | syscall 拦截开销 | nvproxy（ioctl allowlist，无 DMA 校验） | checkpoint/restore | CPU-bound 不可信 |
| Kata | VM-per-pod 硬件虚拟化 | 高 | guest kernel + agent | VM boot | 仅 QEMU | 无原生 | 强隔离 + GPU |
| Firecracker | microVM KVM | 高 | VMM <= 5 MiB | 125 ms minimal / 150 ms production | 无 | snapshot CoW | 高密度多租户 |

读表三条结构线：

- **安全等级分两档**：lite 共享 host kernel（低），gVisor/Kata/FC 换内核边界（高）——多租户不可信代码只能选高档（§4.3 论断）。
- **开销形态不同**：gVisor 是 Sentry 固定内存 ~19.6 MB + syscall 拦截延迟（CPU-bound 无额外开销，官方「does not perform emulation or otherwise interfere with the raw execution of CPU instructions」）；FC 是 VMM <= 5 MiB + boot 时间；Kata 是 guest kernel + agent 内存。
- **GPU 路线分叉**：gVisor nvproxy 经 ioctl allowlist（无 DMA 校验，GPU ckpt arm64 不支持）、Kata GPU 仅 QEMU（`kata-qemu-nvidia-gpu-*`）、FC 无 GPU——GPU 沙箱在 gVisor 与 Kata QEMU 间选，FC 路线排除（硬件分区机制见 gpu 11.1，不展开）。

选型定量论断（9.1 的开销计算，不重推）：syscall-heavy 负载 gVisor 开销大、CPU-bound 负载开销小。systrap getpid tight-loop（n2-standard-4 debian-11，[gVisor, docs](../references.md) blog）：native 239 ns / systrap-opt 1017 ns ≈ 4.3×——这是 syscall 拦截的结构性开销；而 CPU 指令不经模拟，CPU-bound ML workload 开销小。所以**代码执行 reward（编译 + 跑单测，syscall 中等）与 agent tool use（命令执行，syscall 中等）选 gVisor 开销可接受；纯 CPU 密集计算选 gVisor 几乎无损；需要 GPU 选 Kata QEMU 或 gVisor nvproxy**。

密度上界（9.1 的密度计算）：单 host 沙箱数受内存与创建速率双限。FC VMM <= 5 MiB（SPECIFICATION CI-enforced，[Firecracker, docs](../references.md)）理论内存密度高，但创建速率受 design.md「5 microVMs per host core per second」限（per-core 速率，36 核例 180/s）——内存不是唯一闸，创建速率与 CPU 核数共同定密度。三个来源要分开读（9.1 讲过）：paper < 5 MB（整体承诺）≠ SPECIFICATION <= 5 MiB（VMM 侧）≠ paper §5.2 ~3 MB（实测 VMM 进程）；homepage 150/s/host ≠ design.md 5/core/s。

决策路线（可判定）：信任内网 + 单租户评测 → lite（< 100 ms 换吞吐）；不可信 + CPU-bound → gVisor（双内核 + CPU 无损）；不可信 + GPU → Kata QEMU（硬件虚拟化 + GPU passthrough）或 gVisor nvproxy（ioctl allowlist）；高密度多租户 + 快照复用 → Firecracker（<= 5 MiB + snapshot CoW + warm pool，9.2）。编排成熟度另注：agent-sandbox v1.0.12 API 仍 v1beta1（controller 1.0.x），经 RuntimeClass 委托上述运行时做隔离（orchestrator 非隔离实现，9.2 讲过）；选型须把编排层成熟度与运行时隔离强度分开看。

本章只讲沙箱接回 RL 管线的吞吐/启动计算与选型，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 隔离边界命题与开销计算 | 9.1 |
| warm pool 容量 / 命中率 / break-even 与快照恢复 | 9.2 |
| RL 数据管线、并发计算与背压 | 4.4 |
| RLVR 规则验证器 | training 9.5 |
| weight sync 与版本 backpressure | 4.3 |
| MIG/vGPU 硬件分区机制 | gpu 11.1 |
| RL 组件联动全景 | 10.1 |

## 总结

本章的心智模型是「沙箱是 RL 管线的一个供给站」：code reward 把判分外包给独立 CPU 池，GPU 不再等代码跑完；agent tool use 把沙箱变成多轮交互环境，session 保活与路由亲和成为编排重点。供给站够不够快，用 Little 需求判断——provisioned 并发低于 λ_code·t_exec = 6.1，reward 就拖停 rollout。

启动开销是另一条关键路径：microVM 冷启动把 iteration 拉到 113.2 s（reward 占 81.5%），warm 认领把它压回 21.4 s——5.3 倍的差距就是 RL 沙箱必须预启动的定量理由。选型则按安全 × 开销 × 启动三维走：多租户不可信必须换内核，GPU 只在 gVisor nvproxy 与 Kata QEMU 之间选。下表汇总本章论断与数值，供查阅。

| 论断 | 计算 / 证据 | 回指 |
| --- | --- | --- |
| code reward = 沙箱跑单测全过为 1（RLVR）；verl sandbox-fusion 远程 CPU 池，reward 阶段降 10–30% | training 9.5 §1 式 (1) 讲过；verl docs 官方数字 | §2.1、练习 1 |
| SandboxFusion lite = overlayfs(lowerdir=/)+chroot+cgroup v1+netns+pid ns，无 nsjail/seccomp，< 100 ms，privileged 前提，弱隔离 | isolation.py/base.py L162-171；共享 host kernel | §2.2、练习 4 |
| agent tool use：tool call→sandbox→observation 回填，T 随轮数涨，session-affine 路由 + 沙箱 session 保活 | verl AgentLoop sticky / AReaL DataProxy；4.4 §5.3 讲过 | §3 |
| egress 责任分层：FC 外置 host / E2B nftables / agent-sandbox 禁 RFC1918+metadata / gVisor 容器层 | 跨源对照表；防御性边界构成 | §4.1 |
| 多租户不可信代码须换内核边界（gVisor/Kata/FC），原语组合不够；沙箱非安全架构替代品 | §4.3 论断；gVisor 三类不保护范围 | §4.3、练习 4 |
| 沙箱 reward 供给 r_sbx = n_sbx/t_exec；T_reward = B_code·t_exec/n_sbx；瓶颈 iff n_sbx < λ_code·t_exec = 6.1 | 式 (1)(2)；命题 1；4.4 式 (5) 讲过 | §5.1、练习 2/3 |
| 启动 stage T_boot = B_code·t_boot/n_create；microVM 冷 92 s → iteration 113.2 s（reward 占 81.5%），warm 0.184 s → 21.4 s | 式 (3)；9.2 warm/cold（跨环境组合）；5.3× | §5.2、练习 2 |
| 选型三维：安全（换内核 vs 共享）× 开销（Sentry 19.6 MB / VMM 5 MiB）× 启动；GPU 仅 gVisor nvproxy / Kata QEMU | 决策表；9.1 开销计算；三个来源分离 | §6、练习 4 |

## 练习

1.（计算 · [10]）code reward 与 RLVR。(a) 代码题 reward 怎么给（training 9.5 §1 式 (1) 的 verify 在代码题里是什么）？(b) verl sandbox-fusion 的 max_concurrent / memory_limit_mb 默认值各是多少？(c) 先预测再答：reward 阶段降 10–30% 是沙箱执行变快了还是编排形态变了？校验：(a) 沙箱跑预定义单测全过为 1；(b) 256 / 1024 MB（§2.1 配置键）；(c) 编排形态（移沙箱到独立 CPU 池流式并行，GPU 不等代码），非沙箱变快（§2.1 机制读法）。

2.（计算 · [20]）沙箱 reward 吞吐与启动开销（式 (1)(2)(3)）。本章设定 $\lambda_{\mathrm{code}} = 12.21$ req/s、 $t_{\mathrm{exec}} = 0.5$ s、 $B_{\mathrm{code}} = 128$、 $T_{\mathrm{rollout}} = 10.49$ s。(a) 用式 (2) 算 $n_{\mathrm{sbx}} = 7 / 64 / 256$ 的 $T_{\mathrm{reward}}$，并判各是否瓶颈；(b) 用式 (3) 算 microVM 冷启动（ $t_{\mathrm{boot}} = 46$ s、 $n_{\mathrm{create}} = 64$）与 warm 认领（ $t_{\mathrm{claim}} = 0.092$ s）的启动 stage 时间；(c) 先预测再算：冷启动 microVM 的 $T_{\mathrm{iter}}$（ $T_{\mathrm{train}} = T_{\mathrm{rollout}}$、执行侧 0.25 s）是 warm 的几倍？校验：(a) 9.14 / 1.00 / 0.25 s， $n_{\mathrm{sbx}} = 7$ 起非瓶颈（命题 1 阈值 6.1）；(b) 92 s / 0.184 s；(c) 约 5.3×（113.2 / 21.4，§5.2 表）。

3.（推导 · [30]）证明命题 1（沙箱 reward 瓶颈判据）。(a) 写出 $T_{\mathrm{reward}} = B_{\mathrm{code}} t_{\mathrm{exec}} / n_{\mathrm{sbx}}$ 与 $T_{\mathrm{rollout}} = B / r_{\mathrm{roll}}$，代入 $B_{\mathrm{code}} = f_{\mathrm{code}} B$、 $r_{\mathrm{roll}} = \Theta / \bar T_{\mathrm{out}}$；(b) 解 $T_{\mathrm{reward}} > T_{\mathrm{rollout}}$ 得 $n_{\mathrm{sbx}}$ 阈值，说明为何约去 $B$ 后只剩 Little 需求 $\lambda_{\mathrm{code}} t_{\mathrm{exec}}$；(c) 用本章设定数值验证阈值 6.1 与 §5.1 表一致（ $n_{\mathrm{sbx}} = 6$ 瓶颈、7 非）；(d) 若换异步 RL（reward 流式藏在 rollout 里，4.4 §4.1），瓶颈判据是否仍是这个形式（提示：异步下 reward 不在 iteration 关键路径，判据改为供给速率 $r_{\mathrm{sbx}} \ge \lambda_{\mathrm{code}}$ 的稳态条件，接 4.4 §6 min）。校验：(b) 阈值 $= \lambda_{\mathrm{code}} t_{\mathrm{exec}}$，与 4.4 式 (5) 需求 $C$ 同值；(c) 6.1（§5.1）；(d) 异步判据是速率匹配而非 iteration 时长比较。

4.（分析 · [40]）沙箱选型与安全边界。

   (a) 列 lite 五原语各限什么、为什么仍共享 host kernel（隔离强度 tier 低于 gVisor/Kata/FC，完整计算见 9.1），并给多租户不可信代码不能用 lite 的边界反例；(b) 用 §6 决策表，为「公有云多租户 agent 平台跑任意用户代码 + 部分 tool 需 GPU」选运行时并说明三维取舍（安全 × 开销 × 启动 × GPU 路线）。

   (c) 用 §5.2 摊薄计算给 warm pool 预启动的判据（启动占比 × 请求率 vs 持有成本，break-even 见 9.2），并指出 microVM 冷启动为何比 lite 更需要 warm pool；(d) 列 egress 责任在 FC / E2B / agent-sandbox 各落哪层，说明「选了 microVM 不等于有了 egress 边界」。

   校验：(a) 五原语与 §2.2 一致、无 nsjail/seccomp，反例须含「共享内核 + 无 seccomp」；(b) GPU 仅 gVisor nvproxy / Kata QEMU，FC 无 GPU 排除（§6）；(c) 判据须含持有成本（9.2 break-even），microVM 冷 46 s vs lite 0.1 s 差 ~460×；(d) FC 外置 host / E2B per-sandbox nftables / agent-sandbox managed NetworkPolicy（§4.1 表）。

## 参考

- [SandboxFusion, repo](../references.md)：bytedance/SandboxFusion HEAD 469de084（key: sandboxfusion-repo，教学参照，无 tag）——run_config.py isolation Literal['none','lite'] / lite docstring「< 100 ms overhead」；isolation.py overlayfs lowerdir=/ + cgroup v1 + netns；base.py L162-171 cgexec + unshare --pid + ip netns exec + chroot（默认 mem 4G/cpu 1，无 nsjail/seccomp）；HTTP POST /run_code；privileged container 前提（§2）
- [verl, repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo，教学参照）——utils/reward_score/sandbox_fusion/utils.py call_sandbox_api（DEFAULT_TIMEOUT=10 / MAX_RETRIES / threading.Semaphore）；AgentLoop wake/sleep + least-request 首 turn + sticky session（§2-3）
- [verl, docs](../references.md)：verl 官方 docs（key: verl-docs，[C] 官方规格披露·一手权威）——sandbox_fusion_example（reward 阶段降 10–30% / max_concurrent 256 / memory_limit_mb 1024 / reward_manager prime）；agent_loop（wake/sleep / least-request / sticky session）；reward_loop（流式条件）（§2-3）
- [gVisor, docs](../references.md)：gVisor 官方 docs（key: gvisor-docs，[C] 官方规格披露·一手权威，9.1 已讲）——Sentry 双内核 / never passes through any system call / Gofer；systrap getpid 239/15400/2376/1017 ns；Sentry ~19.6 MB；CPU-bound 无额外开销；nvproxy ioctl allowlist 无 DMA 校验 / GPU ckpt arm64 不支持；三类不保护范围（§4/§6）
- [Kata, docs](../references.md)：Kata Containers 官方 docs（key: kata-docs，[C] 官方规格披露·一手权威，9.1 已讲）——VM-per-pod / shimv2 / kata-agent；GPU/TDX/SEV-SNP 仅 QEMU（`kata-qemu-nvidia-gpu-*`）；双层隔离（§6）
- [Agache et al., 2020](../references.md)：Firecracker: Lightweight Virtualization for Serverless Applications，NSDI 2020 pp 419-434，[A]（key: firecracker-paper，无 arXiv，9.1 已讲）——< 5 MB / 125 ms / 150 microVMs/s/host；jailer seccomp 24 syscalls + 30 ioctls；warm pool Little's law（§6）
- [Firecracker, docs](../references.md)：Firecracker homepage + SPECIFICATION.md（key: firecracker-docs，[C] 官方规格披露·一手权威，9.1 已讲）——VMM <= 5 MiB CI-enforced / 125 ms minimal / 150 ms production / 5 microVMs per host core per second；三个来源分离（§6）
- [Firecracker, repo](../references.md)：firecracker-microvm/firecracker v1.18.0（key: firecracker-repo，教学参照，9.1/9.2 已讲）——design.md egress「does not perform any network traffic filtering... filtered at the host-level」；snapshot CoW / 多次 resume insecure / VMGenID（§4/§6）
- [agent-sandbox, docs](../references.md)：K8S Agent Sandbox docs（key: agent-sandbox-docs，[C] 官方规格披露·一手权威，9.2 已讲）——warm p50 92 ms（**kops k8s 1.35.6** PR-level，45/s Poisson、4 pools）vs cold 42–50 s（**GKE 1.36.2** live，20× e2-standard-16），两个条件不同环境（§5.2 跨环境注）；threat_model managed NetworkPolicy 禁 RFC1918 + metadata / automountServiceAccountToken false / 系统 label 保护 / Router SSRF check；orchestrator 委托 RuntimeClass（§4-5）
- [E2B, runtime](../references.md)：e2b-dev/runtime（key: e2b-runtime-repo，教学参照，9.2 已讲）——create=resume snapshot + userfaultfd lazy pages + CoW rootfs；per-sandbox nftables egress + SNI/Host allow/deny；pause/resume 保留 memory+filesystem；fork ≤ 100/request（§3-4）
- [AReaL, repo](../references.md)：areal-project/AReaL v2.1.1（key: areal-repo，教学参照）——agent_service Gateway→Router（session-affine）→DataProxy（session 状态，Worker 1:1）→Worker（§3）
- 纯文字指引（不挂链接）：training 9.5 §1 式 (1)（RLVR 规则验证器 / ProcessPoolExecutor 4 worker / 30 s 超时）；4.4 §2-3（experience 数据流 / 容量计算）/ §4.1（reward 三路径 / 流式条件）/ §5.2 式 (5)（并发计算 C=λ_code·t_exec / 上界 / 启动占比）/ §5.3（多轮数据流）/ §6（管线稳态 min / 背压）；9.1（隔离原语边界 / 隔离开销 / 隔离边界命题 / 三个来源分离 / 密度计算）；9.2（warm pool Little's law 命中率 / break-even / 快照恢复时间 / pause-resume）；4.3（weight sync / 版本 backpressure）；gpu 11.1（MIG/vGPU 硬件分区机制）；10.1（RL rollout→reward→sandbox→train→weight sync 联动闭环）
