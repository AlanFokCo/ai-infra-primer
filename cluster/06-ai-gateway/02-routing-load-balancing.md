# 6.2 路由与负载均衡（Routing and Load Balancing）

> 6.1 装好了决策点（EPP），本章回答决策点里配什么：五类路由策略各买什么、付什么价。三个计算——cache-affinity 与 load-balance 权衡的临界热份额（纯亲和何时必然过载）、session affinity 的 KV 复用（8 轮会话 10.2× prefill 差）、retry/fallback 的命中损失；外加多集群路由、PD 两阶段决策与健康摘除的网关侧编排 | 前置：6.1（InferencePool/EPP/ext_proc 协议）、5.3（PD 分离 K8S 部署形态）；inference 8.4 §4（成本模型命题 1，取结论不重推）、inference 4.1/4.2/4.3（引擎内调度边界）、inference 8.5 §4/§6/§7（grace/迁移/健康）、inference 1.3（ρ 稳定性，指针） | 锚点：production-stack vllm-stack-0.1.14（[vLLM project, production-stack repo](../references.md)，教学参照）、AIBrix v0.8.0（[AIBrix, docs](../references.md)，[C]）、llm-d-router v1.0.0（[llm-d, router repo](../references.md)，教学参照）、Dynamo v1.7.0（[NVIDIA, Dynamo docs](../references.md)，[C]）、GIE v1.6.2（[Kubernetes SIGs, GIE docs](../references.md)，[C]）——版本与源码行号 2026-11-29 独立核实（GitHub API@tag + 官方 docs）

## 1. 两层调度：网关选实例，引擎选 iteration

网关的 least-request 策略知道引擎下一步 iteration 跑哪些请求吗？不知道。引擎的 cache-aware 调度知道集群里哪台实例持有这条请求的前缀吗？也不知道。LLM serving 的调度因此分两层，各管一段信息：**网关路由**在请求到达时决定「去哪台实例」（一次性决策，失败可 retry），**引擎内调度**在实例内决定「这条请求进哪个 iteration 的 batch」（逐 iteration 连续决策，可抢占可重排）。两层互补而非重复——本章讲第一层的策略与计算，第二层只给边界指针。

```text
网关层（本章）                          引擎层（inference P4，recap 边界）
─────────────                          ──────────────────────────────
请求到达 ─► 路由策略选实例              waiting queue ─► 每 iteration 组 batch
  信号：prefix index / KV util /          信号：本地块表 / 本地前缀树 /
        queue depth / session id                running batch / 抢占成本
  决策频率：每请求一次（+retry）          决策频率：每 iteration（continuous batching）
  可见范围：跨实例 metrics（有 staleness） 可见范围：本实例完整状态
        │                                        ▲
        └────── 选中实例 ────────────────────────┘
  引擎 metrics（num_requests_waiting / KV usage / prefix events）回传网关 = 第一层信号源
```

（ASCII 重绘自 llm-d EPP docs 信号清单 + inference 4.1/4.2 调度架构，2026-11-29 核实。）

引擎层的边界（inference 4.1/4.2/4.3，不重推）：4.1 讲 continuous batching 迭代级调度与 static batching 的浪费（Orca）；4.2 讲三队列架构、抢占成本（recompute vs swap）与 SGLang cache-aware 调度（LPM/DFS 序）；4.3 讲 chunked prefill 与混合批。引擎内调度的一切数学归这些章；本章只讲**跨实例**的策略配置与权衡。两层的 cache-aware 也不重复：引擎 LPM 排的是「本实例等待队列里谁先跑」，网关 prefix-aware 排的是「这条请求去哪台实例」——前者优化单机命中顺序，后者优化集群命中落点（6.1 §6）。

**本章设定**（与 6.1 同一组平台与负载，全章算例都用它）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台 | K8S v1.37 / GIE v1.6.2 / llm-d-router v1.0.0 / production-stack vllm-stack-0.1.14 / AIBrix v0.8.0 / Dynamo v1.7.0 | 官方 docs 与 repo@tag |
| 模型 | Llama-3.1-8B（ $N = 7.50 \times 10^{9}$ 、 $\kappa L = 128$ KiB/token，取 inference 2.2） | 6.1 同一负载 |
| 实例 | vLLM TP=1 单卡 H100 × 8（ $n_{\mathrm{inst}} = 8$ ）， $F_{\mathrm{eff}} = 494.75$ TFLOPS、 $C_P = 32{,}983$ token/s | 6.1 §5 |
| 路由教学值 | $\lambda = 40$ req/s、 $\mu_{\mathrm{inst}} = 10$ req/s、热前缀请求份额 $f = 0.8$ 、load gate $\rho_{\mathrm{gate}} = 0.7$ | 显式标注，非实测 |
| 会话教学值 | $K = 8$ 轮、每轮新消息 $m = 256$ token、每轮回答 $a = 512$ token、system prompt 512 token 全实例驻留 | 显式标注 |

表中 μ_inst 按 SLO 容量计：TTFT/TPOT 约束下可持续的到达率，不是引擎物理极限。「每实例缓存只驻留一个前缀」是容量受限的教学简化（§3 展开）。生产数字一律引官方/厂商披露并说明测量条件。

符号区分（排队语义在本章开头一次说清）：

- $\rho$ = 排队利用率/负载因子（ $\rho_i = \lambda_i/\mu_{\mathrm{inst}}$ ，见 inference 1.3），不是 GPU 利用率 $u_{\mathrm{GPU}}$ ；收敛比不用 $\rho$ 表示，而是另用记号或以文字「收敛比」表示，避免与排队利用率混淆。
- $\lambda$ = 到达率、 $\mu_{\mathrm{inst}}$ = 单实例服务率（SLO 容量教学值）； $W_q$ = 纯排队等待，本章只给指针（6.3/inference 1.3），不重推 M/M/1/Kingman。
- $f$ = 热前缀请求份额、 $f^{\ast}$ = 临界热份额、 $\rho_{\mathrm{gate}}$ = load gate 阈值（教学值）、 $\rho_{\max}$ = 池内实例最大利用率（表头写 ρ_max）。
- $K$ = 会话轮数、 $m$ = 每轮新消息 token、 $a$ = 每轮回答 token（ $a$ 本章局部声明，不是通信里的 $\alpha$ ）、 $\Delta_{\mathrm{hist}} = m + a$ = 每轮历史增量、 $H_k = (k-1)\Delta_{\mathrm{hist}}$ = 第 $k$ 轮历史长度。
- $T_{\mathrm{hit}}$ = 命中前缀长度（与 6.1 同一记号）、 $V_{\mathrm{prefix}} = T_{\mathrm{hit}} \thinspace \kappa L$ = 单前缀 KV 字节（ $V$ 本章局部）。
- $\tau$ = 每 token 时延（取 inference 8.5 的 20 ms；本章 $\tau$ 指 TPOT，不是采样温度）； $D_{\mathrm{queue}}$ = 队列深度（与 6.1 同一声明）。
- 配额写 $q_{\mathrm{quota}}$ 或文字 quota（裸字母 $q$ 在 inference 指 TTFT 预算，故本章的 $q$ 一律带下标）；模型级 priority 与租户 $q_{\mathrm{quota}}$ 治理归 6.3。

> **说明**：inference 8.4 §4.2 的成本模型式 (1)/命题 1-2、inference 8.5 §4 grace 迁移、§6 rerouting 哲学、§7 故障三分，本章都取结论代入，不重推；inference 1.3 的排队计算只给指针；cluster 5.3 的 PD 部署四形态本章 §7 只讲路由视角。本章讲的是网关策略目录与配置、命中率/负载权衡、session 复用，以及 fallback/多集群/健康的网关编排。代码只到配置级（routingLogic / routing-strategy / EndpointPickerConfig），引擎内部实现见 inference 维度。数值例均为教学假设（显式标注）并经独立 Python 重算核对，教学配置标「教学用，非生产配置」。

## 2. 策略目录：五类策略 × 三个平台

路由策略的名字在各平台不统一，信号与语义才统一。按信号分五类，对到三个平台的已核实实现（production-stack `helm/values.yaml` L577 enum + `routing_logic.py`@vllm-stack-0.1.14 行号；AIBrix gateway-plugins 页；llm-d-router v1.0.0 插件清单）：

| 策略类 | 信号 | production-stack | AIBrix | llm-d-router |
| --- | --- | --- | --- | --- |
| round-robin / 随机 | 无（轮转/均匀） | `roundrobin`（默认） | random | random-picker |
| least-request / 负载 | running 请求数、队列深度、token 积压 | prefixaware 阈值下 fallback least-inflight（`request_stats`）；LoadAwareRouter 继承 KvawareRouter（L483） | least-request / least-request-top-k / least-busy-time / least-latency / least-utilization / power-of-two | queue-scorer / running-requests-size-scorer / token-load-scorer |
| prefix-aware | 前缀匹配长度 | `prefixaware`（HashTrie，L852；chunk 128 字符） | prefix-cache / prefix-cache-preble / KV sync mode | prefix-cache-scorer + prefix-cache-affinity-filter |
| KV-aware | KV 位置/占用率 | `kvaware`（LMCache controller + HashRing，L286；`kv_aware_threshold` 默认 2000） | least-kv-cache | kv-cache-utilization-scorer |
| session affinity | 会话标识 | `session` | session-affinity（Redis-backed，v0.8） | session-affinity-scorer |
| SLO-aware（扩展类） | 预测 TTFT/TPOT | — | slo | latency-scorer + slo-headroom-tier-filter（Latency Predictor） |
| PD 路由（§7） | role + 两阶段决策 | `disaggregated_prefill` / `disaggregated_prefill_orchestrated` | pd（+ standard overflow） | prefill/decode-filter + disagg-profile-handler |

所谓 least-request，是指选当前活跃请求数最少的实例——它是引擎内「等待队列长度」的跨实例代理信号（网关看到的是 metrics 快照，不是引擎 iteration 级实时状态，staleness 见下）。所谓 power-of-two，是指随机抽两个候选选较轻者——用随机化换信号精度。配例：8 实例队列深度 (3,1,4,1,5,9,2,6)，least-request 选深度 1 的两台之一；power-of-two 抽到 (5,2) 选 2——后者不保证全局最小，但避免了所有网关副本同时涌向同一台「最小」实例。

策略选择入口三平台各异：production-stack 用 helm `routingLogic` enum（`roundrobin`/`session`/`prefixaware`/`kvaware`/`disaggregated_prefill`/`disaggregated_prefill_orchestrated`，`values.yaml` L577 逐字）；AIBrix 支持 per-request `routing-strategy` HTTP header / `ROUTING_ALGORITHM` env / model config annotation 三级；llm-d 用 EndpointPickerConfig（`llm-d.ai/v1`）+ ProfileHandler 多 profile（6.1 §4）。

**信号 staleness 与 herd（多网关副本的共有坑）**。AIBrix router 维护本地高频 pod metrics cache（periodic pull + subscription，热路径不阻塞 live query）——这是 least-request 便宜的代价：信号是快照。多个网关副本读到同一份「实例 X 最闲」快照，会同时把请求发往 X，X 瞬间变最忙——herd（羊群效应）。AIBrix v0.8 的 least-request-top-k 即为此设：从最闲的 k 个候选里随机选，打破同步。llm-d 的 weighted-random-picker（lottery）与 power-of-two 是同一原理在不同阶段的实现：**随机化是 stale 信号下 herd 的标准解药**，三平台各配一处。

> **提点**：策略目录的记忆锚不是名字而是信号——「无信号（轮转）/ 负载信号 / 局部性信号 / 会话信号 / SLO 信号」。名字随平台漂移（least-request vs queue-scorer vs token-load-scorer），信号不变；选型先问「我有什么信号、信号多新」，再问「叫什么」。

## 3. 命中率与负载的权衡：临界热份额

亲和把热前缀请求集中到持有 KV 的实例，命中率升、负载也集中；负载均衡把请求摊平，负载平、命中率降（容量受压下）。这个权衡有没有一个可判定的分界点？有——临界热份额。分三步：先给教学模型与三策略稳态表，再推纯亲和的负载上界与临界份额命题，最后算 KV 去重收益随 spill 消失。关键一步是热实例利用率对热份额线性，分界点有闭式。

教学模型（显式假设）： $n_{\mathrm{inst}} = 8$ 、 $\lambda = 40$ req/s、 $\mu_{\mathrm{inst}} = 10$ req/s；请求 80% 共享热前缀 P（ $f = 0.8$ ）、20% 共享前缀 Q。

**每实例缓存只驻留一个前缀**是容量受限的教学简化——真实 KV 预算 60 GiB 可驻留 384 MiB 前缀上百份，容量压力来自长前缀 + 多会话 + running KV 共池（inference 2.1/2.2）；此处压缩到单前缀使权衡可判定。保留策略取教学约定「留多数派」，不是严格 LRU 语义——严格 LRU 留最近使用者，Q 会在短暂窗口驻留并可被后续 Q 命中，h = 0.8 依赖这条约定。稳态忽略预热（warmup）。三策略稳态：

| 策略 | 命中率 h | ρ_max | 驻留 KV 份数 | 判定 |
| --- | --- | --- | --- | --- |
| round-robin | 0.8 | 0.5 | 8（全 P） | 负载均；Q 在容量压力下几乎全 miss |
| 纯亲和（P→实例1，Q→实例2） | 1.0 | 3.2（≥1 不稳定） | 2（P、Q 各一） | 全命中 + 去重，但热实例过载 |
| gated 亲和（ρ_gate=0.7） | 1.0 | 0.8 | 8（7P+1Q） | 全命中 + 负载封顶；去重收益随溢出（spill）消失 |

round-robin 行的机制：每实例收到 P:Q = 4:1，单前缀容量下保留多数派 P（教学约定，见上），Q 请求几乎总 miss（h = f = 0.8）；负载 ρ_i = 40/(8×10) = 0.5 均匀。纯亲和行的机制：P 全落实例 1（32 req/s），Q 全落实例 2（8 req/s），全命中但负载集中。

**纯亲和的负载上界。** 热实例到达率 $f\lambda$ ，利用率

$$
\rho_{\mathrm{hot}} = \frac{f \lambda}{\mu_{\mathrm{inst}}} \qquad (1)
$$

**命题 1**（临界热份额）：纯亲和 SLO-安全（ $\rho_{\mathrm{hot}} \le \rho_{\mathrm{gate}}$ ）当且仅当 $f \le f^{\ast} = \rho_{\mathrm{gate}} \thinspace \mu_{\mathrm{inst}} / \lambda$ ； $f^{\ast}$ 对 $\mu_{\mathrm{inst}}$ 线性、对 $\lambda$ 反比。

**证明**（两步）：

1. 式 (1) 对 $f$ 严格单调增， $\rho_{\mathrm{hot}} \le \rho_{\mathrm{gate}}$ 解出 $f \le \rho_{\mathrm{gate}} \mu_{\mathrm{inst}}/\lambda$ ，取等即 $f^{\ast}$ 。证毕。
2. 代入： $f^{\ast} = 0.7 \times 10/40 = 0.175$ ；本章 $f = 0.8 \gt 0.175$ ， $\rho_{\mathrm{hot}} = 3.2 \ge 1$ ——排队不稳定（ $\rho \lt 1$ 稳定性条件见 inference 1.3，不重推），纯亲和在此 workload 下**必然过载**，不是调参能救的。

边界正例： $f = 0.1 \le f^{\ast}$ ， $\rho_{\mathrm{hot}} = 0.4$ 安全——热份额小时纯亲和全命中 + 去重 + 安全，亲和不是总错，取决于 $f$ 。

**gated 亲和与 KV 去重。** load gate 把热实例封顶在 $\rho_{\mathrm{gate}}$ ：实例 1 接 7 req/s P（命中），溢出 $32 - 7 = 25$ req/s P 摊到实例 3–8（6 台各 4.17 req/s，ρ ≈ 0.417，只收 P → 缓存 P → 命中）；Q 8 req/s 落实例 2（ρ = 0.8）。gate 只封顶热前缀 P 的粘性亲和——Q 的 ρ = 0.8 $\lt$ 1 稳定、不 spill，这是亲和保留的负载代价。h 仍 1.0，ρ_max = 0.8。

> **注意**（教学简化）：真实 load gate 按实例作用、不分前缀——llm-d TTFT load gate 看实例 TTFT，超限即破该实例全部粘性亲和；此处为保 Q 命中可判定而只封顶 P。

代价在 KV 去重：单前缀 KV $V_{\mathrm{prefix}} = T_{\mathrm{hit}} \thinspace \kappa L = 3072 \times 128$ KiB = 384 MiB，

$$
V_{\mathrm{dup}} = n_{\mathrm{copies}} \cdot V_{\mathrm{prefix}} \qquad (2)
$$

**符号**： $n_{\mathrm{copies}}$ = 热前缀驻留份数。RR 8 份 = 3 GiB；纯亲和 2 份（P+Q）= 768 MiB，省 6 份 = 2.25 GiB；gated 亲和 7P+1Q = 8 份 = 3 GiB，**去重收益归零**——spill 份额 $(f\lambda - \rho_{\mathrm{gate}}\mu_{\mathrm{inst}})/(f\lambda) = 25/32$ ≈ 78.1%，热流量大部分被摊到冷实例，它们各自缓存 P，份数回到 RR 水平。结论：**gate 买的是负载安全，不是容量去重；f 越大，去重收益越被 spill 吃掉**。

inference 8.4 §4.2 已证「cache-hot 不保证选中」（命中信用只折 prefill 项，活跃负载可压倒亲和，例子是 A 820 对 B 300）；本章命题 1 是同一原理在网关策略层的定量化——亲和的负载上界与临界份额。网关侧把这条原理做成配置旋钮（已核实）：

- production-stack `prefixMinMatchLength`（默认 0 = 禁用）：最长前缀匹配短于阈值则 fallback least-inflight（`request_stats` 信号）；`values.yaml` L579-585 逐字注释「Prefix matches are computed in chunks (chunk size defaults to 128 characters), so this threshold is effectively quantized to that granularity」——阈值按 128 字符 chunk 量子化，设 100 与设 128 等效。
- production-stack `kv_aware_threshold`（默认 2000，`routing_logic.py` L296）：KV-aware 路由的命中阈值，低于阈值走负载信号。
- llm-d prefix-cache-affinity-filter 的 **TTFT load gate**：热实例 TTFT 超 gate 直接在 Filter 阶段剔除（6.1 §4），破 stickiness。
- AIBrix least-request-top-k：负载信号侧的随机化（§2 herd）。

决策规则（可判定）： $f \le f^{\ast}$ → 纯亲和（全命中 + 去重 + 安全）； $f \gt f^{\ast}$ → gated 亲和/spill（保命中、封顶负载、放弃去重）或 RR（接受容量压力下的 Q 类 miss）。第三条路——共享存储让任何实例命中任何前缀（DeepInfer 3FS，见 inference 2.2 §6）——以取回带宽为代价同时保命中与负载（带宽计算见 inference 2.4/8.3），选型不是「共享存储一定好」。

## 4. Session affinity：会话历史不重算

多轮会话的第 $k+1$ 轮 prompt = 前 $k$ 轮历史 + 新消息（inference 2.2 §1）。历史 KV 在上一轮服务的实例上——会话亲和（session affinity，按会话标识把同会话请求固定到同实例）买的就是「历史不重算」。这个收益多大？分三步：先算理想 sticky 的每轮 prefill，再算均匀放置的期望重算（落点概率 × 历史长度），最后求和代入。关键一步是历史长度随轮数线性增长，重算量是等差级数。

理想 sticky（system prompt 全实例驻留、历史与上轮回答 KV 均在本实例、无驱逐）：每轮只 prefill 新消息 $m$ ， $K$ 轮总 prefill token

$$
P_{\mathrm{sticky}} = K \thinspace m \qquad (3)
$$

均匀放置（每轮独立均匀落点，历史在上轮实例，落中概率 $1/n_{\mathrm{inst}}$ ）：第 $k$ 轮历史 $H_k = (k-1)\Delta_{\mathrm{hist}}$ 以概率 $1 - 1/n_{\mathrm{inst}}$ 重算，期望总 prefill

$$
P_{\mathrm{uniform}} = K \thinspace m + \left(1 - \frac{1}{n_{\mathrm{inst}}}\right) \Delta_{\mathrm{hist}} \frac{K(K-1)}{2} \qquad (4)
$$

**符号**： $K$ = 轮数； $m$ = 每轮新消息 token； $\Delta_{\mathrm{hist}} = m + a$ = 每轮历史增量（新消息 + 上轮回答）； $n_{\mathrm{inst}}$ = 实例数。回答 KV 由 decode 生成时已算（sticky 下轮复用），故增量含 $a$ ；system prompt 驻留假设使首轮后不重算；驱逐边界见下。

**命题 2**（session affinity 复用收益）：理想 sticky 总 prefill 为 $K m$ ；均匀放置期望总 prefill 为式 (4)，两者差 $(1 - 1/n_{\mathrm{inst}}) \Delta_{\mathrm{hist}} K(K-1)/2$ ，对 $K$ 二次增长、对 $n_{\mathrm{inst}}$ 单调增（ $n_{\mathrm{inst}} = 1$ 时差为零）。

**证明**（要点）：sticky 每轮命中全部历史，只算 $m$ ；均匀放置第 $k$ 轮历史命中概率 $1/n_{\mathrm{inst}}$ （上轮落点均匀），期望重算 $(1-1/n_{\mathrm{inst}}) H_k$ ，对 $k$ 求和用等差级数 $\sum_{k=1}^{K} (k-1) = K(K-1)/2$ ；完整证明留作练习 2。证毕。

代入本章设定（ $K = 8$ 、 $m = 256$ 、 $a = 512$ 、 $\Delta_{\mathrm{hist}} = 768$ 、 $n_{\mathrm{inst}} = 8$ ）： $\sum H_k = 768 \times 28 = 21504$ token；sticky 总 prefill $= 8 \times 256 = 2048$ token；均匀期望 $= 2048 + 0.875 \times 21504 = 20864$ token——**10.2×**。按 $C_P = 32983$ token/s 折 prefill 计算时间：sticky 62.09 ms vs 均匀 632.56 ms，省 570.47 ms（每轮均值 7.76 vs 79.07 ms，理想线性值，不含排队与 decode）。

第 8 轮 prompt = 512 + 7×768 + 256 = 6144 token，KV = 768 MiB，单卡 60 GiB 预算内——会话 KV 驻留可行。**边界反例**： $n_{\mathrm{inst}} = 1$ 两式相等（无路由自由度）；引擎驱逐/TTL 到期（inference 2.2 §5）让 sticky 也 miss——**亲和不是命中保证**，与 6.1 §6 坑注、inference 8.4 命题 1 同一原理。

实现与多副本一致性（已核实）：production-stack `routingLogic: session`；AIBrix session-affinity **Redis-backed**（v0.8）——会话→实例映射放共享存储；llm-d session-affinity-scorer + session-state-producer + turn-priority + Responses API `previous_response_id`（agent-aware，v1.0 Day-2）；Dynamo Global Router `--router-policy affinity` 含 session affinity（§6）。

**多网关副本下 sticky 状态必须共享**（Redis 或一致性哈希）：若各副本独立维护会话表，同一会话的下一轮可能被不同副本路由到不同实例，亲和失效——AIBrix 选 Redis-backed 正是此因（机制论证 + 官方实现锚）。会话亲和是 prefix 亲和的粗粒度特例（会话历史就是前缀），llm-d 把两者做成同流水线不同 scorer，可叠加。

## 5. Fallback、retry 与超时

EPP 挂了或选中的实例挂了，请求怎么办？三个机制各管一段：failureMode 管 EPP 失效，fallback header 管 endpoint 失效，超时管「等多久放弃」。

**failureMode（EPP 失效）**。CRD@v1.6.2 逐字「When unspecified, defaults to 'FailClose'」。FailClose = EPP 无响应时拒绝请求（保路由质量一致，EPP 故障即池不可用）；FailOpen = 网关自选 endpoint 转发（保可用性，路由退化为网关 LB——prefix 命中丢失，按 6.1 设定损失 98.14 ms 命中节省）。权衡是可用性 vs 路由质量：多租户生产池倾向 FailClose + EPP HA（llm-d router v1.0 hot standby，active 失效接管），开发池可 FailOpen。

**协议级 fallback（endpoint 失效）**。EPP 可在返回选中 endpoint 的同时设 `x-gateway-destination-endpoint-fallback`（implementers 页逐字：单个备选，同 metadata namespace）；网关首选失败时转 fallback。subset 空 → 503、header/metadata 不一致 → 503/429（6.1 §3 协议表）。

**retry 的命中损失**。retry 到冷实例 = 放弃命中，按本章设定多付 98.14 ms prefill（6.1 式 (1)）；retry 到原热实例保命中但可能撞同一故障。流式语义决定了 retry 的安全窗口：**已流出的 token 不可收回**，retry 只在首 token 前安全（或幂等的 prefill 阶段）；PD 路径下 prefill 失败可 fallback decoder-only（llm-d vLLM 路径逐字：prefill server error fallback decoder-only），因为 decode 尚未开始输出。retry 预算因此与 TTFT SLO 耦合：每 retry 一次冷实例加约 98 ms，预算 0.5 s（教学值）下最多 5 次冷 retry 就撞 SLO——retry 不是免费保险。

**超时怎么设**。LLM 流式请求的总时长由 decode 跨度主导。本章 $T_{\mathrm{out}} = 512$ 、 $\tau = 20$ ms → decode 跨度 10.24 s，加 prefill 0.133 s ≈ **10.37 s**——总超时预算必须覆盖它，而 TTFT SLO（如 0.5 s 教学值）是另一项预算，两者不可混用同一个 timeout。per-try timeout × retry 次数 ≤ 总预算，否则 retry 链在总超时前被截断。配置在 Gateway/proxy 层（HTTPRoute timeout 与 proxy retry budget，机制级；具体字段随网关实现，本章不固定默认值）。

**平台级迁移与抑制**（取 inference 8.5 结论，本章讲配置）：Dynamo Frontend `--migration-limit N`（默认 0 = off）/ `DYN_MIGRATION_LIMIT` 控制 in-flight 请求迁移次数上限，`--migration-max-seq-len` 限可迁移序列长；local worker inhibition `DYN_RUNTIME_INHIBITED_DURATION_SECS` 默认 5 s（故障 worker 短暂禁选，防 retry 撞同一故障）；sidecar engine 死自动重启重注册 + Frontend 迁移 in-flight。**scale-down 不等 in-flight**（Dynamo planner 的做法，min_endpoint/prefill_min_endpoint/decode_min_endpoint 兜底）——与 DeepInfer grace 1 min 一次性转发（inference 8.5 §4）是两种权衡：Dynamo 靠 min_endpoint 余量 + 请求迁移补偿，DeepInfer 靠 grace 窗口放短请求走。AIBrix 的 K8S 侧实现是 drain-before-delete（`aibrix.ai/draining=true` + drain-start-time + timeoutSeconds）——摘除前先排空。

> **坑**：KServe llmisvc canary 把新版本 weight 设 0 做 dark deployment。触发条件：想「先部署不接流量」；现象：CDS（Cluster Discovery Service）+ RDS（Route Discovery Service）同时更新致瞬断（官方文档警告逐字）；规避：weight:1 暖机后再调比例（[KServe, docs](../references.md)，[C]，canary-rollout 页）。网关流量切分的「零流量」不是无副作用状态。

## 6. 多区域与多集群路由

单集群池不够时，路由跨集群——局部性随之改变。三个已核实的平台机制：

- **GIE InferencePoolImport**（`inference.networking.x-k8s.io/v1alpha1`，alpha since v1.1.0）：controller 把远端集群 InferencePool 导入为本集群可引用对象，HTTPRoute backendRef 指向它即路由到远端——**controller-managed、非用户编写**，实验组 API，展望非生产主线（6.1 §2）。
- **Dynamo Global Router**（v1.7）：cross-pool routing，discovery service 注册 pool/router，`--router-policy affinity` 按 load 选 pool + session affinity；每 graph 2 个 active DynamoPoolRelay pod 做跨 pool 中继。
- **llm-d router HA hot standby**（v1.0）：集群内 EPP 高可用，active 失效接管——注意这是**集群内 HA 不是多集群路由**，两者不混。

**跨集群的局部性损失**。prefix index 是集群局部的（approx index 在 EPP 本地，precise indexer 按集群部署，6.1 §4），远端池的前缀状态对本集群 EPP 不可见——跨集群落点 = 冷 miss。教学值（跨集群 RTT 10 ms，显式标注）：远端冷启动 prefill 133.07 ms + RTT 10 ms = **143.1 ms**，vs 本地命中 34.9 ms（133.07 − 98.14）——跨集群路由的 TTFT 代价约 4.1×。所以多集群路由的正确姿势是**本地优先、溢出才跨集群**：本地 ρ 超 gate 才 spill 到远端（§3 gated 亲和的跨集群版），而非全局负载均衡。跨集群 KV 取回（共享存储路线）的带宽计算见 inference 8.3（跨 DC 每 GPU 6.25 GB/s），不重推。

边界一句：Kueue MultiKueue（beta since v0.9）是**批作业**多集群准入，不是 serving 请求路由——两者都叫「多集群」，对象不同（作业 vs 请求），不混（[Kubernetes SIGs, Kueue docs](../references.md)，[C]）。

## 7. 路由 × PD 分离：两阶段决策

PD 分离把「选一个实例」变成「选两个实例 + 注入传输元数据」。部署形态（DisaggregatedSet/role 标签/sidecar/DGD 四形态）归 cluster 5.3 与 inference 8.2-8.4（不重推）；本节只讲网关路由视角多出的那部分。

llm-d 的 disagg-profile-handler 是**decode-first 两阶段决策**（docs 逐字）：先跑 decode-profile 选 D → decider 判「D 上 cached 多少？是否值得 disagg？」→ 若大 uncached suffix 再跑 prefill-profile 选 P → 返回 P+D。这是 inference 8.4 §4.2 conditional-disagg 例外式（cache-hot decode worker 绕过 prefill）的网关编排实现：命中足够大时 D 直接服务，省一跳 prefill + KV 传输。

```text
请求 ─► EPP disagg-profile-handler
         │ (1) decode-profile：选 D（KV-aware + load）
         │ (2) decider：D 上命中够大？──是──► 只发 D（conditional-disagg）
         │        │否（大 uncached suffix）
         │ (3) prefill-profile：选 P
         └──► 返回 P+D
              │
   decode pod routing sidecar 读 x-llm-d-prefiller-host-port
              │
   P ──prefill 算 KV──► NIXL 直传 ──► D（KV 数据面不经网关）
              │
   D ──decode 生成──► 流式回客户端
```

（ASCII 重绘自 llm-d pd-disaggregation docs + inference 8.4 §4.1 PrefillRouter 流程，2026-11-29 核实。）

单 InferencePool + `llm-d.ai/role=prefill|decode|prefill-decode` 标签区分角色，decode pod 带 routing proxy sidecar 读 `x-llm-d-prefiller-host-port` header 撮合 P→D 传输。引擎时序两路线（见 5.3/inference 8.4 §4.1，各一句）：vLLM nixlv2 两阶段——prefill 请求带 `kv_transfer_params` + `max_tokens=1` 抑制输出，取 transfer params 注入 decode 请求；SGLang 并发——bootstrap_host/port/room 注入两请求，prefill 异步、decode 同步立即发。production-stack 用 `routingLogic: disaggregated_prefill`（L1075）/ `disaggregated_prefill_orchestrated`（L1118）+ `--prefill-model-labels`/`--decode-model-labels` 分角色；AIBrix pd 路由混部 standard pod 作 overflow 安全阀 + prompt-length bucketing（`AIBRIX_PROMPT_LENGTH_BUCKETING`）。

网关侧多出三件事：其一，**决策数 ×2**——单实例路由一次 pick，PD 路由两次 pick（D 先 P 后）+ 元数据注入，EPP 延迟预算按两阶段计（6.1 §5 的 $t_{\mathrm{epp}}$ 乘 2，机制推断、非实测）；其二，**KV 数据面不经网关**——网关只走控制面（选 P/D + 注入 header），KV 走 NIXL 直传（inference 8.3/8.4 的控制/数据面分离原则），所以 PD 路由的网关带宽开销不随 KV 体积增长；其三，**role 过滤是硬约束**——prefill/decode-filter 在 Filter 阶段剔除角色不符候选（6.1 §4），P 请求不会落到 decode-only 实例。

## 8. 健康检查与摘除

故障实例怎么从候选集里消失？inference 8.5 §7 把故障分三类（不重推）：crash（进程退出/通信域断裂，heartbeat 失联检）、hang（进程活着不产出，watchdog 超时检）、SDC（输出错硬件正常，健康检查不可检，归 training 7.3）。网关侧的摘除链路是这三类信号的编排落点。

K8S 层一句机制（不展开基础）：readinessProbe 失败 → pod 从 EndpointSlice 摘除 → EPP 候选集收缩；livenessProbe 失败 → 重启。serving 特有的一环在 **metrics 层健康**：EPP 拉引擎 metrics（KV util/queue/prefix events，6.1 §3 图），metrics 断流或 stale 本身就是健康信号——AIBrix 的 periodic pull + subscription cache（§2）兼作此用。Dynamo 用 worker register/deregister + discovery 做 readiness（runtime xPyD，见 inference 8.4 §4.1），故障 worker inhibition 5 s（§5）防 retry 撞同一故障，Frontend 迁移 in-flight（`--migration-limit`）。

**摘除 ≠ scale-in**。摘除是把实例从路由候选集移除（请求 reroute 到健康实例，容量还在，故障恢复后回服务）；scale-in 是移除容量本身（要 grace/迁移处理 in-flight，见 inference 8.5 §4）。两者动作相似、代价不同：摘除的代价是候选集收缩后 ρ 上升（§3 负载计算），scale-in 的代价是迁移/重算。AIBrix drain-before-delete（§5）是 scale-in 侧的先排空后删除实现；readiness 摘除是故障侧的自动实现。EPP 自身失效不是实例摘除而是决策点失效——走 §5 failureMode（FailClose/FailOpen），llm-d hot standby 是 EPP 层的 HA 答案。

> **提点**：健康检查的设计目标是「让请求不去坏实例」，不是「让坏实例变好」——修复（重启/换卡）是后台慢机制，摘除 + rerouting 是前台快机制，冗余容量是两者间的缓冲（inference 8.5 §6 的容错哲学：不缩短重启，靠冗余 + rerouting）。网关在这条链里只做前台快机制的那一环。

本章只讲网关侧的策略与编排，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| continuous batching、三队列与抢占、chunked prefill | inference 4.1/4.2/4.3 |
| grace 迁移、rerouting 哲学、故障三分 | inference 8.5 §4/§6/§7 |
| ρ 稳定性与排队等待公式 | inference 1.3 |
| KV 容量、前缀缓存 TTL 与三路线 | inference 2.1/2.2 |
| 跨机/跨 DC 取 KV 的带宽计算 | inference 2.4/8.3 |
| PD 部署四形态（CRD/role/sidecar/DGD） | cluster 5.3 |
| InferencePool/EPP 协议与决策延迟 | 6.1 |
| 租户配额与优先级治理 | 6.3 |
| SDC 检出 | training 7.3 |

## 总结

本章的心智模型：网关路由与引擎内调度是两层各管一段信息——网关每请求一次选实例、看的是有 staleness 的跨实例 metrics 快照，引擎每 iteration 组 batch、看本实例完整状态；策略名随平台漂移，信号才是不变的分类锚，而随机化（top-k/power-of-two/weighted-random）是 stale 信号下 herd 的标准解药。亲和与负载的权衡有闭式分界：临界热份额 f* = ρ_gate·μ_inst/λ，教学设定下为 0.175，f=0.8 的纯亲和把热实例推到 ρ_hot=3.2 必然过载；load gate 封顶负载却把 78.1% 热流量 spill 到冷实例，KV 去重收益随之归零——gate 买的是负载安全、不是容量去重。session affinity 买的是历史不重算：8 轮会话 sticky 总 prefill 2048 token、均匀放置期望 20864 token，差 10.2 倍且对轮数 K 二次增长；多网关副本下会话表必须共享（Redis 或一致性哈希），否则同一会话被不同副本路由到不同实例、亲和失效。失效路径各有代价：FailOpen 保可用但丢 98.14 ms 命中节省，retry 到冷实例每次再加约 98 ms 且只在首 token 前安全，总超时须覆盖 decode 跨度（算例约 10.37 s）而非 TTFT SLO；跨集群落点等于冷 miss（143.1 对 34.9 ms），所以本地优先、溢出才跨集群。下表汇总本章论断与数值，供查阅。

| 论断 | 证据 / 计算 | 回指 |
| --- | --- | --- |
| 两层调度：网关选实例（每请求一次，跨实例 metrics 有 staleness），引擎选 iteration（continuous batching，本地完整状态）；互补不重复 | §1 图、inference 4.1/4.2/4.3 | §1 |
| 策略按信号分五类；名字随平台漂移，信号不变；随机化（top-k/power-of-two/weighted-random）是 stale 信号 herd 的标准解药 | 三平台目录表（行号核实） | §2 |
| 临界热份额 f* = ρ_gate·μ_inst/λ：f=0.8 > 0.175 → 纯亲和 ρ_hot=3.2 必然过载；f≤f* 纯亲和安全 | 式 (1)、命题 1 | §3、练习 1 |
| KV 去重收益随 spill 消失：RR 8 份 3 GiB / 纯亲和 2 份 768 MiB / gated 8 份；spill 78.1% | 式 (2)、三策略表 | §3、练习 3 |
| session affinity 复用：sticky Km vs uniform Km+(1−1/n)ΔK(K−1)/2；8 轮 2048 vs 20864 token（10.2×），差对 K 二次 | 式 (3)(4)、命题 2 | §4、练习 2 |
| 多网关副本 sticky 状态须共享（AIBrix Redis-backed）；亲和不是命中保证（驱逐边界） | §4 实现锚 + 边界反例 | §4 |
| failureMode 默认 FailClose；FailOpen 保可用丢命中（98.14 ms）；fallback 单备选；retry 冷实例每次 +98 ms，首 token 前才安全 | CRD 逐字 + implementers + 6.1 式 (1) | §5 |
| 总超时须覆盖 decode 跨度（512×20 ms + prefill ≈ 10.37 s），与 TTFT SLO 是两项预算 | §5 超时段 | §5 |
| 多集群：InferencePoolImport alpha / Dynamo Global Router + PoolRelay；跨集群落点 = 冷 miss（143.1 vs 34.9 ms），本地优先溢出才跨 | §6 计算（RTT 教学值） | §6 |
| PD 路由 = decode-first 两阶段 + decider（conditional-disagg）；KV 数据面不经网关；role 过滤硬约束 | llm-d docs + inference 8.4 | §7 |
| 摘除（候选集收缩）≠ scale-in（容量移除）；故障三分见 inference 8.5 §7，SDC 归 training 7.3 | §8 说明 | §8 |

## 练习

1.（计算 · [10]）临界热份额代入（式 (1)，本章设定 λ=40、μ_inst=10、ρ_gate=0.7）：(a) f=0.8 时 ρ_hot；(b) f*；(c) f=0.1 时纯亲和安全吗，ρ_hot 多少？校验：(a) 3.2（≥1 不稳定）；(b) 0.175；(c) 安全，0.4 ≤ 0.7。

2.（推导 · [20]）证明命题 2（session affinity 复用收益）：(a) 理想 sticky 每轮只 prefill m，总 Km；(b) 均匀放置第 k 轮历史 H_k=(k−1)Δ 的期望重算 (1−1/n_inst)H_k；(c) 对 k 求和用等差级数得式 (4)；(d) 代入 K=8、m=256、Δ=768、n_inst=8 验证 2048 vs 20864；(e) 边界 n_inst=1 与驱逐情形各如何。校验：(d) 10.2×、省 570.47 ms（C_P=32983）；(e) n=1 差为零；驱逐使 sticky 也 miss，式 (3) 是理想上界。

3.（计算 · [30]）三策略权衡表重算（§3 教学模型）：(a) RR 的 h 与 ρ_max；(b) gated 亲和实例 1 封顶 req/s、spill req/s、ρ_max；(c) 三策略驻留 KV 份数与 GiB（V_prefix=384 MiB）；(d) spill 份额与「去重收益随 spill 消失」结论。先预测 (c) 中哪种策略 KV 占用最少再算。校验：(a) 0.8 / 0.5；(b) 7 / 25 / 0.8；(c) RR 8 份 3 GiB、纯亲和 2 份 768 MiB、gated 8 份 3 GiB；(d) 25/32 = 78.1%，纯亲和省 6 份 2.25 GiB、gated 省 0。

4.（论证 · [40]）为一个 agent 平台设计路由配置并论证（f=0.9 热 system 前缀 + 多轮会话 + 多网关副本 + PD 分离）：(a) 用 §3 决策规则选策略组合与 gate（f=0.9 时 f* 判据、spill 预期），说明为何不能纯亲和；(b) 多副本 session affinity 一致性方案（Redis vs 一致性哈希）与驱逐边界；(c) EPP 失效 FailOpen/FailClose 选择，用 §5 命中损失与可用性论证；(d) PD 两阶段决策下 retry 的安全窗口与 fallback 语义（§7 decider + 首 token 前）。校验：(a) 与命题 1（f=0.9 > f*）及 §3 决策规则一致；(b) 与 §4 Redis-backed 锚及命题 2 边界一致；(c) 与 §5 failureMode 权衡及 98.14 ms 一致；(d) 与 §7 两阶段 + §5 流式 retry 窗口一致。

## 参考

- [vLLM project, production-stack repo](../references.md)：key: production-stack-repo，教学参照（官方实现），vllm-stack-0.1.14（2026-11-07）——`helm/values.yaml` L577 routingLogic enum + L579-585 prefixMinMatchLength 逐字注释（chunk 128 字符量子化）；`src/vllm_router/routers/routing_logic.py`@tag：KvawareRouter L286（kv_aware_threshold 默认 2000 L296）/ LoadAwareRouter L483 / PrefixAwareRouter L852（HashTrie L866-868）/ DisaggregatedPrefillRouter L1075 / DisaggregatedPrefillOrchestratedRouter L1118（2026-11-29 GitHub API 独立核实）——§2/§3/§7
- [vLLM project, production-stack docs](../references.md)：key: production-stack-docs，[C] 官方规格披露·一手权威——prefix-aware/load-aware/kv-cache-aware routing use_cases；disaggregated-prefill（kvRole producer/consumer）——§2/§7
- [AIBrix, docs](../references.md)：key: aibrix-docs，[C] 官方规格披露·一手权威，2026-11-29 核实——gateway-plugins 策略全列（least-request-top-k v0.8 / power-of-two / least-kv-cache / prefix-cache KV sync mode / session-affinity Redis-backed / slo / pd）；routing-strategy header / ROUTING_ALGORITHM env / annotation；router 本地 metrics cache（periodic pull + subscription）；pd-disaggregation standard overflow + prompt-length bucketing；drain-before-delete（aibrix.ai/draining）——§2/§3/§4/§5/§7/§8
- [AIBrix, repo](../references.md)：key: aibrix-repo，教学参照（官方实现），v0.8.0（2026-10-13）——StormService→RoleSet→PodSet（PD 部署形态指针 5.3）——§7
- [llm-d, router repo](../references.md)：key: llmd-router-repo，教学参照（官方实现），v1.0.0——scorers/filters/pickers 全列（queue/token-load/session-affinity/prefix-cache-affinity TTFT load gate/weighted-random）；disagg-profile-handler decode-first + decider；routing sidecar x-llm-d-prefiller-host-port；vLLM max_tokens=1 两阶段 / SGLang bootstrap 并发 / prefill error fallback decoder-only——§2/§3/§4/§5/§7
- [llm-d, docs](../references.md)：key: llmd-docs，[C] 官方规格披露·一手权威——router/epp + scheduling + pd-disaggregation + kv-management；v1.0 Day-2（hot standby / session-state-producer / turn-priority / previous_response_id）；单 InferencePool + llm-d.ai/role 标签——§2/§4/§5/§7
- [NVIDIA, Dynamo docs](../references.md)：key: dynamo-docs，[C] 官方规格披露·一手权威——Global Router（v1.7 cross-pool + --router-policy affinity + DynamoPoolRelay 2 active/graph）；request-migration（--migration-limit 默认 0 / --migration-max-seq-len / DYN_RUNTIME_INHIBITED_DURATION_SECS 默认 5 s）；planner scale-down 杀 in-flight（min_endpoint 兜底）；worker register/deregister discovery——§5/§6/§8
- [NVIDIA, Dynamo repo](../references.md)：key: dynamo-repo，教学参照（官方实现），v1.7.0（2026-11-24）——DGD ComponentType enum prefill/decode（v1beta1）（PD 形态指针 5.3）——§7
- [Kubernetes SIGs, GIE docs](../references.md)：key: gie-docs，[C] 官方规格披露·一手权威——implementers fallback/subset/503/429 逐字；InferencePoolImport alpha v1.1.0 controller-managed——§5/§6
- [Kubernetes SIGs, GIE repo](../references.md)：key: gie-repo，教学参照（官方实现），v1.6.2——CRD failureMode 默认 FailClose 逐字（「When unspecified, defaults to 'FailClose'」，2026-11-29 独立核实）——§5
- [KServe, docs](../references.md)：key: kserve-docs，[C] 官方规格披露·一手权威——llmisvc canary weight:0 dark deployment 警告（CDS+RDS 瞬断，weight:1 暖机）；router.route.group weight 比例对称——§5 坑注
- [Kubernetes SIGs, Kueue docs](../references.md)：key: kueue-docs，[C] 官方规格披露·一手权威——MultiKueue beta since v0.9（批作业多集群，非 serving 路由）——§6 边界
- 跨维度指引（纯文字）：inference 8.4 §4.1/§4.2（PrefillRouter 流程/成本模型式 (1)/命题 1-2/conditional-disagg 例外式，取结论不重推）、inference 4.1/4.2/4.3（continuous batching / 调度与抢占 / chunked prefill，引擎内调度边界）、inference 8.5 §4/§6/§7（grace 迁移/rerouting 哲学/故障三分）、inference 1.3（ρ 稳定性与排队计算，指针）、inference 2.1/2.2（KV 容量/前缀缓存/TTL/三路线）、inference 2.4/8.3（跨机/跨 DC KV 取回带宽计算）；cluster 5.3（PD 部署四形态）、6.1（InferencePool/EPP/协议/延迟计算）、6.3（限流配额 q_quota 治理）；training 7.3（SDC 检出）
