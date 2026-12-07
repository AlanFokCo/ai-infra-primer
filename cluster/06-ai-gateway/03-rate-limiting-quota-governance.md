# 6.3 限流、配额与多模型治理（Rate Limiting, Quota, and Multi-Model Governance）

> 一个 agent 请求消耗 18432 token，一个 chatbot 请求只消耗 1280——按请求数限流为什么保护不了后端？本章回答四个问题：token bucket 的桶容量与补充速率各管什么（突发上界 $b + r\tau$、空桶等待 $k/r$）；限流准入把引擎排队延迟搬到哪里、持续过载为什么必须拒绝而非排队；多租户多模型怎么按主导份额公平分容量（取 2.4 DRF 结论）；按 token 计费为什么不按资源归属就会交叉补贴（取 inference 9.1 USD/M） | 前置：6.1（InferencePool/EPP）、6.2（路由）、2.2（队列配额抢占）、2.4（DRF）；inference 1.3（M/M/1/Kingman/attainment）、9.1（容量成本 USD/M）——排队计算与成本通式不重推 | 锚点：Envoy rate limit docs（[Envoy, rate-limit-docs](../references.md)，[C] 官方规格披露·一手权威，local/global token bucket 机制 2026-11-29 核实）、llm-d docs/repo（[llm-d, docs](../references.md)，[C]；[llm-d, repo](../references.md)，教学参照 + 官方实现，InferenceObjective priority/flowControl）、AIBrix docs（[AIBrix, docs](../references.md)，[C]，vtc-basic/Redis 共享 counter）、DRF（[Ghodsi et al., 2011](../references.md)，[B] NSDI 2011 无 arXiv）、Agent Router docs（[Agent Router, docs](../references.md)，[C]，原 Envoy AI Gateway，token-based 限流一手）

## 1. 按请求限流为什么保护不了后端

一个 agent 请求消耗 18432 token，一个 chatbot 请求只消耗 1280——差 14.4 倍。按请求数限流（每秒放行 100 个请求）能保护后端吗？不能：100 个 chatbot 请求是 12.8 万 token/s，100 个 agent 请求却是 184 万 token/s，同样「100 req/s」的令牌下，token 负载差 14.4 倍。后端的 GPU 算力与 KV 带宽按 token 消耗，不按请求个数消耗——**限流的计量单位必须与后端的资源消耗单位对齐**，这就是 token-based 限流（按 token 而非请求计费）的全部动机。

**排队与成本公式取兄弟维度结论**（inference 1.3/9.1，不重推）：本章的排队计算与成本通式全部取 inference 维度已证结果，只代入。M/M/1 逗留时间 $W_{\mathrm{soj}} = 1/(\mu - \lambda)$、纯排队等待 $W_q = \rho/(\mu - \lambda)$（inference 1.3 式 (8)(9)）； $\rho \to 1$ 时延迟按 $1/(1-\rho)$ 爆炸。Kingman VUT 近似 $W_q \approx \frac{\rho}{1-\rho} \cdot \frac{c_a^2 + c_s^2}{2} \cdot \mathrm{E}[S]$（inference 1.3 式 (10)），方差因子直乘。attainment 上界： $\mu = 35.6$ req/s、排队预算 $q = 0.2$ s、目标 $\theta = 0.9$ 时 $\rho \le 0.722$（inference 9.1 §2，percentile 约束比均值余量紧）。成本通式 USD/M tokens $= (u_P n_P + u_D n_D)/(\dot{T}/10^6)$（inference 9.1 式 (12)）。本章要讲的只有四件：token 限流准入、限流下的排队/SLO 计算、多租户多模型公平队列、按资源归属的成本计量。

**本章设定**（平台与负载在此一次说清）：平台版本 K8S v1.37.2 / GIE v1.6.2（InferencePool `inference.networking.k8s.io/v1` GA v1.0.0）/ llm-d v1.0.0 + llm-d-router v1.0.0 / AIBrix v0.8.0 / Kueue v0.20.8，Envoy rate limit docs 取 latest，均 2026-11-29 核实。负载**与 inference 9.1 同一组**（排队计算要同条件对照，不换负载）：

| 段 | 到达率 | 每请求 token | 租户 |
| --- | --- | --- | --- |
| chatbot | $\lambda_c = 80$ req/s | ⟨1024 in, 256 out⟩ | A |
| agent | $\lambda_a = 20$ req/s | ⟨16384 in, 2048 out⟩ | B |

引擎每 GPU 服务率 $\mu = 35.6$ req/s、prefill 池 $n_P = 4$ GPU（取 inference 9.1）。token bucket 教学例取 $r = 10^5$ token/s、 $b = 2 \times 10^5$ token；租户 B 配额取 $r_B = 368640$ token/s、 $b_B = 368640$ token（1 s 量）。所有数值例经独立 Python 重算（Fractions 精确算术），教学配置标「教学用」。

符号区分（本书符号约定 §4.3；本章同时用到排队、限流、配额、成本四组符号，在此一次说清）：

- **排队**（取 inference 1.3/9.1）： $\lambda$ = 到达率（req/s）、 $\mu$ = 服务率（req/s）、 $\rho$ = 引擎排队利用率（只用于排队）、 $W_q$ = 纯排队等待、 $W_{\mathrm{soj}}$ = 逗留时间、 $q$ = TTFT 排队分量预算（inference 的含义；本章配额记 q_quota，裸 $q$ 在 inference 指 TTFT 预算，两者不混）、 $\theta$ = attainment 目标、 $c_a^2/c_s^2$ = 到达/服务变异系数平方、 $\mathcal{G}$ = per-GPU goodput（inference 1.1 的含义；本章不用时间占比 $G$ ）。
- **限流**： $r$ = token 补充速率（token/s）、 $b$ = 桶容量（token）、 $k$ = 单请求 token 成本、 $\beta$ = 当前桶位（token）、 $d$ = 到达 token 速率（token/s）、 $\tau$ = 窗口长（s）。
- **配额/公平**（取 2.2/2.4）： $q_{\mathrm{quota}}$ = 配额（带下标以区别于裸字母 $q$ ）、 $s_i$ = 租户 $i$ 主导份额（dominant share）、 $p_{\mathrm{prio}}$ = 优先级。
- **成本**（取 9.1）： $u_P/u_D$ = 两池 GPU 时价（USD/GPU-hour，保留 9.1 写法）、 $u_{\mathrm{GPU}}$ = GPU 利用率（带下标以区别于裸字母 $u$ ）、 $n_{\mathrm{GPU}}$ = fleet GPU 总数、 $n_P/n_D$ = 两池 GPU 数、 $\dot{T}$ = token 计数速率（tokens/h）。货币一律 USD。

## 2. token bucket：突发与速率各管什么

桶容量 $b$ 和补充速率 $r$ 各管什么？一句话： $r$ 管长期速率， $b$ 管突发容忍。所谓 token bucket（令牌桶），是指一个容量为 $b$ 的桶以速率 $r$ 持续注入令牌，请求消耗 $k$ 个令牌当且仅当桶位 $\beta \ge k$ 时准入（准入后 $\beta$ 减 $k$），否则等待或拒绝。正例： $r = 10^5$ token/s、 $b = 2 \times 10^5$ token 的桶，长期放行速率不超过 $10^5$ token/s，但瞬间可放行多达 $2 \times 10^5$ token 的突发。反例：把 $b$ 设成 0——桶永远空，每个请求都被拒（Envoy 官方逐字「a bucket with max_tokens: 0 rejects every request」，[Envoy, rate-limit-docs](../references.md)，[C]）。

**命题 1**（突发上界）：对任意长度 $\tau$ 的时间窗，准入 token 总量 $A(\tau)$ 满足

$$
A(\tau) \le b + r \tau \qquad (1)
$$

**证明**（桶位平衡 + 上界放缩 + 紧例构造，三步）：

1. 桶位平衡：窗口起点桶位 $\beta_1$、终点 $\beta_2$，注入 $r\tau$、准入 $A$、溢出损失 $\ge 0$，故 $\beta_2 = \beta_1 + r\tau - A - \text{溢出} \ge 0$。
2. 放缩： $A \le \beta_1 + r\tau \le b + r\tau$（桶位恒 $\le b$）。
3. 紧例：起点满桶 $\beta_1 = b$，瞬间耗光 $b$ 再以速率 $r$ 持续准入 $\tau$ 秒，恰达 $b + r\tau$。证毕。∎

代入本章设定（ $r = 10^5$、 $b = 2 \times 10^5$）： $\tau = 1$ s 窗最多 $3 \times 10^5$ token， $\tau = 10$ s 窗最多 $1.2 \times 10^6$ token； $\tau \to \infty$ 时平均速率 $A(\tau)/\tau \to r$。突发与速率因此有两个读数：长期速率由 $r$ 固定，突发量由 $b$ 固定；桶容量折成时间就是突发容忍窗 $\tau_{\mathrm{burst}} = b/r = 2$ s—— $b$ 买的是「以满速率多跑 2 秒」的权利。要允许租户以 $2\times$ 配额速率突发 1 s，就把 $b$ 设成 $r \times 1$ s（§3 租户 B 即此）。

请求消耗 $k$ 个令牌而桶位只有 $\beta \lt k$ 时，流体补充下须等待（前提：单租户桶、FCFS、队首请求、补充连续）：

$$
w_{\mathrm{wait}} = \frac{k - \beta}{r} \qquad (2)
$$

**符号**： $k$ = 请求 token 成本； $\beta$ = 当前桶位； $r$ = 补充速率。空桶（ $\beta = 0$）时 $w_{\mathrm{wait}} = k/r$。代入：一个 agent 请求 $k = 18432$ token 撞上 $r = 10^5$ token/s 的空桶，等 $18432/10^5 = 0.184$ s 才凑够令牌——**大请求的等待与自身 token 成本成正比**，这是按请求限流看不到的延迟结构。

**命题 2**（桶容量下界）：若 $b \lt k_{\max}$（最大单请求 token 成本），则成本 $k_{\max}$ 的请求永不被准入；若 $b \ge k_{\max}$ 且 $r \gt 0$，空桶下任一请求等待 $\le k_{\max}/r$。**证明留作练习 2**。这条命题有官方实现直接对应：Envoy local rate limit 逐字「A request that costs more than max_tokens without sharing remains rejected」（[Envoy, rate-limit-docs](../references.md)，[C]）——桶容量小于最大请求成本就是永久拒绝。

> **坑**（桶容量小于最大请求）：触发条件： $b \lt k_{\max}$，如 $b = 10^4$ token 而 agent 请求 $k = 18432$ token；现象：agent 请求永远凑不够令牌、持续 429，chatbot 小请求却正常——表现为「部分租户被静默饿死」；规避： $b \ge k_{\max}$ 是硬约束（命题 2），配置桶容量先查负载的最大单请求 token 成本。

**漏桶（leaky bucket）对照**。token bucket 允许突发（桶满时瞬间放行 $b$），漏桶则把输出整形成恒定速率 $r$：请求先入队，队列以速率 $r$ 漏出，队满则拒。两者长期速率都是 $r$，差别在突发形态——token bucket 输出可突发、漏桶输出平滑。对后端排队的影响见 §3：漏桶整形压低到达方差，Kingman 方差因子随之下降。

**平台机制：local 与 global 两条路**（[Envoy, rate-limit-docs](../references.md)，[C]，2026-11-29 核实）。Envoy 提供两种限流：

- **local rate limit**（HTTP local rate limit filter）：进程内 token bucket，参数 `max_tokens`（ $b$）/`tokens_per_fill`/`fill_interval`（后两者之比即 $r$）；无令牌返回 429 + `x-envoy-ratelimited` 头，可选 `Retry-After`（值为距下一令牌可用的秒数，下限 1 s）。桶默认每 Envoy 进程共享（`local_rate_limit_per_downstream_connection` 可改每连接）。**多副本陷阱**： $N$ 个网关副本各持一个桶，聚合速率是配置值的 $N$ 倍；`local_cluster_rate_limit` 按副本数缩放每请求成本，把聚合速率拉回配置值（官方机制）。
- **global rate limit**（HTTP rate limit filter）：经 gRPC 调外部 rate limit service（`rate_limit_service`），按 descriptor（如 tenant_id/model_name 组合）查计数，任一 descriptor over limit 即 429；`failure_mode_deny` 决定 RLS 故障时 fail-closed 还是 fail-open。计数集中（AIBrix 用 Redis 共享 rate-limit counter，[AIBrix, docs](../references.md)，[C]），跨副本一致，代价是每请求一次 RLS 往返。

**按 LLM token 计费的关键一步**：通用 token bucket 的「令牌」是抽象单位（默认每请求 1 个，即 request-based），要做按 LLM token 限流，须把每请求成本设成该请求的 token 数。Agent Router（原 Envoy AI Gateway，2026-09-10 入 AAIF 更名；CRD/API group/CLI 不改名，产品名仅 prose 变更）的 usage-based rate limiting 走 Envoy Gateway Global Rate Limit API，从 LLM 响应的 input/output/total token 元数据取用量、**token 响应完成后计费**（输出 token 数须待生成结束才确定）、超限返回 429（[Agent Router, docs](../references.md)，[C] 官方规格披露·一手权威，2026-11-29 核实）。KServe 0.21 docs 仍称「Envoy AI Gateway」（prose 滞后，[KServe, docs](../references.md)，[C]）。教学配置（教学用，非生产配置；桶参数语义与 Envoy local rate limit 相同，按 LLM token 计成本的接线归 Agent Router 层）：

```yaml
# 教学用，非生产配置；max_tokens/tokens_per_fill/fill_interval 语义沿 Envoy local rate limit
name: envoy.filters.http.local_ratelimit
typed_config:
  "@type": type.googleapis.com/envoy.extensions.filters.http.local_ratelimit.v3.LocalRateLimit
  stat_prefix: tenant_a_limiter
  token_bucket:
    max_tokens: 200000        # b = 2e5 token（桶容量，须 >= 最大单请求 token 成本）
    tokens_per_fill: 100000   # 每次补充 1e5 token
    fill_interval: 1s         # 每 1s 补充 -> r = 1e5 token/s
  filter_enabled:
    default_value: {numerator: 100, denominator: HUNDRED}
  filter_enforced:
    default_value: {numerator: 100, denominator: HUNDRED}
  enable_retry_after_header: true
```

## 3. 限流下的排队延迟：SLO 影响

限流器把请求挡在门外，引擎的排队延迟就消失了吗？没有——延迟只是从引擎队列搬到了限流队列。本节把两级排队串起来算：限流准入决定进入引擎的有效到达率，引擎排队（inference 1.3 的 $W_q$，不重推 M/M/1）决定进入后的等待。

```text
两级排队：限流准入 -> 引擎排队（本章统一锚点设定租户 B）

  请求到达（token 成本 k，到达速率 d）
        |
        v
  +--------------------------------+
  | 限流准入 token bucket           |  桶位 beta，容量 b，补充速率 r
  | beta >= k ? 准入 : 等待 / 429   |  等待 w=(k-beta)/r  式(2)
  +--------------------------------+
        | 准入 lambda_adm          | 拒绝（429 + Retry-After）
        |                          v
        |                    拒绝分数 eta_rej=1-r/d  式(4)
        v                    （持续过载 d>r，命题 3）
  +--------------------------------+
  | 引擎排队 W_q（1.3 式9 已介绍）  |  rho=lambda_adm/mu
  | 延迟极点 1/(1-rho)，rho->1 爆炸 |  正常 rho~0.702，W_q~0.066 s
  +--------------------------------+
        |
        v
     GPU 服务（1/mu ~ 0.028 s）

  桶位时间线（突发吸收 vs 持续过载）：
  beta
   b |#####\
     |      \   突发消耗 (d>r)        持续过载：积压 B(t)=(d-r)t
     |       \____                    线性涨、排空 B/r（命题 3）
   0 |            \____  补充 r 回填
     +---------------------> t
     |<- tau_burst=b/r ->|
```

**准入整形**。设租户到达 token 速率 $d$、限流配额 $r$。长期看，准入速率被 $r$ 截断： $d \le r$ 时全准入， $d \gt r$ 时超额部分被拒或被排队。引擎看到的有效请求率 $\lambda_{\mathrm{adm}} = \min(\lambda, r/\mathrm{E}[k])$，对应引擎利用率 $\rho = \lambda_{\mathrm{adm}}/\mu$。**限流的第一重 SLO 价值**：把 $\rho$ 压在 attainment 上界之下。代入本章设定：attainment 上界 $\rho \le 0.722$（取 inference 9.1）对应每 GPU token 速率上限 $r_{\mathrm{cap}} = 0.722 \times 35.6 \times 4710.4 \approx 1.21 \times 10^5$ token/s（ $\mathrm{E}[k] = 4710.4$ token/req 由两段混合算出），4 GPU 合计 $4.84 \times 10^5$ token/s $\ge$ 总需求 $4.71 \times 10^5$ token/s——配额设在这个上限内，引擎就不会撞延迟极点。

**正常态排队**（取结论代入，不重推）。4 GPU 随机 dispatch，每 GPU $\lambda = 100/4 = 25$ req/s、 $\mu = 35.6$ req/s， $\rho = 25/35.6 \approx 0.702$。由 inference 1.3 式 (9)： $W_q = \rho/(\mu - \lambda) = 0.702/10.6 \approx 0.066$ s；式 (8) 给 $W_{\mathrm{soj}} = 1/10.6 \approx 0.094$ s，服务 $1/\mu \approx 0.028$ s， $W_{\mathrm{soj}} = W_q + 1/\mu$ 自洽。这是无额外限流排队时的引擎等待基线。

**突发态：桶吸收，零 SLO 损失**。租户 B 配额 $r_B = 368640$ token/s（等于其正常需求 $d_B$）、桶 $b_B = 368640$ token（1 s 量）。若 B 突发到 $2\times$（ $\lambda_B = 40$ req/s）持续 1 s：需求 $737280$ token/s，超出配额 $368640$ token/s，1 s 超额 $368640$ token **恰等于 $b_B$**——满桶吸收全部突发，零拒绝、零等待，突发后 1 s 回填（ $b_B/r_B = 1$ s）。这就是 §2 突发计算的 SLO 兑现： $b = r \times \tau_{\mathrm{burst}}$ 买的是「 $\tau_{\mathrm{burst}}$ 秒 $2\times$ 突发不伤 SLO」。

**持续过载：排队无稳态**。若 B 持续 $2\times$（ $d = 737280$ token/s $\gt r_B = 368640$），桶吸不住，超额 token 积压。

**命题 3**（过载排队无稳态）：流体 token 队列，到达 token 速率 $d$、补充速率 $r$，若 $d \gt r$ 持续，则积压

$$
B(t) = B(0) + (d - r) t \qquad (3)
$$

线性增长，队首等待 $w(t) \approx B(t)/r \to \infty$；故持续过载下「排队代替拒绝」保不住任何有限延迟 SLO。

**证明**（流体平衡 + 线性发散，两步）：

1. 积压平衡：单位时间净增 $d - r \gt 0$，积分得式 (3)。
2. $d - r$ 为正常数， $B(t)$ 随 $t$ 线性无界，等待 $B(t)/r$ 亦无界。证毕。∎

代入： $d = 2 r_B$，持续 10 s 积压 $B = (737280 - 368640) \times 10 = 3.6864 \times 10^6$ token，排空须 $B/r_B = 10$ s——过载 10 s 换来 10 s 的额外等待，且只要过载不停就继续涨。**推论**（持续过载必须拒绝）：保有限延迟的唯一出路是拒绝超额请求，长期拒绝分数

$$
\eta_{\mathrm{rej}} = 1 - \frac{r}{d} \qquad (4)
$$

代入 $d = 2 r_B$ 得 $\eta_{\mathrm{rej}} = 0.5$（50% 拒绝）。**限流的第二重 SLO 价值**：把引擎的尾延迟爆炸（ $1/(1-\rho)$ 极点）转换成边缘的显式拒绝——拒绝率成为独立的可用性 SLO，而不是让所有请求一起在引擎队列里沉没。

> **提点**：三态各管一段—— $d \le r$ 透明无感；突发 $\le b$ 桶吸收零损失；持续过载必须拒绝（命题 3）。配额 $r$ 与桶 $b$ 的分工由此清晰： $r$ 定长期可用性边界， $b$ 定突发容忍窗。把 $b$ 调大不能救持续过载（命题 3 与 $b$ 无关），只能救突发。

**漏桶整形的方差红利**（Kingman 取结论代入，不重推）。漏桶把到达整形成近恒定速率，到达变异系数平方 $c_a^2$ 从 Poisson 的 1 压到近 0。代入 inference 1.3 式 (10) 的方差因子 $(c_a^2 + c_s^2)/2$（ $c_s^2 = 0.748$ 取 inference 9.1 两点混合）：整形前 $(1 + 0.748)/2 = 0.874$，整形后 $(0 + 0.748)/2 = 0.374$，比值 $0.374/0.874 \approx 0.428$。**同 $\rho$ 下排队等待降到 0.428 倍**——整形不改长期速率，只削方差，Kingman 方差因子直乘的结构让这份红利定量可见。代价是漏桶队列本身的等待（式 (2)）与队满拒绝，须与引擎等待合起来算总延迟。

## 4. 多租户配额与公平队列：主导份额

两个租户共享两个模型的容量，各按什么份额分才公平？平分总量不对（2.4 已证 asset fairness 违反 sharing incentive），要平分主导份额。本节把 2.4 的 DRF 理论搬到网关：资源不再是 CPU/GPU，而是**每模型的 token 速率容量**。

**配额层级（2.2 已讲，指引不重推）**：批侧配额链 namespace ResourceQuota（创建 gate）→ ClusterQueue（调度准入）→ Cohort（借用），守恒 $\sum a_i \le \sum q_{\mathrm{quota},i}$（2.2 式 (2)）。网关侧配额是另一层：每租户 token 速率配额 $q_{\mathrm{quota}}$（token/s）+ 桶 $b$，管的是**请求准入**而非 GPU 分配。两层正交：批侧决定你的模型实例拿到几张卡，网关侧决定你能发多少 token/s。一个租户批侧配额充足（卡够），网关侧仍可能因 token 配额耗尽被 429——两道墙各管各的。

**主导份额定义（取 2.4 式 (1)，翻译到网关）**：2.4 的资源下标 $r$ 在本章译为模型下标 $j$（**符号区分**：区别于限流补充速率 $r$，§4 专用）。租户 $i$ 的主导份额

$$
s_i = \max_{j} \frac{a_{ij}}{c_j} \qquad (5)
$$

**符号**： $a_{ij}$ = 租户 $i$ 占用模型 $j$ 的 token 速率（token/s）； $c_j$ = 模型 $j$ 的容量（token/s）； $j$ = 模型下标。DRF = 对主导份额做 max-min（2.4 §2），五性质（sharing incentive/strategy-proof/envy-free/Pareto/均衡）已在 2.4 命题 1-5 证明，**本章只代入不重证**。

**多模型数值例**（资源换成模型容量向量）。两模型容量 $c_1 = c_2 = 10 \times 10^4$ token/s。租户 A 的负载偏模型 1（每单位需求 ⟨2, 1⟩ $\times 10^4$ token/s），租户 B 偏模型 2（每单位 ⟨1, 2⟩）。A 每单位主导份额 $\max(2/10, 1/10) = 0.2$（模型 1 主导），B $\max(1/10, 2/10) = 0.2$（模型 2 主导）。progressive filling 同速率填充，设各得 $x$ 单位：模型 1 约束 $2x + x = 3x \le 10$、模型 2 约束 $x + 2x = 3x \le 10$，同得 $x = 10/3 \approx 3.33$。终态 A ⟨6.67, 3.33⟩、B ⟨3.33, 6.67⟩（ $\times 10^4$ token/s）， $s_A = s_B = 2/3$，两模型容量同时饱和（各 10/10）。**A 看模型 1、B 看模型 2，两条主导份额拉平到 2/3**——与 2.4 的 9 CPU/18 GB 例结构相同（各 2/3），只是资源换成了模型容量。Python 重算确认（Fractions 精确）。

**加权 DRF = 付费分层**（取 2.4 §3）。平等分配往往不是目标，付费多的租户该多拿。加权 DRF 均衡 $s_i/w_i$，未加权主导份额之比等于权重之比 $s_i/s_j = w_i/w_j$。取 $w_A = 1$、 $w_B = 2$，则 B 的主导份额是 A 的 2 倍。Kueue `fairSharing.weight`、Volcano queue weight 正是这套加权主导份额的平台旋钮（2.4 §6）；网关侧对应租户配额权重。

**平台公平机制**（[AIBrix, docs](../references.md)，[C]；[llm-d, docs](../references.md)，[C]）。AIBrix 的 fairness 路由策略 vtc-basic 在网关层做租户间公平，多网关副本经 Redis 共享 rate-limit counter 保计数一致（§2 global 路）。llm-d v1.0 的 flowControl 提供 priority band + fairness + probabilistic admitter（概率准入负载 shedding，[llm-d, docs](../references.md)，[C]，v1.0 flow-control）——过载时按概率丢弃而非全拒，把拒绝分数式 (4) 平滑成概率准入。两者都是 DRF 主导份额思想在请求层的落地：DRF 管「容量怎么分」，flowControl/vtc 管「准入怎么排」。

## 5. 优先级与请求级抢占：网关侧的翻译

高优先级请求能不能插队？能，但插的是准入队列，不是 GPU。本节把 2.2 的优先级抢占翻译到请求层，并说清它与批侧抢占的边界。

**批侧抢占（2.2 已讲，指引不重推）**：K8S PriorityClass 32-bit 整数，抢占流程驱逐低优 Pod 腾资源；逐 Pod 抢 gang 作业搁浅 $(k-1)/k$（2.2 式 (4)），整组抢占维持 $a_i \in \lbrace 0, k_i \rbrace$ 无搁浅（2.2 命题 2）；**抢占是吞吐/公平工具，不是延迟工具**（2.2 §4）。ResourceQuota 的 PriorityClass scope 限制高优 Pod 创建，防租户滥用抢占（[Kubernetes, resource-quotas](../references.md)，[C]）。

**网关侧优先级 = 请求准入排序**。llm-d 的 InferenceObjective（`llm-d.ai/v1`，priority + poolRefs/poolSelector）承接 GIE 已移除的 InferenceModel 的 priority/criticality 功能（[llm-d, repo](../references.md)，教学参照 + 官方实现；[GIE, docs](../references.md)，[C]，InferenceModel 已移除）。优先级在准入层起作用：高优请求在 flowControl 队列里排前、过载时低优先被 shed。llm-d 的 SLO-aware 准入把 priority 与 SLO 余量挂钩：sheddable（priority $\lt 0$）请求若无 server 能满足 SLO 则直接拒绝，priority $\ge 0$ 的请求不拒绝，退而选 SLO 缺口最小的实例（[llm-d, docs](../references.md)，[C]，latency-predictor 的 SLO 准入路径）。

**请求级 vs Pod 级：三条边界**。其一，**对象不同**：网关抢占重排/丢弃的是请求（无状态、可重发），批侧抢占驱逐的是 Pod（占 GPU、有 checkpoint 代价）。网关从不驱逐 GPU Pod——那是批侧的事。其二，**代价不同**：请求被 shed 的代价是客户端重试（一次往返），Pod 被抢的代价是 grace 等待 + 重排队 + 重启 + 丢进度（2.2 §4，分钟级）。其三，**粒度不同**：请求级天然无 gang 搁浅问题（单请求独立），批侧须整组抢占才免搁浅（2.2 命题 2）。所以网关优先级是延迟工具（高优请求先准入），批侧抢占是吞吐工具——两者作用方向相反，勿混。

> **坑**（优先级不借配额）：触发条件：高优租户的 token 配额 $q_{\mathrm{quota}}$ 耗尽，但其他租户配额有余；现象：高优请求仍被 429——每租户桶独立（§2），优先级只排准入序、不跨配额墙借令牌；规避：优先级作用于「配额内谁先准入」，要跨租户借容量须走公平队列（§4 DRF）或配额借用，不是调高 priority。把优先级当配额借用是常见误配。

## 6. 多模型治理与成本计量计费

每百万 token 收多少钱，才能不亏本又不交叉补贴？答案取决于按什么归属成本——按 token 数平摊会让轻负载补贴重负载。本节把多模型治理（模型级配额/计量/路由）与成本计算（inference 9.1 的 USD/M）接起来。

**模型级配额与路由**。多模型共享 GPU 池，每模型一个 token 速率容量 $c_j$（§4）保护池不被单模型吃光；descriptor (tenant_id, model_name) 映射到独立桶（§2 global 路），实现租户 × 模型二维配额。路由侧：模型名映射到 InferencePool（见 6.1/6.2），llm-d InferenceModelRewrite（`llm-d.ai/v1alpha2`）做模型名重写 → 流量切分/canary（[llm-d, repo](../references.md)，教学参照 + 官方实现）；production-stack 的 LoraAdapter CRD 管 LoRA 多模型适配（[production-stack, repo](../references.md)，教学参照 + 官方实现），routingLogic 选路由策略（[production-stack, docs](../references.md)，[C]）。治理三件——配额（管多少）、计量（用多少）、路由（去哪里）——各管一段。

**成本通式（inference 9.1 式 (12)，不重推）**：USD/M tokens $= (u_P n_P + u_D n_D)/(\dot{T}/10^6)$。本章设定 $u_P = u_D = 2$ USD/GPU-hour（教学假设）、 $n_P = 4$、 $n_D = 45$，成本 $2 \times 49 = 98$ USD/h；全 token 计 $\dot{T} = 471040$ token/s $= 1695.7$ M tokens/h，USD/M $= 98/1695.7 = 0.0578$（取 inference 9.1 §7）。

**按资源归属的成本分摊**。平摊 0.0578 USD/M 对两段公平吗？不公平：9.1 已算出 agent 段贡献 54.6% 的 prefill FLOPs、96.8% 的 decode KV——agent 是重负载，chatbot 是轻负载。把成本按资源消耗归属而非按 token 数平摊：prefill 池成本 $u_P n_P = 8$ USD/h 按 prefill FLOPs 份额分，decode 池成本 $u_D n_D = 90$ USD/h 按 decode KV 份额分。记段 $i$ 的两份额为 $\phi_{P,i}/\phi_{D,i}$：

$$
\mathrm{cost}_i = u_P n_P \cdot \phi_{P,i} + u_D n_D \cdot \phi_{D,i} \qquad (6)
$$

代入（份额取 inference 9.1 §3/§4）：chatbot $8 \times 0.454 + 90 \times 0.032 = 6.512$ USD/h；agent $8 \times 0.546 + 90 \times 0.968 = 91.488$ USD/h；合计 $98$ USD/h 守恒。折成单位成本：chatbot $102400$ token/s $= 368.64$ M/h， $6.512/368.64 = 0.0177$ USD/M；agent $368640$ token/s $= 1327.1$ M/h， $91.488/1327.1 = 0.0689$ USD/M。**agent 每 token 成本是 chatbot 的 3.9 倍**。

**交叉补贴**。平摊 0.0578 USD/M 对照归属成本：chatbot 平摊/归属 $= 0.0578/0.0177 = 3.27$（平摊为归属的 3.3 倍），agent $= 0.0578/0.0689 = 0.84$（平摊为归属的 0.84 倍）。**平摊让 chatbot 补贴 agent**——轻负载平摊价高于归属价、重负载平摊价低于归属价。按资源归属计费（式 (6)）才把成本压到真实消耗上。这与 §4 DRF 同源：DRF 按主导资源份额分容量，计费按主导资源份额分成本，两者都是「按最吃紧的那项资源计算」，而非按单一标量（token 数/总量）平摊。

> **说明**（归属规则非唯一）：式 (6) 的「prefill 按 FLOPs 份额、decode 按 KV 份额」是教学归属规则，不是唯一的会计规则——也可按 GPU·时间或按段独立 sizing 归属。关键不在选哪条规则，而在**成本须按资源消耗结构归属**：9.1 已证两段的主导资源不同（chatbot 主导 prefill 线性项、agent 主导 decode KV），任何抹掉结构的平摊都会产生交叉补贴。真实 TCO 还须加存储/网络/运维（按 9.1 的设定，本章只计 GPU 租金）。

本章只讲网关侧的限流与治理，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| M/M/1、Kingman 与 attainment 余量 | inference 1.3 |
| 容量成本 USD/M 与两段资源份额 | inference 9.1 |
| 批侧配额层级、守恒与抢占 | 2.2 |
| DRF 五性质与加权 DRF | 2.4 |
| InferencePool/EPP 与路由策略 | 6.1/6.2 |

## 总结

本章的心智模型：限流的计量单位必须与后端的资源消耗单位对齐——GPU 算力与 KV 带宽按 token 消耗，同样 100 req/s 的 agent 流量 token 负载是 chatbot 的 14.4 倍，按请求数限流保护不了后端。token bucket 的两个参数各管一段：r 定长期速率、b 定突发容忍窗 b/r，任意 τ 窗准入量不超过 b + rτ，而 b 小于最大单请求 token 成本就是永久拒绝（Envoy 逐字）。限流的 SLO 价值有两重：把引擎 ρ 压在 attainment 上界 0.722 之下，突发 ≤ b 时桶吸收零损失；但持续过载下积压 (d−r)t 线性发散、排队保不住任何有限延迟，唯一出路是拒绝超额——d=2r 时长期拒绝分数 50%。多租户公平与成本归属同源：DRF 把资源换成每模型 token 速率容量、主导份额拉平到 2/3，计费按资源消耗结构归属而非 token 数平摊（agent 0.0689 对 chatbot 0.0177 USD/M，平摊 0.0578 让轻负载补贴重负载）；网关优先级只排准入序、不跨配额墙借令牌，是延迟工具，与批侧吞吐工具的抢占方向相反。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 按请求限流不保护后端：同 100 req/s，agent token 负载是 chatbot 14.4 倍；计量单位须对齐资源消耗 | §1、 $k_a/k_c = 14.4$ | §1、练习 1 |
| token bucket 突发上界 $A(\tau) \le b + r\tau$；长期速率 $r$、突发窗 $b/r$（桶平衡证明） | 式 (1)、命题 1 | §2、练习 1 |
| 空桶等待 $w = (k-\beta)/r$，大请求等待 $\propto$ token 成本； $b \lt k_{\max}$ 永久拒绝（Envoy 逐字） | 式 (2)、命题 2 | §2、练习 2 |
| local（进程内桶，多副本 $N$ 倍陷阱）vs global（RLS + Redis 一致，每请求往返）；按 LLM token 计费归 Agent Router usage-based（响应完成后计费） | §2 | §2 |
| 限流准入整形 $\lambda_{\mathrm{adm}} = \min(\lambda, r/\mathrm{E}[k])$，把 $\rho$ 压在 attainment 上界 0.722 下 | §3、inference 9.1 | §3、练习 3 |
| 突发 $\le b$ 桶吸收零 SLO 损失（ $b_B = 368640$ 恰吸 1 s $2\times$ 突发）；正常 $W_q \approx 0.066$ s（代入结论） | §3、式 (2) | §3、练习 3 |
| 持续过载排队无稳态 $B(t) = (d-r)t$，必须拒绝 $\eta_{\mathrm{rej}} = 1 - r/d$（ $d=2r$ 拒 50%） | 式 (3)(4)、命题 3 | §3、练习 3 |
| 漏桶整形 $c_a^2: 1 \to 0$，Kingman 方差因子 $0.874 \to 0.374$，同 $\rho$ 等待 $\times 0.428$（代入结论） | §3、inference 1.3 式 (10) | §3 |
| 多模型 DRF：资源 = 模型容量向量， $s_i = \max_j a_{ij}/c_j$，例 $s_A = s_B = 2/3$（取 2.4 结论不重证） | 式 (5) | §4、练习 4 |
| 网关优先级 = 请求准入排序非 GPU 抢占；请求级是延迟工具、批级是吞吐工具（2.2）；优先级不借配额 | §5 | §5 |
| 成本按资源归属（prefill 按 FLOPs 份额、decode 按 KV 份额）；agent 0.0689 vs chatbot 0.0177 USD/M（3.9 倍） | 式 (6) | §6、练习 4 |
| 平摊 0.0578 交叉补贴：chatbot 平摊为归属的 3.3 倍、agent 平摊为归属的 0.84 倍；归属与 DRF 同源（inference 9.1 USD/M） | §6 | §6、练习 4 |

## 练习

1.（计算 · [10]）token bucket 直代（式 (1)(2)， $r = 10^5$ token/s、 $b = 2 \times 10^5$ token）。(a) $\tau = 1$ s 与 $\tau = 10$ s 窗的最大准入 token 量；(b) 突发容忍窗 $b/r$；(c) 空桶下 $k = 18432$ token 请求的等待。校验：(a) $3 \times 10^5$ / $1.2 \times 10^6$ token；(b) 2 s；(c) 0.184 s，与 §2 逐数一致。

2.（推导 · [20]）证明命题 2（桶容量下界 $b \ge k_{\max}$）。(a) 证桶位不变式 $\beta \le b$ 恒成立；(b) 由准入条件 $\beta \ge k$ 推 $b \lt k_{\max}$ 时成本 $k_{\max}$ 的请求永不准入；(c) $b \ge k_{\max}$、 $r \gt 0$ 时空桶等待 $\le k_{\max}/r$；(d) 反例： $b = 10^4$ token、agent 请求 $k = 18432$ token，判定准入并对照 Envoy「costs more than max_tokens remains rejected」。校验：(b) 与准入条件 $\beta \ge k$ 矛盾；(c) $k_{\max}/r$ 特例与式 (2) 空桶一致；(d) 永久拒绝，与 §2 坑注一致。

3.（计算 · [30]）限流 SLO 全计算（本章设定，先预测再算）。租户 B $r_B = 368640$ token/s、 $b_B = 368640$ token。(a) 正常态每 GPU $\rho = 25/35.6$，用 inference 1.3 式 (9) 算 $W_q$；(b) $2\times$ 突发持续 1 s，验证超额 token 恰等于 $b_B$（零拒绝）；(c) 先预测持续 $2\times$ 过载 10 s 的等待方向，再用式 (3) 算积压与排空时间；(d) 用式 (4) 算长期拒绝分数。校验：(a) $W_q \approx 0.066$ s；(b) 超额 $368640 = b_B$；(c) 积压 $3.6864 \times 10^6$ token、排空 10 s（等待线性涨）；(d) 50%，与 §3 逐数一致。

4.（计算 · [30]）多模型 DRF 与成本归属（式 (5)(6)）。(a) $c_1 = c_2 = 10 \times 10^4$ token/s，A 单位 ⟨2,1⟩、B 单位 ⟨1,2⟩（ $\times 10^4$），progressive filling 求终态分配与 $s_A, s_B$；(b) 用式 (6) 算 chatbot/agent 归属成本与 USD/M（份额取 inference 9.1：prefill 45.4%/54.6%、decode KV 3.2%/96.8%）；(c) 对照平摊 0.0578 USD/M，判定交叉补贴方向。校验：(a) $s_A = s_B = 2/3$、两模型各 10/10 饱和，与 2.4 式 (1) 代入一致；(b) 归属成本和 $= 98$ USD/h 守恒、chatbot 0.0177 / agent 0.0689 USD/M；(c) chatbot 平摊为归属的 3.3 倍、agent 平摊为归属的 0.84 倍，与 §6 一致。

## 参考

- [Envoy, rate-limit-docs](../references.md)：Envoy rate limit filter 官方 docs（key: envoy-rate-limit-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——local rate limit token bucket（max_tokens/tokens_per_fill/fill_interval、无令牌 429 + x-envoy-ratelimited、Retry-After、per-process/per-connection、local_cluster_rate_limit 按副本缩放、「costs more than max_tokens remains rejected」「max_tokens: 0 rejects every request」逐字）；global rate limit（rate_limit_service gRPC、descriptor、over limit 429、failure_mode_deny）（§2/§3/§5）
- [llm-d, docs](../references.md)：llm-d 官方 docs（key: llmd-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——flowControl priority band + fairness + probabilistic admitter（v1.0）；SLO-aware 准入 sheddable priority $\lt 0$ 拒绝 / priority $\ge 0$ fallback 最小 SLO deficit（latency-predictor well-lit path）（§4/§5）
- [llm-d, repo](../references.md)：llm-d/llm-d v1.0.0（key: llmd-repo），教学参照 + 官方实现，2026-11-29 核实——InferenceObjective `llm-d.ai/v1`（priority + poolRefs/poolSelector，承接 GIE 移除的 InferenceModel）；InferenceModelRewrite `llm-d.ai/v1alpha2`（模型名重写 → 流量切分/canary）（§5/§6）
- [GIE, docs](../references.md)：Gateway API Inference Extension 官方 docs（key: gie-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——InferencePool `inference.networking.k8s.io/v1` GA v1.0.0；InferenceModel 已移除（§5/§6）
- [AIBrix, docs](../references.md)：AIBrix 官方 docs（key: aibrix-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——fairness 路由策略 vtc-basic；Envoy Gateway + gateway plugin ext_proc + Redis 共享 rate-limit counter（§2/§4）
- [Agent Router, docs](../references.md)：Agent Router（原 Envoy AI Gateway，2026-09-10 入 AAIF 更名）usage-based rate limiting 官方 docs（key: agent-router-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——token-based 限流（Envoy Gateway Global Rate Limit API、input/output/total token 元数据、x-ai-eg-model header、CEL 自定义 token cost、token 响应完成后计费、超限 429、QuotaPolicy provider 预算 vs usage-based per-client allowance）；更名公告逐字「product name changes in prose only」，CRD/API group/CLI 不改名（AIGatewayRoute/AIServiceBackend/BackendSecurityPolicy/aigateway.envoyproxy.io group/aigw）；aigateway.envoyproxy.io 301→theagentrouter.ai（§2）
- [KServe, docs](../references.md)：KServe 官方 docs（key: kserve-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——Envoy AI Gateway（现 Agent Router）集成页，prose 仍旧名（token-based 限流机制一手锚见 agent-router-docs）（§2）
- [production-stack, repo](../references.md)：vllm-project/production-stack vllm-stack-0.1.14（key: production-stack-repo），教学参照 + 官方实现，2026-11-29 核实——LoraAdapter CRD（LoRA 多模型适配）（§6）
- [production-stack, docs](../references.md)：vLLM production-stack 官方 docs（key: production-stack-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——routingLogic 路由策略（§6）
- [Ghodsi et al., 2011](../references.md)：Dominant Resource Fairness（key: drf），[B] 无 arXiv，标 USENIX 原始出处，NSDI 2011，2026-11-29 核实——主导份额定义、五性质（2.4 已重推，本章代入多模型容量向量，不重证）（§4/§6）
- [Kubernetes, resource-quotas](../references.md)：K8S ResourceQuota docs（key: k8s-resource-quotas），[C] 官方规格披露·一手权威，2026-11-29 核实——PriorityClass scope 限高优 Pod 创建（2.2 已讲）（§5）
- 纯文字指引（不挂链接）：inference 1.3（M/M/1 式 (8)(9)、Kingman 式 (10)、attainment 余量式 (11)，不重推）、inference 9.1（attainment 上界 0.722、USD/M 式 (12)、prefill FLOPs 份额 54.6%/decode KV 份额 96.8%、成本 98 USD/h，代入结论）、2.2（配额层级/守恒式 (2)/抢占式 (4)/命题 2/抢占非延迟工具）、2.4（DRF 式 (1)/五性质命题 1-5/加权 DRF）、6.1/6.2（InferencePool/EPP/路由）——本章只代入结论 + 讲平台机制，不重推排队计算与 DRF 性质
