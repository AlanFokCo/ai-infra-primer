# 5.2 Serving 弹性与 Autoscaling（Serving Autoscaling and Elasticity）

> inference 8.5 已经算清「该有多少机在线」，本章回答平台侧的问题：这些「该」由谁、按什么接线变成 K8S 的副本数？HPA/KEDA 怎么消费 serving 指标（TTFT/TPOT/KV util/queue depth），KEDA 0↔1 与 HPA 1↔N 怎么分工，scale-to-zero 值不值（冷启动盈亏平衡 $I^{\ast}=t_{\mathrm{cold}}+P/(u_P n)$），冷启动时间怎么分解、官方数字怎么读，多机推理（LWS）、优雅终止（PDB）、Dynamo planner 又怎么在 K8S 落地 | 前置：5.1（KServe 双轨 CRD/部署模式）、1.1（GPU 资源模型）、2.2（配额准入）；inference 8.5（触发计算/SLO 伸缩/grace/冗余 quota）、inference 9.1（成本/时价）、inference 8.4 §4.3（Dynamo planner 双模）已讲过；下游 5.3（PD 分离部署）、7.3（潮汐调度）、8.3（fleet 容量成本） | 锚点：KEDA v2.21.1（[KEDA, keda-docs](../references.md)，[C] 官方规格披露·一手权威）、K8S HPA（[Kubernetes, k8s-hpa](../references.md)，[C]）、KServe v0.21.0（[KServe, kserve-docs](../references.md)，[C]）、llm-d v1.0.0（[llm-d, llmd-docs](../references.md)，[C]）、LWS v1.0.0（[Kubernetes SIGs, lws-repo](../references.md)，教学参照）、Dynamo v1.7.0（[NVIDIA, dynamo-docs](../references.md)，[C]）——版本与数值 2026-11-29 一手核实

## 1. 从「该有多少机」到副本数：本章设定与符号

inference 8.5 已经算清「该有多少机在线」：prefill 按 non-cached token 定机数、decode 按 running request 调机数、quota 利用率高于 0.8 不许缩容。但那份计算默认信号直接变成机数。真实 K8S 上，信号要穿过一条接线（引擎指标 → Prometheus → autoscaler → 副本数），每一段都有采样窗、稳定窗、tolerance、激活阈值；「缩到零」这个决策本身还要单独算冷启动的成本。

平台层要回答的就是这些接线问题：指标怎么接（§3/§4）、缩到零值不值（§5）、冷启动多大（§6）、多机/优雅终止/planner 怎么编排（§7/§8/§9）。

**本章设定**：平台版本 K8S **v1.37** / KEDA **v2.21.1** / KServe **v0.21.0** / llm-d **v1.0.0** / LWS **v1.0.0** / Dynamo **v1.7.0**，均 2026-11-29 一手核实。成本沿用 inference 9.1 的教学价 **$u_P = u_D = 2$ USD/GPU-hour**（教学假设，非市场报价）；break-even 算例取 **单副本 $n=1$ GPU、 $t_{\mathrm{cold}}=60$ s**（通用教学值）；冷启动分解另取 8B/70B 两实例（§6，教学构造值，逐处标注）。凡实测数字一律引官方/厂商披露并标明测量条件；**厂商自报数字各自只在自身测量条件下有效，不跨表横比**（§6）。

符号声明（本书符号约定 §4.3；本章同时用到 quota、成本、排队三种语义，逐个带下标区分）：

- **GPU 利用率** $u_{\mathrm{GPU}}$ = 有效计算占占用时间的比例；
- **quota 利用率** $u_{\mathrm{quota}}$ = 计算需求占在线容量的比例（inference 8.5 的 $u$ 在这里译作 $u_{\mathrm{quota}}$； $u_{\max}=0.8$ 以上不许缩容）；
- **GPU 时价** $u_P/u_D$ = 两池每 GPU 每小时价格（USD/GPU-hour，inference 9.1 的原记号；单池 $u_P=u_D$）；break-even 式里的价格项写作 $u_P n$；
- **KV cache 利用率** $u_{\mathrm{KV}}$ = KV cache 占用比例（引擎指标 `vllm:gpu_cache_usage_perc`）；
- **排队利用率** $\rho$ = 排队负载因子（inference 1.3/9.1 已讲，这里是排队语义，M/M/1 与 Kingman 公式不重推）；
- **配额** $q_{\mathrm{quota}}$ = 租户/队列获准使用的资源上限；
- **副本 GPU 数** $n$ = 每副本 GPU 数（TP rank 数）；**fleet 规模**写 $n_{\mathrm{GPU}}$；
- **goodput** $G$ = 有效时间占比（cluster 的定义）vs inference $\mathcal{G}$ = per-GPU goodput（req/s/GPU，attainment 约束下）——本章以成本计算为主， $G/\mathcal{G}$ 只出现在指路句里；
- **冷启动** $t_{\mathrm{cold}} = t_{\mathrm{sched}} + t_{\mathrm{image}} + t_{\mathrm{load}} + t_{\mathrm{warm}}$（调度+拉镜像+加载权重+预热，§6）；
- **break-even** $I$ = 空闲间隙长、 $I^{\ast}$ = 盈亏平衡间隙、 $f$ = 冷启动频率（次/h）、 $f_{\mathrm{peak}}$ = 频率峰值（**与 8.5 命题 4 的故障比例 $f_{\max}$ 不同**，§5 区分）、 $\lambda$ = 到达率（req/s）、 $t_{\mathrm{grace}}$ = 缩容到零前的空闲窗、 $P$ = 每次冷启动的 SLO 罚（USD，教学货币化）； $H$ = 观测时长、 $I_{\mathrm{tot}}$ = 总空闲时间、 $\bar{I} = I_{\mathrm{tot}}/f$ = 平均空闲间隙； $n_{\mathrm{inst}}$ = provisioned 副本数（§4 credit 用，区别于 $n$ = 每副本 GPU 数）。

符号区分： $u$ 按语义带下标—— $u_{\mathrm{GPU}}$ 是 GPU 利用率、 $u_{\mathrm{quota}}$ 是 quota 利用率、 $u_P$ 是时价；配额写 $q_{\mathrm{quota}}$，因为 $q$ 在 inference 9.1 是 TTFT 排队分量预算； $n$ 表示每副本 GPU 数（TP rank 数），fleet 规模写 $n_{\mathrm{GPU}}$，两者粒度不同。

**两个 grace 不是一回事**： $t_{\mathrm{grace}}$（缩容空闲窗）**与 inference 8.5 的 grace period 不同**——后者是 decode 机收到 shutdown 后转发剩余 KV 的 1 min 缓冲（请求迁移），前者是「空闲多久才缩到零」的计时窗（KEDA cooldownPeriod / KPA scale-to-zero-grace）。两者同名不同物，§8 优雅终止再把它们放在一起对照。

inference 8.5 的触发计算（式 (1)-(5)）、SLO 双路线（命题 2）、grace 迁移（式 (6)）、冗余 quota（式 (7) 命题 4）前面都已推导过，本章只翻译符号、接到平台上，**不重推导**；inference 9.1 的成本式 (12) 与 $u_P/u_D$、inference 8.4 §4.3 的 planner 双模结构同样只取结论。本章讲四件事：HPA/KEDA 接线、scale-to-zero 的盈亏平衡、冷启动分解、LWS/PDB/planner 的 K8S 落地。

## 2. 前面算好的触发计算，翻译成平台接线

inference 8.5 给出的「该有多少机」结论如下表（**不重推**，只翻译符号、点出平台接线位置）：

| inference 8.5 的结论 | 公式/结论（源章号） | 本章翻译/接线位置 |
| --- | --- | --- |
| prefill 触发 | $R_{\mathrm{nc}}=\lambda(1-h)T_{\mathrm{in}}$， $n_P=\lceil R_{\mathrm{nc}}/C_P\rceil$（8.5 式 (1)(2)） | non-cached token 率 → 引擎指标 → autoscaler（§3） |
| decode 触发 | $C=\lambda T_{\mathrm{out}}\tau$， $n_D=\lceil C/C_D\rceil$（8.5 式 (3)(4)） | running requests → `vllm:num_requests_running`（§3） |
| rate-limit + 上下界 | $n^{(k+1)}=\mathrm{clip}(n^{\mathrm{target}}, n^{(k)}-\Delta_{\mathrm{down}}, n^{(k)}+\Delta_{\mathrm{up}})$（8.5 式 (5)） | HPA behavior policies / KEDA（§3/§4） |
| SLO 双路线 | 负载信号 + 余量间接保 SLO vs SLO 信号直接闭环（8.5 §3 命题 2） | KEDA+EPP vs Dynamo planner（§4/§9） |
| grace 迁移 | 1 min 一次性转发剩余 KV， $t_{\mathrm{fwd}}=\kappa L T_{\mathrm{rem}}/\beta_{\mathrm{net}}$（8.5 式 (6)） | K8S 优雅终止 / drain（§8） |
| 冗余 quota | $u_{\mathrm{quota}}>0.8$ 禁 scale-in， $f_{\max}\ge 1-u_{\max}=0.2$（8.5 式 (7) 命题 4） | minReplicas / PDB / 配额（§4/§8） |

**翻译注**（本书符号约定 §4.3）：8.5 的 quota 利用率 $u$ 在本章写 $u_{\mathrm{quota}}$（避免与 GPU 利用率 $u_{\mathrm{GPU}}$、时价 $u_P$ 混）；8.5 的 $n_P/n_D$ 是 P/D 两池机数，本章 $n$ 表示每副本 GPU 数，fleet 规模写 $n_{\mathrm{GPU}}$，两者粒度不同。

这张表是本章的枢纽：左列是「该有多少机」的数学（前面已推导），右列是本章要讲的「谁把它变成副本数」的平台接线。**8.5 的冗余 quota（ $u_{\mathrm{quota}}\le 0.8$）在平台层落成 minReplicas 下界与 PDB**——它保证在线容量至少是需求的 1.25 倍，这 25% 余量既是伸缩缓冲也是故障落点（8.5 命题 4）。

冗余 quota 与 scale-to-zero 直接冲突：缩到零意味着 $u_{\mathrm{quota}}$ 瞬时为 0、在线容量为 0，冗余无从谈起。所以 scale-to-zero 只适合「冗余要求低、空闲长」的 workload，值不值要算 §5 的盈亏平衡。

## 3. HPA/KEDA 基于 serving 指标接线

引擎指标变成副本数，靠 K8S 的 HorizontalPodAutoscaler（HPA）：它按「当前指标 / 目标指标」的比例调副本。官方算法（[Kubernetes, k8s-hpa](../references.md)，[C]，algorithm details 页，2026-11-29 核实）：

$$
n_{\mathrm{desired}} = \left\lceil n_{\mathrm{current}} \times \frac{m_{\mathrm{current}}}{m_{\mathrm{target}}} \right\rceil \qquad (1)
$$

**符号**： $n_{\mathrm{desired}}$ = 目标副本数； $n_{\mathrm{current}}$ = 当前副本数； $m_{\mathrm{current}}$ = 当前指标值（per-pod 指标取全 pod 平均）； $m_{\mathrm{target}}$ = 目标指标值。比例足够接近 1（默认 **tolerance 0.1** 内）则不动作。代入：当前 4 副本、队列深度均值 30、目标 10 → 比例 3 → $n_{\mathrm{desired}}=\lceil 4\times 3\rceil=12$。若比例 1.05（在 0.1 死区）→ 不伸缩。**tolerance 死区是防抖的第一道闸**（v1.37 起 HPAConfigurableTolerance stable，可按 scaleUp/scaleDown 分设）。

**serving 指标接哪类 HPA metric**：HPA 有三类指标源，serving 指标各有归属：

| serving 指标 | 引擎 metric 名 | HPA 指标类型 | 接线 |
| --- | --- | --- | --- |
| queue depth | `vllm:num_requests_waiting` | External / Custom | PromQL → KEDA / prometheus-adapter |
| running requests | `vllm:num_requests_running` | External / Custom | 同上（decode 触发，8.5 已讲） |
| KV cache 利用率 $u_{\mathrm{KV}}$ | `vllm:gpu_cache_usage_perc` | External / Custom | 同上 |
| TTFT / TPOT（P90） | histogram `_seconds` | External（recording rule 预聚合） | PromQL P90 → KEDA |
| CPU / memory | metrics-server | Resource | 原生 HPA（**不支持 scale-to-zero**，§4） |

**Resource 指标**（CPU/mem）走 metrics-server，原生 HPA 直接消费；**Custom/External 指标**（serving 引擎指标）走 Prometheus。两条接线路径：

- **HPA + prometheus-adapter**：adapter 把 PromQL 结果暴露成 K8S Custom Metrics API，HPA 经该 API 读指标。adapter 是 HPA 消费自定义指标的桥。
- **KEDA Prometheus scaler**：KEDA **直查 Prometheus**（serverAddress + query），无需 prometheus-adapter（adapter 仅 HPA Custom Metrics API 需要，[KEDA, keda-docs](../references.md)，[C]）。KEDA 生成并拥有一个 HPA（autoscaling/v2），把指标喂给它。

配置片段（教学用，非生产配置；配置级）：

```yaml
# KEDA ScaledObject：按 vLLM 队列深度伸缩（教学用，非生产配置）
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-queue-scaler
spec:
  scaleTargetRef:
    name: vllm-deployment
  pollingInterval: 30        # 默认 30 s 查一次 Prometheus
  cooldownPeriod: 300        # 默认 300 s，缩到零前的空闲窗（仅 scale-to-0 适用）
  minReplicaCount: 0         # 允许缩到零（须 external scaler，§4）
  maxReplicaCount: 100
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus:9090
        query: sum(vllm:num_requests_waiting)
        threshold: "10"            # 1↔N 伸缩目标
        activationThreshold: "0"   # 0↔1 激活阈值（>0 才激活）
```

**多指标取最大**：HPA 对每个指标各算一个 $n_{\mathrm{desired}}$，取最大（[Kubernetes, k8s-hpa](../references.md)，[C]）。所以同时挂 queue depth 与 KV util 两个 trigger，任一告急都触发扩容。KEDA 的 scalingModifiers 还能用公式合并多 trigger（SLO-aware 控制律用，§4）。

**稳定窗与 rate-limit**（8.5 式 (5) 在平台上的落地）：HPA behavior 的 scaleDown stabilizationWindowSeconds 默认 300 s——缩容看过去 5 min 的最高推荐，防抖；scaleUp 默认 stabilization 0 s、policies 为 max(100%, 4 pods)/15 s（Percent 100 与 Pods 4 两条取大，selectPolicy Max，官方 default behavior 逐字「4 pods or a 100% ... every 15 seconds」）。这正是 8.5 rate-limit「每周期允许增减上限」的 K8S 实现：尖峰被摊平，代价是响应滞后，靠冗余 quota 兜底（8.5 已讲）。

**指标采样链与冷启动 pod 的保守处理**。serving 指标到 autoscaler 要穿过一条采样链：引擎暴露 `/metrics` → Prometheus scrape（默认 15-30 s 间隔）→ recording rule 预聚合（如 P90 TTFT）→ autoscaler poll（HPA sync 默认 15 s / KEDA pollingInterval 30 s）。每一段都引入滞后，叠加稳定窗，扩容响应是分钟级而非秒级——这是 8.5 rate-limit 滞后的物理来源，也是为什么冗余 quota 必须先行（信号到时流量已撞 SLO）。

HPA 对「指标缺失/未就绪 pod」有保守规则（[Kubernetes, k8s-hpa](../references.md)，[C]，algorithm details 页）：缺指标的 pod 在 scale-down 时按「消耗 100% 目标值」、scale-up 时按「消耗 0%」重算均值，**压低伸缩幅度**；CPU 指标还有 `--horizontal-pod-autoscaler-initial-readiness-delay`（默认 30 s）与 `--horizontal-pod-autoscaler-cpu-initialization-period`（默认 5 min）两个窗，把刚启动 pod 的误导性高 CPU 排除在决策外。**对 serving 冷启动尤其关键**：新 pod 预热期（ $t_{\mathrm{warm}}$）CPU 飙高但还没产能，若不排除会误判「已满载」而继续扩，或误判「过载」而缩。这两个窗 + llm-d 的 scale-up credit（§4）是同一问题的两种对策——前者排除未就绪 pod 的指标，后者按 ready/provisioned 比例折扣扩容信用。

## 4. KEDA 0↔1 / HPA 1↔N 与 Knative KPA

缩到零这一步归 KEDA 的 activation 管：KEDA 把伸缩拆成两个 phase（[KEDA, keda-docs](../references.md)，[C]，scaling-deployments 页，2026-11-29 核实，逐字）：

- **Activation phase（0↔1）**：KEDA operator 按 scaler 的 `IsActive` 决定是否从/到零伸缩，「only applies to 0<->1 scaling」。
- **Scaling phase（1↔N）**：副本 ≥1 后，由 KEDA 生成的 HPA 按指标做 1↔N 伸缩。

三条激活语义（同页）：(1) `minReplicaCount >= 1` 时 scaler 恒 active，activation 值被忽略；(2) activationThreshold 默认 0，**严格大于**才激活（默认下指标 ≥1 才激活）；(3) **activation 优先于 scaling**——逐字例：threshold 10、activationThreshold 50，40 条消息时 scaler 不激活、缩到零，「even the HPA requires 4 instances」。

> **坑**：以为设了 threshold 就一定会扩容。触发条件：activationThreshold 高于 threshold，指标落在两者之间；现象：HPA 算出要 4 副本，但 KEDA 因未过激活阈值把服务缩到零，请求撞冷启动。规避：activationThreshold 须 ≤ threshold（或显式设 0），让「该扩」与「激活」一致；稀疏流量要 scale-to-zero 时才故意把 activationThreshold 抬高。

**CPU/memory trigger 不支持单独 scale-to-zero**。cpu scaler 页逐字（[KEDA, keda-docs](../references.md)，[C]，2026-11-29 核实）：「This scaler can scale to 0 only when user defines at least one additional scaler which is not CPU or Memory (eg. Kafka + CPU, or Prometheus + CPU) and minReplicaCount is 0.」机制根源：CPU/mem 是 resource 指标，只能在运行中的 pod 上测——零副本无 pod 无指标，无法判断「该不该激活」。所以 scale-to-zero 必须靠 external scaler（Prometheus/队列等外部信号）。

**版本漂移注**（K8S v1.37，[Kubernetes, k8s-hpa](../references.md)，[C]，2026-11-29 核实）：原生 HPA 的 `HPAScaleToZero` gate **v1.37 起 beta、默认开**，允许 object/external 指标设 `minReplicas: 0`（「Scaling to zero is only supported for object and external metrics. It is not available for resource metrics」）。所以「HPA 1↔N」须收窄为：**resource 指标（CPU/mem）不能到零；object/external 指标 v1.37 起原生可到零**。KEDA 仍是事件驱动 scale-to-zero 的主流路径（scaler 生态 + activation 阈值语义 + 生成 HPA 的封装），但「HPA 绝对不能到零」的旧叙事已过时。

**Knative KPA**（5.1 §5 已讲）：KPA 按每 pod 平均并发伸缩，60 s stable 窗 + 6 s panic 窗、panic 阈值 2× 目标并发；KServe 把 Knative 模式定位 predictive，LLM 用 Standard（raw + Gateway API）或 LLMInferenceService。KPA 的 scale-to-zero 是 Knative 原生（activator 接管），与 KEDA 的 external-scaler 激活是两条不同实现。

**llm-d KEDA+EPP 推荐路径**（[llm-d, llmd-docs](../references.md)，[C]，architecture/autoscaling/keda-epp 页）：EPP metrics → Prometheus（ServiceMonitor）→ KEDA Prometheus scaler → External Metrics API → KEDA-owned HPA → Deployment。信号四族：in-flight load（默认 `llm_d_epp_inflight_requests`）/ queue depth / pool saturation（0-1+ 归一）/ token backlog（inflight tokens + per-pod KV occupancy → prefill queue wait）。saturation/queue 信号仅 flowControl feature gate 开启时 emit。

**SLO-aware 控制律**（llm-d slo-aware-keda 页，[C]，K8S 实现层）：原始信号 $s_{\mathrm{raw}}=\max(\mathrm{P90\ TTFT}/S_{\mathrm{ttft}}, \mathrm{P90\ TPOT}/S_{\mathrm{tpot}})$（recording rule 每 15 s，predicted histogram 优先 fallback actual），clamp $C=2.0$ + 45 s 平滑；**hysteresis $\theta_{\mathrm{up}}=0.55 / \theta_{\mathrm{dn}}=0.40$**（升缩阈值分离防抖）；scale-up credit $c=r/n_{\mathrm{inst}}$（ $r$ = ready 副本数、 $n_{\mathrm{inst}}$ = provisioned 副本数，**区别于章首 $n$ = 每副本 GPU 数**，防 warmup 期过扩）；HPA behavior scale-up max(100%, 4 pods)/60 s + 30 s stabilization，scale-down 1 pod/120 s + 180 s window。这套是 8.5「SLO 信号直接闭环」路线（命题 2）在 K8S 上的具体控制律——hysteresis 与 credit 是平台层新加的，8.5 只给「负载 vs 延迟」的结构对照。

**控制律数值代入**（教学构造，SLO 目标取 §9 的 $S_{\mathrm{ttft}}=500$ ms、 $S_{\mathrm{tpot}}=50$ ms）：设实测 P90 TTFT = 400 ms、P90 TPOT = 45 ms，则 $s_{\mathrm{raw}}=\max(400/500, 45/50)=\max(0.8, 0.9)=0.9$（TPOT 项主导），clamp 2.0 后仍 0.9。 $0.9 > \theta_{\mathrm{up}}=0.55$ → 触发扩容信号。若负载回落使 $s$ 降到 0.45，仍 $> \theta_{\mathrm{dn}}=0.40$ → **不缩**；须 $s < 0.40$ 才缩。区间 $[0.40, 0.55]$ 就是 hysteresis 死区——升降阈值分离，信号在死区内抖动时不动作，防 flap。scale-up credit $c=r/n_{\mathrm{inst}}$ 再折扣：若 provisioned 8 副本（ $n_{\mathrm{inst}}=8$）但只 4 个 ready（ $r=4$，其余在预热）， $c=4/8=0.5$，扩容信用减半，避免「预热期看起来满载→继续扩→更多预热」的正反馈过扩。这正是 §3 冷启动 pod 保守处理的控制律版本。

> **坑**：WVA 命名/定位漂移。触发条件：见「WVA」以为是 llm-d 当前推荐 autoscaler；现象：llm-d 已 deprecated 旧 multi-variant WVA 优化器路线、转 KEDA+EPP，但 KServe v0.21 llmisvc 仍集成 WVA controller（spec.scaling → VariantAutoscaling CR）。规避：引用须分清——llm-d 推荐 KEDA+EPP，KServe 0.21 仍带 WVA；「WVA」repo（llm-d-workload-variant-autoscaler v1.0.0）仍在演进、转型为 KEDA+EPP autoscaler 而非消亡。

## 5. scale-to-zero 值不值：盈亏平衡间隙

缩到零省的钱，够不够付冷启动的代价？inference 9.1 只给了常驻成本（USD/M），没算冷启动这一侧，这里把它补上。**路线**（4 步）：先对一个「空闲→来请求」cycle 做成本对比，再解出盈亏平衡间隙 $I^{\ast}$，然后推广到长时频率形式，最后把 SLO 罚货币化代入。关键一步是**冷启动 loading 期 GPU 已分配、要付费**——缩到零不是「免费省闲置」，而是「省闲置、付冷启动 GPU 时间 + SLO 罚」。

**per-cycle 成本对比**。设副本含 $n$ 张 GPU、时价 $u_P$（USD/GPU-hour）、空闲间隙长 $I$（s）、冷启动时间 $t_{\mathrm{cold}}$（s）、每次冷启动 SLO 罚 $P$（USD）：

- **常驻**（minReplicas $\ge 1$）：空闲期 GPU reserved 但闲置，付 $u_P n I$；来请求即服务，无冷启动。
- **scale-to-zero**：空闲期释放 GPU，付 0；来请求付冷启动 loading $u_P n t_{\mathrm{cold}}$（loading 期 GPU 已分配付费）+ SLO 罚 $P$。

两策略成本相等时的间隙即盈亏平衡点。

**命题 1**（scale-to-zero break-even）：常驻与 scale-to-zero 的成本平衡间隙为

$$
I^{\ast} = t_{\mathrm{cold}} + \frac{P}{u_P \thinspace n} \qquad (2)
$$

**证明（要点）**：令常驻成本 $u_P n I$ 等于 zero 成本 $u_P n t_{\mathrm{cold}} + P$，解出 $I = t_{\mathrm{cold}} + P/(u_P n)$。完整证明与频率形式等价留作练习 3。∎

**读数**： $I^{\ast}$ 由两项构成——冷启动时间 $t_{\mathrm{cold}}$（loading 付费项）+ SLO 罚折成的时间 $P/(u_P n)$。**空闲间隙 $\bar{I} > I^{\ast}$ 才值得缩到零**（省的大于付的）； $\bar{I} < I^{\ast}$ 则常驻更划算。 $P=0$（无 SLO 罚）时 $I^{\ast}=t_{\mathrm{cold}}$——只要空闲比冷启动长就值； $P>0$ 时 $I^{\ast}$ 被抬高，SLO 罚越重越不该缩。

**频率形式**（长时视角：冷启动损失×频率 vs 常驻成本）。长时 $H$ 内总空闲 $I_{\mathrm{tot}}$、冷启动 $f$ 次：常驻成本 $u_P n H$；zero 成本 $u_P n (H - I_{\mathrm{tot}} + f t_{\mathrm{cold}}) + f P$（busy 时间 $H-I_{\mathrm{tot}}$ 照常付费 + $f$ 次冷启动 loading + $f$ 次罚）。节省

$$
\Delta = u_P n I_{\mathrm{tot}} - f\left(u_P n t_{\mathrm{cold}} + P\right) = f \thinspace u_P n \left(\bar{I} - I^{\ast}\right) \qquad (3)
$$

**符号**： $\Delta$ = 长时 $H$ 内 scale-to-zero 相对常驻的节省（USD）； $\bar{I}=I_{\mathrm{tot}}/f$ = 平均空闲间隙。式 (3) 右端把节省写成「频率 × 每 cycle 净省」，与 per-cycle 形式等价（ $\bar{I}$ 对 $I^{\ast}$）。 $\Delta>0$ 当且仅当 $\bar{I}>I^{\ast}$——与命题 1 同判据。**可行性约束**（数值代入须满足）： $f\bar{I}=I_{\mathrm{tot}}\le H$（总空闲不超观测窗，频率×平均间隙≤每小时秒数），故 $\Delta\le u_P n H$（节省不超常驻总成本——省不出比常驻更多的钱）。

**代入本章设定**（ $u_P=2$ USD/GPU-hour $=2/3600$ USD/GPU-s， $n=1$， $t_{\mathrm{cold}}=60$ s）：

| SLO 罚 $P$（USD） | $P/(u_P n)$（s） | $I^{\ast}$（s） | 读数 |
| --- | --- | --- | --- |
| 0 | 0 | 60 | 空闲 > 60 s 即值 |
| 0.01 | 18 | 78 | 罚抬 18 s |
| 1.0 | 1800 | 1860（31 min） | **SLO 罚主导** |

$P=1$ 时 $I^{\ast}=1860$ s，其中 1800 s（96.8%）来自 SLO 罚——**break-even 由 SLO 罚主导，不是冷启动时间**。这解释了为什么交互式 LLM（SLO 罚重）几乎从不 scale-to-zero，而离线批处理（无 SLO 罚）可以。

**频率形式数值**（教学构造，须满足 $f\bar{I}\le H$）：设 $\bar{I}=300$ s、 $I^{\ast}=78$ s（ $P=0.01$），每 cycle 净省 $(2/3600)(300-78)\approx 0.1233$ USD。取 $f=6$ 次/h，则 $I_{\mathrm{tot}}=f\bar{I}=1800$ s $=H/2$（半时 idle、半时 busy，可行），每小时每副本省 $6\times 0.1233\approx 0.74$ USD。核对守恒： $\Delta = u_P n I_{\mathrm{tot}} - f(u_P n t_{\mathrm{cold}}+P) = (2/3600)\times 1800 - 6\times(0.0333+0.01) = 1.0 - 0.26 = 0.74$ USD/h $\le u_P n H = 2$ USD/h ✓。上界： $\bar{I}=300$ s 时 $f\le H/\bar{I}=12$ 次/h（再高则 $I_{\mathrm{tot}}>H$，不可行）。

> **坑**：频率形式把 $\bar{I}$ 与 $f$ 随意配对。触发条件：取 $\bar{I}=300$ s 又取 $f=26.67$ 次/h（如直接搬 Poisson 峰附近值）；现象： $I_{\mathrm{tot}}=f\bar{I}\approx 8001$ s $>3600$ s/h，且 $\Delta\approx 3.29$ USD/h $>$ 常驻总成本 $2$ USD/h，违反 $f\bar{I}\le H$ 与 $\Delta\le u_P n H$ 两道守恒。规避：先由 $f\le H/\bar{I}$ 定频率上界，再代入；节省永远省不出常驻总成本。

**SLO 罚 $P$ 怎么货币化**（ $P$ 是教学货币化参数，非官方披露）。三条来源：其一，SLA 违约赔偿（合同里每违约一次赔多少）；其二，流失收入（冷启动延迟超 SLO 导致请求放弃/降级的期望收入损失）；其三，attainment 下降的隐性成本（达标率从 $\theta$ 掉到 $\theta'$，按 inference 9.1 的 goodput-成本反比折成钱）。交互式 LLM 的 $P$ 重（用户等不了 60 s 冷启动，流失/赔偿高），离线批处理 $P\approx 0$（无在线 SLO）——这就是表里 $P=1$ 与 $P=0$ 两端的现实对应。 $P$ 越重， $I^{\ast}$ 越大，越不该缩到零。

**与冗余 quota 的冲突**（8.5 结论在平台上的落地）。8.5 的冗余 quota 要求 $u_{\mathrm{quota}}\le 0.8$（在线容量至少需求的 1.25 倍），这 25% 余量是故障落点与伸缩缓冲。scale-to-zero 把在线容量缩到 0， $u_{\mathrm{quota}}$ 瞬时为 0、冗余无从谈起——所以**冗余 quota 与 scale-to-zero 互斥**：要冗余就不能缩到零，要缩到零就得放弃冗余。break-even 因此不只是成本对比，还是「这个 workload 要不要冗余」的决策：高 SLO/高可用 workload（ $P$ 重、要冗余）常驻；低 SLO/可中断 workload（ $P\approx 0$、不需冗余）才考虑缩到零。minReplicas 下界（§4）正是冗余 quota 在 autoscaler 上的硬落地。

**冷启动频率的 Poisson 间隙模型**。 $f$ 由到达率与空闲窗定。设到达 Poisson（率 $\lambda$ req/s）、空闲窗 $t_{\mathrm{grace}}$，则一个请求到达时服务已缩到零的概率为 $e^{-\lambda t_{\mathrm{grace}}}$（5.1 式 (1)），每小时冷启动次数

$$
f(\lambda) = 3600 \thinspace \lambda \thinspace e^{-\lambda \thinspace t_{\mathrm{grace}}} \qquad (4)
$$

**命题 2**（冷启动频率非单调）： $f(\lambda)$ 在 $\lambda = 1/t_{\mathrm{grace}}$ 处取最大，先增后减。**证明**：求导 $\frac{df}{d\lambda} = 3600 \thinspace e^{-\lambda t_{\mathrm{grace}}}(1 - \lambda t_{\mathrm{grace}})$，零点 $\lambda=1/t_{\mathrm{grace}}$； $\lambda < 1/t_{\mathrm{grace}}$ 导数正（增）， $\lambda > 1/t_{\mathrm{grace}}$ 导数负（减）。∎ 代入 $t_{\mathrm{grace}}=30$ s： $\lambda=0.001$→ $f=3.49$/h、 $\lambda=0.01$→ $26.67$/h、 $\lambda=0.1$→ $17.92$/h；峰在 $\lambda=1/30\approx 0.0333$→ $f_{\mathrm{peak}}=120 e^{-1}\approx 44.15$/h。**符号区分**： $f_{\mathrm{peak}}$ 是冷启动频率峰值（次/h），**与 inference 8.5 命题 4 的 $f_{\max}$（可吸收实例故障比例，无量纲， $f_{\max}\ge 0.2$）不同**——两者同名不同物，本章频率峰值一律写 $f_{\mathrm{peak}}$。

**非单调的直觉**：流量太稀（ $\lambda$ 小）冷启动次数少（请求本就少）；流量太稠（ $\lambda$ 大）服务一直忙、几乎不缩零，冷启动也少；中间形态（间隙常跨过空闲窗）冷启动最频繁。**说明**：式 (4) 是 Poisson 近似——真实缩容受 KPA 稳定窗/HPA stabilization 约束，非纯空闲计时； $f$ 还受 scale-down 稳定窗抑制（§3），实际频率低于此模型。

> **提点**：break-even 把「要不要 scale-to-zero」从直觉变成可算的判据—— $\bar{I}$ 对 $I^{\ast}$。它也是 5.1 §5「Knative 适合稀疏流量」的成本侧兑现：稀疏流量 $\bar{I}$ 大、 $\lambda$ 小使 $f$ 小，缩到零省的多、付的少。

## 6. 冷启动时间分解与官方数字

冷启动 $t_{\mathrm{cold}}$ 到底花在哪？拆成四段：

$$
t_{\mathrm{cold}} = t_{\mathrm{sched}} + t_{\mathrm{image}} + t_{\mathrm{load}} + t_{\mathrm{warm}} \qquad (5)
$$

**符号**： $t_{\mathrm{sched}}$ = 调度 + pod 启动； $t_{\mathrm{image}}$ = 拉镜像（节点已缓存则 0）； $t_{\mathrm{load}}$ = 加载权重到 HBM； $t_{\mathrm{warm}}$ = 预热（torch.compile / CUDA graph 捕获 / 首批 kernel）。加载段由权重字节与带宽定：

$$
t_{\mathrm{load}} = \frac{W}{\mathrm{BW}_{\mathrm{load}}} \qquad (6)
$$

**符号**： $W$ = 权重字节； $`\mathrm{BW}_{\mathrm{load}}`$ = 加载有效带宽（NVMe/网络/P2P 视路径）。

**教学构造代入**（声明：教学值，非实测；NVMe 3 GB/s、镜像已缓存）：8B bf16 权重 $W=16$ GB → $t_{\mathrm{load}}=16/3\approx 5.3$ s， $t_{\mathrm{cold}}=2+0+5.3+20\approx 27$ s；70B bf16 $W=140$ GB → $t_{\mathrm{load}}=140/3\approx 46.7$ s， $t_{\mathrm{cold}}=2+0+46.7+30\approx 79$ s。**大头是加载与预热**，调度与拉镜像（缓存后）是小头。这与 §5 break-even 用的 $t_{\mathrm{cold}}=60$ s 通用值同量级（60 s 是介于 8B/70B 的教学占位）。

**官方披露数字**（引官方/厂商披露，非本书新跑 benchmark；**各数只在自身测量条件下有效，不跨表横比**）：

| 来源 | 场景 | 数字 | 等级/测量条件 |
| --- | --- | --- | --- |
| KServe LocalModelCache | 节点 NVMe 预拉 | 15-20 min → ~1 min | [C] 文档声明，**无 methodology** |
| Dynamo fast-loading | 554 GiB/TP16，runai_streamer + Lustre striping | ~76 min → ~5 min（~14×） | [C] 官方实测 |
| llm-d GKE Pod Snapshot | Qwen3-32B/H100，vLLM v0.26.0 | 4m37s（277.4 s）→ 18.0 s（15.4×） | [C] 官方 guide，「one data point, not a specification」 |
| llm-d ModelExpress P2P | Llama-3.3-70B TP2，CoreWeave H200+IB，70.6 GB/worker | HBM→HBM 2.7 s @ ~210 Gbps | **[B]** 环境特定，明示「not official NVIDIA benchmark」 |
| llm-d SLO-aware warmup | decode torch-compile cache + startupProbe | ~2m15s → ~100 s | [C] 官方 guide |

**为什么不能横比**：五行硬件（H100/H200）、模型（32B/70B/554GiB）、并行度（TP1/TP2/TP16）、存储路径（NVMe/Lustre/P2P HBM）各不同——15.4× 与 14× 不是「谁更快」，是不同测量条件下各自的压缩比。厂商自报数字（尤其 ModelExpress 的 CoreWeave 观测）标 [B] 环境特定，不作官方规格。

**Pod Snapshot 的逐阶段分解**（llm-d benchmark@v1.0.0，[C]，Qwen3-32B/H100）：冷启动 277.4 s（4m37s）= container+import 75.1 + download+load 129.8（61.03 GiB）+ engine init 72.4 **三段**（和 277.3 s）；image pull 4.0 s 是计时窗口前的独立段（不计入 277.4 s，四段实和 281.3 s）；快照制作另含 sleep 17.4 + checkpoint+upload 33.2（65.73 GiB）的一次性开销；restore 仅 18.0 s（14.0 + 4.0）。**大头是 download+load（129.8 s）与 engine init（72.4 s）**——快照路线把这两段预先做完存成快照，restore 时跳过，所以 15.4×（= 277.4/18.0）。这印证式 (5) 的分解：优化冷启动要攻 $t_{\mathrm{load}}$ 与 $t_{\mathrm{warm}}$，不是调度。

**加载带宽的路径差**（式 (6) 的 $`\mathrm{BW}_{\mathrm{load}}`$ 取哪条路）。同一份 70.6 GB 权重（Llama-3.3-70B TP2 每 worker），不同加载路径的有效带宽差一个量级（llm-d ModelExpress guide，CoreWeave H200+IB，**[B] 环境特定观测，明示「not official NVIDIA benchmark」，非官方规格**）：

| 加载路径 | 时间 | 有效带宽 | 测量条件 |
| --- | --- | --- | --- |
| P2P HBM→HBM（ModelExpress） | 2.7 s | ~26 GB/s（~210 Gbps） | 从已加载的 seed pod 直拉 HBM |
| fastsafetensors ← NFS | 11.6 s | ~6.1 GB/s | 无 GDS |
| default loader ← NFS | 22.6 s | ~3.1 GB/s | 默认加载器 |

读数：P2P HBM 直传比 NFS 默认快约 8×（22.6/2.7），因为它把「存储读 + H2D」换成「HBM→HBM 网络直传」，绕开存储与 PCIe 瓶颈。**但这组数字只在 CoreWeave H200+IB 条件下有效**——换硬件/网络/模型即变，不与 §6 表的 Dynamo/Lustre 数字横比。式 (6) 的教学值 3 GB/s 是保守 NVMe 设定，与表中 default NFS 同量级；P2P 的 26 GB/s 是优化上界。冷启动优化的杠杆因此在「换加载路径」（提 $`\mathrm{BW}_{\mathrm{load}}`$）与「预拉/快照」（把 $t_{\mathrm{load}}$ 移出关键路径）两条。

**机制清单**（各路径怎么压哪段）：LocalModelCache（节点 NVMe 预拉，压 $t_{\mathrm{load}}$）/ KernelCache（compile artifact OCI，压 $t_{\mathrm{warm}}$）/ Modelcar（OCI IfNotPresent，压 $t_{\mathrm{image}}$）/ ModelExpress P2P（seed HF download + receiver HBM pull，压 $t_{\mathrm{load}}$）/ GKE Pod Snapshot（gVisor checkpoint/restore + sleep/wake，跳过 load+init）/ runai_streamer + Lustre striping（提 $`\mathrm{BW}_{\mathrm{load}}`$）/ fastsafetensors。存储编排路径见 5.1 §7；多模型共享基座/LoRA 热加载见 5.4。

## 7. LWS 多机推理编排

一个副本横跨多节点时，HPA 伸缩的单位不再是 pod，而是 **pod group**。LeaderWorkerSet（LWS，`leaderworkerset.x-k8s.io/v1`，[Kubernetes SIGs, lws-repo](../references.md)，教学参照，v1.0.0）把一组 pod 当作一个 replication unit（[C]，lws.sigs.k8s.io）：

- **两层 StatefulSet 组合**：leader StatefulSet（replicas = 副本数 $R$）+ 每 leader 一个 worker StatefulSet（replicas = size−1，startOrdinal=1）；
- **gang 调度** + exclusive topology placement（组内 pod 拓扑约束，2.3 已讲）；
- **all-or-nothing restart**（RecreateGroupOnPodRestart/None/RecreateGroupAfterStart）；
- **scale 子资源**（HPA 调 LWS 的 replicas，即 group 数）；
- **稳定身份**：headless service per replica + env `LWS_LEADER_ADDRESS`/`LWS_GROUP_SIZE`/`LWS_WORKER_INDEX`。

**多机推理的伸缩单位**。设 70B TP16、每节点 8 GPU → 一个副本 = 2 节点 = size 2（1 leader + 1 worker）。replicas=3 → 6 pod / 48 GPU。HPA 经 scale 子资源调的是 **replicas（group 数）**，不是 pod 数——扩一个副本就建一整个 LWS group（gang 原子准入，2.1 已讲），不会出现「半个 TP 组」。**这是多机推理与单节点 autoscaling 的本质差异**：单节点 HPA 调 pod 数，多机 HPA 调 group 数，gang 保证组完整。

gang 对多机推理是硬约束，因为 TP 组是一个通信域——16 张卡做 TP16，缺任何一张都无法跑 all-reduce（通信域须全员参与，gpu 8.x 已讲）。若逐 pod 调度，可能出现「半个 TP 组」占着卡却不可用，既浪费资源又服务不了请求（与 2.1 gang 死锁构造同源）。LWS 的 gang 调度 + all-or-nothing restart 保证「要么整组就绪、要么整组不占」，扩容时整组原子准入、故障时整组重建而非补单 pod。这也是 LWS 用两层 StatefulSet（稳定身份 + 有序编排）而非 Deployment（无身份随机 pod）的原因——TP 组需要 leader 地址稳定、worker 序号确定，env `LWS_LEADER_ADDRESS`/`LWS_WORKER_INDEX` 正是引擎建通信域的接线。

**DisaggregatedSet 与 RoleScaler**（PD 分离用，5.3 详展）：DisaggregatedSet（`disaggregatedset.x-k8s.io/v1`，KEP-766）**LWS v0.11.1 引入**（需 controller `enableDisaggregatedSet=true`；v1.0.0 是 LWS 的 GA 版，非 DisaggregatedSet 引入版），把多个 role（prefill/decode）各映射一个子 LWS，ratio-preserving lockstep rollout；**DisaggregatedSetRoleScaler**（KEP-849）给 per-role 一个 `/scale` 子资源，HPA/KEDA 可独立伸缩每个 role。分工：**同构多机用 LWS、异构 PD 用 DisaggregatedSet**。llm-d 的 PD 分离正建在 DisaggregatedSet 上（5.3）。

## 8. PDB 与优雅终止

缩容/驱逐时怎么不丢在途请求？两道平台机制：PodDisruptionBudget（PDB）约束自愿中断，优雅终止给请求收尾时间。

**PDB**（`policy/v1`）设 `minAvailable` 或 `maxUnavailable`，**eviction API 尊重 PDB**——节点 drain（自愿中断）时，若驱逐会跌破 minAvailable 则被拒。但 PDB 是 **best-effort、可违反**（[Kubernetes, k8s-priority-preemption](../references.md)，[C]），且**只约束 voluntary disruption**（eviction），不覆盖 involuntary（节点硬件故障）。

> **坑**：以为 PDB 能挡住 HPA scale-down。触发条件：给 serving Deployment 配 PDB 期望保住最小副本；现象：HPA scale-down 直接改 replicas、rolling update 走 maxUnavailable，**都不经 eviction API，PDB 不挡**。规避：PDB 只保护 drain/eviction 路径；要保在线最小副本须用 HPA minReplicas（§4）或冗余 quota（8.5 已讲），不是 PDB。

**优雅终止**：pod 被删时，kubelet 发 SIGTERM、等 `terminationGracePeriodSeconds`（默认 30 s）后 SIGKILL；`preStop` hook 可在 SIGTERM 前执行。serving 的 drain 编排：readiness 摘除（endpoint 不再接新请求）→ 等在途请求完成 → 退出。这与 inference 8.5 的 grace period（1 min 转发剩余 KV，式 (6)）是同一目标的两层实现——8.5 是引擎层「把长尾请求迁走」，K8S 是平台层「给 pod 收尾时间」。

**drain 时间线**（教学构造，展示各段时序）：

```text
t=0     删除 pod / HPA scale-down 触发（以下两路并行）
        ├── readiness 置 False → EndpointSlice 摘除（开始异步传播）
        └── preStop hook：sleep 5 s（等 endpoint 传播完成，避免竞态接新请求）
t≈0+    endpoint 传播到位 → 网关不再派新请求（与 preStop 并行，非 sleep 之后）
t=5     preStop 结束 → SIGTERM → 在途请求继续 decode（长尾）
        │  引擎层 grace：剩余 KV 一次性转发健康实例（8.5 式 (6)，ms 级）
t≈5+    在途清空 / 迁走 → 进程退出
        │  若 terminationGracePeriodSeconds=60 内未退出 → SIGKILL 强杀
t=60    强杀上限（丢未迁走的在途）
```

关键竞态：readiness 摘除与 endpoint 传播有延迟，若 preStop 不 sleep 等待，pod 可能在 endpoint 还没摘干净时仍接到新请求、随即被杀——所以 preStop sleep（或等 endpoint 确认）是 drain 编排的必要段，不是可选优化。terminationGracePeriodSeconds 须 ≥ 最长在途请求收尾时间 + 迁移时间，否则 SIGKILL 丢请求。LLM 长输出请求（数千 token × TPOT）收尾可达数十秒，默认 30 s 往往不够，须按 workload 调大。

**各平台 scale-down 语义对照**：

| 平台 | scale-down 处置 | 在途请求 |
| --- | --- | --- |
| Dynamo planner | worker 终止**不等** in-flight（min_endpoint 兜底，§9） | 靠请求迁移（--migration-limit） |
| AIBrix StormService | drain-before-delete（draining 标签 + timeout） | drain 完再删 |
| KServe llmisvc | force-stop（stop=true）缩 0 释放 GPU | 保留资源供 rollback |
| DeepInfer（8.5 已讲） | grace 1 min 一次性转发剩余 KV | ms 级迁移 |

**两个时间尺度对照**：8.5 的 grace 迁移暴露 downtime 是 ms 级（ $t_{\mathrm{fwd}}$，8.5 式 (6)），K8S terminationGracePeriodSeconds 是 s 级上限——平台给足窗口，引擎在窗口内做 ms 级迁移，两者不矛盾。Dynamo「不等 in-flight」是反例：它靠请求迁移而非 grace 等待保 SLO（与 8.5 命题 5「冗余 + rerouting 而非缩短重启」同一思路），min_endpoint 保证有健康落点。

## 9. Dynamo planner 的 K8S 落地

Dynamo planner 在 K8S 上跑，靠的是 inference 8.4 §4.3 讲过的双模结构：planner 是 SLA-driven autoscaling controller，**双模**——throughput-based（traffic prediction + engine perf model → 副本下界保 TTFT/ITL SLA）+ load-based（ForwardPassMetrics FPM event plane reactive，在线回归修正）。双模结构前面已推导，本章不重推；这里讲它的 K8S 落地（PlannerConfig 字段 + operator reconcile + scale-down 限制）。

**PlannerConfig 关键字段**（[NVIDIA, dynamo-docs](../references.md)，[C]，dynamo-planner 页，v1.7.0）：

| 字段 | 取值/默认 | 语义 |
| --- | --- | --- |
| `optimization_target` | throughput / latency / load / sla | 优化目标 |
| `ttft_ms` / `itl_ms` | 500 / 50 | SLA 目标（TTFT / inter-token latency） |
| `max_gpu_budget` | 8 | GPU 预算上限 |
| `min_endpoint` | 1 | 最小端点数（scale-down 兜底） |
| throughput interval | 180 s | 预测下界周期 |
| load interval | 5 s | FPM reactive 周期 |
| `load_predictor` | arima / prophet / kalman / constant | 负载预测器 |
| advisory mode | — | 只建议不执行 |
| connector | KubernetesConnector / VirtualConnector | K8S vs 虚拟 |

**reconcile 链路**：planner 更新 desired worker counts → **operator reconcile** → DynamoGraphDeployment（DGD，`nvidia.com/v1beta1`，5.3 详展）调副本。throughput 模 180 s 算预测下界、load 模 5 s 反应式修正——两周期叠加正是 8.4 §4.3「throughput 设下界、load 实时调整」的 K8S 实现。

**两周期为什么不同**：throughput 模靠流量预测 + 引擎性能模型算「保 SLA 至少要几副本」，预测与建模慢、180 s 一次足够（流量趋势不会秒级突变）；load 模靠 FPM 事件流在线回归实测延迟，反应式、5 s 一次追突发。慢模设下界防「预测低估导致容量不足」，快模做修正防「实测延迟撞 SLO」——两者是「前馈 + 反馈」的组合，单一周期无法同时兼顾趋势与突发。这与 §4 llm-d SLO-aware 的 recording rule 15 s + hysteresis 是同一设计思想的不同实现。

**advisory vs enforced**：advisory mode 下 planner 只输出建议副本数、不真正 reconcile（供人工审核或仿真验证），enforced 才下发 operator。`max_gpu_budget=8` 是硬上限（planner 建议再高也不超预算，接 2.2 配额准入），`min_endpoint=1` 是硬下限（scale-down 兜底，§8）。`load_predictor` 四选（arima/prophet/kalman/constant）决定 throughput 模的预测器——constant 即不预测（退化为纯反应式），arima/prophet/kalman 是时序预测模型，预测误差直接进副本下界（8.5 §3「SLO 信号路线依赖性能模型/预测，模型误差进决策」在 planner 上的落地）。

**scale-down 限制**（接 §8）：planner scale-down 时 **worker 终止不等 in-flight 请求**，靠 `min_endpoint`/`prefill_min_endpoint`/`decode_min_endpoint` 兜底保证最小健康端点。这是 §8 表里 Dynamo「不等 in-flight」的配置来源——它把 SLO 保护交给请求迁移（--migration-limit）+ 冗余落点，而非 grace 等待。`max_gpu_budget=8` 与 `min_endpoint=1` 框定了伸缩的上下界（8.5 rate-limit 上下界在 planner 上的落地）。

**边界**：PrefillRouter 编排流程 / KV-aware 成本模型（8.4 §4.2 式 (1)）/ NIXL 传输语义（8.3/gpu）前面已讲，本章不重推；DGD 三平面（discovery/request/event）与多节点 Grove+KAI 或 LWS+Volcano 前置在 5.3。本章只讲 planner 的 K8S 配置面与 reconcile/scale-down 语义。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| KServe 双轨 CRD 与部署模式 | 5.1 |
| PD 分离的四种 K8S 部署形态 | 5.3 |
| 多模型共享基座与 LoRA 编排 | 5.4 |
| 潮汐调度与 fleet 容量成本 | 7.3 / 8.3 |
| 触发计算、SLO 伸缩与冗余 quota | inference 8.5 |
| 成本与时价 | inference 9.1 |
| planner 双模结构 | inference 8.4 §4.3 |

## 总结

本章的心智模型是一条接线：引擎指标 → Prometheus → autoscaler → 副本数。每一段都有自己的窗与阈值，所以伸缩响应是分钟级；冗余 quota 必须先行，因为信号到达时流量往往已经撞了 SLO。KEDA 把「到零」与「副本数」拆成两个 phase，activation 优先于 scaling——这是「设了 threshold 却缩到零」这类事故的根源。

第二条主线是冷启动的成本侧：式 (2) 的盈亏平衡间隙把「要不要缩到零」变成可算的判据，SLO 罚重时它主导整个间隙；冷启动时间的大头在加载与预热，官方数字各自只在自身测量条件下有效。多机伸缩的单位是 group 不是 pod，PDB 只挡 eviction 不挡 scale-down，planner 用慢模设下界、快模做修正。

下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 触发计算只翻译不重推 | 8.5 式 (1)-(7)/命题 2/4 只翻译 + 接线； $u\to u_{\mathrm{quota}}$ | §2 表；inference 8.5 已讲 |
| HPA 比例映射 + tolerance 死区 | $n_{\mathrm{desired}}=\lceil n_{\mathrm{current}}\times m_{\mathrm{current}}/m_{\mathrm{target}}\rceil$；默认 tolerance 0.1；多指标取最大 | 式 (1)；§3 |
| serving 指标接线两路径 | resource→metrics-server；custom/external→Prometheus（HPA+adapter 或 KEDA 直查） | §3 表 |
| KEDA 0↔1 / HPA 1↔N | activation（IsActive）管 0↔1、scaling（生成 HPA）管 1↔N；activation 优先；CPU/mem 不能单独到零 | §4；keda-docs 逐字 |
| HPA scale-to-zero 版本漂移 | v1.37 HPAScaleToZero beta 默认开，object/external 可到零、resource 不可 | §4 版本注 |
| break-even 由 SLO 罚主导 | $I^{\ast}=t_{\mathrm{cold}}+P/(u_P n)$； $P=0$→60 s、 $P=1$→1860 s（96.8% 是罚） | 式 (2)；命题 1；练习 3 |
| 频率形式等价 per-cycle | $\Delta=f u_P n(\bar{I}-I^{\ast})$； $\Delta>0$ 当且仅当 $\bar{I}>I^{\ast}$ | 式 (3)；练习 3 |
| 冷启动频率非单调 | $f=3600\lambda e^{-\lambda t_{\mathrm{grace}}}$，峰在 $\lambda=1/t_{\mathrm{grace}}$ | 式 (4)；命题 2 |
| 冷启动四段分解 | $t_{\mathrm{cold}}=t_{\mathrm{sched}}+t_{\mathrm{image}}+t_{\mathrm{load}}+t_{\mathrm{warm}}$；8B≈27 s/70B≈79 s（教学）；大头 load+warm | 式 (5)(6)；§6 |
| 官方数字不跨表横比 | LocalModelCache 15-20min→1min / Dynamo 76→5min / Pod Snapshot 15.4× / ModelExpress 2.7 s [B]；各自身测量条件 | §6 表 |
| 多机伸缩单位是 group | LWS scale 子资源调 replicas（group 数），gang 保组完整；PD 用 DisaggregatedSet+RoleScaler | §7 |
| PDB 只挡 eviction | 不挡 HPA scale-down/rolling update；保最小副本用 minReplicas/冗余 quota | §8 坑注 |
| planner K8S 落地 | PlannerConfig（ttft 500/itl 50/budget 8/min_endpoint 1）→ operator reconcile DGD；scale-down 不等 in-flight | §9；8.4 §4.3 已讲 |

## 练习

1.（计算 · [10]）break-even 代入（式 (2)）。 $u_P=2$ USD/GPU-hour、 $n=1$、 $t_{\mathrm{cold}}=60$ s。(a) $P=0$ 时 $I^{\ast}$；(b) $P=0.01$ USD 时 $I^{\ast}$；(c) $P=1$ USD 时 $I^{\ast}$，并算 SLO 罚项占比。先预测 (c) 哪一项主导再算。校验：(a) 60 s；(b) 78 s；(c) 1860 s（31 min），罚项 1800/1860≈96.8%（与 §5 表一致）。

2.（计算 · [20]）HPA 副本映射与 KEDA 激活判定（式 (1)、§4）。(a) 当前 4 副本、队列深度均值 30、目标 10，求 $n_{\mathrm{desired}}$；(b) 若比例 1.05，是否伸缩（tolerance 0.1）；(c) KEDA threshold 10、activationThreshold 50，指标 40 时服务在零还是非零？先预测 (c) 再答。校验：(a) $\lceil 4\times 3\rceil=12$；(b) 1.05 在死区，不伸缩；(c) 40 < 50 未激活，缩到零（activation 优先，§4 坑注）。

3.（推导 · [30]）证命题 1（break-even）与频率形式等价。(a) 由 per-cycle 成本对比（常驻 $u_P n I$ vs zero $u_P n t_{\mathrm{cold}}+P$）解出式 (2)；(b) 由长时 $H$ 成本（常驻 $u_P n H$ vs zero $u_P n(H-I_{\mathrm{tot}}+f t_{\mathrm{cold}})+fP$）推出式 (3)，并证 $\Delta=f u_P n(\bar{I}-I^{\ast})$、 $\Delta>0$ 当且仅当 $\bar{I}>I^{\ast}$；(c) 给边界反例： $P=0$ 时 $I^{\ast}=t_{\mathrm{cold}}$， $\bar{I}=t_{\mathrm{cold}}$ 时 $\Delta=0$（临界，零余量）。校验：(a) 与命题 1 一致；(b) $\bar{I}=I_{\mathrm{tot}}/f$ 代入即得；(c) $\bar{I}=I^{\ast}$ 时 $\Delta=0$（特例锚）。

4.（计算 · [30]）冷启动频率非单调与官方数字的测量条件（式 (4)、§6）。(a) $t_{\mathrm{grace}}=30$ s，算 $\lambda=0.001/0.01/0.1$ req/s 的 $f$（次/h），验证非单调；(b) 求 $f$ 的峰值位置与峰值；(c) 判断「Pod Snapshot 15.4× 比 Dynamo 14× 快」这个说法是否成立，说明理由。先预测 (a) 哪个 $\lambda$ 的 $f$ 最大再算。校验：(a) 3.49/26.67/17.92， $\lambda=0.01$ 最大（非单调）；(b) 峰 $\lambda=1/30$、 $f_{\mathrm{peak}}=120 e^{-1}\approx 44.15$/h（命题 2）；(c) 不成立——硬件/模型/并行/路径不同，不能横比（§6）。

## 参考

- [KEDA, keda-docs](../references.md)：key: keda-docs，[C] 官方规格披露·一手权威（v2.21.1，2026-11-29 核实）——ScaledObject 默认 pollingInterval 30 s/cooldownPeriod 300 s/minReplicaCount 0/maxReplicaCount 100、activation phase 0↔1（IsActive）vs scaling 1↔N（生成 HPA）、activationThreshold 严格大于/activation 优先、CPU/memory scaler 须配非 CPU/mem scaler 才能到零（逐字）、Prometheus scaler 直查无需 adapter、scalingModifiers（§3/§4）
- [Kubernetes, k8s-hpa](../references.md)：key: k8s-hpa，[C]（2026-11-29 核实）——HPA 算法 desiredReplicas=ceil[current×(current/desired)]、tolerance 0.1（v1.37 HPAConfigurableTolerance stable）、多指标取最大、scaleDown stabilization 300 s、**HPAScaleToZero v1.37 beta 默认开（object/external 可到零、resource 不可）**（§3/§4）
- [KServe, kserve-docs](../references.md)：key: kserve-docs，[C]（v0.21，2026-11-29 核实）——KEDA autoscalerClass 每组件 ScaledObject、KPA 60 s stable/6 s panic/2×、LocalModelCache 15-20min→~1min、KernelCache、Standard vs Knative（§4/§6；详 5.1）
- [llm-d, llmd-docs](../references.md)：key: llmd-docs，[C]（v1.0，2026-11-29 核实）——KEDA+EPP 推荐路径（inflight/queue/saturation/token backlog 信号）、SLO-aware 控制律（hysteresis 0.55/0.40、scale-up credit、warmup ~2m15s→~100s）、GKE Pod Snapshot Qwen3-32B/H100 4m37s→18.0s 15.4×（逐阶段分解）、ModelExpress P2P 70.6GB 2.7s [B]、WVA deprecated 转 KEDA+EPP（§4/§6）
- [Kubernetes SIGs, lws-repo](../references.md)：key: lws-repo，教学参照+官方实现（v1.0.0，2026-11-29 核实）——LWS 两层 StatefulSet/gang/exclusive topology/all-or-nothing restart/scale 子资源、DisaggregatedSet KEP-766 + RoleScaler KEP-849 /scale（§7；详 5.3）
- [NVIDIA, dynamo-docs](../references.md)：key: dynamo-docs，[C]（v1.7.0，2026-11-29 核实）——PlannerConfig optimization_target/ttft_ms 500/itl_ms 50/max_gpu_budget 8/min_endpoint 1/throughput 180 s/load 5 s/load_predictor/advisory/KubernetesConnector、scale-down 不等 in-flight（min_endpoint 兜底）、fast-loading 554GiB/TP16 ~76min→~5min（§6/§9；planner 双模见 inference 8.4 §4.3）
- [Kubernetes, k8s-priority-preemption](../references.md)：key: k8s-priority-preemption，[C]（2026-11-29 核实）——PDB best-effort 可违反、只约束 voluntary disruption（§8）
- 跨维度指引（纯文字）：inference 8.5（触发计算式 (1)-(7)/SLO 双路线命题 2/grace 式 (6)/冗余 quota 命题 4/训推共调度）、inference 9.1（成本式 (12) 与 $u_P/u_D$ 时价）、inference 8.4 §4.3（planner 双模）、inference 1.3（排队 $\rho$ 与 $W_q$）、inference 1.1（attainment）；cluster 5.1（KServe CRD/部署模式/冷启动暴露式 (1)）、5.3（PD 分离/DGD 三平面/Grove-LWS）、5.4（多模型/LoRA）、2.1（gang）、2.3（拓扑）、7.3（潮汐）、8.3（fleet 容量成本）——本章只点边界不展开
