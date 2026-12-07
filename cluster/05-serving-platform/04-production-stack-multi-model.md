# 5.4 Production-Stack 与多模型编排（Production-Stack and Multi-Model Orchestration）

> 一个集群要服务几十上百个模型 / 租户：每个都部署一份完整 base 权重，显存和成本怎么涨？共享一份 base、各挂一个 LoRA adapter 能省多少，平台怎么编排 adapter 的热加载与路由；几百 GiB 的权重从对象存储拉到 GPU HBM，加载时间由哪段带宽决定、存储编排怎么抬它。本章讲 production-stack 与 AIBrix 两个参考栈的平台侧：router / helm / LMCache 集成、KV offloading 与分布式推理、多模型 / LoRA serving 编排、模型注册与版本管理、推理服务存储编排，以及两个关键计算——多模型共享基座的显存与成本、模型加载的存储带宽 | 前置：inference 5.4 §5（LoRA serving：SGMV / 驻留容量 / prefix cache 按 adapter 分区）、inference 2.4（KV offload 分层计算）已讲过，本章不重推；cluster 5.1（KServe 双轨 CRD / 存储 provider）、5.2（冷启动 break-even 与官方数字）、5.3（PD 分离部署）、6.2（路由策略）；下游 6.3（多模型治理 / 配额） | 锚点：[production-stack, docs](../references.md)（[C] 官方规格披露·一手权威）、[production-stack, repo](../references.md)（教学参照·官方实现，vllm-stack-0.1.14）、[AIBrix, docs](../references.md)（[C]）、[AIBrix, repo](../references.md)（教学参照，v0.8.0）、[Kwon et al., 2023](../references.md)（vLLM，arXiv:2309.06180，[A]）、[Hu et al., 2024](../references.md)（MemServe，arXiv:2406.17565，[B]，学术对照）、[KServe, docs](../references.md)（[C]）、[Dynamo, docs](../references.md)（[C]，fast-model-loading）——repo@tag 与 docs 2026-11-29 一手核实

## 1. 哪些前面已算清，本章讲什么

单 GPU 上的 LoRA serving 计算（SGMV kernel 数、adapter 驻留容量、prefix cache 共享边界）在 inference 5.4 §5 已讲，本章只取结论、不重推。本章讲**集群多模型放置与编排**——几十上百个模型 / 租户在机群上怎么共享 base、adapter 怎么跨 Pod 热加载与路由、权重怎么注册 / 版本化 / 拉取 / 缓存。

| 前面已讲（不重推） | 结论一句 | 指引 |
| --- | --- | --- |
| LoRA 单位点参数与相对 FLOPs | $P_{\mathrm{site}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})$，相对 base $r(1/d_{\mathrm{in}} + 1/d_{\mathrm{out}})$ | inference 5.4 式 (2) |
| 8B r=16 单 adapter 体量 | 45.09 M 参数 / bf16 90.2 MB / base 16.1 GB 的 0.56% | inference 5.4 §5 |
| SGMV vs naive kernel 数 | SGMV $2 n_{\mathrm{site}}$ 与 $n_{\mathrm{adp}}$ 无关；naive $2 n_{\mathrm{adp}} n_{\mathrm{site}}$ | inference 5.4 式 (3)、命题 2 |
| adapter 驻留容量 | $M_{\mathrm{adapter}} = n_{\mathrm{hot}} P_{\mathrm{LoRA}} \cdot \mathrm{bytes}$； $n_{\mathrm{hot}} = 1000$ → 90.2 GB 超单卡 HBM | inference 5.4 式 (4) |
| 驻留池与 KV 池互斥 | 多留一个 adapter 就少一块 KV | inference 5.4 §5 |
| prefix cache 按 adapter 分区 | extra keys 含 lora → 不同 adapter 不共享前缀块 | inference 5.4 命题 3 |
| adapter 热加载 LRU + pin | AdapterLRUCache / pin_lora 钉住不被驱逐 | inference 5.4 §5 |
| KV offload 分层取回带宽 | 取回无计算可重叠，带宽需求 $\kappa L T / t_{\mathrm{budget}}$ | inference 2.4 式 (3) |

**本章设定**：平台版本 production-stack vllm-stack-0.1.14 / AIBrix v0.8.0 / KServe v0.21.0 / Dynamo v1.7.0（fast-model-loading），引擎 vLLM（[A]），均 2026-11-29 核实。数值沿用两套既有设定，随文说明为什么换：多模型显存与成本计算沿用 inference 5.4 的 8B dense bf16 @ H100（ $W_{\mathrm{base}} = 16.1$ GB、r=16 单 adapter $W_{\mathrm{adp}} = 90.2$ MB，便于核对 LoRA 原文）；模型加载带宽计算用 Dynamo fast-model-loading 的披露数字（554 GiB / TP16，便于核对官方实测）。其余数值为教学构造值或官方披露，逐处声明。

符号声明（本书符号约定 §4.3）： $W_{\mathrm{base}}$ = base 权重字节、 $W_{\mathrm{adp}}$ = 单 adapter 权重字节、 $P_{\mathrm{LoRA}}$ = 单 adapter 参数量、 $r$ = LoRA rank（inference 5.4 的记号，本章局部；**与 inference 9.3 的 $r$ = 跨集群广播耗时是两回事**）； $n_{\mathrm{model}}$ = 模型 / 租户数、 $n_{\mathrm{hot}}$ = GPU 驻留 adapter 数、 $n_{\mathrm{adp}}$ = 批内不同 adapter 数（inference 5.4 已讲）； $M_{\mathrm{full}}$ / $M_{\mathrm{share}}$ = 全副本 / 共享基座方案显存（本章局部）； $W$ = 待加载权重总字节、 $t_{\mathrm{load}}$ = 加载时间、 $`\mathrm{BW}_{\mathrm{eff}}`$ = 存储路径有效带宽（GB/s， $10^9$ B/s）； $c_{\mathrm{GPU}}$ = 教学 USD/GPU-hour（显式教学假设，非官方时价）； $n_{\mathrm{GPU}}$ / $n_{\mathrm{node}}$ = fleet GPU 总数 / 节点数； $u_{\mathrm{GPU}}$ = GPU 利用率； $q_{\mathrm{quota}}$ = 配额；bytes 一律用文字写出。

符号区分：GPU 利用率 $u_{\mathrm{GPU}}$ 与配额 $q_{\mathrm{quota}}$ 都带下标；时价 $u_P/u_D$ 是 inference 9.1 的记号，本章教学计算用 $c_{\mathrm{GPU}}$； $M_{\mathrm{full}}$ / $M_{\mathrm{share}}$ 表示显存，与通信模型的消息字节 $M$ 不同，存储带宽计算用 $`\mathrm{BW}_{\mathrm{eff}}`$。

LoRA 的 SGMV kernel / 驻留容量 / prefix cache 共享边界 / 热加载 LRU 在 inference 5.4 §5（本章只取结论，**不重推 kernel 数与驻留容量式**）；LoRA 模型侧形式化在 models；KV offload 引擎内部在 inference 2.4；冷启动 break-even 与端到端冷启动官方数字（LocalModelCache 15–20 min→~1 min / Dynamo 76→5 min / llm-d Pod Snapshot 4m37s→18 s / ModelExpress P2P 2.7 s）在 5.2（本章只取存储路径带宽视角，不重推 break-even）；PD 分离部署在 5.3；路由策略命中 / 负载权衡在 6.2；多模型配额 / 成本计量在 6.3。代码只到**配置级**（helm values / CRD / 路由配置片段）。数值全部为官方披露（[C] 标注）或显式教学假设，全部数值计算经独立 Python 重算（本书验证约定 §6.2）；教学配置一律标「教学用，非生产配置」。

## 2. production-stack：vLLM 的 K8S 参考栈

production-stack 的官方定位逐字：「vLLM's reference system for K8S-native cluster-wide deployment」（[production-stack, docs](../references.md)，[C]）——把 vLLM 引擎包装成集群级部署的参考系统，三件核心：router（请求路由）、helm（部署）、LMCache 集成（KV 共享 / 分层）。版本锚 vllm-stack-0.1.14（helm Chart.yaml 0.1.14，[production-stack, repo](../references.md)，教学参照）。

**router 的六种 routingLogic**（helm/values.yaml，[production-stack, repo](../references.md)，教学参照）：`roundrobin`（默认）/ `session` / `prefixaware` / `kvaware` / `disaggregated_prefill` / `disaggregated_prefill_orchestrated`。两个生产路由器的机制：

- **PrefixAwareRouter**：HashTrie 最长前缀匹配，**假设无 prefix cache eviction**；`prefixMinMatchLength` 阈值下 fallback least-inflight；chunk size 默认 128 字符。机制与命中率计算在 6.2，本章只说明它是 router 的一个 routingLogic。
- **KvawareRouter**：经 LMCache controller（pull/reply/heartbeat）查 KV 位置，HashRing 选实例；`kv_aware_threshold` 默认 2000。LoadAwareRouter 继承它。

**helm 部署**：`servingEngineSpec.modelSpec`（name / repository / tag / modelURL / replicaCount / requestCPU / Memory / GPU / pvcStorage / vllmConfig / lmcacheConfig）+ `routerSpec`。每个 modelSpec 是一个模型服务单元——多模型就是多个 modelSpec（§4 的多模型编排底座）。**operator CRD**（`production-stack.vllm.ai/v1alpha1`）：VLLMRuntime / VLLMRouter / CacheServer / **LoraAdapter**——LoraAdapter CRD 是 adapter 热加载的声明式接口（§4）。

**LMCache 集成**两条用况（[production-stack, docs](../references.md)，[C]）：sharing-kv-cache（LMCache remote KV storage，跨实例共享 KV）；disaggregated-prefill（prefill `kvRole: kv_producer` + `nixlRole: sender`，decode `kv_consumer` + `receiver`，nixlPeerPort 55555，router `routingLogic: disaggregated_prefill` + `--prefill/decode-model-labels`）——后者是 PD 分离的 production-stack 形态（5.3 的四形态对照）。**GIE 集成**示例用 agentgateway + llm-d-router EPP（kgateway 2.2 已 unsupported inference-extension，迁移注）；**KEDA autoscaling**（chart v0.1.11+）集成 kube-prometheus-stack 子 chart，Prometheus scaler 直查（伸缩接线在 5.2）。

## 3. AIBrix：KV offloading 与分布式推理

AIBrix（ByteDance，vllm-project/aibrix v0.8.0）与 production-stack 的侧重不同：后者是 vLLM 部署参考栈，前者是带控制面 CRD + 数据面 gateway plugins 的完整平台（[AIBrix, docs](../references.md)，[C]；[AIBrix, repo](../references.md)，教学参照）。与本章相关的有三块：

**KV cache offloading framework**（v0.3.0 起）：两层——L1 DRAM（默认，AIBrix Offloading Connector + optimized CUDA kernels）+ L2 distributed（InfiniStore / HPKV / Vineyard，跨引擎 KV reuse）。pluggable eviction（LRU / S3FIFO）；Connector interface（mput_mget / prefetch / rdma / gdr_put / gdr_get）；**KVCache CRD** 部署分布式 cache cluster（watcher Pod 记 Redis membership）。这是 inference 2.4 KV offload 分层计算的平台落地——引擎侧 offload 语义见 inference 2.4，本章只讲 KVCache CRD 怎么把分布式缓存集群编排出来。学术对照 MemServe（[Hu et al., 2024](../references.md)，arXiv:2406.17565，[B]，无官方 repo）：elastic memory pool 管集群 CPU DRAM + GPU HBM、global prompt tree locality-aware 路由——机制参照，非生产部署选项（inference 8.4 §7）。

**distributed inference 两路径**：RayClusterFleet / RayClusterReplicaSet（KubeRay，mirror Deployment/ReplicaSet）vs StormService（native PodSet，podGroupSize，无 KubeRay）。StormService 三层与 Replica/Pooled Mode 见 5.3 §2（Pooled Mode role 独立伸缩为设计意图，autoscaling 尚未落地 Issue #1260），本章不重复。

**gateway plugins**：数据面 Envoy Gateway + gateway plugin（ext_proc）；router 本地高频 pod metrics cache（热路径不阻塞 live query）；gateway 副本经 Redis 共享 rate-limit counter + 可选 prefix index。路由策略组（load balancing / KV-aware / fairness / SLO-aware / session-affinity / pd）与命中率计算在 6.2，本章只说明 ext_proc + Redis 共享 counter 是多模型治理（6.3 限流）的底座。**AI Engine Runtime sidecar**（mutating webhook 注入，`model.aibrix.ai/sidecar-injection: "true"`）：标准化引擎 metrics / 下载权重（HF/S3/TOS）/ LoRA load-unload / ModelClaim start-sleep-wake，**不代理推理流量**——这是 adapter 热加载与权重拉取的节点侧执行器（§4/§6）。

## 4. 多模型 / LoRA serving 编排与模型注册

一百个租户各挂一个 rank 16 的 adapter，base 要存几份？inference 5.4 的答案是一份（SGMV，GPU 只留一份 base）。本节把这个计算从单 GPU 抬到集群：adapter 怎么跨 Pod 热加载、请求怎么路由到对的 adapter、模型怎么注册与版本化。

**adapter 热加载的集群接口**。单 GPU 的热加载 LRU + pin_lora 见 inference 5.4 §5；集群侧要做的是把 adapter 生命周期变成声明式 CRD + 节点侧执行器：

- production-stack **LoraAdapter CRD**（`production-stack.vllm.ai/v1alpha1`）：声明一个 adapter，operator reconcile 到引擎。
- AIBrix **ModelAdapter CRD**（`model.aibrix.ai/v1alpha1`）+ AI Engine Runtime sidecar 的 LoRA load-unload：控制面声明 adapter，sidecar 在节点侧执行加载 / 卸载。
- 引擎侧 API 见 inference 5.4：add_lora / remove_lora / list_loras / pin_lora（钉住不被 LRU 驱逐）。

**adapter affinity 路由**。请求带 adapter 标识，路由须把它送到已驻留该 adapter 的 Pod（否则触发冷加载）。llm-d-router 的 lora-affinity-scorer 即此（6.2 已讲）；AIBrix 经 model config annotation / routing-strategy header 选模型与 adapter。**prefix cache 按 adapter 分区**（inference 5.4 命题 3）：不同 adapter 即使 prompt 逐字相同也不共享前缀块，所以命中率计算须按 adapter 分组——多模型部署的 prefix-cache 路由（6.2）须把 adapter 标识进 extra keys，否则命中率估算系统性偏高。

> **坑**：把多 LoRA 部署的 prefix cache 命中率按「prompt 相同即共享」估。触发条件：忽略 extra keys 含 lora 标识；现象：不同 adapter 的请求被算成共享前缀，命中率估高、TTFT 预算偏乐观。规避：命中率按 adapter 分组再算（inference 5.4 命题 3），路由把 adapter 标识进 cache key。

**模型路由与冷加载代价**。多模型集群的请求先按 model name 选模型服务（modelSpec / ModelClaim），再按 adapter 标识选已驻留该 adapter 的 Pod。若目标 Pod 未驻留该 adapter，触发冷加载——从主存 / 远端取 adapter 权重换入 GPU（inference 5.4 的 S-LoRA 按需取），这段延迟进 TTFT。所以 adapter affinity 路由（送已驻留 Pod）与负载均衡（送轻载 Pod）存在权衡：纯 affinity 可能把热点 adapter 的请求全压到少数 Pod，纯负载均衡又频繁冷加载。lora-affinity-scorer 把亲和作为 scoring 一项而非硬约束（6.2 已讲），正是这个取舍的平台实现。集群侧还须按 adapter 热度规划驻留集合：热 adapter 钉住（pin_lora）、冷 adapter 留主存， $n_{\mathrm{hot}}$ 上限由显存计算定（inference 5.4 式 (4)，与 KV 池互斥）。

教学配置片段（教学用，非生产配置；modelSpec 字段沿用官方 helm，LoRA 键名为示意，实际以 chart values 为准）：

```yaml
servingEngineSpec:
  modelSpec:
    - name: base-8b            # 共享 base，一份权重服务多 adapter
      modelURL: hf://meta-llama/Llama-3.1-8B
      replicaCount: 2
      requestGPU: 1
      vllmConfig:              # LoRA 开启 + 驻留上限（键名示意）
        enableLoRA: true
        maxLoRAs: 8            # n_hot，与 KV 池互斥（inference 5.4 式 (4) 已介绍）
routerSpec:
  routingLogic: prefixaware    # 多模型路由策略（6.2）
```

**模型注册与版本管理**。多模型集群须回答「哪个模型、哪个版本、权重在哪、怎么灰度」：

| 机制 | 平台 | 职责 |
| --- | --- | --- |
| modelSpec（name/repository/tag/modelURL） | production-stack | 模型服务单元声明，tag 定版本 |
| TrainedModel / InferenceGraph | KServe（5.1 已讲） | 模型注册 / ensemble 编排 |
| ModelClaim（exp，v0.8） | AIBrix | model lifecycle 与 Pod 解耦，GPU runtime pool 多模型共享，idle sleep 释显存、请求来 wake |
| ModelWarmup（exp） | AIBrix | node-pinned Job 预拉 image/artifact |
| InferenceModelRewrite（`llm-d.ai/v1alpha2`） | llm-d | model name rewrite → traffic splitting / canary |

ModelClaim 是「模型与 Pod 解耦」的关键：GPU runtime pool 常驻引擎，模型按需 sleep/wake（inference 9.3 的 sleep/wake 引擎语义），多模型共享同一组 GPU 而不必各起 Pod。版本灰度经 InferenceModelRewrite 的 model name rewrite 做流量切分（canary 机制见 5.1）。ModelMesh 已 archived（2026-04-14，历史注，5.1 已讲），不作推荐。

## 5. 多模型共享基座：显存与成本能省多少

关键推导： $n_{\mathrm{model}}$ 个模型 / 租户，全模型副本 vs 共享基座 + LoRA，显存与成本差多少？路线：先写两方案的显存表达式，再相比得节省比，最后折成 GPU 常驻数与成本——关键一步是认出共享方案把 $n_{\mathrm{model}}$ 份 base 压成一份。

**命题 1**（共享基座显存节省比）。设 $n_{\mathrm{model}}$ 个模型共享同一 base、各挂一个 adapter，全驻留情形（忽略 KV 与激活，说明见下），base 权重 $W_{\mathrm{base}}$、单 adapter 权重 $W_{\mathrm{adp}}$。全模型副本方案显存 $M_{\mathrm{full}} = n_{\mathrm{model}} W_{\mathrm{base}}$，共享基座方案 $M_{\mathrm{share}} = W_{\mathrm{base}} + n_{\mathrm{model}} W_{\mathrm{adp}}$，则

$$\frac{M_{\mathrm{share}}}{M_{\mathrm{full}}} = \frac{1}{n_{\mathrm{model}}} + \frac{W_{\mathrm{adp}}}{W_{\mathrm{base}}} \qquad (1)$$

**证明**（路线：代入两方案显存 → 逐项除，两步）。其一， $M_{\mathrm{share}} / M_{\mathrm{full}} = (W_{\mathrm{base}} + n_{\mathrm{model}} W_{\mathrm{adp}}) / (n_{\mathrm{model}} W_{\mathrm{base}})$。其二，分子逐项除分母： $W_{\mathrm{base}} / (n_{\mathrm{model}} W_{\mathrm{base}}) = 1 / n_{\mathrm{model}}$， $n_{\mathrm{model}} W_{\mathrm{adp}} / (n_{\mathrm{model}} W_{\mathrm{base}}) = W_{\mathrm{adp}} / W_{\mathrm{base}}$，相加即式 (1)。证毕。

正例（8B 设定， $W_{\mathrm{adp}} / W_{\mathrm{base}} = 0.0056$，inference 5.4 已讲）： $n_{\mathrm{model}} = 100$ 时比值 $= 0.01 + 0.0056 = 0.0156$——共享方案显存是全副本的 1.56%，**节省 98.4%**。 $n_{\mathrm{model}} = 10$ → 10.56%； $n_{\mathrm{model}} = 1000$ → 0.66%。节省随 $n_{\mathrm{model}}$ 增大趋近 $1 - W_{\mathrm{adp}}/W_{\mathrm{base}}$（adapter 体量占比是节省的天花板）。

```
多模型放置：全副本 vs 共享基座 + LoRA（n_model=100，本章统一锚点设定 8B，权重常驻开销计算）

全模型副本  M_full = n_model × W_base
  GPU0[base 16.1GB] GPU1[base 16.1GB] ...... GPU99[base 16.1GB]
  100 份 base = 1610 GB 常驻（每模型独立一份权重）

共享基座 + LoRA  M_share = W_base + n_model × W_adp
  GPU0[ base 16.1GB + 热 adapter × n_hot ]   ← 一份 base 服务全部 adapter
        │ adapter 池（主存常驻，LRU 按需换入，inference 5.4 已介绍）
        [adp0 90.2MB][adp1 90.2MB] ...... [adp99 90.2MB]
  1 份 base + 100 adapter = 25.1 GB（全驻留）= 全副本的 1.56%
  请求路由：model name → 共享 base；adapter 标识 → 已驻留 Pod（§4）
```

边界反例两条。其一，**模型不共享基座**（不同架构 / 不同 base 权重）→ 无法共享， $M_{\mathrm{share}}$ 退化为 $M_{\mathrm{full}}$，式 (1) 不适用。其二，**全模型微调**（ $W_{\mathrm{adp}} \to W_{\mathrm{base}}$）→ 比值 $\to 1/n_{\mathrm{model}} + 1$， $n_{\mathrm{model}}$ 大时趋近 1，节省消失。所以共享基座的前提是「同 base + 低秩增量」，不是任意多模型都能共享。

> **说明**：式 (1) 是**权重常驻显存计算**，忽略 KV 与激活（它们随并发 / 序列长变，inference 2.1 的容量计算）。实际部署的 GPU 数还受吞吐容量约束（按 SLO 配副本，inference 9.1），不是显存一项单独决定。本节只隔离「权重共享」这一项的节省。

**成本计算**。权重常驻 GPU 数 $\propto$ 权重显存（每 GPU 显存固定），故共享方案权重常驻 GPU 数约为全副本的 $1/n_{\mathrm{model}} + W_{\mathrm{adp}}/W_{\mathrm{base}}$。教学示例（显式教学假设 $c_{\mathrm{GPU}} = 2$ USD/GPU-hour，非官方时价；8B base 16.1 GB 占 1 张 H100 80 GB 的权重份额）： $n_{\mathrm{model}} = 100$ 全副本权重常驻需 100 GPU，共享需 1 GPU——权重常驻成本 146000 vs 1460 USD/月（按 730 小时/月）。折官方时价用 inference 9.1 的 $u_P/u_D$，本章不重推成本模型。

> **提点**：共享基座的收益在权重显存与常驻成本（一份 base 服务 $n_{\mathrm{model}}$ 个 adapter），代价在 kernel 数与调度复杂度（inference 5.4 式 (3) 的 launch 计算）+ prefix cache 按 adapter 分区（命题 3）。判断一个多 LoRA 部署贵不贵，先算式 (1) 的显存节省，再数 launch、再按 adapter 分组算命中率——三个计算各管一面。

集群放置要落地：式 (1) 的节省须靠把 adapter 路由到已驻留它的 Pod（§4 adapter affinity）、把热 adapter 钉住（pin_lora）、把冷 adapter 常驻主存按需取（S-LoRA，inference 5.4）。 $n_{\mathrm{hot}} = 1000$ → 90.2 GB 超单卡 HBM（inference 5.4 式 (4)），所以大 $n_{\mathrm{model}}$ 必然主存常驻 + LRU 换入，集群侧经 ModelClaim sleep/wake 与 sidecar load-unload 编排（§4）。

## 6. 推理服务存储编排：加载带宽由哪段决定

关键推导：几百 GiB 权重从对象存储拉到 GPU HBM，加载时间由哪段带宽决定？路线：把加载写成 $`t_{\mathrm{load}} = W / \mathrm{BW}_{\mathrm{eff}}`$，认 $`\mathrm{BW}_{\mathrm{eff}}`$ 是存储路径各跳的瓶颈，再用官方披露反推有效带宽、看存储编排怎么抬它。

权重加载时间的基本式（ $W$ = 权重总字节，$`\mathrm{BW}_{\mathrm{eff}}`$ = 存储→HBM 路径有效带宽）：

$$t_{\mathrm{load}} = \frac{W}{\mathrm{BW}_{\mathrm{eff}}} \qquad (2)$$

$`\mathrm{BW}_{\mathrm{eff}}`$ 取存储路径各跳（对象存储读 / 网络 / 节点缓存 / H2D）的瓶颈——串行路径稳态取慢段（gpu 9.2 式 (1) 的 min 结构 / roofline，不重推）。存储编排的全部设计就是抬这个瓶颈：把「对象存储单流慢读」换成「节点本地 NVMe 缓存 / 并行文件系统 striping / P2P 直传」。

**官方披露反推**（Dynamo fast-model-loading，554 GiB / TP16，[Dynamo, docs](../references.md)，[C]）：default loader 约 76 min，runai_streamer + Lustre striping 约 5 min。代入式 (2) 反推有效带宽（ $W = 554 \times 2^{30} = 5.949 \times 10^{11}$ B）：

| 路径 | $t_{\mathrm{load}}$ | $`\mathrm{BW}_{\mathrm{eff}} = W / t_{\mathrm{load}}`$ |
| --- | --- | --- |
| default loader | ~76 min（4560 s） | ~130 MB/s |
| runai_streamer + Lustre striping | ~5 min（300 s） | ~2.0 GB/s |

提升约 14×（官方披露逐字「~76 min to ~5 min (~14×)」，精确 4575 s→318 s = 14.4×；表按 ~76/~5 min 整数分钟反推， $76 / 5 = 15.2$ 是整数除法派生比、非披露倍数）。default 反推 ~130 MB/s 与官方披露 default loader ~124 MB/s 同量级；fast ~5 min 对应 ~2.0 GB/s，与披露 stripe1 读 ~2.0 GB/s 同量级。机制：striping 把单 OST 读分散到多 OST（Lustre stripe_count=-1），streamer 并行拉取，I/O 块大小也是旋钮（披露 dd 读：128 KiB ~228 MB/s / 1 MiB ~854 MB/s / 16 MiB ~1.6 GB/s；stripe1 ~2.0 vs stripe4 ~6.4 GB/s）——块越大、stripe 越多，有效带宽越高。

**存储编排机制清单**（[KServe, docs](../references.md)，[C]；[Dynamo, docs](../references.md)，[C]）：

| 机制 | 平台 | 抬带宽的方式 |
| --- | --- | --- |
| LocalModelCache / LocalModelNamespaceCache | KServe | node 级 NVMe local PV 预拉，download job 预热（15–20 min→~1 min，端到端计算在 5.2） |
| Modelcar（OCI provider） | KServe | 模型作 OCI image，特定 tag（非 latest）→ IfNotPresent 用 node 本地缓存 |
| KernelCache | KServe | torch.compile / CUDA graph artifact 作 immutable OCI，免重复编译 |
| runai_streamer + Lustre striping | Dynamo | 并行拉取 + 多 OST 分散读（§6 反推 ~14×） |
| ModelExpress P2P | llm-d | seed HF download + receiver HBM pull，HBM→HBM 直传（端到端数字在 5.2） |
| ModelWarmup | AIBrix | node-pinned Job 预拉 image/artifact |

这些机制的共同结构：把权重从「远端慢存储」提前搬到「近端快存储」（node NVMe / 邻居 HBM），加载时走快路径。LocalModelCache 的 node NVMe 预拉与 Modelcar 的 IfNotPresent 是「缓存命中」路线，runai_streamer + striping 是「抬远端读带宽」路线，P2P 是「绕过存储走 HBM 直传」路线——三条路线抬的都是式 (2) 的 $`\mathrm{BW}_{\mathrm{eff}}`$。

**缓存容量规划与路线选型**。node NVMe 容量有限，装不下全部模型权重，须按模型热度选缓存集合：热模型常驻 node 缓存（命中走快路径），冷模型按需从远端拉（走 striping 抬带宽）。所以缓存命中率与加载带宽是同一件事的两面——命中率高则多数加载走本地 NVMe（$`\mathrm{BW}_{\mathrm{eff}}`$ 高），命中率低则多数走远端（须 striping / streamer 抬带宽）。路线选型按场景：模型集合小且热 → 本地缓存（LocalModelCache / Modelcar）；单模型超大（几百 GiB）→ striping + streamer 抬远端读；邻居 Pod 已有副本 → P2P HBM 直传绕过存储。多模型集群通常三者并用：共享 base 走本地缓存（一份权重多 adapter 复用，§5），大模型增量走 striping，弹性扩容走 P2P。

> **说明**：本节是**存储路径带宽计算**（加载这一段的有效带宽），不是端到端冷启动计算。冷启动还含调度 / 拉镜像 / 引擎初始化 / 预热（分解与 break-even 在 5.2）；本节只隔离「权重加载」一段，反推其有效带宽。披露的端到端数字（76→5 min 等）在 5.2 作冷启动计算引用，本节取同一来源的带宽视角，两章不重推。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| KServe 双轨 CRD 与存储 provider | 5.1 |
| 冷启动分解与盈亏平衡 | 5.2 |
| PD 分离的四种 K8S 部署形态 | 5.3 |
| 路由策略与命中率 | 6.2 |
| 多模型治理与配额 | 6.3 |
| LoRA SGMV / 驻留容量 / prefix cache 分区 | inference 5.4 §5 |
| KV offload 分层计算 | inference 2.4 |
| 容量成本与时价 | inference 9.1 |

## 总结

本章的心智模型是「一份 base、多个 adapter、三条加载路线」。共享基座把上百份权重压成一份，显存比按式 (1) 算，100 个租户时只剩 1.56%；但前提是同 base + 低秩增量，且 prefix cache 按 adapter 分区、命中率要分组算。集群侧靠 LoraAdapter/ModelAdapter CRD 与 sidecar 把热加载变成声明式，靠 affinity 路由把请求送到已驻留的 Pod。

加载侧的杠杆只有一个：抬存储路径的瓶颈带宽。缓存命中、striping + streamer、P2P HBM 直传三条路线抬的都是式 (2) 的分母；官方 554 GiB 从 ~76 min 到 ~5 min 的 ~14× 就是这条分母被抬起来的实测样子。

下表汇总本章论断与数值，供查阅。

| 论断 | 依据 | 回指 |
| --- | --- | --- |
| production-stack = vLLM K8S 参考栈：router（6 routingLogic）/ helm（modelSpec）/ LMCache；operator CRD 含 LoraAdapter | §2 | §2 |
| PrefixAwareRouter HashTrie 假设无 eviction；KvawareRouter 经 LMCache controller 查 KV | §2 | §2、6.2 |
| AIBrix KV offloading L1 DRAM + L2 distributed（InfiniStore/HPKV/Vineyard）+ KVCache CRD | §3 | §3、inference 2.4 已讲 |
| AIBrix distributed inference 两路径：KubeRay RayClusterFleet vs native StormService | §3 | §3、5.3 已讲 |
| adapter 热加载集群接口：LoraAdapter / ModelAdapter CRD + sidecar load-unload + 引擎 add_lora/pin_lora | §4 | §4、inference 5.4 已讲 |
| adapter affinity 路由 + prefix cache 按 adapter 分区（extra keys 含 lora） | §4 | §4、inference 5.4 命题 3 |
| 模型注册版本：modelSpec / TrainedModel / ModelClaim（sleep/wake）/ InferenceModelRewrite（canary）；ModelMesh archived | §4 表 | §4、5.1 已讲 |
| 共享基座显存比 $M_{\mathrm{share}}/M_{\mathrm{full}} = 1/n_{\mathrm{model}} + W_{\mathrm{adp}}/W_{\mathrm{base}}$； $n_{\mathrm{model}}=100$ → 1.56%（节省 98.4%） | 命题 1、式 (1) | §5、练习 1/2 |
| 共享前提 = 同 base + 低秩增量；不同基座 / 全模型微调节省消失 | 命题 1 边界反例 | §5 |
| 权重常驻 GPU 数 ∝ 显存；教学 $c_{\mathrm{GPU}}=2$ 示例 100→1 GPU（146000→1460 USD/月） | §5 成本计算 | §5、练习 3 |
| $`t_{\mathrm{load}} = W / \mathrm{BW}_{\mathrm{eff}}`$，$`\mathrm{BW}_{\mathrm{eff}}`$ = 存储路径瓶颈；554 GiB 76→5 min 反推 130 MB/s→2.0 GB/s（官方 ~14×，精确 14.4×） | 式 (2)、§6 表 | §6、练习 4 |
| 存储编排三路线：缓存命中（LocalModelCache/Modelcar）/ 抬远端带宽（streamer+striping）/ P2P HBM 直传 | §6 表 | §6 |

## 练习

1.（计算 · [10]）共享基座显存比代入（命题 1，式 (1)，8B 设定 $W_{\mathrm{adp}}/W_{\mathrm{base}} = 0.0056$）：(a) $n_{\mathrm{model}} = 100$ 求比值与节省百分比；(b) $n_{\mathrm{model}} = 10$ 与 $1000$ 各求比值；(c) 求 $n_{\mathrm{model}} \to \infty$ 的节省天花板。校验：(a) 0.0156、98.4%；(b) 0.1056、0.0066；(c) 节省天花板 99.44%（ $1 - 0.0056$ ），与 §5 一致。

2.（推导 · [20]）命题 1 证明闭环 + 边界：(a) 补全代入 → 逐项除两步；(b) 给「不同基座」反例说明式 (1) 何时不适用；(c) 给「全模型微调 $W_{\mathrm{adp}} \to W_{\mathrm{base}}$」反例求比值极限；(d) 说明为什么式 (1) 是权重常驻计算而非吞吐容量计算。校验：(a) 与式 (1) 逐字一致；(c) 比值 $\to 1/n_{\mathrm{model}} + 1$， $n_{\mathrm{model}}$ 大时 $\to 1$；(d) 忽略 KV/激活，吞吐须按 SLO 配副本（inference 9.1）。

3.（计算 · [20]）成本与驻留容量（§5，教学 $c_{\mathrm{GPU}} = 2$ USD/GPU-hour、730 h/月）：(a) $n_{\mathrm{model}} = 100$ 全副本 vs 共享的权重常驻 GPU 数与月成本；(b) 用 inference 5.4 式 (4) 求 $n_{\mathrm{hot}} = 100$ 与 $1000$ 的 adapter 驻留显存；(c) 判断 $n_{\mathrm{hot}} = 1000$ 能否全驻留单卡 H100 80 GB。先预测 (c) 再算。校验：(a) 100 vs 1 GPU、146000 vs 1460 USD/月；(b) 9.02 GB、90.2 GB；(c) 90.2 > 80 不能，须主存常驻 + LRU（inference 5.4）。

4.（计算 · [30]）模型加载带宽计算（式 (2)，Dynamo 披露 554 GiB）：(a) 求 $W$ 字节（按 $2^{30}$ B/GiB）；(b) default ~76 min 与 fast ~5 min 各反推 $`\mathrm{BW}_{\mathrm{eff}}`$；(c) 求官方披露提升倍数（注意整数除法 $76/5$ 与披露倍数的区别）；(d) 若 stripe4 读 ~6.4 GB/s，估加载时间并说明为什么实际 fast 路径是 ~5 min 而非更快。校验：(a) $5.949 \times 10^{11}$ B；(b) ~130 MB/s、~2.0 GB/s；(c) 官方 ~14×（精确 4575/318 = 14.4×； $76/5 = 15.2$ 为整数除法派生比、非披露倍数）；(d) ~1.5 min，实际 ~5 min 含 striping 之外的开销（streamer 并行度 / 网络 / H2D），与 §6 表一致。

## 参考

- [production-stack, docs](../references.md)：[C]（key: production-stack-docs，官方规格披露·一手权威，2026-11-29）——「vLLM's reference system for K8S-native cluster-wide deployment」；helm servingEngineSpec.modelSpec + routerSpec；routingLogic 六值；LMCache sharing-kv-cache + disaggregated-prefill（kvRole producer/consumer + nixlPeerPort 55555）；GIE 集成 agentgateway + llm-d-router EPP（kgateway 2.2 unsupported 迁移注）；KEDA chart v0.1.11+
- [production-stack, repo](../references.md)：教学参照·官方实现（key: production-stack-repo，vllm-stack-0.1.14，2026-11-29）——helm Chart.yaml 0.1.14；operator CRD production-stack.vllm.ai/v1alpha1 VLLMRuntime/VLLMRouter/CacheServer/LoraAdapter；PrefixAwareRouter HashTrie（假设无 eviction，chunk 128 字符）；KvawareRouter 经 LMCache controller HashRing（kv_aware_threshold 2000）
- [AIBrix, docs](../references.md)：[C]（key: aibrix-docs，官方规格披露·一手权威，2026-11-29）——KV offloading L1 DRAM + L2 distributed（InfiniStore/HPKV/Vineyard）+ KVCache CRD + Connector interface；distributed inference KubeRay RayClusterFleet vs native StormService；gateway plugin ext_proc + Redis 共享 rate-limit counter；AI Engine Runtime sidecar（metrics/下载权重/LoRA load-unload，不代理流量）；ModelClaim/ModelWarmup
- [AIBrix, repo](../references.md)：教学参照·官方实现（key: aibrix-repo，v0.8.0，2026-11-29）——model.aibrix.ai（ModelAdapter/ModelClaim/ModelWarmup）v1alpha1；orchestration.aibrix.ai（StormService/RoleSet/PodSet/KVCache）；ModelClaim idle sleep 释显存请求 wake（exp）
- [Kwon et al., 2023](../references.md)：vLLM，arXiv:2309.06180，[A]（key: vllm）——production-stack 引擎底座；LoRA 引擎侧 add_lora/pin_lora、SGMV、驻留容量、prefix cache extra keys 详 inference 5.4 §5（已讲，不重推）
- [Hu et al., 2024](../references.md)：MemServe，arXiv:2406.17565，[B]（key: memserve，无官方 repo）——elastic memory pool + global prompt tree locality-aware 路由；KV offloading / 分布式缓存学术对照（§3），非生产部署选项
- [KServe, docs](../references.md)：[C]（key: kserve-docs，官方规格披露·一手权威，v0.21，2026-11-29）——LocalModelCache/LocalModelNamespaceCache（node NVMe 预拉）/ Modelcar OCI IfNotPresent / KernelCache；TrainedModel/InferenceGraph；ModelMesh archived 2026-04-14（历史注）
- [Dynamo, docs](../references.md)：[C]（key: dynamo-docs，官方规格披露·一手权威，v1.7.0，2026-11-29）——fast-model-loading 554 GiB/TP16 ~76 min→~5 min（runai_streamer + Lustre striping）；default loader ~124 MB/s；dd 块大小读带宽 / stripe1~2.0 vs stripe4~6.4 GB/s（§6 反推）
- inference 5.4 §5 / 2.4 / 9.1 / 9.3、cluster 5.1 / 5.2 / 5.3 / 6.2 / 6.3（纯文字指引，不挂链接）：LoRA SGMV/驻留容量/prefix cache 分区/热加载（5.4 §5，不重推）、KV offload 分层计算（2.4）、容量成本时价 u_P/u_D（9.1）、sleep/wake（9.3）、KServe 双轨 CRD/存储 provider（5.1）、冷启动 break-even 与端到端官方数字（5.2）、PD 分离部署（5.3）、路由策略（6.2）、多模型治理/配额（6.3）
