# 6.1 Gateway API Inference Extension（Gateway API Inference Extension）

> 同一条请求，落在「前缀 KV 已在本地」的实例上比落在冷实例省约 98 ms prefill，落在积压 8192 token 的实例上比落在空实例多等约 248 ms——K8S Service 的轮转看不见这两件事。GIE 把「选哪个实例」做成 Gateway API 上的标准扩展点：本章讲清 InferencePool/EPP 的配置与协议，纠正两处常见误解（lwepp 只是 round-robin 参考实现、InferenceModel 已移除），并算两个收益：路由决策开销值多少 token 的命中、网关级 prefix-aware 省多少 TTFT | 前置：5.1（KServe LLMInferenceService 自动建 Gateway+InferencePool+EPP）、1.1（K8S 资源模型）；inference 8.4 §4（Dynamo KV-aware 成本模型与命题 1-2，取结论不重推）、inference 2.2（prefix cache 节省计算，只代入）；下游 6.2（路由策略权衡）、6.3（限流与配额） | 锚点：GIE v1.6.2（[Kubernetes SIGs, GIE docs](../references.md)，[C] 官方规格披露·一手权威；[Kubernetes SIGs, GIE repo](../references.md)，教学参照）、llm-d-router v1.0.0（[llm-d, router repo](../references.md)，教学参照）、llm-d v1.0.0（[llm-d, docs](../references.md)，[C]）、Gateway API（[Kubernetes SIGs, Gateway API](../references.md)，[C]）——版本/GA 状态 2026-11-29 独立核实（GitHub API + 官方 docs + CRD@v1.6.2）

## 1. 同一条请求，落在不同实例差 100 ms

一条 4096 token 的请求，落在持有 3072 token 前缀 KV 的实例上，比落在冷实例省约 98 ms prefill 计算（§5 推导）；落在积压 8192 non-cached token 的实例上，比落在空实例多等约 248 ms（§5）。同一条请求，落点不同，时间差出上百毫秒。

K8S Service 的 round-robin 假设后端同质——任何实例处理任何请求的成本相同。LLM serving 打破了这个假设：前缀 KV 是特定实例的本地状态，队列深度是每实例的实时状态，两者对 Service 都不可见。就像把同一份材料交给两位同事：一位桌上已经摊着前半份资料，另一位要从头查起，轮转分配不管这个差别。

GIE（Gateway API Inference Extension，Gateway API 推理扩展）做的事不是发明新代理，而是把「选 endpoint」做成既有 Gateway API 上的标准扩展点：InferencePool CRD 声明「一组模型服务实例」，EPP（Endpoint Picker，端点选择器）经 ext_proc 协议做逐请求决策，网关按决策转发。它是 WG-Serving + SIG-Network 下的官方 Kubernetes 项目；截至 2026-11-29 最新 release v1.6.2，InferencePool API 为 v1 GA（since v1.0.0，2025-09-09，GitHub release 元数据核实）。

**本章设定**（平台与负载在此一次说清，全章算例都用这一组数字）：

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 平台 | K8S v1.37 / Gateway API v1.6.2 / GIE v1.6.2 / llm-d v1.0.0 + llm-d-router v1.0.0 / Istio v1.28.0+（conformance 推荐版本） | 官方 docs 与 release 元数据 |
| 模型 | Llama-3.1-8B： $N = 7.50 \times 10^{9}$ （matmul 计）、 $L = 32$ 、 $d_{\mathrm{model}} = 4096$ 、 $\kappa L = 128$ KiB/token | inference 2.2 的负载设定 |
| 实例 | vLLM TP=1 单卡 H100 SXM × 8（ $n_{\mathrm{inst}} = 8$ ）， $F_{\mathrm{eff}} = 494.75$ TFLOPS（50% × 989.5） | inference 8.5 的教学有效算力 |
| 请求 | 多轮对话 $T_{\mathrm{in}} = 4096$ 、共享前缀 $T_{\mathrm{hit}} = 3072$ （命中率 $h = 0.75$ ） | inference 2.2 §4 例 |
| 教学假设 | $t_{\mathrm{epp}} = 2$ ms（决策总开销）、 $t_{\mathrm{hop}} = 1$ ms（ext_proc 往返）；scoring 权重与队列归一化上界取教学值，非官方默认 | 本章显式标注 |

生产数字一律引官方/厂商披露并说明测量条件，不与教学算例混算。

符号区分（本章用到的字母在此集中交代）：

- $n_{\mathrm{inst}}$ = 池内实例数（本章局部；全书 $n$ 表示 rank 数、 $n_{\mathrm{GPU}}$ 表示 fleet GPU 总数，实例数一律带下标）。
- $T_{\mathrm{hit}}$ = 命中前缀 token 数。inference 2.2 用 $\delta$ 表示命中前缀长度，而 cluster 的 $\delta$ 表示 checkpoint 停顿成本，本章译为 $T_{\mathrm{hit}}$ ，同一字母不再承载两种含义。
- $T_{\mathrm{be}}$ = break-even 命中长度； $t_{\mathrm{epp}}$ = EPP 决策开销。
- $C_P$ = 单实例 prefill non-cached token 容量。本章实例是 TP=1 单卡， $C_P = F_{\mathrm{eff}}/(2N)$ ；inference 8.5 的 $C_P$ 按 8 卡机计，差 $g_P$ 倍，两者不可互代。
- $D_{\mathrm{queue}}$ = 等待队列请求数、 $D_{\mathrm{tok}}$ = 等待队列 non-cached token 积压（ $D$ 本章局部声明，区别于 $d_{\mathrm{model}}$ ）。
- $u_{\mathrm{KV}}$ = KV cache 占用率，按 HBM KV 预算被占的比例计，与 GPU 算力利用率 $u_{\mathrm{GPU}}$ 是两件事；裸字母 $u$ 在本书另有归属，本章一律带下标。
- $k$ = 持有目标前缀的实例数； $h$ = 命中率（token 加权，与 inference 2.2 同一算法）。

$\rho/\lambda/\mu/W_q$ 的排队含义见 6.2 章首声明，本章只用确定性积压计算，不引入排队公式。

> **说明**：inference 8.4 §4.2 已给出 Dynamo KV-aware 成本模型（block 当量 cost = prefill 项（命中信用折减）+ decode 项 + 活跃请求项）与命题 1（cache-hot 不保证选中）、命题 2（零信用退化为纯负载均衡）；inference 2.2 已给出 prefix cache 机制与节省计算。本章取这两处结论代入，不重推成本模型与节省公式，只讲 Gateway API 侧的接线（InferencePool/EPP/ext_proc 协议）、scoring 插件配置，以及网关级决策延迟与命中放大两个收益。代码只到配置级（InferencePool yaml / EPP 配置），引擎内部实现见 inference 维度。本章数值例均为教学假设（显式标注）并经独立 Python 重算核对；教学配置片段标「教学用，非生产配置」，凡称「实测」均指官方披露。

Gateway API 本身只需一段速览：它是 K8S 标准流量入口 API 三件套——GatewayClass 声明由哪个 controller 实现，Gateway 是监听入口（端口/TLS/证书），HTTPRoute 按 host/path/header 匹配后转发到 backendRef（[Kubernetes SIGs, Gateway API](../references.md)，[C]）。GIE 的增量只有一件事：**HTTPRoute 的 backendRef 可以指向 InferencePool 而非 Service**，网关转发前先问 InferencePool 引用的 EPP「这条请求该去哪个 podIP:port」。Gateway/HTTPRoute 自身的匹配与权重语义不变，本章不展开。

## 2. InferencePool：把「一组模型实例」做成一等 backend

InferencePool 与 Service 的差别在「谁做决定」。Service 是同构负载均衡抽象（selector + port，kube-proxy 轮转）；InferencePool 用同样的 selector 语义圈出一组 Pod，却把「选哪个 endpoint」委托给 EPP——它承认后端不同质。官方 docs 逐字：「The InferencePool resource has been graduated to v1 and is considered stable」（GA since v1.0.0；[Kubernetes SIGs, GIE docs](../references.md)，[C]，api-types/inferencepool 页，2026-11-29 核实）。

字段表（CRD `inference.networking.k8s.io_inferencepools.yaml`@v1.6.2 核实）：

| 字段 | 约束 | 语义 |
| --- | --- | --- |
| `selector.matchLabels` | 必填，1–64 对，同 namespace | AND 匹配模型服务 Pod 标签 |
| `targetPorts` | 必填，1–8 个，口号唯一 | **每个端口是一个独立 endpoint**（podIP:port）；wide-EP 按 DP rank 端口路由靠它（§4） |
| `appProtocol` | 默认 http（HTTP/1.1），可选 kubernetes.io/h2c | 全部 target ports 的应用协议 |
| `endpointPickerRef` | v1.5.0 起 optional（此前 required） | 引用 EPP Service：group/kind（默认 Service，禁 ExternalName）/name/port |
| `endpointPickerRef.failureMode` | 默认 FailClose，枚举 FailOpen/FailClose | EPP 无响应时的行为（6.2 §5） |
| `status.parents` | ≤32，Accepted/ResolvedRefs conditions | 哪些 Gateway 接受了本池 |

`targetPorts` 的 CRD 逐字：「Every port will be treated as a distinctive endpoint by EPP, addressable as a 'podIP:portNumber' combination.」这句是 wide-EP rank 级路由的 API 依据：llm-d 的 DeepSeek-R1 wide-EP 部署给每个 DP rank 独立 API server 端口（8000–8007），InferencePool `targetPorts` 列出全部 rank 端口，router 选 podIP:port（rank 而非仅 pod）（[llm-d, docs](../references.md)，[C]）。每 pod 8 端口恰在 maxItems 8 之内。

教学 yaml（教学用，非生产配置；本章设定的 8 实例 vLLM 池）：

```yaml
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: vllm-8b-pool
spec:
  selector:
    matchLabels:
      app: vllm-8b
  targetPorts:
    - number: 8000
  appProtocol: http
  endpointPickerRef:
    name: vllm-8b-epp
    port:
      number: 9002
    failureMode: FailClose   # 默认值；FailOpen = EPP 失效时网关自选
---
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: vllm-8b-route
spec:
  parentRefs:
    - name: inference-gateway
  rules:
    - matches:
        - path:
            type: PathPrefix
            value: /v1
      backendRefs:
        - group: inference.networking.k8s.io
          kind: InferencePool
          name: vllm-8b-pool
```

配例与两个边界反例：正例 = 同 namespace 8 个带 `app: vllm-8b` 标签的 vLLM pod，selector 全命中，EPP 从 8 个 podIP:8000 中选；反例一 = 跨 namespace 的同标签 pod 不被选中（selector 只作用同 namespace）；反例二 = `targetPorts` 列 9 个端口被 CRD 校验拒绝（maxItems 8）——每 pod 超过 8 个 rank 端口的 wide-EP 须拆池或压缩每 pod 端口数。

两条 API 状态注（2026-11-29 核实）：

- **InferencePoolImport**（`inference.networking.x-k8s.io/v1alpha1`，alpha since v1.1.0）：多集群导入，**controller-managed、非用户编写**，HTTPRoute 可引用它路由到远端集群的 InferencePool——实验组 x-k8s.io，展望见 6.2 §6，非生产主线。
- **InferenceModel 已移除**：v1.6.2 tree 无 InferenceModel CRD/API（tarball 核实）；production-stack 迁移文档明示「Remove obsolete InferenceModel resources」（v1alpha2→v1 迁移，[vLLM project, production-stack docs](../references.md)，[C]）。它承载的模型级 priority/criticality 语义由 **llm-d InferenceObjective**（`llm-d.ai/v1`，priority + poolRefs/poolSelector）承接（[llm-d, docs](../references.md)，[C]）。

> **坑**：按旧教程 apply InferenceModel yaml。触发条件：照 2025 年前教程或旧 GIE docs 写模型级优先级路由；现象：CRD 不存在，apply 直接失败；即使换 llm-d 栈，也要写 InferenceObjective（`llm-d.ai/v1`）而非 InferenceModel。规避：模型级 priority/criticality 用 llm-d InferenceObjective；InferencePool 本体只管「一组实例」，不管模型级语义。

InferencePool 不替代 Service 的集群内发现角色，它替代的是「Gateway backend」角色：pod 仍可由 Service 暴露作其他用途；网关 controller 对 InferencePool endpoints 有两种集成选项（§3）。官方 docs 专设「Overlap with Service」一节说明两者边界。

## 3. EPP：ext_proc 外挂决策点

网关怎么「问」EPP？走 Envoy ext_proc（External Processing，外部处理）filter——gRPC 双向流，网关把请求 headers/body 发给 EPP，EPP 返回目标 endpoint。因此任何支持 ext_proc + Gateway API 的网关都能成为 Inference Gateway（= proxy + EPP），不必改代理自身的路由代码。

```text
Client ──HTTP──► Gateway（Envoy / Istio / agentgateway ...）
                  │  HTTPRoute 匹配 → backendRef = InferencePool
                  │
                  ├─ ext_proc gRPC 双向流 ─► EPP（Endpoint Picker）
                  │    请求 headers/body（+subset metadata）      │
                  │                                    Filter → Score → Pick
                  │    x-gateway-destination-endpoint ◄─┘（header + dynamic_metadata
                  │    （+fallback endpoint）              须一致，否则 503/429）
                  │
                  └──转发 podIP:port──► vLLM pod（选中实例）
                                            │
                  EPP ◄──metrics 拉取（KV util / queue / prefix events）──┘
```

（ASCII 重绘自 GIE implementers guide 请求流 + llm-d EPP docs，2026-11-29 核实。）

协议关键语义（implementers 页逐字，[Kubernetes SIGs, GIE docs](../references.md)，[C]）：

| header / metadata | 方向 | 语义 |
| --- | --- | --- |
| `x-gateway-destination-endpoint-subset` | proxy→EPP（filter metadata） | 可选候选子集，EPP 必须从中选；**列表空或无合格 endpoint → 503** |
| `x-gateway-destination-endpoint` | EPP→proxy（header + dynamic_metadata） | 选中 endpoint；**两者必须一致**，否则 503（无 ready endpoint）/ 429（应丢弃） |
| `x-gateway-destination-endpoint-fallback` | EPP→proxy（同 metadata namespace） | 可选**单个**重试备选（6.2 §5） |

llm-d-router 的 EPP 另限定 ext_proc body mode 仅 FULL_DUPLEX_STREAMED（docs 逐字：「the only supported request_body_mode and response_body_mode is FULL_DUPLEX_STREAMED」）——流式 body 处理是前缀解析的前提，集成配置也因此固定。

网关 controller 对 InferencePool endpoints 有两种选项（implementers 页）：**Shadow Service**——建一个 headless Service 镜像 InferencePool 的 endpoints，复用既有 Service backend 处理逻辑；**直接 track**——controller 自己 watch InferencePool selector 维护 endpoints。所有权模型是**共享所有权**：多个 controller 可同时管理同一 InferencePool，不得用 ownerReferences 独占——这是「标准 API + 差异化 EPP」多实现共存的 API 前提。

**一处常见误解要纠正**：GIE repo 本体只定义 API、协议与 conformance 测试；它附带的 lwepp（Lightweight EPP）**只是 round-robin 参考实现**，不是生产 router。lwepp README 逐字：「Simple Load Balancing: Performs basic round-robin load balancing across available pods in the target pool」；它额外实现的两个行为（`test-epp-endpoint-selection` header 过滤、`x-conformance-test-served-endpoint` 上报）都服务 conformance 测试，README 明示测试 header「should not be present in production traffic」。生产 prefix-cache/KV/queue-depth scoring 插件在 **llm-d-router**（[llm-d, router repo](../references.md)，教学参照，v1.0.0）。GIE FAQ 逐字迁移计划：API（InferencePool/InferencePoolImport）+ conformance → Gateway API 主 repo；reference EPP + plugins + benchmarks → llm-d-router；BBR（Body-Based Routing）+ Latency Predictor → llm-d org 独立 repo。

> **坑**：把 lwepp 当生产智能 router 部署。触发条件：见 GIE repo 自带「EPP 参考实现」就直接 helm 装进生产；现象：路由退化为 round-robin——无 prefix 亲和、无 KV/queue 感知，§5/§6 两个收益全部归零，只剩 $t_{\mathrm{epp}}$ 开销。规避：生产 scoring 用 llm-d-router EPP（或自实现 conformant EPP）；lwepp 只用于 conformance 验证与协议调试。

Conformant 网关 landscape（implementations/gateways 页，2026-11-29 核实）：Istio（v1.28.0+ 推荐）、agentgateway（Rust，standalone+K8S，llm-d 集成）、Alibaba ACK Gateway with Inference Extension、Higress（Istio+Envoy base）、NGINX Gateway Fabric；docs index 另列 Envoy Gateway / kgateway / GKE Gateway。Conformance 分三层：Gateway 实现 / Inference Routing Extensions / Model Server Frameworks（metrics 格式）；report 有 deprecation policy——只有 current minor 或前两个 minor 的 report 才列 conformant，所以「过了 conformance」必须带版本核对。Dynamo 的 GAIE 集成是另一路线：Rust EPP bundled 在 dynamo-frontend image（1.5.0+，Go EPP deprecated，[NVIDIA, Dynamo docs](../references.md)，[C]）——EPP 实现语言不唯一，协议才是标准。

版本漂移注：llm-d EPP image 从 llm-d-inference-scheduler 更名 `ghcr.io/llm-d/llm-d-router-endpoint-picker`（v0.8.0 起，旧 package 已删）；llm-d v1.0.0 `guides/env.sh` pin GATEWAY_API_VERSION=v1.6.2 / GAIE_VERSION=v1.6.2 / ROUTER_RELEASE_VERSION=v1.0.0 / LWS_VERSION=1.0.0（[llm-d, repo](../references.md)，教学参照）。引用旧部署文档先核 image 名与 pin。

## 4. Filter→Score→Pick：生产 scoring 流水线

EPP 拿到请求后做什么？llm-d-router 的答案是三段插件流水线，ProfileHandler 编排多个 SchedulerProfile（不同模型/流量类可配不同 profile）：「modular Filter → Score → Pick plugins pipeline orchestrated by a ProfileHandler plugin」（[llm-d, docs](../references.md)，[C]，router/epp 页逐字）。

| 阶段 | 语义 | 代表插件（llm-d-router v1.0.0） |
| --- | --- | --- |
| Filter | 硬约束，剔除不合格候选 | prefix-cache-affinity-filter（**TTFT load gate 破 stickiness，即粘性亲和**）、slo-headroom-tier-filter、label-selector-filter、prefill/decode/encode-filter（PD 角色） |
| Score | 软偏好，每候选各维度打分 [0,1] 加权求和 | prefix-cache-scorer（前缀匹配长度）、kv-cache-utilization-scorer（低 KV 占用优先）、queue-scorer（短队列优先）、latency-scorer、lora-affinity-scorer、running-requests-size-scorer、token-load-scorer、session-affinity-scorer、no-hit-lru-scorer（冷请求均布） |
| Pick | 从打分候选选最终 endpoint | max-score-picker（默认）、random-picker、weighted-random-picker（lottery，加权随机） |

三段对应三种决策语义：Filter 判「不合格」（硬约束，如 PD 角色不符、负载超 gate），Score 判「好不好」（软偏好，加权权衡），Pick 判「好的里面怎么选」（确定性 max 或随机——weighted-random 引入负载扩散，避免全部请求涌向同一 max-score 实例）。

前缀索引有两套实现（kv-management/prefix-cache-aware-routing 页），差别在精度与外部依赖：

| 轴 | approx | precise |
| --- | --- | --- |
| 匹配单位 | 字符近似 token，64-token block（默认） | 真 token（token-producer → vLLM `/v1/completions/render` endpoint） |
| 索引结构 | rolling hash chain，EPP 本地 LRU index | 模型服务 KVEvents（ZMQ）→ KV-Cache Indexer 全局 index |
| 外部依赖 | 无 | tokenizer 服务 + ZMQ 事件流 |
| 盲区与补偿 | 字符/token 近似偏差；本地 index 不知引擎驱逐 | speculative indexing 补事件盲区；BlockStored/BlockRemoved/AllBlocksCleared 三事件 |

KV-Cache Indexer 是 tier-aware（HBM/DRAM/NVMe/shared），multimodal content hash 入 block key——prefix scoring 的「命中」不止 HBM 驻留，还含低层缓存信用（这是 inference 8.4 §4.2 overlap_credit 四级信用 device/host/disk/shared 的网关侧对应物，机制相同，不重推）。

**加权 scoring 数值例**（教学权重，非官方默认；本章请求 $T_{\mathrm{in}} = 4096$ 、 $T_{\mathrm{hit}} = 3072$ ）：设 $w_{\mathrm{prefix}} = 0.5$ 、 $w_{\mathrm{kv}} = 0.3$ 、 $w_{\mathrm{queue}} = 0.2$ ， $s_{\mathrm{prefix}} = T_{\mathrm{hit}}/T_{\mathrm{in}}$ 、 $s_{\mathrm{kv}} = 1 - u_{\mathrm{KV}}$ 、 $s_{\mathrm{queue}} = 1 - D_{\mathrm{queue}}/D_{\max}$ （ $D_{\max} = 16$ 教学归一化上界）， $\mathrm{score} = \sum_i w_i s_i$ 。两候选：

- 实例 A（cache-hot 但重载）： $s_{\mathrm{prefix}} = 3072/4096 = 0.75$ 、 $u_{\mathrm{KV}} = 0.9$ 、 $D_{\mathrm{queue}} = 8$ → score = 0.5×0.75 + 0.3×0.1 + 0.2×0.5 = **0.505**。
- 实例 B（cache-cold 但轻载）： $s_{\mathrm{prefix}} = 0$ 、 $u_{\mathrm{KV}} = 0.3$ 、 $D_{\mathrm{queue}} = 0$ → score = 0 + 0.3×0.7 + 0.2×1 = **0.410**。

A 胜（0.505 $\gt$ 0.410）——命中偏好在这组权重下压过负载差。把 A 的负载升到 $u_{\mathrm{KV}} = 0.95$ 、 $D_{\mathrm{queue}} = 16$ ：score = 0.375 + 0.015 + 0 = **0.390** $\lt$ 0.410，**B 胜**。这与 inference 8.4 §4.2 命题 1（cache-hot 不保证选中）是同一条原理：命中信用只折减 prefill 侧偏好，负载项可以压倒亲和。

**与 Dynamo 成本模型的关系**（取结论，不重推）：inference 8.4 §4.2 的成本模型按 block 当量计、**cost 越低越好**（式 (1)：prefill 项命中信用折减 clamp 0 + decode 项 + 活跃请求项；命题 1 的例子是 A 820 对 B 300，命题 2 零信用退化为纯 LB）；llm-d-router score 是 [0,1] 归一化、**score 越高越好**，加权求和。两套形式不同（cost 对 score、block 当量对归一化），原理相同：**亲和是可被负载压倒的软偏好，不是硬 stickiness**。网关侧把这条原理做成 filter + scorer 权重：prefix-cache-affinity-filter 的 TTFT load gate 在 Filter 阶段直接剔除过载热实例（不必等 Score 反转）；production-stack 用 prefixMinMatchLength 阈值 fallback（6.2 §3）。

Latency Predictor 是 scoring 流水线的 SLO-aware 扩展：online-trained xgboost 回归 sidecar（training-server + prediction-server，与 EPP 同 pod）预测每候选的 TTFT/TPOT，请求带 `x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms` header；sheddable（可丢弃）请求（priority $\lt$ 0）若无 server 能满足 SLO 就直接拒绝准入；priority $\ge$ 0 的请求不拒绝，退而选 SLO 缺口最小的实例（SLO 缺口指预测延迟超出 SLO 目标的差值，越小越接近达标）。资源成本是官方披露：router pod 4 容器（epp/envoy-proxy/training-server/prediction-server）18 vCPU / 24 GiB——**决策层不是免费的**，这是 §5 延迟计算的资源侧证据。

## 5. 决策开销值多少命中：t_epp 与 break-even

EPP 在请求关键路径上加了一段：ext_proc 往返 + body 解析/hash + index 查找 + 逐候选 scoring。这段开销值不值？分三步算：先拆 $t_{\mathrm{epp}}$ 给教学值，再推 break-even 命中长度（命中省多少 token 才够付决策开销），最后加队列避免收益。关键一步是 prefill 节省对命中长度线性（inference 2.2 式 (3) 的短上下文极限），所以 break-even 点有闭式。

教学分解（显式标教学假设，非实测）： $t_{\mathrm{hop}} = 1$ ms（gateway↔EPP gRPC 往返，同集群短路径），解析 + index + scoring 合计 1 ms（8 候选，approx rolling hash + LRU 查找）→ $t_{\mathrm{epp}} = 2$ ms。量级参照：Latency Predictor pod 的 18 vCPU 资源披露（§4）说明决策层的计算成本真实存在；precise 模式另加 token-producer 调用与 ZMQ 事件处理， $t_{\mathrm{epp}}$ 更高——approx/precise 的取舍（§4 表）因此多一条延迟轴。

前缀节省计算取 inference 2.2 式 (2)（符号翻译 $\delta \to T_{\mathrm{hit}}$ ，不重推）：

$$
\Delta\mathrm{FLOPs} = 2N \thinspace T_{\mathrm{hit}} + 2L \thinspace d_{\mathrm{model}} \thinspace T_{\mathrm{hit}}^{2} \qquad (1)
$$

**符号**： $N$ = 参数量（matmul 计）； $L$ 、 $d_{\mathrm{model}}$ = 层数、hidden 宽； $T_{\mathrm{hit}}$ = 命中前缀 token 数。代入本章设定（ $T_{\mathrm{hit}} = 3072$ ）：线性项 46.08 TFLOP + attention 项 2.47 TFLOP = 48.55 TFLOP；按 $F_{\mathrm{eff}} = 494.75$ TFLOPS 折 **98.14 ms**（线性项 93.14 ms）。全量 prefill（4096 token）65.84 TFLOP ≈ 133.07 ms，节省比例 73.75%——与 inference 2.2 §4 的 73.7% 一致（该章按 989.5 TFLOPS 理想算力折 49 ms，本章按 50% 有效算力，时间翻倍、比例不变）。

短上下文极限（ $L \thinspace d_{\mathrm{model}} T_{\mathrm{in}} \ll N$ ，本章 4096 满足： $5.4 \times 10^{8} \ll 7.5 \times 10^{9}$ ）下节省 ≈ 线性项，prefill 时间节省 $\approx T_{\mathrm{hit}}/C_P$ ，其中 $C_P = F_{\mathrm{eff}}/(2N) = 32{,}983$ token/s。令决策开销 $t_{\mathrm{epp}}$ 被命中节省覆盖，break-even 命中长度：

$$
T_{\mathrm{be}} = t_{\mathrm{epp}} \cdot C_P = t_{\mathrm{epp}} \cdot \frac{F_{\mathrm{eff}}}{2N} \qquad (2)
$$

**命题 1**（break-even 命中长度）：线性项主导时，路由决策净收益为正当且仅当 $T_{\mathrm{hit}} \gt T_{\mathrm{be}}$ ； $T_{\mathrm{be}}$ 对 $t_{\mathrm{epp}}$ 线性、对 $N$ 反比。

**证明**（两步）：

1. 时间节省 $T_{\mathrm{hit}}/C_P$ 对 $T_{\mathrm{hit}}$ 严格单调增，在 $T_{\mathrm{hit}} = T_{\mathrm{be}}$ 处节省 $= t_{\mathrm{epp}} \cdot C_P / C_P = t_{\mathrm{epp}}$ 恰好覆盖开销； $T_{\mathrm{hit}} \gt T_{\mathrm{be}}$ 则节省 $\gt$ 开销，反之则亏。
2. attention 项非负且随 $T_{\mathrm{hit}}$ 增，故式 (2) 是保守上界（实际 break-even 点更低）。证毕。

代入： $T_{\mathrm{be}} = 0.002 \times 32983 \approx 66$ token——**2 ms 决策开销只需 66 token 命中就回本**；本章 3072 token 命中是 break-even 点的 46.6 倍。若 $t_{\mathrm{epp}}$ 升到 5 ms（precise 模式 + 跨 AZ）， $T_{\mathrm{be}} \approx 165$ token，仍远小于多轮对话的典型历史长度。

队列避免是第二个收益，同样按确定性积压算。设实例等待队列 non-cached token 积压 $D_{\mathrm{tok}}$ ，单实例 prefill 容量 $C_P$ ，积压排空时间上界：

$$
t_{\mathrm{drain}} = \frac{D_{\mathrm{tok}}}{C_P} \qquad (3)
$$

**符号**： $D_{\mathrm{tok}}$ = 等待队列 non-cached token 积压（教学值 8192）。这是新请求等待积压排空的**上界**——chunked prefill 让新请求交错进同一 iteration（inference 4.3），实际等待可更低；本式不重推排队论（ $\rho/W_q$ 的计算归 6.3 与 inference 1.3）。代入： $8192/32983 \approx 248.4$ ms——路由到空闲实例省约 248 ms，是 $t_{\mathrm{epp}}$ 的 124 倍。

两个收益相加：本章请求的命中放大增量 85.87 ms（§6）加队列避免收益（0–248 ms，视负载分布），减 $t_{\mathrm{epp}} = 2$ ms，净收益恒正。**边界反例**： $T_{\mathrm{hit}} \lt 66$ token 的短请求且各实例负载同质（无队列差）→ 命中节省不足以覆盖决策开销，净收益非正（仅 $T_{\mathrm{hit}} = 0$ 时节省为零）， $t_{\mathrm{epp}}$ 纯亏——这解释了为什么同质短请求 workload 下 lwepp 的 round-robin 未必差：智能路由的收益来自局部性与负载的不对称，不对称为零时决策开销白花。

## 6. 网关级 prefix-aware：从「潜在命中」到「实际命中」

引擎本地 prefix cache 有一个网关必须补上的前提：**请求落在持有该前缀 KV 的实例上**。inference 2.2 §6 已给三路线对照（本地缓存 + affinity / 本地缓存 + LB / 共享存储 + LB）；本节把第一条路线的网关级增量定量化——路由策略改变带来多少期望 TTFT 节省。

设目标前缀被 $n_{\mathrm{inst}}$ 个实例中的 $k$ 个持有（典型 $k = 1$ ：首条请求在某实例算出并缓存），单请求命中的 TTFT 计算节省为 $\Delta t_{\mathrm{hit}}$ （式 (1) 的算法，本章 98.14 ms）。均匀放置（round-robin 稳态）的落点概率为 $k/n_{\mathrm{inst}}$ ，期望节省：

$$
\mathbb{E}[\Delta t_{\mathrm{RR}}] = \frac{k}{n_{\mathrm{inst}}} \cdot \Delta t_{\mathrm{hit}} \qquad (4)
$$

**符号**： $k$ = 持有目标前缀的实例数； $n_{\mathrm{inst}}$ = 池内实例数； $\Delta t_{\mathrm{hit}}$ = 单请求命中 TTFT 计算节省（理想值，不含取 KV 与排队；跨机取 KV 带宽见 inference 2.4/8.3）。prefix-aware 路由把请求送往持有前缀的实例（驱逐与 load gate 除外），落点概率 ≈ 1，期望节省 ≈ $\Delta t_{\mathrm{hit}}$ 。

**命题 2**（网关级命中放大）：prefix-aware 相对均匀放置的期望 TTFT 节省增量为 $(1 - k/n_{\mathrm{inst}}) \cdot \Delta t_{\mathrm{hit}}$ ，对 $k$ 单调递减， $k = n_{\mathrm{inst}}$ 时为零。

**证明**（要点）：期望线性，两种放置的节省只差落点概率（命中条件下单请求节省同为 $\Delta t_{\mathrm{hit}}$ ），差值 $= (1 - k/n_{\mathrm{inst}}) \Delta t_{\mathrm{hit}}$ ； $k = n_{\mathrm{inst}}$ 时两概率均为 1，增量为零。完整证明与驱逐边界留作练习 2。证毕。

代入本章设定（ $k = 1$ 、 $n_{\mathrm{inst}} = 8$ ）：RR 期望节省 $= 98.14/8 = 12.27$ ms，prefix-aware ≈ 98.14 ms，**增量 85.87 ms**；减 $t_{\mathrm{epp}} = 2$ ms 净收益 83.87 ms。毛增量/开销比 ≈ 42.9×（85.87/2），净收益/开销比 ≈ 41.9（83.87/2），两个比值不要混用。只计线性项时增量 81.50 ms，结论不变。

**边界反例**（ $k = n_{\mathrm{inst}}$ ）：共享存储路线（任何实例可取任何前缀 KV，DeepInfer 3FS，见 inference 2.2 §6）或广播预热（warmup）让全部实例持有前缀——落点概率恒 1，prefix-aware 路由增量为零，只剩 $t_{\mathrm{epp}}$ 开销。**路由价值来自局部性不对称**；不对称被共享存储消除时，路由问题退化为纯负载均衡（这是 DeepInfer「no prefix-affinity routing」披露成立的结构性原因）。

生产披露校准（厂商自报，测量条件与本章教学算例不同，**不混算**；[llm-d, docs](../references.md)，[C]，v1.0 blog）：GKE Inference Gateway + llm-d EPP 在 Vertex AI **TTFT −35%+，prefix 命中率 35%→70%**；IBM Research 3000 concurrent agents / 544 H100 **~98% prefix hit，~$0.11/M tokens（~11.5× cheaper）**；Google TPU median TTFT −85%+、throughput 2.4×（vs plain K8S Service）。机制读法：命中率 35%→70% 翻倍与式 (4)「落点概率提升 → 期望节省提升」方向一致；幅度取决于 workload 前缀局部性与实例数——厂商数字是特定生产配置的披露，不是普适常数，不能与本章教学算例直接横比。

> **坑**：把 prefix-aware 路由的命中率当 1 算 SLO 预算。触发条件：以为亲和路由必命中；现象：approx index 的字符≈token 偏差、引擎侧 LRU 驱逐（inference 2.2 §3）、EPP 本地 index 滞后于引擎状态，都会让「落点 = 命中」失效；命题 2 的 ≈1 是理想上界。规避：用 precise index（KVEvents 全局 index）感知驱逐，SLO 预算留驱逐 miss 余量；亲和是提高落点概率的手段，不是命中保证——与 inference 8.4 命题 1「cache-hot 不保证选中」是同一原理的两层（该章说负载可压倒亲和，本坑说状态漂移可打破亲和）。

本章只讲网关侧的机制与计算，代码只到配置级。其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| prefix cache 机制、驱逐与三路线对照 | inference 2.2 |
| KV-aware 成本模型与命题 1-2 | inference 8.4 §4.2 |
| 跨机/跨 DC 取 KV 的带宽计算 | inference 2.4/8.3 |
| chunked prefill 交错与排队等待 | inference 4.3、inference 1.3 |
| 路由策略目录、fallback 与多集群 | 6.2 |
| 限流、配额与成本归属 | 6.3 |
| KServe 自动建 Gateway+InferencePool+EPP | 5.1 |

## 总结

本章的心智模型：GIE 不发明新代理，而是把「选哪个 endpoint」做成 Gateway API 上的标准扩展点——InferencePool 声明一组不同质的模型实例，EPP 经 ext_proc 逐请求决策，因为前缀 KV 是实例本地状态、队列深度是实例实时状态，Service 的轮转对两者都看不见。决策值不值可以算：break-even 命中长度 T_be = t_epp·C_P，2 ms 决策开销只需约 66 token 命中就回本，本章 3072 token 命中是它的 46.6 倍，避开 8192 token 积压再省约 248 ms。网关级 prefix-aware 把潜在命中变成实际命中：k=1、n_inst=8 时落点概率从 1/8 提到约 1，期望 TTFT 节省增量 85.87 ms；但 k=n_inst（共享存储或广播预热）时增量为零——路由价值来自局部性不对称。亲和是软偏好不是硬 stickiness：教学权重下 cache-hot 重载实例 0.505 胜 cache-cold 轻载 0.410，负载升到 u_KV=0.95、队列 16 就反转成 0.390 落败；同样要纠正的两处误解是 lwepp 只是 round-robin 参考实现（生产 scoring 在 llm-d-router）、InferenceModel 已移除（模型级优先级由 llm-d InferenceObjective 承接）。下表汇总本章论断与数值，供查阅。

| 论断 | 证据 / 计算 | 回指 |
| --- | --- | --- |
| InferencePool v1 GA（since v1.0.0 = 2025-09-09），替代 Service 作 Gateway backend；selector 同 namespace、targetPorts 1–8 每端口独立 endpoint | docs 逐字 + CRD@v1.6.2 | §2 |
| GIE 本体 = API/协议/conformance；lwepp 仅 round-robin 参考；生产 scoring 在 llm-d-router；InferenceModel 移除 → llm-d InferenceObjective（llm-d.ai/v1） | lwepp README + FAQ 迁移逐字 | §2/§3 坑注 |
| EPP 经 ext_proc gRPC 双向流；endpoint header + dynamic_metadata 须一致（否则 503/429）；subset 空 → 503；fallback 单备选 | implementers 页逐字 | §3 |
| Filter→Score→Pick = 硬约束/软偏好/选择；prefix index approx（本地 LRU）vs precise（KVEvents 全局） | llm-d router/epp + kv-management docs | §4 |
| break-even 命中长度 T_be = t_epp·F_eff/(2N)：2 ms ↔ 66 token；attention 项使其为保守上界 | 式 (2)、命题 1 | §5、练习 1 |
| 队列积压排空上界 D_tok/C_P：8192 token ≈ 248 ms ≫ t_epp | 式 (3) | §5 |
| 网关级命中放大增量 (1−k/n_inst)·Δt_hit：k=1/n=8 → 85.87 ms，毛增量/开销 42.9×（净比 41.9）；k=n_inst 增量为零 | 式 (4)、命题 2 | §6、练习 2 |
| 亲和是软偏好：load gate/权重反转可压倒命中偏好（inference 8.4 命题 1 同原理，不重推） | scoring 例 0.505/0.410/0.390 | §4、练习 3 |
| 生产披露：GKE TTFT −35%+/hit 35→70%、IBM ~98% hit（厂商自报，不与教学算例混算） | llm-d v1.0 blog | §6 |

## 练习

1.（计算 · [10]）break-even 命中长度代入（式 (2)，本章设定）：(a) 单实例 prefill 容量 $C_P$ ；(b) $t_{\mathrm{epp}} = 2$ ms 的 $T_{\mathrm{be}}$ ；(c) precise 模式 + 跨 AZ 使 $t_{\mathrm{epp}} = 5$ ms， $T_{\mathrm{be}}$ 变多少，3072 token 历史仍远高于它吗？校验：(a) 32,983 token/s；(b) ≈66 token；(c) ≈165 token，3072/165 ≈ 18.6×。

2.（推导 · [20]）证明命题 2（网关级命中放大）：(a) 写出均匀放置落点概率 $k/n_{\mathrm{inst}}$ 与期望节省式 (4)；(b) prefix-aware 落点概率 ≈1，推增量 $(1-k/n_{\mathrm{inst}})\Delta t_{\mathrm{hit}}$ ；(c) 代入 $k=1$ 、 $n_{\mathrm{inst}}=8$ 、 $\Delta t_{\mathrm{hit}}=98.14$ ms 求增量与净收益（减 2 ms）；(d) 边界： $k=n_{\mathrm{inst}}$ 时增量多少；若引擎驱逐使 prefix-aware 实际落点概率 $p \lt 1$ ，增量公式怎么改？校验：(c) 85.87 / 83.87 ms；(d) $k=n$ 增量 0；驱逐情形增量 $(p - k/n_{\mathrm{inst}})\Delta t_{\mathrm{hit}}$ ， $p \le k/n_{\mathrm{inst}}$ 时智能路由反而负收益。

3.（计算 · [30]）加权 scoring 与 load gate（§4 例）：(a) 教学权重 (0.5/0.3/0.2) 下 A/B 各多少分、谁胜；(b) A 负载升到 $u_{\mathrm{KV}}=0.95$ 、 $D_{\mathrm{queue}}=16$ ，谁胜；(c) 若 prefix-cache-affinity-filter 在 Filter 阶段直接剔除 A，结果与 (b) 有何语义差别（filter vs score）；(d) 权重改 (0.2/0.5/0.3)，(a) 的结果反转吗？先预测 (d) 再算。校验：(a) 0.505/0.410，A；(b) 0.390 $\lt$ 0.410，B；(c) 胜者同为 B，但 filter 是硬约束（A 根本不参与 scoring），score 是软权衡（A 仍可能因权重翻盘）；(d) A 0.35 / B 0.65，B 胜——权重决定亲和的话语权。

4.（代码 · [30]）InferencePool 配置逐步讲解（教学 yaml + CRD@v1.6.2）：(a) spec 的两个必填字段；(b) failureMode 默认值与 FailOpen 在 EPP 无响应时的行为；(c) targetPorts 列 9 个端口会发生什么；(d) endpointPickerRef 缺席（v1.5.0+）时谁决定 endpoint；(e) 跨 namespace 的同标签 pod 会被选中吗。校验：(a) selector + targetPorts（CRD required）；(b) FailClose；FailOpen = 网关自选 endpoint（docs 示例逐字）；(c) maxItems 8 校验拒绝；(d) 网关实现自身的路由逻辑（docs「allow usages of InferencePool without user-managed Endpoint Picker deployments」）；(e) 不会，selector 同 namespace（§2 反例）。

## 参考

- [Kubernetes SIGs, GIE docs](../references.md)：key: gie-docs，[C] 官方规格披露·一手权威，2026-11-29 核实（api-types/inferencepool「GA since v1.0.0 ... graduated to v1」逐字 + guides/implementers 协议 headers/503/429/subset/fallback/Shadow Service 逐字 + faq 迁移计划逐字 + implementations/gateways conformance 名单）——InferencePool 字段、ext_proc 协议、lwepp 定位、conformant 网关（§2/§3）
- [Kubernetes SIGs, GIE repo](../references.md)：key: gie-repo，教学参照（官方实现），v1.6.2（2026-09-17）；v1.0.0 release 2025-09-09（GitHub API 元数据独立核实）；`config/crd/bases/inference.networking.k8s.io_inferencepools.yaml`@v1.6.2（failureMode 默认 FailClose / targetPorts maxItems 8 / required selector+targetPorts / appProtocol 默认 http）；`pkg/lwepp/README.md`@v1.6.2（「Simple Load Balancing: basic round-robin」+ conformance 测试 header 逐字）；v1.6.2 tree 无 InferenceModel——§2/§3
- [llm-d, router repo](../references.md)：key: llmd-router-repo，教学参照（官方实现），v1.0.0（2026-10-16）——Filter→Score→Pick + ProfileHandler；filters/scorers/pickers 全列；prefix approx/precise；Latency Predictor xgboost sidecar + SLO header + 18 vCPU/24 GiB；ext_proc FULL_DUPLEX_STREAMED；EPP image 更名（§3/§4）
- [llm-d, docs](../references.md)：key: llmd-docs，[C] 官方规格披露·一手权威，2026-11-29 核实（router/epp「modular Filter → Score → Pick plugins pipeline orchestrated by a ProfileHandler plugin」+ FULL_DUPLEX_STREAMED 逐字独立复核；kv-management/prefix-cache-aware-routing + kv-indexer；v1.0 blog 生产数字为厂商自报）——§4/§6；wide-EP rank 端口（§2）
- [llm-d, repo](../references.md)：key: llmd-repo，教学参照（官方实现），v1.0.0（2026-10-20）——`guides/env.sh` 版本 pin；InferenceObjective `llm-d.ai/v1`（priority+poolRefs/poolSelector）（§2/§3）
- [Kubernetes SIGs, Gateway API](../references.md)：key: gateway-api-docs，[C] 官方规格披露·一手权威——GatewayClass/Gateway/HTTPRoute 速览（§1）
- [vLLM project, production-stack docs](../references.md)：key: production-stack-docs，[C] 官方规格披露·一手权威——v1alpha2→v1 迁移「Remove obsolete InferenceModel resources」（§2）；路由策略配置详 6.2
- [NVIDIA, Dynamo docs](../references.md)：key: dynamo-docs，[C] 官方规格披露·一手权威——GAIE 集成 Rust EPP（1.5.0+，Go EPP deprecated）（§3）
- [KServe, docs](../references.md)：key: kserve-docs，[C] 官方规格披露·一手权威——LLMInferenceService 建在 llm-d 上自动建 Gateway+InferencePool+EPP（5.1 讲 KServe 侧编排）（§1）
- 跨维度指引（纯文字）：inference 8.4 §4.2（Dynamo KV-aware 成本模型式 (1)/命题 1-2，取结论不重推）、inference 2.2（prefix cache 机制 + 节省式 (2)(3) + §6 三路线）、inference 2.4/8.3（跨机 KV 取回带宽计算）、inference 4.3（chunked prefill 交错）、inference 1.3（排队计算 → 6.3）；cluster 5.1（KServe LLMISVC）、6.2（路由策略权衡/fallback/多集群）、6.3（限流配额）
