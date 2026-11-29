# cluster 维度设计 r5 — 推理服务平台与 AI 网关一手来源核实

> 研究 agent r5（cluster 第 5 维，K8S/Ray 平台编排层）设计阶段证据报告。
> 访问日期：**2026-11-29**（所有 URL 当日核实可达）。
> 范围：只调查**平台部署 / 路由 / 弹性编排**。引擎内部调度（continuous batching / 投机解码 / PD goodput 数学 / KV 传输语义）归 inference（已交付 P4/P8）；NCCL/RDMA/NIXL 硬件机制归 gpu。
> 证据分级沿 gpu/inference 管线口径：**[C]** 官方规格/文档披露·一手权威；**[B]** 原始出处/论文/环境特定观测（非官方规格）；repo 代码/CRD@tag = 官方实现一手。vendor 自报生产数字标 [C] 但注「厂商披露口径」。

## 0. 摘要（影响章节设计的关键发现）

1. **生态正在收敛到两套标准 API + 差异化 EPP/autoscaler**。GIE `InferencePool`（`inference.networking.k8s.io/v1`，**GA since v1.0.0**）+ LWS/DisaggregatedSet（`leaderworkerset.x-k8s.io/v1` / `disaggregatedset.x-k8s.io/v1`）成为事实标准底座；KServe `LLMInferenceService` 直接构建在 llm-d 之上（GIE InferencePool + EPP + LWS + WVA），production-stack 的 GIE 示例改用 agentgateway + **llm-d-router EPP**，Dynamo 提供可选 GAIE 集成（Rust EPP）。**cluster 章可以「InferencePool/EPP 路由 + LWS/DisaggregatedSet 工作负载 + serving autoscaling」三轴组织，各平台作为实现对照**。
2. **GIE 本体只定义 API/协议/conformance，生产 scoring 已迁出**。GIE repo 现仅含 **lwepp（round-robin 参考实现，conformance 用，非生产）**；prefix-cache-aware / KV-aware / queue-depth scoring 插件在 **llm-d-router**（FAQ 明示迁移：API→Gateway API repo，EPP+plugins+benchmarks→llm-d-router，BBR/Latency Predictor→llm-d 独立 repo）。**这是 item 2 的最大口径纠正**：不要把生产 scoring 归到 GIE repo 本体。
3. **KServe v0.21.0 双轨 CRD**：`InferenceService`（v1beta1，predictive + 基础 GenAI）vs `LLMInferenceService`（**v1alpha2 storage / v1alpha1 served**，advanced LLM：prefix-aware routing / PD disagg / 多节点）。**内置 generative runtime = vLLM**（`kserve-vllmserver` + `kserve-huggingfaceserver` vLLM backend）；**v0.21.0 与 v0.14.0 config/runtimes 均无 SGLang runtime**（API contents 核实，docs 全版本 sitemap 零 sglang 命中）——**SGLang 非 KServe 内置 ClusterServingRuntime**（调查清单前提部分不成立），经 llm-d 层/Dynamo/AIBrix/custom runtime 服务。
4. **PD 分离在 K8S 的编排已有一等公民 CRD**：LWS **DisaggregatedSet**（KEP-766，多 role 各映射一个子 LWS，ratio-preserving lockstep rollout，per-role 独立伸缩 via DisaggregatedSetRoleScaler /scale 子资源）；llm-d 用「单 InferencePool + `llm-d.ai/role` 标签 + decode pod routing sidecar」；Dynamo 用 DGD `subComponentType: prefill/decode`；AIBrix 用 StormService→RoleSet→PodSet 三层。**四种形态可对照成一章**。
5. **冷启动账有丰富官方披露数字**（item 7 核心）：KServe LocalModelCache「15–20 min → ~1 min」；Dynamo fast-loading 554 GiB/TP16「~76 min → ~5 min（~14×）」（runai_streamer + Lustre striping）；llm-d GKE Pod Snapshot Qwen3-32B/H100「4m37s → 18.0s（15.4×）」（含逐阶段分解）；ModelExpress P2P HBM→HBM 70.6 GB「2.7 s @ ~210 Gbps」；Dynamo RDMA vs TCP disagg「~200–500 ms vs ~98 s TTFT（~200–500×）」。**这些是 scale-to-zero 可行性账的一手锚点**。
6. **Dynamo 边界判定清晰**（§6）：Dynamo = 引擎之上编排层（README 逐字 + sidecar 设计目标 + planner「does not enable the engine features」+ 兼容矩阵引擎独立版本）。**cluster 增量 = Operator/CRD/planes/Grove-LWS 多节点/planner K8S 集成/Global Router/请求迁移/DGDR**；**不重推** inference 8.4 已交付的 PrefillRouter 流程 / KV-aware 成本模型公式 / planner 双模结构，也不重推 inference 8.3 / gpu 的 NIXL 传输语义。
7. **autoscaling 平台机制分层清晰**：HPA（资源/自定义指标）→ KEDA ScaledObject（事件驱动 + scale-to-zero，Prometheus scaler 直查）→ KPA（Knative，stable/panic 双窗）→ APA（AIBrix）→ EPP-metric 驱动（llm-d KEDA+EPP，SLO-aware 控制律）→ Dynamo Planner（SLA 性能模型）→ WVA（variant-aware，llm-d 已 deprecated 转 KEDA+EPP）。**inference 8.5 已交付触发账理论（non-cached tokens / running requests / 负载 vs 延迟信号），cluster 增量 = 这些如何在 K8S 上接线（ScaledObject/HPA behavior/recording rules/CRD）+ 实测 warmup 数字**。

## 1. 核实通道与网络 fallback（本轮实际使用）

- **GitHub REST API 200**（限流 60/h，本轮前半段耗尽 → 等待 reset）：7 repo `releases/latest` + `repos` meta + 5 repo `commits/{branch}` HEAD 核实。reset 后（14:51）补 GIE releases 列表 / llm-d-router / Grove / KAI / KEDA / WVA / kserve v0.14+v0.21 runtimes，**全部销项**（见 §12）。Grove/KAI/WVA repo 迁移须 curl -L follow 301。
- **raw.githubusercontent.com 被挡**（SSL connection reset，000）→ fallback **codeload tarball**（`codeload.github.com/{repo}/tar.gz/refs/tags/{tag}`，200 但慢 ~40 KB/s，590 s 超时）：production-stack 2.6 MB ✓ / lws 8.3 MB ✓ / llm-d 7.6 MB ✓ / GIE 1.15 MB ✓ 完整；aibrix 22.4 MB / kserve 22.7 MB **截断**（partial tarball 仍可提取 config/、charts/ 前段，CRD/runtime 已核）。
- **git ls-remote 可用但 github.com:443 间歇**：lws HEAD `207689c877d2` / aibrix HEAD `e05f108debed` / keda tags（v2.21.1）经 ls-remote 核实；git clone 与后续 ls-remote（llm-d-router/grove/KAI）连接超时 → 版本锚点改 API/文档/release notes。
- **jsdelivr CDN 被挡**（SSL reset）；**github.com HTML 超时**。
- **官方 docs 站稳定 200**：kserve.github.io/website（Docusaurus，Version 0.21）/ gateway-api-inference-extension.sigs.k8s.io（mkdocs）/ docs.vllm.ai/projects/production-stack（Sphinx）/ llm-d.ai（Docusaurus，Version v1.0）/ **docs.nvidia.com/dynamo**（Fern，**支持 URL 加 `.md` 取干净 markdown + `/llms.txt` 索引**；latest=v1.6.2，v1.7.0 独立路径）/ aibrix.readthedocs.io/**latest**（注意：`/en/latest/` 404，须 `/latest/`）/ lws.sigs.k8s.io（Docsy，导航 JS 渲染 → 改读 repo `site/content/en/docs`）/ keda.sh/docs/2.21。
- 工具：`/usr/bin/grep -F/-n`；`python3 -I`（HTML 去标签 strip.py / JSON 解析）；下载缓存 `/tmp/cluster-r5-research/`。

## 2. KServe（item 1）— repo `kserve/kserve@v0.21.0`

**版本锚点**：release **v0.21.0**（published 2026-09-25，API 核实）；HEAD `3469069dcced`（2026-11-27，「add install script for 0.22.0-rc0」→ 0.22 在途）；CNCF **Incubating**，Kubeflow 生态。docs Version: 0.21。

### 2.1 双轨 CRD 与控制面 [C]
- **InferenceService**（`serving.kserve.io/v1beta1`）：predictive AI + 基础 GenAI 单节点。组件 predictor / transformer / explainer；InferenceGraph CRD 编排 ensemble/chaining；TrainedModel / ClusterServingRuntime / ServingRuntime。
- **LLMInferenceService**（`serving.kserve.io/v1alpha1` served + **v1alpha2 storage**，CRD tarball 核实）：advanced LLM。「Built on the foundation of llm-d」；spec.model / spec.template（单节点或 decode）/ spec.worker（多节点→触发 LWS）/ spec.prefill（disagg）/ spec.router（gateway/route/scheduler=EPP）/ spec.parallelism（TP/DP/EP）/ spec.scaling（WVA）。**「InferenceService 可服务 LLM 但仅基础单节点；PD 分离/多节点/智能调度不可用」**（llmisvc-overview 逐字）。
- 控制面组件：KServe Controller Manager（watch-reconcile + admission webhook）/ LocalModel Controller / InferenceGraph Controller / TrainedModel Controller。
- 依赖（llmisvc-dependencies）：**Gateway API + GIE（InferencePool/InferenceModel + EPP extensionRef）+ LWS**。
- URL：`/website/docs/concepts/architecture/control-plane`、`/control-plane-llmisvc`、`/model-serving/generative-inference/llmisvc/llmisvc-overview`、`/llmisvc-configuration`、`/llmisvc-dependencies`。

### 2.2 Knative vs Standard/Raw Deployment 模式 [C]
- **Standard Mode（Raw Deployment，LLM 推荐）**：标准 Deployment/Service + **Gateway API（推荐）/ Ingress（受限）** + **HPA + 可选 KEDA**；**无 scale-to-zero、无 cold start、无 queuing**；持久连接/streaming 友好。
- **Knative Mode**：Knative Service/Revision + Istio/Kourier gateway + **KPA scale-to-zero** + queue-proxy（每 pod）+ activator（请求排队/激活）；native traffic splitting/canary；有 cold start latency + queue-proxy 开销。
- 模式对照表（control-plane 页）：Networking / Autoscaling / Scale-to-Zero / Cold Start / Traffic Splitting / Queuing 逐轴。
- annotation：`serving.kserve.io/deploymentMode: "Standard"`、`serving.kserve.io/autoscalerClass: "keda"`、`networking.kserve.io/gateway-api: "true"`。
- URL：`/website/docs/concepts/architecture`、`/control-plane`。

### 2.3 vLLM / SGLang runtime [C，含口径纠正]
- **内置 generative runtime = vLLM**：`kserve-vllmserver` ClusterServingRuntime（`serving.kserve.io/v1alpha1`，modelFormat vLLM，`python -m vllm.entrypoints.openai.api_server`，image `vllm/vllm-openai:latest`，无 GPU 请求时 controller 改写 `-cpu` repo，`LMCACHE_USE_EXPERIMENTAL=True`）+ `kserve-huggingfaceserver`（vLLM backend，不支持的模型 fallback HF backend）+ `kserve-huggingfaceserver-multinode`。
- **v0.21.0 config/runtimes 无 kserve-sglangserver**（API contents 核实：15 个 runtime yaml，kustomization 列 14，openvino 不在 kustomization；tarball kustomization 一致）；**v0.14.0 亦无**（API contents：10 runtime）；docs 全版本 sitemap（1027 URL）零 sglang 命中。**结论：SGLang 非 KServe 内置 ClusterServingRuntime**（调查清单前提部分不成立）；llmisvc 经 llm-d 层支持 SGLang，但 KServe docs/示例均 vLLM-centric；SGLang 服务走 llm-d/Dynamo/AIBrix/custom ServingRuntime。
- 多节点（InferenceService 路径，multi-node 页）：**Ray cluster**（head pod + workers），`workerSpec.tensorParallelSize/pipelineParallelSize`（禁 env 设置），**仅 Standard 模式、无 autoscaling、RWX PVC 必需、autoscaler=none、仅 nccl**；startupProbe failureThreshold 40 / periodSeconds 30；RollingUpdate 需 >2× 资源（开发用 Recreate）。llmisvc 多节点路径用 **LWS**（对照）。
- URL：`/website/docs/concepts/resources/servingruntime`、`/model-serving/generative-inference/overview`、`/multi-node`；repo config/runtimes/。

### 2.4 KEDA autoscaling [C]
- **KEDA 仅 Raw/Standard 模式**（keda-autoscaler 页 note）。`autoscalerClass: "keda"` → 每组件独立 ScaledObject（predictor/transformer/explainer 各自 minReplicas/maxReplicas/autoScaling）。
- 指标：Resource（cpu/memory Utilization/AverageValue）/ External（Prometheus PromQL，例 `vllm:num_requests_running` target Value 2）/ PodMetric（OpenTelemetry push，kedify otel-add-on gRPC，避 polling）。
- **admission 拒绝**：autoscalerClass=keda 但无组件声明 autoScaling（防静默无伸缩）。
- cooldownPeriod 默认 300 s（5 min）回 0（与 KEDA 一致）。
- generative autoscaling 页：KEDA on `vllm:num_requests_waiting` / KV cache usage。
- URL：`/website/docs/model-serving/predictive-inference/autoscaling/keda-autoscaler`、`/kpa-autoscaler`、`/model-serving/generative-inference/autoscaling`。

### 2.5 canary rollout [C]
- **llmisvc canary**（canary-rollout 页）：`spec.router.route.group`（字符串）+ `weight`（**比例非百分比**，9:1=90/10，9:9=50/50）；controller 发现 group 成员→各成员 HTTPRoute 写 weighted backendRef（每版本一个 **InferencePool**）；Gateway API 优先级选 oldest route；**无 primary/canary 之分，对称**；`serving.kserve.io/stop=true` force-stop（pod 缩 0 释放 GPU，保留资源供 rollback）；**weight:0 dark deployment 警告**（CDS+RDS 同时更新致瞬断，建议 weight:1 暖机）；group 成员须同 model name + LoRA set（否则 GroupDegraded/MemberDivergence）；publisher path `/publishers/<ns>/models/<model>/v1/completions` 版本无关。
- **InferenceService canary**（predictive canary 页）：**仅 serverless 模式**；`canaryTrafficPercent`；LatestRolledoutRevision / LatestReadyRevision / PreviousRolledoutRevision 自动跟踪 + rollback。**v0.21 release notes #5912「add canary traffic splitting to RawDeployment HTTPRoutes」→ Standard 模式 canary 新增（docs 页可能滞后，注）**。
- Standard rollout strategy：用户 DeploymentStrategy（maxSurge/maxUnavailable）> ConfigMap default。
- URL：`/website/docs/model-serving/generative-inference/llmisvc/canary-rollout`、`/predictive-inference/rollout-strategies/canary`、`/rollout-strategy-standard`。

### 2.6 冷启动 / 模型缓存 [C]
- **LocalModelCache**（cluster-scoped）+ LocalModelNamespaceCache（namespace 多租户）+ LocalModelNodeGroup + LocalModelNode：node 级 NVMe local PV 缓存，download job 预拉。**intro 逐字「Reduce LLM startup time from 15–20 minutes to ~1 minute」**（[C] 官方文档声明，无详细 methodology；对照 §8 llm-d/Dynamo 实测）。
- **KernelCache**（vLLM runtime，VLLM_CACHE_ROOT）：捕获 runtime 生成的 GPU kernel data（torch.compile/CUDA graph）为 immutable OCI artifact；4 CRD：KernelCacheNodeGroup/KernelCacheNode/KernelCacheCapture/KernelCache；MCV capture sidecar + OCI prefetch Job + runtime image prefetch。
- **Modelcar**（OCI provider）：模型作 OCI image，**特定 tag（非 latest）→ IfNotPresent pull policy** 用 node 本地缓存；latest/无 tag → Always 重拉。
- KV cache offloading：LMCache（manual `--kv-transfer-config` + Redis/lmcache_experimental_server，或 **LMCache operator + LMCacheEngine CR + mutating webhook 注入 connector**）。
- Envoy AI Gateway 集成：token-per-second（TPS）backend rate limiting / API key authn / 多 upstream provider 转换。
- URL：`/website/docs/intro`、`/model-serving/generative-inference/modelcache/localmodel`、`/modelcache/kernel-cache/overview`、`/model-serving/storage/providers/oci`、`/model-serving/generative-inference/kvcache-offloading`、`/ai-gateway/envoy-ai-gateway`。

## 3. Gateway API Inference Extension（item 2）— repo `kubernetes-sigs/gateway-api-inference-extension@v1.6.2`

**版本锚点**：release **v1.6.2**（published 2026-09-17，patch，API 核实）；HEAD `f6274684049e`（2026-11-24）。官方 Kubernetes 项目（**WG-Serving + SIG-Network**）。

### 3.1 API 资源与 GA/beta 状态 [C]
- **InferencePool**（`inference.networking.k8s.io/v1`，**GA since v1.0.0**，api-types/inferencepool 页逐字「graduated to v1 and is considered stable」）：selector（matchLabels，同 namespace）+ targetPorts（**MaxItems 8**，appProtocol http/kubernetes.io/h2c）+ endpointPickerRef（**v1.5.0 前 required，现 optional**）+ failureMode（**FailOpen/FailClose，默认 FailClose**）；status.parents（**MaxItems 32**，Accepted/ResolvedRefs conditions）。**替代 Service 作 Gateway backend**。
- **InferencePoolImport**（`inference.networking.x-k8s.io/v1alpha1`，**Alpha since v1.1.0**，实验组 x-k8s.io）：多集群，controller-managed（非用户编写），HTTPRoute 可引用路由到远端集群 InferencePool。
- **InferenceModel 已移除**：v1.6.2 tree 无 InferenceModel CRD/API（tarball 核实）；production-stack 迁移文档明示「Remove obsolete InferenceModel resources」（v1alpha2→v1 迁移）。priority/criticality 功能由 **llm-d InferenceObjective** 承接（§5）。
- URL：`/concepts/api-overview/`、`/api-types/inferencepool/`、`/api-types/inferencepoolimport/`、`/reference/spec/`；repo config/crd/bases/、api/v1、apix/v1alpha1。

### 3.2 EPP 架构与 ext-proc 协议 [C]
- **Inference Gateway** = proxy + EPP；**EPP（Endpoint Picker）**= Inference Router 实现，经 **Envoy External Processing（ext-proc，gRPC 双向流）** 扩展任何支持 ext-proc + Gateway API 的 gateway。
- 请求流：Gateway 选 InferencePool（HTTPRoute backendRef）→ 转发请求信息给 EPP → EPP 取 metrics 选 endpoint → 指示 Gateway → Gateway 路由。
- **协议关键 header/metadata**（implementers 页）：`x-gateway-destination-endpoint`（EPP→proxy，header + dynamic_metadata **两者须一致**，否则 503/429）；`x-gateway-destination-endpoint-subset`（proxy→EPP，可选候选子集，空→503）；`x-gateway-destination-endpoint-fallback`（重试备选）。
- gateway 实现两选项：Shadow Service（headless Service 镜像 endpoints）vs 直接 track InferencePool endpoints。**共享所有权模型**（多 controller 可管同一 InferencePool，禁 ownerReferences 独占）。
- **lwepp（Lightweight EPP）= round-robin 参考实现，仅 conformance，非生产**（pkg/lwepp/README 逐字「Simple Load Balancing: basic round-robin」；index/FAQ「production 应自实现或用 llm-d-router」）。**生产 prefix-cache/KV/queue scoring 在 llm-d-router（§5.2）**。
- URL：`/`（index）、`/guides/implementers/`、`/faq/`；repo pkg/lwepp/。

### 3.3 与 Envoy/Istio 集成 + conformance [C]
- **conformant gateways**（implementations/gateways 页）：**Alibaba ACK**（ACK Gateway with Inference Extension v1.6.1-apsara.3 过 v1.5.0 Gateway profile）/ **Istio**（**v1.28.0+** 推荐）/ **Agentgateway**（Rust，standalone+K8S，llm-d 集成）/ **Higress**（Istio+Envoy base，CNCF）/ **NGINX Gateway Fabric**。index 另提 Envoy Gateway / kgateway / GKE Gateway。
- conformance 三层：Gateway 实现 / Inference Routing Extensions / Model Server Frameworks（metrics 格式）；**Conformance Report Deprecation Policy**（current minor 或前两个 minor 的 report 才列 conformant）。
- **迁移计划**（FAQ 逐字）：API（InferencePool/InferencePoolImport）+ conformance → **Gateway API repo**；reference EPP + plugins + benchmarks → **llm-d-router**；BBR + Latency Predictor → llm-d org 独立 repo。
- URL：`/implementations/gateways/`、`/concepts/conformance/`、`/faq/`。

## 4. vLLM production-stack（item 3）— repo `vllm-project/production-stack@vllm-stack-0.1.14`

**版本锚点**：release **vllm-stack-0.1.14**（published 2026-11-07，API 核实）；HEAD `405a2fa79992`（2026-11-07，「Bump chart version to 0.1.14」）；helm Chart.yaml version **0.1.14**（tarball 核实）。定位「vLLM's reference system for K8S-native cluster-wide deployment」。

### 4.1 router 架构 [C，官方实现]
- **routingLogic enum**（helm/values.yaml L577）：`roundrobin`（默认）/ `session` / `prefixaware` / `kvaware` / `disaggregated_prefill` / `disaggregated_prefill_orchestrated`。
- **PrefixAwareRouter**（src/vllm_router/routers/routing_logic.py L852）：**HashTrie** longest-prefix-match，**假设无 prefix cache eviction**；`prefixMinMatchLength`（默认 0，chunk size 默认 **128 字符**）阈值下 fallback least-inflight（request_stats，同 loadaware 信号）；chat messages 拼接 / multimodal text 提取。
- **KvawareRouter**（L286）：经 **LMCache controller**（lmcacheControllerPort，pull/reply/heartbeat）查 KV 位置；HashRing；kv_aware_threshold 默认 2000。LoadAwareRouter 继承 KvawareRouter（L483）。
- **DisaggregatedPrefillRouter**（L1075）/ **DisaggregatedPrefillOrchestratedRouter**（L1118）。
- service discovery：K8S label-based（kubernetes watch，ServiceDiscoveryType.K8S）。
- URL：docs.vllm.ai/projects/production-stack/en/latest/（use_cases/prefix-aware-routing、load-aware-routing、kv-cache-aware-routing）；repo src/vllm_router/。

### 4.2 helm 部署 + operator CRD [C]
- helm chart `helm/`，servingEngineSpec.modelSpec（name/repository/tag/modelURL/replicaCount/requestCPU/Memory/GPU/pvcStorage/vllmConfig/lmcacheConfig）+ routerSpec。
- **operator CRD**（`production-stack.vllm.ai/v1alpha1`，tarball 核实）：**VLLMRuntime / VLLMRouter / CacheServer / LoraAdapter**。
- chart 子依赖：kube-prometheus-stack 82.4.3 / prometheus-adapter 5.3.0 / k8s-aibom 1.5.1（condition 开关）。
- URL：`/deployment/helm.html`、`/deployment/crd.html`；repo helm/、operator/config/crd/bases/。

### 4.3 LMCache 集成 + GIE 集成 [C]
- **sharing-kv-cache**：LMCache remote KV storage（lmcache/vllm-openai image），跨实例共享 KV。
- **disaggregated-prefill**（values-16）：prefill `kvRole: kv_producer` + `nixlRole: sender`，decode `kv_consumer` + `receiver`，**nixlPeerPort 55555**，nixlBufferSize 1 GB，nixlBufferDevice cuda；router `routingLogic: disaggregated_prefill` + `--prefill-model-labels`/`--decode-model-labels`；image lmcache/vllm-openai:2025-05-17-v1，router lmcache/lmstack-router:pd-05-26。
- **GIE 集成**（deployment/gateway-inference-extension 页）：**agentgateway + llm-d-router EPP**；示例 pin **Gateway API v1.6.0 / Inference Extension v1.5.0 / agentgateway v1.4.1 / llm-d Router v0.9.0**；helm `oci://ghcr.io/llm-d/charts/llm-d-router-gateway`。**kgateway 迁移注**：kgateway 2.1 deprecated / 2.2 unsupported inference-extension；InferencePool `inference.networking.x-k8s.io/v1alpha2`→`inference.networking.k8s.io/v1`，targetPortNumber→targetPorts，extensionRef→endpointPickerRef，移除 InferenceModel。
- **KEDA autoscaling**（chart v0.1.11+）：集成 kube-prometheus-stack 子 chart；KEDA Prometheus scaler 直查（prometheus-adapter 仅 HPA Custom Metrics API 需要）。
- URL：`/use_cases/sharing-kv-cache.html`、`/use_cases/disaggregated-prefill.html`、`/deployment/gateway-inference-extension.html`、`/use_cases/autoscaling-keda.html`。

## 5. llm-d（item 4）— repo `llm-d/llm-d@v1.0.0`

**版本锚点**：release **v1.0.0**（published 2026-10-20，API 核实）；HEAD `35a4fd1186d7`（2026-11-28）；**CNCF sandbox**，founded by Red Hat/Google Cloud/IBM Research/CoreWeave/NVIDIA，500+ contributors / 25+ orgs（v1.0 blog）。定位「state-of-the-art orchestration and optimizations **above model servers**」。

### 5.1 架构七域 + 组件 [C]
- 七域（docs/architecture）：Router / Model Servers（vLLM 默认/SGLang/TRT-LLM）/ Disaggregation / KV Cache Management / Model Server Orchestration（LWS+DisaggregatedSet）/ Autoscaling / Batch+Async。
- **core 组件**（COMPONENTS.md）：llm-d-router / llm-d-kv-cache / llm-d-routing-sidecar / llm-d-async / llm-d-batch-gateway / llm-d-latency-predictor / llm-d-workload-variant-autoscaler。**ecosystem**：llm-d-planner / llm-d-benchmark / llm-d-inference-sim / llm-d-prism 等。
- **版本 pin**（guides/env.sh，tarball 核实）：GATEWAY_API_VERSION=v1.6.2 / GAIE_VERSION=v1.6.2 / **ROUTER_RELEASE_VERSION=v1.0.0** / LWS_VERSION=1.0.0 / ROUTER_CHART_VERSION=v1.0.0 / ROUTER_EPP_VERSION=v1.0.0。charts `oci://ghcr.io/llm-d/charts/llm-d-router-standalone`（EPP pod 内 Envoy sidecar，或 agentgateway）/ `llm-d-router-gateway`。
- **EPP image 更名**：`llm-d-inference-scheduler` → `ghcr.io/llm-d/llm-d-router-endpoint-picker`（v0.8.0 起，旧 package 已删）；disagg sidecar `ghcr.io/llm-d/llm-d-router-disagg-sidecar`。
- **llm-d 自有 CRD**（docs/api-reference）：**InferenceObjective**（`llm-d.ai/v1`，priority + poolRefs/poolSelector，v1alpha2 deprecated 将于 v1.2 移除；router v1.0.0+ serve v1）/ **InferenceModelRewrite**（`llm-d.ai/v1alpha2`，model name rewrite→traffic splitting/canary）/ EndpointPickerConfig（`llm-d.ai/v1`）。InferencePool 用 GIE v1。
- URL：llm-d.ai/docs/architecture、/docs/api-reference/；repo COMPONENTS.md、guides/env.sh、docs/api-reference/。

### 5.2 EPP routing / scoring 插件（item 2 生产 scoring 实际所在）[C]
- **Filter→Score→Pick** pipeline，ProfileHandler 编排多 SchedulerProfile；score [0,1] 加权求和。
- **Filters**：prefix-cache-affinity-filter（**TTFT load gate** 破 stickiness）/ slo-headroom-tier-filter / label-selector-filter / prefill-filter / decode-filter / encode-filter。
- **Scorers**：**kv-cache-utilization-scorer**（低 KV util 优先）/ **queue-scorer**（短队列优先）/ **prefix-cache-scorer**（prefix match 长度）/ latency-scorer（predicted latency headroom）/ lora-affinity-scorer / running-requests-size-scorer / token-load-scorer / session-affinity-scorer / no-hit-lru-scorer（冷请求均布 prefill）。
- **Pickers**：max-score-picker（默认）/ random-picker / weighted-random-picker（lottery）。
- **prefix-cache 两实现**（kv-management/prefix-cache-aware-routing）：**approx**（字符近似 token，**64-token block 默认**，rolling hash chain，EPP 本地 LRU index，无外部依赖）vs **precise**（token-producer→vLLM `/v1/completions/render` endpoint，**legacy gRPC-over-UDS tokenizer deprecated**；model server **KVEvents over ZMQ**→KV-Cache Indexer 全局 index；speculative indexing 补盲）。
- **KV-Cache Indexer**：BlockStored/BlockRemoved/AllBlocksCleared 三事件（ZMQ）；multimodal content hash 入 block key；tier-aware（HBM/DRAM/NVMe/shared）。
- **ext-proc body mode 仅 FULL_DUPLEX_STREAMED**（epp 页 note）。
- **Latency Predictor**（predicted-latency well-lit path）：online-trained **xgboost 回归 sidecar**（training-server :8000，LATENCY_RETRAINING_INTERVAL_SEC=10 + prediction-server，与 EPP 同 pod）预测每候选 server 的 TTFT/TPOT；SLO-aware 用 **`x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms`** header，pipeline latency-slo-admitter + strict-affinity-filter→slo-headroom-tier-filter→loose-affinity-filter→latency-scorer→weighted-random-picker；sheddable（priority<0）无 server 可满足则 admission 拒绝，priority>=0 fallback 最小 SLO deficit；SLO-aware 须 streamingMode=true（stream:true）；router pod 4 容器（epp/envoy-proxy/training-server/prediction-server）18 vCPU/24 GiB。
- URL：llm-d.ai/docs/architecture/router/epp、/scheduling、/latency-predictor、/kv-management/prefix-cache-aware-routing、/kv-management/kv-indexer、/docs/well-lit-paths/foundations/predicted-latency。

### 5.3 PD 分离 K8S 部署 + NIXL 编排（item 4/8）[C]
- **单 InferencePool + role 标签**：`llm-d.ai/role=prefill|decode|prefill-decode`；decode pod 带 **routing proxy sidecar**。
- **disagg-profile-handler**：先跑 decode-profile 选 D → **decider**（D 上 cached 多少？是否 disagg）→ 若大 uncached suffix 再跑 prefill-profile 选 P → 返回 P+D。
- **routing sidecar**：读 `x-llm-d-prefiller-host-port` header；**vLLM nixlv2 默认两阶段**（prefill 请求带 kv_transfer_params + **max_tokens=1** 抑制输出→取 transfer params 注入 decode 请求；prefill server error fallback decoder-only）；**SGLang 并发**（bootstrap_host/port/room 注入两请求，prefill 异步 goroutine，decode 同步立即发）。
- **NIXL backend 表**：UCX（IB/RoCE）/ UCCL（IB/RoCE/TCP-X/EFA）/ libfabric（EFA）；**NVLink 不能跨 pod 边界，K8S 不可用**；TCP fallback 仅测试。**NIXL side-channel handshake TCP 5600**；SGLang bootstrap port 8998。
- **xPyD 示例**：gpt-oss-120b 5k ISL/250 OSL → **8 TP=1 prefill + 2 TP=4 decode（16 GPU）**；DisaggregatedSet per-role replicas 或 patch-prefill/patch-decode。
- **NixlConnector 已知问题**：TP ratio 方向 + prefill pod restart 后 stale agent caching。
- **DisaggregatedSet 需 LWS controller v0.11.1+ 且 enableDisaggregatedSet=true**（Helm）；RDMA device plugin `rdma/ib` / SR-IOV `nvidia.com/sriov-rdma-vf` / DRA `dranet-rdma` DeviceClass（Intel XPU，NIC 对齐 GPU PCIe root）；GKE GPU DRA + DRANET RoCE（hairpin + cross-rail）；UCX_TLS=rc_v（Biren）/ cuda_copy,cuda_ipc,tcp,self,posix,sysv（Iluvatar，否则 VRAM 误判 host→SIGSEGV）。
- URL：llm-d.ai/docs/architecture/disaggregation/pd-disaggregation、/docs/well-lit-paths/foundations/pd-disaggregation。

### 5.4 wide-EP rank-aware routing + KV offloading [C]
- **wide-EP**（well-lit path）：DeepSeek-R1-0528 **32×H200**，prefill DP16 + decode DP16（各 2 节点），DeepEP + NIXL；**每 DP rank 独立 API server port（8000–8007），InferencePool targetPorts 列全部 rank port，router 选 podIP:port（rank 非仅 pod）**；disaggregatedset-rollout-screener  rollout 时 pin 单 revision。
- **KV offloading**：native（vLLM OffloadingConnector / SGLang HiCache）/ lmcache-connector / mooncake-store；VARIANT cpu/fs；NVIDIA vLLM native overlay **300 GiB CPU tier**，SGLang --hicache-size=200 GB/rank；vLLM CPU tier 在 /dev/shm（计 pod memory limit）。
- **P2P KV sharing**（experimental）：peer CPU tier 经 NIXL（UCX/RDMA）CPU-to-CPU pull，源 pod GPU 不耗 prefill；p2p-source-producer + minCachedTokenDelta 阈值。
- URL：llm-d.ai/docs/well-lit-paths/foundations/wide-expert-parallelism、/tiered-prefix-cache、/docs/architecture/kv-management/kv-offloader、/p2p-kv-cache-sharing。

### 5.5 v1.0 Day-2 特性 + 生产数字 [C，厂商披露口径]
- **router HA hot standby**（active 失效接管）；**DisaggregatedSet** readiness gated on pod snapshot + revision-aware routing（lockstep 升级）；**flowControl**（priority band + fairness，probabilistic admitter load shedding）；**v1 config API**；**DRA/DRANET topology-aware**；**ModelExpress P2P weight loading**（冷启动）；session-state-producer + turn-priority + Responses API previous_response_id（agent-aware）。
- **生产数字**（v1.0 blog，厂商自报）：GKE Inference Gateway on llm-d EPP **TTFT -35%+，prefix hit 35%→70%**（Vertex AI）；AWS SageMaker HyperPod **tokens/s +70%**（NIXL over EFA）；Tesla/Red Hat Llama3.1-70B MI300X **output tokens/s 3×，TTFT 2×**；IBM Research **3000 concurrent agents / 544 H100，~98% prefix hit，~$0.11/M tokens（~11.5× cheaper）**；Google TPU 7x **median TTFT -85%+，throughput 2.4×** vs plain K8S Service。
- URL：llm-d.ai/blog/llm-d-v1.0-state-of-the-art-inference-ready-for-day-2；repo README.md。

## 6. NVIDIA Dynamo（item 5）— repo `ai-dynamo/dynamo@v1.7.0` + 边界判定

**版本锚点**：release **v1.7.0**（published 2026-11-24，API 核实，「20th feature release，763 PR / 150 contributors」）；HEAD `d48216c0e234`（2026-11-28）；docs.nvidia.com/dynamo **latest=v1.6.2**（v1.7.0 独立路径，注：docs latest 滞后 release）。引擎版本（compatibility 矩阵）：**SGLang 0.5.23 / TRT-LLM 1.4.0rc2 / vLLM 0.33.0 / NIXL 1.5.2(SGL,TRT)/1.5.0(vLLM) / UCX 1.22.x**。生态：AIPerf v0.13.0 / AISim v0.14.0b1 / **Grove v0.2.0-beta1** / KVCR v0.1.1 / **ModelExpress v0.8.0**。

### 6.1 边界判定（重点）：哪些属 cluster，哪些属 inference/gpu

**判定结论：Dynamo = 引擎之上的平台编排层。cluster 增量 = K8S 部署/编排/弹性机制；引擎计算与 KV 传输语义归 inference/gpu。**

**事实依据（一手逐字）**：
1. **README 定位**（inference 8.4 已引，c41b6dfc）：「the orchestration layer above inference engines — it doesn't replace SGLang, TensorRT-LLM, or vLLM, it turns them into a coordinated multi-node inference system」。
2. **Sidecar 设计目标**（sidecar-backends.md）：「Keep the upstream engine's native serve path and argument surface」+「Reuse Dynamo's frontend, routing, planning, and disaggregated-serving orchestration」+「Isolate Dynamo and engine dependencies in separate processes」——引擎保留原生 serve，Dynamo 只做编排。
3. **Planner overview**：「The Planner uses these signals for capacity estimates; **it does not enable the engine features**」（KV cache reuse / speculative decoding 是引擎特性，planner 只计入容量估计）。
4. **兼容矩阵**：引擎（vLLM/SGLang/TRT-LLM）独立版本，Dynamo 版本与之解耦——Dynamo 是 wrapper/orchestrator 非引擎。

**cluster 增量（本章应讲）**：
- **Dynamo Operator + CRD**：`DynamoGraphDeployment`（DGD，**nvidia.com/v1beta1**；v1alpha1 有 ingress 字段已移除）/ DynamoComponentDeployment（DCD）/ DynamoGraphDeploymentRequest（DGDR，**v1beta2 experimental** simulation-backed search + candidate flow）/ **DynamoWorkerMetadata**（K8S discovery）/ **DynamoPoolRelay**（v1.7，每 graph 2 active Relay pod）。operator 创建 `<name>-frontend` ClusterIP Service:8000。
- **三通信平面**（architecture.md）：**Discovery**——K8S+operator 用 DynamoWorkerMetadata + EndpointSlice（`DYN_DISCOVERY_BACKEND=kubernetes`），local/bare-metal 用 **etcd**（lease 剔 stale）；**Request plane**——`DYN_REQUEST_PLANE` tcp（默认）/nats，codec msgpack/json；**Event plane**——`DYN_EVENT_PLANE` zmq（默认）/nats（KV events/telemetry）。**Planner 更新 desired worker counts → Operator reconcile**。
- **多节点编排**：**Grove（默认）+ KAI Scheduler**（gang）或 **LWS + Volcano**；operator 多节点无 Grove/LWS 硬报错；**DYNAMO_RANK / DYNAMO_LEADER_ADDRESS** 可移植别名（Grove GROVE_PCSG_POD_INDEX / LWS LWS_WORKER_INDEX）；multinode.nodeCount；vLLM 用 Ray / SGLang --dist-init-addr/--nnodes / TRT-LLM MPI 接线。**Grove v0.2.0-beta1 required for 1.7.0**（grove.io/v1beta1 storage + v1alpha1 served + conversion webhook）；KAI >= v0.17.0（1.6.x）。**Grove repo = ai-dynamo/grove**（原 NVIDIA/grove 迁出），latest v0.2.1-beta1（2026-11-11），定位「Network Topology Aware Gang Scheduling & Autoscaling」；**KAI = kai-scheduler/KAI-Scheduler**（原 NVIDIA org 迁出），latest v0.19.0（2026-11-11），K8S-native AI 大规模调度器。
- **Planner K8S 集成**：PlannerConfig（optimization_target throughput/latency/load/sla；ttft_ms 500 / itl_ms 50 / max_gpu_budget 8 / min_endpoint 1；throughput interval 180 s / load interval 5 s；load_predictor arima/prophet/kalman/constant；advisory mode；KubernetesConnector / VirtualConnector）；**scale-down 限制：worker 终止不等 in-flight 请求**（min_endpoint/prefill_min_endpoint/decode_min_endpoint 兜底）。
- **Global Router**（v1.7）：cross-pool routing，discovery service 注册 pool/router，`--router-policy affinity` 按 load 选 pool + session affinity，DynamoPoolRelay。
- **GAIE 集成**：DGD `type: epp` component（**Rust EPP bundled in dynamo-frontend image 1.5.0+，Go EPP deprecated**），worker sidecar `--router-mode direct`；或 Frontend routing `--router-mode kv`（无 Gateway API）；或 GAIE + vanilla vLLM。
- **请求迁移/容错**：Frontend `--migration-limit N`（默认 0 off）/ DYN_MIGRATION_LIMIT，`--migration-max-seq-len`；local worker inhibition `DYN_RUNTIME_INHIBITED_DURATION_SECS` 默认 5 s；Sidecar engine 死自动重启重注册 + Frontend 迁移 in-flight。
- **DGDR intent-based deployment + Profiler**（AIConfigurator）：描述 model+workload+SLA+hardware→profiler 生成 DGD；pre_deployment_sweeping_mode rapid（AIC sim ~30 s 无 GPU）/ thorough（2–4 h 真 GPU）。
- **fast model loading**（§8 冷启动账）。

**归 inference/gpu（cluster 不重推，recap 指针）**：
- **PrefillRouter 编排流程 + backend 元数据握手**（inference 8.4 §4.1 已交付：disaggregated_params / SGLang bootstrap_info / vLLM kv_transfer_params / TRTLLM opaque_state）。
- **KV-aware routing 成本模型公式**（inference 8.4 §4.2 已交付：cost = s_P·max(0,A_P+I_P−C_ov)+(A_D+I_D)+w_R·R，命题 1/2）。cluster 只讲「routing 在哪跑（Frontend vs EPP）+ K8S 拓扑」，不重推公式。
- **Planner 双模结构**（inference 8.4 §4.3 + 8.5 §3 已交付 throughput/load 对照）。cluster 讲 PlannerConfig K8S 字段 + operator reconcile + scale-down 限制。
- **NIXL 传输语义 / GPU-to-GPU 机制**（inference 8.3 + gpu；nixl repo entry cb66ce83）。cluster 讲 K8S 网络配置（RDMA device plugin / SR-IOV / DRA / 端口），不讲 NIXL agent/descriptor。
- **引擎内部**（continuous batching / 投机解码 / PagedAttention / FPM 生成）归 inference。

URL：docs.nvidia.com/dynamo/v1.7.0/knowledge-base/concepts/architecture.md、/kubernetes/installation/install-dynamo.md、/multinode-orchestration.md、/kubernetes/model-deployment/deploy-with-dgd.md、/introduction.md、/expose-the-frontend.md、/kubernetes/auto-deployment/dynamo-planner.md、/overview.md、/kubernetes/kv-aware-routing/overview.md、/using-gaie-with-dynamo.md、/kubernetes/fault-tolerance/request-migration.md、/knowledge-base/modular-components/planner/overview.md、/knowledge-base/concepts/system-architecture/sidecar-backends.md、/reference/compatibility.md；repo release notes v1.7.0。

## 7. AIBrix（item 6）— repo `vllm-project/aibrix@v0.8.0`（ByteDance）

**版本锚点**：release **v0.8.0**（published 2026-10-13，API 核实，「443 commits / 104 contributors」）；HEAD `e05f108debed`（ls-remote 核实）；release blog 2026-10-12。docs version-slug=latest（track main）。

### 7.1 控制面 CRD + 数据面 [C]
- **controller manager**（aibrix-controller-manager，aibrix-system）：model-route / model-adapter / stormservice / pod-autoscaler / distributed-inference（KubeRay）/ kv-cache / model-claim（exp）/ model-warmup（exp）controller；mutating webhook 注入 AI Engine Runtime sidecar（`model.aibrix.ai/sidecar-injection: "true"`）。
- **CRD API 组**（tarball config/crd 核实，均 v1alpha1）：**orchestration.aibrix.ai**（StormService/RoleSet/PodSet/RayClusterFleet/RayClusterReplicaSet/KVCache）/ **model.aibrix.ai**（ModelAdapter/ModelClaim/ModelWarmup）/ **autoscaling.aibrix.ai**（PodAutoscaler）。
- **数据面**：Envoy Gateway + **gateway plugin（ext_proc）**；router 本地高频 pod metrics cache（periodic pull + subscription，热路径不阻塞 live query）；gateway 副本经 **Redis** 共享 rate-limit counter + 可选 prefix index。
- **AI Engine Runtime sidecar**：标准化引擎 metrics / 下载权重（HF/S3/TOS）/ LoRA load-unload / ModelClaim start-sleep-wake；**不代理推理流量**。
- URL：aibrix.readthedocs.io/latest/designs/architecture.html；repo config/crd/。

### 7.2 gateway plugins / routing 策略 [C]
- 策略组（architecture + gateway 页）：load balancing（random / least-request / **least-request-top-k**（v0.8，避多 gateway 副本同选最小）/ least-busy-time / least-latency / **least-kv-cache** / least-utilization / **load-balance**（capacity-aware weighted，异构 GPU）/ throughput / **power-of-two**）；KV-aware（**prefix-cache**（standard 本地 hash table / **KV sync mode** `AIBRIX_PREFIX_CACHE_KV_EVENT_SYNC_ENABLED=true` ZMQ 事件全局 index）/ **prefix-cache-preble**（Preble 论文））；fairness（**vtc-basic**）；SLO-aware（slo）；session-affinity（**Redis-backed** v0.8）；pd；external（exp）。
- 策略选择：`routing-strategy` HTTP header per-request / `ROUTING_ALGORITHM` env / model config annotation。
- **PD routing**（pd-disaggregation 页）：prefill/decode pod + **standard pod（overflow 安全阀）**混合；**prompt-length bucketing**（AIBRIX_PROMPT_LENGTH_BUCKETING）+ adaptive bucket + Conductor scoring + token-load scoring + hybrid cache-load；EPD（encode-prefill-decode）multimodal。
- URL：aibrix.readthedocs.io/latest/designs/aibrix-gateway.html、/features/gateway-routing/gateway-plugins.html、/prefix-cache-aware-routing.html、/pd-disaggregation.html。

### 7.3 KV cache offloading + distributed inference [C]
- **KVCache Offloading Framework**（v0.3.0 起）：**L1 DRAM**（默认，AIBrix Offloading Connector + optimized CUDA kernels）+ **L2 distributed**（InfiniStore / HPKV / Vineyard，跨引擎 KV reuse）；pluggable eviction（LRU/S3FIFO）；Connector interface（mput_mget/prefetch/rdma/gdr_put/gdr_get）；KVCache CRD 部署分布式 cache cluster（watcher Pod 记 Redis membership）。
- **distributed inference 两路径**（multi-node-inference 页）：**RayClusterFleet/RayClusterReplicaSet（KubeRay）**（mirror Deployment/ReplicaSet）vs **StormService（native PodSet，podGroupSize，无 KubeRay）**。
- **StormService**（stormservice 页）：三层 StormService→RoleSet→Pods；**Replica Mode**（RoleSet 独立副本，已知 P/D ratio）vs **Pooled Mode**（role 独立伸缩，spec.mode=Pooled 时 replicas=1，role replicas 伸缩）；Rolling/Inplace update；RoleSet Parallel/Sequential/Interleaved；**drain-before-delete**（`aibrix.ai/draining=true` + drain-start-time，timeoutSeconds）；Volcano gang 集成。
- **ModelClaim**（exp，v0.8）：model lifecycle 与 Pod 解耦，GPU runtime pool 多模型共享，idle sleep 释放 GPU memory，请求来 wake；**ModelWarmup**（exp）：node-pinned Job 预拉 image/artifact。
- URL：aibrix.readthedocs.io/latest/designs/aibrix-kvcache-offloading-framework.html、/aibrix-stormservice.html、/features/model-serving/multi-node-inference.html；release blog。

### 7.4 autoscaler [C]
- **HPA / KPA（Knative 双窗 stable+panic，AIBrix 内部取 metrics）/ APA（AIBrix native，fluctuation tolerance 防抖）** + **Optimizer-based**（offline profiling + GPU Optimizer solver，proactive，异构 GPU cost/SLO，推荐 GPU 数→KPA）。
- engine-neutral metrics：num_requests_running/waiting（→vllm:num_requests_waiting）/ gpu_cache_usage_perc / time_to_first_token_seconds / e2e_request_latency_seconds / vllm:deployment_replicas（GPU optimizer 产）。
- v0.8：scheduled replica bounds + predictive autoscaling API。
- URL：aibrix.readthedocs.io/latest/designs/aibrix-autoscaler.html。

## 8. Serving autoscaling 平台机制 + 冷启动账（item 7）

### 8.1 KEDA 机制 [C] — repo `kedacore/keda@v2.21.1`（release 2026-11-15，ls-remote tag + API 核实）
- **ScaledObject 默认**（docs/2.21/reference/scaledobject-spec）：**pollingInterval 30 s / cooldownPeriod 300 s（5 min，仅 scale-to-0 适用）/ initialCooldownPeriod 0 / minReplicaCount 0 / maxReplicaCount 100 / idleReplicaCount 须 0（HPA 限制）**。
- **activation phase**（0↔1）：scaler IsActive 决定 scale from/to zero；activationThreshold（默认 0，> 才激活）；minReplicaCount>=1 时 scaler 恒 active；force-activation annotation `autoscaling.keda.sh/force-activation`。
- **Prometheus scaler**：serverAddress / query（单元素 vector/scalar）/ threshold / activationThreshold / namespace / authModes / unsafeSsl。**KEDA 直查 Prometheus，无需 prometheus-adapter**（adapter 仅 HPA Custom Metrics API）。
- KEDA 生成并拥有 HPA（autoscaling/v2）；多 HPA 同 target 冲突；scalingModifiers 公式合并多 trigger（SLO-aware 用）。
- URL：keda.sh/docs/2.21/concepts/scaling-deployments/、/reference/scaledobject-spec/、/scalers/prometheus/。

### 8.2 各平台 serving-metric autoscaling 接线 [C]
- **KServe**：KEDA ScaledObject（§2.4）；llmisvc **WVA**（spec.scaling→VariantAutoscaling CR + actuator HPA/KEDA pass-through `wva_desired_replicas` metric target=1；**prefill 独立伸缩 spec.prefill.scaling**，decode/prefill 须同 actuator；KEDA initialCooldownPeriod 防模型加载期误扩；idleReplicaCount）。**注：llm-d 已 deprecated 旧 multi-variant WVA 转 KEDA+EPP，但 KServe 0.21 仍集成 WVA controller（命名/定位漂移，§11）**。
- **llm-d KEDA+EPP**（推荐路径，architecture/autoscaling/keda-epp）：EPP metrics→Prometheus（ServiceMonitor）→KEDA Prometheus scaler→External Metrics API→KEDA-owned HPA→Deployment。**信号**：in-flight load（默认 `llm_d_epp_inflight_requests`，无需 Flow Control）/ queue depth（`llm_d_epp_flow_control_queue_size`+`llm_d_epp_request_running`）/ pool saturation（`llm_d_epp_flow_control_pool_saturation`，0–1+ 归一）/ token backlog（`llm_d_epp_inflight_tokens`+per-pod KV occupancy→prefill queue wait seconds）/ estimated latency。**saturation/queue 信号仅 flowControl feature gate 开启时 emit**。dual-metric（queue+running）取最大 desired。optional scale-to-zero（EPP Flow Control queue 重激活）。
- **llm-d SLO-aware 控制律**（architecture/autoscaling/slo-aware-keda，**完整推导**）：s_raw=max(P90 TTFT/S_ttft, P90 TPOT/S_tpot)（recording rules 每 15 s，predicted histogram 优先 fallback actual）；clamp C=2.0 + 45 s 平滑；**hysteresis θ_up=0.55 / θ_dn=0.40**；scale-up credit c=r/n（ready/provisioned，防 warmup 期过扩）；scale-down uncredited；HPA behavior scale-up max(100%,4 pods)/60 s + 30 s stabilization，scale-down 1 pod/120 s + 180 s window。**warmup T_w：torch-compile cache volume + fast startupProbe 使 pod-ready ~2m15s→~100s**；经验 ~1.4–1.5 rps/H100 TP=2 replica（4000-token prefill）。
- **Dynamo Planner**（§6.1）：optimization_target throughput/latency/load/sla；SLA 模式 throughput scaling（180 s 预测下界）+ load scaling（5 s FPM reactive）；advisory mode；scale-down 杀 in-flight（min_endpoint 兜底）。
- **AIBrix**：HPA/KPA/APA + optimizer（§7.4）。
- **DisaggregatedSetRoleScaler**（LWS KEP-849）：scaling.mode=External→controller 自动建 per-role scaler（/scale 子资源），HPA/KEDA target scaler（rollout 稳定），external scaling 需 spec.slices=1。
- **inference 8.5 边界**：触发账理论（non-cached tokens / running requests / 负载 vs 延迟信号 / 余量换 SLO）已交付，cluster 只讲 K8S 接线 + 实测数字，recap 指针不重推。

### 8.3 冷启动账官方披露数字（scale-to-zero 可行性）[C/B 分级]
| 来源 | 场景 | 数字 |  grade |
| --- | --- | --- | --- |
| KServe intro | LocalModelCache | **15–20 min → ~1 min** | [C] 文档声明（无 methodology） |
| Dynamo fast-model-loading | 554 GiB/TP16（Kimi K2.7），AMLFS | **~76 min → ~5 min（~14×）**（runai_streamer + Lustre stripe_count=-1）；default loader ~124 MB/s effective；dd 128KiB ~228 / 1MiB ~854 / 16MiB ~1.6 GB/s；stripe1 ~2.0 vs stripe4 ~6.4 GB/s；AMLFS ~1 OST/4 TiB | [C] 官方实测 |
| llm-d Pod Snapshot | Qwen3-32B/H100，GKE a3-highgpu-1g，vLLM v0.26.0 | **cold 4m37s（277.4s）→ restore 18.0s（15.4×）**；分解：image pull 4.0s / container+import 75.1s / download+load 129.8s（61.03 GiB，safetensors VRAM read 43.41s）/ engine init 72.4s（CUDA graph 9s/1.86 GiB）/ sleep 17.4s / checkpoint+upload 33.2s（65.73 GiB）；restore 14.0s+4.0s | [C] 官方 guide 实测（「one data point, not a specification」） |
| llm-d ModelExpress P2P | Llama-3.3-70B TP2，CoreWeave H200+IB，70.6 GB/worker | **P2P HBM→HBM 2.7s @ ~210 Gbps（~26 GB/s）**；fastsafetensors←NFS 11.6s（~6.1 GB/s，no GDS）；default←NFS 22.6s；fastsafetensors←NVMe 30.2s（no GDS，慢于 NFS nconnect=32）；total pod-Ready 1→2 ~152–157s（engine init+compile 主导）；MoE Llama-4-Scout default NFS 211s（1047 expert tensors）/ P2P ~2.0–2.5s | [B] 环境特定观测（明示「not official NVIDIA benchmark」） |
| llm-d SLO-aware | decode warmup | **~2m15s → ~100s**（torch-compile cache + startupProbe） | [C] 官方 guide |
| Dynamo install | RDMA vs TCP disagg | **~200–500 ms vs ~98 s TTFT（~200–500× degradation）** | [C] 官方文档 |
| llm-d KV offloader | load cached vs recompute | **up to 16× faster**（long prompts） | [C] 文档声明 |

- **机制清单**：LocalModelCache（node NVMe 预拉）/ KernelCache（compile artifact OCI）/ Modelcar（OCI IfNotPresent）/ ModelExpress P2P（seed HF download + receiver HBM pull，--load-format mx，server 仅 metadata broker）/ GKE Pod Snapshot（gVisor checkpoint/restore + sleep(level=1)/wake_up，单 GPU TP=1，CRIU platform-agnostic WIP）/ runai_streamer / fastsafetensors / Lustre striping / shared PVC（RWX）。
- URL：见 §2.6 / §6.1 / §5；llm-d repo guides/pod-snapshot/benchmark-results/vllm-qwen3-32b-h100.md、guides/modelexpress-p2p/benchmark-results/coreweave-h200-llama-3.3-70b.md；docs.nvidia.com/dynamo/v1.7.0/kubernetes/model-deployment/model-loading/fast-model-loading.md。

## 9. PD 分离部署形态 + LWS/DisaggregatedSet（item 8）

### 9.1 LWS / DisaggregatedSet 现状 [C] — repo `kubernetes-sigs/lws@v1.0.0`
- **版本锚点**：release **v1.0.0**（published 2026-10-16，API 核实）；HEAD `207689c877d2`（ls-remote）；chart version 0.1.0 / appVersion v1.0.0；K8S 1.34–1.37 tested。**repo 描述已改「LeaderWorkerSet & DisaggregatedSet: Kubernetes APIs for Distributed and Disaggregated AI Serving」**。
- **LWS**（`leaderworkerset.x-k8s.io/v1`）：pod group 作 replication unit；**两层 StatefulSet 组合**（leader StatefulSet replicas=R + 每 leader 一个 worker StatefulSet replicas=size-1 startOrdinal=1）；**Ordinal vs Hash group identity**（Hash 用 Deployment 管 leader）；podManagementPolicy Parallel；headless service per replica（stable DNS）；volumeClaimTemplates；exclusive topology placement；subgroup（CPU leader+GPU worker）；all-or-nothing restart（RecreateGroupOnPodRestart/None/RecreateGroupAfterStart）；scale 子资源（HPA）；group-level rolling update（maxSurge/maxUnavailable）；gang scheduling（**v0.11.0+ native alpha**，Dynamo 尚未支持）；env LWS_LEADER_ADDRESS/LWS_GROUP_SIZE/LWS_WORKER_INDEX。
- **DisaggregatedSet**（`disaggregatedset.x-k8s.io/v1`，KEP-766）：**orchestrates 多个 LWS**（每 role→子 LWS，命名 `<ds>-<slice>-<rev>-<role>`，用 label 选勿硬编码名）；**2–10 role lockstep ratio-preserving rollout**；rolloutStrategy 默认 maxSurge 0/maxUnavailable 1（v1.0 改，原 1/0）；**scaling during rollout**（KEP-1022，Deferred/Immediate）；**subRoles**（KEP-960，Ordinal/Hash group identity，routing pool 分区）；slices（整拓扑复制独立副本）；**DisaggregatedSetRoleScaler**（KEP-849，per-role /scale，HPA/KEDA）；maxGroupRestarts/restartBackoff（KEP-820）；podTerminationPolicy Parallel/Sequential（KEP-956）；config API config.lws.x-k8s.io/v1。
- URL：lws.sigs.k8s.io/docs/；repo README.md、api/、keps/766/849/1022/960、site/content/en/docs/concepts/disaggregatedset/。

### 9.2 四平台 PD 编排形态对照 [C]
| 平台 | CRD/形态 | role 区分 | KV 传输接线 | 比例调节 |
| --- | --- | --- | --- | --- |
| **llm-d** | 单 InferencePool + DisaggregatedSet（或 2 LWS） | `llm-d.ai/role` 标签 + decode routing sidecar | NIXL（TCP 5600 side-channel）/ SGLang bootstrap 8998；RDMA device plugin/SR-IOV/DRA | per-role replicas（DisaggregatedSet）/ patch-prefill/decode；xPyD 8P(TP1)+2D(TP4) |
| **Dynamo** | DGD `subComponentType: prefill/decode` | operator+router 按 subComponentType | NIXL VRAM→VRAM；Grove/LWS 多节点 | prefill/decode 独立 replicas；Planner 自动；runtime xPyD（inference 8.4） |
| **AIBrix** | StormService→RoleSet→PodSet | role（prefill/decode）+ standard pod overflow | LMCache/NIXL（kvRole producer/consumer） | Pooled Mode role 独立伸缩 / Replica Mode 整 RoleSet；prompt bucketing |
| **KServe llmisvc** | LLMInferenceService spec.prefill + spec.template | llm-d 层 role | llm-d NIXL sidecar | spec.prefill.scaling 独立 WVA |
| **production-stack** | helm modelSpec prefill/decode + router | model label（--prefill/decode-model-labels） | LMCache NIXL sender/receiver port 55555 | replicaCount per modelSpec |

- **网络配置共性**：RDMA device plugin `rdma/ib`（每 pod 一个）/ SR-IOV VF `nvidia.com/sriov-rdma-vf` / DRA `dranet-rdma` DeviceClass（NIC 对齐 GPU PCIe root）/ GKE DRANET（hairpin+cross-rail）；TCP fallback 功能可用但 ~200–500× 慢；UCX_TLS 须按加速器配（cuda_ipc/cuda_copy vs maca_ipc/maca_copy vs rc_v）。
- **rollout/容错对照**：DisaggregatedSet lockstep ratio-preserving + revision-aware routing（llm-d screener pin revision）；AIBrix drain-before-delete；Dynamo scale-down 杀 in-flight（min_endpoint 兜底）+ 请求迁移；KServe force-stop 释放 GPU 保留 rollback。**inference 8.5 §4 grace period/请求迁移理论已交付，cluster 讲各平台 K8S 实现**。

## 10. 章节设计要点（cluster 维度增量）

1. **组织三轴**：①InferencePool/EPP 路由（GIE API + ext-proc 协议 + 各平台 scoring 实现对照）②LWS/DisaggregatedSet 工作负载编排（多节点 + PD 分离 + rollout）③serving autoscaling（HPA/KEDA/KPA/APA/EPP-metric/Planner/WVA + 冷启动账）。各平台（KServe/llm-d/Dynamo/AIBrix/production-stack）作为实现对照而非独立章。
2. **收敛叙事**：GIE InferencePool（GA）+ LWS/DisaggregatedSet 成标准底座；KServe llmisvc 构建在 llm-d 上；production-stack GIE 示例用 llm-d-router EPP；Dynamo 可选 GAIE。**「标准 API + 差异化 EPP/autoscaler」是 cluster 维度的核心洞察**。
3. **Dynamo 章严格守边界**（§6）：只讲 Operator/CRD/planes/Grove-LWS/Planner K8S/Global Router/迁移/DGDR；PrefillRouter 流程/KV 成本模型/planner 双模/NIXL 语义 recap inference 8.3/8.4/8.5 指针，不重推。
4. **冷启动账独立成节**（§8.3 数字表）：scale-to-zero 可行性 = 模型加载时间账，官方披露数字丰富（KServe/Dynamo/llm-d Pod Snapshot/ModelExpress），是 cluster 弹性章的数值脊柱。注意 [C] 官方实测 vs [B] 环境观测分级。
5. **autoscaling 不重推理论**：inference 8.5 已交付触发账（non-cached tokens/running requests/负载 vs 延迟/余量换 SLO）；cluster 讲 K8S 接线（ScaledObject/HPA behavior/recording rules/RoleScaler/PlannerConfig）+ llm-d SLO-aware 控制律（hysteresis/credit，这是 K8S 实现层增量）+ 实测 warmup 数字。
6. **PD 部署形态对照表**（§9.2）：四种 CRD 形态 + 网络配置共性 + rollout/容错对照，是 cluster「PD 如何在 K8S 落地」章的骨架。
7. **版本漂移坑**（写作须注）：GIE 生产 scoring 已迁 llm-d-router（lwepp 仅 round-robin）；InferenceModel 已移除（→llm-d InferenceObjective）；KServe 无内置 SGLang runtime；KServe llmisvc v1alpha2 storage；Dynamo Go EPP→Rust EPP（1.5.0+）；Dynamo docs latest=v1.6.2 滞后 release v1.7.0；llm-d WVA deprecated 转 KEDA+EPP（但 KServe 仍集成 WVA）；kgateway inference-extension 2.2 unsupported；EPP image 更名 llm-d-inference-scheduler→llm-d-router-endpoint-picker；**Grove repo NVIDIA/grove→ai-dynamo/grove、KAI NVIDIA/KAI-Scheduler→kai-scheduler/KAI-Scheduler（org 迁出，引用须用新 org）**。

## 11. 不确定项 / 残留

1. **KServe SGLang runtime（已销项）**：API contents 核实 **v0.14.0（10 runtime）与 v0.21.0（15 runtime）config/runtimes 均无 kserve-sglangserver**；docs 全版本 sitemap 零 sglang。**结论：SGLang 非 KServe 内置 ClusterServingRuntime**（调查清单「KServe vLLM/SGLang runtime」前提部分不成立）；SGLang 经 llm-d 层 / Dynamo / AIBrix / custom ServingRuntime 服务。KServe 内置 generative runtime = vLLM（kserve-vllmserver + huggingfaceserver vLLM backend）。
2. **WVA 命名/定位漂移**：llm-d architecture 标旧 multi-variant WVA deprecated（转 KEDA+EPP），但 COMPONENTS.md 仍列 llm-d-workload-variant-autoscaler 为 core（purpose「KEDA+EPP autoscaling」），KServe 0.21 llmisvc 仍集成 WVA（VariantAutoscaling CR→annotation-based discovery，release #5722）。**「WVA」指代需写作时澄清**：deprecated 的是 multi-variant optimizer 路线，repo/controller 仍在演进（**llm-d-workload-variant-autoscaler latest v1.0.0，2026-10-13，API 核实**——与 llm-d v1.0 同期，印证其转型为 KEDA+EPP autoscaler 而非消亡）。
3. **KServe llmisvc API 版本**：CRD v1alpha2 storage / v1alpha1 served（tarball 确认）；docs 示例 v1alpha1/v1alpha2 混用（release #5804 迁移中）。写作以 v1alpha2 为当前。
4. **Dynamo docs latest 滞后**：docs.nvidia.com/dynamo/latest=v1.6.2，release=v1.7.0；本报告用 v1.7.0 独立路径。compatibility.md 取的是 dev 版（含 v1.7.0 行）。
5. **生产数字口径**：llm-d v1.0 blog 生产数字（GKE/AWS/Tesla/IBM/TPU）均厂商自报，[C] 但注「厂商披露口径，非独立实测」；ModelExpress CoreWeave 数字明示「not official NVIDIA benchmark」→[B]。
6. **aibrix/kserve tarball 截断**：partial tarball 提取 config/crd/runtimes 前段成功（CRD/runtime 已核），python SDK 后段未达；SGLang 结论基于 config/runtimes 完整 kustomization + docs sitemap，非 SDK 全树。
7. **版本锚点（已销项）**：GIE v1.0.0 GA 2025-09-09 / llm-d-router v1.0.0 2026-10-16 / Grove v0.2.1-beta1 2026-11-11（ai-dynamo/grove）/ KAI v0.19.0 2026-11-11（kai-scheduler/KAI-Scheduler）/ KEDA v2.21.1 2026-11-15 / WVA v1.0.0 2026-10-13，均 API 核实（§12）。**Grove/KAI repo 已从 NVIDIA org 迁出**（写作引用须用新 org）。
8. **InferencePoolImport 多集群**：alpha（v1.1.0+），cluster 维度可作展望，非生产主线。

## 12. 引用清单（URL + 访问日期 2026-11-29 + repo@version）

### repo@version 锚点（API / ls-remote / tarball 核实）
| repo | tag | published | HEAD | 核实通道 |
| --- | --- | --- | --- | --- |
| kserve/kserve | v0.21.0 | 2026-09-25 | 3469069dcced | API + partial tarball |
| kubernetes-sigs/gateway-api-inference-extension | v1.6.2 | 2026-09-17 | f6274684049e | API + tarball |
| vllm-project/production-stack | vllm-stack-0.1.14 | 2026-11-07 | 405a2fa79992 | API + tarball |
| llm-d/llm-d | v1.0.0 | 2026-10-20 | 35a4fd1186d7 | API + tarball |
| ai-dynamo/dynamo | v1.7.0 | 2026-11-24 | d48216c0e234 | API + docs |
| vllm-project/aibrix | v0.8.0 | 2026-10-13 | e05f108debed | API + ls-remote + partial tarball |
| kubernetes-sigs/lws | v1.0.0 | 2026-10-16 | 207689c877d2 | API + ls-remote + tarball |
| kedacore/keda | v2.21.1 | 2026-11-15 | — | ls-remote tag + API |
| llm-d/llm-d-router | v1.0.0 | 2026-10-16 | — | API + env.sh pin |
| **ai-dynamo/grove**（原 NVIDIA/grove，已迁） | v0.2.1-beta1（latest）；Dynamo 1.7.0 req v0.2.0-beta1 | 2026-11-11 | — | API（-L follow redirect）+ release notes |
| **kai-scheduler/KAI-Scheduler**（原 NVIDIA/KAI-Scheduler，已迁） | v0.19.0（latest）；Dynamo 1.6.x req >=v0.17.0 | 2026-11-11 | — | API（-L）+ docs |
| llm-d/llm-d-workload-variant-autoscaler | v1.0.0 | 2026-10-13 | — | API（-L） |
| ai-dynamo/modelexpress | v0.8.0 | — | — | Dynamo release notes |

**GIE 版本史**（API releases 列表核实）：v0.1.0 2025-02-06 / v0.3.0 2025-04-02 / v0.5.0 2025-07-21 / **v1.0.0 GA 2025-09-09** / v1.1.0 2025-10-27（InferencePoolImport alpha）/ v1.5.0 2026-04-19（endpointPickerRef 转 optional）/ v1.6.0 2026-08-17 / v1.6.2 2026-09-17。
**Grove 描述**：「Kubernetes enhancements for Network Topology Aware Gang Scheduling & Autoscaling」；**KAI 描述**：「open source Kubernetes Native scheduler for AI workloads at large scale」。

### 官方 docs URL（均 2026-11-29 核实 200/有效内容）
**KServe**（kserve.github.io/website/docs/）：intro · concepts/architecture · concepts/architecture/control-plane · concepts/architecture/control-plane-llmisvc · concepts/resources/servingruntime · model-serving/generative-inference/llmisvc/{llmisvc-overview,llmisvc-configuration,llmisvc-dependencies,canary-rollout,autoscaling/llmisvc-autoscaling} · model-serving/generative-inference/{overview,autoscaling,multi-node,kvcache-offloading,modelcache/localmodel,modelcache/kernel-cache/overview,ai-gateway/envoy-ai-gateway} · model-serving/predictive-inference/autoscaling/{keda-autoscaler,kpa-autoscaler} · model-serving/predictive-inference/rollout-strategies/{canary,rollout-strategy-standard} · model-serving/storage/providers/oci

**GIE**（gateway-api-inference-extension.sigs.k8s.io/）：（index）· concepts/api-overview · api-types/inferencepool · api-types/inferencepoolimport · reference/spec · guides/implementers · implementations/gateways · concepts/conformance · faq

**production-stack**（docs.vllm.ai/projects/production-stack/en/latest/）：（index）· deployment/{helm,crd,gateway-inference-extension} · use_cases/{prefix-aware-routing,disaggregated-prefill,autoscaling-keda,sharing-kv-cache}

**llm-d**（llm-d.ai/）：docs/architecture · docs/architecture/router/{epp,scheduling,inferencepool,proxy,flow-control,latency-predictor} · docs/architecture/disaggregation/pd-disaggregation · docs/architecture/model-server-orchestration/{disaggregatedset,leaderworkerset} · docs/architecture/autoscaling/{keda-epp,slo-aware-keda,wva} · docs/architecture/kv-management/{kv-indexer,prefix-cache-aware-routing,kv-offloader,p2p-kv-cache-sharing} · docs/well-lit-paths/foundations/{pd-disaggregation,precise-prefix-cache-routing,tiered-prefix-cache,wide-expert-parallelism,optimized-baseline} · blog/llm-d-v1.0-state-of-the-art-inference-ready-for-day-2

**Dynamo**（docs.nvidia.com/dynamo/v1.7.0/，.md 后缀）：kubernetes/getting-started/introduction · kubernetes/installation/{install-dynamo,multinode-orchestration} · kubernetes/model-deployment/{introduction,deploy-with-dgd,expose-the-frontend,model-loading/fast-model-loading} · kubernetes/disaggregated-serving/overview · kubernetes/kv-aware-routing/{overview,using-gaie-with-dynamo} · kubernetes/auto-deployment/{overview,dynamo-planner} · kubernetes/fault-tolerance/request-migration · knowledge-base/concepts/architecture · knowledge-base/modular-components/planner/overview · knowledge-base/concepts/system-architecture/sidecar-backends · reference/compatibility（dev）

**AIBrix**（aibrix.readthedocs.io/latest/）：designs/{architecture,aibrix-gateway,aibrix-autoscaler,aibrix-kvcache-offloading-framework,aibrix-stormservice} · features/gateway-routing/{gateway-plugins,prefix-cache-aware-routing,pd-disaggregation} · features/model-serving/multi-node-inference；aibrix.github.io/posts/2026-10-12-v0.8.0-release/

**KEDA**（keda.sh/docs/2.21/）：concepts/scaling-deployments · reference/scaledobject-spec · scalers/prometheus

**LWS**（lws.sigs.k8s.io/docs/ + repo site/content/en/docs）：concepts/{leaderworkerset,disaggregatedset} · reference/{disaggregatedset.v1,leaderworkerset.v1,labels-annotations-and-environment-variables} · examples/disaggregatedset/autoscaling

### API reset 后补核（2026-11-29 14:51，全部销项）
- GIE releases 列表 → **v1.0.0 GA 2025-09-09**（版本史见上表）。
- llm-d/llm-d-router releases/latest → **v1.0.0（2026-10-16）**，与 env.sh pin 一致。
- **NVIDIA/grove → ai-dynamo/grove**（repo 迁移，API 301）latest **v0.2.1-beta1（2026-11-11）**；Dynamo 1.7.0 release notes req v0.2.0-beta1。
- **NVIDIA/KAI-Scheduler → kai-scheduler/KAI-Scheduler**（repo 迁移）latest **v0.19.0（2026-11-11）**。
- kedacore/keda releases/latest → **v2.21.1（2026-11-15）**。
- llm-d/llm-d-workload-variant-autoscaler releases/latest → **v1.0.0（2026-10-13）**。
- kserve/kserve contents/config/runtimes?ref=v0.14.0 → **10 runtime，无 sglang**；?ref=v0.21.0 → **15 runtime，无 sglang**（确认 SGLang 非 KServe 内置 runtime，v0.14 亦然）。
- **网络注**：background shell PATH 无 curl/python3/wc（anaconda PATH 未继承）→ 改 foreground + `/usr/bin/curl`；Grove/KAI/WVA repo 迁移须 `curl -L` follow 301。
