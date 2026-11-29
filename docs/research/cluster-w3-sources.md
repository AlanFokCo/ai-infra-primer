# cluster W3 research pass — P5/P6 证据记录（2026-11-29）

任务：cluster 维度 W3（P5 推理服务平台 5.1-5.4，5.2【重】 + P6 AI 网关 6.1-6.3，共 7 章）research pass。汇设计期 r5 报告关键锚点 + W3 补核销 P5/P6 章级 ⟨verify⟩（指定项：KServe v0.21.0 双轨 InferenceService v1beta1 / LLMInferenceService v1alpha2 建在 llm-d 上 + 内置 generative runtime 仅 vLLM 无 SGLang、GIE InferencePool GA v1.0.0 + lwepp 仅 round-robin 参考 / 生产 scoring 在 llm-d-router + InferenceModel→InferenceObjective、llm-d v1.0.0 DisaggregatedSet KEP-766 role→子 LWS、Dynamo v1.7.0 DGD nvidia.com/v1beta1 三平面 + multinode Grove+KAI 或 LWS+Volcano、KEDA v2.21.1 0↔1 / HPA 1↔N / CPU-mem 不支持 scale-to-zero、LWS v1.0.0、AIBrix v0.8.0 StormService、production-stack vllm-stack-0.1.14、ModelMesh archived 2026-04-14、冷启动数字 KServe LocalModelCache 15-20min→~1min / Dynamo 554GiB TP16 ~76min→~5min / llm-d GKE Qwen3-32B 4m37s→18.0s 15.4× / ModelExpress P2P 70.6GB 2.7s CoreWeave [B] / Dynamo RDMA vs TCP ~200-500×、WVA 命名漂移）。

- 主来源：`docs/research/cluster-design-r5-serving-gateway.md`（350 行，2026-11-29 一手核实）。spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 P5/P6 大纲 + 附录 verified 锚点汇总 + C 路审查记录（C-S2-1/C-S2-2）。
- **W3 补核日期统一 2026-11-29**：指定项全部 fresh 一手重核（GitHub API releases/latest ×13 + repo meta ×2 + releases/tags ×1 + contents/blob API 源码逐字 + 官方 docs curl 42 页原文提取），不凭记忆、不只看报告转述。r5 同日已核的非指定项（机制细节/生产数字）明确标注「采信 r5」。
- **Ruling（ledger 2026-11-29）**：writer 阶段（T2-T5 并行）**不改 `cluster/references.md`**（避 race）；P5/P6 全部既有锚点已在 W0 种入（21 条，§5），新锚与修正 flag 列表留 T7 closeout 回写（§5）。
- 产出：本文件（唯一）。未派 subagent；未改任何已有文件；未 git commit --amend。

## 1. r5 关键锚点汇总（W3 范围）

### 1.1 repo@version（W3 当日 GitHub API releases/latest 重核，全 200）

| repo | tag | release 发布 | W3 核实通道 | 备注 |
| --- | --- | --- | --- | --- |
| kserve/kserve | **v0.21.0** | 2026-09-25 | API 200 | HEAD **3469069dcced**（2026-11-27「add install script for 0.22.0-rc0」，W3 commits API 复核与 r5 一致，0.22 在途）；CNCF Incubating |
| kubernetes-sigs/gateway-api-inference-extension | **v1.6.2** | 2026-09-17 | API 200 | **v1.0.0 GA published 2025-09-09T00:04:35Z**（W3 releases/tags/v1.0.0 复核）；HEAD f6274684049e（r5 采信） |
| llm-d/llm-d | **v1.0.0** | 2026-10-20 | API 200 | **HEAD 漂 35a4fd1186d7→747748d4838b**（2026-11-29，W3 commits API；代码锚 pin v1.0.0 tag）；CNCF sandbox |
| llm-d/llm-d-router | **v1.0.0** | 2026-10-16 | API 200 | 与 llm-d env.sh pin 一致（W3 env.sh@v1.0.0 复核） |
| ai-dynamo/dynamo | **v1.7.0** | 2026-11-24 | API 200 | **HEAD 漂 d48216c0e234→9df376240cec**（2026-11-29，W3 commits API；代码锚 pin v1.7.0 tag）；docs latest=v1.6.2 滞后（W3 curl 复核仍旧） |
| vllm-project/aibrix | **v0.8.0** | 2026-10-13 | API 200 | HEAD e05f108debed（r5 ls-remote 采信） |
| vllm-project/production-stack | **vllm-stack-0.1.14** | 2026-11-07 | API 200 | helm Chart.yaml version **0.1.14**（W3 contents 复核）；HEAD 405a2fa79992（r5 采信） |
| kubernetes-sigs/lws | **v1.0.0** | 2026-10-16 | API 200 | HEAD 207689c877d2（r5 ls-remote 采信）；DisaggregatedSet types W3 contents 核（§1.3） |
| kedacore/keda | **v2.21.1** | 2026-11-15 | API 200 | cpu_memory_scaler.go W3 contents 核（§2.5） |
| ai-dynamo/grove | **v0.2.1-beta1** | 2026-11-11 | API 200（prerelease=False） | org 迁 NVIDIA/grove→ai-dynamo/grove（r5 -L 核实采信）；Dynamo 1.7.0 req v0.2.0-beta1（release notes，r5 采信） |
| kai-scheduler/KAI-Scheduler | **v0.19.0** | 2026-11-11 | API 200 | org 迁 NVIDIA/KAI-Scheduler→kai-scheduler/KAI-Scheduler（r5 -L 采信） |
| llm-d/llm-d-workload-variant-autoscaler | **v1.0.0** | 2026-10-13 | API 200 | WVA repo 仍演进（§2.9 命名漂移） |
| ai-dynamo/modelexpress | **v0.8.0** | **2026-11-13**（W3 新 pin 日期，r5 无日期） | API 200 | P2P weight loading；CoreWeave 数字在 llm-d guide（§2.8） |
| kserve/modelmesh | — | **archived=True** | API repo 200 | pushed **2026-04-14T16:02:50Z**（W3 复核，归档日吻合 r5/spec） |
| kserve/modelmesh-serving | — | **archived=True** | API repo 200 | pushed **2026-04-14T16:04:33Z**（W3 补核：controller repo 同日归档） |

### 1.2 官方 docs URL + HTTP（W3 curl 当日重核，除注明外全 200）

| URL | code | 用途 |
| --- | --- | --- |
| https://kserve.github.io/website/docs/intro | 200 | LocalModelCache「15–20 minutes to ~1 minute」逐字（§2.8） |
| https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview | 200 | 「Built on the foundation of llm-d」+ InferenceService 仅 basic single-node 逐字（§2.1） |
| https://kserve.github.io/website/docs/concepts/architecture/control-plane | 200 | Standard（HPA+可选 KEDA，LLM 推荐）vs Knative（KPA scale-to-zero）；「Scale-to-Zero (Knative Mode Only)」节标题逐字（§2.1） |
| https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-dependencies | 200 | 核心依赖 Gateway API + GIE + LWS；**仍列 InferenceModel/extensionRef（滞后 GIE v1，§4-4）** |
| https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/canary-rollout | 200 | weight 比例非百分比（9:1=90/10，9:9=50/50）逐字（§2.1） |
| https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling | 200 | 页题「Autoscaling LLMInferenceService with WVA」——KServe 0.21 仍集成 WVA（§2.9） |
| https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/keda-autoscaler | 200 | 「KEDA autoscaling is only supported in Raw deployment mode.」逐字（§2.5） |
| https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel | 200 | LocalModelCache 机制页（数字在 intro，§2.8） |
| https://kserve.github.io/website/docs/model-serving/generative-inference/ai-gateway/envoy-ai-gateway | 200 | 页题「Rate Limiting with AI Gateway」；BackendSecurityPolicy TPS token-per-second 逐字（§2.9） |
| https://gateway-api-inference-extension.sigs.k8s.io/ | 200 | 「lightweight EPP for conformance testing」+「use an existing one (such as llm-d-router)」逐字（§2.2） |
| https://gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/ | 200 | 「GA since v1.0.0」「graduated to v1 and is considered stable」+ endpointPickerRef v1.5.0 前 required 现 optional 逐字（§2.2） |
| https://gateway-api-inference-extension.sigs.k8s.io/faq/ | 200 | 迁移声明逐字：API+conformance→Gateway API repo / EPP+plugins+benchmarks→llm-d-router / BBR+Latency Predictor→llm-d 独立 repo（§2.2） |
| https://llm-d.ai/docs/architecture | 200 | 七域架构（定位句「above model servers」在 README，r5 采信） |
| https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation | 200 | 单 InferencePool + llm-d.ai/role=prefill/decode/prefill-decode + decode routing proxy sidecar 逐字（§2.3） |
| https://llm-d.ai/docs/architecture/model-server-orchestration/disaggregatedset | 200 | KEP-766 + 「orchestrates multiple LeaderWorkerSets」+ lockstep ratio-preserving 对照表逐字（§2.3；页注 automatically mirrored from LWS repo） |
| https://llm-d.ai/docs/api-reference | 200 | **无尾斜杠 200 / 带尾斜杠 404**（W3 实测漂移）；InferenceObjective llm-d.ai/v1（v1alpha2 deprecated）/InferenceModelRewrite llm-d.ai/v1alpha2 逐字（§2.2） |
| https://llm-d.ai/docs/architecture/autoscaling/keda-epp | 200 | 信号表 llm_d_epp_inflight_requests（默认，无需 Flow Control）/queue_size+request_running/pool_saturation 逐字（§2.5） |
| https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda | 200 | θ_up=0.55/θ_dn=0.40 + credit r/n + warmup ~2m15s→~100s（decode-warmup-patch.yaml）逐字（§2.5/§2.8） |
| https://llm-d.ai/docs/architecture/autoscaling/wva | 200 | 「Deprecated... no longer the recommended way... The recommended path is KEDA with EPP Metrics」逐字（§2.9） |
| https://docs.nvidia.com/dynamo/v1.7.0/knowledge-base/concepts/architecture.md | 200 | 三平面逐字（§2.4） |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/installation/multinode-orchestration.md | 200 | Grove 默认+KAI / Option 2 LWS+Volcano；**DS 路径需 LWS v0.10.0（新，§2.4）** |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/installation/install-dynamo.md | 200 | 「operator errors without Grove or LWS」+「TCP fallback has ~200-500x degradation」+「~98s TTFT vs ~200-500ms with RDMA」逐字（§2.4/§2.8） |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/model-deployment/deploy-with-dgd.md | 200 | **nvidia.com/v1beta1 spec.components 列表**（v1alpha1 是 spec.services map）逐字（§2.4） |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/disaggregated-serving/overview.md | 200 | subComponentType prefill/decode 示例——**页面仍用 nvidia.com/v1alpha1 services 形式（§4-1 漂移）** |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/model-deployment/model-loading/fast-model-loading.md | 200 | 554GiB/TP16 ~76min→~5min（~14×）Kimi-K2.7-Code 逐字（§2.8） |
| https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/auto-deployment/dynamo-planner.md | 200 | optimization_target throughput(默认)/latency/load/sla + 两层调优警告 + min_endpoint 表逐字（§2.4） |
| https://docs.nvidia.com/dynamo/latest/kubernetes/installation/install-dynamo.md | 200 | **latest 仍 v1.6.2**（W3 复核，版本字串 6 处 v1.6.2；引用须用 v1.7.0 独立路径） |
| https://keda.sh/docs/2.21/concepts/scaling-deployments/ | 200 | activation 0<->1 / scaling 1<->N / minReplicaCount>=1 恒 active 逐字（§2.5） |
| https://keda.sh/docs/2.21/reference/scaledobject-spec/ | 200 | pollingInterval 30/cooldownPeriod 300/initialCooldownPeriod 0/minReplicaCount 默认 0/maxReplicaCount 100/idleReplicaCount 只支持 0（HPA 限制）逐字（§2.5） |
| https://keda.sh/docs/2.21/scalers/cpu/ ; https://keda.sh/docs/2.21/scalers/memory/ | 200 | **页面无 scale-to-zero 显式注**——机制锚在源码 cpu_memory_scaler.go（§2.5） |
| https://aibrix.readthedocs.io/latest/designs/aibrix-stormservice.html | 200 | Replica/Pooled Mode + **Pooled autoscaling not yet supported（Issue #1260）警告逐字（§2.6 新发现）** |
| https://aibrix.readthedocs.io/latest/designs/architecture.html | 200 | 控制面/数据面（r5 同日采信，W3 复核可达） |
| https://docs.vllm.ai/projects/production-stack/en/latest/deployment/gateway-inference-extension.html | 200 | agentgateway + llm-d Router EPP；pin Gateway API v1.6.0/IE v1.5.0/agentgateway v1.4.1/llm-d Router v0.9.0 逐字（§2.6） |
| https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting | 200 | **token-based 限流一手 docs（新锚，§2.9）**；aigateway.envoyproxy.io 301→theagentrouter.ai |
| https://theagentrouter.ai/blog/envoy-ai-gateway-is-now-agent-router | 200 | 更名公告 2026-09-09（2026-09-10 入 AAIF）；CRD/API group 不改名逐字（§2.9） |
| https://knative.dev/docs/serving/autoscaling/ | 200 | KPA 默认 + scale-to-zero（条件性新锚 URL 可达性核实，§5） |
| https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/ | 200 | **HPAScaleToZero false Alpha 1.16–1.36 / true Beta 1.37–**（custom/external metrics only，§2.5/§4-15） |

r5 同日已核、W3 采信的 URL（不重复拉取）：KServe servingruntime/multi-node/kvcache-offloading/kernel-cache/oci、GIE implementers/gateways/conformance/inferencepoolimport、llm-d epp/scheduling/latency-predictor/kv-indexer/prefix-cache-aware-routing/wide-EP/tiered-prefix-cache/v1.0 blog、Dynamo sidecar-backends/planner overview/compatibility/request-migration/using-gaie-with-dynamo、AIBrix gateway/autoscaler/kvcache-offloading/multi-node、production-stack helm/crd/prefix-aware/disaggregated-prefill/autoscaling-keda/sharing-kv-cache、KEDA prometheus scaler、LWS site docs。**WebFetch 本轮被挡**（domain 验证失败，keda.sh 首试即拒）→ 全部改 curl（§7）。

### 1.3 file:line 锚点（W3 contents/blob API fresh 核，repo@version pin）

| repo@version | 文件 | 行 | 内容 |
| --- | --- | --- | --- |
| kserve/kserve@v0.21.0 | config/crd/full/llmisvc/serving.kserve.io_llminferenceservices.yaml（2.7MB，**blob API** 取，sha c8cf0b11db6d） | **L36/L25330-25331/L25351/L51142-51143** | versions：v1alpha1 served=true **storage=false**；v1alpha2 served=true **storage=true**（双版本并存，v1alpha2 为存储版） |
| kserve/kserve@v0.21.0 | 同上（v1alpha2 spec 段） | **L25516/L25551/L25577/L25766/L33765/L42786/L43215/L47003** | spec.model / parallelism / prefill（内含独立 scaling L25766）/ router / scaling / template / worker（§2.1） |
| kserve/kserve@v0.21.0 | config/runtimes/（目录 listing） | — | **15 个 runtime yaml + kustomization.yaml，无 kserve-sglangserver**（kserve-vllmserver/huggingfaceserver/huggingfaceserver-multinode 在列）；**v0.14.0 10 个 runtime yaml 亦无 sglang**（W3 双版本 contents 复核） |
| kserve/kserve@v0.21.0 | release body（releases/latest JSON） | — | 「feat: add canary traffic splitting to RawDeployment HTTPRoutes ... /pull/5912」逐字（Standard canary 新增实证） |
| kubernetes-sigs/gateway-api-inference-extension@v1.6.2 | pkg/lwepp/README.md | 全文 | 「minimal, lightweight reference implementation」+「**Simple Load Balancing: Performs basic round-robin load balancing across available pods in the target pool.**」+ conformance 专用 header 过滤（test-epp-endpoint-selection，「should not be present in production traffic」） |
| kubernetes-sigs/gateway-api-inference-extension@v1.6.2 | config/crd/bases/（目录 listing） | — | **仅 inference.networking.k8s.io_inferencepools.yaml + inference.networking.x-k8s.io_inferencepoolimports.yaml 两 CRD，无 InferenceModel**（移除实证） |
| kubernetes-sigs/gateway-api-inference-extension@v1.6.2 | config/crd/bases/inference.networking.k8s.io_inferencepools.yaml | **L6/L9/L19/L65/L70-71/L190/L356/L364** | bundle-version v1.6.2 / group inference.networking.k8s.io / v1 / failureMode **default FailClose**（enum FailOpen/FailClose）/ targetPorts **maxItems 8** / status.parents **maxItems 32** / storage true |
| llm-d/llm-d@v1.0.0 | guides/env.sh | **L11/L18/L25/L33/L36/L41-42/L45-46** | GATEWAY_API_VERSION=v1.6.2 / GAIE_VERSION=v1.6.2 / ROUTER_RELEASE_VERSION=v1.0.0 / LWS_VERSION="1.0.0" / ROUTER_CHART_VERSION=v1.0.0 / ROUTER_EPP_VERSION=v1.0.0 + image ghcr.io/llm-d/llm-d-router-endpoint-picker / **ROUTER_COORDINATOR_VERSION=v1.0.0 + llm-d-router-coordinator image（r5 未列，async-broker front door）** |
| llm-d/llm-d@v1.0.0 | guides/pod-snapshot/benchmark-results/vllm-qwen3-32b-h100.md | **L18/L26-28/L39-44/L51-54** | 「one measured data point, not a specification」/ cold 4m37s→restore 18.0s/15.4×/ 277.4s 分解 / restore 14.0s+4.0s（§2.8） |
| llm-d/llm-d@v1.0.0 | guides/modelexpress-p2p/benchmark-results/coreweave-h200-llama-3.3-70b.md | **L3/L17/L22-25/L33/L45-47** | 「**They are not official NVIDIA benchmark results.**」/ 70.6GB TP2 / P2P 2.7s @~210Gbps / NFS 22.6s / fastsafetensors 11.6s / NVMe 30.2s / MoE 211s vs ~2.0–2.5s（§2.8） |
| kubernetes-sigs/lws@v1.0.0 | api/disaggregatedset/v1/disaggregatedset_types.go | **L86/L92-95/L101/L165/L188/L196/L209/L225/L233/L242** | RoleScalingMode / **RoleScalingExternal「delegates replicas to an external autoscaler via an auto-created DisaggregatedSetRoleScaler named <disaggregatedset>-<role>」** / RoleScaling / DisaggregatedRoleSpec / SubRoles / DisaggregatedSetSpec / **Roles（每 role 一个子 LWS）** / Slices（整拓扑独立副本，改 Slices 不触发 rollout）；rollout 默认 **maxSurge 0（L170）/maxUnavailable 1（L178）**（v1.0 改，原 1/0，r5 采信） |
| ai-dynamo/dynamo@v1.7.0 | deploy/operator/api/v1beta1/common.go | **L27-42** | **ComponentType 严格 enum**：「In v1beta1 this is a strict enum. Unlike v1alpha1 (where `subComponentType` was used as a workaround for disaggregated serving), `prefill` and `decode` are first-class values... filter on the pod label `nvidia.com/dynamo-component-type`」+ Enum=frontend;worker;prefill;decode;planner;epp;lpx（**§4-1 关键纠正**） |
| ai-dynamo/dynamo@v1.7.0 | deploy/operator/api/v1beta1/dynamographdeployment_types.go | **L62** | `Components []DynamoComponentDeploymentSharedSpec`（v1beta1 组件列表形态） |
| ai-dynamo/dynamo@v1.7.0 | deploy/operator/（git trees API 全树，truncated=False） | — | operator 路径 **deploy/operator/**（非 deploy/dynamo/operator/，旧路径 404）；api/v1alpha1（含 dynamopoolrelay_types.go）/v1beta1（含 **dynamographdeploymentscalingadapter_types.go + lpx_types.go 新类型**）/**v1beta2（DGDR candidate/run，simulation-backed search）**；DynamoWorkerMetadata CRD deploy/operator/config/crd/bases/nvidia.com_dynamoworkermetadatas.yaml |
| kedacore/keda@v2.21.1 | pkg/scalers/cpu_memory_scaler.go | **L126-128** | 「// GetMetricsAndActivity no need for cpu/memory scaler and **always active for cpu/memory scaler**」→ `return nil, true, nil`（**CPU/mem 不支持 scale-to-zero 的源码实证**，§2.5；文件名是 cpu_memory_scaler.go 合一，非 cpu_scaler.go/memory_scaler.go 分立，后者 404） |
| vllm-project/production-stack@vllm-stack-0.1.14 | helm/values.yaml | **L577/L585/L630** | routingLogic enum **roundrobin（默认）/session/prefixaware/kvaware/disaggregated_prefill/disaggregated_prefill_orchestrated** / prefixMinMatchLength 0 / lmcacheControllerPort（kvaware 用） |
| vllm-project/production-stack@vllm-stack-0.1.14 | helm/Chart.yaml | version 行 | **0.1.14**；子依赖 kube-prometheus-stack 82.4.3 / prometheus-adapter 5.3.0 / k8s-aibom 1.5.1（condition 开关） |
| vllm-project/aibrix@v0.8.0 | config/crd/orchestration/（目录 listing） | — | **orchestration.aibrix.ai 六 CRD：stormservices/rolesets/podsets/rayclusterfleets/rayclusterreplicasets/kvcaches**（三层 StormService→RoleSet→PodSet 实证）；config/crd/ 根下 autoscaling/model/orchestration 三组（均 v1alpha1，r5 采信） |

r5 已核 file:line（采信，同日同版本）：production-stack src/vllm_router/routers/routing_logic.py L852 PrefixAwareRouter HashTrie（假设无 prefix cache eviction，chunk 128 字符）/L286 KvawareRouter（LMCache controller，kv_aware_threshold 2000）/L483 LoadAwareRouter/L1075 DisaggregatedPrefillRouter/L1118 Orchestrated；llm-d guides/pod-snapshot 与 modelexpress-p2p 其余细节；GIE pkg/lwepp RoundRobinPicker 类型名（W3 README 逐字已证 round-robin 语义，picker 代码行号采信 r5 tarball）；LWS keps/766/849/1022/960/956/820；Dynamo release notes v1.7.0（763 PR/150 contributors、Grove req v0.2.0-beta1、ModelExpress v0.8.0、DynamoPoolRelay 每 graph 2 active Relay）。

### 1.4 关键数值（W3 逐字重核 + r5 同日采信）

**冷启动账（5.2 数值脊柱，W3 全部 fresh 逐字，§2.8 详）**：
- KServe LocalModelCache：**15–20 min → ~1 min**（intro 逐字，[C] 文档声明无 methodology）。
- Dynamo fast-model-loading：**554 GiB/TP16 ~76 min → ~5 min（~14×）**（runai_streamer + Lustre striping；Kimi-K2.7-Code 1T-param/32B-active MoE native INT4，2×8×H100，AMLFS-Durable-Premium-500；[C] 官方实测）。
- llm-d GKE Pod Snapshot：**Qwen3-32B/H100 cold 4m37s（277.4s）→ restore 18.0s（15.4×）**；分解 image pull 4.0s / container+import 75.1s / download+load 129.8s（61.03 GiB，safetensors VRAM read 43.41s）/ engine init 72.4s（CUDA graph 9s/1.86 GiB）/ sleep 17.4s（offload 61.68 GiB 权重至 host RAM、弃 8.52 GiB KV、留 2.90 GiB）/ checkpoint+upload 33.2s（65.73 GiB/2104 objects）；至 snapshot Ready 共 5m28s（328.0s）；restore=14.0s+4.0s；「one measured data point, not a specification」，排除 node provisioning（[C] 官方 guide 实测）。
- ModelExpress P2P（CoreWeave H200+IB，Llama-3.3-70B TP2，70.6 GB/worker）：**P2P HBM→HBM 2.7s @ ~210 Gbps（~26 GB/s）**；default←NFS 22.6s（~3.1 GB/s）/ fastsafetensors←NFS 11.6s（~6.1 GB/s，no GDS）/ fastsafetensors←NVMe 30.2s（~2.3 GB/s，慢于 NFS nconnect=32）；total pod-Ready P2P 152s / fastsafetensors-NFS ~157s（engine init+compile 主导）；MoE Llama-4-Scout default NFS 211s（1047 expert tensors）/ P2P ~2.0–2.5s（57 GB/worker，~180–232 Gbps）；「not official NVIDIA benchmark results」→ **[B] 环境特定观测**（2026-05 采集）。
- Dynamo RDMA vs TCP disagg：**~200–500 ms vs ~98 s TTFT（~200–500× degradation）**（install-dynamo.md 逐字，[C]）。
- llm-d SLO-aware decode warmup：**~2m15s → ~100s**（torch-compile cache volume + fast startupProbe，slo-aware/decode-warmup-patch.yaml，[C] 官方 guide）。
- llm-d KV offloader load cached vs recompute up to 16×（r5 采信，[C] 文档声明）。

**其他关键数值（r5 同日采信，W3 抽核）**：llm-d SLO-aware 控制律 θ_up=0.55/θ_dn=0.40 + clamp C=2.0 + 45s 平滑 + scale-up credit c=r/n + HPA behavior scale-up max(100%,4 pods)/60s+30s stabilization、scale-down 1 pod/120s+180s window（W3 slo-aware-keda 页逐字复核 θ/credit/behavior/warmup）；KEDA+EPP 信号表（W3 复核）；Dynamo PlannerConfig ttft_ms 500/itl_ms 50/max_gpu_budget 8/min_endpoint 1（W3 planner 页复核 min_endpoint/prefill_min_endpoint/decode_min_endpoint/max_gpu_budget 表）；llm-d v1.0 blog 生产数字（GKE TTFT -35%+/prefix hit 35%→70%、AWS +70%、Tesla 3×、IBM 3000 agents/544 H100/~98% hit/~$0.11/M、TPU TTFT -85%+/2.4×）均**厂商自报 [C] 注「厂商披露口径，非独立实测」**（r5 采信，未重拉 blog）；llm-d xPyD 示例 gpt-oss-120b 8P(TP1)+2D(TP4)=16 GPU（r5 采信）；wide-EP DeepSeek-R1-0528 32×H200 每 DP rank 独立 port 8000-8007（r5 采信）。

## 2. W3 补核：指定项逐字证据

### 2.1 KServe v0.21.0 双轨 CRD + vLLM-only runtime（销 5.1 ⟨verify kserve⟩）

releases/latest API 200，v0.21.0 published 2026-09-25，prerelease=False。
- **双轨 CRD**（llmisvc-overview 页逐字）：「InferenceService: Remains the standard for Predictive AI」「LLMInferenceService: Dedicated to Generative AI with specialized optimizations」「**Can you use InferenceService for LLMs? Yes, but only for basic single-node deployments. Advanced features like prefill-decode separation, multi-node orchestration, and intelligent scheduling are not available**」。
- **建在 llm-d 上**（llmisvc-overview 逐字）：「**Built on the foundation of llm-d** — a production-ready framework for scalable LLM serving — LLMInferenceService delivers enterprise-grade capabilities...」。**P5→P6 seam 兑现**（llmisvc-dependencies 页）：核心依赖 Gateway API + GIE + LWS；「LLMInferenceService creates two core Gateway API resources: Gateway... HTTPRoute」「InferencePool has extensionRef pointing to the EPP (Endpoint Picker) service」+ spec.worker 多节点触发 LWS。**注：该页仍写 InferenceModel/extensionRef 旧名（§4-4）**。
- **API 版本**（CRD blob 核实，§1.3）：serving.kserve.io **v1alpha1 served/storage=false + v1alpha2 served/storage=true**；v1alpha2 spec 七字段 model/parallelism/prefill（含独立 scaling）/router/scaling/template/worker。写作以 **v1alpha2 为当前**（docs 示例混用，r5 §11-3 采信）。
- **内置 generative runtime 仅 vLLM**（W3 双版本 contents 复核）：v0.21.0 config/runtimes **15 yaml 无 kserve-sglangserver**；v0.14.0 **10 yaml 亦无**。kserve-vllmserver + kserve-huggingfaceserver（vLLM backend）+ multinode 在列。**SGLang 非 KServe 内置 ClusterServingRuntime**（C-S2-1/R5 纠正成立）；SGLang 走 llm-d 层（env.sh guide support 矩阵 MODEL_SERVER 含 vllm/sglang/trtllm/vllmomni，W3 复核）/Dynamo/AIBrix/custom ServingRuntime。
- **Knative vs Standard**（control-plane 页逐字）：Standard Deployment Mode (Recommended for LLMs)——Deployment/Service + Gateway API（recommended）/Ingress（limited）+「**HPA + Optional KEDA**」+ persistent connections/streaming 友好；Knative Mode——KPA + queue-proxy + activator + revision traffic splitting；节标题「**Scale-to-Zero (Knative Mode Only)**」——Standard 无 scale-to-zero/无 cold start/无 queuing（r5 对照表采信）。
- **canary**（canary-rollout 页逐字）：spec.router.route.group + weight；「**Weights are proportional, not percentages. v1 at 9 and v2 at 1 gives 90/10. v1 at 9 and v2 at 9 gives 50/50.**」；controller 发现 group 成员写 weighted backendRef（每版本一个 InferencePool）；对称无 primary/canary 之分。**Standard canary v0.21 新增**：release body「feat: add canary traffic splitting to RawDeployment HTTPRoutes ... /pull/5912」（W3 复核；predictive canary 页仅 serverless，docs 滞后注）。weight:0 dark deployment 瞬断警告/stop=true 释放 GPU 保留 rollback/group 成员同 model+LoRA set（r5 采信）。
- **ModelMesh archived**（§2.7）。

### 2.2 GIE InferencePool GA + lwepp vs llm-d-router + InferenceModel→InferenceObjective（销 6.1 ⟨verify gie⟩）

releases/latest API 200，v1.6.2 published 2026-09-17；**releases/tags/v1.0.0 published 2025-09-09T00:04:35Z**（GA 日期 W3 复核）。
- **InferencePool GA**（api-types/inferencepool 页逐字）：「**GA since v1.0.0**」「The InferencePool resource has been **graduated to v1 and is considered stable**.」；「**Until release v1.5.0, the InferencePool field endpointPickerRef was required. Currently, it is optional**」。CRD 实证（§1.3）：inference.networking.k8s.io/v1 storage=true、failureMode default FailClose、targetPorts MaxItems 8、status.parents MaxItems 32。InferencePoolImport inference.networking.**x-k8s.io**/v1alpha1（实验组，多集群 alpha v1.1.0+，r5 采信）。
- **lwepp 仅 round-robin 参考**（pkg/lwepp/README@v1.6.2 逐字）：「minimal, lightweight reference implementation of the Endpoint Picker (EPP)」+「**Simple Load Balancing: Performs basic round-robin load balancing across available pods in the target pool.**」+ conformance 专用 header 过滤「only intended for use in test environments... should not be present in production traffic」。index 页逐字：「In this repo, we provide a **lightweight EPP for conformance testing purposes**」「For production deployments, users and implementers should implement their own EPP or **use an existing one (such as llm-d-router)**」。
- **迁移声明**（FAQ 逐字）：「The APIs (InferencePool and InferencePoolImport) and the conformance test suite will be migrated into the **Gateway API repository**. The reference Endpoint Picker (EPP) server implementation, plugins, and benchmarks are being consolidated into the **llm-d-router repository**. The Body-Based Routing (BBR) and Latency Predictor packages are being extracted to their own standalone repositories under the llm-d organization.」+「this project now provides only a lightweight reference extension to support conformance testing」。**生产 prefix-cache/KV/queue scoring 在 llm-d-router**（llmd-router-repo 条目已录 Filter→Score→Pick + scorers 清单，r5 §5.2 采信）。
- **InferenceModel 已移除**（config/crd/bases listing 仅两 CRD，W3 实证）；priority/criticality 由 **llm-d InferenceObjective 承接**（llm-d.ai/docs/api-reference 逐字）：「InferenceObjective **llm-d.ai v1** Defines performance goals (priority, latency) for specific model workloads across pools. (**v1alpha2 is deprecated**)」+ InferenceModelRewrite llm-d.ai/v1alpha2（model name rewrite→traffic splitting/canary）。**URL 漂移：/docs/api-reference 无尾斜杠 200，带尾斜杠 404**（W3 实测）。
- ext-proc 协议（x-gateway-destination-endpoint header+dynamic_metadata 须一致否则 503/429、subset/fallback header）+ conformant gateways（Istio v1.28.0+/agentgateway/ACK/Higress/NGINX）+ conformance 三层（r5 §3.2/3.3 同日采信）。

### 2.3 llm-d v1.0.0 + DisaggregatedSet KEP-766（销 5.3 ⟨verify llm-d⟩）

releases/latest API 200，v1.0.0 published 2026-10-20；HEAD 漂 747748d4838b（2026-11-29，代码锚 pin tag）。
- **版本 pin**（guides/env.sh@v1.0.0，§1.3）：GATEWAY_API v1.6.2 / GAIE v1.6.2 / ROUTER v1.0.0 / LWS 1.0.0 / EPP image llm-d-router-endpoint-picker；**新增 ROUTER_COORDINATOR v1.0.0（llm-d-router-coordinator，async-broker front door）**。
- **单 InferencePool + role 标签**（pd-disaggregation 页逐字）：「Prefill and decode instances run as separate roles that are all part of the same InferencePool」；llm-d.ai/role=**prefill**（prefill-only）/**decode**（decode-capable）/**prefill-decode**（both）；「These pods have a **routing proxy sidecar** in front of the engine」；decode-profile/prefill-profile filter + decider（r5 §5.3 采信）；vLLM nixlv2 两阶段 max_tokens=1 / SGLang bootstrap 并发 / NIXL TCP 5600 side-channel / SGLang 8998 / NVLink 不能跨 pod（r5 采信）。
- **DisaggregatedSet KEP-766**（model-server-orchestration/disaggregatedset 页逐字，mirrored from LWS repo）：「DisaggregatedSet was introduced in **KEP-766** to address these multi-role, multi-resource serving patterns with a single, declarative Kubernetes resource」「**DisaggregatedSet does not replace LeaderWorkerSet — it orchestrates multiple LeaderWorkerSets**」；对照表「Rollout Ownership: DisaggregatedSet controller (**lockstep, ratio-preserving**)」「Scaling: **Independent per-role scaling & full topology slice scaling**」。**C-S2-2/R5 纠正成立**：旧「独立 Deployment/LWS」过时。
- **LWS v1.0.0 源码实证**（disaggregatedset_types.go@v1.0.0，§1.3）：Roles（每 role→子 LWS，命名 <ds>-<slice>-<rev>-<role>，r5 采信）/SubRoles（KEP-960）/Slices（整拓扑复制，改 Slices 不触发 rollout）/**RoleScalingExternal→auto-created DisaggregatedSetRoleScaler <ds>-<role>（KEP-849，/scale 子资源，HPA/KEDA target）**/rollout 默认 maxSurge 0/maxUnavailable 1（v1.0 改）/ScaleDownDuringRollout Deferred/Immediate（KEP-1022）。需 LWS controller v0.11.1+ enableDisaggregatedSet=true（r5 采信；llm-d env.sh LWS_VERSION=1.0.0 已满足）。
- 七域架构 + COMPONENTS.md core 组件 + InferenceObjective/InferenceModelRewrite/EndpointPickerConfig 自有 CRD + wide-EP rank-aware + KV offloading/P2P（r5 §5.1/5.4 采信）。**WVA deprecated 转 KEDA+EPP（§2.9）**。

### 2.4 Dynamo v1.7.0 DGD 三平面 + multinode（5.3；v1beta1 ComponentType 关键纠正）

releases/latest API 200，v1.7.0 published 2026-11-24；HEAD 漂 9df376240cec（2026-11-29）；docs latest=v1.6.2 滞后（W3 复核）。
- **三通信平面**（architecture.md 逐字）：**Discovery**——「Kubernetes with the Dynamo Operator: `DynamoWorkerMetadata` resources and `EndpointSlice` objects. The operator sets `DYN_DISCOVERY_BACKEND=kubernetes`」/「Local or bare metal: etcd by default... leases remove stale endpoints」；**Request plane**——「`DYN_REQUEST_PLANE`... `tcp` is the default and uses direct pooled connections. `nats` uses brokered request transport」+ codec msgpack/json；**Event plane**——「carries KV cache updates, worker telemetry... `DYN_EVENT_PLANE` selects `zmq` or `nats`. **ZMQ is the default**」；request/event 平面独立。
- **DGD API 形态（W3 关键纠正，§4-1）**：deploy-with-dgd.md 逐字「The examples use the **nvidia.com/v1beta1** API: `spec.components` is a list, and each component carries a standard Kubernetes `podTemplate`. (The older `nvidia.com/v1alpha1` API used a `spec.services` map...)」。**v1beta1 role 区分 = ComponentType 严格 enum**（common.go@v1.7.0 L27-42 逐字）：「Unlike v1alpha1 (where **`subComponentType` was used as a workaround** for disaggregated serving), **`prefill` and `decode` are first-class values**... filter on the pod label `nvidia.com/dynamo-component-type`」，Enum=frontend;worker;prefill;decode;planner;epp;lpx。**disaggregated-serving/overview.md 示例仍用 nvidia.com/v1alpha1 services map + subComponentType（docs 页滞后）**——spec §5 5.3「DGD subComponentType nvidia.com/v1beta1」措辞混版本，writer 须按 §4-1 口径写。
- **multinode**（multinode-orchestration.md 逐字）：「**Grove is the default and recommended orchestrator** for multinode deployments」+ gang 需 KAI Scheduler（Grove 默认 backend 标准调度器无 gang）；「**Option 2: LeaderWorkerSet**... Use an LWS release that serves `disaggregatedset.x-k8s.io/v1` (**the current Dynamo operator dependency is LWS `v0.10.0`**) when enabling DS; **the standard DCD pathway supports LWS `v0.7.0` or newer**」+「Gang Scheduling with Volcano」；「native gang scheduling is available in LWS v0.11.0 and later, but **Dynamo does not yet support this alpha feature**」；install-dynamo.md「**operator errors without Grove or LWS**」。版本矩阵页列至 1.6.x（KAI >=v0.17.0 / Grove >=v0.1.0-alpha.14），**无 1.7.x 行**——1.7.0 req Grove v0.2.0-beta1 以 release notes 为准（r5 采信）。DYNAMO_RANK/DYNAMO_LEADER_ADDRESS 可移植别名（r5 采信）。
- **Planner K8S 集成**（dynamo-planner.md 逐字）：两层调优——optimization_target **throughput（默认）/latency/load/sla**；「`optimization_target: throughput` and `enable_throughput_scaling` are **different knobs**... The second is a predictive scaling mechanism that **only runs under `optimization_target: sla`**」；「For throughput, latency, and load, the Planner **enables load-based scaling automatically and ignores ttft_ms/itl_ms**」；min_endpoint 默认 1 / prefill_min_endpoint、decode_min_endpoint 默认 null（覆盖 min_endpoint）/ max_gpu_budget 8。**scale-down 杀 in-flight（min_endpoint 兜底）**（r5 采信）。PlannerConfig 其余字段/advisory mode/KubernetesConnector（r5 §6.1 采信）。
- **CRD 全景**（git trees 实证，§1.3）：DGD/DCD/DGDR（v1beta2 candidate/run）/DynamoWorkerMetadata/DynamoPoolRelay（v1alpha1 types）/**DynamoGraphDeploymentScalingAdapter + LPX（v1beta1 新类型，r5 未列）**；operator 路径 deploy/operator/。GAIE 集成 Rust EPP（1.5.0+，Go deprecated）/Global Router/请求迁移 --migration-limit/DGDR profiler rapid ~30s vs thorough 2-4h（r5 §6.1 采信）。
- **边界判定**（r5 §6 采信，inference 8.4 §4 seam）：PrefillRouter 流程/KV-aware 成本模型公式/planner 双模结构 recap inference 8.4 不重推；NIXL 传输语义 recap inference 8.3/gpu；cluster 增量=Operator/CRD/planes/Grove-LWS/Planner K8S 接线/Global Router/迁移/DGDR。

### 2.5 KEDA v2.21.1 0↔1 / HPA 1↔N / CPU-mem 不支持 scale-to-zero + LWS（5.2）

releases/latest API 200，v2.21.1 published 2026-11-15。
- **两阶段**（scaling-deployments 页逐字）：「**Activation phase**: ...KEDA (operator) has to decide if the workload should be scaled from/to zero... based on the result of the scaler IsActive function and **only applies to 0<->1 scaling**」「**Scaling phase**: ...now it is the HPA controller who takes the scaling decisions... This phase applies the to **1<->N scaling**」「**If the minimum replicas is >= 1, the scaler is always active and the activation value will be ignored**」；activationThreshold 默认 0、大于才激活；force-activation annotation。
- **CPU/mem 不支持 scale-to-zero 源码实证**（cpu_memory_scaler.go@v2.21.1 **L126-128** 逐字）：「// GetMetricsAndActivity no need for cpu/memory scaler and **always active for cpu/memory scaler**」→ `return nil, true, nil`——**恒 active ⇒ 永不触发 0↔1 activation ⇒ 永不缩到 0**；HPA 经 Resource metrics 驱动 1↔N。**注：2.21 docs cpu/memory scaler 页无显式 scale-to-zero 注（W3 实测），机制锚以源码为准**；文件名 cpu_memory_scaler.go 合一（cpu_scaler.go/memory_scaler.go 分立路径 404）。
- **ScaledObject 默认**（scaledobject-spec 页逐字）：pollingInterval 30s / cooldownPeriod 300s（仅 scale-to-0 适用，r5 采信）/ initialCooldownPeriod 0 / **minReplicaCount 默认 0** / maxReplicaCount 100 / **idleReplicaCount「Due to limitations in HPA controller the only supported value for this property is 0」**；KEDA 生成并拥有 HPA（autoscaling/v2）；Prometheus scaler 直查无需 prometheus-adapter（r5 采信）；scalingModifiers 公式合并多 trigger。
- **KServe KEDA 仅 Raw**（keda-autoscaler 页逐字）：「**KEDA autoscaling is only supported in Raw deployment mode.**」；autoscalerClass=keda 每组件 ScaledObject/admission 拒绝无 autoScaling 声明/cooldownPeriod 300s（r5 §2.4 采信）。
- **llm-d KEDA+EPP**（keda-epp 页逐字）：信号表 in-flight load 默认 `llm_d_epp_inflight_requests`（**no Flow Control required**）/ queue depth `llm_d_epp_flow_control_queue_size`+`llm_d_epp_request_running` / pool saturation `llm_d_epp_flow_control_pool_saturation`；EPP metrics→Prometheus ServiceMonitor→KEDA→HPA→Deployment；scale-to-zero 时请求 buffer 在 EPP 内存队列、EPP 重启丢请求警告（W3 新见细节）。saturation/queue 信号仅 flowControl gate 开启时 emit（r5 采信）。
- **llm-d SLO-aware 控制律**（slo-aware-keda 页逐字）：θ_up=0.55/θ_dn=0.40；d=n+⌈n(s·c/θ_up−1)⌉（s>θ_up，credited）/n−⌊n(1−s/θ_dn)⌋（s<θ_dn，uncredited）/否则 hysteresis band；credit c=r/n（ready/provisioned，防 warmup 过扩）；scale-down uncredited；HPA behavior scale-up 100%/60s+30s stabilization、scale-down 1 pod/120s+180s window；warmup T_w（§2.8）。s_raw=max(P90 TTFT/S_ttft, P90 TPOT/S_tpot) recording rules 15s（r5 采信）。
- **LWS v1.0.0**（releases API 200，2026-10-16）：两层 StatefulSet/Ordinal vs Hash/exclusive topology/all-or-nothing restart/scale 子资源/gang v0.11.0+ native alpha（Dynamo 尚未支持）/DisaggregatedSet（§2.3）；K8S 1.34-1.37 tested（r5 §9.1 采信）。**DisaggregatedSetRoleScaler external scaling 需 spec.slices=1**（r5 采信）。
- **K8S HPAScaleToZero gate（W3 补核，T2 已注）**：kubernetes.io feature-gates 页逐字「HPAScaleToZero **false Alpha 1.16–1.36 / true Beta 1.37–**」+「Enables setting **minReplicas to 0** for HorizontalPodAutoscaler resources **when using custom or external metrics**」——「HPA 1↔N 不做 scale-to-zero」是默认口径；1.37 起 beta 默认开允许 HPA 直缩 0（**仅 custom/external metrics，resource cpu/mem 不适用**，与 KEDA cpu/mem always-active 不矛盾）。5.2 须区分默认行为与新 gate（§4-15）。
- **Dynamo Planner / AIBrix HPA/KPA/APA+optimizer / WVA**（§2.4/§2.6/§2.9）；inference 8.5 触发账理论 recap 不重推，cluster 增量=K8S 接线+实测数字。

### 2.6 AIBrix v0.8.0 StormService + production-stack vllm-stack-0.1.14（销 5.4 ⟨verify⟩×2）

**AIBrix**（releases/latest API 200，v0.8.0 published 2026-10-13）：
- **三层 CRD 实证**（config/crd/orchestration listing@v0.8.0）：orchestration.aibrix.ai **stormservices/rolesets/podsets**/rayclusterfleets/rayclusterreplicasets/kvcaches 六 CRD（均 v1alpha1）；model.aibrix.ai（ModelAdapter/ModelClaim/ModelWarmup）/autoscaling.aibrix.ai（PodAutoscaler）两组（r5 tarball 采信）。
- **Replica vs Pooled Mode**（stormservice 页逐字）：「**Replica Mode treats each RoleSet as an independent replica of the service.** If you already know P/D ratio, you can directly configure the RoleSet and replicate it」；「**Pooled Mode views each role within a RoleSet as part of a shared pool.** In this mode, each role is supposed to be independently scalable」；「The /scale subresource still exists, but **scaling spec.replicas above 1 is rejected when spec.mode is Pooled**」。**⚠️ W3 新发现（r5 未载）**：「**Warning: Pooled mode autoscaling (independent scaling of each role) is not yet supported. See Issue #1260**... As an alternative, you can adjust replicas of each role in the RoleSet spec.」——writer 须带此 caveat（§4-3）。
- drain-before-delete（aibrix.ai/draining=true）/Rolling/Inplace update/Volcano gang 集成/Replica Mode RoleSet 独立副本（r5 §7.3 采信）；distributed inference 两路径 KubeRay RayClusterFleet vs native StormService；KV offloading L1 DRAM+L2 InfiniStore/HPKV/Vineyard；gateway plugins（least-request-top-k/least-kv-cache/load-balance/prefix-cache KV sync ZMQ/vtc-basic/slo/session-affinity Redis-backed）+ PD routing standard pod overflow + prompt-length bucketing；ModelClaim idle sleep/wake（exp）（r5 §7 采信）。
- **autoscaler**：HPA/KPA/APA + optimizer-based；v0.8 scheduled replica bounds + predictive autoscaling API（r5 §7.4 采信）。

**production-stack**（releases/latest API 200，vllm-stack-0.1.14 published 2026-11-07）：
- helm Chart.yaml **0.1.14**（W3 contents 核）；子依赖 kube-prometheus-stack 82.4.3/prometheus-adapter 5.3.0/k8s-aibom 1.5.1。
- **routingLogic enum**（values.yaml@vllm-stack-0.1.14 **L577** 逐字）：roundrobin（默认）/session/prefixaware/kvaware/disaggregated_prefill/disaggregated_prefill_orchestrated；prefixMinMatchLength 0（L585）；lmcacheControllerPort（L630，kvaware 用）。PrefixAwareRouter HashTrie（routing_logic.py L852，假设无 eviction，chunk 128 字符）/KvawareRouter LMCache controller HashRing（L286）（r5 采信）。
- **GIE 集成**（gateway-inference-extension 页逐字）：「Client -> agentgateway -> HTTPRoute -> InferencePool -> llm-d Router EPP -> vLLM pod」；「The example pins **Gateway API v1.6.0, Inference Extension v1.5.0, agentgateway v1.4.1, and llm-d Router v0.9.0**」（W3 复核与 r5 一致）；kgateway 迁移注（2.2 unsupported，extensionRef→endpointPickerRef，移除 InferenceModel）（r5 采信）。
- operator CRD production-stack.vllm.ai/v1alpha1 VLLMRuntime/VLLMRouter/CacheServer/LoraAdapter；LMCache 共享 KV + disaggregated-prefill kvRole producer/consumer + nixlPeerPort 55555；KEDA chart v0.1.11+（r5 §4 采信）。

### 2.7 ModelMesh archived（5.1 历史注）

W3 API repo meta：**kserve/modelmesh archived=True**（pushed 2026-04-14T16:02:50Z）+ **kserve/modelmesh-serving archived=True**（pushed 2026-04-14T16:04:33Z，W3 补核 controller repo 同日归档）。归档日 2026-04-14 与 r5/spec 附录吻合。5.1 模型注册与存储节作**历史注**（多模型高密度 serving 先驱，归档后不再演进；现役路径 KServe llmisvc/production-stack/AIBrix ModelClaim）。

### 2.8 冷启动数字账（5.2 数值脊柱，全 fresh 逐字）

| 来源（W3 核实通道） | 场景 | 数字 | grade |
| --- | --- | --- | --- |
| KServe intro（curl 逐字） | LocalModelCache node NVMe 预拉 | 「Reduce LLM startup time from **15–20 minutes to ~1 minute**」 | [C] 文档声明（无 methodology） |
| Dynamo fast-model-loading.md（curl 逐字） | **Kimi-K2.7-Code**（1T-param/32B-active MoE native INT4）554 GiB/TP16，2×8×H100，AMLFS-Durable-Premium-500 | 「cut weight load from **~76 min to ~5 min (~14×)** with no re-download」（runai_streamer + Lustre stripe_count=-1，先设目录 default 再下载或 lfs migrate） | [C] 官方实测 |
| llm-d guides/pod-snapshot/.../vllm-qwen3-32b-h100.md@v1.0.0（contents 逐字） | Qwen3-32B/H100，GKE a3-highgpu-1g v1.36.4-gke.1082000，gVisor sandbox，Spot，Image Streaming，vLLM v0.26.0，gpu-mem-util 0.90/max-model-len 8192 | cold **4m37s（277.4s）→ restore 18.0s（15.4×）**；分解见 §1.4；至 snapshot Ready 5m28s（328.0s=277.4+17.4+33.2）；「**one measured data point, not a specification**」；排除 node provisioning | [C] 官方 guide 实测 |
| llm-d guides/modelexpress-p2p/.../coreweave-h200-llama-3.3-70b.md@v1.0.0（contents 逐字） | Llama-3.3-70B-Instruct TP2，CoreWeave 8×H200+IB，VAST-backed NFS，2026-05 | **P2P HBM→HBM 70.6GB 2.7s @~210Gbps（~26GB/s）**；default←NFS 22.6s/fastsafetensors←NFS 11.6s（no GDS）/fastsafetensors←NVMe 30.2s（慢于 NFS nconnect=32）；pod-Ready 152s（P2P）/~157s（fastsafetensors）；MoE Scout default NFS 211s（1047 expert tensors）/P2P ~2.0–2.5s；「**They are not official NVIDIA benchmark results.**」；NFSoRDMA proto=rdma mount DeadlineExceeded；MXFP4 fastsafetensors 挂 0% | **[B] 环境特定观测** |
| Dynamo install-dynamo.md（curl 逐字） | RDMA vs TCP disagg fallback | 「**~98s TTFT vs ~200-500ms with RDMA**」+「TCP fallback has **~200-500x degradation**」 | [C] 官方文档 |
| llm-d slo-aware-keda（curl 逐字） | decode warmup | 「A torch-compile cache volume + a fast startupProbe took our pod-ready time from **~2m15s to ~100s**」（decode-warmup-patch.yaml） | [C] 官方 guide |

**机制清单**（r5 §8.3 采信）：LocalModelCache/LocalModelNamespaceCache/KernelCache（compile artifact OCI）/Modelcar（特定 tag IfNotPresent）/ModelExpress P2P（seed HF download + receiver HBM pull，--load-format mx，server 仅 metadata broker）/GKE Pod Snapshot（gVisor checkpoint/restore + sleep(level=1)/wake_up，单 GPU TP=1，CRIU platform-agnostic WIP）/runai_streamer/fastsafetensors/Lustre striping/shared PVC RWX。**5.2 break-even 账（I*=t_cold+P/(u·n)，C 路重推导 PASS）用本表数字，逐行带配置禁横比**（Pod Snapshot 单数据点/ModelExpress [B]/KServe 无 methodology 三口径分离）。

### 2.9 WVA 命名漂移 + Envoy AI Gateway→Agent Router（5.2/6.3）

**WVA**（W3 双源复核）：
- llm-d docs wva 页逐字：「**Deprecated. The Workload Variant Autoscaler is deprecated and is no longer the recommended way to autoscale llm-d workloads.** It is retained here as a design reference for existing deployments; expect no new features, and plan a migration. **The recommended path is KEDA with EPP Metrics**」；「WVA is deprecated; the target is the KEDA + EPP path. There is no automated conversion... WVA computes one desired replica count per variant globally, while KEDA + EPP scales each Deployment against its own EPP signal」；VA CRD→HPA+wva_desired_replicas metric 迁移（历史节）。
- **但 KServe 0.21 仍集成 WVA**：llmisvc-autoscaling 页题「**Autoscaling LLMInferenceService with WVA**」（W3 curl 复核）；spec.scaling→VariantAutoscaling CR→HPA/KEDA pass-through wva_desired_replicas target=1（r5 §8.2 采信）。
- **repo 仍演进**：llm-d/llm-d-workload-variant-autoscaler **v1.0.0**（2026-10-13，W3 API 复核，与 llm-d v1.0 同期）。**写作口径**：deprecated 的是 llm-d 侧 multi-variant optimizer 路线（转 KEDA+EPP），WVA controller/repo 仍在演进且 KServe 0.21 仍集成——「WVA」指代须澄清，不可写成「WVA 已死」。
- **Envoy AI Gateway→Agent Router（W3 新发现，r5 未载）**：aigateway.envoyproxy.io **301→theagentrouter.ai**；更名公告（2026-09-09，blog 逐字）：「On 10 September, **Agent Router, previously Envoy AI Gateway, officially joins the Agentic AI Foundation**. Same code. Same maintainers. New home.」「**Nothing you deploy is renamed. The product name changes in prose only.** CRDs and API group stay as they are. **AIGatewayRoute, AIServiceBackend, BackendSecurityPolicy, and the aigateway.envoyproxy.io API group are not being renamed.** The CLI is still aigw, and the envoy-ai-gateway-system namespace stays the same.」docs 版本 1.3。**KServe 0.21 docs 仍称「Envoy AI Gateway」**（prose 滞后，同 WVA 模式）。6.3 token-based 限流一手锚 = theagentrouter.ai usage-based-ratelimiting 页（§5 新锚 flag）。

## 3. P5/P6 章级 ⟨verify⟩ 销项表（spec §5 全量 + brief 指定项，全销）

| 章 | spec 标记 | 指定项 | W3 销项证据 | 状态 |
| --- | --- | --- | --- | --- |
| 5.1 | 锚点 kserve/kserve（教学参照 ⟨verify⟩） | KServe 双轨/runtime/canary/ModelMesh | releases v0.21.0（2026-09-25）；CRD blob v1alpha1 served/v1alpha2 storage + spec 七字段；「Built on the foundation of llm-d」逐字；v0.21 15 runtime/v0.14 10 runtime 均无 sglang；canary weight 比例逐字 + #5912 release body；ModelMesh 双 repo archived=True（2026-04-14） | **销** |
| 5.3 | 锚点 llm-d/llm-d（教学参照 ⟨verify⟩） | llm-d DisaggregatedSet | releases v1.0.0（2026-10-20）；env.sh pin 逐字；单 InferencePool+role 标签+sidecar 逐字；KEP-766「orchestrates multiple LeaderWorkerSets」+lockstep ratio-preserving 逐字；lws types Roles/Slices/RoleScaler External 源码 | **销** |
| 5.4 | 内容 production-stack ⟨verify⟩ | router/helm/LMCache | releases vllm-stack-0.1.14（2026-11-07）；Chart.yaml 0.1.14；values.yaml L577 六 routingLogic；GIE 页 agentgateway+llm-d Router EPP 四 pin 逐字 | **销** |
| 5.4 | 内容 AIBrix ⟨verify⟩ + 锚点 vllm-project/aibrix（教学参照 ⟨verify⟩） | StormService/KV offloading/gateway plugins | releases v0.8.0（2026-10-13）；config/crd/orchestration 六 CRD listing（stormservices/rolesets/podsets 在列）；Replica/Pooled Mode 逐字 + **Pooled autoscaling not yet supported（Issue #1260）caveat** | **销** |
| 6.1 | 锚点 kubernetes-sigs/gateway-api-inference-extension（教学参照 ⟨verify⟩） | GIE GA/EPP/lwepp | releases v1.6.2（2026-09-17）+ releases/tags/v1.0.0（**2025-09-09** GA）；「graduated to v1 and is considered stable」逐字；lwepp README round-robin 逐字；FAQ 迁移声明逐字；CRD listing 无 InferenceModel；InferenceObjective llm-d.ai/v1 逐字 | **销** |

**brief 指定项中无 spec 章级 ⟨verify⟩ 标记但要求复核者**（均已 fresh 核）：KEDA v2.21.1 0↔1/HPA 1↔N/CPU-mem always-active 源码（§2.5，5.2）、LWS v1.0.0（§2.3/§2.5，5.2/5.3）、Dynamo v1.7.0 三平面+Grove-LWS multinode+DGD v1beta1（§2.4，5.3）、冷启动五组数字（§2.8，5.2）、WVA 命名漂移（§2.9，5.2）、ModelMesh archived（§2.7，5.1）。5.2/6.2/6.3 锚点行无 ⟨verify⟩ 标记（spec 已 verified），其支撑锚点（keda-docs/k8s-hpa/lws-repo/gie-docs/production-stack-docs/envoy-rate-limit-docs）W3 一并复核可达；6.3 token-based 限流补 Agent Router 一手 docs（§2.9 新锚）。

## 4. 版本漂移注与跨源分歧（writer 必读）

1. **Dynamo DGD role 区分 API 版本混（W3 关键纠正）**：spec §5 5.3「DGD subComponentType nvidia.com/v1beta1」混版本——**subComponentType 是 v1alpha1 workaround**（services map 形态）；**v1beta1 用 ComponentType 严格 enum，prefill/decode 一等值**（`type: prefill`/`type: decode`，components 列表形态，pod label nvidia.com/dynamo-component-type）。common.go@v1.7.0 L27-42 逐字为权威。**disaggregated-serving/overview.md 示例页仍用 v1alpha1**（docs 滞后）。writer 讲 v1beta1 现行形态 + v1alpha1 历史注，勿把 subComponentType 写成 v1beta1 字段（spec 锁定不改，沿 W2「三 CRD→四 CRD writer 用四」先例）。
2. **Dynamo multinode LWS 双路径（W3 新见）**：DS（DisaggregatedSet）路径需 LWS **v0.10.0**（operator 依赖，serves disaggregatedset.x-k8s.io/v1）；标准 DCD 路径 LWS **v0.7.0+**；LWS native gang alpha（v0.11.0+）Dynamo 尚未支持。版本矩阵 docs 页列至 1.6.x，1.7.0 Grove req v0.2.0-beta1 以 release notes 为准（r5）。Grove/KAI 引用须用新 org（ai-dynamo/grove、kai-scheduler/KAI-Scheduler）。
3. **AIBrix Pooled Mode autoscaling 尚未支持（W3 新发现）**：docs 警告「Pooled mode autoscaling (independent scaling of each role) is **not yet supported**. See Issue #1260」；spec.mode=Pooled 时 spec.replicas>1 被拒；替代=手动调 RoleSet spec 各 role replicas。r5/spec「Pooled Mode role 独立伸缩」是**设计意图**，writer 须带「截至 v0.8.0 自动伸缩未落地」caveat，勿写成已实现能力。
4. **KServe llmisvc-dependencies 页滞后 GIE v1**：仍列「InferenceModel: Defines model metadata and criticality」+「extensionRef」旧名——GIE v1.6.2 已移除 InferenceModel（CRD listing 实证）、v1 字段名 endpointPickerRef。writer 引该页依赖结构（Gateway API+GIE+LWS）时须注旧名滞后，InferenceModel 语义以 llm-d InferenceObjective 为准（§2.2）。
5. **Envoy AI Gateway→Agent Router（W3 新发现）**：产品名 2026-09-10 起 Agent Router（AAIF），aigateway.envoyproxy.io 301→theagentrouter.ai；**CRD/API group/CLI/namespace 不改名**（AIGatewayRoute/AIServiceBackend/BackendSecurityPolicy/aigateway.envoyproxy.io group/aigw/envoy-ai-gateway-system）。KServe 0.21 docs 仍称 Envoy AI Gateway（prose 滞后）。6.3 引 token 限流 docs 用新站 + 注更名；5.1 KServe 集成节同理。
6. **WVA 命名漂移**（§2.9）：llm-d deprecated（转 KEDA+EPP）≠ repo 消亡（v1.0.0 2026-10-13 仍演进）≠ KServe 0.21 仍集成（llmisvc-autoscaling 页题 with WVA）。三处指代须澄清。
7. **KEDA CPU/mem scale-to-zero 机制锚在源码非 docs**：2.21 cpu/memory scaler 页无显式注；cpu_memory_scaler.go L126-128「always active」⇒ 恒不触发 activation ⇒ 不缩 0。writer 引源码锚 + 0↔1/1↔N 两阶段 docs 逐字，勿写「docs 说不支持」（docs 无此句）。文件名 cpu_memory_scaler.go 合一。
8. **llm-d api-reference URL 尾斜杠**：/docs/api-reference 200，/docs/api-reference/ 404（W3 实测）。refs llmd-docs 补 URL 须无尾斜杠。
9. **HEAD 漂移（代码锚 pin tag）**：llm-d main 747748d4838b / dynamo main 9df376240cec（均 2026-11-29，越过 r5 记录的 HEAD）；kserve HEAD 3469069dcced 无漂（0.22.0-rc0 在途）。v1.0.0/v1.7.0/v0.21.0 tag 仍最新 release。
10. **Dynamo docs latest=v1.6.2 滞后 release v1.7.0**（W3 复核仍旧）：引用用 v1.7.0 独立路径（.md 后缀取干净 markdown）；operator 源码路径 **deploy/operator/**（deploy/dynamo/operator/ 404）。v1beta1 新类型 ScalingAdapter/LPX、DGDR v1beta2 candidate/run（r5 未列，可选讲）。
11. **modelexpress v0.8.0 release 日期 2026-11-13**（W3 新 pin，r5 无日期）；CoreWeave 数字在 **llm-d repo guide**（非 modelexpress repo），[B] 环境观测，引用锚 llmd-repo guide 路径。
12. **冷启动数字三口径分离禁横比**：KServe 15-20min→~1min [C] 文档声明无 methodology / Dynamo 554GiB ~76→~5min [C] 官方实测（特定存储栈）/ Pod Snapshot 277.4s→18.0s [C] 单数据点（GKE gVisor Spot 特定配置，「not a specification」）/ ModelExpress 2.7s [B] CoreWeave 环境观测（「not official NVIDIA benchmark」）/ RDMA vs TCP ~200-500× [C] 文档。逐行带配置；break-even 账（5.2【重】）选数字须注口径。
13. **production-stack GIE 示例 pin 与 llm-d env.sh pin 不同**：production-stack 示例 Gateway API v1.6.0/IE v1.5.0/agentgateway v1.4.1/llm-d Router v0.9.0（示例 pin，较旧）；llm-d v1.0.0 env.sh GATEWAY_API/GAIE v1.6.2/ROUTER v1.0.0。两者并存不矛盾（示例 vs 主线），writer 勿混。
14. **llm-d SLO-aware 公式口径**：W3 复核页以 smoothed saturation s 为信号（θ_up/θ_dn/credit 逐字）；r5 §8.2 s_raw=max(P90 TTFT/S_ttft, P90 TPOT/S_tpot) 是 SLO 信号推导层（同日采信）。writer 引控制律以 docs 页逐字为准，recap inference 8.5 触发账不重推。
15. **HPA scale-to-zero 默认口径 vs K8S 1.37 新 gate（W3 补核）**：「HPA 1↔N、0↔1 归 KEDA activation」是默认行为；**HPAScaleToZero beta 1.37 默认 true**（alpha 1.16–1.36 默认 false），允许 HPA minReplicas=0 **仅 custom/external metrics**（resource cpu/mem 不适用）。5.2 写「HPA 不做 scale-to-zero」须带版本/gate 限定（T2 commit 6e9e870 已注此漂移）；KEDA 0↔1 activation 与 HPA 直缩 0 是两条路径，勿混。

## 5. T7 closeout flag 列表（references.md 回写准备，本 pass 未改 refs）

W0 已种 P5/P6 锚点 21 条（kserve-docs/kserve-repo/keda-docs/k8s-hpa/llmd-docs/llmd-repo/dynamo-docs/dynamo-repo/production-stack-docs/production-stack-repo/aibrix-docs/aibrix-repo/vllm/memserve/grove-repo/kai-scheduler-repo/gie-docs/gie-repo/llmd-router-repo/gateway-api-docs/envoy-rate-limit-docs）+ 跨 Part 共享 lws-repo（P2，被引 2.3/3.1/5.2/5.3）/drf+kueue-docs（P2，6.3 recap）。下列新锚/修正留 T7：

**新锚（T7 据 writer 实际引用裁定）**：

| # | 条目 key（建议） | 内容 | 依据 |
| --- | --- | --- | --- |
| N-1 | **agent-router-docs**（推荐新立，6.3 token 限流唯一一手 docs） | Agent Router（formerly Envoy AI Gateway，2026-09-10 入 AAIF）usage-based rate limiting docs：token-based 限流（Envoy Gateway Global Rate Limit API；input/output/total token metadata；x-ai-eg-model header；CEL 自定义 token cost；**token 响应完成后计费**，超限 429；QuotaPolicy provider 预算 vs usage-based per-client allowance）+ 更名公告（CRD/API group 不改名）。URL https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting ; https://theagentrouter.ai/blog/envoy-ai-gateway-is-now-agent-router 。[C]，W3 curl 200 逐字。现 envoy-rate-limit-docs 是 Envoy request-based HTTP filter，token-based 语义不同 | §2.9 / §4-5 |
| N-2 | wva-repo（条件性） | llm-d/llm-d-workload-variant-autoscaler v1.0.0（2026-10-13，W3 API 200）；若 5.2 深引 WVA controller/CRD 立条目（教学参照）；若仅 llmd-docs/kserve-docs 条目内一句注则不必新立 | §2.9 |
| N-3 | modelexpress-repo（条件性） | ai-dynamo/modelexpress v0.8.0（2026-11-13，W3 API 200）；若 5.2 引 repo 本体立条目；CoreWeave 数字锚在 llmd-repo guide（F-3），通常不必新立 | §1.1 / §2.8 |
| N-4 | knative-docs（条件性） | knative.dev/docs/serving/autoscaling/（W3 curl 200，KPA 默认+scale-to-zero）；若 5.2 直引 Knative KPA docs 立条目 [C]；若经 kserve-docs 转述则不必 | §1.2 |
| N-5 | kserve-modelmesh 注（条件性，倾向不新立） | modelmesh + modelmesh-serving 双 repo archived=True（2026-04-14，W3 API）；5.1 历史注宜并入 kserve-docs/kserve-repo 条目注，不必独立条目 | §2.7 |

**既有条目修正/增补**：

| # | 条目 key | flag 内容 | 依据 |
| --- | --- | --- | --- |
| F-1 | kserve-docs | 补 URL canary-rollout/llmisvc-dependencies/localmodel/ai-gateway/envoy-ai-gateway；**注 llmisvc-dependencies 页仍列 InferenceModel/extensionRef 旧名（滞后 GIE v1）**；Envoy AI Gateway 更名 Agent Router 注 | §2.1 / §4-4 / §4-5 |
| F-2 | kserve-repo | 补 LLMISVC CRD blob 锚（config/crd/full/llmisvc/serving.kserve.io_llminferenceservices.yaml，v1alpha1 L25330 served/storage=false、v1alpha2 L51142 storage=true、spec 七字段行号）；v0.14.0 10 runtime W3 复核注 | §1.3 / §2.1 |
| F-3 | llmd-repo | 补 guides/pod-snapshot/benchmark-results/vllm-qwen3-32b-h100.md + guides/modelexpress-p2p/benchmark-results/coreweave-h200-llama-3.3-70b.md 文件锚 + 冷启动数字（§2.8）；HEAD 漂 747748d4838b（pin v1.0.0 tag）；env.sh ROUTER_COORDINATOR v1.0.0 | §1.3 / §2.8 / §4-9 |
| F-4 | llmd-docs | 补 URL /docs/api-reference（**无尾斜杠**）+ /docs/architecture/model-server-orchestration/disaggregatedset；InferenceObjective llm-d.ai/v1（v1alpha2 deprecated）精确化 | §2.2 / §4-8 |
| F-5 | dynamo-docs | **补 v1beta1 ComponentType 严格 enum 纠正注（subComponentType=v1alpha1 workaround，prefill/decode 一等值，pod label nvidia.com/dynamo-component-type）**；补 URL disaggregated-serving/overview.md（v1alpha1 示例滞后注）+ deploy-with-dgd.md；multinode LWS DS 路径 v0.10.0/DCD v0.7.0+；planner 两层调优（enable_*_scaling 仅 sla） | §2.4 / §4-1 / §4-2 |
| F-6 | dynamo-repo | operator 路径 **deploy/operator/**；common.go L27-42 ComponentType enum 锚；HEAD 漂 9df376240cec（pin v1.7.0 tag）；v1beta1 ScalingAdapter/LPX + DGDR v1beta2 candidate/run 新类型注 | §1.3 / §4-9 / §4-10 |
| F-7 | aibrix-docs | **补 Pooled mode autoscaling not yet supported（Issue #1260）+ spec.replicas>1 rejected when Pooled caveat** | §2.6 / §4-3 |
| F-8 | keda-docs | 补 cpu_memory_scaler.go@v2.21.1 L126-128 always-active 源码锚（CPU/mem 不缩 0 机制）；注 scaler docs 页无显式 zero 注；reference/faq 路径（/docs/2.21/reference/faq/，旧 /docs/2.21/faq/ 404） | §2.5 / §4-7 |
| F-9 | gie-repo / gie-docs | v1.0.0 GA 2025-09-09 W3 releases/tags 复核注；lwepp README round-robin 逐字 + conformance-only header 过滤；CRD listing 仅两 CRD（InferenceModel 移除实证） | §2.2 |
| F-10 | lws-repo | 补 disaggregatedset_types.go@v1.0.0 行锚（Roles L233/Slices L242/RoleScalingExternal L92-95/rollout 默认 maxSurge 0 L170/maxUnavailable 1 L178）；KEP-1022 ScaleDownDuringRollout | §1.3 / §2.3 |
| F-11 | production-stack-repo / production-stack-docs | values.yaml L577 六 enum W3 复核无漂；GIE 示例四 pin（v1.6.0/v1.5.0/v1.4.1/v0.9.0）与 llm-d env.sh pin（v1.6.2/v1.0.0）并存注 | §2.6 / §4-13 |
| F-12 | grove-repo / kai-scheduler-repo | W3 releases 复核无漂（v0.2.1-beta1/v0.19.0，prerelease=False）；Dynamo docs 矩阵列至 1.6.x、1.7 Grove req 以 release notes 为准注 | §1.1 / §2.4 |
| F-13 | k8s-hpa | 补 **HPAScaleToZero beta 1.37 默认 true**（alpha 1.16–1.36 默认 false；minReplicas=0 仅 custom/external metrics）——现条目「HPA 1↔N 不做 scale-to-zero」须带 gate 限定（T2 5.2 已注） | §2.5 / §4-15 |

**非 refs 变更（writer 直接落实，不需 T7）**：spec 5.3 subComponentType 措辞按 §4-1 口径写（v1beta1 type: prefill/decode + v1alpha1 历史注，spec 锁定不改）；AIBrix Pooled autoscaling caveat；KServe deps 页 InferenceModel 旧名注；KEDA CPU/mem 机制引源码；冷启动数字逐行带配置禁横比；WVA/Agent Router 命名漂移注。

## 6. Writer 交接要点（T2-T5 证据侧）

- **T2（5.1+5.2【重】）**：5.1 双轨 CRD（InferenceService v1beta1 predictive+basic single-node LLM / **LLMInferenceService v1alpha2 storage**，spec 七字段，「Built on the foundation of llm-d」自动建 Gateway+HTTPRoute+InferencePool+EPP=P5→P6 seam）+ **内置 runtime 仅 vLLM 无 SGLang**（v0.21 15/v0.14 10 yaml 实证）+ Knative（KPA scale-to-zero+queue-proxy+activator）vs Standard（HPA+可选 KEDA，无 scale-to-zero，LLM 推荐）+ canary（llmisvc weight 比例对称 9:1=90/10；Standard #5912 v0.21 新增；weight:0 dark 瞬断警告）+ LocalModelCache/KernelCache/Modelcar + **ModelMesh archived 2026-04-14 历史注** + Envoy AI Gateway（更名 Agent Router 注）。5.2【重】inference 8.5 触发账/SLO 伸缩/grace period/冗余 quota + 9.1 成本 + 8.4§4.3 双模 recap **不重推** → 平台增量：**HPA 1↔N / KEDA 0↔1 activation（IsActive）/ CPU-mem always-active 源码锚** + KPA 双窗 + ScaledObject/HPA behavior 接线 + llm-d KEDA+EPP 信号表 + SLO-aware 控制律（θ_up 0.55/θ_dn 0.40/credit r/hysteresis，K8S 实现层增量）+ **scale-to-zero break-even 账（I*=t_cold+P/(u·n)，C 路 PASS）+ 冷启动时间分解（§2.8 表逐行带配置）** + LWS 多机推理 + PDB/优雅终止 + Dynamo planner K8S 落地（PlannerConfig 字段+operator reconcile+scale-down 杀 in-flight）+ WVA 命名漂移注。
- **T3（5.3+5.4）**：5.3 inference 8.2 PD goodput/xPyD + 8.3 KV 传输语义 + 8.4§4 成本模型/planner recap **不重推** + gpu 9.2 RDMA recap → 平台增量：**PD 四形态对照**（llm-d 单 InferencePool+role 标签+decode sidecar+DisaggregatedSet / **Dynamo v1beta1 type: prefill/decode（ComponentType enum，subComponentType=v1alpha1 历史注）** / AIBrix StormService→RoleSet→PodSet（**Pooled autoscaling 未落地 caveat**）/ KServe llmisvc spec.prefill）+ **DisaggregatedSet KEP-766 role→子 LWS lockstep ratio-preserving + RoleScaler /scale（KEP-849）+ Slices/SubRoles** + Dynamo 三平面（discovery DynamoWorkerMetadata+EndpointSlice vs etcd / request tcp-nats / event zmq-nats）+ **multinode Grove+KAI 或 LWS+Volcano（DS 路径 LWS v0.10.0/DCD v0.7.0+，无 Grove/LWS 硬报错）** + KV 传输网络编排（RDMA device plugin rdma/ib / SR-IOV / DRA dranet-rdma，recap gpu 9.2；**RDMA vs TCP ~200-500× TTFT**）+ xPyD 配比调节 + 多机拓扑放置（→2.3）。5.4 production-stack（**vllm-stack-0.1.14**，routingLogic 六 enum L577，PrefixAware HashTrie 假设无 eviction，KvAware LMCache controller，GIE 示例 agentgateway+llm-d Router EPP 四 pin）+ AIBrix（**v0.8.0**，gateway plugins/KV offloading L1+L2/distributed inference 两路径/ModelClaim sleep-wake exp）+ 多模型/LoRA 编排（recap inference 5.4）+ 模型注册版本 + 存储编排（模型拉取/缓存，LocalModelCache/Modelcar/ModelExpress P2P [B]）。
- **T4（6.1+6.2）**：6.1 Gateway API 最小 recap 一段（gateway-api-docs）→ **GIE InferencePool inference.networking.k8s.io/v1 GA v1.0.0=2025-09-09**（selector/targetPorts MaxItems 8/endpointPickerRef v1.5.0 起 optional/failureMode FailClose 默认/status.parents MaxItems 32）+ EPP ext-proc 架构（x-gateway-destination-endpoint header+metadata 一致否则 503/429）+ **口径纠正：本体只 API/协议/conformance，lwepp 仅 round-robin 参考（README 逐字），生产 scoring 在 llm-d-router（FAQ 迁移声明逐字）；InferenceModel 已移除→llm-d InferenceObjective llm-d.ai/v1（v1alpha2 deprecated）** + Envoy/Istio 集成（conformant gateways）+ prefix-cache/KV/queue scoring（recap inference 8.4§4/2.2 不重推）+ EPP 路由决策延迟账。6.2 路由策略（prefix-aware/KV-aware/least-request/session affinity/round-robin；llm-d scorers 清单 + production-stack routingLogic + AIBrix 策略组对照）+ 跨实例 LB vs 引擎内调度（recap inference P4 边界）+ fallback/retry/超时 + 多区域多集群（InferencePoolImport alpha 展望）+ PD 路由交互（recap 5.3）+ 健康检查摘除（recap inference 8.5）+ cache-affinity vs load-balance 权衡账（recap 8.4 命题 1）。
- **T5（6.3 单章）**：inference 1.3/9.1 排队账（M/M/1/Kingman/attainment）recap **不重推** → 平台增量：**token-based 限流（Agent Router usage-based-ratelimiting 一手：token 响应后计费/超限 429/input-output-total metadata/x-ai-eg-model/CEL token cost/QuotaPolicy vs per-client；envoy-rate-limit-docs request-based 对照；更名注 CRD/API group 不变）** + token bucket 突发/速率账（bucket 容量×token 速率）+ 多租户配额公平队列（recap 2.4 DRF）+ 优先级抢占（recap 2.2）+ 多模型治理（模型级配额/成本计量/路由，InferenceObjective priority）+ 限流 SLO 影响账（recap W_q 增量=限流准入）+ 成本计量计费（recap inference 9.1 USD/M）。
- **全 writer 通用**：代码锚 pin tag（kserve v0.21.0、GIE v1.6.2、llm-d v1.0.0、llm-d-router v1.0.0、dynamo v1.7.0、aibrix v0.8.0、production-stack vllm-stack-0.1.14、lws v1.0.0、keda v2.21.1）；llm-d/dynamo 勿用 main HEAD（747748d4838b/9df376240cec）；配置片段标「教学用，非生产配置」；数值 Python 独立重算（平台增量，break-even/冷启动分解/限流账）；recap 源已交付公式不重推（越界即 S2）；refs 引用 key 用 W0 已种条目（新锚 flag T7 不自改 refs）；display 反转义自查 + prose \lt 包 $；冷启动/生产数字逐行带配置与口径注（厂商披露/[B] 环境观测/单数据点）。

## 7. 网络 fallback 实录 + 验证

- **WebFetch 被挡**：首试 keda.sh 即「Unable to verify if domain is safe to fetch」（网络限制）→ 按 brief fallback 全部改 **/usr/bin/curl**（官方 docs 42 页最终全 200，其中 llmd-apiref 尾斜杠 404→无尾斜杠 200、keda /docs/2.21/faq/ 404→/reference/faq/ 200 两处路径修正）。
- **GitHub API**：起始 quota 60/60 fresh；用尽 60（releases/latest ×13 + repo meta ×2 + releases/tags ×1 + releases list ×1 + contents listing/raw ×~30 + blob ×1 + commits ×3 + git trees ×1 + 404 探路 ×7 + rate_limit 免费）；末段 lwepp datastore listing 403（quota 耗尽）——RoundRobinPicker 代码行号采信 r5 同日 tarball（README round-robin 语义已 fresh 逐字）。**>1MB 文件 contents raw 不可达**（LLMISVC CRD 2.7MB）→ **git blobs API**（sha 取自目录 listing，Accept raw，200 完整 2746225B）。
- **raw.githubusercontent 被挡**（r5 已知 SSL reset）→ 本轮未试 raw，直接 contents API raw media type（Accept: application/vnd.github.raw+json）逐文件取，全 200；codeload tarball 本轮未用（contents+blob 已覆盖全部所需文件）。
- **org 漂**：grove/kai/wva releases/latest 本轮直接新 org 200（r5 -L 301 记录采信）；modelmesh 双 repo archived=True 实证。
- **HTML→text**：自建 strip.py（re 去 script/style/tag + html.unescape），python3 -I 运行；脚本置 /tmp/cluster-w3-scripts/，下载置 /tmp/cluster-w3-work/{api,docs}/（隔离）。
- **验证**：本 pass 全部指定项 fresh 一手核（非记忆/非转述）；r5 同日非指定项明确标「采信 r5」；file:line 出自当日 contents/blob API pin 版本；新发现 6 项（Dynamo v1beta1 ComponentType 纠正/multinode LWS 双路径/AIBrix Pooled 未落地/KServe deps 页滞后/Agent Router 更名/KEDA always-active 源码锚）均一手逐字。

## 8. 产出与合规

- 唯一产出 = 本文件 `docs/research/cluster-w3-sources.md`。
- 未派 subagent；未改任何已有文件（含 cluster/references.md，避 race，新锚 flag T7 §5）；未 git commit --amend（并行 writer，独立 commit）。
- commit 仅 add 本文件，`git commit -m ... -- docs/research/cluster-w3-sources.md` pathspec 限定（勿带走他人 staged），尾 `Co-Authored-By: Claude Code <noreply@anthropic.com>`；index.lock 冲突重试。
- 不 commit 4 个 models/10-audio-speech 修改文件（other-session）；不 commit gitignored spec/.superpowers。
