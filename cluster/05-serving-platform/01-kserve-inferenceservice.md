# 5.1 KServe 与 Serving CRD（KServe and Serving CRDs）

> 同一个 LLM，写 InferenceService 还是 LLMInferenceService，决定的不是语法偏好，而是你能不能拿到 Gateway、智能路由、PD 分离与多机编排。本章讲清 KServe v0.21.0 的双轨 CRD、内置 runtime 的边界、Knative 与 Standard 两种部署模式、canary 流量切分怎么守住错误预算，并核实「内置 generative runtime 只有 vLLM、SGLang 须自定义」这条常被记错的边界 | 前置：1.1（device plugin / GPU 资源模型）、2.2（配额准入）；inference 8.4 §4（Dynamo 编排层定位）、inference 9.1（成本计算）已讲过；下游 5.2（autoscaling 接线与冷启动 break-even）、5.3（PD 分离部署）、6.1/6.2（Gateway API Inference Extension 与 EPP 路由） | 锚点：KServe v0.21.0（[KServe, kserve-docs](../references.md)，[C] 官方规格披露·一手权威）、kserve/kserve v0.21.0（[KServe, kserve-repo](../references.md)，教学参照+官方实现）、llm-d v1.0.0（[llm-d, llmd-docs](../references.md)，[C]）、GIE v1.6.2（[Kubernetes SIGs, gie-docs](../references.md)，[C]）、vLLM（[Kwon et al., 2023](../references.md)，arXiv:2309.06180，[A]）——版本与数值 2026-11-29 一手核实

## 1. 一个 KServe，为什么两种 CRD

predictive 时代的 API 假设「一个模型 = 一个无状态推理容器」，而 LLM serving 的真实形态是「引擎 + 智能路由 + KV 复用 + PD 分离 + 多机并行」的组合体。把这些塞进 InferenceService，会让传统 API 背上它不需要的复杂度；KServe 的选择是双轨——传统 CRD 保持简洁，LLM 专用 CRD 直接建在 llm-d 架构上（[KServe, kserve-docs](../references.md)，[C]，llmisvc-overview 页，2026-11-29 核实）。所以选哪条 CRD，选的是能力集合，不是写法。

**本章设定**：平台版本 KServe **v0.21.0**（release 2026-09-25）/ K8S v1.37 / Gateway API Inference Extension（GIE）**v1.6.2** / llm-d **v1.0.0** / LWS v1.0.0，均 2026-11-29 一手核实。贯穿算例的 workload 取 **Llama-3.1-8B bf16、单节点 H100（1 GPU）**，与 inference 8.5/9.1 的 8B 教学设定同源，5.2 可以接着往下算。canary 算例的错误率/attainment 为**教学构造值**（逐处标注），非实测；凡实测数字一律引官方/厂商披露并标明测量条件。

符号声明（本书符号约定 §4.3）： $w$ = canary 流量比例（新版占总流量的份额，0 到 1）； $e_{\mathrm{old}}/e_{\mathrm{new}}/e_{\max}$ = 旧版/新版/预算上限的每请求错误率； $a$ = SLO attainment（达标请求占比，inference 1.1 已定义）； $\lambda$ = 到达率（req/s）； $t_{\mathrm{grace}}$ = scale-to-zero 空闲窗（**与 inference 8.5 的 grace period 不同——那是请求迁移的 1 min 缓冲，这里指缩容到零前的空闲等待**）； $t_{\mathrm{cold}}$ = 冷启动时间（精确分解见 5.2）。符号区分：GPU 利用率写 $u_{\mathrm{GPU}}$、配额写 $q_{\mathrm{quota}}$，都带下标—— $q$ 在 inference 9.1 是 TTFT 排队分量预算，下标把配额 $q_{\mathrm{quota}}$ 与它区分开； $u$ 在 inference 8.5 是 quota 利用率，同理带下标。参数量 $N$ 与 rank 数 $n$ 在本书另有专属含义，本章提到 fleet 规模时写 $n_{\mathrm{GPU}}$。

本章讲 KServe 的 CRD 与部署形态（平台编排层）。引擎内部机制（continuous batching / PagedAttention / 投机解码）在 inference 5–7 章；PD goodput 与 xPyD 配比的数学在 inference 8.2；Dynamo 成本模型在 inference 8.4 §4；Gateway API 的 InferencePool/EPP 路由细节在 6.1/6.2，本章只点到接口，不展开。

## 2. InferenceService v1beta1：predictive 与基础单节点 LLM

InferenceService 也能服务 LLM，但只到「基础单节点」为止。llmisvc-overview 页逐字（[KServe, kserve-docs](../references.md)，[C]，2026-11-29 核实）：「Can you use InferenceService for LLMs? Yes, but only for basic single-node deployments. Advanced features like prefill-decode separation, multi-node orchestration, and intelligent scheduling are not available.」这句话是双轨分工的判据：**单节点、无智能路由、无 PD 分离**的 LLM 可以用 InferenceService；要 prefix-aware routing、disaggregated serving、多机编排，必须走 LLMInferenceService（§3）。

所谓 InferenceService（`serving.kserve.io/v1beta1`），是指 KServe 的传统 serving CRD，把一个模型服务拆成三类组件（[KServe, kserve-docs](../references.md)，[C]，control-plane 页）：

- **predictor**：真正跑推理的容器，必填；
- **transformer**：请求/响应的前后处理（可选），独立伸缩；
- **explainer**：可解释性输出（可选，如 SHAP）。

正例：一个 sklearn 鸢尾花分类器只需 predictor；一个需要图片预处理的视觉模型加 transformer。反例（边界）：给 LLM 配 explainer 没有意义——LLM 的「解释」不是 SHAP 值，这条组件是为 predictive 模型设计的，双轨分工由此也体现在组件语义上。

配套 CRD 还有：**ServingRuntime / ClusterServingRuntime**（声明某类模型用什么容器镜像与启动命令，namespace 级 vs 集群级）、**TrainedModel**（把训练好的模型注册到某个 runtime）、**InferenceGraph**（编排 ensemble/chaining 多模型推理图）。这些是 predictive 生态的组件，本章不展开。

runtime 的解析有一层间接，值得单独说清：InferenceService 的 `modelFormat.name`（如 sklearn/xgboost/vLLM）不直接指定镜像，而是由 controller 去匹配一个 ServingRuntime——按 modelFormat 与协议版本选中对应容器。所谓推理协议（inference protocol），是指请求/响应的 wire 格式，KServe 有 V1（REST，predictive 传统）与 V2（gRPC/REST，KServe 原生）两套；runtime 声明自己支持哪套协议，controller 据此接线。这层间接是「模型格式」与「容器实现」解耦的关键：换引擎只需换 runtime，不改 InferenceService。LLM 主线则把这层封装进 llm-d（§3），用户不再手工挑 runtime。

配置片段（教学用，非生产配置）：

```yaml
# InferenceService v1beta1：单节点 LLM（基础形态，无智能路由/PD 分离）
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama-3-8b
  annotations:
    serving.kserve.io/deploymentMode: "Standard"   # Raw Deployment，见 §5
spec:
  predictor:
    model:
      modelFormat:
        name: vLLM
      storageUri: "hf://meta-llama/Llama-3.1-8B-Instruct"
      resources:
        limits:
          nvidia.com/gpu: 1
```

这段 yaml 能起一个单节点 vLLM 服务，但拿不到 InferencePool、EPP 智能调度、PD 分离——那些是 LLMInferenceService 的能力（§3）。**选型判据**：只要 workload 需要「路由层知道每个 pod 的 KV cache 状态」或「prefill 与 decode 分池」，InferenceService 就不够用。

## 3. LLMInferenceService v1alpha2：LLM 主线，建在 llm-d 上

LLMInferenceService 能做智能路由，不是因为它从头造了一套路由，而是因为它把 llm-d 的架构封装成一个原生 K8S CRD。llmisvc-overview 页逐字（[KServe, kserve-docs](../references.md)，[C]）：「Built on the foundation of llm-d ... By integrating llm-d's architecture through a native Kubernetes CRD, KServe makes these advanced patterns accessible.」llm-d 提供 vLLM 引擎 + K8S 编排 + 智能路由的组合（KV-cache aware scheduling / disaggregated prefill-decode / distributed inference），LLMInferenceService 把这套架构变成声明式 API。

**API 版本**（版本漂移注）：CRD 当前 **v1alpha2 为 storage 版本、v1alpha1 为 served 版本**（kserve/kserve v0.21.0 tarball 核实，[KServe, kserve-repo](../references.md)，教学参照）；docs 示例 v1alpha1/v1alpha2 混用（迁移中）。本章以 **v1alpha2** 为当前写法。

spec 的关键字段与它触发的子资源（[KServe, kserve-docs](../references.md)，[C]，llmisvc-configuration / control-plane-llmisvc 页）：

| spec 字段 | 语义 | 触发的 K8S 资源 |
| --- | --- | --- |
| `spec.model` | 模型 URI / name / replicas | 引擎 Deployment 的模型源 |
| `spec.template` | 单节点或 decode workload | Deployment（单节点）或 LWS 的 decode 组 |
| `spec.worker` | 多机 worker（触发 LWS） | LeaderWorkerSet（多节点并行） |
| `spec.prefill` | prefill-only workload（PD 分离） | prefill 池（独立伸缩，5.3） |
| `spec.router.gateway` | 入口 Gateway | Gateway（Gateway API） |
| `spec.router.route` | HTTPRoute / canary group | HTTPRoute（加权 backendRef，§6） |
| `spec.router.scheduler` | 智能端点选择 | EPP（Endpoint Picker，6.1/6.2） |
| `spec.parallelism` | TP / DP / EP 度 | 引擎并行配置 |
| `spec.scaling` | autoscaling | WVA / KEDA（5.2） |

**自动创建的子资源链是本章的枢纽**。一个声明了 `router: {gateway: {}, route: {}, scheduler: {}}` 的 LLMInferenceService，controller 会自动建出 Gateway + HTTPRoute + **InferencePool** + EPP——serving 平台声明 workload，网关层的 InferencePool/EPP 由同一个 CRD 自动落地，无需手工拼装（路由本体在 6.1/6.2 展开）。

```text
LLMInferenceService（serving.kserve.io/v1alpha2）
  │  controller watch-reconcile
  ├──► Gateway（Gateway API，入口）
  ├──► HTTPRoute（加权 backendRef → 各版本 InferencePool，§6 canary）
  ├──► InferencePool（inference.networking.k8s.io/v1，GIE GA，替代 Service 作 backend）
  │       └── selector 选引擎 pod（llm-d.ai/role 标签，5.3）
  ├──► EPP / Scheduler（智能端点选择，ext-proc 挂到 Gateway，6.1/6.2）
  └──► 引擎 workload
          ├── 单节点：Deployment（spec.template）
          ├── 多节点：LeaderWorkerSet（spec.worker 触发，5.2/5.3）
          └── PD 分离：prefill 池 + decode 池（spec.prefill，5.3）
```

依赖前置（llmisvc-dependencies 页，[C]）：**Gateway API + GIE（InferencePool + EPP extensionRef）+ LWS**。缺这些 CRD/controller，LLMInferenceService 无法调谐出完整链路。这也解释了为什么 KServe 的 LLM 主线与 GIE/llm-d 生态绑定——它不是孤立的 CRD，而是一套标准 API 的封装（6.1 详展 GIE 本体只定义 API/协议/conformance，生产 scoring 在 llm-d-router）。

正例：7B-405B 的 LLM、多 GPU、要高吞吐或 PD 分离 → LLMInferenceService。反例（边界）：传统 ML 模型（sklearn/xgboost）→ 仍用 InferenceService，LLMInferenceService 不提供 transformer/explainer 那套 predictive 组件。**双轨不是新旧替代，而是 workload 分流**。

## 4. 内置 generative runtime 仅 vLLM

KServe 没有内置 SGLang runtime——这是高频记错点。核实结论（[KServe, kserve-repo](../references.md)，教学参照，config/runtimes 经 GitHub contents API 核实，2026-11-29）：**v0.21.0 的 config/runtimes 有 15 个 runtime yaml、v0.14.0 有 10 个，均无 `kserve-sglangserver`**；docs 全版本 sitemap 零 sglang 命中。内置 generative runtime 只有 vLLM 系：

- **`kserve-vllmserver`**（ClusterServingRuntime，`serving.kserve.io/v1alpha1`，modelFormat vLLM）：启动命令 `python -m vllm.entrypoints.openai.api_server`，镜像 `vllm/vllm-openai`；无 GPU 请求时 controller 改写为 CPU 版仓库；
- **`kserve-huggingfaceserver`**：vLLM backend，不支持的模型 fallback 到 HF backend；
- **`kserve-huggingfaceserver-multinode`**：多节点变体。

> **坑**：以为 KServe 内置 SGLang runtime，直接写 `modelFormat: SGLang` 期待开箱即用。触发条件：凭「vLLM/SGLang 都是主流引擎」的印象推断 KServe 两者都内置；现象：v0.14/v0.21 config/runtimes 均无 sglang runtime，CRD 调谐不出对应容器。规避：**SGLang 须自定义 ServingRuntime**（自己声明镜像与启动命令），或经 llm-d 层 / Dynamo / AIBrix 服务（这些平台引擎中立，5.3/5.4）。vLLM 是 KServe 内置 generative runtime 的唯一底座（[Kwon et al., 2023](../references.md)，arXiv:2309.06180，[A]；引擎内部机制见 inference 5.x）。

多节点路径也分两条，互不通用（multi-node 页，[C]）：**InferenceService 的多节点用 Ray cluster**（head pod + workers，`workerSpec.tensorParallelSize/pipelineParallelSize`），且**仅 Standard 模式、无 autoscaling、RWX PVC 必需、autoscaler=none、仅 nccl**；而 **LLMInferenceService 的多节点用 LWS**（§3）。两条多节点路径不通用——前者是 predictive 生态的 Ray 接线，后者是 LLM 主线的 LWS 接线（5.2/5.3）。

## 5. Knative vs Standard（Raw Deployment）

同一个 InferenceService 有两种部署模式，分歧点只有一个：要不要 scale-to-zero。这是一道成本与延迟的取舍题，两种模式各站一边。control-plane 页的模式对照表（[KServe, kserve-docs](../references.md)，[C]，2026-11-29 核实）：

| 轴 | Standard（Raw Deployment） | Knative |
| --- | --- | --- |
| Networking | Gateway API（推荐）/ Ingress（受限） | Knative Gateway（Istio/Kourier） |
| Autoscaling | HPA + 可选 KEDA | Knative Autoscaler（KPA） |
| Scale-to-Zero | 不支持 | 原生支持 |
| Cold Start | 无冷启动 | 有冷启动延迟 |
| Traffic Splitting | 支持（Gateway API，v0.21 起，§6） | 原生支持 |
| Queuing | 不支持 | 原生支持（activator） |
| Resource Overhead | 最小 | queue-proxy 每 pod 开销 |
| 推荐场景 | LLM workload、要可预测性能 | 突发流量、不可预测负载、scale-to-zero |

**Standard 模式**用标准 Deployment/Service + Gateway API + HPA（可选 KEDA），**无 scale-to-zero、无冷启动、无 queuing**，持久连接/streaming 友好——这是 LLM 的推荐模式。annotation：`serving.kserve.io/deploymentMode: "Standard"`、`serving.kserve.io/autoscalerClass: "keda"`、`networking.kserve.io/gateway-api: "true"`。

**Knative 模式**用 Knative Service/Revision + Istio/Kourier + **KPA scale-to-zero** + 每 pod 一个 queue-proxy + activator（请求排队/激活）。KPA 按**每 pod 平均在途请求数（concurrency）**伸缩（kpa-autoscaler 页，[C]，2026-11-29 核实）：`scaleTarget` 是每 pod 目标并发，`scaleMetric` 默认 concurrency（可选 rps/cpu/memory）。窗口机制逐字：「average concurrency over a 60-second window ... a 6-second panic window ... enter into panic mode if that window reaches 2x target concurrency ... Once the panic conditions are no longer met for 60 seconds ... return to the 60-second stable window.」即 **60 s stable 窗 + 6 s panic 窗、panic 阈值 2× 目标并发**。`containerConcurrency` 是硬上限，超出则缓冲等待。

Knative 的请求路径多两个组件，正是冷启动与 queuing 的来源。**queue-proxy** 是每个 pod 里的 sidecar，负责上报并发指标给 KPA、并按 containerConcurrency 做硬限流；**activator** 是集群级组件，当服务缩到零时接管请求——请求先到 activator 缓冲，activator 触发 KPA 把副本从 0 拉到 1，pod 就绪后再把缓冲的请求转发过去。所以零副本期的请求不是被拒绝，而是被 activator 排队等待激活，这段等待 + pod 冷启动就是 Knative 的冷启动延迟。Standard 模式没有 activator/queue-proxy，请求直达常驻 pod，无排队也无冷启动——这是 §5 表里 Queuing 与 Cold Start 两轴差异的机制根源。

**冷启动/伸缩差异的定量形态**。Knative 能缩到零，代价是空闲后第一个请求要付冷启动。设到达为 Poisson（率 $\lambda$）、缩容到零前的空闲窗为 $t_{\mathrm{grace}}$，则一个请求到达时服务已缩到零的概率（即它要付冷启动的比例）为

$$
p_{\mathrm{cold}} = e^{-\lambda \thinspace t_{\mathrm{grace}}} \qquad (1)
$$

**符号**： $p_{\mathrm{cold}}$ = 请求撞上零副本（须冷启动）的比例； $\lambda$ = 到达率（req/s）； $t_{\mathrm{grace}}$ = 空闲窗（s）。这是 Poisson 间隙模型（间隔 $\sim \mathrm{Exp}(\lambda)$，PASTA），**近似模型**——真实缩容受 KPA 稳定窗/panic 窗约束，非纯空闲计时；完整频率与成本计算见 5.2 §5。代入两组（ $t_{\mathrm{grace}}=30$ s，教学值）：

- 稀疏流量 $\lambda = 0.01$ req/s： $p_{\mathrm{cold}} = e^{-0.3} \approx 0.741$，**74.1% 的请求撞冷启动**。若 $t_{\mathrm{cold}}=60$ s，每请求平均额外延迟 $\approx 0.741 \times 60 \approx 44.5$ s——对交互式 SLO 是灾难。
- 稠密流量 $\lambda = 1$ req/s： $p_{\mathrm{cold}} = e^{-30} \approx 9.4 \times 10^{-14}$，几乎不撞冷启动。

**读数**：scale-to-zero 只适合稀疏/突发流量；稠密 LLM 流量下 Knative 的冷启动暴露趋零，但稠密流量本就不需要缩到零——这正是 LLM 推荐 Standard（常驻 minReplicas $\ge 1$、无冷启动）的定量理由。冷启动值不值，5.2 用盈亏平衡间隙来算（式 (1) 只给延迟暴露，不给成本）。

> **提点**：两种模式的差异本质是「谁持有空闲容量」——Standard 让常驻副本持有（付闲置成本、换零冷启动），Knative 让 activator 在请求来时临时拉起（付冷启动、换零闲置）。没有优劣，只有流量形态匹配。

## 6. canary 流量切分：错误预算怎么守住

canary 发布切流量，切多了会撞穿错误预算。KServe 两条 CRD 的 canary 语义不同，先分清语义，再算能切多少。

**LLMInferenceService canary**（canary-rollout 页，[C]，2026-11-29 核实）：`spec.router.route.group`（字符串，标识哪些版本同组）+ `weight`（整数）。**weight 是比例不是百分比**——逐字：「Weights are proportional, not percentages. v1 at 9 and v2 at 1 gives 90/10. v1 at 9 and v2 at 9 gives 50/50.」controller 发现 group 成员→给每个成员的 HTTPRoute 写加权 backendRef（**每版本一个 InferencePool**）；Gateway API 优先级选 oldest route；**无 primary/canary 之分，成员对称**，语义全由 weight 决定。改流量只 patch 你要改的那个版本。

三条工程纪律（同页）：
- **weight:0 dark deployment 警告**：weight 为零时 gateway 可能不暖后端 cluster，之后增 weight 会同时触发 CDS（cluster 发现）+ RDS（route）更新，CDS 更新可致瞬断。建议 **weight:1 起步暖机**（9:1 下约 10% 流量立即进新版，正好验证全栈）。
- **group 成员须同 model name + LoRA adapter set**，否则各自成独立子组、`GroupDegraded=True`（reason `MemberDivergence`）。
- **`serving.kserve.io/stop=true` force-stop**：pod 缩 0 释放 GPU，但保留资源供 rollback。promote 新版就是 force-stop 旧版。

**InferenceService canary**：传统 `canaryTrafficPercent` 字段，**仅 serverless（Knative）模式**；LatestRolledoutRevision / LatestReadyRevision / PreviousRolledoutRevision 自动跟踪 + rollback。**Standard 模式 canary 是 v0.21 新增**（release notes #5912「add canary traffic splitting to RawDeployment HTTPRoutes」，[KServe, kserve-repo](../references.md)，教学参照；docs 页可能滞后，注）。

**错误预算的算法**。设旧版错误率 $e_{\mathrm{old}}$、新版错误率 $e_{\mathrm{new}}$、canary 流量比例 $w$（由 weight 归一化： $w$ = 新版 weight ÷ 同组 weight 总和，如 9:1 → $w=0.1$）。每请求错误率按流量加权混合：

$$
e(w) = (1 - w) \thinspace e_{\mathrm{old}} + w \thinspace e_{\mathrm{new}} \qquad (2)
$$

**符号**： $e(w)$ = fleet 每请求错误率； $w$ = 新版流量比例。式 (2) 对 $w$ 线性。给定错误预算 $e_{\max}$，约束 $e(w) \le e_{\max}$ 解出 canary 比例上界。

**命题 1**（canary 错误预算上界）：若 $e_{\mathrm{new}} > e_{\mathrm{old}}$（新版更差），则满足 $e(w) \le e_{\max}$ 的流量比例上界为

$$
w_{\max} = \frac{e_{\max} - e_{\mathrm{old}}}{e_{\mathrm{new}} - e_{\mathrm{old}}} \qquad (3)
$$

若 $e_{\mathrm{new}} \le e_{\mathrm{old}}$（新版不差于旧版），错误预算不约束 $w$（任意比例均不抬错误率）。**证明留作练习 3**（路线：式 (2) 对 $w$ 线性，解 $e(w) \le e_{\max}$；分 $e_{\mathrm{new}} > e_{\mathrm{old}}$ 与 $\le$ 两情形，后者 $e(w)$ 对 $w$ 非增）。

代入本章设定（教学构造值）： $e_{\mathrm{old}} = 0.001$（0.1%）、 $e_{\mathrm{new}} = 0.02$（2%，新版有回归）、 $e_{\max} = 0.002$（0.2% 预算）。则 $w_{\max} = (0.002 - 0.001)/(0.02 - 0.001) = 0.001/0.019 \approx 0.0526$，即 **canary 最多给 5.26% 流量**。若按 9:1（ $w=0.1$）切： $e(0.1) = 0.9 \times 0.001 + 0.1 \times 0.02 = 0.0029$，即 0.29%，大于 0.2% 预算，**撞穿**。要保住 9:1，须新版错误率压到 $e_{\mathrm{new}} \le (e_{\max} - 0.9 \thinspace e_{\mathrm{old}})/0.1 = (0.002 - 0.0009)/0.1 = 0.011$（1.1%）以下。

**同一线性结构也管 attainment**。若新版以概率 $p_{\mathrm{bad}}$ 违反 TTFT SLO，fleet attainment $a(w) = (1-w) \thinspace a_{\mathrm{old}} + w \thinspace a_{\mathrm{new}}$（ $a$ = 达标占比，inference 1.1 已定义），结构与式 (2) 相同——错误率与 attainment 都是「按流量加权的每请求指标」，所以 canary 对两者的影响用同一个线性式来算。

> **坑**：把 weight 当百分比。触发条件：见 `weight: 9` 以为是 9%；现象：9:1 实为 90/10、9:9 实为 50/50，流量切分与预期差一个量级。规避：weight 是比例，须除以同组 weight 总和归一化（式 (2) 的 $w$）；且 weight 共乘不变（ $(9,1)$ 与 $(90,10)$ 同给 $w=0.1$），这是比例语义的不变式。

## 7. 模型注册与存储

模型权重要先到节点、再进 HBM。KServe 的存储编排给了四条路径（[KServe, kserve-docs](../references.md)，[C]）：

- **storageUri + StorageContainer**：init container 从 URI（`hf://`/`gs://`/`s3://`/PVC）拉权重到共享 volume，引擎容器再读。
- **Modelcar（OCI provider）**：把模型打成 OCI image；**特定 tag（非 latest）→ IfNotPresent pull policy**，用节点本地缓存；latest/无 tag → Always 重拉。这是「模型即镜像」的缓存复用路线。
- **LocalModelCache**（cluster-scoped）+ LocalModelNamespaceCache（namespace 多租户）+ LocalModelNodeGroup/LocalModelNode：节点级 NVMe local PV 缓存，download job 预拉。intro 页逐字声明「Reduce LLM startup time from 15–20 minutes to ~1 minute」（[C] 文档声明，**无详细测量方法**；llm-d/Dynamo 的实测数字见 5.2 §5）。
- **KernelCache**（vLLM runtime）：把 runtime 生成的 GPU kernel data（torch.compile/CUDA graph）捕获为 immutable OCI artifact，4 CRD（KernelCacheNodeGroup/KernelCacheNode/KernelCacheCapture/KernelCache），省冷启动的预热段（5.2 冷启动分解的 $t_{\mathrm{warm}}$）。

这几条路径的编排差异在「谁触发拉取、拉到哪、何时复用」。storageUri 路径由 init container 在 pod 启动时拉，每个新 pod 都可能重拉（除非落 PVC 共享）；LocalModelCache 路径由独立的 download job **预拉**到节点 NVMe，pod 启动时直接读本地缓存，把拉取从冷启动关键路径上移走——这正是它能把启动从 15-20 min 压到 ~1 min 的机制（拉取提前 + 本地读）。Modelcar 路径把复用交给 kubelet 的镜像缓存（IfNotPresent），节点已有该 tag 镜像就免拉。三者共同点：把「权重字节到节点」这一步从请求关键路径挪到后台或缓存，冷启动分解（5.2 §5）的 $t_{\mathrm{load}}$ 段因此可被压缩。

**ModelMesh 历史注**（版本漂移）：ModelMesh（kserve/modelmesh-serving）**已 archived（2026-04-14，read-only）**，repo 标注「Please check out the main KServe repo」。它曾是 KServe 的多模型共享 serving 方案，现**不作 live 选项**；本地模型缓存改由 LocalModel/LocalModelNode/LocalModelCache CRD 承担。引用 ModelMesh 须标归档状态，不推荐新部署采用。

权重拉取时间 = 字节 ÷ 带宽，这条带宽计算与冷启动分解在 5.2 §5；多模型共享基座与 LoRA 热加载的显存和成本在 5.4（单卡侧 inference 5.4 已讲）。本章只列 KServe 的存储编排路径。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| autoscaling 接线、冷启动分解与盈亏平衡 | 5.2 |
| PD 分离的四种 K8S 部署形态 | 5.3 |
| 多模型共享基座与 LoRA 编排 | 5.4 |
| InferencePool / EPP 路由本体 | 6.1/6.2 |
| 限流排队与多模型治理 | 6.3 |
| 引擎内部机制（batching / PagedAttention） | inference 5.x–7.x |
| PD goodput 与 xPyD 配比数学 | inference 8.2 |

## 8. Gateway API 集成：serving 与网关的接口

KServe 把 serving 与网关接起来有两条路，都通向 6.1/6.2 讲的网关层：

1. **LLMInferenceService 自动建 Gateway + InferencePool + EPP**（§3）：声明 `router` 即落地网关链路。InferencePool（`inference.networking.k8s.io/v1`，**GIE GA since v1.0.0 = 2025-09-09**，[Kubernetes SIGs, gie-docs](../references.md)，[C]）替代 Service 作 Gateway backend，selector 选引擎 pod；EPP 经 Envoy ext-proc 做智能端点选择。**这是 serving 与网关的主接口**——serving CRD 声明 workload，网关 CRD 自动成型。
2. **Envoy AI Gateway 集成**（envoy-ai-gateway 页，[C]；该产品 2026-09-10 入 AAIF 更名 Agent Router，CRD/API group/CLI 不改名，KServe 0.21 docs prose 仍旧名）：token-per-second（TPS）backend 限流 / API key 认证 / 多 upstream provider 转换。限流排队的计算在 6.3（inference 1.3 的 $W_q$）。

**一处容易记错的边界**（6.1 详展）：GIE 本体只定义 API/协议/conformance，其 lwepp 仅 round-robin 参考实现（非生产）；**生产 prefix-cache/KV/queue-depth scoring 插件在 llm-d-router**；InferenceModel 已移除→llm-d InferenceObjective。本章不展开 scoring，只点明 KServe LLM 主线消费的是这套标准 API + llm-d 生产实现。

下游：5.2 讲这些 workload 如何 autoscaling（HPA/KEDA/KPA 接线 + 冷启动 break-even）；5.3 讲 PD 分离的四形态 K8S 部署；6.1/6.2 讲 InferencePool/EPP 路由本体。

## 总结

本章的心智模型是「按 workload 分流的双轨」：predictive 模型与基础单节点 LLM 走 InferenceService，要智能路由、PD 分离、多机编排的 LLM 走 LLMInferenceService——后者把 llm-d 架构封装成 CRD，声明 router 就自动落地 Gateway、HTTPRoute、InferencePool、EPP 整条网关链路。

两条容易记错的边界值得再点一次：内置 generative runtime 只有 vLLM 系，SGLang 须自定义 ServingRuntime；两种部署模式的差别是「谁持有空闲容量」——Standard 常驻付闲置换零冷启动，Knative 缩到零付冷启动换零闲置，稀疏流量才适合后者。canary 切流量则是一道线性题：错误率按流量加权混合，预算给定时新版流量比例有上界，算例里 9:1 会撞穿 0.2% 预算。

下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 双轨 CRD 按 workload 分流 | InferenceService v1beta1（predictor/transformer/explainer，LLM 仅基础单节点）vs LLMInferenceService v1alpha2（LLM 主线，建在 llm-d 上） | §2/§3；llmisvc-overview 逐字 |
| LLMISVC 自动建网关链路 | router 声明 → Gateway + HTTPRoute + InferencePool + EPP（serving 与网关的主接口）；依赖 Gateway API + GIE + LWS | §3 图；§8 |
| 内置 generative runtime 仅 vLLM | v0.14/v0.21 config/runtimes 无 SGLang；SGLang 须自定义 runtime 或经 llm-d/Dynamo/AIBrix | §4 坑注 |
| 多节点两路径不通用 | InferenceService 多节点 = Ray（仅 Standard、无 autoscaling、RWX、nccl）；LLMISVC 多节点 = LWS | §4 |
| Standard vs Knative 是空闲容量持有权衡 | Standard 常驻无冷启动（LLM 推荐）；Knative KPA scale-to-zero（60 s stable/6 s panic/2×）有冷启动 | §5 表；式 (1) |
| 冷启动暴露随流量稠密趋零 | $p_{\mathrm{cold}} = e^{-\lambda t_{\mathrm{grace}}}$； $\lambda=0.01$→74.1%、 $\lambda=1$→ $\approx 0$ | 式 (1)；5.2 §5 |
| canary weight 是比例非百分比 | 9:1=90/10、9:9=50/50；成员对称、oldest route 胜出；weight:0 dark 警告、stop=true 释放 GPU 保 rollback | §6 |
| canary 错误率是线性混合 | $e(w)=(1-w)e_{\mathrm{old}}+w e_{\mathrm{new}}$； $w_{\max}=(e_{\max}-e_{\mathrm{old}})/(e_{\mathrm{new}}-e_{\mathrm{old}})$；算例 5.26% | 式 (2)(3)；命题 1；练习 3 |
| 存储编排四路径 + ModelMesh 归档 | storageUri/Modelcar/LocalModelCache/KernelCache；ModelMesh archived 2026-04-14 不作 live 选项 | §7 |
| Gateway 集成两路通向网关层 | LLMISVC 自动建 InferencePool/EPP（GIE GA v1.0.0）；Envoy AI Gateway TPS 限流 | §8；6.1/6.2/6.3 |

## 练习

1.（计算 · [10]）canary 流量比例与错误率代入（式 (2)）。组内 weight 旧版 9、新版 1。(a) 求 $w$；(b) 设 $e_{\mathrm{old}}=0.001$、 $e_{\mathrm{new}}=0.02$，求 $e(w)$；(c) 若把 weight 改成旧 90、新 10， $w$ 与 $e(w)$ 变不变？先预测 (c) 再算。校验：(a) $w=0.1$；(b) $e=0.0029$（0.29%）；(c) 比例共乘不变， $w$ 仍 0.1（§6 坑注不变式）。

2.（计算 · [20]）冷启动暴露与模式选型（式 (1)）。 $t_{\mathrm{grace}}=30$ s。(a) $\lambda=0.05$ req/s 时 $p_{\mathrm{cold}}$；(b) $\lambda=0.5$ req/s 时 $p_{\mathrm{cold}}$；(c) 若 $t_{\mathrm{cold}}=60$ s，分别求每请求平均额外冷启动延迟，并判断哪种流量形态适合 Knative scale-to-zero。先预测 (c) 的选型再算。校验：(a) $e^{-1.5}\approx 0.223$；(b) $e^{-15}\approx 3.1\times 10^{-7}$；(c) 稀疏（0.05）暴露 22.3% 适合 scale-to-zero，稠密（0.5）趋零但本不需缩零——与 §5 读数一致。

3.（推导 · [30]）证命题 1（canary 错误预算上界）。(a) 由式 (2) 解 $e(w)\le e_{\max}$，分 $e_{\mathrm{new}}>e_{\mathrm{old}}$ 与 $e_{\mathrm{new}}\le e_{\mathrm{old}}$ 两情形，导出式 (3) 与「后者不约束 $w$」；(b) 代入 $e_{\mathrm{old}}=0.001$、 $e_{\mathrm{new}}=0.02$、 $e_{\max}=0.002$ 验证 $w_{\max}\approx 0.0526$，并验证 $w=0.1$ 撞穿；(c) 给边界反例： $e_{\mathrm{new}}=e_{\mathrm{old}}$ 时 $e(w)$ 与 $w$ 无关（式 (3) 分母为零，须用情形二而非套公式）。校验：(a) 与命题 1 陈述一致；(b) $e(0.1)=0.0029>0.002$；(c) $e_{\mathrm{new}}=e_{\mathrm{old}}$ 时 $e(w)\equiv e_{\mathrm{old}}$（特例锚）。

4.（代码 · [30]）LLMInferenceService canary 配置练习（教学用，非生产配置）。(a) 写两个 LLMInferenceService（v1 weight 9、v2 weight 1，同 group 同 model name），标出 controller 会自动建哪些子资源；(b) 指出若 v2 改用不同 model name 会发生什么（条件与 reason）；(c) 说明 promote v2 的操作（force-stop v1）与 rollback 路径；(d) 解释为何 v2 起步用 weight:1 而非 weight:0。校验：(a) Gateway/HTTPRoute/InferencePool×2/EPP（§3 图）；(b) GroupDegraded=True、MemberDivergence（§6）；(c) stop=true 释放 GPU 保资源（§6）；(d) 避免 CDS+RDS 同时更新瞬断（§6 dark 警告）。

## 参考

- [KServe, kserve-docs](../references.md)：key: kserve-docs，[C] 官方规格披露·一手权威（v0.21，2026-11-29 核实）——双轨 CRD（InferenceService v1beta1 / LLMInferenceService v1alpha2 storage/v1alpha1 served，建在 llm-d 上自动建 Gateway+InferencePool+EPP）、LLM 仅基础单节点逐字、内置 generative runtime 仅 vLLM、Knative vs Standard 模式对照表、KPA 60 s stable/6 s panic/2×、llmisvc canary weight 比例对称/dark 警告/stop=true、InferenceService canary serverless + Standard #5912、LocalModelCache 15-20min→~1min、KernelCache/Modelcar、ModelMesh archived 2026-04-14、Envoy AI Gateway（§2-§8）
- [KServe, kserve-repo](../references.md)：key: kserve-repo，教学参照+官方实现（v0.21.0，2026-09-25，2026-11-29 核实）——config/runtimes v0.21.0 15 个/v0.14.0 10 个均无 kserve-sglangserver（contents API）、LLMInferenceService CRD v1alpha2 storage（tarball）、release #5912 Standard canary（§4/§6）
- [llm-d, llmd-docs](../references.md)：key: llmd-docs，[C]（v1.0，2026-11-29 核实）——llm-d 架构（vLLM 引擎 + K8S 编排 + 智能路由）、InferencePool + role 标签、EPP Filter-Score-Pick（§3/§8，详 5.3/6.1/6.2）
- [Kubernetes SIGs, gie-docs](../references.md)：key: gie-docs，[C]（v1.6.2，2026-11-29 核实）——InferencePool inference.networking.k8s.io/v1 GA since v1.0.0=2025-09-09、本体只 API/协议/conformance、lwepp round-robin 参考、生产 scoring 在 llm-d-router、InferenceModel 移除→InferenceObjective（§8，详 6.1）
- [Kwon et al., 2023](../references.md)：vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention，arXiv:2309.06180，[A]（key: vllm）——KServe 内置 runtime/production-stack 引擎底座，引擎内部机制见 inference 5.x（§4）
- 跨维度指引（纯文字）：inference 1.1（goodput/attainment）、inference 8.4 §4（Dynamo 编排层定位）、inference 9.1（成本计算）、inference 5.4（LoRA）；cluster 1.1（GPU 资源模型）、2.2（配额准入）、5.2（autoscaling/冷启动 break-even）、5.3（PD 分离部署）、5.4（多模型）、6.1/6.2（GIE/EPP 路由）、6.3（限流）——本章只点边界不展开
