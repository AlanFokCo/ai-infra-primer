# cluster 维度：目录、依赖图与进度表

cluster 维度讲 K8S/Ray 平台编排层全栈——models 回答「模型是什么」（前向的数学），training 回答「参数怎么来」（反向、优化、并行与配方），inference 回答「模型如何以低延迟、低成本、高吞吐服务请求」（serving 运行时系统），gpu 回答「硅片与通信基底如何把算子跑快、把数据搬动」（kernel 实现、硬件机制、transport 级通信），cluster 回答「**workload 如何在机群上被放置、调度、编排、联动、隔离、观测**」：GPU 资源模型与容器化、批调度与多租户、训练作业编排与容错、Ray 集群与 RL 编排、推理服务平台、AI 网关、混部与利用率、可观测性与集群可靠性、Agent Sandbox、生产合流，共 10 个 Part / 35 章，是五维度中的第五个、最后一维。写法与 models / training / inference / gpu 同规：公式级推导不跳步、逐公式附符号表、与官方 docs 和实现代码对照；数值事实（版本 / GA 状态 / 开销数字 / 利用率 / 统计）全部带出处并标注证据等级 [A]/[B]/[C]/[W]（定义见 [STYLE_GUIDE.md](../STYLE_GUIDE.md)；cluster 对平台官方 docs 与无 paper 官方 repo 锚点的口径细化见 spec §4.1——[C]「官方规格披露·一手权威」是平台机制事实的最高证据档，闭源未披露细节只讲已披露信息、禁推测当事实）；教材笔法（R2）自始适用（spec §4.6，无 retrofit 轮）。**cluster 重定义（2026-11-24 用户裁定）**：原通信 scope（EP all-to-all、Ring Attention 通信细节、集合通信与网络拓扑、NVLink/IB 层级）全部并入 gpu 维度，cluster 重定义为 K8S/Ray 平台编排层。**seam 规则（2026-11-29 用户确认，spec §2）**：平台编排（K8S/容器/Sandbox/作业调度/device plugin/调度策略/混部/网关/部署架构/Ray 编排）归 cluster；硬件机制与通信全栈归 gpu（MIG/vGPU/SR-IOV 硬件分区机制 → gpu 11.1，XID/ECC 硬件诊断 → gpu 11.3，Nsight profiling → gpu 11.2）；训练算法与系统账归 training；serving 算法与引擎运行时归 inference；模型侧数学形式归 models，cluster 不涉及。**recap-not-re-derive 是 cluster 的核心纪律**——cluster 的 recap 网比 gpu 更密：training 8.5 已走读 veRL 模块、inference 8.4 §4 已推 Dynamo 成本模型、training 7.3/7.4 已交付中断统计与 MTBF/Young-Daly、inference 1.3/9.1 已推排队账、gpu 11.1/11.3 已交付硬件分区与故障诊断——每章大纲必须声明 recap 源章号 + 本章平台增量，evaluator 把「重推已交付公式 / 重做 veRL 模块走读 / 重推 Dynamo 成本模型 / 重推 M/M/1」判 S2（spec §2/§4.2）。对兄弟维度依赖一律纯文字交叉指引 + recap 一句，不重复展开、不放死链。K8S/Ray 基本原理不展开（读者已会，用户 2026-11-29 裁定），P1（1.1）与 P4（4.1）各留一节最小 recap；非 NVIDIA GPU 平台编排细节、边缘/CPU 集群不覆盖（Slurm 仅作选型对照，10.3）。

本文件是全维度唯一进度事实源：逐章状态见下方进度表，各波 evaluator 审查结论追加在文末审查记录区。章节大纲与波次划分的唯一设计事实源是 [spec](../docs/superpowers/specs/2026-11-29-cluster-dimension-design.md)；文献索引与术语表见 [references.md](references.md)。

## 前置知识

- **training 维度相关章**：4.1/5.x（DP/TP/PP/EP/CP 并行算法与通信账、ring 消息量与 α-β 模型）、7.3（Llama3 中断统计/SDC/spike 监控）、7.4（checkpoint 字节账/MTBF/Young-Daly 最优间隔/§4 异步 staging/§6 straggler 闭环/练习 3 作业级 MTBF 规模律）、8.5（RL 四模型/两引擎/weight sync resharding 数学/veRL 模块走读）——或同等知识；本维度只 recap 一句 + 纯文字指引，不重推导，只接 K8S/Ray 编排/调度/运行/监控的平台增量
- **inference 维度相关章**：1.3/9.1（M/M/1/Kingman/attainment 排队账、容量成本 USD/M）、8.2-8.4（PD goodput/xPyD/KV 传输语义/Dynamo 编排层成本模型与 planner）、8.5（弹性触发账/SLO 伸缩/grace period/训推共调度）、9.3（rollout 引擎 sleep/wake/colocate vs disagg/async rollout）——或同等知识；cluster 只接部署形态/网关 plumbing/伸缩接线/平台编排增量
- **gpu 维度相关章**：7.x（NVLink 域/NUMA min 账）、9.2（GDR 硬件路径）、10.1（fabric 拓扑/收敛比/rail-optimized）、11.1-11.3（MIG/vGPU 硬件分区/DCGM profiling/XID ECC 故障诊断）——或同等知识；cluster 只接平台侧策略配置/编排/放置增量，不重推硬件机制
- **models 维度**：cluster 不涉及模型侧数学形式；RL/serving 例若需模型锚点沿 inference 口径引用，给纯文字指引
- **K8S 基础**：Pod/Deployment/CRD/controller/scheduler 概念——读者假设已会，本维度不讲基本原理；1.1 留一段最小 recap（≤300 字概念回指，不展开原理，spec §4.2）
- **Ray 基础**：task/actor/object store/placement group 概念——同上；4.1 留一段最小 recap（≤300 字）
- 线性代数与概率论：同 models 维度；编程：能读部署配置/CRD/编排接口级代码（helm values、RayJob yaml、resource pool config、device plugin 配置、scheduler plugin 接口）——cluster 代码 scope 以配置级/编排接口级为主，不做引擎模块全量走读（veRL 模块走读归 training 8.5 §6、Dynamo router 代码归 inference 8.4 §4、vLLM/SGLang 引擎归 inference P5-P6）

章节自包含：每个公式附符号表；跨章前置概念给纯文字指引，不重复展开。recap 兄弟维度公式时一律把兄弟维度符号翻译为本维度约定（spec §4.3 翻译硬规则：training d（DP 度）→ n（rank 数）、fleet 禁裸 n 用 n_GPU/n_node、ρ 专归排队利用率（收敛比禁 ρ，写文字或 r_sub）、GPU 利用率用 u_GPU（禁裸 u——inference 8.5 u=quota 利用率、9.1 u_P/u_D=GPU 时价）、配额禁 q（q=inference TTFT 预算，用 q_quota）、T 专归序列长（checkpoint 间隔用 T*/τ_ckpt）、goodput 时间占比 G vs inference 吞吐 𝒢 章首声明、作业故障率 p_fail（禁混 gpu 11.3 per-flit p）、α/β 章首声明通信语义），附一句口径注。已交付公式只 recap 忠实性核对，不重推导（spec §4.2 / §6.3 强制清单）。

锚定纪律：官方实现引用一律到 repo + 文件 + 函数级并记录核实日期；平台机制事实以官方 docs（kubernetes.io / NVIDIA docs / docs.ray.io / kubeflow.org / volcano.sh / kueue.sigs.k8s.io / kserve.github.io / koordinator.sh / gvisor.dev / katacontainers.io / gateway-api-inference-extension.sigs.k8s.io / llm-d.ai 等）为最高证据档（[C] 官方规格披露·一手权威，spec §4.1）；版本/GA 状态是 cluster 的高频事实，全部经 research pass 核实当前状态，标注核实日期 + 版本锚，不凭记忆；库内部类名/路径随版本漂移时，正文标注核实时的版本或 tag。

## 目录

### Part 1 · GPU 资源模型与容器化（`01-gpu-resource-model/`，4 章，W1）· 1.1 含 K8S 最小 recap 节

- 1.1 Device Plugin 与 GPU 资源模型（`01-device-plugin-resource-model.md`）
- 1.2 GPU 共享与分区策略（`02-gpu-sharing-partitioning-strategies.md`）
- 1.3 DRA 与拓扑感知分配（`03-dra-topology-aware-allocation.md`）
- 1.4 GPU Operator 与运行时栈（`04-gpu-operator-runtime-stack.md`）

### Part 2 · 批调度与多租户（`02-batch-scheduling/`，4 章，W1）

- 2.1 Gang Scheduling 与 Volcano（`01-gang-scheduling-volcano.md`）
- 2.2 队列、配额与抢占（`02-queues-quota-preemption.md`）
- 2.3 拓扑感知调度（`03-topology-aware-scheduling.md`）
- 2.4 公平共享与多租户隔离（`04-fair-sharing-multi-tenancy.md`）【重】

### Part 3 · 训练作业编排与容错（`03-training-orchestration/`，4 章，W2）

- 3.1 Training Operator 与 JobSet（`01-training-operator-jobset.md`）
- 3.2 弹性训练编排（`02-elastic-training-orchestration.md`）
- 3.3 Checkpoint 编排（`03-checkpoint-orchestration.md`）【重】
- 3.4 集群级故障检测与恢复编排（`04-fault-detection-recovery-orchestration.md`）

### Part 4 · Ray 集群与 RL 编排（`04-ray-rl-orchestration/`，4 章，W2）· 4.1 含 Ray 最小 recap 节

- 4.1 KubeRay 与 Ray 集群 on K8S（`01-kuberay-ray-cluster.md`）
- 4.2 RL 集群架构（`02-rl-cluster-architecture.md`）
- 4.3 Weight Sync 与异步 RL 编排（`03-weight-sync-async-rl-orchestration.md`）
- 4.4 RL 数据管线与 Reward 服务（`04-rl-data-pipeline-reward-services.md`）

### Part 5 · 推理服务平台（`05-serving-platform/`，4 章，W3）

- 5.1 KServe 与 Serving CRD（`01-kserve-inferenceservice.md`）
- 5.2 Serving 弹性与 Autoscaling（`02-serving-autoscaling-elasticity.md`）【重】
- 5.3 PD 分离部署（`03-pd-disaggregation-deployment.md`）
- 5.4 Production-Stack 与多模型编排（`04-production-stack-multi-model.md`）

### Part 6 · AI 网关（`06-ai-gateway/`，3 章，W3）

- 6.1 Gateway API Inference Extension（`01-gateway-api-inference-extension.md`）
- 6.2 路由与负载均衡（`02-routing-load-balancing.md`）
- 6.3 限流、配额与多模型治理（`03-rate-limiting-quota-governance.md`）

### Part 7 · 混部与利用率（`07-colocation/`，3 章，W4）

- 7.1 在离线混部架构（`01-colocation-architecture.md`）
- 7.2 干扰隔离与抑制（`02-interference-isolation.md`）【重】
- 7.3 利用率开销核算与潮汐调度（`03-utilization-tidal-scheduling.md`）

### Part 8 · 可观测性与集群可靠性（`08-observability-reliability/`，3 章，W4）

- 8.1 GPU Fleet 可观测性（`01-gpu-fleet-observability.md`）
- 8.2 Fleet 可靠性与 Goodput 计算（`02-fleet-reliability-goodput.md`）【重】
- 8.3 容量规划与成本（`03-capacity-planning-cost.md`）

### Part 9 · Agent Sandbox（`09-agent-sandbox/`，3 章，W5）

- 9.1 沙箱隔离机制（`01-sandbox-isolation-mechanisms.md`）【重】
- 9.2 K8S Sandbox 编排（`02-k8s-sandbox-orchestration.md`）
- 9.3 RL 与 Agent 沙箱（`03-sandbox-for-rl-agents.md`）

### Part 10 · 生产合流（`10-production-integration/`，3 章，W5）

- 10.1 组件联动全景（`01-component-linkage-panorama.md`）
- 10.2 端到端集群构建（`02-end-to-end-cluster-builds.md`）
- 10.3 集群选型与演进（`03-cluster-selection-evolution.md`）

## Part 依赖图

```mermaid
graph LR
    P1["P1 GPU 资源模型"] --> P2["P2 批调度多租户"]
    P1 --> P3["P3 训练编排容错"]
    P2 --> P3
    P1 --> P4["P4 Ray RL 编排"]
    P2 --> P4
    P1 --> P5["P5 推理服务平台"]
    P2 --> P5
    P5 --> P6["P6 AI 网关"]
    P1 --> P7["P7 混部利用率"]
    P2 --> P7
    P3 --> P8["P8 观测可靠性"]
    P7 --> P8
    P1 --> P9["P9 Agent Sandbox"]
    P4 --> P9
    P6 --> P10["P10 生产合流"]
    P8 --> P10
    P9 --> P10
```

基础线 P1→P2（资源模型→调度），三条 workload 线 P1/P2→P3（训练）、P1/P2→P4（RL）、P1/P2→P5→P6（serving→网关），横切 P1/P2→P7（混部）、P3/P7→P8（观测）、P1/P4→P9（沙箱），P10 合流收 P6/P8/P9。**17 边**。波次序与依赖一致（W1=P1+P2 / W2=P3+P4 / W3=P5+P6 / W4=P7+P8 / W5=P9+P10）；波内依赖边（P1→P2、P5→P6、P7→P8、P9→P10 等）由 writer brief 大纲固定 + 并行写作（gpu/inference 先例）。章级 recap 接口与前瞻指针：recap 接口 1.2←gpu 11.1、2.3←gpu 10.1、3.3←training 7.4、4.2←training 8.5+inference 9.3、5.3←inference 8.2-8.4、6.1←inference 8.4§4、8.2←training 7.3/7.4——定义章早于使用章；波内前瞻 1.1→3.4（device plugin 健康→故障编排）、2.1→3.1（gang→作业编排）、4.4→9.3（RL 数据→沙箱）；跨波前瞻 1.4→8.1（DCGM exporter→观测）、3.4→8.2（故障编排→fleet goodput）、5.2→7.3（弹性→潮汐）。

## 进度表

状态取值与流转：未开始 → 已写（write pass 完成）→ 审查中（evaluator 对抗审查与修复进行中）→ 已关闭（S1/S2 findings 全部修复、复审通过）。更新规则：每章状态变化即改对应行，随同该波 commit 提交（spec §6.4 / §6.5）；其他文件不重复维护进度。

### Part 1 · GPU 资源模型与容器化（W1）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 1.1 Device Plugin 与 GPU 资源模型 | 01-device-plugin-resource-model.md | 已关闭 |
| 1.2 GPU 共享与分区策略 | 02-gpu-sharing-partitioning-strategies.md | 已关闭 |
| 1.3 DRA 与拓扑感知分配 | 03-dra-topology-aware-allocation.md | 已关闭 |
| 1.4 GPU Operator 与运行时栈 | 04-gpu-operator-runtime-stack.md | 已关闭 |

### Part 2 · 批调度与多租户（W1）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 2.1 Gang Scheduling 与 Volcano | 01-gang-scheduling-volcano.md | 已关闭 |
| 2.2 队列、配额与抢占 | 02-queues-quota-preemption.md | 已关闭 |
| 2.3 拓扑感知调度 | 03-topology-aware-scheduling.md | 已关闭 |
| 2.4 公平共享与多租户隔离 | 04-fair-sharing-multi-tenancy.md | 已关闭 |

### Part 3 · 训练作业编排与容错（W2）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 3.1 Training Operator 与 JobSet | 01-training-operator-jobset.md | 已关闭 |
| 3.2 弹性训练编排 | 02-elastic-training-orchestration.md | 已关闭 |
| 3.3 Checkpoint 编排 | 03-checkpoint-orchestration.md | 已关闭 |
| 3.4 集群级故障检测与恢复编排 | 04-fault-detection-recovery-orchestration.md | 已关闭 |

### Part 4 · Ray 集群与 RL 编排（W2）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 4.1 KubeRay 与 Ray 集群 on K8S | 01-kuberay-ray-cluster.md | 已关闭 |
| 4.2 RL 集群架构 | 02-rl-cluster-architecture.md | 已关闭 |
| 4.3 Weight Sync 与异步 RL 编排 | 03-weight-sync-async-rl-orchestration.md | 已关闭 |
| 4.4 RL 数据管线与 Reward 服务 | 04-rl-data-pipeline-reward-services.md | 已关闭 |

### Part 5 · 推理服务平台（W3）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 5.1 KServe 与 Serving CRD | 01-kserve-inferenceservice.md | 已关闭 |
| 5.2 Serving 弹性与 Autoscaling | 02-serving-autoscaling-elasticity.md | 已关闭 |
| 5.3 PD 分离部署 | 03-pd-disaggregation-deployment.md | 已关闭 |
| 5.4 Production-Stack 与多模型编排 | 04-production-stack-multi-model.md | 已关闭 |

### Part 6 · AI 网关（W3）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 6.1 Gateway API Inference Extension | 01-gateway-api-inference-extension.md | 已关闭 |
| 6.2 路由与负载均衡 | 02-routing-load-balancing.md | 已关闭 |
| 6.3 限流、配额与多模型治理 | 03-rate-limiting-quota-governance.md | 已关闭 |

### Part 7 · 混部与利用率（W4）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 7.1 在离线混部架构 | 01-colocation-architecture.md | 已关闭 |
| 7.2 干扰隔离与抑制 | 02-interference-isolation.md | 已关闭 |
| 7.3 利用率开销核算与潮汐调度 | 03-utilization-tidal-scheduling.md | 已关闭 |

### Part 8 · 可观测性与集群可靠性（W4）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 8.1 GPU Fleet 可观测性 | 01-gpu-fleet-observability.md | 已关闭 |
| 8.2 Fleet 可靠性与 Goodput 计算 | 02-fleet-reliability-goodput.md | 已关闭 |
| 8.3 容量规划与成本 | 03-capacity-planning-cost.md | 已关闭 |

### Part 9 · Agent Sandbox（W5）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 9.1 沙箱隔离机制 | 01-sandbox-isolation-mechanisms.md | 已关闭 |
| 9.2 K8S Sandbox 编排 | 02-k8s-sandbox-orchestration.md | 已关闭 |
| 9.3 RL 与 Agent 沙箱 | 03-sandbox-for-rl-agents.md | 已关闭 |

### Part 10 · 生产合流（W5）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| 10.1 组件联动全景 | 01-component-linkage-panorama.md | 已关闭 |
| 10.2 端到端集群构建 | 02-end-to-end-cluster-builds.md | 已关闭 |
| 10.3 集群选型与演进 | 03-cluster-selection-evolution.md | 已关闭 |

## 审查记录

各波 evaluator 对抗审查的结论追加在此处（流程、severity 分级与 verification log 要求见 spec §6.3）。此处只记汇总；完整 findings 表与 verification log 存各波审查档案（`docs/reviews/`）。

| 波次 | 日期 | 覆盖章节 | 审查轮次 | S1 | S2 | S3 | 未关闭 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W0 | 2026-11-29 | spec 本身（10 Part/35 章大纲）+ 脚手架 | builder-check ×1 + 四路独立对抗审查 ×1（A P1-P2/B P3-P4/C P5-P8/D P9-P10+设计）+ 逐任务 fresh reviewer ×3（T2T3/T4T5 合并） | 2→0（全修） | 9（raw 10 去重，全修） | 33（逐条判定：高价值者已修，余接受留对应波 writer brief） | 0 | **放行（W1 开工放行）**。spec 四路档案 docs/reviews/cluster-spec-review-{a,b,c,d}.md + builder-check 档案 docs/reviews/cluster-w0-builder-check.md；脚手架全绿：references 10 Part 102 条 + 术语表（parse-check groups=10 entries=102）；README 35 章进度表 + 17 边依赖图 + 16 行指针盘点；lint cluster 分支 + 168 章回归全过；STYLE_GUIDE 五维度泛化 5 行条款零漂移；站点 DIMENSIONS cluster 断言 {0,0,50} + 12 字段 UI 对象 + 17 边 graph + FORTHCOMING.cluster 移除 + cluster/根 README 全 scope；全量 QA 绿（build:content cluster 0 章/0 Part/102 refs + 回归 models 51/training 39/inference 37/gpu 41，build 218 页零 KaTeX，pagefind 168 页/119251 词，check-links 218 页/6589 引用零断，qa-shots 46 样页×桌面移动 108 shots 全过，dist 无 /cluster/ live W1）。 |

| W1 | 2026-11-29 | P1+P2 8 章（1.1-1.4 / 2.1-2.4，2.4【重】） | 4 writer（T2-T5）+ P1/P2 task reviewer + T6 adversarial + fix round 1 + scoped re-review + QUALITY design-eye（19 图：17 放行 + 2 redraw 修） | 0 | 8（P1×3 + P2×5，全修，scoped re-review 8/8 ADDRESSED，独立 Python 29/29） | raw 15（P1×3 / P2×6 / T6×6，跨报重复）逐条判定：高价值者 fix round 1 全修（gpu 7.2 式(4) / u_quota / t 时刻 / 练习 2c caveat / 顶点符号 / 大量 / α 重载 / w→Δ），余接受留 W2（MIG 0.08 教学假设 / r 复用符号微瑕 / schema additionalGids 等）；fix-introduced 1 minor（2.4「其实」→「实际」）T7 已修 | 0 | **放行（W2 开工放行）**。T6 档案 docs/reviews/cluster-w1-review-p1p2.md（强制重推导全 PASS：gang 死锁充要 + DRF 五性质 PDF Thm 逐条 + 拓扑弧计数）；refs 回写 forward+reverse 0 缺口（10 条被引累加 + 3 条反向修正：koordinator-docs 移除 2.4、kueue-repo/volcano-repo 移除 2.3——W0 预填未实际引用）+ T1 flag F1-F8 全执行（F1 必做：Volcano 26 注册 plugins + util = 27 子目录）+ glossary W1 新词 35 行（DRF 五性质族 / sharing incentive / DRS / Kueue 配额三字段等，101→136）；research errata：ComputeDomain CR group resource.nvidia.com/v1beta1（r1/W1-sources doc-side 对齐，章 1.3 已正确）；断言 {8,2,50}；全量 QA 绿（build:content cluster 8 章/2 Part/102 refs + 回归 models 51/training 39/inference 37/gpu 41，build 230 页零 KaTeX，pagefind 176 页/122788 词，check-links 230 页/6881 引用零断，qa-shots 49 样页×桌面移动 114 shots 全过，fig-check cluster-p01 11 图/p02 8 图注册审计 PASS，/cluster/ live 翻转）。 |

| W2 | 2026-11-29 | P3+P4 8 章（3.1-3.4 / 4.1-4.4，3.3【重】） | 4 writer（T2-T5）+ P3/P4 task reviewer + T6 adversarial + fix round 1/2 + scoped re-review + QUALITY design-eye（21 图：17 放行 + 4 redraw 修） | 0 | 6（P3-M6 + P4-F1/F2/F3/F4 + T6-F1，全修，scoped re-review S2 6/6 ADDRESSED，独立 Python 全 PASS） | raw 20 去重 15（P3×7 / P4×4 / T6×9，跨报重复）逐条判定：高价值者 fix round 1 全修（bare p / C(T) 翻译注 / 中英夹写 / r3 leak / 呢 / 数千万月 / τ/2 口径 / 命题 4 归 5.4 / Q=Δ̄·b / 六 alpha gate / 62.5% 教学例 / 五层链 / z√Λ / bytes_tok 互注 / L409 归因 / 混合负载 / τ_t 舍入），trivial 残留（T6-F3 总结表 Unicode Δ̄ / N1 裸 §3→4.2 §3 / N3 措辞 / D1 3.1 内部 ID）fix round 2 全清 | 0 | **放行（W3 开工放行）**。T6 档案 docs/reviews/cluster-w2-review-p3p4.md（强制重推导 199 项独立 Python 全 PASS：3.1 E[F] 守恒 + 3.2 时间界 65s/break-even k*13.6 + 3.3 争用 J*27.3 耦合 8.64 + 3.4 Poisson 尾 + 4.1 STRICT_PACK 空闲反例 + 4.3 版本时钟 Little + 4.4 RM sizing；recap 全合规无越界，4.2 §5 vs 4.4 seam 清洁）；refs 回写 forward+reverse **0 缺口**（12 条被引累加 + areal-repo/openrlhf-repo += 4.4；**hybridflow += 4.3 only、vllm 不累加**——4.4 终文未引 hybridflow/vllm，T5 F2 flag 按实际文本反向修正，沿 W1 先例）+ T1 flag F-1..F-8 全执行 + F-T2-1..4（jobset 六 alpha gate + ElasticJobSet 精化 / trainer 双弹性 TODO + scale 子资源 + PET_NNODES）+ **2 新条目**（areal-2-report [A] 2607.01120v2 深引立 / vllm-weight-updates-docs [C] 四阶段协议，parse-check groups=10 entries=104）+ glossary W2 新词 21 行 + 3 行扩展（136→157）；断言 **{16,4,50}**；**W2 errata pointer-only 10 条**（gpu 11.1 ×3 / 11.3 ×5 / inference 8.5 L9+L162）multiset 验证逐行 math-span 保留 + 零数值删除（新增数字均章号指针）+ 回归 models 51/training 39/inference 37/gpu 41 不变；2.1 W1 内部 ID leak 清（internal-ID grep 全 cluster 0）；全量 QA 绿（build:content cluster **16 章/4 Part/104 refs/7.6 万 CJK** + 回归 models 51/345、training 39/87、inference 37/83、gpu 41/88，build **240 页**零 KaTeX，pagefind **184 页/126471 词**，check-links **240 页/7157 引用零断**，qa-shots **51 样页×桌面移动 118 shots 全过** + og.png 重生成，fig-check cluster-p03 9 图/p04 12 图 + 注册审计 21 图 PASS）。 |

| W3 | 2026-11-29 | P5+P6 7 章（5.1-5.4 / 6.1-6.3，5.2【重】） | 4 writer（T2-T5）+ P5/P6 task reviewer + T6 adversarial + fix round 1 + scoped re-review + QUALITY design-eye（25 图：17 放行 + 8 redraw 修） | 0 | 6（P5-I1/I2 + T6-F2 + T1-a/b/c，全修，scoped re-review 18/18 ADDRESSED〔S2/Important 6 + S3 12〕，独立 Python T6 244/244 + P5 76 + P6 92 + re-review 44 项核全闭合） | 12（P5-M1..M6 + T6-F4 + P6-S3-1..5，fix round 1 全修，re-review 12/12 ADDRESSED）；fix-introduced 2 minor（N-1 命名「Envoy Agent Router」→Agent Router / N-2 internal-ID「T7 新立条目」）+ deferred 2 minor（D-1 5.1 更名注 / D-2 5.3 multinode LWS 双路径）T7 全修 | 0 | **放行（W4 开工放行）**。T6 档案 docs/reviews/cluster-w3-review-p5p6.md（强制重推导 244/244 PASS：5.2 break-even I* 三档 + 频率非单调 f_peak / 5.3 部署格点最小性 brute-force / 5.4 共享基座显存比 / 6.1 T_be + 命中放大 / 6.2 f* + session 复用 / 6.3 突发上界 + 过载无稳态 + 成本归属守恒 98；recap 全 11 源合规无越界，5.2/5.3/5.4 seam 清洁）；refs 回写 forward+reverse **0 缺口**（27 条被引累加 + **1 反向修正 vllm-weight-updates-docs 移除 4.3**——W0 预填终文未直引〔经 openrlhf-repo 转引〕，沿 W1 koordinator 先例 + **agent-router-docs [C] 新立**〔6.3 token-based 限流唯一一手 docs，theagentrouter.ai usage-based-ratelimiting〕+ T1 flag F-1..F-13 全执行〔dynamo-docs/repo ComponentType v1beta1 严格 enum 纠正 subComponentType=v1alpha1 workaround / aibrix-docs Pooled autoscaling 未落地 Issue #1260 caveat / k8s-hpa HPAScaleToZero v1.37 beta 默认开 object/external 可 minReplicas=0 精化 / kserve-docs llmisvc-deps 页 InferenceModel/extensionRef 旧名滞后 GIE v1 注 / keda always-active 源码锚 / lws types 行锚等〕，parse-check groups=10 entries=105）+ glossary W3 新词 22 行（KServe/llm-d/canary/break-even/activation/WVA/ComponentType/InferenceObjective/Agent Router/usage-based 等，157→179）；断言 **{23,6,50}**；4 minor 全清（N-1/N-2/D-1/D-2，internal-ID grep 全 cluster 0）；全量 QA 绿（build:content cluster **23 章/6 Part/105 refs/10.9 万 CJK** + 回归 models 51/345、training 39/87、inference 37/83、gpu 41/88，build **249 页**零 KaTeX，pagefind **191 页/129330 词**，check-links **249 页/7451 引用零断**，qa-shots **53 样页×桌面移动 122 shots 全过** + og.png 重生成，fig-check cluster-p05 13 图/p06 12 图复跑 25 图 + T8 注册审计 25/25 worstTextOver=0 maxDelay≤1.5）。 |

| W4 | 2026-11-30 | P7+P8 6 章（7.1-7.3 / 8.1-8.3，7.2/8.2【重】） | 3 writer（T2-T4）+ P7/P8 task reviewer + T5 fresh adversarial + fix round 1/2 + scoped re-review + QUALITY design-eye（29 图：28 放行 + 1 redraw 修） | 0 | 6（P7-I1/I2/I3 + P8-F1/F2/F3，即 T5 S2-1/S2-2/S2-3 去重，全修，scoped re-review 18/18 ADDRESSED〔S2×6+S3×12〕，T5 独立 Python 344/344 + re-review 独立核全闭合） | raw 16 去重 13（P7×5 / P8×3 / T5×8，跨报重复）逐条判定：12 高价值者 fix round 1 全修（命题 3 strictness 非严格+平台区 / 1/k_rep 消歧 / exact ū2=0.7921875 / 禁裸 u+8.5 翻译注 / tidal tick 20:00 / 8.1 注册表补全 26 field+for 上界注 / both→两者均 / M_1 四位舍入注 / λ 独立 Poisson+指数假设声明 / Unicron 三数三场景 / ByteCheckpoint [A] 引文 / fleet 16384 vs 4096 跨章注），S3-5 C_cap 跨章双语义（pre-existing，7.1 在线 request vs 2.2/8.2/8.3 集群总）接受留 W6 sweep；fix-introduced 2 minor（N1 process-leak「W4 research」/ N2「两两完全相关」配对歧义）fix round 2 全清；deferred 4 minor（D1 图裸 u / D2 λ 措辞 / D3 总结式号 / D4 display 精度）T6 closeout 全修 | 0 | **放行（W5 开工放行）**。T5 档案 docs/reviews/cluster-w4-review-p7p8.md（强制重推导 344/344 PASS：7.2 Pareto 单调 + CAT way 守恒 + MBA 每核 + CAT-MBA 耦合 + CPU suppress 条件保护 + 8.2 min-exp 形式证明 + Monte Carlo seed 20261130 + fault domain 8 倍缩放 1440.6 vs 1251.5 + goodput 四项 disjoint G=95.7819% + 8.3 统计复用 11.11% + TCO 13564.5 + break-even 两路线差 1.11e-16；recap 全 6 章合规无越界，min-exp 证明是 spec 指定增量）；refs 回写 forward+reverse **0 缺口**（15 条被引累加〔含 flag 未列 0 缺口补：k8s-device-plugin-repo += 7.2、megascale/llama3/nvsentinel-repo += 8.1、asi/katalyst-blog/alibaba-colocation-blog/google-eurosys21/borg += 7.3〕+ **1 反向修正 harvestvm 移除 7.1**——W0 预填终文未实际引用，沿 W1 koordinator 先例，条目留 P7 W0 收录位注记）+ T1 flag **F-1..F-16 全执行**（katalyst-docs Tidal URL 漂移→user-guide/tidal-colocation/ + reclaim 两公式 + QRM concepts.md L33 typo 注 / koordinator-docs reclaim=limit−reservation 实现口径纠正 + N-sigma Mid 公式 + resource-model 等 5 页 / koordinator-repo resource.go L27-30 精确 + qos.go L23-27 + resctrl.go LLC/MB 分列 / dcgm-exporter-repo 4.9.0 日期 2026-11-06 + HEAD 4e663a526c + 27 启用=26 指标+1 label + 1.x-compat 弃用别名表 W0 残留销项 / dcgm-docs dcgm_fields.h@v4.7.0 源码权威锚 + 两模式漂移 Pattern A 同 ID 改名 / Pattern B 新 ID 换单位 + ECC 310-313 + 1Hz/100ms r1 采信注 + multiplexing 源码锚 / intel-rdt ⟨verify W4⟩ 销项 kernel resctrl W4 fresh + intel-cmt-cat README 双源，Intel SPA 不作内容源 / megascale footnote 3 veScale 组件级开源 [B] 维持 / c-koordinator 无独立 repo [B] 维持不升级 W0 残留关闭 / unicron 三数三场景 + MTBF day-week 新锚 / asi·borg·google-eurosys21·llama3·katalyst-blog·alibaba-colocation-blog W4 fresh 复核无漂 + llama3 diurnal 1-2% + Borg 两「20%」口径注 / npd-repo·nvsentinel-repo W4 复核无漂 + 行锚）+ **N-1 intel-cmt-cat 并入 intel-rdt / N-2 veScale 并入 megascale 条目注**（不新立条目）+ prometheus-docs storage/alerting_rules 页 URL（2026-11-30 curl 200）+ glossary W4 新词 20 行 + 4 行扩展（179→199：N-sigma/batch-cpu·mid-cpu/动态超卖/QRM/CAT/MBA/CPU suppress/Group Identity/memory QoS/TideNodePool/field-ID/multiplexing/fault domain/min-of-independent-exponentials/ETTR/error budget/统计复用/峰值容量/u_eff/配额保底 vs 用量计费；QoS/reclaim/TCO/break-even 行扩展）+ 断言 **{29,8,50}** + README 6 章已关闭 + W4 审查行 + **根 README cluster 行 23→29 章**（L15/L38，总章数 203/49 留 W6）+ **D1-D4 全修**（D1 7.3 潮汐图裸 u→u_GPU / D2 8.3 λ=0.2 另取教学到达率非 thinning / D3 7.3 总结式 (6)/(7) 对齐 / D4 8.3 u_eff 舍入注 + 192/176×u_eff 精确值口径）；parse-check groups=10 entries=105；全量 QA 绿（build:content cluster **29 章/8 Part/105 refs/14.8 万 CJK** + 回归 models 51/345、training 39/87、inference 37/83、gpu 41/88，build **257 页**零 KaTeX，pagefind **197 页/132739 词**，check-links **257 页/7681 引用零断**，qa-shots **55 样页×桌面移动 126 shots 全过**〔追加 cluster 7.2/8.2〕+ og.png 重生成，fig-check cluster-p07 16 图/p08 13 图复跑 29 图 worstTextOver=0 + injected 29/29）。 |

| W5 | 2026-11-30 | P9+P10 6 章（9.1-9.3 / 10.1-10.3，9.1【重】） | 3 writer（T2-T4：108a3d9/e85bdda/8e66623+ed8d571）+ P9/P10 task reviewer + T5 fresh adversarial + fix round 1（fb09ba4/18db62f/35086ac）+ scoped re-review + QUALITY design-eye（33 图：30 放行 + 3 redraw 修均 P10，58d9c1f/54d13be） | 0 | 7（P9-F1/F2/F3 + P10-F2/F3 + T5-S2-1/S2-2，全修，scoped re-review **18/18 ADDRESSED**〔S2×7 + S1-rubric×1 + S3×10〕，T5 独立 Python 209/209 + P9 120 + P10 44 + re-review 49 全闭合） | raw 12 去重 10（P9×4 / P10×4 / T5×4，T5-S3-1=P10-F1 / T5-S3-3=P9-F4 跨报重复）fix round 1 全修；P10-F1 rubric A3「其实」硬禁计必修（S1-rubric 语气词非事实 S1）；fix-introduced 2 minor（N-1 10.2 L120 warm/cold GKE 标签 seam **T6 已修** / N-2 10.1 N 声明 vs HPA 1↔N 特性标签张力留 W6）；deferred 4（D-1 refs kops 归因回写 T6 执行 / D-2 8.3 §6 L220 开场句反比律同源误留 W6 errata〔证明体/总结表正确〕/ D-3 refs 注册回写 T6 执行 / D-4 β 观察无需修） | 0 | **放行（W6 开工放行，全书 35 章满）**。T5 档案 docs/reviews/cluster-w5-review-p9p10.md（强制重推导 209/209 PASS：9.1 隔离开销双表 + 边界命题 + 密度命题 3 精确式 (m_ov−m_runc)/(m_w+m_ov) / 9.2 warm pool Little residence 下界 + break-even 两 regime + 密度双约束 + Vera 1400-1550/550 / 9.3 reward 吞吐瓶颈判据 + 启动摊薄 t_boot46s / 10.1 串联瓶颈 min(290,70)=70→29.3s + T_wire / 10.2 分池守恒 + gang 量子化 + SLO 残差 194ms / 10.3 gang 碎片 U(k) + 四轴加权；recap 全合规无越界，P9 防御性安全边界合规无攻击内容）；refs 回写 forward+reverse **0 缺口**（14 条被引累加〔13 条目：gvisor-docs/kata-docs/firecracker-paper/firecracker-repo/firecracker-docs/e2b-runtime-repo/areal-repo += 9.3、agent-sandbox-docs += 9.3/10.1、agent-sandbox-repo/nvsentinel-repo += 10.2、k8s-resource-quotas += 9.2、k8s-pod-security/k8s-native-gang += 10.3〕+ **3 反向修正 firecracker-docs 移除 9.2 / dcgm-docs 移除 10.2 / production-stack-docs 移除 10.2**——W0 预填终文未实际引用，沿 W1 koordinator 先例）+ T1 flag **F-1..F-8 全执行**（**aws-snapstart-docs [C] / e2b-vera-blog [C] 两新锚**〔恢复延迟四层口径：FC 本体无数字定性 / SnapStart sub-second optimal 含 Lambda 平台层 / Vera 50ms warm sequential 非 fleet-load / agent-sandbox 92ms kops，禁裸归因 FC〕/ firecracker-docs/repo 本体无 restore 数字 + 归因纪律增补 / kata-repo guest assets versions.yaml@main kernel v6.18.62 / ubuntu resolute 26.04 销项带 HEAD 712ea6f26a32 / e2b-runtime HEAD 漂 75d4fae→3706b2d9 + 「Fresh creates, resumes…forks all take the same path」新句 / e2b-docs filesystem-only snapshot mode / sandboxfusion ⟨verify W5⟩ 移除 + FullStack Bench 2412.00535v6 独立核实销项 / firecracker-paper USENIX citation_author meta 亦漏 Florescu 以 PDF 8 人为准）+ **agent-sandbox-docs warm/cold 归因精炼**（warm 92ms kops k8s 1.35.6 L96/L168/L173 vs cold 42-50s GKE 1.36.2 L100-102，跨环境比值仅量级示意）+ slurm-docs gang_scheduling/priority_multifactor 页锚 + ray-docs resources 页锚 + linux-isolation-docs handle 版本号注（W5 重核条目核实日期翻 2026-11-30，纯回写条目留 2026-11-29）；glossary **199→235**（W5 新词 30 行：sandbox/application kernel/nvproxy/VM-per-pod/CoW/VMGenID/唯一性税/PSA/Pod Overhead/orchestrator/claim/burst-sustained/watch-lag/userfaultfd/fork/SnapStart/managed NetworkPolicy/启动摊薄/session 保活/wiring/组件联动/串联吞吐瓶颈/参考架构/SLO 分解/部署-请求路径/编排层-运行时层/gang 碎片/timeslice gang/fairshare/硬筛四轴 + 前波首现销项 6 行〔eventual consistency 3.2 / logical resources 4.1 / Little's law 4.3 / 控制面数据面 4.4 / lite 4.4 / gang 量子化 5.3〕+ 3 行扩展〔Sandbox 四 CRD / break-even warm pool 镜像 / snapshot 四层口径〕）；断言 **{35,10,50} 全书 35 章满**（W6 锁死 book-complete）；README 6 章已关闭 + W5 审查行 + **根 README cluster 行 29→35 章**（L15/L38，总章数 203/49 留 W6 合流）+ **N-1 minor 修**（10.2 L120 warm/cold recap 标签→kops 1.35.6/GKE 1.36.2 分列 + 跨环境量级示意）；parse-check groups=10 entries=107；全量 QA 绿（build:content cluster **35 章/10 Part/107 refs/17.7 万 CJK** + 回归 models 51/345、training 39/87、inference 37/83、gpu 41/88，build **265 页**零 KaTeX，pagefind **203 页/135089 词**，check-links **265 页/7935 引用零断**，qa-shots **57 样页×桌面移动 130 shots 全过**〔追加 cluster 9.1/10.2〕+ og.png 重生成〔203 章/49 Part/105.7 万字/39107 式〕，fig-check cluster-p09 17 图/p10 16 图复跑 33 图 exit 0 + injected 5/7/5/7/5/4）。 |
| W6 | 2026-11-30 | 全书 35 章一致性 sweep（非新内容波）+ 五维合流 | T1 全书审计（fresh fable）+ T2 兄弟维指针 errata（a917371）+ T3 cluster 残留 sweep（d5dfff0）+ T4 图 census/裸符号 sweep（9b54528）+ T5 closeout | 0 | 0 | 3 类全处置：R-1 7.3 L155 含糊量词→「每次平均丢半个存档间隔」（均匀位置假设 recap training 7.4）T5 修 / R-2 跨维写作约定指针（spec§4.3/R2-N/spec§6.2，兄弟维同源）裁定接受保留 / R-3 合流收尾 T5 执行；T4 surfaced 章侧裸 u（8.3 L244 backtick-math ×2 + L48 面板 + T5 自扫 L254 ×1 / 7.1 L92 小节标题）全修 u_GPU/u_CPU | 0 | **cluster COMPLETE（全书关闭，五维度教材合龙 203 章 / 49 Part）**。T1 档案 docs/reviews/cluster-w6-audit.md（158/158 Python 跨波闭合 + recap 全 35 章忠实无越界 + refs groups10/entries107/glossary235 forward+reverse+arXiv 0 缺口 + 图 census 127/127 injected 0 orphan）；T2 9 条 pointer-only errata multiset PASS（零公式零数值删除，回归 models51/training39/inference37/gpu41 git ls-tree IDENTICAL）；T3 14 文件残留 sweep（refs reverse gaps 3→0 + MC large-n 段逐位补回 + C_cap 双语义 7 章章首注 + 8.3 练习 4a 校验锚 2.0× Python 闭合）；T4 6 图模块 28 行 35 处裸符号 sweep + census 36 diagram 全注册/总注册 127/出框 0；T5 refs/glossary 终 sweep（strict reverse 0 缺口含 3 known inline 例外规范化在案、aws-snapstart-docs/e2b-vera-blog citedBy 9.2 在案、glossary 235 首现章机械核 0 违例〔7 机械假阴逐条目检中文形在章〕、kata-repo 4.4.0 tag versions.yaml 补核 blob b58e4617 与 @main 逐字同无漂条件核闭合）+ **断言永久锁死 {35,10,50} book-complete 注释** + 根 README cluster 行已关闭（W0–W6）+ 项目状态显式总章数行 **203 章 / 49 Part** + og.png 重生成（203 章/49 Part/105.8 万字/39,113 式）+ site/tests 4 pre-existing 刷新（links.test ctx.dim / build-content.test 五维 manifest 结构）21/21 PASS；全量 QA 绿（build:content cluster **35 章/10 Part/107 refs/17.7 万 CJK** + 回归 models 51/345、training 39/87、inference 37/83、gpu 41/88，**grand total 203 章/49 Part/105.75 万 CJK/39113 式/710 refs**，build **265 页**零 KaTeX，pagefind **203 页/135107 词**，check-links **265 页/7940 引用零断**，qa-shots **57 样页×桌面移动 130 shots 全过**，fig-check 全 10 模块 **127 图** exit 0）。 |

**跨维度指针 errata 记录**（spec §2 条款授权，仅限指针句的最小修订、不动公式数值；errata 编辑不跑 rewrite-gate）：

| 日期 | 位置 | 修订 |
| --- | --- | --- |
| 2026-11-29 | gpu/11-system-integration/01-server-forms-mig.md:22（gpu 11.1 边界声明） | 「K8S device plugin、GPU 调度策略与多机集群编排归 cluster 维度」→「归 cluster 1.1（device plugin）/1.2（共享策略）/2.x（调度）」（MIG/vGPU/SR-IOV 硬件分区归本章 seam 保留） |
| 2026-11-29 | gpu/11-system-integration/01-server-forms-mig.md:261（gpu 11.1 §7 边界指针） | 「……以及多机集群编排，归 cluster 维度」→「归 cluster 1.1（device plugin）/1.2（共享策略）/2.x（调度）」 |
| 2026-11-29 | gpu/11-system-integration/01-server-forms-mig.md:306（gpu 11.1 总结表） | 「K8S device plugin/调度/多机编排归 cluster（纯文字指针）」→「归 cluster 1.1/1.2/2.x（纯文字指针）」 |
| 2026-11-29 | gpu/11-system-integration/03-faults-reliability.md:21（gpu 11.3 边界声明） | 「集群级故障编排（节点 drain、备机池管理、作业重调度、K8S device plugin 健康上报）归 cluster 维度」→「归 cluster 3.4（故障检测恢复编排）/8.2（fleet 可靠性）」 |
| 2026-11-29 | gpu/11-system-integration/03-faults-reliability.md:45（gpu 11.3 指针行） | 「集群级编排（节点 drain / 备机池 / 作业重调度）→ cluster 维度指针」→「→ cluster 3.4/8.2 指针」 |
| 2026-11-29 | gpu/11-system-integration/03-faults-reliability.md:48（gpu 11.3 提点块） | 「集群层编排节点级动作（cluster 维度）」→「（cluster 3.4/8.2）」 |
| 2026-11-29 | gpu/11-system-integration/03-faults-reliability.md:295（gpu 11.3 总结） | 「集群级故障编排——……——归 cluster 维度（新 seam，本章不展开）」→「归 cluster 3.4（故障检测恢复编排）/8.2（fleet 可靠性）（新 seam，本章不展开）」 |
| 2026-11-29 | gpu/11-system-integration/03-faults-reliability.md:335（gpu 11.3 跨维度指引） | 「集群级故障编排 → cluster 维度」→「→ cluster 3.4/8.2」 |
| 2026-11-29 | inference/08-distributed-and-pd/05-elasticity-and-fault-tolerance.md:9（inference 8.5 章脊） | 「训练侧弹性编排归 training 维度」→「训练侧弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster 3.1/3.2」 |
| 2026-11-29 | inference/08-distributed-and-pd/05-elasticity-and-fault-tolerance.md:162（inference 8.5 §7 末句） | 「训练侧的弹性编排（作业调度、checkpoint、弹性训练恢复）归 training 维度」→「训练侧弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster 3.1/3.2」 |
| 2026-11-30 | gpu/10-fabric-and-scale-communication/01-fabric-architecture-topology.md:13（gpu 10.1 边界声明） | 「平台编排（K8S 调度/容器网络）归 cluster 维度」→「归 cluster 2.1（gang 调度）/2.3（拓扑感知调度）/3.1（作业编排）」 |
| 2026-11-30 | gpu/10-fabric-and-scale-communication/02-topology-aware-collectives-sharp.md:134（gpu 10.2 §7 SM 与调度交互） | 「作业级编排（K8S 调度 / device plugin）归 cluster 维度」→「归 cluster 2.1（gang 调度）/3.1（作业编排）」 |
| 2026-11-30 | gpu/10-fabric-and-scale-communication/02-topology-aware-collectives-sharp.md:150（gpu 10.2 总结） | 「作业编排（K8S 调度）归 cluster」→「归 cluster 2.1（gang 调度）/3.1（作业编排）」（同行 models 4.5 重判历史注不动） |
| 2026-11-30 | gpu/09-rdma-gpudirect/03-congestion-reliability.md:13（gpu 9.3 边界声明） | 「平台编排（K8S 调度/容器网络）归 cluster 维度」→「归 cluster 2.1（gang 调度）/2.3（拓扑感知调度）」 |
| 2026-11-30 | gpu/09-rdma-gpudirect/03-congestion-reliability.md:204（gpu 9.3 NIC 卸载） | 「平台编排层（K8S 调度/容器网络策略）归 cluster 维度，本章不展开」→「归 cluster 2.1（gang 调度）/2.3（拓扑感知调度），本章不展开」 |
| 2026-11-30 | gpu/11-system-integration/02-profiling-tuning.md:21（gpu 11.2 边界声明） | 「K8S 编排归 cluster」→「归 cluster P3（3.1）/P5（5.1）」 |
| 2026-11-30 | inference/05-vllm/03-vllm-distributed.md:405（inference 5.3 跨维度指引） | 「（cluster 仅平台编排）」→「（cluster 平台编排 P1–P10）」 |
| 2026-11-30 | cluster/06-ai-gateway/02-routing-load-balancing.md:214（cluster 6.2 参考行 dynamo-repo，W3 FR-1） | 「DGD subComponentType prefill/decode」→「DGD ComponentType enum prefill/decode（v1beta1）」（与 5.3 坑注/refs/glossary 一致：subComponentType=v1alpha1 workaround） |
| 2026-11-30 | cluster/08-observability-reliability/03-capacity-planning-cost.md:220（cluster 8.3 §6 开场句，W5 D-2） | 反比律开场句「不是涨一倍吗——是涨 2.5 倍」→「不是涨 2.5 倍吗——是涨 2.0 倍」（0.8→0.4=0.8/0.4=2.0×；2.5× 是 1.0→0.4 口径，移入反问作 naive 猜测以保留对比；与 10.2 fix 一致；证明体 L228/总结 L304 已正确不动） |

（W0 只盘点、无编辑；W1 起随章号生效的每次最小修订逐条记入上表。**W2 执行 10 条 pointer-only errata**（gpu 11.1 ×3 / gpu 11.3 ×5 / inference 8.5 L9 章脊 + L162 末句），**multiset 验证逐行 math-span 保留 + 零数值删除**，新增数字均为章号指针（1.1/1.2/2.x、3.4/8.2、7.4/3.1/3.2）与平台名 token「K8S」；回归 models 51/training 39/inference 37/gpu 41 章数 git ls-tree 不变。inference 8.5 L9/L162 现文「归 training」不命中 cluster grep 模式，按内容 grep「训练侧弹性编排/训练侧的弹性编排」定位（盘点表位置键 + 章脊补入）。另 2.1 W1 内部 ID leak 清（L55「A-S1-1 纠正」→「gang 死锁构造」/ L126「A-S2-1 / R2 纠正」→「Volcano actions/plugins，勿混淆」，非跨维指针 errata，技术内容/源码锚保留，internal-ID grep 全 cluster 0）。）

**W6 执行 9 条 pointer-only errata**（gpu 10.1 ×1 / 10.2 ×2 / 9.3 ×2 / 11.2 ×1 / inference 5.3 ×1 = 7 活指针收窄 + cluster 6.2 L214 W3 FR-1 参考行纠正 + cluster 8.3 L220 W5 D-2 跨波反比律开场句纠正），**multiset 验证逐行 math-span 保留 + 零数值删除**（新增数字均章号/Part 指针 2.1/2.3/3.1/5.1/P3/P5/P1–P10、版本 token v1beta1、与 D-2 核准值 2.0；7 文件 whole-file math-span multiset 全保留，含 gpu 11.2 `$I$`）；回归 models 51/training 39/inference 37/gpu 41 章数 git ls-tree 不变（file set IDENTICAL）。**D-2 开场句 implementer 判断（flag 供 reviewer 裁定）**：brief 字面 2.5→2.0 会使「不是 X 吗——是 Y」对比坍塌（涨一倍=2.0×），故把反问 naive 猜测改为 2.5×（即证明体 L228「0.4 相对 1.0 是 2.5 倍」所纠正的 1.0→0.4 口径），保留对比结构与全部原数值 token（零删除），与 10.2 fix「（=0.8/0.4；1.0→0.4 才是 2.5 倍）」结构一致。**新发现同源残留（超本波 pointer-only scope，flag 供裁定）**：cluster 8.3 练习 4(a) 校验 L318「2.5 倍（ $=1/0.4$ ），0.06101 → 0.12203 USD/M」——题面 0.8→0.4（比值 2.0）而校验写 2.5×（=1/0.4），修它须改 math-span $=1/0.4$→$=0.8/0.4$，超零公式通道，留 controller 走正常 fix 通道裁定。**L318 disposition（T3 d5dfff0 执行）**：正常 fix 通道改 2.0×（ $=0.8/0.4$ ）math-span + 文本，Python 0.8/0.4=2.0 / 0.04881/0.4=0.12203 / 0.04881/0.8=0.06101 闭合；证明体 L228 / 总结 L304 的 1.0→0.4=2.5 正确保留。**W6 errata 终态**：表内 19 条（W2 10 + W6 9）全执行，W0 盘点 16 行活指针全收窄（见下段），跨波残留（6.2 FR-1 / 8.3 D-2 + 练习 4a）全清。

**W2 盘点执行状态**：上表 16 行活指针中 gpu 11.1 三行（L22/261/306，原标 W1）+ gpu 11.3 五行（L21/45/48/295/335）+ inference 8.5 L162（+ 章脊 L9 补入）共 9 行位置键已于 W2 执行（见 errata 表）。**残留已于 W6 执行**：gpu 11.2 L21（目标 P3/P5）+ gpu 10.1 L13 / 10.2 L134/L150 / 9.3 L13/L204（目标 P2/P3）+ inference 5.3 L405（Part 范围）共 7 行已于 W6 收窄（见 errata 表）；W0 盘点 16 行活指针至此全部收窄完毕。

## 跨维度指针盘点（W0）

W0 全量盘点（2026-11-29，spec §2 errata 通道）：扫描模式 `归 cluster / 属 cluster / cluster 维度 / → cluster / cluster 仅`，范围 models/ training/ inference/ gpu/ 全部 .md，**按文件名前缀排除 references.md/README.md**（gpu W0 教训：按行内容过滤会误丢含引用链接章的命中），逐条分类排除代码路径/公式标签/历史 errata 记录行。扫描命中 22 行 = 15 活指针 + 7 历史记录行（inference 7.4 L74、gpu 8.3 L99/L113、gpu 10.4 L13、gpu 7.2 L13、gpu 9.2 L13/L21 重判历史注——均为 gpu W7 重判的历史记录，非活指针，不动）；另 inference 8.5 L162 归属句现文「归 training 维度」、不命中 cluster 模式，按 spec §2 预盘点补入（本地核实 L162），合计 **16 行活指针**（远小于 gpu W0 的 86）。gpu W7 已把兄弟维通信硬件「归 cluster」指针全量收窄到 gpu 章号（88 条 pointer-only），剩给 cluster 的活指针面主要是 gpu 显式 punt 的平台编排指针 + inference 训练侧弹性编排归属句。**W0 只盘点记录，不改兄弟维文本**；W1 起随章号生效收窄到 cluster 章号，仅限指针句最小修订、不动公式数值，逐条记入上方 errata 表。盘点行按「位置键（file:line + 章号节名）」定位，防后续编辑行号漂移。

| 位置 | 现指针 | 目标 cluster 章号 | 收窄波次 |
| --- | --- | --- | --- |
| gpu/11-system-integration/01-server-forms-mig.md:22（gpu 11.1 边界声明） | 「K8S device plugin、GPU 调度策略与多机集群编排归 cluster 维度」（MIG/vGPU/SR-IOV 硬件分区与虚拟化机制归 gpu 11.1） | 1.1/1.2/2.x | W1 |
| gpu/11-system-integration/01-server-forms-mig.md:261（gpu 11.1 §7 边界指针） | 「把它们暴露为集群可调度资源——K8S device plugin、GPU 调度策略、多租户配额——以及多机集群编排，归 cluster 维度」 | 1.1/1.2/2.x | W1 |
| gpu/11-system-integration/01-server-forms-mig.md:306（gpu 11.1 总结表） | 「边界：硬件分区/虚拟化归 gpu 本章；K8S device plugin/调度/多机编排归 cluster（纯文字指针）」 | 1.1/1.2/2.x | W1 |
| gpu/11-system-integration/02-profiling-tuning.md:21（gpu 11.2 边界声明） | 「K8S 编排归 cluster」 | P3/P5 | W2/W3 |
| gpu/11-system-integration/03-faults-reliability.md:21（gpu 11.3 边界声明） | 「集群级故障编排（节点 drain、备机池管理、作业重调度、K8S device plugin 健康上报）归 cluster 维度」 | 3.4/8.2 | W2/W4 |
| gpu/11-system-integration/03-faults-reliability.md:45（gpu 11.3 指针行） | 「集群级编排（节点 drain / 备机池 / 作业重调度）→ cluster 维度指针」 | 3.4/8.2 | W2/W4 |
| gpu/11-system-integration/03-faults-reliability.md:48（gpu 11.3 提点块） | 「集群层编排节点级动作（cluster 维度）」 | 3.4/8.2 | W2/W4 |
| gpu/11-system-integration/03-faults-reliability.md:295（gpu 11.3 总结） | 「集群级故障编排——节点 drain 调度、备机池管理、作业重调度、K8S device plugin 健康上报——归 cluster 维度（新 seam，本章不展开）」 | 3.4/8.2 | W2/W4 |
| gpu/11-system-integration/03-faults-reliability.md:335（gpu 11.3 跨维度指引） | 「集群级故障编排 → cluster 维度」 | 3.4/8.2 | W2/W4 |
| gpu/10-fabric-and-scale-communication/01-fabric-architecture-topology.md:13（gpu 10.1 边界声明） | 「平台编排（K8S 调度/容器网络）归 cluster 维度」 | P2/P3 | W1/W2 |
| gpu/10-fabric-and-scale-communication/02-topology-aware-collectives-sharp.md:134（gpu 10.2 §7 SM 与调度交互） | 「作业级编排（K8S 调度 / device plugin）归 cluster 维度」 | P2/P3 | W1/W2 |
| gpu/10-fabric-and-scale-communication/02-topology-aware-collectives-sharp.md:150（gpu 10.2 总结） | 「作业编排（K8S 调度）归 cluster」（同行 models 4.5 重判历史注不动） | P2/P3 | W1/W2 |
| gpu/09-rdma-gpudirect/03-congestion-reliability.md:13（gpu 9.3 边界声明） | 「平台编排（K8S 调度/容器网络）归 cluster 维度」 | P2/P3 | W1/W2 |
| gpu/09-rdma-gpudirect/03-congestion-reliability.md:204（gpu 9.3 NIC 卸载） | 「平台编排层（K8S 调度/容器网络策略）归 cluster 维度，本章不展开」 | P2/P3 | W1/W2 |
| inference/08-distributed-and-pd/05-elasticity-and-fault-tolerance.md:162（inference 8.5 §7 训推共调度） | 「训练侧的弹性编排（作业调度、checkpoint、弹性训练恢复）归 training 维度」 | 3.1/3.2（收窄拆分：弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster） | W2 |
| inference/05-vllm/03-vllm-distributed.md:405（inference 5.3 参考行） | 「silicon 归 gpu P1–P6、通信硬件层归 gpu P7–P10（cluster 仅平台编排）」 | Part 范围（可选收窄：「cluster 仅平台编排」→ cluster P1–P10 全 scope） | W3 |
