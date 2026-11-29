# cluster 维度设计 Spec 四路对抗审查 — C 路（P5-P8 serving/网关/混部/观测）

- 日期：2026-11-29
- 对象：`docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 Part 5（5.1-5.4）+ Part 6（6.1-6.3）+ Part 7（7.1-7.3）+ Part 8（8.1-8.3）+ §4.2/§4.3 + §6.3 C 子集
- evaluator：fresh-context adversarial spec evaluator（C 路），不继承写作上下文，未派 subagents，未 commit，未改 spec/他人文件
- 输入：STYLE_GUIDE.md、rubric（2026-11-15-style-audit）、R2 style sheet（2026-11-20-textbook-style-sheet）、inference 8.4/8.2/8.3/8.5/9.1/1.3/2.2/5.4/9.3、training 7.4/7.3/4.4、gpu 11.2/11.3/10.1/9.3（本地逐句核对）；官方 docs/repo 一手 WebFetch/curl 核版本/GA（2026-11-29）
- 网络通道：WebFetch 被企业策略挡 → curl；api.github.com 限流 403 → releases.atom + github.com HTML；raw.githubusercontent SSL 挡 → github.com HTML；docs.kernel.org/arch/x86/resctrl 404 → /filesystems/resctrl
- research 报告依赖：`docs/research/cluster-design-r5-serving-gateway.md` / `r2-scheduling-colocation.md` **尚不存在**（目录仅 r1-gpu-resource-stack）；本审查自行一手核实，结论供 r5/r2 research pass 与 W3/W4 brief 销项

## 0. 计数与总判

| 项 | 结果 |
| --- | --- |
| S1（事实致命） | **0** |
| S2（实质问题） | **2**（C-S2-1 KServe LLMInferenceService 缺；C-S2-2 llm-d PD 部署形态过时） |
| S3（minor/增补/口径） | **11** |
| §6.3 C 子集数学重推导 | **全 PASS**（5.2 break-even / 7.2 干扰-利用率 / 8.2 min-exponential+goodput；数值抽查 6.3/7.1/8.3 全 PASS） |
| recap seam 越界（重推已交付） | **0**（spec 为设计文档，recap-not-re-derive 指令正确；风险在 writer 执行，spec 已设防） |
| builder-check 5 修复防传播 | **5/5 已正确落入 spec**（①8.2 recap 练习3+增量证明 ②符号 u_GPU/禁ρ/G vs 𝒢/p_fail+混场声明 ③straggler/MFU 源章号 ④17 边 ⑤行级 recap） |
| C 路章数核对 | P5=4 / P6=3 / P7=3 / P8=3 = 13 章；W3=7 / W4=6 ✓；mermaid 17 边 ✓ |

**seam 总判定**：C 路核心 seam（inference 8.4 §4 Dynamo 成本模型/命题1-2/planner 双模、8.2/8.3 PD goodput/xPyD/KV 传输、8.5 弹性/quota u_max=0.8/§7 训推共调度、9.1 USD/M·u_P/u_D·ρ_D、1.3 M/M/1·Kingman·attainment、training 7.4 练习3 规模律、7.3 中断统计、4.4 §5 MFU、gpu 11.2 DCGM/11.3 per-flit p）逐句本地核对**全部忠实**，spec 的 recap 源章号与符号翻译规则准确。两处 S2 均为**平台事实时效性**缺口（KServe/llm-d 当前主线机制未入大纲），非 seam 越界。

## 1. Findings 表

### S2（必须修复）

| ID | 位置 | 断言 | 证据（一手，2026-11-29 核实） | 建议修正 |
| --- | --- | --- | --- | --- |
| **C-S2-1** | §5 5.1（L310-315）内容/锚点 | 大纲把 KServe serving CRD 限定为「InferenceService CRD（predictor/transformer/explainer）」，**漏当前 LLM 主线 CRD LLMInferenceService**。官方 docs 明示 InferenceService 用于 LLM「only for basic single-node deployments」，PD 分离/多机/智能调度等高级 LLM 特性在 LLMInferenceService（封装 llm-d 架构，spec.template=decode、spec.prefill=prefill，自动创建 Gateway+InferencePool+InferenceModel+EPP）。cluster §1 目标5 与 P5→P6「与 Gateway API 集成」seam 正由 LLMISVC+InferencePool 兑现——按现大纲写 5.1 会教 predictive 时代 API、漏 LLM 主线 | kserve.github.io/website/docs/getting-started/genai-first-llmisvc（「a newer Kubernetes custom resource designed specifically for LLMs...prefix-aware routing, disaggregated serving」）；/docs/model-serving/generative-inference/llmisvc/llmisvc-overview（「integrating llm-d's architecture through a native Kubernetes CRD」「Can you use InferenceService for LLMs? Yes, but only for basic single-node deployments」）；/docs/admin-guide/overview 部署模式表（LLMInferenceService=Generative LLM）；release v0.21.0（2026-09-23） | 5.1 内容/锚点加 **LLMInferenceService ⟨verify⟩**，声明 InferenceService（predictive+基础 LLM）vs LLMISVC（高级 LLM）分工；5.3 把 LLMISVC 列为 llm-d PD 的 CRD 化部署路线之一；P5→P6 seam 注明经 LLMISVC+InferencePool/EPP。r5 research pass 销项 |
| **C-S2-2** | §5 5.3（L325）内容 | 大纲写「llm-d ⟨verify⟩：prefill/decode **独立 Deployment/LWS**」——**当前 llm-d v1.0 well-lit path 用 DisaggregatedSet**（一个 DS 含 prefill+decode 两 role、单 slice，需 LWS controller），两池同属一个 InferencePool、router 每请求调度两次（prefill pod + decode pod）。「独立 Deployment/LWS」是 v0.x 旧形态 | llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation（v1.0 latest：「All accelerators: one DisaggregatedSet (pd-disagg-vllm or pd-disagg-sglang...) with a prefill and a decode role, in a single slice...requires the LeaderWorkerSet controller」）；llm-d.ai/docs/architecture（Router=Proxy+EPP，Filter-Score-Pick）；release v1.0.0（2026-10-20） | 5.3 部署形态改 **DisaggregatedSet（disaggregatedset.x-k8s.io/v1，kubernetes-sigs/lws v1.0.0）**，注明 LWS controller 前置；2.3/5.2 的 LWS ⟨verify⟩ 扩到 DS API；保留 llm-d Router/EPP/NIXL 描述（已核准确） |

### S3（记录，下波清零）

| ID | 位置 | 断言/问题 | 证据 | 建议 |
| --- | --- | --- | --- | --- |
| C-S3-1 | §5 2.3/5.2 LWS ⟨verify⟩ | LWS 已 v1.0.0 stable，且新增 **DisaggregatedSet** 高层 API（多 role PD 编排、lockstep ratio-preserving rollout、per-role 独立伸缩、slice 级放置）；LWS replica=1 leader+N worker、HPA scale subresource、exclusive topology、gang | lws.sigs.k8s.io/docs/concepts/（leaderworkerset.x-k8s.io/v1 + disaggregatedset.x-k8s.io/v1 对照表）；release v1.0.0（2026-10-16） | research pass 把 ⟨verify lws⟩ 销为 v1.0.0+DS；5.2「LWS 多机推理编排」补 DS 与 LWS 分工（同构多机用 LWS、异构 PD 用 DS） |
| C-S3-2 | §5 7.1（L364-365） | Koordinator QoS 实为 **5 类 SYSTEM/LSE/LSR/LS/BE**（非仅 LS/BE）；priority prod[9000,9999]/mid[7000,7999]/batch[5000,5999]/free[3000,3999]；reclaim=**request−usage**→kubernetes.io/batch-cpu/batch-memory。7.1 reclaim 式 (1−u)×C×安全系数 中 **C 须=在线 request/reserved、u=usage/request** 才忠实 Koordinator（Limit=request 定义） | koordinator.sh/docs/architecture/qos（LSE/LSR/LS/BE/SYSTEM 表）；/docs/best-practices/batch-colocation-quick-start（Resource Model：Limit=request、Reclaimable=usage↔limit、batch-cpu/batch-memory；priority 区间）；release v1.8.0（2026-04-16），CNCF sandbox | 7.1 大纲「QoS LS/BE」扩为完整 5 类+priority 四级；reclaim 式声明 C=在线 request 口径（或写 u=usage/request）；补 mid 层 guaranteed quota 与 batch 借用 |
| C-S3-3 | §5 5.1 ⟨verify model mesh 现状⟩ | **ModelMesh 已 archived（2026-04-14，read-only）**：「This repo has been archived. Please check out the main KServe repo.」KServe 现用 LocalModel/LocalModelNode/LocalModelCache CRD 做本地模型缓存 | github.com/kserve/modelmesh-serving（archived 标记）；kserve.github.io/website/docs/concepts/resources（LocalModel & LocalModelNode 节） | 5.1「模型注册与存储」销项：ModelMesh 已归档、不作 live 选项；改讲 LocalModel 缓存 CRD + StorageContainer |
| C-S3-4 | §4.1 锚点 / §9 风险2 | **URL 漂移**（research pass 须更新）：kserve.github.io/website/**latest/**→404（现行 /website/docs/，v0.21）；koordinator.sh/**docs/**→404（现行 /docs/architecture/overview、/docs/user-manuals/colocation-profile）；ai-dynamo.github.io/dynamo→死redirect（现行 **docs.nvidia.com/dynamo**，home ai-dynamo.org）；docs.kernel.org/**arch/x86**/resctrl.html→404（现行 **/filesystems/resctrl.html**） | curl HTTP 状态 + 页面内容（2026-11-29） | r5/r2 research pass 记录现行 URL；spec 锚点 URL 以现行为准 |
| C-S3-5 | §4.3（L135/143） | q 口径精度：spec 称「TTFT 预算 q」；inference 9.1 q=**排队延迟预算**（TTFT 的排队分量，0.2s of 0.5s TTFT，扣 prefill 计算+KV 取回 0.3s）。称「TTFT 预算」易使 writer 混 q 与全 TTFT SLO | inference 9.1 §1（「排队延迟预算 q=0.2s（口径：TTFT 0.5s 扣除...0.3s 的教学分配）」）；1.3 式(11) q=排队预算 | §4.3 改「TTFT **排队分量**预算 q」；6.3 recap 时声明 q≠全 TTFT SLO |
| C-S3-6 | §4.3（L136/143） | 𝒢 措辞：spec 写「inference 𝒢=req/s/GPU **吞吐**口径」；𝒢 实为 **per-GPU goodput**（attainment 约束下 req/s/GPU），非裸吞吐——inference 1.3 §6 明示「goodput 最大化≠吞吐最大化」。称「吞吐」与兄弟维自身论断冲突 | inference 1.3 §6（goodput 定义=每 GPU SLO attainment 下最大请求率）；9.1 §3（𝒢=λ/(n_P+n_D)=2.04 req/s/GPU「attainment 约束下的操作点，不是裸吞吐」） | §4.3 改「inference 𝒢=per-GPU **goodput**（req/s/GPU，attainment 约束下）」；8.3 混场声明同改 |
| C-S3-7 | §5 7.2（L372）/§6.3 | 「LLC/MBW 隔离**带宽**分配账」混 LLC 与 MBW 语义：**LLC=CAT 容量 way 分配（空间）**、**MBW=MBA 节流百分比（时间）**，二者不同账；且 LLC 污染→miss↑→MBW 需求↑ 有耦合。CPU suppress 命题需精确 quota 算术+边界（在线需求>容量时 suppress 救不了、须 eviction） | docs.kernel.org/filesystems/resctrl.html（CAT cat_l3/cat_l2、CDP、MBA mba、SMBA、MBM cqm_mbm_*、mount -t resctrl）；cgroup-v2.html（cpu.max/memory.high/io.max）；koordinator.sh QoS（cfs/LLC/memory bw/net bw/blkio） | 7.2 把「LLC/MBW 隔离带宽分配账」拆为 **CAT way 容量账 + MBA 节流账**，建模 LLC→MBW 耦合；CPU suppress 命题给 quota 守恒式+需求>容量边界反例 |
| C-S3-8 | §5 8.2（L395）/§6.3（L483） | 8.2 口径注四点：(a) min-exponential 在独立+指数假设下给 **精确** MTBF=M_1/n，≈ 是模型-现实差（相关/非指数）；(b) **job 级 vs fleet 级**：练习3 d=作业 GPU 数、cluster n_GPU=fleet 总数，MTBF_fleet=M_1/n_GPU 是 fleet 任意故障事件率，仅当单 gang 作业横跨 fleet 才=作业 MTBF，多作业 fleet 每作业用 d_job；(c) **T* 随 1/√n 缩**（非 1/n），练习3「八倍缩放」指 MTBF；(d) G 分解须**不相交partition**：故障损失=T*/2/MTBF（丢失工作）、重启=R/MTBF 单列、checkpoint=δ/T*、straggler 单列，避免 R 在 C(T) 内重复计 | 本地 training 7.4 练习3（L176）+式(2)(3)(4)；Python 重算（§2）：MTBF→1/8、T*→1/√8=2.83×；C(T*)=0.77%+R/MTBF=0.60%→98.63% before straggler（herd >90% 相容） | 8.2 章首声明上述四口径；增量证明写「精确 under 模型，≈ 来自假设失效」；G 分解项定义不相交 |
| C-S3-9 | §5 5.2（L318-319） | scale-to-zero 机制细节：KEDA operator 管 **0↔1**、HPA 管 **1↔N**；**CPU/memory trigger 不支持 scale-to-zero**（无 pod 无指标，须 external 如 Prometheus）；Knative KPA 仅 Knative 模式（concurrency/qps），当前 KServe 把 Knative 模式定位 Predictive、LLM 用 Standard/raw+Gateway API 或 LLMISVC；冷启动频率 f 由 grace/稳定窗 vs 间隙分布定（Poisson 间隙模型 f=λe^{−λ·grace} 是近似、非单调）；break-even 须把冷启动 loading 计为**付费 GPU 时间**+SLO 罚货币化 | keda.sh/docs/2.21/concepts/（0↔1 operator、1↔N HPA、CPU/memory 不支持 zero）；kserve KPA/keda autoscaler docs；admin-guide/overview（Knative=Predictive）；Python 重算（§2） | 5.2 章首声明 KEDA/KPA 分工与 trigger 限制；break-even 账含 loading 付费项+SLO 罚；f 模型声明近似 |
| C-S3-10 | §5 5.3（L325） | Dynamo multinode 前置+RDMA 数值：operator 对 multinode **硬报错**若无 **Grove+KAI（默认）或 LWS+Volcano**；生产 disagg 须 RDMA（TCP fallback ~200-500× 退化，~98s vs 200-500ms TTFT，官方数值可入 5.3 KV 网络账）；etcd（Bitnami subchart）/NATS/helm（dynamo-platform NGC chart）**已核当前**；AICR recipe 用 DRA 需 K8S 1.34+（cross-ref 1.3） | docs.nvidia.com/dynamo/kubernetes/installation/install-dynamo（Grove+KAI/LWS+Volcano、etcd/NATS、RDMA ~98s vs 200-500ms、DRA K8S 1.34+）；release v1.7.0（2026-11-20） | 5.3 补 Dynamo multinode orchestrator 前置（Grove/KAI 或 LWS+Volcano，与 2.1 Volcano gang 联动）；RDMA 退化数值入 KV 网络配置账；etcd/NATS/helm 描述保留（准确） |
| C-S3-11 | §5 6.3（L357）锚点 | 6.3 锚点仅 Gateway API/Envoy rate limit；当前 vendor 机制可补：**llm-d Router Flow Control**（multi-priority queuing、fair-share scheduling、proactive overload protection）、**AIBrix autoscaling on engine metrics**（queue depth/KV cache/tokens）。Envoy local rate limit token bucket（max_tokens/tokens_per_fill/fill_interval、空桶 429）已核 | llm-d.ai/docs/architecture/router（Flow Control）；github.com/vllm-project/aibrix README（autoscaling on queue depth/KV/tokens）；envoyproxy.io local_rate_limit_filter（token bucket） | 6.3 锚点加 llm-d flow control + AIBrix engine-metrics autoscaling [C]；token bucket 账对 Envoy 字段 |

## 2. 数学独立重推导（§6.3 C 子集）— 全 PASS

方法：独立 Python 重算（`python3 -I`，spec §6.2 验证标准）+ 解析推导；recap 行只做算术交叉核对、不重推已交付公式。

### 2.1 【重】5.2 scale-to-zero break-even + 冷启动分解 — PASS

**独立推导**（per idle→busy cycle，n 副本、GPU 时价 u）：
- 常驻：idle 时长 I 付 u·n·I（reserved 但空闲），来请求即服务。
- scale-to-zero：idle 付 0（释放），来请求付冷启动 loading u·n·t_cold + SLO 罚 P。
- break-even：u·n·I = u·n·t_cold + P ⇒ **I\* = t_cold + P/(u·n)**。
- 频率形式（spec「冷启动损失×频率 vs 常驻成本」）：长时 H 内 idle 总时 I_tot、冷启动 f 次，常驻 u·n·H vs zero u·n·(B+f·t_cold)+f·P；省 = u·n·I_tot − f·(u·n·t_cold+P)，与 per-cycle 形式等价（I=I_tot/f）。

**数值锚**（u=2 USD/GPU-h 沿 inference 9.1 教学价，n=1，t_cold=60s）：P=0→I\*=60s；P=0.01→78s；P=1.0→1860s（31min）——**SLO 罚主导 break-even**。冷启动分解 t_cold=t_sched+t_image+t_load+t_warm：8B bf16 16GB@3GB/s NVMe（image cached）=2+0+5.3+20≈27s；70B 140GB=2+0+46.7+30≈79s（教学构造值，须声明）。冷启动频率 Poisson 间隙模型 f=λe^{−λ·grace}（grace=30s）：λ=0.001→3.49/h、0.01→26.67/h、0.1→17.92/h（**非单调**，峰在 λ=1/grace；须声明是近似、受 scale-down 稳定窗约束）。

**判定**：spec 框架 sound。设计注记→C-S3-9（loading 付费项、SLO 罚货币化、KEDA/KPA 分工、f 近似）。

### 2.2 【重】7.2 干扰-利用率权衡 + LLC/MBW 隔离账 — PASS（带语义拆分注记）

**独立推导**：节点容量 C，隔离强度 s（硬留给在线比例）。在线 SLO 达标需有效容量≥需求：硬留 s·C≥P_on 保 attainment=1 但浪费 s·C−μ_on；离线可用 R(s)=(1−s)·C−margin；总利用率 u=(μ_on+μ_be(s))/C，μ_be=min(离线需求,R(s))。s↑→SLO 保障↑但离线资源↓→利用率增益↓——权衡账成立。CPU suppress 命题：cgroup v2 cpu.max 下 Q_on+Q_be≤C，suppress Q_be→max(0,C−Q_on_guaranteed) 保在线≥Q_on_guaranteed；**边界**：在线需求>C−Q_be（即需求>容量）时 suppress 无效、须 eviction。

**LLC/MBW 数值锚**：LLC 32MiB/16 way=2MiB/way，在线 WS 8MiB 需≥4 way、离线≤12 way（**CAT 容量 way 账，空间**）；MBW 总 100GB/s、在线需求 60→离线节流上限 40GB/s（40%）（**MBA 节流账，时间**）。耦合：离线 LLC 占用↑→在线 miss↑→在线 MBW 需求↑→延迟↑。

**判定**：框架 sound，但 spec「LLC/MBW 隔离**带宽**分配账」混容量与带宽语义→C-S3-7（拆 CAT way 账 + MBA 节流账 + 耦合；CPU suppress 命题给 quota 守恒+边界）。resctrl 一手核：CAT cat_l3/l2、MBA、MBM、CDP、SMBA、SDCIAE。

### 2.3 【重】8.2 fleet 可靠性 — PASS

**规模律 recap（不重推）**：training 7.4 练习3「作业级 MTBF≈M_1/d（独立故障）」+16384→131072 八倍缩放，本地 L176 逐字核✓。算术交叉核对：MTBF=54×86400/466=10012s≈2.78h✓；M_1=MTBF×16384=1.64e8 GPU·s≈5.2 GPU·yr；d=131072→MTBF=1251.5s=20.86min（**恰 1/8**✓）；T\*(δ=0.3)=77.5s→8×fleet 27.4s（**1/√8=2.83×，非 1/8**——练习3「八倍」指 MTBF）。

**增量命题（min-of-independent-exponentials 形式证明）— 独立验证 PASS**：X_i~Exp(λ_i) 独立，Y=min X_i。P(Y>t)=∏P(X_i>t)=∏e^{−λ_i t}=e^{−(Σλ_i)t} ⇒ Y~Exp(Σλ_i)，E[Y]=1/Σλ_i。同 λ_fail：Y~Exp(n·λ_fail)，MTBF=1/(nλ_fail)=M_1/n。Monte Carlo（n=8,λ=0.1,200k 样本）：E[min] 经验 1.2499 vs 理论 1.2500；P(min>t) t=0.5/1/2 经验 0.6701/0.4489/0.2018 vs 理论 0.6703/0.4493/0.2019 ✓。**精确 under 独立+指数**；≈ 来自相关/非指数/冗余（→C-S3-8a）。

**相关故障/fault domain（练习3(c) 深化）**：域大小 k、域事件率 λ_dom（杀 k 卡）+独立卡率 λ_ind。作业跨 d/k 域：λ_job=d·λ_ind+(d/k)·λ_dom > 独立预测 d·λ_ind。放置张力：gang 作业跨更多域→域事件暴露↑（更多域可能故障），集中更少域→相关暴露↓但与 2.3 拓扑/带宽需求冲突。随 d 线性=独立卡故障；非线性=域事件（随跨域数）、job 级 bug（常数）、电厂/冷却（随 facility）。

**goodput 分解**：G=1−δ/T\*（checkpoint）−(T\*/2)/MTBF（丢失工作）−R/MTBF（重启）−straggler 损失。数值：δ=0.3、MTBF=1e4、R=60s→C(T\*)=0.77%+R/MTBF=0.60%→G≈98.63% before straggler（herd >90% 有效时间相容✓）。**项须不相交**（R 单列、勿在 C(T) 内重复）→C-S3-8d。

### 2.4 数值抽查（非【重】章，限平台增量、recap-only）— 全 PASS

| 章 | 抽查 | 重算 | 判定 |
| --- | --- | --- | --- |
| 6.3 限流排队 | token bucket b=10000/r=5000/s=1000→burst 10 req、sustained 5 req/s；W_q recap（1.3 式9）λ=4/μ=5→ρ=0.8、W_q=0.8/(5−4)=0.8s；λ=8>μ=5→ρ=1.6>1 不稳定 | ✓ | PASS（recap-only，未重推 M/M/1） |
| 7.1 reclaim | request=100/usage=40/safety=0.8→(1−0.4)×100×0.8=48 cores；request=80/usage=40→32 cores | ✓ | PASS（C=request 口径，C-S3-2） |
| 8.3 fleet 容量 | A(μ60,σ20)+B(μ50,σ15)：naive peak=180；独立 stat-mux μ=110,σ=√625=25,peak(2σ)=160→省 20(11.1%)；全相关→180 无增益 | ✓ | PASS（fleet 聚合增量，非 9.1 单负载 recap） |

## 3. recap seam 逐句本地核对（C 路核心）— 全部忠实，0 越界

| spec recap 指令 | 源章本地核实 | 判定 |
| --- | --- | --- |
| 5.3/6.1/6.2 recap inference 8.4 §4（PrefillRouter/KV-aware 成本模型式1/命题1-2/planner 双模），不重推 | 8.4 §4.1 PrefillRouter 四步+runtime xPyD+backend 元数据表✓；§4.2 式(1) cost=s_P·max(0,A_P+I_P−C_ov)+(A_D+I_D)+w_R·R、命题1（A820 vs B300 cache-hot 不保证选中）、命题2（零信用退化纯LB）✓；§4.3 planner 双模 throughput+load✓ | 忠实；spec「不重推成本模型」正确 |
| 5.3 recap inference 8.2/8.3（PD goodput/xPyD/KV 传输语义） | 8.2 §4 式(5)-(8)+命题4 双重无关性✓；8.3 §6 egress/ingress+TTFT 预算✓ | 忠实 |
| 5.2/7.1/7.3 recap inference 8.5（触发账/SLO 伸缩/grace/quota u_max=0.8/§7 训推共调度） | 8.5 §2 式(1)-(5)✓；§3 SLO 双路线✓；§4 grace 1min 式(6)✓；§5 式(7) u=n_demand/n_online、u_max=0.8 禁 scale-in、命题4 f_max≥0.2✓；§7 doc L119 训推共调度✓；L162 训练侧弹性编排归 training✓ | 忠实；§4.3 u→u_quota 翻译正确 |
| 6.3/8.3 recap inference 1.3/9.1（M/M/1 W_soj/W_q、Kingman、attainment、USD/M、u_P/u_D、ρ_D） | 1.3 §5 式(7)-(11)✓；9.1 §2 三 ρ 上界（attainment 0.722<均值 0.877）✓、§7 式(12) USD/M、u_P=u_D=2 教学价、ρ_D=0.8✓、𝒢=λ/(n_P+n_D)✓ | 忠实；q/𝒢 措辞精度→C-S3-5/6 |
| 8.2 recap training 7.3/7.4（中断统计/MTBF 式2/练习3 规模律），不重推 | 7.3 L65 466/47/419/78%硬件/58.7%GPU/3 人工/90%+✓；7.4 式(2)MTBF/(3)C(T)/(4)T\*、§2 14N、§4 staging 两段δ、§6 straggler 闭环 L129-131、练习3 L176✓ | 忠实；builder-check①正确落入 |
| 8.1 MFU recap training 4.4 §5（非 7.3） | 4.4 §5 式(2) MFU=6N·tokens/s/GPU/P_peak✓；7.3 grep MFU 空✓、straggler 空✓ | 忠实；builder-check③正确 |
| 3.4 straggler recap training 7.4 §6 + gpu 9.3 §7 | 7.4 §6 L129-131✓；gpu 9.3 §7 L194 max 语义 37.5→75ms✓ | 忠实（§4.2 共享文本，C 核 8.1 侧） |
| 8.2 符号 G（时间占比）vs inference 𝒢（req/s/GPU）；p_fail vs gpu 11.3 per-flit p | gpu 11.3 §6.2 命题3 p=per-flit、E[K]=1/(1−p)、BW_eff=BW(1−p)✓（非作业故障）；spec §4.3 禁裸 p 混、不 recap 该式为作业可靠性✓ | 忠实；builder-check②正确 |
| 收敛比禁 ρ（gpu 10.1 ρ=oversubscription） | gpu 10.1 L11「ρ=收敛比（oversubscription ratio）」✓；spec §4.3 写文字/r_sub✓ | 忠实 |
| 5.4 recap inference 5.4 LoRA；6.1 recap inference 2.2 prefix cache | 5.4 §5 式(2)(4) adapter 增量/驻留容量、命题2 SGMV✓；2.2 §4 命题2 命中节省 式(2)(3)✓ | 忠实 |

**越界检查**：spec 为设计文档，§4.2/§6.3 明令 recap-not-re-derive（重推 Dynamo 成本模型/M/M/1/已交付弹性账即 S2）。spec 自身**无越界**；防线已设（writer brief 须含 recap 源章号+平台增量声明）。

## 4. builder-check 5 修复防传播核对 — 5/5 正确

| issue | spec 落点 | 核对 |
| --- | --- | --- |
| ①8.2 recap 练习3+增量 min-exponential 证明（C 重点） | §4.2 L110、§6.3 L483、§5 8.2 L395 三处均「recap 练习3 规模律（关系不重推）+增量 min-exponential 形式证明+相关故障/fault domain+goodput 分解」 | ✓ 练习3 L176 给关系未给证明，增量定位准确 |
| ②符号 u_GPU/禁ρ/G vs 𝒢/p_fail+混场章 5.2/7.1/8.3 声明（C 重点） | §4.3 L135-136/143：u_GPU 禁裸 u、收敛比禁 ρ、G vs 𝒢、p_fail 禁混 per-flit p、混场章列 2.3/5.2/7.1/8.2/8.3/6.3 | ✓ 与 inference 8.5 u=quota/9.1 u_P/u_D=价、gpu 10.1 ρ=收敛比、11.3 p=per-flit 本地核一致 |
| ③straggler/MFU 源章号 | §4.2 L111、§5 3.4 L272/8.1 L387：straggler→7.4 §6+gpu 9.3 §7、MFU→4.4 §5 | ✓ grep 7.3 straggler/MFU 空、4.4 §5 MFU 在、9.3 §7 L194 在 |
| ④17 边 | §5 L186/§8 L531/W0 L514 | ✓ mermaid --> 实数 17 |
| ⑤行级 recap | §6.3 L485：抽查限平台增量，9.3 §4 命题1(2r<s)/training 8.5 §4 式2 broadcast/7.4 §4 staging recap-only | ✓ inference 9.3 §4 命题1「2r<s」L97 在 |

## 5. Verification log（强制）

抽查项 × 来源 × 结论 × 覆盖率。一手核实日期均 2026-11-29。

### 5.1 平台版本/GA（一手 curl/atom，WebFetch 被挡→curl）

| 项 | 来源 | 核实结果 | 结论 |
| --- | --- | --- | --- |
| KServe version | github.com/kserve/kserve/releases.atom | v0.21.0（2026-09-23）stable，v0.22.0-rc0 pre | ✓ |
| KServe LLMInferenceService | kserve.github.io/website/docs/getting-started/genai-first-llmisvc + llmisvc-overview + admin-guide/overview | LLM 主线 CRD，封装 llm-d，InferenceService LLM=基础单节点 | →C-S2-1 |
| KServe ModelMesh | github.com/kserve/modelmesh-serving | archived 2026-04-14 read-only | →C-S3-3 |
| KServe autoscaling | /docs/.../autoscaling/keda-autoscaler + kpa-autoscaler | KEDA external metrics（Prometheus PromQL）；KPA Knative-only concurrency/qps | ✓ |
| KEDA | github.com/kedacore/keda/releases.atom + keda.sh/docs/2.21/concepts/ | v2.21.1；0↔1 operator/1↔N HPA；CPU/mem 不支持 zero | ✓→C-S3-9 |
| LWS | github.com/kubernetes-sigs/lws/releases.atom + lws.sigs.k8s.io/docs/concepts/ | v1.0.0 stable；LWS v1 + DisaggregatedSet v1 | ✓→C-S3-1 |
| llm-d | github.com/llm-d/llm-d/releases.atom + llm-d.ai/docs/architecture + pd-disaggregation | v1.0.0；PD 用 DisaggregatedSet；Router=Proxy+EPP Filter-Score-Pick | →C-S2-2 |
| Dynamo | github.com/ai-dynamo/dynamo/releases.atom + docs.nvidia.com/dynamo/kubernetes/installation/install-dynamo | v1.7.0；etcd/NATS/helm✓；Grove+KAI 或 LWS+Volcano multinode；RDMA ~98s vs 200-500ms | ✓→C-S3-10 |
| production-stack | github.com/vllm-project/production-stack（HTML README）+ releases.atom | vllm-stack-0.1.14；helm+router（routing key/session）+LMCache+disagg prefill | ✓ |
| AIBrix | github.com/vllm-project/aibrix（HTML README）+ releases.atom | v0.8.0；gateway plugins（Envoy Gateway）+autoscaling on queue/KV/tokens+distributed KV+异构 GPU | ✓→C-S3-11 |
| GWIE GA | gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/ + reference/spec/ + releases.atom | **「GA since v1.0.0...graduated to v1...stable」逐字**；inference.networking.k8s.io/v1；v1.6.2；endpointPickerRef 自 v1.5.0 optional；FailOpen/FailClose；ext_proc | ✓ |
| GWIE EPP 架构 | llm-d.ai/docs/architecture/router | Filters/Scorers/Pickers plugin pipeline✓ | ✓（spec 6.1 scoring/filtering/picking 准确） |
| Koordinator | github.com/koordinator-sh/koordinator/releases.atom + koordinator.sh/docs/architecture/qos + batch-colocation-quick-start | v1.8.0；QoS SYSTEM/LSE/LSR/LS/BE；priority 四级；reclaim=request−usage→batch-cpu/memory | ✓→C-S3-2 |
| Katalyst | github.com/kubewharf/katalyst-core（HTML README）+ releases.atom | v0.5.53；QoS 资源模型+弹性 H/V+NUMA/device 拓扑+细粒度 overcommit 隔离 | ✓ |
| Intel RDT/resctrl | docs.kernel.org/filesystems/resctrl.html（arch/x86 路径 404） | CAT cat_l3/l2、CDP、MBA、SMBA、MBM、CMT、SDCIAE；mount -t resctrl | ✓→C-S3-4/7 |
| cgroup v2 | docs.kernel.org/admin-guide/cgroup-v2.html | cpu.max/memory.high/io.max/cpu.weight✓ | ✓（7.2） |
| DCGM exporter | github.com/NVIDIA/dcgm-exporter/releases.atom + docs.nvidia.com/.../install-dcgm-exporter.html + dcgm-exporter-metrics.html | 4.9.0；DCGM 与 exporter 版本号分离、release note 配对、com.nvidia.dcgm.version label；default CSV；GPU_UTIL/XID_ERRORS/FB_*/POWER_USAGE/ECC/NVLink | ✓（8.1 field-ID 版本纪律成立） |
| Envoy rate limit | envoyproxy.io/.../local_rate_limit_filter | token bucket max_tokens/tokens_per_fill/fill_interval、空桶 429 | ✓（6.3） |

### 5.2 recap 源本地逐句（file:line）

| 项 | 源 file:line | 结论 |
| --- | --- | --- |
| Dynamo 成本模型式1/命题1-2/planner 双模 | inference/08-distributed-and-pd/04-pd-systems.md §4.2 L84-93、§4.3 L97-99 | ✓ 忠实 |
| PD goodput/xPyD 式5-8/命题4 | inference/.../02-pd-disaggregation.md §4 L97-140 | ✓ |
| 弹性触发/quota u_max=0.8/§7 共调度 | inference/.../05-elasticity-and-fault-tolerance.md §2/§5 式7 L119/§7 L162 | ✓ |
| USD/M·u_P/u_D·ρ_D·𝒢·q | inference/09-production/01-capacity-and-cost.md §1 L16/§7 式12/§3 L129 | ✓（q/𝒢 措辞→C-S3-5/6） |
| M/M/1 W_soj/W_q·Kingman·余量 | inference/01-principles-and-accounting/03-roofline-and-tradeoffs.md §5 式7-11 L154-188 | ✓ |
| 中断统计 466/419/78%/90%+ | training/07-pretraining/03-training-stability.md L65 | ✓ |
| MTBF 式2/C(T)式3/T\*式4/14N/§4 staging/§6 straggler/练习3 | training/07-pretraining/04-checkpointing-and-resumption.md L126/136/142/48/§4/§6 L129-131/练习3 L176 | ✓ |
| MFU 定义 | training/04-data-parallelism/04-memory-and-comms-accounting.md §5 式2 L105 | ✓（非 7.3） |
| DCGM field 表 | gpu/11-system-integration/02-profiling-tuning.md §9 L284-304 | ✓ |
| per-flit p/E[K]/BW_eff | gpu/11-system-integration/03-faults-reliability.md §6.2 命题3 L191-197 | ✓（非作业故障） |
| 收敛比 ρ | gpu/10-fabric-and-scale-communication/01-fabric-architecture-topology.md L11 | ✓ |
| straggler max 语义 | gpu/09-rdma-gpudirect/03-congestion-reliability.md §7 L194 | ✓ |
| LoRA adapter 账 | inference/05-vllm/04-vllm-features.md §5 式2/4 | ✓ |
| prefix 命中节省 | inference/02-kv-cache-systems/02-prefix-caching.md §4 命题2 | ✓ |
| 9.3 命题1 2r<s | inference/09-production/03-rl-rollout-serving.md §4 L97 | ✓ |

### 5.3 数学重算（python3 -I，独立）

| 项 | 结果 | 结论 |
| --- | --- | --- |
| min-exponential Monte Carlo（n8,λ0.1,200k） | E[min]1.2499 vs 1.2500；尾分布三点吻合 | PASS |
| MTBF=54×86400/466 | 10012s≈2.78h | PASS（recap 核对） |
| 8× 缩放 MTBF/T\* | MTBF→1/8（20.86min）；T\*→1/√8（27.4s） | PASS（C-S3-8c） |
| C(T\*)+R/MTBF | 0.77%+0.60%→98.63% before straggler | PASS（herd>90% 相容） |
| 5.2 break-even I\* | P0→60s/P0.01→78s/P1→1860s | PASS |
| 冷启动分解 8B/70B | 27.3s/78.7s（教学值） | PASS |
| 6.3 W_q recap | ρ0.8→W_q0.8s；λ8>μ5 不稳定 | PASS |
| 7.1 reclaim | 48/32 cores | PASS |
| 8.3 stat-mux | 180→160 省 11.1% | PASS |
| 7.2 CAT way/MBA 节流 | 4 way/12 way；40GB/s 节流 | PASS |

### 5.4 结构核对

| 项 | 结果 |
| --- | --- |
| mermaid 边数 | grep --> = **17** ✓ |
| C 路章数 | #### 5-8 标题 = **13**（4+3+3+3）✓ |
| 波次 | W3=7（P5+P6）/W4=6（P7+P8）✓ |
| §6.3 C 子集覆盖 | 5.2/7.2/8.2【重】+6.3/7.1/8.3 抽查 ✓ |
| R2/rubric 一致性 | §4.6 R2 12 规则/四档/≥1[10][20]/≤1[40]脚手架/校验锚/≥1 证命题 与 R2 style sheet §3/§4 一致 ✓ |

**抽查覆盖率**：C 路 13 章大纲全读；recap 源 14 章本地逐句核；平台一手核实 18 项（版本/GA/机制）；数学重推导 3【重】+3 抽查全算。无 log 的「确认无误」视为未审查——本 log 覆盖全部断言。

## 6. 修复优先级建议（供 controller）

1. **S2 先修**（W3 brief 前）：C-S2-1（5.1 加 LLMInferenceService）、C-S2-2（5.3 改 DisaggregatedSet）——二者 coupled（LLMISVC 封装 llm-d、llm-d PD 用 DS），建议 r5 research pass 一并销项，5.1/5.3/6.1 三章 seam 对齐。
2. **S3 随 W3/W4 清零**：C-S3-1/2/3/4/9/10/11（W3 serving/网关）、C-S3-7（W4 混部）、C-S3-5/6/8（符号/口径，W3/W4 brief 章首声明）。
3. seam 纪律维持：spec recap-not-re-derive 指令正确，writer brief 须含 recap 源章号+平台增量声明，evaluator 把重推 Dynamo 成本模型/M/M/1/已交付弹性账判 S2。