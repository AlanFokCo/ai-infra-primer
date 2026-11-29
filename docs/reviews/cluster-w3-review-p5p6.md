# cluster W3 adversarial review — P5 serving 平台 + P6 AI 网关（T6 fresh evaluator）

日期：2026-11-29。评审人：T6 fresh-context adversarial evaluator（不继承写作上下文，未派 subagent，read-only + 本档案）。
范围：cluster/05-serving-platform/01..04（5.1–5.4）+ cluster/06-ai-gateway/01..03（6.1–6.3），共 7 章。
标准：STYLE_GUIDE.md + cluster spec §4/§5 P5-P6/§6.3 + rubric.md + R2 style sheet + cluster/references.md。
方法：独立 Python 重推导（不凭 writer log）+ 一手来源 WebFetch/curl 事实核 + recap 源章逐句忠实性核 + R2/rubric 规范扫。

## 0. 结论摘要

- **S1 = 0，S2 = 2，S3 = 2**。强制重推导 **244/244 PASS**（独立 Python，Fractions 精确）。recap 边界 **全合规，无越界**。
- 7 章 lint 全 LINT OK；反转义 raw grep 全 0；internal-ID grep 全 0；rubric A 禁令词 0（5.3 L144「其实例级」为「其+实例级」代词结构，非语气词「其实」，假阳排除）；CJK 全达标（5.2 5616≥5500【重】，余 ≥3500）；每章 ≥1 ASCII 图 + ≥1 证命题练习；练习难度非递减、≥1 [10]/[20]、≤1 [40]、校验锚齐全。
- 两条 S2 均为**局部事实/跨章一致性问题**（非公式错误）：5.4 加载加速比 ~15× 与官方 ~14×/5.2 ~14× 不一致且误标「披露」；5.2 Pod Snapshot 四段分解把 image pull 4.0s 误并入 277.4s 窗口（实和 281.3s）。公式与数值账本身全部正确。
- 一手核实覆盖：KServe 双轨/basic single-node/llm-d 逐字、HPAScaleToZero v1.37 beta、GIE InferencePool GA、Envoy max_tokens:0/costs-more 逐字、KEDA activation 0↔1、Dynamo 三平面/multinode、Dynamo fast-loading ~14×、llm-d Pod Snapshot/ModelExpress benchmark（codeload tarball@v1.0.0）、env.sh pins。GitHub API 限流时段 KServe config/runtimes（无 SGLang）/lwepp README/ModelMesh archived 以 r5 当日 API 核实 + spec 附录 + refs 三方互证（独立 re-fetch 受限，已注）。

## 1. Findings 表

| ID | sev | 位置 | 断言（章内原文） | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| F1 | **S2** | 5.4 §6 表后正文 + 总结表 + 练习 4(c) | 「提升约 15×（76/5，披露整数口径）」；总结「~15×」；练习 4(c) 校验「~15×（76/5）」 | 一手 Dynamo fast-model-loading.md（v1.7.0）逐字：「cut weight load from **~76 min to ~5 min (~14×)**」。官方披露加速比是 **~14×**（精确测量比），76/5=15.2 是两个 rounded 整数的 naive 除法。**5.2 §6 表已正确引「~14×」**，5.4 却写 ~15× 并标「披露整数口径」——同一来源两章给出不同倍数，且把派生比误标为披露值。 | 5.4 对齐官方「~14×」；若保留 76/5≈15.2 须显式注「整数除法口径，官方披露 ~14×（精确测量比，rounded 整数 naive 比偏大）」，并与 5.2 统一。带宽反推 130 MB/s→2.0 GB/s 本身正确（其比 15.2 是反推带宽比，非官方加速比），须与「官方 ~14×」分清。练习 4(c)/总结同步。 |
| F2 | **S2** | 5.2 §6「Pod Snapshot 的逐阶段分解」 | 「冷启动 277.4 s（4m37s）的主体是 image pull 4.0 / container+import 75.1 / download+load 129.8 / engine init 72.4 **四段**」 | 一手 llm-d tarball@v1.0.0 guides/pod-snapshot/benchmark-results/vllm-qwen3-32b-h100.md：「Pod scheduled → serving-ready … measured directly as **277.4s**; the first **75.1s** is container start plus … imports」+「↳ download+load **129.8s**」+「↳ engine init **72.4s**」。三段 75.1+129.8+72.4=**277.3≈277.4**。**image pull 4.0s 是独立前行段**（「before the container starts」），不在 277.4s 窗口内。章内四段实和 4.0+75.1+129.8+72.4=**281.3s > 277.4s**（多算 image pull 4.0）。 | 改为「277.4s = container+import 75.1 + download+load 129.8 + engine init 72.4 **三段**（和 277.3）；image pull 4.0s 另计（节点准备，窗口前）」；或注「四段和 281.3s 含窗口前 image pull，277.4s 口径不含」。headline 15.4×=277.4/18.0 与 restore 18.0=14.0+4.0 正确，不动。writer T2 自查已修六段和（331.9）但遗留此四段和误并。 |
| F3 | S3 | 5.2 §5 频率形式数值 | 「设 Ī=300 s … 每 cycle 净省 0.1233 USD；若 f=26.67 次/h，则每小时每副本省 ≈3.29 USD（Ī/f 为教学构造值，非同一 λ 导出）」 | 独立 Python：I_tot=Ī·f=300×26.67=**8001 s > H=3600 s**，物理不可行（一小时空闲不能超 3600s；Ī=300s 时 f≤12/h）。per-cycle 0.1233 与 hourly 3.29 算术正确，公式 Δ=f·u_P·n·(Ī−I*) 正确，但 (Ī,f) 组合不可行。现有注「非同一 λ 导出」承认独立构造，未点明 I_tot≤H 约束。 | 加一句口径注「f·Ī≤H 为可行约束，本例 (Ī=300s,f=26.67/h) 仅演示公式 mechanics、非可行操作点」；或换可行值（Ī=300s,f=10/h→I_tot=3000s）。公式与 per-cycle 账不动。 |
| F4 | S3 | 6.2 §3 教学模型 + 三策略表 round-robin 行 | 「每实例缓存只驻留一个前缀（容量受限教学口径）… **LRU 留多数派**」；RR 行 h=f=0.8 | 严格单前缀容量下 LRU 保留**最近使用**前缀而非多数派：P:Q=4:1 交错时每个 Q 驱逐 P、其后首个 P 必 miss，严格 LRU 命中率 ≈0.6 而非 0.8。h=0.8 依赖「留多数派」这一** stipulated 保留策略**，非 LRU 实际语义。writer concern #1 已声明单前缀极端口径，此补 LRU 语义微瑕。 | 「LRU 留多数派」改「保留策略留多数派前缀（教学 stipulation，非严格 LRU；严格单前缀 LRU 会 thrash）」，避免暗示 LRU 天然留多数派。三策略表结论（去重收益随 spill 消失）在该 stipulation 下成立，不动。 |

**T7 closeout flag 确认（非章缺陷，writer 已 flag）**：
- refs `k8s-hpa` 条目仍写「HPA 1↔N 不做 scale-to-zero（0↔1 归 KEDA activation）」——**stale**。5.2 §4 已正确记 v1.37 HPAScaleToZero beta 默认开（object/external 可到零、resource 不可），一手 kubernetes.io 逐字核实（见 verification log V2）。writer F-T2-1 已 flag，T7 精化条目。章本身正确。
- refs 被引章节累加（writer T2/T3/T4/T5 已列）：llmd-docs/gie-docs += 5.1；k8s-priority-preemption += 5.2；k8s-dra/k8s-topology-manager/keda-docs += 5.3；kserve-docs/dynamo-docs += 5.4；gie-repo/production-stack-repo/aibrix-repo/dynamo-docs/dynamo-repo/kserve-docs/kueue-docs/llmd-repo += 6.1/6.2；envoy-rate-limit-docs/dr/llmd-docs/llmd-repo/aibrix-docs/kserve-docs/gie-docs/production-stack-docs/production-stack-repo/k8s-resource-quotas += 6.3。T7 forward+reverse 核。
- 可选新锚（writer F-T2-2/T5）：k8s-pdb-docs（configure-pdb 页）、envoy-rate-limit-docs 补 local_rate_limit_filter URL、kserve-docs 补 envoy-ai-gateway URL。均属现有条目 scope，T7 裁定。

## 2. Verification log（强制）

### 2.1 独立重推导（Python，/tmp/w3-t6-eval/recompute.py，244 项，不凭 writer log）

| 账 | 独立计算 | 章内值 | 结论 |
| --- | --- | --- | --- |
| **5.2 break-even（命题 1，flagship）** | I*=t_cold+P/(u_P n)，u_P=2/3600 USD/GPU-s,n=1,t_cold=60：P=0→60、P=0.01→78、P=1→1860s=31min；per-cycle 平衡 u_P n I*=u_P n t_cold+P 逐 P 验证 | 60/78/1860 | **PASS** |
| 5.2 SLO 罚主导 | 1800/1860=0.9677 | 96.8% | PASS |
| 5.2 频率形式等价（式 3） | Δ_direct=u_P n I_tot−f(u_P n t_cold+P) == Δ_factored=f u_P n(Ī−I*)；Δ>0 iff Ī>I* | 等价 | PASS |
| 5.2 per-cycle/hourly | (2/3600)(300−78)=0.12333；×26.67=3.289 | 0.1233/3.29 | PASS（但 (Ī,f) 不可行，F3） |
| **5.2 冷启动频率非单调（命题 2）** | f=3600λe^{−30λ}：λ=0.001→3.4936、0.01→26.669、0.1→17.923；f'=3600e^{−λt}(1−λt) 零点 λ=1/30，数值导数@峰≈0；f_max=120/e=44.146 | 3.49/26.67/17.92/44.15 | **PASS** |
| **5.2 冷启动四段分解（式 5/6）** | 8B 16/3=5.333→2+0+5.333+20=27.33；70B 140/3=46.667→78.667 | ≈27/≈79 | **PASS** |
| 5.2 加载路径表 | 70.6/2.7=26.15GB/s(×8=209Gbps)、70.6/11.6=6.086、70.6/22.6=3.124、22.6/2.7=8.37× | 26/210/6.1/3.1/8× | PASS |
| 5.2 HPA 映射（式 1） | ceil(4×30/10)=12；1.05 在 tolerance 0.1 死区 | 12/不伸缩 | PASS |
| 5.2 SLO-aware 控制律 | max(400/500,45/50)=0.9；credit 4/8=0.5；0.45>θ_dn 0.40 不缩 | 0.9/0.5 | PASS |
| 5.2 LWS | TP16/8=size2；replicas3→6pod/48GPU | 2/6/48 | PASS |
| 5.2 Pod Snapshot 比 | 277.4/18.0=15.41；restore 14+4=18 | 15.4×/18 | PASS（四段分解误并 image pull，F2） |
| **5.1 canary（命题 1，式 2/3）** | w_max=(0.002−0.001)/(0.02−0.001)=1/19=0.05263；e(0.1)=0.0029>0.002；e_new cap=(0.002−0.0009)/0.1=0.011；9:1→0.1、9:9→0.5、90:10→0.1 共乘不变 | 5.26%/0.29%/1.1% | **PASS** |
| 5.1 冷启动暴露（式 1） | e^{−0.3}=0.7408、e^{−30}=9.36e−14、×60=44.45；e^{−1.5}=0.2231、e^{−15}=3.06e−7 | 74.1%/≈0/44.5/0.223/3.1e−7 | PASS |
| **5.3 部署格点（命题 1）** | g_P=5.6,g_D=10,R=10：a=1 x*=ceil(10/5.6)=2,y*=1,n*=3,G_dep=3.33；a=4 h_P=22.4,h_D=40,x*=y*=1,n*=8,G_dep=2.8；**brute-force 全整数 (x,y) 验最小 GPU**=3/8；n*≥R/G*=2.786；G*=56/15.6=3.5897 | 3/8/3.33/2.8/2.79 | **PASS** |
| 5.3 取整损失 | 1−(10/3)/3.5897=7.14%；1−2.8/3.5897=22.0%；8/2.786=2.872× | 7%/22%/2.87× | PASS（与 8.2 §2「低约 7%」同定义） |
| **5.3 KV 聚合（式 1）** | κL=131072,T_in=4096→0.5369GB；×10=5.369GB/s=42.95Gbps；n_P=2→2.684；T=32768 KV=4.295GB=4GiB | 0.537/5.37/42.9/2.68/4.295 | **PASS** |
| 5.3 传输账 | 4.295/50=85.9ms；4.295/0.2=21.475s；50/0.2=250×；98/0.5=196、98/0.2=490；OPT-66B 1.13×10×8=90.4Gbps | 85.9/21.5/250/196–490/90 | PASS |
| **5.4 共享基座（命题 1，式 1）** | M_share/M_full=1/n+W_adp/W_base 代数恒等验证；n=100→0.0156(节省 98.44%)、10→0.1056、1000→0.0066；天花板 1−0.0056=0.9944；W_adp/W_base=90.2e6/16.1e9=0.00560 | 1.56%/10.56%/0.66%/99.44% | **PASS** |
| 5.4 成本/驻留 | 100×2×730=146000、1×2×730=1460；n_hot=100→9.02GB、1000→90.2GB>80 | 146000/1460/9.02/90.2 | PASS |
| **5.4 加载带宽（式 2）** | W=554×2^30=5.9486e11B；/4560=130.45MB/s；/300=1.983GB/s；76/5=15.2；stripe4 6.4→1.55min；default 124MB/s→79.95min | 5.949e11/130/2.0/1.55 | PASS（加速比标注 F1） |
| **6.1 EPP 延迟账（式 1-4，命题 1/2）** | C_P=494.75e12/(2×7.5e9)=32983；ΔFLOPs=2N·3072+2Ld·3072²=46.08+2.47=48.55TFLOP→98.14ms(线性 93.14)；full 65.84TFLOP→133.07ms；节省 73.75%；T_be=0.002×32983=65.97≈66、5ms→165；t_drain=8192/32983=248.4ms | 32983/98.14/133.07/73.75/66/165/248.4 | **PASS** |
| 6.1 命题 1 保守上界 | 二次方程真 break-even=65.89 < 线性 T_be=65.97（attention 项使实际更低） | 保守上界 | PASS（「当且仅当」在线性口径内精确，conservatism 已注） |
| 6.1 命中放大（命题 2） | RR=98.14/8=12.27；增量(7/8)×98.14=85.87；净 83.87；收益/开销 42.94×；线性口径 81.50；k=n_inst 增量 0 | 12.27/85.87/83.87/42.9/81.50 | PASS |
| 6.1 scoring 例 | A=0.5×0.75+0.3×0.1+0.2×0.5=0.505；B=0.410；A 重载 0.390<0.410；权重(0.2/0.5/0.3) A=0.35/B=0.65 | 0.505/0.410/0.390/0.35/0.65 | PASS |
| **6.2 临界热份额（命题 1）** | ρ_hot=0.8×40/10=3.2≥1；f*=0.7×10/40=0.175；iff ρ_hot≤ρ_gate↔f≤f* 逐 f 验证；f=0.1→0.4 安全 | 3.2/0.175/0.4 | **PASS** |
| 6.2 gated/spill/去重 | cap=0.7×10=7；spill=32−7=25；/6=4.167(ρ0.417)；Q ρ=0.8；spill 25/32=78.1%；V_prefix=3072×128KiB=384MiB；RR 8 份 3GiB/纯亲和 2 份 768MiB(省 2.25GiB)/gated 7P+1Q=8 份 | 7/25/0.8/78.1/384/3/768/2.25 | PASS |
| **6.2 session 复用（命题 2）** | ΣH_k=768×28=21504；sticky=8×256=2048；uniform=2048+0.875×21504=20864；比 20864/2048=163/16=10.1875；62.09/632.56ms 省 570.47；turn8 prompt 6144/KV 768MiB；n_inst=1 差 0；对 K 二次 | 2048/20864/10.2/570.47/6144/768 | **PASS** |
| 6.2 超时/retry/多集群 | 512×20ms=10.24s+0.133=10.37；5×98.14=490.7≤500、6×=588.8>500；远端 133.07+10=143.1 vs 本地 34.93=4.1× | 10.37/5 次/143.1/34.9/4.1 | PASS |
| **6.3 token bucket（命题 1/2/3）** | A(τ)≤b+rτ：τ=1→3e5、10→1.2e6；b/r=2s；空桶 18432/1e5=0.18432s；b≥k_max；b=1e4<18432 拒；桶位平衡 β2=β1+rτ−A−溢出≥0 紧例验证 | 3e5/1.2e6/2/0.184 | **PASS** |
| 6.3 过载无稳态（命题 3） | B(10)=(737280−368640)×10=3.6864e6；排空 B/r_B=10s；η_rej=1−r_B/(2r_B)=1/2；突发 1s 超额 368640=b_B | 3.6864e6/10/50% | PASS |
| 6.3 Kingman 方差因子 | (1+0.748)/2=0.874→(0+0.748)/2=0.374；比 0.374/0.874=0.4279 | 0.874/0.374/0.428 | PASS |
| 6.3 引擎排队 recap 代入 | ρ=25/35.6=0.70225；W_q=ρ/(μ−λ)=0.06625；W_soj=1/10.6=0.09434= W_q+1/μ 自洽；E[k]=471040/100=4710.4；r_cap=0.722×35.6×4710.4=121072×4=484289≥471040 | 0.702/0.066/0.094/4710.4/1.21e5 | PASS |
| **6.3 DRF 多模型（式 5）** | progressive filling x=10/3；A⟨6.667,3.333⟩B⟨3.333,6.667⟩；s_A=s_B=2/3；两模型各 10/10 饱和；加权 s_i/w_i 均衡 | 2/3/饱和 | **PASS** |
| **6.3 成本归属（式 6）+ 守恒** | chatbot 8×0.454+90×0.032=6.512；agent 8×0.546+90×0.968=91.488；和=98 守恒；份额各和=1；USD/M chatbot 6.512/368.64=0.017665、agent 91.488/1327.104=0.068938；比 3.9025；平摊 98/1695.744=0.057792；chatbot 平摊/归属 3.272、agent 0.8384(少付 16.2%)；平摊收入守恒=98 | 6.512/91.488/98/0.0177/0.0689/3.9/0.0578/3.27/0.84 | **PASS** |
| 6.3 计量单位 | k_a/k_c=18432/1280=14.4；100req/s chatbot 128000 vs agent 1843200 token/s | 14.4 | PASS |

**重推导结论：244/244 PASS，0 FAIL。** 全部命题（5.1 canary 上界 / 5.2 break-even+频率非单调 / 5.3 部署格点最小性（含 brute-force 验证）/ 5.4 显存比 / 6.1 T_be+命中放大 / 6.2 f*+session / 6.3 突发上界+桶容量下界+过载无稳态）解析校验通过；全部数值例与章内逐字一致。覆盖率：7 章全部 display 公式 + 全部数值代入例 + 全部练习校验锚。

### 2.2 事实核查（一手 WebFetch/curl，2026-11-29）

| # | 断言 | 来源（当日 fetch） | 结论 |
| --- | --- | --- | --- |
| V1 | KServe「InferenceService for LLMs … only for basic single-node deployments … prefill-decode separation, multi-node orchestration, and intelligent scheduling are not available」+「Built on the foundation of llm-d」 | kserve.github.io llmisvc-overview（curl 200）逐字 | **PASS**（5.1 §2/§3 逐字一致） |
| V2 | **HPAScaleToZero v1.37 beta 默认开**，object/external 可 minReplicas=0、resource 不可；HPAConfigurableTolerance v1.37 stable；ScaledToZero condition | kubernetes.io horizontal-pod-autoscale（curl 200）：「Scaling to and from zero — Feature state: **Beta since Kubernetes v1.37; enabled by default**」+「Scaling to zero is only supported for object and external metrics. It is not available for resource metrics」+「Tolerance … Stable since … v1.37」 | **PASS**（5.2 §4 漂移注精确；F-T2-1 核实成立；refs k8s-hpa 条目 stale 待 T7） |
| V3 | GIE InferencePool「GA since v1.0.0 … graduated to v1 and is considered stable」；endpointPickerRef v1.5.0 前 required 现 optional | gateway-api-inference-extension.sigs.k8s.io api-types/inferencepool（curl 200）逐字 | **PASS**（6.1 §2） |
| V4 | GIE FAQ 迁移：API+conformance→Gateway API repo；reference EPP+plugins+benchmarks→llm-d-router；BBR+Latency Predictor→独立 repo | gie-docs faq（curl 200）逐字 | **PASS**（6.1 §3 口径纠正） |
| V5 | Envoy local rate limit「A request that costs more than max_tokens without sharing remains rejected, and a bucket with max_tokens: 0 rejects every request」+ Retry-After + local_cluster_rate_limit + x-envoy-ratelimited + per-process | envoyproxy.io local_rate_limit_filter（curl 200）逐字 | **PASS**（6.3 §2 命题 2 官方对应 + 坑注） |
| V6 | KEDA activation phase 0↔1（IsActive）/scaling 1↔N（HPA）；「scaled to zero even the HPA requires 4 instances」；activationThreshold | keda.sh/docs/2.21 scaling-deployments（curl 200）逐字 | **PASS**（5.2 §4） |
| V7 | Dynamo 三平面 discovery（K8S DynamoWorkerMetadata+EndpointSlice / bare-metal etcd lease）/request（tcp 默认/nats）/event（zmq 默认/nats）；DYN_RUNTIME_INHIBITED_DURATION_SECS 默认 5s | docs.nvidia.com/dynamo/v1.7.0 architecture.md（curl 200）逐字 | **PASS**（5.3 §3 表 / 6.2 §5） |
| V8 | Dynamo multinode 须 Grove（默认）+KAI 或 LWS+Volcano；orchestrator required「must be installed before deploying multinode workloads」 | docs.nvidia.com/dynamo/v1.7.0 multinode-orchestration.md（curl 200） | **PASS**（5.3 §3；「硬报错」由 required+must-install 语义 + r5/spec 附录互证；docs 仍用旧 org URL NVIDIA/grove，章用新 org ai-dynamo/grove 正确） |
| V9 | **Dynamo fast-loading「~76 min to ~5 min (~14×)」**；default ~124 MB/s；dd 128KiB~228/1MiB~854/16MiB~1.6 GB/s；stripe1~2.0/stripe4~6.4 GB/s；554GiB/TP16 Kimi-K2.7 AMLFS | docs.nvidia.com/dynamo/v1.7.0 fast-model-loading.md（curl 200）逐字 | **PASS for 5.2（~14×）；F1 for 5.4（~15× 误标）** |
| V10 | **Pod Snapshot 277.4s = container+import 75.1 + download+load 129.8 + engine init 72.4（三段，和 277.3）；image pull 4.0s 独立前行段；sleep 17.4+checkpoint 33.2 快照制作；restore 18.0=14.0+4.0；15.4×** | codeload tarball llm-d@v1.0.0 guides/pod-snapshot/benchmark-results/vllm-qwen3-32b-h100.md 逐字 | **F2**（5.2 §6 四段误并 image pull，实和 281.3）；headline 15.4×/restore 正确 |
| V11 | ModelExpress CoreWeave H200+IB「not official NVIDIA benchmark results」；Llama-3.3-70B TP2 70.6GB/worker；P2P 2.7s~210Gbps(~26GB/s)；fastsafetensors←NFS 11.6s~6.1；default←NFS 22.6s~3.1 | codeload tarball llm-d@v1.0.0 guides/modelexpress-p2p/benchmark-results/coreweave-h200-llama-3.3-70b.md 逐字 | **PASS**（5.2 §6 [B] 分级 + 禁横比注正确） |
| V12 | llm-d env.sh pins GATEWAY_API_VERSION=v1.6.2 / GAIE_VERSION=v1.6.2 / ROUTER_RELEASE_VERSION=v1.0.0 / LWS_VERSION=1.0.0 | codeload tarball llm-d@v1.0.0 guides/env.sh | **PASS**（6.1 §3 / 5.3 §1） |
| V13 | KServe canary「Weights are proportional, not percentages. v1 at 9 and v2 at 1 gives 90/10 … 9 and 9 gives 50/50」+ weight:0 dark 警告 + stop=true + GroupDegraded/MemberDivergence + oldest route | kserve.github.io canary-rollout（curl 200）逐字 | **PASS**（5.1 §6） |
| V14 | KServe 内置 generative runtime 仅 vLLM 无 SGLang（v0.21 config/runtimes 15 个 / v0.14 10 个均无 kserve-sglangserver）；ModelMesh archived 2026-04-14；lwepp round-robin README；InferenceModel 移除 | GitHub API contents（**当日限流时段独立 re-fetch 受限**）→ r5 设计期当日 API contents 核实（15/10 runtime 无 sglang，docs sitemap 零命中）+ spec 附录 verified 锚 + refs kserve-repo/gie-repo 三方互证 | **PASS（互证）**；独立 re-fetch 待 API reset（已注覆盖率限制） |

**事实核覆盖率**：任务强制清单 9 项（KServe 双轨/无 SGLang、HPAScaleToZero、GIE GA/lwepp/InferenceObjective、DisaggregatedSet KEP-766、Dynamo 三平面/multinode、KEDA v2.21.1、ModelMesh archived、冷启动厂商口径、Envoy max_tokens:0）全覆盖。其中 8 项当日一手 curl/tarball 逐字核实；KServe config/runtimes/lwepp/ModelMesh 三项因 GitHub API 限流以 r5 当日 API + spec 附录 + refs 三方互证（r5 核实日期同为 2026-11-29，通道可信）。DisaggregatedSet rolloutStrategy maxSurge 0/maxUnavailable 1 引 r5 §9.1（lws repo site/content 核实）+ refs lws-repo，未独立 re-fetch（API 限流），互证通过。

### 2.3 recap 边界核（源章逐句忠实性，越界即 S2）

| recap 源 | 源章核实 | cluster 章处置 | 判定 |
| --- | --- | --- | --- |
| inference 8.5 触发账式(1)-(7)/命题 2/4/grace 式(6)/u_max=0.8/grace 1min | 05-elasticity-and-fault-tolerance.md：non-cached/running 触发、grace 1min、0.8 均在 | 5.2 §2 表 recap（翻译 u→u_quota）+ §8/§9 接线，**不重推**；增量=HPA/KEDA 接线+break-even（8.5/9.1 未交付） | **合规** |
| inference 9.1 式(12) USD/M / μ=35.6 / ρ≤0.722 / n_P=4,n_D=45 / 98USD/h / 0.0578 / 份额 54.6%/96.8% / c_s²=0.748 | 01-capacity-and-cost.md L33/34/39/72/74/127/143/151/234 逐数核实 | 5.2 §1/§5 + 6.3 §1/§6 recap 代入，**不重推 USD/M** | **合规**（份额/成本/排队数全部忠实） |
| inference 8.4 §4 成本模型式(1)/命题 1-2（A820/B300）/planner 双模 §4.3/PrefillRouter §4.1/conditional-disagg | 04-pd-systems.md L79/87/89/91/97/99：cache-hot/overlap_credit/820/300/planner/180 均在 | 5.3 §1 表 + §3 指针、6.1 §1/§4 recap 结论（cost vs score 口径注）、6.2 §3/§7 recap 命题 1，**不重推成本模型/不重做 router 走读** | **合规** |
| inference 8.2 式(2)(3)(8)(11)/命题 1/2/4/5/g_P=5.6,g_D=10/G*=3.59/§2 7% 损失/OPT-66B 90Gbps | 02-pd-disaggregation.md L51/57/63/69：5.6/3.59/7%/90Gbps/13B/A100 逐字 | 5.3 §1 表 recap + §4.1 部署格点命题（**增量**：最小性证明+连续下界+a=4 反例，8.2 给 ceil 式未给形式命题） | **合规**（命题 1 为平台增量非重推） |
| inference 8.3 式(1) t_xfer/式(4)(5)/命题 1/2/κL=131072/4.295GB/400Gbps=50GB/s | 03-kv-transfer.md L3/7/9：131072/32768/4GiB/400Gbps/50GB/s 均在 | 5.3 §1 表 recap + §4.2 聚合读法（增量）+ §5 网络编排，**不重推传输语义** | **合规** |
| inference 2.2 式(2) ΔFLOPs=2Nδ+2Ldδ²/§4 73.7%/49ms 理想/式(3) 短上下文≈h/§6 三路线 | 02-prefix-caching.md L106/113/121：式(2)/73.7%/49ms/989.5 逐字 | 6.1 §1/§5 recap 式(2)→本章式(1)（δ→T_hit 翻译注）+ 50% 有效口径折 98.14ms（比例不变注），**不重推节省公式**；增量=T_be+命中放大 | **合规** |
| inference 5.4 §5 式(2)(3)(4)/命题 2/3/45.09M/90.2MB/16.1GB/0.56%/SGMV/n_hot | 04-vllm-features.md L148：45.09/90.2/16.1/0.56 逐字 | 5.4 §1 表 recap + §4 热加载 CRD（增量）+ §5 共享基座命题（增量），**不重推 kernel 数/驻留容量** | **合规** |
| inference 1.3 式(8) W_soj=1/(μ−λ)/式(9) W_q=ρ/(μ−λ)/式(10) Kingman | 03-roofline-and-tradeoffs.md L163/169/172：式(8)(9)(10) 逐字 | 6.3 §1 recap 三式 + §3 代入，**不重推 M/M/1/Kingman**（无 birth-death/Little 推导）；增量=token bucket+过载命题 | **合规** |
| cluster 2.4 DRF 式(1)/五性质命题 1-5/9CPU18GB 2/3 | 04-fair-sharing-multi-tenancy.md：9CPU/18GB/主导份额/sharing incentive 均在 | 6.3 §4 recap 式(1)（r→j 翻译注）+ 多模型容量向量例（增量），**不重证五性质** | **合规** |
| cluster 2.2 守恒式(2)/抢占式(4) (k−1)/k/命题 2/32-bit/抢占非延迟工具 | 02-queues-quota-preemption.md：守恒/Σa_i/(k−1)/k 均在 | 6.3 §5 recap + 请求级 vs Pod 级三边界（增量），**不重推** | **合规** |
| gpu 9.2 GDR 式(1) min(NIC,PCIe)/§3/§7 bounce/BAR1/peermem | 02-gpudirect-rdma.md：min/NIC/PCIe/bounce/peermem 均在 | 5.3 §1 表 recap + §5.1 K8S 侧配对 checklist（增量），**不重推硬件机制** | **合规** |

**recap 边界判定：全 11 源合规，无越界（S2=0）。** 5.2/5.3/5.4 seam 清洁：5.3 只 operator/CRD/三平面/multinode（planner 伸缩接线归 5.2 §9，5.3 §3 指针）；5.4 存储带宽账（式 2 加载段）vs 5.2 端到端冷启动 break-even 口径注已加（5.4 §6 末「本节是存储路径带宽账…分解与 break-even 归 5.2」）；6.2 §7 只路由视角（两阶段决策/×2 延迟/KV 数据面不经网关/role 硬过滤），部署形态指针 5.3，无双重展开。符号纪律（§4.3）：u_GPU/u_quota/u_P/u_KV 禁裸 u、q_quota 禁裸 q、ρ 排队章首声明、n rank/n_GPU fleet、G vs 𝒢、δ→T_hit 翻译、τ=TPOT 声明、α/β 通信声明——7 章逐章核全合规。

### 2.4 规范扫（rubric + R2 + lint）

| 项 | 结果 |
| --- | --- |
| lint（7 章） | 全 LINT OK |
| 反转义 raw grep（\, \! \; \: \{ \} \| \% \#） | 全 0 |
| internal-ID grep（r5/T1-8/W[0-9]/[A-D]-S/C-S/⟨verify⟩/销项/裁定/brief/subagent） | 全 0 |
| rubric A 禁令词 + 语气词 + 营销形容词 | 0（5.3 L144「其实例级」= 其+实例级，假阳排除） |
| CJK 正文（剥围栏/display/inline/btmath/参考节） | 5.1 3681 / 5.2 5616【重】≥5500 / 5.3 4105 / 5.4 3564 / 6.1 4152 / 6.2 4868 / 6.3 4529，全 ≥3500 |
| ASCII 图（含 plain ``` 结构图） | 5.1 1 / 5.2 1 / 5.3 2 / 5.4 1 / 6.1 1 / 6.2 2 / 6.3 1，全 ≥1 |
| 练习难度档 | 非递减；≥1 [10]/[20]；≤1 [40]（仅 6.2 有 [40] 带 (a)-(d) 脚手架）；每计算/代码题校验锚；每章 ≥1 证命题练习 |
| R2-1..12 | 节首 crux/设问/数值 ✓；章脊口径锁定 ✓；公式后 300 字数字实例 ✓；命题-证明骨架 ✓；路线句 ✓；定义配例+反例 ✓；口径注 ✓；术语判断句 ✓；关节词 ✓；提点/坑块引用 ✓；总结表回指列 ✓ |
| 教学配置标「教学用，非生产配置」 | 5.1/5.2/5.4/6.1/6.3 yaml 全标 ✓ |
| 厂商数字禁横比 / [B] 分级 | 5.2 §6 五行禁横比注 + ModelExpress [B]「not official NVIDIA benchmark」✓；6.1 §6 生产披露不与教学混算 ✓ |

## 3. writer concerns 复核裁定

| writer concern | 复核 | 裁定 |
| --- | --- | --- |
| T2 F-T2-1 HPAScaleToZero 漂移注 | V2 一手逐字核实 v1.37 beta 默认开 | **成立**，章正确；refs 条目 stale 留 T7 |
| T2 F-T2-2 PDB 新锚 configure-pdb | 5.2 §8 PDB 机制借 k8s-priority-preemption 锚（含 best-effort/voluntary） | 接受，可选新锚留 T7 |
| T3 RDMA-TCP 200-500× 量级非 98s 精确几何 | 5.3 §5.2 引披露量级 + 传输主导反推带宽比 196-490，教学 TCP 0.2GB/s 显式标教学值，未反推 98s 精确几何 | **接受**（口径声明充分，V9 互证披露存在） |
| T3 Dynamo 15× 口径 | 5.4 用 15×（76/5）未引 14× | **升级为 F1（S2）**：官方 ~14×，5.2 已引 14×，跨章不一致 + 误标披露 |
| T3 教学 yaml LoRA 键名示意 | 5.4 yaml enableLoRA/maxLoRAs 标「键名示意，实际以 chart values 为准」，未 fabricate LoraAdapter CRD schema | **接受**（声明充分） |
| T4 6.2 §3 单前缀教学极端口径 | 已显式声明 + 指针 inference 2.1/2.2 真实容量 | 接受；**补 F4（S3）**「LRU 留多数派」语义微瑕 |
| T4 6.2 §7 与 5.3 seam | 6.2 §7 声明「部署形态归 5.3，本节只路由视角」+ 网关增量三条 | **接受**（seam 清洁，无双重展开） |
| T4 t_epp/RTT/μ_inst/ρ_gate/权重教学值 | 逐处标注，llm-d 未披露 scorer 默认权重未虚构 | **接受** |
| T5 r_cap 教学规划量声明 | r_cap=ρ_max·μ·E[k] 量纲自洽（req/s×token/req=token/s），E[k] 混合声明 | **接受**（口径清晰，非 prefill-only 算力，公式自明） |
| T5 cluster-w3-sources.md absent | 全锚点 refs 已注册 + Envoy 当日 curl 一手 + r5 互证 | **接受**（不依赖新 research，单章 commit 安全） |

## 4. 修复闭环建议

- **S2×2 必修**：F1（5.4 加速比对齐官方 ~14× + 与 5.2 统一 + 练习/总结同步）、F2（5.2 Pod Snapshot 改三段分解 + image pull 另计）。两修均不动公式与 headline 数值，仅改分解归属/倍数标注。含 S2 章修复后 scoped re-review。
- **S3×2 累计下波清零**：F3（5.2 频率形式加 f·Ī≤H 可行约束注或换可行值）、F4（6.2「LRU 留多数派」改 stipulated 保留策略措辞）。逐条判定修复/接受/驳回。
- **T7 closeout**：refs k8s-hpa 精化（v1.37 HPAScaleToZero）+ 被引章节累加 + 可选新锚（k8s-pdb-docs / envoy local URL / kserve ai-gateway URL）+ glossary 首现章。
- 无 S1，无越界，重推导全 PASS——主体质量高，两条 S2 为局部事实标注/分解归属问题，修复成本低。
