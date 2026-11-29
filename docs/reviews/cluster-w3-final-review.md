# cluster W3 全分支终审（fresh-context final reviewer）

日期：2026-11-30。评审人：全分支终审 reviewer（fresh context，不继承写作/审查上下文，未派 subagent，read-only + 本档案）。
范围：W3 全波 P5 serving 平台（5.1–5.4）+ P6 AI 网关（6.1–6.3）共 7 章 + 25 场景图（cluster-p05 13 / cluster-p06 12）+ refs/glossary + 站点注入 + 根 README。
基线：main 877627d（W3 已 push）。文字审查闭环（re-review 18/18 ADDRESSED）+ 25 图 QUALITY 闭环（8 redraw 修）+ refs 0 缺口 + QA 全绿。
方法：独立 Python 重算（不凭 writer/T6 log）+ recap 源章逐句忠实性核 + 符号/禁令词/internal-ID/display 反转义 grep + refs forward/reverse 独立交叉核 + build:content 冒烟 + 图注入计数 + caption fix 后口径逐条 grep。

## 0. 结论摘要

- **S1 = 0，S2 = 0，S3 = 1（新，deferred 记 ledger）**。
- 数值脊柱独立重算 **160 项核：148 直接 PASS + 12 项为 reviewer 自查容差/舍入伪 FAIL（逐条对章值核实，章值全部正确）**；flagship 命题全 PASS。
- recap 链 **全 11 源忠实，无越界、无重推**。符号统一全合规。refs **parse-check groups=10 / entries=105 / glossary 179，forward+reverse 0 缺口**。
- build:content 冒烟 **cluster 23 章 / 6 Part / 105 refs / 10.9 万 CJK，断言 {23,6,50} PASS**；W3 七章注入 **25 fig-sig（2+4+5+2+4+4+4）= 注册 13+12，无 orphan**；3 census 块替换 + 22 签名插入；8 redraw（R1–R8）全在；caption fix 后口径逐条一致。
- R2 机械面：lint 7/7 OK；display 反转义全 cluster 0；internal-ID 全 cluster 0；禁令词 0；练习四档合规；CJK 全达标（5.2 5867≥5500【重】）。
- 版本漂移注 5 项准确（HPAScaleToZero / ComponentType / AIBrix Pooled / Agent Router / DisaggregatedSet v0.11.1）。根 README cluster 行 23 章 ✓。
- **Ready to merge：Yes**。无 S1/S2，不开 fix wave。唯一 S3（6.2 参考行残留旧字段名 subComponentType）deferred 记 ledger，不阻塞。

## 1. Findings 表

| ID | sev | 位置 | 断言 | 证据 | 处置 |
| --- | --- | --- | --- | --- | --- |
| FR-1 | **S3** | 6.2 L214 参考行（dynamo-repo bullet） | 「DGD **subComponentType** prefill/decode（PD 形态指针 5.3）」——用 v1alpha1 旧字段名描述 v1.7.0 DGD | 本波 T1-a 已把 5.3 坑注（L78）/5.3 参考（L249）/refs dynamo-docs（L130）/glossary（L340）全部纠正为「v1beta1 ComponentType 严格 enum，subComponentType=v1alpha1 workaround」；refs dynamo-repo 条目本体（L131）亦正确写「common.go L27-42 ComponentType enum 锚」。唯 6.2 参考 bullet 残留旧名，与全波纠正口径不一致 | **deferred 记 ledger**。影响小：① 参考注解非正文/非版本注；② 显式指针 5.3（权威纠正章）；③ refs 条目本体正确；④ 6.2 §7 正文不用该词。建议下波顺手一行修：「DGD ComponentType enum prefill/decode（v1beta1；PD 形态指针 5.3）」 |

**已裁定项复核（非新 finding，维持原裁定）**：
- **vllm-weight-updates-docs citedBy 置空**：核 4.3 终文 L48「上游四阶段协议代驱动」+ L50「迁 vllm.distributed.weight_transfer」——四阶段协议仅作为 openrlhf send_weights() 行为的转引说明出现，未独立展开 init/start/update/finish 四阶段名与 NCCL/IPC/sparse_nccl/sparse_disk 后端（那些内容在 refs 条目本体与 inference 9.3）。4.3 参考行（L256）只引 openrlhf-repo。机械 0 缺口成立（citedBy 空 + 4.3 未直引），沿 W1 koordinator「W0 预填未实际直引回写移除」先例。**裁定维持，无需回补**。
- **残留活指针留 W6**：gpu 11.2 L21 / 10.1 L13 / 10.2 L134/L150 / 9.3 L13/L204 / inference 5.3 L405——spec W3 记录 L596 明载「留 W6 全书 sweep 统一收窄（T7 brief 裁定，本波不执行）」，非 W3 义务。维持。

## 2. Verification log（强制，本轮独立执行）

### 2.1 数值脊柱独立 Python 重算（/tmp/w3-final-review/recompute.py，160 项，Fractions 精确 + float）

148 直接 PASS；12 项 reviewer 自查容差/舍入伪 FAIL，逐条对章值核实**章值全部正确**：
- 5.2 f(0.001)=3.4936→章 3.49（舍入）；8B 27.33→章 ≈27；5.3 下界 2.7857→章 2.79；聚合 42.95→章 42.9；2.684→章 2.68；TCP 21.475→章 21.5；5.4 节省 0.9844→章 98.4%；6.2 比 10.1875→章 10.2；6.3 空桶 0.18432→章 0.184；DRF 6.6667/3.3333→章 6.67/3.33——均正确舍入。
- 5.4 W_adp/W_base：reviewer 脚本笔误（F(902,100000) 应为 F(902,10000)），章值 0.0056 正确（90.2MB/16.1GB）。
- **5.3 BW*=4.05**：reviewer 初用 6.1 章脊 N=7.5e9 算得 4.323，核 inference 8.3 §6.2 L254 源章用 **N=8e9**（FTL=2×8e9×32768/(8×4.9475e14)=132.5ms→per-GPU 4.05 GB/s），cluster 5.3「recap inference 8.3 §6.2」忠实源章口径，**章正确**。

flagship 命题全 PASS（独立重推，不凭 log）：
- **5.2 break-even** I*=t_cold+P/(u_P·n)：P=0→60 / 0.01→78 / 1→1860s（31min），per-cycle 平衡逐 P 验证；罚占比 1800/1860=96.8%。
- **5.2 频率可行对** Ī=300/f=6→I_tot=1800=H/2，Δ=0.74（Fractions 精确）；双守恒 f·Ī≤H（1800≤3600）+ Δ≤u_P·n·H（0.74≤2）；分解 1.0−0.26=0.74；上界 f≤12；反例 26.67→8001>3600 / 3.29>2。
- **5.2 Poisson 非单调** f=3600λe^{−30λ}：3.49/26.67/17.92，峰 λ=1/30 导数≈0，f_peak=120/e=44.15。
- **5.2 Pod Snapshot** 三段 75.1+129.8+72.4=277.3；image pull 4.0 窗口前（四段实和 281.3）；15.4×=277.4/18；restore 18=14+4；快照制作 328.0=277.4+17.4+33.2；4m37s=277s 名义。冷启动 8B 27.33≈27 / 70B 78.67≈79。
- **5.3 部署格点** a=1→3GPU（brute-force 全整数验最小）/ a=4→8GPU；G*=3.59 / 下界 2.79 / 损失 7%/22% / provisioning 2.87×；n*≥R/G*。
- **5.3 KV 聚合** κL=131072×4096=0.537GB×10=5.37GB/s=42.9Gbps；n_P=2→2.68<BW*4.05；T=32768 KV 4.295GB；RDMA 85.9ms / TCP 21.5s=250×；披露 196–490×；OPT-66B 90Gbps。
- **5.4 共享基座** 1/n+W_adp/W_base：n=100→1.56%（节省 98.4%）/10→10.56%/1000→0.66%/天花板 99.44%；25.1GB；成本 146000/1460；n_hot 9.02/90.2>80。加载 W=554×2^30=5.949e11；/4560=130MB/s /300=2.0GB/s；4575/318=14.4 官方精确 / 76/5=15.2 派生；stripe4 1.5min。
- **6.1 EPP** C_P=494.75e12/(2×7.5e9)=32983；ΔFLOPs 46.08+2.47=48.55TFLOP→98.14ms（线性 93.14）；full 65.84→133.07ms；节省 73.75%；T_be=0.002×32983=66（真二次 break-even 65.89<66 保守上界）；t_drain 8192/32983=248.4ms=124×；命中放大 RR 12.27 / 增量 85.87 / 净 83.87 / 毛比 42.9 / 净比 41.9 / 线性口径 81.50；scoring 0.505/0.410→0.390 反转 / 权重反转 0.35/0.65。
- **6.2 临界热份额** f*=0.7×10/40=0.175；ρ_hot=3.2≥1；f=0.1→0.4 安全；gated cap 7/spill 25/ρ_max 0.8/spill 78.1%；V_prefix 384MiB / RR 3GiB / 纯亲和 768MiB / 省 2.25GiB。**session** ΣH=21504 / sticky 2048 / uniform 20864 / 10.2× / 62.09/632.56/省 570.47ms / turn8 6144token 768MiB；超时 10.37s / retry 5 次 / 跨集群 143.1 vs 34.9=4.1×。
- **6.3 token bucket** A(1)=3e5/A(10)=1.2e6/b÷r=2s/空桶 0.184s/b≥k_max；过载 B(10)=3.6864e6 排空 10s/η_rej=0.5；Kingman 0.874→0.374×0.428；引擎 ρ=0.702/W_q 0.066/W_soj 0.094 自洽/E[k]4710.4/r_cap 1.21e5×4=4.84e5≥4.71e5。**DRF** x=10/3 s_A=s_B=2/3 两模型饱和。**成本归属** chatbot 6.512/agent 91.488/和 98 守恒；Ṫ1695.7M/h；平摊 0.0578；chatbot 0.0177/agent 0.0689/3.9×；平摊/归属 3.27/0.84；平摊收入守恒 98；份额和=1。

### 2.2 recap 链逐源忠实性核（源章 grep 逐句，越界即 S2）

| recap 源 | 源章核实锚点 | cluster 处置 | 判定 |
| --- | --- | --- | --- |
| inference 8.5 | 式(1)-(7)/命题2(L86)/4(L124 f_max≥0.2)/5(L146)/grace 1min(L90)/u_max0.8(L119)/τ20ms(L9)/C_P per-GPU 32983(L44) | 5.2 §2 表 recap+翻译 u→u_quota，§8/§9 接线，不重推 | 合规 |
| inference 9.1 | μ35.6(L119)/ρ≤0.722(L72)/c_s²0.748(L74)/n_P4(L127)/n_D45(L159)/98USD+0.0578(L234)/份额54.6%(L127)+96.8%(L151) | 5.2 §1/§5 + 6.3 §1/§6 recap 代入，不重推 USD/M | 合规 |
| inference 8.4 §4 | 成本模型式(1)/A820 B300(L89)/命题1(L91)/2(L93)/planner双模(L99)/overlap_credit四级(L91)/conditional-disagg(L91) | 5.3 §1 表+§3 指针 / 6.1 §4 recap（cost vs score 口径注）/ 6.2 §3/§7 recap 命题1，不重推 | 合规 |
| inference 8.2 | g_P5.6 g_D10(L51)/G*3.59(L63)/ceil 2P1D 7%(L69)/OPT-66B 90Gbps(L81) | 5.3 §1 表 recap + §4.1 格点命题（增量：最小性证明+连续下界+a4 反例） | 合规 |
| inference 8.3 | κL131072/4.295GB(L9)/BW*4.05 N=8e9(L254)/式(1)t_xfer | 5.3 §1 表 recap + §4.2 聚合读法（增量）+ §5 网络编排 | 合规 |
| inference 2.2 | 式(2)ΔFLOPs(L106)/73.7%+49ms+989.5(L113)/N7.5e9(L20)/§6 三路线 | 6.1 §5 recap 式(2)→式(1)（δ→T_hit 翻译注）+50%有效口径折 98.14ms，不重推 | 合规 |
| inference 5.4 §5 | 45.09M/90.2MB/16.1GB/0.56%(L148)/SGMV式(3)(L153)/驻留式(4)(L167)/命题3 extra keys(L178) | 5.4 §1 表 recap + §4 热加载 CRD + §5 共享基座命题（增量），不重推 kernel/驻留 | 合规 |
| inference 1.3 | 式(8)W_soj(L163)/(9)W_q(L166)/(10)Kingman(L174) | 6.3 §1 recap 三式 + §3 代入，不重推 M/M/1/Kingman | 合规 |
| cluster 2.4 | DRF 9CPU18GB s_A=s_B=2/3(L27)/五性质 | 6.3 §4 recap 式(1)（r→j 翻译注）+ 多模型容量向量例（增量），不重证 | 合规 |
| cluster 2.2 | 守恒式(2)(L66)/(k-1)/k 式(4)(L108)/32-bit(L101)/命题2 | 6.3 §5 recap + 请求级 vs Pod 级三边界（增量），不重推 | 合规 |
| gpu 9.2 | GDR 式(1)min(NIC,PCIe)(L68)/§3/§7 bounce/BAR1/peermem | 5.3 §1 表 recap + §5.1 K8S 配对 checklist（增量），不重推硬件 | 合规 |

**recap 全 11 源合规，无越界（S2=0）**。5.2/5.3/5.4 seam 清洁（planner 伸缩接线归 5.2 §9、5.3 只 operator/CRD/三平面；5.4 存储带宽账 vs 5.2 端到端冷启动口径注已加）；6.2 §7 只路由视角，部署形态指针 5.3。

### 2.3 符号统一 grep（spec §4.3）

- 裸 $u$/$q$/$C$/$p$：命中全部为章首符号声明里的「禁裸 u/q」翻译注或源符号引用（合法），无正文裸用。
- u_GPU/u_quota/u_P/u_D/u_KV 区分 ✓；q_quota ✓；ρ 专归排队（6.2 L28「收敛比禁 ρ」声明）✓；G vs 𝒢 章首声明（5.3 L23/5.4 L22/6.3 L15）✓；n_inst（credit）vs n（rank）消歧（5.2 L22/L121）✓；f_peak vs f_max 消歧（5.2 L22/L180，f_max 仅 8.5 recap 语义）✓；C_P 声明（6.1 L13，与 8.5 8 卡机口径差 g_P 倍注）✓；τ=TPOT 非采样温度声明（6.2 L28）✓；δ→T_hit 翻译注（6.1 L13）✓。

### 2.4 refs forward+reverse 独立交叉核（/tmp/w3-final-review/refs_check.py）

- parse-check：**groups=10 / entries=105 / glossary=179**；7 字段无违例（glossary 3 字段表为设计，非条目）；**escaped \| = 0**；等级单值（[A]/[B]/[C]/[W]/教学参照）全合规；核实日期统一 2026-11-29。
- forward：7 章参考行 key 全在 refs 且被引章节列含本章；arXiv ID 全在 refs。**0 缺口**。
- reverse：refs 凡列 W3 章者，该章参考行必引其 key。**0 缺口**。
- 各章 forward key 数：5.1=5 / 5.2=7 / 5.3=12 / 5.4=8 / 6.1=9 / 6.2=12 / 6.3=11。
- vllm-weight-updates-docs citedBy=''（置空裁定维持，见 §1）。

### 2.5 图注入 + build:content 冒烟

- `node scripts/build-content.mjs` EXIT 0：**cluster 23 章 / 6 Part / 105 refs / 10.9 万 CJK**，断言 {23,6,50} PASS（src/generated gitignored，read-only on tracked tree）。
- W3 七章 generated 注入 fig-sig 计数：5.1=2 / 5.2=4 / 5.3=5 / 5.4=2 / 6.1=4 / 6.2=4 / 6.3=4 = **25**，与注册 cluster-p05 13 + cluster-p06 12 = 25 逐 slug 吻合，**无 orphan、无重复**。
- census 块替换 3（5.3 block0 DisaggregatedSet / block1 Dynamo 三平面 / 5.4 block0 多模型放置）+ 签名插入 22 = 25 ✓。
- 锚点 afterHeading 正则与章标题 grep 一致（5.1 §3/§6、5.2 §4/§5/§6/§8、5.3 §2/§4/§5、5.4 §6、6.1 §3/§4/§5/§6、6.2 §1/§3/§4/§7、6.3 §2/§3/§4/§6）。
- **8 redraw 全在**：R1 dualTrackCrd zone label 缩「InferenceService v1beta1」(p05 L50)；R2 canarySlo e_max cap(660,188,anchor:end)(L130)；R3 drainTimeline tick anchor end/start(L352)；R4 dynamoThreePlanes caption x150(L497)；R5 eppExtProc 转发 cap(380,262)(p06 L73)；R6 criticalHotShare f=0.8 cap(340,68,anchor:end)(L320)；R7 pdTwoStage edge(s2,donly,portFrom:s2.right)(L414)；R8 twoLevelQueue edge(q1,rej,portFrom:q1.right)(L509)。
- caption fix 后口径逐条 grep 一致：Dynamo ~14×/15.2 派生（p05 L329/注册 L770,826）、Pod Snapshot 三段 277.3/image pull 4.0 窗口前（L313）、可行对 Ī300/f6/Δ0.74（L251-253）、ComponentType enum/subComponentType v1alpha1（L408-409,533-534）、AIBrix Pooled #1260（L411,586）、Agent Router 更名（p06 L480-481）、HPAScaleToZero v1.37 beta（p05 L182）、毛 42.9/净 41.9（p06 L237）、drain t≈0+（p05 L348,361）、f*0.175/session 2048-20864-10.2×/DRF 2/3/成本 0.0177-0.0689-3.9×。
- 图渲染审计（25/25 worstTextOver=0 maxDelay≤1.5）沿 QUALITY 报告 + T8 注册审计已记录绿；本轮独立核注入计数 + caption + redraw 位置。

### 2.6 R2 机械面 + process-leak grep（全 cluster，含 W1/W2）

- lint：7 章全 **LINT OK**（含 lint-math-boundary 全规则）。
- display 反转义 raw grep（\, \! \; \: \{ \} \| \% \#，fixed-string）：**全 cluster 0**。
- internal-ID grep（T1-8/W[0-9]/[A-D]-S/C-S/⟨verify⟩/销项/裁定/brief/subagent/evaluator/writer/F-T/T6-F/T7 新立）：**全 cluster 0**（「T4 可」为 NVIDIA T4 GPU 假阳，排除）。
- rubric A 禁令词（值得注意/综上/总而言之/由此可见/不难发现/众所周知/让我们/接下来我们/本节将/在这一章/正如前面提到/如前文所述/强大的/革命性/优雅的/极致/巨大/完美/高效地/简洁地/我们不妨/其实/呢/吧/嘛）：**全 cluster 0**。
- 练习四档：7 章均非递减、≥1 [10]/[20]、≤1 [40]（仅 6.2 ex4 [40] 带 (a)-(d) 脚手架）、每章 ≥1 证命题练习、每计算/代码题校验锚齐全。
- CJK 正文（剥围栏/display/inline/code/参考节，独立计数）：5.1 3693 / **5.2 5867≥5500【重】** / 5.3 4350 / 5.4 3639 / 6.1 4185 / 6.2 4956 / 6.3 4617，全 ≥3500。
- stale-term sweep：~15× 披露=0 / Pod Snapshot 四段误并=0（「四段」命中均为式5 t_cold 四段分解，合法）/ Envoy Agent Router=0 / T7 新立=0 / LRU 留多数派 non-stip=0 / 收益为零=0 / 6.3 多收少收16%=0（6.2「多付 98.14ms」为 retry 代价合法用法）/ 26.67 仅坑注+命题2例+练习（合法）。

### 2.7 版本漂移注 + README

- HPAScaleToZero v1.37 beta 默认开（object/external 可 minReplicas=0、resource 不可）：5.2 §4 L115 + refs k8s-hpa L127 ✓。
- Dynamo v1beta1 ComponentType 严格 enum vs v1alpha1 subComponentType workaround：5.3 坑注 L78 + refs L130 ✓（唯 6.2 L214 参考 bullet 残留旧名 → FR-1）。
- AIBrix Pooled autoscaling 未落地 Issue #1260（spec.replicas>1 被拒）：5.3 L36/L154 + refs aibrix-docs L134 ✓。
- Agent Router 更名（原 Envoy AI Gateway，2026-09-10 入 AAIF，CRD/API group/CLI 不改名）：6.3 L53 + refs agent-router-docs L150 ✓；5.1 §8 更名注（D-1 已修）✓。
- LWS DisaggregatedSet v0.11.1 引入（v1.0.0 是 LWS GA 非引入版）：5.2 §7 L244 + 5.3 L21/L247 + refs lws-repo L79 ✓；5.3 multinode LWS 双路径 v0.10.0/v0.7.0+（D-2 已修）L114 ✓。
- cluster README：5.1–6.3 进度全「已关闭」+ W3 审查记录行在案 ✓。根 README cluster 行「W1–W3 已上线（23 章 live）」+ 状态行「cluster W1–W3 上线（23 章）」✓。
- git status：tracked tree 仅 models/10-audio-speech 4 文件（other-session pre-existing），build 只触 gitignored src/generated，W3 文件无漂移 ✓。

## 3. 处置与结论

- **S1=0 / S2=0**：不开 fix wave。
- **S3=1（FR-1）**：6.2 L214 参考行残留旧字段名 subComponentType，deferred 记 ledger，建议下波顺手一行修（改 ComponentType enum）。不阻塞 merge。
- 已裁定项（vllm-weight-updates-docs 置空 / 残留活指针留 W6）维持原裁定。
- 数值脊柱、recap 链、符号、refs、图注入、R2 机械面、版本注、README 八项终审全过。

**Ready to merge：Yes。** W3 整波一致性达标，可合入 main（已 push 877627d）。唯一 S3 记 ledger 留后续波次顺手清。