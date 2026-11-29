# Cluster W1 对抗审查 — P1（1.1-1.4）+ P2（2.1-2.4）

- 日期：2026-11-29
- 审查者：T6 fresh-context adversarial evaluator（不继承写作上下文，未派 subagents，read-only 审查 + 独立 Python/数学重推导 + 一手 WebFetch/curl 事实核查）
- 范围：全 8 章
  - `cluster/01-gpu-resource-model/01-device-plugin-resource-model.md`（1.1）
  - `cluster/01-gpu-resource-model/02-gpu-sharing-partitioning-strategies.md`（1.2）
  - `cluster/01-gpu-resource-model/03-dra-topology-aware-allocation.md`（1.3）
  - `cluster/01-gpu-resource-model/04-gpu-operator-runtime-stack.md`（1.4）
  - `cluster/02-batch-scheduling/01-gang-scheduling-volcano.md`（2.1）
  - `cluster/02-batch-scheduling/02-queues-quota-preemption.md`（2.2）
  - `cluster/02-batch-scheduling/03-topology-aware-scheduling.md`（2.3）
  - `cluster/02-batch-scheduling/04-fair-sharing-multi-tenancy.md`（2.4【重】）
- 标准：STYLE_GUIDE.md（§10 severity）+ cluster spec §4/§5 P1-P2/§6.3 强制重推导清单 + 附录 verified 锚点 + rubric.md + R2 style sheet（R2-1…12 + 习题分级）+ cluster/references.md
- 输入对照：docs/research/cluster-w1-sources.md（T1）+ writer task-2/3/4/5-report.md（concerns 移交）

## 0. 结论摘要

| 维度 | 结论 |
| --- | --- |
| **S1（致命事实/公式错误）** | **0** |
| **S2（实质/越界/约定冲突）** | **0** |
| **S3（minor）** | **6** |
| 强制重推导（2.1 gang / 2.4 DRF 五性质 / 2.3 拓扑 / 数值抽查） | **全 PASS**（独立 Python，不凭 writer log） |
| recap 边界（1.2 MIG / 1.3 NUMA min / 2.1 ring / 2.3 收敛比禁 ρ） | **全合规**，无越界重推 |
| 版本/GA 事实核查（DRA/CDI/device-plugin/ComputeDomain/Operator/Volcano/原生 gang/Kueue TAS/lendingLimit） | **全核实正确**（一手来源） |
| lint（独立复跑 8 章） | **LINT OK ×8** |
| CJK 篇幅（独立计数） | 全过（2.4 = 5766 ≥ 5500【重】；余 ≥ 3500） |
| writer concerns 复核 | 5 项全 resolved（见 §4） |

**放行建议**：无 S1/S2，6 条 S3 累计下一波统一清零（逐条判定修复/接受/驳回）。2.4 DRF 重推章与论文逐字闭合，质量高。

---

## 1. Findings 表（全 S3）

| # | severity | 位置 | 断言 | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| F1 | S3 | 2.1 §4 坑注 + 参考 [Volcano, repo] | 「`pkg/scheduler/plugins/` 共 27 个 plugin 目录」/「plugins … 等 27 个」 | v1.16.1 `pkg/scheduler/plugins/factory.go` init() 共 **26** 个 `RegisterPluginBuilder`（L52-86）；git tree `pkg/scheduler/plugins/` 共 **27** 子目录 = 26 plugin + **util**（辅助目录，非 plugin）。核心论断（actions≠plugins、无 share plugin、8 常用 plugin 列举）均正确 | 改「26 个注册 plugin（另有 util 辅助目录，合计 27 子目录）」；参考条目「等 27 个」→「等 26 个注册 plugin」。util 不是 plugin，勿计入 |
| F2 | S3 | 1.3 §1 recap 声明（L13） | 「gpu 7.2 §5 NUMA min 账（式 (1)）」 | gpu 7.2（`gpu/07-nvlink-nvswitch/02-node-topology-bandwidth.md` L86）min 瓶颈账是**式 (4)**；本章练习 2 校验锚正确写「recap gpu 7.2 式 (4)」。§1 的「式 (1)」与练习 2 不一致——式 (1) 实为**本章** §4 recap 式的章内编号 | §1 改「gpu 7.2 §5 NUMA min 账（gpu 7.2 式 (4)，本章式 (1) recap）」或「（本章式 (1)）」，消除 sibling 式号误植 |
| F3 | S3 | 2.4 §4 命题 5（strategy-proof 骨架，L125） | 「故 **t̂ 时刻**他人占 r 的量仍是 a_{j,r}，留给 i 的 r 仍只有 a_{i,r}」 | DRF PDF Appendix A.2 Thm 12 证明原文：「any user m using resource r has allocation a_{m,r} **at time t**. Therefore, **at time t**, there is only a_{i,r} amount of r left for user i」——论证时刻是真实需求首饱和时刻 **t**（< t̂），非 t̂。骨架已显式标「完整形式化见论文 Appendix A.2 Thm 12」（指针正确），关键时序矛盾保留 | 骨架「t̂ 时刻」→「t 时刻」（或「t̂ 之前他人分配不受 i 影响，故 t 时刻留给 i 的 r 仍为 a_{i,r}」）。属骨架级微瑕，非证明错误 |
| F4 | S3 | 2.4 §4 命题 3（envy-free，L117） | 证明中 r 先表「i 的主导资源」（其一），后复用为「冻结 i 的饱和资源」（其二） | DRF PDF Thm 11 证明逻辑正确（j 在 i 需求的每项资源严格更多 → s_j>s_i；冻结时序 t_j≤t_i → s_i≥s_j 矛盾），本章推理与论文一致；但主导资源与冻结资源未必同一，r 复用造成符号冲突（纯表述，不影响正确性） | 其一用 r_dom（主导资源）、其二用 r_freeze（冻结资源），或其一不命名 r 只述「j 的主导份额严格更高」。cosmetic |
| F5 | S3 | 2.1 练习 2(c)（L173） | 「推广到每 Pod 请求 g GPU：推导条件 Σ(k_i−1)·g ≥ C_cap」 | g=1 时充要（命题 1 已证）。g>1 时该条件**必要非充分**：死锁态要求 f=0，而每 Pod 占 g 卡 → 总占用为 g 的倍数，若 g∤C_cap 则 f=0 不可达。反例 C_cap=5、g=2、k=(2,2,2)：Σ(k_i−1)·g=6≥5 但 f 恒为奇数≥1，无死锁。校验锚只验 g=1 与 C=4/g=2（整除）未覆盖此情形 | 加一句充分性 caveat：「g>1 时还需 C_cap 可被 g 整除（或可精确填满）方充要；一般情形 Σ(k_i−1)·g≥C_cap 仅为必要条件」。或明确标注本推广为必要条件 |
| F6 | S3 | 1.2 §7 MIG 行 + 读表段（L188/192） | MIG single「SM 侧 0.08（占空比保持）」 | 章脊定义 u_GPU,i=0.08 为「活跃时占满**所分配算力**的时间占比」（slice-relative 占空比，显式教学假设）。该口径下 MIG 行 0.08 自洽（7 切片各活跃 8% → 物理 SM 忙碌 7×(1/7)×0.08=0.08），与 time-slicing 行（全卡上 10×0.08=0.8）一致。**非错误**；但固定占空比假设下 MIG replica 吞吐随切片缩至 1/7，§7 对比是利用率口径非吞吐口径，未点明 | 接受教学假设（已显式标注 + 8.1 实测指针）。可选补一句：「占空比口径下 MIG replica 吞吐 ∝ 切片算力（1/7），本表比的是 SM 利用率非吞吐；固定到达率负载在 MIG 切片上占空比会升至 0.56」。writer concern 2 据此 resolved |

> severity 判定沿 STYLE_GUIDE §10：S1=事实性致命（错误公式/虚构数值/张冠李戴引用）；S2=实质（约定冲突/推导断裂/协议缺口/局部事实错误）；S3=minor（措辞/格式/可选增补）。本轮 6 条均属表述微瑕/可选增补/练习侧注，无致命或实质问题。F1 计数差 1（util 误计）、F2 式号误植、F3/F4 证明骨架表述、F5 练习推广 caveat、F6 教学假设澄清——均不动核心论断与数值。

---

## 2. Verification Log — 强制重推导（独立 Python/数学，不凭 writer log）

脚本：`/tmp/t6-eval/scripts/rederive.py`（python3 -I，Fractions 精确算术 + 穷举 + 事件模拟）。

### 2.1 gang 死锁命题（2.1 §2）— PASS

| 项 | 独立计算 | 结论 |
| --- | --- | --- |
| 命题 1 充要条件 Σ(k_i−1)≥C_cap | 穷举 C∈[1,6]、m∈[1,3]、k_i∈[1,4] 共 **504** 实例，「存在满占且全不完整分配」⟺ 条件，逐实例一致 | **504/504 PASS** |
| 最小见证 C=2、k=(2,2) | a=[1,1]、f=0、Σ(k_i−1)=2≥2 | 死锁可达 ✓ |
| C=3、k=(2,2,2) | a=[1,1,1]、Σ=3≥3 | 死锁 ✓ |
| C=4、k=(3,3) | a=[2,2]、Σ=4≥4 | 死锁 ✓ |
| **A-S1-1 反例 C=3、k=(2,2)** | Σ(k_i−1)=2<3；work-conserving 模拟 a=[2,1]、f=0、一作业完成 | **无死锁 ✓（章未重犯旧错）** |
| 命题 2 gang 消除死锁 | 不变式 a_i∈{0,k_i}；C=2/k=(2,2)/t_job=5 事件模拟 → 完成时刻 {0:5, 1:10} | PASS（makespan 10、无死锁）✓ |
| 命题 3 饥饿见证 | C=4、大作业 k=4、k=1 小作业流、horizon=1000：恒 f≤3<4 | 大作业准入 **0** 次 ✓ |
| 式 (4) 碎片空闲 | C=3/k=2 → 1（33.3%）；C=20/k=16 → 4（20%） | PASS ✓ |
| 免死锁≠免饥饿 | 命题 2（消除死锁）与命题 3（饥饿存在）并存，逻辑闭合 | ✓ |

注：命题 2 假设「作业粒度 work-conserving（若 f≥k_i 则准入等待作业 i）」措辞略含全称歧义，但 §2 A1 已定义 work-conserving 为「不故意空转、选哪个自由」，命题 3「存在一个准入序列」明确选择自由，上下文一致，不构成逻辑矛盾（未列 finding）。

### 2.4 DRF 五性质（2.4 §2-5）— PASS（对照 DRF NSDI'11 PDF 逐字）

PDF：`https://www.usenix.org/legacy/event/nsdi11/tech/full_papers/Ghodsi.pdf`（634KB，14 页，pdftotext 提取）。

| 项 | 独立计算 | 结论 |
| --- | --- | --- |
| 9 CPU/18 GB 例（A⟨1,4⟩ B⟨3,1⟩） | progressive filling → A 3 任务⟨3,12⟩、B 2 任务⟨6,2⟩，s_A=s_B=**2/3**，CPU **9/9** 饱和、mem 14/18 | PASS ✓（并列任取，终态唯一） |
| LP 交叉验证式 (2) | y=2x/3；CPU 3x≤9 → x=3；mem 14x/3≤18 → x≤27/7≈3.86；CPU 先绑定 x=3/y=2 | PASS ✓ |
| 加权 DRF w_A=1/w_B=2 | y=4x/3；5x≤9 → x=1.8/y=2.4；s_A=0.4/s_B=0.8，比 0.5=w_A/w_B | PASS ✓ |
| asset fairness | 6x=7y、x+3y≤9 → x=2.52/y=2.16；B CPU 份额 0.72/mem 0.12 | PASS ✓ |
| CEEI | x+3y=9、4x+y=18 → x=45/11≈4.09/y=18/11≈1.64 | PASS ✓ |
| **sharing incentive（Thm 10）** | 首饱和资源 k、最大份额用户 t_{i,k}≥1/n_user、s_i≥t_{i,k}、同速率传播 | 证明闭合 ✓（与 PDF Thm 10 逐字一致） |
| **均衡（Thm 13，strictly positive demands）** | 同速率 + 首饱和即全停；零需求反例 B⟨3,0⟩ 内存饱和后继续涨 | 证明闭合 ✓（条件注正确，PDF Thm 13 需 strictly positive） |
| **envy-free（Thm 11）** | 嫉妒 → s_j>s_i + 冻结时序 t_j≤t_i → s_i≥s_j 矛盾 | 证明闭合 ✓（F4 仅 r 符号复用微瑕） |
| **Pareto（Thm 9）** | 反证 + Lemma 8（每用户≥1 饱和资源）+ 比例分配 A_j=α_j D_j | 证明闭合 ✓（章正确用「减 j 降 j 份额」，PDF 原文 i/j 笔误章已纠正） |
| **strategy-proof（Thm 12）** | 谎报须每项正需求资源更多 + 首饱和时序 t̂>t 矛盾 | 骨架闭合 ✓（F3 仅 t/t̂ 时刻微瑕；指针 Appendix A.2 Thm 12 正确） |
| **离散 GPU 桥（Thm 7，≤1 max-task）** | 8 GPU/12 GB、A⟨1,4⟩ B⟨1,1⟩：连续 A1.8/B4.8（dom 0.6 mem 绑定）；离散 A2/B4；dev A0.2/B0.8 **均≤1**（max-task GPU=1） | PASS ✓ |
| **resource monotonicity 不可能（Thm 6）+ 反例** | 内存 18→36：A 主导 max(1/9,4/36)=1/9、B 1/3；x=3y、6y≤9 → A4.5/**B1.5**（B 2→1.5 降） | PASS ✓（Thm 6 ⟨2,1⟩/⟨1,2⟩ 资源 2 ×4 论证与 PDF 逐字一致） |
| population monotonicity（Thm 14） | 严格正需求下成立，与 resource monotonicity 方向相反 | ✓ |
| **定理编号核对** | PDF Appendix A：Lemma 8 / Thm 9 Pareto / 10 sharing incentive / 11 envy-free / 12 strategy-proof / 13 均衡 / 14 population；§6.1.3 Thm 6 RM 不可能 / §6.2 Thm 7 离散 | **全部与章一致 ✓** |
| Table 2 对照 | asset 缺 sharing incentive/bottleneck/RM；CEEI 缺 strategy-proof/population；DRF 满足四必需 | 与 PDF Table 2 + Thm 1-5 一致 ✓ |

### 2.3 拓扑放置（2.3 §4-5）— PASS

| 项 | 独立计算 | 结论 |
| --- | --- | --- |
| ring 每边流量 | 2(n−1)/n·M = 2×7/8×1 = **1.75 GB**（n=8/M=1GB，recap training 4.1） | ✓ |
| 域内时间 | 1.75/370.8 = **4.7195 ms** ≈ 4.72（延迟项 2(n−1)α=0.028ms，带宽主导） | ✓ |
| 4+4 拆分 | 2 跨域边×1.75=3.5 GB；每边 1.75/50=**35 ms**（2 rail 并行墙上 35ms） | ✓ |
| 比值 | 35/4.72 = **7.416** ≈ 7.4× = 370.8/50（有效口径） | ✓ |
| 命题 2 跨域边≥k（收缩/弧计数） | 每域 m_i≥1 极大弧、每弧 1 出边 → Σm_i≥k；contiguous 达界；n=16/C=8 → k_min=2 | 证明闭合 ✓ |
| **swap 局部最优反例** | AABBAABB 跨域边 **4**，穷举所有单对 swap **无一降低**（best=4）；AAAABBBB=2（全局最优）；ABABABAB=8、swap(0,3)→**4** | PASS ✓（Python 穷举确认） |
| 全 4+4 放置穷举 | min 跨域边 = **2** = k | ✓ |
| 命题 1 满 packing 前提 + 三反例收窄 | 满 packing 不可行/作业>域/swap 局部最优三边界逐一可判定 | ✓（全称论断已收窄，未犯过宽） |
| 式 (1) 求和 vs 式 (2) max 并陈 | 两者都被「最小化跨域边数」驱动；ring 各边并行假设已注 | ✓（writer concern resolved） |

### 数值抽查（非【重】章，平台增量）— 全 PASS

| 章 | 项 | 独立计算 | 结论 |
| --- | --- | --- | --- |
| 1.1 | allocatable | A=8−2=6；floor(6/3)=2 余 0；fleet 4×8−2=30；CPU 96−1−1=94 | ✓ |
| 1.2 | advertise/守恒/争用/上界 | 8×10=80；8×7=56；mixed 8+8=16；TP k=4→25/k=10→10；u=0.08×10=0.8≤1；u=0.3×10=3.0→比 1/3；min(floor(1/0.08)=12, floor(80/8)=10)=**10**；floor(1/0.3)=3 | ✓ |
| 1.2 | 权衡账 | MIG mem 56/80=70%、搁浅 7×2+10=24GB=30%、节点 448/640=70% unused 192；MPS 80/4=20GB/25%/Σu=0.32；recap 132/7≈18.9、3350/8=418.75 | ✓ |
| 1.3 | NUMA/错配/域账 | min(64,40)=40、40/64=0.625、1/0.625−1=0.6；R_slow(0.25)=1.15/(0.5)=1.3/(0.2)=1.12/(0.4)=1.24；H2D 10GB 本地 0.15625s/跨 0.25s/差 93.75ms；f>1/3；72/8=9、ceil(128/72)=2、128/144=88.9%、ceil(72/8)=9 | ✓ |
| 1.4 | 启动/基数 | t_warm=0.2+20+0.05+0.3+0.5=**21.05s**、pull 95.0%、t_cold=60+2+21.05=**83.05s**；S=800×30=**24000**、rate@15s=1600、翻倍 48000/3200、@30s=800 | ✓ |
| 2.2 | cohort/抢占 | phase1 B=8+min(4,min(2,8))=**10**；phase2 Σ=10+6=16；无 lend B=12、A6→18>16 reclaim 2；strand k=8→7/8=87.5%、7×60=**420 GPU·s**；proportion 16×1/4=4/×3/4=12；realCap 16−4=12；官方 9+12=21/borrow1→10/lend1→10 | ✓ |

**重推导覆盖率**：强制清单 W1 子集（2.1 gang / 2.4 DRF 五性质 / 2.3 拓扑）100% 覆盖；数值抽查 1.1/1.2/1.3/1.4/2.2 全覆盖。全部独立 Python 重算，与章节逐数闭合，无 FAIL。

---

## 3. Verification Log — 事实核查（一手 WebFetch/curl/GitHub API）

| 项 | 来源（URL / file:line） | 原文/计算 | 结论 |
| --- | --- | --- | --- |
| DRA GA 1.34 / 锁 1.35 | kubernetes/kubernetes `pkg/features/kube_features.go`@release-1.37 L1579 | DynamicResourceAllocation: 1.26 Alpha / 1.32 Beta / **1.34 GA default true** / **1.35 GA LockToDefault** | ✓ 章「GA 1.34/锁 1.35」正确（概念页 banner「Stable since v1.35」是锁死口径，章已显式辨析） |
| DRA 四 kinds | kubernetes.io DRA 概念页 + API 参考 | ResourceClaim/DeviceClass/ResourceSlice/ResourceClaimTemplate（resource.k8s.io/v1） | ✓ |
| DRAExtendedResource GA 1.37 | kube_features.go | 1.34 Alpha / 1.36 Beta / **1.37 GA LockToDefault** | ✓ |
| CDI GA 1.31 | kubernetes.io device-plugins 概念页 | DevicePluginCDIDevices「alpha v1.28, beta v1.29, **GA v1.31**」逐字 | ✓ |
| device plugin 框架 Stable | 同上 | 「Stable since Kubernetes v1.26」 | ✓ |
| device-plugin v0.20.2 | GitHub release API | tag v0.20.2 published **2026-11-17** | ✓ |
| 分数请求拒绝阶段 | kubernetes `pkg/apis/core/validation/validation.go`@release-1.37 L77/8550 | `isNotIntegerErrorMsg="must be an integer"`；`IsIntegerResourceName && MilliValue()%1000!=0 → field.Invalid` | ✓ **API 校验层**拒（1500m 非法/3000m 合法），writer concern 3 resolved |
| unhealthy 逐字 | device-plugins 概念页 | 「Capacity count … will not change」「Pods … will continue be assigned to this device」「decrease the allocatable count」 | ✓ 1.1 命题 1 三引文逐字 |
| **ComputeDomain CR group** | dra-driver-nvidia-gpu `api/nvidia.com/resource/v1beta1/api.go`@v0.5.1 **L27** | `GroupName = "resource.nvidia.com"` / Version="v1beta1" | ✓ **resource.nvidia.com/v1beta1**（非 compute-domain.nvidia.com driver 名），writer flag 1 resolved |
| GPU Operator v26.7.3 双轨 | docs.nvidia.com gpu-operator dra-intro-install.html | 「A cluster can have either a GPUCluster or a ClusterPolicy resource, but not both」「GPUCluster is a cluster-scoped singleton and its name must be gpu-cluster」逐字；helm clusterPolicy.deployCR=false/gpuCluster.deployCR=true | ✓ |
| GPU Operator v26.7.3 tag | GitHub release API | published 2026-11-17 | ✓ |
| **Volcano plugins** | volcano `pkg/scheduler/plugins/factory.go`@v1.16.1 L52-86 + git tree | **26** RegisterPluginBuilder；27 子目录（含 util）；无 share | ✓ 核心正确；计数微瑕见 F1 |
| Volcano v1.16.1 tag | GitHub release API | published **2026-11-26** | ✓ |
| Volcano actions≠plugins | factory.go + spec 附录 | actions=enqueue/allocate/preempt/reclaim/backfill；plugins 含 gang/drf/proportion/capacity 等 | ✓（A-S2-1 纠正落地） |
| **原生 gang beta 默认关** | kube_features.go L1622 | GenericWorkload: 1.35 Alpha / **1.37 Beta default false** | ✓ 2.1「beta since v1.37 默认关」正确 |
| CompositePodGroup alpha 1.37 | kube_features.go L1429 | 1.37 Alpha default false | ✓ |
| TopologyAwareWorkloadScheduling alpha 1.36 | kube_features.go L2231 | 1.36 Alpha default false | ✓ |
| Kueue v0.20.8 tag | GitHub release API | published **2026-11-26** | ✓ |
| **Kueue TAS beta 非 GA** | kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/ | 「TopologyAwareScheduling is currently a **beta** feature and is enabled by default」+ v0.14 | ✓ |
| **lendingLimit 准入时上限** | kueue.sigs.k8s.io/docs/concepts/cluster_queue/ | 「lendingLimit is the maximum amount … allows other ClusterQueues … to borrow」；team-a 9/team-b 12/lend=1 → 「team-a-cq can admit … **9+1=10** CPUs」；未设→9+12；「Kueue will admit Workloads in team-b-cq before … team-a-cq … ensures the nominalQuota quota for team-b-cq is met」；stable since v0.17 | ✓ **准入时机制 + 排序/reclaim 保障 nominal，非状态不变式**，writer concern (b) resolved |
| Kueue Fair Sharing stable v0.7 + 无抢占环 | kueue docs fair_sharing/ + preemption/ | 「Proof that two workloads won't preempt each other」；「…cycle is needed for the Hierarchical case」；preemption 页「stable since Kueue **v0.7**」 | ✓ |
| DRF 出处/六作者/定理编号 | usenix.org Ghodsi.pdf（14 页） | Ghodsi/Zaharia/Hindman/Konwinski/Shenker/Stoica；NSDI 2011 无 arXiv；Thm 6/7/9-14 + Lemma 8 + Algorithm 1 逐字 | ✓ [B] 无 arXiv 标 USENIX 正确 |

---

## 4. Verification Log — recap 边界 + writer concerns + 规范

### recap 边界（越界即 S2）— 全合规

| 章 | recap 源 | 判定 |
| --- | --- | --- |
| 1.2 §2 | gpu 11.1 MIG 硬件切分（GI/CI/SM slice 1/7/memory slice 1/8/实例上界 7/空闲 1/8） | 只引结论 + 章号指针（gpu 11.1 命题 2 作已知），**未重推硬件切分** ✓（对照 gpu 11.1 L156/168 逐字忠实） |
| 1.3 §4 | gpu 7.2 NUMA min 账 | 写 min 式 + 代入 min(64,40)=40，显式「recap 不重推」「min 式本身不重推」，增量=式 (2) R_slow=1+0.6f ✓（gpu 7.2 min 为式 (4)，F2 仅式号误植） |
| 2.1 §1 | training 4.1 ring 消息量 2(n−1)/n·M | recap + d→n 翻译注，「不重推 ring 消息量与 α-β」✓（training 4.1 式 (2) 核实） |
| 2.3 §2 | gpu 10.1 收敛比/rail + gpu 7.2 NVLink 带宽 | recap 数值「不重推」，**收敛比用 r_sub 禁 ρ**（全章唯一 \rho 出现在「禁 ρ」声明）✓ |
| 2.4 | DRF 五性质 | **兄弟维未交付，cluster 增量重推**（spec §6.3 强制清单），合规 ✓ |
| 1.1 §2 | K8S 最小 recap | 190 CJK ≤300，概念回指不展开原理 ✓（spec §4.2 允许） |
| 1.4 §2 | 容器运行时栈 | GPU 注入增量（OCI hook/CDI），非 K8S 通用原理展开 ✓ |

无「重推已交付公式 / 展开硬件机制 / 展开 K8S 基本原理」越界。

### writer concerns 复核 — 5 项全 resolved

| concern | 来源 | 复核结论 |
| --- | --- | --- |
| 1.2 MIG SM 0.08 占空比教学假设 | task-2 #2 | 自洽（slice-relative 占空比，显式教学假设）；可选澄清吞吐 implication（F6） |
| 1.2 分数请求拒绝阶段 | task-2 #3 | validation.go:8550 确认 API 校验层「must be an integer」✓ |
| 2.2 lendingLimit 语义 | task-4 (b) | cluster_queue docs 确认准入时上限 + 排序/reclaim，非状态不变式 ✓ |
| 2.4 strategy-proof 骨架 | task-5 #1 | 骨架忠实，指针 Appendix A.2 Thm 12 正确；t/t̂ 微瑕（F3） |
| 2.3 式 (1) 求和 vs 式 (2) max | task-5 #2 | 两者都被最小化跨域边驱动，ring 并行假设已注 ✓ |
| 1.3 ComputeDomain CR group | task-3 flag 1 | api.go:27 resource.nvidia.com/v1beta1 正确（r1 误记已纠）✓ |

### 规范审查（rubric + R2）

- lint 独立复跑 8 章 **LINT OK ×8**；display 反转义九形 raw grep 零命中（writer 已查，lint check 7/8 覆盖）。
- CJK 独立计数：1.1=4422 / 1.2=5040 / 1.3=4400 / 1.4=3935 / 2.1=4019 / 2.2=3691 / 2.3=3772 / **2.4=5766**（【重】≥5500 ✓，余 ≥3500 ✓）。
- R2-1…12：节首问句/数值开场、章脊口径锁定、公式后数字实例、命题-证明骨架、路线句、定义配例+反例、口径注、术语判断句、关节词、提点/坑注、总结回指列——逐章抽查到位（writer 自查 + 本轮复核一致）。
- 习题分级：8 章均 [10]/[20]/[30]/[30] 非递减、≥1 入场券、≤1 [40]（无）、每计算/代码题校验锚、≥1 题证正文命题（2.4 练习 2 证 sharing incentive/练习 4 证 envy-free；2.1 练习 2 证命题 1 必要性/练习 3 证命题 3）。
- 符号纪律：n 专归 rank、n_GPU/n_node fleet、u_GPU 禁裸 u、q_quota 禁裸 q、C_cap 禁裸 C（2.1/2.2）、r_sub 禁 ρ（2.3）、s_i 章首局部声明（2.4）——全过。2.3 用裸 C 表域容量但**章首局部声明**且不与 inference 9.1 并发混场，合规。
- 去 AI 味：rubric A1/A2/A3 禁令词 + 历史叙事扫描零命中。
- references.md：drf 条目六作者/NSDI 2011/无 arXiv/[B]/定理编号正确；8 章引用 key 全已收录（236 行条目）。

---

## 5. 审查结论

- **S1=0 / S2=0 / S3=6**（F1-F6）。无致命事实/公式错误，无实质越界/约定冲突。
- 强制重推导（2.1 gang 死锁充要 + A-S1-1 反例 / 2.4 DRF 五性质 + 离散桥 + RM 反例 / 2.3 拓扑放置 + swap 反例 / 数值抽查）**全 PASS**，独立 Python 与论文 PDF 逐字闭合。
- recap 边界**全合规**；版本/GA 事实**全核实正确**；writer concerns **5 项全 resolved**。
- 6 条 S3 累计下一波（W2）复审统一清零（逐条判定修复/接受/驳回）；F1/F2/F5 建议修复（计数/式号/练习 caveat），F3/F4 证明骨架表述微瑕可修可接受，F6 教学假设接受 + 可选澄清。
- **放行 W1 P1+P2 进入图子循环 / commit gate**（文字审查无未关闭 S1/S2）。
