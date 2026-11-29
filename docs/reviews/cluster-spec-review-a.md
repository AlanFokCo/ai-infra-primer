# cluster Spec 四路对抗审查 — A 路（P1-P2 GPU 资源模型 / 批调度）

- 日期：2026-11-29
- 审查人：fresh adversarial spec evaluator（A 路，不继承写作上下文，未派 subagents，未 commit，未改 spec/他人文件）
- 对象：`docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 Part 1（1.1-1.4）+ Part 2（2.1-2.4）+ §4.1/§4.2/§4.3 相关行 + §6.3 A 子集（2.1 gang / 2.4 DRF / 2.3 拓扑放置数值）+ 附录 Builder-check 5 修复防传播审计
- 输入：STYLE_GUIDE.md、R2 style sheet（2026-11-20）、rubric（2026-11-15）、gpu 11.1/10.1/7.2、training 4.1/7.4/4.4/8.5、gpu 9.3/11.3、inference 8.5/9.1/9.3（本地逐句核对）；research 报告 `docs/research/cluster-design-r1-gpu-resource-stack.md`（存在，2026-11-29）；r2-scheduling-colocation **不存在**——P2 事实（Volcano/Kueue/DRF）由本审查自行一手核实
- 网络通道：WebFetch 全域被挡（domain verification 失败）→ 全部 curl fallback；GitHub API 403 限流 → releases/latest 302 Location + codeload tarball（device-plugin tarball 截断但 README 前置完整提取；CDI 82KB 完整 gzip -t 通过）；github.com HTML 间歇 000 → codeload 存在性探针；arXiv API https 200。下载物隔离 /tmp/cluster-a-review-dl/，未运行其中代码；grep 一律 /usr/bin/grep
- 结论：**S1 × 2，S2 × 2，S3 × 8**。重推导：2.1 gang 死锁构造 **FAIL**（见证违反资源守恒，须改构造）；2.4 DRF **PASS**（四性质重推闭合，须带条件）；2.3 拓扑放置 **PASS**（交换论证成立，命题须收窄条件）。Builder-check 5 修复：①③④⑤ 落地 ✓，② 有 1 处传播残留（§5 7.1 裸 $u$，S2-2）

---

## 1. Findings 表

| # | Sev | 位置 | 断言 | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| A-S1-1 | **S1** | §5 2.1 关键推导（L222）；§6.3 L478 同命题 | 「构造两作业各需 2 GPU、集群 3 GPU、逐 Pod 调度各占 1 → 互等死锁」**构造无效**：两作业各占 1 = 占用 2，集群 3 卡尚余 1 空闲，work-conserving 逐 Pod 调度必把空闲卡分给某一作业的第 2 个 Pod → 该作业凑齐 2 卡运行→完成→释放，无死锁。死锁要求「全部作业不完整（各占 ≤1）且空闲 = 0」，即占用 = C = 3，但 2 个不完整作业至多占 2 < 3——**见证自身违反资源守恒**（证明路线要求的守恒账恰好证伪该构造） | 独立重推导（§3.1）：占用 + 空闲 = C；死锁态占用 = Σ h_i = C 且 h_i ≤ k_i − 1 → J(k−1) ≥ C；J=2, k=2, C=3 给 2 ≥ 3 矛盾。Volcano gang 语义（volcano.sh/docs/Scheduler/Overview：gang plugin 检查 minavailable）不影响该计数 | 改见证为 **C=2、两作业各需 2 GPU**（各占 1、空闲 0），或 **C=3、三作业各需 2 GPU**（各占 1、空闲 0）；显式声明 work-conserving 调度 + 「作业不完整则不释放（集合通信挂起，recap training 4.1 §3.2 坑）」两假设；gang 消除证明用原子准入不变式（运行中作业恒持全量需求，部分分配不持久）；另注 gang 免死锁 ≠ 免饥饿（大作业排队归 backfill/队列）。§6.3 L478 未硬编码数值，随 §5 修正即可 |
| A-S1-2 | **S1** | §5 1.1 关键推导（L192） | 「节点可分配 GPU 账（**物理 − 系统预留 − unhealthy**）」的「系统预留」项对 GPU extended resource **不存在**：K8S Node Allocatable 预留机制只支持 CPU/memory/ephemeral-storage；device plugin 资源的 allocatable = 健康设备数（capacity 不因 unhealthy 变） | kubernetes.io reserve-compute-resources 逐字：「'CPU', 'memory' and 'ephemeral-storage' are supported as of now. The kubelet calculates 'Allocatable' by subtracting kubeReserved, systemReserved, and the eviction thresholds from the node's Capacity」；device-plugins 逐字：「Once a device is marked as unhealthy, the kubelet will decrease the allocatable count ... Capacity count for the resource will not change」（curl 200，2026-11-29，§5 log V-03/V-04） | 改为「allocatable GPU = plugin 通告的健康设备数（capacity − unhealthy）；kube/system-reserved 仅作用于 CPU/memory/ephemeral-storage，**GPU 无预留项**；『不参与调度的 GPU』走 plugin 配置/MIG 几何/time-slicing replicas 表达，不走 reserved」。沿 gpu-spec-review-a A-01（错误公式判 S1）先例定级；若 chapter 把「系统预留」定义成非 K8S 的主机占用口径则须另立声明，不得冒用 allocatable 语义 |
| A-S2-1 | **S2** | §5 2.1 内容（L221） | 「gang plugin（**allocate/backfill/preempt/reclaim/share**）」把 **actions 误作 plugins**，且「share」不是 Volcano action/plugin 名 | volcano.sh/docs/Scheduler/Overview 逐字：「It consists of a series of **actions and plugins**. Actions define the action that should be executed in every step. Plugins provide the action algorithm details」；Actions = **enqueue/allocate/preempt/reclaim/backfill**；Plugins = **gang/conformance/DRF/nodeorder/predicates/priority**（配置例另含 proportion/binpack）；无「share」（近似名：proportion/drf plugin、deviceshare plugin、shuffle action 均非「share」） | 改「Volcano scheduler = actions（enqueue/allocate/preempt/reclaim/backfill）× plugins（gang/drf/priority/predicates/proportion/nodeorder/binpack/conformance/network-topology-aware…）；gang plugin 按 PodGroup minMember（Job minAvailable）判 Ready，all-or-nothing」；2.4 可顺带锚 Volcano DRF plugin 作平台实现对照 |
| A-S2-2 | **S2** | §5 7.1 关键推导（L365） | 「reclaim 资源账（在线利用率 **$u$**→可超卖量 $(1-u)\times C\times$ 安全系数）」用**裸 $u$**，违反 §4.3「GPU 利用率用 $u_{\mathrm{GPU}}$，禁裸 $u$」——builder-check 修复②的**传播残留**（§4.3 已改、§5 7.1 行未同步） | spec L135/L143 禁裸 $u$ 硬规则 vs L365 裸 $u$；冲突源本地核实：inference 8.5 式 (7) $u$=quota 利用率（$u_{\max}=0.8$）、9.1 $u_P/u_D$=时价（L16/L226-232） | L365 改 $u_{\mathrm{GPU}}$（或章首声明的在线利用率符号）；§9 风险 7（L546）「$u$ GPU 利用率」描述行同步改 $u_{\mathrm{GPU}}$ 保持一致。W4 brief 须带修正后行 |
| A-S3-1 | S3 | §5 2.4 关键推导（L243） | DRF 性质列「dominant share 均衡/envy-free/Pareto/strategy-proof」漏 **sharing incentive**（论文四必需性质之首，s_i ≥ 1/n，性能隔离——多租户 quota 的直接卖点）；「均衡」是 Theorem 13，**须 strictly positive demands 条件**；离散/整数边界未提 | DRF NSDI'11 §3 四必需性质逐字（sharing incentive/strategy-proofness/envy-freeness/Pareto efficiency）；Appendix Thm 13「Given strictly positive demand vectors ... s_i = s_j」；Thm 7（离散场景偏差 ≤ 1 max-task）；§6.1.3 DRF **不满足 resource monotonicity**（与 sharing incentive+Pareto 不可能三角） | 性质列补 sharing incentive；均衡命题带条件；加「K8S 整数 GPU → 离散 DRF 偏差 ≤ 1 max-task（Thm 7）」平台桥接句 + resource monotonicity 失效边界注（防读者误推「加卡人人不减」） |
| A-S3-2 | S3 | §5 2.3 关键推导（L236） | 命题「**任意**跨域放置可通过域内交换降低跨机流量」全称过宽：须 ring 流量模型 + 环序自由 + 存在可容纳整作业域；满 packing/作业 > 域/2-swap 局部最优下可无严格改进交换 | 重推导（§3.3）：跨域环边数下界 = 占用域数 k（收缩论证），block 排列达界；作业 ≤ 域时域内放置 = 0 跨机（全局下界）；作业 > 域时最小 k ≥ 2 不可消 | 收窄为「作业 rank 数 ≤ 域容量时，域内放置达零跨机流量（全局最优），任意拆分放置可经归并交换严格改进；作业 > 域时最小跨域环边 = 占用域数 k，block 排列达界」；声明 ring 模型（all-to-all 等另账）与环序自由（NCCL 拓扑感知环 recap gpu 8.4/10.2） |
| A-S3-3 | S3 | §4.3 调度/配额行（L139） | 「优先级 $p_{\mathrm{prio}}$（区别于故障率 **$p$**...）」括注引裸 $p$，与同表 L136「作业故障率用 $p_{\mathrm{fail}}$、禁裸 $p$」措辞自相矛盾 | spec L136 vs L139 | 括注改「区别于故障率 $p_{\mathrm{fail}}$」 |
| A-S3-4 | S3 | §5 7.1（L365） | $(1-u)\times C$ 的 **$C$ 未在 §4.3 定义**；inference 9.1 章脊 $C$=并发（「并发用 $C$」），跨 seam 撞字母 | inference 9.1 L16 逐字；spec §4.3 无 $C$ 行 | $C$ 改 $C_{\mathrm{cap}}$ 或文字「在线容量」，§4.3 补声明（与 A-S2-2 同址修） |
| A-S3-5 | S3 | §5 1.4 内容（L212）/1.3 锚点（L207） | GPU Operator 大纲只列 device-plugin 轨组件，漏 **ClusterPolicy/GPUCluster 双轨互斥**（v26.7.3 DRA 轨已落地）；「NVIDIA dra-driver」repo 已迁名 **kubernetes-sigs/dra-driver-nvidia-gpu** | r1 §0.3/§0.4/§2.6（docs site + Operator docs 一致）；本审查 codeload 探针 kubernetes-sigs/dra-driver-nvidia-gpu 200；gpuop-mig.html helm 例 `--version=v26.7.3` 逐字 | 1.4 补「ClusterPolicy（device-plugin 轨）vs GPUCluster（DRA 轨）互斥、一集群一轨」+ 与 1.3 的 seam 句；refs 用新 repo 名（⟨verify⟩ 销项时落 r1 结论） |
| A-S3-6 | S3 | §5 8.2 关键推导（L395） | goodput 分解「$G=1-$ 故障损失 $-$ checkpoint 开销 $-$ straggler 损失 $-$ 重启」四项须**互斥定义**：training 7.4 式 (3) 故障损失 = (T/2+R)/MTBF **已含 R**，「故障损失」与「重启」并列易双计 R；straggler 损失是步长拉伸非停机 | training 7.4 式 (3) 本地核实（L136）；spec L395 | W4 brief 钉死：故障损失 = 丢失工作 (T/2)·λ_fail、重启 = R·λ_fail、checkpoint = δ/T、straggler = 步长拉伸占比，四项互斥 + 章首口径声明（8.2 已列混场章 ✓） |
| A-S3-7 | S3 | §4.1 [B] 子类（L98） | DRF 标 [B]「无官方代码」有 nuance：论文自述「We have implemented DRF in the Mesos cluster resource manager」——apache/mesos 含 DRF sorter（组件级官方实现）；「无 arXiv」核实正确 | drf.pdf Abstract 逐字；arXiv API ti:"Dominant Resource Fairness" 返回 5 条均后续衍生工作（Precomputed DRF / Meta-Types 等），无 Ghodsi 2011 原文 | 保留 [B] 但注「官方实现 = Mesos DRF sorter（组件级，非独立 repo）」，或按 §4.1 [A] 口径（paper+official code）重定级——controller 裁定；「无 arXiv」注保留 |
| A-S3-8 | S3 | §5 2.1 内容（L221） | 「K8S 默认调度器逐 Pod 局限」可加一句上游动向指针：K8S 已有 PodGroup/Workload API（TopologyAwareWorkloadScheduling alpha 1.36、DRAWorkloadResourceClaims beta 1.37 off）——gang 与 DRA 合流方向 | r1 §2.4（feature-gates 表 + 概念页，本审查 feature-gates 页 curl 200 交叉核 DRA 行） | 2.1 末加一句前瞻指针（不展开），防「局限」读成静态结论；素材 r1 已登记 |

**计数：S1 = 2，S2 = 2，S3 = 8。** S1/S2 须 W1 开工前修复（A-S1-1/A-S1-2/A-S2-1 改 §5 对应行 + W1 brief；A-S2-2 改 §5 7.1 + §9 风险 7，W4 brief 带修正行）。S3 累计下波清零。

---

## 2. 边界 / recap 忠实性 / Builder-check 防传播审计

### 2.1 recap 源章逐句本地核对（越界即 S2 纪律）

| recap 接口 | spec 断言 | 源章本地核对 | 判定 |
| --- | --- | --- | --- |
| gpu 11.1 → cluster 1.2 | 「GI/CI/SM slice/memory slice/L2 随 memory，不重推硬件切分」 | gpu 11.1 §6：memory slice 1/8（容量+带宽+MC+cache）、SM slice 1/7 roughly、L2 随 memory slice **方向**（H100 1g.20gb L2=1/8 例外坑注）、GI=memory QoS 边界/CI 共享 memory+engine、命题 2 实例上界 min(7,8)=7 | ✓ 忠实；1.2 增量 = MIG strategy/time-slicing/MPS **平台配置**（README/docs 核实 §5 V-08/V-09），隔离粒度对比表是平台轴非硬件重推 |
| gpu 11.1 指针 | §2 预盘点 L22/L261/L306 | L22「K8S device plugin、GPU 调度策略与多机集群编排归 cluster 维度」、L261 边界指针段、L306 总结行——逐行核实 | ✓ 行号准确 |
| gpu 10.1 → cluster 2.3 | 「ρ=收敛比，cluster 禁 ρ 用文字/r_sub；不重推收敛比」 | gpu 10.1 L11 符号声明「$\rho$ = 收敛比（oversubscription ratio）」+ 式 (1) ρ=k_down/k_up；L13「平台编排（K8S 调度/容器网络）归 cluster 维度」 | ✓ 冲突真实、禁令正确；2.3 大纲无 ρ 出现 |
| gpu 7.2 → cluster 1.3 | 「NUMA min 账 recap 不重推」 | gpu 7.2 §5 式 (4) BW_H2D=min(BW_PCIe, BW_inter-socket)，教学假设 min(64,40)=40 GB/s=62.5%；§7 450/50=9×、节点 3600 vs 出口 400 GB/s | ✓ 存在且 1.3 增量=分配策略（Topology Manager/DRA 属性），不重推 |
| training 4.1/5.x → cluster 2.1 | 「all-or-nothing 需求 recap」 | training 4.1 §1 同步 DP（同一参数版本/同一时刻同一平均梯度）、§2.1 all-reduce 语义（每 rank 都拿到归约结果）、§3.2 坑（缺席参数 → 桶永不就绪 → all-reduce **挂起**）——all-or-nothing 语义可由 recap 推出；TP/PP/EP/CP 归 5.x（spec 引「4.1/5.x」✓）；training 4.1 用 $d$，§4.3 d→n 翻译注 ✓ | ✓ 忠实；2.1 增量=gang 机制，不重推 ring 账 |
| training 7.4 → cluster 3.3/8.2（⑤/①相关） | 式 (2)-(4)/14N/§4 staging 两段 δ/练习 3 规模律/§6 闭环 | 本地逐句：式 (2) MTBF≈54×86400/466≈2.8 h、式 (3) C(T)=δ/T+(T/2+R)/MTBF、式 (4) T*=√(2δ·MTBF)、§4 D2H 阻塞段+后台写盘（2.8 s 下界藏后台）、练习 3（L176）M_1/d + 16384→131072 八倍 + (c) 故障构成随 d 线性讨论、§6 L129-131 检测→定位→隔离→恢复每环进 R、L156 elastic 一句 | ✓ 全部存在且 spec 引句忠实 |
| inference 9.3 §4/§5、training 8.5 §4/练习 2(c)（⑤） | 「2r<s 判据/staleness 阈值/broadcast 下界/sync-cost÷k 已交付，recap-only」 | inference 9.3 L97-103 命题 1（W_co−W_dis=n(s−2r)，2r<s）+ L146 max_off_policy_threshold 默认 8 版本；training 8.5 L81-89 式 (2) 同步带宽下界 + L209 练习 2(c)「同步成本÷k、staleness 随 k 涨」 | ✓ 行级 recap 边界成立，§6.3 L485 落地 |
| 越界扫描（P1/P2 全 8 章大纲） | 重推硬件机制/已交付公式/展开 K8S 基本原理 = S2 | 1.1 K8S 最小 recap ≤300 字 ✓；1.2 超卖账是平台吞吐上界非硬件切分；1.3 NUMA recap 声明 ✓；2.3 收敛比不重推 ✓；2.4 DRF 兄弟维 grep 空（training/inference/gpu/models 全空）→ 真增量 ✓；无章展开 Pod/CRD/controller 原理 | ✓ 无越界 |

### 2.2 Builder-check 5 修复防传播审计

| # | 修复 | §4.3/§5/§6.3 落地核对 | 源章核实 | 判定 |
| --- | --- | --- | --- | --- |
| ① | 8.2 recap training 7.4 练习 3（关系不重推），增量=min-exponential 形式证明+相关故障 | §4.2 L110 ✓、§5 8.2 L394-395 ✓（「关系已交付，不重推」「练习 3 给关系未给证明，本章补形式证明」）、§6.3 L483 ✓；符号 M_1/n_GPU/λ_fail 与 §4.3 一致 ✓ | 练习 3 L176 给关系无证明 ✓、(c) 故障构成 ✓；min Exp 数学：P(min>t)=e^{−nλt} → Exp(nλ)，MTBF=1/(nλ)=M_1/n ✓ | ✓ 落地（A-S3-6 分解项互斥注另记） |
| ② | u_GPU 禁裸 u / 收敛比禁 ρ / G vs 𝒢 / p_fail | §4.3 L135-136/L143 全落地 ✓；§5 2.3 无 ρ ✓、8.2 用 G/λ_fail ✓；**§5 7.1 L365 裸 $u$ 残留 ✗（A-S2-2）**；§4.3 L139 括注裸 $p$ 措辞（A-S3-3） | inference 8.5 式 (7) u_max=0.8 ✓、9.1 u_P/u_D（L226-232）+ 𝒢=λ/(n_P+n_D) req/s/GPU（L129）✓、gpu 11.3 命题 3 p=per-flit/E[K]=1/(1−p)（L191-197）✓、gpu 10.1 ρ（L11）✓ | ✓ 落地**除 7.1 一行** |
| ③ | straggler→training 7.4 §6 + gpu 9.3 §7；MFU→training 4.4 §5 | §4.2 L111 ✓（「straggler 不在 7.3（grep 空）」）、§5 3.4 L272 ✓、§5 8.1 L387 ✓ | training 7.3 grep straggler **空** ✓；training 7.4 §6 L129-131 ✓；gpu 9.3 §7 L194 max 语义 straggler 账（37.5→75 ms）✓；training 4.4 §5 L100-108 MFU 定义 ✓ | ✓ 落地 |
| ④ | 依赖图 17 边 | mermaid 实数 **17**（本审查 grep -c --> = 17）✓；§5 L186「17 边」✓；§8 L531「17 边」✓ | — | ✓ 落地 |
| ⑤ | 4.2/4.3/3.3 行级 recap-only | §6.3 L485 逐行枚举 ✓（broadcast 下界/sync-cost÷k/staleness 阈值/staging 两段 δ/写盘下界/2r<s 判据全标 recap 不重推） | 源章行级存在性见 §2.1 表 | ✓ 落地 |

---

## 3. 数学独立重推导（§6.3 A 子集）

### 3.1 2.1 gang 死锁构造命题 — **FAIL（构造无效，命题本身真）**

**模型**：集群 C 张 GPU；J 个作业，作业 i 需 k_i 张（每 Pod 1 卡，minMember=k_i）；作业不完整则集合通信挂起、不释放（recap training 4.1 §3.2）；逐 Pod 调度 work-conserving（有空闲卡且有待调度 Pod 必分配）。

**死锁态定义**：所有作业不完整（h_i ≤ k_i−1）且空闲 = 0（无 Pod 可被分配）且无作业能完成释放。

**资源守恒**：Σ h_i + free = C。死锁要求 free = 0 → Σ h_i = C；又不完整 → Σ h_i ≤ Σ(k_i−1)。故死锁存在的必要条件：**Σ(k_i−1) ≥ C**。

**spec 见证代入**：J=2, k_1=k_2=2, C=3 → Σ(k_i−1) = 2 < 3，必要条件不成立。「各占 1」态占用 2、空闲 1：第 3 卡必被分配给某作业第 2 Pod → 该作业 h=2=k 运行 → 完成释放 2 卡 → 另一作业凑齐。**无死锁，见证违反守恒（1 卡无归属）**。spec 要求的「证明（构造见证 + 资源守恒）」中守恒账恰好证伪见证——S1 成立。

**修正见证（两选一）**：
- C=2、两作业各需 2：J1.p1→GPU1、J2.p1→GPU2，free=0，两作业各持 1 互等第 2 卡，永不释放 → 死锁。守恒 1+1+0=2 ✓。
- C=3、三作业各需 2：各持 1，free=0 → 死锁。守恒 1+1+1+0=3 ✓。

**gang 消除证明（原子准入不变式）**：gang 调度器仅当 minMember 个 Pod 可**同时**分配才准入作业（Volcano gang plugin：job Ready 当且仅当队列资源可满足 minavailable，否则 Pipelined 不绑定）。不变式：任意时刻运行中作业持全量 k_i，部分分配不跨调度周期持久。于是状态 = 完整运行作业集 + 排队作业集；运行作业有限时长完成释放（无 hold-and-wait 环）；排队作业在 Σk_i ≤ C 且有限时长下终获准入。死锁四必要条件中的「持有并等待」被原子准入破坏 → 该类死锁消除。**边界注**：gang 免死锁 ≠ 免饥饿（大作业可被小作业流无限推迟，归 backfill/队列权重）；「gang 等待时间账（排队 vs 死锁消除）」须区分这两者。

### 3.2 2.4 DRF 公平性性质 — **PASS（四性质重推闭合，条件须声明）**

**定义核对**：s_i = max_r (a_ir/c_r) ✓ 与论文 Algorithm 1「s_i = max_j {u_ij/r_j}」逐字同构（a=分配、c=容量）。DRF = 主导份额上的 max-min（progressive filling：恒增最小 s_i 者的分配，按需求向量 D_i 比例，A_i(t)=α_i(t)·D_i）。

**数值例重推（论文 §4.1 同构）**：C=(9 CPU, 18 GB)，D_A=(1,4)、D_B=(3,1)。设 A 跑 x 任务、B 跑 y 任务：均衡 4x/18 = 3y/9 → y = 2x/3；CPU x+3y = 3x ≤ 9 → x ≤ 3；内存 4x+y = 14x/3 ≤ 18 → x ≤ 27/7 ≈ 3.857。CPU 先绑：x=3, y=2。A=(3,12)、B=(6,2)；s_A = 12/18 = 2/3、s_B = 6/9 = 2/3 ✓ 均衡；CPU 9/9 饱和、内存 14/18。envy 核验：u_A(B)=(min(6/1, 2/4))=0.5 < 3 ✓；u_B(A)=min(3/3, 12/1)=1 < 2 ✓。

**引理（饱和）**：终止时每用户至少一个资源饱和（需求无界假设下；否则「需求已满足」替代）。证：若 i 所用资源皆不饱和，progressive filling 可继续增 i，矛盾终止。✓

**Pareto efficient（Thm 9）重推**：比例分配 A_i=α_i D_i ⇒ 无松弛——减 i 任一资源即减 α_i 即减 s_i（效用）。增 i 的效用须增其所有需求资源，含饱和资源 r；r 无空闲，取 r 必减某 j 的 r → 减 α_j → 减 j 效用。故无人可帕累托改进。✓（关键步：Leontief 比例分配使「任一资源都是瓶颈」，饱和资源取走必伤人。）

**Envy-free（Thm 11）重推**：设 i  envy j。Leontief 下 u_i(A_j) > u_i(A_i) ⇔ A_jr > A_ir 对 i 所有需求资源 r ⇒ s_j > s_i，且 j 用了 i 的全部资源（各更多）。设 t_k = k 因饱和冻结时刻：j 的资源集 ⊇ i 的且消耗更多 ⇒ j 不晚于 i 冻结（t_j ≤ t_i）。冻结前所有活跃用户主导份额相等（progressive filling 均衡），故 s_i(t_j) = s_j(t_j) = s_j(final)；t_j 后 i 份额只增 ⇒ s_i(final) ≥ s_j(final)，与 s_j > s_i 矛盾。✓

**Strategy-proof（Thm 12）重推**：设 i 谎报 d̂_i 获更高效用 ⇒ â_i,k > a_i,k 对所有真实需求 k（特别地 r = 真实瓶颈资源，â_i,r > a_i,r）。i 须仍需求 r（d̂_i,r>0）。主导份额增速 γ 对所有活跃用户相同：真实 s_i=γt（t=r 饱和时刻），谎报 ŝ_i ≥ â_i,r/c_r > s_i ⇒ 冻结时刻 t' > t。**首次分歧耦合**：设 τ ≤ t 为谎报 run 中他用户首次提前冻结时刻，资源 q 饱和；τ 前他用户分配两 run 逐点相同（归纳：活跃用户份额=γτ'，需求向量不变），q 消耗差仅来自 i ⇒ â_i,q(τ) > a_i,q(τ) ⇒ d̂_i,q>0 ⇒ i 也用 q ⇒ i 在 τ 同冻 ⇒ t'=τ ≤ t，矛盾。故 t 前他用户分配不变、无资源提前饱和。t 时刻 i 的 r 份额：â_i,r(t) = γt·d̂_i,r/max_k(d̂_i,k/c_k) ≤ γt·c_r = a_i,r(t)（max 定义）。t 后他用户 r 消耗只增 ⇒ â_i,r(final) ≤ c_r − Σ_{m≠i} a_m,r(t) = a_i,r(final)，矛盾。✓ 论文数值反例可作练习锚：10 用户、用户 1 需求 (1,0) 余 (0,1)：真实得资源 1 全量；谎报 (1,1) 只得各 1/10——**多报反伤**。

**均衡（Thm 13）条件**：strictly positive demands ⇒ 首个饱和资源人人使用 ⇒ 人人同冻 ⇒ s_i=s_j。**零需求/需求有限时均衡不成立**（spec 证明路线「均衡条件」须落此条件）。**Sharing incentive（Thm 10）**：首饱和资源 k 上最大份额者 t_i,k ≥ 1/n，s_i ≥ t_i,k ⇒ 人人 s_i ≥ 1/n ⇒ 不劣于独占 1/n 分区（性能隔离）。**离散桥（Thm 7）**：逐机贪心（最低主导份额优先）整数分配与连续 DRF 偏差 ≤ 1 max-task——K8S 整数 GPU 的平台桥接句。**Resource monotonicity 不满足**（§6.1.3 不可能三角：sharing incentive+Pareto+resource monotonicity 不可兼得）——边界注防误推。

**判定**：spec 所列四性质全部为真 DRF 性质、公式正确、证明路线（定义→均衡条件→逐性质构造/反证）可行 → **PASS**。A-S3-1 补 sharing incentive/条件/离散边界。

### 3.3 2.3 拓扑放置通信代价 — **PASS（交换论证成立，命题须收窄）**

**流量模型（recap training 4.1 式 (2)，不重推）**：n rank ring all-reduce，消息 M 字节，每 rank 发送 2(n−1)/n·M；环上**每条有向边**承载同量（每步每 rank 在其出边发 M/n，共 2(n−1) 步）。

**跨域计数引理**：GPU 按域划分（NVLink 域 = 8 卡机箱 / 72 卡 NVL72，recap gpu 7.1/11.1）；跨域环边 = 两端异域。把每域收缩为超点，环诱导一条访问全部 k 个占用域的闭走线；每个占用域至少 1 条出跨域边 ⇒ **跨域边数 ≥ k**；按域分块排列（域内连续、域间顺序访问）恰达 k。k=1（作业 ≤ 域容量且域内放置）⇒ **0 跨机流量（全局下界）**。

**交换论证**：作业 J 拆分于多域、某域 D 有 ≥|J| 可归并空位（或与他作业可互换归并）⇒ 移 J 的外部 rank 入 D ⇒ k 减 ⇒ 跨机流量严格减（每消一域减 ≥ 2(n−1)/n·M 字节）。双作业互换版：J、J' 各拆于 D1/D2 且均 ≤ 域容量 ⇒ 互换归并后两者跨域边同消。**条件**：ring 模型 + 环序自由（NCCL 拓扑感知环 recap gpu 8.4/10.2）+ 可归并容量存在；满 packing 且作业 > 域时最小 k ≥ 2 不可消、2-swap 可陷局部最优 ⇒ spec「任意」全称须收窄（A-S3-2）。

**数值重算（全部 recap gpu 7.2/10.1，增量=放置目标函数）**：n=8、M=1 GB：每边 2×7/8×1 = 1.75 GB。域内放置：0 跨机，带宽项 1.75/370.8 ≈ **4.72 ms**（recap gpu 7.2 §3 式 (2)(3)，有效 370.8 GB/s）。4+4 拆两机箱、block 环：2 跨域边 × 1.75 = **3.5 GB** 下 fabric；跨域边经 NIC 50 GB/s（recap gpu 7.2 §7）→ 1.75/50 = **35 ms** 主导环完成 ⇒ 相对域内 **7.4×**（有效口径 370.8/50；raw 口径 450/50=9× recap）。放置目标函数：min Σ_作业 Σ_环边 cost(域(u),域(v))，域内 0、跨域 β_fabric×字节，rail 对齐约束（recap gpu 10.1 §4：同号 rail 1 跳、跨 rail 经 PXN 域内搬运）。收敛比一律文字/r_sub（gpu 10.1 ρ 禁例 ✓）。**PASS**。

---

## 4. Verification log（强制）

访问日期统一 2026-11-29。WebFetch 被挡 → curl；状态码均实测。引句为提取原文（去标签后逐字）。

| # | 抽查项 | 来源 URL / 本地文件 | 原文引句 / 核对内容 | 结论 |
| --- | --- | --- | --- | --- |
| V-01 | device plugin 框架 GA | https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/（200） | 「Feature state: Stable since Kubernetes v1.26」；rpc ListAndWatch(Empty) returns (stream ListAndWatchResponse)；Allocate called during container creation | ✓ spec 1.1 框架流程成立 |
| V-02 | unhealthy → allocatable | 同 V-01 | 「Once a device is marked as unhealthy, the kubelet will decrease the allocatable count ... Capacity count for the resource will not change」 | ✓ allocatable=健康数；A-S1-2 证据 |
| V-03 | 预留机制作用域 | https://kubernetes.io/docs/tasks/administer-cluster/reserve-compute-resources/（200） | 「'CPU', 'memory' and 'ephemeral-storage' are supported as of now. The kubelet calculates 'Allocatable' by subtracting kubeReserved, systemReserved, and the eviction thresholds from the node's Capacity」 | ✓ GPU 无预留项 → A-S1-2 |
| V-04 | extended resources 整数/不可超卖 | https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/（200） | 「The API server restricts quantities of extended resources to whole numbers ... invalid quantities are 0.5 and 1500m」；「Extended resources cannot be overcommitted, so request and limit must be equal」 | ✓ spec 1.1 整数约束成立 |
| V-05 | CDI GA（K8S 侧） | V-01 页 | 「DevicePluginCDIDevices ... added as an alpha feature in Kubernetes v1.28, graduated to beta in v1.29 and to GA in v1.31」 | ✓ ⟨verify CDI GA⟩ 销项：GA 1.31 |
| V-06 | CDI spec 版本 | codeload cncf-tags/container-device-interface v1.1.2 tarball（82327 B，gzip -t OK）SPEC.md | 「This is CDI **spec** version **1.1.0**」+ spec/API 版本分离规则 | ✓ r1 spec 1.1.0/repo v1.1.2 区分正确 |
| V-07 | DRA GA 版本 | https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/（200，778 KB） | 「DynamicResourceAllocation false Alpha 1.30 1.31 / false Beta 1.32 1.33 / **true Stable 1.34** 1.34 / true Stable 1.35 –」 | ✓ GA=1.34、1.35 锁死（r1 矩阵逐行吻合） |
| V-08 | DRA 概念页 banner 措辞差 | https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/（200，新路径） | 「Feature state: Stable since Kubernetes v1.35 ... first available in the v1.30 release」；API nav 含 DeviceClass/ResourceClaim/ResourceClaimTemplate/ResourceSlice | ✓ r1 §5-1 措辞差属实；章节表述「v1.34 GA（gate 表）/v1.35 锁死（banner）」双引；四 kinds ✓ |
| V-09 | Topology Manager | https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/（200） | 「Stable since Kubernetes v1.27」；policies none/best-effort/restricted/single-numa-node；不满足→「Terminated state with a pod admission failure ... scheduler will not attempt to reschedule」 | ✓ spec 1.3 成立（r1 §2.4 吻合） |
| V-10 | device-plugin 版本 | github.com/NVIDIA/k8s-device-plugin/releases/latest 302 → Location: releases/tag/**v0.20.2** | release tag v0.20.2 | ✓ r1 版本锚吻合 |
| V-11 | MIG strategy | codeload NVIDIA/k8s-device-plugin v0.20.2 tarball（4.2 MB 截断，README 前置完整提取 46282 B） | 「MIG_STRATEGY: [none \| single \| mixed] (default 'none')」 | ✓ spec 1.2 三策略成立 |
| V-12 | time-slicing/MPS 互斥与隔离 | 同 V-11 README + https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html（200） | README：「Time-slicing and MPS are mutually exclusive」「MPS does space partitioning and allows memory and [compute limits]」「As of v0.15.0 ... MPS support is considered experimental」「not supported on devices with MIG enabled」；docs：「Unlike MIG, there is no memory or fault-isolation between replicas」 | ✓ spec 1.2「replicas 超卖、无硬隔离」「MPS 内存/算力隔离边界」忠实 |
| V-13 | GPU Operator 组件/版本 | https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html（200）+ gpu-operator-mig.html（200） | overview 许可表：GPU Driver/Container Toolkit/Kubernetes Device Plugin/MIG Manager/Validator/DCGM/DCGM Exporter...；正文「automatic node labeling using GFD, DCGM based monitoring」；mig 页 helm「--version=v26.7.3」、strategy none/single/mixed 语义、mig-parted ConfigMap | ✓ spec 1.4 组件清单成立；双轨漏项见 A-S3-5（r1 §2.6 详） |
| V-14 | dra-driver 迁名 | r1 §0.3（301 链）+ 本审查 codeload 探针 kubernetes-sigs/dra-driver-nvidia-gpu tar.gz main → **200** | repo 存在（新名） | ✓ A-S3-5 refs 用新名 |
| V-15 | Volcano 版本 | github.com/volcano-sh/volcano/releases/latest 302 → Location: releases/tag/**v1.16.1** | release tag v1.16.1（docs 版本列至 v1.16.0，v1.16.0 页标「no longer actively maintained」→ Latest 更新） | ✓ ⟨verify version⟩ 销项：v1.16.1 |
| V-16 | Volcano actions vs plugins | https://volcano.sh/docs/Scheduler/Overview（200） | 「It consists of a series of actions and plugins. Actions define the action that should be executed in every step. Plugins provide the action algorithm details」；Actions: enqueue/allocate/preempt/reclaim/backfill；Plugins: gang/conformance/DRF/nodeorder/predicates/priority；gang plugin「run minavailable pods」 | ✓ → A-S2-1（spec 误标）；PodGroup minMember 语义 ✓ |
| V-17 | Volcano 架构 | https://volcano.sh/docs/Home/Architecture（200） | 「Volcano consists of scheduler / controllermanager / admission / vcctl」；PodGroup CM | ✓ spec「controller/scheduler/webhook」≈ 官方三件（admission=webhook），可接受 |
| V-18 | Volcano network-topology-aware | https://volcano.sh/docs/KeyFeatures/NetworkTopologyAware（200） | HyperNode CRD 树形拓扑；networkTopology hard/soft；config 例 actions「enqueue, allocate, backfill」+ plugins gang/proportion/binpack | ✓ spec 2.3 plugin 存在 |
| V-19 | Kueue 版本 | github.com/kubernetes-sigs/kueue/releases/latest 302 → **v0.20.8**；releases.atom 200（v0.21.0-rc.3 pre-release） | 当前 stable v0.20.8 | ✓ ⟨verify version⟩ 销项 |
| V-20 | Kueue TAS GA? | https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/（200） | 「**Feature state beta since Kueue v0.14**」「TopologyAwareScheduling is currently a beta feature and is enabled by default」；拓扑层级「racks and blocks ... multiple nodes within a rack」 | ✓ ⟨verify GA⟩ 销项：**beta（v0.14 起）非 GA**；block/rack/host 层级 ✓；spec 章节须写 beta 状态 + 核实日期 |
| V-21 | Kueue CQ/cohort/borrowing/lending | https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/（200） | 「borrowingLimit is the maximum amount of quota that this ClusterQueue is allowed to borrow from the unused nominal quota of other ClusterQueues in the same cohort」；lendingLimit 对偶定义；「LendingLimit ... Feature state stable since Kueue v0.17」；API 例 kueue.x-k8s.io/**v1beta2**、cohortName | ✓ spec 2.2 语义成立；Cohort 现独立 CRD（nav 含 Cohort 页）留 research pass 落细节 |
| V-22 | Kueue Fair Sharing / LWS 集成 | V-20/V-21 页 nav + 正文 | nav 含「Fair Sharing」「Cohort」「LeaderWorkerSet」「HAMi vGPU」；CQ 正文「Fair Sharing rules across the multiple ClusterQueues」 | ✓ spec 2.4「Kueue 公平调度 docs」锚存在；LWS/HAMi 生态间接证实 |
| V-23 | lws repo 存在 | codeload.github.com/kubernetes-sigs/lws/tar.gz/refs/heads/main（range 探针）→ **200** | repo 存在 | ✓ ⟨verify lws⟩ 存在性销项（拓扑约束细节留 W1 research） |
| V-24 | DRF 出处 | https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types（200） | BibTeX：author={Ali Ghodsi and Matei Zaharia and Benjamin Hindman and Andy Konwinski and Scott Shenker and Ion Stoica}，booktitle={8th USENIX Symposium on Networked Systems Design and Implementation (NSDI 11)}，year={2011}，Boston, MA | ✓ spec [B] 出处逐字正确 |
| V-25 | DRF 无 arXiv | https://export.arxiv.org/api/query?search_query=ti:"Dominant Resource Fairness"（200） | 返回 5 条：Precomputed DRF / DRF with Meta-Types / Autonomous DRF for Blockchain / note on dynamic DRF / Tight Worst-Case Completion-Time Bounds——均衍生工作，无 Ghodsi 2011 原文 | ✓「无 arXiv」注正确 |
| V-26 | DRF 性质/证明 | https://www.usenix.org/events/nsdi11/tech/full_papers/Ghodsi.pdf（200，634 KB，pdftotext 942 行） | §3 四必需性质逐字；Algorithm 1 s_i=max{u_ij/r_j}；§4.1 9 CPU/18 GB 例 x+3y≤9、4x+y≤18、2x/9=y/3；Appendix Lemma 8/Thm 9-14 证明全文；Thm 7 离散 ≤1 max-task；§6.1.3 resource monotonicity 不满足；Abstract「implemented DRF in the Mesos cluster resource manager」 | ✓ §3.2 重推闭合；A-S3-1/A-S3-7 证据 |
| V-27 | gpu 11.1 recap/指针 | 本地 gpu/11-system-integration/01-server-forms-mig.md | L22/L261/L306 指针逐行 ✓；§6 切片几何/命题 2/Table 3（MPS 无错误隔离）✓ | ✓ §2.1 表 |
| V-28 | gpu 10.1 ρ/指针 | 本地 gpu/10-fabric-and-scale-communication/01-fabric-architecture-topology.md | L11「$\rho$ = 收敛比（oversubscription ratio）」式 (1)；L13 cluster 指针；§4 rail/式 (6)(7) 400 GB/s；§6 9× | ✓ 禁 ρ 规则有据 |
| V-29 | gpu 7.2 NUMA min/9× | 本地 gpu/07-nvlink-nvswitch/02-node-topology-bandwidth.md | §5 式 (4) min(64,40)=40=62.5%；§3 式 (2) 370.8 GB/s/式 (3) 4.72 ms；§7 450/50=9×、3600 vs 400 | ✓ 1.3 recap 源 + 2.3 数值锚 |
| V-30 | training 4.1 all-or-nothing | 本地 training/04-data-parallelism/01-dp-and-ddp.md | §1 同步 DP；§2.1 集合语义；§3.2 坑「all-reduce 挂起」；式 (2) 2(d−1)/d·M；L73 硬件指针已收窄 gpu | ✓ 2.1 recap 源 |
| V-31 | training 7.4 式 (2)-(4)/练习 3/§4/§6 | 本地 training/07-pretraining/04-checkpointing-and-resumption.md | L126 式 (2) 2.8 h；L136 式 (3)；L142 式 (4)；L88-105 staging 两段+2.8 s 下界；L176 练习 3 M_1/d/131072/(c)；L129-131 闭环进 R；L156 elastic | ✓ builder-check ①⑤ 源 |
| V-32 | straggler/MFU 源章号 | 本地 training 7.3（grep straggler 空）/training 4.4 L100 §5 MFU/gpu 9.3 L194 §7 max 账 | grep 空 ✓；MFU=6N·tokens/P_peak ✓；37.5→75 ms ✓ | ✓ builder-check ③ 源 |
| V-33 | 符号冲突源 | 本地 inference 8.5 L119 式 (7) u_max=0.8；inference 9.1 L16/L129/L226-232 u_P/u_D/𝒢/C=并发；gpu 11.3 L191-197 命题 3 E[K]=1/(1−p) | 逐字核对 | ✓ builder-check ② 源；A-S2-2/A-S3-4 证据 |
| V-34 | 行级 recap 源（⑤） | 本地 inference 9.3 L97-103 命题 1 2r<s/L146 阈值 8；training 8.5 L81-89 式 (2) 下界/L209 练习 2(c) ÷k | 逐字核对 | ✓ §6.3 L485 落地有据 |
| V-35 | 依赖图 17 边 | 本地 spec L166-184 mermaid | grep -c "-->" = **17**；§5 L186/§8 L531 均 17 | ✓ builder-check ④ |
| V-36 | DRF 兄弟维未交付 | 本地 training/inference/gpu/models 全 *.md | grep -ri "dominant resource fairness\|DRF" → **空** | ✓ 2.4 真增量 |

**覆盖率**：§5 P1 全 4 章 + P2 全 4 章逐行审查（内容/关键推导/锚点/Sources/代码 scope）；§4.1/§4.2/§4.3 P1-P2 相关行全核；§6.3 A 子集（2.1/2.4/2.3）独立重推导 3/3；Builder-check 5 修复审计 5/5；recap 源章本地核对 12 份文件；一手 web 来源 16 个 URL（全 200/302 实测）+ 3 个 codeload 探针。**r1 覆盖而本审查未独立重 fetch 的项**（DRA 子 gate 矩阵细节、GPUCluster 双轨组件明细、IMEX/ComputeDomain 全链、DCGM field-ID 表、NPD 负结果、Topology Manager policy options 版本）：以 r1 报告逐字证据为据，本审查对 r1 的 6 项关键断言（DRA GA 措辞差/CDI GA/device-plugin 版本/MIG 策略/Operator 版本/repo 迁名）独立交叉核实全部吻合，r1 可信度 established；上列细节项留 W1 research pass 按 r1 锚点复核，不构成本路未审查缺口（P1 章节写作时须按 §6.1 重新核版本）。

---

## 5. 修复清单（交 controller / W1 brief）

1. **A-S1-1**：§5 2.1 见证改 C=2 两作业（或 C=3 三作业）+ 两假设声明 + gang 原子准入不变式证明路线；W1 brief 带修正构造与守恒账。
2. **A-S1-2**：§5 1.1 关键推导改「allocatable = 健康通告设备数；GPU 无 reserved 项」；W1 brief 引 V-02/V-03 逐字。
3. **A-S2-1**：§5 2.1 改 actions×plugins 两层表述（V-16 逐字）；删「share」。
4. **A-S2-2**：§5 7.1 L365 裸 u → u_GPU（+ C → C_cap/文字，A-S3-4）；§9 风险 7 同步；W4 brief 带修正行。
5. S3 八条累计：W1 开工前顺带修 A-S3-1/2/3/5/8（P1-P2 相关），A-S3-4/6/7 随 W4/refs 定级裁定。
6. ⟨verify⟩ 销项（本路已核，供附录填充）：CDI GA 1.31 / CDI spec 1.1.0（repo v1.1.2）/ DRA GA 1.34（banner 1.35 锁死，双引）/ resource.k8s.io/v1 四 kinds / device-plugin v0.20.2 / GPU Operator v26.7.3 / dra-driver → kubernetes-sigs/dra-driver-nvidia-gpu / Topology Manager stable 1.27 / Volcano v1.16.1（actions≠plugins）/ Kueue v0.20.8、TAS **beta since v0.14 非 GA**、lendingLimit stable v0.17、CQ API v1beta2 / lws repo 存在 / DRF NSDI'11 六作者逐字、无 arXiv、官方实现 Mesos sorter 组件级。

—— A 路审查完毕。未改 spec / 未改他人文件 / 未 commit / 未派 subagents。唯一产出：本文件。
