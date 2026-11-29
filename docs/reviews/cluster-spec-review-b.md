# cluster Spec 四路对抗审查 — B 路（P3-P4 训练编排 / Ray RL）

- 日期：2026-11-29
- 审查者：fresh adversarial spec evaluator（B 路，不继承写作上下文，未派 subagents，未 commit，未改 spec/他人文件）
- 对象：`docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 Part 3（3.1-3.4）+ Part 4（4.1-4.4）+ §4.2 recap 映射（B 相关行）+ §6.3 B 子集 + builder-check 5 修复防传播
- 输入：STYLE_GUIDE.md、R2 style sheet（2026-11-20）、rubric（2026-11-15）、training 7.3/7.4/8.5/4.4/4.2、inference 9.3/9.1/8.5/2.4、gpu 11.3/9.3/10.1（本地逐句）；r3/r4 research 报告**不存在**（docs/research/ 仅 r1），全部事实核查自行一手完成
- 方法：本地 recap 源逐句核对 + 一手网络核实（arXiv abs/HTML、GitHub releases/tag/blob、codeload tarball、官方 docs）+ Python 独立重算（§6.3 B 子集）

## 0. 总判定

**S1 = 0，S2 = 4，S3 = 8。数学重推导（§6.3 B 子集）：3.3 PASS / 4.3 PASS（recap 忠实性全过）。seam 判定：B 路核心 seam 设计正确、recap 指针全部忠实，但 builder-check fix 5 传播不完整（§6.3 L480 与 L485 就 3.3「δ 分解」双重地位冲突，S2），§5 4.2/4.3 推导目标措辞未与 §6.3 行级边界同步（S3）。**

| 堆 | 数 | 条目 |
| --- | --- | --- |
| S1 | 0 | —（无虚构 repo/数值/错误公式；NPD org 错属既有项目路径误写，按 gpu-spec-review-a A-07 先例判 S2，若流入已发布章即 S1 死链） |
| S2 | 4 | B-S2-1（PyTorchJob successPolicy 不存在）、B-S2-2（NPD org 404）、B-S2-3（nvidia-resiliency-ext「just-in-time」无据）、B-S2-4（§6.3 3.3 δ 分解 recap/重推双重地位，fix 5 传播缺口） |
| S3 | 8 | B-S3-1…B-S3-8（见 §1） |

## 1. Findings 表

| # | severity | 位置 | 断言 | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| B-S2-1 | **S2** | §5 3.1 内容行 L251 | 「PyTorchJob v1 CRD：Master/Worker replicas、restartPolicy、runPolicy、**successPolicy**」——successPolicy **不在 PyTorchJob v1 API**。PyTorchJobSpec = RunPolicy + ElasticPolicy + PyTorchReplicaSpecs + NprocPerNode；SuccessPolicy 是 **TFJob** 字段（tensorflow_types.go），JobSet 另有 SuccessPolicy | training-operator v1.9.0 codeload tarball `pkg/apis/kubeflow.org/v1/pytorch_types.go` L74-96（Spec 全字段）+ `tensorflow_types.go` L76-98（SuccessPolicy/AllWorkers 仅 TFJob）；v1.9.4 同文件 github blob 页 grep `SuccessPolicy` = 0 命中（2026-11-29 核实）。restartPolicy（Always/OnFailure/Never/ExitCode，common_types.go L179-188）、runPolicy ✓ 存在 | 从 PyTorchJob 枚举删 successPolicy，或改注「successPolicy 为 TFJob/JobSet 字段，PyTorchJob v1 无」。W2 brief 不得把 successPolicy 写进 PyTorchJob yaml/正文 |
| B-S2-2 | **S2** | §5 3.4 锚点行 L274 | 锚点「**kubernetes-sigs**/node-problem-detector」——该路径 404，NPD 规范 repo 在 **kubernetes/** org | `github.com/kubernetes-sigs/node-problem-detector` HEAD/GET 均 404；`github.com/kubernetes/node-problem-detector` 200，latest release **v1.37.0**（tags 页 2026-10-13，v1.38.0-alpha.1 在列）；repo 描述「various problem detectors running on the Kubernetes nodes」 | 锚点改 `kubernetes/node-problem-detector`（教学参照，v1.37.0 锚）。§4.1 教学参照清单无 org 不受影响。若此路径流入章/refs 即 S1 死链，spec 阶段必修 |
| B-S2-3 | **S2** | §5 3.3 内容行 L265 | 「NVIDIA nvidia-resiliency-ext **just-in-time**/async save」——「just-in-time」不是该 repo 的特性名，全 docs 无此词 | repo（v0.7.1）README 特性四族：**Local Checkpointing**（含 Replication）/ **Async Checkpointing** / **Fault Tolerance** / **Straggler Detection**；docs index/local/async/fault_tolerance 页 + `searchindex.js` 全文 grep `just.in.time` 零命中（nvidia.github.io/nvidia-resiliency-ext，2026-11-29） | 改「nvidia-resiliency-ext local checkpointing（replication）/ async checkpointing ⟨verify 接口名⟩」；straggler detection 可联动 3.4 平台动作。「just-in-time」若有所指须另给一手出处，否则删 |
| B-S2-4 | **S2** | §6.3 L480 vs L485（fix 5 传播缺口，flag ⑤） | L480 强制重推导清单把「异步 staging **δ 分解**」列为 3.3 新推导内容；L485 又标「3.3 staging 两段 δ/写盘下界 **recap** training 7.4 §4，抽查限并发 I/O 争用与存储路径编排」。同一术语「δ 分解」在重推侧与 recap 侧双重出现，无行级消歧——fresh writer 读 L480 会把已交付的两段 δ0/δ1 分解当新推导重做（越界 S2） | training 7.4 §4 L88-107 已交付两段结构（D2H staging 阻塞段 + 后台 upload，双 future）；§6 表已给 δ=2.8/0.3 两档；**练习 2(a)** L174 已交付 δ0+δ1 分解与「只有 δ0 进最优间隔」；写盘下界 2.8 s 在 §2 L57（§4 L105 回引）。spec §4.2 L110 边界正确（「§4 staging 两段 δ 不重推，增量=存储路径带宽+并发 I/O 争用」），L480 与之不一致 | L480 改行级枚举：「3.3 checkpoint 存储带宽账（**新**=存储路径逐跳带宽分解 D2H/NIC/存储 + 并发 I/O 争用 + checkpoint 频率-存储容量耦合；**recap-only**=两段 δ0/δ1（7.4 §4+练习 2(a)）、写盘下界（§2）、T*（式 4），均不重推）」。W2 brief 逐行枚举（fix 5 自身承诺） |
| B-S3-1 | S3 | §5 4.2 L289 / 4.3 L296 关键推导行；§4.2 L112 | 推导目标措辞与已交付账重叠：4.3「weight sync 广播集群**带宽账**（模型大小×同步频率×拓扑）」= 8.5 §4 式 (2) + 练习 2(b)(c)（每轮下界/占比/÷k）已交付；「异步 **staleness-吞吐权衡账**」= 练习 2(c) + inference 9.3 §5 已交付；4.2「colocate vs 分离集群**资源账**（GPU 复用率 vs 权重广播开销）」= inference 9.3 §4 命题 1 + **training 8.5 练习 4**（共卡/分卡每轮时间构成+判据框架，[40] 题已交付）重叠。各行有「recap…增量=…」护卫且 §6.3 L485 边界正确，但 §5 措辞未同步；§4.2 L112 recap 源枚举漏 8.5 练习 4 | training 8.5 L209 练习 2(c)「同步成本÷k、staleness 随 k 涨」逐字；L213 练习 4「共卡 vs 分卡的判定…给出两模式优劣的判据」逐字；inference 9.3 L97-103 命题 1（2r<s）；spec §6.3 L485 已正确限「NCCL group 构建/rendezvous/失败恢复/version backpressure」 | §5 4.3 推导目标改「weight sync **编排**账（group 构建/rendezvous/失败恢复/多副本广播拓扑/版本 backpressure；带宽下界与 ÷k recap）」；4.2 改「colocate vs 分离的**集群放置**账（跨节点放置/Ray placement group/KubeRay 部署形态；每轮时间判据 recap 9.3 命题 1 + 8.5 练习 4）」；§4.2 L112 补「练习 4 共卡/分卡判据框架」recap 源 |
| B-S3-2 | S3 | §4.3 符号表 L136 / 消歧 L143；§4.2 L123 | (a) G=goodput（时间占比）未处理与 **training G=GRPO 组大小**的碰撞——cluster 4.2/4.4 必 recap 该 G（8.5 §2「每 prompt 采 G 条」、inference 9.3 式 (6) n_prompt·G·L̄_out，4.4 experience 带宽账的产出速率项含 G）。builder-check issue 2 修了 G vs 𝒢，漏 G vs G。(b) §4.2 L123  blanket「training d（DP 度）→n」未给 fleet 例外：练习 3 的 d=集群卡数=fleet 规模，应译 n_GPU（§6.3 L483 已正确写 M_1/n_GPU，通用翻译注与之潜在不一致） | training 8.5 L48「GRPO 每个 prompt 采 G 条」；inference 9.3 L20「G = GRPO 组大小（training 约定）」、L185 式 (6) 符号行；spec §4.3「n 专归 rank、fleet 用 n_GPU、禁裸 n 表 fleet」 | §4.3 加行「training G（GRPO 组大小）→ P4 recap 保留 G 章首声明（goodput G 仅 P8 出现）或译 G_grp；4.2/4.4 若混场入章首声明列」；L123 翻译注补「练习 3 的 d=fleet 卡数 → n_GPU（非 rank n）」。沿 gpu-spec-review-b B-3 先例（符号表 vs 大纲缺口），因 §6.3  operative 行已正确、无硬规则冲突，判 S3 |
| B-S3-3 | S3 | §5 3.2 内容行 L258 | 「training 7.4 elastic 一句 + **torch elastic 机制 recap**（rendezvous c10d/etcd、elastic agent、scale 事件…）」——7.4 只有**一句**（L156：torch.distributed.elastic/torchrun rendezvous 支持增删 worker），无 c10d/etcd/agent 机制细节；rendezvous 机制是本章**新机制内容**（pytorch docs 一手），不是 recap。措辞会误导 writer/evaluator 的 recap 忠实性核对 | training 7.4 L156 逐字（全句仅一行）；PyTorch 2.15 docs elastic/rendezvous：c10d backend（C10dRendezvousBackend，无第三方依赖）+ **Etcd Rendezvous (Legacy)**（DynamicRendezvousHandler supersedes EtcdRendezvous）；elastic/run：Elastic Agent + max_restarts；training-operator v1.9.0 RDZVBackend enum = c10d/etcd/etcd-v2 | 改「recap 7.4 elastic 一句；torch elastic rendezvous/agent 机制为本章新内容（pytorch.org docs [C] 一手）」。版本注：etcd 在 PyTorch 2.15 docs 标 Legacy；K8S elasticPolicy rdzvBackend 枚举 c10d/etcd/etcd-v2 |
| B-S3-4 | S3 | §5 4.2 内容行 L288 | 「verl ResourcePool + **RayPlacementGroup** 集群放置」——verl v0.9.1 无 RayPlacementGroup 类；实际类族 = **RayResourcePool / SubRayResourcePool / ResourcePoolManager / RayClassWithInitArgs / RayWorkerGroup**，placement group 经 **ray.util.placement_group**（Ray API）创建 | github blob `verl-project/verl/blob/v0.9.1/verl/single_controller/ray/base.py`（2026-11-29）：class 枚举逐字；`from ray.util.placement_group import PlacementGroup, placement_group`；`placement_group(bundles=bundles, strategy=strategy, ...)`；grep RayPlacementGroup 零命中 | 改「verl RayResourcePool/ResourcePoolManager + ray.util.placement_group 集群放置（verl/single_controller/ray/base.py，v0.9.1 锚）」，代码 scope 配置级/编排接口级不变 |
| B-S3-5 | S3 | §5 4.3 L295；§4.1 L97 + 4.3 锚点 L297 | (a)「AReaL **interruptible rollout**」——论文逐字术语是「**Interruptible Generation**」（「conceptually similar to partial rollout」）。(b) repo org 漂移：**inclusionAI/AReaL → areal-project/AReaL**（latest v2.1.1），spec 两处锚点路径需更新 | arXiv 2505.24298 HTML § Interruptible Generation 逐字（含 1.5B/7B 吞吐 +12%/+17%）；abstract 逐字（fully async、staleness-enhanced PPO、2.77×）；github.com/inclusionAI/AReaL → areal-project/AReaL 重定向，releases v2.1.1 Latest | 术语改「interruptible generation（论文口径，概念同 partial rollout）」；锚点改 areal-project/AReaL（inclusionAI 旧路径重定向可达，refs 注漂移） |
| B-S3-6 | S3 | §5 3.1 内容行 L251 | 「JobSet（…**failurePolicy/restartPolicy**、exclusive placement、replicated jobs）」——JobSet v0.13.1 **无顶层 restartPolicy 字段**；重启语义 = failurePolicy.**maxRestarts** + **restartStrategy** ∈ {Recreate, BlockingRecreate, **InPlaceRestart**}；StartupPolicy 已 deprecated → **DependsOn**；另有 successPolicy/coordinator/scheduling（per-ReplicatedJob gang） | jobset v0.13.1 codeload tarball `api/jobset/v1alpha2/jobset_types.go` L141-164（SuccessPolicy/FailurePolicy/StartupPolicy deprecated/Coordinator）、L525-571（FailurePolicy 结构与三策略逐字）、L44-46（exclusive placement）、L387-395（DependsOn） | 措辞改「failurePolicy（maxRestarts/restartStrategy：Recreate/BlockingRecreate/InPlaceRestart）、exclusive placement、replicated jobs、DependsOn」；关键推导行「JobSet failure policy 传播」可补 InPlaceRestart 与 gang 交互（v0.13.1 scheduling 字段） |
| B-S3-7 | S3 | §5 4.1 关键推导行 L282 | 「PACK 同节点/SPREAD 跨节点」——**PACK 是软策略**（best-effort 单节点，装不下溢到其他节点），**STRICT_PACK** 才是硬同节点（不满足则创建失败）；SPREAD/STRICT_SPREAD 同理软/硬。内容行已列 STRICT_PACK，推导行措辞不紧 | Ray 2.60.1 docs placement-group 逐字：「PACK … soft policy. If the bundles cannot be packed into a single node, they are spread to other nodes」「STRICT_PACK … fail to create placement groups if placement requirements cannot be satisfied」「PACK All provided bundles are packed onto a single node on a best-effort basis」 | 推导行改「STRICT_PACK 硬同节点 / PACK 软同节点（可溢出）/ SPREAD 软跨节点 / STRICT_SPREAD 硬跨节点 → K8S 调度映射（软策略不保证 gang 语义，与 2.1 联动）」 |
| B-S3-8 | S3 | 附录待核实清单 + §5 3.1/3.3/4.1 锚点 + §4.1 | 版本/org 漂移与 ⟨verify⟩ 销项登记（研究 pass 须写入附录 + refs，部分需改 spec 锚点文本）：① **ray-project/kuberay → kuberay-project/kuberay**（4.1 L283 锚点需改），latest **v1.8.0**，CRD 族 RayCluster/RayJob/RayService + **RayCronJob**（新增）；② kubeflow/training-operator **repo 并入 kubeflow/trainer**（重定向），v1 源在 v2.0.0 移除（#2389），**v1 线仍维护 v1.9.4（2026-08-18）/ v2 线 v2.4.0（2026-11-04）**，v2 API group trainer.kubeflow.org（TrainJob/TrainingRuntime/ClusterTrainingRuntime），**v2 不含 PyTorchJob v1**——3.1 双行设计正确但须双版本锚；③ GCS FT = **Redis（稳定）+ embedded RocksDB（alpha）** 双选项（4.1 L281「Redis/外部存储」注双选项 + Ray 版本）；④ **ByteCheckpoint [A/B] → [A]** 销项（arXiv **2407.20143** + ByteDance-Seed/ByteCheckpoint 均存在，§4.1 禁混合档）；⑤ NPD v1.x 版本制 v1.37.0；⑥ verl latest release **v0.9.1**（main 超前，兄弟维锚 main HEAD 7b6c9cc0e19d）；⑦ Ray docs 2.60.1 | github releases 重定向 + tags 页 + trainer CHANGELOG-2.0/2.4 + README 逐字；kuberay v1.8.0 tree `ray-operator/apis/ray/v1`（raycluster/rayjob/rayservice/raycronjob_types.go）；docs.ray.io gcs-ft 页「Redis for a Persistent Fault Tolerant GCS」+「GCS fault tolerance with embedded RocksDB (alpha)」；arXiv 2407.20143 abs + repo og:description | 附录填充上述销项；4.1 锚点 org 改 kuberay-project；3.3 锚点 [A/B]→[A]；3.1 内容行注「PyTorchJob v1 = training-operator v1.9.x 遗留线（repo 已并入 trainer）；Trainer v2 不含 v1 CRD」 |

## 2. 数学独立重推导（§6.3 B 子集）

纪律：已交付行只 recap 忠实性核对（不重推）；平台增量独立推导。全部数值 Python 3 独立重算（2026-11-29）。

### 2.1 Recap 忠实性核对（不重推）

| recap 项 | 源 | 核对 | 结论 |
| --- | --- | --- | --- |
| MTBF 式 (2) | training 7.4 L126 | 54×86400/466 = **10012 s = 2.78 h**（spec/章 ≈1.0e4 s/2.8 h） | ✓ |
| T* 式 (4) + §6 表 | training 7.4 L142/149-152 | δ=2.8→√(2·2.8·1e4)=**236.6 s**（章 237）、浪费 √(2δ/MTBF)=**2.37%**（章 2.4%）；δ=0.3→**77.5 s**（章 77）、**0.77%**（章 0.8%） | ✓（T* 不重推，只代入核对） |
| 14N 字节账 + 写盘下界 | training 7.4 L48/53/57 | 14×405e9=**5.67 TB**；/16384=**0.346 GB**/卡（章 0.35）；5.67TB/2TB/s=**2.83 s**（章 2.8）；step=6ND/(16384×400T)=**5.93 s**（章 5.9），写/step=0.47≈半个 step | ✓ |
| 两段 staging δ / 写盘下界 | training 7.4 §4 L88-107 + 练习 2(a) L174 | 两段结构（D2H 阻塞 + 后台 upload）+ δ0/δ1「只有 δ0 进最优间隔」**已交付**——spec L485 recap-only 判定正确，L480 措辞冲突见 B-S2-4 | ✓（边界 finding 见 §1） |
| 练习 3 规模律 | training 7.4 L176 | 「作业级 MTBF≈M_1/d」**给关系未给证明**逐字确认；(c)「哪些随 d 线性」逐字确认；校验「(b) 缩到八分之一」：M_1=10012×16384=**1.64e8 s≈5.20 年**；d=131072→MTBF=**1250 s**（恰 1/8）、T*(0.3)=**27.39 s**=77.46/√8 ✓ | ✓（8.2 增量命题前提成立） |
| broadcast 下界 式 (2) | training 8.5 L84-92 | 7B：1.4e10/600e9=**0.0233 s**、/25e9=**0.56 s**；70B：1.4e11/600e9=**0.2333 s**、/25e9=**5.6 s**——四格与章表同行同值 | ✓ |
| sync-cost÷k | training 8.5 练习 2(c) L209 | 「同步成本÷k、staleness 随 k 涨」逐字在练习；k=4、70B@25GB/s→1.4 s/iter 摊销成立 | ✓ |
| staleness 阈值 | inference 9.3 §5 L146 | max_off_policy_threshold **默认 8 版本**、strategy **drop/wait** 逐字；training 8.5 §5 只有 IS 校正数学**无阈值数字**——spec 把阈值归 9.3 §5 正确 | ✓ |
| colocate 判据 2r<s | inference 9.3 §4 命题 1 L97-103 | 平衡情形 T_r=T_t、m=n：W_co−W_dis=n(s−2r)；n=64/T=300/s=20/r=5.6→W_co=**39680**、W_dis=**39116.8**、差 **563.2 GPU·s（1.42%）**；2r=11.2<20 ✓；r=15→2r=30>20 colocate 反超 ✓ | ✓ |
| straggler max 账 | gpu 9.3 §7 L194 | 16 rank 单 rail 环、M=1GB：每 rank 1.875GB、健康 37.5 ms、一条 rail 减半→max=**75 ms 翻倍**——spec 3.4 源章号（7.4 §6 + gpu 9.3 §7）正确 | ✓ |
| 中断统计 | training 7.3 §2.4 + **herd 论文 HTML 一手** | 466/47/419、~78% 硬件、GPU 58.7%、SDC 6 次、3 次人工、>90% 有效时间——arxiv.org/html/2407.21783 §3.3.4 逐字命中（本次直接对论文核实，非仅转引） | ✓ |

### 2.2 3.3 checkpoint 存储带宽账 — 平台增量独立推导：**PASS**

新推导对象（spec 增量声明「存储路径带宽 + 并发 I/O 争用」）独立重建：

1. **存储路径逐跳 δ 分解**（新）：每卡分片 B_shard=14N/n_GPU。staging 暴露段 δ_D2H = B_shard/BW_D2H：405B/16384 卡 B_shard=0.346 GB，按 training 4.2 §5.1 口径 PCIe 10-12 GB/s → **28.8-34.6 ms**；按 Gen5 有效 ~50 GB/s → **6.9 ms**。δ_exposed = δ_D2H + δ_sync/meta；7.4 的 0.3 s 是含同步开销的保守书估计，逐跳分解与其相容（0.3 s ≫ 纯 D2H，差额归同步/元数据，平台章可分解）。后台段 upload 不占 GPU：节点 8 卡聚合 2.77 GB，pinned host buffer ≥ 2.77 GB/节点（容量约束，新）。
2. **并发 I/O 争用**（新）：J 作业并发存档，存储可持续带宽 BW_store 共享 → 写窗口 W = Σ_j 14N_j / BW_store。herd 口径全 fleet 同写：5.67 TB/2 TB/s = **2.83 s**——7.4 的「2.8 s 下界」恰是全网并发争用账，平台章将其一般化为 J 作业 fair-share（比例共享下各作业 upload 时间同为 W）。
3. **异步管线可持续性 + 频率-容量耦合**（新）：藏住后台需 W ≤ T（存档间隔），否则 staging buffer 累积 → 需 ≥⌈W/T⌉ 倍缓冲或 backpressure 阻塞下次 async_save；平均存储需求 Σ_j 14N_j/T_j ≤ BW_store。代入：T*=77.5 s → 需求 **73 GB/s**；T*=236.6 s → **24 GB/s**；δ=29 ms 平台实例化 T*=√(2·0.0288·1e4)=**24.0 s** → **231 GB/s**——均 ≪ 2 TB/s，且 W=2.83 s ≤ T 全成立。**结论：δ 压低 → T* 缩短 → 频率升 → 存储带宽需求升，平台须联立 T*（recap 式 4）与存储容量约束**——这是 7.4 单作业账没有的集群增量，推导闭合、数值可行。
4. 对象存储 vs 并行文件系统写盘对比：下界同为 bytes/聚合 BW，可达带宽差（对象存储靠并发 multipart 饱和、并行 FS 条带化；3FS CRAQ write-all 写延迟沿链累积 recap inference 2.4 §7）——大纲方向成立，数值留 W2 引披露。

**PASS**：增量可独立推导、与 recap 源无冲突、数值自洽。边界条件：两段 δ0/δ1 与 T* 本身 recap-only（B-S2-4 措辞须修）。

### 2.3 4.3 weight sync 编排量 — 独立推导：**PASS**

1. **NCCL group 构建/rendezvous 时间**（新）：t_group = t_id 交换（ncclUniqueId 经 Ray RPC/OOB，ms 级）+ t_bootstrap（TCP ring 连接信息 allgather，O(n)·α_tcp）+ t_transport（IB QP 建连，随 peer 数）+ 首次集合 lazy init。跨 Ray actor 的 train+rollout 混合组（n+m ranks）构建是秒级起（规模相关），**每轮复用组、失败才重建**——构建成本进失败恢复路径而非稳态同步路径。8.5/9.3 均未交付此账（8.5 只有单路径带宽下界），增量成立。
2. **失败恢复**（新）：rollout worker 中途死亡 → NCCL communicator 异步错误/超时 → 整组失效。t_recover = t_detect + t_actor_restart + t_engine_init + t_group_rebuild + t_resync(2N_a/B)。检测下界可引 gpu 9.3 §6 式 (9)：NCCL_IB_TIMEOUT=20 → **4.295 s**/次、RETRY_CNT=7 最坏 **30.1 s**（本次重算 ✓）；Ray actor liveness 心跳另计。与 training 7.4 的 R（重启+重载+重建连接）同构但对象是 rollout 侧——增量成立。
3. **多副本广播拓扑编排**（新）：train rank0 平铺串行发 R 副本 → 源上行 R·2N_a/BW_up（R=4/16、70B@25GB/s → **22.4/89.6 s**）；NCCL tree/ring 混合组流水 → 每接收方 ~2N_a/BW=**5.6 s** 不随 R 线性；或 shard 并行（n 训练 rank 各播自己分片）。**每接收方下界 2N_a/B 仍 recap 式 (2) 不破**，新账是「谁发、组怎么建、源上行是否 R× 瓶颈」的拓扑选择——与 8.5 单路径账正交，增量成立。
4. **version backpressure**（新）：稳态 f_r = b·f_t（rollout 轨迹产率 = batch×版本推进率）；staleness 预算 Δ=8 版本（recap 9.3 §5）→ 在途缓冲上限 Q=Δ·b；f_r 超前 → 缓冲满 → 准入阻塞（backpressure）或 drop（浪费 rollout 算力份额）。确定性速率/缓冲账，不重推 M/M/1（inference 1.3 排队账 recap 边界守住）；Little 定律版本域应用如需引则 recap inference 1.3。增量成立。

**PASS**：四类编排量均可独立推导、与 recap 源正交、数值自洽。broadcast 下界/÷k/staleness 阈值 recap-only 判定正确（§2.1）。

### 2.4 8.2 flagship 增量核验（flag ①）

min-of-independent-exponentials：X_i~Exp(λ) 独立 → P(min X_i > t)=Π e^{-λt}=e^{-nλt} → min~Exp(nλ)，E[min]=1/(nλ)=M_1/n。Python 核验：n=16384、M_1=1.64e8 s → 1/(nλ)=**10012 s** = M_1/n ✓。练习 3 确给关系未给证明（逐字），8.2「补形式证明 + 相关故障/fault domain（练习 3(c) 深化）+ goodput 分解」增量定位**准确**；gpu 11.3 的 goodput=BW(1-p) 是链路带宽口径（L189-197），与 8.2 时间占比 G 不同义，spec §4.3 p_fail 隔离规则正确。

## 3. 设计/边界审查（B 路核心 seam）

### 3.1 recap 源逐句本地核对结论

| seam | 核对结论 |
| --- | --- |
| training 8.5 §4 resharding 数学 / §6 veRL 模块走读 / §5 staleness | ✓ 全部在源章逐字定位（式 (2)(3)/Table 2/§6 文件地图/§5 两来源+截断 IS）；spec「不重做模块走读」「resharding 不重推」边界正确；4.2 代码 scope「集群架构级」声明到位 |
| training 7.4 §4 staging / §6 straggler 闭环 / 练习 3 | ✓ §4 两段+双 future；§6 L129-131 检测→定位→隔离→恢复闭环「每一环时延进 R」逐字；练习 3 规模律+校验逐字 |
| training 7.3 中断统计/SDC（**无 straggler/MFU**） | ✓ grep straggler/MFU 零命中；统计在 §2.4（本次另对 herd 论文 HTML 一手核实） |
| inference 9.3 §4 命题 1（2r<s）/ §5 staleness / sleep-wake | ✓ 命题 1+式 (4)+563.2 GPU·s 算例；§5 阈值 8/drop/wait；§2 level 1/2 语义（权重 offload vs 丢弃被改写集）——4.2 recap 指针全部忠实 |
| gpu 11.3 XID 诊断 | ✓ XID 31/43/48/63/64/74/79/94/95/149/154 分类、ECC/row remap/RMA、p=per-flit E[K]=1/(1-p)（L189-197）；「集群级故障编排归 cluster」指针 L21/45/48/295/335 全部在位 |
| gpu 9.3 §7 straggler max 账 | ✓ L194 逐字（16 rank 37.5→75 ms）；L13/L204 平台编排归 cluster 指针在位 |
| 辅助 seam：gpu 10.1 L11 ρ=收敛比 / inference 8.5 u_max=0.8（L119-122）+L162 弹性编排指针 / inference 9.1 u_P/u_D（L16/226-232）+𝒢（L129）/ inference 2.4 §7 3FS CRAQ（L133-139）/ training 4.4 §5 MFU 式 (2)（L100-108）/ training 4.2 §5.1 PCIe 10-12 GB/s（L144） | ✓ 全部逐字命中，spec §4.3 符号消歧与 §2 errata 预盘点（B 相关行）忠实 |

### 3.2 越界检查（spec 级）

spec 大纲**无实际越界内容**（未重推任何已交付公式、未重做 veRL 走读、未重推 colocate 判据/broadcast 下界）。风险点是**措辞诱导**：B-S2-4（§6.3 3.3 δ 分解双重地位）与 B-S3-1（§5 4.2/4.3 推导目标命名已交付账）——若不修，W2 writer 按字面执行会触发越界 S2。3.2 torch elastic 机制属新内容非越界（兄弟维未交付，pytorch docs 一手；seam 裁定弹性编排在 cluster），但 recap 归属措辞须修（B-S3-3）。3.4/8.1 源章号（fix 3）正确，无 7.3 误引残留。

### 3.3 builder-check 5 修复防传播核查（flag ①-⑤）

| fix | 传播核查 | 结论 |
| --- | --- | --- |
| ① 8.2 recap 练习 3 | §4.2 L110 / §5 8.2 L394-395 / §6.3 L483 三处均「关系不重推 + 增量=min-exp 形式证明 + 相关故障 + goodput 分解」；练习 3「给关系未给证明」逐字属实；min-exp 证明独立核验 PASS（§2.4） | ✓ 传播完整 |
| ② 符号 u_GPU/收敛比禁 ρ/G vs 𝒢/p_fail | §4.3 L135-136/143 四处修复均在位，且与本地源逐字吻合（inference 8.5 u=quota/u_max=0.8、9.1 u_P/u_D=USD/GPU-hour、𝒢=req/s/GPU、gpu 10.1 ρ=收敛比、gpu 11.3 p=per-flit）；**残留缺口：G vs training G（GRPO 组大小）+ 练习 3 d→n_GPU fleet 例外**（B-S3-2） | ✓ 主体传播 / 残留 S3 |
| ③ straggler→7.4§6+gpu9.3§7、MFU→4.4§5 | §4.2 L111 纠正句 + §5 3.4 L272 + §5 8.1 L387 三处源章号正确；7.3 grep 空、7.4 L129-131、gpu 9.3 L194、4.4 L100-108 本地核实 | ✓ 传播完整 |
| ④ 17 边 | mermaid 实数 17（P1→P2; P1/P2→P3/P4/P5/P7 共 6; P5→P6; P3/P7→P8; P1/P4→P9; P6/P8/P9→P10 = 1+6+1+2+2+3=17）；§5 L186 与 §8 L531 均 17 | ✓ 传播完整 |
| ⑤ 4.2/4.3/3.3 行级 recap 边界 | §6.3 L485 行级边界已加且指针全部忠实（broadcast 式 (2)/练习 2c/9.3§5 阈值/9.3§4 命题 1/7.4§4 staging）；**但 L480 3.3「δ 分解」仍在强制重推侧（B-S2-4），§5 4.2/4.3 推导目标措辞未同步、§4.2 漏 8.5 练习 4 枚举（B-S3-1）** | **部分传播**（S2×1 + S3×1） |

## 4. 事实核查汇总（版本/GA/arXiv 逐字，一手）

| 项 | spec 断言 | 一手核实（2026-11-29） | 结论 |
| --- | --- | --- | --- |
| MegaScale | 2402.15627 [B] 无官方 repo ⟨verify⟩ | arXiv abs title 逐字「MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs」（2024/02/23）；HTML 含诊断/性能分析工具内容（3.4「诊断流水线」有据）；abs 无 code 链接 + GitHub search 仅社区同名 repo → 无官方 repo 支持 | ✓ [B] |
| HybridFlow | 2409.19256 [A] | abs title 逐字「HybridFlow: A Flexible and Efficient RLHF Framework」 | ✓ |
| OpenRLHF | 2405.11143 [A]；4.3 async pipeline 对照 | abs title 逐字；repo title「…RLHF Framework (**Async RL**)」 | ✓ |
| AReaL | 2505.24298 ⟨verify ID⟩ + inclusionAI/AReaL | abs title 逐字「AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning」（2025/05/30）；abstract：fully async/staleness-enhanced PPO/2.77×；HTML「Interruptible Generation」；repo 漂移 areal-project/AReaL v2.1.1 | ✓ ID / 术语+org S3 |
| ByteCheckpoint | paper+repo ⟨verify⟩，[A/B] | arXiv **2407.20143**（v4）title 逐字「ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development」；abstract：parallelism-agnostic resharding、stall 平均降 **54.20×**、save/load 至 **9.96×/8.80×**；repo ByteDance-Seed/ByteCheckpoint 存在（「An Unified Checkpointing Library for LFMs」） | ✓ → **[A]** 销项 |
| Training Operator / Trainer v2 | ⟨verify version/现状⟩ | training-operator repo 重定向 kubeflow/trainer；**v1 线 v1.9.4（2026-08-18）仍维护**；**v2.0.0（2025-07-17）移除 v1 源码（#2389）、API group trainer.kubeflow.org**；latest **v2.4.0（2026-11-04）**（Workload-Aware Scheduling/OptimizationJob/DRA）；v2 README：TrainJob+Runtimes，复用 JobSet/LWS | ✓ 双行设计正确，须双版本锚（B-S3-8） |
| PyTorchJob v1 字段 | Master/Worker、restartPolicy、runPolicy、successPolicy | v1.9.0/v1.9.4 源码：Master/Worker ✓、RestartPolicy ExitCode/OnFailure ✓、RunPolicy ✓、ElasticPolicy(min/maxReplicas/rdzvBackend c10d/etcd/etcd-v2/maxRestarts/metrics) ✓、**successPolicy ✗（TFJob-only）** | **B-S2-1** |
| JobSet | version/failurePolicy/restartPolicy/exclusive placement/replicated jobs ⟨verify⟩ | **v0.13.1（2026-11-18）**；failurePolicy.maxRestarts+restartStrategy{Recreate,BlockingRecreate,InPlaceRestart} ✓、exclusive placement ✓、replicatedJobs ✓、SuccessPolicy ✓、StartupPolicy deprecated→DependsOn；**无顶层 restartPolicy 字段** | ✓（措辞 B-S3-6） |
| torch elastic rendezvous | c10d/etcd | PyTorch **2.15** docs：C10dRendezvousBackend（无第三方依赖）+ Etcd **Legacy**（DynamicRendezvousHandler supersedes）；elastic agent/max_restarts ✓ | ✓（版本注 B-S3-3） |
| nvidia-resiliency-ext | just-in-time/async save ⟨verify⟩ | **v0.7.1**；特性 = Local Checkpointing(Replication)/Async Checkpointing/Fault Tolerance/Straggler Detection；**just-in-time 全 docs 零命中** | **B-S2-3** |
| node-problem-detector | kubernetes-sigs/…（3.4 锚点） | **kubernetes-sigs 404；kubernetes/node-problem-detector 200，v1.37.0** | **B-S2-2** |
| KubeRay | version/CRD/autoscaler/GCS FT/PG ⟨verify⟩ | org 漂移 **kuberay-project/kuberay**，**v1.8.0**；apis ray/v1：raycluster/rayjob/rayservice/**raycronjob**_types.go；docs（Ray **2.60.1**）：KubeRay Autoscaling（idle pod 缩容/pending 扩容）、GCS FT **Redis + embedded RocksDB(alpha)**、RayJob/RayService 页 ✓ | ✓（org/双选项 B-S3-8） |
| Ray placement group | STRICT_PACK/SPREAD | docs 逐字：PACK **soft**/STRICT_PACK hard-fail/SPREAD soft/STRICT_SPREAD hard | ✓（推导行措辞 B-S3-7） |
| verl | version/ResourcePool/weight sync | latest release **v0.9.1**；v0.9.1 base.py：**RayResourcePool/SubRayResourcePool/ResourcePoolManager/RayClassWithInitArgs/RayWorkerGroup** + ray.util.placement_group；**无 RayPlacementGroup 类**；docs：delta_weight_sync/sharded_nixl_weight_sync/transfer_queue 页 ✓ | ✓（命名 B-S3-4） |
| SandboxFusion | bytedance/SandboxFusion ⟨verify⟩ | repo 200；README「Judge: Implementation of Evaluation & RL datasets that requires code running」 | ✓ |
| Llama3 统计（r3 清单） | 466/419/78%/90%+ | **herd 论文 HTML §3.3.4 一手逐字**：466/47/419、~78% confirmed or suspected hardware、GPU 58.7%、3 次人工、>90% effective training time、54 天 | ✓ |
| Ray Train 弹性（3.2） | KubeRay Ray train 弹性 | docs.ray.io train「Elastic training」页存在 | ✓ |

## 5. Verification log（强制）

### 5.1 本地 recap 源（逐句/逐字）

| # | 抽查项 | 来源（本地绝对路径 + 行号） | 结论 |
| --- | --- | --- | --- |
| L1 | 14N/写盘 2.8s/step 5.9s/每卡 0.35GB | training/07-pretraining/04-checkpointing-and-resumption.md L48-61 | ✓ 与重算吻合 |
| L2 | 两段 staging + 双 future + experimental | 同上 L88-107 | ✓ |
| L3 | 式 (2)(3)(4) + δ 表 + R 闭环 + straggler | 同上 L123-156（straggler L129、闭环 L131） | ✓ |
| L4 | 练习 3 规模律（关系无证明/(c)/校验 1/8） | 同上 L176 | ✓ 逐字 |
| L5 | 练习 2(a) δ0+δ1 | 同上 L174 | ✓ 逐字 |
| L6 | elastic 一句（仅一句） | 同上 L156 | ✓ |
| L7 | 中断统计 466/47/419/78%/58.7%/SDC6/3 人工/90%+ | training/07-pretraining/03-training-stability.md L65-81 | ✓ |
| L8 | 7.3 无 straggler/MFU | 同上 grep 零命中 | ✓ |
| L9 | MFU 定义式 (2) | training/04-data-parallelism/04-memory-and-comms-accounting.md L100-108 | ✓ §5 |
| L10 | broadcast 下界式 (2) + 四格表 | training/08-rl-math/05-llm-rl-systems.md L83-94 | ✓ |
| L11 | resharding 式 (3) + Table 2 + micro-DP | 同上 L100-130 | ✓ |
| L12 | staleness 两来源 + 截断 IS（无阈值数字） | 同上 L140-150 | ✓ |
| L13 | veRL 模块走读文件地图 | 同上 L152-163 | ✓ §6 |
| L14 | 练习 2(c) ÷k / 练习 4 colocate 判据 | 同上 L209 / L213 | ✓ 逐字 |
| L15 | 命题 1 2r<s + 式 (4) + 563.2 算例 + r=15 反例 | inference/09-production/03-rl-rollout-serving.md L97-103 | ✓ |
| L16 | staleness 阈值 8/drop/wait | 同上 L146 | ✓ |
| L17 | sleep level 1/2 + SGLang tags + 式 (6) G=组大小 | 同上 L30-36/L67-71/L182-185 | ✓ |
| L18 | straggler max 账 37.5→75ms | gpu/09-rdma-gpudirect/03-congestion-reliability.md L194 | ✓ §7 |
| L19 | NCCL 超时式 (9) 4.295s/RETRY_CNT=7 | 同上 L179-182 | ✓ |
| L20 | XID 分类/ECC/remap/p=per-flit E[K]/cluster 指针 | gpu/11-system-integration/03-faults-reliability.md L21/45/48/82-137/189-197/295/335 | ✓ |
| L21 | ρ=收敛比 | gpu/10-*/01-fabric-architecture-topology.md L11/40-46 | ✓ |
| L22 | u=quota/u_max=0.8 + L162 弹性编排指针 | inference/08-distributed-and-pd/05-elasticity-and-fault-tolerance.md L119-122/L162 | ✓ |
| L23 | u_P/u_D=USD/GPU-hour + 𝒢=req/s/GPU | inference/09-production/01-capacity-and-cost.md L16/L129/L226-232 | ✓ |
| L24 | 3FS CRAQ/USRBIO | inference/02-kv-cache-systems/04-kv-offload-and-tiering.md L133-139 | ✓ §7 |
| L25 | PCIe 10-12 GB/s 口径 | training/04-data-parallelism/02-zero.md L144 | ✓ §5.1 |
| L26 | STYLE_GUIDE §10 severity / R2 12 规则 + 习题四档 / rubric | STYLE_GUIDE.md L159-161；docs/reviews/2026-11-20-textbook-style-sheet.md §3/§4；rubric.md | ✓ spec §4.6 声明与文件吻合 |
| L27 | mermaid 17 边实数 | spec L165-184 逐边计数 | ✓ 17 |

### 5.2 网络一手（URL × 结论）

| # | 抽查项 | 来源 | 结论 |
| --- | --- | --- | --- |
| N1 | MegaScale ID/title | https://arxiv.org/abs/2402.15627 | ✓ 逐字 |
| N2 | HybridFlow ID/title | https://arxiv.org/abs/2409.19256 | ✓ 逐字 |
| N3 | OpenRLHF ID/title | https://arxiv.org/abs/2405.11143 | ✓ 逐字 |
| N4 | AReaL ID/title/abstract | https://arxiv.org/abs/2505.24298 | ✓ 逐字 |
| N5 | AReaL interruptible generation | https://arxiv.org/html/2505.24298 | ✓ 术语逐字（非 rollout） |
| N6 | ByteCheckpoint ID/title/abstract | https://export.arxiv.org/api/query?search_query=ti:%22ByteCheckpoint%22 + https://arxiv.org/abs/2407.20143 | ✓ 2407.20143v4 + 54.20×/9.96×/8.80× |
| N7 | herd 统计一手 | https://arxiv.org/html/2407.21783 | ✓ 466/47/419/78%/58.7%/3 人工/90%+ 逐字 |
| N8 | trainer latest + v1 移除 + v2.4 特性 | https://github.com/kubeflow/trainer/releases（重定向）+ codeload master tarball README/CHANGELOG-2.0/2.4 | ✓ v2.4.0 2026-11-04；#2389；v2.0.0 2025-07-17 |
| N9 | training-operator 重定向 + v1.9.4 tag | https://github.com/kubeflow/training-operator（→trainer）+ /tags | ✓ v1.9.4 2026-08-18 |
| N10 | PyTorchJob v1 字段（v1.9.0） | codeload v1.9.0 tarball pkg/apis/kubeflow.org/v1/{pytorch,tensorflow,common}_types.go | ✓ successPolicy TFJob-only；RestartPolicy/RunPolicy/ElasticPolicy/RDZVBackend 逐字 |
| N11 | PyTorchJob v1.9.4 无 successPolicy | https://github.com/kubeflow/trainer/blob/v1.9.4/pkg/apis/kubeflow.org/v1/pytorch_types.go | ✓ grep 0 命中 |
| N12 | JobSet v0.13.1 API | https://github.com/kubernetes-sigs/jobset/releases/latest（→v0.13.1，2026-11-18）+ codeload v0.13.1 api/jobset/v1alpha2/jobset_types.go | ✓ failurePolicy/restartStrategy 三档/exclusive/DependsOn/无顶层 restartPolicy |
| N13 | torch rendezvous c10d/etcd Legacy | https://docs.pytorch.org/docs/2.15/elastic/rendezvous.html（stable→2.15 重定向） | ✓ |
| N14 | torch elastic agent/max_restarts | https://docs.pytorch.org/docs/2.15/elastic/run.html | ✓ |
| N15 | nvidia-resiliency-ext 特性 + 无 just-in-time | https://github.com/NVIDIA/nvidia-resiliency-ext（v0.7.1）+ nvidia.github.io/nvidia-resiliency-ext/{index,checkpointing/local/index,checkpointing/async/index,fault_tolerance/index,searchindex.js} | ✓ 四特性；just-in-time 零命中 |
| N16 | NPD org | https://github.com/kubernetes-sigs/node-problem-detector（404）vs https://github.com/kubernetes/node-problem-detector（200，v1.37.0） | ✓ B-S2-2 |
| N17 | KubeRay org/version/CRD | https://github.com/ray-project/kuberay（→kuberay-project）+ /releases（v1.8.0 Latest）+ /tree/v1.8.0/ray-operator/apis/ray/v1 | ✓ 四 types.go |
| N18 | Ray PG 策略软/硬 | https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html（Ray 2.60.1） | ✓ PACK soft 逐字 |
| N19 | GCS FT Redis+RocksDB | https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/gcs-ft.html | ✓ 双选项逐字 |
| N20 | KubeRay autoscaler/RayJob/RayService/Ray Train elastic | docs.ray.io configuring-autoscaling.html / rayjob.html / rayservice.html / train/train.html | ✓ |
| N21 | verl v0.9.1 类族 | https://github.com/verl-project/verl/releases/latest（→v0.9.1）+ /blob/v0.9.1/verl/single_controller/ray/base.py | ✓ RayResourcePool 族；无 RayPlacementGroup |
| N22 | verl weight sync/data docs | https://verl.readthedocs.io/en/latest/（delta_weight_sync/sharded_nixl_weight_sync/transfer_queue） | ✓ |
| N23 | OpenRLHF async | https://github.com/OpenRLHF/OpenRLHF（title「(Async RL)」） | ✓ |
| N24 | SandboxFusion 存在性 | https://github.com/bytedance/SandboxFusion | ✓ |
| N25 | ByteCheckpoint repo | https://github.com/ByteDance-Seed/ByteCheckpoint | ✓ |
| N26 | AReaL org/version | https://github.com/inclusionAI/AReaL（→areal-project）+ /releases（v2.1.1 Latest） | ✓ |
| N27 | MegaScale 无官方 repo | abs 无 code 链接 + https://github.com/search?q=megascale&type=repositories（仅社区同名） | ✓ [B] 支持（absence 无法穷尽证明，口径注） |

### 5.3 数学重算（Python 3，独立）

| # | 项 | 结果 | 结论 |
| --- | --- | --- | --- |
| M1 | MTBF/14N/写盘/step/T* 表/浪费率 | 10012 s / 5.67 TB / 2.83 s / 5.93 s / 236.6+77.5 s / 2.37%+0.77% | ✓ recap 忠实 |
| M2 | 练习 3：M_1 年化 + 八倍缩放 + T*(1/√8) | 5.20 年 / 1250 s / 27.39 s | ✓ |
| M3 | min-exp 证明 E[min]=M_1/n | 10012 s == M_1/n | ✓ PASS |
| M4 | broadcast 四格 + ÷k | 0.0233/0.56/0.2333/5.6 s；k=4→1.4 s | ✓ |
| M5 | colocate 命题 1 算例 + 反例 | 39680/39116.8/563.2（1.42%）；r=15 反转 | ✓ |
| M6 | 3.3 增量：逐跳 δ（28.8-34.6/6.9 ms）+ 争用 W=2.83 s + 频率-容量（73/24/231 GB/s）+ buffer 2.77 GB/节点 + T*(δ=29ms)=24.0 s | 全自洽、W≤T、需求≪2TB/s | ✓ PASS |
| M7 | 4.3 增量：平铺 R× 源上行（22.4/89.6 s）vs tree 5.6 s；NCCL 超时 4.295 s×7=30.1 s；backpressure Q=Δ·b | 结构成立 | ✓ PASS |

### 5.4 通道与 fallback 记录

- WebFetch github.com 被挡（domain verify 失败）→ curl（spec risk 8 通道）。
- api.github.com 全 repo 403 rate limit（共享 IP）+ gh 未登录 → github.com releases/latest 重定向头 + tags/releases HTML + blob HTML。
- raw.githubusercontent.com HTTP 000（被挡）→ codeload tarball；trainer master/v1.9.4 tarball 截断（已知坑）→ 重试/blob HTML 兜底（v1.9.4 successPolicy 经 blob 页核实）。
- export.arxiv.org:80 超时 → :443 200；arXiv abs/HTML curl 全通。
- docs.pytorch.org stable → 2.15 版本重定向，跟随。

### 5.5 覆盖率声明

- 任务书事实核查清单 **13/13 项一手核实**（Training Operator/Trainer v2、JobSet、torch elastic、ByteCheckpoint、nvidia-resiliency-ext、NPD、MegaScale、KubeRay+CRD+PG+GCS FT、verl+ResourcePool+weight sync、HybridFlow、OpenRLHF、AReaL、SandboxFusion）；另加 herd 统计论文级核实（r3 清单项）。
- §6.3 B 子集 **2/2 独立重推导**（3.3 PASS / 4.3 PASS）+ 8.2 flagship 增量核验（flag ①）+ recap 忠实性 11 项全过。
- recap 源 **6/6 章逐句本地核对**（training 8.5/7.4/7.3、inference 9.3、gpu 11.3/9.3）+ 辅助 seam 6 章（gpu 10.1、inference 8.5/9.1/2.4、training 4.4/4.2）。
- builder-check **5/5 修复传播核查**（①③④完整、②主体完整残留 S3、⑤部分传播 S2+S3）。
- **未覆盖/留 W2 research pass**（显式声明，不计入「确认无误」）：KubeRay v1.8.0↔Ray 版本兼容矩阵细项；Trainer v2.4 DRA/Workload-Aware Scheduling 细节（A/C 路交叉）；nvidia-resiliency-ext API 级函数签名；verl main HEAD 与 v0.9.1 差异细项（兄弟维已锚 2026-11-24 main）；MegaScale 无 repo 为 absence 证据（search+abs，非穷尽）；JobSet v0.13.1 scheduling/gang 字段与 Volcano/Kueue 集成细节（A 路交叉）。

## 6. 修复优先级建议

1. **W0 必修（S2×4）**：B-S2-1（successPolicy 删/注）、B-S2-2（NPD org）、B-S2-3（just-in-time 换真实特性名）、B-S2-4（§6.3 L480 行级重写）——均为 spec 文本最小修订，不动设计。
2. **W0 宜修（S3×8）**：B-S3-1/2 入 W2 brief 行级枚举与符号表（防越界/防符号漂移）；B-S3-3…7 措辞/命名/术语/精度；B-S3-8 附录销项 + 锚点 org 更新（research pass 正式登记）。
3. seam 总判定：**B 路 recap-not-re-derive 纪律设计成立**，recap 指针 100% 忠实，无实际越界；修完上述措辞/事实点后可进 W0。