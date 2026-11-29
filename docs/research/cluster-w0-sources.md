# cluster W0 research pass — references 种入证据记录（2026-11-29）

任务：cluster 维度 W0 脚手架 T2——建 `cluster/references.md` 骨架（10 Part 分组 + 7 字段 schema + 术语表）并种入 ≥50 条已核实文献。本文件汇设计期 6 路 research 报告 + W0 补核，记录种入依据、⟨verify⟩ 销项、org 漂移注与残留延迟项。

- 产出：`cluster/references.md`（**102 条 / 10 Part 分组**，parse-check groups=10 entries=102，每数据行恰 7 字段、无重复 key、日期统一 2026-11-29、等级单值无混合档、表行无竖线含 escaped `\|`）+ 本证据记录。
- 等级分布：[C] 44（官方规格披露·一手权威 42 + 开放技术博客 2）/ 教学参照（官方实现）38 / [B] 12 / [A] 8 / [W] 0（平台编排不适用）。
- 种入依据：cluster spec 附录「Spec 预核实记录」verified 锚点汇总 + §5 各章 Sources 意图 + §4.1 证据分级口径；6 路 research 报告全部 2026-11-29 一手核实。

## 1. 六路 research 报告（种入主来源，引用路径）

| 报告 | 路径 | 覆盖 Part | 关键销项 |
| --- | --- | --- | --- |
| R1 GPU 资源栈 | `docs/research/cluster-design-r1-gpu-resource-stack.md`（328 行） | P1 | K8S docs 2026-07 重组（DRA 旧 scheduling-eviction 路径 301、旧 API 参考 404）；DRA GA 1.34/锁死 1.35（feature-gates 表权威，概念页 banner「Stable since v1.35」为锁死口径）；device-plugin v0.20.2（MIG none/single/mixed、time-slicing×MPS 互斥、CDI 四注入）；dra-driver-nvidia-gpu v0.5.1（NVIDIA/k8s-dra-driver 301 改名，ComputeDomains/全 GPU/静态 MIG GA，README 滞后 docs site）；GPU Operator v26.7.3 双轨 GPUCluster/ClusterPolicy 互斥；CDI spec 1.1.0（repo tag v1.1.2≠spec version）；dcgm-exporter 4.9.0/DCGM v4.7.0（field-ID 主键，4.x 名带单位后缀漂移）；NPD 上游无原生 GPU 检查（负结果）；IMEX/GB200 NVL72=36 Grace+72 Blackwell 编排链 |
| R2 批调度/混部 | `docs/research/cluster-design-r2-scheduling-colocation.md`（435 行） | P2/P7 | Volcano v1.16.1（**actions=enqueue/allocate/preempt/reclaim/backfill 非 plugins**，27 plugins 无 share，PodGroup types.go L174-231，capacity v1.10 默认/network-topology v1.12 alpha）；Kueue v0.20.8（**TAS beta since v0.14 非 GA**、MultiKueue beta v0.9、API v1beta2、Cohort/LendingLimit GA v0.17、Fair Sharing DRS 无抢占环证明）；K8S 原生 gang scheduling.k8s.io/v1beta1 beta 默认关（GenericWorkload gate）/CompositePodGroup alpha 1.37；Koordinator v1.8.0（QoS SYSTEM/LSE/LSR/LS/BE、reclaim=request−usage、batch/mid-cpu）；Katalyst v0.5.52（QRM 需 KubeWharf enhanced K8S、动态超卖比、整机 Tidal）；DRF NSDI'11 Ghodsi 六作者无 arXiv；利用率一手 ByteDance 23%→60%/Alibaba 10%→45%/>50%/Google EuroSys'21 +10-16%/Borg ~20% reclaimed/ASI SpotGPU 68%→93% |
| R3 训练编排 | `docs/research/cluster-design-r3-training-orchestration.md`（334 行） | P3 | kubeflow/trainer 双轨 v2.4.0 主线（TrainJob/TrainingRuntime，底层 JobSet+LWS，**v2 弹性 TODO torch.go:135**）/v1.9.4 PyTorchJob（**无 successPolicy=TFJob-only**，elasticPolicy）；training-operator 301→trainer；JobSet v0.13.1（failurePolicy 五动作+restartStrategy 三档，无顶层 restartPolicy，290 pods/s@15k）；torch elastic docs stable→2.15（etcd Legacy）；Horovod v0.28.1 2026-09-17 归档；ByteCheckpoint 2407.20143v4 NSDI'25 + repo v0.0.3（stall 54.20×）；NVRx v0.7.1（**JIT 非 NVRx 特性**=Microsoft EuroSys'24 DOI 10.1145/3627703.3650085）；NVSentinel v1.33.0（DCGM poll 15s fatal=action≠NONE，cordon→drain→GPUReset/reboot，>1100 节点/40k GPU）；NPD kubernetes org（kubernetes-sigs 404）只报不治；MegaScale 2402.15627v1 [B] 无 repo；Llama3 2407.21783v3（466/419/78%/3 人工，**58.7% vs Table 5 64.0% 张力逐字引不调和**）；Unicron 2401.00134v1 [B] |
| R4 Ray/RL | `docs/research/cluster-design-r4-rl-cluster.md`（634 行） | P4 | HybridFlow 2409.19256v2 EuroSys'25 Sheng 9 人；OpenRLHF 2405.11143v6 Hu 15 人（**确属本体，cluster 独立注册直引**）；AReaL 2505.24298v5 Fu 13 人（三维度均无此 ID，cluster 新立）；verl-project/verl v0.9.1（volcengine 301，**RayResourcePool+ray.util.placement_group 无 RayPlacementGroup 类**，STRICT_PACK 默认，checkpoint_engine 六后端，V1 22.79/14.72/14.10h，fully_async/one_step_off HEAD 迁 verl-recipe，sharded_nixl HEAD RFC，无原生 KubeRay=SkyPilot+CI RayJob）；OpenRLHF v0.12.0（weight sync 迁 vLLM weight_transfer API rank0 单发送/NCCL world=1+engines×TP/colocate∧¬async→IPC/512MiB chunk，broadcast_to_vllm L409→L431，docs 滞后 0.10.2，PACK 软，无 K8S=SLURM）；areal-project/AReaL v2.1.1（inclusionAI 301，local/ray/slurm 三调度器，max_head_offpolicyness，v2 微服务四服务）；TransferQueue=AsyncFlow 2507.01663（tag→meta/value→分布式 CPU storage，verl 128×H100 +49.1%）；SandboxFusion lite=overlayfs+chroot+cgroup v1+netns+pid ns 无 seccomp「<100ms」；KubeRay 四 CRD（含 RayCronJob）+PG 四策略+Kueue 两层 gang |
| R5 serving/网关 | `docs/research/cluster-design-r5-serving-gateway.md`（350 行） | P5/P6 | KServe v0.21.0 双轨 InferenceService v1beta1/**LLMInferenceService v1alpha2 storage 建在 llm-d 上自动建 Gateway+InferencePool+EPP**；**内置 generative runtime 仅 vLLM 无 SGLang**（v0.14/v0.21 config/runtimes API contents 核实）；Standard canary v0.21 #5912；LocalModelCache 15-20min→~1min；ModelMesh archived 2026-04-14；**GIE InferencePool v1 GA v1.0.0=2025-09-09**（repo v1.6.2，**本体只 API/协议/conformance，lwepp 仅 round-robin，生产 scoring 在 llm-d-router，InferenceModel 移除→llm-d InferenceObjective**）；llm-d v1.0.0+router v1.0.0（DisaggregatedSet KEP-766 role→子 LWS ratio-preserving lockstep，单 InferencePool+role 标签+decode sidecar，GKE Pod Snapshot 4m37s→18.0s 15.4×）；Dynamo v1.7.0（docs latest v1.6.2 滞后，三平面 discovery/request/event，multinode 须 Grove+KAI 或 LWS+Volcano，RDMA vs TCP ~200-500×，554GiB ~76min→~5min）；AIBrix v0.8.0（StormService→RoleSet→PodSet）；production-stack vllm-stack-0.1.14（agentgateway+llm-d-router EPP）；LWS v1.0.0；KEDA v2.21.1（0↔1 vs HPA 1↔N，CPU/mem 不支持 scale-to-zero）；Grove v0.2.1-beta1/KAI v0.19.0（NVIDIA org 迁出）；WVA v1.0.0 命名漂移 |
| R6 沙箱 | `docs/research/cluster-design-r6-sandbox.md`（427 行） | P9 | gvisor/gvisor release-20261123.2（google→gvisor，CNCF sandbox，**systrap mid-2023 默认 ptrace 弃**，Sentry never passes through syscall，开销 syscall 1939/38219/763 ns ptrace 时代 + getpid 239/15400/2376/1017 ns systrap blog 两平台禁混算，Sentry ~19.6MB，nvproxy 无 DMA 校验/GPU ckpt arm64 不支持）；Kata 4.4.0（OpenInfra，VM-per-pod，**GPU/TDX/SEV-SNP 仅 QEMU**）；Firecracker v1.18.0（NSDI'20 8 作者 pp419-434 **BibTeX 漏 Florescu 以 PDF 为准**，**数值三口径 paper <5MB/125ms/150/s vs homepage <5MiB/150/s vs design.md 5/core/s**，SPECIFICATION CI-enforced 8CPU ms/<=5MiB/<=125ms/>95%，jailer 24 syscalls+30 ioctls 22 KVM，warm pool Little's law 1 槽/8 创建每秒，多次 resume=insecure/VMGenID 只 reseed 内核 PRNG，egress 责任外置，snapshot restore 延迟数字留 W5）；agent-sandbox v1.0.12 API v1beta1（SIG Apps，created 2025-08-12，**orchestrator 非隔离 RuntimeClass 委托 gVisor/Kata**，Sandbox/SandboxTemplate/SandboxClaim/SandboxWarmPool，burst ~300 claims/s p90≤200ms vs sustained ~70-85/s/pool，warm p50 92ms vs cold 42-50s，NetworkPolicy 禁 RFC1918/metadata，Auto Suspend/Resume roadmap Planned）；e2b-dev/runtime（infra 更名，SDK e2b@2.66.0，create=resume snapshot+userfaultfd+CoW rootfs+nftables egress+fork≤100）；Linux 原语 man7+kernel cgroup v2；PSS 三 profile+RuntimeClass overhead stable 1.24 |

## 2. W0 补核（本 pass 新增一手核实，2026-11-29）

6 路报告未覆盖或标 ⟨verify⟩ 的锚点，W0 能核已核：

| 锚点 | 通道 | 结果 |
| --- | --- | --- |
| **HAMi repo**（spec §4.1/1.2 ⟨verify HAMi repo⟩） | api.github.com/repos/Project-HAMi/HAMi/releases/latest + /repos | **200，v2.11.0（2026-11-04，prerelease=False）**；desc「Heterogeneous GPU Sharing on Kubernetes」，homepage project-hami.io → **销项**，种 `hami` 教学参照 |
| **Slurm docs**（spec 10.3 ⟨verify⟩） | curl slurm.schedmd.com/documentation.html | **200，页面 version 26.11**（与 spec 附录「Slurm docs 26.11」一致）→ **销项**，种 `slurm-docs` [C] |
| **Intel RDT docs**（spec 7.2 ⟨verify⟩） | curl kernel.org + intel.com | kernel resctrl **旧 arch/x86/resctrl.html 404（两 host）→ 现行 docs.kernel.org/filesystems/resctrl.html 200**（标题「User Interface for Resource Control feature (resctrl)」，URL 漂移注）；Intel introduction-to-cache-monitoring-technology landing 200 但 **SPA 正文未渲染（grep cache monitoring/RDT 0 命中）**，精确内容留 W4 → 种 `intel-rdt` [C] 以 kernel resctrl 为已核主锚 + Intel 文章 ⟨verify W4⟩ |
| **pytorch/pytorch repo**（spec 3.2 教学参照） | api.github.com/repos/pytorch/pytorch/releases/latest | **200，v2.15.0（2026-10-28）**，与 r3 docs stable→2.15 一致 → 种 `pytorch-repo` 教学参照 |
| kubernetes.io scheduler-framework（spec 2.1 锚） | curl | 200 → 种 `k8s-scheduler-framework` [C] |
| kubernetes.io HPA（spec 5.2 锚） | curl | 200 → 种 `k8s-hpa` [C] |
| kubernetes.io cgroups（spec 7.2 cgroup v2 锚） | curl | 200 → 并入 `cgroup-v2-docs` [C]（+ kernel cgroup-v2 r6 已核） |
| NVIDIA MPS docs（spec 1.2 锚） | curl docs.nvidia.com/deploy/mps/index.html | 200 → 种 `nvidia-mps-docs` [C] |
| prometheus.io（spec 8.1 锚） | curl | 200 → 种 `prometheus-docs` [C] |
| Envoy rate_limit_filter（spec 6.3 锚） | curl envoyproxy.io | 200 → 种 `envoy-rate-limit-docs` [C] |
| gateway-api.sigs.k8s.io（6.1 最小 recap） | curl | 200 → 种 `gateway-api-docs` [C] |
| **Google EuroSys'21 全标题/作者**（r2 仅短名「Take it to the Limit」） | api.crossref.org/works/10.1145/3447786.3456259 + storage.googleapis.com 6074.pdf 首页 zlib 解压逐字 | **「Take it to the Limit: Peak Prediction-driven Resource Overcommitment in Datacenters」**，Noman Bashir et al.（UMass Amherst + Google），EuroSys'21 pp 556-573 → 种 `google-eurosys21` [B]（无 arXiv，标 DOI；**不自称 Protean**，Protean 属 OSDI'20 VM 分配论文） |
| **HarvestVM 全标题/作者** | usenix.org/conference/osdi20/presentation/ambati citation meta | 「Providing SLOs for Resource-Harvesting VMs in Cloud Platforms」，Pradeep Ambati et al. 12 作者，pp 735-751；PDF system/files/osdi20-paper-ambati.pdf 200 |
| **MLaaS 全标题/作者** | usenix.org/conference/nsdi22/presentation/weng citation meta | 「MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters」，Qizhen Weng et al.；PDF nsdi22-paper-weng.pdf 200 |
| **FGD 全标题/作者** | usenix.org/conference/atc23/presentation/weng citation meta | 「Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent」，Qizhen Weng et al.，pp 995-1008；PDF atc23-weng.pdf 200 |
| **ASI 全标题/作者**（r2 简称 ASI/Li-Suyi） | usenix.org/conference/osdi26/presentation/li-suyi citation meta | 「Heterogeneity at Hyperscale: Characterization and Scheduling of Large Production AI Clusters at Alibaba (Operational Systems)」，Suyi Li et al.，pp 2187-2203；PDF osdi26-li-suyi.pdf 200 |
| **C-Koordinator 标题/作者**（spec 附录 ⟨verify⟩） | arxiv.org/abs/2507.18005 citation meta | 「C-Koordinator: Interference-aware Management for Large-scale and Co-located Microservice Clusters」，Shengye Song et al.（SIAT+Alibaba），2025-07-24 → **销项**；r2 建议 [A] 但官方 code 对应未核实，保守 [B]（沿 r3 Unicron 先例），W4 核实后可升级 |
| DRF Ghodsi.pdf / USENIX 四 PDF | curl | 均 200（DRF legacy/event/nsdi11 Ghodsi.pdf；osdi20-ambati/nsdi22-weng/atc23-weng/osdi26-li-suyi system/files PDF） |

**spec 附录 ⟨verify⟩ 经 6 路报告已销项者**（W0 直接采信报告一手核实，种入对应条目）：AReaL 2505.24298（r4 abs/HTML v5）、ByteCheckpoint 2407.20143（r3 v4）、MegaScale 2402.15627（r3 v1）、NVIDIA/dra-driver→kubernetes-sigs/dra-driver-nvidia-gpu v0.5.1（r1）、CDI GA/spec 1.1.0（r1）、DRA GA 版本/API 形态（r1）、Kueue TAS GA→beta 非 GA（r2）、Trainer v2 现状（r3）、agent-sandbox 成熟度（r6）、AsyncFlow 2507.01663（r4 abs）、AReaL 2.0 2607.01120（r4 abs，landscape 未深引故未单独种条目）。

## 3. org 漂移注（spec §4.1 裁定，引用须用新 org，条目内已注）

- NVIDIA/k8s-dra-driver（及 k8s-dra-driver-gpu）→ **kubernetes-sigs/dra-driver-nvidia-gpu**（301，r1）
- ray-project/kuberay → **kuberay-project/kuberay**（spec 附录）
- google/gvisor → **gvisor/gvisor**（atom 自链，r6）
- inclusionAI/AReaL → **areal-project/AReaL**（301，r4；README bibtex 仍旧名）
- volcengine/verl → **verl-project/verl**（301，r4/r6）
- e2b-dev/infra → **e2b-dev/runtime**（301，r6；SDK repo e2b-dev/E2B 仍在）
- NVIDIA/grove → **ai-dynamo/grove**（301，r5）
- NVIDIA/KAI-Scheduler → **kai-scheduler/KAI-Scheduler**（301，r5）
- kubernetes-sigs/node-problem-detector → **kubernetes/node-problem-detector**（kubernetes-sigs 404，r1/r3）
- kubeflow/training-operator → **kubeflow/trainer**（301，r3）

## 4. 残留延迟项（来源真实、精确内容留对应波 research pass）

- **Intel RDT 文章正文**（W4）：landing 200 但 SPA 未渲染，kernel resctrl docs 已核为接口主锚；Intel 文章精确 CAT/MBA 表述留 W4。
- **SandboxFusion 关联论文 FullStack Bench arXiv 2412.00535**（W5）：仅 README cite 块转引，未独立 arXiv 核实，条目内标 ⟨verify W5⟩。
- **Firecracker snapshot restore 延迟数字**（W5）：r6 未取，9.2 快照恢复时间账留 W5 research pass。
- **dcgm-exporter 别名映射逐行**（W4）：r1 未逐行核 exporter 源码映射表，field-ID 主键已核，新旧名对照留 W4。
- **C-Koordinator 官方 code 对应**（W4）：保守 [B]，核实后可升 [A]。
- **Kata guest assets 默认 kernel/image 版本**（W5，可选锚）：r6 未取。
- 各波 writing pass 回写「被引章节」精炼（W0 按 spec §5 Sources 意图填，跨 Part 共享锚点收录首引 Part、被引跨组累加）。

## 5. 网络 fallback 实录（W0 补核）

- github.com HTML/releases.atom 本环境间歇被挡（HAMi/pytorch releases.atom curl 000）→ **api.github.com releases/latest + /repos 200**（共享 IP 限流窗口内可用）。
- raw.githubusercontent.com 被挡（沿 6 路报告）→ 本轮未需源码逐行（版本锚经 API，标题经 citation meta/Crossref/PDF）。
- kernel.org resctrl 旧 arch/x86 路径 404 → 现行 filesystems/resctrl.html（URL 漂移，已注条目）。
- Intel 文章 SPA 正文未渲染（grep 0 命中）→ 不以 landing 200 当内容已核，标 ⟨verify W4⟩。
- USENIX landing citation_title/citation_author meta + system/files PDF 均 200；Crossref API 200；arXiv abs 200；Google PDF 走 storage.googleapis.com 官方镜像（research.google 被挡沿 r2）。
- grep 一律 /usr/bin/grep；PDF 首页标题经 python3 -I zlib 解压 stream 逐字（与下载内容隔离）。

## 6. 验证（parse-check + 结构核对）

- `cd site && node -e "import('./scripts/lib/references.mjs')..."` → **groups 10 entries 102**（Part 1:13 / 2:11 / 3:14 / 4:12 / 5:16 / 6:5 / 7:14 / 8:2 / 9:14 / 10:1）。
- 结构核对（python3 -I）：条目区 10 表头 + 10 分隔行 + **102 数据行全部恰 7 字段**；无重复 key；key 全小写 slug；日期全 2026-11-29（YYYY-MM-DD）；等级单值（[C] 44/教学参照 38/[B] 12/[A] 8，无 [A/B] 混合档）；被引章节格式合法；**数据行无 escaped `\|`**。
- 全文唯一 `\|` 在写入规则第 19 行（禁竖线规则说明本身，规则实质与 gpu 一致（cluster 格式括注含 gpu/：cluster「沿 gpu/inference 格式」vs gpu「沿 inference 格式」），非表行，parser 忽略）——沿 gpu QA 全绿先例。
- refsMin:50 地板：102 ≥ 50 ✓（build-content 对 refCount<refsMin 抛错，空骨架不可过；gpu W0 种 59 先例）。

## 7. 产出与合规

- 产出文件：`cluster/references.md`（新建）+ 本文件（新建）。未修改其他已有文件。
- 未派 subagent；grep 一律 /usr/bin/grep；下载/核实缓存 /tmp/cluster-t2-verify/（会话临时目录，非 repo 内），未运行下载代码。
- commit 仅 add 本两文件（不 commit 4 个 models/10-audio-speech 修改文件、gitignored spec/.superpowers）。
