# cluster 维度设计 R3 — 训练作业编排与集群级容错 证据报告（2026-11-29）

任务：为 cluster 维度（第 5 维，K8S/Ray 平台编排层）章节设计核实「训练作业编排 + 集群级容错 + checkpoint 编排」的权威一手来源。访问日期统一 **2026-11-29**。所有 URL 当日实测可达；repo 记录 tag/HEAD；arXiv ID 经 export API + abs + HTML 三重核实；关键数值逐字引。

边界（只调查平台编排层）：弹性容错**算法**、checkpoint 间隔数学（Young/Daly）、并行策略归 training 7.3/7.4（已交付）；GPU 硬件故障**诊断语义**（XID/ECC）归 gpu 11.3（已交付）。本调查聚焦「硬件故障信号 → 集群编排动作」「作业 CRD 语义」「checkpoint 编排系统」「弹性编排接口」。

---

## 0. 结果摘要（影响章节设计的关键发现）

1. **Kubeflow 已改名 + 双轨**：`kubeflow/training-operator` 仓库 301 重定向到 `kubeflow/trainer`。v2（TrainJob/TrainingRuntime/ClusterTrainingRuntime，`trainer.kubeflow.org/v1alpha1`）是当前主线，最新 **v2.4.0**（2026-11-06）；v1（PyTorchJob 等）仍在维护，最新 **v1.9.4**（2026-11-28 前为 2026-08-18），文档归入 "Legacy Kubeflow Training Operator (v1)"。**v2 底层就是 JobSet**（go.mod 依赖 `sigs.k8s.io/jobset v0.13.0`）+ LeaderWorkerSet。
2. **Trainer v2 尚不支持 PyTorch 弹性**：torch 插件源码注释 `// TODO (andreyvelich): Add support for PyTorch elastic when JobSet supports Elastic Jobs.`（`pkg/runtime/framework/plugins/torch/torch.go:135`）。v2 用固定 `numNodes` + torchrun 静态 rendezvous（PET_* env）。**K8S 上弹性的现成编排路径仍是 v1 `elasticPolicy`（minReplicas/maxReplicas + HPA）或 Ray Train**，不是 v2。这是章节设计必须讲清的现状断层。
3. **JobSet 是分布式训练编排的事实底座**：`jobset.x-k8s.io/v1alpha2`，最新 **v0.13.1**（2026-11-18）。failurePolicy 五动作 + onJobFailureReasons + restartStrategy（Recreate/BlockingRecreate/InPlaceRestart）+ exclusive-topology + coordinator + successPolicy + startupPolicy/DependsOn。故障恢复调度吞吐 **290 pods/s @ 15k 节点**（v0.3.0+）。
4. **Horovod 已归档**：`horovod/horovod` 于 **2026-09-17 被 owner 归档（read-only）**，最新 release v0.28.1。Elastic Horovod 只能作历史/对照，不作前瞻推荐。
5. **「just-in-time checkpointing」不是 NVRx 的特性名**：任务清单把它归到 NVIDIA/nvidia-resiliency-ext，但 NVRx 仓库与文档（v0.3.0 与 v0.7.1 全文 grep）**均无此术语**。JIT checkpointing 实为 **Microsoft Research India 的 EuroSys 2024 论文**（DOI 10.1145/3627703.3650085，无 arXiv）。NVRx 的对应特性是 **local checkpointing（带复制）+ async checkpointing + InJob restart（ft_launcher）+ straggler detection**。章节不可把 JIT 误挂 NVRx。
6. **NVIDIA NVSentinel 是「GPU 故障信号 → cordon/drain/reset/reboot」的官方平台层方案**（任务清单未列，本轮新发现，强烈建议入章）：`NVIDIA/NVSentinel`，最新 **v1.33.0**（2026-11-23，周更节奏），HEAD 2026-11-28。DCGM 健康事件 → fault quarantine（cordon，CEL 规则 + 熔断）→ node drainer（按 namespace 驱逐模式）→ fault remediation（GPUReset CR 或 reboot）→ 回服务。最大部署 **>1,100 节点 / ~40,000 GPU**，每月数千万健康事件；GPU reset 秒级 vs reboot 分钟级。
7. **node-problem-detector 只报不治**：NPD（v1.37.0）把问题报成 Event（临时）/ NodeCondition（永久），**自身不做 cordon/drain**；治理由 remedy system 完成（Descheduler + TaintNodesByCondition + Cluster Autoscaler / mediK8S NHC + Poison-Pill / Cluster API MachineHealthCheck）。这是「信号 → 动作」分层的通用 K8S 范式，NVSentinel 是 GPU 专用实例。
8. **goodput 一手数字齐全**：MegaScale **>90% effective training time**（定义：迭代数×迭代时间/总时间）、检测+诊断 **<10 min**、从 checkpoint 追平 **<15 min**、**55.2% MFU @ 12,288 GPU**；Llama 3 **>90% effective training time**、54 天 **466 次中断（47 计划 + 419 意外）**、**~78% 硬件相关**、仅 **3 次**重大人工干预。Unicron（Alibaba）补充失败统计（top 5% 任务 **43.4%** 异常终止率）与恢复成本账。
9. **Llama 3「58.7% GPU issues」与 Table 5 行和对不上**：Table 5 GPU 类行求和 = 268/419 ≈ **64.0%**，而正文称 58.7%（≈246/419）。论文未说明 58.7% 的归类口径。**逐字引两者、标注张力，不擅自调和**（见 §9）。

---

## 1. 核实通道与网络 fallback

- **GitHub API**（`api.github.com/repos/...`、`/releases/latest`）：前 ~13 次 200，随后共享 IP 触发 **60/h 限流（403）**，reset ≈ 59 min。fallback：
  - latest tag → `github.com/<repo>/releases/latest` 的 302 `Location`（无 API 配额）。
  - release 列表/日期 → `github.com/<repo>/releases.atom`。
  - HEAD sha → `github.com/<repo>/commits/<branch>.atom`（entry id 末段即 sha）。
  - 源码 → **codeload tarball** `codeload.github.com/<repo>/tar.gz/refs/tags/<tag>`（raw.githubusercontent.com 实测 HTTP 000 被挡）。
- **arXiv**：export API 批量 200；Unicron 搜索触 **429** → fallback `arxiv.org/abs/ID` + `arxiv.org/html/ID`。JIT 论文 ti 搜索 0 结果（确无 arXiv）→ Microsoft Research  publication 页核实。
- **WebFetch**：microsoft.com 被挡（"Unable to verify domain"）→ curl 200。
- **grep**：统一 `/usr/bin/grep -F`/`-E`。HTML→text 用自建脚本 `/tmp/cluster-r3-scripts/h2t.py`（与下载内容目录隔离）。
- 下载/解压目录 `/tmp/cluster-r3-work/`（源码 `src/`），脚本另置 `/tmp/cluster-r3-scripts/`。

---

## 2. Repo@version 锚点表（全部 2026-11-29 实测）

| repo | branch | HEAD sha | HEAD 日期 | 最新 release | release 日期 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| kubeflow/trainer | master | 2a6010bb1313b18a31110086da8b8c17fb7c19df | 2026-11-27 | v2.4.0 | 2026-11-06 | v1 线最新 v1.9.4（2026-08-18）；training-operator 301→trainer |
| kubernetes-sigs/jobset | main | 38b07f19fc1e91d03670283fae6dead8dadad182 | 2026-11-23 | v0.13.1 | 2026-11-18 | API jobset.x-k8s.io/v1alpha2 |
| NVIDIA/nvidia-resiliency-ext | main | 64d2e629737b61fa3ee59f3378a113cbf8b04d4b | 2026-11-27 | v0.7.1 | 2026-11-25 | prerelease=False（正式）；实验性项目 |
| kubernetes/node-problem-detector | master | a2fc297fa347cc3f1992fe5ee603bfa48a912192 | 2026-11-28 | v1.37.0 | 2026-10-14 | GKE/AKS 默认 addon |
| horovod/horovod | master | （归档，未取 HEAD） | — | v0.28.1 | — | **2026-09-17 owner 归档 read-only** |
| ray-project/ray | master | e4462656e827790245c66d69e800cdfd8df0630a | 2026-11-27 | ray-2.60.1 | 2026-11-23 | docs.ray.io/en/latest = 2.60.1 |
| ByteDance-Seed/ByteCheckpoint | main | 6f00167c153f3e65a67240aaa5ef4850a1c740fd | 2026-02-02 | 无 git tag | — | version 0.0.3（setup.py / version.py）；NSDI 2025 |
| NVIDIA/NVSentinel | main | f052897803b79cf4ebbd9e9bdabddeff1d6329e4 | 2026-11-28 | v1.33.0 | 2026-11-23 | 周更（v1.30→v1.33 一月内）；需 GPU Operator dcgm.enabled=true |

PyTorch docs stable 实测重定向到 **2.15**（`pytorch.org/docs/stable/elastic/run.html` → `../../2.15/elastic/run.html`）。

仓库改名核实：`curl -s -o /dev/null -w "%{redirect_url}" https://github.com/kubeflow/training-operator/releases/latest` → `https://github.com/kubeflow/trainer/releases/latest`。

---

## 3. arXiv ID 逐字核实表

| arXiv ID | 版本 | 标题（逐字） | 第一作者 | 作者数 | published / updated | 核实通道 |
| --- | --- | --- | --- | --- | --- | --- |
| 2402.15627 | v1（仅 v1） | MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs | Ziheng Jiang | 32 | 2024-02-23 / 2024-02-23 | export API 200 + abs 200 + html 200 |
| 2407.21783 | v3 | The Llama 3 Herd of Models | Aaron Grattafiori | 561 | 2024-07-31 / 2024-11-23 | export API 200 + abs 200 + html 200 |
| 2407.20143 | v4 | ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development | Borui Wan | 12 | 2024-07-29 / 2025-04-02 | export API 200 + html 200；README 自证 NSDI 2025 |
| 2401.00134 | v1 | Unicron: Economizing Self-Healing LLM Training at Scale | Tao He | 7 | 2023-12-30 | export API 429 → abs 200（citation_author）+ html 200 |

Unicron 作者逐字（abs citation_author）：He, Tao / Li, Xue / Wang, Zhibin / Qian, Kun / Xu, Jingbo / Yu, Wenyuan / Zhou, Jingren（Alibaba）。注：WebSearch 摘要写 "Xia Li"，**以 abs 的 "Li, Xue" 为准**。

**JIT checkpointing（无 arXiv，单独核实）**：
- 标题（逐字）：Just-In-Time Checkpointing: Low Cost Error Recovery from Deep Learning Training Failures
- 作者：Tanmaey Gupta, Sanjeev Krishnan, Rituraj Kumar, Abhishek Vijeev, Bhargav Gulavani, Nipun Kwatra, Ramachandran Ramjee, Muthian Sivathanu（Microsoft Research India）
-  venue：European Conference on Computer Systems（EuroSys），April 2024；DOI **10.1145/3627703.3650085**
- 核实：arXiv ti 搜索 0 结果（确无 arXiv）；Microsoft Research publication 页 curl 200。

---

## 4. 机制清单（按调查项）

### 4.1 Kubeflow Training Operator v1 / Trainer v2

**v1 PyTorchJob CRD 语义**（源 `trainer-v1.9.4/pkg/apis/kubeflow.org/v1/{pytorch_types.go,common_types.go,pytorch_defaults.go}`，逐字）：
- `apiVersion: kubeflow.org/v1, kind: PyTorchJob`；`spec.pytorchReplicaSpecs` 是 `map[ReplicaType]*ReplicaSpec`（Master/Worker）。
- `ReplicaSpec`：`replicas`（默认 1）、`template`（PodTemplateSpec，其 restartPolicy 被 ReplicaSpec 覆盖）、`restartPolicy`。
- `RestartPolicy` 枚举：`Always / OnFailure / Never / ExitCode`。**PyTorchJob 默认 OnFailure**（`PyTorchJobDefaultRestartPolicy = RestartPolicyOnFailure`，defaulting 函数实测）。`ExitCode` 语义逐字：「1-127: permanent error, do not restart. 128-255: retryable error, will restart the pod.」
- `RunPolicy`：`cleanPodPolicy`（All/Running/None，默认 None）、`ttlSecondsAfterFinished`（默认 infinite）、`activeDeadlineSeconds`、`backoffLimit`、`schedulingPolicy`（minAvailable/queue/minResources/priorityClass/scheduleTimeoutSeconds，gang-scheduling）、`suspend`（默认 false）、`managedBy`（`kubeflow.org/training-operator` 或 `kueue.x-k8s.io/multikueue`，immutable）。
- `spec.nprocPerNode`（auto/cpu/gpu/int，默认 auto）。
- **`ElasticPolicy`**（v1 弹性编排接口）：`minReplicas`/`maxReplicas`、`rdzvBackend`（枚举 `c10d`/`etcd`/`etcd-v2`）、`rdzvPort`/`rdzvHost`/`rdzvId`/`rdzvConf`、`standalone`、`maxRestarts`、`metrics`（`[]autoscalingv2.MetricSpec`——**会创建 HPA**，注释「If not set, the HPA will not be created」）、`nProcPerNode`（**v1.7+ 废弃**，改用 spec.nprocPerNode）。
- 文档：legacy-v1/user-guides/pytorch.html 给出 Master replicas=1 / Worker replicas=3 / restartPolicy OnFailure 的 MNIST YAML；distributed-training.html 说明 operator 为 torchrun 注入 env。

**v2 Trainer 架构**（源 `trainer-v2.4.0`，docs trainer.kubeflow.org/en/latest）：
- 新 CRD：`TrainJob` + `TrainingRuntime`（namespace-scoped）+ `ClusterTrainingRuntime`（cluster-scoped），`trainer.kubeflow.org/v1alpha1`。
- `TrainJobSpec`：`runtimeRef`（apiGroup/kind/name）、`initializer`（dataset/model）、`trainer`（numNodes/numProcPerNode/image/command/resourcesPerNode）、`suspend`、`activeDeadlineSeconds`、`managedBy`（`trainer.kubeflow.org/trainjob-controller` 或 `kueue.x-k8s.io/multikueue`）。
- Runtime = 平台管理员维护的模板（`spec.mlPolicy` + `spec.template.spec.replicatedJobs`）；TrainJob 经 runtimeRef 复用。framework label `trainer.kubeflow.org/framework` 必需。
- **底层 JobSet + LeaderWorkerSet**（overview 逐字：「Kubeflow Trainer reuses existing Kubernetes-native building blocks like JobSet and LeaderWorkerSet」；go.mod `sigs.k8s.io/jobset v0.13.0`）。
- `MLPolicy`：PlainML（普通 K8s Job，numNodes 设 parallelism/completions）/ Torch（torchrun + 注入 PET_*）/ MPI（mpirun + OpenMPI + SSH）。
- Torch 插件注入 `PET_NNODES / PET_NPROC_PER_NODE / PET_NODE_RANK / PET_MASTER_ADDR / PET_MASTER_PORT`（constants.go 逐字）；`envInjection.targets` 可注入 init/sidecar（preflight）。**静态 numNodes，弹性是 TODO**（torch.go:135）。
- 生命周期：activeDeadlineSeconds 到期 → 终止 Pods + 删 JobSet + Failed(DeadlineExceeded)；suspend/resume 保留资源配置。
- 内置 ClusterTrainingRuntime：torch-distributed / deepspeed-distributed / jax-distributed / mlx-distributed / xgboost-distributed；BuiltinTrainer（TorchTune）：torchtune-llama3.2-1b/3b、torchtune-qwen2.5-1.5b。
- 调度集成：Kueue / Slurm Bridge / KAI Scheduler / Volcano / Coscheduling / DRA / Workload-Aware Scheduling。本地执行：Docker/Podman/local-process。
- **Kueue 集成**（kueue.sigs.k8s.io/docs/tasks/run/trainjobs/，逐字）：「The kueue.x-k8s.io/queue-name label is the only Kueue-specific addition needed」「Kueue will manage the lifecycle and admission of this TrainJob based on available quota」；workload priority 用 `kueue.x-k8s.io/priority-class` label；「Built on JobSet」「Native support for Kueue scheduling from the start」。

### 4.2 JobSet（kubernetes-sigs/jobset）

源 `jobset-v0.13.1/api/jobset/v1alpha2/jobset_types.go` + docs jobset.sigs.k8s.io：
- `apiVersion: jobset.x-k8s.io/v1alpha2`；`spec.replicatedJobs[*]`（name + template + replicas，默认 1）；Job 名 `<jobSetName>-<replicatedJobName>-<jobIndex>`；默认 Indexed completionMode + Pod restartPolicy OnFailure；headless service 自动建 DNS，Pod FQDN `<jobset>-<rj>-<jobIdx>-<podIdx>.<subdomain>`。
- **failurePolicy**：`maxRestarts`（必填）+ `restartStrategy` + `rules`（按序匹配，首条命中执行；无命中默认 RestartJobSet）。
  - 动作枚举（逐字）：`FailJobSet / RestartJobSet / RestartJobSetAndIgnoreMaxRestarts / RestartJob / RestartJobAndIgnoreMaxRestarts`。RestartJob 只重建失败 Job（每 ReplicatedJob 最多 1024 replicas）。
  - `restartStrategy` 枚举（v0.13.1 逐字）：`Recreate`（默认，删一个建一个）/ `BlockingRecreate`（先全删再建）/ `InPlaceRestart`（健康 Pod 原地重启 + 失败 Pod 重建，feature gate `InPlaceRestart`，webhook 强制 backoffLimit=max）。
  - `onJobFailureReasons`：`BackoffLimitExceeded / DeadlineExceeded / PodFailurePolicy`；`onJobFailureMessagePatterns`（RE2 正则）；`targetReplicatedJobs`。
  - **与 K8s podFailurePolicy 联动**：onExitCodes / onPodConditions（如 `DisruptionTarget`）。host-maintenance 示例逐字：「A pod eviction due to maintenance triggers a DisruptionTarget pod condition, which in turn triggers the job's podFailurePolicy. The JobSet's failure policy rule matches on the PodFailurePolicy reason and restarts the JobSet without counting it against maxRestarts.」
- **exclusive placement**：annotation `alpha.jobset.sigs.k8s.io/exclusive-topology: <topology-key>`（如 rack），1:1 job↔topology domain，独占该域。
- **coordinator**：`spec.coordinator`（replicatedJob/jobIndex/podIndex）→ 给所有 Job/Pod 打 `jobset.sigs.k8s.io/coordinator=<stable-endpoint>` label/annotation。
- **successPolicy**：operator All/Any + targetReplicatedJobs。**startupPolicy**：AnyOrder/InOrder（**已废弃 → DependsOn API**，Ready/Complete 依赖）。
- **activeDeadlineSeconds**：alpha，feature gate `JobSetActiveDeadlineSeconds`（默认关）；suspend 期间不计时；mutable。
- **Workload-Aware Scheduling**（alpha，gate `JobSetWorkloadAwareSchedulingAPI`）：编译 scheduling/v1alpha3 Workload + PodGroup（Gang-of-Gangs），top-level 与 per-ReplicatedJob 两模型互斥；sequenced startup 必须 per-ReplicatedJob。
- 其他：`suspend`、`managedBy`、`ttlSecondsAfterFinished`、`volumeClaimPolicies`；status `restarts`/`restartsCountTowardsMax`/`executionAttempts`/`terminalState`。
- **与 Training Operator 关系**：Trainer v2 把 TrainJob 编译成 JobSet；JobSet 提供 failure/success/startup/exclusive-placement 原语，Trainer 提供 ML 语义（runtime/mlPolicy/initializer）。
- 性能（overview 逐字）：「We have benchmarked scheduling throughput during failure recovery at 290 pods/second at a 15k node scale.」（v0.3.0+）；extended failure policy v0.6.0+「improve ML training goodput」；Kueue 集成 JobSet v0.2.3+ / Kueue v0.6.0+。

### 4.3 弹性训练编排接口（算法归 training，这里只接口）

**PyTorch elastic / torchrun**（pytorch.org/docs/2.15/elastic/{run,rendezvous,train_script}.html，逐字）：
- CLI：`--nnodes=min:max`（弹性）、`--max-restarts`、`--rdzv-id/--rdzv-backend/--rdzv-endpoint`、`--standalone`、`--nproc-per-node`（gpu/cpu/xpu/auto/int）。
- rendezvous backend：`c10d`（推荐，TCPStore，无第三方依赖）、`etcd-v2`、`etcd`（legacy，maintenance mode，将移除；需 etcd v2 API）。
- rendezvous 五性质（逐字摘要）：Barrier（≥min 节点 + 短等待，max 立即完成，overall timeout 不可重试）/ Exclusivity（late 节点只能 waiting，不能另起平行组）/ Consistency（rank 不稳定）/ Fault-tolerance（rendezvous 中崩溃自动 re-rendezvous）/ Shared KV store。
- **Failure Modes**（逐字）：「Worker failure: ... if k<=n workers fail all workers are stopped and restarted up to max_restarts.」「Agent failure: ... It is up to the job manager to fail the entire job (gang semantics) or attempt to replace the node.」「Node failure: Same as agent failure.」
- **Membership Changes**（逐字）：scale-down/up 均「all existing workers are stopped, a new WorkerGroup is formed, and all workers are started with a new RANK and WORLD_SIZE」。
- env：LOCAL_RANK/RANK/GROUP_RANK/ROLE_RANK/LOCAL_WORLD_SIZE/WORLD_SIZE/ROLE_WORLD_SIZE/MASTER_ADDR/MASTER_PORT/TORCHELASTIC_RESTART_COUNT/TORCHELASTIC_MAX_RESTARTS/TORCHELASTIC_RUN_ID。
- train script 契约：`load_checkpoint → initialize → train → save_checkpoint`；「On failures or membership changes ALL surviving workers are killed immediately. Make sure to checkpoint your progress.」；RANK 不稳定、WORLD_SIZE 不可硬编、homogeneous LOCAL_WORLD_SIZE。

**K8S 上弹性的编排路径**：
- Training Operator **v1 elasticPolicy**（§4.1）：minReplicas/maxReplicas + rdzvBackend + maxRestarts + HPA metrics。这是 K8S 原生弹性的现成 CRD 接口。
- Trainer **v2**：弹性 TODO（待 JobSet Elastic Jobs），当前固定 numNodes。
- **Ray Train elastic**（docs.ray.io/en/latest/train/user-guides/elastic-training.html，逐字）：`ScalingConfig(num_workers=(min,max))` + `FailureConfig(max_failures)`；「Ray Train always requests max_workers ... starts when min_workers is available」；失败「restarts with fewer workers ... attempts again to bring the worker group back up to max_workers」；resize 决策默认 **60s**（`elastic_resize_monitor_interval_s`）；KubeRay workerGroupSpecs `minReplicas/maxReplicas` + K8S 级 autoscaler（Cluster Autoscaler/Karpenter）；TPU 按整 slice 缩放。
- **Horovod elastic**（horovod.readthedocs.io/en/stable/elastic_include.html，**仓库已归档**）：`horovodrun -np 8 --min-np 4 --max-np 12 --host-discovery-script`；低于 min-np 暂停等待，`HOROVOD_ELASTIC_TIMEOUT` 默认 **600s**；blacklist + cooldown（`--blacklist-cooldown-range 10 100`，指数退避 exponent 2，默认无 cooldown）；`hvd.elastic.run` 装饰器 + `State.commit()/check_host_updates()` + `HostsUpdatedInterrupt`/`HorovodInternalError`；graceful removal；rendezvous 老 worker 优先 worker-0；需 Gloo（HOROVOD_WITH_GLOO=1），Horovod ≥0.20.0；可跑在 Ray autoscaler 上。

### 4.4 Checkpoint 编排系统（间隔数学归 training 7.4）

**ByteCheckpoint**（arXiv 2407.20143v4，NSDI 2025；repo ByteDance-Seed/ByteCheckpoint v0.0.3）：
- 定位（README 逐字）：framework-agnostic API（`bytecheckpoint.save/load`）、**load-time checkpoint resharding**（任意新并行配置免手工 resharding 脚本）、优化 I/O（async + parallel I/O、pinned memory D2H、load-balanced、decomposed tensor representation）、工具集（merge/convert/modify/inspect）。
- 建于 PyTorch DCP（commit 80c07df）之上；部署于「industrial AI platform with tens of thousands of GPUs」。
- 关键数值（论文逐字，见 §5）：stall 平均降 54.20×（范围 12.13×–161.50×）；save 最高 9.96× / load 最高 8.80×；端到端 save 平均 6.05× / load 3.88×；ETTR 定义；6 个月 resharding 需求 1,870/13,080/19,844。

**NVIDIA nvidia-resiliency-ext（NVRx）**（repo v0.7.1；docs nvidia.github.io/nvidia-resiliency-ext）：
- 四组件（README 逐字）：Fault Tolerance（**InJob restart**，section-based hang detection + coordinated worker restart，经 `ft_launcher`）、Async Checkpointing、Local Checkpointing、Straggler Detection（`attribution.straggler`）。
- **Local Checkpointing**（docs/source/checkpointing/local）：`LocalCheckpointManager` + `TensorAwareStateDict`；每节点存本地 SSD/RAM disk；同步/异步；可选**复制**（`CliqueReplicationStrategy`，replication_factor + replication_jump）以抗节点故障；`find_latest`/`load` 自动取回缺失 part。
- **Async Checkpointing**：`save_state_dict_async_plan → PendingSave → save_state_dict_async_finalize`；persistent async worker（spawn 替 fork）；CPU shm D2H 实验路径。
- **ft_launcher 节点健康检查接口**（services.rst）：可选 node-local health check service（`nvhcd`-兼容，BCM/Slurm prolog/epilog），`--ft-node-health-check-endpoint unix:///var/run/nvhcd.sock`；返回 `failed_checks` 数组判健康；默认 args `["--no-slurm","--group","prolog","epilog","logs","gpu"]`。
- v0.7.x 重大变更（release-notes 逐字）：**inprocess restart 移除**（`nvidia_resiliency_ext.inprocess` 包删除，改 InJob via ft_launcher）；`ptl_resiliency` 移除；YAML config 移除（`--ft-cfg-path` 不再接受）；要求 **Python≥3.11、PyTorch≥2.9.0、CUDA≥12.8、NVML≥535（GPU health check 需 570）、TE≥2.5**。
- **「just-in-time checkpointing」术语不在 NVRx**（v0.3.0/v0.7.1 全树 grep 仅 categories.json 的 JIT-compiler 故障分类，与 checkpoint 无关）。JIT 是 Microsoft EuroSys'24 论文（§3）。**章节设计勿误挂**。
- 项目状态（README 逐字）：「still experimental and under active development ... expect frequent updates and breaking changes」。

**分布式 checkpoint 存储路径（带宽账一手）**：
- MegaScale §4.4（逐字）：两阶段——GPU→host memory（pinned memory + 序列化优化，「reduced to several seconds」借 PCIe 带宽）→ 后台异步写 **HDFS**；恢复时同一 DP group 共享 partition，「designate a single worker in the group to read the shared state partition from HDFS ... broadcasts ... reducing the load linearly」。
- Llama 3 §3.3.1 Storage（逐字）：**Tectonic** 分布式文件系统，「240 PB of storage out of 7,500 servers equipped with SSDs ... sustainable throughput of 2 TB/s and a peak throughput of 7 TB/s」；「highly bursty checkpoint writes that saturate the storage fabric for short durations」；「Checkpointing saves each GPU's model state, ranging from 1 MB to 4 GB per GPU」。
- ByteCheckpoint：多存储后端 + 异步并行 I/O（对象存储/并行文件系统抽象）。
- （Young/Daly 间隔公式、14N 字节账、MTBF 账已在 training 7.4 §2/§6 交付，这里只引存储带宽与编排系统，不重推数学。）

### 4.5 集群级故障检测 → 编排动作（平台层；XID/ECC 语义归 gpu 11.3）

**node-problem-detector（NPD，v1.37.0）**（README 逐字）：
- 定位：「make various node problems visible to the upstream layers」；DaemonSet/standalone；GKE 默认 addon、AKS Linux Extension。
- Problem API：「NodeCondition: Permanent problem that makes the node unavailable for pods」「Event: Temporary problem ... informative」。
- Problem daemons：SystemLogMonitor（KernelDeadlock/ReadonlyFilesystem/FrequentKubeletRestart/FrequentDockerRestart/FrequentContainerdRestart）、**CustomPluginMonitor**（用户脚本，例 NTPProblem——**DCGM 检查可插此处**）、HealthChecker（KubeletUnhealthy/ContainerRuntimeUnhealthy）、SystemStatsMonitor。
- Exporters：Kubernetes（Event+NodeCondition）/ Prometheus / Stackdriver。
- **NPD 只报不治**。Remedy Systems（README 逐字）：
  - **Descheduler** strategy RemovePodsViolatingNodeTaints（需 TaintNodesByCondition）+ **Cluster Autoscaler** 终止 drained 节点。
  - **mediK8S**：Node Health Check Operator（NHC）监控 condition，经 Remediation API 委托外部 remediator；**Poison-Pill** reboot 节点 + 重调 stateful workload；NHC 支持「conditionally remediating if the cluster has enough healthy capacity, or manually pausing」。
  - **Cluster API MachineHealthCheck** 治理 unhealthy Machine。

**NVIDIA NVSentinel（v1.33.0，本轮新发现，GPU 专用官方方案）**（docs.nvidia.com/nvsentinel + repo README，逐字）：
- 定位：「GPU fault detection and remediation system for Kubernetes ... cordons faulty nodes, drains workloads, and starts break-fix workflows ... without human intervention」。
- 流水线模块：health monitors（GPU/syslog/CSP/K8s-object）→ gRPC → platform connectors（验证 + 持久化 + 更新 node condition）→ **fault quarantine**（CEL 规则 cordon + **熔断防大规模误隔离**）→ **node drainer**（按 namespace 驱逐模式：immediate / allow-completion / delete-after-timeout）→ **fault remediation**（drain 后建 maintenance CR：**GPU reset 或 node reboot** + 收诊断日志）→ 回服务。
- **GPU health monitor**：经 **DCGM** 监控，poll 默认 **15s**（`gpu-health-monitor.dcgm.pollIntervalSeconds`）；health watches：Memory（SBE/DBE ECC）/ Thermal / PCIe replay / Power / InfoROM / NVLink；**fatal 判据逐字**：「A health event is fatal when the recommended action for its DCGM error code is not NONE」；incident suppression + probe watchdog（GpuDcgmUnresponsive）；DCGM 3.x 支持已移除。
- **Preflight**（可选）：mutating webhook 在 Pod admission 注入 GPU 诊断 init container，坏硬件在 workload 启动前发现；gang discovery。
- **GPU reset**（逐字）：「A reset reduces the remediation time from minutes (reboot) to seconds (reset). The other GPUs on the node stay operational.」
- 规模（逐字）：「The largest clusters that run NVSentinel have more than 1,100 nodes and approximately 40,000 GPUs ... processes tens of millions of health events each month. NVIDIA internal deployments run with full remediation enabled by default.」
- 部署：AWS/GCP/Azure/OCI；datastore MongoDB/PostgreSQL；**默认仅 health monitoring（安全）**，quarantine/drainer/remediation 经 Helm 渐进开启；需 **GPU Operator `dcgm.enabled=true`（DCGM standalone，NVSentinel 直连 DCGM 而非 dcgm-exporter）** + cert-manager。
- 验证架构：Volta(V100)/Ampere(A100)/Hopper(H100,H200)/Ada(L4,L40,L40S)/Blackwell(B200,B300,GB200,GB300,RTX Pro 6000)。
- 集成：NPD 集成、外部 health detector、drain plugin、custom remediation。

**DCGM 健康监控接口**（docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html；诊断语义归 gpu 11.3）：
- 工作流分层（逐字）：「Core field watches collect ... Health converts ... into warning or failure incidents that can be polled. Policy watches a smaller set ... can notify a listener or request an action ... Diagnostics run active tests when the target hardware can be taken out of ordinary service.」
- health watch flags：`p`(PCIe)/`m`(memory)/`i`(InfoROM)/`t`(thermal+power)/`n`(NVLink)/`d`(driver)/`e`(IMEX)；`dcgmi health --set pmitnd --group <id>`。
- 平台层要点：DCGM health/policy 产出信号 → NPD CustomPlugin 或 NVSentinel GPU health monitor 消费 → cordon/drain/reset。dcgm-exporter 仅导出 metrics（Prometheus），治理需上层。

**Straggler 检测（编排侧）**：
- MegaScale §5.1：CUDA event monitor 记录各 rank 关键段执行时间，heat-map 揭示「approximately 0.5%」机器显著慢；剔除后 peak MFU 一致。§6.3：某 host forward 慢 ~10% → 剔除后 MFU +0.7%。
- Llama 3 §3.3.4：「Even a single straggler can slow down thousands of other GPUs ... tools to prioritize potentially problematic communications from selected process groups ... investigating just a few top suspects」。NCCL flight recorder（ring buffer 记 collective metadata + stack trace，watchdog/heartbeat timeout 自动 dump）。
- NVRx Straggler Detection：监控各 rank GPU/CPU 性能，识别慢 rank。

### 4.6 训练 goodput / 利用率账（一手披露）

- **MegaScale**（§6.3 逐字）：「over 90% of the exceptions ... automatically detected, located, and recovered ... The average time required for detecting failure and executing diagnostic tests is less than 10 minutes. Moreover, the system can catch up to the training progress prior to the crash within 15 minutes from the latest checkpoints, maintaining over 90% effective training time rate, which is calculated as the number of iterations multiplied by the iteration training time, divided by the total training time.」
- **Llama 3**（§3.3.4 逐字）：「we achieved higher than 90% effective training time ... The effective training time measures the time spent on useful training over the elapsed time.」
- **ByteCheckpoint**（§1 逐字）：ETTR「calculated as the ratio between the productive training time and the wallclock time of a job」（引 MegaScale）。
- **Unicron**（Alibaba，§2.2/§1）：top 5% 资源密集任务异常终止率 **43.4%**；transient faults 占 **73%**；hardware faults 需 node drainage 占 **37%**；人工恢复 downtime 示例 **68 min**（30 hang + 9 resubmit + 14 env/CUDA + 15 recompute）；128-GPU 集群训练效率最高 **1.9×**；「a mere 2% downtime can lead to throughput losses that are threefold or greater」。
- 口径辨析：MegaScale/Llama3/ByteCheckpoint 的 effective training time / ETTR 即集群级 goodput（有用训练时间/总时间）；MFU（55.2%/38-43%）是算力利用率，与 goodput 不同维度，章节须区分。

---

## 5. 关键数值逐字引（带出处）

**MegaScale（arXiv 2402.15627v1）**
- Abstract：「MegaScale achieves 55.2% Model FLOPs Utilization (MFU) when training a 175B LLM model on 12,288 GPUs, improving the MFU by 1.34× compared to Megatron-LM.」
- §6.2：「This run uses more than 10,000 GPUs and lasts for several weeks ... we experience training restarts over 100 times ... over 90% of software and hardware faults are automatically identified and fixed.」
- §6.3：检测+诊断「less than 10 minutes」；追平「within 15 minutes from the latest checkpoints」；「over 90% effective training time rate」（定义见 §4.6）；计算 straggler「approximately 10% more time to execute the same forward computations ... approximate 0.7% improvement in MFU」。
- §5.1：「a minor fraction of machines (approximately 0.5%) exhibit substantially slower performance」。
- §6：「As of September 2023, the largest AI cluster in our production for LLM training contains more than 10,000 NVIDIA Ampere GPUs.」

**Llama 3（arXiv 2407.21783v3，§3.3）**
- §3.3.4：「During a 54-day snapshot period of pre-training, we experienced a total of 466 job interruptions. Of these, 47 were planned interruptions ... The remaining 419 were unexpected interruptions, which are classified in Table 5.」
- 「Approximately 78% of the unexpected interruptions are attributed to confirmed hardware issues ... or suspected hardware-related issues like silent data corruption and unplanned individual host maintenance events. GPU issues are the largest category, accounting for 58.7% of all unexpected issues. Despite the large number of failures, significant manual intervention was required only three times during this period, with the rest of issues handled by automation.」
- **Table 5**（Component / Category / Count / %）：Faulty GPU/GPU/148/30.1%；GPU HBM3 Memory/GPU/72/17.2%；Software Bug/Dependency/54/12.9%；Network Switch/Cable/Network/35/8.4%；Host Maintenance/Unplanned Maintenance/32/7.6%；GPU SRAM Memory/GPU/19/4.5%；GPU System Processor/GPU/17/4.1%；NIC/Host/7/1.7%；NCCL Watchdog Timeouts/Unknown/7/1.7%；Silent Data Corruption/GPU/6/1.4%；GPU Thermal Interface + Sensor/GPU/6/1.4%；SSD/Host/3/0.7%；Power Supply/Host/3/0.7%；Server Chassis/Host/2/0.5%；IO Expansion Board/Host/2/0.5%；Dependency/Dependency/2/0.5%；CPU/Host/2/0.5%；System Memory/Host/2/0.5%。（合计 419，实测求和核对一致。）
- §3.3.1 Compute：「up to 16K H100 GPUs, each running at 700W TDP with 80GB HBM3 ... Grand Teton ... eight GPUs and two CPUs ... NVLink ... scheduled using MAST」。
- §3.3.1 Storage：Tectonic「240 PB ... 7,500 servers ... SSDs ... sustainable throughput of 2 TB/s and a peak throughput of 7 TB/s」；checkpoint「1 MB to 4 GB per GPU」。
- §3.3.1 Network：RoCE「400 Gbps」；「24K GPUs」（脚注：仅用 up to 16K）；三层 Clos；pod「3,072 GPUs with full bisection bandwidth」；aggregation「oversubscription ratio of 1:7」。
- §3.3.2 GPU utilization：「overall BF16 Model FLOPs Utilization (MFU) ... of 38-43%」；Table 4：8,192 GPU(TP8/CP1/PP16/DP64)→430 TFLOPs/43%；16,384(DP128)→400/41%；16,384(CP16,seq131072)→380/38%。
- §3.3.4 环境：「diurnal 1-2% throughput variation based on time-of-day」；功耗「instant fluctuations ... on the order of tens of megawatts」。

**ByteCheckpoint（arXiv 2407.20143v4）**
- Abstract：「reduces runtime checkpoint stalls, achieving an average reduction of 54.20×. For saving and loading times ... improvements of up to 9.96× and 8.80×, respectively.」
- §1：「improvements ranging from 12.13× to 161.50× in terms of checkpoint stalls reduction, making the end-to-end checkpoint saving and loading procedures 6.05× and 3.88× faster on average, respectively.」
- §2.2：6 个月 resharding「1,870 instances ... during pre-training resumption, 13,080 due to cross-stage reconfiguration, and 19,844 for running evaluation tasks」。
- §3：「built upon DCP (commit hash: 80c07df)」。

**Unicron（arXiv 2401.00134v1）**
- §2.2：「the most resource-intensive tasks—representing the top 5%—exhibit a startling 43.4% rate of abnormal terminations」。
- §1：「transient faults, which constitute 73% of all errors」；「hardware faults—which precipitate the need for node drainage in 37% of cases」；downtime「68 minutes」（30+9+14+15）；「Deployed on a 128-GPU distributed cluster ... up to a 1.9× improvement in training efficiency」。

**NVSentinel（docs + repo，2026-11-29）**
- overview：「more than 1,100 nodes and approximately 40,000 GPUs ... tens of millions of health events each month」；「detection, quarantine, drain, and remediation ... typically complete in minutes」。
- gpu-health-monitor：poll 默认 15s；fatal = recommended action ≠ NONE。
- GPU reset：「from minutes (reboot) to seconds (reset)」。

**JobSet（docs overview）**：「290 pods/second at a 15k node scale」（failure recovery，v0.3.0+）。

**Horovod（elastic docs）**：`HOROVOD_ELASTIC_TIMEOUT` 默认 600s；blacklist cooldown 指数退避 exponent 2。

**Ray Train（docs）**：`max_failures` 默认 0（禁用），-1 无限；elastic resize 默认 60s。

---

## 6. 证据等级建议（待 cluster spec §4 锁定口径）

STYLE_GUIDE §6 五标签：[A]=paper+official repo+open weights 三者齐；[B]=有 paper 无官方代码；[C]=闭源仅 blog/card/媒体；[W]=开放权重+config 无 paper；教学参照=无 paper 教学 repo。gpu 维度细化：官方硬件规格 [C]「官方规格披露·一手权威」、无 paper 官方 repo 教学参照（官方实现）、paper+code [A]。**cluster 锚点多为平台软件（无 paper）与系统论文（无 open weights 概念），建议沿 gpu 细化口径**：

| 锚点 | 建议等级 | 理由 |
| --- | --- | --- |
| Kubeflow Trainer v1/v2、JobSet、NPD、Ray Train、NVRx、NVSentinel、PyTorch elastic、DCGM health | 教学参照（官方实现）+ 官方 docs 一手 | 官方 repo + 官方 docs，无 paper；CRD/docs 语义为官方一手披露（可类比 gpu [C] 官方规格口径，由 cluster spec 裁定标签） |
| Horovod elastic | 教学参照（官方实现，已归档） | 同上 + 归档状态须注明 |
| MegaScale | [B] | arXiv paper，ByteDance 内部系统**无官方开源 code**（paper 未链接 repo） |
| Llama 3 | [A]（模型锚点）；infra 统计为 paper 披露 | paper+repo+open weights 齐；§3.3 infra 数字属论文披露，引用按 paper |
| ByteCheckpoint | [A]（系统锚点，open weights 判据 N/A） | arXiv(NSDI'25) + 官方 repo ByteDance-Seed/ByteCheckpoint；系统类 paper+code 即 [A]（沿 gpu 口径） |
| Unicron | [B]（code 未核实） | arXiv paper；官方开源 code 本轮未核实，暂 [B]，若找到官方 repo 升 [A] |
| JIT checkpointing | [B]（无 arXiv） | EuroSys'24 正式 paper（ACM DOI），无 arXiv、code 未核实；按 [B] + 原始出处（DOI） |

注：本表为**建议**，cluster spec §4 须正式裁定平台软件锚点的标签口径（教学参照 vs [C]），避免 evaluator 逐字读 STYLE_GUIDE §6 [A] 三者齐时把官方实现误判。

---

## 7. 章节设计要点

1. **作业编排 CRD 演进线**：PyTorchJob(v1) → TrainJob+Runtime(v2) → 底座 JobSet。讲清 v1 replicaSpecs/restartPolicy(ExitCode 1-127/128-255)/runPolicy/elasticPolicy 与 v2 runtimeRef/mlPolicy/numNodes 的映射（migration 指南有 PyTorchJob→TrainJob 逐字段示例）。**v2 弹性缺位（TODO）是必讲的现状断层**。
2. **JobSet 作为分布式训练编排原语层**：failurePolicy 五动作 + onJobFailureReasons + podFailurePolicy(DisruptionTarget) 联动 + restartStrategy(Recreate/BlockingRecreate/InPlaceRestart) + exclusive-topology + coordinator + success/startup。用 host-maintenance 示例讲「驱逐信号 → 不计 maxRestarts 重启」。290 pods/s@15k 节点作规模化恢复锚点。
3. **弹性编排接口对比表**：torchrun(min:max/rdzv/max-restarts) × {v1 elasticPolicy+HPA, Ray Train num_workers=(min,max)+autoscaler, Horovod elastic(已归档)}。强调「弹性算法归 training，这里只编排接口」；membership change → 全 worker 重启 → checkpoint 恢复的编排语义。
4. **checkpoint 编排系统章**：ByteCheckpoint（load-time resharding + async + pinned D2H，54.20× stall 降）× NVRx（local+replication / async / InJob ft_launcher）× 存储路径（MegaScale HDFS 两阶段 + DP-group 单读广播；Llama3 Tectonic 2TB/s  sustained/7TB/s peak、1MB-4GB/GPU）。**JIT 单独作 Microsoft EuroSys'24 概念，不挂 NVRx**。间隔数学指针 training 7.4。
5. **故障信号 → 编排动作分层章**（cluster 与 gpu 11.3 的接口章）：DCGM health/policy（信号源，语义指针 gpu 11.3）→ NPD（Event/NodeCondition，只报不治）→ remedy（Descheduler/mediK8S NHC+Poison-Pill/Cluster API MHC）；GPU 专用整链 NVSentinel（DCGM→quarantine cordon→drain→GPUReset/reboot→回服务，15s poll、fatal=action≠NONE、熔断、1100 节点/40k GPU）。straggler 检测（MegaScale CUDA event 0.5%、Llama3 flight recorder、NVRx）。
6. **goodput 账章**：effective training time/ETTR 定义（MegaScale 迭代式 vs Llama3 有用时间/elapsed）；>90% 两家一手；MegaScale <10min 检测/<15min 追平；Llama3 466/419/78%/3 次人工 + Table 5 全表；Unicron 43.4%/73%/37%/68min/1.9× 作恢复成本账。区分 goodput vs MFU。
7. **多租户/队列接口**（与 cluster 其它章衔接）：Kueue queue-name label + quota admission + workload priority + MultiKueue(managedBy)；gang-scheduling（v1 schedulingPolicy.minAvailable / v2 Kueue/Volcano/Coscheduling / JobSet Workload-Aware PodGroup）。

---

## 8. 与 training/gpu 已交付内容的边界（读节标题核对）

- **training 7.3**（03-training-stability.md）：§2.4 硬件触发 SDC 与故障统计口径、§6 各家稳定性记录——已含故障统计的**训练稳定性视角**。cluster R3 的 Llama3/MegaScale 统计侧重**编排恢复动作与 goodput 账**，与 7.3 互补不重复（7.3 讲 spike/干预，cluster 讲中断→cordon/drain/restart 编排）。
- **training 7.4**（04-checkpointing-and-resumption.md）：§2 字节账 14N、§3 分布式 checkpoint 保存/加载并行度解耦、§4 写盘 stall 与异步 checkpoint、§6 MTBF 账与最优间隔（Young/Daly）——**checkpoint 数学与异步原理已交付**。cluster R3 只引**编排系统与存储带宽一手**（ByteCheckpoint/NVRx/HDFS/Tectonic），不重推 14N/Young/Daly。
- **gpu 11.3**（03-faults-reliability.md）：§3 ECC、§4 XID 分类、§5 GPU 故障模式、§6 NVLink/IB 计数器、§7 DCGM diag/nvidia-smi/repair flags/recovery actions、§8 预防维护——**硬件诊断语义已交付**。cluster R3 接「信号之后」：DCGM health 信号 → NPD/NVSentinel → cordon/drain/reset/reboot 的**平台编排动作**，XID/ECC 语义指针 gpu 11.3，不重述码表。

---

## 9. 不确定项 / 开放问题

1. **Llama3「58.7% GPU issues」口径张力**：Table 5 GPU 类行（Faulty GPU 148 + HBM3 72 + SRAM 19 + System Processor 17 + SDC 6 + Thermal 6）= **268/419 ≈ 64.0%**，与正文 58.7% 不符。58.7% ≈ **246/419**（148+72+19+7=246，即 Faulty GPU+HBM3+SRAM+NCCL Watchdog），但论文未说明归类。**建议章节逐字引正文 58.7% + 附 Table 5 全表 + 脚注标注口径未明，不擅自调和**。「~78% 硬件」≈ 324/419=77.3%（GPU 268+Network 35+Host 21，不含 unplanned maintenance 32/software 54/NCCL 7/dependency 2）；若含 maintenance 32 则 356/419=85%，正文「confirmed or suspected」措辞与 78% 的精确集合需同样谨慎。
2. **JIT 术语归属**：任务清单把 just-in-time checkpointing 归 NVRx，实测 NVRx 无此术语；JIT 是 Microsoft EuroSys'24 论文。**需向设计方确认是否调整章节表述**（NVRx 用 local+async，JIT 作独立概念）。
3. **Trainer v2 弹性时间线**：torch.go:135 TODO 无里程碑；JobSet "Elastic Jobs" 未在 v0.13.1 落地。章节须注明「截至 2026-11-29 v2 弹性未支持」，避免把 v1 elasticPolicy 能力误植 v2。
4. **NVRx v0.7.1 release-notes 标 "(Unreleased)"** 但 GitHub release prerelease=False、published 2026-11-25——文档滞后；引用以 GitHub release 元数据为准，注明 notes 头部未更新。inprocess/ptl_resiliency/YAML 已移除，旧教程失效。
5. **NVSentinel 版本快速迭代**（v1.0.0→v1.33.0 周更），章节锚定 v1.33.0 + HEAD，注明实验性/快速演进；issue #1748（DCGM 卡死致 health monitor 反复 liveness-kill、ECC 降级漏报）作已知局限可选引。
6. **JobSet docs 站反映 main**（含 alpha：InPlaceRestart/Workload-Aware/DependsOn/activeDeadlineSeconds），released v0.13.1 源码已含但多受 feature gate 约束；章节须区分 alpha vs 默认开启（Recreate 默认、InPlaceRestart 需 gate）。
7. **ByteCheckpoint repo 无 git tag**，version 0.0.3 来自 setup.py/version.py；HEAD 2026-02-02 后活跃度低；引用以 main HEAD + version.py 为准。
8. **MegaScale 仅 arXiv v1**（无 v2），NSDI'24 正式版可能微调；引用锚 arXiv v1，注明版本。
9. **Unicron 官方 code 未核实**（暂 [B]）；作者 "Xue Li"（abs）vs 搜索摘要 "Xia Li"，以 abs 为准。
10. **cluster spec §4 证据口径未定**：平台软件锚点（无 paper 官方 repo+docs）用 教学参照 还是 [C]，需 spec 裁定（§6 建议沿 gpu 细化）。

---

## 10. 引用 URL 清单（全部 2026-11-29 实测可达）

官方 docs：
- https://trainer.kubeflow.org/en/latest/（overview/index、operator-guides/{runtime,migration,ml-policy}、user-guides/{pytorch,trainjob-lifecycle}、legacy-v1/{overview,user-guides/pytorch,reference/distributed-training}）
- https://www.kubeflow.org/docs/components/trainer/（→ trainer.kubeflow.org）
- https://jobset.sigs.k8s.io/docs/{overview,concepts,tasks/failure_policy,reference/jobset.v1alpha2}/
- https://pytorch.org/docs/2.15/elastic/{run,rendezvous,train_script,agent}.html、distributed.elastic.html（stable→2.15）
- https://docs.ray.io/en/latest/train/user-guides/{fault-tolerance,elastic-training}.html（=2.60.1）
- https://horovod.readthedocs.io/en/stable/elastic_include.html
- https://nvidia.github.io/nvidia-resiliency-ext/（checkpointing/local/index、fault_tolerance/index）
- https://docs.nvidia.com/nvsentinel/getting-started/overview、components/gpu-health-monitor
- https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html
- https://kueue.sigs.k8s.io/docs/tasks/run/trainjobs/

GitHub repo（tag/HEAD 见 §2）：
- https://github.com/kubeflow/trainer（v2.4.0 / v1.9.4；training-operator 301→此）
- https://github.com/kubernetes-sigs/jobset（v0.13.1）
- https://github.com/NVIDIA/nvidia-resiliency-ext（v0.7.1）
- https://github.com/kubernetes/node-problem-detector（v1.37.0）
- https://github.com/horovod/horovod（v0.28.1，归档）
- https://github.com/ray-project/ray（ray-2.60.1）
- https://github.com/ByteDance-Seed/ByteCheckpoint（main，v0.0.3）
- https://github.com/NVIDIA/NVSentinel（v1.33.0）

arXiv / 论文：
- https://arxiv.org/abs/2402.15627（MegaScale v1）+ html/2402.15627v1
- https://arxiv.org/abs/2407.21783（Llama 3 v3）+ html/2407.21783v3
- https://arxiv.org/abs/2407.20143（ByteCheckpoint v4）+ html/2407.20143v4
- https://arxiv.org/abs/2401.00134（Unicron v1）+ html/2401.00134v1
- https://www.microsoft.com/en-us/research/publication/just-in-time-checkpointing-low-cost-error-recovery-from-deep-learning-training-failures/（JIT，EuroSys'24，DOI 10.1145/3627703.3650085）
- https://dl.acm.org/doi/10.1145/3627703.3650085（JIT DOI）

源码走读锚点（codeload tarball，tag  pinned）：
- trainer v2.4.0：pkg/apis/trainer/v1alpha1/trainjob_types.go、pkg/runtime/framework/plugins/torch/torch.go:135（elastic TODO）、pkg/constants/constants.go（PET_*）、go.mod（jobset v0.13.0）
- trainer v1.9.4：pkg/apis/kubeflow.org/v1/{pytorch_types.go,common_types.go,pytorch_defaults.go}
- jobset v0.13.1：api/jobset/v1alpha2/jobset_types.go（FailurePolicy/JobSetRestartStrategy/DependsOn/Coordinator）
- nre v0.7.1：docs/source/{checkpointing/local,fault_tolerance}/*.rst、docs/source/release-notes.md、README.md
- npd v1.37.0：README.md（Problem API / Remedy Systems）
- bc main：setup.py / bytecheckpoint/version.py（0.0.3）、README.md
- nvs main：README.md（GPU Operator dcgm.enabled / NVSENTINEL_VERSION=v1.33.0）、组件目录（fault-quarantine/node-drainer/fault-remediation/gpu-reset/preflight）
