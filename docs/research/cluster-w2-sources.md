# cluster W2 research pass — P3/P4 证据记录（2026-11-29）

任务：cluster 维度 W2（P3 训练作业编排与容错 3.1-3.4，3.3【重】 + P4 Ray 集群与 RL 编排 4.1-4.4，共 8 章）research pass。汇设计期 r3/r4 报告关键锚点 + W2 补核销 P3/P4 章级 ⟨verify⟩（指定项：Trainer v2.4.0 TrainJob / v1.9.4 PyTorchJob 无 successPolicy / v2 弹性断层 torch.go:135、JobSet v0.13.1 failurePolicy.restartStrategy 三档、NVRx v0.7.1 特性≠JIT（Microsoft EuroSys'24 DOI 10.1145/3627703.3650085）、ByteCheckpoint 2407.20143 NSDI'25、NVSentinel v1.33.0、NPD kubernetes/org、KubeRay kuberay-project v1.8.0 四 CRD、verl v0.9.1 RayResourcePool、AReaL areal-project v2.1.1 2.0 微服务、OpenRLHF v0.12.0 weight_transfer API、TransferQueue AsyncFlow 2507.01663、MegaScale 2402.15627 / Unicron 2401.00134、SandboxFusion lite）。

- 主来源：`docs/research/cluster-design-r3-training-orchestration.md`（334 行）/ `cluster-design-r4-rl-cluster.md`（634 行），均 2026-11-29 一手核实；SandboxFusion 隔离原语另见 `cluster-design-r6-sandbox.md` §7.1（同日一手）。spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 P3/P4 大纲 + 附录 verified 锚点汇总。
- **W2 补核日期统一 2026-11-29**：指定项全部 fresh 一手重核（GitHub API releases/latest + contents API 源码逐字 / 官方 docs curl + 原文提取 / arXiv export API 批量 / Crossref DOI 元数据），不凭记忆、不只看报告转述。r3/r4 同日已核的非指定项（数值/机制细节）明确标注「采信报告」（§1.4）。
- **Ruling（ledger 2026-11-29）**：writer 阶段（T2-T5 并行）**不改 `cluster/references.md`**（避 race）；本 pass 全部锚点已在 W0 种入 102 条，**无需新增条目**（唯一条件性新锚 areal-2-report 见 §5），修正/增补 flag 列表留 T7 closeout 回写（§5）。
- 产出：本文件（唯一）。未派 subagent；未改任何已有文件；未 git commit --amend。

## 1. r3/r4 关键锚点汇总（W2 范围）

### 1.1 repo@version（W2 当日 GitHub API releases/latest 重核，除注明外）

| repo | tag | release 发布 | W2 核实通道 | 备注 |
| --- | --- | --- | --- | --- |
| kubeflow/trainer | **v2.4.0**（v2 主线） | 2026-11-06 | API 200 | v1 线最新 **v1.9.4**（2026-08-18，r3；W2 contents ?ref=v1.9.4 解析 200）；training-operator 301→trainer；HEAD 2a6010bb（r3，pushed 2026-11-27 复核吻合） |
| kubernetes-sigs/jobset | **v0.13.1** | 2026-11-18 | API 200 | API jobset.x-k8s.io/v1alpha2；HEAD 38b07f19（r3） |
| NVIDIA/nvidia-resiliency-ext | **v0.7.1** | 2026-11-25 | API 200（prerelease=False） | HEAD 64d2e629（r3）；实验性项目 |
| NVIDIA/NVSentinel | **v1.33.0** | 2026-11-23 | API 200 | 周更节奏，W2 复核仍当前最新（无 v1.34）；HEAD f0528978（r3） |
| kubernetes/node-problem-detector | **v1.37.0** | 2026-10-14 | API 200 | **org=kubernetes**（kubernetes-sigs 404，W2 API 复核）；HEAD a2fc297f（r3） |
| kuberay-project/kuberay | **v1.8.0** | **2026-11-26**（W2 新 pin） | API 200 | **org 漂 ray-project→kuberay-project**（W2 API -L 复核 eff=repositories/308444913）；四 CRD 含 RayCronJob（ray/v1） |
| verl-project/verl | **v0.9.1** | 2026-09-20 | API 200 | **volcengine→verl-project**（W2 -L 复核 eff=repositories/881221486）；tag 1876b06d / HEAD 22a8903（r4，pushed 2026-11-28 吻合） |
| areal-project/AReaL | **v2.1.1** | 2026-11-04 | API 200 | **inclusionAI→areal-project**（W2 -L 复核 eff=repositories/937952934）；tag 2058d12c（r4）；**main HEAD 已漂 9c83e31b（2026-11-28，§4-6）** |
| OpenRLHF/OpenRLHF | **v0.12.0** | 2026-11-27 | API 200 | HEAD 83b31eca（r4）；docs 滞后 0.10.2 |
| horovod/horovod | v0.28.1 | 2023-06-12 | API 200 | **archived=True**（W2 API 复核），pushed 2026-09-17（归档日吻合 r3）；弹性只历史对照 |
| ByteDance-Seed/ByteCheckpoint | 无 git tag | — | API repo 200 + commits | version **0.0.3**（version.py，W2 contents 核）；HEAD **6f00167c**（2026-02-02，W2 commits API 复核吻合 r3）；NSDI 2025 |
| Ascend/TransferQueue | 无 release tag | — | API repo 200 + commits | HEAD **3727c648**（2026-11-28，W2 commits API 复核吻合 r4）；论文=AsyncFlow 2507.01663 |
| bytedance/SandboxFusion | 无 tag | — | API repo 200 + commits | HEAD **469de084**（2026-07-14，W2 commits API 复核吻合 r4/r6）；lite 隔离 |

### 1.2 官方 docs URL + HTTP（W2 curl 当日重核，全 200）

| URL | code | 用途 |
| --- | --- | --- |
| https://trainer.kubeflow.org/en/latest/overview/ | 200 | **overview 正文在此页**（根 /en/latest/ 是主题 landing 无正文，§4-5）；「reuses existing Kubernetes-native building blocks like JobSet and LeaderWorkerSet」逐字（§2.1） |
| https://jobset.sigs.k8s.io/docs/overview/ | 200 | 290 pods/second @ 15k node 逐字（§2.2） |
| https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html | 200 | 四 CRD RayCluster/RayJob/RayService/RayCronJob quickstart（§2.7） |
| https://docs.nvidia.com/nvsentinel/getting-started/overview | 200 | >1,100 节点/~40,000 GPU/数千万健康事件每月/complete in minutes 逐字（§2.5） |
| https://docs.nvidia.com/nvsentinel/components/gpu-health-monitor | 200 | pollIntervalSeconds 默认 15s + fatal=recommended action≠NONE 逐字（§2.5） |
| https://pytorch.org/docs/stable/elastic/run.html | 200 | **stable→../../2.15/elastic/run.html** 重定向（W2 复核，§2.3） |
| https://docs.vllm.ai/en/latest/training/weight_updates/ | 200 | 四阶段协议 init/start/update/finish + sparse_nccl/sparse_disk/IPC 后端（§2.10） |
| https://verl.readthedocs.io/en/latest/examples/sandbox_fusion_example.html | 200 | reward 阶段降 10-30% + max_concurrent=256/memory_limit_mb=1024 逐字（§2.13） |
| https://kueue.sigs.k8s.io/docs/tasks/run/trainjobs/ | 200 | queue-name label 唯一增量 + Built on JobSet 逐字（§2.1） |
| https://nvidia.github.io/nvidia-resiliency-ext/ | 200 | 四组件导航 InJob restart/Async/Local/Straggler/Failure Attribution；**无 just-in-time**（§2.4） |

r3/r4 同日已核、W2 采信的 URL（不重复拉取）：pytorch 2.15 elastic/{rendezvous,train_script,agent}、docs.ray.io train elastic-training + placement-group + rayjob-quick-start + rayjob-kueue-gang-scheduling、jobset concepts/tasks/reference、trainer operator-guides/user-guides/legacy-v1、kueue cohort/cluster_queue、DCGM health-monitoring、NVSentinel gpu-reset/janitor-provider、verl hybrid_flow/single_controller/v1_async_trainer/reward_loop/agent_loop/multinode、OpenRLHF architecture/async_training/hybrid_engine/multi-node（0.10.2）、areal docs、SandboxFusion docs get-started/reference/config、vLLM weight_updates 旧 weight_transfer.html 301。**旧路径漂移**（W2 实测）：trainer 根 /en/latest/ 无 overview 正文（须 /en/latest/overview/）；trainer /en/latest/operator-guides/runtime/ **404**（r3 列此路径，已漂；runtime 语义改引 trainjob_types.go + overview）。

### 1.3 file:line 锚点（W2 contents API fresh 核，repo@version pin）

| repo@version | 文件 | 行 | 内容 |
| --- | --- | --- | --- |
| kubeflow/trainer@v2.4.0 | pkg/runtime/framework/plugins/torch/torch.go | **L135** | `// TODO (andreyvelich): Add support for PyTorch elastic when JobSet supports Elastic Jobs.`（v2 弹性断层，§2.1） |
| kubeflow/trainer@v2.4.0 | go.mod | **L26** | `sigs.k8s.io/jobset v0.13.0`（底层 JobSet 依赖；无直接 LWS go.mod 依赖，LWS 见 overview 文档句） |
| kubeflow/trainer@v2.4.0 | pkg/apis/trainer/v1alpha1/trainjob_types.go | **L102/106/111/116/129/139/152** | TrainJobSpec / RuntimeRef / Initializer（dataset/model）/ Trainer / Suspend / ActiveDeadlineSeconds / ManagedBy（enum trainjob-controller 或 multikueue） |
| kubeflow/trainer@v1.9.4 | pkg/apis/kubeflow.org/v1/pytorch_types.go | 全文 | **无 SuccessPolicy 字段**（grep 0 命中，§2.1） |
| kubeflow/trainer@v1.9.4 | pkg/apis/kubeflow.org/v1/**tensorflow_types.go** | **L69/76-79/94-98** | TFJobSpec / SuccessPolicy 字段 / type SuccessPolicy string / enum Default("")/AllWorkers（**successPolicy=TFJob-only 实证**；文件名是 tensorflow_types.go 非 tf_types.go，§4-7） |
| kubeflow/trainer@v1.9.4 | pkg/apis/kubeflow.org/v1/common_types.go | **L179-188** | RestartPolicy enum Always/OnFailure/Never/ExitCode；**L186-187 ExitCode「1-127: permanent error, do not restart. 128-255: retryable error, will restart the pod.」** |
| kubernetes-sigs/jobset@v0.13.1 | api/jobset/v1alpha2/jobset_types.go | **L123/141/148/164** | JobSetSpec / SuccessPolicy / FailurePolicy / Coordinator（**JobSetSpec 无顶层 RestartPolicy 字段**） |
| kubernetes-sigs/jobset@v0.13.1 | 同上 | **L525/534-538/547/553/558/570** | FailurePolicy struct / RestartStrategy（default Recreate）/ **enum=Recreate;BlockingRecreate;InPlaceRestart** / 三档常量（§2.2） |
| kubernetes-sigs/jobset@v0.13.1 | 同上 | **L464/469/473/479/484/499/506** | failurePolicy 五动作 FailJobSet/RestartJobSet/RestartJobSetAndIgnoreMaxRestarts/RestartJob/RestartJobAndIgnoreMaxRestarts / enum / OnJobFailureReasons |
| verl-project/verl@v0.9.1 | verl/single_controller/ray/base.py | **L25/113/119/131/146-150/166/185/192/398** | ray.util.placement_group import / RayResourcePool / max_colocate_count=10 / get_placement_groups strategy=STRICT_PACK 默认 / bundle CPU=max_colocate_count+GPU:1（use_gpu）/ SubRayResourcePool / ResourcePoolManager / max_colocate_count=3 / PlacementGroupSchedulingStrategy；**全文 RayPlacementGroup grep=0（无此类，§2.8）** |
| OpenRLHF/OpenRLHF@v0.12.0 | openrlhf/trainer/ray/ppo_actor.py | **L15-22/143/146/157/158/161/163-166/431/441** | weight_transfer imports / _init_vllm_weight_transfer / 「Rank 0 is the only sender」/ 512MiB chunk / colocate_all∧¬async 条件 / IPCTrainerInitInfo / NCCLTrainerInitInfo world=1+engines×TP / broadcast_to_vllm / send_weights（§2.10） |
| OpenRLHF/OpenRLHF@v0.12.0 | openrlhf/trainer/ray/launcher.py | **L240/241/245/251** | _initiate_actors / world_size=num_nodes×num_gpus_per_node / bundles [{"GPU":1,"CPU":1}] / **placement_group(bundles, strategy="PACK")**（软约束，对照 verl STRICT_PACK，§2.8） |
| NVIDIA/nvidia-resiliency-ext@v0.7.1 | README.md | **L7/11/16/19/22** | experimental 注 / Fault Tolerance / Async Checkpointing / Local Checkpointing / Straggler Detection；**全文 just-in-time grep=0（§2.4）** |
| ByteDance-Seed/ByteCheckpoint@main | bytecheckpoint/version.py | 末行 | `__version__ = "0.0.3"` |
| ByteDance-Seed/ByteCheckpoint@main | README.md | **L39/50** | load-time resharding / 「[2024/12] ByteCheckpoint is accepted to NSDI 2025.」（§2.6） |
| bytedance/SandboxFusion@main | sandbox/configs/run_config.py | **L75-78** | 「none: no isolation」/「lite: handcrafted overlayfs + chroot + cgroups isolation, fast (< 100 ms overhead)」/ isolation: Literal['none','lite']（§2.13） |
| areal-project/AReaL@v2.1.1 | pyproject.toml | **L6/11** | name="areal" / version="2.1.1" |
| areal-project/AReaL@v2.1.1 | areal/v2/（目录） | — | **training_service/ inference_service/ agent_service/ weight_update/**（四微服务，+ cli/ data_engineering/，§2.9） |
| areal-project/AReaL@v2.1.1 | areal/infra/scheduler/（目录） | — | **local.py ray.py slurm.py**（三调度器，§2.9） |
| Ascend/TransferQueue@3727c648 | README.md | **L5/35/39/51/55-57/69-87** | Paper 链接 2507.01663 / Dressage −91% / verl 128×H100 +49.1% PR#5401 / AsyncFlow / 控制面 metadata / 数据面 SimpleStorage 分布式 CPU（§2.11） |
| NVIDIA/NVSentinel@v1.33.0 | README.md | **L9/30-34/47/70-73/107/174** | detect→cordon/drain→reset/reboot / dcgm.enabled=true / 默认仅 health monitoring / faultQuarantine/nodeDrainer/faultRemediation / **熔断 5min 窗 cordon 达 50% 节点跳闸** / Janitor（§2.5） |
| kubernetes/node-problem-detector@v1.37.0 | README.md | **L3/34-39/63-66/75-77/273-289** | visible to upstream / Event(临时)/NodeCondition(永久) / problem daemons（SystemLogMonitor/CustomPluginMonitor/HealthChecker/SystemStatsMonitor）/ exporters / **Remedy Systems**（Descheduler+TaintNodesByCondition / mediK8S NHC+Poison-Pill / Cluster API MHC，§2.5） |

r3/r4 已核 file:line（采信，同日同版本）：verl base.py L984 create_colocated_worker_cls WorkerDict / L714 spawn；main_ppo_v0.py L68；trainer/ppo/v1/replay_buffer.py L64；experimental/fully_async_policy/message_queue.py L26；checkpoint_engine/README.md 六后端表+基准。OpenRLHF ppo_trainer_async.py L20 VLLMLock/L38 GenerateSamplesActor/L168 TrainingActor；ppo_utils/replay_buffer.py L17 NaiveReplayBuffer；experience_maker.py L123。SandboxFusion runners/base.py L162-171 lite 组合（cgexec/unshare --pid/ip netns exec/chroot）+ isolation.py（overlayfs lowerdir=/ + cgroup v1 + netns，无 nsjail/seccomp，r6 §7.1）。NVRx docs/source/{checkpointing/local,fault_tolerance}/*.rst + release-notes.md（v0.7.x 移除 inprocess/ptl_resiliency/YAML）。

### 1.4 关键数值（r3/r4 同日 HTML 逐字核实，W2 采信；arXiv 版本 W2 export API 复核）

- **MegaScale 2402.15627v1**（W2 export API：Ziheng Jiang，32 作者，仅 v1）：55.2% MFU @ 12288 GPU 训 175B（1.34× vs Megatron-LM）；>90% effective training time（迭代数×迭代时间/总时间）；检测+诊断 <10min；追平 <15min；straggler ~0.5% 机器显著慢；checkpoint 两阶段 GPU→pinned host→HDFS + DP group 单读广播（r3 §5 逐字）。
- **Unicron 2401.00134v1**（W2 export API：Tao He，7 作者）：top 5% 任务异常终止率 43.4%；transient faults 73%；hardware faults 需 node drainage 37%；人工恢复 downtime 68min（30+9+14+15）；128-GPU 最高 1.9×；「2% downtime 可致 3× 以上吞吐损失」（r3 §5）。
- **ByteCheckpoint 2407.20143v4**（W2 export API：Borui Wan，12 作者）：stall 平均降 54.20×（12.13×-161.50×）；save 最高 9.96×/load 8.80×；端到端 save 6.05×/load 3.88×；6 个月 resharding 1870/13080/19844；建于 DCP commit 80c07df（r3 §5）。
- **Llama3 2407.21783v3**（training 7.3/7.4 已锚，recap）：54 天 466 中断（47 计划+419 意外）/~78% 硬件/3 次人工/>90% effective；**「58.7% GPU issues」vs Table 5 GPU 行 268/419≈64.0% 张力——逐字引两者+脚注不调和**（r3 §9-1）；Tectonic 240PB/7500 servers/2TB/s sustained/7TB/s peak/1MB-4GB per GPU。
- **verl V1 基准**（v0.9.1，r4 §2.5）：sync 22.79h / colocate_async 14.72h（−35.4%）/ separate_async 14.10h（−38.1%），4 节点 Qwen3.5-35B-A3B；switch −10.3%（3×8 H100）；dynamic_schedule ~15.3%。fully_async 2.35-2.67×（128 H20，7B）；ckpt-engine 0.02/4.38/23.70s（7B/30B/235B）；delta 235B ~21×；sharded_nixl 235B 6.35s（**HEAD RFC**）；one_step_off NCCL <300ms（7B）。**三套 235B 数字硬件/并行度/offload 各异禁横比**（r4 §6.3 口径警告）。
- **AReaL 2505.24298v5**（W2 export API：Wei Fu，13 作者）：2.77×；η=4 code/8 math；推理:训练 75:25；H800 64 节点 RoCE 3.2Tbps；32B 48 节点；staleness 准入 ⌊(N_r−1)/B⌋≤i+η（式 3）；论文 SGLang v0.4.6+Megatron v0.11.0+SLURM（r4 §4.1）。
- **TransferQueue**：verl 128×H100 多模态 +49.1%（W2 README 复核）；Dressage 32 节点 master 数据面 −91%（W2 README 复核）。
- **OpenRLHF**：~80% 生成时间；async_queue_size 默认 1；512MiB chunk；NCCL world=1+engines×TP；70B+ 建议 distributed；gpu_mem_util 8B 0.6/13B 0.5/34B 0.4（r4 §3）。
- **NVSentinel**：>1100 节点/~40000 GPU（W2 docs 复核）；poll 15s/fatal=action≠NONE（W2 docs 复核）；GPU reset 秒级 vs reboot 分钟级（r3 docs 采信）；熔断 5min/50%（W2 README 复核）。
- **JobSet**：290 pods/s @ 15k 节点（W2 docs 复核）。**Horovod**：HOROVOD_ELASTIC_TIMEOUT 默认 600s（r3 采信）。**Ray Train**：max_failures 默认 0/-1 无限，resize 默认 60s（r3 采信）。

## 2. W2 补核：指定项逐字证据

### 2.1 Kubeflow Trainer 双轨（销 3.1 ⟨verify trainer⟩）

**v2.4.0 主线**（releases/latest API 200，published 2026-11-06，prerelease=False）：
- TrainJob CRD（trainjob_types.go@v2.4.0）：`TrainJobSpec`（L102）含 `RuntimeRef`（L106，apiGroup/kind/name）、`Initializer`（L111，Dataset L185/Model L189）、`Trainer`（L116）、`Suspend`（L129）、`ActiveDeadlineSeconds`（L139）、`ManagedBy`（L152，XValidation enum `trainer.kubeflow.org/trainjob-controller` 或 `kueue.x-k8s.io/multikueue`）。
- 底层 JobSet+LWS（overview 页逐字）：「Kubeflow Trainer reuses existing Kubernetes-native building blocks like **JobSet and LeaderWorkerSet** for AI workload orchestration.」go.mod L26 `sigs.k8s.io/jobset v0.13.0`（LWS 非直接 go.mod 依赖，文档句证）。
- **v2 弹性断层**（torch.go@v2.4.0 **L135** 逐字）：`// TODO (andreyvelich): Add support for PyTorch elastic when JobSet supports Elastic Jobs.`——v2 固定 numNodes + 静态 rendezvous，弹性未支持（截至 2026-11-29）。
- Kueue 集成（kueue trainjobs 页逐字）：「The kueue.x-k8s.io/queue-name label is the only Kueue-specific addition needed」「Built on JobSet: Uses Kubernetes JobSet as the underlying infrastructure」。

**v1.9.4 PyTorchJob 仍维护**（contents ?ref=v1.9.4 解析 200；release 日期 2026-08-18 采信 r3）：
- **PyTorchJob 无 successPolicy**（pytorch_types.go@v1.9.4 全文 grep SuccessPolicy = **0 命中**）。
- **successPolicy = TFJob-only 实证**（tensorflow_types.go@v1.9.4）：`TFJobSpec`（L69）含 `SuccessPolicy *SuccessPolicy`（L76-79，「defines the policy to mark the TFJob as succeeded」）；`type SuccessPolicy string`（L94）；enum `SuccessPolicyDefault=""`（L97）/`SuccessPolicyAllWorkers="AllWorkers"`（L98）。**B-S2-1 纠正成立**：successPolicy 是 TFJob 字段，PyTorchJob 无。
- RestartPolicy（common_types.go@v1.9.4 L179-188）：Always/OnFailure/Never/ExitCode；ExitCode 逐字「1-127: permanent error, do not restart. 128-255: retryable error, will restart the pod.」（L186-187）。默认 OnFailure（r3 pytorch_defaults.go 采信）。
- elasticPolicy（r3 采信，v1.9.4 common_types.go）：minReplicas/maxReplicas + rdzvBackend c10d/etcd/etcd-v2 + maxRestarts + metrics 创建 HPA。**K8S 弹性现成路径 = v1 elasticPolicy 或 Ray Train，非 v2**。

### 2.2 JobSet v0.13.1 failurePolicy.restartStrategy 三档（销 3.1 ⟨verify jobset⟩）

releases/latest API 200，published 2026-11-18。jobset_types.go@v0.13.1：
- **restartStrategy 三档**（L547 逐字）：`// +kubebuilder:validation:Enum=Recreate;BlockingRecreate;InPlaceRestart`；`type JobSetRestartStrategy string`（L548）；常量 `Recreate`（L553，默认）/`BlockingRecreate`（L558）/`InPlaceRestart`（L570，feature gate InPlaceRestart）。`FailurePolicy.RestartStrategy`（L534-538，`+kubebuilder:default=Recreate`）。
- **无顶层 restartPolicy**：`JobSetSpec`（L123）字段含 SuccessPolicy（L141）/FailurePolicy（L148）/Coordinator（L164），**无顶层 RestartPolicy**——restartStrategy 嵌在 FailurePolicy 内（B-S3 纠正成立）。注意 JobSet **有** successPolicy（L141），与 PyTorchJob 无 successPolicy 是两回事，勿混。
- **failurePolicy 五动作**（L464-484）：FailJobSet / RestartJobSet / RestartJobSetAndIgnoreMaxRestarts / RestartJob / RestartJobAndIgnoreMaxRestarts；enum L499；`OnJobFailureReasons`（L506）；无命中默认 RestartJobSet（L543）。
- 性能（overview 页逐字）：「benchmark... scheduling throughput during failure recovery at **290 pods/second at a 15k node scale**」。
- podFailurePolicy DisruptionTarget 联动 / exclusive-topology / coordinator / DependsOn（r3 §4.2 采信；alpha 受 feature gate 约束须区分默认开启）。

### 2.3 torch elastic / Ray Train / Horovod（3.2 弹性编排接口）

- **PyTorch docs stable→2.15**（W2 curl pytorch.org/docs/stable/elastic/run.html，1501B 重定向 stub 逐字）：`location.replace("../../2.15/elastic/run.html")` + canonical `../../2.15/elastic/run.html`。
- rendezvous c10d（推荐）/etcd-v2/**etcd 标 Legacy maintenance mode** + 五性质 + membership change 全 worker 重启 + train script 契约（r3 §4.3 同日采信，pytorch 2.15 docs）。
- Ray Train elastic（r3 采信）：ScalingConfig num_workers=(min,max) + FailureConfig max_failures（默认 0/-1 无限）；resize 默认 60s；KubeRay workerGroupSpecs minReplicas/maxReplicas + Cluster Autoscaler/Karpenter。
- **Horovod 归档**（W2 API repo archived=**True**，pushed 2026-09-17；releases v0.28.1 2023-06-12）：Elastic Horovod 只历史/对照，不作前瞻推荐。HOROVOD_ELASTIC_TIMEOUT 默认 600s（r3 采信）。

### 2.4 NVRx v0.7.1 特性 ≠ JIT（销 3.3 ⟨verify NVRx⟩ + JIT 归属）

releases/latest API 200，published 2026-11-25，prerelease=False。
- **四组件**（README@v0.7.1）：Fault Tolerance（L11，InJob restart via ft_launcher）/ Async Checkpointing（L16）/ Local Checkpointing（L19，CliqueReplicationStrategy 复制）/ Straggler Detection（L22）。experimental 注（L7）：「still experimental and under active development ... expect frequent updates and breaking changes」。docs 导航（W2 curl）：InJob restart/Async Checkpointing/Local Checkpointing/Straggler Detection/Failure Attribution/Shared Utilities。
- **「just-in-time」非 NVRx 特性**：README@v0.7.1 全文 grep just-in-time = **0**；docs 导航无此术语（W2 复核）。r3 全树 grep（v0.3.0/v0.7.1）仅 categories.json 的 JIT-compiler 故障分类与 checkpoint 无关（同日采信）。
- **JIT 正确归属 = Microsoft EuroSys'24**（W2 Crossref API DOI 10.1145/3627703.3650085 元数据逐字）：
  - title：「Just-In-Time Checkpointing: Low Cost Error Recovery from Deep Learning Training Failures」
  - container：「Proceedings of the Nineteenth European Conference on Computer Systems」；event：「EuroSys '24: Nineteenth European Conference on Computer Systems」
  - published：2024-04-22；DOI：10.1145/3627703.3650085
  - authors（8）：Tanmaey Gupta, Sanjeev Krishnan, Rituraj Kumar, Abhishek Vijeev, Bhargav Gulavani, Nipun Kwatra, Ramachandran Ramjee, Muthian Sivathanu（Microsoft Research India）
  - **无 arXiv**（r3 ti 搜索 0 结果采信）。**B-S2-3/R3 纠正成立**：章节不可把 JIT 误挂 NVRx；NVRx 用 local+async，JIT 作独立 Microsoft 概念 [B]。
- v0.7.x 移除 inprocess/ptl_resiliency/YAML；Python≥3.11/PyTorch≥2.9.0/CUDA≥12.8（r3 release-notes 采信；release-notes 标 Unreleased 但 GitHub release 正式，以元数据为准）。

### 2.5 NVSentinel v1.33.0 + NPD kubernetes/org（3.4 故障信号→编排动作）

**NVSentinel**（releases/latest API 200，published 2026-11-23，W2 复核仍最新）：
- 流水线（README@v1.33.0 L9）：「detects faults ... protects jobs by cordoning and draining ... remediates it with a GPU reset or a reboot, returning it to service with no paging required」。模块 faultQuarantine（cordon）/nodeDrainer（drain）/faultRemediation（L70-73）/Janitor（Reset/Reboot，L174）。
- **熔断**（README L107 逐字）：「Fault quarantine ships a breaker that trips once the nodes cordoned in a **5 minute window reach 50% of the nodes count**. A tripped breaker pauses all event processing, including uncordoning a recovered node.」
- 部署：需 GPU Operator `dcgm.enabled=true`（L30-34，直连 DCGM 非 dcgm-exporter）；**默认仅 health monitoring**（L47，「won't cordon a node, evict a pod, or reboot a machine」），quarantine/drain/remediation Helm 渐进开启。
- 规模（docs overview 逐字）：「The largest clusters that run NVSentinel have **more than 1,100 nodes and approximately 40,000 GPUs**. NVSentinel processes **tens of millions of health events each month**. NVIDIA internal deployments run with **full remediation enabled by default**.」；「detection, quarantine, drain, and remediation ... typically **complete in minutes**」。
- GPU health monitor（docs gpu-health-monitor 逐字）：「The gpu-health-monitor.dcgm.**pollIntervalSeconds** Helm value sets this interval (**default: 15 seconds**)」；「A health event is **fatal when the recommended action for its DCGM error code is not NONE**」。
- GPU reset 秒级 vs reboot 分钟级（r3 docs gpu-reset 采信）；DCGM 3.x 支持已移除（r3 采信）。

**NPD**（releases/latest API 200，v1.37.0 published 2026-10-14）：
- **org=kubernetes**（W2 API：repos/kubernetes/node-problem-detector 200；**repos/kubernetes-sigs/node-problem-detector 404**——B-S2-2 纠正成立）；README 内链均 github.com/kubernetes/node-problem-detector。
- 只报不治（README L3「make various node problems visible to the upstream」；L34-39）：`NodeCondition`=Permanent problem makes node unavailable；`Event`=Temporary problem informative。
- problem daemons（L63-66）：SystemLogMonitor（KernelDeadlock/ReadonlyFilesystem/FrequentKubeletRestart/FrequentDockerRestart/FrequentContainerdRestart）/CustomPluginMonitor（NTPProblem 例，**DCGM 检查可插此处**）/HealthChecker（KubeletUnhealthy/ContainerRuntimeUnhealthy）/SystemStatsMonitor。exporters Kubernetes/Prometheus/Stackdriver（L75-77）。**上游无原生 GPU/XID daemon**（r3 采信）。
- **Remedy Systems**（README L273-289 逐字）：Descheduler strategy RemovePodsViolatingNodeTaints（需 TaintNodesByCondition）+ Cluster Autoscaler；mediK8S Node Health Check Operator（NHC）经 Remediation API 委托外部 remediator + Poison-Pill；Cluster API MachineHealthCheck 治理 unhealthy Machine。

### 2.6 ByteCheckpoint 2407.20143 NSDI'25（销 3.3 ⟨verify ByteCheckpoint⟩）

- arXiv（W2 export API）：**2407.20143v4**，「ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development」，Borui Wan，12 作者，published 2024-07-29 / updated 2025-04-02。
- repo（W2 API repo 200 + commits）：ByteDance-Seed/ByteCheckpoint，无 git tag，HEAD **6f00167c**（2026-02-02）；version.py `__version__ = "0.0.3"`（W2 contents 核）。
- **NSDI'25 实证**（README@main L50 逐字）：「[2024/12] ByteCheckpoint is accepted to **NSDI 2025**.」+ Paper-NSDI badge（L25）。load-time resharding（L39）：「Enables seamless checkpoint reloading with arbitrary new parallelism configurations, eliminating the need for manual resharding scripts.」
- 数值（r3 §5 采信）：stall 平均降 54.20×（12.13×-161.50×）；save 9.96×/load 8.80×；端到端 save 6.05×/load 3.88×；建于 DCP 80c07df。**[A]**（paper+official repo，系统类 open weights N/A）。间隔数学指针 training 7.4 不重推。

### 2.7 KubeRay kuberay-project v1.8.0 四 CRD（销 4.1 ⟨verify version⟩ + ⟨verify kuberay⟩）

- releases/latest API 200，**v1.8.0 published 2026-11-26**（W2 新 pin 日期）；**org 漂 ray-project→kuberay-project**（W2 API -L：repos/ray-project/kuberay eff=api.github.com/repositories/308444913 → full_name kuberay-project/kuberay）。
- **四 CRD 实证**（contents 目录 listing@v1.8.0）：`ray-operator/apis/ray/v1/` 含 **raycluster_types.go / rayjob_types.go / rayservice_types.go / raycronjob_types.go**（四 kinds 全在 **ray/v1**；RayCronJob 已升 v1，v1alpha1 仅 raycluster/rayjob/rayservice 三）。docs.ray.io getting-started（W2 curl）四 quickstart：RayCluster/RayJob/RayService/**RayCronJob**。
- RayJob submitter / submissionMode K8sJobMode 默认 / GCS FT Redis+RocksDB alpha / Kueue 两层 gang / PG 四策略（r4 §7 采信，docs.ray.io 2.60.1）。**spec §5 4.1 内容行「RayCluster/RayJob/RayService」三 CRD 须补 RayCronJob 成四**（附录已四，writer 用四）。

### 2.8 verl v0.9.1 RayResourcePool（4.2 放置；无 RayPlacementGroup 类）

- releases/latest API 200，v0.9.1 published 2026-09-20；**volcengine→verl-project**（W2 -L eff=repositories/881221486）。
- base.py@v0.9.1（W2 contents 核）：L25 `from ray.util.placement_group import PlacementGroup, placement_group`；**L113 `class RayResourcePool(ResourcePool)`**；L119 `max_colocate_count: int = 10`；**L131 `def get_placement_groups(self, strategy="STRICT_PACK", ...)`**；L146-150 bundle = `{"CPU": self.max_colocate_count}`，`if self.use_gpu: bundle[device_name] = 1`（GPU:1），accelerator_type 1e-4；pg_scheme 按 process_on_nodes 展开（每节点一 PG）；L160 `ray.get([pg.ready() ...])`；L166 SubRayResourcePool；L185 ResourcePoolManager / L192 max_colocate_count=3（FSDP 3=actor_critic_ref/rollout/reward，Megatron >1，L204-206）；L398 PlacementGroupSchedulingStrategy。
- **无 RayPlacementGroup 类**：base.py@v0.9.1 全文 grep `RayPlacementGroup` = **0**（B-S3 纠正成立：是 RayResourcePool + ray.util.placement_group，非 RayPlacementGroup 类）。
- **对照 OpenRLHF PACK**（launcher.py@v0.12.0）：L240 `_initiate_actors`；L241 world_size=num_nodes×num_gpus_per_node；L245 bundles `[{"GPU":1,"CPU":1}]`；**L251 `pg = placement_group(bundles, strategy="PACK")`**（软约束 best-effort，对照 verl 每节点 STRICT_PACK 硬约束）。分数 GPU num_gpus_per_actor（L223 默认 1，docs 0.25 例）+ 自定义资源标签异构（L248-249）。
- colocate vs 分离判据 recap inference 9.3 §4 命题 1（2r<s）+ training 8.5 练习 4，不重推；模块走读归 training 8.5 §6。

### 2.9 AReaL areal-project v2.1.1 + 2.0 微服务（销 4.3 ⟨verify 2505.24298⟩）

- releases/latest API 200，**v2.1.1 published 2026-11-04**；**inclusionAI→areal-project**（W2 -L eff=repositories/937952934）；pyproject.toml@v2.1.1 name="areal"（L6）/version="2.1.1"（L11）。tag 2058d12c（r4）；**main HEAD 已漂 9c83e31b（2026-11-28，§4-6）**。
- **2.0 微服务四服务实证**（contents 目录 listing@v2.1.1 areal/v2/）：**training_service/ inference_service/ agent_service/ weight_update/**（+ cli/ data_engineering/）。各服务同构 controller/gateway/router/data_proxy/guard/worker（r4 §4.2 采信）。
- **三调度器**（areal/infra/scheduler/ listing）：**local.py / ray.py / slurm.py**（论文时代 SLURM，Ray 支持是 repo 现状）。
- arXiv（W2 export API）：**2505.24298v5**，「AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning」，Wei Fu，13 作者，published 2025-05-30 / updated 2026-03-02。interruptible **generation** / staleness 准入 ⌊(N_r−1)/B⌋≤i+η / 2.77× / 75:25 / RoCE 3.2Tbps（r4 §4.1 HTML 采信）。
- **AReaL 2.0 技术报告 2607.01120**（W2 export API）：当前 **v2**（updated 2026-07-02），「Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents」，Ran Yan，24 作者（含 Wei Fu/Yi Wu/Tongkai Yang/Binhang Yuan）。**W0 未单独种条目**（landscape 未深引）；4.3 若深引微服务须 flag T7 立 areal-2-report（§5）。 staleness 参数现名 rollout.max_head_offpolicyness（=0 同步 ~2× 慢，典型 2-8，r4 采信）。

### 2.10 OpenRLHF v0.12.0 weight_transfer API（4.3 版本漂移）

- releases/latest API 200，**v0.12.0 published 2026-11-27**；HEAD 83b31eca（r4）；docs 滞后 0.10.2（r4 采信）。
- **weight sync 已迁 vLLM 上游 weight_transfer API**（ppo_actor.py@v0.12.0，W2 contents 核）：
  - L15-22 imports：`from vllm.distributed.weight_transfer import (... RayVLLMWeightSyncClient, WeightTransferTrainerFactory ...)` + `ipc_engine.IPCTrainerInitInfo` + `nccl_engine.NCCLTrainerInitInfo`。
  - L143 `_init_vllm_weight_transfer`；L146 docstring 逐字：「**Rank 0 is the only sender**, the other ranks only take part in the ZeRO-3 / AutoTP gathers.」
  - L157 `chunk_bytes = 512 * 1024**2`（**512 MiB**）。
  - **L158 路径选择条件**：`if args.train.colocate_all and not args.train.async_enable:` → L161 `IPCTrainerInitInfo`（packed buffer = max(512MiB, 最大 tensor)）；else → L163-166 `NCCLTrainerInitInfo`（master_address=rank0 节点 IP，**world_size = 1 + num_engines × tensor_parallel_size**）。
  - **L431 `broadcast_to_vllm`**（旧锚 L409 漂移）→ L441 `self._weight_transfer.send_weights()`。
- **上游四阶段协议**（docs.vllm.ai weight_updates，W2 curl 逐字）：Initialization（init_weight_transfer_engine，一次性建通道）→ Start（start_weight_update）→ Weight Update（update_weights，可多次 chunked）→ Finish（finish_weight_update）。后端 NCCL（分离）/IPC（colocate）/sparse_nccl（checkpoint 坐标稀疏 patch）/sparse_disk（共享存储）。
- **cluster 口径**：OpenRLHF 与 verl（HEAD vllm_weight_transfer.py）收敛同一上游抽象；cluster 只讲 rank0 单发送方 + NCCL 组跨全部 vLLM worker / colocate 走 IPC 的编排拓扑 + 512MiB 显存权衡；引擎内部归 inference。async pipeline VLLMLock 批内一致 / async_queue_size 默认 1 / NaiveReplayBuffer cpu_offload（r4 §3.3 采信）。

### 2.11 TransferQueue = AsyncFlow 2507.01663（销附录 ⟨verify⟩，4.4 数据面）

- arXiv（W2 export API）：**2507.01663v2**（updated 2026-09-11），「AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training」，Zhenyu Han，19 作者（Huawei 系）。**r4/spec 记 abs 未标版本，当前 v2**（§4-1）。
- **= TransferQueue 论文实证**（README@3727c648，W2 contents 核）：L5 首屏 Paper 链接 `https://arxiv.org/abs/2507.01663`；L51「We published the paper **AsyncFlow**」（2025-07-02）。
- repo（W2 API commits）：Ascend/TransferQueue HEAD **3727c648**（2026-11-28），无 release tag；verl v0.9.1 requirements.txt git 依赖（r4 采信）。
- **控制面/数据面分离**（README）：控制面 TransferQueueController 跟踪每样本 production/consumption status 元数据，「A sample becomes available to downstream tasks when **every required field is ready**」（L55-57）；数据面 pluggable，**SimpleStorage 默认 = Distributed CPU storage**，storage units 分布 Ray 节点，按行数均衡（不计 payload size，官方自认局限），可选 SSD offload（L69-87）。tag→meta server / value→storage units（r4 §2.7 采信）。
- **官方数字**（README 逐字）：L39 verl 集成 PR#5401（2026-04-10）「end-to-end performance gain of **49.1%** for multi-modal post-training on a **128 × H100** GPU cluster」；L35 Dressage（2026-08-14）32 节点 GLM-5.2 master 数据面峰值内存 **−91%**。

### 2.12 MegaScale 2402.15627 / Unicron 2401.00134（3.4 goodput/恢复成本账）

- arXiv（W2 export API 复核）：**2402.15627v1**（仅 v1）MegaScale，Ziheng Jiang，32 作者，ByteDance，**无官方 repo** [B]；**2401.00134v1** Unicron，Tao He，7 作者，Alibaba，官方 code 未核实暂 [B]（作者 abs「Li, Xue」为准非「Xia Li」）。
- 数值（r3 §5 同日 HTML 逐字采信，§1.4）：MegaScale 55.2% MFU@12288/>90% effective/<10min 检测/<15min 追平/straggler 0.5%；Unicron 43.4%/73%/37%/68min/1.9×。**goodput（effective training time/ETTR）vs MFU 不同维度须区分**（r3 §4.6）。Llama3 统计 recap training 7.3/7.4，58.7% vs 64.0% 张力逐字引不调和。

### 2.13 SandboxFusion lite（销 4.4 ⟨verify sandbox-fusion⟩）

- repo（W2 API commits）：bytedance/SandboxFusion HEAD **469de084**（2026-07-14），**无 tag**。
- **lite 隔离**（run_config.py@main，W2 contents 核 L75-78 逐字）：「none: no isolation, cleanup_process and restore_bash are best effort for correctness」/「**lite: handcrafted overlayfs + chroot + cgroups isolation, fast (< 100 ms overhead)**」/`isolation: Literal['none', 'lite']`。
- 原语组合细节（r6 §7.1 同日采信，base.py L162-171/isolation.py）：overlayfs lowerdir=/ + cgroup v1（cgcreate memory/cpu）+ netns（172.16-172.31.x.x）+ `unshare --pid --fork --mount-proc` + chroot；**无 nsjail/seccomp**（全文 grep 0）；sudo 特权 → docs「privileged container」句互证。
- **verl reward 量化锚**（verl sandbox_fusion_example docs，W2 curl 逐字）：「reduce the **reward stage time by 10-30%**, depending on the quality of the generated code」；配置键 `reward_model.sandbox_fusion.max_concurrent=256` / `memory_limit_mb=1024`（默认 1024MB）/ url 须以 /run_code 结尾。
- 编排定位：rollout 侧 sandbox = 远程 CPU 池服务（与 GPU 训练解耦），与 agent-sandbox K8S 形态对照（→P9）；关联论文 FullStack Bench 2412.00535 仅 README 转引未独立核实 ⟨verify W5⟩；K8S executor 模式无公开文档（executor_pod_name 字段暗示）。

## 3. P3/P4 章级 ⟨verify⟩ 销项表（spec §5 全量 + 附录 W2 相关，全销）

| 章 | spec 标记 | 指定项 | W2 销项证据 | 状态 |
| --- | --- | --- | --- | --- |
| 3.1 | 锚点 kubeflow/trainer（教学参照 ⟨verify⟩） | Trainer 双轨 | releases v2.4.0（2026-11-06）+ v1.9.4 ref 解析；trainjob_types.go CRD；torch.go:135 弹性 TODO；pytorch_types 无 successPolicy / tensorflow_types L76-98 TFJob-only；overview JobSet+LWS 句 | **销** |
| 3.1 | 锚点 kubernetes-sigs/jobset（教学参照 ⟨verify⟩） | JobSet restartStrategy | releases v0.13.1（2026-11-18）；jobset_types.go L547 三档 enum + 五动作 + 无顶层 restartPolicy；overview 290 pods/s | **销** |
| 3.3 | 锚点 ByteCheckpoint [A/B] ⟨verify⟩ | ByteCheckpoint NSDI'25 | arXiv 2407.20143v4（Borui Wan 12）；version.py 0.0.3；README L50 NSDI 2025；HEAD 6f00167c | **销**（[A]） |
| 3.3 | 锚点 nvidia-resiliency-ext（教学参照 ⟨verify⟩） | NVRx 特性≠JIT | releases v0.7.1（2026-11-25）；README 四组件 + JIT grep=0；Crossref DOI 10.1145/3627703.3650085 = Microsoft EuroSys'24（8 作者，2024-04-22） | **销** |
| 4.1 | 内容 KubeRay CRD ⟨verify version⟩ + 锚点 ray-project/kuberay ⟨verify⟩ | KubeRay 四 CRD | releases kuberay-project v1.8.0（2026-11-26）；org 漂 -L 复核；apis/ray/v1 四 types（RayCronJob 在 v1）；docs 四 quickstart | **销** |
| 4.3 | 内容 AReaL ⟨verify 2505.24298⟩ | AReaL 异步拓扑 | arXiv 2505.24298v5（Wei Fu 13）；releases v2.1.1（2026-11-04）；areal/v2 四微服务 + scheduler local/ray/slurm；org 漂复核 | **销** |
| 4.4 | 内容 sandbox-fusion ⟨verify⟩ + 锚点 bytedance/SandboxFusion ⟨verify⟩ | SandboxFusion lite | HEAD 469de084（无 tag）；run_config.py L75-78 lite overlayfs+chroot+cgroups <100ms；verl docs 10-30% | **销** |
| 附录 | AsyncFlow 2507.01663 ⟨verify⟩ | TransferQueue 论文 | arXiv 2507.01663v2（Zhenyu Han 19）；README L5/L51 Paper=AsyncFlow；+49.1%/−91% | **销** |
| 附录 | AReaL 2.0 2607.01120 ⟨verify⟩ | 2.0 微服务报告 | arXiv 2607.01120v2（Ran Yan 24，2026-07-02）；areal/v2 四服务目录实证 | **销** |
| 附录 | MegaScale 2402.15627 [B] ⟨verify⟩ | goodput 账 | arXiv 2402.15627v1（Ziheng Jiang 32，无 repo）；数值 r3 同日采信 | **销** |

**指定项中无 spec 章级 ⟨verify⟩ 标记但 brief 要求复核者**（均已 fresh 核）：NVSentinel v1.33.0（§2.5）、NPD kubernetes/org（§2.5）、verl v0.9.1 RayResourcePool（§2.8）、OpenRLHF v0.12.0 weight_transfer（§2.10）、Unicron 2401.00134（§2.12）、Horovod 归档（§2.3）。3.2/3.4 锚点行无 ⟨verify⟩ 标记（spec 已纠正/verified），其支撑锚点（pytorch elastic/Ray Train/NPD/NVSentinel/MegaScale/Unicron）W2 一并复核。

## 4. 版本漂移注与跨源分歧（writer 必读）

1. **AsyncFlow 2507.01663 当前 v2**（updated 2026-09-11）：r4/spec 附录记 abs 未标版本（隐含 v1）。W2 export API 确认 v2。引用锚 **2507.01663v2**；refs asyncflow 条目 flag T7 补版本号。论文内容（流式单样本/异步调度）v1→v2 未深核差异，数值锚以 TransferQueue README 为准。
2. **AReaL 2.0 报告 2607.01120 当前 v2**（updated 2026-07-02）：r4 记 abs 未标版本。W2 确认 v2，Ran Yan 24 作者。若 4.3 深引须 flag T7 立 areal-2-report 条目（W0 未种）。
3. **KubeRay v1.8.0 release 日期 2026-11-26**（W2 新 pin，spec 附录无日期）；**RayCronJob 在 ray/v1**（v1.8.0 已升 v1，v1alpha1 仅三 CRD）。spec §5 4.1 内容行写三 CRD（RayCluster/RayJob/RayService），**writer 须用四 CRD（补 RayCronJob）**，与附录/r4 一致。
4. **Trainer v2 弹性断层无里程碑**：torch.go:135 TODO 待 JobSet Elastic Jobs（v0.13.1 未落地）。章节须注「截至 2026-11-29 v2 弹性未支持」，勿把 v1 elasticPolicy 能力误植 v2。
5. **Trainer overview URL 漂移**：overview 正文（JobSet+LWS 句）在 **/en/latest/overview/**；根 /en/latest/ 是主题 landing 无正文；r3 列的 /en/latest/operator-guides/runtime/ **404**（已漂）。refs kubeflow-trainer-docs 条目 flag T7 补 overview 子页 URL。runtime 语义引 trainjob_types.go + overview。
6. **AReaL main HEAD 漂移**：refs areal-repo 记「v2.1.1 = HEAD 2058d12c」（r4，2026-11-28 检）；W2 commits API 测 main HEAD = **9c83e31b**（2026-11-28，「feat: support score centering with token-level IcePop #1941」），已越过 v2.1.1 tag。**v2.1.1 tag（2058d12c）仍最新 release**；代码锚 pin tag，勿用 main HEAD。git ls-remote github.com 本轮被挡（空返回，r4 已知限制），tag sha 采信 r4 同日。
7. **TFJob successPolicy 文件名**：trainer v1.9.4 的 TFJob 类型在 **tensorflow_types.go**（非 tf_types.go，后者 404）。writer file:line 引 tensorflow_types.go L76-98。PyTorchJob 无 successPolicy（pytorch_types.go grep=0）；**JobSet 有 successPolicy（jobset_types.go L141）是另一回事**，勿混。
8. **NVRx release-notes 标 Unreleased 但 GitHub release 正式**（prerelease=False，published 2026-11-25）：以元数据为准，注 notes 头部未更新（r3 §9-4）。v0.7.x 移除 inprocess/ptl_resiliency/YAML，旧教程失效。
9. **weight sync 数字禁横比**（r4 §6.3）：verl 三套 235B 数字（fully_async 23.70s H20 Megatron 64+64 / delta nccl 246-266s H100 veomni 8+2 offload on / sharded_nixl nccl 21.7s B300 RoCE）硬件/并行度/offload 各异，列表逐行带配置，禁合并成裸数字。sharded_nixl 是 **HEAD RFC**（2026-11-12）非 v0.9.1 事实。
10. **OpenRLHF docs 滞后 0.10.2**（repo v0.12.0）：weight_transfer 迁移/FlashREINFORCE/Molt 推荐 docs 未覆盖，代码事实以 v0.12.0 tarball/contents 为准。broadcast_to_vllm 旧锚 L409→**L431**。
11. **verl fully_async/one_step_off 双口径**：v0.9.1 在 verl/experimental/（完整），HEAD 迁 verl-recipe（pinned v0.9.1，V0 trainer）；走读迁出后代码须 pin v0.9.1 或引 verl-recipe（r4 §2.8）。
12. **Llama3 58.7% vs Table 5 64.0% 张力**（r3 §9-1）：逐字引正文 58.7% + 附 Table 5 全表 + 脚注口径未明，不擅自调和；「~78% 硬件」精确集合同样谨慎。recap training 7.3/7.4 统计不重推。
13. **NVSentinel 周更快速迭代**（v1.0.0→v1.33.0）：锚 v1.33.0 + 注实验性/快速演进；W2 复核仍最新（无 v1.34）。issue #1748（DCGM 卡死 liveness-kill/ECC 降级漏报）作已知局限可选引（r3 §9-5）。
14. **JobSet docs 站反映 main**（含 alpha InPlaceRestart/Workload-Aware/DependsOn/activeDeadlineSeconds）：released v0.13.1 源码已含但多受 feature gate 约束；区分 alpha vs 默认开启（Recreate 默认、InPlaceRestart 需 gate）（r3 §9-6）。

## 5. T7 closeout flag 列表（references.md 回写准备，本 pass 未改 refs）

W0 已种 102 条，P3/P4 全部锚点在录（kubeflow-trainer-docs/repo、jobset-repo、pytorch-elastic-docs/repo、horovod、bytecheckpoint、nvrx、jit-checkpointing、npd-repo、nvsentinel-repo、dcgm-docs、megascale、unicron、ray-docs、kuberay-repo、hybridflow、verl-repo/docs、openrlhf/openrlhf-repo、areal/areal-repo、asyncflow、transferqueue、sandboxfusion-repo、llama3）。**无需新增条目**（除条件性 F-6）。下列修正/增补留 T7：

| # | 条目 key | flag 内容 | 依据 |
| --- | --- | --- | --- |
| F-1 | asyncflow | 补版本号 **2507.01663v2**（updated 2026-09-11；现条目无版本） | §2.11 / §4-1 |
| F-2 | kuberay-repo | 补 release 日期 **2026-11-26** + **RayCronJob 在 ray/v1**（v1.8.0 四 CRD 全 v1，v1alpha1 仅三） | §2.7 / §4-3 |
| F-3 | kubeflow-trainer-docs | overview 正文 URL 补 **/en/latest/overview/**（根 /en/latest/ 无正文；operator-guides/runtime/ 404） | §2.1 / §4-5 |
| F-4 | kubeflow-trainer-repo | successPolicy TFJob-only 锚文件名注 **tensorflow_types.go L76-98**（非 tf_types.go） | §2.1 / §4-7 |
| F-5 | areal-repo | main HEAD 漂 **9c83e31b**（2026-11-28）越过 v2.1.1 tag（2058d12c）；注「代码锚 pin v2.1.1 tag」 | §2.9 / §4-6 |
| F-6 | **areal-2-report（条件性新锚）** | 若 4.3 深引 AReaL 2.0 微服务，立条目 **2607.01120v2**（Ran Yan 24 作者，2026-07-02，[A] 若深引/教学参照若一句注）；W0 未种（landscape 未深引）。**若仅 areal-repo 条目内一句注则不必新立**——T7 据 4.3 实际引用裁定 | §2.9 / §4-2 |
| F-7 | jit-checkpointing | 增补 W2 Crossref 元数据互证（EuroSys '24 Nineteenth，2026-04-22 published，8 作者逐字）强化 [B] DOI 锚（现条目已正确，仅补核实通道） | §2.4 |
| F-8 | nvsentinel-repo | 补熔断阈值细节（**5min 窗 cordon 达 50% 节点跳闸**，README L107）；现条目「熔断」泛称可精确化 | §2.5 |

**非 refs 变更（writer 直接落实，不需 T7）**：spec §5 4.1 内容行三 CRD→四 CRD（补 RayCronJob，writer 用四，spec 锁定不改）；weight sync 数字逐行带配置禁横比；Llama3 58.7%/64.0% 逐字引不调和；JIT 不挂 NVRx；v2 弹性断层注截至日期。

## 6. Writer 交接要点（T2-T5 证据侧）

- **T2（3.1+3.2）**：3.1 双轨 v2.4.0 TrainJob（trainjob_types.go CRD 字段）/v1.9.4 PyTorchJob（无 successPolicy，TFJob-only=tensorflow_types.go）+ JobSet v0.13.1 failurePolicy 五动作/restartStrategy 三档（L547 enum，无顶层 restartPolicy）/exclusive-topology/coordinator + gang 集成（Kueue queue-name 唯一增量）。**v2 弹性断层 torch.go:135 必讲**。3.2 torch elastic rendezvous c10d/etcd-v2/etcd Legacy（pytorch 2.15）+ K8S 弹性 v1 elasticPolicy/Ray Train（resize 60s）+ Horovod 归档历史对照 + 缩容游标保全 recap training 7.4 §5。弹性算法归 training 不重推。
- **T3（3.3【重】+3.4）**：3.3 training 7.4 字节账/MTBF/T*/§4 staging δ recap 不重推 → ByteCheckpoint（NSDI'25，54.20×，load-time resharding）+ NVRx v0.7.1 四组件（local 复制/async/InJob ft_launcher/straggler，**JIT 非 NVRx=Microsoft EuroSys'24 [B] DOI 10.1145/3627703.3650085**）+ 存储路径逐跳 D2H+写盘 + 并发争用 W=ΣB/BW_store + 可持续 W≤T + 频率-容量耦合 + 3FS recap inference 2.4 + JobSet restart 续训。3.4 training 7.3 中断统计/7.4 §6 straggler/gpu 11.3 XID recap 不重推 → NVSentinel v1.33.0（cordon CEL+熔断 50%/5min→drain→GPUReset 秒级/reboot 分钟级→回服务，poll 15s/fatal=action≠NONE，>1100 节点/40k GPU）+ NPD kubernetes/org 只报不治+治理 NHC/MHC/Descheduler + 备机池 + MegaScale（<10min/<15min/55.2% MFU）+ 故障恢复 R 逐环分解。goodput vs MFU 区分；Llama3 58.7%/64.0% 逐字不调和。
- **T4（4.1+4.2）**：4.1 Ray 最小 recap ≤300 字 + KubeRay **kuberay-project v1.8.0 四 CRD（含 RayCronJob，ray/v1）** + autoscaler K8S-aware + GCS FT Redis+RocksDB alpha + PG STRICT_PACK 硬/PACK 软→K8S 映射 + Kueue 两层 gang + Ray logical vs K8S extended resource。4.2 training 8.5 四模型/两引擎/resharding+veRL hybrid 控制模型 recap **不重做模块走读** + inference 9.3 sleep/wake recap → RL 组件拓扑 + verl **RayResourcePool+ray.util.placement_group（无 RayPlacementGroup 类，base.py L113/L131/L146-150）** + colocate vs 分离（判据 recap inference 9.3 §4 命题 1 2r<s+training 8.5 练习 4 不重推）+ single/multi-controller 联动 + **KubeRay RayJob 部署编排（三框架无原生 manifest，verl=SkyPilot+CI RayJob/OpenRLHF=SLURM/AReaL=scheduler.type ray）** + reward 独立 serving。OpenRLHF PACK（launcher.py L251）对照 verl STRICT_PACK。
- **T5（4.3+4.4）**：4.3 training 8.5 §4 broadcast 下界式(2)/练习 2(c) sync-cost÷k+§5 staleness+inference 9.3 §5 阈值 recap 不重推 → 跨 Ray actor NCCL group 构建/rendezvous/广播拓扑 + weight sync 失败语义 + **AReaL areal-project v2.1.1 异步拓扑（2.0 微服务 training/inference/agent/weight_update 四服务，interruptible generation，准入 ⌊(N_r−1)/B⌋≤i+η）** + version backpressure + **staleness 编排四机制对照（AReaL 准入/verl V1 驱逐-回填 threshold 8/fully_async 限速/OpenRLHF 队列深度+VLLMLock）** + **OpenRLHF v0.12.0 weight_transfer API 漂移（rank0 单发送/NCCL world=1+engines×TP/colocate∧¬async→IPC/512MiB/broadcast_to_vllm L431）**。4.4 RL 数据管线 prompt→rollout→reward→buffer→train + **TransferQueue=AsyncFlow 2507.01663v2（tag→meta/value→分布式 CPU storage，verl 128×H100 +49.1%）** + experience locality + reward serving recap inference P5 + **SandboxFusion lite（overlayfs+chroot+cgroup v1+netns+pid ns 无 seccomp，<100ms，verl reward 降 10-30%）→P9 联动** + 背压吞吐账 + agent tool call→sandbox→observation。weight sync 数字逐行带配置禁横比；sharded_nixl 标 HEAD RFC。
- **全 writer 通用**：代码锚 pin tag（trainer v2.4.0/v1.9.4、jobset v0.13.1、verl v0.9.1、OpenRLHF v0.12.0、AReaL v2.1.1、NVRx v0.7.1、NVSentinel v1.33.0、NPD v1.37.0、kuberay v1.8.0）；AReaL 勿用 main HEAD（9c83e31b）；配置片段标「教学用，非生产配置」；数值 Python 独立重算（平台增量）；recap 源已交付公式不重推（越界即 S2）；refs 引用 key 用 W0 已种 102 条（新锚 flag T7 不自改 refs）。

## 7. 网络 fallback 实录 + 验证

- **GitHub API**（api.github.com）：本轮起始 quota 60/60 fresh；用 ~48 次（releases/latest ×10 + repo meta ×9 + commits HEAD ×4 + contents raw ×18 + 目录 listing ×5 + rate_limit 免费），余 ~9。releases/latest 全 200；org 漂经 `-L` url_effective 复核（ray-project→kuberay-project / volcengine→verl-project / inclusionAI→areal-project）；kubernetes-sigs/node-problem-detector **404** 实证 org 纠正。
- **codeload tarball 本轮被节流**：trainer-v2.4.0（4.5MB）/trainer-v1.9.4（3.2MB）/jobset-v0.13.1（184KB）均 120s 截断（gzip -t FAIL）——与 r3/r4「codeload 稳定」不同，本日慢。**改用 contents API raw media type（`Accept: application/vnd.github.raw+json`）逐文件取**，全部 200 完整（torch.go 11476B / jobset_types.go 42722B / verl-base.py 46607B / ppo_actor.py 26706B 等），>1MB 文件未触及（均 <1MB）。
- **shell PATH 坑**：zsh 函数内 + 多行反斜杠续行致 `curl`/`python3` 「command not found」（顶层正常）；改 **绝对路径 /usr/bin/curl** + 顶层 while-read 循环 + 顶层 `python3 -I` 解析。脚本置 /tmp/cluster-w2-scripts/，下载/解压置 /tmp/cluster-w2-work/（隔离）。
- **arXiv export API**：批量 id_list 8 IDs 单轮 HTTPS 200（无 429）；标题/第一作者/作者数/published/updated 逐字（§2）。
- **Crossref API**（api.crossref.org/works/10.1145/3627703.3650085）：200，JIT EuroSys'24 元数据逐字（§2.4）。
- **官方 docs curl**：10 页全 200（trainer overview 正文须 /en/latest/overview/；operator-guides/runtime/ 404 漂移；pytorch stable→2.15 重定向 stub 1501B）。HTML→text 用自建 docs-grep.py（re 去 script/style/tag + html.unescape）。
- **git ls-remote**：github.com git 协议本轮被挡（AReaL tag ls-remote 空返回，r4 已知间歇限制）；tag sha 采信 r4 同日 + releases API tag_name 复核。
- **验证**：本 pass 全部指定项 fresh 一手核（非记忆/非转述）；r3/r4 同日非指定项明确标「采信」；file:line 出自当日 contents API pin 版本；arXiv 版本 export API 复核（发现 AsyncFlow/AReaL2.0 两 v2 漂移）。

## 8. 产出与合规

- 唯一产出 = 本文件 `docs/research/cluster-w2-sources.md`。
- 未派 subagent；未改任何已有文件（含 cluster/references.md，避 race，新锚 flag T7 §5）；未 git commit --amend（并行 writer，独立 commit）。
- commit 仅 add 本文件，尾 `Co-Authored-By: Claude Code <noreply@anthropic.com>`；index.lock 冲突重试。
- 不 commit 4 个 models/10-audio-speech 修改文件（other-session）；不 commit gitignored spec/.superpowers。