# 3.1 Training Operator 与 JobSet（Training Operator and JobSet）

> 一份声明 16 rank 的 yaml 交给集群，谁把它变成 16 个进程、谁在某个进程崩掉后决定「重启这一个还是重启全部」？本章回答四个问题：Kubeflow Trainer 双轨（v2.4.0 TrainJob 主线 / v1.9.4 PyTorchJob 仍维护）各自把作业编译成什么；CRD 控制器的调谐循环凭什么把「期望状态」落成 Pod；restartPolicy 与 JobSet failurePolicy 的重试语义各值多少 GPU 时间（期望失败尝试数命题）；gang 调度器怎么被注入 PodGroup 而不改一行训练代码 | 前置：1.1（Pod/CRD/controller 概念前面讲过，本章直接用）、2.1（gang 原子准入与死锁命题，本章用结论不重推）、2.2（Kueue 配额准入）、training 4.1/5.x（DP/TP/PP all-or-nothing 语义）；下游 3.2（弹性编排）、3.3（checkpoint 编排）、3.4（故障检测→编排动作） | 锚点：Kubeflow Trainer 官方 docs（[Kubeflow, docs](../references.md)，[C] 官方规格披露·一手权威）、kubeflow/trainer v2.4.0 + v1.9.4（[Kubeflow, repo](../references.md)，教学参照 + 官方实现）、kubernetes-sigs/jobset v0.13.1（[JobSet, repo](../references.md)，教学参照 + 官方实现）、Kueue docs（[Kueue, docs](../references.md)，[C]）、Volcano docs（[Volcano, docs](../references.md)，[C]）、kubernetes-sigs/lws v1.0.0（[LWS, repo](../references.md)，教学参照）——版本与 feature gate 状态 2026-11-29 一手核实

## 1. 谁把一份 yaml 变成 16 个 rank

`kubectl apply` 之后，集群里并没有任何进程在跑训练。那 16 个 rank 是从哪来的？答案是一条编译链：用户提交的是**期望状态**（一个自定义资源对象），控制器把它逐层翻译成 Pod，调度器把 Pod 绑到卡上，容器里的 launcher 才拉起进程。本章讲这条链上「作业级语义」的那一段——谁决定副本数、谁决定失败后重启谁、谁决定整组准入。

**本章的计算前提**：平台版本 K8S v1.37.2 / Kubeflow Trainer **v2.4.0**（主线）与 **v1.9.4**（legacy 仍维护）/ JobSet **v0.13.1** / Volcano v1.16.1 与 Kueue v0.20.8（gang 与配额对照），均 2026-11-29 核实。贯穿本章的例子是一个 **16 rank** 的 PyTorch 数据并行作业： $n_{\mathrm{node}} = 2$ 节点、每节点 8 卡。

Pod 粒度有两种形态，用到时各处都会显式声明：**形态 P1**「每节点 1 Pod、每 Pod 8 GPU」（v2 torch-distributed 默认，Pod 数 = $n_{\mathrm{node}} = 2$）；**形态 P2**「每 rank 1 Pod、每 Pod 1 GPU」（Pod 数 = $n = 16$，gang 与重建计算用它）。

符号声明（本书符号约定 §4.3）： $n$ = rank/GPU 数； $n_{\mathrm{node}}$ = 节点数； $n_{\mathrm{GPU}}$ = fleet GPU 总数； $p_{\mathrm{fail}}$ = 单次运行尝试的失败概率（本章的教学假设，与 gpu 11.3 的 per-flit 误码率 $p$ 不是一回事）； $\mathrm{MTBF}$ 与 $R$（重启成本）与 training 7.4 章首的声明一致，本章直接引用。

双轨不是「新旧替代」而是「分工并存」，先把事实摆清（[Kubeflow, repo](../references.md)，教学参照 + 官方实现，v2.4.0 / v1.9.4 tarball 逐字核实）：

| 维度 | v1.9.4（legacy，仍维护） | v2.4.0（主线） |
| --- | --- | --- |
| CRD | PyTorchJob / TFJob / MPIJob 等，`kubeflow.org/v1` | TrainJob + TrainingRuntime + ClusterTrainingRuntime，`trainer.kubeflow.org/v1alpha1` |
| 底层对象 | 控制器直接建 Pod + Service | 编译成 **JobSet**（go.mod 依赖 `sigs.k8s.io/jobset v0.13.0`）+ LeaderWorkerSet |
| 拓扑声明 | `pytorchReplicaSpecs`（Master/Worker 各 replicas） | `runtimeRef` 复用模板 + `trainer.numNodes` |
| 失败语义 | ReplicaSpec.restartPolicy + runPolicy.backoffLimit | JobSet failurePolicy（§5） |
| 弹性 | elasticPolicy（min/maxReplicas + HPA，3.2 详展） | **尚不支持**（torch.go:135 TODO，3.2 详展） |
| 源码状态 | v2.0.0 起 v1 源码移出主线，独立维护线 | 主线 |

仓库本身也改过名：`kubeflow/training-operator` 已 301 重定向到 `kubeflow/trainer`（2026-11-29 curl 核实）。引用旧仓库名的材料须按新 org 校正，这是 cluster 维度高频的版本漂移坑。

> **提点**：双轨并存的机制理由是「语义分层」——v1 把 ML 拓扑（Master/Worker）和 K8S 对象（Pod）绑在一个控制器里；v2 把 ML 语义（runtime/mlPolicy）与作业原语（JobSet 的 failure/success/placement）拆开，后者交给 SIG Apps 维护的通用底座。分层之后，训练框架的演进不必重写 Pod 级容错。

## 2. CRD 调谐循环：声明式编译链

控制器凭什么知道该建几个 Pod、该在谁崩掉后补谁？答案不是「监听创建事件」，而是反复比对期望与实际状态。

所谓调谐循环（reconcile loop），是指控制器反复比较「CRD 声明的期望状态」与「集群实际状态」，执行动作把后者推向前者，直到两者一致。它是 level-triggered（按当前状态差触发）而非 edge-triggered（按事件触发）：漏掉一次事件不会丢状态，下一次调谐仍会重新比对、继续补差。

- 正例：用户把 `numNodes` 从 2 改成 3，控制器下一轮发现实际 Job 数 2 小于期望 3，补建一个。
- 反例：若控制器只监听「创建事件」，则更新与删除都不会被处理——这正是声明式 API 与命令式脚本的分界。

v2 的编译链分五层，每层各管一段语义（[Kubeflow, docs](../references.md)，[C] 官方规格披露·一手权威）：

```
用户提交                     平台管理员维护                控制器编译产物
─────────                  ──────────────              ─────────────
TrainJob ──runtimeRef──► ClusterTrainingRuntime
  spec.trainer.numNodes=2      spec.mlPolicy.torch        │
  spec.trainer.command         spec.template.spec         ▼
                            .replicatedJobs[node]      JobSet（jobset.x-k8s.io/v1alpha2）
                                                         │ replicatedJobs[node] replicas=2
                                                         ▼
                                                      Job x2（Indexed，每 Job 1 Pod）
                                                         │ headless Service 自动建 DNS
                                                         ▼
                                                      Pod x2（每 Pod 8 GPU）
                                                         │ 注入 PET_NNODES=2 / PET_NPROC_PER_NODE=8
                                                         │      PET_NODE_RANK / PET_MASTER_ADDR / PORT
                                                         ▼
                                                      容器内 torchrun 拉起 8 进程 x 2 节点 = 16 rank
```

三个 CRD 的分工要分清：

- **TrainJob**：一次训练作业，用户面，namespace-scoped。
- **TrainingRuntime**：namespace 级模板，平台面。
- **ClusterTrainingRuntime**：集群级模板，跨 namespace 复用。

TrainJob 经 `runtimeRef`（apiGroup/kind/name）指向模板，模板携带 `mlPolicy`（PlainML / Torch / MPI）与 JobSet 形态的 `template.spec.replicatedJobs`。内置 ClusterTrainingRuntime 的 `*-distributed` 模板有 torch / deepspeed / jax / mlx / xgboost 五个（v2.4.0 `charts/kubeflow-trainer/files/runtimes/` 核实，另有 torch-distributed-with-cache 与 TorchTune BuiltinTrainer 模板）。

Torch 插件注入的环境变量是 `PET_NNODES / PET_NPROC_PER_NODE / PET_NODE_RANK / PET_MASTER_ADDR / PET_MASTER_PORT`（`pkg/constants/constants.go` L223-235 逐字），torchrun 读它们完成静态 rendezvous——16 个进程就这样被拉起来。

教学用 TrainJob 片段（**教学用，非生产配置**；本章例子取形态 P1，2 节点 × 8 卡 = 16 rank）：

```yaml
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: dp16
spec:
  runtimeRef:
    apiGroup: trainer.kubeflow.org
    kind: ClusterTrainingRuntime
    name: torch-distributed          # 内置模板，mlPolicy.torch
  trainer:
    numNodes: 2                      # 固定值；弹性区间是 v1 的能力（3.2）
    numProcPerNode: 8
    resourcesPerNode:
      limits:
        nvidia.com/gpu: "8"          # extended resource 整数语义（1.1）
    command: ["torchrun", "train.py"]
```

v1 走的是另一条链：PyTorchJob 控制器不经过 JobSet，直接按 `pytorchReplicaSpecs` 建 Pod 与 headless Service，并注入 `MASTER_ADDR / MASTER_PORT / WORLD_SIZE / RANK / PET_*`。两条链的产物在「Pod 跑起来」之后等价，差别全在失败语义与弹性接口（§3、3.2）。

LeaderWorkerSet（[LWS, repo](../references.md)，教学参照，v1.0.0）是 v2 复用的另一个底座，承载 leader-worker 形态的 Pod 组与 all-or-nothing 重启；本章只说明它在链条里的位置，拓扑约束细节归 2.3。

## 3. v1 PyTorchJob：副本、重启策略与运行策略

固定拓扑作业的失败语义写在三个字段块里：

1. `pytorchReplicaSpecs`：`map[ReplicaType]*ReplicaSpec`，PyTorchJob 取 Master 与 Worker 两种角色；每个 ReplicaSpec 含 `replicas`（默认 1）、`template`（PodTemplateSpec）、`restartPolicy`。
2. `runPolicy`：管作业级生命周期。
3. `nprocPerNode`（auto/cpu/gpu/int，默认 auto）：决定每 Pod 起几个进程。

环境变量的数值可以直接算（`pkg/controller.v1/pytorch/envvar.go` 逐字核实）：`WORLD_SIZE = totalReplicas × nprocPerNode`，Master 的 `RANK` = 0、Worker 的 `RANK` = index + 1。代入本章例子的三种合法写法，结果都是 16 rank：

| Master replicas | Worker replicas | nprocPerNode | totalReplicas | WORLD_SIZE | Pod 粒度 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 8 | 2 | 16 | P1（每节点 1 Pod） |
| 1 | 15 | 1 | 16 | 16 | P2（每 rank 1 Pod） |
| 1 | 3 | 4 | 4 | 16 | 每 Pod 4 卡 |

**restartPolicy 四档**（`common_types.go` L179-188 逐字）：Always / OnFailure / Never / ExitCode。PyTorchJob 的默认值是 **OnFailure**（`pytorch_types.go:31` `PyTorchJobDefaultRestartPolicy = RestartPolicyOnFailure`）。

ExitCode 档把「是否重试」的判定交给退出码分段，源码注释逐字：「1-127: permanent error, do not restart. 128-255: retryable error, will restart the pod.」两类失败的性质完全不同：

- **永久错误（1-127）**：配置错、代码 bug、OOM 这类重试也不会好的失败。
- **可重试错误（128-255）**：抢占、瞬时网络抖动这类换个时机就能过的失败。

正例：进程被 spot 抢占杀死，退出码 137（128+9）落在 128-255，ExitCode 档重启它。反例：训练脚本 import 一个不存在的模块，退出码 1 落在 1-127，ExitCode 档直接终止——重试三次只会把同一个错误犯三遍。

> **坑**（successPolicy 归属，勿误植）：给 PyTorchJob 写 `successPolicy` 字段会被 API 拒绝。触发条件：照搬 TFJob 的 yaml 或旧教程；现象：PyTorchJobSpec 只有 runPolicy / elasticPolicy / pytorchReplicaSpecs / nprocPerNode 四个字段，**successPolicy 是 TFJob-only**（`tensorflow_types.go:79`，PyTorchJob 无此字段）。规避：PyTorchJob 的成功判定走默认（全部副本完成），需要「部分副本成功即成功」的语义请迁 v2 + JobSet successPolicy（§5）。

`runPolicy` 的字段与语义（`common_types.go` L195-250 逐字）：

- `cleanPodPolicy`（All/Running/None，默认 None）：作业结束后清不清 Pod。
- `ttlSecondsAfterFinished`（默认 infinite）：完成后多久回收对象。
- `activeDeadlineSeconds`：作业级超时。
- `backoffLimit`：重试次数上限。
- `schedulingPolicy`（minAvailable/queue/minResources/priorityClass/scheduleTimeoutSeconds）：gang 声明（§7）。
- `suspend`（默认 false）；`managedBy`（`kubeflow.org/training-operator` 或 `kueue.x-k8s.io/multikueue`，immutable，多集群委派）。

教学用 PyTorchJob 片段（**教学用，非生产配置**；形态 P2，每 rank 1 Pod，Master 1 + Worker 15）：

```yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: dp16-v1
spec:
  nprocPerNode: "1"
  runPolicy:
    cleanPodPolicy: Running
    backoffLimit: 3                  # 重试额度 b=3（§4 开销计算）
    schedulingPolicy:
      minAvailable: 16               # gang：凑齐 16 Pod 才准入（§7）
      queue: team-a
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      restartPolicy: ExitCode        # 退出码分段判定重试
      template:
        spec:
          containers:
            - name: pytorch
              image: pytorch/pytorch:2.15.0-cuda13.4-cudnn9-runtime
              resources:
                limits:
                  nvidia.com/gpu: "1"
    Worker:
      replicas: 15
      restartPolicy: ExitCode
      template:
        spec:
          containers:
            - name: pytorch
              image: pytorch/pytorch:2.15.0-cuda13.4-cudnn9-runtime
              resources:
                limits:
                  nvidia.com/gpu: "1"
```

## 4. 作业重启语义：重试次数值多少 GPU 时间

重试额度 $b = 3$ 的作业，平均要白白烧掉多少 GPU 时间？这不是「3 次 × 每次成本」那么简单——重试链可能提前成功、也可能提前被永久错误掐断。每次失败尝试都占着 $n$ 张卡跑一段无效计算，额度越大浪费越多；但额度太小，一次瞬时抢占就把整个作业打死。下面给出期望失败尝试数的闭式，再代入数字比较三档策略。

**命题 1**（期望失败尝试数）：设每次运行尝试独立地以概率 $p_{\mathrm{fail}}$ 失败，失败中永久错误占比 $f$（ExitCode 1-127 段），重试额度 $b$（backoffLimit，最多 $b+1$ 次尝试）。记 $q = p_{\mathrm{fail}}(1-f)$ 为「失败且可重试」的概率，则期望失败尝试次数

$$
E[F]_{\mathrm{OnFailure}} = \sum_{k=1}^{b+1} p_{\mathrm{fail}}^{k}, \qquad E[F]_{\mathrm{ExitCode}} = p_{\mathrm{fail}} \cdot \frac{1 - q^{b+1}}{1 - q} \qquad (1)
$$

Never 档不重试， $E[F] = p_{\mathrm{fail}}$。白烧的 GPU 时间（只算失败尝试占用的 GPU 时间，不含成功尝试）为

$$
W = E[F] \cdot n \cdot t_{\mathrm{fail}} \qquad (2)
$$

**符号**： $F$ 失败尝试次数； $b$ 重试额度； $f$ 永久错误占失败的比例； $t_{\mathrm{fail}}$ 失败尝试的平均运行时长； $n$ rank/GPU 数。

先代入一组数字看量级（ $n = 16$、 $p_{\mathrm{fail}} = 0.5$、 $f = 0.3$、 $b = 3$、 $t_{\mathrm{fail}} = 600$ s，教学假设）：OnFailure 的 $E[F] = 0.9375$、白烧 9000 GPU·s；ExitCode 的 $E[F] = 0.7577$、白烧 7273.8 GPU·s——差 1726.2 GPU·s。两式的来历如下。

**证明**（路线：把「第 $k$ 次尝试发生」写成前 $k-1$ 次的失败链概率，再对 $k$ 求和；关键一步是两档策略下「链继续」的条件不同）：

1. **OnFailure 档**：第 $k$ 次尝试发生当且仅当前 $k-1$ 次都失败，概率 $p_{\mathrm{fail}}^{k-1}$；该次尝试失败的概率是 $p_{\mathrm{fail}}$，故「第 $k$ 次尝试失败」的概率为 $p_{\mathrm{fail}}^{k}$，对 $k = 1 \ldots b+1$ 求和即得左式。
2. **ExitCode 档**：链继续的条件是「失败且可重试」，概率 $q$；第 $k$ 次尝试发生的概率为 $q^{k-1}$，该次失败（无论永久或可重试）的概率仍是 $p_{\mathrm{fail}}$，故 $E[F] = \sum_{k=1}^{b+1} p_{\mathrm{fail}} q^{k-1} = p_{\mathrm{fail}} (1-q^{b+1})/(1-q)$。
3. **退化校验**： $f = 0$ 时 $q = p_{\mathrm{fail}}$，两式逐字相等。∎

代入本章例子的数字（ $n = 16$； $p_{\mathrm{fail}} = 0.5$、 $f = 0.3$、 $b = 3$、 $t_{\mathrm{fail}} = 600$ s 均为**教学假设**，非实测）： $q = 0.5 \times 0.7 = 0.35$。OnFailure 的 $E[F] = 0.5 + 0.25 + 0.125 + 0.0625 = 0.9375$；ExitCode 的 $E[F] = 0.5 \times (1 - 0.35^{4}) / 0.65 = 0.7577$；Never 的 $E[F] = 0.5$。按式 (2) 折成白烧：

| 策略 | $E[F]$ | 白烧 $W$（GPU·s） | 折合 GPU·h | 作业最终成功概率 |
| --- | --- | --- | --- | --- |
| OnFailure | 0.9375 | 9000 | 2.50 | 0.9375 |
| ExitCode | 0.7577 | 7273.8 | 2.02 | 0.7577 |
| Never | 0.5 | 4800 | 1.33 | 0.5 |

读法有三层：

1. ExitCode 比 OnFailure 省 $9000 - 7273.8 = 1726.2$ GPU·s（约 28.8 GPU·min），省的是「对永久错误无谓重试」的那一段。
2. 省的代价是成功率从 0.9375 掉到 0.7577——永久错误直接终止作业，需要上层重新提交。所以 ExitCode 适合「失败分类可信 + 有自动重提交」的平台，不适合裸跑。
3. ExitCode 档的终态概率守恒可作校验锚：成功 0.7577 + 永久失败终止 0.2273 + 重试耗尽 0.0150 = 1.0000（独立 Python 重算 + 40 万次 Monte Carlo 确认，练习 4）。

> **提点**： $b$ 是次数上限不是时间上限。重试之间的等待间隔由控制器 backoff 决定，那段等待计入 training 7.4 的 $R$（重启成本），不进式 (2) 的 $t_{\mathrm{fail}}$。次数与时间分开算，重启语义才不会算混。

## 5. JobSet v0.13.1：作业原语层

一组有拓扑关系的 Job，怎么当一个单元管？K8S 原生 Job 只管一个 Pod 集合，管不了「leader 先起、worker 后起、一个失败整组重启」这种作业级语义——JobSet 补的就是这一层。

所谓 ReplicatedJob，是指 JobSet 里一类同构子 Job 的模板加副本数。子 Job 命名为 `<jobSetName>-<replicatedJobName>-<jobIndex>`，默认 Indexed completionMode、Pod restartPolicy OnFailure，并自动建 headless Service 给每个 Pod 一个稳定 DNS 名 `<jobset>-<rj>-<jobIdx>-<podIdx>.<subdomain>`（[JobSet, repo](../references.md)，教学参照，v0.13.1 `api/jobset/v1alpha2/jobset_types.go` 逐字核实）。

- 正例：形态 P2 声明一个名为 node 的 ReplicatedJob、replicas=2、每 Job 8 Pod，得到 `dp16-node-0` 与 `dp16-node-1` 两个子 Job、共 16 Pod。
- 反例：把 16 个 rank 塞进一个 replicas=1、parallelism=16 的 Job，则「只重启失败节点」无从表达——RestartJob 的最小粒度是子 Job，不是 Pod（§6）。

稳定 DNS 是 rank 间互相发现的前提——torchrun 的 `MASTER_ADDR` 就落在这种名字上。

**failurePolicy 是 JobSet 的核心原语**，结构为 `maxRestarts` + `restartStrategy` + `rules`。rules 按序匹配、首条命中执行；无命中时默认动作是 RestartJobSet（计预算）。动作枚举五个（`jobset_types.go` L464-484 逐字）：

| 动作 | 重建范围 | 是否计 maxRestarts 预算 | feature gate |
| --- | --- | --- | --- |
| FailJobSet | 不重建，终态 Failed | — | 默认可用 |
| RestartJobSet | 全部子 Job | 计 | 默认可用 |
| RestartJobSetAndIgnoreMaxRestarts | 全部子 Job | **不计** | 默认可用 |
| RestartJob | 仅失败的那一个子 Job | 计 | RestartJob（alpha，**默认关**） |
| RestartJobAndIgnoreMaxRestarts | 仅失败的那一个子 Job | **不计** | RestartJob（alpha，**默认关**） |

规则的匹配条件有三类：`onJobFailureReasons`（BackoffLimitExceeded / DeadlineExceeded / PodFailurePolicy）、`onJobFailureMessagePatterns`（RE2 正则）、`targetReplicatedJobs`（空列表匹配全部）。

> **坑**（restartStrategy 字段路径，勿误植）：JobSet **没有顶层 `restartPolicy` 字段**。触发条件：照搬 Deployment/Job 的写法或旧版教程；现象：重启策略写在 `spec.failurePolicy.restartStrategy`，枚举三档 **Recreate**（默认，删一个建一个）/ **BlockingRecreate**（先全删再建）/ **InPlaceRestart**（健康 Pod 原地重启 + 失败 Pod 重建）。规避：写 yaml 时认 `failurePolicy.restartStrategy` 这条路径；InPlaceRestart 受同名 feature gate 约束（alpha，默认关），且 webhook 强制子 Job `backoffLimit` 取最大值——它假设「Job 永不失败」，失败时回落 Recreate 语义（`jobset_types.go` L547-570 逐字）。

三档 restartStrategy 的差别是重建的时序与范围，不是「重不重启」：

- **Recreate**：逐个删建，旧 Pod 与新 Pod 可能短暂共存。
- **BlockingRecreate**：保证旧一代全删干净才建新一代，避免两代 Pod 抢同一份资源。
- **InPlaceRestart**：只重启容器进程、不删健康 Pod，省掉 Pod 生命周期段（这一段值多少时间，3.2 §4 算过）。

**与 K8S podFailurePolicy 的联动**是 failurePolicy 最有平台价值的一环。官方 host-maintenance 示例逐字：「A pod eviction due to maintenance triggers a DisruptionTarget pod condition, which in turn triggers the job's podFailurePolicy. The JobSet's failure policy rule matches on the PodFailurePolicy reason and restarts the JobSet without counting it against maxRestarts.」

换成平台的说法，这条链是：计划内维护驱逐 → Pod 打上 DisruptionTarget condition → 子 Job 的 podFailurePolicy 命中 → Job 失败 reason = PodFailurePolicy → JobSet 规则命中 `onJobFailureReasons: [PodFailurePolicy]` → RestartJobSetAndIgnoreMaxRestarts，**不消耗重试预算**。

教学用片段（**教学用，非生产配置**；形态 P2，每节点一个子 Job、每 Job 8 Pod）：

```yaml
apiVersion: jobset.x-k8s.io/v1alpha2
kind: JobSet
metadata:
  name: dp16
spec:
  failurePolicy:
    maxRestarts: 3                   # 计预算重启上限（§6 开销计算）
    restartStrategy: Recreate        # 默认档；无顶层 restartPolicy
    rules:
      - action: RestartJobSetAndIgnoreMaxRestarts
        onJobFailureReasons: [PodFailurePolicy]   # 维护驱逐免费重启
  replicatedJobs:
    - name: node
      replicas: 2                    # 2 个子 Job = 2 节点
      template:
        spec:
          backoffLimit: 0
          completions: 8
          parallelism: 8             # 每子 Job 8 Pod（每 rank 1 Pod）
          completionMode: Indexed
          podFailurePolicy:          # Job 级字段（与 template 同级，非 Pod 级）
            rules:
              - action: FailJob
                onPodConditions:
                  - type: DisruptionTarget   # 维护驱逐 → Job reason=PodFailurePolicy
          template:
            spec:
              restartPolicy: Never
              containers:
                - name: trainer
                  image: pytorch/pytorch:2.15.0-cuda13.4-cudnn9-runtime
                  resources:
                    limits:
                      nvidia.com/gpu: "1"
```

其余原语各管一段：

- **exclusive-topology**：注解 `alpha.jobset.sigs.k8s.io/exclusive-topology: <topology-key>` 声明子 Job 与拓扑域 1:1 独占（一个 rack 只跑一个子 Job，别的 Job 不许进），拓扑放置的调度侧归 2.3。
- **coordinator**：`spec.coordinator` 指到某 replicatedJob/jobIndex/podIndex，给全部 Job/Pod 打 `jobset.sigs.k8s.io/coordinator=<stable-endpoint>` 标签，让每个 Pod 都知道「集合点」在哪。
- **successPolicy**（operator All/Any + targetReplicatedJobs）：声明哪些子 Job 成功算整组成功——这正是 PyTorchJob 缺的那块语义（§3 坑注）。
- **DependsOn**（Ready/Complete 依赖）：取代已废弃的 startupPolicy，声明子 Job 启动顺序，且与 InOrder startupPolicy 互斥（API CEL 校验逐字）。

> **坑**（feature gate 默认状态）：v0.13.1 的 alpha 特性默认关——InPlaceRestart、RestartJob、ElasticJobSet、ExecutionAttemptsTracking、JobSetActiveDeadlineSeconds、JobSetWorkloadAwareSchedulingAPI **六个** alpha gate 全部 `Default: false`（`pkg/features/features.go` L91-105 map 逐字，六项分别在 L92/96/98/100/102/104；同 map 内 TLSOptions 是 GA 锁 true，L94，不属 alpha）。触发条件：照 docs 站写 yaml 却不开 gate；现象：API 校验通过但控制器不执行对应动作（docs 站反映 main 分支，含 alpha）。规避：用任何 alpha 原语前先确认 gate 已开，本章表格已逐项标注。

## 6. failure policy 传播：一次失败重建多少 Pod

子 Job 失败会不会拖垮整组？答案取决于命中的动作，而动作的代价可以精确算。设 JobSet 有 $J$ 个子 Job、共 $n_{\mathrm{pod}}$ 个 Pod，则重建放大倍数（按 RestartJobSet 重建的 Pod 数除以 RestartJob 重建的 Pod 数计算）

$$
A = \frac{n_{\mathrm{pod}}}{n_{\mathrm{pod}} / J} = J \qquad (3)
$$

代入形态 P2： $J = 2$、 $n_{\mathrm{pod}} = 16$，RestartJobSet 重建 16 Pod，RestartJob 只重建失败子 Job 的 8 Pod， $A = 2$。所以「只重启失败的那一个」不是修辞，是 2 倍的 Pod 重建量差；但 RestartJob 受 alpha gate 约束（§5），默认配置下你只有 RestartJobSet 可用——这是现状与理想的差距，选型时必须知道。

**命题 2**（预算传播）：设计预算计数器 $c$ = `status.restartsCountTowardsMax`，预算上限 $b$ = `failurePolicy.maxRestarts`。则计预算动作每次使 $c \to c+1$，不计预算动作保持 $c$ 不变；作业在第 $b+1$ 次计预算失败时进入终态 Failed（reason ReachedMaxRestarts），不计预算事件可发生任意多次而不触发终态。

**证明**（路线：对事件序列归纳，支点是控制器判据 $c \ge b$）：

1. **基例**：作业创建时 $c = 0$。
2. **保持**：一次计预算失败事件到来，控制器先查 $c \ge b$（`pkg/controllers/failure_policy.go:236` 逐字）——若不成立则执行重启并 $c \to c+1$；一次不计预算事件（AndIgnoreMaxRestarts 系）走另一条 applier，不增 $c$。
3. **终止**：当 $c = b$ 时下一次计预算事件命中判据，动作改为 FailJobSet，作业终态。因为不计预算事件不改 $c$，它们无论多少次都不推进终态条件。∎

代入一个确定事件流看差别（教学假设：M = 维护驱逐不计预算，F = 普通故障计预算， $b = 3$）：

```
事件序（15 个）：M M F M F M F M F M F M M M M
                 1 2 3 4 5 6 7 8 9 ...

有 PodFailurePolicy 联动：F 计预算 → 第 3/5/7 个事件各重启一次（c=1,2,3）
                          第 9 个事件（第 4 次 F）命中 c>=3 → Failed
                          已发生的 5 次 M（第 1/2/4/6/8）全部免费重启
                          作业活到第 9 个事件，共 8 次重启（3 计预算 + 5 不计）
无联动（M 也计预算）：    第 1/2/3 个事件各重启一次（c=1,2,3）
                          第 4 个事件（一次 M）命中 c>=3 → Failed
                          作业活到第 4 个事件，余下 7 次 M 与 4 次 F 没机会发生
```

存活事件数 9 对 4（比值 2.25，独立 Python 重算确认）。机制结论：**把「计划内中断」从重试预算里摘出去，等于把预算全留给真正的意外故障**。这正是 JobSet 文档把 extended failure policy 的动机写成「improve ML training goodput」的原因（v0.6.0+，[JobSet, repo](../references.md)）。goodput 的时间占比计算归 8.2，本章只讲触发条件。

规模化恢复还要算吞吐。官方 benchmark 逐字：「We have benchmarked scheduling throughput during failure recovery at 290 pods/second at a 15k node scale.」（v0.3.0+）按这个吞吐折算重建的调度段（这是**集群级调度吞吐下界**，不含镜像拉取、容器启动、rendezvous——那些进 $R$，3.2/3.4 分解）：

- 16 Pod 的作业占 $16/290 \approx 0.055$ s。
- 一次机架级故障驱逐 1000 Pod 需 $1000/290 \approx 3.45$ s。
- 15k 节点 × 8 Pod = 12 万 Pod 全量重建需 $120000/290 \approx 413.8$ s（约 6.9 min）。

读法：单作业的重建调度段是毫秒级，瓶颈不在调度而在 Pod 启动与通信重建；但 fleet 级同时重建时，调度吞吐本身成为分钟级瓶颈——这是 8.2 fleet goodput 计算的一个输入项。

## 7. gang 集成：PodGroup 注入而不改训练代码

作业控制器怎么把 gang 声明注入调度器，而不改一行训练代码？2.1 已经讲过 gang 为什么必要（逐 Pod 部分分配可死锁，命题 1）与原子准入不变式（命题 2），本章直接用结论，只讲注入接口。三条路径，注入点各不同。

**v1 路径**：`runPolicy.schedulingPolicy.minAvailable` → PodGroup。控制器在 gang 开关（`--gang-scheduling`）打开时建 PodGroup，`minMember` 默认取 totalReplicas，被 `minAvailable` 覆盖；`minResources` 未显式声明时由控制器按副本资源请求聚合（`pkg/controller.v1/common/job.go` L250-296 逐字）。支持 Volcano 与 scheduler-plugins coscheduling 两种 PodGroup。代入形态 P2：Master 1 + Worker 15 = 16 副本，minAvailable=16 → PodGroup minMember=16、minResources 16 GPU。

**v2 路径**：gang 声明在 **TrainingRuntime 的 `podGroupPolicy`**，不在 TrainJob（v2.4.0 `examples/yaml/04-volcano-integration.yaml` 逐字）。Volcano 插件做两件事：给每个 Pod 打 `scheduling.volcano.sh/group-name=<trainJobName>` 注解；建一个与 TrainJob 同名的 PodGroup，`minMember` = 各 podSet count 之和、`minResources` = 各 podSet 的单 Pod 请求 × count 之和（`pkg/runtime/framework/plugins/volcano/volcano.go` L165-181 逐字）。Pod 模板还须写 `schedulerName: volcano`，否则 Pod 仍走默认调度器、PodGroup 形同虚设。教学用片段（**教学用，非生产配置**）：

```yaml
apiVersion: trainer.kubeflow.org/v1alpha1
kind: ClusterTrainingRuntime
metadata:
  name: torch-distributed-volcano
  labels:
    trainer.kubeflow.org/framework: torch
spec:
  mlPolicy:
    numNodes: 1
    torch: {}
  podGroupPolicy:
    volcano: {}                      # gang 声明在 runtime，不在 TrainJob
  template:
    spec:
      replicatedJobs:
        - name: node
          template:
            spec:
              template:
                spec:
                  schedulerName: volcano    # 必须指向 Volcano
                  containers:
                    - name: node
                      image: pytorch/pytorch:2.15.0-cuda13.4-cudnn9-runtime
```

**Kueue 路径**：不注入 PodGroup，而是在准入层做 gate——TrainJob 只需加 `kueue.x-k8s.io/queue-name` 标签，官方逐字「The kueue.x-k8s.io/queue-name label is the only Kueue-specific addition needed」，Kueue 按配额决定何时 unsuspend（[Kueue, docs](../references.md)，[C]，run/trainjobs 页）。配额、cohort 借用、抢占归 2.2，本章只说明接口。JobSet 自身还有 Workload-Aware Scheduling（alpha，gate 默认关）：把 JobSet 编译成 scheduling/v1alpha3 Workload + PodGroup 的「Gang-of-Gangs」，top-level 与 per-ReplicatedJob 两种模型互斥，sequenced startup 必须走 per-ReplicatedJob（§5 坑注的 gate 状态同样适用）。

这里有一个容易算错的地方：**minMember 数的是 Pod，不是 rank**。同一个 16 GPU 作业，两种 Pod 粒度注入的 PodGroup 完全不同：

| 形态 | podSet count | 单 Pod GPU | minMember（Pod） | minResources（GPU） |
| --- | --- | --- | --- | --- |
| P1（v2 默认，每节点 1 Pod） | 2 | 8 | 2 | 16 |
| P2（每 rank 1 Pod） | 16 | 1 | 16 | 16 |

按 v2 插件的聚合式，minResources 恒等于

$$
\mathrm{minResources} = \sum_{s \in \mathrm{podSets}} \mathrm{count}_s \times \mathrm{requests}_s \qquad (4)
$$

两种粒度都得 16 GPU。**gang 的资源不变式落在 minResources 上，minMember 只是 Pod 计数**；2.1 命题 2 的死锁消除靠的是「整组资源原子准入」，与 Pod 怎么切无关。

- 反例（常见误配）：形态 P1 下把 minMember 写成 16（按 rank 数填），调度器永远凑不齐 16 个 Pod——作业只有 2 个 Pod，于是无限 Pending。
- 正例：P1 填 2、P2 填 16，minResources 都填 16 GPU。

> **坑**：minMember 小于总 Pod 数时允许部分准入，那是**弹性作业**的语义（2.1 §4 末尾讲过），不是固定拓扑训练作业的正确配置。触发条件：为了「早点跑起来」把 minMember 调小；现象：部分 rank 先起、其余空等，回到 2.1 命题 1 的死锁温床。规避：固定拓扑作业 minMember = 全部 Pod 数；要弹性请走 3.2 的 elasticPolicy / Ray Train 路径，由 rendezvous 而非调度器承担成员变化。

本章只讲作业级语义这一段，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 弹性伸缩、rendezvous 与成员变化的代价 | 3.2 |
| checkpoint 编排与存储路径 | 3.3 |
| 故障信号到编排动作的全链 | 3.4 |
| gang 死锁构造与原子准入证明 | 2.1 |
| 配额、cohort 借用与抢占 | 2.2 |
| 拓扑约束与 exclusive-topology 的调度侧 | 2.3 |
| fleet goodput 的时间占比计算 | 8.2 |

## 总结

本章的心智模型：训练编排是一条声明式编译链——TrainJob 经 Runtime 模板编译成 JobSet、Job、Pod，容器内 torchrun 读 PET_* 环境变量拉起 16 个 rank，控制器靠 level-triggered 的调谐循环反复比对期望与实际状态，而不是监听事件。失败语义是这条链上最值钱的决策：ExitCode 档把退出码 1-127 判为永久错误不再重试，算例里期望失败尝试数从 OnFailure 的 0.9375 降到 0.7577、白烧从 9000 降到 7273.8 GPU·s，代价是成功率同降，适合有自动重提交的平台。JobSet 把重建范围与预算分开管：RestartJobSet 对 RestartJob 的重建放大是子 Job 数 J（16 Pod 对 8 Pod），而 DisruptionTarget 维护驱逐经 podFailurePolicy 联动走不计预算动作，同一事件流下作业存活 9 个事件对 4 个——把计划内中断摘出预算，等于把额度全留给意外故障。gang 注入不改训练代码，但 minMember 数的是 Pod 不是 rank：每节点 1 Pod 形态填 2、每 rank 1 Pod 形态填 16，资源不变式落在 minResources 上，两种粒度都是 16 GPU。下表汇总本章论断与数值，供查阅。

| 论断 | 回指 |
| --- | --- |
| Trainer 双轨并存：v2.4.0 TrainJob 编译成 JobSet+LWS；v1.9.4 PyTorchJob 直接建 Pod，仍维护；training-operator 301→trainer | §1、§2 |
| 调谐循环是 level-triggered 的状态比对；v2 五层链 TrainJob→Runtime→JobSet→Job→Pod，PET_* 五环境变量注入静态 rendezvous | §2 |
| v1 WORLD_SIZE = totalReplicas × nprocPerNode；三种副本写法都得 16 rank | §3 表 |
| restartPolicy 四档，PyTorchJob 默认 OnFailure；ExitCode 分段 1-127 永久 / 128-255 可重试 | §3 |
| PyTorchJob 无 successPolicy（TFJob-only 字段） | §3 坑注 |
| 期望失败尝试数：OnFailure $\sum p_{\mathrm{fail}}^{k}$ / ExitCode $p_{\mathrm{fail}}(1-q^{b+1})/(1-q)$， $q=p_{\mathrm{fail}}(1-f)$； $f=0$ 退化相等 | 式 (1)、命题 1、练习 2 |
| 白烧 $W = E[F] \cdot n \cdot t_{\mathrm{fail}}$；本章例子 9000 / 7273.8 / 4800 GPU·s，ExitCode 省 1726.2 GPU·s 但成功率降 | 式 (2)、§4 表、练习 4 |
| JobSet failurePolicy 五动作，RestartJob 系受 alpha gate（默认关）；无命中默认 RestartJobSet 计预算 | §5 表 |
| 无顶层 restartPolicy；failurePolicy.restartStrategy 三档 Recreate/BlockingRecreate/InPlaceRestart | §5 坑注 |
| DisruptionTarget→podFailurePolicy→PodFailurePolicy reason→不计预算重启（host-maintenance 官方例） | §5 |
| 预算传播：第 $b+1$ 次计预算失败 → Failed；不计预算事件任意多次不终态 | 命题 2、§6 |
| 重建放大 $A = J$；16 Pod / 8 Pod = 2 倍；事件流存活 9 对 4 | 式 (3)、§6 |
| 290 pods/s@15k 节点是集群级调度吞吐下界：16 Pod≈0.055 s、1000 Pod≈3.45 s、12 万 Pod≈413.8 s | §6 |
| gang 注入三路径：v1 schedulingPolicy / v2 runtime podGroupPolicy+schedulerName / Kueue queue-name label | §7 |
| minMember 数 Pod 不数 rank；minResources 守恒 = Σ count×requests，两种粒度都 16 GPU | 式 (4)、§7 表、练习 1 |

## 练习

1.（计算 · [10]）副本与 gang 注入计算。某 16 rank 作业取形态 P1（每节点 1 Pod、每 Pod 8 GPU、 $n_{\mathrm{node}} = 2$）。(a) 按 v1 envvar 公式算 totalReplicas 与 WORLD_SIZE（Master 1 + Worker 1、nprocPerNode=8）；(b) 按 v2 Volcano 插件聚合式 (4) 算 PodGroup 的 minMember 与 minResources；(c) 若误把 minMember 填成 16，说明调度器侧会发生什么。校验：(b) 的 minResources 应与形态 P2（每 rank 1 Pod）的 minResources 相等（都 16 GPU），minMember 不等（2 对 16）；(c) 与 §7 坑注一致。

2.（推导 · [20]）证明命题 1，并做两个推广。(a) 用「第 $k$ 次尝试发生 = 前 $k-1$ 次失败链」写出 OnFailure 档 $E[F] = \sum_{k=1}^{b+1} p_{\mathrm{fail}}^{k}$；(b) 把链继续条件换成「失败且可重试」推出 ExitCode 档闭式，并验证 $f = 0$ 时两式相等；(c) 推广：若永久错误占比 $f$ 随尝试次数变化（第一次 $f_1$、之后 $f_2$），写出 $E[F]$ 的递推式（不必求闭式）。校验：(b) 与式 (1) 逐字一致； $f=0$ 特例相等；(c) 在 $f_1 = f_2$ 时退化为式 (1)。

3.（计算 · [20]）failure policy 预算与吞吐计算。JobSet 形态 P2（ $J = 2$ 子 Job × 8 Pod = 16 Pod），maxRestarts=3，事件流 `M M F M F M F M F M F M M M M`（M 维护驱逐、F 普通故障）。(a) 有 PodFailurePolicy 联动（M 不计预算）时作业在第几个事件 Failed？无联动（全计）时又在第几个事件 Failed？(b) 按式 (3) 算 RestartJobSet 对 RestartJob 的重建放大；(c) 按 290 pods/s 吞吐下界算 16 Pod、1000 Pod、12 万 Pod 的重建调度段各多少秒。校验：(a) 用命题 2 的判据 $c \ge b$ 逐事件核对（答案 9 对 4，独立 Python 重算确认）；(c) 三个值应满足线性比例 16:1000:120000。

4.（代码 · [30]）教学用，非优化实现：纯 Python 模拟重启语义与规则匹配。先写出你对 $p_{\mathrm{fail}}=0.5$、 $f=0.3$、 $b=3$ 时 OnFailure 与 ExitCode 的 $E[F]$ 预测（用式 (1)），再动手：(a) Monte Carlo $\ge 10^{5}$ 次作业运行，统计两档的 $E[F]$ 与成功概率，断言与式 (1) 闭式误差 $\lt 0.01$；(b) 断言 ExitCode 档「成功 + 永久终止 + 重试耗尽」三概率之和为 1（容差 $10^{-9}$）；(c) 实现 rules 顺序匹配器（输入事件 reason + targetReplicatedJob，输出首条命中动作，无命中返回 RestartJobSet），用 §6 事件流断言终态事件序号 9（联动）与 4（无联动）。校验：(a) 与 §4 表一致；(b) 守恒和 = 1；(c) 与命题 2 一致。

## 参考

- [Kubeflow, docs](../references.md)：Kubeflow Trainer 官方 docs（key: kubeflow-trainer-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——双轨 v2 TrainJob/TrainingRuntime/ClusterTrainingRuntime（trainer.kubeflow.org/v1alpha1）与 v1 legacy PyTorchJob；底层 JobSet + LWS；runtimeRef/mlPolicy/numNodes；Kueue queue-name label 是唯一需要加的字段；v2 弹性断层指针 3.2（§1/§2/§7）
- [Kubeflow, repo](../references.md)：kubeflow/trainer v2.4.0 + v1.9.4（key: kubeflow-trainer-repo），教学参照 + 官方实现，2026-11-29 核实——training-operator 301→trainer；v2.0.0 移除 v1 源码；go.mod `sigs.k8s.io/jobset v0.13.0`；`pkg/constants/constants.go` L223-235 PET_* 五环境变量；`pkg/runtime/framework/plugins/volcano/volcano.go` L165-181 PodGroup 聚合；`examples/yaml/04-volcano-integration.yaml` podGroupPolicy 在 runtime；v1 `pkg/apis/kubeflow.org/v1/pytorch_types.go:31` 默认 OnFailure、`:53` scale 子资源指 Worker.replicas；`common_types.go` L179-188 ExitCode 分段、L195-250 runPolicy；`envvar.go` WORLD_SIZE 公式；`controller.v1/common/job.go` L250-296 minAvailable→PodGroup；`tensorflow_types.go:79` successPolicy 仅 TFJob（§1/§2/§3/§7）
- [JobSet, repo](../references.md)：kubernetes-sigs/jobset v0.13.1（key: jobset-repo），教学参照 + 官方实现，2026-11-29 核实——`api/jobset/v1alpha2/jobset_types.go` L464-484 五动作、L506 onJobFailureReasons、L532-570 maxRestarts/restartStrategy 三档、L49 exclusive-topology、L65 coordinator、L141 successPolicy、L151-153 startupPolicy 废弃→DependsOn；`pkg/controllers/failure_policy.go:236` 预算判据 $c \ge b$；`pkg/features/features.go` L91-105 六个 alpha gate 默认关（InPlaceRestart/RestartJob/ElasticJobSet/ExecutionAttemptsTracking/JobSetActiveDeadlineSeconds/JobSetWorkloadAwareSchedulingAPI；TLSOptions GA 锁 true 除外）；docs overview 290 pods/s@15k 节点、host-maintenance DisruptionTarget 例逐字（§5/§6）
- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——run/trainjobs 页「queue-name label is the only Kueue-specific addition needed」、配额 admission 与 unsuspend；MultiKueue managedBy（§7）
- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——PodGroup minMember/minResources/queue 语义、gang plugin；schedulerName 指向（§7，机制与死锁命题见 2.1，本章不重推）
- [LWS, repo](../references.md)：kubernetes-sigs/lws v1.0.0（key: lws-repo），教学参照 + 官方实现，2026-11-29 核实——LeaderWorkerSet leaderworkerset.x-k8s.io/v1，Pod 组作 replication unit、all-or-nothing restart、exclusive topology；v2 复用底座之一（§2，拓扑约束归 2.3）
- training 4.1 / 5.x（DP/TP/PP all-or-nothing 并行语义）、training 7.4（ $R$ 重启成本、 $\mathrm{MTBF}$ 符号声明）、cluster 2.1（gang 死锁命题 1 与原子准入命题 2）、cluster 2.2（配额/cohort 借用）、cluster 1.1（extended resources 整数语义、K8S 概念前面讲过）：纯文字指引，不重推 ring 消息量与 gang 死锁构造（§1/§4/§7）
