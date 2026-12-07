# 4.2 RL 集群架构（RL Cluster Architecture）

> 四个模型、两套引擎、一条每轮必走的权重同步边（training 8.5 已算清），落到机群上该怎么放？rollout 与训练共卡还是分卡，判据是什么？reward 模型与 replay buffer 该作为什么组件存在？本章讲 RL 集群的平台机制：组件拓扑（rollout pool / train pool / reward service / replay buffer 作为 Ray actor 或服务）、verl 的 RayResourcePool + placement_group 集群放置、colocate vs 分离的部署形态与放置决策、控制面/数据面联动、experience 数据流的带宽与延迟，以及 KubeRay RayJob 部署 RL 作业的编排模式 | 前置：4.1（KubeRay 四 CRD / PG 四策略 / Ray 逻辑资源）、training 8.5（四模型显存 / 两引擎 / weight sync resharding / hybrid 控制模型，回顾不重推）、inference 9.3（sleep/wake / colocate 判据命题 1，回顾不重推）；下游 4.3（weight sync 与异步 RL 编排）、4.4（RL 数据管线与 reward 服务） | 锚点：[Sheng et al., 2024](../references.md)（HybridFlow，arXiv:2409.19256，[A]）、[verl, repo](../references.md)（教学参照·官方实现，verl-project/verl v0.9.1）、[verl, docs](../references.md)（[C] 官方规格披露·一手权威）、[OpenRLHF, repo](../references.md)（教学参照·官方实现，v0.12.0）、[Hu et al., 2024](../references.md)（OpenRLHF，arXiv:2405.11143，[A]）、[KubeRay, repo](../references.md)（教学参照，v1.8.0）——repo@tag 与 docs 2026-11-29 一手核实（file:line 锚点 pin verl v0.9.1 / OpenRLHF v0.12.0）

## 1. 边界与本章设定

RL 集群的计算，哪些前面已经算清、哪些本章接着讲？training 8.5 与 inference 9.3 已经把训练侧与引擎侧的系统计算算清了，本章只回顾一句 + 纯文字指引，不重推；本章讲的是**集群组件拓扑、放置、联动**——谁放在哪、谁和谁共卡、数据在组件间走哪条路、K8S 如何承载。

| 前面已讲清（回顾，不重推） | 结论一句 | 指引 |
| --- | --- | --- |
| 四模型显存 | PPO 全配置同尺寸 $38N + \mathrm{KV}$；GRPO 去 critic + RLVR 去 RM → $20N$ | training 8.5 §2 式 (1) |
| 两引擎拆分 | 训练引擎（Megatron/FSDP）+ 推理引擎（vLLM）分置，layout 不一致引出 resharding | training 8.5 §3 |
| weight sync 下界 | $t_{\mathrm{sync}} \ge 2N_a / \mathrm{BW}$；70B：NVLink 600 GB/s ≈ 0.23 s、25 GB/s ≈ 5.6 s | training 8.5 §4 式 (2) |
| 3D-HybridEngine | micro-DP 组内 all-gather，零显存冗余 | training 8.5 §4 式 (3) |
| hybrid 控制模型 | 控制面 single-controller 编排数据流 + 数据面 multi-controller 各模型自治计算 | training 8.5 §6（模块逐行讲解归该章，本章不重做） |
| sleep/wake | vLLM 不杀进程释放/恢复显存，level 1 权重 offload 到 host、仅 KV 丢弃 | inference 9.3 §2 |
| colocate 判据 | 平衡同步（ $T_r = T_t$、 $m = n$）disagg GPU·时间更省当且仅当 $2r \lt s$ | inference 9.3 §4 命题 1 |
| 共卡/分卡框架 | 共卡时分复用 vs 分卡专用的每轮时间构成与判据框架 | training 8.5 练习 4 |

**本章设定**：平台版本 KubeRay v1.8.0 / Ray 2.60.1（按 4.1）；框架版本 verl-project/verl v0.9.1（file:line 锚点 pin 此版）、OpenRLHF v0.12.0。数值设定：experience 计算按 inference 9.3 §7 集群级设定（ $n_{\mathrm{prompt}} = 512$、 $G = 8$、 $`\bar{L}_{\mathrm{out}} = 4096`$、 $T_{\mathrm{roll}} \approx 83.9$ s）；权重/同步计算按 training 8.5 的 7B/70B bf16 两档与 HybridFlow 测试床带宽两档（节点内 600 GB/s、节点间约 25 GB/s）；verl V1 基准取官方 4 节点 Qwen3.5-35B-A3B 150 步设定。其余数值为教学构造值，逐处声明。

符号区分（本书符号约定 §4.3）： $n$ = rank/GPU 数（回顾 gpu/training， $d \to n$ 翻译注）； $n_{\mathrm{GPU}}$/ $n_{\mathrm{node}}$ = fleet GPU 总数/节点数； $u_{\mathrm{GPU}}$ = GPU 利用率（指有效计算占比，非分配率）；**$G$ = GRPO 组大小**（回顾 training 8.4 / inference 9.3，本章 experience 计算用此义；cluster 8.2/8.3 的 goodput $G$ 指有效时间占比，是另一个含义，读到时要区分）； $N_a$ = actor 参数量（回顾 training 8.5）； $\mathrm{BW}$ = 同步路径有效带宽（回顾 inference 9.3 译文；training 8.5 原记号 $B$ 指带宽，本维度 $B$ 指 batch）； $T_r$/ $T_t$ = rollout/训练相时长、 $s$ = colocate 切换开销、 $r$ = disagg 跨集群广播耗时（回顾 inference 9.3 §4）； $M$ = 消息总字节、 $\alpha$ = 每消息延迟（**不是 inference 接受率**）、 $\beta$ = 每字节时间（通信模型，回顾 gpu 8.1 / training 4.1）；bytes 一律用文字写出。

**边界**：四模型显存/resharding 数学/veRL hybrid 控制模型模块逐行讲解归 training 8.5（本章回顾，**不重做模块逐行讲解、不重推 resharding**）；sleep/wake 引擎内部与 colocate 判据命题 1 归 inference 9.3（本章回顾，**不重推 $2r \lt s$**）；weight sync 的 NCCL group 构建/rendezvous/失败恢复归 4.3；TransferQueue 存储内部/reward 容量/沙箱 reward 归 4.4；NVLink/NCCL 硬件机制归 gpu。代码只到**集群架构级**（部署 config / resource pool 配置 / CRD 片段，非引擎模块逐行讲解）。本章数值为官方披露（[C]/[A] 标注）或显式教学假设；教学配置标「教学用，非生产配置」（本书约定 §6.2）。

## 2. RL 集群组件拓扑：谁作为什么存在

一个 RL 集群在机群上由哪些组件构成？把 training 8.5 §3 的两引擎拆分图落到 Ray/K8S 上，得到四类组件（[verl, docs](../references.md)，[C]，hybrid_flow / agent_loop / reward_loop 页）：

| 组件 | 载体 | 职责 | 放置 |
| --- | --- | --- | --- |
| rollout pool | Ray actor 组（推理引擎 vLLM/SGLang） | 用旧权重采样 response | 共卡或独立池（§4） |
| train pool | Ray actor 组（训练引擎 Megatron/FSDP） | 多 epoch 更新 actor/critic | 共卡或独立池（§4） |
| reward service | Ray actor 组或独立 HTTP 服务 | 打分（RM 前向 / 规则验证 / 沙箱执行） | colocate 默认或 standalone（§6） |
| replay buffer | driver 内存 / CPU Ray actor / 分布式 CPU 存储 | 缓存 experience 供训练消费 | 控制面/数据面分离（§5） |

控制面与数据面如何联动，回顾一句（**模块逐行讲解归 training 8.5 §6，本章不重做**）：hybrid 控制模型用 single-controller（driver 单进程）编排模型间数据流顺序，用 multi-controller（各 WorkerGroup 自治）执行模型内分布式计算。集群层接着讲这条控制链如何映射到资源池与数据通路——driver 把 batch 切块 dispatch 给各 WorkerGroup、collect 拼回，experience 在组件间搬运（§5 算这条搬运）。

```
RL 集群组件拓扑（分离部署形态；共卡形态见 §4）

  control plane: single-controller (driver, 不占 GPU)
     │ dispatch/collect（控制消息）
     ├──────────────┬──────────────┬─────────────┐
     ▼              ▼              ▼             ▼
 ┌─────────┐  ┌─────────┐  ┌──────────┐  ┌────────────┐
 │ rollout │  │  train  │  │  reward  │  │   replay   │
 │  pool   │  │  pool   │  │ service  │  │   buffer   │
 │ vLLM×m  │  │Megatron │  │ RM/规则/ │  │ CPU 存储/  │
 │ 独立卡池│  │ /FSDP   │  │ 沙箱HTTP │  │ Ray actor  │
 └────┬────┘  └────┬────┘  └────┬─────┘  └─────┬──────┘
      │ experience │  ▲权重     │ score        │ 采样
      └────────────┴──┴─────────┴──────────────┘
        data plane: experience/权重在组件间搬运（§5）
        权重同步 train→rollout（resharding 归 training 8.5 §4，编排归 4.3）
```

正例：verl V1 separate_async 把 rollout 放独立 standalone 池、train 放 trainer 节点，reward 可独立池，buffer 走 TransferQueue（分布式 CPU 存储）。边界反例：把 replay buffer 放在 GPU 显存里——experience 是 CPU 侧数据（token ids/logprobs），占 GPU 显存会挤掉 KV cache 与训练状态，所以 buffer 载体一律 CPU 侧（driver 内存 / CPU actor / 分布式 CPU 存储，§5）。

## 3. verl 集群放置：RayResourcePool + placement_group

verl 怎么把「角色→资源池→物理卡」这条链落到 Ray 上？答案是 **RayResourcePool + `ray.util.placement_group`**（[verl, repo](../references.md)，教学参照，v0.9.1 `verl/single_controller/ray/base.py`；**无 RayPlacementGroup 类**，v0.9.1 全树核实）。ResourcePool 是把一组进程绑定到一组预留资源的抽象；verl 用 Ray PG 实现资源预留，用 RayResourcePool 管理进程到 bundle 的映射。

**放置链逐层**（file:line pin v0.9.1）：

1. **RayResourcePool**（`base.py` L113）：`process_on_nodes`（每节点进程数列表）、`use_gpu=True`、`max_colocate_count`（默认 10）、`accelerator_type`。
2. **get_placement_groups**（L131）：strategy=**STRICT_PACK**（默认，硬约束）；bundle = `{"CPU": max_colocate_count, "GPU": 1}`（L146-148）；**每节点一个 PG**（按 `process_on_nodes` 展开，L151）；`ray.get(pg.ready())`（L160）；按 node IP 排序（L162）。
3. **ResourcePoolManager**（L185）：`resource_pool_spec`（dict[name, list[int]]）+ `mapping`（Role→pool）；`max_colocate_count=3`（L192，FSDP 三角色 actor_critic_ref / rollout / reward）；`_check_resource_available`（L226）集群总 GPU ≥ 需求总量否则 ValueError。
4. **actor 落 bundle**（`RayClassWithInitArgs.__call__` L369）：`PlacementGroupSchedulingStrategy(pg, bundle_idx)`（L398），`num_gpus` 默认 1。

bundle 的资源语义是关键：`{"CPU": max_colocate_count, "GPU": 1}` 里 **GPU:1 是 Ray 逻辑资源**（4.1 §4），**CPU 数 = max_colocate_count = 每 GPU 可共驻的 worker 进程数上限**。所以一个 bundle 预留 1 张逻辑 GPU + 若干 CPU 槽位，共驻的多个角色进程各占一个 CPU 槽位、共享这张 GPU。STRICT_PACK 硬保整 PG 单节点（4.1 命题 1），每节点一 PG + 按 IP 排序 → rank 分配与节点拓扑对齐（master_addr 取自 bundle 0）。

**colocate 的进程合并：WorkerDict**（`create_colocated_worker_cls` L984）。共卡时若每个角色各起一个 Ray actor，同一张卡上会有多份冗余 CUDA/distributed context。verl 的解法是 WorkerDict：**一个 Ray actor 内实例化全部角色类**，monkey-patch 各角色方法到父类，单 remote class 暴露所有角色方法（[verl, docs](../references.md)，[C]，ray_trainer 页）。这是资源层的进程合并语义（省 context 开销），不是控制模型逐行讲解（dispatch/collect 归 training 8.5 §6）。`spawn`（L714）再按角色前缀从 colocated WorkerGroup 拆出逻辑子组。

**对照 OpenRLHF**（[OpenRLHF, repo](../references.md)，教学参照，v0.12.0 `trainer/ray/launcher.py`）：`PPORayActorGroup._initiate_actors`（L240）bundles = `[{"GPU":1,"CPU":1}] × world_size`，strategy=**PACK**（L251，软约束）——整角色组一个 PG，允许跨节点散开（4.1 §5）。分数 GPU `num_gpus_per_actor=0.25`（colocate 时多角色共享一卡的 Ray 逻辑资源写法）。**两框架默认策略不同**：verl STRICT_PACK 硬保节点内 locality，OpenRLHF PACK 软允许散开——这是放置语义对照的一手锚点。

教学用 resource pool 配置片段（教学用，非生产配置；本章算例 $n_{\mathrm{node}} = 4$、每节点 8 卡）：

```python
# verl resource_pool_spec：global_pool 每节点 8 进程，reward 独立池
# 池间预留互斥（一节点只属一个池）：global 3 节点 + reward 1 节点 = 本章统一锚点设定 4 节点 32 卡
resource_pool_spec = {
    "global_pool": [8, 8, 8],      # 3 节点 × 8 GPU，actor/critic/ref/rollout 共卡
    "reward_pool": [8],            # reward 独立 1 节点（enable_resource_pool=True）
}
mapping = {
    "actor_rollout_ref": "global_pool",
    "critic": "global_pool",
    "reward": "reward_pool",
}
# 每节点一个 STRICT_PACK PG，bundle={"CPU":3,"GPU":1}（max_colocate_count=3）
```

> **坑**：以为存在 RayPlacementGroup 类。触发条件：按旧材料写 `RayPlacementGroup`；现象：verl v0.9.1 全树无此类，实际是 RayResourcePool + `ray.util.placement_group`。规避：放置原语以 `single_controller/ray/base.py` 的 RayResourcePool/get_placement_groups 为准（v0.9.1 全树无 RayPlacementGroup 类）。

> **提点**：rollout 最后 init（ray_trainer 页注释逐字「so that vllm can have a better estimation of kv cache memory」）——共卡下 KV 池估计依赖训练侧先占位。放置顺序也是资源计算的一部分：先让训练引擎占住显存，推理引擎再估剩余 KV 池，避免高估。

## 4. colocate vs 分离：部署形态与集群放置决策

共卡和分卡各有哪些形态？verl 同一框架内就有五档放置谱系（[verl, docs](../references.md)，[C]，v1_async_trainer / fully_async / one_step_off 页）：

| 档 | 形态 | 同步/异步 | 权重同步后端 | 版本 |
| --- | --- | --- | --- | --- |
| sync colocate（hybrid engine，默认） | actor+rollout 同卡时分 | 同步 | naive（3D-HybridEngine + sleep/wake） | 主线 |
| V1 colocate_async | 同卡池 + warmup + partial rollout | 异步 | naive | 主线 |
| V1 separate_async | 独立 standalone rollout 池 + trainer hybrid replicas（可选 step switching） | 异步 | 非 naive（nccl/nixl/mooncake） | 主线 |
| v0 one_step_off_policy | 显式划 rollout 卡，下一步生成与当前训练重叠 | 固定一步 off | NCCL | experimental，HEAD 迁 verl-recipe（pin v0.9.1） |
| v0 fully_async_policy | Trainer/Rollouter 完全分离 + MessageQueue + ParameterSynchronizer | 流式异步 | NCCL（参考 checkpoint-engine） | experimental，HEAD 迁 verl-recipe（pin v0.9.1） |

OpenRLHF 两档（[OpenRLHF, repo](../references.md)，教学参照）：**Distributed**（四模型 + vLLM 分置不同 GPU，70B+ 默认）/ **Hybrid Engine**（`--train.colocate_all` 全部共卡，sleep mode 时分，官方推荐多数负载）。AReaL 完全分离（论文四组件，[Fu et al., 2025](../references.md)，arXiv:2505.24298，[A]，异步集群拓扑详 4.3）。

**判据回顾（不重推）**：平衡同步情形（ $T_r = T_t$、 $m = n$）disagg GPU·时间更省当且仅当 $2r \lt s$（inference 9.3 §4 命题 1）；共卡/分卡的每轮时间构成与判据框架见 training 8.5 练习 4。两者前面都已讲清，本章直接引用，不重推。

**异步重叠改变判据前提**。同步分离下训练卡在 rollout 相空闲（inference 9.3 式 (2) 的 $\max$ 语义）；异步分离让 rollout 持续超前生产，训练侧从 buffer 取样本，两池重叠满载。

**命题 1**（异步重叠解除串行空闲）：分离部署下，若 rollout 稳态产出速率不低于训练消费速率、且 staleness 在预算内（training 8.5 §5 回顾），则训练卡不再等 rollout，端到端迭代时间由训练相主导，而非同步的 $\max(T_r, T_t) + r$。**证明**（要点，三步）：其一，稳态缓冲不枯竭（产出 ≥ 消费）→ 训练随时有样本可取；其二，训练卡持续计算，rollout 相被重叠隐藏，不再占训练卡的时间；其三，rollout 超前量受 staleness 预算约束（不会无限超前），权重同步每 `parameter_sync_step` 一次、开销摊薄。故迭代时间降为训练相主导。∎

代入官方基准（verl V1，4 节点 Qwen3.5-35B-A3B，150 步，[verl, docs](../references.md)，[C]）：sync 22.79 h、colocate_async 14.72 h（−35.4%）、separate_async 14.10 h（−38.1%）。**异步两档都比同步快约 35–38%，正是重叠隐藏 rollout 的兑现**；separate_async 与 colocate_async 接近（14.10 vs 14.72 h），说明收益主要来自异步重叠而非分卡本身。

用利用率读这个结果（ $u_{\mathrm{GPU}}$ = 有效计算占比）：同步分离下两池交替空闲——rollout 相训练卡闲、训练相 rollout 卡闲（回顾 inference 9.3 §4「墙钟快 2× 但卡数 2×、GPU·时间打平」），fleet $u_{\mathrm{GPU}}$ 被串行压低；异步重叠让两池同时满载， $u_{\mathrm{GPU}}$ 抬升。这是 separate_async 提速的利用率视角，与命题 1 的时间视角互补。**GPU 复用率与权重广播开销的权衡由此落到放置决策**：共卡省卡（高分配复用）但付切换 $s$ 与串行，分离付跨集群广播 $r$（回顾 $t_{\mathrm{sync}} \ge 2N_a/\mathrm{BW}$）却换来重叠满载。

**集群放置决策**（新结论）： $2r \lt s$ 判据管的是**平衡同步**情形；异步把决策变量从「切换/同步开销比」转移到「staleness 容忍 + 卡数预算」。决策路线：卡数紧、模型小、要严格 on-policy → sync colocate（省卡）；卡数够、长 CoT 长尾重、可容忍 staleness → separate_async（重叠提速）；介于两者 → colocate_async（同卡池 + partial rollout）。放置形态由 ResourcePoolManager 的 Role→pool 映射表达（§3）：共卡 = 多角色同 pool（WorkerDict 合并），分离 = rollout 独立 pool。

> **坑**：把 $2r \lt s$ 当异步情形的判据。触发条件：用平衡同步判据评估 separate_async；现象：异步下训练卡不空闲， $\max$ 串行前提不成立，判据失效。规避： $2r \lt s$ 只适用平衡同步（inference 9.3 §4 命题 1 前提）；异步决策看 staleness 预算与卡数预算（命题 1）。

## 5. 组件间 experience 数据流：带宽与延迟

experience 在组件间搬运，会不会把链路打满？先算每轮 experience 体积，再比链路带宽——结论是**带宽远不是瓶颈，瓶颈在 driver 聚合内存与往返延迟**。

**命题 2**（experience 带宽需求上界）：每轮迭代 experience 数据流的带宽需求为

$$
\mathrm{BW}_{\mathrm{exp}} = \frac{n_{\mathrm{prompt}} \cdot G \cdot \bar{L}_{\mathrm{out}} \cdot \mathrm{bytes}_{\mathrm{tok}}}{T_{\mathrm{iter}}} \qquad (1)
$$

且远低于节点内/节点间链路带宽。**符号**： $n_{\mathrm{prompt}}$ = 每轮 prompt 数； $G$ = GRPO 组大小； $`\bar{L}_{\mathrm{out}}`$ = 平均 response 长度； $`\mathrm{bytes}_{\mathrm{tok}}`$ = 每 token experience 字节（教学设定：response_ids 4 B + rollout_log_probs 4 B + response_mask 1 B = 9 B）； $T_{\mathrm{iter}}$ = 迭代时长。**证明**（路线：体积 → 除以时长 → 比链路，三步）：其一，每轮生成 $`n_{\mathrm{prompt}} \cdot G \cdot \bar{L}_{\mathrm{out}}`$ 个 token，每 token 携带 $`\mathrm{bytes}_{\mathrm{tok}}`$ 字节 experience；其二，除以迭代时长得平均带宽需求；其三，代入数值与链路带宽比较。∎

代入本章算例（ $n_{\mathrm{prompt}} = 512$、 $G = 8$、 $`\bar{L}_{\mathrm{out}} = 4096`$、 $`\mathrm{bytes}_{\mathrm{tok}} = 9`$ B、 $T_{\mathrm{iter}} \approx T_{\mathrm{roll}} = 83.9$ s，回顾 inference 9.3 §7）：每轮 token 数 $512 \times 8 \times 4096 = 1.678 \times 10^{7}$，experience 体积 $1.678 \times 10^{7} \times 9 \approx 1.51 \times 10^{8}$ B ≈ 151 MB； $`\mathrm{BW}_{\mathrm{exp}} = 151\ \mathrm{MB} / 83.9\ \mathrm{s} \approx 1.8`$ MB/s。对照链路（HybridFlow 测试床设定）：节点内 NVLink 600 GB/s = $6 \times 10^{5}$ MB/s、节点间 25 GB/s = $2.5 \times 10^{4}$ MB/s。**1.8 MB/s 比最慢链路还低约 4 个数量级**——experience 数据流根本打不满链路。

> **说明**：9 B 与 12 B 的差别。本章 $`\mathrm{bytes}_{\mathrm{tok}} = 9`$ B 是 experience **最小载荷**（response_ids 4 + rollout_log_probs 4 + response_mask 1）；4.4 §3.1 数据管线计算用 $b_{\mathrm{tok}} = 12$ B（在此基础上加元数据 / 其他 3 B）。差异源于计入字段集不同——本章算组件间搬运的最小载荷下界，4.4 算含元数据的完整 buffer 载荷；两章各自符号段声明，「文本 RL 数据面非带宽瓶颈」的结论一致，不互推。

那瓶颈在哪？两处。其一，**driver 聚合内存**：v0 sync 把整批 DataProto 存在 driver 进程内存（[verl, docs](../references.md)，[C]，hybrid_flow 页），所有 experience 过 driver 一手，规模一大 driver 内存吃紧。其二，**往返延迟**：single-controller 每阶段 dispatch/collect 一次 RPC 往返，阶段数 × 单次延迟构成控制开销（控制模型机制归 training 8.5 §6，本章只讲数据流后果）。这两处都不是带宽问题，是**聚合点与延迟**问题——正是控制面/数据面分离的动机：把 experience 数据面从 driver 卸载到分布式 CPU 存储（TransferQueue，tag→meta server / value→storage units，4.4 详展），driver 只管控制消息。

buffer 载体的拓扑级对照（存储内部归 4.4）：

| 形态 | buffer 载体 | 位置 |
| --- | --- | --- |
| verl v0 sync | DataProto batch | driver 进程内存 |
| verl V1 async | TransferQueue | 控制面 controller + 数据面分布式 CPU 存储 |
| verl fully_async（v0） | MessageQueue | CPU-only Ray actor（不占 GPU） |
| OpenRLHF | NaiveReplayBuffer | actor 进程内，cpu_offload 默认 |

> **提点**：experience 是 CPU 侧数据（token ids/logprobs），带宽需求低但体积随规模线性涨——优化方向不是换更快链路，而是把聚合点从 driver 分散到分布式存储（控制面/数据面分离）。这与 inference 侧 KV cache 的带宽瓶颈（PD 分离，inference 8.3）是两类不同的数据流，别混。

## 6. reward model 独立 serving

reward 该共卡还是独立服务？verl 给两种放置（[verl, docs](../references.md)，[C]，reward_loop 页）：**Colocate（默认）**——RM 与 actor/rollout/ref 同池，全部 rollout 完成后唤醒 RM 推理；**Standalone**——独立池（`reward.reward_model.enable_resource_pool`，自己的 nnodes/n_gpus_per_node），**逐样本流式 reward**。

流式 reward 的条件（reward_loop 页逐字）：rule-based reward，或 RM 有独立资源池 → reward worker handles 直接交给 AgentLoopManager，每条样本 rollout 完立即算 reward。独立 serving 的拓扑新增是 **reward router**：每个 RM 独立 server 注册到 router，LB 转发，对用户 reward 函数暴露单一 router 地址（DisRM 走 HTTP classify、GenRM 走 chat_complete）。RewardLoopManager 跑在 single controller，RewardWorker 分布所有节点（`reward.num_workers` 配并行度）。

正例：RLVR 规则奖励（字符串匹配/单元测试）是 CPU 密集，独立 CPU 服务即可，不占 GPU；边界反例：把大 RM 共卡且不留显存余量——RM 唤醒时与 rollout KV/训练状态争显存，须 offload 错峰（回顾 inference 9.3 sleep/wake）。reward 容量计算（回顾 inference 9.1 sizing）与沙箱 reward（SandboxFusion）归 4.4，本章只讲 serving 拓扑。

## 7. KubeRay RayJob 部署 RL 作业：编排模式

RL 框架自带 K8S 部署模板吗？**三框架均无原生 KubeRay manifest**（verl v0.9.1 / OpenRLHF v0.12.0 / AReaL v2.1.1 全仓 grep 核实）：verl 官方 K8S 路径是 **SkyPilot on K8S**（`skypilot[kubernetes]`，`sky launch verl-ppo.yaml`）+ **CI 用 KubeRay RayJob**（`.github/workflows/nightly_ascend_multinode.yml` 的 RayJob submitter）；OpenRLHF 官方多节点是 **SLURM**（srun + pyxis 容器，repo/docs 零 K8S 命中）；AReaL `scheduler.type=ray` 可跑在任意 Ray 集群（含 KubeRay 起的），论文设定是 SLURM。

**编排模式结论**：RL 框架普遍**只到 Ray 层**，K8S 承载经 KubeRay（RayCluster/RayJob）或 SkyPilot 间接完成，框架自身不感知 K8S。「RL 集群上 K8S」= 两层调度叠加：**K8S/Kueue 管 Pod 准入与配额（4.1 §8），Ray PG 管 bundle 原子预留与角色放置（§3）**。

RayJob 包装 RL 作业的映射（4.1 §3 submitter 语义落到 RL）：`entrypoint` = `python3 -m verl.trainer.main_ppo …`（或 OpenRLHF `train_ppo_ray`），`runtimeEnvYAML` = working_dir/pip 依赖，`entrypointNumGpus` = driver 资源（**driver 不占卡，verl 官方建议 main_task 不调度到 Ray head**，hybrid_flow 页）。verl/OpenRLHF 的 `ray job submit --address http://…:8265 --runtime-env…` 工作流正是 RayJob submitter 所包装的东西——用户侧缺 KubeRay 模板，恰是本章补的编排知识。

教学用 RayJob 部署 RL 片段（教学用，非生产配置；映射 verl entrypoint）：

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: verl-grpo
  labels:
    kueue.x-k8s.io/queue-name: rl-queue   # Kueue 准入（4.1 §8）
spec:
  entrypoint: python3 -m verl.trainer.main_ppo trainer.nnodes=4
  runtimeEnvYAML: |
    working_dir: ./verl
    pip: ["verl==0.9.1"]
  entrypointNumCpus: 4          # driver 资源，不占 GPU
  shutdownAfterJobFinishes: true
  rayClusterSpec:
    rayVersion: "2.60.1"
    headGroupSpec:
      rayStartParams: {num-cpus: "0"}   # head 不跑 actor（4.1 §7）
    workerGroupSpecs:
    - groupName: gpu
      replicas: 4
      template:
        spec:
          containers:
          - name: ray-worker
            resources:
              limits: {nvidia.com/gpu: 8}
```

> **坑**：以为 RL 框架有开箱即用的 KubeRay helm chart。触发条件：找 verl/OpenRLHF 的官方 K8S 模板；现象：verl 只有 SkyPilot 示例 + CI RayJob，OpenRLHF 只有 SLURM 脚本。规避：K8S 承载须自己写 RayCluster/RayJob CRD（本节映射），或用 SkyPilot 间接起 Ray 集群；框架本身不感知 K8S（verl multinode 页 / OpenRLHF multi-node 页）。

## 总结

本章的心智模型：RL 集群是四组件加一条每轮必走的权重同步边——rollout pool、train pool、reward service、replay buffer 各作为 Ray actor 组或服务存在，buffer 载体一律 CPU 侧；框架自身只到 Ray 层，K8S 承载靠 KubeRay 建 Pod、Kueue 管准入，与 Ray PG 放置叠成两层调度。verl 用 RayResourcePool 加每节点一个 STRICT_PACK PG 硬保节点内 locality，bundle 的 GPU:1 是逻辑资源、CPU 数才是每卡共驻进程上限，WorkerDict 把多角色合并进一个 actor 省 CUDA context；OpenRLHF 默认 PACK 软约束允许跨节点散开。共卡还是分卡的判据要分情形：2r < s 只管平衡同步，异步重叠让训练卡不再等 rollout，官方基准 sync 22.79 h 降到 separate_async 14.10 h（−38.1%），且与 colocate_async 14.72 h 接近——收益主要来自重叠而非分卡本身。experience 数据流不是带宽问题：算例每轮 151 MB、约 1.8 MB/s，比最慢链路还低约 4 个数量级，真正的瓶颈是 driver 聚合内存与 dispatch/collect 往返延迟，这正是控制面/数据面分离的动机。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 见 |
| --- | --- | --- |
| 训练侧/引擎侧计算回顾不重推（38N/20N、 $t_{\mathrm{sync}} \ge 2N_a/\mathrm{BW}$、3D-HybridEngine、hybrid 控制模型、sleep/wake、 $2r \lt s$）；本章讲集群拓扑/放置/联动 | §1 回顾表 | §1、training 8.5 / inference 9.3 |
| RL 集群四组件：rollout pool / train pool / reward service / replay buffer；buffer 载体一律 CPU 侧 | §2 表 + 图 | §2 |
| verl 放置 = RayResourcePool + ray.util.placement_group（无 RayPlacementGroup 类）；每节点一 STRICT_PACK PG，bundle {CPU:max_colocate_count, GPU:1}；WorkerDict 进程合并 | §3 file:line | §3、练习 1 |
| OpenRLHF 整组 PACK（软）+ 分数 GPU 0.25；verl STRICT_PACK（硬）——默认策略差异是放置语义对照锚 | §3 对照 | §3、4.1 §5 |
| 放置谱系 verl 五档 / OpenRLHF 两档 / AReaL 分离； $2r \lt s$ 管平衡同步，异步决策看 staleness + 卡数预算 | §4 表 + 命题 1 | §4、练习 2 |
| 异步重叠解除串行空闲；官方 sync 22.79 h → colocate_async 14.72 h（−35.4%）/ separate_async 14.10 h（−38.1%） | 命题 1 | §4、练习 2 |
| experience 带宽需求 $`\mathrm{BW}_{\mathrm{exp}} = n_{\mathrm{prompt}} G \bar{L}_{\mathrm{out}} \mathrm{bytes}_{\mathrm{tok}} / T_{\mathrm{iter}}`$ ≈ 1.8 MB/s ≪ 链路；瓶颈 = driver 聚合内存 + 往返延迟 → 控制面/数据面分离 | 式 (1)、命题 2 | §5、练习 3 |
| reward colocate 默认 / standalone 流式 + reward router LB；容量/沙箱归 4.4 | §6 | §6、4.4 |
| 三框架无原生 KubeRay manifest（verl=SkyPilot+CI RayJob / OpenRLHF=SLURM / AReaL scheduler.type=ray）；两层调度叠加 K8S/Kueue 管 Pod 准入 + Ray PG 管放置 | §7 | §7、练习 4 |

## 练习

1.（计算 · [10]）放置链与 bundle 语义（§3）。(a) verl `process_on_nodes=[8,8,8,8]`、`max_colocate_count=3` 时，每节点 PG 的 bundle 是什么、共几个 PG？(b) bundle 里 GPU:1 与 CPU:3 各是什么语义？(c) OpenRLHF `num_gpus_per_actor=0.25` 时一张物理 GPU 可共驻几个角色 actor？(d) verl 与 OpenRLHF 默认 PG 策略各是什么、硬软如何？校验：(a) 每节点 8 bundle {CPU:3,GPU:1}、4 个 PG（每节点一 PG）；(b) GPU:1 逻辑资源、CPU:3 = 每 GPU 共驻进程上限（§3）；(c) 4 个（1/0.25）；(d) verl STRICT_PACK 硬 / OpenRLHF PACK 软（4.1 §5）。

2.（推导 · [20]）命题 1（异步重叠）与放置决策。(a) 复述命题 1 的三步证明路线；(b) 用官方基准算 separate_async 相对 sync 的提速百分比，并解释为什么 separate_async 与 colocate_async 接近；(c) 说明 $2r \lt s$ 判据为什么不能直接用于异步情形；(d) 给卡数紧/严格 on-policy 与卡数够/长 CoT 长尾重两种场景各选放置档。校验：(b) $(22.79 - 14.10)/22.79 \approx 0.381$（即 38.1%，verl V1 官方表）；(c) 异步下训练卡不空闲、 $\max$ 串行前提不成立（§4 坑注）；(d) sync colocate / separate_async（§4 决策路线）。

3.（推导 · [30]）证明命题 2（experience 带宽需求上界）并扩展。(a) 从每轮 token 数与每 token 字节推出式 (1)；(b) 代入本章算例算 $`\mathrm{BW}_{\mathrm{exp}}`$ 并与 600 GB/s / 25 GB/s 比较，给出数量级差；(c) 若 $n_{\mathrm{prompt}}$ 与 $`\bar{L}_{\mathrm{out}}`$ 各翻倍， $`\mathrm{BW}_{\mathrm{exp}}`$ 如何变，是否仍远低于链路；(d) 论证为什么瓶颈是 driver 聚合内存与往返延迟而非带宽，并指出控制面/数据面分离如何缓解。校验：(b) ≈ 1.8 MB/s，比 25 GB/s 低约 4 个数量级（式 (1)）；(c) 翻 4 倍 ≈ 7.2 MB/s 仍 ≪ 链路；(d) 与 §5 两处瓶颈一致，TransferQueue 卸载数据面（4.4）。

4.（代码 · [30]）KubeRay RayJob 部署映射（§7）。给定教学 RayJob 片段：(a) 指出 entrypoint/runtimeEnvYAML/entrypointNumCpus 各映射 verl 工作流的什么；(b) 为什么 head `num-cpus:"0"`、driver 不占 GPU；(c) `kueue.x-k8s.io/queue-name` label 触发哪层调度、与 Ray PG 放置如何分工；(d) 先预测再核对：verl/OpenRLHF 是否有原生 KubeRay helm chart，官方 K8S 路径各是什么。校验：(a) entrypoint=main_ppo、runtimeEnv=working_dir/pip、entrypointNumCpus=driver 资源（§7）；(b) head 不跑 actor（4.1 §7）、main_task 不调度到 head（hybrid_flow 页）；(c) Kueue 准入整集群 Pod + Ray PG 原子预留 bundle（4.1 §8）；(d) 无原生 chart，verl=SkyPilot+CI RayJob / OpenRLHF=SLURM（verl multinode 页 / OpenRLHF multi-node 页）。

## 参考

- [Sheng et al., 2024](../references.md)：HybridFlow: A Flexible and Efficient RLHF Framework（key: hybridflow），arXiv:2409.19256，[A]，2026-11-29 核实——single-controller/multi-controller hybrid 控制模型（回顾，模块逐行讲解归 training 8.5 §6）、3D-HybridEngine 零冗余（回顾 training 8.5 §4）、测试床带宽两档（600 GB/s / 25 GB/s）；cluster 锚编排侧（§1/§4/§5）
- [verl, repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo），教学参照·官方实现，tag 1876b06d，2026-11-29 核实（file:line pin v0.9.1 tarball）——single_controller/ray/base.py RayResourcePool L113 / get_placement_groups L131（STRICT_PACK 默认、bundle {CPU:max_colocate_count,GPU:1} L146-148、每节点一 PG L151、IP 排序 L162）/ ResourcePoolManager L185（max_colocate_count=3 L192）/ _check_resource_available L226 / create_colocated_worker_cls L984 WorkerDict / spawn L714 / RayClassWithInitArgs L369（PlacementGroupSchedulingStrategy L398）；无 RayPlacementGroup 类；无原生 KubeRay manifest（SkyPilot + CI RayJob）（§3/§7）
- [verl, docs](../references.md)：verl 官方 docs（key: verl-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——hybrid_flow 两层 dataflow / 三 WorkerGroup / main_task 不调度到 head；v1_async_trainer 三模式 + 官方基准 sync 22.79 h / colocate_async 14.72 h / separate_async 14.10 h；reward_loop colocate 默认 / standalone 流式 + reward router；agent_loop wake/sleep；fully_async/one_step_off HEAD 迁 verl-recipe（pin v0.9.1）（§2/§4/§6）
- [OpenRLHF, repo](../references.md)：OpenRLHF/OpenRLHF v0.12.0（key: openrlhf-repo），教学参照·官方实现，2026-11-27，2026-11-29 核实（file:line pin v0.12.0 tarball）——launcher.py L240/L251 strategy=PACK 软 + 分数 GPU num_gpus_per_actor=0.25；Distributed/Hybrid Engine 两档；NaiveReplayBuffer cpu_offload 默认；无原生 K8S/KubeRay（SLURM srun+pyxis）（§3/§4/§5/§7）
- [Hu et al., 2024](../references.md)：OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework（key: openrlhf），arXiv:2405.11143，[A]，2026-11-29 核实——分卡放置立场（70B+）、生成阶段 ~80% 墙钟时间（回顾 training 8.5 §1/§7）（§4）
- [Fu et al., 2025](../references.md)：AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning，arXiv:2505.24298，[A]（key: areal），2026-11-29 核实——完全分离四组件拓扑（§4，异步集群拓扑详 4.3）；staleness 准入 / interruptible generation 详 4.3（回顾，不重推）
- [KubeRay, repo](../references.md)：kuberay-project/kuberay v1.8.0（key: kuberay-repo），教学参照·官方实现，2026-11-29 核实——RayJob submitter 包装 ray job submit、Kueue 原生支持（§7，详 4.1）
- training 8.5（§2 四模型显存 / §3 两引擎 / §4 weight sync resharding / §6 hybrid 控制模型模块逐行讲解 / §7 OpenRLHF 对照 / 练习 4 共卡分卡框架）、inference 9.3（§2 sleep/wake / §4 colocate 判据命题 1 $2r \lt s$ / §7 rollout 吞吐）：纯文字回顾指引，不重推、不重做模块逐行讲解（§1/§4/§5）
