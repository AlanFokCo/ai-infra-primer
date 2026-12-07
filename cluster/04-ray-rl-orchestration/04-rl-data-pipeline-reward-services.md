# 4.4 RL 数据管线与 Reward 服务（RL Data Pipeline and Reward Services）

> 一条轨迹从 prompt 到梯度，要在 rollout、reward、replay buffer、trainer 四个集群组件之间走一条数据路——这条路走 object store 还是直传、reward 用 GPU 模型还是 CPU 沙箱、管线满了谁先停？本章回答四个问题：experience 数据放在哪、控制面与数据面怎么分离（TransferQueue = AsyncFlow，tag → meta server / value → 分布式 CPU storage）；experience 传输带宽（rollout 产出速率 × 序列长 × bytes vs 组件间带宽，文本 RL 数据面不是带宽瓶颈）；reward 服务容量（RM scoring 是 prefill-only，回顾 inference 9.1 sizing 式 (6)，新讲 = RL reward 负载）；code execution reward 沙箱编排（SandboxFusion lite 隔离 + 并发 / 启动 → 9.2/9.3）与多轮 agent 数据流 | 前置：4.2（RL 集群组件拓扑）、4.3（weight sync / 版本 backpressure）；training 8.5 §1（数据流算法侧，回顾）、training 9.5 §1（RLVR 规则验证器，回顾）、inference 9.1（prefill sizing / 排队余量，回顾不重推）、inference 5.1（推理引擎，回顾）；下游 9.1（隔离机制）/ 9.2（warm pool）/ 9.3（RL 沙箱选型） | 锚点：verl-project/verl v0.9.1（[verl, repo](../references.md)，教学参照）、verl 官方 docs（[verl, docs](../references.md)，[C] 官方规格披露·一手权威）、AsyncFlow / TransferQueue（[Han et al., 2025](../references.md)，arXiv:2507.01663，[A]）、Ascend/TransferQueue（[TransferQueue, repo](../references.md)，教学参照）、bytedance/SandboxFusion（[SandboxFusion, repo](../references.md)，教学参照）、OpenRLHF v0.12.0（[OpenRLHF, repo](../references.md)，教学参照）、AReaL v2.1.1（[AReaL, repo](../references.md)，教学参照）——版本 2026-11-29 一手核实

## 1. 数据管线全景：四个组件一条路

一条轨迹从 prompt 到梯度要经过几个组件、数据走哪条路？先把全景画出来，再看本章设定与符号。

```
RL 数据管线全景（集群组件数据流，V1 async 设定）

  prompt dataset
       │ 采样
       ▼
  ┌──────────┐   轨迹（tokens+logprobs+mask）   ┌──────────────┐
  │ rollout  │ ───────────────────────────────► │ replay buffer │
  │ 引擎池   │                                   │ (TransferQueue│
  └────┬─────┘                                   │  tag→meta     │
       │ response                                │  value→storage│
       ▼                                         └──────┬───────┘
  ┌──────────┐   reward score                          │ 采就绪 batch
  │ reward   │ ──────────────────────────────────────► │
  │ 服务     │   （RM GPU / 规则 CPU / 沙箱 CPU）        ▼
  └──────────┘                                   ┌──────────┐
       ▲                                         │ trainer  │
       └── 流式：每条 rollout 完立即算 reward     │ 训练池   │
           （standalone RM / rule / sandbox）     └────┬─────┘
                                                      │ 新权重（4.3 weight sync）
                                                      └──► rollout
```

算法侧的数据流（rollout → 打分 → advantage → 更新 → 同步）已在 training 8.5 §1 讲清，引擎侧的 sleep/wake 与 partial rollout 归 inference 9.3——本章回顾不重推，讲的是**集群组件间的数据放置 / 传输 / 容量 / 背压**：experience 放在哪个组件的哪种存储（§2）、组件间带宽够不够（§3）、reward 服务要多少硬件（§4）、沙箱 reward 的并发与启动（§5）、管线满了谁先停（§6）。

**本章设定**：平台版本 verl v0.9.1 V1 async（TransferQueue 数据面）/ OpenRLHF v0.12.0 / AReaL v2.1.1。数值设定（教学构造，逐处声明）：rollout 聚合 decode 吞吐 $\Theta = 2 \times 10^{5}$ tokens/s（按 inference 9.3 §7 教学设定）、平均 response 长 $\bar T_{\mathrm{out}} = 4096$、prompt 长 $T_{\mathrm{in}} = 1024$、GRPO 组大小 $n_{\mathrm{grp}} = 8$、训练批 $B = 512$ 轨迹；reward model $N_{\mathrm{rm}} = 7 \times 10^{9}$ bf16、 $L = 32$、 $d_{\mathrm{model}} = 4096$；硬件按 inference 9.1 设定 H100（ $F_P = 494.75$ TFLOPS = MFU 0.5 × 989.5， $\rho = 0.72$ attainment 上界，回顾不重推）。

**符号区分**（本书符号约定 §4.3）： $B$ = batch、 $T$ = 序列长、 $\mathrm{bytes}$ 一律写文字； $n_{\mathrm{GPU}}$ = fleet GPU 总数、 $u_{\mathrm{GPU}}$ = GPU 利用率（下标写全；单字母 $u$ 在别处另有含义）； $G$ = goodput（**有效时间占比**，cluster 约定；**区别于 training $G$ = GRPO 组大小**——本章组大小写 $n_{\mathrm{grp}}$）； $\Theta$ = rollout 聚合 decode 吞吐（tokens/s，按 inference 9.3）。**排队语义**（回顾 inference 1.3/9.1，不重推 M/M/1/Kingman）： $\lambda$ = 到达率（req/s）、 $\mu$ = 服务率、 $\rho$ = 排队利用率 / 负载因子；配额写 $q_{\mathrm{quota}}$（下标写全；inference 9.1 的 $q$ = TTFT 排队预算，单写 $q$ 指那个含义）；GPU 时价按 inference 9.1 保留 $u_P / u_D$（本章不代入成本）。本章局部符号： $C$ = 并发沙箱数（**inference 9.1 的 $C$ = 并发序列数，对象不同，局部声明**）； $b_{\mathrm{tok}}$ = 每 token experience 字节数（教学设定）； $\tau_t$ = 训练步时长（s/版本，教学构造值见 §6）。

## 2. Experience 数据放置与 locality：控制面 / 数据面分离

experience（经验数据）就是 rollout 产出、训练要消费的轨迹载荷——token ids、logprobs、mask 等。轨迹存在哪？先回答一个更基本的问题：experience 的「元数据」（这条轨迹就绪没、属于哪个 GRPO 组）和「载荷」（token ids / logprobs / mask）该不该放在同一个地方？答案是不该——元数据小、要全局可见、要频繁查；载荷大、要就近读、要分布式存。把两者分开，就是控制面 / 数据面分离。

### 2.1 放置谱系对照

各框架的 buffer 载体与位置（各框架官方 docs/repo 设定，版本锚见各行）：

| 系统 | buffer 载体 | 位置 | 关键语义 |
| --- | --- | --- | --- |
| verl sync（v0） | DataProto batch | driver 进程内存 | 整批 dispatch/collect，无独立 buffer |
| verl V1 async | TransferQueue | 控制面 controller；数据面分布 Ray 节点 CPU DRAM | tag→meta / value→storage；字段就绪才可消费 |
| verl fully_async（v0.9.1） | MessageQueue = Ray actor | CPU-only actor（num_cpus=2） | 单样本 put/get，满则丢 |
| OpenRLHF v0.12.0 | NaiveReplayBuffer | actor trainer 进程内，cpu_offload=True 默认 | append 即搬 CPU；limit≤0 无限 |
| AReaL（论文） | replay buffer + distributed storage | rollout controller 桥接 | 数据只用一次；老轨迹优先 |
| slime | Data Buffer | Ray object-store 默认 / straw+JuiceFS 可选 | straw 模式 Ray 只走控制消息与引用 |

读表两条结构线。其一，**载荷从 GPU 显存 → driver 内存 → CPU actor → 分布式 CPU 存储**逐步外移：同步整批小时代 driver 内存够用，异步流式 + 长 CoT + 多模态把载荷推到分布式 CPU。其二，**控制面与数据面从合一到分离**：v0 sync 的 DataProto 把元数据与载荷捆在一个 batch 里随 dispatch 走；TransferQueue 把 tag 与 value 拆到两类组件。slime 的 straw 模式是分离的另一实现——Ray object-store 只走控制消息与引用，数据面走共享 JuiceFS。

### 2.2 TransferQueue = AsyncFlow：tag → meta / value → storage

TransferQueue 是 verl V1 的数据面（Ascend/TransferQueue，verl v0.9.1 requirements.txt git 依赖），论文即 AsyncFlow（[Han et al., 2025](../references.md)，arXiv:2507.01663，[A]）。其分离结构（[TransferQueue, repo](../references.md)，教学参照，HEAD 3727c648）：

- **控制面**：TransferQueueController 跟踪每样本生产 / 消费状态元数据（tag）；**某样本的全部必需字段就绪才可被下游消费**；每计算任务（generate_sequences / compute_log_prob …）独立消费历史，同字段多任务互不干扰。
- **数据面**：StorageManager 可插拔；SimpleStorage（默认）= 分布式 CPU 存储，storage units 分布在 Ray 节点上，可选 SSD offload；2D 结构（行 = 样本、列 = 任务字段），**按行数均衡（不计 payload 大小——官方自认局限）**。
- **key 结构**：uid、session_id、index 三段以下划线连接（uid = prompt 采样时生成；session_id = GRPO 组 [0, n_grp)；index = 组内轨迹序）；raw prompt 另存 key uid；status 跟踪组采样 pending/running/finished/failure（verl replay_buffer.py L64 docstring）。字面格式：

```
TransferQueue key（verl replay_buffer.py L64）
  轨迹 key    = {uid}_{session_id}_{index}
  raw prompt  = {uid}
```

官方数字（[verl, docs](../references.md)，[C] / [TransferQueue, repo](../references.md)）：verl 集成（PR#5401）**128 × H100 多模态后训练端到端 +49.1%**；Dressage 集成后 32 节点 GLM-5.2 **master 节点数据面峰值内存 −91%**。−91% 正是分离的兑现：载荷不再堆在 master，分布到各节点 storage units，master 只留元数据。

> **提点**：「字段就绪才可消费」是流式管线的解耦键——rollout 写完 tokens 字段就能开始下一条，不必等 reward 字段就绪；reward 服务独立消费自己关心的字段。控制面跟踪就绪状态，数据面各取所需，组件间无显式同步等待。这是 §6 背压的结构前提。

## 3. Experience 传输带宽：文本 RL 数据面不是带宽瓶颈

组件间要搬多少字节、链路够不够？路线：先算每 token experience 字节数，再乘 rollout 产出速率得写 / 读带宽，最后对照组件间链路带宽与 weight sync 流量——关键一步是认出文本 RL 的 experience 流量比权重同步小几个数量级。

### 3.1 每 token 字节与写读速率

一条轨迹的 experience 载荷（教学设定，逐项声明）：response token ids（int32，4 B/token）+ rollout logprobs（fp32，4 B/token）+ loss mask（1 B/token）+ 元数据 / 其他（3 B/token）= $b_{\mathrm{tok}} = 12$ B/token（4.2 组件间数据流取每 token 9 B 最小载荷——response_ids 4 + rollout_log_probs 4 + response_mask 1；本章另计 3 B 元数据 / 其他得 12 B，两章差的 3 B 就是元数据）。rollout 聚合产出 $\Theta = 2 \times 10^{5}$ tokens/s，故 buffer 写速率

$$
R_{\mathrm{exp}} = \Theta \cdot b_{\mathrm{tok}} \qquad (1)
$$

代入： $2 \times 10^{5} \times 12 = 2.4 \times 10^{6}$ B/s = **2.4 MB/s**。trainer 读速率同量级（消费 = 生产，稳态）。对照组件间节点链路 25 GB/s（training 8.5 设定）：利用率约 0.0096%（ $2.4 \times 10^{6} / 25 \times 10^{9}$）。再对照 weight sync：7B 每步 $2 N_a = 14$ GB（4.3 §2），是 experience 秒级流量的数千倍。**结论：文本 RL 的 experience 数据面不是带宽瓶颈**——编排重点是容量 / locality / 控制面（§2），不是链路带宽。

> **坑**：把文本 RL 的带宽结论外推到多模态。触发条件：image / video 载荷每样本可达 MB–GB 级， $b_{\mathrm{tok}}$ 设定失效；现象：以为数据面永远不是瓶颈。规避：TransferQueue 的 +49.1% 恰是**多模态**后训练设定（§2.2），多模态数据面才可能是带宽 / 容量瓶颈；本节 12 B/token 只适用文本 token 流，换多模态须重算载荷。

### 3.2 buffer 容量

带宽不是瓶颈，容量由什么决定？在途 batch 数由 4.3 版本 backpressure 定（ $Q \le \eta + 1$，准入式）。取 $\eta = 4$ → $Q = 5$ batch、 $B = 512$ 轨迹/batch、长 CoT $T = 32768$ token、 $b_{\mathrm{tok}} = 12$ B：

$$
\mathrm{Mem}_{\mathrm{buf}} = Q \cdot B \cdot T \cdot b_{\mathrm{tok}} \qquad (2)
$$

代入： $5 \times 512 \times 32768 \times 12 = 1.007 \times 10^{9}$ B ≈ **1.0 GB**。分布在 Ray 节点 CPU DRAM（SimpleStorage），单节点摊不到 1 GB——容量也不是文本 RL 的硬约束。但两条会把它推紧：长 CoT 长度漂移（ $T$ 涨，training 8.5 §8 回顾）与多模态载荷（ $b_{\mathrm{tok}}$ 涨）。Dressage 的 −91% master 内存（§2.2）说的不是总容量，而是**集中 vs 分布**：载荷堆 master 时峰值内存爆，分布到 storage units 后 master 只留 tag。所以容量的编排读法是「分布放，别集中」，不是「加内存」。

## 4. Reward 服务容量：RM scoring 是 prefill-only

reward 要多少硬件？先分三条路径，再对 GPU RM 路径做 sizing（公式回顾 inference 9.1，负载换成 RL reward）。

### 4.1 三条 reward 路径与拓扑

| 路径 | 计算载体 | 机制 | 锚 |
| --- | --- | --- | --- |
| 学习 RM | GPU 推理服务 | 对 (prompt+response) 前向取标量分，**prefill-only 无 decode** | inference 5.1 引擎回顾 |
| 规则验证器（RLVR） | CPU 子进程 | 数学符号等价 / 格式判定， $r \in \lbrace 0, 1 \rbrace$（回顾 training 9.5 式 (1)） | verl math_verify.py |
| code execution | CPU 隔离沙箱 | 抽代码跑单测，全过为 1（§5） | SandboxFusion |

RM serving 拓扑（[verl, docs](../references.md)，[C]，reward_loop）：**colocate（默认）**= RM 与 actor/rollout/ref 同池，全部 rollout 完成后唤醒 RM 推理；**standalone** = 独立池（`reward.reward_model.enable_resource_pool`），逐样本流式 reward。reward router 把多个 RM server 统一成一个地址做 LB；DisRM 走 HTTP classify、GenRM 走 chat_complete。OpenRLHF 的 Reward 是独立 Ray actor group（distributed）或 colocate_critic_reward；AReaL 的 Reward Service 是论文四组件之一（4.3 §4.1）。编排层的要点：**放置决定到达形态与延迟**——colocate 批量到达（reward 延迟 = 整个 rollout 相），standalone 流式到达（reward 延迟藏在 rollout 里，每条完成立即算）。流式条件（reward_loop L82-83 逐字）：rule-based reward，或 RM 有独立资源池。

### 4.2 RM sizing：inference 9.1 式 (6) 换上 RL 负载

路线：把 RM scoring 当 prefill-only 负载，套 inference 9.1 的 prefill sizing 式 (6)，负载换成 RL 轨迹完成率 × 每轨迹 scoring FLOPs——关键一步是认出 RM 不 decode，只算一遍前向，所以走 prefill 算力闸而非 decode 带宽闸。

**命题 1**（RM scoring 是 prefill-only 负载）：reward model 对整条轨迹一次前向取标量分，无自回归 decode，故其容量由 prefill 算力闸定，不由 decode 带宽闸定。**证明**（要点）：scoring 的输入 (prompt+response) 已完整给定，前向一遍即出分，无逐 token 生成；decode 带宽闸的前提是每步全读 KV 的自回归串行（inference 9.1 §4 回顾），scoring 无此串行，故带宽闸不适用、只剩算力闸。证毕。完整展开留作练习 3(a)。

回顾 inference 9.1（不重推）：prefill sizing $n_P \ge \sum_i \lambda_i f_{P,i} / (F_P \rho_P)$（式 (6)）；每请求 prefill FLOPs $f_P = 2N(T_{\mathrm{in}} - \delta) + 2L d_{\mathrm{model}}(T_{\mathrm{in}}^2 - \delta^2)$（式 (5)，命中折减 $\delta$）； $F_P = 494.75$ TFLOPS、 $\rho_P = 0.72$（attainment 上界，§2 三上界取最小）。RM scoring 无 cache 命中（ $\delta = 0$），输入是整条轨迹 $T = T_{\mathrm{in}} + \bar T_{\mathrm{out}} = 1024 + 4096 = 5120$ token，故

$$
f_{\mathrm{rm}} = 2 N_{\mathrm{rm}} T + 2 L d_{\mathrm{model}} T^2 \qquad (3)
$$

代入（ $N_{\mathrm{rm}} = 7 \times 10^{9}$、 $L = 32$、 $d_{\mathrm{model}} = 4096$、 $T = 5120$）：线性项 $2 \times 7 \times 10^{9} \times 5120 = 7.168 \times 10^{13}$，attention 项 $2 \times 32 \times 4096 \times 5120^2 = 6.872 \times 10^{12}$，合 $f_{\mathrm{rm}} = 7.855 \times 10^{13}$ FLOPs（attention 占 8.7%）。

RL reward 负载：轨迹完成率 = $\Theta / \bar T_{\mathrm{out}} = 2 \times 10^{5} / 4096 = 48.83$ traj/s（ $\Theta$ 已含 $n_{\mathrm{grp}} = 8$ 条/prompt，**不再乘组大小**）。故 $\lambda_{\mathrm{rm}} = 48.83$ req/s，需求率 $D = \lambda_{\mathrm{rm}} f_{\mathrm{rm}} = 3.836 \times 10^{15}$ FLOPs/s。套式 (6)：

$$
n_{\mathrm{RM}} \ge \frac{\lambda_{\mathrm{rm}} f_{\mathrm{rm}}}{F_P \rho} = \frac{3.836 \times 10^{15}}{4.9475 \times 10^{14} \times 0.72} = 10.77 \rightarrow 11 \qquad (4)
$$

**11 张 GPU**（向上取整）。读这个结果三条：其一，RM 池与一个小型 prefill 池同量级（inference 9.1 设定 $n_P = 4$ 对应 $\lambda = 100$ req/s 两段混合负载（chatbot 短输入 $h = 0.5$ / agent 长输入 $h = 0.9$）经命中折减后的 prefill 需求；这里 48.83 req/s 但 $T = 5120$ 长输入、无命中折减，FLOPs 需求反而更高）——**长轨迹 scoring 是 RL reward 的算力大头**。其二，GRPO 组大小已折在 $\Theta$ 里（每 prompt 采 $n_{\mathrm{grp}}$ 条， $\Theta$ 是总 token 率），sizing 不再乘 $n_{\mathrm{grp}}$，否则双重计数。其三，RLVR 规则路径（§4.1）把这 11 张 GPU 整个省掉——reward 换成 CPU 验证器，代价是 CPU 核与验证时间（training 9.5 §1 的 ProcessPoolExecutor 4 worker / 30 s 超时护栏回顾），这是 RLVR 在系统侧的价格（回顾 training 8.5 §2「省下的预算搬到 rollout」对偶）。

## 5. Code execution reward 沙箱编排

代码题的 reward 怎么给？把模型生成的代码放进隔离沙箱跑预定义单测，全过为 1（回顾 training 9.5 §1 RLVR）。编排层的问题是：沙箱用什么隔离、并发开多少、启动开销怎么摊。

### 5.1 SandboxFusion lite 隔离与 verl 集成

SandboxFusion（[SandboxFusion, repo](../references.md)，教学参照，HEAD 469de084，无 tag）是 HTTP 服务：`POST /run_code {code, language}` → compile_result / run_result（stdout / stderr / return_code / execution_time）。隔离两档 `isolation: Literal['none', 'lite']`（run_config.py）；**lite = handcrafted overlayfs + chroot + cgroups isolation**，官方 docstring 逐字「fast (< 100 ms overhead)」。机制组合（isolation.py / base.py L162-171，repo@main 一手核）：

- overlayfs：**lowerdir = /**（host root 作 lower）+ upper/work 在 tmpfs + merged 内挂 proc/sysfs/rbind dev；
- cgroup **v1**（cgcreate -g memory:/cpu:、memory.limit_in_bytes、cpu.cfs_quota_us / cfs_period_us=100000）；
- 每 sandbox netns（subnet 池 172.16–172.31.x.x）+ pid ns（unshare --pid --fork --mount-proc）+ chroot；
- 默认 mem_limit=4G / cpu_limit=1；全部经 sudo → **privileged container 前提**（docs「built-in security isolation when privileged container is available」互证）；**无 nsjail、无 seccomp**。

隔离强度 tier：lite 仍共享 host kernel，低于 gVisor/Kata/Firecracker——完整隔离开销与选型矩阵归 9.1，本章只讲编排（并发闸 / 超时重试 / 资源配额）。verl 树内有官方客户端（`utils/reward_score/sandbox_fusion/utils.py` `call_sandbox_api`，DEFAULT_TIMEOUT=10、MAX_RETRIES 重试、threading.Semaphore 并发闸）；sandbox_fusion_example 配置键 max_concurrent 256 / memory_limit_mb 1024，官方披露 **reward 阶段降 10–30%**（[verl, docs](../references.md)，[C]）。

### 5.2 并发 / 启动（→ 9.2）

路线：用 Little 定律把代码轨迹到达率 × 执行时间折成并发沙箱数，对照并发闸得吞吐上界，再算启动开销占比——关键一步是认出沙箱吞吐上界 = 并发闸 / 执行时间，与到达率无关。设代码轨迹占比 25%（教学）， $\lambda_{\mathrm{code}} = 0.25 \times 48.83 = 12.21$ req/s，执行时间 $t_{\mathrm{exec}} = 0.5$ s（教学，含编译 + 跑单测）。稳态并发

$$
C = \lambda_{\mathrm{code}} \cdot t_{\mathrm{exec}} \qquad (5)
$$

代入： $12.21 \times 0.5 = 6.1$ 个并发沙箱，远低于 max_concurrent 256 闸。吞吐上界 = $256 / t_{\mathrm{exec}} = 256 / 0.5 = 512$ req/s（闸满时）；若 $t_{\mathrm{exec}} = 2$ s（难题）， $C = 24.4$、上界降到 128 req/s。启动开销：lite 官方 < 100 ms，每请求占比约 16.7%（ $0.1 / (0.5 + 0.1)$）——**warm pool 预启动把这 16.7% 摊掉**（warm pool 容量 / 命中率归 9.2，本章只给占比）。verl reward 阶段降 10–30% 的官方数字，机制读法是把沙箱执行从 rollout 关键路径移到独立 CPU 池流式并行（§4.1 流式条件），GPU 不再等代码跑完。

> **坑**：把 lite 的 < 100 ms 当 Firecracker 级冷启动。触发条件：lite 是容器内原语组合（overlayfs+chroot+cgroup+ns），不是 microVM boot；现象：跨沙箱选型误比启动时间。规避：lite < 100 ms 是原语组合创建开销，FC 125 ms 是 microVM boot，gVisor 是 Sentry 内存开销——三者分开，选型矩阵归 9.1。

### 5.3 多轮 / agent RL 数据流：tool call → sandbox → observation

单轮 code reward 是「生成代码 → 跑 → 判分」；多轮 agent RL 是「生成 tool call → 沙箱执行 → observation 回填 context → 继续生成」。数据流差异三条：其一，**observation 追加进 context**，序列随轮数增长，KV 与 experience 字节同步涨（§3 容量的 $T$ 项随轮数漂移）；其二，**沙箱从一次性判分器变成多轮交互环境**，session 要保状态（AReaL agent_service 的 DataProxy 与 Worker 1:1 管对话历史，4.3 §4.3）；其三，**路由要 session-affine**——verl AgentLoop 首 turn 选 least-request server、后续 turn sticky session 绑同 server（[verl, docs](../references.md)，[C]），AReaL Router 新 session round-robin + 亲和保持。编排上的变化：多轮把 §5.2 的一次性并发计算变成「session 数 × 每 session 轮数 × 每轮沙箱占用」，warm pool 与 session 保活归 9.2/9.3。

## 6. 数据管线背压吞吐

管线满了谁先停？路线：把管线当串联服务，稳态各级速率相等（否则队列涨），瓶颈 = 最小速率级，背压向上游传播——关键一步是认出 TransferQueue 的字段就绪解耦（§2.2）让各级不必同步等待，但稳态速率仍受瓶颈定。

设 rollout 产出率 $r_{\mathrm{roll}}$（traj/s）、reward 处理率 $r_{\mathrm{rew}}$、trainer 消费率 $r_{\mathrm{train}}$。稳态下三者相等（否则 buffer 无界涨或饿死），有效吞吐 = $\min(r_{\mathrm{roll}}, r_{\mathrm{rew}}, r_{\mathrm{train}})$。代入本章算例： $r_{\mathrm{roll}} = \Theta / \bar T_{\mathrm{out}} = 48.83$ traj/s； $r_{\mathrm{rew}}$（RM 路径）= $n_{\mathrm{RM}} F_P \rho / f_{\mathrm{rm}} = 11 \times 3.562 \times 10^{14} / 7.855 \times 10^{13} = 49.9$ traj/s（§4 的 11 卡恰够）； $r_{\mathrm{train}} = B / \tau_t = 512 / 10.486 = 48.83$ traj/s（平衡； $\tau_t = B / r_{\mathrm{roll}} = 10.486$ s 为教学构造值，未舍入中间值复算，用舍入 10.49 会得 48.81）。三级匹配，瓶颈不在稳态速率而在**扰动**：rollout surge（长尾完成集中）使 $r_{\mathrm{roll}}$ 瞬时超 $r_{\mathrm{train}}$，buffer 涨，背压传回 rollout（4.3 准入 / 限速 / 队列深度）。

背压传播方向与 4.3 版本管理接：buffer 满 → trainer 消费不变 → 在途 $Q$ 涨 → staleness $\bar{\Delta} = Q / b$ 涨（4.3 式 (2)）→ 触发准入拒绝 / 驱逐 / 限速。所以 §3 的容量（ $Q \le \eta + 1$）与 4.3 的 backpressure 是同一件事的两面：容量定 $Q$ 上界， $Q$ 上界定 staleness 上界。TransferQueue 的流式调度（字段就绪才可消费 + 每任务独立消费历史）让 reward 与 rollout 解耦——reward 慢不阻塞 rollout 写 tokens 字段，只阻塞 reward 字段就绪，trainer 采「全字段就绪」的样本时自然跳过未就绪组。这是 §2.2 提点的吞吐兑现：解耦把串联等待变成并行就绪，瓶颈级之外的级不空等。

## 总结

本章的心智模型：RL 数据管线是 rollout、reward、buffer、trainer 四组件一条路，稳态吞吐由最小速率级定、背压向上游传播——buffer 涨则在途 Q 涨、staleness 涨，触发准入/驱逐/限速，编排重点是放置、容量与背压而非链路带宽。experience 的元数据小、要全局可见，载荷大、要就近读，TransferQueue 把 tag 交给 meta server、value 交给分布式 CPU storage，字段就绪才可消费；文本 RL 算下来写速率仅 2.4 MB/s（25 GB/s 链路的 0.0096%）、buffer 约 1.0 GB，对照 weight sync 每步 14 GB 可知数据面不是瓶颈，容量的读法是分布放、别集中——Dressage 的 master 峰值内存 −91% 说的是分布形态而非总容量。reward 侧的容量闸由负载形态决定：RM scoring 对整条轨迹一次前向取标量、无 decode，走 prefill 算力闸，算例需 11 张 GPU，而 RLVR 规则验证器把这 11 张整个省掉、换成 CPU 核与验证时间。代码 reward 的沙箱同样可算：lite 隔离是 overlayfs/chroot/cgroup 等原语组合（<100 ms，仍共享 host kernel），稳态并发 C = λ_code·t_exec = 6.1 远低于 256 闸，吞吐上界 = 闸/执行时间 = 512 req/s，启动占比 16.7% 靠 warm pool 摊掉。下表汇总本章论断与数值，供查阅。

| 论断 | 计算 / 证据 | 见 |
| --- | --- | --- |
| experience 控制面 / 数据面分离：tag→meta server（全局元数据）/ value→分布式 CPU storage units（就近载荷） | TransferQueue = AsyncFlow；key 三段 uid/session_id/index；字段就绪才可消费 | §2、练习 1 |
| 分离兑现：verl 128×H100 多模态 +49.1%；Dressage 32 节点 master 数据面峰值内存 −91% | 官方披露（多模态设定，勿外推文本） | §2.2 |
| 文本 RL experience 写速率 = Θ·b_tok = 2.4 MB/s，链路利用率 0.0096%，非带宽瓶颈；weight sync 14 GB/步是大头 | 式 (1)；b_tok=12 教学设定 | §3.1、练习 2 |
| buffer 容量 Q·B·T·b_tok ≈ 1.0 GB（η=4/Q=5/B=512/T=32768）；分布放别集中 | 式 (2)；4.3 Q≤η+1 | §3.2、练习 2 |
| RM scoring 是 prefill-only 无 decode；f_rm = 2N_rm T + 2L d_model T²；n_RM ≥ λ_rm f_rm/(F_P ρ) = 11 | 式 (3)(4)；回顾 inference 9.1 式 (5)(6)；λ_rm=Θ/T̄_out 不乘 n_grp | §4、练习 3 |
| reward 三路径：RM GPU / 规则 CPU（RLVR 省 11 卡）/ 沙箱 CPU；colocate 批量 vs standalone 流式 | reward_loop；training 9.5 式 (1) 回顾 | §4.1 |
| SandboxFusion lite = overlayfs(lowerdir=/)+chroot+cgroup v1+netns+pid ns，无 nsjail/seccomp，<100 ms，privileged 前提 | isolation.py/base.py L162-171；verl reward 阶段降 10–30% | §5.1、练习 4 |
| 沙箱并发 C = λ_code·t_exec = 6.1 ≪ 256 闸；吞吐上界 = 闸/t_exec = 512 req/s；启动占比 16.7% → warm pool（9.2） | 式 (5)；Little | §5.2、练习 4 |
| 多轮 agent：tool call→sandbox→observation 回填，T 随轮数涨，session-affine 路由 | verl AgentLoop sticky / AReaL Router | §5.3 |
| 管线稳态吞吐 = min(r_roll, r_rew, r_train)；背压向上游传，接 4.3 版本管理 Q=Δ̄·b | §6；TransferQueue 字段就绪解耦 | §6、练习 3 |

## 练习

1.（计算 · [10]）控制面 / 数据面分离。(a) TransferQueue 的 tag 与 value 各存哪类组件、各装什么？(b) key 的 uid/session_id/index 三段各对应什么（按 GRPO 组）？(c) 先预测再答：Dressage master 数据面峰值内存 −91% 是总容量降了还是分布形态变了？校验：(a) tag→meta server（status 元数据）/ value→分布式 CPU storage units（messages/prompt_ids/response_ids），§2.2；(b) uid=prompt / session_id=GRPO 组 [0,n_grp) / index=组内轨迹序；(c) 分布形态（载荷从 master 移到 storage units，master 只留 tag），非总容量降。

2.（计算 · [20]）experience 带宽与容量。(a) 用式 (1) 算 $\Theta = 2 \times 10^{5}$ tokens/s、 $b_{\mathrm{tok}} = 12$ B 的写速率，并求对 25 GB/s 链路的利用率；(b) 用式 (2) 算 $Q = 5$、 $B = 512$、 $T = 32768$、 $b_{\mathrm{tok}} = 12$ 的 buffer 容量；(c) 先预测再算：若换多模态每样本载荷 1 MB、样本率 48.83/s，写速率变多少？还是不是带宽瓶颈？校验：(a) 2.4 MB/s、0.0096%（§3.1）；(b) ≈ 1.0 GB（§3.2）；(c) 48.83 MB/s，仍 ≪ 25 GB/s 但比文本大 20×，多模态长视频可再涨——设定须重算（§3.1 坑注）。

3.（推导 · [30]）reward sizing 与管线瓶颈。(a) **证明命题 1**（RM scoring 走 prefill 算力闸而非 decode 带宽闸；提示：scoring 对整条轨迹一次前向取标量，无自回归 decode，decode 带宽闸前提不成立）；(b) 用式 (3)(4) 算 $T = 5120$、 $N_{\mathrm{rm}} = 7 \times 10^{9}$ 的 $f_{\mathrm{rm}}$ 与 $n_{\mathrm{RM}}$，并说明为什么 $\lambda_{\mathrm{rm}} = \Theta / \bar T_{\mathrm{out}}$ 不再乘 $n_{\mathrm{grp}}$；(c) 用 §6 稳态 min 论证：若 trainer 消费率降到 40 traj/s，瓶颈移到哪级、buffer 与 staleness 怎么变（接 4.3 式 (2)）。校验：(b) $f_{\mathrm{rm}} = 7.855 \times 10^{13}$ FLOPs、 $n_{\mathrm{RM}} = 11$（§4.2）； $\Theta$ 已含组大小，乘则双重计数；(c) 瓶颈 = trainer，buffer 涨、 $\bar{\Delta} = Q/b$ 涨、触发背压（§6）。

4.（分析 · [40]）沙箱编排选型。(a) 列 SandboxFusion lite 的五原语（overlayfs/chroot/cgroup v1/netns/pid ns）各限什么、为什么仍共享 host kernel（隔离强度 tier 低于 gVisor/Kata/FC，完整计算归 9.1）；(b) 用式 (5) 与吞吐上界 = 并发闸 / $t_{\mathrm{exec}}$，分析 $t_{\mathrm{exec}}$ 从 0.5 s 涨到 2 s 时并发与上界怎么变、max_concurrent 256 何时成为瓶颈；(c) 给 warm pool 摊薄启动开销的判据（启动占比 16.7% 何时值得预启动），并指出多轮 agent（§5.3）把一次性并发计算改成什么（提示：session 数 × 轮数 × 每轮占用，warm pool 命中率归 9.2）。校验：(a) 五原语与 §5.1 一致、无 nsjail/seccomp；(b) $C$ 6.1→24.4、上界 512→128 req/s， $\lambda_{\mathrm{code}} > 128$ 时闸成瓶颈；(c) 判据须含「启动占比 × 请求率 vs 预启动持有成本」（9.2 break-even）。

## 参考

- [verl, repo](../references.md)：verl-project/verl v0.9.1（key: verl-repo，教学参照）——replay_buffer.py L64（TransferQueue kv store / key 三段 uid/session_id/index / tag-value 分离 / 驱逐-回填）；fully_async MessageQueue CPU Ray actor（num_cpus=2, max_concurrency=20，满则丢）；utils/reward_score/sandbox_fusion/utils.py call_sandbox_api（DEFAULT_TIMEOUT=10 / MAX_RETRIES / threading.Semaphore）；math_verify.py（规则验证器，回顾 training 9.5）
- [verl, docs](../references.md)：verl 官方 docs（key: verl-docs，[C] 官方规格披露·一手权威）——reward_loop（colocate 默认 / standalone 流式 / reward router / 流式条件 L82-83 / RewardManager naive/dapo/limit/remote）；agent_loop（wake/sleep / least-request 首 turn / sticky session）；sandbox_fusion_example（reward 阶段降 10–30% / max_concurrent 256 / memory_limit_mb 1024）；v1_async_trainer（TransferQueue + ReplayBufferAsync）
- [Han et al., 2025](../references.md)：AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training，arXiv:2507.01663，[A]（key: asyncflow）——TransferQueue 论文，流式单样本传输 + 异步 streaming 调度，verl V1 数据面理论基础
- [TransferQueue, repo](../references.md)：Ascend/TransferQueue HEAD 3727c648（key: transferqueue，教学参照）——控制面 Controller（字段就绪才可消费 / 每任务独立消费历史）/ 数据面 SimpleStorage 分布式 CPU（按行数均衡，官方自认局限）/ tag→meta、value→storage；verl 128×H100 多模态 +49.1%；Dressage 32 节点 master 数据面峰值内存 −91%；采用方 verl/ROLL/UniRL/Relax/Dressage/Meshy
- [SandboxFusion, repo](../references.md)：bytedance/SandboxFusion HEAD 469de084（key: sandboxfusion-repo，教学参照，无 tag）——run_config.py isolation Literal['none','lite'] / lite docstring「< 100 ms overhead」；isolation.py overlayfs lowerdir=/ + cgroup v1 + netns；base.py L162-171 cgexec + unshare --pid + ip netns exec + chroot（默认 mem 4G/cpu 1，无 nsjail/seccomp）；HTTP POST /run_code；privileged container 前提；关联论文 FullStack Bench arXiv:2412.00535 仅 README 转引未独立核实
- [OpenRLHF, repo](../references.md)：OpenRLHF/OpenRLHF v0.12.0（key: openrlhf-repo，教学参照）——NaiveReplayBuffer cpu_offload=True 默认（trainer/ppo_utils/replay_buffer.py L17）；Reward 独立 actor group / colocate_critic_reward；experience_maker make_experience colocate 感知串行化
- [AReaL, repo](../references.md)：areal-project/AReaL v2.1.1（key: areal-repo，教学参照）——Reward Service 独立组件（论文四组件）；agent_service Gateway→Router（session-affine）→DataProxy（session 状态，Worker 1:1）→Worker；数据只用一次 / 老轨迹优先
- 纯文字指引（不挂链接）：training 8.5 §1（数据流算法侧）/ §2（GRPO 省 RM 预算搬到 rollout）/ §8（长 CoT 长度漂移）；training 9.5 §1 式 (1)（RLVR 规则验证器 / ProcessPoolExecutor 4 worker / 30 s 超时）；inference 9.1 式 (5)(6)（prefill FLOPs / sizing）/ §2（ρ 三上界取最小 / attainment 0.72）/ 设定 F_P=494.75 TFLOPS；inference 9.3 §7（Θ 教学设定）；inference 5.1（vLLM 推理引擎，RM serving 底座）；4.2（组件拓扑）、4.3 §5（Q=Δ̄·b / 准入 Q≤η+1）、9.1（隔离机制 / 选型矩阵）、9.2（warm pool break-even）、9.3（RL 沙箱）
