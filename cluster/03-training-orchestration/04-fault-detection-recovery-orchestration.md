# 3.4 集群级故障检测与恢复编排（Fault Detection and Recovery Orchestration）

> gpu 11.3 已经讲清「单卡 XID/ECC 怎么读、该做什么处置」，training 7.3 已经算过「中断有多频繁（466/419/78% 硬件）」；本章回答平台侧的新问题：谁把硬件诊断信号翻译成集群编排动作（NPD 只报不治 → NVSentinel cordon/drain/reset 全链）、恢复总时间 $R$ 由哪些环组成、每环平台时延多少、备机池要备多少才够 | 前置：3.3（checkpoint 与续训加载）、1.1（device plugin 健康上报）、1.4（DCGM exporter）、2.1（gang）；training 7.3 §2.4 / 7.4 §6、gpu 11.3 §4/§7/§8、gpu 9.3 §7 的结论本章直接引用；下游 8.2（fleet goodput 聚合） | 锚点：NVIDIA/NVSentinel v1.33.0（[NVIDIA, NVSentinel](../references.md)，教学参照+官方实现）、kubernetes/node-problem-detector v1.37.0（[Kubernetes, npd](../references.md)，教学参照，org 纠正 kubernetes-sigs 404）、NVIDIA DCGM docs（[NVIDIA, DCGM](../references.md)，[C] 官方规格披露·一手权威）、MegaScale（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]）、Unicron（[He et al., 2024](../references.md)，arXiv:2401.00134，[B]）、Llama3 herd（[Grattafiori et al., 2024](../references.md)，[A]，中断统计）——版本与数值 2026-11-29 一手核实

## 1. 三个问题与本章前提

gpu 11.3 已经把「XID 48 是 DBE、该 reset」讲清楚了，平台层还缺什么？缺「谁去做」。诊断结论是一张处置建议表，但机群上没有人照着表手动操作——NVSentinel 最大部署（>1,100 节点 / 约 40,000 GPU）每月处理数千万健康事件（官方披露，约合百万级/日），靠人读 dmesg 再敲 kubectl 不可能。平台侧要做的是把「信号 → 决策 → 执行 → 回服务」做成自动流水线，并算清这条流水线每环多快、备多少资源才接得住。

本章三个问题：

1. **信号怎么变成动作**——NPD 报 Event/NodeCondition 但不治，治理靠谁；GPU 专用整链 NVSentinel 怎么把 DCGM 信号接到 cordon/drain/reset（§3-4）。
2. **恢复要多久**——总时间 $R$ 逐环分解，每环平台时延的来源与压缩手段（§7）。
3. **备多少才够**——备机池容量与恢复 SLO 的计算（§5）。

**本章的计算前提**：fleet 取 $n_{\mathrm{GPU}}=16384$ 、 $n_{\mathrm{node}}=2048$ （每节点 8 卡，与 3.3 同一个 405B 作业）； $\mathrm{MTBF}\approx 10^{4}$ s、 $T^{\ast}\approx 77.5$ s（异步 $\delta_0=0.3$ s，见 training 7.4）。平台版本：K8S v1.37 / NVSentinel v1.33.0 / NPD v1.37.0，2026-11-29 核实。**本章数字分两类**：逐环时延（ $R$ 分解）、节点 drainage 率 $\Lambda$ 、修复时间 $T_{\mathrm{repair}}$ 为教学假设；检测 <10 min、追平 <15 min、55.2% MFU、68 min 人工恢复为论文实测。

符号声明（本书符号约定 §4.3）： $R$ = 重启/恢复总成本、 $\mathrm{MTBF}$ = 平均故障间隔、 $\delta$ = 单次存档 GPU 停顿、 $T^{\ast}$ = 最优存档间隔——来自 training 7.4 式 (2)-(4)，本章不重推。其余符号按用途区分：

- $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ = fleet GPU/节点数（ $n$ 专指 rank，fleet 规模记 $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ ）。
- $p_{\mathrm{fail}}/\lambda_{\mathrm{fail}}$ = 作业故障率/故障到达率（与 gpu 11.3 的 per-flit 误码率 $p$ 不是一回事）。
- $\Lambda$ = fleet 节点 drainage 率（节点/时间）、 $T_{\mathrm{repair}}$ = 单节点修复/重供给时间、 $n_{\mathrm{spare}}$ = 备机数、 $n_{\mathrm{occ}}$ = 被占用备机数。
- $G$ = goodput 有效时间占比（与 inference 的 $\mathcal{G}$ = per-GPU 吞吐 req/s/GPU 区分；fleet 聚合见 8.2，此处不展开）。

> **说明**：中断统计（466/419/78%/3 次人工）、SDC 间接检出、XID 码表与 recovery action 五档、ECC/row remap 语义、straggler 的 max 语义见 training 7.3/7.4、gpu 11.3/9.3，本章直接用结论，不重推；恢复总时间 $R$ 的逐环分解与备机池容量是本章的计算重点。

## 2. 信号侧：诊断结论给编排层什么

编排层消费的不是原始计数器，是诊断结论。三组前面讲过的信号源：

**中断统计**（training 7.3 §2.4，[A]，本章不重推）：Llama-3 405B 54 天窗口 466 次中断（47 计划 + 419 意外），约 78% 归因确认或疑似硬件问题，仅 3 次显著人工干预，有效训练时间 90% 以上。

GPU 类是最大类别——正文数字 58.7%，Table 5 GPU 行求和 268/419 ≈ 64.0%；差异来自原表 % 列首行统计方式异常（正文数字是 % 列之和），training 7.3 已核对。两数并列，读者引用时注明出处。编排含义：硬件是中断主因，所以「信号→动作」流水线的主负载是硬件事件，不是软件 bug。

**XID 与 recovery action**（gpu 11.3 §4，码表不重推）：所谓 XID，是指 NVIDIA 内核驱动向 kernel log 报告的错误事件编号。关键接口是 **XID 154（GPU Recovery Action Changed）**——它伴随其他 XID 出现，汇总恢复动作，取值五档：None / Drain P2P / Drain and Reset / GPU Reset Required / Node Reboot Required。

gpu 11.3 讲过「读 154 定动作级别」；本章回答「谁执行这个动作」。这五档恰好是编排动作的分级输入：None 不动、Drain P2P 摘 P2P、Drain and Reset 排空后 reset、GPU Reset Required 单卡 reset、Node Reboot Required 节点重启。

**DCGM 健康分层**（[NVIDIA, DCGM](../references.md)，[C]）：Core field watches 采集 → Health 把原始计数转成 warning/failure incident → Policy 通知 listener 或请求动作 → Diagnostics 在硬件可脱离服务时跑主动测试。health watch flags：p（PCIe）/m（memory）/i（InfoROM）/t（thermal+power）/n（NVLink）/d（driver）/e（IMEX），`dcgmi health --set pmitnd --group <id>`。

**dcgm-exporter 只导出 metrics（Prometheus），治理需上层**——这是 1.4 观测面与本章治理面的分界：exporter 把计数器搬进 Prometheus，但「搬进仪表盘」不等于「隔离坏卡」，后者要 NPD/NVSentinel。

SDC 是特例（training 7.3 讲过）：硬件状态正常、输出错，健康检查检不出，只能走训练侧统计判据报警 + 定点 diag 定位。编排含义：SDC 的检测环时延远大于硬件事件（统计窗口 vs 秒级 poll），§7 的 $R_{\mathrm{detect}}$ 对它要单独估。

## 3. NPD：只报不治的信号层

node-problem-detector（NPD，v1.37.0，[Kubernetes, npd](../references.md)，教学参照+官方实现）把节点问题暴露给上层。

> **坑**：把 NPD 的 org 写成 kubernetes-sigs。触发条件：按旧记忆或多数 SIG 项目的惯例拼 URL；现象：kubernetes-sigs/node-problem-detector 404，正确 org 是 **kubernetes/node-problem-detector**。规避：引用与 clone 一律用 kubernetes org（2026-11-29 核实）。

Problem API 两种形态（README 逐字）：**NodeCondition**（永久问题，使节点对 Pod 不可用）与 **Event**（临时问题，informative）。problem daemons 四类：SystemLogMonitor（KernelDeadlock / ReadonlyFilesystem / FrequentKubeletRestart 等）、**CustomPluginMonitor**（用户脚本）、HealthChecker（KubeletUnhealthy / ContainerRuntimeUnhealthy）、SystemStatsMonitor。exporters 三路：Kubernetes（Event + NodeCondition）/ Prometheus / Stackdriver。

**上游无原生 GPU 检查**：config/ 只有 kernel/docker/containerd/ntp/network 等 problem daemon 配置，没有 GPU/XID 检查。GPU 检查须 vendor 自定义——把 `dcgmi health` 或 XID grep 包成 CustomPluginMonitor 脚本。配置片段（教学用，非生产配置）：

```json
{
  "plugin": "custom",
  "pluginConfig": {
    "invoke_interval": "30s",
    "timeout": "10s",
    "max_output_length": 80
  },
  "source": "gpu-xid-monitor",
  "conditions": [
    {
      "type": "GPUXidFatal",
      "reason": "GPUHasFatalXid",
      "message": "GPU reported a fatal XID (recovery action != None)"
    }
  ],
  "rules": [
    {
      "type": "permanent",
      "condition": "GPUXidFatal",
      "reason": "GPUFatalXidDetected",
      "path": "./config/plugin/gpu_xid.sh"
    }
  ]
}
```

**NPD 只报不治**——它自身不做 cordon/drain。治理由 remedy system 完成（README 逐字三路）：

| 治理路径 | 机制 | 适用 |
| --- | --- | --- |
| Descheduler + TaintNodesByCondition + Cluster Autoscaler | NPD 打 NodeCondition → 自动 taint → Descheduler RemovePodsViolatingNodeTaints 驱逐 → CA 终止 drained 节点 | 通用 K8S，云环境 |
| mediK8S NHC + Poison-Pill | Node Health Check Operator 监控 condition，经 Remediation API 委托 Poison-Pill reboot 节点 + 重调 stateful workload；支持「集群有足够健康容量才 remediate」或手动暂停 | 裸金属 / 有状态负载 |
| Cluster API MachineHealthCheck | MHC 治理 unhealthy Machine，触发机器级修复 | Cluster API 管理的基础设施 |

分层范式由此清晰：**信号（NPD/DCGM）→ 决策（CEL 规则 / NHC）→ 执行（drain/reset/reboot）→ 回服务**。NPD 是通用信号层，NVSentinel 是 GPU 专用的整链实例（§4）——它把信号、决策、执行打包成 GPU 特化的一条龙。

## 4. NVSentinel：GPU 故障到编排动作全链

NVSentinel v1.33.0（[NVIDIA, NVSentinel](../references.md)，教学参照+官方实现，周更节奏）定位逐字：「GPU fault detection and remediation system for Kubernetes ... cordons faulty nodes, drains workloads, and starts break-fix workflows ... without human intervention」。

```
health monitors (GPU/syslog/CSP/K8s-object)
  │  GPU monitor 经 DCGM poll（默认 15s）
  ▼  gRPC
platform connectors（验证 + 持久化 + 更新 node condition）
  │
  ▼
fault quarantine ── CEL 规则判 cordon + 熔断防大规模误隔离
  │
  ▼
node drainer ── 按 namespace 驱逐模式：immediate / allow-completion / delete-after-timeout
  │
  ▼
fault remediation ── drain 后建 maintenance CR：GPUReset（秒级）或 reboot（分钟级）+ 收诊断日志
  │
  ▼
回服务（uncordon，节点重新可调度）
```

**GPU health monitor**：经 DCGM 监控，poll 默认 15s（`gpu-health-monitor.dcgm.pollIntervalSeconds`）；health watches 覆盖 Memory（SBE/DBE ECC）/ Thermal / PCIe replay / Power / InfoROM / NVLink。**fatal 判据逐字**：「A health event is fatal when the recommended action for its DCGM error code is not NONE」——这正好接 gpu 11.3 的 XID 154 五档：action ≠ None 即 fatal，触发隔离。incident suppression 抑制重复事件，probe watchdog（GpuDcgmUnresponsive）兜底 DCGM 自身卡死；DCGM 3.x 支持已移除。

**cordon 的 CEL + 熔断**：fault quarantine 用 CEL（Common Expression Language）规则判哪些事件触发 cordon（节点标记不可调度）。熔断防大规模误隔离——官方阈值（README 逐字）：**5 分钟窗口内被 cordon 的节点数达节点总数的 50% 即跳闸**；跳闸后暂停所有事件处理（含对已恢复节点的 uncordon）。

机制理由：若短时间内大比例节点报同一事件，更可能是监控侧故障（如 DCGM 集体异常）而非硬件洪水，熔断避免把健康 fleet 一次性 cordon 光。这是「信号→动作」流水线的安全阀：单点故障隔离是收益，相关性误报隔离是灾难，熔断区分两者。

**drain 按 namespace 驱逐模式**：node drainer 支持 immediate（立即驱逐）/ allow-completion（等负载完成）/ delete-after-timeout（超时后删）。训练作业 namespace 可配 allow-completion——给 checkpoint 留窗口，避免「存档写到一半被驱逐」丢工作（接 3.3 §5：drain 前未完成 upload = 丢档）。编排时序应是「触发 checkpoint → 等 upload_completion → drain」，或直接用 allow-completion 让训练框架收尾。

**GPUReset vs reboot**：逐字「A reset reduces the remediation time from minutes (reboot) to seconds (reset). The other GPUs on the node stay operational.」——reset 是单卡粒度、秒级，节点其余卡继续服务；reboot 是节点粒度、分钟级，整节点停。所以 remediation 优先 GPUReset（故障域小、恢复快），reset 失败或节点级故障才升级 reboot。GPUReset 经 maintenance CR 触发。

**Preflight（可选）**：mutating webhook 在 Pod admission 注入 GPU 诊断 init container，坏硬件在 workload 启动前发现；含 gang discovery。编排价值：把检测前移到准入——避免「调度到坏卡 → 启动 → 发现故障 → 重启」的循环，坏卡在准入就被拦下（接 2.1 gang：整组准入前先验硬件）。

部署与规模（官方披露）：需 GPU Operator `dcgm.enabled=true`（NVSentinel 直连 DCGM standalone，**而非 dcgm-exporter**）+ cert-manager；**默认仅 health monitoring**（安全），quarantine/drainer/remediation 经 Helm 渐进开启。最大部署 >1,100 节点 / 约 40,000 GPU，每月处理数千万健康事件；NVIDIA 内部部署默认开 full remediation。

> **坑**：以为开了 NVSentinel 就自动隔离。触发条件：装完默认配置就期待 cordon/drain；现象：默认只 health monitoring，事件进了 datastore 但节点不动。规避：quarantine/drainer/remediation 要经 Helm 显式渐进开启，且先确认 GPU Operator dcgm.enabled=true（直连 DCGM，不是 dcgm-exporter）。另注已知局限（issue #1748）：DCGM 卡死可致 health monitor 反复 liveness-kill、ECC 降级漏报——probe watchdog 是兜底，但监控自身可靠性仍是运维注意点。

## 5. 备机池容量与恢复 SLO

故障节点隔离后，作业要恢复需要等量健康资源。gang 的 all-or-nothing（2.1 讲过）意味着缺一个节点整组起不来——所以不能等坏节点修好（小时级），得有备机（hot spare）即时顶上。

**命题**（备机期望占用）：设 fleet 节点 drainage 事件为速率 $\Lambda$ （节点/时间）的 Poisson 过程，每个被 drain 的节点占用一台备机 $T_{\mathrm{repair}}$ （修复或重供给时间），则被占用备机数的期望

$$
E[n_{\mathrm{occ}}] = \Lambda \cdot T_{\mathrm{repair}} \qquad (1)
$$

**证明（路线）**：每个 drainage 事件占用一台备机时长 $T_{\mathrm{repair}}$ ，事件速率 $\Lambda$ ；对时间取平均，占用数 = 单位时间进入的事件数 × 每事件占用时长 = $\Lambda T_{\mathrm{repair}}$ （期望线性性，逐事件指示函数积分）。完整证明留作练习 3。

式 (1) 是备机容量的下界锚： $n_{\mathrm{spare}} \ge \lceil \Lambda T_{\mathrm{repair}} \rceil$ 是期望意义上的最低配置。但期望不够——Poisson 有尾，要保证「备机不够用」的概率足够小，得加 margin 覆盖方差。代入两组教学假设（ $\Lambda$ 、 $T_{\mathrm{repair}}$ 为教学值，非披露值）：

| $\Lambda$ （节点/h） | $T_{\mathrm{repair}}$ （h） | $E[n_{\mathrm{occ}}]$ | $n_{\mathrm{spare}}=6$ | $n_{\mathrm{spare}}=8$ | $n_{\mathrm{spare}}=10$ |
| --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | $P(n_{\mathrm{occ}}>6)=11.1\text{％}$ | 2.1％ | 0.28％ |
| 2 | 4 | 8 | — | — | 18.4％ |

读法： $\Lambda=1$/h、 $T_{\mathrm{repair}}=4$ h 时期望占用 4 台，备 6 台仍有 11% 概率不够用，备 10 台才把缺口概率压到 0.28%。 $\Lambda$ 翻倍到 2/h，期望占用 8 台，备 10 台缺口概率回升到 18.4%——**备机期望占用随 drainage 率与修复时间线性扩**（ $E=\Lambda T_{\mathrm{repair}}$ ），不是固定百分比。

但两个数要分清：期望线性，SLO 要的分位数却不然。Poisson( $\mu$ ) 的高分位数渐近 $\mu + z\sqrt{\mu}$ （ $z$ 为目标置信度对应的标准正态分位数），故安全余量 $z\sqrt{\Lambda T_{\mathrm{repair}}}$ 随 $\sqrt{\Lambda}$ 增长、而非随 $\Lambda$ 线性。margin 的本质是买 Poisson 尾的保险：期望是均值（线性），SLO 分位数含 $z\sqrt{\Lambda}$ 量级的渐近余量。

备机状态管理：hot spare（驱动已载、镜像预拉、DCGM 健康、随时可调度）的 $R_{\mathrm{replace}}$ 约等于调度 + 容器启动（秒到分钟）；cold spare（关机/未供给）另加 provisioning（分钟到数十分钟）。备机自身可能有潜伏故障——所以 periodic diag + preflight 准入（§4）保证备机健康，否则「顶上的备机也是坏的」会二次重启。K8S 编排：备机池 = 标签节点池 + 专用 taint（仅故障替换时 tolerate），或低优离线混部（平时跑 offline、故障时 reclaim，→ 7.3 潮汐）；Cluster Autoscaler / Karpenter 负责 provisioning。

## 6. Straggler 平台动作

straggler 是「没坏但变慢」的故障，编排动作与硬故障不同。

前面讲过的两条结论：training 7.4 §6 的 straggler 闭环（检测 → 定位 → 隔离 → 恢复，每环时延进 $R$ ）；gpu 9.3 §7 的 max 语义（同步集合完成时间取各 rank 最大值，一条慢 rail 让整个集合翻倍——不是只慢那条流）。两者合起来说明为什么 straggler 必须治：单个慢 rank 拖慢整个同步作业，herd 的原话是「单个 straggler 可拖慢数千块 GPU」（[A]，§3.3.4）。

平台检测手段三家：MegaScale CUDA event monitor 记录各 rank 关键段执行时间、heat-map 揭示约 0.5% 机器显著慢（[B]，§5.1）；Llama3 NCCL flight recorder（ring buffer 记集合元数据 + stack trace，watchdog 超时自动 dump，[A]）；NVRx Straggler Detection（监控各 rank GPU/CPU 性能，`attribution.straggler`，教学参照）。

平台动作流水线：straggler 信号 → 定位 rank/节点 → 区分瞬态（thermal throttle，可恢复）vs 持久（硬件劣化）→ 瞬态观察/等恢复，持久走 cordon + drain + replace（同 §4 流水线，但触发是性能信号而非 fatal XID）。MegaScale §6.3 实例：某 host forward 慢约 10%，剔除后 MFU +0.7%（[B]）——这是「隔离一个 straggler 换回多少吞吐」的一手量化。

straggler 与硬故障的编排差异在检测环：硬故障有显式信号（XID fatal），straggler 无错只有慢，检测靠跨 rank 相对比较（相对阈值），误报代价高（误隔离健康节点浪费备机 + 触发重启）。所以 straggler 的动作阈值更保守——观察窗口 + 多信号佐证（throttle 计数器、链路计数器，gpu 11.3 §5.2/§6.3）再动手，不像 fatal XID 那样秒级隔离。SDC 更极端：无错无慢、输出错，检测环最长（统计窗口），定位后才接硬故障流水线。

## 7. 恢复总时间 R 逐环分解

training 7.4 式 (3) 的故障损失项 $(T/2 + R)/\mathrm{MTBF}$ 里， $R$ 是重启成本，但 training 侧只给「压缩启动时间」的方向，未拆环。本章把 $R$ 拆成平台可观测、可压缩的六环。

$$
R = R_{\mathrm{detect}} + R_{\mathrm{locate}} + R_{\mathrm{isolate}} + R_{\mathrm{replace}} + R_{\mathrm{reload}} + R_{\mathrm{rebuild}} \qquad (2)
$$

**符号**：六环依次为检测、定位、隔离、替换、重载、重建连接。逐环平台时延来源（教学假设代入本章例子，单位 s）：

| 环 | 平台时延来源 | 教学值 | 压缩手段 |
| --- | --- | --- | --- |
| $R_{\mathrm{detect}}$ | DCGM poll 15s（NVSentinel）→ 期望 poll/2 到 poll；XID kernel log → NPD watch 秒级；straggler/SDC 统计窗口更长 | 15 | preflight 前移、缩短 poll |
| $R_{\mathrm{locate}}$ | rank → 节点 → 卡/子系统；flight recorder dump + 读 XID 154 | 30 | flight recorder 自动定界 |
| $R_{\mathrm{isolate}}$ | cordon（CEL 匹配，秒级）+ drain（驱逐模式决定：allow-completion 等 checkpoint） | 60 | immediate vs allow-completion 权衡 |
| $R_{\mathrm{replace}}$ | 备机调度 + 容器启动（hot spare）；JobSet 2048 Pod @290 pods/s 调度吞吐下界 ≈ 7 s | 120 | hot spare、InPlaceRestart 跳过 |
| $R_{\mathrm{reload}}$ | checkpoint 加载（3.3 §7：读 5.7 TB @2 TB/s ≈ 2.8 s + H2D + resharding） | 10 | DP-group 单读广播、本地存档 |
| $R_{\mathrm{rebuild}}$ | rendezvous + NCCL communicator 重建（3.2 讲过：membership change → 新 WorkerGroup） | 60 | c10d rendezvous、通信域预热 |

代入： $R = 15+30+60+120+10+60 = 295$ s ≈ 4.9 min。这是教学假设下的硬故障 XID fatal 路径（allow-completion drain + hot spare 替换）；实测锚是 MegaScale 检测+诊断 <10 min、追平 <15 min（§8）。

**R 主导故障损失**（本章例子代入）： $\mathrm{MTBF}=10^{4}$ s、 $T^{\ast}=77.5$ s 下，

$$
\frac{R}{\mathrm{MTBF}} = \frac{295}{10^{4}} = 2.95\text{％} \qquad \frac{T^{\ast}/2}{\mathrm{MTBF}} = \frac{38.7}{10^{4}} = 0.39\text{％} \qquad (3)
$$

R 项约 2.95%、丢失工作项约 0.39%，比值 $2R/T^{\ast} \approx 7.6$ 。**R 是故障损失的主导项**——丢失工作（ $T/2$ ）只占小头。training 7.4 说「 $R$ 不进最优间隔 $T^{\ast}$ 」（它在式 (3) 里是可加常数），平台侧的读法是： $R$ 虽不决定多久存一次，却决定浪费率的大头，**编排优化的主攻方向是压 $R$ ，不是压 $T$ **。若用 InPlaceRestart + 本地存档把 $R$ 压到 60 s（节点健康故障，跳过 replace + fabric reload），R 项降到 0.60%、比值降到 1.55——主导性大幅削弱。

> **注意**：MegaScale「追平 <15 min」含丢失工作的重算（按 $T/2$ 计），不是纯 $R$ ；本章 $R$ 是纯恢复开销，丢失工作另计（training 7.4 式 (3) 的算法）。两者不可直接比大小。goodput 连接： $G \approx 1 - C(T^{\ast})$ 的时间占比形态（fleet 聚合 → 8.2），MegaScale/Llama3 的 >90% effective training time 是 $G$ 的一手锚；注意 MFU（55.2%）是算力利用率、effective time（>90%）是时间占比，两个维度不可混（§8）。

## 8. MegaScale 与 Unicron：诊断流水线一手数据

两份论文给出自动与人工两条路径的 $R$ 量级对照。

**MegaScale**（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]，无官方 repo）：>90% 的异常被自动检测、定位、恢复；检测+诊断平均 <10 min；从最近 checkpoint 追平 <15 min；有效训练时间 >90%（定义：迭代数 × 迭代时间 / 总时间）。规模锚：175B 模型 @12,288 GPU 达 55.2% MFU（较 Megatron-LM 提升 1.34×）；>10,000 GPU 跑数周经历 >100 次重启。straggler 约 0.5% 机器显著慢（CUDA event heat-map）。

**Unicron**（[He et al., 2024](../references.md)，arXiv:2401.00134，[B]，Alibaba）：top 5% 资源密集任务异常终止率 43.4%；transient faults 占 73%；hardware faults 中 37% 需 node drainage。**人工恢复 downtime 示例 68 min**，逐环分解：30 min hang 检测 + 9 min resubmit + 14 min env/CUDA 重建 + 15 min recompute。128-GPU 集群训练效率最高提升 1.9×；「仅 2% downtime 可致 3 倍以上吞吐损失」。

68 min 的人工分解与 §7 教学 $R$ 分解对照，量级差异一目了然：

| 环 | Unicron 人工（min） | 本章教学自动（s） | 差异来源 |
| --- | --- | --- | --- |
| 检测/hang | 30 | 15 | 人工读日志 vs DCGM poll |
| 重提交/定位 | 9 | 30 | 人工 resubmit vs 自动定界 |
| env/CUDA 重建 | 14 | 60（rebuild） | 人工配环境 vs 自动 rendezvous |
| recompute | 15 | （丢失工作，另计） | 按 $T/2$ 计，非纯 $R$ |

两点说明：Unicron 的 recompute 15 min 是丢失工作重算（ $T/2$ ），不属纯 $R$ ；人工路径的「检测 30 min」远大于自动 poll 的秒级——这正是自动化把 $R_{\mathrm{detect}}$ 从分钟压到秒的价值。Llama3 的自动化率（[A]）：466 次中断仅 3 次人工， $(466-3)/466 \approx 99.4\text{％}$ 自动处理——与 MegaScale >90% 自动恢复按同一算法互证。

goodput vs MFU 辨析（MegaScale [B] §6.3 effective training time 定义；MFU 定义见 training 4.4 §5）：MegaScale/Llama3/ByteCheckpoint 的 effective training time / ETTR 是集群级 goodput（有用训练时间/总时间，即 $G$ ）；MFU（55.2% / 38–43%）是算力利用率（实际 FLOPs / 峰值 FLOPs，定义见 training 4.4 §5）。两者不同维度：MFU 高但频繁重启，goodput 仍低；goodput 高要求 $R$ 小、中断少。fleet goodput 的聚合（多作业、相关故障、fault domain）见 8.2，本章只覆盖单作业 $R$ 分解与 $G$ 。

本章只讲故障检测到恢复动作这一段，其余内容的去处见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 单卡 XID/ECC 码表与 recovery action 五档 | gpu 11.3 |
| straggler 的 max 语义与集合通信时延 | gpu 9.3 |
| 中断统计与 SDC 间接检出 | training 7.3 |
| MTBF、最优存档间隔与 straggler 闭环 | training 7.4 |
| checkpoint 加载与续训编排 | 3.3 |
| 弹性 rendezvous 与成员变化 | 3.2 |
| JobSet failurePolicy 与 restartStrategy | 3.1 |
| gang 原子准入与死锁 | 2.1 |
| DCGM exporter 观测面 | 1.4 |
| device plugin 健康上报 | 1.1 |
| 备机潮汐混部 | 7.3 |
| fleet goodput 聚合 | 8.2 |

## 总结

本章的心智模型：故障治理是把诊断信号翻译成编排动作的自动流水线——信号（NPD/DCGM）→ 决策（CEL 规则）→ 执行（cordon/drain/reset）→ 回服务，NPD 只报不治，NVSentinel 把 GPU 专用整链打包，fatal 判据就是 DCGM 错误码的 recommended action 不为 None。流水线上有安全阀与粒度选择：5 分钟窗口内被 cordon 节点达总数 50% 即熔断，防监控侧相关性误报把健康 fleet 一次性隔离；remediation 优先单卡 GPUReset（秒级、节点其余卡继续服务），节点级故障才升级 reboot（分钟级）。恢复总时间 R 拆成检测/定位/隔离/替换/重载/重建六环，教学代入 295 s，其中 R/MTBF = 2.95% 远大于丢失工作项 0.39%——编排优化的主攻方向是压 R 而不是压存档间隔；备机池同理可算，期望占用 E = Λ·T_repair，但 SLO 要的是 Poisson 分位数，Λ=1 节点/h、修复 4 h 时备 6 台仍有 11.1% 概率不够用。自动化的价值有一手对照：MegaScale 检测加诊断 <10 min、从最近存档追平 <15 min，Unicron 人工路径 68 min，Llama3 466 次中断仅 3 次显著人工干预。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 信号→动作分层 | NPD 只报 Event/NodeCondition 不治；治理靠 Descheduler/mediK8S NHC+Poison-Pill/Cluster API MHC | §3；npd-repo |
| NPD 无原生 GPU 检查 | 上游 config/ 仅 kernel/docker 等，GPU 检查须 CustomPluginMonitor | §3；坑注 org |
| NVSentinel 全链 | DCGM poll 15s → fatal=action≠NONE → cordon（CEL+熔断）→ drain（按 namespace）→ GPUReset 秒级/reboot 分钟级 → 回服务 | §4；nvsentinel-repo |
| 备机期望占用 | $E[n_{\mathrm{occ}}]=\Lambda T_{\mathrm{repair}}$ ； $n_{\mathrm{spare}}$ 须加 margin 覆盖 Poisson 尾 | 式 (1)；命题；练习 3 |
| straggler 动作 | 相对阈值检测、保守动作；持久劣化走 cordon/drain/replace；MegaScale 剔除慢 host MFU +0.7% | §6；training 7.4 §6 / gpu 9.3 §7 |
| $R$ 六环分解 | detect+locate+isolate+replace+reload+rebuild；本章教学值 295 s | 式 (2)；§7 表 |
| $R$ 主导故障损失 | R 项 2.95% vs 丢失工作 0.39%，比值 7.6；压 $R$ 优于压 $T$ | 式 (3)；§7 |
| 自动 vs 人工 | MegaScale 检测 <10 min/追平 <15 min；Unicron 人工 68 min；Llama3 自动化 99.4% | §8；[B]/[A] |
| goodput vs MFU | $G$ = 时间占比（>90%），MFU = 算力利用率（55.2%），两维度；fleet 聚合 → 8.2 | §8；training 4.4 §5 |

## 练习

1.（计算 · [10]） $R$ 逐环代入（式 (2)(3)）：本章教学六环 15/30/60/120/10/60 s。

   - (a) 求 $R$ ；
   - (b) $\mathrm{MTBF}=10^{4}$ s 下 R 项浪费率 $R/\mathrm{MTBF}$ ；
   - (c) $T^{\ast}=77.5$ s 下丢失工作项 $(T^{\ast}/2)/\mathrm{MTBF}$ 与比值 $2R/T^{\ast}$ 。

   校验：(a) 量纲为 s、约 5 min 量级；(c) 比值应 >1（R 主导），与式 (3) 一致。

2.（计算 · [20]）备机容量计算（式 (1)）：教学假设 $\Lambda=1$ 节点/h、 $T_{\mathrm{repair}}=4$ h。(a) 期望占用 $E[n_{\mathrm{occ}}]$ ；(b) 用 Poisson( $E$ ) 估 $n_{\mathrm{spare}}=6/8/10$ 时 $P(n_{\mathrm{occ}}>n_{\mathrm{spare}})$ ；(c) $\Lambda$ 翻倍到 2/h， $n_{\mathrm{spare}}=10$ 的缺口概率如何变。先预测 (c) 缺口涨还是降再算。校验：(a) $E=\Lambda T_{\mathrm{repair}}$ 量纲为节点数；(b) 概率随 $n_{\mathrm{spare}}$ 单调降（Poisson 尾）。

3.（推导 · [30]）证明备机期望占用命题（式 (1)）：(a) 把每个 drainage 事件写成占用指示函数（事件发生后 $T_{\mathrm{repair}}$ 内占 1 台），用期望线性性对事件求和；(b) 取时间平均推 $E[n_{\mathrm{occ}}]=\Lambda T_{\mathrm{repair}}$ ；(c) 说明为何期望只是下界、SLO 要 Poisson 分位数（提示：方差 = 均值，尾不可忽略）；(d) 若 $T_{\mathrm{repair}}$ 不是常数而是分布，式 (1) 是否仍成立（提示：期望线性性不依赖分布形状）。校验：(b) 与式 (1) 一致；(d) 仍成立（只用 $E[T_{\mathrm{repair}}]$ ）。

4.（代码 · [30]）检测环时延仿真（教学用，非优化实现）：用 Python 模拟 $R_{\mathrm{detect}}$ ——故障在 poll 周期内均匀发生，检测时延 = 到下一次 poll 的等待（uniform(0, poll)），其余五环取本章固定值。先写出预测——poll 从 15 s 放到 60 s， $R$ 期望涨多少——再跑。(a) poll=15 s 与 60 s 各采样 10 万次，求 $R$ 期望与 p95；(b) 验证期望增量 = poll 增量的一半（uniform 均值 = poll/2）；(c) 讨论为何 straggler/SDC 的 $R_{\mathrm{detect}}$ 不能用这个 poll 模型（提示：统计窗口 vs 周期 poll）。校验：(b) 期望差 = (60−15)/2 = 22.5 s（容差为采样误差）；(a) p95 随 poll 线性移动。

## 参考

- [NVIDIA, NVSentinel](../references.md)：NVIDIA/NVSentinel v1.33.0（key: nvsentinel-repo），教学参照+官方实现，2026-11-23 发布（周更），2026-11-29 核实——health monitors → quarantine（CEL+熔断）→ drainer（按 namespace 三模式）→ remediation（GPUReset/reboot）→ 回服务；DCGM poll 15s、fatal=action≠NONE、preflight webhook、>1100 节点/~40000 GPU、需 GPU Operator dcgm.enabled=true、默认仅 monitoring、issue #1748（§4）
- [Kubernetes, npd](../references.md)：kubernetes/node-problem-detector v1.37.0（key: npd-repo），教学参照+官方实现，org 纠正 kubernetes-sigs 404，2026-11-29 核实——Problem API NodeCondition/Event、四 problem daemons、三 exporters、只报不治、Remedy Systems（Descheduler/mediK8S NHC+Poison-Pill/Cluster API MHC）、上游无原生 GPU 检查（§3）
- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——health 分层（Core field watches → Health incidents → Policy actions → Diagnostics）、watch flags p/m/i/t/n/d/e、dcgm-exporter 仅导出 metrics 治理需上层（§2）
- [Jiang et al., 2024](../references.md)：MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs，arXiv:2402.15627，[B]（key: megascale），无官方 repo，2026-11-29 核实——>90% 自动恢复、检测+诊断 <10 min、追平 <15 min、55.2% MFU @12288 GPU（1.34×）、straggler 0.5%、§6.3 慢 host 剔除 MFU +0.7%（§6/§8）
- [He et al., 2024](../references.md)：Unicron: Economizing Self-Healing LLM Training at Scale，arXiv:2401.00134，[B]（key: unicron），官方 code 未核实，2026-11-29 核实——top 5% 任务 43.4% 异常终止、transient 73%、hardware 37% 需 drainage、人工 68 min（30+9+14+15）、128-GPU 效率 1.9×、2% downtime → 3× 吞吐损失（§8）
- [Grattafiori et al., 2024](../references.md)：The Llama 3 Herd of Models，arXiv:2407.21783，[A]（key: llama3），2026-11-29 核实——§3.3.4 中断统计（466/47/419、~78% 硬件、3 次人工、>90% effective time、58.7% vs Table 5 数字张力）、NCCL flight recorder、单 straggler 拖慢数千 GPU（§2/§6/§8）
- [NVIDIA, nvrx](../references.md)：NVIDIA/nvidia-resiliency-ext v0.7.1（key: nvrx），教学参照+官方实现，2026-11-29 核实——Straggler Detection（attribution.straggler）、InJob ft_launcher（§4/§6）
- training 7.3 / 7.4 / gpu 11.3 / gpu 9.3 / 3.1 / 3.2 / 3.3 / 1.1 / 1.4 / 2.1 / 7.3 / 8.2（纯文字指引，不挂链接）：中断统计/SDC（training 7.3）、MTBF/T*/straggler 闭环（training 7.4 §6）、XID/recovery action/ECC（gpu 11.3）、straggler max 语义（gpu 9.3 §7）、JobSet CRD（3.1）、弹性 rendezvous（3.2）、checkpoint 加载（3.3）、device plugin 健康（1.1）、DCGM exporter（1.4）、gang（2.1）、备机潮汐混部（7.3）、fleet goodput 聚合（8.2）——本章只点边界不展开
