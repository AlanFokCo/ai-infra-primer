# 8.1 GPU Fleet 可观测性（GPU Fleet Observability）

> 4096 张卡、每 15 秒抓一次——监控系统自己要吃掉多少存储？告警响了，GPU 真坏了吗，还是噪声越限？本章把 DCGM exporter 4.9.0 的指标族按 field-ID 主键列全（利用率/显存/温度/功耗/ECC/XID/NVLink），算清采集→存储→告警流水线的存储成本，讲清 NPD「指标路径 vs 事件路径」的分工，再给 MFU 的 fleet 加权聚合与告警阈值的误报率 | 前置：1.4（DCGM exporter 部署形态与基数下界）、3.4（故障信号→编排动作）、5.2（serving 指标接线）；gpu 11.2 §9（DCGM 语义/采样）、gpu 11.3 §3/§6/§7（ECC/XID/NVLink 诊断）、training 4.4 §5（MFU 定义）、training 7.3 §3（监控六量）、inference 1.1（TTFT/TPOT/goodput）的结论本章直接引用；下游 8.2（fleet goodput）、8.3（容量成本） | 锚点：dcgm-exporter 4.9.0（[NVIDIA, dcgm-exporter-repo](../references.md)，教学参照+官方实现）、NVIDIA DCGM docs（[NVIDIA, DCGM](../references.md)，[C] 官方规格披露·一手权威）、Prometheus docs（[Prometheus, prometheus-docs](../references.md)，[C]）、NPD v1.37.0（[Kubernetes, npd-repo](../references.md)，教学参照，org kubernetes）、NVSentinel v1.33.0（[NVIDIA, nvsentinel-repo](../references.md)，教学参照）、MegaScale（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]）、Llama3 herd（[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]）——field-ID 与 CSV 2026-11-30 经 NVIDIA/DCGM dcgm_fields.h 与 dcgm-exporter 4.9.0 default-counters.csv 一手核实

## 1. 三个问题与本章前提

把 4096 张卡的全部指标每 15 秒抓进 Prometheus，监控本身要付多少代价？这不是免费的——序列基数、采样速率、存储保留三者相乘就是磁盘开销，而 DCGM 侧的硬件计数器还有 multiplexing 共采限制，不是想采多快就多快。本章先列出指标族（§2），再算流水线开销（§3），然后讲信号怎么分流到告警与治理（§4），最后把训练/serving 作业指标聚合成 fleet 读数并算告警误报率（§5-7）。

本章三个问题：

1. **指标怎么认**——4.x 名字带单位后缀漂移，为什么 field-ID 才是稳定主键，各族指标各默认开不开（§2）；
2. **监控多贵**——采集→存储→告警流水线的开销，采样频率/指标数/保留期怎么乘出磁盘（§3）；
3. **告警可信吗**——MFU 怎么聚合成 fleet 读数，阈值告警的误报率怎么算、`for` 怎么压误报又拖慢真告警（§5-7）。

**本章的计算前提**：fleet 取 $n_{\mathrm{GPU}} = 4096$ 、 $n_{\mathrm{node}} = 512$ （每节点 8 卡，与 7.3 同一个 fleet）。平台版本：dcgm-exporter **4.9.0**（独立版本系）/ DCGM **v4.7.0** / K8S **v1.37** / NPD **v1.37.0** / NVSentinel **v1.33.0**，2026-11-29 核实；field-ID 与 CSV 启用清单 2026-11-30 经 NVIDIA/DCGM `dcgm_fields.h` 与 dcgm-exporter 4.9.0 `etc/default-counters.csv` 一手核实。本章把教学假设与一手数字分开标注：噪声分布参数、存储字节单价、MFU 算例的作业配置都是教学假设；一手数字（MegaScale 55.2% MFU、Llama3 38-43% MFU、Prometheus 1-2 字节/样本）都带出处。

符号声明（本书符号约定 §4.3）：

- $u_{\mathrm{GPU}}$ = GPU 利用率（按 SM activity 统计；全书 $u$ 另指 inference 的 quota 利用率与 GPU 时价，故利用率带下标以区分）。
- $n_{\mathrm{GPU}} / n_{\mathrm{node}}$ = fleet GPU/节点数（全书 $n$ 表示 rank 数，故 fleet 规模带下标以区分）。
- $G$ = goodput 有效时间占比（与 inference 的 $\mathcal{G}$ = per-GPU 吞吐区分；详见 8.2）。
- $\rho$ = 排队利用率（按 inference 的排队语义）。
- $\mathrm{MFU}$ = model FLOPs utilization、 $P_{\mathrm{peak}}$ = 硬件峰值（定义见 training 4.4 §5，本章不重推）。
- $k_{\mathrm{fields}}$ = 每设备启用 field 数、 $t_{\mathrm{scrape}}$ = 抓取间隔、 $S$ = 序列基数下界（1.4 式 (3) 给过）。
- 本章局部： $b$ = 每样本存储字节、 $p_{\mathrm{fa}}$ = 单样本误报概率（与作业故障率 $p_{\mathrm{fail}}$ 不是一回事）、 $x_{\mathrm{th}}$ = 告警阈值、 $m_0 / s_0$ = 正常噪声均值/标准差（不是 inference 排队服务率 $\mu$ ）、 $z$ = 标准分、 $\theta$ = attainment 目标（inference 1.1 讲过）。

## 2. DCGM exporter 4.9.0 指标族：field-ID 主键注册表

升级 DCGM 3.x→4.x 后，硬编码旧指标名的 dashboard 为什么静默缺数？因为 4.x 把名字全面改成带单位后缀，旧名被弃用或替换。1.4 §5 讲过的部署形态这里直接引用：exporter 以 DaemonSet 每节点一 Pod 部署、NGC 镜像、须与配对 DCGM 版本运行、指标清单由 CSV 配置、默认启用 5 个 DCP profiling 指标。本节把核心七族（利用率/显存/温度/功耗/ECC/XID/NVLink）加辅助 field 按 field-ID 主键列全（26 个启用指标），并说清两种漂移模式。

**field-ID 是稳定主键，名字随版本漂移**——但漂移分两种模式，处置不同（NVIDIA/DCGM `dcgm_fields.h` 2026-11-30 核实）：

| 漂移模式 | 例（旧 → 新） | ID 变化 | 处置 |
| --- | --- | --- | --- |
| 同 ID 改名（别名） | `POWER_USAGE` → `BOARD_POWER_WATTS`（155）；`XID_ERRORS` → `XID_ERROR`（230）；`GPU_TEMP` → `GPU_TEMP_CELSIUS`（150） | ID 不变，header 留别名 | 按 ID 查即可，新旧名同指 |
| 新 ID 替换（弃用） | `GPU_UTIL`（203，%）→ `GPU_UTIL_RATIO`（1613，0-1）；`FB_USED`（252，MiB）→ `FB_USED_BYTES`（1627，B）；`SM_CLOCK`（100）→ `SM_CLOCK_HERTZ`（1603） | 旧 ID 弃用、新 ID 新单位 | 必须换 ID + 换单位，旧名查不到 |

所谓同 ID 改名，是指 field-ID 不变、只是名字加单位后缀（header 里旧名是新名的别名）；所谓新 ID 替换，是指旧 field 被弃用、另立一个新 ID 的新 field（单位也变，如 MiB→B、%→ratio）。反例：把 `FB_USED`（252）当成 `FB_USED_BYTES`（1627）的别名去查——两者是不同 ID、不同单位（MiB vs B），差 $2^{20}$ 倍，混用会算错显存。

> **坑**：把能耗 field 156 与 1611 当同一个（1.4 §5 讲过）。触发条件：见「energy」就随便取一个；现象：156 `TOTAL_ENERGY_CONSUMPTION` 单位 mJ、1611 `GPU_ENERGY_JOULES_TOTAL` 单位 J，是两个不同 field，差 1000 倍；规避：按 ID + 单位核对，能耗积分用 1611（J，counter，自 driver reload）。

全族注册表（field-ID 主键；「默认」指 4.9.0 `default-counters.csv` 是否启用，2026-11-30 核实，179 行中 27 行启用 = 26 指标 + 1 label `DCGM_FI_SYSTEM_DRIVER_VERSION`；26 个启用指标按族列如下）：

| 族 | field-ID | 4.9.0 CSV 名 | 语义 | 默认 |
| --- | --- | --- | --- | --- |
| 利用率 | 1613 / 1614 | `DCGM_FI_DEV_GPU_UTIL_RATIO` / `MEMORY_UTIL_RATIO` | NVML 统计的粗粒度忙碌度（0-1） | 开 |
| 利用率（编解码） | 1615 / 1616 | `DCGM_FI_DEV_ENC_UTIL_RATIO` / `DEC_UTIL_RATIO` | 编码器/解码器忙碌度（0-1） | 开 |
| 利用率（PROF） | 1001 / 1004 / 1005 | `PROF_GR_ENGINE_UTIL_RATIO` / `TENSOR_UTIL_RATIO` / `DRAM_UTIL_RATIO` | GPM 计数器引擎/tensor/显存接口活跃比 | 开 |
| 利用率（PROF） | 1002 / 1003 / 1007 / 1008 | `PROF_SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` / `FP32` / `FP16` | SM 驻留/occupancy/FP pipe | 关 |
| 显存 | 1625 / 1626 / 1627 / 1628 | `FB_CAPACITY_BYTES` / `FB_FREE_BYTES` / `FB_USED_BYTES` / `FB_RESERVED_BYTES` | 帧缓冲容量/空闲/已用/预留（B） | 开 |
| 温度 | 140 / 150 | `MEMORY_TEMP_CELSIUS` / `GPU_TEMP_CELSIUS` | 显存/GPU 温度（°C） | 开 |
| 功耗 | 155 / 1611 | `BOARD_POWER_WATTS` / `GPU_ENERGY_JOULES_TOTAL` | 板级功率（W）/ 累计能耗（J，counter） | 开 |
| 时钟 | 1603 / 1604 | `DCGM_FI_DEV_SM_CLOCK_HERTZ` / `MEMORY_CLOCK_HERTZ` | SM/显存时钟（Hz） | 开 |
| ECC | 310-313 | `ECC_SBE_VOL_TOTAL` / `DBE_VOL_TOTAL` / `SBE_AGG_TOTAL` / `DBE_AGG_TOTAL` | 单/双 bit 错误 volatile/aggregate 计数 | 关 |
| XID | 230 | `DCGM_FI_DEV_XID_ERROR` | 最近一次 XID 错误码（gauge） | 开 |
| NVLink | 1648 | `NVLINK_THROUGHPUT_BYTES_PER_SECOND` | 全 lane 聚合吞吐（B/s） | 开 |
| NVLink 错误 | 409 / 429 / 439 | `NVLINK_CRC_FLIT_ERROR_TOTAL` / `REPLAY_ERROR_TOTAL` / `RECOVERY_ERROR_TOTAL` | CRC/replay/recovery 计数（gpu 11.3 §6 讲过） | 关 |
| Row remap | 393 / 394 / 395 | `ROW_REMAP_UNCORRECTABLE_TOTAL` / `CORRECTABLE_TOTAL` / `FAILED` | remap 计数/失败标志（gpu 11.3 §3 讲过） | 开 |
| PCIe | 202 / 1009 / 1010 | `PCIE_REPLAY_TOTAL` / `PROF_PCIE_TX_BYTES` / `PROF_PCIE_RX_BYTES` | PCIe 重传计数 / 收发字节率 | 开 |
| vGPU | 526 | `DCGM_FI_DEV_VGPU_LICENSE_STATUS` | vGPU 许可证状态 | 开 |

ECC 语义（CE 趋势信号 / UE 事件信号、volatile vs aggregate、SRAM histogram）见 gpu 11.3 §3，XID 分类与 recovery action 五档见 gpu 11.3 §4，NVLink 三族计数器严重度阶梯见 gpu 11.3 §6——本章只列监控入口，不重述诊断码表。注意默认清单的取舍：**ECC 计数（310-313）与 NVLink 错误计数（409/429/439）默认注释掉**，默认开的是 row remap 计数（393-395）与 XID gauge（230）——要做 ECC 趋势告警须显式启用 310-313（§7）。

**XID gauge 是有损的**。field 230 的语义逐字（CSV help）：「Value of the last XID error encountered」——它是 gauge，存最近一次 XID 码，不是计数器。两个后果：其一，两次 scrape 之间发生多个 XID，只留最后一个，中间的丢失；其二，XID 发生后该值持续非零（latch），按「!= 0」告警会一直响直到被覆盖或重置。CSV 里另有实验性 `DCGM_EXP_XID_ERRORS_COUNT`（窗口计数）/ `DCGM_EXP_XID_ERRORS_TOTAL`（counter）默认注释掉，正是为补这个有损性。所以**故障检测的权威路径不是 XID gauge，而是事件路径**（§4）——gauge 适合 dashboard 看「最近出了什么事」，不适合「一个不漏地检故障」。

## 3. 采集→存储→告警流水线与存储成本

监控 4096 卡每月吃多少磁盘？分三步算：先引用基数下界，再接 Prometheus 官方存储公式，最后代入本章数值算到底。关键一步是「序列基数 × 采样速率 × 保留期 × 字节单价」四者相乘。

```text
GPU fleet 观测流水线（指标路径 + 事件路径分流）

  GPU 硬件计数器
      |
      v
  DCGM / nv-hostengine（field watches，1Hz 默认 / 100ms 最小，multiplexing 分组）
      |                              |
      v                              v
  dcgm-exporter（/metrics）      DCGM health（poll 15s）
      |                              |
      v                              v
  Prometheus scrape（15s）       NVSentinel（直连 DCGM，非 exporter）
      |                              |
      v                              v
  TSDB 存储 → recording rule     cordon/drain/reset（3.4 治理）
      |
      +---> Grafana（dashboard）
      +---> Alertmanager（告警 → 人 / 工单）
      +---> KEDA/HPA（指标 → 副本，5.2）

  事件路径（并行）：kernel log / 自定义脚本 → NPD → Event/NodeCondition → API server
                                              → Descheduler/NHC（治理，3.4）
```

Prometheus 是 pull 模型：server 按 `scrape_interval` 主动抓 exporter 的 `/metrics`，存进本地 TSDB，recording rule 预聚合，alerting rule 评估后推 Alertmanager（[Prometheus, prometheus-docs](../references.md)，[C]）。Grafana 以 Prometheus 为数据源做 dashboard（见 prometheus-docs 条目）。教学 scrape 配置（教学用，非生产配置）：

```yaml
scrape_configs:
  - job_name: dcgm-exporter
    scrape_interval: 15s
    kubernetes_sd_configs:
      - role: pod
    relabel_configs:
      - source_labels: [__meta_kubernetes_pod_label_app]
        regex: dcgm-exporter
        action: keep
```

**存储成本**。1.4 式 (3) 给过序列基数下界 $S = n_{\mathrm{GPU}} \cdot k_{\mathrm{fields}}$ ，采样速率 $\mathrm{rate} = S / t_{\mathrm{scrape}}$ ，这里接上存储公式——Prometheus 官方容量公式（storage 页逐字，2026-11-30 核实）：「needed_disk_space = retention_time_seconds × ingested_samples_per_second × bytes_per_sample」，且「Prometheus stores an average of only 1-2 bytes per sample」。写成

$$
\mathrm{Disk} = t_{\mathrm{retention}} \cdot \frac{n_{\mathrm{GPU}} \thinspace k_{\mathrm{fields}}}{t_{\mathrm{scrape}}} \cdot b \qquad (1)
$$

**符号**： $t_{\mathrm{retention}}$ = 保留期（s）； $b$ = 每样本字节（官方 1-2 B，教学取 1.5）；其余符号见 1.4。量纲核对：[s] × [样本/s] × [B/样本] = B ✓。注意： $S$ 是设备×field 下界，pod/namespace 等 label 维度会再乘（1.4 已注）；式 (1) 是下界估算。

全数字代入（本章前提）： $n_{\mathrm{GPU}} = 4096$ 、 $k_{\mathrm{fields}} = 26$ （默认启用指标数）、 $t_{\mathrm{scrape}} = 15$ s： $S = 4096 \times 26 = 106496$ 序列， $\mathrm{rate} = 106496/15 \approx 7100$ 样本/s。保留 30 天、 $b = 1.5$ B： $\mathrm{Disk} = 30 \times 86400 \times 7100 \times 1.5 \approx 27.6$ GB。field 数翻倍（52）或抓取间隔减半（7.5 s）都使磁盘翻倍到 55.2 GB——式 (1) 对四个因子各线性。

**降磁盘优先减序列，不是放慢采样**。官方同页逐字：「reducing the number of series is likely more effective, due to compression of samples within a series」——同一序列内的样本压缩率高，减序列比放慢间隔更省。所以基数控制（metric_relabel_configs 丢弃高基数 label、按需用 recording rule 预聚合）是第一杠杆。

**DCGM 侧的硬约束**。存储之外，采样频率还受硬件限制（1.4 §5 / gpu 11.2 §9 讲过）：profiling 默认 1 Hz、最小 100 ms；硬件计数器 multiplexing 分组共采（组 A.1 = 1002/1003/1004/1007、B.0 = 1005、C.0 = 1009/1010 等），冲突组同采会出 0（V100 上 SM Activity|Occupancy 与 Tensor 不可共采）。所以「启用全部 PROF field + 100 ms 采样」不是免费选项——分组冲突与基数增长都要算进成本。fleet 趋势用 1 Hz 默认足够；100 ms 只给针对性短窗下钻。

## 4. NPD 集成：指标路径 vs 事件路径

XID gauge 有损（§2），那故障怎么一个不漏地检？靠事件路径。3.4 §3 讲过：NPD（node-problem-detector，**kubernetes/org**，v1.37.0，[Kubernetes, npd-repo](../references.md)，教学参照）把节点问题报成 Event（临时）/ NodeCondition（永久），**只报不治**，治理靠 Descheduler / mediK8S NHC+Poison-Pill / Cluster API MHC；上游无原生 GPU/XID problem daemon，GPU 检查须 CustomPluginMonitor 自定义脚本。本节讲观测侧的双路径分工。

| 路径 | 载体 | 形态 | 完整性 | 消费方 |
| --- | --- | --- | --- | --- |
| 指标路径 | DCGM field → Prometheus | 数值、scrape 采样 | 有损（采样间隔内丢尖峰、XID gauge 只留末值） | Grafana / 趋势告警 / KEDA |
| 事件路径 | kernel log → NPD → Event/NodeCondition | 离散事件、日志驱动 | 对 XID 完整（逐条 log） | Descheduler / NHC / 故障告警 |
| 健康直连 | DCGM health → NVSentinel | health incident、poll 15s | fatal=action≠NONE | cordon/drain/reset（3.4） |

所谓指标路径，是指把计数器搬进时序库做趋势与容量；所谓事件路径，是指把离散故障报成 K8S API 对象做检测与治理。两者互补：**指标看趋势（ECC 计数缓慢上涨、温度漂移），事件抓故障（XID 逐条不漏）**。XID 检测走事件路径（NPD CustomPlugin grep kernel log，或 NVSentinel 直连 DCGM health），不走 XID gauge——这正是 §2「gauge 有损」的编排后果。NVSentinel 直连 DCGM 而非 dcgm-exporter（3.4 讲过，[NVIDIA, nvsentinel-repo](../references.md)，教学参照），因为治理要的是 health incident 的推荐动作，不是 Prometheus 里的数值。

> **坑**：把 NPD 的 org 写成 kubernetes-sigs（3.4 讲过）。触发条件：按 SIG 项目惯例拼 URL；现象：kubernetes-sigs/node-problem-detector 404，正确是 kubernetes/node-problem-detector；规避：引用与 clone 一律 kubernetes org。

观测侧的接线原则：症状告警（SLO 违约）与原因告警（硬件越限）分层——症状页人（page），原因开工单（ticket）。NodeCondition（如 GPUXidFatal）触发即时故障告警走事件路径；ECC 趋势（`rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h])` 持续上涨）走指标路径做预防性维护（gpu 11.3 §8 的趋势信号）。治理动作（cordon/drain/reset）全部归 3.4，本节只讲观测侧怎么接线。

## 5. 训练作业指标与 MFU fleet 聚合

单作业 MFU 45%，fleet MFU 是多少？不是各作业 MFU 的简单平均——异构 fleet 里峰值算力不同，权重得按峰值算。training 4.4 §5 给过定义（本章不重推）： $\mathrm{MFU} = 6N \cdot (\text{每 GPU 每秒 token}) / P_{\mathrm{peak}}$ ，分子按模型 FLOPs（dense $6N$ ，MoE 换 $N_{\mathrm{act}}$ ，不含重计算多付的前向），分母取所用精度的 dense 峰值；四个开关（ $N$ vs $N_{\mathrm{act}}$ 、含不含重算、dense vs sparse、精度档）对齐前两家 MFU 不可比。本节讲 fleet 加权聚合。

**命题 1**（fleet MFU = 峰值加权）：设作业 $j$ 占 $n_j$ 卡、峰值 $P_{\mathrm{peak},j}$ 、作业 MFU 为 $`\mathrm{MFU}_j`$ ，则 fleet MFU 等于总有效 FLOPs 率除以总峰值 FLOPs 率：

$$
\mathrm{MFU}_{\mathrm{fleet}} = \frac{\sum_j n_j \thinspace P_{\mathrm{peak},j} \thinspace \mathrm{MFU}_j}{\sum_j n_j \thinspace P_{\mathrm{peak},j}} \qquad (2)
$$

**证明**（路线：回到 MFU 定义 → 分子分母各对作业求和 → 认出权重，3 步）。由定义，作业 $j$ 的有效 FLOPs 率 = $`n_j P_{\mathrm{peak},j} \mathrm{MFU}_j`$ （每卡峰值 × 卡数 × MFU）。fleet 有效 FLOPs 率 = 各作业之和（分子）；fleet 总峰值 = $\sum_j n_j P_{\mathrm{peak},j}$ （分母）。两者相除即式 (2)，权重 $w_j = n_j P_{\mathrm{peak},j} / \sum_k n_k P_{\mathrm{peak},k}$ 是峰值算力占比。∎ 注意：式 (2) 是同一时间窗内并行作业的聚合；若作业运行窗口不同（时间维），须再按时间加权——fleet 日 MFU = 总有效 FLOPs / 总峰值·时间，与 7.3 式 (3) 的时间×空间两层加权结构相同。

**推论**（异构偏差）：同构 fleet（ $P_{\mathrm{peak},j}$ 全同）退化为卡数加权平均；异构 fleet 卡数加权有偏。**反例**：作业 A 1024 卡 H100（BF16 dense 989.5 TFLOPS，gpu 1.1 给过）MFU 0.45，作业 B 512 卡 HGX B200（BF16 dense 2250 TFLOPS，gpu 1.1 给过）MFU 0.40。峰值加权（式 (2)）： $(1024 \times 989.5 \times 0.45 + 512 \times 2250 \times 0.40)/(1024 \times 989.5 + 512 \times 2250) = 916761.6/2165248 = 0.4234$ 。卡数加权： $(1024 \times 0.45 + 512 \times 0.40)/1536 = 0.4333$ 。偏差 $+0.0099$ ——卡数加权高估约 1 个百分点，因为它把 B200 的低 MFU 按卡数等权，而 B200 每卡峰值是 H100 的 2.27 倍，真实权重应更大。方向取决于「高峰值卡的 MFU 偏高还是偏低」，不固定。

实测锚点：MegaScale 55.2% MFU @ 12288 GPU（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]）；Llama3 405B 预训练 38-43% BF16 MFU（[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]，Table 4）。两者都是单作业读数，fleet 聚合须按式 (2) 加权，不可直接平均。

**MFU ≠ $u_{\mathrm{GPU}}$ ≠ $G$**。SM activity（ $u_{\mathrm{GPU}}$ ）按时间统计（warp 驻留周期），MFU 按算力统计（有效 FLOPs/峰值）：通信 kernel 占 SM 但不产模型 FLOPs，让 $u_{\mathrm{GPU}}$ 高而 MFU 低（training 4.4 §5 讲过 DeepSeek 划 20 SM 跑通信）。集群真实吞吐还要在 MFU 上再乘有效时间占比 $G$ （training 4.4 §5 末段「集群级真实吞吐还要在 MFU 上再乘这一层」）—— $G$ 的故障/restart/straggler 分解归 8.2，本章只立边界。

**作业指标怎么到平台**。训练框架暴露 Prometheus endpoint（grad norm/loss/吞吐），经 pod label 与设备指标 join。监控六量见 training 7.3 §3（grad norm / param norm / update ratio / logit max / attention entropy / LR），基线原则前面讲过：**不存在跨模型通用正常区间，每指标按本模型自身历史分位数定基线**。平台侧要做的是把这条原则接到 fleet 告警——§7 的阈值不是全局常数，而是逐作业基线。非有限检查（NaN/Inf）是唯一硬判据、零误报（training 7.3 §4），应最先架。

## 6. serving 指标与 SLO

serving 侧观测什么？inference 1.1 给过定义（本章不重推）：TTFT = $t_1 - t_{\mathrm{arrival}}$ （首 token 延迟），TPOT = $(t_{\mathrm{last}} - t_1)/(T_{\mathrm{out}} - 1)$ （每输出 token 延迟）；SLO 写在百分位上（P99 TTFT），写在均值上可被长尾任意违反。5.2 §3 讲过接线：引擎指标 `vllm:num_requests_waiting` / `num_requests_running` / `gpu_cache_usage_perc` （KV 利用率 $u_{\mathrm{KV}}$ ）/ TTFT·TPOT histogram，经 Prometheus → KEDA/HPA 调副本。本节讲 histogram 的百分位聚合与 SLO 告警形态。

TTFT/TPOT 是 histogram（ `_seconds` 桶），fleet 百分位用 `histogram_quantile` 跨实例聚合：

```promql
histogram_quantile(0.99,
  sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

注意（inference 1.1 §2 讲过）：「全部请求全部间隔取百分位」与「先逐请求均值再取百分位」是两个分布——前者抓单步尖刺，后者抓请求级体验，告警须写明哪一种。recording rule 预聚合 P99 再喂告警/autoscaler，避免每次评估重算 histogram（§3 的基数杠杆）。

SLO 告警的形态是**症状优先**：attainment $\theta$ （inference 1.1 讲过，达标率约束）跌破目标、或 P99 TTFT 持续超预算，才页人；温度/功耗等原因是诊断信号，开工单。这与 §4 的分层一致——症状（用户可感）触发响应，原因（硬件读数）触发定位。goodput $\mathcal{G}$ （per-GPU 达标吞吐，inference 1.1 讲过）是 serving 容量的权威读数，fleet 容量聚合归 8.3。

## 7. 告警阈值的误报率

阈值定在 80°C，4096 卡每 15 秒抓一次，一天会误报多少？分三步：先建正常噪声模型算单样本越限概率，再用期望线性性算 fleet 日误报数，最后给 `for` 持续判据的压误报效果与代价。关键一步是「fleet 规模 × 采样次数」把小概率放大成告警风暴。

**模型**（教学）：设正常状态下某指标读数服从均值 $m_0$ 、标准差 $s_0$ 的正态分布，告警阈值 $x_{\mathrm{th}}$ ，单样本误报概率

$$
p_{\mathrm{fa}} = 1 - \Phi(z), \qquad z = \frac{x_{\mathrm{th}} - m_0}{s_0} \qquad (3)
$$

**符号**： $\Phi$ = 标准正态 CDF； $z$ = 阈值的标准分。注意：正态噪声是教学模型，真实指标噪声可能重尾/自相关，式 (3) 给量级与方向。

**命题 2**（fleet 误报期望）： $n_{\mathrm{series}}$ 条告警序列、窗口 $H$ 内每序列采样 $H/t_{\mathrm{scrape}}$ 次、各样本独立，则无 `for` 时误报总数期望

$$
E[\text{误报}] = n_{\mathrm{series}} \cdot \frac{H}{t_{\mathrm{scrape}}} \cdot p_{\mathrm{fa}} \qquad (4)
$$

**证明**（路线：指示变量 → 期望线性性，2 步）。每个（序列, 采样） pair 越限即一次误报，指示变量期望 $p_{\mathrm{fa}}$ ；共 $n_{\mathrm{series}} \cdot H/t_{\mathrm{scrape}}$ 个 pair，期望线性性求和即式 (4)（不依赖独立性，独立性只在推论用）。∎

全数字代入（本章前提，温度告警）： $m_0 = 70$ °C、 $s_0 = 3$ °C、 $x_{\mathrm{th}} = 80$ °C → $z = 3.33$ 、 $p_{\mathrm{fa}} = 4.29 \times 10^{-4}$ 。 $n_{\mathrm{series}} = 4096$ （每卡一条温度序列）、每序列日采样 $86400/15 = 5760$ 次： $E = 4096 \times 5760 \times 4.29 \times 10^{-4} \approx 10123$ 次/天——**告警风暴**。阈值抬到 85°C（ $z = 5$ 、 $p_{\mathrm{fa}} = 2.87 \times 10^{-7}$ ）降到 6.76 次/天，但仍非零。单看单样本概率很小，乘上 fleet × 采样次数就放大成灾。

**`for` 持续判据压误报**。Prometheus alerting rule 的 `for` 子句（官方逐字，2026-11-30 核实）：「causes Prometheus to wait for a certain duration between first encountering a new expression output vector element and counting an alert as firing」，未满足前是 pending 态。设 `for` 覆盖 $k$ 个连续评估样本，要求全部越限才 firing。

**推论**（独立样本下 `for` 压误报）：各样本独立时， `for` = $k$ 连续越限的误报概率降为 $p_{\mathrm{fa}}^{k}$ 。**证明留作练习 3**（路线提示： $k$ 个独立样本全越限的概率是各自概率之积）。代入： `for: 1m` （15 s 评估， $k = 4$ ）， $p_{\mathrm{fa}}^{4} = (4.29 \times 10^{-4})^{4} = 3.39 \times 10^{-14}$ ，日期望 $4096 \times 5760 \times 3.39 \times 10^{-14} \approx 8 \times 10^{-7}$ ≈ 0。误报风暴被压没。

**代价与边界**。 `for` 把真告警也拖慢 $k \cdot t_{\mathrm{scrape}}$ （至少 1 min 才 firing）——检测时延进恢复总时间 $R_{\mathrm{detect}}$ （3.4 §7 讲过），所以 `for` 是误报率与检测时延的权衡，不是免费午餐。

两个边界要分清。其一，**独立性假设失效**——同节点温度自相关（热惯性），连续样本不独立， $p_{\mathrm{fa}}^{k}$ 低估真实误报，故 `for=4` 压至≈0 是独立假设下的**上界估计**（压误报效果的最优情形，实际残余误报更高、效果更弱），持续漂移要么是真问题要么是基线移动（training 7.3 的逐模型基线）。其二， `for` 压的是瞬时噪声越限，压不了持续越限——持续越限本就该报。所以阈值定在「正常基线 + 足够标准分」、 `for` 压瞬时抖动、持续越限走真告警，三者配合。

> **说明**：告警阈值不是全局常数。training 7.3 的基线原则（每模型按自身历史分位数）在 fleet 侧的对应是：逐作业/逐设备类定基线，再用式 (3)(4) 估误报。拿一个固定温度阈值套全 fleet，会在不同代际/不同散热条件的卡上产生系统性误报偏差。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| DCGM 语义与采样纪律 | gpu 11.2 §9 |
| ECC/XID/NVLink 诊断码表 | gpu 11.3 |
| MFU 定义与四个开关 | training 4.4 §5 |
| 监控六量与逐模型基线 | training 7.3 §3 |
| TTFT/TPOT/goodput | inference 1.1 |
| 故障治理编排（cordon/drain/reset） | 3.4 |
| fleet goodput 分解 | 8.2 |
| 容量规划与成本 | 8.3 |

## 总结

本章的心智模型：fleet 观测是两条互补路径——指标路径把计数器搬进时序库看趋势（采样有损），事件路径把离散故障报成 K8S API 对象抓检测（XID 逐条不漏）；XID gauge 只存末值还会 latch，故障检测要走事件路径，而指标本身认 field-ID 主键不认名字，4.x 漂移分同 ID 改名与新 ID 替换两种模式，后者连单位一起换。监控自身的价格是四因子相乘：保留期 × 序列基数/抓取间隔 × 每样本字节，4096 卡 × 26 field、15 s 抓取、30 天保留约 27.6 GB，降磁盘优先减序列而非放慢采样（序列内压缩率高）。fleet 聚合要按对的权重：MFU 按峰值算力加权（异构算例 0.4234，卡数加权 0.4333 高估约 1 个百分点），且 MFU、SM activity、goodput 分别是算力、时间、有效时间三个量，不可互换。告警可信度同样可算：单样本误报概率乘 fleet 规模乘采样次数，80°C 阈值下日期望约 10123 次告警风暴，for 持续判据在独立假设下把误报压到 p_fa 的 k 次方，代价是真告警拖慢 k 个采样周期——它是误报率与检测时延的权衡，不是免费午餐。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 出处 |
| --- | --- | --- |
| field-ID 是主键 | 4.x 名带单位后缀漂移；同 ID 改名（别名）vs 新 ID 替换（弃用换单位）两模式 | §2；dcgm_fields.h |
| 默认清单有取舍 | 4.9.0 CSV 179 行 27 启用；ECC 310-313 / NVLink 错误 409/429/439 默认关 | §2；default-counters.csv |
| XID gauge 有损 | 230 存末值、采样间丢中间、latch；故障检测走事件路径 | §2/§4 |
| 能耗两 field | 156（mJ）vs 1611（J）差 1000 倍，勿混 | §2 坑注；1.4 讲过 |
| 存储四因子相乘 | $\mathrm{Disk} = t_{\mathrm{retention}} \cdot (n_{\mathrm{GPU}} k_{\mathrm{fields}} / t_{\mathrm{scrape}}) \cdot b$ ；本章前提 27.6 GB/30d | 式 (1)；§3 |
| 减序列优于放慢 | 官方：序列内压缩，减序列更省；DCGM 1Hz/100ms multiplexing 硬约束 | §3；prometheus-docs |
| 指标 vs 事件双路径 | 指标看趋势（有损）、事件抓故障（XID 完整）；NPD 只报不治 | §4；npd-repo |
| fleet MFU 峰值加权 | $`\mathrm{MFU}_{\mathrm{fleet}} = \sum n_j P_j \mathrm{MFU}_j / \sum n_j P_j`$ ；异构卡数加权有偏（0.4234 vs 0.4333） | 式 (2)；命题 1 |
| MFU ≠ u_GPU ≠ G | 按时间统计 vs 按算力统计 vs 有效时间；通信占 SM 不产 FLOPs | §5；training 4.4 讲过 |
| serving 症状优先 | P99 TTFT/attainment 页人，温度原因开工单；histogram_quantile 聚合 | §6；inference 1.1 讲过 |
| 误报 = 规模×采样×概率 | $E = n_{\mathrm{series}} (H/t_{\mathrm{scrape}}) p_{\mathrm{fa}}$ ；本章前提 10123/天 | 式 (4)；命题 2 |
| for 压误报拖真告警 | 独立下 $p_{\mathrm{fa}}^{k}$（压误报效果的上界估计）；代价检测时延进 $R_{\mathrm{detect}}$ ；相关噪声下效果更弱 | §7；练习 3 |

## 练习

1.（计算 · [10]）field-ID 查表（§2）：旧 dashboard 写 `DCGM_FI_DEV_POWER_USAGE` 、 `DCGM_FI_DEV_FB_USED` 、 `DCGM_FI_DEV_GPU_UTIL` 。(a) 给出 4.9.0 现行名与 field-ID；(b) 判断各属「同 ID 改名」还是「新 ID 替换」；(c) 指出哪个换 ID 后单位也变、变多少。校验：(a) 对照 `dcgm_fields.h` 别名节与 `default-counters.csv`；(c) FB_USED MiB→B 差 $2^{20}$ 、GPU_UTIL %→ratio 差 100。

2.（计算 · [20]）采集开销（式 (1)）：本章前提 $n_{\mathrm{GPU}} = 4096$ 、 $k_{\mathrm{fields}} = 26$ 、 $t_{\mathrm{scrape}} = 15$ s、 $b = 1.5$ B、保留 30 天。(a) 算序列基数、采样速率、30 天磁盘；(b) field 数翻倍与间隔减半各使磁盘变多少；(c) 按官方说法说明为何减序列比放慢间隔更省。先预测 (b) 两者是否相同再算。校验：(a) 量纲 [s]×[样本/s]×[B/样本]=B，约 27.6 GB；(b) 两者都翻倍（式 (1) 各因子线性）。

3.（推导 · [30]）证明 `for` 压误报推论（§7）：(a) 设单样本误报概率 $p_{\mathrm{fa}}$ 、各样本独立，求 `for` = $k$ 连续越限的 firing 概率；(b) 代入 $p_{\mathrm{fa}} = 4.29 \times 10^{-4}$ 、 $k = 4$ 算 fleet 日期望（ $n_{\mathrm{series}} = 4096$ 、5760 次/天）；(c) 说明独立性假设在什么情形失效、 $p_{\mathrm{fa}}^{k}$ 会高估还是低估压误报效果；(d) 指出 `for` 对真告警检测时延的代价（提示：3.4 的 $R_{\mathrm{detect}}$ ）。校验：(a) $k = 1$ 退化为无 `for` （ $p_{\mathrm{fa}}$ ）；(b) 约 $8 \times 10^{-7}$ /天；(c) 热自相关下连续样本不独立， $p_{\mathrm{fa}}^{k}$ 低估误报。

4.（代码 · [30]）MFU fleet 聚合重算（教学用，非优化实现）：用 Python 复算式 (2)。(a) 作业 A 1024 卡 H100（989.5 TFLOPS）MFU 0.45、作业 B 512 卡 B200（2250 TFLOPS）MFU 0.40，算峰值加权 fleet MFU 与卡数加权均值；(b) 求偏差并判断卡数加权高估还是低估；(c) 令两作业峰值相同（同构），验证两法相等。先写出你对 (b) 方向的预测再跑。校验：(a) 峰值加权约 0.4234、卡数加权约 0.4333；(c) 同构时偏差为零（命题 1 推论）；守恒：总有效 FLOPs = 各作业有效 FLOPs 之和。

## 参考

- [NVIDIA, dcgm-exporter-repo](../references.md)：NVIDIA/dcgm-exporter 4.9.0（key: dcgm-exporter-repo），教学参照+官方实现，2026-11-29 核实、CSV 2026-11-30 一手核——`etc/default-counters.csv` 179 行 27 启用（26 指标 + 1 label）、5 默认 DCP、4.x 名漂移 field-ID 主键、XID gauge 末值语义、实验性 XID 计数器（§2）
- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——field-ID 主键、PROF 族、FB 字节字段、1Hz/100ms multiplexing、health 分层；field-ID 别名/弃用经 NVIDIA/DCGM `dcgm_fields.h` 2026-11-30 一手核（§2/§3）
- [Prometheus, prometheus-docs](../references.md)：Prometheus 官方 docs（key: prometheus-docs），[C]，2026-11-29 核实、storage/alerting_rules 页 2026-11-30 一手核——pull 模型、TSDB、容量公式 needed_disk_space = retention × samples/s × bytes/sample、1-2 字节/样本、减序列优于放慢、`for` pending→firing 语义（§3/§7）
- [Kubernetes, npd-repo](../references.md)：kubernetes/node-problem-detector v1.37.0（key: npd-repo），教学参照+官方实现，org 纠正 kubernetes-sigs 404，2026-11-29 核实——Event/NodeCondition、只报不治、上游无原生 GPU 检查、CustomPluginMonitor、三 exporters（§4）
- [NVIDIA, nvsentinel-repo](../references.md)：NVIDIA/NVSentinel v1.33.0（key: nvsentinel-repo），教学参照+官方实现，2026-11-29 核实——直连 DCGM 非 exporter、poll 15s、fatal=action≠NONE、cordon/drain/reset（§4，3.4 讲过全链）
- [Jiang et al., 2024](../references.md)：MegaScale（arXiv:2402.15627，key: megascale），[B] 无官方 repo，2026-11-29 核实——55.2% MFU @ 12288 GPU（§5）
- [Grattafiori et al., 2024](../references.md)：The Llama 3 Herd of Models（arXiv:2407.21783，key: llama3），[A]，2026-11-29 核实——405B 预训练 38-43% BF16 MFU（Table 4）、>90% effective time（§5）
- gpu 11.2 / 11.3 / 1.1、training 4.4 / 7.3、inference 1.1 / 9.1、1.4 / 3.4 / 5.2 / 7.3 / 8.2 / 8.3（纯文字指引，不挂链接）：DCGM 语义/采样（gpu 11.2 §9）、ECC/XID/NVLink 诊断（gpu 11.3 §3/§4/§6/§8）、峰值算力（gpu 1.1）、MFU 定义（training 4.4 §5）、监控六量/基线（training 7.3 §3/§4）、TTFT/TPOT/goodput（inference 1.1）、成本（inference 9.1）、exporter 部署/基数（1.4）、故障治理（3.4）、serving 接线（5.2）、利用率计算（7.3）、fleet goodput（8.2）、容量成本（8.3）——本章只点边界不展开
