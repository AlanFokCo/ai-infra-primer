# R2 试点对照：gpu 2.2 缓存层级（Cache Hierarchy）

- 日期：2026-11-30
- 分支：readability-r2（基线 HEAD=f8b60e3）
- 改稿：`gpu/02-memory-hierarchy/02-cache-hierarchy.md`
- 标准：spec `2026-11-30-readability-rewrite-r2-design.md` §3 执行清单 + §3.1 对照样本 + §10 反目标；STYLE_GUIDE §1/§2/§8/§9 + 退役黑话表
- 验证：R2 门 GATE OK（无 flag）、lint LINT OK、site `build:content` 无错、`npm test` 29/29 pass（figure-anchors + metadata-fields PASS）

本文件按 brief Step 5 给出 §1 全节、`## 总结`、metadata 的 before/after 并列，以及 CJK 字数变化与逐项守恒清单。改写原则：**内容零改动**（公式/数值/引用/证据等级/围栏/节号一字未动），只拆 spec 脚手架、退役黑话、降交叉引用饱和、把行文重排成 CS:APP 认知坡道。

---

## 1. metadata 三格（定位格收敛为一句 hook）

三格管道结构保留（站点机解析锁）：单行、恰好 3 个 `|`、第 2 段「前置：」、第 3 段「锚点」前缀。第 1 格由考点枚举墙收敛为一句设问 hook（spec §5.1）；第 2 格去掉「下游」枚举（边界收敛到章末一句）；第 3 格锚点列表保留全部 7 条引用 + arXiv + 证据等级 + 核实日期。

### Before

```
> 同一条 global load，为什么 L1 命中 40.7 个周期就回数据，miss 到 HBM 却要 478.8 个周期？本章交付缓存层级的延迟账（命中率加权 AMAT，实测 [B] 口径）、L1/shared 统一的缓存口径（line 128 B / sector 32 B）与 sector 有效带宽账、L2 两分区（H100 50 MB，partitioned crossbar）与跨分区访问、L2 persistence（cudaAccessPolicyWindow）、一致性模型（片内 L2 一致、跨 GPU 非一致、Blackwell 双 die NV-HBI 例外）与常量/纹理缓存路径 | 前置：1.2（shared/L1 统一 256 KB、carveout、228/227/256 口径）、1.4（延迟表实测口径、Little's law 并发）、2.1（HBM 带宽式 (1)、MC/通道库存）；下游 2.3（片上存储总表与常量/纹理编程细节）、2.4（层级带宽账与测量）、3.2（内存模型 fence/atomic）、4.1（coalescing 判定）、7.1/7.3（NVLink 一致性与 P2P） | 锚点：Hopper whitepaper Fig 6 / L2 prose（[NVIDIA, Hopper whitepaper](../references.md)，[C] 官方规格披露·一手权威）、CUDA Programming Guide memory / l2-cache-control 子页（[NVIDIA, CUDA Programming Guide](../references.md)，[C]）、Hopper 微基准（[Luo et al., 2024](../references.md)，arXiv:2402.13499，[B] 实测口径）、Blackwell 微基准（[Jarmusch et al., 2025](../references.md)，arXiv:2507.10789，[B]）、Blackwell Technical Brief（[NVIDIA, Blackwell brief](../references.md)，[C]）、Blackwell Tuning Guide（[NVIDIA, Blackwell tuning guide](../references.md)，[C]）、Nsight Compute memory chart（[NVIDIA, Nsight Compute](../references.md)，[C]）——官方规格 2026-11-25 一手核实
```

### After

```
> 同一条 global load，为什么命中 L1 只要 40.7 个周期、一路 miss 到 HBM 却要 478.8 个周期？本章从这个问题出发，讲清缓存层级如何决定访存的延迟与有效带宽 | 前置：1.2（shared/L1 统一 256 KB 与 carveout）、1.4（延迟实测与 Little's law 并发）、2.1（HBM 带宽式 (1) 与 MC/通道结构） | 锚点：Hopper whitepaper Fig 6 / L2 prose（[NVIDIA, Hopper whitepaper](../references.md)，[C] 官方规格披露·一手权威）、CUDA Programming Guide memory / l2-cache-control 子页（[NVIDIA, CUDA Programming Guide](../references.md)，[C]）、Hopper 微基准（[Luo et al., 2024](../references.md)，arXiv:2402.13499，[B] 微基准实测）、Blackwell 微基准（[Jarmusch et al., 2025](../references.md)，arXiv:2507.10789，[B]）、Blackwell Technical Brief（[NVIDIA, Blackwell brief](../references.md)，[C]）、Blackwell Tuning Guide（[NVIDIA, Blackwell tuning guide](../references.md)，[C]）、Nsight Compute memory chart（[NVIDIA, Nsight Compute](../references.md)，[C]）——官方规格 2026-11-25 一手核实
```

差异：第 1 格从「本章交付……延迟账……缓存口径……有效带宽账……一致性模型……常量/纹理缓存路径」枚举墙（含黑话「账/口径」）改为一句设问 hook；第 2 格删去「下游 2.3/2.4/3.2/4.1/7.1/7.3」枚举（这些目标在章末边界句与各节就地注中仍各 ≥1 次）；第 3 格「[B] 实测口径」→「[B] 微基准实测」。锚点引用、arXiv ID、证据等级、核实日期一字未动。

---

## 2. §1 全节（设问提到节首 + 四块声明脚手架拆散）

### Before

## 1. 40.7 对 478.8 个周期：命中决定延迟

同一条 global load，L1 命中与 miss 到 HBM 的实测延迟差 11.8 倍（40.7 对 478.8 cycles，[Luo et al., 2024](../references.md)，arXiv:2402.13499，H800 微基准 Table IV，[B]）。硬件不区分「重要的数据」——每条访问的延迟由它命中哪一层决定。本章回答三个问题：平均延迟怎么从命中率算出来，上下界是什么？32 B 的 sector 粒度让散乱访存的有效带宽掉多少？L2 分区、persistence、一致性模型各管什么，边界在哪？

**本章口径**（章脊锁定）：主口径 **H100 SXM**（132 SM，L2 50 MB 两分区，每 SM shared/L1 统一 256 KB，recap 1.2）；GB200（L2 126 MB）作世代对比行，表外不再换。**实测口径声明**（沿 1.4）：精确 cycles（shared 29.0 / L1 40.7 / L2 263.0 / HBM 478.8）来自 H800 微基准 [B]，非 H100 官方规格——官方 Best Practices 只给定性「hundreds of clock cycles」（[NVIDIA, Best Practices](../references.md)，[C]）；周期 ↔ 时间换算取 TC-boost 1830 MHz（BF16 kernel 口径，沿 1.4）。单位口径：片上 KB = 1024 B（Programming Guide 逐字注）；L2 50 MB 沿 whitepaper 印法（MB 行不强行二进制换算）；显存 GB = $10^{9}$ B（2.1）。

符号声明： $h_1$ = L1 命中率； $h_2$ = L2 命中率（**条件于 L1 miss**）； $t_{\mathrm{L1}}$、 $t_{\mathrm{L2}}$、 $t_{\mathrm{HBM}}$ = 各层命中（或到达）的全程 load-to-use 延迟（cycles）； $s$ = 一条 warp load 触及的 distinct sector 数（1.4 的 $s_{\mathrm{warp}}$ 是其 coalesced 特例 = 4）； $\eta$ = 有用字节占比； $\mathrm{BW}$ = HBM 标称带宽（2.1 式 (1)）。

**边界声明**：本章交付缓存层级的机制与延迟/带宽账。编程模型侧内存模型（fence/atomic 语义）归 3.2；coalescing 判定规则与 stride 饱和归 4.1；常量/纹理容量与编程细节、register spill 归 2.3；层级带宽-延迟-容量全表与测量归 2.4；NVLink/P2P transport 归 7.1/7.3。代码 scope：机制片段级（§5 L2 persistence API 片段）。

### After

## 1. 命中哪一层，决定一条 load 等多久

先做一个思想实验：让 SM 发出一条 global load，读一个整数。如果它恰好已在 L1 里，40.7 个周期后数据就回到寄存器；如果一路 miss 到 HBM，要等 478.8 个周期。同一条指令，延迟差 11.8 倍（H800 微基准实测，[Luo et al., 2024](../references.md)，arXiv:2402.13499，Table IV，[B]）。

为什么差这么多？因为硬件不知道哪个数据「重要」。它只是按层级往下找：L1 找不到去 L2，L2 找不到去 HBM，每往下走一层，延迟就跳一档。所以一条 load 的平均延迟，取决于你有多大概率在每一层「找到它」——这就是命中率加权。

本章回答三个问题：平均延迟怎么从命中率算出来，上下界在哪？32 B 的 sector 粒度让散乱访存的有效带宽掉多少？L2 分区、persistence、一致性模型各管什么，边界在哪？

这些精确周期数（shared 29.0 / L1 40.7 / L2 263.0 / HBM 478.8）来自 H800 微基准 [B]，沿用 1.4 的实测设定，不是 H100 官方规格——官方 Best Practices 对 global 访存只给定性描述「hundreds of clock cycles」（[NVIDIA, Best Practices](../references.md)，[C]）。本章统一按 H100 SXM 计算；平台与单位见 §2，符号首次用到时定义。

差异（对照 spec §3.1 样本）：
- **设问/思想实验提到节首并展开成直觉**：原稿第一句是「实测延迟差 11.8 倍」的论断 + 口径声明；改稿以「先做一个思想实验：让 SM 发出一条 global load 读一个整数」开场，把 40.7 vs 478.8 走成可观察行为，再用「硬件不知道哪个数据重要，只按层级往下找，每下一层延迟跳一档」建心智模型，公式（§2 式 (1)）作为直觉收尾。
- **四块声明脚手架拆散**：原稿「本章口径（章脊锁定）」「实测口径声明（沿 1.4）」「符号声明」「边界声明」四个集中块全部拆掉——平台细节（132 SM / 256 KB / 50 MB）移到 §2 开场；单位约定（KB=1024 / MB 印法 / GB=10^9 B）移到 §2「说明」callout；1830 MHz 换算移到 §2 实例 intro；符号 h_1/h_2/t_*/s/eta/BW 移到 §2/§3 首次用到时就地定义；scope 边界收敛为 §7 末一句。§1 只留一段平实的数据来源说明（H800 微基准 [B] vs 官方定性 [C]）。
- **黑话退役**：章脊锁定 / 表外不再换 / recap 1.2 / 沿 1.4 / 口径 / 账 全部改正常表达。
- **数值/引用/证据等级零改动**：40.7、478.8、11.8、29.0、263.0、arXiv:2402.13499、[Luo et al., 2024]、[B]、[NVIDIA, Best Practices]、[C]、「hundreds of clock cycles」逐字保留。

---

## 3. `## 总结`（prose 综合先行，表降为查阅辅助）

### Before

## 总结

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 命中决定延迟：shared 29.0 / L1 40.7 / L2 263.0 / HBM 478.8 cycles（实测 [B]，全程 load-to-use 口径，非层间增量） | §2 延迟表 | §2、练习 1 |
| AMAT = 三类互斥命中概率 × 各层全程延迟的凸组合； $t_{\mathrm{L1}} \le t_{\mathrm{avg}} \le t_{\mathrm{HBM}}$，对 $h_1$、 $h_2$ 单调不增 | 式 (1)，命题 1 | §2、练习 1/3 |
| $h_1$ 0.5→0.9（ $h_2$ = 0.5）平均延迟 205.8→73.7 cycles（降 64%）；全 miss 478.8 = 1.4 最坏并发口径 | §2 实例表 | §2、练习 1 |
| 到达 HBM 的请求比例 = $(1-h_1)(1-h_2)$； $h_1$ = 0.8、 $h_2$ = 0.5 时仅 10% 到 HBM（带宽侧收益） | §2 带宽段 | §2 |
| L1/shared 统一 256 KB、carveout 最大档 shared 228 KB / L1 28 KB（recap 1.2）；line 128 B = 4 × sector 32 B | §3 + 1.2 §4 | §3 |
| 流量 = distinct sector × 32 B；coalesced η=1，全散乱 η=12.5% → 有效有用带宽 419 GB/s（3352/8） | 式 (2)(3)，命题 2 | §3、练习 2 |
| H100 L2 50 MB 两分区各 25 MB，partitioned crossbar localize 直连 GPC；跨分区延迟更高（精确值未披露） | §4 + Fig 6 | §4 |
| L2 camping：工作集 30 MB 集中单分区 → 至少 5 MB 挤出；GB200 L2 126 MB = 2.52× H100 | §4 实例 | §4、练习 4 |
| L2 persistence：set-aside + window + hitRatio；期望足迹 = num_bytes × hitRatio ≤ set-aside；40 MB window 需 hitRatio ≤ 0.625 | §5 实例 | §5、练习 4 |
| 一致性四层：L1 非一致 / L2 片内一致点 / 跨 GPU 非一致（7.3）/ Blackwell 双 die NV-HBI 封装内一致 | §6 | §6 |
| 常量路径 broadcast（uniform 1 次 vs 分歧最坏 32 次）；纹理/只读路径 ld.global.nc 不参与写一致性 | §7 | §7 |

### After

## 总结

本章的心智模型是一座存储金字塔：越往上越快、越小，越往下越慢、越大。硬件不知道哪个数据重要，只按层级往下找，一条 load 的延迟因此由命中哪一层决定。平均延迟是三类互斥命中概率对各层全程延迟的凸组合（式 (1)），介于最快与最慢层之间，随命中率提高单调下降；命中率也压低 HBM 流量——到达 HBM 的请求比例就是两级都 miss 的概率。

第二条主线是粒度与结构：缓存按 128 B 的 line 管理、按 32 B 的 sector 搬运，流量只按触及的 sector 数算，散乱访存因此把有效带宽压到标称值的 1/8。L2 两分区带来 locality 也带来 camping 风险；persistence 给热数据留位置，但只是驱逐优先级 hint，不是驻留保证。一致性分层——L1 之间非一致、L2 是片内一致点、跨 GPU 非一致，Blackwell 双 die 封装内例外；常量与纹理/只读是两条旁路。

归结到一点：kernel 优化的主线是让工作集尽量留在金字塔上层——tiling 搬进 shared、persisting 留在 L2、只读数据走旁路。下表汇总本章论断与公式数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 命中决定延迟：shared 29.0 / L1 40.7 / L2 263.0 / HBM 478.8 cycles（实测 [B]，全程 load-to-use，非层间增量） | §2 延迟表 | §2、练习 1 |
| AMAT = 三类互斥命中概率 × 各层全程延迟的凸组合； $t_{\mathrm{L1}} \le t_{\mathrm{avg}} \le t_{\mathrm{HBM}}$，对 $h_1$、 $h_2$ 单调不增 | 式 (1)，命题 1 | §2、练习 1/3 |
| $h_1$ 0.5→0.9（ $h_2$ = 0.5）平均延迟 205.8→73.7 cycles（降 64%）；全 miss 478.8 即 1.4 的最坏并发情形 | §2 实例表 | §2、练习 1 |
| 到达 HBM 的请求比例 = $(1-h_1)(1-h_2)$； $h_1$ = 0.8、 $h_2$ = 0.5 时仅 10% 到 HBM（带宽侧收益） | §2 带宽段 | §2 |
| L1/shared 统一 256 KB、carveout 最大档 shared 228 KB / L1 28 KB（1.2 已介绍）；line 128 B = 4 × sector 32 B | §3 + 1.2 §4 | §3 |
| 流量 = distinct sector × 32 B；coalesced η=1，全散乱 η=12.5% → 有效有用带宽 419 GB/s（3352/8） | 式 (2)(3)，命题 2 | §3、练习 2 |
| H100 L2 50 MB 两分区各 25 MB，partitioned crossbar localize 直连 GPC；跨分区延迟更高（精确值未披露） | §4 + Fig 6 | §4 |
| L2 camping：工作集 30 MB 集中单分区 → 至少 5 MB 挤出；GB200 L2 126 MB = 2.52× H100 | §4 实例 | §4、练习 4 |
| L2 persistence：set-aside + window + hitRatio；期望足迹 = num_bytes × hitRatio ≤ set-aside；40 MB window 需 hitRatio ≤ 0.625 | §5 实例 | §5、练习 4 |
| 一致性四层：L1 非一致 / L2 片内一致点 / 跨 GPU 非一致（7.3）/ Blackwell 双 die NV-HBI 封装内一致 | §6 | §6 |
| 常量路径 broadcast（uniform 1 次 vs 分歧最坏 32 次）；纹理/只读路径 ld.global.nc 不参与写一致性 | §7 | §7 |

差异：原稿总结是纯表格（11 行论断×公式×回指），读者得不到「这章到底建立了什么心智模型」的收束。改稿先用三段 prose 综合——① 存储金字塔心智模型 + 命中决定延迟 + AMAT 凸组合/界/单调性 + 命中率压低 HBM 流量；② 粒度与结构第二条主线（line/sector、有效带宽 1/8、L2 分区 locality/camping、persistence hint 非保证、一致性分层、两条旁路）；③ 归结到 kernel 优化主线（工作集往上层搬）。表格保留为查阅辅助，行内黑话清掉（「全程 load-to-use 口径」→「全程 load-to-use」、「recap 1.2」→「1.2 已介绍」、「1.4 最坏并发口径」→「1.4 的最坏并发情形」），全部公式/数值/回指零改动。

---

## 4. CJK 字数变化

| 项 | Before | After | 变化 |
| --- | --- | --- | --- |
| 正文 CJK 汉字数（剥围栏，含 metadata/练习/参考） | 3577 | 3932 | +355（+9.9%） |

目标 ±10%（spec §1 量级纪律）：+9.9% 落在区间内，R2 门无 CJK flag（骤降 >20% / 增长 >15% 才 flag）。增长来源＝prose 总结综合（原稿无）+ §1 思想实验直觉展开 + 各节设问开场；腾出的空间来自拆除四块声明脚手架、退役黑话（口径 30→0、账 20→0、recap 9→0）、降交叉引用饱和（「归 X」deflection 18→1）。净内容未加新主题，公式/数值/练习/参考全部保留。

---

## 5. 逐项守恒清单（对照 git HEAD，机械门 + 人工核）

| 锁项 | Before | After | 结论 |
| --- | --- | --- | --- |
| display `$$` 块数 | 3 | 3 | 守恒，内容逐字相同 |
| 公式编号序列 `\qquad (N)` | ['1', '2', '3'] | ['1', '2', '3'] | 守恒（顺序不变） |
| 行内 `$...$` 数 | 103 | 103 | 守恒，**multiset 逐字相同**（每个公式 span 原样保留，仅 relocated 到首次用到处） |
| 围栏块数 / 语言标记 | 3 / bare/bare/cuda | 3 / bare/bare/cuda | 守恒，三块内容逐一相同（场景图序号映射不动） |
| 节号结构（##/### 层级+编号+数量+顺序） | ## 1–7 + 总结/练习/参考 | 同 | 守恒；§2 号锚 `/^## 2\. /` 仍匹配（amat 图插入正常） |
| 非锚定标题文本 | spec 名词短语 | CS:APP 设问/描述式 | 解冻重写（§1/§3/§4/§5/§6/§7），节号留 |
| distinct 十进制 token 集合（数值事实+章号引用+arXiv+版本） | 48 | 48 | 零丢失、零新增 |
| `§N` / `式 (N)` 目标集合 | 10 | 10 | 零丢失、零新增（§1–§7、式 (1)(2)(3) 各 ≥1） |
| arXiv ID 集合 | 2402.13499 / 2507.10789 | 同 | 守恒 |
| `../references.md` 引用链接数 | 25 | 25 | 守恒（每条事实仍带原引用） |
| 证据等级 [C] | 21 | 21 | 守恒 |
| 证据等级 [B] | 13 | 12 | distinct [B] 仍 ≥1（12 次）；减 1 系旧 metadata 定位格枚举里的重复 [B] 标注随 hook 收敛去重（spec §5.1 允许），AMAT 实测 [B] 出处在 §1/§2/参考完整保留 |
| metadata 三格结构 | 3 格 / 前置： / 锚点 | 同 | 守恒（单行、恰好 3 个竖线、前缀 intact、公式内无裸竖线） |
| H1「编号 中文（English）」 | # 2.2 缓存层级（Cache Hierarchy） | 同 | 守恒 |

### 数值事实语境抽查（distinct 值仍在正确语境）

- 40.7 = L1 命中延迟、478.8 = HBM（L2 miss）全程延迟、263.0 = L2 命中、29.0 = shared：§1 数据来源段 + §2 延迟表 + 总结表 + 参考 Luo 条目，语境一致。
- 3352 GB/s = HBM 标称带宽（2.1 式 (1)）、419 GB/s = 全散乱有效有用带宽（3352×0.125）：§2 表 + §3 两模式对照，语境一致。
- 126 MB = GB200 L2、2.52× = 126/50、50 MB = H100 L2 两分区各 25 MB：§2 平台句 + §4 世代增量 + 总结 + 练习 4，语境一致。
- 0.625 = 25/40（40 MB window 的 hitRatio 上限）、10 MB = 20×0.5（期望 persisting 足迹）：§5 实例 + 练习 4，语境一致。
- 11.8 倍 = 478.8/40.7、64% = (205.8−73.7)/205.8、12.5% = 128/1024、1/8 = 0.125：§1/§2/§3，语境一致。
- 205.8/106.7/73.7/478.8/40.7 cycles 与 112.5/58.3/40.3/261.6/22.2 ns 实例表：逐字保留。
- 370.9/−330.2/4.49（练习 3/1 校验值）、1.04（V1.04）、1.83 GHz/1830 MHz、1.1/1.2/1.4/2.1/2.3/2.4/3.2/4.1/4.3/7.1/7.3 章号引用：均 ≥1 次，语境不变。

### 风格落地（spec §3 清单 / §10 反目标）

- 黑话退役：口径 30→0、账 20→0、recap 9→0、章脊锁定 1→0、表外不再换 1→0、沿→沿用（「沿金字塔」为正常动词，非黑话）。
- 脚手架拆散：四块开场声明 → 就地交代 + 章末一句边界；符号集中声明 → 首次用到时定义（公式后符号表保留为查阅工具）。
- 交叉引用降饱和：「归 X」deflection 18→1（正文 18→0）；章号引用 60→49；正文 ref 密度 2.4→2.2 /100 CJK；前置就地补一句（「1.2 已介绍」「1.4 的 s_warp 是 coalesced 特例」）。
- 总结 prose 综合先行（见 §3 对照），表降为辅助。
- 工程陷阱 callout 化：§2「说明」（单位）/「注意」（load-to-use 全程非增量）、§3「坑」（流量按 line/跨度算）、§5「注意」（hint 非驻留保证）、§6「坑」（自旋读 flag 命中 L1 旧值）。
- 语气：教材作者写给聪明的学习者，设问/思想实验/「你」/具体数值走读；短句一段一意；无 AI 味禁令词（lint 通过）。

**反目标自检**：改稿不再是 spec 腔——开场是思想实验而非元数据墙+声明块，黑话已退役，脚手架已拆，xref 不再逐句饱和，总结有 prose 综合。机械门全过之外，行文符合 CS:APP / 阿里云文档靶子。
