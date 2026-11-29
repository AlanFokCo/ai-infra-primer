# 8.3 容量规划与成本（Capacity Planning and Cost）

> 两个租户的峰值需求各是 100 和 80 张卡，fleet 要备 180 还是 160？自建集群每 GPU-hour 的全成本是多少，利用率低到多少时不如直接租？本章回答四个问题：多作业峰值叠加与统计复用差多少（方差合并账 + 节点量子化）；集群 TCO 怎么拆成五项、怎么折成有效时价并接回 inference 9.1 的 USD/M；配额总和能不能超过物理容量、超了谁排队（双约束 + 排队账）；固定成本下单位成本为什么反比于利用率，采购窗口怎么由增长率与 lead time 反解 | 前置：8.2（goodput 分解、备机池与 $R_{\mathrm{eff}}$）、2.2（cohort 守恒与借用）、2.4（DRF 主导份额）、6.3（限流配额与成本归属）、7.1/7.3（reclaim 与利用率）；recap inference 9.1（单负载 sizing 与 USD/M 式 (12)）、inference 1.3（ $W_q$ 排队账）、gpu 11.1 §8（电力 TCO 式 (4)）；下游 10.2（参考架构资源/成本账）| 锚点：Kueue 官方 docs（[Kueue, docs](../references.md)，[C] 官方规格披露·一手权威）、Koordinator 官方 docs（[Koordinator, docs](../references.md)，[C]）、NVIDIA DCGM docs（[NVIDIA, DCGM](../references.md)，[C]）；recap 锚点 inference 9.1 / gpu 11.1 为纯文字指引——平台版本与数值 2026-11-29 一手核实

## 1. 问题与章脊口径

租户 A 的峰值需求 100 张卡、租户 B 的峰值 80 张，fleet 是不是必须备 180 张？不是——只要两者的峰值不同时到，160 张就够，省 11.1%。但这个「省」有三个前提：需求独立、分位选择一致、向上取整的量子化不吃掉红利。本章把三个前提逐个算清，再把省下的卡折成美元。

**recap（inference 9.1，指引不重推）**：单负载的容量与成本账已交付，本章只消费其结果。三 $\rho$ 上界取最小定 $\rho_P=0.72$（attainment 0.722 < 均值余量 0.877 < Kingman 0.891，percentile 约束是硬闸）；章脊负载 $\lambda=100$ req/s 两段混合得 $n_P=4$ 、 $n_D=45$ 、 $n_{\mathrm{GPU}}=49$ ；per-GPU goodput $\mathcal{G}=\lambda/(n_P+n_D)=2.04$ req/s/GPU（attainment 约束下的操作点，**不是裸吞吐**）；成本通式 USD/M tokens $=(u_P n_P+u_D n_D)/(\dot{T}/10^6)$（9.1 式 (12)），教学时价 $u_P=u_D=2$ USD/GPU-hour，全 token 口径 0.0578 USD/M、仅输出口径 0.443 USD/M（差 7.67 倍）。**9.1 的成本只计 GPU 租金，存储/网络/运维另项不计**——这正是本章要补的缺口。排队账 $W_{\mathrm{soj}}=1/(\mu-\lambda)$ 、 $W_q=\rho/(\mu-\lambda)$ （inference 1.3 式 (8)(9)）同样只 recap 代入，不重推 M/M/1。

**本章口径**（R2-2 章脊锁定）：fleet 取 **24 节点 × 8 GPU = 192 GPU**（ $C_{\mathrm{cap}}=192$ 、 $n_{\mathrm{node}}=24$ ），DGX H100 形态（recap gpu 11.1：整机铭牌 10.2 kW、8 GPU/节点）。其中**在线可分配 176 GPU（22 节点）**、**备机 16 GPU（2 节点）**（备机账 recap 8.2 §7，本章不重推）。两个在线租户的 GPU 需求（教学假设，非披露值）：

| 租户 | 负载类型 | 平均需求 $D_i$ （GPU） | 标准差 $\sigma_i$ （GPU） | 峰值口径 $D_i+2\sigma_i$ |
| --- | --- | --- | --- | --- |
| A | 在线推理（chatbot 主导） | 60 | 20 | 100 |
| B | 在线推理（agent 主导） | 50 | 15 | 80 |
| 合计 | — | 110 | 独立时 25 | 峰值叠加 180 / 统计复用 160 |

```text
fleet 容量-成本全链（章脊 C_cap = 192 GPU = 24 节点 × 8）

  租户需求 D_i, sigma_i（A 60/20，B 50/15）
        |
        v
  [§2] 聚合：sigma_tot = sqrt(sum sigma^2 + 2 sum r_ij sigma_i sigma_j)
        |        独立 -> 25；r=1 -> 35（红利归零）
        +--> 峰值叠加 180 GPU（naive）
        +--> 统计复用 160 GPU（省 20 = 11.1%）
        |
        v  向上取整到节点 + headroom + 备机
  [§2] C_online = 176（22 节点）  +  备机 16（2 节点）  =  C_cap 192（24 节点）
        |                              ^
        |                              └── recap 8.2 §7：Lambda=0.1/h, T_repair=4h
        |                                  E[n_occ]=0.4，P(>2)=0.79%
        v
  [§4] quota 双约束：sum a_i <= min(sum q_quota, C_online)
        |        q_A=100 + q_B=80 = 180 > 176 -> 物理绑定，超卖 4 GPU
        |        撞穿概率：独立 0.41% / 完全相关 2.97%
        v
  [§3] TCO 五项 -> c_TCO = 13564.5 USD/年/GPU -> u_eff = 1.5485 USD/GPU-h
        |        fleet 年 2.60 M USD，c_fix = 297.30 USD/h
        v
  [§5] 分摊：配额保底（A 单价 2.5234）vs 用量计费（同 2.4775）
        |
        v
  [§6] USD/M = c_fix / (u_GPU · Tdot_cap) ∝ 1/u_GPU
        |        满载 0.04881 vs 租金 0.0578
        +--> break-even u_GPU：纯 GPU 0.7742 / fleet 含 overhead 0.8446
        +--> 采购窗口 k_hit − t_lead = 3.224 − 3 = 0.224 月 ≈ 6.7 天
```

平台版本：K8S v1.37 / Kueue v0.20.8 / Koordinator v1.8.0，2026-11-29 核实。**教学假设显式标注**：需求分布（正态近似）、分位倍数 $z=2$ 、TCO 五项单价（购置 250000 USD/节点、折旧 4 年、网络存储 2000、运维 1500、机房 800 USD/年/GPU）、电价 0.1 USD/kWh、PUE 1.3、租金 2 USD/GPU-hour、需求月增长率 3%、采购 lead time 3 个月——全部为教学口径，非市场报价或官方披露。凡实测数字（电力 11616 USD/节点/年、利用率 23%→60% 等企业披露）一律引来源并标口径。

符号约定（cluster spec §4.3，**混场章声明**）：

- $G$ = goodput 时间占比（recap 8.2）； $\mathcal{G}$ = **per-GPU goodput（req/s/GPU，attainment 约束下）**，recap inference 9.1 §3。**两者同章出现，禁混**： $G$ 无量纲、 $\mathcal{G}$ 单位 req/s/GPU。training $G$ = GRPO 组大小，本章不涉及。
- $u_{\mathrm{GPU}}$ = GPU 利用率（**禁裸 $u$**）； $u_P/u_D$ = GPU 时价 USD/GPU-hour（保留 inference 9.1 记号）； $u_{\mathrm{eff}}$ = **自建全成本有效时价**（本章新增）； $u_{\mathrm{quota}}$ = inference 8.5 的 quota 利用率（recap 时写此下标， $u_{\max}=0.8$ ）。四者不同义，章首钉死。
- $C_{\mathrm{cap}}$ = 集群总容量、 $C_{\mathrm{online}}$ = 在线可分配容量（**禁裸 $C$**——inference 9.1 $C$ = 并发；**跨章双语义注**：7.1/7.3 混部章的 $C_{\mathrm{cap}}$ = 在线 request 容量，与本章义不同，跨章不可互代）。
- $q_{\mathrm{quota},i}$ = 队列/租户 $i$ 的 nominalQuota（**配额禁裸 $q$**—— $q$ = inference TTFT 排队分量预算）； $a_i$ = 已准入用量。
- $\rho$ = **排队利用率**（recap inference 1.3/9.1 语义）； $\lambda$ = 到达率、 $\mu$ = 服务率、 $W_q$ = 纯排队等待。**$\rho$ 禁用于收敛比（gpu 10.1 语义）或相关系数**——本章相关系数写 $r_{\mathrm{corr}}$ 。
- $D_i$ = 租户 $i$ 的平均 GPU 需求、 $\sigma_i$ = 需求标准差、 $z$ = 峰值分位倍数、 $r_{\mathrm{corr}}$ = 需求相关系数（本章局部）。
- $\dot{T}$ = token 计数速率（M tokens/h，沿 inference 9.1 式 (12) 记号，**非序列长 $T$**）； $c_{\mathrm{fix}}$ = fleet 固定成本（USD/h）。
- $P_{\mathrm{IT}}/\mathrm{PUE}/h_{\mathrm{year}}/c_{\mathrm{elec}}/C_{\mathrm{elec}}$ = IT 功率/电源使用效率/年小时数/电价/年电费（recap gpu 11.1 式 (4)，不重推）； $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ = fleet GPU/节点数（ $n$ 专归 rank）； $\Lambda/T_{\mathrm{repair}}/n_{\mathrm{spare}}/R_{\mathrm{eff}}$ = drainage 率/修复时间/备机数/有效恢复成本（recap 8.2 §7）。货币一律 USD；GB 按 $10^{9}$ B。

**recap 边界声明**：单负载 sizing（三 $\rho$ 上界、 $n_P/n_D$ 两闸、存储四约束）与 USD/M 通式归 inference 9.1；电力 TCO 式 (4) 与三形态功率归 gpu 11.1 §4/§8；cohort 守恒与借用上限归 2.2；DRF 五性质归 2.4；token 限流与过载排队命题归 6.3；reclaim 资源账与利用率提升一手数字归 7.1/7.3；备机期望占用与 goodput 分解归 8.2。**本章不重推**。增量 = fleet 容量聚合（方差合并 + 量子化）+ TCO 五项分解与有效时价 + quota 双约束与超卖风险 + 成本分摊口径 + 利用率-成本反比律与采购窗口。

## 2. fleet 容量聚合：峰值叠加 vs 统计复用

180 和 160 差在哪？差在「两个租户的峰值是否同时到」。本节先给聚合命题，再算相关性怎么吃掉红利，最后算节点量子化怎么再吃一口。

**路线**（四步）：先把「峰值」定义成分位数而非最大值；再推独立需求的方差合并式，得统计复用容量；然后把相关系数引入，看红利怎么随 $r_{\mathrm{corr}}$ 消失；最后向上取整到节点边界，算量子化代价。关键一步是第二步——**标准差按平方和开根号合并，不是直接相加**，这是全部红利的来源。

**定义**（峰值容量口径）：所谓峰值容量，是指**以分位倍数 $z$ 覆盖需求分布的容量** $D+z\sigma$ ，不是历史最大值。正例： $z=2$ 在正态近似下覆盖约 97.7% 的时间（单侧）。边界反例：取历史最大值作峰值容量会被单次异常尖峰永久抬高配置，且无法回答「覆盖率多少」——分位口径才可判定。本章 $z=2$ 是教学选择，生产须按 SLO 目标反解（与 inference 9.1 的 attainment 上界同思路，口径不同：那是排队延迟分位，这是容量需求分位）。

**命题 1**（统计复用容量上界）：设 $m$ 个租户的需求为随机变量，均值 $D_i$ 、标准差 $\sigma_i$ ，两两相关系数 $r_{ij}$ 。则 fleet 需求的标准差为

$$
\sigma_{\mathrm{tot}}=\sqrt{\sum_{i=1}^{m}\sigma_i^{2}+2\sum_{i\lt j}r_{ij}\thinspace\sigma_i\thinspace\sigma_j} \qquad (1)
$$

且峰值容量 $D_{\mathrm{tot}}+z\sigma_{\mathrm{tot}}$ （ $D_{\mathrm{tot}}=\sum_i D_i$ ）在 $r_{ij}\le 1$ 时不超过逐租户峰值之和 $\sum_i(D_i+z\sigma_i)$ ，等号当且仅当所有 $r_{ij}=1$ （完全正相关）。**证明**（路线：方差双线性展开 → 三角不等式 → 等号条件，三步）。其一，和的方差等于各方差加两两协方差之和，协方差 $=r_{ij}\sigma_i\sigma_j$ ，即式 (1)。其二， $r_{ij}\le 1$ 时 $\sigma_{\mathrm{tot}}^2\le\sum\sigma_i^2+2\sum_{i\lt j}\sigma_i\sigma_j=(\sum_i\sigma_i)^2$ ，开方得 $\sigma_{\mathrm{tot}}\le\sum_i\sigma_i$ ；两边同乘 $z$ 加 $D_{\mathrm{tot}}$ 即得上界。其三，等号成立当且仅当所有 $r_{ij}=1$ ，此时 $\sigma_{\mathrm{tot}}=\sum\sigma_i$ ，统计复用红利为零。证毕。∎

代入章脊两租户（独立）： $\sigma_{\mathrm{tot}}=\sqrt{20^{2}+15^{2}}=\sqrt{625}=25$ ，比直接相加的 $20+15=35$ 小 10——**这 10 就是红利的来源**，乘 $z=2$ 折成 20 GPU。

**红利闭式**（独立情形 $r_{ij}=0$ ）：

$$
\Delta_{\mathrm{mux}} = z\Big(\sum_{i=1}^{m}\sigma_i-\sqrt{\sum_{i=1}^{m}\sigma_i^{2}}\Big) \qquad (2)
$$

代入章脊（ $z=2$ 、 $\sigma_A=20$ 、 $\sigma_B=15$ ）： $\sigma_{\mathrm{tot}}=\sqrt{400+225}=\sqrt{625}=25$ ，峰值 $110+2\times 25=160$ GPU；逐租户峰值叠加 $100+80=180$ GPU；红利 $2\times(35-25)=20$ GPU，**省 11.1%**。三租户扩展（加 C： $D_C=30$ 、 $\sigma_C=10$ ）： $\sigma_{\mathrm{tot}}=\sqrt{725}=26.93$ ，峰值 193.85 vs 叠加 230，省 15.7%——**租户越多、方差越分散，红利越大**（ $\sqrt{\sum\sigma^2}$ 相对 $\sum\sigma$ 越小）。

**相关性吃掉红利**（式 (1) 的直接代入，两租户）：

| $r_{\mathrm{corr}}$ | $\sigma_{\mathrm{tot}}$ | 峰值容量（GPU） | 红利（GPU） | 红利占叠加峰值 |
| --- | --- | --- | --- | --- |
| 0（独立） | 25.00 | 160.00 | 20.00 | 11.11% |
| 0.3 | 28.37 | 166.75 | 13.25 | 7.36% |
| 0.5 | 30.41 | 170.83 | 9.17 | 5.10% |
| 0.8 | 33.24 | 176.48 | 3.52 | 1.95% |
| 1.0（完全相关） | 35.00 | 180.00 | 0.00 | 0% |

**读数**：红利对相关性极敏感—— $r_{\mathrm{corr}}$ 从 0 升到 0.5 就吃掉一半以上。**什么会让在线租户相关？** 共同的昼夜节律（同一时区的用户高峰）、共同的营销事件、共享的上游入口（同一网关的流量突发）。所以统计复用不是免费的假设，须用实测需求序列估 $r_{\mathrm{corr}}$ 再代入式 (1)。反例：两个租户分别是「白天在线推理」与「夜间离线训练」，需求负相关（ $r_{\mathrm{corr}}\lt 0$ ），红利比独立情形更大——这正是 7.3 潮汐调度的容量账来源（recap，不重推）。

> **坑**：把统计复用红利当无条件成立。触发条件：直接用 $\sqrt{\sum\sigma^2}$ 合并而不估相关系数；现象：昼夜同峰的两个在线租户被按独立规划，实际峰值撞穿容量，触发抢占或 SLO 违约；规避：先估 $r_{\mathrm{corr}}$ （实测需求序列的相关系数），再按式 (1) 算 $\sigma_{\mathrm{tot}}$ ；完全相关时红利为零，须按峰值叠加配。另注：正态近似对重尾需求（agent 长上下文突发）偏乐观， $z=2$ 的实际覆盖率低于 97.7%，须用实测分位数替代。

**节点量子化再吃一口**（recap inference 9.1 §5 的量子化代价，增量在 fleet 层）。GPU 按节点交付（8 卡/节点），gang 作业按通信域交付，容量须向上取整：

| 规划口径 | 在线峰值需求 | 在线节点（ $\lceil\cdot/8\rceil$） | + headroom 2 节点 + 备机 2 节点 | fleet 总 GPU |
| --- | --- | --- | --- | --- |
| 统计复用 | 160 | 20（160 GPU） | 24 节点 | **192** |
| 峰值叠加 | 180 | 23（184 GPU） | 27 节点 | 216 |

量子化后省 3 节点 = 24 GPU（11.1%）。本例里 160 恰是 8 的倍数、180 不是（抬到 184），所以量子化反而放大了红利。**但这不是普遍规律**：若统计复用峰值是 161 GPU，须取整到 21 节点（168 GPU），叠加口径仍 23 节点（184），只省 16 GPU（8.70%）——量子化吃掉 4 GPU 红利。读数：**连续口径的红利是上界，落地红利须过取整**；通信域量子化（如 EP64 最小 decode 域，inference 9.1 §5 recap）比节点量子化更粗，吃得更多。

**headroom 三层**（recap 8.2 §7 分类，本章给容量数）：备机 2 节点（16 GPU）承接故障替换；headroom 2 节点（16 GPU）承接需求增长与弹性突发；在线峰值 160 GPU。三者相加 192 = $C_{\mathrm{cap}}$ 。备机数的依据（recap 8.2 式 (12)，不重推）：本 fleet 教学 $\Lambda=0.1$ 节点/h、 $T_{\mathrm{repair}}=4$ h，期望占用 $E[n_{\mathrm{occ}}]=0.4$ 节点，泊松尾 $\Pr(n_{\mathrm{occ}}\gt 2)=0.79\text{％}$ ——备 2 节点把缺口概率压到 1% 以下。**口径注**： $\Lambda$ 随 fleet 节点数扩（8.2 章脊 2048 节点取 $\Lambda=1$ 节点/h，本章 24 节点取 0.1），两章的 $\Lambda$ 不可互相代入； $T_{\mathrm{repair}}$ 是节点修复工艺时间，与 fleet 规模无关，故两章同取 4 h。**备机不是「利用率浪费」**：它买的是 $R_{\mathrm{eff}}$ 不暴涨（8.2 §7 表：备机不足时 $G$ 掉 2.6 pp），8.2 已算过这笔投资回报比 13.4。

## 3. TCO 集群分解：从五项成本到有效时价

inference 9.1 算出 0.0578 USD/M tokens，但那只计 GPU 租金。自建集群的真实成本还要加折旧、电力、网络存储、运维、机房——这五项加起来是多少，怎么折回 USD/M？

**路线**（四步）：先 recap gpu 11.1 的电力账（不重推）；再把 TCO 拆成五项并折成每 GPU 年成本；然后除以年小时数得有效时价 $u_{\mathrm{eff}}$ ；最后把 $u_{\mathrm{eff}}$ 代回 9.1 式 (12) 得全成本 USD/M，并声明与租金口径的差。关键一步是第三步——**固定成本除以「实际有效产出」而不是「装机容量」**，这一步把利用率引入成本账（§6 展开）。

**电力 recap**（gpu 11.1 式 (4)，不重推）： $C_{\mathrm{elec}}=P_{\mathrm{IT}}\cdot\mathrm{PUE}\cdot h_{\mathrm{year}}\cdot c_{\mathrm{elec}}$ 。代入 DGX H100 教学口径（ $P_{\mathrm{IT}}=10.2$ kW 铭牌 max、 $\mathrm{PUE}=1.3$ 风冷、 $h_{\mathrm{year}}=8760$ h、 $c_{\mathrm{elec}}=0.1$ USD/kWh）：年电费 11616 USD/节点、**1452 USD/GPU**（gpu 11.1 §8 表值）。口径注：铭牌 max 是供电设计上界，实际平均功率低于此（gpu 11.1 已声明）；本章沿用上界口径，故电费是保守估计。

**TCO 五项分解**（每 GPU 每年，教学假设显式标注）：

$$
c_{\mathrm{TCO}} = \underbrace{\frac{P_{\mathrm{node}}}{Y_{\mathrm{dep}}\cdot 8}}_{\text{硬件折旧}} + \underbrace{\frac{C_{\mathrm{elec}}}{8}}_{\text{电力}} + \underbrace{c_{\mathrm{net}}}_{\text{网络+存储}} + \underbrace{c_{\mathrm{ops}}}_{\text{运维}} + \underbrace{c_{\mathrm{fac}}}_{\text{机房设施}} \qquad (3)
$$

**符号**： $P_{\mathrm{node}}$ = 整机购置价（USD/节点，教学 250000）； $Y_{\mathrm{dep}}$ = 折旧年限（教学 4 年，直线法无残值）； 8 = 每节点 GPU 数； $c_{\mathrm{net}}/c_{\mathrm{ops}}/c_{\mathrm{fac}}$ = 网络存储/运维人力/机房设施分摊（教学 2000/1500/800 USD/年/GPU）。代入：

| 项 | USD/年/GPU | 占比 | 口径 |
| --- | --- | --- | --- |
| 硬件折旧 | 7812.5 | 57.60% | 250000 ÷ 4 ÷ 8，教学购置价与年限 |
| 电力 | 1452 | 10.70% | recap gpu 11.1 §8（11616 ÷ 8） |
| 网络 + 存储 | 2000 | 14.74% | 教学分摊（fabric/NIC/并行文件系统） |
| 运维人力 | 1500 | 11.06% | 教学分摊（SRE/平台工程） |
| 机房设施 | 800 | 5.90% | 教学分摊（机架/配电/土建，PUE 已含制冷运行电费故不重复） |
| **合计 $c_{\mathrm{TCO}}$** | **13564.5** | 100% | 五项相加 |

**读数**：折旧占 57.6%，是绝对大头；电力只占 10.7%——与 gpu 11.1「电力约为租金十分之一量级」的结论一致。**降 TCO 的主杠杆是延长折旧年限或提高利用率，不是省电费**（§6 定量）。

**有效时价**。把年成本折成小时：

$$
u_{\mathrm{eff}}=\frac{c_{\mathrm{TCO}}}{h_{\mathrm{year}}}=\frac{13564.5}{8760}=1.5485 \thinspace \text{USD/GPU-hour} \qquad (4)
$$

fleet 年 TCO $=192\times 13564.5=2604384$ USD ≈ **2.60 M USD/年**；fleet 小时固定成本 $c_{\mathrm{fix}}=192\times u_{\mathrm{eff}}=297.30$ USD/h。**舍入注**：以下计算均用精确值 $u_{\mathrm{eff}}=13564.5/8760$ （≈1.548459），式 (4) 的 1.5485 是显示舍入——按显示值直乘得 192×1.5485=297.312、176×1.5485=272.536，与精确值差 0.008/0.007 属显示舍入非计算错，下同。**口径注**： $u_{\mathrm{eff}}$ 是「装机即付费」的固定成本时价，与 inference 9.1 的租金 $u_P/u_D=2$ USD/GPU-hour（教学假设，用多少付多少）口径不同——前者不随利用率变，后者随用量变。这个差是 §6 break-even 的全部来源。

**接回 USD/M（9.1 式 (12) 的 fleet 增量）**。recap 通式 USD/M $=(u_P n_P+u_D n_D)/(\dot{T}/10^6)$ 只计租金；fleet 全成本口径把分子换成 $c_{\mathrm{fix}}$ （含备机与 headroom 的全部装机），分母换成**实际** token 产率。先算容量产率（recap 9.1 的 $\mathcal{G}=2.04$ req/s/GPU 与每请求 4710.4 token 全 token 口径）：

$$
\dot{T}_{\mathrm{cap}} = C_{\mathrm{online}}\cdot\mathcal{G}\cdot 4710.4 \cdot 3600/10^{6} = 176\times 2.0408\times 4710.4\times 3600/10^{6} \approx 6090.8 \thinspace \text{M tokens/h} \qquad (5)
$$

代入得满载（ $u_{\mathrm{GPU}}=1$ ）全成本 USD/M $=297.30/6090.8=0.04881$ ，对照租金口径 0.0578（9.1 值，精确 0.057792），**自建满载便宜 15.5%**。但满载是上界——实际利用率低于 1 时分子不变、分母缩小，单位成本上升（§6 的反比律）。

> **口径注**（三条不可混）：其一，**收入不是成本**——inference 9.1 §7 已钉 DeepInfer 的 38 USD/GPU-hour 是 overall revenue（off-peak），本章 $u_{\mathrm{eff}}$ 与租金 2 都是成本口径，三者禁互相代入。其二，**token 计数口径**——本章沿 9.1 的全 token（输入+输出，含命中）口径；换成仅输出口径分母缩 7.67 倍，USD/M 同比例涨，跨系统比价前必须先对齐。其三，**fleet 分摊 vs 单服务核算**——式 (5) 把备机与 headroom 的成本也摊进在线 token，是 fleet 口径；若只核算在线池自身（176 GPU × $u_{\mathrm{eff}}$ = 272.53 USD/h，精确值口径），满载 USD/M 为 0.04474。两个数差一个 $192/176=1.0909$ 的 overhead 因子，引用须带口径。

## 4. quota 规划：双约束、超卖与排队

配额总和能不能超过物理容量？能——但超卖的部分不是容量，是**风险**。本节把 quota 守恒与物理容量并排成双约束，再算超卖撞穿的概率与撞穿后谁排队。

**recap（2.2 命题 1，指引不重推）**：cohort 守恒 $\sum_i a_i\le\sum_i q_{\mathrm{quota},i}$ （借用零和，不创造容量）；每队上限 $a_i\le q_{\mathrm{quota},i}+b_i$ （ $b_i$ = borrowingLimit）；lendingLimit 卡借出端、借出方 nominal 靠准入排序 + reclaim 保障。**平台增量**：2.2 的守恒是**配额账**，它不管物理上有没有那么多卡。fleet 层须再加一条物理约束：

$$
\sum_i a_i \le \min\Big(\sum_i q_{\mathrm{quota},i},\thinspace C_{\mathrm{online}}\Big) \qquad (6)
$$

**命题 2**（双约束取紧）：准入量同时受配额守恒与物理容量约束，故式 (6) 成立；当 $\sum q_{\mathrm{quota}} \gt C_{\mathrm{online}}$ 时**物理约束绑定**，配额超卖部分只是「允许排队/借用的额度」，不是可交付容量。**证明**（一步）：两个约束都是准入的必要条件（2.2 命题 1 给配额侧，调度器无法把 Pod 绑到不存在的节点给物理侧），故取交即取 min。证毕。∎

代入章脊： $q_{\mathrm{quota},A}=100$ 、 $q_{\mathrm{quota},B}=80$ ， $\sum q_{\mathrm{quota}}=180 \gt C_{\mathrm{online}}=176$ 。**超卖 4 GPU（2.27%）**，物理约束绑定。超卖是否安全取决于需求撞穿 176 的概率：独立正态近似下 $D_{\mathrm{tot}}=110$ 、 $\sigma_{\mathrm{tot}}=25$ ， $z=(176-110)/25=2.64$ ， $\Pr(\text{需求}\gt 176)=0.41\text{％}$ ；完全相关时 $\sigma_{\mathrm{tot}}=35$ 、 $z=1.886$ ，概率升到 **2.97%**（7.2 倍）。**读数**：超卖 2.27% 的额度，独立时撞穿概率 0.41%、相关时 2.97%——超卖安全性由相关性决定，不由超卖比例单独决定。

**撞穿后谁排队**（recap 6.3，不重推）。物理约束绑定时，新作业进 pending；gang 的 all-or-nothing（2.1 recap）意味着**凑不齐整组就不启动**，所以批侧排队不是「部分服务」而是「全等或全拒」。持续过载下流体积压线性发散（6.3 命题 3 recap： $d \gt r$ 时 $B(t)=(d-r)t$ ，无稳态），故超卖撞穿若持续，必须靠抢占或拒绝消解，不能靠排队消化。

**离线租户的两条路**（设租户 C 跑训练作业，gang 64 GPU、每作业 4 h、到达 0.5 作业/h）：

| 路径 | 机制 | 容量账 | 代价 |
| --- | --- | --- | --- |
| 给 nominal quota $q_{\mathrm{quota},C}=64$ | 2.2 配额准入 | 需求 $0.5\times 64\times 4=128$ GPU 等效 $\gt 64$ quota，**持续过载** | 拒绝分数 $1-64/128=50\text{％}$ （6.3 式 (4) recap）；积压 64 GPU/h 线性涨 |
| 跑 reclaim 资源（无 nominal） | 7.1 reclaim = request − usage（recap，不重推） | 可用谷 $=176-$ 在线实际用量，均值 66 GPU； $\Pr(\text{谷}\lt 64)=\Pr(\text{在线}\gt 112)=46.8\text{％}$ | 近半时间放不下 64-gang；在线一涨即被抢占，训练须 checkpoint 兜底（3.3） |

**排队账代入**（recap inference 1.3 式 (9)，不重推 M/M/1）。**假设声明**：以下用 M/M/1 基线，须**作业到达为独立 Poisson 过程、服务时间独立指数**——批训练提交若成簇（同一团队一次投多个作业）则到达非独立， $W_q$ 须换 Kingman 方差修正（inference 1.3 式 (10)，本章不重推）。把 64-GPU quota 当一个服务台，另取教学到达率 $\lambda=0.2$ /h（独立 Poisson 假设下的独立取值，非前表 0.5 /h 的 thinning）、服务率 $\mu=1/4=0.25$ /h： $\rho=\lambda/\mu=0.8$ ， $W_q=\rho/(\mu-\lambda)=0.8/0.05=16$ h， $W_{\mathrm{soj}}=1/0.05=20$ h。**读数**：批训练能接受 16 h 排队（作业本身跑 4 h，排队是运行时间的 4 倍），在线推理不能（**排队延迟预算 $q=0.2$ s**，inference 9.1 口径：TTFT SLO 是 0.5 s，扣除 prefill 计算与 KV 取回/传输暴露份额 0.3 s 后留给排队的只有 0.2 s——**禁把 0.2 s 当 TTFT SLO**）。**同一套排队公式，两类负载的可接受 $\rho$ 与等待差 5 个数量级**——这是 quota 规划必须按负载类型分池的数学理由，不是管理偏好。若 $\lambda$ 升到 0.4 /h， $\rho=1.6\gt 1$ ，系统无稳态（6.3 命题 3），排队时间发散，须扩 quota 或拒载。

> **提点**：quota 规划的三角是「容量 $C_{\mathrm{online}}$ — 配额 $\sum q_{\mathrm{quota}}$ — 可接受等待」。给定前两个，第三个由排队账定；给定可接受等待与负载，反解所需容量就是 inference 9.1 的 sizing。fleet 层的增量只是把单负载换成多负载聚合（§2），排队数学本身不变。

## 5. 成本分摊：配额保底 vs 用量计费

固定成本 297.30 USD/h 该按什么分给租户？按配额（你占了多少额度）还是按用量（你实际用了多少卡）？两种口径给出不同的单价，也给出不同的激励。

**路线**（三步）：先写两种分摊规则；再代入章脊算每租户的账单与「每实际使用 GPU-hour 的单价」；最后比较激励方向。关键一步是**单价的分母用实际用量而非配额**——这才暴露囤积配额的成本。

在线池固定成本 $c_{\mathrm{fix,online}}=176\times u_{\mathrm{eff}}=272.53$ USD/h（精确值口径，舍入注见 §3；备机与 headroom 另计，口径注见 §3）。设平均用量 $a_A=60$ 、 $a_B=50$ （即 $D_A/D_B$ ）：

$$
\text{配额保底：} c_i = c_{\mathrm{fix,online}}\cdot\frac{q_{\mathrm{quota},i}}{\sum_j q_{\mathrm{quota},j}} \qquad \text{用量计费：} c_i = c_{\mathrm{fix,online}}\cdot\frac{a_i}{\sum_j a_j} \qquad (7)
$$

| 口径 | A 账单（USD/h） | B 账单（USD/h） | A 单价（USD/实际 GPU-h） | B 单价 | 守恒 |
| --- | --- | --- | --- | --- | --- |
| 配额保底（100:80） | 151.40 | 121.12 | **2.5234** | 2.4225 | 272.53 ✓ |
| 用量计费（60:50） | 148.65 | 123.88 | 2.4775 | 2.4775 | 272.53 ✓ |
| 混合（60% 配额 + 40% 用量） | 150.30 | 122.23 | 2.5050 | 2.4445 | 272.53 ✓ |

**命题 3**（分摊口径的激励方向）：配额保底下，租户的「每实际使用 GPU-hour 单价」随其配额闲置率上升而上升；用量计费下该单价与闲置率无关。**证明**（两步）：配额保底下 $c_i/a_i = c_{\mathrm{fix}}\cdot q_i/(\sum q_{\mathrm{quota}}\cdot a_i)$ ，对 $a_i$ 严格递减（ $q_i$ 固定），故闲置越多（ $a_i$ 越小）单价越高；用量计费下 $c_i/a_i = c_{\mathrm{fix}}/\sum a_j$ ，与 $i$ 无关。证毕。∎

代入验证：A 配额 100、用量 60，闲置 40 GPU（闲置率 40%），单价 2.5234；B 配额 80、用量 50，闲置率 37.5%，单价 2.4225。**A 囤积更多闲置配额，故每实际用卡付得更多**。用量计费把两者拉到同一单价 2.4775——闲置成本被用量方共同承担，囤积者不受罚。

**闲置配额的成本**：A 的 40 GPU 闲置额度按 $u_{\mathrm{eff}}$ 折算 61.94 USD/h（占在线固定成本 22.7%）。这笔钱在用量计费下由 A 与 B 按用量分摊（A 付 33.78、B 付 28.16），在配额保底下由 A 全付。**读数**：配额保底是「为保留权付费」，用量计费是「为消耗付费」；前者激励退回闲置配额（提高 fleet 可复用容量），后者激励用满配额（提高 $u_{\mathrm{GPU}}$ 但可能囤积）。

**与 6.3 归属口径的接口**（recap，不重推）。6.3 §6 已证：按单一标量平摊会产生交叉补贴（chatbot 平摊价是归属价的 3.3 倍），须按资源消耗结构归属。本节是同一规律在 fleet 固定成本上的形态：**分摊规则必须与「谁导致了这笔成本」对齐**。配额保底对齐的是「保留容量」这个成本动因，用量计费对齐的是「消耗容量」——两者都合法，但混用（如按配额收保底却按用量报单价）会算出不可比的数。

> **坑**：把备机与 headroom 的成本按在线用量分摊后，再宣称「自建比租便宜 15.5%」。触发条件：用 §3 的 fleet 口径 USD/M（0.04881，含 192 GPU 全部成本）与租金口径比，却忘了自建须常驻备机而租用可按需伸缩；现象：低估自建的容量冗余代价；规避：比较须同口径——自建 fleet 口径的 break-even 利用率是 0.845（含 1.0909 overhead），纯 GPU 口径才是 0.774（§6）。

## 6. 利用率-成本反比律与采购决策

利用率从 0.8 掉到 0.4，单位成本涨多少？不是涨 2.5 倍吗——是涨 2.0 倍。本节先证反比律，再解自建-租用的 break-even 利用率，最后用增长率与 lead time 反解采购窗口。

**命题 4**（固定成本下单位成本反比于利用率）：设 fleet 小时固定成本 $c_{\mathrm{fix}}$ 与利用率无关，token 产率 $`\dot{T}=u_{\mathrm{GPU}}\cdot\dot{T}_{\mathrm{cap}}`$ （ $`\dot{T}_{\mathrm{cap}}`$ 为满载产率），则

$$
\text{USD/M} = \frac{c_{\mathrm{fix}}}{u_{\mathrm{GPU}}\cdot\dot{T}_{\mathrm{cap}}} \propto \frac{1}{u_{\mathrm{GPU}}} \qquad (8)
$$

**证明**（一步）： $c_{\mathrm{fix}}$ 与 $`\dot{T}_{\mathrm{cap}}`$ 均为常数（硬件已购、容量已定），代入 9.1 式 (12) 的通式即得反比。证毕。∎ 代入章脊： $u_{\mathrm{GPU}}=1$ 时 0.04881 USD/M；0.8 时 0.06101；0.6 时 0.08135；0.4 时 0.12203——**0.4 相对 1.0 是 2.5 倍**（ $=1/0.4$ ）。

**边界声明**：式 (8) 假设产率与利用率线性。真实 serving 在低负载下仍有基线开销（权重常驻、KV 预留），且高负载下排队延迟撞 SLO 使**有效**产率（goodput 口径）低于线性——inference 9.1 的 attainment 上界 0.722 正是这个非线性。所以式 (8) 是「固定成本摊薄」的结构结论，不是全区间精确式；高负载端须用 $\mathcal{G}$（attainment 约束下的 per-GPU goodput）替代裸吞吐。

**自建 vs 租用 break-even**。两边口径须先对齐：**自建**装机即付费，年成本 $=C_{\mathrm{cap}}\cdot c_{\mathrm{TCO}}$ （192 GPU 全付，含备机与 headroom），与利用率无关；**租用**按需付费，年成本 $=C_{\mathrm{online}}\cdot u_P\cdot h_{\mathrm{year}}\cdot u_{\mathrm{GPU}}$ （只为在线需求租卡，备机与 headroom 由云的弹性吸收，不常驻付费）。两者相等时解出 $u_{\mathrm{GPU}}$ ，即 break-even 利用率。先看无冗余的特例（ $C_{\mathrm{cap}}=C_{\mathrm{online}}$ ）：

$$
u_{\mathrm{be}}=\frac{c_{\mathrm{TCO}}}{u_P\cdot h_{\mathrm{year}}}=\frac{u_{\mathrm{eff}}}{u_P}=\frac{1.5485}{2}=0.7742 \qquad (9)
$$

**这是纯 GPU 口径**。fleet 口径须计入备机与 headroom 的 overhead 因子 $C_{\mathrm{cap}}/C_{\mathrm{online}}=192/176=1.0909$ ：

$$
u_{\mathrm{be}}^{\mathrm{fleet}}=\frac{u_{\mathrm{eff}}}{u_P}\cdot\frac{C_{\mathrm{cap}}}{C_{\mathrm{online}}}=0.7742\times 1.0909=0.8446 \qquad (10)
$$

**两条路线对账**（交叉验算）：从 USD/M 侧反解， $`c_{\mathrm{fix}}/(u_{\mathrm{GPU}}\cdot\dot{T}_{\mathrm{cap}})=0.0577917`$ 得 $u_{\mathrm{GPU}}=297.3041/(0.0577917\times 6090.836)=0.8446$ ，与式 (10) 闭合（精确口径下差 $\lt 10^{-15}$ ）。**读数**：自建须把利用率推到 **84.5% 以上**才比教学租金 2 USD/GPU-hour 划算；只算在线池自身则是 77.4%。备机与 headroom 把门槛抬高 7 个百分点——**可靠性冗余不是免费的，它直接进 break-even**。

| $u_{\mathrm{GPU}}$ | 自建有效单价（USD/GPU-h，fleet 口径） | 自建 USD/M | 对照租金 2 / 0.0578 | 年成本差（自建 − 租用，USD） |
| --- | --- | --- | --- | --- |
| 0.4 | 4.2231 | 0.12203 | 租便宜 | +1,370,976 |
| 0.6 | 2.8154 | 0.08135 | 租便宜 | +754,272 |
| 0.7 | 2.4132 | 0.06973 | 租便宜 | +445,920 |
| **0.8446** | **2.0000** | **0.05779** | **break-even** | ≈ 0（+43） |
| 0.95 | 1.7781 | 0.05138 | 自建便宜 | −324,960 |

（年成本差 = 自建 2604384 − 租用；**租用按在线 176 GPU 按需计** $176\times 2\times 8760\times u_{\mathrm{GPU}}$ ——租用不为备机与 headroom 付费，这正是 fleet 口径 break-even 高于纯 GPU 口径的原因。教学价，非市场报价。）

**提利用率的杠杆**（recap 兄弟章，不重推其账）：

| 杠杆 | 机制 | 对 $u_{\mathrm{GPU}}$ | 代价 / 前置 |
| --- | --- | --- | --- |
| 在离线混部 reclaim | 7.1：离线填在线空闲 | 升（企业披露 23%→60% / 10%→45%，口径见 7.1） | 干扰 SLO（7.2），须 QoS 隔离 |
| 潮汐调度 | 7.3：昼夜训推切换 | 升（夜间空闲给训练） | 迁移成本（checkpoint + 重载） |
| GPU 共享 | 1.2：MIG / time-slicing / MPS | 升（小作业共卡） | 隔离粒度换利用率，碎片（7.3 FGD） |
| 弹性 scale-to-zero | 5.2：闲时缩到 0 | 升（不留空闲装机） | 冷启动 break-even（5.2 式） |
| 统计复用 | §2：多租户峰值错峰 | 升（同容量服务更多租户） | 相关性风险（式 (1)） |
| 备机池 | 8.2：故障即时替换 | **降**（装机不产出） | 买 $G$ ，进 break-even overhead |

**关键读数**：前五个杠杆提 $u_{\mathrm{GPU}}$ ，最后一个降 $u_{\mathrm{GPU}}$ 但提 $G$ 。**两者不可互相替代**（8.2 §6 已钉 $u_{\mathrm{GPU}}$ 与 $G$ 的分界）：混部把账单利用率拉满，训练 goodput 一点没涨；备机把账单利用率拉低，训练 goodput 涨 2.6 pp。fleet 决策须同时看两个轴，单看任一个都会做错。

**容量预测与采购窗口**。设峰值需求按月增长率 $g$ 复利增长，采购 lead time $t_{\mathrm{lead}}$ ，则撞墙月数与下单窗口为

$$
k_{\mathrm{hit}}=\frac{\ln(C_{\mathrm{online}}/D_{\mathrm{peak},0})}{\ln(1+g)}, \qquad \Delta_{\mathrm{order}}=k_{\mathrm{hit}}-t_{\mathrm{lead}} \qquad (11)
$$

**符号**： $D_{\mathrm{peak},0}$ = 当前峰值需求（160 GPU）； $C_{\mathrm{online}}=176$ ； $g$ = 月增长率（教学 3%）； $t_{\mathrm{lead}}$ = 采购 lead time（教学 3 个月）。代入： $k_{\mathrm{hit}}=\ln(176/160)/\ln(1.03)=0.09531/0.029559=3.224$ 月， $\Delta_{\mathrm{order}}=0.224$ 月 ≈ **6.7 天**。**读数**：下单窗口只有一周——错过就须用云资源补口。增长率敏感性：

| $g$ （月） | $k_{\mathrm{hit}}$ （月） | $\Delta_{\mathrm{order}}$ （月，lead 3） | 决策 |
| --- | --- | --- | --- |
| 2% | 4.813 | +1.813 | 尚有 1.8 个月窗口 |
| 3% | 3.224 | +0.224 | **立即下单**（窗口 6.7 天） |
| 5% | 1.953 | −1.047 | 已迟 1 个月，须云补口 |
| 10% | 1.000 | −2.000 | 已迟 2 个月，云补口为主 |

**云补口成本**（lead time 延到 4 个月的教学反事实）：缺口 $\Delta=4-3.224=0.776$ 月；第 4 个月峰值 $160\times 1.03^4=180.08$ GPU，超出在线池 4.08 GPU；按三角爬坡均值 2.04 GPU × 2 USD/h × 24 × 30 × 0.776 ≈ **2279 USD**。**读数**：补口成本相对 fleet 年 TCO 2.60 M USD 是 0.09%——**采购延迟的代价远小于容量撞穿导致的 SLO 违约**，所以宁可早下单付闲置成本，也不要赌 lead time。这是「headroom 买的是时间」的定量形态。

> **提点**：本章的决策链可以压成一句——**先聚合（§2 定容量）、再摊成本（§3/§5 定单价）、再校排队（§4 定可接受等待）、最后比租买（§6 定利用率门槛与采购时点）**。四步的顺序不可换：容量没定就算 USD/M 会把分母算错，利用率门槛没定就采购会在低利用率下买贵。

## 总结

| 论断 | 结论 | 回指 |
| --- | --- | --- |
| 统计复用峰值 $D_{\mathrm{tot}}+z\sigma_{\mathrm{tot}}\le\sum(D_i+z\sigma_i)$ ，等号当且仅当完全正相关；红利 $z(\sum\sigma_i-\sqrt{\sum\sigma_i^2})$ | 命题 1、式 (1)(2) | §2、练习 1 |
| 章脊 180 → 160 GPU，省 20（11.11%）；三租户省 15.7%； $r_{\mathrm{corr}}=0.5$ 时红利只剩 5.10% | §2 表 | §2、练习 1 |
| 节点量子化：本例省 24 GPU（11.11%）；反例峰值 161 时只省 16（8.70%），量子化吃 4 GPU | §2 表 + 反例 | §2 |
| headroom 三层：在线峰值 160 + headroom 16 + 备机 16 = $C_{\mathrm{cap}}=192$ ；备 2 节点缺口概率 0.79% | §2、recap 8.2 式 (12) | §2、练习 2 |
| TCO 五项：折旧 7812.5（57.6%）+ 电力 1452（10.7%）+ 网络存储 2000 + 运维 1500 + 机房 800 = 13564.5 USD/年/GPU | 式 (3) | §3、练习 2 |
| 有效时价 $u_{\mathrm{eff}}=c_{\mathrm{TCO}}/h_{\mathrm{year}}=1.5485$ USD/GPU-h；fleet 年 TCO 2.60 M USD、 $c_{\mathrm{fix}}=297.30$ USD/h | 式 (4) | §3 |
| 全成本 USD/M（fleet 口径满载）0.04881 vs 租金 0.0578，便宜 15.5%；在线池自身口径 0.04474（差 overhead 1.0909） | 式 (5) + 口径注 | §3、练习 2 |
| quota 双约束 $\sum a_i\le\min(\sum q_{\mathrm{quota}},C_{\mathrm{online}})$ ；超卖 4 GPU（2.27%），撞穿概率独立 0.41% / 相关 2.97% | 命题 2、式 (6) | §4、练习 3 |
| 离线两条路：nominal 64 持续过载拒 50%；reclaim 谷均值 66 但 46.8% 时间放不下 64-gang | §4 表 | §4、练习 3 |
| 排队 recap 代入： $\rho=0.8$ 给 $W_q=16$ h（批可接受）； $\rho=1.6$ 无稳态；在线**排队延迟预算 $q=0.2$ s**（TTFT SLO 0.5 s 扣计算/传输 0.3 s）差 5 个数量级 | §4、inference 1.3 式 (9) / 9.1 §1 recap | §4 |
| 分摊激励：配额保底使单价随闲置率升（A 2.5234 vs B 2.4225）；用量计费单价与闲置无关（同 2.4775） | 命题 3、式 (7) | §5、练习 3 |
| A 闲置 40 GPU 折 61.94 USD/h（占在线固定成本 22.7%）；保底=为保留权付费，用量=为消耗付费 | §5 | §5 |
| 固定成本下 USD/M $\propto 1/u_{\mathrm{GPU}}$ ；0.4 相对 1.0 是 2.5 倍；高负载端须换 $\mathcal{G}$ 口径 | 命题 4、式 (8) | §6、练习 4 |
| break-even 利用率：纯 GPU 0.7742、fleet 含 overhead 0.8446；两路线（时价 / USD/M）闭合 | 式 (9)(10) | §6、练习 4 |
| 采购窗口 $k_{\mathrm{hit}}-t_{\mathrm{lead}}$ ： $g=3\text{％}$ 时 3.224 − 3 = 0.224 月 ≈ 6.7 天； $g\ge 5\text{％}$ 已迟须云补口 | 式 (11) | §6、练习 4 |
| 云补口 0.776 月约 2279 USD = fleet 年 TCO 的 0.09%；宁早下单付闲置也不赌 lead time | §6 | §6 |
| $u_{\mathrm{GPU}}$ 与 $G$ 两轴不可互替：混部提前者不提后者，备机降前者提后者 | §6 杠杆表、recap 8.2 §6 | §6 |

## 练习

1.（计算 · [10]）统计复用直代（式 (1)(2)）。 $D_A=60,\sigma_A=20$ 、 $D_B=50,\sigma_B=15$ 、 $z=2$ 。(a) 求独立时 $\sigma_{\mathrm{tot}}$ 与峰值容量；(b) 求红利 GPU 数与占叠加峰值的百分比；(c) 求 $r_{\mathrm{corr}}=0.5$ 时的峰值与红利。校验：(a) $\sigma_{\mathrm{tot}}=25$ 、峰值 160；(b) 20 GPU、11.11%；(c) 峰值 170.83、红利 9.17（5.10%），与 §2 表逐数一致。

2.（计算 · [20]）TCO 与 USD/M 全账（式 (3)(4)(5)）。教学口径：购置 250000 USD/节点、折旧 4 年、8 GPU/节点；电力 recap gpu 11.1（10.2 kW、PUE 1.3、8760 h、0.1 USD/kWh）；网络存储 2000、运维 1500、机房 800 USD/年/GPU；fleet 24 节点、在线 22 节点。(a) 算五项与 $c_{\mathrm{TCO}}$ 、 $u_{\mathrm{eff}}$ ；(b) 算 fleet 年 TCO 与 $c_{\mathrm{fix}}$ ；(c) 用 $\mathcal{G}=2.0408$ req/s/GPU、每请求 4710.4 token 算 $`\dot{T}_{\mathrm{cap}}`$ 与满载 USD/M，并与租金 0.0578 对照；(d) 先预测「只核算在线池（176 GPU）的 USD/M 比 fleet 口径高还是低」再算。校验：(a) 13564.5 USD/年/GPU、1.5485 USD/GPU-h，折旧占 57.6%；(b) 2604384 USD/年、297.30 USD/h；(c) 6090.8 M tokens/h、0.04881 USD/M，便宜 15.5%；(d) 在线池口径 0.04474 **更低**（分母同、分子少 16 GPU），差 overhead 1.0909。

3.（推导 · [30]）双约束与分摊激励（式 (6)(7)，命题 2/3）。(a) 证明命题 2（准入量受配额守恒与物理容量双重约束，取 min），并指出 $\sum q_{\mathrm{quota}}\gt C_{\mathrm{online}}$ 时哪条绑定；(b) 章脊 $q_A=100,q_B=80,C_{\mathrm{online}}=176$ ，求超卖量与独立/完全相关下的撞穿概率（正态近似， $D_{\mathrm{tot}}=110$ ）；(c) 证明命题 3（配额保底下单价随闲置率升、用量计费下无关），并代入 $a_A=60,a_B=50$ 验证 A 单价 2.5234 > B 2.4225；(d) 反例：若 A 退回闲置配额使 $q_A=60$ （B 仍 $q_B=80$ ），重算两口径单价并判定激励方向；再算双方都退回（ $q_A=60,q_B=50$ ）的情形。校验：(a) 物理约束绑定（180 > 176）；(b) 超卖 4 GPU（2.27%），概率 0.41% / 2.97%；(c) 用量计费两租户单价同为 2.4775，账单和守恒 272.53 USD/h；(d) **仅 A 退回时配额保底单价 A 降到 1.9466、B 升到 3.1146（A 低于 B）**——A 闲置率归零而 B 仍 37.5% 闲置，命题 3 的方向是「谁囤积谁付高价」，不是「退回者与他方趋同」；**双方都退回**（闲置率均归零）才同归 2.4775，与用量计费重合。两种情形账单和均守恒 272.53 USD/h。

4.（计算 · [30]）反比律、break-even 与采购窗口（式 (8)-(11)）。(a) 先预测「 $u_{\mathrm{GPU}}$ 从 0.8 掉到 0.4，USD/M 涨几倍」再用式 (8) 算；(b) 用式 (9)(10) 求纯 GPU 与 fleet 口径的 break-even 利用率，并从 USD/M 侧反解验证两路线闭合；(c) 用式 (11) 求 $g=3\text{％}$ 、lead 3 个月的下单窗口（天），再算 $g=5\text{％}$ 时是否已迟；(d) 若 lead 延到 4 个月，估算云补口成本并对照 fleet 年 TCO 判定量级。校验：(a) 2.0 倍（ $=0.8/0.4$ ），0.06101 → 0.12203 USD/M；(b) 0.7742 / 0.8446，USD/M 侧反解同给 0.8446（容差 $10^{-4}$ ）；(c) $k_{\mathrm{hit}}=3.224$ 月、窗口 0.224 月 ≈ 6.7 天； $g=5\text{％}$ 时 $k_{\mathrm{hit}}=1.953\lt 3$ 已迟；(d) 约 2279 USD，占年 TCO 0.09%，与 §6 一致。

## 参考

- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，v0.20.8，2026-11-29 核实——ClusterQueue nominalQuota/borrowingLimit/lendingLimit、cohort 借用与准入排序（§4 双约束的配额侧，守恒命题 recap 2.2 不重证）
- [Koordinator, docs](../references.md)：Koordinator 官方 docs（key: koordinator-docs），[C] 官方规格披露·一手权威，v1.8，2026-11-29 核实——reclaim = request − usage、ElasticQuota min/max 借用归还、N-sigma 峰值预测（§4 离线路径与 §2 峰值口径的平台机制，资源账 recap 7.1 不重推）
- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——利用率/功耗指标族（ $u_{\mathrm{GPU}}$ 与 $P_{\mathrm{IT}}$ 的测量面，指标账 recap 8.1 不重推）
- 纯文字指引（不挂链接）：inference 9.1（三 $\rho$ 上界 0.722/0.877/0.891、 $n_P=4/n_D=45$、 $\mathcal{G}=2.04$ req/s/GPU、USD/M 式 (12)、教学时价 $u_P=u_D=2$、全 token 0.0578 / 仅输出 0.443、38 USD/GPU-h 是收入非成本、EP64 量子化）、inference 1.3（ $W_{\mathrm{soj}}/W_q$ 式 (8)(9)、Kingman 式 (10)，不重推）、inference 8.5（ $u_{\max}=0.8$ 弹性余量，recap 写 $u_{\mathrm{quota}}$）、gpu 11.1 §4/§8（ $C_{\mathrm{elec}}$ 式 (4)、DGX H100 10.2 kW、11616/1452 USD 年电费、PUE 教学值）、cluster 8.2（ $G$ 分解、备机 $E[n_{\mathrm{occ}}]=\Lambda T_{\mathrm{repair}}$ 与 $R_{\mathrm{eff}}$、 $u_{\mathrm{GPU}}$ 与 $G$ 分界）、2.2（cohort 守恒命题 1、借用上限）、2.4（DRF 主导份额与五性质）、6.3（token 限流、过载命题 3、拒绝分数式 (4)、成本归属与交叉补贴）、7.1（reclaim 资源账、混部利用率企业披露）、7.3（利用率指标族、潮汐、FGD 碎片）、1.2（GPU 共享策略）、5.2（scale-to-zero break-even）、2.1（gang all-or-nothing）、10.2（参考架构资源/成本账）——本章只 recap + 平台增量，不重推已交付公式
