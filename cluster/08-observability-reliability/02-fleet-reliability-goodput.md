# 8.2 Fleet 可靠性与 Goodput 计算（Fleet Reliability and Goodput Accounting）

> 单卡平均 5.2 年才坏一次，为什么 16384 卡的作业每 2.8 小时就断一次？本章回答四个问题：这个「除以卡数」的规模律凭什么成立（min-of-independent-exponentials 形式证明，练习只给关系未给证明）；独立假设在机架/电源/交换机相关故障下怎么失效、失效多少（fault domain 暴露计算）；机群的「有效训练时间」怎么切成互不重复的四项损失（goodput 分解，重启项须归一化）；备机池要备多少才守得住可靠性 SLO | 前置：3.4（ $R$ 六环分解与备机期望占用命题）、3.3（checkpoint 编排与 $\delta_0$）、2.1（gang all-or-nothing）、2.3（拓扑感知放置）、8.1（指标采集）；training 7.3 §2.4 / 7.4 §6 式 (2)-(4) 与练习 3、gpu 11.3、inference 9.1 的结论直接引用；下游 8.3（容量规划与成本）、10.2（参考架构 SLO 验证）| 锚点：MegaScale（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]，无官方 repo）、Llama3 herd（[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]，中断统计）、Unicron（[He et al., 2024](../references.md)，arXiv:2401.00134，[B]）、NVIDIA/NVSentinel v1.33.0（[NVIDIA, NVSentinel](../references.md)，教学参照+官方实现）、kubernetes-sigs/jobset v0.13.1（[Kubernetes, jobset](../references.md)，教学参照+官方实现）——版本与数值 2026-11-29 一手核实

## 1. 四个问题与本章前提

一块 H100 的中断等效间隔折算下来是 5.2 年（这是含软件与计划内维护的「折算到单卡」间隔，不是纯硬件寿命，§2 有说明）。把 16384 块这样的卡绑成一个同步作业，作业级平均故障间隔变成 2.8 小时——缩了 16384 倍。这个「除以卡数」的关系 training 7.4 练习 3 已经给出并校验过八倍缩放，但**没有给证明**。本章补上证明，然后追问三件练习没问的事：如果卡不是独立坏的，规模律还成立吗？机群的有效时间到底被谁吃掉了？备机池备多少才够？

**本章的计算前提**：fleet 取 $n_{\mathrm{GPU}}=16384$ 、 $n_{\mathrm{node}}=2048$ （每节点 8 卡），单 gang 作业横跨整个 fleet（与 3.3 / 3.4 同一个 Llama-3 405B 一档，bf16 + AdamW）。 $\mathrm{MTBF}\approx 10^{4}$ s（training 7.4 式 (2) 给过）、 $\delta_0=0.3$ s（异步 staging 暴露段）、 $T^{\ast}\approx 77.5$ s、 $R=295$ s（3.4 式 (2) 的六环教学值）。平台版本：K8S v1.37 / JobSet v0.13.1 / NVSentinel v1.33.0，2026-11-29 核实。本章把教学假设与实测数字分开标注：故障成因拆分比例、fault domain 尺寸与域事件率、straggler 占比、备机等待模型都是教学假设；实测数字（>90% 有效时间、55.2% MFU、检测 <10 min、追平 <15 min、68 min 人工恢复、43.4% 异常终止率）都引论文并注明统计方式。§6 用多作业设定对比「作业数平均」与「GPU·时间加权」的差，其余各节都用这一组前提。

符号声明（本书符号约定 §4.3）：

- $G$ = **goodput，有效训练时间占墙上时间的比例**（无量纲，本章主量）。
- 与另外两个同字母量区分：inference $\mathcal{G}$ = per-GPU goodput（attainment 约束下的 req/s/GPU，inference 9.1 §3）、training $G$ = GRPO 组大小——三者同字母不同义，本章只用时间占比义，8.3 会再说明。
- $\mathrm{MTBF}$ = 平均故障间隔、 $\delta$ / $\delta_0$ = 单次存档 GPU 停顿、 $R$ = 恢复总成本、 $T^{\ast}$ = 最优存档间隔、 $\tau_{\mathrm{ckpt}}$ = 存档间隔——来自 training 7.4 式 (2)-(4)； $T$ 留给序列长，所以存档间隔记 $\tau_{\mathrm{ckpt}}/T^{\ast}$ 。
- $p_{\mathrm{fail}}$ / $\lambda_{\mathrm{fail}}$ = 作业故障概率 / 故障到达率（单位 1/s）。与 gpu 11.3 的 per-flit 误码率 $p$ 与 $E[K]=1/(1-p)$ 不是一回事——那是链路重传的计算，不是作业可靠性，本章不引用该式。
- $n$ = rank/GPU 数（training 7.4 记 $d\to n$ ）； $n_{\mathrm{GPU}}/n_{\mathrm{node}}$ = fleet GPU/节点总数（全书 $n$ 表示 rank，故 fleet 总数带下标）； $d_{\mathrm{job}}$ = 单作业占用的 GPU 数（练习 3 的 $d$ ，本章加下标区分）。
- $u_{\mathrm{GPU}}$ = GPU 利用率（inference 8.5 的 $u$ = quota 利用率、9.1 的 $u_P/u_D$ = GPU 时价，全书 $u$ 另有含义，故利用率带下标）； $C_{\mathrm{cap}}$ = 集群总容量（inference 9.1 的 $C$ = 并发，全书 $C$ 另有含义，故容量带下标；7.1/7.3 混部章的 $C_{\mathrm{cap}}$ = 在线 request 容量，与本章含义不同）。
- 本章局部量： $X_i$ = 第 $i$ 卡的故障时钟、 $Y$ = 最小故障时钟、 $\lambda_{\mathrm{ind}}$ = 每卡独立故障率、 $\lambda_{\mathrm{dom}}$ = 每域事件率、 $k_{\mathrm{dom}}$ = 域尺寸（GPU 数）、 $n_{\mathrm{dom}}$ = 作业跨域数、 $M_1$ = 单卡等效故障间隔（GPU·s）、 $L_{\mathrm{ckpt}}/L_{\mathrm{lost}}/L_{\mathrm{restart}}/L_{\mathrm{strag}}$ = 四项损失占比、 $\Lambda$ = 节点 drainage 率、 $T_{\mathrm{repair}}$ = 节点修复时间、 $n_{\mathrm{spare}}$ = 备机节点数、 $R_{\mathrm{eff}}$ = 含备机等待的有效恢复成本、 $\varphi$ = 受 straggler 影响的 step 占比、 $\varepsilon$ = 单 step 相对拉长幅度； $C(\tau)$ = **浪费率函数**（按 training 7.4 式 (3) 的记号，是函数不是容量，**与 $C_{\mathrm{cap}}$ 无关**）。

**四条说明**：

1. **精确与近似**：§3 的 min-exponential 结论在「独立 + 指数」两假设下是**精确**等式；规模律写成 $\approx$ 不是数学不精确，而是**模型与现实的差**（相关故障、非指数寿命、冗余替换），差多少由 §4 定量。
2. **job 级与 fleet 级**：练习 3 的 $d$ 是**单作业** GPU 数，本章 $n_{\mathrm{GPU}}$ 是 **fleet 总数**。 $`\mathrm{MTBF}_{\mathrm{fleet}}=M_1/n_{\mathrm{GPU}}`$ 算的是「fleet 里任意一处发生故障」的事件间隔；**只有当单 gang 作业横跨整个 fleet 时它才等于作业 MTBF**（本章前提正是此情形）。多作业 fleet 里每个作业用自己的 $d_{\mathrm{job}}$ ，fleet 事件率不等于任一作业的故障率（§6）。
3. **两个缩放指数不同**： $\mathrm{MTBF}\propto 1/n_{\mathrm{GPU}}$ ，但 $T^{\ast}=\sqrt{2\delta_0\cdot\mathrm{MTBF}}\propto 1/\sqrt{n_{\mathrm{GPU}}}$ 。练习 3 的「八倍缩放」指 MTBF 缩到 1/8，最优间隔只缩到 $1/\sqrt{8}\approx 1/2.83$ 。两者不是同一个指数，不能混。
4. **四项损失互不相交**：§5 的分解要求每一项对应时间轴上互不重叠的一段；「重启」项必须归一化成 $R/\mathrm{MTBF}$ （占比），不能直接减 $R$ （秒）。尤其 $R$ 不得在「故障损失」里再计一次（§5 命题 3 与坑注）。

本章用到的浪费率 $C(\tau)$、最优存档间隔 $T^{\ast}$ 与恢复成本 $R$ 都沿用 training 7.4 与 3.4 的定义。

## 2. 中断统计给平台层什么数

54 天里断了 466 次，这个数能反推出什么？三组前面讲过的事实（training 7.3 §2.4 / 7.4 §6，[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]，本章不重推）：

| 量 | 值 | 说明 |
| --- | --- | --- |
| 作业中断总数 | 466 次 / 54 天 | 47 次计划内 + 419 次意外 |
| 硬件归因 | 约 78% 的意外中断 | 确认或疑似硬件问题（含 SDC 与计划外主机维护） |
| GPU 类占比 | 正文 58.7% ；Table 5 GPU 行求和 268/419 ≈ 64.0% | 两个统计方式的差异 training 7.3 已核对，本书照录不调和 |
| 人工干预 | 3 次显著 | 自动化率 $(466-3)/466\approx 99.4\text{％}$ |
| 有效训练时间 | >90% | 本章 $G$ 的一手锚 |
| 作业级 MTBF | $54\times 86400/466\approx 10012$ s ≈ 2.78 h | training 7.4 式 (2) |

**单卡等效间隔**。把作业级 MTBF 乘回卡数，得单卡等效故障间隔（练习 3(a) 的算术，关系前面给过）：

$$
M_1 = \mathrm{MTBF}\cdot d_{\mathrm{job}} = 10012 \times 16384 \approx 1.640\times 10^{8} \thinspace \text{GPU·s} \approx 5.20 \thinspace \text{GPU·年} \qquad (1)
$$

**符号**： $M_1$ = 单卡等效平均故障间隔（GPU·s，一年按 365.25 天折）； $d_{\mathrm{job}}$ = 作业 GPU 数。代入本章前提得每卡每年约 0.19 次中断等效。

> **说明**（ $M_1$ 不是纯硬件故障率）：466 次中断含软件 bug、依赖故障、计划内维护，所以式 (1) 的 $M_1$ 是「**折算到单卡的中断等效间隔**」，不是 GPU 硬件寿命。只取独立卡硬件通道（§4 教学拆分里的 60% 份额）会得到更大的单卡等效间隔 $M_1'\approx 8.66$ GPU·年。两者不可互换：用纯硬件寿命去预测含软件中断的作业 MTBF 会系统性乐观。

**规模律关系**（training 7.4 练习 3 给过关系）：故障独立时作业级 $\mathrm{MTBF}\approx M_1/d_{\mathrm{job}}$ 。校验锚（练习 3(b)）： $d_{\mathrm{job}}$ 从 16384 扩到 131072（8 倍），MTBF 从 10012 s 缩到 1251.5 s（恰 1/8）， $T^{\ast}$ 从 77.5 s 缩到 27.4 s（ $1/\sqrt{8}$ ，说明 3）。

平台层为什么要盯着这个关系？因为它把**硬件采购规模**与**编排设计参数**绑在一起：卡数翻八倍，存档间隔要缩到 1/2.83、恢复时间 $R$ 的占比涨八倍、备机池的 drainage 率涨八倍。§3 先证关系凭什么成立，§4 再算它在现实里偏多少。

## 3. 命题：独立指数故障的最小值仍是指数

「除以卡数」是经验拟合还是结构结论？是结构结论——它来自指数分布对「取最小值」运算的封闭性，与硬件无关。下面给形式证明，再用 Monte Carlo 对照。

**定义**（故障时钟）：设第 $i$ 张卡从作业启动到首次需要整组重启的故障的时间为随机变量 $X_i$ 。所谓「独立指数故障模型」，是指 $X_1,\ldots,X_n$ 相互独立且 $X_i\sim\mathrm{Exp}(\lambda_i)$ ，即生存函数 $\Pr(X_i \gt t)=e^{-\lambda_i t}$ 。正例： $n=2$ 、 $\lambda_1=\lambda_2=0.1$ /s，两卡各自平均 10 s 坏一次。边界反例：同一机架的两张卡共享电源，电源一断两卡同时死—— $X_1=X_2$ 完全相关，独立性不成立，本命题不适用（§4 处理）。

**命题 1**（min-of-independent-exponentials 封闭性）：设 $X_1,\ldots,X_n$ 相互独立、 $X_i\sim\mathrm{Exp}(\lambda_i)$ ，令 $Y=\min_i X_i$ ，则

$$
Y \sim \mathrm{Exp}\Big(\sum_{i=1}^{n}\lambda_i\Big), \qquad E[Y]=\frac{1}{\sum_{i=1}^{n}\lambda_i} \qquad (2)
$$

先看量级再证： $n=8$ 、 $\lambda_i=0.1$ /s 时 $E[Y]=1/(8\times 0.1)=1.25$ s，而单卡是 $1/0.1=10$ s——8 张卡把间隔缩到 1/8，**不是缩到 1/8 的某个近似，是恰好 1/8**。

**证明**（路线：生存函数 → 独立性分解为乘积 → 指数合并 → 积分求期望，四步；关键一步是第二步，**只有独立性能把联合生存概率写成乘积**）。

第一步，把「最小值大于 $t$ 」翻译成「所有分量都大于 $t$ 」：事件 $\lbrace Y \gt t\rbrace$ 与 $\bigcap_{i=1}^{n}\lbrace X_i \gt t\rbrace$ 是同一个事件（最小值超过 $t$ 当且仅当每一个都超过 $t$ ）。

第二步，用独立性把联合概率分解：

$$
\Pr(Y \gt t)=\Pr\Big(\bigcap_{i=1}^{n}\lbrace X_i \gt t\rbrace\Big)=\prod_{i=1}^{n}\Pr(X_i \gt t)=\prod_{i=1}^{n}e^{-\lambda_i t} \qquad (3)
$$

第三步，指数相乘等于指数相加： $\prod_i e^{-\lambda_i t}=e^{-(\sum_i\lambda_i)t}$ 。这恰是率 $\sum_i\lambda_i$ 的指数分布的生存函数，故 $Y\sim\mathrm{Exp}(\sum_i\lambda_i)$ 。

第四步，非负随机变量的期望等于生存函数的积分： $E[Y]=\int_0^{\infty}\Pr(Y \gt t)\thinspace dt=\int_0^{\infty}e^{-(\sum\lambda_i)t}dt=1/\sum_i\lambda_i$ 。证毕。∎

**推论**（规模律，练习 3 关系的证明）：同率情形 $\lambda_i=\lambda_{\mathrm{fail}}$ 时， $n_{\mathrm{GPU}}$ 卡的 fleet 故障率与 MTBF 为

$$
\lambda_{\mathrm{fleet}}=n_{\mathrm{GPU}}\cdot\lambda_{\mathrm{fail}}, \qquad \mathrm{MTBF}_{\mathrm{fleet}}=\frac{1}{n_{\mathrm{GPU}}\lambda_{\mathrm{fail}}}=\frac{M_1}{n_{\mathrm{GPU}}} \qquad (4)
$$

其中 $M_1=1/\lambda_{\mathrm{fail}}$ 。这就是练习 3 给出的关系。代入本章前提： $\lambda_{\mathrm{fail}}=1/M_1=6.096\times 10^{-9}$ /s， $\lambda_{\mathrm{fleet}}=16384\times 6.096\times 10^{-9}=9.988\times 10^{-5}$ /s， $`\mathrm{MTBF}_{\mathrm{fleet}}=10012`$ s，与式 (1) 反推的观测值闭合。扩到 131072 卡： $\lambda=7.990\times 10^{-4}$ /s、MTBF $=1251.5$ s，恰为 1/8。

> **说明**：命题 1 的可迁移结论是「**率相加**」而非「时间相加」。 $n$ 个独立故障源合成一个故障源，合成率是各率之和；所以任何「多一个独立失效通道」的设计（多一条链路、多一个依赖服务、多一个共享组件）都在往总率上加一项，而不是把 MTBF 拉长。§4 的域事件正是这样加进来的。

**命题 2**（无记忆性：剩余寿命与已运行时长无关）：指数故障模型下，对任意 $s,t\ge 0$ 有 $\Pr(Y \gt s+t \mid Y \gt s)=\Pr(Y \gt t)$ 。**证明**（两步）：由条件概率定义，左边 $=\Pr(Y \gt s+t)/\Pr(Y \gt s)=e^{-\lambda(s+t)}/e^{-\lambda s}=e^{-\lambda t}$ ，即右边。证毕。∎

这条命题是「**老旧 fleet 不会更容易坏**」的数学来源，也是它最值得怀疑的地方。正例：一张已跑 400 天的卡，其余寿分布与全新卡相同。边界反例：磨损型寿命（Weibull 形状参数大于 1，如风扇轴承、电解电容）满足 $\Pr(X \gt s+t\mid X \gt s)\lt\Pr(X \gt t)$ ——已运行越久剩余寿命越短，此时式 (4) 的常数率假设失效，fleet MTBF 随役龄下降。**工程含义**：命题 2 成立与否是可检验的——把 fleet 按役龄分桶统计故障率，若老桶显著高于新桶，指数模型须换成寿命分布模型（本章不展开，只标失效判据）。

**Monte Carlo 验证**（教学用，非优化实现）。先预测再跑： $n=8$ 、 $\lambda=0.1$ /s，理论 $E[Y]=1/(8\times 0.1)=1.25$ s；20 万样本的相对标准误约 $1/\sqrt{200000}\approx 0.22\text{％}$ ，所以经验均值落在 1.25 的 ±0.5% 内即算通过。

```python
# 教学用，非优化实现：验证命题 1（独立）与 §4 命题 3（域相关）
import random, math
random.seed(20261130)
NS = 200_000

def mc_min_independent(n, lam, ns=NS):
    return sum(min(random.expovariate(lam) for _ in range(n))
               for _ in range(ns)) / ns

def mc_min_with_domains(n_gpu, lam_ind, n_dom, lam_dom, ns=NS):
    # 域事件杀全域：把域时钟与卡时钟一起取 min（§4 命题 3）
    return sum(min(min(random.expovariate(lam_ind) for _ in range(n_gpu)),
                   min(random.expovariate(lam_dom) for _ in range(n_dom)))
               for _ in range(ns)) / ns

emp = mc_min_independent(8, 0.1)
print(f"independent  E[min]={emp:.5f}  theory={1/(8*0.1):.5f}")   # 1.25037 vs 1.25000
for t in (0.5, 1.0, 2.0):
    hit = sum(min(random.expovariate(0.1) for _ in range(8)) > t
              for _ in range(NS)) / NS
    print(f"P(min>{t})={hit:.5f}  theory={math.exp(-0.8*t):.5f}")
# large-n 规模律见证（n=16384，λ=1/M1 精确值，2 万样本）；先于域对照跑，共享 seed 流（顺序影响逐位复现）
M1 = 10012 * 16384                      # 式 (1) 精确值（GPU·s）
emp_big = mc_min_independent(16384, 1.0 / M1, ns=20_000)
print(f"large-n      E[min]={emp_big:.1f}  theory={M1/16384:.1f}")  # 10004.6 vs 10012.0
emp_c = mc_min_with_domains(8, 0.1, 2, 0.05)
print(f"correlated   E[min]={emp_c:.5f}  theory={1/(8*0.1+2*0.05):.5f}")  # 1.10918 vs 1.11111
```

实际重算结果（20 万样本，seed 20261130）：独立情形 $E[Y]$ 经验 1.25037 vs 理论 1.25000（相对误差 0.030%）；生存函数 $t=0.5/1/2$ 经验 0.67081/0.44794/0.20381 vs 理论 0.67032/0.44933/0.20190；大 $n$ 情形（ $n=16384$ 、 $\lambda=6.096\times 10^{-9}$ ，2 万样本）经验 10004.6 s vs 理论 10012.0 s（相对误差 0.074%）。**命题 1 的率相加与期望倒数两者均通过**。相关情形的对照见 §4。

> **坑**：把 Monte Carlo 的相对误差容差设成与样本数无关的固定值。触发条件：用「±1%」验收但只跑 1000 样本；现象：指数分布的样本均值标准误是 $1/\sqrt{N}$ （变异系数为 1），1000 样本约 3.2%，1% 容差会随机 FAIL；规避：容差按 $k/\sqrt{N}$ 定（ $k=3$ 约 99.7% 置信），或固定 seed 复现。另注：`random.expovariate(lam)` 的参数是**率** $\lambda$ 不是均值，传错会差 $\lambda^2$ 倍。

## 4. 相关故障与 fault domain：独立假设失效多少

16384 张卡真的独立坏吗？不。同一机架的卡共享配电，同一 ToR 下的节点共享上联，同一冷却回路下的机器共享冷量——一个原因一次杀掉一批卡。练习 3(c) 问「哪些随 $d$ 线性」，本节把这个问题算到底。

**定义**（fault domain，故障域）：所谓故障域，是指**共享同一物理失效原因、该原因发生时同时失效的一组 GPU**。域尺寸 $k_{\mathrm{dom}}$ 是这组卡的数目。正例：一个机架配电域覆盖 16 节点 × 8 卡 = 128 GPU，配电故障一次杀掉 128 卡。边界反例：把「同一批次的卡」当故障域不成立——批次缺陷是**共因**但发作时间独立（每卡各自在不同时刻暴露），不满足「同时失效」，仍应按独立卡率处理（除非缺陷触发条件本身是共享的，如固件集体升级）。域边界的物理来源（配电/交换/冷却拓扑）归 gpu 10.1 与 2.3 的拓扑计算，本章只用「域尺寸」这个数。

```text
故障域层级与作业暴露（本章统一锚点设定 d_job = 16384，教学域尺寸）

  facility 域（电厂/冷却回路）      k ~ 数万 GPU   事件率极低、杀伤面极大
        │                          随 facility 数扩，不随 d_job 线性
        ▼
  机架配电域 / ToR 上联域           k_dom = 128 GPU（16 节点 × 8）
        │                          作业跨 n_dom = d_job / k_dom = 128 个域
        ▼
  节点域（主板/PSU/内核）           k = 8 GPU
        │                          作业跨 2048 个节点
        ▼
  单卡（GPU/HBM/链路）              k = 1
                                   独立卡率 λ_ind，随 d_job 严格线性

  放置张力：每域放满 128 卡 → 跨 128 域（域暴露最小，鸽笼下界）
            每域只放  64 卡 → 跨 256 域（域暴露翻倍）
            每域只放  32 卡 → 跨 512 域（域暴露 4 倍）
            但「放满一个域」可能与 rail 对齐/NVLink 域放置冲突（2.3）
```

**两层故障模型**。把总故障率拆成「独立卡事件」与「域事件」两类，两类各自是独立指数过程（**域之间独立**，域内完全相关）：

$$
\lambda_{\mathrm{job}} = \underbrace{d_{\mathrm{job}}\cdot\lambda_{\mathrm{ind}}}_{\text{独立卡}} + \underbrace{n_{\mathrm{dom}}\cdot\lambda_{\mathrm{dom}}}_{\text{域事件}} + \underbrace{\lambda_{\mathrm{sw}}}_{\text{作业级软件}} + \underbrace{\lambda_{\mathrm{plan}}}_{\text{计划内维护}} \qquad (5)
$$

**符号**： $\lambda_{\mathrm{ind}}$ = 每卡独立故障率； $\lambda_{\mathrm{dom}}$ = 每域事件率（一次杀 $k_{\mathrm{dom}}$ 卡）； $n_{\mathrm{dom}}$ = 作业跨域数； $\lambda_{\mathrm{sw}}/\lambda_{\mathrm{plan}}$ = 与 $d_{\mathrm{job}}$ 无关的常数项。代入本章前提的教学拆分（下表）：独立卡项 $16384\times 3.658\times 10^{-9}=5.993\times 10^{-5}$ /s，域项 $128\times 1.951\times 10^{-7}=2.497\times 10^{-5}$ /s，加两个常数项 $1.498\times 10^{-5}$ /s，合计 $9.988\times 10^{-5}$ /s——与观测 MTBF 10012 s 闭合。

**命题 3**（域暴露率相加）：在「域间独立 + 域内完全相关 + 各过程指数」三假设下，式 (5) 成立，且作业首次故障时间仍服从指数分布、率为 $\lambda_{\mathrm{job}}$ 。**证明**（路线：把域当作超级分量 → 复用命题 1 → 计数跨域数，三步）。其一，一个域事件杀掉域内全部 $k_{\mathrm{dom}}$ 卡，所以对「作业是否还活着」而言，**一个域等价于一个率为 $\lambda_{\mathrm{dom}}$ 的单分量**（域内哪张卡先坏不影响作业，作业在域事件发生时立刻死）。其二，作业存活当且仅当所有 $d_{\mathrm{job}}$ 张卡的独立时钟与所有 $n_{\mathrm{dom}}$ 个域时钟都未响；这些时钟相互独立，由命题 1 取最小值仍指数、率为各率之和，即式 (5)。其三，常数项 $\lambda_{\mathrm{sw}}/\lambda_{\mathrm{plan}}$ 是与规模无关的独立通道，同样按率相加进入。证毕。∎

**跨域数的下界**（鸽笼）： $n_{\mathrm{dom}}\ge\lceil d_{\mathrm{job}}/k_{\mathrm{dom}}\rceil$ ，等号当且仅当每个被用到的域都放满。证明一句话： $n_{\mathrm{dom}}$ 个域最多装 $n_{\mathrm{dom}}\cdot k_{\mathrm{dom}}$ 张卡，要装下 $d_{\mathrm{job}}$ 张须 $n_{\mathrm{dom}}\cdot k_{\mathrm{dom}}\ge d_{\mathrm{job}}$ 。**这条下界是放置优化的目标函数**：域暴露项 $n_{\mathrm{dom}}\lambda_{\mathrm{dom}}$ 在「每域放满」时最小。

**数值代入**（教学拆分：把 §2 观测到的总率 $9.988\times 10^{-5}$ /s 按成因拆，拆分比例是教学假设、非论文披露）。取 $k_{\mathrm{dom}}=128$ （16 节点机架配电域）、 $n_{\mathrm{dom}}=128$ （每域放满，达鸽笼下界），拆分比例 60% 独立卡 / 25% 域事件 / 10% 作业级软件 / 5% 计划内：

| 成因 | 占比 | 分率（1/s） | 折算单元率 | 随 $d_{\mathrm{job}}$ 的缩放 |
| --- | --- | --- | --- | --- |
| 独立卡硬件 | 60% | $5.993\times 10^{-5}$ | $\lambda_{\mathrm{ind}}=3.658\times 10^{-9}$ /GPU/s（ $M_1'\approx 8.66$ GPU·年） | 严格线性 |
| 域事件（ $k_{\mathrm{dom}}=128$ ） | 25% | $2.497\times 10^{-5}$ | $\lambda_{\mathrm{dom}}=1.951\times 10^{-7}$ /域/s（每域约 59.3 天一次） | 均匀放置下线性（跨域数 $\propto d$ ）；集中放置可压 |
| 作业级软件/依赖 | 10% | $9.988\times 10^{-6}$ | 常数 | **不随 $d$ 变** |
| 计划内维护 | 5% | $4.994\times 10^{-6}$ | 常数（运维节奏） | **不随 $d$ 变** |
| 合计 | 100% | $9.988\times 10^{-5}$ | 与观测 MTBF 10012 s 闭合 | — |

**练习 3(c) 深化：哪些随 $d$ 线性，哪些不是**。把 $d_{\mathrm{job}}$ 扩到 131072（8 倍，均匀放置故域数也扩到 1024）：

$$
\lambda_{\mathrm{job}}' = 8\times 5.993\times 10^{-5} + 8\times 2.497\times 10^{-5} + 1.498\times 10^{-5} = 6.942\times 10^{-4} \thinspace \text{/s} \qquad (6)
$$

得 $\mathrm{MTBF}'=1440.6$ s（24.0 min），而纯规模律预测 $10012/8=1251.5$ s。**实际比纯 $1/d$ 预测高 15.1%**——因为软件与维护两个常数项不随规模扩，它们在总率里的份额从 15.0% 掉到 2.16%。读数：**纯 $1/d$ 律在「存在常数项」时是保守预测（把退化算得比实际更快）**；反过来，若存在超线性通道（跨域协调复杂度、更多域暴露、通信域扩大带来的链路故障面），实际退化会比 $1/d$ 更快。练习 3(c) 的答案因此是分层的：独立卡故障严格线性；域事件在均匀放置下也线性但系数可由放置改变；作业级软件与 facility 级事件是常数或亚线性。

**放置的代价**（命题 3 的直接应用，其余参数按本章前提不变）：

| 每域 GPU 数 | 跨域数 $n_{\mathrm{dom}}$ | $\lambda_{\mathrm{job}}$ （1/s） | MTBF（s） | 相对基准 |
| --- | --- | --- | --- | --- |
| 128（放满，鸽笼下界） | 128 | $9.988\times 10^{-5}$ | 10012 | 100% |
| 64 | 256 | $1.249\times 10^{-4}$ | 8010 | 80.0% |
| 32 | 512 | $1.748\times 10^{-4}$ | 5721 | 57.1% |

分散到 512 域使 MTBF 掉 42.9%。**但「放满一个域」不是免费的**：2.3 的拓扑感知放置要求 rail 对齐与 NVLink 域内优先，两者可能把作业推向「每域少放、跨更多域」的形态。编排层的权衡因此是显式的：拓扑放置省的是通信时间（进 $u_{\mathrm{GPU}}$ 与 MFU），域集中省的是故障率（进 $G$ ），两个目标函数不同向，须按 §8 的敏感度定优先级。

**环境共因域有一手锚**：Llama3 §3.3.4 记录「diurnal 1-2% throughput variation based on time-of-day ... higher mid-day temperatures impacting GPU dynamic voltage and frequency scaling」（[Grattafiori et al., 2024](../references.md)，arXiv:2407.21783，[A]）——**午间高温经 DVFS 同时压低一批卡的频率**，这是「同一冷却/环境域内相关」的实测形态：它不杀卡（不进 $\lambda_{\mathrm{dom}}$ 的故障率），但让整域同时变慢，进的是 $L_{\mathrm{strag}}$ 而非 $L_{\mathrm{restart}}$ 。**读数**：相关故障域有两个出口——致死（域事件率）与致慢（域级 straggler），编排动作不同（前者 cordon/drain/replace，后者降频观察/散热干预），不要把昼夜吞吐波动当硬件故障去隔离节点。

**完全相关极端**（命题 1 的边界反例）：若整个作业的 $d_{\mathrm{job}}$ 张卡落在同一个尺寸为 $d_{\mathrm{job}}$ 的域里（如单 facility 单冷却回路），有效独立单元数是 1 而不是 $d_{\mathrm{job}}$ ， $\mathrm{MTBF}$ 等于域事件间隔，**与卡数无关**——规模律彻底失效。这解释了为什么 facility 级事件（电厂、冷却）虽然罕见却必须单列：它一次杀掉整个 fleet，备机池与 checkpoint 都救不回来（备机也在同一 facility）。

**Monte Carlo 对照**（§3 代码的域对照段）：8 卡 = 2 域 × 4 卡， $\lambda_{\mathrm{ind}}=0.1$ /卡、 $\lambda_{\mathrm{dom}}=0.05$ /域。理论 $\lambda_{\mathrm{job}}=8\times 0.1+2\times 0.05=0.9$ /s、 $E[Y]=1.11111$ s；20 万样本经验 1.10918 s（相对误差 0.173%）。**若误用独立模型**（只算 $8\times 0.1=0.8$ ）会预测 $E[Y]=1.25$ s——故障率低估 11.1%、MTBF 高估 12.5%。这就是「独立假设失效多少」的最小可复算见证。

> **坑**：用独立模型估 fleet MTBF 后直接配备机池与 SLO。触发条件：把 $M_1/n_{\mathrm{GPU}}$ 当唯一故障率来源，忽略域事件与常数项；现象：备机池按低估的 drainage 率配置，一次机架配电事件同时 drain 16 节点，备机瞬间穿底（§7 的 $P(\text{缺口})$ 从 2% 跳到 37% 量级），作业排队等修复， $R_{\mathrm{eff}}$ 暴涨；规避：域事件须按「一次杀 $k_{\mathrm{dom}}$ 卡」计入 drainage 的**批量到达**，备机池容量按批量尾而非单卡泊松尾配（本章 §7 按单事件计算，批量情形须另加 $k_{\mathrm{dom}}/8$ 节点的同时占用）。另注：NVSentinel 的熔断（5 分钟窗内 cordon 达 50% 节点即跳闸，3.4 讲过）正是为「相关误报」设的安全阀——监控侧集体异常与硬件洪水在信号上长得一样，熔断区分两者。

## 5. Goodput 分解：四项损失互不相交

机群的「有效训练时间 >90%」这个数，剩下的不到 10% 被谁吃掉了？本节把墙上时间切成五段，给出四项损失的归一化表达式，并证明它们互不重叠。

**定义**（goodput，按时间占比定义）：所谓 goodput $G$ ，是指**有效训练时间占墙上时间的比例**。一手定义两家相同：MegaScale 逐字「the number of iterations multiplied by the iteration training time, divided by the total training time」（[Jiang et al., 2024](../references.md)，arXiv:2402.15627，[B]，§6.3）；ByteCheckpoint 的 ETTR 逐字「the ratio between the productive training time and the wallclock time of a job」（[Wan et al., 2024](../references.md)，arXiv:2407.20143，[A]，NSDI 2025 + ByteDance-Seed/ByteCheckpoint v0.0.3，§1；转引 MegaScale 定义）。**区别于 inference $\mathcal{G}$ **（per-GPU goodput，req/s/GPU，attainment 约束下）与 MFU（算力利用率，实际 FLOPs / 峰值 FLOPs，定义见 training 4.4 §5）： $G$ 管「时间有没有在用」，MFU 管「用的时候算得满不满」，两个维度不可混（3.4 §8 已辨析，本章直接用）。

**路线**（五步）：先把墙上时间按事件类型切成互不相交的五段；再把每段归一化成占比；然后证明四项损失两两不重叠（命题 4）；接着与 training 7.4 式 (3) 核对确认无重复计；最后代入本章前提算到底。关键一步是**「故障损失」在本章窄指丢失工作的重算，不含恢复六环**——后者单列为「重启」项，这是避免 $R$ 双计的全部机关。

$$
G = 1 - L_{\mathrm{ckpt}} - L_{\mathrm{lost}} - L_{\mathrm{restart}} - L_{\mathrm{strag}} \qquad (7)
$$

$$
L_{\mathrm{ckpt}}=\frac{\delta_0}{\tau_{\mathrm{ckpt}}}, \quad L_{\mathrm{lost}}=\frac{\tau_{\mathrm{ckpt}}/2}{\mathrm{MTBF}}, \quad L_{\mathrm{restart}}=\frac{R}{\mathrm{MTBF}}, \quad L_{\mathrm{strag}}=\frac{\varphi\thinspace\varepsilon}{1+\varphi\thinspace\varepsilon} \qquad (8)
$$

**符号**： $\delta_0$ = 单次存档 GPU 可见停顿（staging 段，3.3 讲过）； $\tau_{\mathrm{ckpt}}$ = 存档间隔； $R$ = 恢复六环总成本（3.4 式 (2)，**不含丢失工作重算**）； $\varphi$ = 至少有一个 rank 变慢的 step 占比； $\varepsilon$ = 这些 step 的相对拉长幅度。四项均为无量纲占比（说明 4：「−重启」是 $R/\mathrm{MTBF}$ 不是 $R$ 秒）。先代入本章前提看量级（完整表见本节末）： $L_{\mathrm{ckpt}}=0.3/77.506=0.3871\text{％}$ 、 $L_{\mathrm{restart}}=295/10012=2.9465\text{％}$ ——**重启项是存档项的 7.6 倍**，这个比值决定了后面全部优化优先级。

**命题 4**（四项损失的时间轴 disjoint）：把墙上时间划为「有效推进 / 存档停顿窗 / 丢失工作重算窗 / 恢复六环窗 / straggler 拉长窗」五段，则式 (8) 四项对应的时段两两不交，且 $G$ 恰为有效推进段占比。**证明**（路线：逐对检查时间轴归属，三组关键不交 + 一组边界声明）。

其一，**恢复窗与重算窗不交**：故障发生后先走恢复六环（检测→定位→隔离→替换→重载→重建连接），作业此时**不推进训练**；六环结束后才从 checkpoint 追平，重算窗开始。两段时间先后相接、不重叠（3.4 §7 已说清：「追平 <15 min」含重算，不是纯 $R$ ）。

其二，**存档停顿窗与 straggler 拉长窗不交**：存档停顿窗内 GPU 在做 D2H 拷贝、**不执行训练 step**；straggler 拉长窗的定义是「训练 step 在执行但被最慢 rank 拖长」。一个 step 不可能既在执行又不在执行。

其三，**重算窗与 straggler 拉长窗不交**（按定义划分）：重算窗按「墙上时间中用于追平已丢失进度的那一段」整体计入 $L_{\mathrm{lost}}$ ，该段内即便也有 straggler，不再二次扣 $L_{\mathrm{strag}}$ ； $L_{\mathrm{strag}}$ 只统计**正常推进段**内的拉长。这是定义级划分，不是物理必然——须显式声明，否则实现会双计。代价是一阶近似： $L_{\mathrm{lost}}=(\tau/2)/\mathrm{MTBF}$ 按理想 step 时长折算丢失的**工作量**，重算窗内若也有 straggler，其墙上时间会被低估，漏掉的交叉项量级为 $L_{\mathrm{strag}}\times L_{\mathrm{lost}}=0.0019$ 个百分点（代入本章前提），可忽略但须知道它存在。

其四，边界声明：计划内维护、评测、数据管线等待、调度排队等**不在四项之内**，它们归「其他损失」，本章教学模型不计（§8 与一手 >90% 核对时须声明此缺口）。证毕。∎

**与 training 7.4 式 (3) 核对**（前面给过，不重推）。式 (3) 的浪费率 $C(\tau)=\delta_0/\tau+(\tau/2+R)/\mathrm{MTBF}$ 恰等于本章前三项之和：

$$
C(\tau_{\mathrm{ckpt}}) = L_{\mathrm{ckpt}} + L_{\mathrm{lost}} + L_{\mathrm{restart}} \qquad (9)
$$

所以 $G = 1 - C(\tau_{\mathrm{ckpt}}) - L_{\mathrm{strag}}$ 。在最优间隔 $\tau_{\mathrm{ckpt}}=T^{\ast}$ 处， $C(T^{\ast})=\sqrt{2\delta_0/\mathrm{MTBF}}$ （training 7.4 §6 表），且 $L_{\mathrm{ckpt}}=L_{\mathrm{lost}}$ （最优条件的一阶后果：存档开销与丢失工作各占一半）。代入本章前提验算： $\sqrt{2\times 0.3/10012}=0.7741\text{％}$ ，而 $0.3871\text{％}+0.3871\text{％}=0.7742\text{％}$ （末位舍入差），加 $R/\mathrm{MTBF}=2.9465\text{％}$ 得前三项和 3.7206%——核对闭合。**核对是 disjoint 的验算手段**：若你算出的前三项之和不等于 $C(T^{\ast})$，说明某项重复或漏了。

> **坑**（ $R$ 双计）：触发条件：把 training 7.4 式 (3) 的 $C(\tau)$ 整项当「故障损失」扣一次，又单列 $R/\mathrm{MTBF}$ 扣第二次；现象： $R$ 被计两次，本章前提下多扣 2.95 个百分点， $G$ 从 96.28% 误算成 93.33%；规避：式 (9) 是硬核对—— $C$ 已含 $R$ ，二者只能取其一。同理，「故障损失」一词在本书不同章含义不同：training 7.4 式 (3) 的「故障损失」含 $R$ ，本章式 (7) 的 $L_{\mathrm{lost}}$ 不含 $R$ ，引用时必须说明统计方式。

**straggler 项的推导**（max 语义见 gpu 9.3 §7）。同步集合的完成时间取各 rank 最大值，所以一个慢 rank 拉长整个 step。设正常 step 时长 $t_0$ ，占比 $\varphi$ 的 step 至少有一个 rank 慢 $\varepsilon$ （相对），则这些 step 时长 $t_0(1+\varepsilon)$ ，平均 step 时长 $\bar{t}=t_0(1+\varphi\varepsilon)$ 。straggler 拉长窗占墙上时间的比例（只算正常推进段内的拉长部分）：

$$
L_{\mathrm{strag}}=\frac{\bar{t}-t_0}{\bar{t}}=\frac{\varphi\varepsilon}{1+\varphi\varepsilon} \qquad (10)
$$

代入教学值 $\varphi=0.05$ 、 $\varepsilon=0.10$ ： $L_{\mathrm{strag}}=0.005/1.005=0.4975\text{％}$ 。**$\varphi$ 本身随规模扩**：若每卡每 step 独立地以概率 $q$ 变慢，则 $\varphi=1-(1-q)^{d_{\mathrm{job}}}$ ，小 $q$ 下 $\approx d_{\mathrm{job}}\cdot q$ ——与命题 1 的率相加结构相同（这是概率的并集，不是故障率，但同样随规模线性）。代入 $q=3\times 10^{-6}$ 、 $d_{\mathrm{job}}=16384$ ： $\varphi=0.04796$ （线性近似 0.049152，差 2.4%）。实测锚点：MegaScale CUDA event heat-map 揭示约 0.5% 机器显著慢，剔除某台 forward 慢约 10% 的 host 后 MFU +0.7%（[B]，§5.1/§6.3）——与本章 0.5% 量级的 $L_{\mathrm{strag}}$ 相容。

**本章前提全代入**（ $\delta_0=0.3$ s、 $\tau_{\mathrm{ckpt}}=T^{\ast}=77.506$ s、 $\mathrm{MTBF}=10012$ s、 $R=295$ s、 $\varphi=0.05$ 、 $\varepsilon=0.10$ ）：

| 项 | 表达式 | 值 | 来源 |
| --- | --- | --- | --- |
| $L_{\mathrm{ckpt}}$ | $\delta_0/T^{\ast}$ | 0.3871% | 式 (8)， $\delta_0$ 见 3.3 |
| $L_{\mathrm{lost}}$ | $(T^{\ast}/2)/\mathrm{MTBF}$ | 0.3871% | 式 (8)，均匀故障位置见 training 7.4 |
| $L_{\mathrm{restart}}$ | $R/\mathrm{MTBF}$ | 2.9465% | 式 (8)， $R=295$ s 见 3.4 式 (2) |
| 前三项和 | $C(T^{\ast})=\sqrt{2\delta_0/\mathrm{MTBF}}$ | 0.7741% + 2.9465% = 3.7206% | 式 (9) 核对 ✓ |
| $L_{\mathrm{strag}}$ | $\varphi\varepsilon/(1+\varphi\varepsilon)$ | 0.4975% | 式 (10) |
| $G$（四项，备机充足） | 式 (7) | **95.7819%** | 本章教学模型 |
| $G'$（三项，straggler 归 MFU） | $1-C(T^{\ast})$ | 96.2794% | 第二种统计方式，见下 |

**读数**： $R$ 项（2.95%）是四项里的绝对大头，占全部损失的 69.9%；丢失工作只有 0.39%。**编排优化的主攻方向是压 $R$ ，不是压 $\tau_{\mathrm{ckpt}}$ **（3.4 §7 已给此结论，本章把它放进完整分解里定量确认）。

> **说明**（ $G$ 与 MFU 的配对规则，不能双扣）：straggler 拉长既可以从 $G$ 扣（方式一，本章式 (7)），也可以留在实测 MFU 里（方式二， $G'=1-C(T^{\ast})$ ）。**两者只能选一个**：方式一须配「无 straggler 的理想 MFU」，方式二配实测 MFU。若 $G$ 扣了 $L_{\mathrm{strag}}$ 又乘实测 MFU，straggler 被扣两次。两种方式在一阶近似下等价，精确差是交叉项 $L_{\mathrm{strag}}\times(L_{\mathrm{ckpt}}+L_{\mathrm{lost}}+L_{\mathrm{restart}})=0.0185$ 个百分点（代入本章前提），量级可忽略但必须声明用哪一种。

```text
Goodput 时间轴分解（本章统一锚点设定，备机充足；损失段放大 10 倍显示）

墙上时间 W = 100%
|##########################################################|....|
|<------------ 有效推进 G = 95.7819% ---------------------->|损失|
                                                             4.2181%
                                                             |
                     放大 10 倍（下图总宽 = 4.2181% 的 10 倍）
                     |----------------------------------------|
                     |#####|#####|##########################|##|
                     |ckpt |lost |       restart            |str|
                     |0.387|0.387|        2.9465            |0.498|
                     |-----|-----|--------------------------|-----|
                       9.2%  9.2%          69.9%            11.8%
                       <- 占四项损失合计的份额（非占 W） ->

  disjoint 核对（命题 4 / 式 (9)）：
    ckpt + lost = 0.7741% = C(T*) 的存档半（training 7.4 式 (3) 第一项 + 丢失工作）
    restart     = 2.9465% = R/MTBF 单列，**不得再进 C(T*)**（否则双计）
    strag       = 0.4975% = phi*eps/(1+phi*eps)，只统计正常推进段
  未计入四项：计划维护 / 评测 / 数据等待 / 调度排队（§8 与一手 >90% 核对须声明此缺口）
```

## 6. Fleet 聚合：多作业加权与利用率的边界

一个 fleet 上跑着 8 卡的小作业和 16384 卡的大作业，fleet goodput 是两者的平均吗？不是——**按作业数平均会系统性高估**，因为大作业吃掉的 GPU·时间多得多。

**定义**（fleet goodput，GPU·时间加权）：设 fleet 上作业 $j$ 占 $d_j$ 张卡、墙上时间 $W_j$ 、有效时间占比 $G_j$ ，则

$$
G_{\mathrm{fleet}}=\frac{\sum_j d_j\thinspace W_j\thinspace G_j}{\sum_j d_j\thinspace W_j} \qquad (11)
$$

**符号**： $d_j$ = 作业 $j$ 的 GPU 数； $W_j$ = 作业 $j$ 的墙上时间；分子是有效 GPU·时间，分母是总 GPU·时间。代入一个最小例（同墙上时间 $W$ ）：8 卡作业 $G=0.99$ 、16384 卡作业 $G=0.90$ ，则 $G_{\mathrm{fleet}}=(8\times 0.99+16384\times 0.90)/16392=0.900044$ ——几乎就是大作业自己的 0.90，小作业的 0.99 只贡献了 0.0044 个百分点。

**命题 5**（加权方式唯一）：若 fleet goodput 定义为「有效 GPU·时间 / 总 GPU·时间」，则式 (11) 是唯一正确的聚合，作业数平均 $\frac{1}{J}\sum_j G_j$ 只在所有 $d_j W_j$ 相等时才与之重合。**证明**（一步）：由定义，分子分母同乘展开即式 (11)；作业数平均给每个作业权重 $1/J$ 而非 $d_j W_j/\sum d_k W_k$ ，两者相等当且仅当权重全同。证毕。∎

**边界反例**（两作业，同墙上时间）：作业 A 占 8 卡、 $G_A=0.99$ ；作业 B 占 16384 卡、 $G_B=0.90$ 。GPU·时间加权 $G_{\mathrm{fleet}}=(8\times 0.99+16384\times 0.90)/16392=0.900044$ ；作业数平均 $(0.99+0.90)/2=0.945$ 。**高估 4.50 个百分点**。三作业例（64 卡 0.97 / 512 卡 0.95 / 16384 卡 0.90）：加权 0.901774 vs 作业数平均 0.94，高估 3.82 pp。读数：**fleet goodput 由最大作业主导**，小作业再健康也拉不动大盘——这与 §5「 $R$ 主导损失」是同一条规律在两个层级上的表现。

> **说明**（三个 fleet 量、三种权重，不能混）：本章式 (11) 的 $G_{\mathrm{fleet}}$ 按 **GPU·时间**加权，分子是**有效**训练 GPU·时间；7.3 式 (3) 的 $`\bar{u}_{\mathrm{fleet}}`$ 同按 GPU·时间加权，但分子是 **busy** GPU·时间（SM activity 积分）；8.1 式 (2) 的 $`\mathrm{MFU}_{\mathrm{fleet}}`$ 按**峰值算力** $n_j P_{\mathrm{peak},j}$ 加权，分子是有效 FLOPs 率。三者结构相同（都是「分子求和 / 分母求和」的加权平均，不是简单平均），但**分子物理量与权重各不同**：busy ⊇ 有效（恢复窗内卡可能在忙但不产出），峰值权重与卡数权重在异构 fleet 上分歧（8.1 反例：卡数加权高估约 1 pp）。这里聚的是 $G$ ，另两个量的聚合见 7.3 与 8.1。

**多作业 fleet 的故障率怎么算**（说明 2 的展开）。fleet 里任意一处故障的事件率是 $\sum_j d_j\lambda_{\mathrm{ind}}+n_{\mathrm{dom}}^{\mathrm{fleet}}\lambda_{\mathrm{dom}}+\ldots$ ，但**这个率不能直接乘 $R$ 去算 fleet 损失**：小作业故障只重启它自己（损失 $d_j\cdot R$ 的 GPU·时间），大作业故障损失 $d_{\mathrm{job}}\cdot R$ 。正确做法是逐作业算 $G_j$ 再按式 (11) 加权。**反例**：把 fleet 事件率 $10^{-4}$ /s 乘 $R=295$ s 得 2.95% 损失，再套到所有作业上——这等于假设每次故障都重启整个 fleet，对 8 卡小作业高估了 2048 倍。

**$G$ 与 $u_{\mathrm{GPU}}$ 的分界**（与 7.3 / 8.1 衔接，不重推利用率计算）。 $u_{\mathrm{GPU}}$ （SM activity 等，8.1 指标族）回答「卡是否在忙」； $G$ 回答「忙的时间是否有用」。三者关系要说清：

| 量 | 问的问题 | 混部离线填空的影响 | 故障重启的影响 |
| --- | --- | --- | --- |
| $u_{\mathrm{GPU}}$ | 卡忙不忙（SM activity） | 升（离线把空闲填满） | 降（恢复窗内卡空转） |
| $G$ | 忙的时间有没有推进训练 | **不变**（离线时间不算训练有效时间） | 降 |
| MFU | 推进时算得满不满 | 不适用（离线是另一作业） | 降（重算段算力利用率低） |

**关键读数**：混部提的是 $u_{\mathrm{GPU}}$ ，不是 $G$ 。把离线作业填进在线空闲（7.1 reclaim）能让监控报表上的利用率从 23% 涨到 60%（企业披露，7.1 讲过），但训练作业的 goodput 一点没变——那些 GPU·时间本来就不属于训练。**不要把 $u_{\mathrm{GPU}}$ 的提升当 $G$ 的提升汇报**，两者分子不同。8.3 的成本计算会用到这个分界：固定成本摊薄看 $u_{\mathrm{GPU}}$ ，训练产能看 $G$ 。

## 7. 容量 headroom、备机池与可靠性 SLO

备机备 6 台还是 10 台，差多少 goodput？3.4 已给期望占用命题 $E[n_{\mathrm{occ}}]=\Lambda T_{\mathrm{repair}}$ （前面证过，不重证）；本节把**备机缺口翻译成等待时间、再翻译成 goodput 损失**，并给出 SLO 反解的最小备机数。

**路线**（四步）：先引用备机期望与泊松尾；再建「缺口 → 等待」模型，把等待加进 $R$ 得 $R_{\mathrm{eff}}$ ；然后代入式 (7) 算 $G$ 随 $n_{\mathrm{spare}}$ 的曲线；最后用 SLO 目标反解最小备机数与成本。关键一步是第二步：**备机不足不产生新故障，它把已有故障的恢复时间拉长**——所以它进的是 $L_{\mathrm{restart}}$ ，不是故障率。

**缺口等待模型**（教学模型，显式声明假设）：设节点修复/重供给时间 $T_{\mathrm{repair}}$ ， $n_{\mathrm{spare}}$ 台备机并行修复，修复完成近似为率 $\mu_{\mathrm{rep}}=n_{\mathrm{spare}}/T_{\mathrm{repair}}$ 的泊松过程；由指数无记忆性（命题 2），缺口发生时等到下一台备机释放的期望时间为 $1/\mu_{\mathrm{rep}}=T_{\mathrm{repair}}/n_{\mathrm{spare}}$ 。于是

$$
R_{\mathrm{eff}} = R + E[W_{\mathrm{spare}}], \qquad E[W_{\mathrm{spare}}]=\Pr(n_{\mathrm{occ}} \gt n_{\mathrm{spare}})\cdot\frac{T_{\mathrm{repair}}}{n_{\mathrm{spare}}} \qquad (12)
$$

**符号**： $n_{\mathrm{occ}}$ = 被占用备机数（泊松，均值 $\Lambda T_{\mathrm{repair}}$ ，3.4 式 (1)）； $R$ = 六环恢复成本（备机充足时）； $E[W_{\mathrm{spare}}]$ = 备机等待的期望贡献。**假设声明**：修复完成泊松化是教学近似（真实修复时间分布非指数、且备机释放与故障到达相关）；式 (12) 给的是量级与方向，不是精确排队解。注意： $R_{\mathrm{eff}}$ 仍不含丢失工作重算（命题 4 的 disjoint 保持）。

> **说明**（fleet 规模与 $\Lambda$ 的关系）：本章前提是 **16384 GPU / 2048 节点**（与 3.3 / 3.4 / training 7.4 的 405B 一档相同），而 8.1 与 7.3 的指标/利用率计算用 **4096 GPU / 512 节点**——两群 fleet 规模不同， $\Lambda$ 随节点数扩，本章 $\Lambda=1$ 节点/h、8.3 的 24 节点 fleet 取 $\Lambda=0.1$ 节点/h，台数随规模变。 $T_{\mathrm{repair}}=4$ h 是节点修复工艺时间、与 fleet 规模无关，故三章同取。跨章核对可比的是**结构**（期望线性、SLO 要分位数），不是绝对台数。

代入本章前提（ $\Lambda=1$ 节点/h、 $T_{\mathrm{repair}}=4$ h，3.4 教学值； $E[n_{\mathrm{occ}}]=4$ ）：

| $n_{\mathrm{spare}}$ （节点） | $P(n_{\mathrm{occ}} \gt n_{\mathrm{spare}})$ | $E[W_{\mathrm{spare}}]$ （s） | $R_{\mathrm{eff}}$ （s） | $L_{\mathrm{restart}}$ | $G$ （四项） | SLO $G\ge 95\text{％}$ | 备机成本（USD/h） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 37.116% | 1336.2 | 1631.2 | 16.292% | 82.436% | FAIL | 64 |
| 6 | 11.067% | 265.6 | 560.6 | 5.599% | 93.129% | FAIL | 96 |
| 8 | 2.136% | 38.5 | 333.5 | 3.331% | 95.398% | **PASS** | 128 |
| 10 | 0.284% | 4.1 | 299.1 | 2.987% | 95.741% | PASS | 160 |
| 12 | 0.027% | 0.3 | 295.3 | 2.950% | 95.779% | PASS | 192 |

（备机成本按教学租金 2 USD/GPU-hour × 8 GPU/节点，inference 9.1 教学价，非市场报价。）

**读数三条**。其一，**期望占用 4 台，但备 4 台远远不够**：缺口概率 37%， $G$ 掉到 82.4%。期望是均值，SLO 要的是尾（3.4 §5 已给此结论，本章把它折成 goodput）。其二，**边际收益递减**：6→8 台涨 2.27 pp，8→10 台涨 0.34 pp，10→12 台只涨 0.04 pp。其三，**备机等待可以超过六环本身**： $n_{\mathrm{spare}}=4$ 时 $E[W]=1336$ s 是 $R=295$ s 的 4.5 倍——此时「压 $R$ 六环」的优化完全被备机缺口淹没，先配备机再谈压 $R$ 。

**可靠性 SLO 与 error budget**。定义 SLO 三元组： $G$ 目标（如 $G\ge 95\text{％}$ ，滚动 30 天窗口）、恢复时间分位（如 $R_{\mathrm{eff}}$ 的 p95 $\le$ 某阈值）、备机缺口概率上界。**error budget** = $1-G_{\mathrm{target}}$ ，是可损失的总预算，须分配给四项：

$$
1-G_{\mathrm{target}} \ge L_{\mathrm{ckpt}}+L_{\mathrm{lost}}+L_{\mathrm{strag}}+\frac{R_{\mathrm{eff}}}{\mathrm{MTBF}} \qquad (13)
$$

代入 $G_{\mathrm{target}}=0.95$ ：预算 5.0%；固定三项（ckpt 0.3871% + lost 0.3871% + strag 0.4975%）= 1.2716%；留给重启的预算 3.7284%，反解 $R_{\mathrm{eff}}\le 0.037284\times 10012=373.3$ s。查上表： $n_{\mathrm{spare}}=8$ 给 $R_{\mathrm{eff}}=333.5$ s ✓， $n_{\mathrm{spare}}=6$ 给 560.6 s ✗。**SLO 反解的最小备机数是 8 节点（64 GPU）**，不是期望占用的 4 节点。这就是「SLO 要分位数、期望只是下界」的完整决策链。

**headroom 的三层分类**（与 8.3 容量规划衔接，本章只给分类不重推容量计算）：

| headroom 层 | 用途 | 本章/兄弟章出处 | 是否进 $G$ |
| --- | --- | --- | --- |
| 备机池（hot spare） | 故障即时替换，压 $E[W_{\mathrm{spare}}]$ | 3.4 §5 + 本章式 (12) | 进（经 $R_{\mathrm{eff}}$ ） |
| 弹性余量 | 在线负载突发/实例故障吸收 | inference 8.5 $u_{\max}=0.8$ （本书记 $u_{\mathrm{quota}}$ ） | 不进训练 $G$ （serving 侧） |
| 拓扑/碎片余量 | gang 可放置性、 rail 对齐 | 2.1 / 2.3 / 7.3（FGD 碎片） | 间接（排队等待进 $R_{\mathrm{eff}}$ ） |

三层不可互相挪用：把备机池当弹性余量借给在线（7.1 混部 reclaim 的诱惑），故障时就无备机可顶， $G$ 按上表掉档。**编排纪律**：备机池要么专用 taint 隔离，要么只借给**可即时抢占**的离线作业（抢占延迟须远小于 $T_{\mathrm{repair}}$ ），不能借给有 checkpoint 代价的训练作业（抢占它等于制造一次新故障）。

## 8. 一手锚对照与 fleet goodput 优化决策

教学模型算出 $G=95.78\text{％}$ ，论文说 >90%——矛盾吗？不矛盾，但必须把统计方式的差说清，否则就是拿教学数当实测数。

**三家实测锚点**（全部引论文，注明统计方式）：

| 来源 | 数字 | 说明 | 证据 |
| --- | --- | --- | --- |
| MegaScale §6.3 | >90% effective training time | 迭代数 × 迭代时间 / 总时间；175B @12288 GPU | [B]，arXiv:2402.15627，无官方 repo |
| MegaScale §6.3 | 检测+诊断平均 <10 min；从最近 checkpoint 追平 <15 min | **追平含重算**，不是纯 $R$ （3.4 §7 说明） | [B] |
| MegaScale abstract | 55.2% MFU @12288 GPU（1.34× vs Megatron-LM） | **算力利用率，不是 $G$ ** | [B] |
| MegaScale §6.3 | >90% 异常自动检测定位恢复；straggler 约 0.5% 机器显著慢；剔除慢 host MFU +0.7% | 自动化率与 straggler 一手 | [B] |
| Llama3 §3.3.4 | >90% 有效训练时间；466 次中断仅 3 次人工（99.4% 自动） | 54 天 / 16384 卡窗口 | [A]，arXiv:2407.21783 |
| Unicron §2.2/§1 | top 5% 资源密集任务异常终止率 43.4%；transient faults 73%；hardware faults 37% 需 node drainage | 任务级终止率，**不是时间占比** | [B]，arXiv:2401.00134 |
| Unicron §1/§2.2 | 人工恢复 downtime **68 min（256 H800 GPT-3 Megatron 恢复路径例）**：30 hang（all-reduce timeout）+ 9 resubmit + 14 env/CUDA + 15 recompute | recompute 15 min 属丢失工作，非纯 $R$ ；**场景是 256 H800，非下方 128-GPU** | [B] |
| Unicron §1 | 效率最高 **1.9×（128-GPU 部署试验床）**；128-GPU 集群 MTBF「a day to a week」 | **三数三场景**：68 min=256 H800 恢复例、1.9×=128-GPU 试验床、MTBF day-week=128-GPU 集群统计，逐行带条件不能横比 | [B] |
| Unicron | 「仅 2% downtime 可致 3 倍以上吞吐损失」 | 论文的说法，含重启后重算与调度放大 | [B] |

**统计方式的差**（本章教学 $G$ 与一手 >90% 的核对）：本章式 (7) 只含四项损失，**不含**计划内维护（47/54 天）、评测、数据管线等待、调度排队、以及 §4 的域相关额外暴露。教学 $G=95.78\text{％}$ 高于观测 >90% 是**模型缺口使然，不是模型更准**。方向上相容：把 §4 的分散放置代价（512 域时 $G$ 掉到 88.68%）与未计入项加上，落到 90% 附近完全合理。**不要把 95.78% 当实测值引用**，也不要把 55.2% MFU 当 $G$ 引用（两个维度，3.4 §8 已辨析）。

**规模律的跨 fleet 量级对照**（说明 1 的又一见证）：Unicron §1 给 128-GPU 集群 MTBF「ranging from a day to a week」（[B]）。把本章 $M_1$ 外推到 128 卡得 $M_1/128=1.64037\times 10^{8}/128\approx 1.282\times 10^{6}$ s ≈ **14.8 天**——与「1 到 7 天」**同数量级（天到周）但偏长约 2 到 15 倍**。差异来源可定位： $M_1$ 折算自 Llama3 405B 的 H100 fleet 且含计划内维护与软件中断，Unicron 是 H800 GPT-3 负载、硬件代际与成因构成都不同。**所以 $M_1$ 不能跨 fleet 代入**：规模律给的是「同一 fleet 内随卡数怎么缩」，不是「跨 fleet 的绝对 MTBF 预测器」。这是「精确 under 模型、 $\approx$ 来自模型-现实差」的第二个实测见证（第一个是 §4 的域相关）。

Unicron 的「2% downtime → 3× 吞吐损失」须单独说明统计方式：本章一阶模型 $G=1-R/\mathrm{MTBF}$ 是**线性**计算，2% downtime 对应 2% 损失，解释不了 3×。论文的 3× 含一阶模型之外的放大（重算、重排队、人工介入、调度碎片），引用时必须带「论文的说法，含二阶放大」限定，**不可用本章线性计算去复现或反驳它**。

**优化决策表**（本章前提基线： $n_{\mathrm{spare}}=6$ 、 $R=295$ s、128 域集中放置、 $\varphi=0.05$ 、 $\delta_0=0.3$ s， $G=93.129\text{％}$ ；每行单独施加一个杠杆）：

| 杠杆 | 机制 | $G$ 变化 | 增益（pp） | 代价 / 前置 |
| --- | --- | --- | --- | --- |
| 备机 6→10 节点 | 压 $E[W_{\mathrm{spare}}]$ （式 (12)） | 93.129% → 95.741% | **+2.612** | +64 USD/h（4 节点 × 8 × 2） |
| 压 $R$ 六环 295→147.5 s | InPlaceRestart + 本地存档（3.4 §7） | 93.129% → 94.602% | **+1.473** | 须节点健康故障、JobSet alpha gate |
| 放置分散 128→256 域 | 域暴露翻倍（式 (5)） | 93.129% → 91.638% | **−1.491** | 须避免；与 rail 对齐冲突时权衡 |
| 放置分散 128→512 域 | 域暴露 4 倍 | 93.129% → 88.679% | **−4.450** | 须避免 |
| 治 straggler $\varphi$ 0.05→0.01 | 检测+隔离（3.4 §6） | 93.129% → 93.527% | +0.398 | 误隔离风险，须多信号佐证 |
| 压 $\delta_0$ 0.3→0.15 s | 更快 staging（3.3） | 93.129% → 93.356% | +0.227 | 存储路径带宽，收益最小 |
| 备机 + 压 $R$ 同时 | 两项作用于 $R_{\mathrm{eff}}$ 的不同加项 | 93.129% → 97.214% | **+4.085** | 恰等于两单独增益之和 |

**决策读数**。其一，**备机与压 $R$ 可加**：因为 $R_{\mathrm{eff}}=R_{\text{六环}}+E[W_{\mathrm{spare}}]$ 本身是 disjoint 和（命题 4 的延伸），两个杠杆各压一项，增益严格相加（+2.612 + 1.473 = +4.085，重算闭合）。**但「压 $R$ 」与「备机 6→8」不可重复申报**——若压 $R$ 的手段本身就是加备机，那是同一个杠杆。其二，**放置是负向杠杆里最大的**：分散到 512 域一次性吃掉 4.45 pp，超过任何单项正向优化。编排层应先保证域集中（鸽笼下界），再谈其他。其三，**压 $\delta_0$ 收益最小**（0.227 pp），因为 $L_{\mathrm{ckpt}}$ 本来就只占 0.39%；把工程力气花在异步 checkpoint 上对 $G$ 的边际贡献远低于配备机。其四，**$\tau_{\mathrm{ckpt}}$ 已最优，偏离只亏**： $\tau=300$ s 时总浪费 4.545%（vs 最优 3.721%）， $G$ 掉 0.824 pp； $\tau=600$ s 掉 2.272 pp。

**备机投资的成本核对**（inference 9.1 教学价 2 USD/GPU-hour，非市场报价）：6→10 节点多花 64 USD/h，换回 2.612 pp 的 $G$ ，等效 $0.02612\times 16384=428.0$ GPU 的产能，按教学价值 855.9 USD/h，**净收益 791.9 USD/h、收益成本比 13.4**。6→8 节点（SLO 最小配置）多花 32 USD/h，换回 2.269 pp、等效 371.7 GPU、743.5 USD/h，比 23.2。**结论**：在 $G$ 主导损失的结构下，备机池是回报率最高的可靠性投资；8.3 会把这笔投资放进 fleet TCO 与 break-even 利用率里。

> **说明**：本章的决策顺序可以压成一句判据——**先看损失结构，再选杠杆**。按占四项损失的份额排： $L_{\mathrm{restart}}$ 占 69.9% 先治恢复（备机 + 压 $R$ ）， $L_{\mathrm{strag}}$ 占 11.8% 次之， $L_{\mathrm{ckpt}}$ 与 $L_{\mathrm{lost}}$ 各占 9.2% 最后才动 checkpoint 频率与间隔。注意这与 §4 的**故障成因**份额（独立卡 60% / 域事件 25% / 常数 15%）是两根不同的轴：成因轴决定「故障率怎么随规模与放置变」，损失轴决定「先优化哪个编排环节」，两者不可互相代入。反过来做（先上异步 checkpoint 再配备机）是把力气花在最小的项上。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 中断统计与 SDC 间接检出 | training 7.3 §2.4 |
| MTBF/浪费率/Young-Daly 与规模律关系 | training 7.4 |
| 恢复六环分解与备机期望占用 | 3.4 |
| checkpoint 编排与存档停顿 | 3.3 |
| XID/ECC 硬件诊断语义 | gpu 11.3 |
| straggler 的 max 语义 | gpu 9.3 §7 |
| 配电/交换拓扑与域边界物理来源 | gpu 10.1 / 2.3 |
| 容量规划与成本 | 8.3 |

## 总结

本章的心智模型：fleet 可靠性是率相加的结构——独立指数故障时钟取最小值仍是指数、率为各率之和，所以作业 MTBF = 单卡等效间隔 M1 除以卡数，16384 卡把约 5.2 年的单卡等效间隔缩到 2.8 小时；这是分布封闭性的推论而非经验拟合，任何新增独立失效通道都往总率上加一项。独立假设在故障域上失效：教学域尺寸下机架配电一次杀 128 卡，域事件按跨域数计入总率，跨域数有「每域放满」的鸽笼下界，分散到 512 域使 MTBF 掉 42.9%——拓扑放置省通信时间与域集中省故障率是两个不同向的目标。goodput 把墙上时间切成互不重叠的四项损失（存档停顿、丢失工作重算、恢复六环、straggler 拉长），重启项须归一化成 R/MTBF 且不得与 training 7.4 的浪费率双计；本章前提 G=95.78%，R 项占全部损失的 69.9%，所以主攻方向是压 R 而非压存档间隔，fleet 聚合则按 GPU·时间加权——两作业反例里作业数平均会高估 4.50 个百分点，混部提的利用率也不等于 goodput。备机池容量由 SLO 尾而非期望定：期望占用 4 台，但 G ≥ 95% 反解 R_eff ≤ 373.3 s 要求至少 8 台；备机缺口不产生新故障，它把已有故障的恢复时间拉长，所以先配备机再谈压 R 六环。下表汇总本章论断与数值，供查阅。

| 论断 | 结论 | 出处 |
| --- | --- | --- |
| 单卡等效间隔 $M_1=\mathrm{MTBF}\cdot d_{\mathrm{job}}\approx 1.64\times 10^{8}$ GPU·s ≈ 5.20 GPU·年；含软件/计划内，非纯硬件寿命 | 式 (1) + 说明 | §2、练习 1 |
| min-of-independent-exponentials：独立指数取最小仍指数，率相加、期望为率和之倒数（**精确 under 两假设**） | 命题 1、式 (2)(3) | §3、练习 2 |
| 规模律 $`\mathrm{MTBF}_{\mathrm{fleet}}=M_1/n_{\mathrm{GPU}}`$ 是命题 1 的推论；关系见练习 3 | 式 (4) | §3、说明 1/2 |
| 无记忆性 ⟺ 剩余寿命与役龄无关；磨损型寿命是边界反例，可检验 | 命题 2 | §3 |
| Monte Carlo：独立 $E[\min]$ 1.25037 vs 1.25000；域相关 1.10918 vs 1.11111（20 万样本） | §3/§4 代码 | §3、练习 4 |
| 域暴露率相加 $\lambda_{\mathrm{job}}=d\lambda_{\mathrm{ind}}+n_{\mathrm{dom}}\lambda_{\mathrm{dom}}+\lambda_{\mathrm{sw}}+\lambda_{\mathrm{plan}}$ ；跨域数下界 $\lceil d/k_{\mathrm{dom}}\rceil$ （鸽笼） | 命题 3、式 (5) | §4、练习 3 |
| 常数项使实际退化慢于纯 $1/d$ ：8 倍缩放后 MTBF 1440.6 s vs 预测 1251.5 s（高 15.1%） | 式 (6) | §4、练习 3 |
| 放置分散代价：128→256 域 MTBF 掉 20.0%、128→512 掉 42.9%；完全相关极端规模律失效 | §4 表 | §4、练习 3 |
| goodput 四项分解 $G=1-L_{\mathrm{ckpt}}-L_{\mathrm{lost}}-L_{\mathrm{restart}}-L_{\mathrm{strag}}$ ，四项时间轴 disjoint，重启项归一化 $R/\mathrm{MTBF}$ | 命题 4、式 (7)(8) | §5、练习 3 |
| 核对 $C(T^{\ast})=L_{\mathrm{ckpt}}+L_{\mathrm{lost}}+L_{\mathrm{restart}}$ ； $R$ 双计是坑 | 式 (9) | §5 坑注 |
| straggler $L_{\mathrm{strag}}=\varphi\varepsilon/(1+\varphi\varepsilon)$ ， $\varphi\approx d_{\mathrm{job}} q$ 随规模线性 | 式 (10) | §5 |
| 本章前提 $G=95.7819\text{％}$ （四项，备机充足）； $R$ 项占损失 69.9%；与一手 >90% 相容须声明模型缺口 | §5 表、§8 | §5、§8 |
| $G$ 与 MFU 配对二选一，不能双扣 straggler（交叉项 0.0185 pp） | §5 说明 | §5 |
| fleet 聚合按 GPU·时间加权，作业数平均高估 4.50 pp（两作业反例） | 命题 5、式 (11) | §6、练习 3 |
| $u_{\mathrm{GPU}}$ 管「忙不忙」、 $G$ 管「有用没用」；混部提前者不提后者 | §6 表 | §6、7.3 讲过 |
| 备机缺口经 $R_{\mathrm{eff}}=R+E[W_{\mathrm{spare}}]$ 进 $G$ ；期望占用 4 台但 SLO 要 8 台 | 式 (12)(13) | §7、练习 3 |
| SLO $G\ge 95\text{％}$ 反解 $R_{\mathrm{eff}}\le 373.3$ s、 $n_{\mathrm{spare}}\ge 8$ 节点 | 式 (13) + §7 表 | §7 |
| 杠杆排序：备机 +2.612 pp > 压 $R$ +1.473 > 治 straggler +0.398 > 压 $\delta_0$ +0.227；放置分散 −4.450 pp 须避免；备机与压 $R$ 可加 | §8 决策表 | §8 |
| 一手锚：MegaScale >90% / 55.2% MFU@12288 / 检测 <10 min / 追平 <15 min；Llama3 >90% / 99.4% 自动；Unicron 43.4% / 73% / 37% / 68 min（256 H800）/ 1.9×（128-GPU）/ MTBF day-week（128-GPU），三数三场景各带统计方式 | §8 表 | §8 |

## 练习

1.（计算 · [10]）规模律与两个缩放指数（式 (1)(4)，说明 3）。取 $M_1=1.6404\times 10^{8}$ GPU·s（式 (1) 的精确值 $M_1=\mathrm{MTBF}\times 16384=1.64037\times 10^{8}$，题给四位舍入；**若取三位舍入 $1.640\times 10^{8}$ 会算出 1251.2 s，与锚差 0.3 s，属舍入差非公式差**）、 $\delta_0=0.3$ s。(a) 求 $d_{\mathrm{job}}=16384$ 与 131072 的作业级 MTBF；(b) 求两档的 $T^{\ast}$ ；(c) 先预测「卡数 8 倍时 $T^{\ast}$ 缩到几分之一」再计算对照。校验：(a) 131072 档应恰为 16384 档的 1/8（精确值 1251.5 s，题给舍入值算得 1251.5 s）；(b) $T^{\ast}$ 比值应为 $\sqrt{8}\approx 2.828$ 而非 8；(c) 与 training 7.4 练习 3(b) 的校验锚一致。

2.（推导 · [20]）**证明命题 1**（min-of-independent-exponentials 封闭性）。(a) 写出事件 $\lbrace Y \gt t\rbrace$ 与 $\bigcap_i\lbrace X_i \gt t\rbrace$ 的等价性；(b) 用独立性把联合生存概率分解为乘积并合并指数，指出**哪一步用了独立性**；(c) 由生存函数积分求 $E[Y]$ ，验证 $n=1$ 时退化为 $1/\lambda$ ；(d) 边界反例：两卡完全相关（ $X_1=X_2\sim\mathrm{Exp}(\lambda)$ ），求 $Y$ 的分布与 $E[Y]$ ，说明乘积步骤为何失效。校验：(c) $n=1$ 特例与单卡 MTBF 一致；(d) 完全相关时 $Y=X_1$ 、 $E[Y]=1/\lambda$ 而非 $1/(2\lambda)$ ，有效独立单元数为 1。

3.（计算 · [30]）goodput 分解、fleet 加权与备机 SLO 完整计算（式 (7)-(13)）。本章前提 $\delta_0=0.3$ s、 $\mathrm{MTBF}=10012$ s、 $R=295$ s、 $\varphi=0.05$ 、 $\varepsilon=0.10$ 、 $\Lambda=1$ 节点/h、 $T_{\mathrm{repair}}=4$ h。(a) 算 $T^{\ast}$ 与四项损失，验证前三项和等于 $\sqrt{2\delta_0/\mathrm{MTBF}}+R/\mathrm{MTBF}$ （disjoint 核对）；(b) 两作业（8 卡 $G=0.99$ / 16384 卡 $G=0.90$）求 GPU·时间加权 $G_{\mathrm{fleet}}$ 与作业数平均，给出高估百分点；(c) 先预测「 $n_{\mathrm{spare}}$ 从 6 加到 8， $G$ 涨还是跌、涨多少量级」，再用式 (12) 算 $R_{\mathrm{eff}}$ 与 $G$ ；(d) 用式 (13) 反解 $G\ge 95\text{％}$ 的 $R_{\mathrm{eff}}$ 上界与最小 $n_{\mathrm{spare}}$ 。校验：(a) 四项和 + $G$ = 1（容差 $10^{-10}$）， $G=95.7819\text{％}$ （备机充足）；(b) 加权 0.900044 vs 平均 0.945，高估 4.50 pp；(c) $n_{\mathrm{spare}}=8$ 给 $R_{\mathrm{eff}}=333.5$ s、 $G=95.398\text{％}$ ；(d) $R_{\mathrm{eff}}\le 373.3$ s、最小 8 节点，与 §7 表逐数一致。

4.（代码 · [30]）Monte Carlo 验证独立与域相关（教学用，非优化实现）。**先写出预测**：(i) $n=8$ 、 $\lambda=0.1$ 的 $E[\min]$ ；(ii) 8 卡 = 2 域 × 4 卡、 $\lambda_{\mathrm{ind}}=0.1$ 、 $\lambda_{\mathrm{dom}}=0.05$ 的 $E[\min]$ ；(iii) 误用独立模型（忽略域）会把 MTBF 高估百分之几。再动手：(a) 用 `random.expovariate` 采样 20 万次验证 (i)，并对照 $t=0.5/1/2$ 的生存函数；(b) 把域时钟与卡时钟一起取 min 验证 (ii)；(c) 固定 seed 复现，容差按 $3/\sqrt{N}$ 定，报告相对误差；(d) 把域数从 2 扩到 4（ $\lambda_{\mathrm{dom}}$ 不变），先预测 $E[\min]$ 方向再跑。校验：(a) 理论 1.25000，20 万样本相对误差应 $\lt 0.5\text{％}$ ；(b) 理论 $1/0.9=1.11111$；(c) 独立模型预测 1.25 vs 真值 1.11111，高估 12.5%；(d) **域间独立 + 各过程指数假设下**率从 0.9 升到 1.0， $E[\min]$ 降到 1.0（域暴露率相加，命题 3）；**反例**：若 4 个域**两两配对完全相关**（1≡2、3≡4，**对间独立**，等效 2 个独立域），率仍 $0.8+2\times 0.05=0.9$ 、 $E[\min]$ 仍 1.11111（扩域数不增暴露）；若 4 域全相关（等效 1 域），率 $0.8+0.05=0.85$ 、 $E[\min]=1.17647$ 。**须先判域间独立性再套率相加**。

## 参考

- [Jiang et al., 2024](../references.md)：MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs，arXiv:2402.15627，[B]（key: megascale），无官方 repo，2026-11-29 核实——§6.3 effective training time 定义逐字（迭代数 × 迭代时间 / 总时间）、>90% 有效时间、>90% 异常自动恢复、检测+诊断 <10 min、追平 <15 min（含重算）。

  另披露 55.2% MFU @12288 GPU（1.34×）、straggler 约 0.5% 机器显著慢、剔除慢 host MFU +0.7%（§5/§8）
- [Grattafiori et al., 2024](../references.md)：The Llama 3 Herd of Models，arXiv:2407.21783，[A]（key: llama3），2026-11-29 核实——§3.3.4 中断统计（466/47/419、~78% 硬件、3 次人工、>90% 有效时间、58.7% vs Table 5 GPU 行 268/419≈64.0% 两个统计方式的差异照录不调和）、单 GPU 故障可重启整作业（§2 引用，统计不重推）
- [He et al., 2024](../references.md)：Unicron: Economizing Self-Healing LLM Training at Scale，arXiv:2401.00134，[B]（key: unicron），官方 code 未核实，2026-11-29 核实——top 5% 任务 43.4% 异常终止、transient 73%、hardware 37% 需 drainage、人工 68 min（30+9+14+15，**256 H800 GPT-3 Megatron 恢复路径例**）、**128-GPU 部署试验床**效率 1.9×、128-GPU 集群 MTBF「a day to a week」、「2% downtime → 3× 吞吐损失」（论文的说法含二阶放大）——**三数三场景逐行带条件不能横比**（§8，2026-11-30 逐字复核）
- [Wan et al., 2024](../references.md)：ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development，arXiv:2407.20143，[A]（key: bytecheckpoint），NSDI 2025，官方 repo ByteDance-Seed/ByteCheckpoint v0.0.3，2026-11-29 核实——§1 ETTR 逐字「the ratio between the productive training time and the wallclock time of a job」（§5 goodput 时间占比定义，转引 MegaScale 相同）；checkpoint 编排详 3.3（前面讲过，不重推）
- [NVIDIA, NVSentinel](../references.md)：NVIDIA/NVSentinel v1.33.0（key: nvsentinel-repo），教学参照+官方实现，2026-11-29 核实——熔断（5 分钟窗 cordon 达 50% 节点跳闸）作相关误报安全阀（§4 坑注，全链机制见 3.4，不重推）
- [Kubernetes, jobset](../references.md)：kubernetes-sigs/jobset v0.13.1（key: jobset-repo），教学参照+官方实现，2026-11-29 核实——failurePolicy.restartStrategy 三档（InPlaceRestart 压 $R$ 的前置，alpha gate 默认关）、290 pods/s @15k 节点（§8 决策表代价列，机制见 3.1）
- [NVIDIA, DCGM](../references.md)：NVIDIA DCGM 官方 docs（key: dcgm-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——health 分层与 poll 周期（ $R_{\mathrm{detect}}$ 来源，见 3.4，不重推）
- 纯文字指引（不挂链接）：training 7.3 §2.4（中断统计/SDC）、training 7.4 §6 式 (2)-(4) 与练习 3（MTBF/浪费率/Young-Daly/规模律关系）、training 4.4 §5（MFU 定义）、gpu 11.3（XID/ECC 硬件诊断；per-flit $p$ 与 $E[K]$ 是链路计算非作业可靠性，本章不引用）、gpu 9.3 §7（straggler max 语义）、gpu 10.1（fabric/配电拓扑，域边界物理来源）、inference 9.1 §3/§7（ $\mathcal{G}$ per-GPU goodput、教学租金 2 USD/GPU-hour）、inference 8.5（ $u_{\max}=0.8$ 弹性余量，本书记 $u_{\mathrm{quota}}$）、cluster 3.3（ $\delta_0$ 与存储路径）、3.4（ $R$ 六环、备机期望占用命题、MegaScale/Unicron 对照）、2.1（gang）、2.3（拓扑放置与域集中的张力）、7.1/7.3（reclaim 与利用率， $u_{\mathrm{GPU}}$ 分界）、8.1（指标族）、8.3（容量规划与成本）——本章直接引用这些结论，只讲平台侧的新内容，不重推前面给过的公式
