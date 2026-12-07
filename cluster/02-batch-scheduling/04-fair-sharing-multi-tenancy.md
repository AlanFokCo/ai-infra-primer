# 2.4 公平共享与多租户隔离（Fair Sharing and Multi-Tenancy Isolation）

> 两个租户共享 9 CPU + 18 GB 内存：租户 A 的任务是内存密集（每任务 1 CPU + 4 GB），租户 B 是 CPU 密集（每任务 3 CPU + 1 GB）。按「资源总量平分」给各 4.5 CPU + 9 GB，公平吗？A 拿 9 GB 只能跑 2.25 个任务、B 拿 4.5 CPU 只能跑 1.5 个——两边都没吃饱，却都觉得自己亏了。多资源公平不能平分总量，要平分「主导份额」。本章回答三个问题：主导份额（dominant share）怎么定义、DRF 算法怎么算（§2-3，9 CPU/18 GB 例算到底）；DRF 凭什么同时满足 sharing incentive / 主导份额均衡 / envy-free / Pareto efficient / strategy-proof 五性质（§4 逐性质命题-证明骨架，重推）；离散整数 GPU 怎么桥接、DRF 为什么不满足 resource monotonicity、理论怎么落到 Kueue Fair Sharing 与 namespace 隔离（§5-6） | 前置：2.2（队列配额抢占）、2.1（gang）；下游 6.3（多租户公平队列取本章结论）、7.x（混部 QoS） | 锚点：DRF（[Ghodsi et al., 2011](../references.md)，[B] NSDI 2011，Ghodsi/Zaharia/Hindman/Konwinski/Shenker/Stoica 六作者，无 arXiv，标 USENIX 原始出处）、Kueue Fair Sharing docs（[Kueue, docs](../references.md)，[C] 官方规格披露·一手权威，DRS + 无抢占环证明）、K8S ResourceQuota docs（[Kubernetes, resource-quotas](../references.md)，[C]）、Volcano docs（[Volcano, docs](../references.md)，[C]，drf/fairshare plugin）——论文定理编号与 docs 证明 2026-11-29 一手核实

## 1. 三个问题与本章设定

先回答一个更基本的问题：单资源公平已经会了（max-min fairness：最大化最小份额），为什么多资源不能直接套用？因为「份额」在多资源下没有唯一定义——A 的 CPU 份额和内存份额不一样，该按哪个算公平？DRF 的答案是：按每个用户**最大的那个资源份额**（主导份额）算，然后对主导份额做 max-min。本章把这套理论完整重推，再落到平台实现与租户隔离。

**本章设定**。贯穿数值例取论文 §4.1 的 **9 CPU + 18 GB RAM、两租户**（A 任务 ⟨1 CPU, 4 GB⟩、B 任务 ⟨3 CPU, 1 GB⟩）；离散 GPU 桥例取 8 GPU + 12 GB（§5）。平台版本 K8S v1.37.2 / Kueue v0.20.8 / Volcano v1.16.1，2026-11-29 核实。DRF 论文锚 NSDI 2011（无 arXiv，[B]），定理编号按论文 Appendix A（Thm 9-14）与 §6（Thm 6/7）逐字核实。

符号声明（本书符号约定 §4.3）： $i, j$ = 租户/用户下标； $r$ = 资源类型下标（CPU/GPU/memory）； $a_{ir}$ = 用户 $i$ 已分到的资源 $r$ 量； $c_r$ = 资源 $r$ 的总容量； $D_i$ = 用户 $i$ 的单任务需求向量； $s_i$ = 用户 $i$ 的主导份额（dominant share，定义见式 (1)）； $n_{\mathrm{user}}$ = 用户数（区别于 rank 数 $n$： $n$ 专指 rank）； $n_{\mathrm{res}}$ = 资源类型数； $q_{\mathrm{quota}}$ = 配额（带下标以区别于裸字母 $q$： $q$ 在 inference 指 TTFT 预算）； $u_{\mathrm{GPU}}$ = GPU 利用率。资源向量直接写文字（CPU/GPU/memory）。**边界**：DRF 是公平分配理论，本章重推其性质；平台侧只讲 drf/fairshare plugin 与 Kueue DRS 的机制接线 + namespace 隔离，不展开 K8S 基本原理（读者已会）。

## 2. 多资源公平的缺口与主导份额定义

**单资源 max-min 一句话**：单资源下，max-min fairness 最大化最小用户份额，等价于 progressive filling（逐步填满）——给最穷的用户加资源直到有人饱和。多资源的困难是「份额」不唯一。

**为什么不能平分总量**（asset fairness 反例，论文 §5.1）。所谓资产公平（asset fairness），是指把不同资源按价值折算成单一资产、再平分总资产。设 1 CPU 值 2 GB（9 CPU + 18 GB 总价 36 GB 当量），A 任务 ⟨1,4⟩ 值 6、B 任务 ⟨3,1⟩ 值 7。asset fairness 解 $\max(x,y)$ s.t. $x+3y \le 9$、 $4x+y \le 18$、 $6x=7y$，得 $x \approx 2.52$、 $y \approx 2.16$。问题：B 只拿到约 2.16 个任务，其 CPU 份额 $3 \times 2.16/9 \approx 0.72$、内存份额 $2.16/18 = 0.12$——但按「平分」直觉 B 该拿一半资源。论文 §5.1 指出 asset fairness 可让某用户拿到少于 $1/n_{\mathrm{user}}$ 的总资源，**违反 sharing incentive**（用户还不如独占 $1/n_{\mathrm{user}}$ 集群）。所以平分总量/总资产都不对。

另一条候选路线是微观经济学的竞争性均衡（CEEI, Competitive Equilibrium from Equal Incomes）：给每用户 $1/n_{\mathrm{user}}$ 的预算，让其在完全竞争市场里交易资源，均衡价下市场出清。CEEI 是 envy-free + Pareto 的，但**不 strategy-proof**。机制原因在于市场出清假设：为把每种资源恰好分光，均衡会偏向「多要冷门资源」的用户——用户可虚报自己实际不用的冷门资源需求（如把零内存需求报成正内存需求），抬高自己的总分配。论文 §5.2 的 9 CPU/18 GB 例里 CEEI 解 $\max(x \cdot y)$ s.t. $x+3y \le 9$、 $4x+y \le 18$（Nash 积最大化），两约束同时绑定得 $x = 45/11 \approx 4.09$、 $y = 18/11 \approx 1.64$——B 只拿 1.64 任务。CEEI 不 strategy-proof 是论文 §6.1.2 的一般结论（市场出清允许谎报冷门资源抬高分配），并非 DRF 那样可证明谎报无益。DRF 放弃市场出清、改用主导份额 max-min，正是为了堵住这条谎报通道（§4 命题 5）。

**主导份额定义**（DRF 的核心，论文 §4）。所谓主导份额（dominant share），是指用户各资源份额的最大值：

$$
s_i = \max_{r} \frac{a_{ir}}{c_r} \qquad (1)
$$

**符号**： $a_{ir}/c_r$ = 用户 $i$ 占资源 $r$ 的份额；取 max 得主导份额；对应的资源叫主导资源（dominant resource）。正例：A 分到 ⟨3 CPU, 12 GB⟩，CPU 份额 $3/9 = 1/3$、内存份额 $12/18 = 2/3$，主导份额 $s_A = 2/3$、主导资源是内存。B 分到 ⟨6 CPU, 2 GB⟩，CPU 份额 $6/9 = 2/3$、内存 $2/18 = 1/9$， $s_B = 2/3$、主导资源是 CPU。**边界反例**：若用户某资源需求为 0，该资源份额恒 0、不参与 max——主导资源只在正需求资源里取（§4 命题 2 的 strictly positive demands 条件正与此相关）。

DRF 的定义一句话：**对主导份额做 max-min fairness**——最大化最小主导份额，再最大化次小，依此类推。不同用户的主导资源可以不同（A 是内存、B 是 CPU），DRF 让他们的「最痛的那项份额」相等。单资源时主导份额退化为该资源份额，DRF 退化为 max-min（论文性质 single resource fairness）。

## 3. DRF 算法：progressive filling 与 9 CPU/18 GB 例

**Algorithm 1 同构**（论文 §4.2，教学用 Python，非优化实现）。DRF 用 progressive filling：每步选主导份额最小的用户，给它再分一个任务，直到分不下。

```python
# 教学用，非优化实现；同构论文 Algorithm 1（NSDI'11 §4.2）
def drf(capacity, demands):
    # capacity: {资源: 总量}; demands: {用户: 单任务需求向量}
    alloc = {u: {r: 0 for r in capacity} for u in demands}
    consumed = {r: 0 for r in capacity}
    def dom_share(u):
        return max(alloc[u][r] / capacity[r] for r in capacity)
    order = []
    while True:
        # 选主导份额最小的用户（并列任取，此处取遍历序首个）
        i = min(demands, key=lambda u: dom_share(u))
        Di = demands[i]
        if all(consumed[r] + Di[r] <= capacity[r] for r in capacity):
            for r in capacity:
                consumed[r] += Di[r]
                alloc[i][r] += Di[r]
            order.append(i)
        else:
            break  # 该用户下一个任务放不下，集群已满
    return alloc, order
```

机制要点：每步只给「最穷」（主导份额最小）的用户加一个任务；若它的下一个任务放不下就停（论文 Algorithm 1 的 else 分支 return）。注意论文 §4.2 的提醒：**某资源饱和不一定停**——若被选用户的任务不需求该饱和资源，仍可继续分；只有被选用户放不下才停。实现可用二叉堆存主导份额，每次决策 $O(\log n_{\mathrm{user}})$（论文 §4.2）。

**9 CPU/18 GB 例算到底**（论文 §4.1 / Table 1）。每任务主导份额：A 的 CPU 份额 $1/9$、内存 $4/18 = 2/9$，主导资源内存、每任务主导份额 $2/9$；B 的 CPU $3/9 = 1/3$、内存 $1/18$，主导资源 CPU、每任务 $1/3$。progressive filling 逐步（并列取 B 先，复现论文 Table 1）：

| 步骤 | 选中用户 | A 份额 ⟨CPU,内存⟩ | A 主导 | B 份额 ⟨CPU,内存⟩ | B 主导 | 累计 CPU/内存 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | B | ⟨0, 0⟩ | 0 | ⟨3/9, 1/18⟩ | 1/3 | 3/9, 1/18 |
| 2 | A | ⟨1/9, 4/18⟩ | 2/9 | ⟨3/9, 1/18⟩ | 1/3 | 4/9, 5/18 |
| 3 | A | ⟨2/9, 8/18⟩ | 4/9 | ⟨3/9, 1/18⟩ | 1/3 | 5/9, 9/18 |
| 4 | B | ⟨2/9, 8/18⟩ | 4/9 | ⟨6/9, 2/18⟩ | 2/3 | 8/9, 10/18 |
| 5 | A | ⟨3/9, 12/18⟩ | 2/3 | ⟨6/9, 2/18⟩ | 2/3 | 9/9, 14/18 |

第 5 步后 $s_A = s_B = 2/3$，CPU 已饱和（9/9）；再选任一用户，下一个任务都要 CPU 而余量 0，停。结果：**A 得 3 任务 ⟨3 CPU, 12 GB⟩、B 得 2 任务 ⟨6 CPU, 2 GB⟩，各主导份额 2/3**，内存用了 14/18。

终态份额图（ASCII 重绘论文 Figure 3，每格 = 总量的 1/18，主导份额线在 12/18 = 2/3）：

```
份额轴   0      1/3     2/3      1
         |-------|-------|-------|
A CPU    ██████···························   3/9  = 6/18
A 内存   ████████████·····················   12/18 = 2/3  ← A 主导资源
B CPU    ████████████·····················   6/9  = 12/18 = 2/3  ← B 主导资源
B 内存   ██·······························   2/18 = 1/9
         └── 主导份额 s_A = s_B = 2/3 ──┘
         A 看内存、B 看 CPU，两条主导份额拉平到 2/3
```

读法：A 的 CPU 份额只有 1/3、但内存份额 2/3，主导份额取 max = 2/3；B 反过来 CPU 2/3、内存 1/9，主导份额也是 2/3。DRF 拉平的是「最痛的那项」，不是每项资源——这正是多资源公平与平分总量的区别。

**LP 交叉验证**（论文 §4.1 优化形式）。设 A 得 $x$ 任务、B 得 $y$ 任务，DRF 等价于：

$$
\max(x, y) \quad \text{s.t.} \quad x + 3y \le 9, \quad 4x + y \le 18, \quad \frac{2x}{9} = \frac{y}{3} \qquad (2)
$$

第三个约束是「均衡主导份额」（A 主导内存 $4x/18 = 2x/9$，B 主导 CPU $3y/9 = y/3$）。由 $2x/9 = y/3$ 得 $y = 2x/3$；代入 CPU 约束 $x + 3(2x/3) = 3x \le 9$ 得 $x \le 3$；代入内存约束 $4x + 2x/3 = 14x/3 \le 18$ 得 $x \le 27/7 \approx 3.86$。CPU 约束先绑定， $x = 3$、 $y = 2$，与逐步法逐数闭合。Python 重算（Fractions 精确算术）确认 $s_A = s_B = 2/3$、CPU 9/9、内存 14/18。

**加权 DRF**（论文 §4.3，平台按租户权重配额的理论基础）。平等分配往往不是目标——付费多的租户该多拿。加权 DRF 给每用户一个权重向量 $w_{ij}$（用户 $i$ 在资源 $j$ 的权重），把主导份额改用**份额**（share，不是分配量）加权。记 $u_{ij} = a_{ij}/c_j$ 为用户 $i$ 占资源 $j$ 的份额，加权主导份额定义为 $`\tilde{s}_i = \max_j (u_{ij}/w_{ij})`$（论文 §4.3 原文 $s_i = \max_j \lbrace u_{i,j}/w_{i,j} \rbrace$， $u_{i,j}$ 即份额）；DRF 均衡的是 $`\tilde{s}_i`$。当用户 $i$ 各资源权重相等（ $w_{ij} = w_i$）时，$`\tilde{s}_i = s_i/w_i`$（ $s_i = \max_j u_{ij}$ 为未加权主导份额），均衡 $`\tilde{s}_i = \tilde{s}_j`$ 即 $s_i/w_i = s_j/w_j$，故**未加权主导份额之比等于权重之比** $s_i/s_j = w_i/w_j$。数值例：本章算例 9 CPU/18 GB，取 $w_A = 1$、 $w_B = 2$（B 权重双倍）。A 未加权主导内存 $2x/9$、B 未加权主导 CPU $y/3$，均衡 $(2x/9)/1 = (y/3)/2$ 得 $y = 4x/3$；CPU 约束 $x + 3y = 5x \le 9$ 绑定， $x = 1.8$、 $y = 2.4$。未加权主导份额 $s_A = 0.4$、 $s_B = 0.8$，比值 $0.5 = w_A/w_B$；加权份额 $`\tilde{s}_A = \tilde{s}_B = 0.4`$（均衡）。Python 重算确认（按份额加权；若误用分配量 $a_{ij}/w_{ij}$ 会得 $x=1$/ $y=8/3$，与均衡矛盾）。Kueue 的 `fairSharing.weight`、Volcano queue 的 weight 正是这套加权主导份额的平台旋钮（§6）。

## 4. 五性质重推：命题-证明骨架

DRF 凭什么让租户如实申报需求、又觉得公平、还不浪费资源？答案在五条可证明的性质：四个必需性质（sharing incentive / strategy-proof / envy-free / Pareto efficient，论文 §3）加主导份额均衡。证明都用同一个工具——**continuous progressive filling**（论文 Appendix A.1）：把每用户需求的单任务主导份额记为 $\sigma_i$，缩放需求 $D_i' = D_i / \sigma_i$，则无论给哪个用户分一个任务，其主导份额都恰增同一个固定量 $\epsilon$（与用户无关）；连续化后所有活跃用户的主导份额**以同一速率增长**，直到某资源饱和、相关用户冻结。**证明局部符号**（本节专用，区别于章首资源下标 $r$）： $\sigma_i$ = 用户 $i$ 单任务主导份额； $k$ = 饱和资源下标； $t_{i,k}$ = 用户 $i$ 占资源 $k$ 的份额； $t_i$ = 用户 $i$ 分配冻结时刻； $\alpha_j$ = 比例分配标量（ $A_j = \alpha_j D_j$）； $t$ / $\hat{t}$ = 真实 / 谎报下首饱和时刻。先立一条引理。

**引理 8**（每用户至少一项饱和资源，论文 Lemma 8）：DRF 分配中，每个用户都至少有一项资源被饱和。**证明**（反证）：若用户 $i$ 用的资源全不饱和，progressive filling 还能继续给 $i$ 加资源（它需求的资源都有余量），与「分配已完成」矛盾。证毕。这条引理是 Pareto 与 envy-free 证明的支点。

**命题 1**（sharing incentive，论文 Thm 10，四必需性质之首）：DRF 下每个用户拿到的主导资源份额至少 $1/n_{\mathrm{user}}$——即共享集群不差于独占 $1/n_{\mathrm{user}}$ 的集群分区。

**证明**（路线：首个饱和资源 + 最大份额用户下界 + 同速率传播，三步）。其一，设资源 $k$ 是 progressive filling 中首个饱和的资源， $i$ 是占 $k$ 份额最大的用户，记其份额 $t_{i,k}$。 $k$ 饱和意味着 $\sum_j t_{j,k} = 1$，故最大者 $t_{i,k} \ge 1/n_{\mathrm{user}}$。其二，由主导份额定义 $s_i \ge t_{i,k} \ge 1/n_{\mathrm{user}}$。其三，progressive filling 让所有用户主导份额同速率增长， $i$ 拿到 $\ge 1/n_{\mathrm{user}}$ 时其余用户也 $\ge 1/n_{\mathrm{user}}$（同速率、同时起步）。故每用户主导资源份额 $\ge 1/n_{\mathrm{user}}$，sharing incentive 成立。若所有用户主导资源相同，则各恰得 $1/n_{\mathrm{user}}$，同时满足 bottleneck fairness。证毕。

代入： $n_{\mathrm{user}} = 2$，例中 $s_A = s_B = 2/3 \ge 1/2$，两用户都好于独占半集群（半集群 4.5 CPU + 9 GB，A 独占只能跑 2.25 任务 < 3，B 只能跑 1.5 < 2）。

**命题 2**（主导份额均衡，论文 Thm 13，需 strictly positive demands）：若所有用户的需求向量严格正（每项资源需求 $> 0$），则 DRF 分配使所有用户主导份额相等， $s_i = s_j$ 对任意 $i, j$。

**证明**（路线：同速率增长 + 首饱和即全停，两步）。其一，progressive filling 让所有用户主导份额同速率增长，直到某资源 $k$ 饱和。其二，strictly positive demands 下每用户都正需求 $k$， $k$ 饱和后没有任何用户能再分到 $k$，故全体同时冻结。同速率、同时起步、同时停 → 终态份额全相等。证毕。

> **注意**（条件不可省）：「strictly positive demands」是 Thm 13 的硬前提。触发条件：某用户对饱和资源需求为 0；现象：该用户不受该资源饱和约束、可继续涨份额，均衡破坏。反例（**三用户**，9 CPU/18 GB，Python Fractions 重算）：A⟨1 CPU, 4 GB⟩、B⟨3 CPU, 0 GB⟩、C⟨0 CPU, 1 GB⟩。progressive filling 下**内存先饱和**：三用户主导份额同涨到 1/2 时内存用尽 18/18（A 用 9 GB、C 用 9 GB），CPU 仅用 27/4。B 对内存需求为 0，不受内存饱和约束，继续独占剩余 9/4 CPU，主导份额（CPU）从 1/2 涨到 (27/4)/9 = 3/4；A、C 冻结在 1/2。于是 $s_B = 3/4 > s_A = s_C = 1/2$，均衡破坏。**为什么必须三用户**：两用户 A⟨1,4⟩/B⟨3,0⟩ 时 CPU 先饱和（s_A=s_B=2/3、内存仅 12/18），B 正需求 CPU 故同样冻结，均衡仍成立；须引入零 CPU 需求的 C 先把内存耗尽，才暴露零需求用户续涨。所以均衡只在严格正需求下成立；论文 Thm 14（population monotonicity）同样要这个条件。

**命题 3**（envy-free，论文 Thm 11）：DRF 下没有用户偏好别人的分配—— $i$ 不嫉妒 $j$。

**证明**（路线：反证，嫉妒推出份额严格不等 + 冻结时序矛盾，三步）。其一，设 $i$ 嫉妒 $j$： $j$ 的分配能让 $i$ 跑更多任务，故 $j$ 在 $i$ 需求的每项资源上都严格更多，特别在 $i$ 的主导资源 $r$ 上 $a_{jr}/c_r > a_{ir}/c_r = s_i$，于是 $s_j \ge a_{jr}/c_r > s_i$。其二， $i$ 需求的资源 $j$ 都有（否则 $i$ 拿 $j$ 的分配跑不了更多任务），设 $r$ 是冻结 $i$ 的饱和资源、冻结时刻 $t_i$； $j$ 也需求 $r$， $r$ 在 $t_i$ 饱和后 $j$ 不能再涨，故 $j$ 冻结时刻 $t_j \le t_i$。其三， $t_j \le t_i$ 意味着在 $t_j$ 时刻两者份额相等（同速率），此后 $i$ 仍可涨（ $i$ 到 $t_i$ 才冻结），故 $s_i \ge s_j$，与 $s_j > s_i$ 矛盾。证毕。

**命题 4**（Pareto efficient，论文 Thm 9）：DRF 分配下，不可能在不减少其他用户分配的前提下增加某用户的分配。

**证明**（路线：反证 + 引理 8 + 比例分配，三步）。其一，设用户 $i$ 能在不降他人的前提上涨 $s_i$。由引理 8， $i$ 至少有一项饱和资源 $k$。其二，若没有别的用户用 $k$，则 $i$ 独占 $k$、 $k$ 已饱和， $i$ 涨不了——矛盾。若有别的用户 $j$ 用 $k$， $k$ 饱和下给 $i$ 加 $k$ 必须减 $j$ 的 $k$。其三，progressive filling 下分配与需求向量成比例（ $A_j = \alpha_j D_j$），减 $j$ 的任何一项资源都按比例减 $j$ 的全部资源，从而降 $j$ 的主导份额——与「不降他人」矛盾。证毕。

**命题 5**（strategy-proof，论文 Thm 12）：用户不能靠谎报需求向量提高自己的主导份额。

**证明**（路线：反证，谎报须每项正需求资源都更多 + 首饱和资源时序矛盾，要点骨架）。其一，设 $i$ 谎报 $`\hat{D}_i`$ 能涨份额，则它必须在真实需求的每项资源 $k$（ $D_{i,k} > 0$）上都拿到更多（$`\hat{a}_{i,k} > a_{i,k}`$），否则跑不了更多真实任务。其二，设 $r$ 是真实需求下首个冻结 $i$ 的资源、时刻 $t$；必有别的用户 $j$ 占 $r$（否则 $i$ 独占 $r$、涨不了）。其三，谎报下 $r$ 在 $\hat{t}$ 饱和；因 $i$ 终态份额更高、份额同速率增长， $\hat{t} > t$。这意味着谎报的 $i$ 在 $\hat{t}$ 前不饱和任何资源、不影响他人分配，故在 $t$ 时刻（ $t < \hat{t}$，谎报运行尚未饱和）他人占 $r$ 的量仍是 $a_{j,r}$，留给 $i$ 的 $r$ 仍只有 $a_{i,r}$，与 $`\hat{a}_{i,r} > a_{i,r}`$ 矛盾。证毕。（完整形式化见论文 Appendix A.2 Thm 12，结论逐字「at time t」；本骨架保留关键时序矛盾。）

五性质合起来：sharing incentive 保证「共享不吃亏」、strategy-proof 保证「谎报无益」、envy-free 保证「不羡慕别人」、Pareto 保证「不浪费」、均衡保证「主导份额拉平」。论文 Table 2 对照：asset fairness 缺 sharing incentive/bottleneck/resource monotonicity，CEEI（竞争性均衡）缺 strategy-proof/population monotonicity，**只有 DRF 满足全部四必需性质**。

这四性质不是数学装饰，每条对应一个多租户平台的真实故障模式。**sharing incentive 是性能隔离的下界**：它保证租户共享集群至少不差于独占 $1/n_{\mathrm{user}}$ 分区，否则租户会要求物理分池——论文 §1 引的生产观察是，缺乏 sharing incentive 的调度器让用户拿到的份额低于独占分区，用户宁可圈一块专属机器，集群利用率反而下降。**strategy-proof 堵的是需求谎报**：调度器按用户申报的需求向量分配，若谎报能多拿，用户就会虚报（例如把内存需求报大以挤占内存主导份额），真实负载反而被饿死；DRF 让谎报无益，用户的最优策略是如实申报。

**envy-free 是租户间的横向公平感**：没有租户觉得「别人的分配比我的好」，减少配额申诉。**Pareto 保证不浪费**：在满足前三条的前提下把资源用到不能再帕累托改进。四者合起来，DRF 用「主导份额」这一个标量同时回答了「分多少公平」「谎报有没有用」「会不会浪费」三个平台问题。

## 5. 条件注与边界：离散 GPU 桥与 resource monotonicity

**离散整数 GPU 桥**（论文 Thm 7，§6.2）。真实集群按整任务分配（GPU 是整数），不是连续可分。设 max-task 为所有需求向量的逐分量最大值（ $\langle \max_i D_{i,1}, \ldots, \max_i D_{i,n_{\mathrm{res}}} \rangle$），假设每任务可调度到任一机器、每机器总资源 $\ge$ max-task、严格正需求。

**命题 6**（离散桥，论文 Thm 7）：离散场景下存在一种分配，使任意用户的分配与连续 DRF 理想分配之差不超过一个 max-task。

**证明**（路线：逐机器 progressive filling + 余量不足 max-task 即换机，要点）。按机器逐台填：只要当前机器余量 $\ge$ max-task，就给主导份额最小的用户分任务；余量不足 max-task 时换下一台。终态下任何用户与连续理想的偏差被「最后一台机器的余量」界住，而余量 $<$ max-task，故偏差 $\le$ 一个 max-task（按主导资源算）。证毕。

**GPU 桥数值例**（8 GPU + 12 GB，A 任务 ⟨1 GPU, 4 GB⟩、B 任务 ⟨1 GPU, 1 GB⟩，max-task 的 GPU 分量 = 1）。连续 DRF：A 每任务主导份额 $\max(1/8, 4/12) = 1/3$（内存主导）、B $\max(1/8, 1/12) = 1/8$（GPU 主导）；同速率填充得 A 1.8 任务、B 4.8 任务（各主导份额 0.6，内存绑定）。离散 DRF（逐步，B 先）：B,A,B,B,A,B → A 2 任务（2 GPU）、B 4 任务（4 GPU）。GPU 偏差：A $|2 - 1.8| = 0.2$、B $|4 - 4.8| = 0.8$，**都 $\le 1$ 个 max-task（= 1 GPU）**。这就是「整数 GPU 的公平损失有界」：每租户离散分配与理想差不超过一个最大任务，GPU 维度即 $\le 1$ GPU（当每任务 $\le 1$ GPU）。Python 重算确认。

**DRF 不满足 resource monotonicity**（论文 Thm 6 + §6.1.3）。所谓资源单调性（resource monotonicity），是指系统总资源增加时，任何现有用户的分配不应减少。

**命题 7**（不可能性，论文 Thm 6）：任何同时满足 sharing incentive 与 Pareto efficient 的分配策略，都不可能满足 resource monotonicity。

**证明**（路线：构造对称需求反例，论文 §6.1.3）。两用户 A、B 需求 ⟨2,1⟩ 与 ⟨1,2⟩，两资源等量。sharing incentive 要求 A 拿资源 1 至少一半、B 拿资源 2 至少一半；Pareto 要求至少一人多拿。不失一般性设 A 多拿资源 1（ $>1/2$）。现把资源 2 总量翻 4 倍：B 不再保证拿到资源 2 的一半，唯一满足 sharing incentive 的可行分配是两人各拿资源 1 的一半——这要减少 A 的资源 1 份额，违反 resource monotonicity。证毕。

DRF 满足 sharing incentive + Pareto（命题 1/4），故由命题 7 必不满足 resource monotonicity。**连续反例算到底**（本章算例改内存）：9 CPU + 18 GB 时 DRF 给 A 3 任务、B 2 任务；把内存翻倍到 36 GB（CPU 仍 9），连续 DRF 重算：A 每任务主导份额 $\max(1/9, 4/36) = 1/9$、B $1/3$，均衡 $x/9 = y/3$ 即 $x = 3y$，CPU 约束 $x + 3y = 6y \le 9$ 得 $y = 1.5$、 $x = 4.5$。**B 从 2 任务降到 1.5 任务**——内存增加了，B 反而少拿。这不是 bug，是 sharing incentive 与 Pareto 的必然代价（命题 7）。论文据此把 resource monotonicity 列为「nice-to-have」而非必需，DRF 主动放弃它。

> **坑**（把 DRF 当「加资源人人受益」）：触发条件：扩容某资源后指望所有租户份额单调涨；现象：CPU 密集租户在内存扩容后主导份额反降（上例 B 2→1.5）。规避：扩容决策别用 resource monotonicity 做承诺；DRF 保证的是 sharing incentive/strategy-proof/envy-free/Pareto，不含资源单调。population monotonicity（用户离开时其余人不减，Thm 14）则在严格正需求下成立，与 resource monotonicity 是两条不同性质，勿混。

**population monotonicity 展开**（论文 Thm 14，严格正需求下成立）。所谓人口单调性，是指一个用户离开系统、释放其资源时，其余任何用户的分配不应减少。证明路线：严格正需求下所有用户终态主导份额相等（命题 2），记为 $\bar{s}$；移除一个用户后，若某用户 $i$ 的新主导份额低于 $\bar{s}$，由命题 2 新分配仍把全体用户拉平，每个用户 $j$（含 $i$）的份额都低于 $\bar{s}$。但退租只释放资源：旧分配限制在其余用户上仍然可行，且每人份额恰为 $\bar{s}$——旧分配 Pareto 支配新分配（每个 $j$ 都严格多拿），与新分配的 Pareto efficient（命题 4）矛盾。故其余用户份额不减。

这条性质对平台的意义是**租户退租不损害在租租户**：一个 namespace 注销、配额释放，其余租户的 DRF 份额只会涨不会缩。注意它与 resource monotonicity 的方向相反——前者是「人少了、资源相对多」，后者是「资源多了、人不变」；DRF 满足前者（严格正需求）、放弃后者（命题 7）；Thm 6 的不可能性是说 sharing incentive + Pareto 前提下保不住资源单调，两条单调性本身并不互斥。

## 6. DRF 到平台：实现教学链与租户隔离

理论落到平台有三层：调度器公平插件、配额隔离对象、租户边界。

**Volcano drf + fairshare**（[Volcano, docs](../references.md)，[C]）。drf plugin 在 allocate 会话里按主导份额排序——资源占用少（主导份额小）者优先，正是 §3 Algorithm 1 的「选最穷」在线化。v1.16 新增 fairshare plugin 补 DRF 的「当前公平」之不足：按 namespace 累计 resource-seconds、指数衰减（半衰期默认 240 min）影响 pending 排序/enqueue gate，**不抢占运行中 job**——DRF 管「此刻谁穷」，fairshare 管「历史谁用得多」（Slurm 启发）。两者互补：DRF 是瞬时主导份额公平，fairshare 是时间积分公平。

**Kueue Fair Sharing DRS + 无抢占环证明**（[Kueue, docs](../references.md)，[C]）。Kueue 的 Preemption based Fair Sharing（stable since v0.7）直接用 Dominant Resource Share（DRS）：ClusterQueue 的 `spec.fairSharing.weight` 加权、`status.fairSharing.weightedShare` 记录加权主导份额，抢占按 DRS 排序。文档附「两 workload 不会互相抢占」证明，是 DRF 理论到实现的天然教学链：

设 Workload A 想抢占 B（不同 ClusterQueue），DRS 记抢占前后。假设 admission 增 DRS、preemption 减 DRS（借用态），即 $`\mathrm{DRS}_{A,\mathrm{pending}} < \mathrm{DRS}_{A,\mathrm{admitted}}`$、B 同理。**引理 1**：A 能抢占 B ⟹ $`\mathrm{DRS}_{A,\mathrm{admitted}} < \mathrm{DRS}_{B,\mathrm{admitted}}`$（抢占条件 $`\mathrm{DRS}_{A,\mathrm{admitted}} \le \mathrm{DRS}_{B,\mathrm{pending}}`$ 或 $`< \mathrm{DRS}_{B,\mathrm{admitted}}`$，结合 $`\mathrm{DRS}_{B,\mathrm{pending}} < \mathrm{DRS}_{B,\mathrm{admitted}}`$ 推出）。**引理 2**：B 能抢占 A ⟹ $`\mathrm{DRS}_{B,\mathrm{admitted}} < \mathrm{DRS}_{A,\mathrm{admitted}}`$（对称）。若两事件都可能，引理 1/2 给出 $`\mathrm{DRS}_A < \mathrm{DRS}_B`$ 与 $`\mathrm{DRS}_B < \mathrm{DRS}_A`$ 矛盾。故 A 抢占 B 后 B 无权反抢 A。推论：A 抢占一组 $\lbrace B_1, \ldots, B_k \rbrace$ 后 admission，没有一个能反抢 A；链 A→B→C 有 $`\mathrm{DRS}_A < \mathrm{DRS}_B < \mathrm{DRS}_C`$，C 不能抢 A。**局限**（文档自述）：层级 cohort 的无环证明尚缺。这个证明的精神与 DRF strategy-proof 同源——主导份额排序消除「互相抢占」的循环。

**namespace / ResourceQuota / LimitRange 隔离**（[Kubernetes, resource-quotas](../references.md)，[C]）。多租户的第一道隔离是 namespace：每租户一个 namespace，ResourceQuota 限该 namespace 的资源总量（CPU/GPU/memory/对象数），LimitRange 限单 Pod/容器的默认与上限。配额层级教学链：**namespace ResourceQuota（租户硬上限）→ ClusterQueue（队列配额 + cohort 借用，2.2）→ DRF/DRS（队列间公平）**。ResourceQuota 的 PriorityClass scope 可限高优 Pod 创建（防租户滥用抢占）。注意 ResourceQuota 是「硬墙」（超额拒绝创建），DRF 是「软公平」（墙内怎么分）——两者正交：先有 quota 划租户边界，再在边界内/队列间做 DRF。

教学配置（教学用，非生产配置）：给租户 A 的 namespace 划 8 GPU + 64 CPU + 256 GiB 内存硬上限，并用 LimitRange 给单容器默认/上限：

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: tenant-a-quota
  namespace: tenant-a
spec:
  hard:
    requests.nvidia.com/gpu: "8"
    requests.cpu: "64"
    requests.memory: 256Gi
    count/pods: "100"
---
apiVersion: v1
kind: LimitRange
metadata:
  name: tenant-a-limits
  namespace: tenant-a
spec:
  limits:
  - type: Container
    default: {cpu: "2", memory: 4Gi}
    defaultRequest: {cpu: "1", memory: 2Gi}
    max: {cpu: "8", memory: 32Gi}
```

ResourceQuota 的 `requests.nvidia.com/gpu` 把 extended resource（1.1）纳入配额——GPU 整数约束下配额也是整数。LimitRange 的 default/defaultRequest 给未声明的容器补默认值，max 限单容器上限（防单 Pod 吃光租户配额）。这两对象是 namespace 级，与 ClusterQueue（cluster 级，2.2）分工：前者管「租户内总量」，后者管「队列间借用与公平」。

**Kueue Admission Fair Sharing**（[Kueue, docs](../references.md)，[C]，beta v0.15）补另一维：Preemption based Fair Sharing 按「当前」DRS 排序，Admission Fair Sharing 按 LocalQueue 的「历史」资源用量排序——历史用得少的队列优先 admission。这与 Volcano fairshare 的历史衰减同思路（§6 上文），都是把 DRF 的瞬时公平扩展成时间积分公平，防止「先到先占、长期霸占」。

**租户隔离边界**（机制层，沙箱展开归 9.1）。配额隔离只管「资源量」，不管「干扰」与「安全」。完整租户边界还要：NetworkPolicy 限租户间网络流量（默认 deny + 白名单）；节点亲和/反亲和 + taint/toleration 把租户绑到专属节点池（硬隔离，防 noisy-neighbor）；运行时隔离（gVisor/Kata/Firecracker 沙箱）防容器逃逸——这些归 9.1（隔离机制）/ 9.2（编排）。本章只点出边界：**DRF 公平分配 ≠ 租户隔离**；公平解决「分多少」，隔离解决「互相看不见、干扰不到、逃不出」。

逐层拆开看：NetworkPolicy 是 namespace 级的网络微分段，默认 deny-all 再按 label selector 开白名单，使租户 A 的 Pod 默认连不到租户 B 的 Pod——这是「互相看不见」的网络侧。节点亲和（nodeAffinity）+ taint/toleration 把租户绑到专属节点池：给节点打 `tenant=a` label 与 taint，租户 A 的 Pod 带对应 toleration 与 nodeAffinity，调度器只把它放专属节点——这是「干扰不到」的物理侧（代价是碎片与利用率下降，与 2.3 拓扑紧凑同理）。运行时沙箱（gVisor 拦截 syscall / Kata·Firecracker 起 microVM）缩容器逃逸面——这是「逃不出」的安全侧，机制与开销计算归 9.1。三层各管一段，DRF 都不覆盖：一个 DRF 份额公平的集群，若没有 NetworkPolicy，租户间仍可互访；若没有节点隔离，仍可互相干扰。混部场景的干扰隔离（QoS/LLC/MBW）归 7.2。

想深入的方向见下表：

| 想深入的方向 | 章节 |
| --- | --- |
| 队列配额与 cohort 借用 | 2.2 |
| gang 原子准入 | 2.1 |
| 多租户公平队列治理 | 6.3 |
| 混部干扰隔离 QoS/LLC/MBW | 7.2 |
| 沙箱隔离机制与编排 | 9.1 / 9.2 |
| 拓扑紧凑与碎片 | 2.3 |

## 总结

本章的心智模型：多资源公平不能平分总量，要平分主导份额——每个用户取自己最大的那项资源份额 s_i = max_r a_ir/c_r，DRF 对主导份额做 max-min。9 CPU + 18 GB 的算例里 A 得 3 任务、B 得 2 任务，A 看内存、B 看 CPU，两条主导份额拉平到 2/3，CPU 饱和 9/9；progressive filling 每步只给最穷的用户加一个任务，所有活跃用户的主导份额同速率增长，这正是 sharing incentive、envy-free、Pareto、strategy-proof 四性质共用一个证明工具的原因。边界要记牢：均衡需 strictly positive demands，零需求用户可在他人冻结后继续涨份额；DRF 不满足 resource monotonicity——内存从 18 翻到 36 GB，B 反而从 2 任务降到 1.5，这是 sharing incentive 加 Pareto 的必然代价而非 bug。落到平台，Volcano drf 管瞬时、fairshare 管历史衰减，Kueue 按 DRS 排序抢占可证无互相抢占环；而公平只解决分多少，租户隔离还要 NetworkPolicy、节点亲和与沙箱另管一段。下表汇总本章论断与数值，供查阅。

| 论断 | 公式 / 数值 | 回指 |
| --- | --- | --- |
| 主导份额 $s_i = \max_r a_{ir}/c_r$；DRF = 对主导份额 max-min；单资源退化 max-min | 式 (1) | §2、练习 1 |
| Algorithm 1 progressive filling：选最穷用户加任务，放不下即停；9 CPU/18 GB → A3⟨3,12⟩ B2⟨6,2⟩ 各 2/3、CPU 9/9 | 式 (2)、Table | §3、练习 1 |
| sharing incentive：每用户主导资源 $\ge 1/n_{\mathrm{user}}$（首饱和资源 + 同速率） | 命题 1（Thm 10） | §4、练习 2 |
| 主导份额均衡需 strictly positive demands；零需求反例破坏均衡 | 命题 2（Thm 13） | §4 |
| envy-free（嫉妒推份额不等 + 冻结时序矛盾）；Pareto（引理 8 + 比例分配）；strategy-proof（谎报时序矛盾） | 命题 3/4/5（Thm 11/9/12） | §4、练习 4 |
| 离散 GPU 桥：偏差 $\le 1$ max-task；8 GPU/12 GB 例离散 2/4 vs 连续 1.8/4.8，dev 0.2/0.8 $\le 1$ | 命题 6（Thm 7） | §5、练习 3 |
| DRF 不满足 resource monotonicity（Thm 6 不可能性）；内存 18→36 使 B 2→1.5 任务 | 命题 7（Thm 6） | §5、练习 3 |
| Volcano drf（瞬时）+ fairshare（历史衰减 240 min）；Kueue DRS 无抢占环（引理 1/2 矛盾） | §6 | §6 |
| 配额层级 namespace ResourceQuota → ClusterQueue → DRF；公平 ≠ 隔离（NetworkPolicy/节点亲和/沙箱→9.1） | §6 | §6、2.2 |

## 练习

1.（计算 · [10]）DRF 例代入（式 (1)(2)）：9 CPU + 18 GB，A 任务 ⟨1,4⟩、B 任务 ⟨3,1⟩。(a) A、B 的每任务主导份额与主导资源；(b) progressive filling 终态各得几任务、分配向量；(c) 终态主导份额与饱和资源。校验：(a) A 2/9 内存、B 1/3 CPU；(b) A3⟨3,12⟩ B2⟨6,2⟩；(c) 各 2/3、CPU 9/9，与 §3 Table 逐数一致。
2.（推导 · [20]）证明命题 1（sharing incentive）：(a) 设首个饱和资源 $k$、占 $k$ 最大用户 $i$，证 $t_{i,k} \ge 1/n_{\mathrm{user}}$；(b) 由主导份额定义推 $s_i \ge t_{i,k}$；(c) 用同速率增长把下界传播到所有用户；(d) 说明单资源时退化为 max-min。校验：(a) $\sum_j t_{j,k} = 1$ 故最大者 $\ge 1/n_{\mathrm{user}}$；(c) $n_{\mathrm{user}} = 2$ 时各 $\ge 1/2$，与 §4 代入一致。
3.（计算 · [30]）resource monotonicity 反例与离散桥重算（§5）：(a) 9 CPU/18 GB 连续 DRF 的 A/B 任务数；(b) 内存翻到 36 GB 后连续 DRF 的 A/B 任务数；(c) 比较 B 的变化，判定是否违反 resource monotonicity；(d) 8 GPU/12 GB 例算离散与连续 GPU 分配偏差，验证 $\le 1$ max-task。先预测 (c) B 涨还是降再算。校验：(a) A3 B2；(b) A4.5 B1.5；(c) B 2→1.5 降，违反；(d) 离散 2/4 vs 连续 1.8/4.8，dev 0.2/0.8 $\le 1$，与 §5 逐数一致。
4.（推导 · [30]）证明命题 3（envy-free，反证）：(a) 设 $i$ 嫉妒 $j$，推 $j$ 在 $i$ 主导资源上份额严格更高、故 $s_j > s_i$；(b) 设 $r$ 冻结 $i$ 于 $t_i$，证 $j$ 也需求 $r$ 且 $t_j \le t_i$；(c) 由同速率在 $t_j$ 份额相等、此后 $i$ 可涨，推 $s_i \ge s_j$ 矛盾；(d) 指出引理 8 在哪步用到。校验：(c) 矛盾 $s_j > s_i$ 与 $s_i \ge s_j$；与 §4 命题 3 路线一致。

## 参考

- [Ghodsi et al., 2011](../references.md)：Dominant Resource Fairness: Fair Allocation of Multiple Resource Types（key: drf），[B] 无 arXiv，标 USENIX 原始出处，NSDI 2011，Ghodsi/Zaharia/Hindman/Konwinski/Shenker/Stoica（UC Berkeley）六作者，2026-11-29 核实——主导份额定义 §4、Algorithm 1 §4.2、9 CPU/18 GB 例 §4.1/Table 1、四必需性质 §3、Thm 6（resource monotonicity 不可能）§6.1.3、Thm 7（离散 ≤1 max-task）§6.2、Appendix A Thm 9（Pareto）/10（sharing incentive）/11（envy-free）/12（strategy-proof）/13（均衡，strictly positive demands）/14（population monotonicity）、Lemma 8（每用户饱和资源）（§2-5）
- [Kueue, docs](../references.md)：Kueue 官方 docs（key: kueue-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——Fair Sharing DRS（fairSharing.weight/weightedShare）、Preemption based Fair Sharing stable v0.7、「两 workload 不互相抢占」证明（引理 1/2 + 链推论 + 层级局限）（§6）
- [Kubernetes, resource-quotas](../references.md)：K8S ResourceQuota docs（key: k8s-resource-quotas），[C] 官方规格披露·一手权威，2026-11-29 核实——namespace 级配额、PriorityClass scope 限高优 Pod、LimitRange 默认/上限、配额层级（§6）
- [Volcano, docs](../references.md)：Volcano 官方 docs（key: volcano-docs），[C] 官方规格披露·一手权威，2026-11-29 核实——drf plugin 主导份额排序、fairshare plugin 历史用量衰减（半衰期 240 min、不抢占运行中）（§6）
- 2.2 / 2.1 / 6.3 / 7.2 / 9.1（纯文字指引，不挂链接）：队列配额 cohort 借用（2.2）、gang 原子准入（2.1）、多租户公平队列取 DRF 结论（6.3）、混部干扰隔离 QoS/LLC/MBW（7.2）、沙箱隔离机制（9.1）——本章只点边界不展开
