# cluster W4 全分支终审 — P7 混部利用率 + P8 观测可靠性（整波一致性）

- 日期：2026-11-30
- 角色：全分支终审 reviewer（fresh context，不继承写作/审查上下文，不派 subagents，read-only + 写本档案）
- 范围：W4 全 6 章（cluster/07-colocation/01..03 + cluster/08-observability-reliability/01..03）+ 29 图（cluster-p07.mjs 16 / cluster-p08.mjs 13）+ refs/glossary + 根 README + 整波一致性
- 输入：main 16cb0d2（W4 收官）；spec §4.3/§5 P7-P8/§6.3/附录；T5 档案 docs/reviews/cluster-w4-review-p7p8.md + .superpowers/sdd/…/review-p7/p8-report.md + rereview-round1-report.md + quality-report.md；recap 源章（training 7.3/7.4/4.4、inference 8.5/9.1/1.3/1.1、gpu 11.2/11.1、cluster 1.2/1.4/2.2/3.3/3.4/6.3）
- 方法：① 独立 Python 重算全部数值脊柱（/tmp/cluster-w4-final/verify_numbers.py，python3 -I，315 断言 + MC 全会话复现）② recap 源章逐锚本地核 ③ 符号/禁词/process-leak/rescape grep ④ refs parse-check + forward/reverse 独立交叉核（verify_refs.py）⑤ build:content 冒烟 + 图注入 registry↔generated 双向核（verify_figs.mjs）⑥ 四注调和 + README 核

## 0. 总判定

| 维度 | 结论 |
| --- | --- |
| **S1** | **0** |
| **S2** | **0** |
| **S3** | **5**（全 deferred 记 ledger，非阻塞，见 §1） |
| 数值脊柱 | **315/315 直接断言 PASS** + MC 4 值全会话精确复现（唯一初判差为印出代码省略 large-n 段，补回后逐位闭合，S3-5） |
| recap 链 | **全 6 章逐源忠实，无越界**（min-exp 证明是 spec 指定增量，关系 recap） |
| refs | parse-check **groups=10 / entries=105 / glossary=199**；禁竖线/等级单值/日期格式全过；forward+reverse 图闭合（8.2 书目 bullet 微差 → S3-1） |
| 图 | build 冒烟 **cluster 29 章/8 Part/105 refs**；**29/29 injected 各恰一次、无 orphan**；caption fix 后口径逐数合；redraw 两处坐标修在源；QA PNG 新鲜（mtime 晚于 mjs） |
| R2 机械面 | lint OK ×6；rescape 0；禁词 0（W4）；练习四档非递减 ×6；总结回指 ×6；**W4 六章 process-leak 0** |
| 四注 | reclaim 两式 / DCGM 两模式 / ROI 边际调和 / fleet spine 跨章 —— **全在且准确** |
| README | 根 README L15「W1–W4 已上线（29 章 live）」+ L38 状态行「cluster W1–W4 上线（29 章）」✓ |
| **Ready to merge** | **Yes** |

**一句话**：W4 六章的数值脊柱经独立重算全部闭合（含 ROI 边际 18432/净 16124.8、hard-SLO 43.75、G=95.7819%、fault domain 1440.6 vs 1251.5、break-even 两路线差 1.11e-16），recap 纪律干净，refs/图/机械面全绿；5 项 S3 均为措辞/完备性/预存债类，记 ledger 交 W6 sweep，不需 fix wave。

## 1. Findings（S3 ×5，全 deferred）

| # | 位置 | 观察 | 证据 | 处置 |
| --- | --- | --- | --- | --- |
| S3-1 | 8.2 参考节 | body §5 引 [Wan et al., 2024]（bytecheckpoint）但参考节无对应书目 bullet（inline 引文已带全元数据 arXiv/grade/venue/repo/节号） | verify_refs.py forward/reverse 唯一旗标；refs 条目存在且 citedBy=3.3,8.2 已回写、链接可解析、arXiv ID 在册——refs 图本身闭合；此即 re-review round 1 接受的 inline 修复形态（T5 S3-4 两选项之一） | deferred：可选补 bullet 与兄弟章一致；非缺口（refs 侧 0 缺口成立） |
| S3-2 | cluster-p07/p08 图紧标签 | tidalSwitch 4 处「u=0.5/0.85/0.4」、reclaimFlow 标题「(1−u)」、ROI 坑注「低 u/高 u」、p08 inverseLaw 两路线注「c_fix/(u·Ṫ_cap)」用裸 u，与章 D1 修后 u_GPU/u_CPU 口径未对齐 | grep cap 字符串；图内语义无歧义（无 quota/时价混场），spec §4.3 禁裸 u 约束对象为章内数学记号；QUALITY 咬合维已过 | deferred：W6 sweep 图标签统一 u_GPU；非阻塞 |
| S3-3 | 1.4 L174 / 3.2 L169（pre-existing W1/W2） | 「留 8.1 research pass」「版本状态以 research 核实日期为准」——全 cluster 扫描仅存的方法论级 research 提及 | git log -S 定位 ee53036（W1）/80d182d（W2），非 W4 diff；cluster/README L19 公开载明 research-pass 纪律；W2 F1 同类预存债先例（internal-ID 纪律晚于 W1）；DCGM diag r1–r4 / T4 GPU 为技术假阳排除 | deferred：W6 micro-sweep 一行级（沿 W2 F1 通道）；W4 本体 0 |
| S3-4 | C_cap 跨章双语义（pre-existing） | 7.1 在线 request 容量 vs 2.2/8.2/8.3 集群总容量；各章章首均已声明，spec §4.3 表未列 C_cap | T5 S3-5 原判定「接受留 brief/下波统一」；cluster/README W4 行已记「接受留 W6 sweep」；7.2「专归」句宜收窄 | deferred：W6 统一（spec 补行或翻译注）；非 W4 引入 |
| S3-5 | 8.2 §3 MC 代码块 | 印出代码省略 large-n 实验段：单独跑印出块得域相关 1.10941，与印出注释 1.10918 差 0.02% | 本审复现：独立 1.25037/生存 0.67081/0.44794/0.20381 逐位合；在生存循环与域对照之间插入 large-n run（n=16384、λ=1/M1 精确值、2 万样本）后，域 1.10918 与 large-n 10004.6 **逐位复现**——writer 全会话值真实，仅印出块不完整；章自设 ±0.5% 容差内，re-review 已接受 | deferred：可选加半句「large-n 实验先于域对照跑」保逐位复现；非阻塞 |

无 S1/S2，**不开 fix wave**。

## 2. Verification log

### 2.1 数值脊柱独立重算（verify_numbers.py，python3 -I，315 断言全 PASS）

| 章 | 覆盖 | 关键值（重算=章印） |
| --- | --- | --- |
| 7.1 | reclaim/N-sigma/阈值/GPU 式/利用率账/练习全锚 | 48 核=48000 milli；承诺 128/96≈1.33、物理 68≤96；阈值 57.6≥48、thr40→38.4；Peak 35→mid 45=min(45,57.6)；σ8→44/36；R_GPU 75.2；20.8%→70.8%（3.4×）、误用分母 53.1% |
| 7.2 | CAT/MBA/耦合/full-grid Pareto/suppress/练习全锚 | 12+4=16、CBM 或 0xffff 与 0；miss 0.75/0；MBA 40≤100、帽和 120、扩核 80 守 40 须 f0.25；耦合 75/25 vs 40；四网格行逐格；**full-grid A≥0.99 上界 w_BE=7、TP=175/4=43.75**、w7 L=15 exact、平台区 w<7 被 7 支配、A≥0.9→w8/TP50；suppress 10.4→2.4/0.4/0；redis −7.9%/+8.7%、RSS+25MiB |
| 7.3 | fleet 聚合/潮汐/ROI 边际/练习全锚 | 昼 37478.4 夜 32563.2 D=70041.6/98304=**0.7125**；节点等权 0.5 vs 卡等权 0.6333（−0.1333）；ΔB=7833.6、ū2=0.7921875 exact；守恒 1228.8/(256×12)=0.4；C_switch 360s 往返 720s；**break-even 720/(3600×0.85)=0.2353h=14.1min**；K_switch 307.2；**rental 9216=384 卡×24h→18432、净 16124.8、card-equiv 4096→3712**（3712 卡 D-fixed busy=70041.6 精确闭合）；误用 19777.1 高估 1345.1=7.30%；D+ΔB 口径 4554 卡/21989 同样高估 |
| 8.1 | 存储/MFU/误报/练习全锚 | S=106496、rate≈7100、Disk 27.6GB（精确 27.604 同舍入）、翻倍 55.2；MFU 916761.6/2165248=**0.4234** vs 卡数 0.4333（+0.0099）、B200/H100 2.27；z3.33 p_fa4.29e-4 E**10123**；85°C z5 p2.87e-7 E6.76；for k4 p^4=3.39e-14 E≈8e-7 |
| 8.2 | 规模律/fault domain/goodput/fleet 加权/备机/杠杆/投资/练习全锚 | MTBF 10012（2.78h）、M1=1.64037e8≈5.20 GPU·年、每卡年 0.19；131072→1251.5 恰 1/8、T* 77.506→27.4（1/√8）；M1/128≈14.8 天；拆分 60/25/10/5 闭合 9.988e-5、λ_ind3.658e-9/λ_dom1.951e-7、M1'8.66 年、每域 59.3 天；**8× λ'6.942e-4→1440.6 vs 1251.5（+15.1%）**、常数份额 15%→2.16%；放置 10012/8010/5721（−20%/−42.9%）；L 四项 0.3871/0.3871/2.9465/0.4975%、**G=95.7819%**、四项+G=1@1e-12、C(T*)0.7741%+2.9465%=3.7206%、G'96.2794%、R 双计 93.33%（G'−Lr 口径）、交叉项 0.0019/0.0185pp、R 占损失 69.9%、restart/ckpt 7.6×；φ0.04796 vs 线性 0.049152；fleet 0.900044 vs 0.945（4.50pp）、三作业 0.901774 vs 0.94（3.82pp）；Poisson(4) 尾 37.116/11.067/2.136/0.284/0.027%、E[W]/R_eff/G 表 82.436/93.129/95.398/95.741/95.779% 逐行；SLO 预算 5%−1.2716%=3.7284%→**R_eff≤373.3→最小 8 节点**；杠杆 +2.612/+1.473/−1.491/−4.450/+0.398/+0.227、可加 4.085=2.612+1.473（放置杠杆按新 MTBF 重优化 T* 复算闭合）；τ300/600 −0.824/−2.272pp；投资 428.0GPU/855.9/791.9/13.4、371.7/743.5/23.2（exact Gsp 差）；Λ0.4 P(>2)=0.79% |
| 8.2 MC | seed 20261130 全会话复现 | 独立 **1.25037**、生存 **0.67081/0.44794/0.20381**、large-n（λ=1/M1）**10004.6**、域相关 **1.10918** —— 四值逐位合（S3-5 说明印出块省略段）；理论 1.25/1.11111、误用独立低估率 11.1%/高估 MTBF 12.5%；ex4d 三反例 1.0/1.11111/1.17647 |
| 8.3 | 统计复用/TCO/quota/分摊/反比律/break-even/采购/练习全锚 | σ√625=25→160 vs 180 省 20=**11.11%**；r 扫 0.3/0.5/0.8/1→166.75/170.83/176.48/180（红利 7.36/**5.10**/1.95/0%）；三租户 √725→193.85 vs 230 省 15.7%；量子化 20/23 节点 192/216、反例 161→8.70%；TCO 7812.5+1452+2000+1500+800=**13564.5**（占比 57.60/10.70/14.74/11.06/5.90%）、u_eff 1.5485、fleet 2604384、c_fix 297.30、在线 272.53（exact 176×13564.5/8760）；Ṫ_cap 6090.8、满载 0.04881 vs 租金 0.057792 便宜 15.5%、在线池 0.04474、overhead 1.0909；超卖 4=2.27%、z2.64 P0.41%/z1.886 P2.97%（7.2×）；离线 128>64 拒 50%、谷 66 P46.8%；ρ0.8 W_q16h W_soj20h；分摊 2.5234/2.4225/2.4775、账单 151.40/121.12/148.65/123.88/150.30/122.23 守恒、闲置 61.94（22.7%）；ex3d **1.9466<3.1146**、双方退回 2.4775；反比 0.4→0.12203（2.5×）；**break-even 0.7742/0.8446 两路线差 1.11e-16**；租买差 1370976/754272/445920/+43（显示舍入残差）/−324960、exact ube 差 0；k_hit 3.224 窗口 0.224 月≈6.7 天、g 扫 4.813/1.953/1.000；云补口 2279=0.09% |
| 练习舍入锚 | 8.2 ex1 / 7.3 ex4 | 1.6404e8/131072=1251.5、1.640e8→1251.2（差 0.3 舍入注成立）；T* 比 √8=2.828 |

舍入约定对齐章口径（电力用 gpu 11.1 §8 已发布 1452；Disk 用显示 rate≈7100 与精确值同舍入 27.6；u_eff 计算用精确值、1.5485 为显示舍入——章 §3 舍入注已声明）。

### 2.2 recap 链逐源忠实（本地源章逐锚核，无越界）

| recap 项 | 源位置（本地核） | 结论 |
| --- | --- | --- |
| 8.2 规模律关系 M_1/d + 八倍锚 | training 7.4 L176 练习 3：关系已给、校验「恰缩到八分之一」、**未给证明** | 关系 recap、min-exp 证明=spec §6.3 指定增量 ✓ |
| 8.2 中断统计 | training 7.3 L65/L79：466/47/419、~78%、58.7% vs 268/419≈64% 张力照录不调和、3 人工、>90% | 逐字相符，不重推 ✓ |
| 8.2 MTBF/C(τ)/T* | training 7.4 式 (2)(3)(4)（L126/133/142） | recap 不重推 ✓（10012 为式 (2) 同式精化，非新推导） |
| 8.1 MFU 定义 | training 4.4 L105 式 (2) 6N·token/P_peak、MoE N_act、不含重算、dense 峰值、L124「集群级真实吞吐还要在 MFU 上再乘这一层」+ DeepSeek 20 SM | 逐字相符，增量=fleet 峰值加权 ✓ |
| 8.3 USD/M | inference 9.1 L229 式 (12)、L234 0.0578/0.443/7.67×、471040 token/s（=4710.4/req）、L16 u_P=u_D=2 教学、38 USD 收入口径 | recap 不重推，增量=fleet c_fix 分子 ✓ |
| 8.3 电力 | gpu 11.1 L280-288 式 (4)、10.2kW/PUE1.3/8760/0.1→11616/1452、「电力约租金十分之一」 | 逐字相符 ✓ |
| 7.1/7.3 训推共调度 | inference 8.5 L162 doc L119 逐字 + L164 坑注（集群间非引擎内） | 引文逐字、坑注同构 ✓ |
| 7.3/8.3 冗余 quota | inference 8.5 L119 式 (7) u=n_demand/n_online、u_max0.8、1.25×/25%；8.5 全章 \bar{u} grep=0 | 翻译注准确 ✓ |
| 7.3/8.3 排队余量 | inference 9.1 L72/84-88 三上界 0.722/0.877/0.891→ρ_P0.72；inference 1.3 L163/169/177 式 (8)(9)(10) | recap 代入不重推 ✓ |
| 8.3 TTFT/排队预算 | inference 9.1 L16「TTFT 0.5s…排队延迟预算 q=0.2s（扣 0.3s）」 | F2 修后逐字相符 ✓ |
| 7.3/8.1 DCGM 语义 | gpu 11.2 L288-292（1001/1002/1005）+ L317 采样纪律「低于间隔的瞬时尖峰不可见」 | recap ✓ |
| 7.2 GPU 共享 | cluster 1.2 L188-192 §7 表 56/80/32、0.08/0.80/0.32、搁浅 24GB=30%、命题 1 TP 守恒、命题 2 Σu≤1 | 表逐字、k→k_rep 翻译注 ✓ |
| 8.3 cohort/过载/归属 | cluster 2.2 §3 守恒 Σa≤Σq；6.3 L88-102 命题 3 B(t)=(d−r)t/式 (4) 1−r/d、L184 交叉补贴 3.27≈3.3× | recap ✓ |
| 8.1 基数下界 | cluster 1.4 L183 式 (3) S=n_GPU·k_fields | recap ✓ |
| 8.2 R/备机/δ0 | cluster 3.4 L171 R=15+30+60+120+10+60=295、L124 式 (1) E[n_occ]=ΛT_repair、Λ1/T_repair4、追平<15min；3.3 L46 δ0=0.3 | recap 不重证 ✓ |
| 8.1 TTFT/TPOT/𝒢 | inference 1.1 L44/49/86 定义 | recap ✓ |

### 2.3 符号统一

- 裸 $u/n/C/q/p$ grep W4 六章 = **0**；u_GPU/u_CPU/u_quota/u_eff/u_P/u_D 章首声明齐全；\bar{u} 时间平均定义在 7.3 §1（8.5 无 \bar{u} 翻译注对源核 ✓）。
- G vs 𝒢 vs training G：7.3/8.1/8.2/8.3 章首声明 ✓；p_fail/λ_fail 禁混 gpu per-flit p 明示（8.2 L15）✓；k_rep vs k 消歧（7.2 L19/L192）✓；ρ 专归排队、r_corr 相关系数（8.3 L60）✓；C(τ) 浪费率函数与 C_cap 无关注（8.2 L18）✓。
- C_cap 双语义各章章首声明（7.1 在线 request / 8.2/8.3 集群总）→ pre-existing S3-4（T5 S3-5 接受，W6 sweep）。
- 7.3 潮汐图裸 u（D1）已修 u_GPU ✓；图紧标签裸 u → S3-2。

### 2.4 refs（verify_refs.py）

- parse-check：**groups=10 / entries=105 / unique keys=105 / glossary=199**；escaped-pipe 0；等级单值（[A]/[B]/[C]/[W]/教学参照）0 违规；混合档 0；日期格式 0 违规。
- forward：六章 declared keys 全在册、citedBy 全含本章、body 引用 label 与参考节对齐、arXiv ID 全在册。唯一旗标：8.2 Wan et al. inline 引文无书目 bullet（S3-1，refs 图闭合）。
- reverse：refs 凡 citedBy 含 W4 章者，章内均 declare（28 条目覆盖核毕）；harvestvm 移除 7.1、vllm-weight-updates-docs 空 citedBy 两反向修正落地 ✓。
- 条目数值与章闭合：llama3 466/47/419/78%/58.7%/268/419、megascale 55.2%@12288、unicron 三数三场景、asi 155410/68→93/6%、mlaas 0.042/P90 82%、fgd 49%≈290、google-eurosys21 +10-16%、borg 两「20%」、katalyst-blog 23→60、alibaba 10→45/>50%、c-koordinator >90.3%/16.7-36.1%、dcgm-exporter 179/27/26+1、koordinator-docs limit−reservation ✓。

### 2.5 图 injected + caption（verify_figs.mjs + build 冒烟）

- `npm run build:content`：**cluster 29 章/8 Part/105 refs/14.8 万 CJK**，断言 {29,8,50} 过；回归 models 51/345、training 39/87、inference 37/83、gpu 41/88 全绿。build 只触 gitignored site/src/generated，tracked tree 无漂移（models/10-audio 4 文件为 other-session pre-existing）。
- registry↔generated 双向核：**p07 16 + p08 13 = 29 registered = 29 injected，各恰一次，无 orphan**（7.1=5/7.2=6/7.3=5/8.1=4/8.2=5/8.3=4）。
- caption fix 后口径逐数 grep：TP **43.75**（w_BE≤7 非 4）/ ROI **18432/净 16124.8/384 卡/4096→3712/非 19777.1**（含 1345.1/7.30%/21989）/ G **95.7819%**（四项 0.3871/0.3871/2.9465/0.4975、份额 9.2/9.2/69.9/11.8、0.7741/0.7742 舍入差）/ 注册表 **26+1 label** / fault **1440.6 vs 1251.5（+15.1%）** / 备机 **8 节点**（R_eff≤373.3、Λ 跨章注）/ 0.7125/14.1min/20:00 tick/768 卡/1228.8 守恒 / 13564.5/1.5485/2604384/297.30/0.04881/0.0578/15.5%/0.04474/1.0909 / 0.7742/0.8446 / 0.4234/0.4333 / 27.6GB/106496/7100 / 10123/6.76/8e-7 / 11.11%/5.10%/1.95% / 48 核/45/75.2/20.8→70.8/10.4/40GB/s —— 全合。
- redraw 修在源：p07 fig-8 `cap(X(7)-6, YT(43.75)-6, 'TP 封顶 43.75', {anchor:'end'})`（L456）；fig-12 释放虚线终点 `128 196` + `arrowHead(128,196,0,1)` 向下（L637-639）。
- QA 档案：figs-cluster-p07 16 PNG + p08 13 PNG 齐；fig-8.png mtime 1795981552 > p07.mjs 1795980415、fig-6.png 1795981558 > p08.mjs 1795979415 → 截图对应当前（修后）源码。QUALITY 28 放行+1 redraw 修闭环档案在案。

### 2.6 R2 机械面 + process-leak

- lint-chapter.sh ×6 = **LINT OK**（含 lint-math-boundary 全规则）；display 反转义独立 raw grep（代码围栏外 $$ 块，9 形）= **0**。
- 禁词（呢/both/其实/我们不妨/由此可见/不难发现/总而言之/接下来我们/本节将/正如前面/如前文所述）W4 六章 = **0**（1.4 L75「but not both」为 NVIDIA 官方英文逐字引文，合法，pre-existing）。
- 练习四档 ×6：[10/20/30/40]（7.1/7.2）、[10/20/30/30]（7.3/8.1/8.2/8.3），非递减、≥1 [10]/[20]、≤1 [40]、每章 ≥1 证命题（7.1 ex2/7.2 ex2+ex4/7.3 ex3/8.1 ex3/8.2 ex2/8.3 ex3）、计算/代码题校验锚齐全 ✓。总结表回指列 ×6 ✓。章脊口径表 ×6 ✓。
- CJK 独立计数（剥围栏/display/inline/code/参考节）：7.1=5306 / **7.2=5605≥5500** / 7.3=6144 / 8.1=4367 / **8.2=9508≥5500** / 8.3=6474，全过门槛。
- **process-leak：W4 六章全模式（W[0-9]/T[1-8]/r[0-9]/research/evaluator/writer/brief/subagent/⟨verify⟩/SDD/adversarial/finding）= 0**。全 cluster 扫描：1.4 L174/3.2 L169 两处 pre-existing「research」方法论提及（W1/W2 commit，S3-3）；DCGM diag r1–r4、T4 GPU 为技术假阳排除；W1 r1/W0 指针债（W2 F1）已不见残留。
- N1/N2 fix round 2 落地核：8.2 L449 已改日期式「2026-11-30 逐字复核」；练习 4(d)「两两配对完全相关（1≡2、3≡4，对间独立）」✓。D1-D4 全修核（7.3 图 u_GPU / 8.3 另取教学到达率非 thinning / 7.3 总结式 (6)/(7) / 8.3 舍入注）✓。

### 2.7 四注调和（item 7）

1. **reclaim 两式关系注**（7.1 L102）：实现 limit−reservation + resource-model 逐字引 + 三替代映射（request 代 limit/瞬时 usage 代预测 reservation/乘性 s_safe 代安全余量）+ 阈值 60 截断指针；7.3 §4 L96/§6 L148 两处「两式关系见 7.1 §4」指针 ✓。
2. **DCGM 两模式漂移注**（8.1 §2 L27-32）：同 ID 改名（别名）vs 新 ID 替换（弃用换单位）表 + FB_USED 252 MiB≠1627 B 差 2^20 反例 + 156 mJ/1611 J 差 1000 坑注 ✓；refs dcgm-docs/dcgm-exporter 条目 Pattern A/B 同步 ✓。
3. **ROI 边际口径调和注**（7.3 §7）：坑注（ū2 含 ΔB 双重计 + mix 估值错）+ D 与卡数基准显式声明（固定需求=ΔB、省卡=专用训练卡、fleet 不变 card-equiv 3712）+ 提点调和两高估口径（19777.1/7.30% 与 21989）+ 采边际 18432 与 §5 收益账同口径 ✓。
4. **fleet spine 跨章注**（8.2 §7 L335）：16384/2048（沿 3.3/3.4）vs 8.1/7.3 4096/512 两群不同 fleet、Λ 随节点数扩不可互代（1 vs 0.1）、T_repair=4h 工艺时间三章同取、跨章只比结构不比绝对台数；8.3 §2 L116 镜像注互指一致 ✓。

### 2.8 README

- 根 README L15 cluster 行「W1–W4 已上线（29 章 live，全书 W5–W6 推进中）」+ L38 状态行「cluster W1–W4 上线（29 章）」✓。
- cluster/README W4 审查记录行（L216）在案：S2×6 全修/re-review 18/18、S3 判定、N1/N2 fix round 2、D1-D4 全修、refs 回写 + glossary 179→199、断言 {29,8,50}、QA 全绿记录完整 ✓。

## 3. 处置与结论

- **S1=0 / S2=0 / S3=5（全 deferred）**。数值脊柱 315 断言 + MC 全会话复现全闭合；recap 全源忠实无越界；refs 0 缺口（parse-check 10/105/199）；29 图 injected 无 orphan、caption 与章与 refs 逐数闭合；R2 机械面全绿；四注准确；README 29 章。
- S3 ledger（交 W6 sweep，不开 fix wave）：S3-1 8.2 bytecheckpoint 书目 bullet（可选）/ S3-2 图紧标签裸 u 统一 u_GPU / S3-3 1.4/3.2 pre-existing research 提及一行级 / S3-4 C_cap 跨章双语义统一（沿 T5 S3-5 裁定）/ S3-5 8.2 MC 印出块补 large-n 段半句注（可选）。
- **Ready to merge：Yes。** W4（main 16cb0d2）整波一致性终审通过，可合入；W5 开工放行沿 cluster/README W4 行裁定。

**档案产出**：本文件（唯一）。未派 subagent；未改任何章节/refs/图/兄弟维文件；read-only 审查 + 写本档案 + 隔离临时脚本（/tmp/cluster-w4-final/，python3 -I / node）；build 冒烟只触 gitignored generated，tracked tree 无漂移。
