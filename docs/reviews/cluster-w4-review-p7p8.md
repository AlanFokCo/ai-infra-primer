# cluster W4 对抗审查 — P7 混部利用率 + P8 观测可靠性（T5 fresh evaluator）

- 日期：2026-11-30
- 角色：fresh adversarial evaluator（不继承写作上下文，不派 subagents，read-only + 写本档案）
- 范围：全 6 章 — `cluster/07-colocation/01..03`（7.1/7.2【重】/7.3）+ `cluster/08-observability-reliability/01..03`（8.1/8.2【重】/8.3）
- 输入：6 章成品 + spec `2026-11-29-cluster-dimension-design.md` §5 P7/P8 + §4 + §6.3 + 附录 + STYLE_GUIDE + rubric + R2 style sheet + `cluster/references.md` + research `cluster-w4-sources.md`（T1）+ writer task-2/3/4-report + recap 源章（training 7.3/7.4/4.4、inference 8.5/9.1/1.3/1.1、gpu 11.1/11.2/1.1、cluster 1.2/1.4/2.2/3.3/3.4/6.3）
- 方法：① 独立 Python 重推导全部数值账（344 项，`/tmp/cluster-w4-eval-scripts/rederive.py`，`python3 -I`，不凭 writer log）② 自行 curl 一手来源核事实（GitHub contents API pin tag + 官方 docs/blog + arXiv HTML）③ recap 源章逐句忠实性核对 ④ lint/CJK/rescape/练习分级独立复跑 ⑤ writer concerns 逐条复核

## 0. 总判定

| 维度 | 结论 |
| --- | --- |
| **S1** | **0** |
| **S2** | **3**（7.1 reclaim 口径注缺失 / 7.3 ROI 固定需求口径自相矛盾 / 8.3 练习 3(d) 校验答案错） |
| **S3** | **8**（措辞/完备性/引用/符号级，逐条判定见 §1） |
| **强制重推导** | **344/344 PASS**（独立 Python；8 项初判 FAIL 经核为评测侧舍入约定差，非章误，见 §2.0） |
| **recap 边界** | **全 6 章合规，无越界 S2**（规模律关系/中断统计/MFU 定义/USD-M/电力式/排队账/训推共调度/GPU 共享均 recap-only；min-exp 证明是 spec 指定增量） |
| **事实核查** | 指定项一手核毕（Koordinator QoS 五类/reclaim=limit−reservation/N-sigma Mid 式/阈值；Katalyst QRM 需增强 K8S；kernel resctrl CAT/MBA；DCGM 两模式漂移 + CSV 179/27/26；NPD kubernetes org 只报不治；MegaScale/ByteCheckpoint/ByteDance 逐字）——详见 §3 |
| **规范** | lint OK ×6；CJK 7.2=5638 / 8.2=9315 ≥5500；rescape 9 形全 0；练习四档非递减 + ≥1 证命题 ×6 |
| **放行** | S2×3 须修复后复审；S3 逐条判定（修复/接受留 brief）；无 S1，核心推导与事实基座稳固 |

**一句话**：六章的机制事实与数值账经独立复核全部站得住（344/344），recap 纪律执行干净；三处 S2 都是「口径/答案」层而非「公式结构」层——7.1 把教学简化式当 Koordinator 源码式且缺实现关系注、7.3 把含潮汐增量的利用率塞进固定需求成本式致 ROI 高估 7.3%、8.3 一道练习校验答案与命题方向相反。修复量小、定位明确。

---

## 1. Findings 表

severity 校准沿 cluster 先例（W0 A-S1-1 gang 死锁见证无效 / A-S1-2 GPU allocatable 式错 = S1「核心推导/事实根本错」；W0 A-S2-2 7.1 reclaim 裸 u/C_cap 口径、W2/W3 忠实性/边界 = S2「口径/忠实/必备注缺失，误导但不破核心结构」；措辞级 = S3）。rubric A.5「事实/逻辑错误」在文风审查语境标 S1，但本波技术 findings 按 spec §6.3 evaluator 约定校准：公式结构正确、仅数值实例口径混用或练习答案局部错 → S2。

### S2（须修复）

| # | 位置 | 断言（章原文） | 证据（独立核） | 建议修正 |
| --- | --- | --- | --- | --- |
| **S2-1** | 7.1 §4.1（L100） | 「这就是 Koordinator『reclaim = request − usage』的量化：request 80 − usage 20 = 60 核闲置，打 0.8 折得 48 核。」式 (1) `R_batch=(1−u_CPU)·C_cap·s_safe` 被表述为 Koordinator 的公式 | **一手**：koordinator.sh/docs/architecture/resource-model（curl 200，2026-11-30）逐字「Four lines: **limit** = the amount of resources requested by the high-priority Pod, corresponding to the Pod request；**usage** = actually used；**short-term reservation** = based on usage in past shorter period, estimation of future；**long-term reservation** = longer history」「The difference between **reservation and limit** is the allocated unused ... can be used to run short-lived batch pods」。即实现口径 **reclaim = limit − reservation**（reservation = 预测 usage + 安全余量），非裸 request − usage。research `cluster-w4-sources.md` §4-5 明令「writer 须注简化式↔实现式关系（reservation≈预测 usage+margin，N-sigma 给 Peak），勿把简化式当 Koordinator 源码公式」。章正文无此注（仅参考条目提「四线」），§4.1 反把简化式归为 Koordinator 量化 | §4.1 补口径注：四线模型（limit=request、usage、短/长期 reservation）；实现 reclaim=limit−reservation，reservation≈预测 usage+安全余量（mid 的 Peak 由 N-sigma 给，§4.2）；式 (1) 是教学简化（裸 usage + 乘性 s_safe），与实现式同源不同形。把「这就是 Koordinator『reclaim=request−usage』的量化」改为「这是教学简化账；Koordinator 实现口径为 limit−reservation，见下注」 |
| **S2-2** | 7.3 §7（L177-193） | 「设有效算力需求 D ... 视为固定」「利用率从 ū1 提到 ū2（**同需求 D**）... ΔC=D·u_P(1/ū1−1/ū2)」「D=70041.6（§3）、ū1=0.7125（无潮汐）、ū2=0.7922（§5 潮汐后）... 日节省 ΔC=19777.1 ... 净 ROI=17469.9 USD/天」 | **独立 Python**：§5 潮汐后 busy = D+ΔB = 70041.6+7833.6 = 77875.2，ū2 = 77875.2/98304 = 0.79219——**ū2 的分子含潮汐新增工作 ΔB，不是固定 D**。把含增量的 ū2 代入固定需求成本式 C=D·u_P/ū，违反章自身坑注「式 (7) 只在『需求固定、口径一致、同价』下成立」。一致口径重算：固定 D 下潮汐缩专用训练池 3072→2688（夜间 +768 填推理空闲），fleet 4096→**3712**、ū=0.7862、省 384×48=**18432 USD/天**、净 18432−307.2−2000=**16124.8**；等价「增量工作价值」口径 ΔB·u_P/u_train=7833.6×2/0.85=**18432**。章值 19777.1/17469.9 **高估 1345.1 USD/天（7.30%）** | 三选一：(a) 固定 D 重算 ū2（fleet 3712、ū=0.7862、ΔC=18432、净 16124.8）；(b) 改框为「同 fleet 多产出的价值」ΔB·u_P/u_train−K，显式声明替代租赁按训练利用率 0.85 跑；(c) 至少加口径注「ū2 含 ΔB，固定需求式给的是上界」。另：C(ū2)=176830.9 用的是精确 ū2=0.7921875；若按显示舍入 0.7922 直除得 176828.1（差 2.8，显示舍入注，值本身正确） |
| **S2-3** | 8.3 练习 3(d) 校验（L316） | 「(d) 反例：若 A 退回闲置配额使 q_A=60 ... 校验：(d) 配额保底下 **A 单价降到与 B 同**（闲置率归零），验证命题 3 的激励方向」 | **独立 Python**：q_A=60、q_B=80、a_A=60、a_B=50、c_fix,online=272.53。配额保底单价 = c_fix·q_i/(Σq·a_i)：A=272.53×60/(140×60)=**1.9466**，B=272.53×80/(140×50)=**3.1146**。**A < B，不相等**（B 仍有 37.5% 闲置）。命题 3 正确（单价随自身闲置率升），A 闲置归零后单价应**低于** B，非「与 B 同」 | 校验改「配额保底下 A 单价降到 1.9466，**低于** B 的 3.1146（A 闲置归零付最少、B 仍囤 37.5% 闲置付更多），验证命题 3 激励方向」。「与 B 同」仅在用量计费口径成立（两租户同 2.4775），勿混 |

### S3（逐条判定，记录不强制修）

| # | 位置 | 断言 | 证据 | 建议 | 判定建议 |
| --- | --- | --- | --- | --- | --- |
| S3-1 | 7.2 §5 命题 3 证明其三（L151） | 「任一配置若再增 w_BE **必降** A_on、再减必降 TP_BE，**无同时改进方向**，Pareto 前沿成立」 | 独立 Python：w_BE=2 与 4 均 m_on=0、A_on=1.0，TP_BE 12.5→25——平台区 w_BE≤4 增 w_BE **不降** A_on（非严格），w_BE=2/f30% 被 w_BE=4/f50% 支配。命题正式陈述「非增/非减」正确，证明其三口语 gloss 过强 | 其三改「当 m_on>0（w_BE>4）增 w_BE 严格降 A_on；w_BE≤4 平台区 A_on 恒 1，增 w_BE 升 TP_BE 不降 A_on，故平台区点被 w_BE=4 支配，前沿自 w_BE≥4 起」 | 修复（证明严谨） |
| S3-2 | 8.1 §2 七族注册表（L38-51） | 「七族注册表 ... 登记全」「k_fields=26（默认启用指标数）」「179 行中 27 行启用=26 指标+1 label」 | 一手 CSV（GitHub contents API @4.9.0，200）：27 启用=26 指标+1 label（DRIVER_VERSION）✓，但表仅列 **21** 项启用；缺 SM_CLOCK_HERTZ(1603)/MEMORY_CLOCK_HERTZ/ENC_UTIL_RATIO/DEC_UTIL_RATIO/VGPU_LICENSE_STATUS 5 项；PROF「关」行亦缺 FP64(1006)/NVLINK_TX(1011)/NVLINK_RX(1012)。k_fields=26 数值账正确 | 补 5 行（时钟/编码解码/vGPU 许可族）或加注「表列七族 21 项，余 5 项见 CSV」；PROF 关行补 1006/1011/1012 | 修复（完备性） |
| S3-3 | 8.2 §8 一手锚表 Unicron 行（L379） | 「Unicron §1｜人工恢复 downtime 示例 68 min（30 hang+9 resubmit+14 env/CUDA+15 recompute）；128-GPU 效率最高 1.9×」 | research §4-13「68min=256-H800 GPT-3 恢复路径例；1.9×=128-GPU 部署试验床；MTBF day-week=128-GPU 集群口径，逐行带条件禁横比」。章未标 68min 的 256-H800 场景，且 §1 指针宜为恢复路径节（§2.2） | 68min 行加「256-H800 GPT-3 恢复路径例」条件；1.9× 标「128-GPU 试验床」；节号核正 | 修复（口径条件） |
| S3-4 | 8.2 §5 goodput 定义（L207） | 「ByteCheckpoint 的 ETTR 逐字『the ratio between the productive training time and the wallclock time of a job』（转引 MegaScale 定义）」 | 一手 arXiv 2407.20143v4 HTML（200）逐字含此句，且 ETTR 定义后引 **[27]=MegaScale**——「转引 MegaScale 定义」**准确**（与 3.3 §3「引 MegaScale 口径」一致）。但 8.2 参考列表无 bytecheckpoint 条目（直引其文却未挂 ref） | 补 [Wan et al., 2024](../references.md)（key bytecheckpoint，已在 refs）链接，或注「经 3.3 转引」。内容无误，仅引用完备 | 修复（引用）/可接受 |
| S3-5 | 跨章 C_cap 语义（7.1 §1 vs 2.2 §1/8.2 §1/8.3 §1） | 7.1「C_cap=在线 request 容量」（spec §5）；2.2/8.2/8.3「C_cap=集群总容量」；7.2「C_cap 专归在线 request 容量（7.1），本章不占用」 | spec §4.3 符号表**未列 C_cap**（仅 §5 7.1 局部定义）；2.2（W1 已发布）已用 C_cap=集群总资源。跨章双语义非本波引入，各章均章首声明 | spec §4.3 补 C_cap 消歧行，或 8.2/8.3 加翻译注「C_cap 本章集群总容量，沿 2.2，区别于 7.1 在线 request 容量」；7.2「专归」句宜收窄 | 接受留 brief / 下波统一 |
| S3-6 | 8.2 §1 章脊（L9） | fleet 16384「沿 3.3/3.4 章脊 Llama-3 405B」 | 3.3/3.4 章脊确为 16384/2048（已核）；7.3/8.1 用 4096（「同 fleet」）、8.3 用 192，各章 R2-2 自锁。8.2 未显式对照 7.3/8.1 的 4096 | 加一句「7.3/8.1 用 4096 卡教学 fleet，本章沿 3.3/3.4 的 16384 卡 405B 章脊」（8.3 §2 的 Λ 跨章注是好范式） | 接受/可选 |
| S3-7 | 8.1 §7 for 推论代入（L189） | 「日期望 4096×5760×3.39e-14 ≈ 8e-7」 | 该式按每个 k-窗计，Prometheus 每极大越限段只 firing 一次，故为 firing 数**上界**（重叠窗多计）；p^k≈3e-14 下数值结论 ≈0 不受影响，章标教学模型 | 注「此为 firing 数上界（按 k-窗计，重叠窗多计），量级 ≈0」 | 接受（教学无害） |
| S3-8 | 8.2 §3（L126） | 「命题 1 的率相加与期望倒数 **both** 通过」 | STYLE_GUIDE §1「中文正文；专业术语保持英文」——both 非术语，中英夹杂 | 改「均通过」 | 修复（trivial） |

---

## 2. Verification log（强制）

### 2.0 舍入约定说明（8 项初判 FAIL 的澄清）

独立脚本首轮 344 项中 8 项 FAIL，经核**全部为评测侧舍入约定差，非章误**：
- 8.1 Disk：脚本用精确 rate=106496/15=7099.733 → 27.604 GB；章用显示舍入 rate≈7100 → 27.605 GB；**均舍入到 27.6 GB** ✓（双倍 55.2 同）。
- 8.3 TCO/租买/break-even：脚本用精确电力 1451.97（=10.2×1.3×8760×0.1/8）；章用 gpu 11.1 §8 已发布舍入值 **1452** → c_TCO=13564.5、fleet TCO=2604384、租买差 1370976/754272/445920/−324960、break-even 行 +43 **逐项精确复现** ✓。+43 是章用舍入 break-even 0.8446 的残差（精确 ube_fleet 代入差=0），章标「≈0（+43）」诚实。
- 对齐章的已发布舍入常数后 **344/344 PASS**。下表结论以对齐后为准。

### 2.1 强制重推导（spec §6.3 本波子集）

| 重推导项 | 独立计算方法 | 结论 | 覆盖 |
| --- | --- | --- | --- |
| **7.2 干扰-利用率权衡（Pareto 单调）** | 由式 (3)-(5) 独立扫 (w_BE,f_MBA)=(2,.3)/(4,.5)/(8,.7)/(12,1)：m_on=max(0,1−(16−w_BE)/12)、L=10(1+2m)、A=min(1,15/L)、TP=min(w_BE/16,f)×100；断言 A_on 非增 ∧ TP_BE 非减 | **PASS**：m_on 0/0/.333/.667、L 10/10/16.67/23.33、A 1/1/.9/.643、TP 12.5/25/50/75 逐格合；单调性全过。**附加发现**：w_BE=2 被 4 支配（S3-1） | §5 表 4 配置×4 量=16 + 单调 2 |
| **7.2 CAT 容量 way 守恒** | exclusive CBM 位计数：0x0fff\|0xf000=0xffff、&=0；w_on+w_BE=12+4=16=W_LLC；K=w·ℓ；miss m=max(0,1−K/ω) | **PASS**：或 0xffff/与 0、12+4=16、K_on12/K_BE4、m_BE.75/m_on0；BE 30%×16=4.8 way | §3 全 |
| **7.2 MBA 每核节流** | B_BE=n_BE·f·B_core=8×.5×10=40≤100；online 8×10=80；帽和 120>100；16 核 f.5=80、守 40 须 f=.25；耦合需求 m_BE×100=75/25 vs 帽 40 | **PASS**：40/80/120/80/.25/75/25 全合；75>40 带宽受限、25<40 容量宽松 | §4 全 + 练习 3 |
| **7.2 CAT-MBA 耦合** | CAT 定 miss→带宽需求、MBA 定 realized 供给；少 way+高 MBA=容量受限、多 way+低 MBA=带宽受限 | **PASS**：方向与数值闭合（kernel resctrl SKL 24 核 240/100、20 线程 50%×5=100 一手核） | §4 耦合图账 |
| **7.2 CPU suppress 条件保护** | C_BE=max(0,thr·C_node−D_on)，thr.65×16=10.4；D_on 8/10/12→2.4/.4/0；D_on>10.4 边界反例 | **PASS**：2.4/.4/0 全合；条件「D_on≤阈值保在线、超阈值 BE 压尽仍不保」成立 | §6 命题 4 |
| **8.2 min-of-independent-exponentials 形式证明** | 独立复核四步证明（事件等价→独立性乘积→指数合并→生存积分）；**Monte Carlo 复现** seed 20261130：n8 λ.1 E[min]、生存 t=.5/1/2、域 8=2×4 λind.1 λdom.05、大 n16384 λ6.096e-9 | **PASS**：证明逻辑有效（独立性仅第二步用）；MC 独立 E[min]=**1.25037**（与章精确一致）、生存 **0.67081/0.44794/0.20381**（精确一致）、域 1.10941（章 1.10918，差 0.02% 因未印出的大 n run 改变 RNG 序，均 ±0.5% 内）、大 n 新鲜跑 10046.5（章 10004.6，均 ±1% 内，理论 10012.3）；率相加+期望倒数证实 | §3 命题 1/2 + MC + 练习 2/4 |
| **8.2 goodput 四项 disjoint + R 归一化** | T*=√(2δ0·MTBF)=77.506；L_ckpt=δ0/T*、L_lost=(T*/2)/MTBF、L_restart=R/MTBF、L_strag=φε/(1+φε)；G=1−四项；对账 C(T*)=L_ckpt+L_lost+L_restart；R 双计反例 | **PASS**：L .3871/.3871/2.9465/.4975%、C(T*).7741%+2.9465%=3.7206%、G=**95.7819%**、G'=96.2794%、四项+G=1（1e-10）、R 双计 93.33%、交叉项 .0019/.0185 pp 全合；disjoint 命题 4 逐对不交成立 | §5 全 + 练习 3(a) |
| **8.2 fault domain（域相关误用独立 + 8 倍常数项）** | 观测总率 9.988e-5 按 60/25/10/5 拆：λ_ind=3.658e-9、λ_dom=1.951e-7、常数 1.498e-5；8 倍 d=131072 域 1024：λ'=6.942e-4→MTBF 1440.6 vs 纯 1/d 1251.5；放置 128/256/512 域 | **PASS**：分率闭合 9.988e-5、M1'=8.66 yr、每域 59.3 天、8 倍 MTBF 1440.6（+15.1%）、常数份额 15%→2.16%、放置 10012/8010/5721（−20%/−42.9%）；误用独立低估率 11.1%/高估 MTBF 12.5% | §4 全 + 练习 3 |
| **8.2 规模律关系 recap（不重推）** | 核对 training 7.4 练习 3 逐字（L176）：关系 M_1/d 已给、八倍缩放已校验、**未给证明**；8.2 补证明=spec 指定增量 | **PASS（recap 合规）**：关系 recap、证明增量，无越界 | §2/§3 |
| **8.3 统计复用 + r_corr 红利** | σ_tot=√(Σσ²+2Σr σ_iσ_j)；独立 √625=25→峰 160 vs 叠加 180 省 20=11.11%；r 扫 .3/.5/.8/1；三租户 √725=26.93→193.85 vs 230 省 15.7%；量子化 ceil(/8) | **PASS**：25/160/180/20/11.11%、r 扫 166.75/170.83/176.48/180、三租户 15.7%、量子化 20/23 节点 192/216、161→21 节点省 16=8.70% 全合 | §2 全 + 练习 1 |
| **8.3 TCO 五项 + 有效时价** | 折旧 250000/4/8=7812.5 + 电力 1452 + 网存 2000 + 运维 1500 + 机房 800=13564.5；u_eff=/8760=1.5485；fleet×192=2604384；c_fix=297.30；Ṫ_cap=176×2.0408×4710.4×3600/1e6=6090.8；USD/M=c_fix/Ṫ | **PASS**：五项占比 57.60/10.70/14.74/11.06/5.90%、u_eff1.5485、2604384、297.30、6090.8、满载 0.04881 vs 租金 0.057792 便宜 15.5%、在线池 0.04474、overhead 1.0909 全合 | §3 全 + 练习 2 |
| **8.3 break-even 两路线交叉** | 时价侧 u_eff/u_P×C_cap/C_online=.7742×1.0909=.8446；USD/M 侧 c_fix/(rent_USD×Ṫ_cap)；租买年差=fleetTCO−176×2×8760×u | **PASS**：纯 .7742/fleet .8446、两路线差 **1.11e-16**、租买差 1370976/754272/445920/+43/−324960、采购 k_hit=ln(1.1)/ln(1.03)=3.224 月窗口 6.7 天、g 扫 4.813/1.953/1.000、云补口 2279=0.09% 全合 | §6 全 + 练习 4 |

### 2.2 数值抽查（非【重】章平台增量）

| 抽查项 | 独立计算 | 结论 |
| --- | --- | --- |
| 7.1 reclaim 48 核 / N-sigma mid 45 / 节点叠加 | (1−.25)×80×.8=48；承诺 128/96=1.333；物理 68≤96；阈值 96×.6=57.6≥48；Peak 20+3×5=35、mid 80−35=45=min(45,57.6)；σ8→Peak44/mid36；阈值 40→38.4；GPU (1−.06)×100×.8=75.2；util 20/96=20.8%→68/96=70.8%（3.4×）、误用分母 68/128=53.1% | **PASS** 全合 |
| 7.3 fleet 聚合 / 潮汐 break-even 14.1min / ROI | 节点等权 .5 vs 卡等权 .6333 偏差−.1333；D=70041.6/98304=.7125；ΔB=768×.85×12=7833.6；守恒 1228.8/(256×12)=.4；C_switch 60+60+240=360s 往返 720s=.2h；H>720/(3600×.85)=.2353h=**14.1min**；307.2 USD；C(ū1)=196608、C(ū2)=176830.9、ΔC=19777.1、fleet 3684、净 17469.9 | **算术 PASS**；**ROI 口径 S2-2**（固定需求前提被 ū2 含 ΔB 违反，一致值 18432/16124.8） |
| 8.1 存储 27.6GB / MFU fleet / 误报 for=4 | S=4096×26=106496、rate 7099.7、Disk 30×86400×rate×1.5=27.6GB、翻倍 55.2；MFU 峰值加权 916761.6/2165248=.4234 vs 卡数 .4333 偏差+.0099、B200/H100=2.27；z=(80−70)/3=3.333 p_fa=4.29e-4 E=4096×5760×p=10123；85°C z5 p2.87e-7 E6.76；for k4 p^4=3.39e-14 E8e-7 | **PASS** 全合 |
| 8.2 fleet 加权 / 备机 SLO / 杠杆 | G_fleet (8×.99+16384×.9)/16392=.900044 vs .945 高估 4.50pp；三作业 .901774 vs .94 高估 3.82pp；Poisson(4) 尾 P(>4/6/8/10/12)=37.116/11.067/2.136/.284/.027%、E[W]=P×4h/n、R_eff、G 表 82.436/93.129/95.398/95.741/95.779%；SLO 预算 5%−固定 1.2716%=3.7284%→R_eff≤373.3→最小 8 节点；杠杆 +2.612/+1.473/−1.491/−4.450/+.398/+.227、可加 +4.085=2.612+1.473；τ300/600 偏离−.824/−2.272；投资 428GPU/855.9/791.9/13.4、371.7/743.5/23.2 | **PASS** 全合 |
| 8.3 quota 双约束 / 离线 / 排队 / 分摊 | 超卖 4=2.27%；z2.64 P.41% / z1.886 P2.97%（7.2×）；离线 128>64 拒 50%、谷 66 P(>112)=46.8%；ρ.8 W_q16h W_soj20h、ρ1.6 无稳态；分摊配额 A151.40/B121.12 单价 2.5234/2.4225、用量 148.65/123.88 同 2.4775、混合 150.30/122.23、三口径守恒 272.53；闲置 40GPU=61.94（22.7%） | **PASS**；**练习 3(d) 校验 S2-3**（q_A=60 时 A1.9466<B3.1146，非「与 B 同」） |

### 2.3 覆盖率

- 强制重推导清单（spec §6.3 本波子集：7.2 权衡 + LLC/MBW、8.2 min-exp 证明 + fault domain + goodput 分解、规模律 recap）：**全覆盖**。
- 数值抽查（7.1 reclaim / 7.3 fleet+潮汐+ROI / 8.1 存储+MFU+误报 / 8.2 fleet+备机+杠杆 / 8.3 容量+TCO+quota+分摊+break-even+采购）：**全覆盖**。
- 独立 Python 断言 **344 项**（含守恒检查：四项+G=1 @1e-10、TCO 五项和、分摊三口径守恒、break-even 两路线差 1.11e-16），对齐舍入约定后 **344/344 PASS**。
- Monte Carlo：seed 20261130 复现，独立+生存精确一致，域/大 n 在 MC 噪声内一致。
- 一手事实核：指定项全核（§3）。recap 源章逐句核（§4）。

---

## 3. 事实核查 log（自行 curl 一手，2026-11-30）

下载隔离 `/tmp/cluster-w4-eval-work/`，脚本 `/tmp/cluster-w4-eval-scripts/`，`python3 -I` 处理。WebFetch 沿 research 被挡通道改 `/usr/bin/curl`；GitHub 用 contents API raw media type pin tag。

| 来源 | 通道/HTTP | 逐字核验 | 章对照 |
| --- | --- | --- | --- |
| Koordinator resource-model | koordinator.sh curl **200** | 四线 limit(=Pod request)/usage/short-term reservation/long-term reservation；「difference between **reservation and limit** ... run short-lived batch pods」 | 7.1 §4.1 简化式≠实现式 → **S2-1** |
| Koordinator qos | curl **200** | SYSTEM/LSE/LSR/LS/BE 五类 + Latency Sensitive Exclusive/Reserved/Best Effort + Guaranteed/Burstable/BestEffort 映射 | 7.1 §3 表 ✓ |
| Koordinator node-prediction | curl **200** | Peak_N-Sigma_v1=mean+N·stdev；「Allocatable[Mid]:=min(Reclaimable[Mid],NodeAllocatable×thresholdRatio)；Reclaimable[Mid]:=max(0,reclaimRatio×Allocated[Prod]−Peak[Prod])」；MidCPUAllocatable≤NodeCPUAllocatable×MidCPUThresholdPercent/100 | 7.1 式 (2)(3)(4) 逐字 ✓；阈值 cap 解读与 mid 式同构 ✓ |
| Koordinator slo-config | curl **200** | cpuReclaimThresholdPercent **60**/memory **65**/memoryCalculatePolicy usage/cpuSuppress **65**/memoryEvict **70**；catRangeEndPercent「L3 Cache way partitioning, L3 CAT required」/mbaPercent「memory bandwidth, MBA required」；cpuReclaimThresholdPercent 措辞「cannot reclaim the unused resources which are exceeding the threshold」（含糊，writer cap 解读已声明） | 7.1 §4.1/§6、7.2 §3/§6 ✓ |
| Katalyst concepts.md | GitHub contents API @v0.5.52 **200** | QRM「extended framework in kubelet ... hint provider similar to Device Manager ... nondiscrete resources (cpu/memory) ... **QRM is implemented in kubewahrf enhanced kubernetes**」（原文 typo kubewahrf）；QoS dedicated/shared/reclaimed/system_cores；reclaimed「suppressed or evicted」 | 7.1 §5 QRM 需增强 K8S ✓、四级 ✓ |
| kernel resctrl | docs.kernel.org curl **200** | cbm_mask=100%；**min_cbm_bits「minimum number of consecutive bits」**（章「最少连续置位数」✓）；sparse_masks 0=仅连续；MBA「core specific mechanism on some of Intel SKUs」；bandwidth_gran/delay_linear「purely informational」/thread_throttle_mode max；mba_MBps 软件控制器；exclusive「schemata overlaps」；SKL 24 核 L2 external 10GBps→240 vs L3 external 100、20 线程 50%×5GBps=100 | 7.2 §3/§4 逐字 ✓（min_cbm_bits 措辞正确，无误） |
| DCGM dcgm_fields.h | GitHub contents API @v4.7.0 **200**（148KB） | Pattern B 弃用注释：GPU_UTIL 203「Use GPU_UTIL_RATIO instead」/FB_USED 252 MiB「Use FB_USED_BYTES」/SM_CLOCK 100「Use SM_CLOCK_HERTZ」/TOTAL_ENERGY 156 mJ「Use GPU_ENERGY_JOULES_TOTAL」；Pattern A alias 段「Deprecated: renamed per DCGM Field Naming Standard」+ POWER_USAGE/XID_ERRORS/GPU_TEMP/PROF_GR_ENGINE_ACTIVE 别名；现行 ID 1613/1627/1603/1611/155/230/310/1648/393/1002 全 OK | 8.1 §2 两模式漂移表 ✓、7.3 §2 field 表 ✓ |
| dcgm-exporter default-counters.csv | GitHub contents API @4.9.0 **200** | **179 行 / 27 启用 = 26 指标 + 1 label（DRIVER_VERSION）**；XID_ERROR help「Value of the last XID error encountered」；5 DCP（GR_ENGINE/TENSOR/DRAM_UTIL_RATIO+PCIE_TX/RX）；ECC/NVLink 错误默认注释 | 8.1 k_fields=26 ✓、XID gauge 有损 ✓；注册表仅列 21/26 → **S3-2** |
| NPD README | GitHub contents API kubernetes@v1.37.0 **200**；kubernetes-sigs 探针 **404** | 「uses Event and NodeCondition to report problems to apiserver」「NodeCondition: Permanent ...」「remedy system」节（只报不治）；CustomPluginMonitor | 8.1 §4 ✓、org kubernetes ✓ |
| MegaScale | arXiv 2402.15627v1 HTML **200** | 「the number of iterations multiplied by the iteration training time, divided by the total training time」；>90% effective；detection「less than 10 minutes」/catch up「within 15 minutes」；straggler「approximately 0.5%」/剔除「0.7% improvement in MFU」；「55.2% MFU ... 175B ... 12,288 GPUs ... 1.34×」 | 8.2 §5/§8 逐字 ✓ |
| ByteCheckpoint | arXiv 2407.20143v4 HTML **200** | 「Effective Training Time Ratio (ETTR, calculated as **the ratio between the productive training time and the wallclock time of a job**) **[27]**」；[27]=MegaScale | 8.2 §5 ETTR 引文真实、「转引 MegaScale 定义」准确 ✓；ref 条目缺 → **S3-4** |
| ByteDance Katalyst 博 | gokatalyst.io curl **200** | 「improved the overall utilization of core clusters **from 23% to 60%**」 | 7.1 §7/7.3 ✓ |

**research 已 W4 fresh 逐字核、本波采信项**（与章/recap 源一致，未重复拉）：Alibaba 10→45（594340）/混部 CPU>50%+超千万核+省>50%（599547）/Google EuroSys'21 +10-16% usable CPU（DOI 10.1145/3447786.3456259，不自称 Protean）/Borg ~20% reclaimed median cell+分池 20-30%（两「20%」勿混）/ASI OSDI'26 155410 GPU+SpotGPU 分配率 68→93+SM 中位 6%+standby ~10000 GPU-hours+IPC defrag −20.2%/MLaaS NSDI'22 SM 中位 0.042+P90 82%（P90≠平均）/FGD ATC'23 减未分配至多 49%≈290 GPU/Llama3 466/47/419/~78%/58.7% vs Table 5 268/419≈64.0% 张力照录不调和/3 人工/>90%/MFU 38-43%/Unicron 43.4%/73%/37%/68min(30+9+14+15)/1.9×/2%→3×/MTBF day-week(128 GPU)/C-Koordinator >90.3%/16.7-36.1%（[B] 维持，无独立 repo）。利用率口径四禁（分配率≠有效利用率/P90≠平均/企业披露非独立测量/ACK demo 非生产）章均落实 ✓。

**版本 pin**（research W4 GitHub API releases/latest 重核，本波采信）：koordinator v1.8.0（2026-04-16，HEAD 1e65d0173a 无漂）/katalyst v0.5.52（2026-09-02，9475d06f71）/dcgm-exporter 4.9.0（2026-11-06，4e663a526c）/DCGM v4.7.0/NPD v1.37.0（2026-10-14，a2fc297fa3）/NVSentinel v1.33.0（2026-11-23）/Kueue v0.20.8/JobSet v0.13.1。K8S stable 1.37.2。

---

## 4. recap 边界判定（越界即 S2）

逐源章本地核实，**全 6 章合规，无越界**：

| 章 | recap 源 | 消费内容（已核源章逐字） | 增量（新推导） | 判定 |
| --- | --- | --- | --- | --- |
| 7.1 | inference 8.5 §7 | doc L119「Training and inference clusters are managed together ... adjusted dynamically」集群间配额视角（源 L162 逐字） | 单机混部 QoS 级差 + reclaim 账 | 合规 |
| 7.1 | cluster 1.2 / 2.2 | GPU 共享命题 1-3、抢占 nominatedNodeName/PDB | 在线优先两层接线 | 合规 |
| 7.2 | cluster 1.2 §7 | 权衡表密度 56/80/32、util .08/.80/.32、**搁浅 24GB/卡=30%**（源 §7：7×8=56GB=70%、每切片搁浅 2GB×7=14+第 8 slice 10=24GB=30%，逐字核） | CAT/MBA 干扰通道与权衡同构 | 合规（不重推硬件切分） |
| 7.3 | gpu 11.2 §9 | field 1001/1002/1005 语义、SM activity「至少驻留 1 warp 周期占比」、采样纪律 | 口径判别 + fleet 两层加权 | 合规 |
| 7.3 | inference 8.5 §5/§7、9.1 §2/§7、training 7.4 | u_quota≤.8→25%、ρ 三上界 .722/.877、δ/丢失工作 | 潮汐迁移成本账 + ROI + headroom | 合规 |
| 8.1 | training 4.4 §5 | MFU=6N·(每 GPU 每秒 token)/P_peak 式 (2)、MoE N_act、不含重算、dense 峰值、「集群级真实吞吐还要在 MFU 上再乘这一层」、DeepSeek 划 20 SM（源 §5 逐字） | fleet 峰值加权聚合 | 合规（不重推定义） |
| 8.1 | gpu 11.2/11.3、1.4 §5、training 7.3、inference 1.1 | DCGM 语义/ECC-XID-NVLink/基数式 (3) S=n_GPU·k_fields/监控六量/TTFT=t1−t_arrival、TPOT=(t_last−t1)/(T_out−1) | field-ID 注册表 + 存储账 + 双路径 + 误报账 | 合规 |
| 8.2 | training 7.4 §6 式 (2)(3)(4)+练习 3 | MTBF=54×86400/466、C(T)=δ/T+(T/2+R)/MTBF、T*=√(2δ·MTBF)、**练习 3 关系 M_1/d 已给未证**（源 L176 逐字） | **min-exp 形式证明（spec 指定增量）** + fault domain + goodput 分解 | 合规（关系 recap、证明增量） |
| 8.2 | training 7.3 §2.4 | 466/47/419、~78%、58.7% vs 268/419≈64.0% 张力照录不调和、3 人工、>90%（源 L65/L79 逐字） | fleet 账输入 | 合规（统计不重推） |
| 8.2 | cluster 3.4 / 3.3、gpu 9.3 §7、gpu 11.3 | R=15+30+60+120+10+60=295s 六环、E[n_occ]=ΛT_repair 式 (1)、Λ1/T_repair4、NVSentinel 熔断 5min 50%、追平<15min 含重算、δ0=.3、straggler max 语义；**per-flit p/E[K] 明示不 recap** | 缺口→等待→R_eff→G→SLO 反解 + 杠杆 | 合规（不重证备机命题） |
| 8.3 | inference 9.1 | ρ .722/.877/.891、n_P4/n_D45、𝒢=100/49=2.04、式 (12) USD/M、u_P=u_D=2、0.0578/0.443（7.67×）、4710.4 token/req、38 是收入、EP64（源 §2/§3/§4/§7 逐字） | TCO 五项→u_eff→全成本 USD/M + 1/u 反比 + break-even | 合规（不重推 sizing/USD-M） |
| 8.3 | inference 1.3 式 (8)(9)、gpu 11.1 §4/§8、2.2/6.3 | W_soj=1/(μ−λ)、W_q=ρ/(μ−λ)（源式 (8)(9) 逐字）；C_elec=P_IT·PUE·h·c 式 (4)、10.2kW/11616/1452、「电力约租金十分之一」（源 §8 逐字）；cohort 守恒命题 1、过载命题 3 B(t)=(d−r)t、拒绝式 (4) 1−r/d、chatbot 平摊/归属 3.27≈3.3×（源 §6 逐字） | 方差合并 + 量子化 + 双约束 + 分摊激励 + 采购窗口 | 合规（不重推 M/M/1/电力/守恒） |

**边界纪律执行干净**：无重推 Young-Daly/M-M-1/Kingman/USD-M 通式/MFU 定义/电力式/DRF 性质/cohort 守恒/resharding/Dynamo 成本模型/ring 下界；无硬件机制展开（MIG 切分/XID 码表/NVLink/RDMA 全指针）；无 veRL 走读；无 K8S/Ray 基本原理展开。8.2 min-exp 证明是 spec §6.3/builder-check issue 1 明确指定的增量（练习 3 给关系未给证明），非越界。

---

## 5. writer concerns 复核

| writer concern | 复核结论 |
| --- | --- |
| T2：7.1 cpuReclaimThresholdPercent 60 解读为「reclaim≤allocatable 60%」（官方措辞含糊，取与 mid 式同构 cap 解读） | **接受**：node-prediction 页「MidCPUAllocatable≤NodeCPUAllocatable×MidCPUThresholdPercent/100」一手核，cap 解读与实现同构；writer 已声明解读选择，合理 |
| T2：7.1 reclaim CPU 脊 u_CPU / GPU 式 u_GPU 两符号 | **合规**：章首声明 u_CPU（CPU usage/request）与 u_GPU（GPU 忙碌时间占比）同构不同资源，禁裸 u，spec §4.3 ✓ |
| T2：7.2 教学模型口径（miss 容量/min 吞吐/线性延迟惩罚非实测） | **接受**：§5 末显式声明单通道主导假设 + 双通道扩展方向，模型给结构与方向；数值重算全过 |
| T2：7.2 CJK 5638 刚过 5500（余量 138） | **PASS**：独立复算 5638≥5500 ✓ |
| T3：7.3/8.1 符号 \bar{u} 统一、修复 \b backspace bug | **合规**：rescape 9 形全 0，lint OK |
| T4：8.2 教学假设（成因 60/25/10/5、k_dom128、泊松化） | **接受**：§4 显式标「拆分比例教学假设非披露」、§7 缺口等待模型声明「给量级与方向非精确排队解」；数值闭合（与观测 MTBF 10012 一致） |
| T4：8.2 fleet spine 16384 vs 4096 跨章口径注 | **部分**：16384 沿 3.3/3.4 已声明且源章核实一致，但未显式对照 7.3/8.1 的 4096 → **S3-6**（建议补一句） |
| T4：8.3 正态 z2 / TCO 单价 2USD / rent-vs-buy 176 on-demand | **接受**：z=2 教学选择声明重尾偏乐观、TCO 单价教学假设非市场报价、租用按在线 176 按需（不为备机/headroom 常驻付费）显式注 + break-even 两路线精确闭合 1.11e-16；rent-buy 表独立复现 ✓ |
| T4：8.3 练习 3(d) | **未 flagged 但实测错** → **S2-3**（校验答案「A 与 B 同」与命题方向相反） |
| T3：7.3 ROI | **未 flagged 但口径混用** → **S2-2**（ū2 含 ΔB 塞进固定需求式） |

---

## 6. 规范审查（独立复跑）

| 项 | 结果 |
| --- | --- |
| lint-chapter.sh ×6 | **LINT OK ×6**（含 lint-math-boundary open/close/space/matrix/pipe/range/lt/macro/rescape） |
| CJK（prose，独立计数） | 7.1=5523 / 7.2【重】=5638 / 7.3=5870 / 8.1=4462 / 8.2【重】=9315 / 8.3=6490；【重】7.2/8.2 ≥5500 ✓，余 ≥3500 ✓ |
| display 反转义 raw grep（9 形） | **全 0** ✓ |
| 练习四档 | 7.1/7.2 [10/20/30/40]、7.3/8.1/8.2/8.3 [10/20/30/30]——非递减 ✓、≥1 [10]/[20] ✓、≤1 [40] ✓ |
| ≥1 题证正文命题 | 7.1 ex2 命题 1 / 7.2 ex2 命题 1+ex4 命题 3/4 / 7.3 ex3 命题 2 / 8.1 ex3 for 推论 / 8.2 ex2 命题 1 / 8.3 ex3 命题 2/3 ✓ |
| R2-1…R2-12 | 章脊口径表 ×6、公式后全数字实例、命题-证明骨架（7.1×1/7.2×4/7.3×2/8.1×2/8.2×5/8.3×4）、路线句、定义配正例+边界反例、口径注、术语判断句「所谓…是指…」、提点/坑注块引用（触发+现象+规避）、总结表回指列——逐章观察到，与 writer 自查一致 |
| 符号纪律 | u_GPU/u_CPU/u_quota/u_P/u_eff 区分、禁裸 u/n fleet/q/C/p、G vs 𝒢 vs training G 章首声明、ρ 专归排队（8.3 相关系数写 r_corr）、p_fail 禁混 gpu 11.3 per-flit p——合规；**C_cap 跨章双语义** → S3-5（pre-existing） |
| 语言 | 8.2 L126「both 通过」中英夹杂 → S3-8（STYLE_GUIDE §1 中文正文） |
| process-leak | 章内无内部任务 ID（「spec §4.3/§6.2」为公开规范锚，沿已发布先例） |

---

## 7. closeout flags（T7 refs 回写，writer 阶段未改 refs，沿 ruling）

本波审查确认以下 W4 research flags 仍待 T7 closeout（非 writer finding，writer 正确未改 refs）：
- **F-1 katalyst-docs**：references.md L158 仍持旧 Tidal URL `resource-overcommitment/tidal-colocation/`（W4 实测 404）→ 新 `user-guide/tidal-colocation/`；补 reclaim 两公式 + QRM concepts.md L33 锚。
- **F-5 intel-rdt**：L169 仍标「⟨verify W4⟩」+ Intel SPA URL → 销项注（kernel resctrl 已核主锚 + intel-cmt-cat README 替代锚，Intel 文章 SPA 不作内容源）。
- **F-7 dcgm-docs**：补 dcgm_fields.h@v4.7.0 源码锚 + 两模式漂移注 + ECC 310-313 + 1Hz/100ms r1 采信注。
- F-2/F-3/F-4/F-6/F-8..F-16 + N-1（intel-cmt-cat 倾向并入 intel-rdt）/N-2（veScale 倾向 megascale 条目内注）：见 research §5。
- 被引章节回写：k8s-priority-preemption/k8s-device-plugins += 7.1；unicron/nvsentinel-repo/jobset-repo += 8.2；dcgm-docs += 8.2,8.3 等（writer reports §6/§7 已列）。
- glossary 候选新词（fault domain/ETTR/error budget/统计复用/峰值容量/u_eff/break-even 利用率/配额保底 vs 用量计费等）见 T4 report §7。

---

## 8. 结论

- **S1=0 / S2=3 / S3=8**。强制重推导 **344/344 PASS**（独立 Python，不凭 writer log）；recap 边界**全合规无越界**；指定项一手事实**全核毕**；规范门（lint/CJK/rescape/练习/R2）**全过**。
- **S2 须修复后复审**：S2-1（7.1 reclaim 简化式↔实现式 limit−reservation 关系注）、S2-2（7.3 ROI 固定需求口径，高估 7.3%，一致值 18432/16124.8）、S2-3（8.3 练习 3(d) 校验答案 A<B 非「与 B 同」）。三处均「口径/答案」层，公式结构与事实基座无误，修复量小。
- **S3 逐条判定**：S3-1（证明严谨）/S3-2（注册表完备）/S3-3（Unicron 场景条件）/S3-8（语言）建议修复；S3-4（引用）/S3-5（C_cap 跨章）/S3-6（fleet 跨章注）/S3-7（for 上界）可接受留 brief 或下波统一。
- 核心增量（min-exp 形式证明 + fault domain + goodput 四项 disjoint + CAT/MBA 空间-时间耦合 + 干扰-利用率 Pareto + 统计复用方差合并 + TCO 五项 + break-even 两路线闭合 + MFU fleet 峰值加权 + 误报规模账）经独立复核**全部成立**，是高质量的平台编排增量。
- 放行条件：S2×3 修复 + scoped re-review；S3 判定记入 cluster/README.md 审查记录区；closeout flags 交 T7。

**档案产出**：本文件（唯一）。未派 subagent；未改任何章节/refs/兄弟维文件；read-only 审查 + 写本档案 + 隔离临时脚本/下载（/tmp/cluster-w4-eval-{scripts,work}/）。
