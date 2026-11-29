# Cluster W6 全书一致性审计（T1，收官前）

- 日期：2026-11-30
- 审查者：W6 全书一致性审计 reviewer（fresh context，不继承写作上下文，未派 subagents，read-only + 写本档案）
- 范围：cluster 全 35 章 / 10 Part（W1–W5 已交付）+ 127 图（cluster-p01..p10.mjs）+ refs/glossary（107 条 / 235 术语）+ 兄弟维活指针 + 站点 QA
- 权威输入：spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §4.3/§5/§6.3/§6.6/§8；W1–W5 审查档案（cluster-wN-review-*.md + cluster-wN-final-review.md）；兄弟维 recap 源章
- 方法：① 独立 Python 重算数值脊柱（`python3 -I /tmp/cluster-w6-audit/spine.py`，158 断言，输入取章文声明值，不凭 writer/review log）② recap 纪律 grep + 源章抽核 ③ refs/glossary forward+reverse 独立交叉核（`refs_check.py`）④ R2 机械面 + process-leak 全模式扫描（`mech.py`）⑤ 图 census 完整性（`census.mjs`，复用官方 classifyBlock + FIGURES 注册表）⑥ errata 位置键 content-grep 定位 + math-multiset 保留独立验证 ⑦ build:content/build/check-links/lint 复跑
- **重要状态注**：审计期间检测到**并发 W6 sweep session 正在执行 errata**（工作树 live 变动，24 文件 / +128 −93）。本档案对**当前工作树**审计；多数 ledger 项已被并发 session 执行，本审独立复核其正确性。数值/refs/图验证对符号/指针级改动稳健。

## 0. 结论摘要

| 维度 | 结论 |
| --- | --- |
| **S1**（致命事实/公式错误） | **0** |
| **S2**（实质/局部事实错误） | **0 open**（本审独立捕获 8.3 练习 4(a) 校验锚 2.5× 误〔S2 级〕，并发 session 已修，复核正确） |
| **S3**（minor） | **3 类残留**（7.3 L155 含糊量词；book-wide spec/R2 内部指针约定；W6 合流收尾项） |
| 数值脊柱跨波闭合 | **PASS**（158/158 独立重算；W1–W5 关键值逐数闭合） |
| recap 链全 35 章忠实 | **PASS**（33/35 显式不重推声明；无越界重推；8.2 min-exp 证明 = spec 指定增量） |
| refs/glossary | **PASS**（groups=10/entries=107/glossary=235；forward+reverse+arXiv 0 缺口；3 known inline 例外实质在案） |
| R2 机械面 + process-leak | **PASS**（练习四档 35/35；总结回指 0 缺；rescape 0；禁词 14/15 带数合规；research 提及已清；DCGM r1–r4/T4 技术假阳标注保留） |
| 图 census | **PASS**（127/127 injected；0 未注册 diagram 块；0 orphan；algo/grid/```text 豁免 62） |
| QA / commit gate | **PASS**（build:content cluster 35/10/107 + 四维回归；build 265 页零 KaTeX；check-links 265/7935 OK；lint 修改章全 OK） |

**Ready to merge：Yes（条件性）**——S1=0/S2=0 open，数值/refs/图/recap/机械面五轴独立复核全绿。残留 S3 均非阻塞（book-wide 约定需 controller 裁定 + 7.3 一行级 + 合流收尾）。并发 sweep 已执行 ledger 绝大多数项，本审复核正确。**唯一需 controller 显式裁定**：book-wide 内部 spec/R2 指针是否全书 sweep（影响五维度，非 cluster 独有）。

## 1. Findings

| ID | sev | 位置 | 断言 | 证据 | 处置 |
| --- | --- | --- | --- | --- | --- |
| A-1 | **S2 级→已修** | 8.3 练习 4(a) 校验 L318 | 题面「u_GPU 从 0.8 掉到 0.4，USD/M 涨几倍」（比值 0.8/0.4=2.0），校验锚原写「2.5 倍（=1/0.4），0.06101→0.12203」——2.5× 是 1.0→0.4 口径，与题面 0.8→0.4 及锚内数值（0.12203/0.06101=2.0）自相矛盾 | 本审独立重算 0.8/0.4=2.0；README L246 errata implementer 亦 flag 同源残留；**当前工作树已改「2.0 倍（=0.8/0.4）」**，复核正确 | **已修闭环**（并发 session）。与 W5 D-2（L220 开场句）同源（0.8→0.4 vs 1.0→0.4 基线混），D-2 修开场句时漏练习锚，本审捕获 |
| A-2 | S3 | 7.3 L155 表 cell | 「频繁被抢占会反复丢**大量**进度」——rubric A2 含糊量词无数值（「大量」禁裸用） | mech.py 禁词扫描；同章其余 14 处 显著/大量 均带数合规（见 §2.4），唯此 cell 无数 | 一行级：改「反复丢未存档进度（丢失量≈自上次 checkpoint 以来进度，3.2）」或给数。非阻塞 |
| A-3 | S3（book-wide 约定） | 31 章「cluster spec §4.3」/「spec §4.3」+ 20 章「R2-2 章脊锁定」/R2-6/R2-7 + 多章「spec §6.2」测量口径 | 内部 spec 指针（spec gitignored，读者不可解析）+ 内部 R2 样式规则 ID | mech.py；**兄弟维同源**：gpu 34 章 / inference 27 章 / training 5 章含 spec§/R2/本机 指针（models 0）——非 cluster 独有，是沿 gpu/inference 的 book-wide 约定 | W5 ledger 已记「book-wide 约定，W6 sweep 候选」。**需 controller 裁定**是否全书 sweep（影响五维度）；cluster 单独修会破坏跨维一致。非 cluster 缺陷，不阻塞 cluster 收官 |
| A-4 | S3（W6 合流收尾） | 根 README / og.png / manifest；site/tests；kata guest assets | 五维合流计数 203 章/49 Part；site/tests 4 pre-existing 失败；kata-repo 4.4.0 release tarball guest assets 版本条件核 | manifest stats 已 = 203/49/1057492 CJK/39113 式/710 refs；根 README L38 逐维 51+39+37+41+35=203；W5 ledger 在案 | 合流收尾项（T6/controller），非内容缺陷。manifest 已闭合；根 README 无显式总章数行（逐维行已.sum=203） |

**技术假阳标注保留（非 finding）**：1.4 L13/L151「diag r1–r4」「r3 内嵌 nvbandwidth」= DCGM 诊断分级（技术术语）；1.4 L178「T4 可」= NVIDIA T4 GPU 型号。均沿 W4/W5 先例排除。

**已闭环复核（并发 sweep 执行，本审独立验证正确，非新 finding）**：见 §3 errata 执行清单。

## 2. Verification log（强制，本轮独立执行）

### 2.1 数值脊柱独立重算（spine.py，python3 -I，158/158 PASS）

输入取章文声明值，Fractions 精确 + float + 穷举 + Monte Carlo（seed 20261130 全会话复现）。初判 2 FAIL 为 reviewer 自身公式伪影（10.3 U(k) 误用 floor，章用指示函数 1[f_i≥k]），章值正确，修正后全 PASS。

| 波 | 章 | 关键值（独立算 = 章值） |
| --- | --- | --- |
| W1 | 2.1 | gang 死锁充要 Σ(k_i−1)≥C_cap 穷举 C∈1..6×m∈1..3×k_i∈1..4 = **504/504**；见证 C2/k(2,2)、C3/k(2,2,2)、C4/k(3,3)；旧错 C3/k(2,2) Σ=2<3 无死锁；f_idle C3k2=1(33.3%)/C20k16=4(20%)；makespan 10 |
| W1 | 2.4 | DRF 9CPU18GB progressive filling B,A,A,B,A → A⟨3,12⟩ B⟨6,2⟩ **s_A=s_B=2/3**、CPU 9/9 mem 14/18；asset x=63/25=2.52/y=2.16、B 份额 0.72/0.12；CEEI x=45/11/y=18/11 |
| W2 | 3.3 | T*=√(2δ·MTBF)：异步 δ0.3→**77.5s**、阻塞 δ2.8→**236.6s**（MTBF≈1e4 口径；MTBF=10012 给 77.506）；B_ckpt 14×405e9=5.67e12、每卡 0.35GB；写盘下界 2.835s；D2H 7ms；瓶颈比 409.6× |
| W2 | 3.4 | R 六环 15+30+60+120+10+60=**295s**；R/MTBF=2.9465% |
| W3 | 5.2 | break-even I*=t_cold+P/(u_P·n)：P=0→**60**/0.01→**78**/1→**1860s**；罚占比 1800/1860=96.8%；频率对 Ī300/f6/Δ0.74、守恒 1.0−0.26、f≤12；反例 26.67→8001>3600 |
| W3 | 5.4 | Dynamo W=554×2^30=5.949e11；130MB/s→2.0GB/s；官方精确 **4575/318=14.4×**、派生 76/5=15.2 |
| W4 | 7.1 | reclaim (80−20)×0.8=**48 核=48000 milli**；阈值 96×0.6=57.6；承诺 128/96=1.33 |
| W4 | 7.2 | CAT **12+4=16**、CBM 0x0fff\|0xf000=0xffff/&=0；miss BE 0.75/on 0；MBA 8×0.5×10=**40**≤100、帽和 120；hard-SLO TP **175/4=43.75** |
| W4 | 7.3 | ΔB=768×0.85×12=**7833.6**；ū_fleet **0.7125**/ū2 **0.7921875**；rental 9216=384 卡×24→**18432**、净 **16124.8**、card-equiv 4096→3712；K_switch 307.2；break-even 720/(3600×0.85)=0.2353h=**14.1min**；误用 19777.1 高估 1345.1=7.30%；busy 守恒 1228.8 |
| W4 | 8.2 | M1=10012×16384=1.64e8；131072→**1251.5**(1/8)、T*→27.4(1/√8)；goodput 四项 L_ckpt 0.3871/L_lost 0.3871/L_restart 2.9465/L_strag 0.4975 → **G=95.7819%**；C(T*)=0.7741%；restart/ckpt 7.6×；fault domain **1440.6 vs 1251.5(+15.1%)** |
| W4 | 8.2 MC | seed 20261130 全会话：独立 **1.25037**、生存 **0.67081/0.44794/0.20381**、large-n **10004.6**、域相关 **1.10918**（large-n 插生存与域对照之间，逐位复现）；理论 1.25/1.11111 |
| W5 | 9.1 | 224/24=**9.33×**；Sentry 19602882.56B=18.6948MiB、runc 3.9026MiB；密度 128MiB runc 2981/gVisor 2680(**−10.10%**)、32MiB 10952/7756(**−29.18%**)；精确式 (m_ov−m_runc)/(m_w+m_ov) **10.08%/29.18%**、忽略 m_runc 高估 **12.74%/36.88%** |
| W5 | 9.2 | Little 8×0.125=**1**、45×46=**2070**、368×；burst 3600/3700=97.30%、300/s；warm/cold 456.5/543.5×；watch-lag 6.67、26.67<45、168.75；c_idle 1.389e-6、pipeline 6.389e-5、margin **1.565×**、78.26/h、FC 杠杆 1.736e-7 |
| W5 | 9.3 | t_boot=(42+50)/2=**46**；lite 0.05/16.7%；冷 128×46/64=92→iter **113.2s**(81.5%)；warm 0.184→21.4(2.0%)；**5.3×** |
| W5 | 10.2 | 反比 **0.8/0.4=2.0×**（1.0/0.4=2.5）；S 行 **2616384**=2604384+3×4000；T 1961288/R 1760256；break-even fleet 0.7742×192/176=**0.8446**；SLO Σfixed **306**+残差 **194**=500、gw+epp 1.2%、prefill300→144；gang n60 损 4/n64 损 0；u_eff 1.5485 |
| W5 | 10.3 | U(k)=Σf_i·1[f_i≥k]：k32/16/8 → **48/72/80**、损 40/10/0%；MultiKueue ⌈100/85⌉=2 |

跨媒体对账：上述值在章正文/总结表/练习校验锚/图 caption/refs 条目逐处一致（图 caption 抽查 p07 ROI 18432/p08 inverseLaw 0.7742-0.8446/p10 costBudget S 行 2616384）。

### 2.2 recap 链全 35 章忠实（越界即 S2）

- 33/35 章含显式「不重推/只 recap/只引用不重」声明。余 2 章经核合规：**2.4**（DRF）章首明言「本章重推其性质（cluster 增量）」——DRF 五性质是 spec §6.3 强制重推导增量（兄弟维未交付），单资源 max-min 一句 recap + 边界声明齐；**5.1**（KServe）用等价边界纪律「本章只点 seam 不展开」（引擎内部归 inference P5-P7、PD 数学归 8.2、Dynamo 成本模型归 8.4 §4），recap inference 8.4/9.1/1.1 在案。
- re-derivation 红旗扫描（对…求导/令导数=0/稳态方程/详细平衡/推导 Kingman/重推 Young/推导 resharding/重做走读）：唯一命中 3.3 L41「式 (3) 是对 T 求导的极小点」——**recap 解释**（说明 training 7.4 已交付式的含义），章首明确「recap 式 (2)(3)…本章不重推」，非重推。合规。
- 8.2 min-of-independent-exponentials 形式证明 = spec §6.3 指定增量（「关系已交付，本章不重推关系、只补证明」），规模律关系 recap training 7.4 练习 3。合规。
- 数值脊柱（§2.1）确认 recap 值忠实源章（T* 77.5/G 95.78%/break-even/USD-M 等）。
- 无 Young-Daly/M-M-1/Kingman/resharding/ring 下界/Dynamo 成本模型重推；无 veRL 模块走读；无硬件机制展开。**全合规，S2=0**。

### 2.3 refs/glossary forward+reverse 独立交叉核（refs_check.py）

- parse：**groups=10 / entries=107 / unique=107 / glossary=235**；7 字段无违例（bad_field=0）；escaped `\|`=0；等级单值（mixed_grade=0）。
- **forward 0 缺口**：35 章参考节 key 全在册 + citedBy 含本章。
- **reverse 0 缺口**（排除 3 known inline 例外）：refs citedBy 章 → 章实际引用逐条闭合。
- **arXiv 0 缺口**：章正文 arXiv ID 全在 refs。
- 3 known inline 例外（W2 接受态）实质核：bytecheckpoint/8.2（「Wan et al」+2407.20143 在案）✓、areal/4.2（2505.24298）✓、areal-2-report/4.3（2607.01120）✓。**8.2 现已补书目 bullet**（S3-1 闭环，见 §3），inline 例外仍实质在案。
- glossary 首现章语义（W5 backfill 6 行独立核）：eventual consistency **3.2** / logical resources **4.1** / Little's law(backpressure) **4.3** / 控制面数据面 **4.4** / lite **4.4** / gang 量子化 **5.3**——与 W5 记录一致，首现章 = 首次实质引入章。✓

### 2.4 R2 机械面 + process-leak（mech.py，全 35 章）

- **练习四档**：35/35 非递减、≥1 [10]/[20]、≤1 [40]、每章 ≥1 证命题（5.3/5.4「命题 1 证明闭环」、10.3「证明 U(k)≤Σf_i」均证命题，启发式初 flag 经人工复核合规）、每计算/代码题校验锚齐全（n_anchor=n_items）。
- **总结回指**：35/35 总结表数据行全带 §/式/练习/命题 回指，0 缺。
- **display 反转义九形**（\, \! \; \: \{ \} \| \% \#，display 块内）：**0**。
- **禁词**（rubric A1/A2/A3+B1 全词表）：15 命中（显著/大量），逐条 triage——**14 带数合规**（rubric A2「含糊量词**无数值**」禁，带数即合规）：3.4「3 次显著人工干预」/「0.5% 机器显著慢」、7.2「miss 0.75…大量流量」/「RSS+25MiB…无显著升」、7.3「SM 中位 0.042…大量空闲」/「10000 GPU-hours…大量空闲」、8.2「3 次显著」/「φ=0.05…显著」/「0.5% 显著慢」、9.1「1.53×/1.43× 显著高于 1.06×」；8.2 L96「若老桶显著高于新桶」= 假设检验失效判据（条件句非含糊断言）合规。**唯 7.3 L155「丢大量进度」无数 → A-2（S3）**。
- **process-leak/internal-ID 全模式**（W[0-9]/T[1-8]/r[0-9]/research/evaluator/writer/brief/SDD/subagent/adversarial/⟨verify⟩/销项/裁定/ledger/finding/task-N/[A-D]-S/Tx-F/F-N/re-review/fix round）：
  - 技术假阳标注保留：1.4 diag r1–r4/r3（DCGM 诊断分级）、T4（GPU 型号）。
  - **research 方法论提及（1.4 L174/3.2 L169，W4 S3-3）已被并发 sweep 清除**（当前 grep=0）。
  - **book-wide 内部指针残留**：spec §4.3（31 章）/R2-N（20 章）/spec §6.2（多章测量口径）——兄弟维同源约定（gpu 34/inference 27/training 5），见 A-3，需 controller 全书裁定。
- **CJK**（剥围栏/display/inline/code/参考节）：重章 2.4 5865/3.3 5896/5.2 5867/7.2 5605/8.2 9508/9.1 5973 全 ≥5500；标准章全 ≥3500；10.3 3140≥2500。全达阈。
- **lint**：修改章（8.3/8.2/10.2/7.1/1.4/6.2）复跑 **LINT OK ×6**。

### 2.5 图 census 完整性（census.mjs，复用官方 classifyBlock + FIGURES）

- registry：**127 图**（replacesBlock 38 + afterHeading 89）；逐波 p01 11/p02 8/p03 9/p04 12/p05 13/p06 12/p07 16/p08 13/p09 17/p10 16 = W1 19+W2 21+W3 25+W4 29+W5 33 = 127。
- 源块分类：diagram 36 / table 1 / code 5 / **langExempt 62**（带语言围栏 ```python/text/yaml 等逐字保留，algo/grid 深色图版豁免）。
- **未注册 diagram 块 = 0**（36 diagram 类 bare 块全注册 replacesBlock）——spec §6.6「W6 无残留未注册块」满足。
- **injected 127/127**（generated `class="fig fig-sig"` 计数逐章 = registry replacesBlock+afterHeading），**0 mismatch / 0 orphan**。
- 图 bare-u 标签（W4 S3-2/W1 F-2）：p07 reclaimFlow/tidalSwitch、p08 inverseLaw 已改 u_GPU/u_CPU（并发 sweep）；p01/p02 caption Σu_GPU/1/u_GPU/u_ij/w_ij 已展开；残留 p01 L287-288 `u*160` 为 JS 循环变量（非符号标签，合法）。

### 2.6 QA / commit gate 复跑

- `npm run build:content`：**cluster 35 章/10 Part/107 refs/17.7 万 CJK**；回归 models 51/345、training 39/87、inference 37/83、gpu 41/88 ✓；断言 {35,10,50} 过。
- `npm run build`：**265 页零 KaTeX 错误**（katexGuard 过）。
- `check-links`：**265 页/7935 站内引用 OK**。
- manifest stats：**203 章/49 Part/1057492 CJK/39113 式/710 refs**（五维合流计数已闭合）。
- 工作树：并发 W6 sweep 24 文件（+128 −93）；models/10-audio-speech 4 文件为 other-session pre-existing（不 commit）。

## 3. Errata 执行清单（位置键 + 目标；交 T2/T3/T4/T5）

**状态注**：并发 W6 sweep session 已执行下列绝大多数项（工作树 live）。本审独立复核正确性。**已执行项**本审验证通过；**残留项**交后续 task。

### 3.1 已执行 + 本审复核通过（并发 sweep）

| # | 位置键（content-grep 定位） | 目标 | 本审复核 |
| --- | --- | --- | --- |
| E-1 | gpu 10.1 `01-fabric-architecture-topology.md` 边界声明（原 L13） | 「平台编排…归 cluster 维度」→「归 cluster 2.1/2.3/3.1」 | ✓ math-multiset PRESERVED（114 spans） |
| E-2 | gpu 10.2 `02-topology-aware-collectives-sharp.md` §7（原 L134） | 「作业级编排…归 cluster 维度」→「归 cluster 2.1/3.1」 | ✓ PRESERVED（146 spans） |
| E-3 | gpu 10.2 总结（原 L150） | 「作业编排…归 cluster」→「归 cluster 2.1/3.1」（models 4.5 重判历史注不动） | ✓ PRESERVED |
| E-4 | gpu 9.3 `03-congestion-reliability.md` 边界声明（原 L13） | 「平台编排…归 cluster 维度」→「归 cluster 2.1/2.3」 | ✓ PRESERVED（217 spans） |
| E-5 | gpu 9.3 NIC 卸载（原 L204） | 「平台编排层…归 cluster 维度」→「归 cluster 2.1/2.3」 | ✓ PRESERVED |
| E-6 | gpu 11.2 `02-profiling-tuning.md` 边界声明（原 L21） | 「K8S 编排归 cluster」→「归 cluster P3(3.1)/P5(5.1)」 | ✓ PRESERVED（208 spans） |
| E-7 | inference 5.3 `03-vllm-distributed.md` 跨维度指引（原 L405） | 「cluster 仅平台编排」→「cluster 平台编排 P1–P10」 | ✓ PRESERVED（171 spans） |
| E-8 | cluster 6.2 `02-routing-load-balancing.md` 参考行 dynamo-repo（原 L214，W3 FR-1） | 「DGD subComponentType prefill/decode」→「DGD ComponentType enum prefill/decode（v1beta1）」 | ✓ PRESERVED（107 spans）；与 5.3 坑注/refs/glossary 一致 |
| E-9 | cluster 8.3 `03-capacity-planning-cost.md` §6 开场句（原 L220，W5 D-2） | 「不是涨一倍吗——是涨 2.5 倍」→「不是涨 2.5 倍吗——是涨 2.0 倍」（0.8→0.4=2.0×；2.5× 移入反问作 naive 猜测；证明体 L228/总结 L304 不动） | ✓ 当前文本正确；与 10.2 L242 结构一致 |
| E-10 | cluster 8.3 练习 4(a) 校验（原 L318，**本审 A-1 捕获**） | 「2.5 倍（=1/0.4）」→「2.0 倍（=0.8/0.4）」 | ✓ 独立重算 0.8/0.4=2.0 闭合 |
| E-11 | cluster 8.3 §5/命题 3 Σq（原 L175 等） | 裸 `\sum q` → `\sum q_{\mathrm{quota}}` | ✓ 当前 grep 裸 Σq=0 |
| E-12 | cluster 10.2 §7 验证表（原 L298，W5 F-1） | `$C\ll 256$` → `$n_{\mathrm{sbx}}\ll 256$` | ✓ 当前文本 n_sbx |
| E-13 | cluster 1.2 L211/2.2 L89 + p01/p02 caption（W1 F-2） | u/Σu/Σq 简写 → u_GPU,i/Σu_GPU,i/Σq_quota（含图 caption 同步） | ✓ 章 + p01 L279/L301 caption 已展开 |
| E-14 | cluster 1.4 L174/3.2 L169（W4 S3-3） | research 方法论提及清（「留 8.1 research pass」/「以 research 核实日期为准」） | ✓ 当前 grep=0 |
| E-15 | cluster 8.2 参考节（W4 S3-1） | 补 [Wan et al., 2024] bytecheckpoint 书目 bullet | ✓ 当前参考节含 bullet（key bytecheckpoint，arXiv 2407.20143） |
| E-16 | cluster 8.2 §3 MC 代码块（W4 S3-5） | 印出块补 large-n 段（n=16384/λ=1/M1/2 万样本，先于域对照跑） | ✓ 当前代码含 large-n；spine.py 逐位复现 10004.6/1.10918 |
| E-17 | cluster 7.1 章首符号声明（W4 S3-4） | C_cap 跨章双语义注（2.2/8.2/8.3/10.2 集群总容量 vs 本章在线 request 容量，跨章不可互代） | ✓ 当前 L19 含双语义注 |
| E-18 | cluster 10.1 章首符号声明（W5 N-2） | N-as-count 消歧（「HPA 1↔N」N 是 K8S 副本区间记法非数学符号） | ✓ 当前 L17 含消歧注 |
| E-19 | site figure cluster-p07/p08（W4 S3-2） | reclaimFlow/tidalSwitch/inverseLaw 裸 u → u_GPU/u_CPU | ✓ diff 复核；p08 inverseLaw 0.4→0.12203(2.5×) 是 1.0→0.4 口径正确不动 |

**W0 盘点 16 行活指针至此全部收窄完毕**（W2 执行 9 行 + W6 执行 7 行；README L248 在案）。

### 3.2 残留项（交后续 task / controller 裁定）

| # | 位置键 | 目标 | severity | 交 |
| --- | --- | --- | --- | --- |
| R-1 | cluster 7.3 L155 表 cell | 「丢大量进度」→ 给数或改「丢未存档进度（≈自上次 checkpoint 以来进度，3.2）」 | S3（A-2） | T2/T3 一行级 |
| R-2 | book-wide：31 章 spec §4.3 + 20 章 R2-N + 多章 spec §6.2 内部指针 | 全书 sweep 删/改内部 spec/R2 指针为读者可解析锚（**影响五维度**：gpu 34/inference 27/training 5 同源） | S3（A-3，book-wide 约定） | **controller 裁定**（cluster 单独修破坏跨维一致；W5 ledger 已记候选） |
| R-3 | 根 README/og.png 显式总章数行；site/tests 4 pre-existing；kata-repo 4.4.0 tarball guest assets 条件核 | 五维合流收尾（manifest 已 203/49）；site/tests 修复或标注 pre-existing；kata guest assets 版本核 | S3（A-4，W6 收尾） | T6/controller |

## 4. 裁定与结论

- **S1=0 / S2=0 open**。数值脊柱 158/158 独立闭合；recap 全 35 章忠实无越界；refs/glossary 0 缺口（10/107/235）；图 census 127/127 无 orphan 无未注册块；R2 机械面全绿；QA build 265 页零 KaTeX + check-links 265/7935 + lint OK。
- 本审独立捕获 A-1（8.3 练习 4(a) 校验锚 2.5× 误，S2 级）——并发 sweep 已修，复核正确（与 W5 D-2 同源，D-2 修开场句漏练习锚）。
- 残留 S3 均非阻塞：A-2（7.3 一行级）/ A-3（book-wide 内部指针约定，需 controller 全书裁定）/ A-4（W6 合流收尾）。
- **并发 W6 sweep 已执行 ledger 19 项（E-1..E-19），本审独立复核全部正确**（pointer-only math-multiset 保留 + 数值闭合 + 符号展开 + 书目/MC/双语义/N-as-count 补全）。
- **Ready to merge：Yes（条件性）**。cluster 全书 35 章/10 Part 内容级一致性达标，可收官。唯一需 controller 显式裁定 = R-2 book-wide 内部指针 sweep 范围（五维度联动）；R-1/R-3 一行级/收尾项随 W6 closeout 清。

**档案产出**：本文件（唯一）。未派 subagent；未改任何章节/refs/图/兄弟维文件（read-only 审查 + 写本档案 + 隔离临时脚本 /tmp/cluster-w6-audit/，python3 -I / node）；build:content/build/check-links 只触 gitignored generated/dist，tracked tree 无本审残留。并发 sweep 的工作树变动非本审所为，本审对其独立复核。
