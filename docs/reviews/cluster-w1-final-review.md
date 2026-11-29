# Cluster W1 全分支终审（整波一致性）

- 日期：2026-11-29
- 审查者：全分支终审 reviewer（fresh context，不继承写作/审查上下文，未派 subagents，read-only；唯一写入 = 本报告）
- 范围：W1 全波 f6b0595..db0fcc0（12 commit）——P1 1.1-1.4 + P2 2.1-2.4 共 8 章、19 图（cluster-p01.mjs 11 / cluster-p02.mjs 8）、cluster/references.md（102 条 / 136 术语）、cluster/README.md、根 README、站点集成与 commit gate 卫生
- 标准：cluster spec §4.3 符号 / §5 P1-P2 / §6.3 越界与强制重推导 / §8 站点集成 / 附录 verified 锚点；STYLE_GUIDE §3/§8/§10；rubric A/B；R2 style sheet；兄弟维 recap 源章
- 输入档案：docs/reviews/cluster-w1-review-p1p2.md（T6）+ .superpowers/sdd/2026-11-29-cluster-w1-resource-scheduling/{review-p1,review-p2,rereview-round1,quality}-report.md
- 方法：独立 Python 重算（/tmp/cluster-w1-final/numeric.py，115 项）+ 机械扫描（mech.py/r2.py/refs.py）+ 官方 parseReferences + build:content/build/check-links 复跑 + fig-check 复跑与截图目检 + 注入审计（inject2.mjs）+ recap 源逐条对照 + lint ×8 复跑

## 0. 结论摘要

| 维度 | 结论 |
| --- | --- |
| S1（致命事实/公式错误） | **0** |
| S2（实质/协议缺口/局部事实错误） | **1**（F-1 根 README cluster 状态行 W1 未翻 live，spec §8 明列 W1 交付） |
| S3（minor，新发现） | **2**（F-2 符号简写族；F-3 commit message 拆分计数误；均 deferred 记 ledger） |
| 数值脊柱跨章一致 | **PASS**（115/115 独立重算；章正文/总结/练习/图 caption/refs 逐数闭合） |
| recap 链逐源忠实 | **PASS**（6 源 + gpu 11.2 §9 抽核；无越界重推） |
| 符号统一 | **PASS**（硬规则全过；简写族见 F-2） |
| refs 0 缺口 | **PASS**（forward 0 缺口 / reverse 0 失配 / parse groups=10 entries=102 / glossary 136 / 等级单值 / 条目禁竖线） |
| 图 injected | **PASS**（19/19 injected，0 orphan / 0 残留 ASCII / 0 重复注册；2 redraw 目检确认） |
| R2 机械面 | **PASS**（节首 crux / 练习四档非递减+校验锚+证命题 / 总结回指 0 缺 / 禁令词 0 含「其实」/ display 九形 raw grep 0 / CJK 达标 / 1.1 recap 184≤300） |
| seam 边界 | **PASS**（平台增量 vs gpu/training/inference/K8S 基本原理，无越界） |
| QA / commit gate | **PASS**（lint ×8 OK；build:content cluster 8/2/102 + 四维回归；build 230 页零 KaTeX；check-links 230/6881 OK；断言 {8,2,50}；dist/cluster live；range 无 models/.superpowers/gitignored spec；审查档案已入库；attribution 齐） |

**Ready to merge：No（条件性）**——唯一阻塞为 F-1（S2，两行级 micro fix：根 README cluster 行翻 live + 项目状态行补 cluster/五维）。fix 后复核即可翻 Yes 放行 W2。其余六轴全绿，无内容级缺陷。S1=0；W1 文字/图/refs 闭环结论经独立复核成立。

## 1. Findings 表

| # | severity | 位置 | 断言 | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| F-1 | **S2** | 根 README.md L15 + L38 | cluster 状态仍「占位（W1 起上线）」、项目状态仍「`cluster 占位` `站点上线（models + training + inference + gpu）」——与已交付现实矛盾：站点 /cluster/ live（dist/cluster/ 8 章目录 + 首页「8 章已关闭」+ DIMENSION 05/05 链接）、og.png 已按 176 章/41 Part 重生成 | spec §8 明列「根 README：cluster 行 W1 翻转为可用（随站点 live）」；W1 range（f6b0595..db0fcc0）未触根 README（git log -- README.md 末次 = W0 1cb8268）；gpu 先例 1023666「根 README gpu 翻 live」于该维 live 波执行；W1 收官记录只 claim 首页翻转。状态事实源局部事实错误 + spec 明列 closeout 交付漏执行（沿 gpu W5 漏审查档案入库判 Important 先例） | micro fix wave：L15 状态列改「可用（W1 P1+P2 8 章已关闭；W2–W6 建设中）」式；L38 补「`cluster 8 章已关闭（W1）`」+「站点上线（五维度）」；总章数计数留 W6 合流（spec §8）。修后 grep 复核 + 随 W2 开工 commit 或独立 micro commit |
| F-2 | S3（deferred） | 1.2 L211 总结行 / L223 练习 3(c)(d)；2.2 L89 ASCII 块；cluster-p01.mjs L279/L301 caption；cluster-p02.mjs L152/L166 caption | 禁裸符号的**简写残留**：总结/练习/图注用「u=0.08×10=0.8」「u=0.3」「Σu = 0.8 ≤ 1」「min(⌊1/u⌋,…)」「Σq」（= u_GPU,i / q_quota 的省略下标简写）。正文/命题/display 全用全形且章首声明禁裸，语义无歧义、跨媒体（章↔图）口径一致；前轮符号 grep 只扫 math span 未扫 plain-text 简写故漏 | mech.py plain-text 扫描命中清单（u 简写 6 处 + Σq 3 处）；对照 1.2 L19 / 2.2 L15 章首全形声明；2.4 Python 代码变量 u 为循环变量非符号占用（合法） | W2 sweep 顺手展开为 u_GPU,i / q_quota（含图 caption 同步）；不阻塞 W1 |
| F-3 | S3（ledger only） | commit af17631 message | 「19 图：11 ASCII 块替换 + 8 签名插入」拆分误：注册表实为 **12 replacesBlock + 7 afterHeading = 19**（p01 7+4、p02 5+3；inject2.mjs 审计）。总数 19 正确，仅 message 拆分错 | cluster-p01.mjs/p02.mjs FIGURES 注册表逐条计数；生成内容 data-fig #block-N ×12 + #sig- ×7 | 历史 message 不可改，记 ledger 防后续波引用该拆分；无内容动作 |

** carried deferred（W1 ledger 原样带 W2，本轮独立确认仍在案、不重复开单）**：MIG 0.08 占空比教学假设（T6-F6 接受）；2.4 命题 3 r 复用（T6-F4）；CDI schema additionalGids 大小写 prose 差；2.3 i 兼顶点/域下标；2.4 §6 k 跨节复用；P2-F11 可选半句；gpu 11.1 三行活指针 errata（L22/261/306 留 W2）。

## 2. Verification Log

### 2.1 数值脊柱独立重算（python3 -I，Fractions/穷举/事件模拟；115/115 PASS）

| 章 | 项 | 独立结果 |
| --- | --- | --- |
| 1.1 | 8−2=6；floor(6/3)=2 余 0；96−1−1=94；4×8−2=30 | ✓ |
| 1.2 | 8×10=80；8×7=56；mixed 8+8=16；TP k=4→25/k=10→10；0.08×10=0.8≤1；0.3×10=3.0→1/3 减速 3×；min(floor(1/0.08)=12, floor(80/8)=10)=10；floor(1/0.3)=3；MIG 搁浅 7×2+10=24GB=30%、节点 448/640=70% unused 192；MPS 80/4=20GB·25%·Σu=0.32；132/7≈18.9、3350/8=418.75 | ✓ |
| 1.3 | min(64,40)=40=62.5%；r=0.625、1/r−1=0.6；R_slow(0.25/0.5/0.2/0.4)=1.15/1.3/1.12/1.24；10GB 0.15625s/0.25s/差 93.75ms；f>1/3；72/8=9、ceil(128/72)=2、128/144≈88.9%、ceil(72/8)=9 | ✓ |
| 1.4 | warm 0.2+20+0.05+0.3+0.5=21.05s、pull 95.0%；cold 60+2+21.05=83.05s；S=800×30=24000、@15s 1600、翻倍 48000/3200、@30s 800；σ 九边全前向 + 负探针（validator→driver 后向） | ✓ |
| 2.1 | 充要穷举 C∈1..6×m∈1..3×k_i∈1..4 = 504/504；见证 C2/k(2,2)、C3/k(2,2,2)、C4/k(3,3)；旧错 C3/k(2,2) 无死锁；练习 1 (a)(b)(c) 判定；g>1 caveat C5/g2 max_occ=4/f=1、C6/g2 f=0；makespan 5/10；f_idle C3k2=1(33.3%)、C20k16=4(20%)；饥饿 horizon=1000 大作业准入 0 | ✓ |
| 2.2 | phase1 B=8+min(4,min(2,8))=10；phase2 Σ=16 免 reclaim；无 ℓ B=12→18>16 reclaim 2（B 12→10）；官方 9+1=10/borrow 10/未设 21；搁浅 7/8=87.5%、7×60=420 GPU·s、k2=50%；proportion 4/12；realCap 16−4=12；释放账 reclaim 4 Σ16；leader1+worker15=16 | ✓ |
| 2.3 | 18×20.6=370.8；450/50=9；370.8/50=7.416；每边 1.75GB；4.7195ms≈4.72 vs 35ms；比 7.4；跨域 3.5GB；延迟 0.028ms；8×50=400、8×450=3600、9×；AABBAABB=4 且 28 单 swap 无改进、AAAABBBB=2、ABABABAB=8 swap(0,3)→4、70 种 4+4 min=2、n16 交错 16、k_min=2；balanced (10,2)/(6,6) | ✓ |
| 2.4 | filling 序 B,A,A,B,A → A3⟨3,12⟩ B2⟨6,2⟩ 各 2/3、CPU 9/9 mem 14/18；LP y=2x/3、x≤3 vs 27/7；asset 6x=7y→2.52/2.16、B 份额 0.72/0.12；CEEI 45/11、18/11；加权 share x=1.8/y=2.4、s 0.4/0.8 比 0.5、s̃ 均 0.4、误口径 x=1/y=8/3；三用户 mem 先饱和 s=1/2（A9+C9、CPU 27/4）B→3/4、两用户 CPU 先饱和均衡成立；离散序 B,A,B,B,A,B→2/4 vs 连续 1.8/4.8 dev 0.2/0.8≤1；RM mem36→A4.5/B1.5；半集群 2.25/1.5 | ✓ |

跨媒体对账：上述数值在章正文/总结表/练习校验锚/图 caption（p01 fig2/3/4/7/8、p02 fig0/2/3/4/5/6/7）/refs 条目（drf 定理地图、volcano 26、kueue 9/12 例）逐处一致；gpu 7.2 §3 的 4.72ms/0.028ms 与 2.3 recap 闭合。

### 2.2 recap 链逐源忠实（越界即 S2）

| recap | 源核对 | 判定 |
| --- | --- | --- |
| 1.2 §2 ← gpu 11.1 §6 | SM 1/7、mem 1/8（容量+带宽+MC+cache）、L2 随 mem 方向逐 profile 表、GI/CI、命题 2 min(7,8)=7/A30=4/7×1g 空闲 10GB、132/7≈18.9/418.75、4g+3g SM7/7 mem8/8、Table 3 隔离等级、§5 每 socket 4 GPU、§7「K8S device plugin/调度归 cluster」指针 | 只引结论+代入，不重推硬件切分 ✓ |
| 1.3 §4 ← gpu 7.2 §5 式 (4) | min 式逐字同构、Gen5 64、教学假设 40、62.5%；增量=R_slow 式 (2)+准入不变式 | recap 不重推 ✓（式号 (4) 正确，T6-F2 已修） |
| 2.1 §1 ← training 4.1 式 (2) | C_rank=2(d−1)/d·M 逐字；d→n 翻译注；TP 5.1/PP 5.3 §1 语义指针 | 不重推 ring/α-β ✓ |
| 2.3 §2 ← gpu 10.1 §3/§4 + 7.2 式 (2)/§7 | ρ=k_down/k_up 定义、1:1 全二分/3:1 割 1/3、rail 1 跳/3 跳/PXN、370.8=18×20.6、450/50=9、3600/400=9 | 收敛比写 r_sub 禁 ρ ✓；全二分证明（边着色）未重做 ✓ |
| 2.2 §4 ← inference 8.5 §4 | grace 1 min doc L253 逐字语义、式 (6) t_fwd=κL·T_rem/β_net、命题 3 downtime 线性、TPOT τ=20ms；双 grace 窗口口径区分（30s 平台 vs 1 min serving） | recap 不重推迁移账 ✓ |
| 1.4 §5 ← gpu 11.2 §9（抽核） | 三能力、PROF UTIL_RATIO 新名、156 mJ vs 1611 J、diag r1–r4/r3 内嵌、active≠带宽 | 忠实（P1-F2 修后）✓ |
| 1.1 §2 K8S 最小 recap | 184 CJK ≤300，概念回指不展开原理 | ✓ |

seam：MIG/NVLink/NCCL/XID 硬件归 gpu、ring/并行语义归 training、grace/排队归 inference、K8S/Ray 基本原理不展开；2.4 DRF 五性质为兄弟维未交付的 cluster 增量重推（spec §6.3 强制清单）✓。无越界。

### 2.3 refs 交叉核（独立 Python + 官方 parser）

- forward：8 章参考节 key（5/7/7/10/5/7/4/4）全在 refs，0 缺口；正文 inline ref 链接 19/18/16/11/10/12/10/8 均指向已收录条目。
- reverse：102 条目「被引章节」W1 子集 vs 实际引用逐条比对 **0 失配**（含 T7 三处反向修正：koordinator-docs 无 2.4、kueue-repo/volcano-repo 无 2.3，独立确认）。
- 官方 parseReferences：**groups=10 entries=102**（P1:13 P2:11 P3:14 P4:12 P5:16 P6:5 P7:14 P8:2 P9:14 P10:1），unique keys=102；独立逐行 7 字段核无丢行。
- 等级单值（[A]/[B]/[C]/[W]/教学参照）无混合档；条目单元格禁竖线含 escaped \|（唯一 `\|` 在写入规则 meta 句 L19，合法）；glossary **136 术语**。

### 2.4 图 injected + QUALITY 闭环复核

- build:content 后生成内容审计：**19/19 injected**（12× data-fig #block-N + 7× #sig-），0 orphan、0 残留无语言 ASCII 块、0 重复注册；逐章图数 3/2/3/3/2/2/2/2=19。
- fig-check 复跑：cluster-p01 11 图 / cluster-p02 8 图渲染截图成功。
- 两 redraw 目检（本轮新截图）：p01 fig-1 注记已移左列 (36,246/260)，en→ct 贝塞尔不再穿字；p02 fig-2 底行「b_A=1 → 同 10」与章 2.2 §3 逐字一致。
- caption 口径核：CDI 七项（p01 fig1/8）、Volcano 26 注册+util 27 无 share（p02 fig1）、Queue/PodGroup v1beta1（p02 fig1）、DRF 三用户反例+两用户不足（p02 fig7）、加权 share s̃=max(u/w) 非分配量（p02 fig6）、C_dom（p02 fig5）、σ 九边（p01 fig9，第 10 边 gf→节点标签为输出链非组件边，与章 ASCII 同构，QUALITY 已认定）、死锁 Σ(k_i−1)≥C_cap+旧构造纠正（p02 fig0）——全与 fix 后章一致。

### 2.5 R2 机械面 + 篇幅 + 禁令

- 节首 crux/设问/数值开场：8 章全 ## 节扫描，2 处启发式 flag 人工复核接受（1.2 §1 数值场景开场合规；2.3 §4 桥句含实质映射问题+立即两原则，前轮 R2-1 已判过）。
- 练习：8 章均 [10]/[20]/[30]/[30] 非递减、≥1 入场券、0 个 [40]、每题校验锚、≥1 证正文命题（1.1 ex2 式(2)推论；1.2 ex2/3；1.3 ex3；1.4 ex3；2.1 ex2/3；2.2 ex2 推论；2.3 ex2/4；2.4 ex2/4）。
- 总结回指：11/12/11/12/10/10/9/9 行全带 §/式/练习/命题 回指，0 缺。
- 禁令词：rubric A1/A2/A3 + B1 全词表（含「其实」「呢/吧/嘛」「大量」「显著」）×8 章 **0 命中**（T7「其实→实际」已修确认）。
- display 反转义九形（\, \! \; \: \{ \} \| \% \#）raw grep ×8 章 **0 命中**（\thinspace/\hspace{5mu}/\lbrace/\text{％} 替代形合规）。
- 符号：ρ 仅元提及（1.1/1.2/2.3 禁 ρ 声明）；q/C/p 裸形仅元提及与证据级 [C]/用户标签/代码变量；n 专归 rank、fleet 用 n_GPU/n_node；s_i 章首声明；顶点 (i,j)；无 (u,v)/π(u) 残留。简写族见 F-2。
- CJK（去围栏、含 metadata，沿 re-review V17 口径）：4576/5040/4403/4095/4125/3719/3782/**6043**（2.4 ≥5500 ✓，余 ≥3500 ✓；2.4 含围栏 6137 与 spec 记录一致）。

### 2.6 QA / commit gate 复跑

- lint-chapter.sh ×8：**LINT OK ×8**。
- build:content：cluster **8 章/2 Part/102 refs/3.6 万 CJK**；回归 models 51/345、training 39/87、inference 37/83、gpu 41/88 ✓；断言 {chapters:8, parts:2, refsMin:50}（build-content.mjs L126）。
- astro build：**230 页**零 KaTeX 错误（guard 过）；check-links：**230 页/6881 站内引用 OK**；dist/cluster/ live（8 章目录 + 首页「8 章已关闭」）。
- commit 卫生：f6b0595..db0fcc0 无 models/、.superpowers/、docs/superpowers/（gitignored spec 未入库）；审查档案 cluster-w1-review-p1p2.md 随 db0fcc0 入库；commit 尾 Co-Authored-By 齐；cluster/README 8 章「已关闭」+ W1 审查行与档案一致。
- 工作树 models/10-audio-speech 4 修改文件为 other-session，未入 W1 range ✓。

## 3. 裁定与 fix wave scope

- **F-1（S2）必修**：根 README L15/L38 两行翻 live（micro fix wave，可与 W2 开工 commit 合并）；修后 grep 复核「占位」零残留于 cluster 行 + 状态行五维。
- F-2/F-3（S3）deferred 记 ledger，W2 sweep 逐条判定（F-2 展开简写含图 caption 同步；F-3 仅 ledger）。
- carried deferred 7 项原样带 W2（§1 表末）。
- F-1 关闭后：**Ready to merge = Yes**，放行 W2（P3+P4，断言翻 {16,4}）。本轮无内容级 S1/S2，W1 文字/图/refs/QA 闭环经独立复核成立。
