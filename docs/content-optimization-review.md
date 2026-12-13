# 内容优化审查（2026-12-03）

镜头：外部写作 skills —— K-Dense `scientific-writing`（证据绑定/数值 reconciling/不确定性）、K-Dense `peer-review`（claim–evidence 矩阵/可复现性/图表-正文一致性/五字段 actionable comments）、Anthropic 官方 `doc-coauthoring`（Stage 3 Reader Testing：无上下文新读者答预测问题）——叠加本书唯一标准 `STYLE_GUIDE.md`（§8 模板、§9 R2 退役黑话、§10 severity 与 evaluator 协议）。
执行：三路独立 fresh-context 审查 agent（只读）+ controller 横切机械普查与逐条 S2 亲核。skill 来源：github.com/K-Dense-AI/scientific-agent-skills（blobless sparse checkout）、github.com/anthropics/skills。

## 0. 总评

**S1 = 0**。事实底座可靠：R2 独立重算 72 项数值断言全过、8 个 arXiv ID live 复核（export.arxiv.org API）标题/一作匹配、FA2/FA3/FA4/vLLM/nvbandwidth/NCCL 一手逐字引句吻合、vLLM 当前 main 源码默认值全对；R1 重算约 40 处仅 1 处计数约定滑移；R3 样本 4 章 20 张注册图数值独立重算闭合。证据分级与不确定性披露质量高（[C]/[W] 无推测当事实、舍入漂移/基准差/理想化假设多处就地声明）。
问题集中在：**跨维度约定静默矛盾（S2×3 证据类）、局部数学/反例错误（S2×5 教学类）、图-正文版本/公式错配（S2×2）、协议缺口（lint 无 R2 闸门、vLLM 无 commit-pin）、以及两项系统性模板漂移（总结纯表格 157/203；R2 黑话残留 ~607 处）**。

## 1. S2 findings（须修；修复后按 §10 由 evaluator 复审受影响章）

| # | 镜头 | 位置 | observation | requested action |
|---|------|------|-------------|------------------|
| A1 | reader | training 全 39 章 + inference 全 37 章 + models 34 + gpu 19 + cluster 28（157/203）`## 总结` | 总结纯表格零 prose，违 §8「prose 综合为主」；reader-test「总结心智模型」问全挂 | 每章总结表前补 1 段 3–5 句 prose 综合；按维度分波（training/inference 全量优先） |
| A2 | reader | models 1.1 §4 代码 L181 vs §2 坑 L63 | 警告 exp 溢出后参考实现仍朴素 `exp(logits)`，无注释衔接；照抄即 NaN | 改先减 max（或 logsumexp）+ 注释回指坑注；或显式注明故意朴素版 |
| A3 | reader | models 1.1 §8 L288 | 跨维指针无维度前缀（「KV cache 见 2.1」与同章 models 2.4 撞号） | 括号内加 inference 前缀，与 §9 表写法统一 |
| A4 | reader+evidence | models 2.4 §6 L238；gpu 2.4 §2；inference 1.2 L27 | 式(11) 分子 2N_full=1.50e10（matmul）分母权重 1.61e10（存储）取法差未就地声明；N_full 符号跨维碰撞（models 7.50e9 vs inference 8.03e9）且 inference 称「与 models 声明一致」在符号层不实 | 就地补口径注 + 符号翻译注（或改名 N_store）；两维度 spec §4.3 补 N_full 裁定 |
| A5 | reader | training 1.1 §2 L40 | 「按时间展开的循环结构」作带环反例——展开 RNN 恰是无环 DAG（BPTT 即逆拓扑序） | 反例改未展开状态回环/隐式模型；顺势加教学句 |
| A6 | reader | training 2.2 式(6) vs §9 L252 | AMSGrad「先校正再 max」≠ torch「先 max 再校正」；跨步校正因子不同，「可交换/单调性不受影响」论证有洞（反例 v1=1,v2=0.5,β2=0.999：A2=1000 vs B2≈500） | 列论文/torch/式(6) 三变体关系；单调性结论限定到对应变体；论文侧断言对照 Reddi 原文复核 |
| A7 | reader | training 8.2 §3 L53 | 半梯度「求导得到 −(V−y)∇V」符号反（真导数 +；负号是下降方向）；与 §6.2 代码自相矛盾 | 改 + 号或措辞改「更新方向为 −(V−y)∇V」 |
| A8 | reader | training 8.2 练习 4 L271 | 零容差逐元素对拍在 float64 下因运算序不同一般不过；练习不可按题面完成 | 改 allclose(rtol/atol≈1e-12) 或注明运算序前提 |
| A9 | evidence | training 5.1 L218 / 4.4 L107 / 5.5 L212 vs gpu 7.2 L155 | NVLink 方向口径静默矛盾：training 用双向 900 除每 rank 发送字节（17/31 ms，乐观 2×）、H100:NIC 称 18×；gpu 明确单向 450、9×（B200 才 18×） | 发送字节除单向 450（17→33、31→62 ms）；倍数改 9×/18×(B200) + 方向口径注，与 gpu 7.2 对账 |
| A10 | evidence | inference 2.1 / 5.2 metadata + references vllm-repo | 走读锚无 commit SHA（仅日期+tarball 字节数）；10 天内行号已漂移（watermark L232→237、arg_utils L3002→3042）；gpu 维度已 commit-pin | 回溯 2026-11-23 快照 commit SHA 补入 metadata/条目；或显式声明 pin 约定与局限 |
| A11 | compliance | site/scripts/lib/figures/cluster-p02.mjs:866 | 18 GB 卡均衡式误写 x/9=y/3（应为 2x/9=y/3；x/9=y/3 属 36 GB 反例）；代入 x=3,y=2 不等 | 卡 sub 改「均衡 2x/9=y/3，CPU 绑定」 |
| A12 | compliance | site/scripts/lib/figures/part10.mjs:549 | 25 Hz（CV2 第四改动）面板行挂在含 speaker embedding 的 CV1 链上；正文 L5 亦未限版本 | 面板加「CosyVoice 2」版本标签或移 25 Hz 至 CV2 注行；正文 L5 限版本 |
| A13 | compliance | scripts/lint-chapter.sh | 无 R2 退役黑话闸门 → 残留 ~607 处证明自查+抽查不足（协议缺口） | lint 增 R2 词表检查或独立 sweep 脚本纳入波末 QA（先闸门后 rollout 防回归） |

另 S2 级引用回写缺口：models/references.md vae 条目被引漏 7.2（R3 F3）——补回写或统一间接引用计数口径。

## 2. S3 findings（累计下一波清零；节选）

- 数学/措辞：models 1.1「151643+26=151936」等号连接不等数（应 151669 再 padding）；式(4) 梯度 q−δ 缺 1/T 口径注；docstring 移位方向歧义；「线性关系接近满秩」搭配；models 2.3「处处存在且非零」过强 + 练习「补全」已证引理；training 1.1 Kn³ 与 2mnk 约定差 2×（应≈300×）、「零头都放不下」修辞失实、拓扑序未就地定义；training 2.2 η/α/η_t 三符号摩擦 + ⊙/≽ 首现未定义；models 2.4 GQA/NoPE/DSA/MLA 首现缺全称 + 伪码 1-based/0-based 混用。
- 口径/舍入：gpu 2.4 分母权重项「2N」与 I≈2.5 的存储口径不一（补注）；inference 1.2 T*≈5.3e4 用层参数 N 未翻译（本章 N=7.50e9 代入 5.7e4）；W 舍入路径分裂 16.06 vs 16.1 GB（4.79 vs 4.81 ms）未声明；gpu 8.2 命题 1 证明 tie/冗余传输边界未处理（结论正确）。
- 图表：cluster 2.4 ASCII 份额图轴刻度与条长标度不符（注册 SVG 正确）；cluster-p02 title「按份额加权」括注歧义、「唯 DRF 全满足」过宽、fairshare/Admission FS 合并卡误套 240 min；cluster-p09 C 列 verdict 用 FC 数、design.md 归入 homepage 卡；part07 ABAR tile 舍入与表不一；part10 snake 曲线无数值轴（可选）、式 21 略 (m) 上标（可选）。
- 引用：models 10.3 [Chen et al., 2024]×2 / [Du et al., 2024]×2 同标签指不同系统（加系统名或 a/b 后缀）。
- 模板/语域：metadata 定位格路线图稀释 hook（可选压缩）；站点营销「账」隐喻与正文 R2 语域落差（最小改：hero「技术账」→「技术开销」、section「一张账」→「一套核算」、aria「全书账目」→「全书统计」；creed 镜像 §2 锁定条款可保留）。
- 裁定项（2026-12-07 controller 裁定，W-D）：
  - **章脊**：扩 R2 表（STYLE_GUIDE §9 已加行：章脊/章脊锁定 → 本章统一锚点设定），9 处随 W-C 替换。
  - **[B, T, d]**：裁定为合法局部记号（d = head 切分前 model width），保留但首现须就地 gloss（「d 为 model width，切 head 后记 H×d_head」类）；36 处随 W-C 补 gloss。
  - **篇幅**：models 4.8 frontier-outlook（2845）、training 6.3 modern-training-stacks（3032）、inference 6.3 other-engines（2831）、cluster 10.3 cluster-selection-evolution（3413）裁定为 §8 短篇/展望章豁免（≥2500）；training 7.5 long-context-and-mid-training（3474）由 W-B prose 补足过 3500。
  - **站点语域**：hero「技术账」→「机制与开销」、section「一张账」→「一套核算」、aria「全书账目」→「全书统计」、404「不在账上」→「不在索引里」；creed 镜像 §2 锁定条款保留（已执行）。
  - **F2**（training 2.2 §9「只」量词辖域）：待 W-B training 批完成后补半句「论文不校正变体（raw max）亦单调不降」，随 W-C 提交。

## 3. 系统性发现与工作量

- **总结纯表格 157/203**：models 34/51、training 39/39、inference 37/37、gpu 19/41、cluster 28/35。training/inference 全量缺失 → 按维度分波补 prose（每章 3–5 句，成本低收益直接）。
- **R2 退役黑话净残留 ≈607 处**（走读 526/78 章、口径 30/27、收编 5、对账 2、白送 1、recap 全形式 20、沿 1、账族净 22 含 3 章标题）+ 注册图注强制 19 处。逐维度：gpu 237、inference 161、models 89、training 80、cluster 40。非纯文本替换：章/节标题改需站点锚同步、ASCII 图内增字符需重排对齐、metadata 三格锁保留。估 10–20 编辑小时 ×1.5–2（锚/ASCII/QA）。**先补 A13 闸门防回归**。
- 机械基线全绿：203 章 lint、metadata 三格、练习 2–4、跨维回指（带维度前缀者）、术语表覆盖（抽样）。

## 3.5 执行状态（2026-12-03）

- **W-A 已执行**（用户裁定「先跑 W-A」）：A2–A12 + 引用回写 + S3-1/2/3/4 口径/舍入/证明边界注，共 24 处编辑跨 14 章 + 2 图模块 + 2 references；受影响章 lint 全过。
  - A10 核实修正：R2 报「行号漂移」系比对错文件（watermark L232 在 `config/scheduler.py`，非 `v1/core/sched/scheduler.py`）；commit 1fd30e4f6e8fd621ac68cf44fb36bfe710646a69（2026-11-23T23:30Z）逐字复现章节锚点（cache.py L185 / config/scheduler.py L232 / arg_utils L3002-3023）→ 补 pin 即可，行号无需改。
  - A9 数值闭合：15e9/450e9=33.3 ms、28e9/450e9=62.2 ms（对 52 s 计算占 0.12%，结论不变）、450/50=9×（B200 900/50=18×）。
  - 防回归工具：`scripts/sweep-r2-jargon.sh`（report-only；基线 598 处不含账族人工判 + 图注清单）；lint 闸门化留 W-C。
- **W-A evaluator 复审一轮**：不通过——R1 练习末尾零容差句残留、R2 「torch=式(6)」旧断言未同步、R3 5.5 正文/练习 18× 与双向除残留、R4 spec N_full 裁定未做（R5/R6/R7 S3）。**补修轮已执行**（R1–R7 全修，含两 spec §4.3 裁定行/条）。
- **聚焦复审二轮：通过**（R1–R7 全闭合；独立重推导 + ar5iv Reddi Algorithm 2 + torch adam.py 一手核实；11/11 metadata 三格与 lint 全过）。**W-A 已 commit + push：d9bcc23（+ eb621a5 og.png 再生）**。
- **后续波次已全部执行闭环（用户裁定「按你计划走」，2026-12-07→08）**：
  - F1 扩展批（inference 5.3/8.1/3.3 单向 450 整章重算 + 上游方向注 + research pointer-only 注）：646ec89，两轮复审通过；F2 量词辖域随 W-C training 修。
  - W-B 总结 prose 157 章五维：9caa807（models+training）/3ac807f（gpu）/1edd334（cluster）/f28e182（inference），逐维 §10 复审通过（S1/S2=0）。
  - W-C R2 黑话 rollout 五维 sweep 0：3d5072a（training+gpu）/88c8079（inference）/3986413（models）/8474c87（cluster），逐维复审通过；标题改字编号保留、afterHeading 编号型正则零改动、图宽 playwright 实测零新增溢出；metadata hook 换词保三格（裁定）。
  - W-D 语域收尾：7c0fe10（README×6 + DIMENSIONS + references 活文本清零、跨维链接同步、spec §4.2 指针、**lint-chapter.sh 检查 9 R2 闸门启用，全 203 章 0 失败**）；STYLE_GUIDE \succ 族收编 + 章脊扩表入库。
- **W-E 正文人话重写（2026-12-10→14，用户指出「仍有 AI 味/读不下去」后开波）**：诊断实锤 R2 人话 rollout 当初仅覆盖 models P08–10，其余约 190 章留枚举墙 hook/章首声明墙/电报体。立 docs/prose-quality-standard.md（hook ≤90 字一句人话、声明墙拆散就地交代、电报体解压、不动清单）＋金样 3 处；五维 writer 全 203 章重写：e576642（training 39）/7342d3f（models 51）/cc3bc1f（inference 37）/d39dc5f（cluster 35）/61bb099（gpu 41）。每维护栏：公式/编号/符号表/推导/数值/出处/表格/ASCII/代码/锚点/证据级/练习/总结逐字节或多重集守恒（校验器 0 错）；跨维裁定（C_cap 双语义/Λ 分 fleet/gVisor 双表/FC 三来源/NVLink 单向 450）随符号就地保留；逐章 lint 含 R2 闸门全过、npm test 38/38、fresh-reader 三问每维抽 3 章全过。保护性保留：定理陈述/证明体/坑 callout/逐字引文。
- **遗留（存量图几何债务，留图质量波次）**：43 图 50 处作者原稿 viewBox 溢出（qa/fig-overflow.json，census 工具 scripts/fig-overflow-census.mjs）+ cluster-p09 n2 行 1.5px 出卡 + models 5.6 ASCII 条形边框错位 + cluster 2.4 装饰括号线悬出（可选）。gpu 11 个 >6000 字长章仅优先段解压（其余为结构化 bullet/表格/引文，中等密度）。

## 4. 波次计划（建议）

- **W-A 事实与协议修复**（A2–A12 + 引用回写 + S3 口径/舍入/证明边界注）：~15 处编辑跨 ~12 章 + 2 图模块；每受影响章按 §10 evaluator 复审。1 波内可完成。
- **W-B 总结 prose sweep**：157 章按维度 5 批（training/inference 优先）；每批 evaluator 教学审查。
- **W-C R2 黑话 rollout**：先 A13 lint 闸门 → 按维度 gpu/inference/models/training/cluster 分批；标题改同步站点锚；图注 19 处随批；波末 lint+sweep+fig-check+QA。
- **W-D 裁定与 minor 清零**：章脊/[B,T,d]/篇幅裁定提交用户；S3 累计清零；站点语域最小改。

## 5. Verification log 摘要与边界

- R2：72 项重算 + 8 arXiv live + 一手引句 6 源 + vLLM main 源码 4 文件；未复核项显式标注（Luo Table IV 精确周期值、2026-11-23 快照行号、hf-mirror config 未重取）。
- R1：6 章 ×8–9 问 reader-test + ~40 重算；未做外部事实核查（属 evaluator 事实核查项）。
- R3：4 章 20 图全量一致性 + 引用全条目 + 黑话全 5 维度普查（occ/lines/ch 三口径）；数值重算本地确定性计算。
- controller：S2 逐条亲核（A5/A7/A2/A6/A3/A9/A11/A12 引句比对）；机械普查假阳性已排除（gpu/cluster「缺术语」实为行号/单位括注）。
- 边界：未做全 203 章逐章公式重推导与外部论文逐条核对（超出本轮范围）；W-A 修复后须按 §10 复审闭环。

## 6. 保留（三路共同点名）

数值算例全链路可复算且算法路径写进正文；推导完整+假设显式定界+一句话结构洞察；证据纪律与工程坑位成体系（出处事实/本书评注分离、坑 box 触发-现象-规避、教学/官方代码对照带容差）。gpu 2.4 舍入漂移声明、inference 5.2 基准差声明、inference 2.1 版本漂移坑注为良好实践范本。