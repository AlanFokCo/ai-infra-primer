# cluster W2 全分支终审（final wave review）

日期：2026-11-29。执行：W2 全分支终审 reviewer（fresh context，不继承写作/审查上下文，未派 subagents，read-only + 写本档案）。
范围：整波一致性终审 — P3（3.1/3.2/3.3【重】/3.4）+ P4（4.1/4.2/4.3/4.4）8 章 + 21 图（cluster-p03.mjs 9 / cluster-p04.mjs 12）+ refs/glossary + W2 errata 3 文件 + 根 README。
HEAD：main fcb77e6（W2 收官）。输入：8 章 + 2 图模块 + cluster/references.md + spec §4.3/§5 P3-P4/§6.3 + 审查档案（cluster-w2-review-p3p4.md / review-p3 / review-p4 / rereview-round1 / quality-report）+ recap 源章 + errata 3 文件 + 根 README。

## 结论速览

**S1 = 0 / S2 = 0 / S3 = 3（全 deferred：2 项 pre-existing W1 债 + 1 项图注 cosmetic）。Ready to merge：Yes。**

W2 本体全绿：数值脊柱 180 项独立 Python 重算全 PASS；recap 逐源忠实无越界；符号统一无残留；refs 0 缺口（groups=10/entries=104/glossary=157）；21 图全 injected 无 orphan；errata 10/10 行精确指针替换（provably pointer-only，零公式零数值）；R2 机械面 8/8；lint W2 8/8 + 全书回归 184/184 OK；根 README L15/L38 已翻 16 章。前轮全部 findings 闭环（T6 F1-F10 / P3 M1-M8 / P4 F1-F8 / re-review N1·N3·D1 / QUALITY R1-R4）。

3 项 S3 均不阻 W2 merge：F1/F2 是 W1 已关闭章的 pre-existing 债（W2 diff 未触），F3 是图注中间舍入基差（结论不变）。记 ledger，建议 W3 开工 micro sweep 顺手清。

---

## 1. Verification log

### 1.1 数值脊柱跨章独立重算（python3 -I /tmp/w2-final-review/spine.py）

方法：从章内声明输入独立重算，含解析闭式 + Monte Carlo（40 万次 ×2 档）+ 事件流逐事件模拟 + 流体仿真（J=27/28）+ 版本时钟 Little 仿真 + Poisson 尾。recap 行只代入核对、不重推关系。**180 项断言全 PASS**。

| 章 | 对象 | 关键值（独立算 = 章值） |
| --- | --- | --- |
| 3.1 | E[F] OnFailure/ExitCode/Never；白烧 W；GPU·h；守恒；f=0 退化；MC×2；事件流；290 pods/s；WORLD_SIZE×3；minResources；A=J | 0.9375/0.7577/0.5；9000/7273.8/4800；2.50/2.02/1.33；成功+永久+耗尽=1；Failed@9/@4 比 2.25；0.055/3.45/413.8s；16×3；16/16；2 |
| 3.2 | B_ckpt/t_load/t_pod；R_event 四类；界 65；浪费率/G 弹性·非弹性·预知；q_lend；u；k*；间隔；k60 净亏；变规模严格/简化 | 112GB/5.6/95；48.6/113.6；95−30=65 取等；5.52%/94.48%、7.32%/92.68%、1.35%/98.65%、差 1.81pp；16；0.625；13.6；264.8s；−40.96；5577.6/3177.6（k* 7.7/13.6） |
| 3.3 | B/每卡/MTBF；T* 阻塞·异步；单作业 BW；W1/J*；J20/30；耦合 √(2.8/0.3)/√8/叠加；8× T*/BW；逐跳 D2H/NIC/存储；聚合/瓶颈比；NUMA；流体 J27/28；2048Pod@290；DP128；FUSE | 5.67e12/0.35GB/10012s；236.6/77.5；24.0/73.2；2.84/27.3；56.7/85.1；3.06/2.83/8.64；27.4/207；7ms/56ms/2.8s；819/102TB/s、409.6×；62.5%；有界/线性发散；7.06s；16384；1.6384GB/s |
| 3.4 | R 六环和；R/MTBF；丢失项；2R/T*；R60；Poisson(4) P>6/8/10、Poisson(8) P>10；z90/z99 spare；自动化率；Unicron 68；GPU 行 64.0% | 295s=4.9min；2.95%；0.39%；7.6；0.60%/1.55；11.1/2.1/0.28/18.4%；8/9；99.4%；30+9+14+15=68；268/419 |
| 4.1 | STRICT_PACK 空 8✓/16✗/4×3✗；占用反例 A8/U6/F2（总口径误判 True、空闲口径正确 False）；autoscaler D16/100；GCS FT；分数 GPU | 8>2 不可建；2/10 余 20；42≪600；4 |
| 4.2 | experience tokens/vol/BW；数量级；4×；官方基准 %；sync 下界 70B/7B×600/25；池节点/卡 | 1.678e7/151MB/1.8MB/s；4；7.2；38.1/35.4%；0.23/5.6/0.0233/0.56；4/32 |
| 4.3 | NCCL 超时×7；215×；R_sync；检测占比；world；N_r/Q/Δ̄；G；前缀 144×；版本时钟 Little 仿真 | 4.295/30.1；215；42.7；70%；13；960/5=320/4；0.8；144；max stale=4=η、Q≤5=η+1 |
| 4.4 | R_exp/利用率；Mem_buf；f_rm 线性/att/合/占比；λ_rm；D；n_RM；r_rew；τ_t；r_train（含 10.49 陷阱）；沙箱 C/上界/启动；多模态 | 2.4MB/s/0.0096%；1.007GB；7.168e13/6.872e12/7.855e13/8.7%；48.83；3.836e15；10.77→11；49.9；10.486；48.83（10.49→48.81）；6.1/512/128/16.7%；48.83MB/s |

初跑 4 FAIL 均为 reviewer 自身伪影，已澄清：① W1=2.835、J30=85.05 的 Python banker's rounding（2.83/85.0）——Decimal ROUND_HALF_UP 确认章值 2.84/85.1 正确；② 版本时钟仿真 Nr>100000 cutoff 致 drain 段 staleness 虚高——去 cutoff 重跑 max stale=4、Q≤5 全 PASS。**章值无误**。

### 1.2 recap 链逐源忠实（evaluator 自读源章）

| recap 源 | 章 | 核对 | 判定 |
| --- | --- | --- | --- |
| training 7.4 §2 14N 式(1)/§6 C(T)·T* 式(3)(4)/§4 staging δ0δ1 练习2(a)/练习3 ≈M_1/d/§6 elastic 一句/§1·§5 全局游标·优化器热/§6 straggler 闭环 | 3.2/3.3/3.4 | 源章逐字吻合；3.3 式(1)-(4) recap+代入无求导重推；3.2 elastic 句逐字引；增量=逐跳/争用/耦合/R 环/备机 | 合规 |
| training 7.3 §2.4 466/47/419/78%/3 人工/90%+；58.7% vs 268/419≈64.0% 根源（% 列之和、首行口径异常、照录不调和） | 3.4 | 源章 L65/L79 逐字；3.4 recap 一致 | 合规 |
| training 8.5 §2 38N+KV→20N/§4 式(2) t_sync≥2N_a/B（B=带宽）/70B 0.23·5.6/§6 hybrid 控制模型走读（main_ppo/trainer/core_algos/engine/rollout/single_controller，**不含 WorkerDict/RayResourcePool 放置链**）/§4 broadcast_to_vllm 仅函数名无行号 | 4.2/4.3 | 4.2 §3 是资源放置层（显式声明非控制模型走读）；4.3 B→BW 翻译注；L409→L431 漂移归因精确 | 合规 |
| inference 9.3 §4 命题1 2r<s（平衡同步）/§5 threshold8 drop·wait/284ms·41s·144×/命题2 轨迹版本混合/命题3 下界/§7 Θ=2e5·512·8·4096·83.9/L172 表 broadcast_to_vllm L409 | 4.2/4.3 | 源章逐字；recap 不重推 2r<s、不重推 m 上界 | 合规 |
| inference 9.1 式(5) f_P/式(6) n_P/F_P=494.75/ρ_P=0.72/n_P=4@λ100 两段混合（chatbot 80@1024 h0.5/agent 20@16384 h0.9） | 4.4 | 源章 L109/L124 逐字；4.4 代入 RL 负载不重推 sizing；混合负载描述修后准确 | 合规 |
| gpu 9.3 §6 式(9) 4.096μs×2^timeout/IB_TIMEOUT=20 L26/RETRY_CNT=7 L32/1GB 20ms 215×；§7 max 语义「一条慢 rail 让整个集合翻倍」 | 4.3/3.4 | 源章逐字；4.3 ×7 是编排读法（≥下界）非重推超时式 | 合规 |
| gpu 11.3 §4.4 XID154 五档 None/Drain P2P/Drain and Reset/GPU Reset Required/Node Reboot Required；per-flit p | 3.4/3.1 | 源章逐字；3.1 p_fail 消歧句刻意对照 per-flit p（spec 要求） | 合规 |
| gpu 7.2 §5 NUMA min(64,40)=40=62.5%（教学假设例） | 3.3 | 3.3 修后归因「本书教学例…非 gpu 7.2 披露结论」准确 | 合规 |

**无越界**：未重推 Young-Daly/staging δ/resharding/2r<s/M-M-1/Kingman/ring 下界；未重做 veRL 模块走读；未展开 NVLink/NCCL/RDMA/MIG/XID 硬件。inference 8.4 §4（Dynamo 成本模型）是 W3/5.3 recap 源，W2 8 章 grep 无引用（不在本波）。4.2 §5 vs 4.4 seam 清洁（4.2 止于拓扑级，存储内部留 4.4）。

### 1.3 符号统一（grep）

- p_fail/λ_fail：bare `$p$` 仅 3.1 §1 刻意消歧句（spec §4.3 要求），其余全 p_fail。✓
- F_gpu/U_used：4.1 命题1/证明/坑注/练习/总结全用空闲口径 F=A−U；A_gpu 残留均定义/空节点例/反例（合法）。✓
- Δ̄：4.3 式(2)/符号/证明/练习/总结表（L237 已修）+ 4.4 总结/参考 + p04 图注全 Δ̄；**stray `Q=Δ·b`（Unicode+LaTeX）全 cluster+图 = 0**。✓
- τ_ckpt vs T：3.3 §2 翻译注齐（recap 式沿 training T，本章新推导 τ_ckpt，T 专归序列长）。✓
- G goodput vs n_grp：3.2/3.4 G=goodput（区别 inference 𝒢/training G 声明）；4.2 G=GRPO 组大小（goodput 归 8.2/8.3 声明）；4.3/4.4 G=goodput + n_grp。✓
- bytes_tok 9B（4.2）/b_tok 12B（4.4）：双向互注齐（4.2 §5 口径注 + 4.4 §3.1 反向注，差 3B 元数据，结论一致不互推）。✓
- u_GPU（禁裸 u）/q_quota（禁裸 q）：bare u/q 仅声明句；3.1 命题1 的 q=p_fail(1−f) 是局部定义复合概率（非配额），合法。✓
- C：4.4 C=并发沙箱数，章首局部声明 + inference 9.1 C 消歧（spec 局部声明模式，T6 接受）；C_cap/C_dom 是 W1 2.1/2.2/2.3 容量符号，W2 无冲突。✓

### 1.4 refs 0 缺口（独立交叉核）

- parse-check（node parseReferences）：**groups=10 / entries=104 / glossary=157**；dup keys=0；mixed-grade [A/B]=0；raw field census 104 行×恰 7 字段（禁竖线合规）。
- **Forward**（8 章参考节 key → refs 存在 + citedBy 含本章 + 正文 arXiv ID 存在）：**0 缺口**。
- **Reverse**（refs citedBy 列 W2 章 → 章实际引用）：key-based 3 hit，均 T7 已裁定的内容级引用，非缺口：
  - areal→4.2：4.2 L110 正文引 arXiv:2505.24298 [A]（论文四组件，详 4.3 指针）。
  - areal-2-report→4.3：4.3 L155/L236 正文引 arXiv:2607.01120，参考节经 areal-repo 锚定。
  - vllm-weight-updates-docs→4.3：4.3 L48「上游四阶段协议」+ L50 weight_transfer 类组内容引用（T7 report item 6 明确「机械 key-based reverse 经内容映射闭合」）。

### 1.5 图 injected（build:content 冒烟）

- `npm run build:content`：**cluster 16 章 / 4 Part / 104 条文献**（断言 {16,4} 过）；全书 models 51/10、training 39/9、inference 37/9、gpu 41/11 回归不变。
- 21 图 data-fig 锚点各恰 1 次（3.1×2/3.2×2/3.3×3/3.4×2/4.1×3/4.2×3/4.3×4/4.4×2），**0 orphan**（注册表 21 全消费）；code-exempt 块（3.1 事件序/3.2 TODO·四步/4.4 key 格式）渲染为 algo，无 raw ASCII 残留。
- 账条 unit×段和复核：R 295×2.1=619.5px、R_gcs 42×8=336、R_sync 42.7×12=512.4、R_event 48.6/113.6×3.2、experience log10（5.78/4.40/0.26）、colocate ×14 比例——全一致。caption↔章↔refs 数值闭合（QUALITY §4 逐条 + 本审 spine 复核）。

### 1.6 errata multiset 不变（git diff db0fcc0..fcb77e6）

3 文件 10 行改动，**逐行精确指针替换证明**（old.replace(sub)==new，10/10 命中，强于 multiset）：
- gpu 11.1 ×3：「归 cluster 维度」→「cluster 1.1（device plugin）/1.2（共享策略）/2.x（调度）」。
- gpu 11.3 ×5：「cluster 维度」→「cluster 3.4（故障检测恢复编排）/8.2（fleet 可靠性）」。
- inference 8.5 ×2：「训练侧弹性编排归 training 维度」→「训练侧弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster 3.1/3.2」。

math-span + numeric-token multiset 逐行保留（零公式零数值；初跑 2 伪 FAIL 为 tokenizer 把「2.x」的 2、「K8S」的 8 当数值，精确替换证明排除）。指针目标章号全部存在且语义正确。3 文件 LINT OK；回归章数 gpu 41/inference 37 不变。

### 1.7 R2 机械面 + process-leak

- 练习四档：8/8 非递减、≥1 [10]/[20]、≤1 [40]、每题校验锚、≥1 证正文命题。✓
- 总结回指列：8/8 齐。✓
- 禁令词（呢/吧/嘛/其实 + A1/A3 扩展）：8 章 = 0。✓
- display 反转义九形 raw grep（display 块）：8 章 = 0；lint check 7/8（含 lint-math-boundary rescape）8/8 OK。✓
- **internal-ID grep**：W2 8 章 = **0**；W1 2.1 = 0（已清）。**但 W1 1.2/1.3/1.4 残留 6 处**（见 S3-F1）。
- lint：W2 8/8 + 全书回归 **184/184 OK**（models 51/training 39/inference 37/gpu 41/cluster 16）。

### 1.8 根 README cluster 行章数

L15「W1–W2 已上线（16 章 live…）」、L38「cluster W1–W2 上线（16 章）」——**已随 W2 翻 16**（T7 flag stale 已解）。cluster/README.md W2 8 行全「已关闭」。✓

---

## 2. Findings

severity：S1 事实性致命 / S2 实质问题 / S3 minor。

| ID | sev | 位置 | 问题 | 证据 | 建议 |
| --- | --- | --- | --- | --- | --- |
| F1 | S3（deferred，pre-existing W1） | 1.3 L95/L283；1.4 L37/L165/L174；1.2 L231 | internal-ID 残留 6 处：1.3「（r1 §5-2 裁定）」「（r1 §5-3 裁定）」、1.4「（r1 §2.6 核实）」「（r1 §2.7 / §5-4 核实）」「（r1 §5-4：CSV…）」、1.2「W0 GitHub API 核实」。r1=设计期 research 报告（docs/research/cluster-design-r1，已 commit 但属内部过程 ID），W0=波次 ID | refined grep（排除 DCGM diag r1–r4 / T4 GPU 伪命中）；W1 final review 未 flag（internal-ID 纪律晚于 W1）；同 W2 P4-F1（r4 指针 S2）/D1（B-S 指针 S3）类 | W3 开工 micro sweep：替换为公开锚（repo file:line / docs 页）或删过程标识，6 处一行级。**W2 diff 未触这些章，非 W2 缺陷**；caller「全 cluster 0」期望因 W1 债未达，W2 本体 0 |
| F2 | S3（deferred，pre-existing W1） | 1.2 L211/L223；2.2 L89；cluster-p01.mjs L279/L301；cluster-p02.mjs L152/L166 | W1 final review F-2  deferred 的禁裸符号简写 sweep 未在 W2 执行：总结/练习/图注仍用「u=0.08×10=0.8」「u=0.3」「Σu=0.8≤1」「min(⌊1/u⌋,…)」「Σq」（u_GPU,i/q_quota 省略下标简写） | W1 final review F-2 明列「W2 sweep 顺手展开」；W2 scope 仅 P3/P4，未触 W1 章/图；正文/命题/display 全形且章首声明，语义无歧义 | 并入 F1 同一 sweep（含图 caption 同步）。不阻 W2 |
| F3 | S3（cosmetic，optional） | cluster-p03.mjs fig-5 ckptContentionWindow J=27/28 行 | 图内中间舍入基差：J27 W=76.7 / J28 W=79.5 用 rounded W1=2.84 基（27×2.84=76.68、28×2.84=79.52），而 J20=56.7 / J30=85.1 用 exact W1=2.835 基。exact 值 76.545/79.38（→76.5/79.4） | spine 重算；偏差 ≤0.16s；可持续判定（27≤77.5、28>77.5）不变 | 可选：J27/28 改 76.5/79.4 统一 exact 基，或全图统一 rounded 基。结论无影响，不阻 merge |

**S1=0 / S2=0 / S3=3（F1/F2 pre-existing W1 债，F3 cosmetic）。**

---

## 3. 前轮 findings 闭环复核（本审独立确认）

| 来源 | findings | 闭环状态 |
| --- | --- | --- |
| T6（cluster-w2-review-p3p4） | F1（S2 4.1 命题1 前提）→ 空闲 F_gpu=A−U_used + 占用反例 + 练习2 双口径 | ✓ 已修（spine 反例复核） |
| T6 | F2-F10（S3）：命题4 归 5.4§6 / Q=Δ̄·b / τ_t=10.486 / 六 alpha gate / NUMA 教学例 / 9.1 混合负载 / 五层链 / μ+z√μ / 9B-12B 互注 | ✓ 全修（逐处 grep + spine） |
| P3 review | M1-M8（p_fail 总结 / τ_ckpt 翻译注 / 数十分钟 / MegaScale§6.3 公开锚 / 练习设问 / 熔断 5min50% / 数千万事件 / 变规模口径注） | ✓ 全修 |
| P4 review | F1-F8（process-leak×10 / 池 4 节点 32 卡 / τ_t / 设问 / bytes_tok 互注 / L409 归因 / 9.1 混合） | ✓ 全修 |
| re-review round1 | N1（4.1 §3→4.2 §3 指针）/ N3（4.2 互注措辞）/ D1（3.1 B-S×2）/ T6-F3 残留（4.3 L237 Unicode Q=Δ·b） | ✓ 全修（1ee008d/6546015/ce8419b；stray Q=Δ·b grep=0） |
| QUALITY design-eye | R1-R4（p04 fig-0/6/8/10 线穿字/标签跨分区） | ✓ 局部走线/坐标修（4873d74，源码复核：R1 caption 收左列、R2 单 riser+短 stub、R3 x650 避 caption、R4 score y258） |

---

## 4. 放行判定

**Ready to merge：Yes。**

W2 本体 S1=0/S2=0：数值脊柱 180 项独立重算全 PASS、recap 逐源忠实无越界、符号统一无残留、refs 0 缺口、21 图全 injected、errata provably pointer-only、R2 机械面 8/8、lint 全书 184/184、README 16 章。前轮全部 findings 闭环。

3 项 S3 记 ledger deferred：F1/F2 是 W1 已关闭章 pre-existing 债（W2 diff 未触，同 D1/W1-F2 先例判 S3），F3 图注 cosmetic。**均不阻 W2 merge**。建议 W3 开工 micro sweep 一并清 F1（6 处 internal-ID）+ F2（u/Σq 简写展开含图 caption），F3 可选。caller「internal-ID 全 cluster 0」期望因 W1 债尚未全达——W2 本体已 0，W1 残留待 sweep。
