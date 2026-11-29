# cluster W5 全分支终审 — P9 Agent Sandbox + P10 生产合流（整波一致性）

- 日期：2026-11-30
- 审查者：全分支终审 reviewer（fresh context，不继承写作/审查上下文，未派 subagents，read-only + 本档案）
- 范围：W5 全 6 章（`cluster/09-agent-sandbox/01..03` + `cluster/10-production-integration/01..03`）+ 33 图（`site/scripts/lib/figures/cluster-p09.mjs` 17 / `cluster-p10.mjs` 16）+ `cluster/references.md`（107 条 / 235 术语）+ 根 README + 站点断言 + recap 源章 + 审查档案闭环复核
- 基线：main 687be54（W5 已 push，11 commit 3d011e6..687be54）
- 权威输入：spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §4.3 / §5 P9-P10 / §6.3 / 附录；审查档案 `docs/reviews/cluster-w5-review-p9p10.md`（T5）+ `.superpowers/sdd/2026-11-29-cluster-w5-sandbox-integration/{review-p9-report,review-p10-report,rereview-round1-report,quality-report,progress}.md`
- 方法：① 数值脊柱**独立 Python 重算**（`python3 -I /tmp/cluster-w5-final/verify.py`，185 断言，不凭 writer/re-review log）② recap 链逐源对章（grep 源章原行）③ 符号/机械面 grep（/usr/bin/grep）④ refs forward+reverse 独立交叉核全 35 章（`refs_check.py`）⑤ build:content 冒烟 + fig-check 渲染 + 3 redraw 目检 ⑥ 防御性边界扫描 ⑦ 三口径/双表/四层分离逐处核 ⑧ README/断言核

## 结论速览

| 维度 | 判定 |
| --- | --- |
| S1 | **0** |
| S2 | **0**（T5/P9/P10 共 8 条 S2/S1-rubric 逐条独立复核全 ADDRESSED，S2 loop 真关闭） |
| S3 | **1 新增残留**（F-1：10.2 §7 表裸 C，P10-F4 修复漏点）+ 已知 deferred 复核在案（均留 W6） |
| 数值脊柱 | **185/185 PASS**（独立重算，含命题 3 精确/近似/floor/圆整四口径、t_boot46 全链、反比律 2.0×、SLO 306+194、U(k)、加权+扰动、规模律） |
| recap 链 | **全忠实，无越界**（training 9.5 / 4.4 / 3.4 / 8.3 / 5.2 / 3.2 / 4.3 / 8.2 / 前九 Part / 兄弟维只代入不重推） |
| refs | **0 缺口**（groups=10 / entries=107 / forward 0 / reverse 3=W2 接受例外 / 禁竖线 0 / 等级单值 / 新锚注册） |
| 图 | **33/33 injected 无 orphan**（5/7/5/7/5/4）；fig-check 17+16 渲染过；3 redraw 目检闭合；caption 全 fix 后口径 |
| 机械面 | lint OK ×6 / 反转义 0 ×6 / process-leak W5 章 0 / 其实 0 / CJK 全达阈 / 练习四档+总结回指全合规 |
| 防御性边界 | **合规**（P9 三章边界声明 + 攻击词扫描仅命中声明与官方防御引文；图无攻击示意） |
| **Ready to merge** | **Yes** |

S3 不阻断：F-1 与已知 deferred 全部记 W6 sweep ledger（§4）。无 fix wave 必要。

---

## 1. Findings

### F-1（S3，残留 fix-gap）10.2 §7 验证表裸 C 表沙箱并发

- **位置**：`cluster/10-production-integration/02-end-to-end-cluster-builds.md` L298：`| RL R | 沙箱并发 $C\ll 256$ 闸 | recap 代入 | 4.4 式 (5) |`
- **断言**：P10-F4 原 finding 位置清单为「§3 L120 / **§7 L298** / 总结 L325」三处；fix round 1（18db62f）译了章首声明 L21 / §3 L120 / 总结 L325 三处，**漏 §7 L298**。re-review 的 grep 模式（`$C$` / `C=6.1`）匹配不到 `$C\ll 256$`，故 18/18 ADDRESSED 判定在此一点上有盲点。
- **证据**：本轮 `/usr/bin/grep -nE '\$C(\\ll|=|\\approx|\$| )'` 命中仅 L298（其余命中均为章首「禁裸 C」声明文本与 9.3 带翻译注的 recap 行）。10.2 自身 L21 声明「禁裸 C」+「n_sbx = 沙箱并发数（4.4 的 C 译此）」；§3 L120 与总结 L325 均已用 n_sbx，唯 §7 表残留。
- **判定**：S3（沿 P10-F4 原severity「声明/用法张力」；章首声明已给翻译键，无数值影响，非双语义硬冲突——C 在此 recap 4.4 式 (5) 源符号，与 C_cap 容量语义读者可辨）。**不升级 S2**：原 finding 即 S3，残留同类。
- **建议修正（W6 sweep 一行）**：`$C\ll 256$` → `$n_{\mathrm{sbx}}\ll 256$`。
- **流程教训**：符号修复的验证 grep 须覆盖 `$C\ll`/`$C=`/`$C$` 全形态（本轮已用宽模式复核全 cluster）。

### 已知 deferred 复核（非新 finding，确认仍在案、留 W6）

| # | 项 | 状态复核 |
| --- | --- | --- |
| N-2 | 10.1「N 专归参数量，本章不占用」vs「HPA 1↔N」特性标签 6 处（L19/110/213/221/235/239） | 仍在；cosmetic，标签非数学符号用法；W6 N-as-count sweep |
| D-2 | 8.3 §6 L220 开场句反比律 0.8→0.4 误 2.5×（证明体 L228/总结 L304 正确） | 仍在（W4 章）；10.2 L242 已正确 2.0×；W6 跨波 errata |
| — | 8.3 L175 `$\sum q=180$` 裸 Σq（W4 源章记法；10.2 已译 Σq_quota） | 本轮新观察，pre-existing W4，同 D-2 类留 W6 |
| — | C_cap 跨章双语义（7.1 在线 request 容量 vs 2.2/8.2/8.3/10.2 集群总容量，各章章首声明） | 仍在；W6 统一消歧 |
| — | 1.4 L174「research pass」/3.2 方法论提及（process-leak 类，W1/W3 章） | 仍在；W6 backlog 在案；**W5 六章 0 命中** |
| — | 「cluster spec §4.3」章首内部 spec 指针（24+ 章先例约定） | book-wide 约定，W6 sweep 候选 |
| — | kata guest assets 4.4.0 tarball 未核（refs 注册 @main HEAD，章未引） | 条件债在案，W6 |
| — | site/tests 4 pre-existing 失败；根 README 总章数 203/49 合流 | W6 在案 |

---

## 2. Verification log（强制）

### 2.1 数值脊柱独立 Python 重算（185 断言全 PASS）

脚本 `/tmp/cluster-w5-final/verify.py`（`python3 -I`），输入取章文声明值，不读 writer/re-review log。初判 1 FAIL 为评测侧浮点容差（100×0.007=0.7000000000000001），修容差后 185/185。

| 章 | 重算项 | 独立值 | 结论 |
| --- | --- | --- | --- |
| 9.1 | 边界 224/24 | 9.33× | PASS |
| 9.1 | 式 (2) η 网格（Δt 15161/2137/778 × 10k/50k/100k） | 15.16/75.81/151.61、2.14/10.69/21.37、0.78/3.89/7.78%；tight-loop 1e9/15400≈64.9k | PASS |
| 9.1 | 双表内比值（禁跨混） | CSV 19.7×；blog 64.4/9.9/4.3× | PASS |
| 9.1 | 式 (3) Sentry | 19602882.56 B = 19.6 MB = 18.6948 MiB；runc 3.9026 MiB；workload 1.53/1.43/1.16/1.06 | PASS |
| 9.1 | 式 (4) 密度 128/32 MiB | 2981/2956(−0.84%)/2680(−10.10%)；32: 10952/7756(−29.18%) | PASS |
| 9.1 | 命题 3 精确式 (m_ov−m_runc)/(m_w+m_ov) | 10.08%/29.18%；近似忽略 m_runc 12.74%/36.88% 高估恒正；floor−exact 0.0136/0.0030pp<0.02；圆整 3.9/18.7 → 10953/7755（差 1）、128 行不变 | PASS |
| 9.1 | FC 启动加减/shim/overhead | 1025/55/180/7/148 | PASS |
| 9.2 | Little 命题 1 | 8×0.125=1；45×46=2070；368× | PASS |
| 9.2 | burst/warm-cold | 97.30% 剩 100；300/s；456.5/543.5×（跨环境注在案） | PASS |
| 9.2 | watch-lag 式 (2) | 6.67；26.67<45；168.75；20 | PASS |
| 9.2 | break-even 命题 2 | c_idle 1.389e-6；6.389e-5；margin 1.565×；50/h；78.26/h 连续；45/s 净 5.85；18/h −0.0032；e^−0.23≈0.79；FC 杠杆 1.736e-7/368× | PASS |
| 9.2 | 恢复式 (3)/密度式 (5) | 825/7=117.9×；9.5→86.8×；32768×20µs=655.36ms；fork 82.5/0.7；24/240、48/480；3.2s；Vera 2958；overhead 3.9%/14.6% non-binding；etcd 37MB；write-behind 43.5%≈−44%；llm-d 15.4× | PASS |
| 9.3 | reward 吞吐/命题 1 | 48.83/12.21/6.1/512；T_reward 10.67/9.14/1.00/0.25；6 瓶颈 7 非；难题 24.4/128 | PASS |
| 9.3 | 启动摊薄（t_boot=46=(42+50)/2） | lite 0.05/16.7%；冷 92s→113.2s(81.5%)；warm 0.184→21.4s(2.0%)；lite 21.3(1.4%)；5.3×；460× | PASS |
| 10.1 | R 六环/串联/T_wire | 295；2.95%；2R/77.5≈7.6；min(290,70)=70→29.3s；2048/290≈7；hop 1.75/2.75/6.50→E11.0/UB14.0 | PASS |
| 10.2 | 守恒/gang/成本 | 144/128/192；60→损4、100→损4、64→0；T 1,961,288(0.41%)/R 1,760,256(1.36%)/S 2,616,384(0.46%)（S 含 3CPU×4000） | PASS |
| 10.2 | 反比律/break-even/SLO | 0.8/0.4=2.0、1.0/0.4=2.5；u_eff 1.5485；0.7742×192/176=0.8446；306+194=500；1.2%；prefill300→144；epp10→186；超卖 4(2.27%)/32 | PASS |
| 10.2 | 练习 4/weight sync | 980GB；MTBF 2.5625e6；T*≈1240；0.79GB/s；W=0.98≪1240；14/25=0.56 | PASS |
| 10.3 | U(k)/加权/规模律 | 48/72/80 损 40/10/0%；4.30/3.25/2.65；扰动 4.40/3.05/2.55 不翻；⌈100/85⌉=2；128→1.28e6(14.8d)/16384→1e4(2.8h) | PASS |

### 2.2 recap 链逐源忠实（grep 源章原行，只代入不重推）

| recap 项 | 源章原行核对 | 结论 |
| --- | --- | --- |
| 9.3 RLVR | training 9.5 §1 L12 式 (1) verify pass→1、L17 代码题沙箱全过为 1、L39 ProcessPoolExecutor 4 worker/30s | 忠实 ✓ |
| 9.3/10.2 并发账 | 4.4 L34 章脊 Θ2e5/T̄4096/B512、L154-160 式 (5) C=λ_code·t_exec=6.1/闸 256/512/24.4/128/16.7%、L172 min 三级 | 忠实（9.3 译 n_sbx 带口径注；10.2 §7 残留见 F-1）✓ |
| 10.1 R 六环 | 3.4 L15 章脊 16384/2048/MTBF1e4/T*77.5、L167 JobSet 2048@290≈7s、L171 R=295、L176 2.95%、L27 XID 154、L105 熔断 5min50%、L103 poll 15s | 忠实，映射组件不重推 ✓ |
| 10.1/10.2 弹性 | 5.2 L81-82 polling30/cooldown300、§4 KEDA 0↔1/HPA 1↔N；3.2 L65 membership 全停、L171/181/194 resize 决策 60s | 忠实 ✓ |
| 10.2 成本/容量 | 8.3 L141 c_TCO 13564.5、L148 u_eff 1.5485、L151 2604384=2.60M+舍入注、L48 break-even 0.7742/0.8446、L175 q_quota 100/80/180>176/超卖 4(2.27%)/0.41%/2.97%、L186 W_q16h/q0.2s、L91 统计复用 160 | 忠实代入 ✓ |
| 10.2/10.3 规模律 | 8.2 L45 M_1=1.64e8、L389 128 卡 1.282e6≈14.8 天（同 fleet 缩放见证，禁跨 fleet 注在案） | 忠实 ✓ |
| 10.2 checkpoint/weight sync | training 7.4 L142 式 (4) T*=√(2δMTBF)；training 8.5 L84 式 (2) t_sync≥2N_a/B；4.3 L15 threshold 8 | 忠实 ✓ |
| 10.2 SLO 份额 | inference 9.1 L16 TTFT 0.5s/q 0.2s/计算+传输合并 0.3s（10.2 括注已改合并份额口径） | 忠实 ✓ |
| 9.2 冷启动/恢复 | 5.2 L210/216 llm-d 277.4→18.0=15.4× + download129.8/init72.4 | 忠实 ✓ |
| 10.1/10.2 前九 Part 接口 | 1.1 allocatable、2.1/2.2 gang/quota、3.1/3.3、4.1/4.2（22.79→14.10）、5.1/5.3、6.1（t_epp2/t_hop1/header 一致）、7.1/7.2、8.1/8.2、9.2/9.3 | 纯文字指针 + 代入，无重推 ✓ |

**越界检查**：无 Young-Daly/M/M/1/Kingman/resharding/ring 下界/Dynamo 成本模型重推；无 veRL 模块走读；无硬件机制展开（MIG/XID/NVLink 纯指针 gpu）；无 RL/serving 算法展开；10.1 命题 1 与 4.4 §6 同构已显式声明不同对象。**全合规**。

### 2.3 符号统一（grep 宽模式）

- u_GPU/n_GPU/n_node：六章章首声明齐全；裸 `$u$` 仅出现于「禁裸 u」声明文本，无实际占用。
- t_boot/m_overhead 章首局部：9.1 L22 / 9.2 L21（含 42-50s vs 125ms 两层口径注）/ 9.3 L18 ✓。
- λ 到达率：9.2/10.1/10.3 章首声明排队语义、不重推 M/M/1 ✓。
- C_cap 禁裸 C：10.1/10.2/10.3 声明在案；**唯一残留 10.2 L298（F-1）**；9.3 recap 行带翻译注合规。
- n_comp（10.1 组件数 vs N 参数量）：命题 1/练习 3/声明三处 n_comp ✓；「HPA 1↔N」标签张力 = N-2 deferred。
- n_sbx（9.3/10.2）：9.3 全章 + 10.2 §3/总结 ✓（§7 残留 F-1）。
- q_quota 禁裸 q：10.2 L244 q_quota,A/B/Σq_quota ✓；q=0.2s 保留 TTFT 语义 ✓；裸 q_A/q_B/Σq 在 W5 章 0（8.3 源章 Σq 留 W6）。
- α 非 inference 接受率注：10.3 L48 ✓；β 仅 α-β 模型名（D-4 观察合规）。

### 2.4 refs 0 缺口（独立交叉核全 35 章）

`refs_check.py`：groups=**10**、entries=**107**；等级单值（bad/mixed 0）；escaped `\|` 行 **0**；chapters=**35**。
- forward：章内 `key:` slug 未注册 **0**；注册条目被引列表缺章 **0**。
- reverse：3 gap = W2 已接受 inline 形式（bytecheckpoint/8.2 以「[Wan et al., 2024] arXiv:2407.20143」行内引、areal/4.2 与 areal-2-report/4.3 纯文本引），逐条 grep 源章确认引用实质在案。**实质缺口 0**。
- 新锚：`aws-snapstart-docs` [C] 官方规格披露·被引 9.2 ✓；`e2b-vera-blog` [C] 开放技术博客·企业披露口径·被引 9.2 ✓。
- D-1 回写核：registry L190 agent-sandbox-docs 已 kops 1.35.6（L96/L168/L173）vs cold GKE 1.36.2（L100-102）分列 + 跨环境注 ✓。
- F-3 纪律核：firecracker-repo 条目「restore 延迟数字官方披露…定性…无数字」✓；firecracker-paper 8 作者含 Florescu（USENIX meta 漏、PDF 为准）✓。
- glossary：236 行含表头 → **235 术语** ✓。

### 2.5 图 injected + caption 口径

- registry：p09 FIGURES 17 / p10 16 = **33**。
- build:content 冒烟：cluster **35 章 / 10 Part / 107 refs**；回归 models 51/training 39/inference 37/gpu 41 ✓；断言 `{chapters:35, parts:10, refsMin:50}`（build-content.mjs L130）构建强制过 ✓。
- injected：generated 章 `class="fig fig-sig"` 计数 **5/7/5/7/5/4 = 33**，与 registry 逐章匹配，**无 orphan** ✓。
- fig-check：cluster-p09 17 张 + cluster-p10 16 张渲染截图全过（site/qa/ gitignored，review 无 tracked 残留）。
- **3 redraw 目检**（Read PNG）：p10 fig-1 interfaceLoop 三接口标注移节点上方、竖直连接器起节点底不压字 ✓；fig-8 rlCluster「reward 请求」标签右对齐空带、train→SandboxFusion 斜边不穿字 ✓；fig-10 costBudget S 行 **2,616,384**（+3CPU×4000）、T/R 行含 CPU、占比 0.41/1.36/0.46%、反比律 2.0×（1.0→0.4 才 2.5×）、break-even 0.8446/0.7742、Σq_quota 记法 ✓。
- caption fix 后口径逐处核：warm 92ms kops 1.35.6 / cold 42-50s GKE 1.36.2 跨环境量级示意（p09 两 regime 图 + registry）；FC 三口径禁换算（150/s vs 5/core/s）；gVisor 双表禁跨混；restore 四层禁裸归因 FC；命题 3 精确式 + 高估 12.74/36.88 + 舍入注；t_boot46/113.2/81.5%/21.4/5.3×；break-even 1.565/78.26/5.85/50/h；10.1 min(290,70)→29.3 + T_wire 11/14；10.2 306/194 + 2.0× + 2616384；10.3 U(k) k32 损 40% + 4.30/3.25/2.65 ✓。

### 2.6 机械面 + process-leak + 防御性边界

- lint：`scripts/lint-chapter.sh` ×6 **LINT OK**（exit 0）。
- display 反转义九形（`\, \! \; \: \{ \} \| \% \#`）×6 **0**。
- process-leak/internal-ID（W[0-9]/T[1-8]/task-N/evaluator/writer/subagent/SDD/adversarial/builder-check/⟨verify⟩/D-S/research pass/ledger）：**W5 六章 0**；全 cluster 仅 1.4 L174「research pass」（W1 pre-existing，W6 backlog 在案）+ 1.4 L178「T4」为 GPU 型号假阳。
- 禁词「其实」：全 cluster **0**。
- CJK 独立计数（去码_fence+去公式）：9.1=6292≥5500【重】/ 9.2=5838 / 9.3=4833 / 10.1=4145 / 10.2=4295 / 10.3=3342≥2500，全达阈。
- 练习四档：9.x/10.1 [10][20][30][40]、10.2/10.3 [10][20][30][30] 非递减；每计算题校验锚；≥1 题证正文命题（六章全）；总结表回指列全带 ✓。
- **P9 防御性**：三章章首防御性教学边界声明在案；攻击词扫描（攻击步骤/逃逸步骤/exploit 代码/payload/绕过步骤/攻击 syscall 序列）仅命中防御声明本身与官方边界构成引文（gVisor 双内核「simultaneously exploit…do not share any code」明标防御性引用、jailer second line、FC multiple-resume insecure）；seccomp/PSA/RuntimeClass/NetworkPolicy 配置全白名单限制式 + 「教学用，非生产配置」；图 P9 无攻击/逃逸示意 ✓。

### 2.7 三口径/双表/四层分离

- FC paper（v0.20.0 <5MB/125ms/150/s）vs homepage（<5MiB 营销）vs SPECIFICATION（CI-enforced ≤5MiB/≤125ms/8CPU ms/>95%）vs §5.2 实测 ~3MB vs design.md 5/core/s：9.1 §5 表 + 禁换算注 + 坑注 ✓；9.3 §6 recap 带三口径必注 ✓；refs 三条目分列 ✓；图 caption ✓。
- gVisor perf CSV（n1-standard-4/Debian9/4.19 ptrace 时代 1939/38219/763）vs systrap blog（n2-standard-4/debian-11 239/15400/2376/1017）：双表分引 + 禁跨表混算 + 坑注 ✓；refs gvisor-docs 双通道 caveat ✓。
- restore 四层：FC 本体定性无数字 / SnapStart sub-second optimal 含 Lambda 层 / Vera 50ms warm sequential 低负载 / agent-sandbox 92ms kops 认领绑定：9.2 §4 四层表 + 坑注禁裸归因 ✓；9.3/10.2 recap 带条件 ✓；refs firecracker-repo F-3 ✓。
- warm kops / cold GKE 跨环境注：9.2 六处 + 9.3 四处 + 10.2 L120（N-1 已清）+ registry L190 + 图 caption ✓；比值 456-543× 仅量级示意 ✓。

### 2.8 README + 断言 + 工作树

- 根 README L15 cluster 行「35 章 live」+ L38「cluster W1–W5 上线（35 章）」✓（203/49 合流留 W6 在案）。
- cluster/README P9/P10 六章「已关闭」+ W5 审查记录行 ✓。
- 断言 {35,10,50} 构建强制 ✓（§2.5）。
- git status：仅 4 个 models/10-audio-speech pre-existing 修改（other-session，不 commit）；site/qa、site/src/generated、site/dist 均 gitignored → 终审运行 build:content/fig-check **零 tracked 残留** ✓。

---

## 3. 审查档案闭环复核

T5（S1=0/S2=2/S3=4，209 断言）+ P9 review（S2×3）+ P10 review（S1-rubric×1/S2×2/S3×4）→ fix round 1（fb09ba4/18db62f/35086ac）→ scoped re-review 18/18 ADDRESSED → T7 图 33 + QUALITY 3 redraw（54d13be）→ T6 closeout（687be54）。本轮独立复核 8 条 S2/S1-rubric 必修项当前文本全在案（warm kops 归因 / t_boot46 全链 / namespaces handle 限定 / 命题 3 精确式 / 其实删 / q_quota / PSS key swap / 反比律 2.0×），**S2 loop 真关闭**；re-review 唯一盲点 = F-1（S3 级，不阻断）。QUALITY 3 redraw 本轮目检闭合。

## 4. W6 sweep ledger 交接（S3 deferred + 已知 backlog）

1. **F-1（本轮新增）**：10.2 L298 `$C\ll 256$` → `$n_{\mathrm{sbx}}\ll 256$`（一行；符号修复验证 grep 须宽模式）。
2. N-2：10.1 N 声明 vs HPA 1↔N 标签（N-as-count 全书 sweep）。
3. D-2：8.3 §6 L220 开场句 2.5× → 对齐证明体（跨波 errata）；附带 8.3 L175 Σq → Σq_quota 记法统一。
4. C_cap 跨章双语义消歧（spec §4.3 补行或翻译注）。
5. 1.4/3.2 research 方法论提及清（process-leak 类）；「cluster spec §4.3」内部指针 book-wide 处置。
6. W0 活指针收窄（gpu 10.1 L13/10.2 L134,150/9.3 L13,204/11.2 L21 + inference 5.3 L405）；W3 FR-1 6.2 L214 enum；W4 S3 8.2 Wan 书目 bullet / tidalSwitch 裸 u / 8.2 MC large-n 段。
7. kata guest assets 4.4.0 tarball 条件核；site/tests 4 pre-existing；根 README/og.png/manifest 五维合流 203 章/49 Part；断言锁死 {35,10} book-complete。

## 5. 判定

**S1=0 / S2=0 / S3=1 新增残留（deferred）+ 已知 deferred 在案。数值脊柱 185/185 独立闭合；recap 全忠实无越界；refs 0 缺口；33 图 injected 无 orphan + QUALITY 闭环；机械面/防御性/口径分离全过；README/断言闭合。**

**Ready to merge: Yes。** W5 放行 W6；F-1 与 §4 ledger 交 W6 sweep。