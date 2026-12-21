# gpu 6.3 W-F1 static learning-path ledger

- Task BASE: `99d02699ed526a65ae95ed199452a116150b638d`.
- Fixed conservation baseline: `7aadeb7a0d811a236cf440fa2574dd157828721a`.
- Scope: only `gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md`, the five `gpu-p06.mjs` figure registrations (none carried a `presentation` field at the fixed base; this pilot adds the classification), `site/tests/wf-gpu-pilot.test.mjs`, and this ledger. No interaction, no other chapter, no global CSS, no book-wide rollout. This static commit exposed no factual error and opened no errata; the later Task 4 overlap-scope factual errata is recorded separately in `docs/reviews/w-f/gpu-06-03-errata-overlap-scope.md`.

## Figure map

| Figure | Anchor | Presentation | Disposition / role |
| --- | --- | --- | --- |
| `faTileBudget` | `afterHeading /^## 3\. /` | `hero` | First physical tile/accumulator figure. Sits after §2 online-softmax definitions and before display (4). Task 2 upgrades this registration in place. |
| `fa2Mainloop` | `replacesBlock:0` | `support` | Replaces the bare FA2 mainloop fence in §4; mechanism support, static first. |
| `fa3Pingpong` | `afterHeading /^## 5\. /` | `hero` | FA3 TC/SFU phase overlap; Task 3 upgrades this registration in place. |
| `faTraffic` | `afterHeading /^## 6\. /` | `support` | Exact HBM traffic and ideal-sharing contrast; static support. |
| `fa4Asym` | `afterHeading /^## 7\. /` | `reference` | FA4 asymmetric-scaling and three countermeasures; folded reference figure. |

Automatic figures: **0**. `source-only` entries: **0**. Duplicate same-anchor registrations: **0**. No marker/source-only insertion; no `<!-- fig:` marker exists in the chapter.

## Claim ledger

| Claim | Content | old → new | Source | Figure / workload / default | Caveats | Check |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | IO 定理与 GPU 预算的 14.2× 接缝；开场先说两种资源上限不同 | 1:1 → 1:1（前置一句解释） | 原式与数值、H100 基准 | 静态 prose；首张图在 §3 | fa-14x-workload-scope | 14.2×、7.1×、255 regs 均在原文数值 multiset 内；无 S/P/O |
| C2 | H100 硬件库存、FA2/FA3 配置、符号翻译、回顾范围、版本锚 | 1:2–1:6 → 1:2–1:6 | 原 prose、repo 版本锚 | `faTileBudget` 的预算来源；全部折叠为查证/深读 | fa-hardware-inventory; fa-config-baseline; fa-symbol-translation; fa-review-scope; fa-source-version | 五块原位 wrap-in-place；内容逐字保留 |
| C3 | online softmax 式 (1)(2) 与精确等价 | 2:1–2:4 → 2:1–2:5 | models 4.1 §5.2 [A] | §2 定义先于首张物理图 | fa-online-softmax-exact | display (1)(2) 原文/编号/顺序不变；符号单元未拆 |
| C4 | IO 定理式 (3)、翻译注、策略回顾 | 2:5–2:8 → 2:6–2:10 | models 4.1 §5.4、inference 3.1 | 静态 prose/display | fa-theorem-translation | display (3) 原文；d→d_head、M→M_SRAM 翻译保留 |
| C5 | §3 物理对象：Q/K/V shared 三份、O/S/P 寄存器累加器；式 (4)(5) shared 预算 | 3:1–3:5 → 3:1–3:9（新增 3:1 物理对象 prose） | 原式 (4)(5)、`kernel_traits.h` 锚 | `faTileBudget` / hero / 默认 128×64 | fa-kv-separate; fa-svt-view; fa-fa3-smem-limit | 物理对象先于 display (4)；display+符号单元不拆 |
| C6 | 式 (6)(7) register 预算、R_aux=28、命题 1、occupancy、坑 | 3:6–3:13 → 3:10–3:19 | 原式 (6)(7)、3.4 式 (1) | `faTileBudget` 默认 252/255 余 3 | fa-raux; fa-prop1-assumptions; fa-eight-warp-comparison; fa-occupancy-example | 252 = 192+32+28 与 364/348 数值多重集保留 |
| C7 | FA3 寄存器再分配与 MLA 输出预算预告 | 3:14–3:15 → 3:21–3:23 | 原 `setmaxnreg`、FlashMLA 锚 | 静态 prose；无新图 | fa-fa3-register-budget; fa-mla-output-budget | 24/240、64512、32768 regs 保留 |
| C8 | FA2 逐行讲解：grid/causal/shared/逆序五段/softmax/exp2 | 4:0–4:11 → 4:0–4:11 | repo b038b4974f26 [A] | `fa2Mainloop` / support / replacesBlock 0 | fa-fa2-code-anchors; fa-fa2-nonmatmul | fence 0 原文；两段代码锚与 file:line 保留 |
| C9 | FA3 逐行讲解：角色/pipeline/IntraWG/pingpong/SFU-TC/FP8/scheduler | 5:0–5:10 → 5:0–5:14 | repo [A]、PTX [C] | `fa3Pingpong` / hero / §5 | fa-pipeline-type; fa-intrawg-vs-scheduler; fa-sfu-tc-teaching; fa-fp8-rs; fa-fa3-code-anchors | fence 1/2 原文；66.7% 与 74.8% 口径保留 |
| C10 | 命题 2 精确流量、σ 两机制、split-KV η、定理核对、坑 | 6:0–6:10 → 6:0–6:16 | 原式 (8)、inference 3.1、4.3 | `faTraffic` / support / §6 | fa-traffic-no-l2; fa-prop2-conditions; fa-sigma-ideal-sharing; fa-naive-storage-form; fa-packgqa-prefill; fa-split-kv-eta; fa-l2-measured-pointer | display (8) 与表原文；σ=g 理想化保留 |
| C11 | FA4 非对称缩放、两条对策、CuTeDSL 代码侧、三代 overlap | 7:0–7:4 → 7:0–7:6 | [Zadouri et al., 2026] [A]、repo [A] | `fa4Asym` / reference / §7 | fa-b200-parity; fa-fa4-exp-estimate; fa-fa4-cute-source; fa-tmem-hardware | 2.274×、113.7%、8/4 FFMA 估算保留 |
| C12 | §8 边界、去处表、跨章衔接 | 8:0–8:3 → 8:0–8:3 | 原跨章指针 | 静态 prose/table | fa-boundary-scope | 表与三条衔接逐字保留 |
| C13 | 总结、练习、参考；仅总结索引表折叠 | 总结:0–2 → 总结:0–2；练习/参考 keep | 原公式索引、答案与参考 | 原生 details / collapsed | fa-summary-index; fa-exercise-setups; fa-references-preserved | 练习与参考展开；总结表块保持 总结:2 |

## Caveat inventory

The machine-readable inventory below is complete for all correctness premises, short `坑/提点`, assumptions, idealizations, limitations, workload/accounting boundaries, source-version scopes, the summary disclosure, and exercise setups. Every `correctness-premise` has exactly one visible source `premise` comment; audit entries do not require premise markers.

| ID | Classification | Inventory text (old/new, visibility, claim, meaning) |
| --- | --- | --- |
| `fa-14x-workload-scope` | correctness-premise | old=1:1; new=1:0; visible; claim=C1. 14.2× 比较只对「单头、非 causal」的 KV 流量设定成立；causal/GQA/multi-head 修正见 §6，不能把这个常数外推到别的 workload。 |
| `fa-online-softmax-exact` | correctness-premise | old=2:4; new=2:5; visible; claim=C3. 式 (1)(2) 是精确恒等而非近似：换基准因子 ≤1，归纳证明在 models 4.1 §5.2，本章不复述。 |
| `fa-theorem-translation` | correctness-premise | old=2:7; new=2:9; visible; claim=C4. d→d_head、M→M_SRAM=S_sh/bytes；定理假设 tile 仅受 SRAM 限制且循环序 KV outer，GPU 实现两条都改。 |
| `fa-kv-separate` | correctness-premise | old=3:1; new=3:3; visible; claim=C5. K/V 是两份独立 shared tile（式 (4) 系数 2）；multi-stage 再乘 n_stage。 |
| `fa-svt-view` | correctness-premise | old=3:2; new=3:5; visible; claim=C5. sVt 是同一 shared 的 layout 视图，不复制第二份 V；epilogue O 复用 Q 缓冲，预算不加项。 |
| `fa-fa3-smem-limit` | correctness-premise | old=3:5; new=3:9; visible; claim=C5. FA3 multi-stage 160 KB 落在 227 KB 内只剩 1 block/SM；L35 的 128×192 触顶前提是 MmaPV_is_RS。 |
| `fa-raux` | correctness-premise | old=3:7; new=3:12; visible; claim=C6. R_aux=28 是教学假设（row_max/row_sum 8 + 其余约 20）；acc 每 fp32 1 reg、P 每 2 元素 1 reg、n_th=128；252/255 只剩 3。 |
| `fa-prop1-assumptions` | correctness-premise | old=3:8; new=3:14; visible; claim=C6. 命题 1 的前提：单缓冲、累加器驻寄存器、occupancy 层约束、T_M 须为 MMA atom 铺砌整数倍。 |
| `fa-fa3-register-budget` | correctness-premise | old=3:14; new=3:21; visible; claim=C7. FA3 两 MMA WG 各 64 行；acc_o 64 + acc_s 64 + P 32 = 160；Load 24 / Mma 240，128×24+256×240=64512≤65536，1 block/SM。 |
| `fa-mla-output-budget` | correctness-premise | old=3:15; new=3:23; visible; claim=C7. MLA decode 输出 64×512 fp32=32768 regs=R_file/2；两份输出放不下，故单输出 seesaw。 |
| `fa-pipeline-type` | correctness-premise | old=5:3; new=5:4; visible; claim=C9. 讲解配置用 cutlass::PipelineTmaAsync 系，不是 Blackwell UMMA 的 PipelineTmaUmmaAsync；K/V 各一条 pipeline，EVICT_LAST 是 L2 提示。 |
| `fa-intrawg-vs-scheduler` | correctness-premise | old=5:7; new=5:9; visible; claim=C9. IntraWGOverlap 是 bool 模板参数（L33，tile_size 派生）；UseSchedulerBarrier 是 L352-355 门控式；调度只改执行顺序，不改式 (1)(2) 的数学。 |
| `fa-sfu-tc-teaching` | correctness-premise | old=5:8; new=5:11; visible; claim=C9. 每 KV tile exp2 16384、SFU 16/cycle、1.83 GHz → 559.6 ns；S+PV TC 1119 ns；CUDA core 的 rescale/max/sum/P 转换按低阶略去是教学设定；66.7% 是串行天花板，74.8% 是报告值对照。 |
| `fa-fp8-rs` | correctness-premise | old=5:9; new=5:13; visible; claim=C9. FP8 wgmma B 只支持 K-major，V 需 Transpose_V；MmaPV must be RS if FP8（static_assert）；Q 走 shared 因寄存器带宽。 |
| `fa-traffic-no-l2` | correctness-premise | old=6:1; new=6:2; visible; claim=C10. 式 (8) 是无可复用 L2 的上界设定（按 4.3 式 (3)）；L2 跨 CTA 复用把实际 KV 流量压到式 (8) 之下，实测修正归 11.2。 |
| `fa-prop2-conditions` | correctness-premise | old=6:2; new=6:4; visible; claim=C10. 命题 2 前提：causal、T 被 tile 整除、σ∈[1,g]；非整除边界与 σ 成立条件留作练习 3。 |
| `fa-sigma-ideal-sharing` | correctness-premise | old=6:5; new=6:8; visible; claim=C10. σ=g=4 是完美共享的理想化上界（教学假设），σ=1 是无共享下界，实测落在两者之间；prefill 的 σ 介于 1 与 g。 |
| `fa-naive-storage-form` | correctness-premise | old=6:6; new=6:10; visible; claim=C10. naive 对照按展开形 H_q=32 计；按 KV 存储形 H_kv=8 则 QKV/O 83.89 MB、naive 2231.37 MB、省 6.48×，结论稳健。 |
| `fa-packgqa-prefill` | correctness-premise | old=6:7; new=6:12; visible; claim=C10. PackGQA causal prefill 把 token 粒度变细，KV 重读次数近似守恒（练习 3(d)：4160/4224=0.985），收益主要在 decode 侧。 |
| `fa-split-kv-eta` | correctness-premise | old=6:8; new=6:14; visible; claim=C10. split-KV η 用 inference 3.1 的 decode 设定但 T 取本章 4096；η 反比 T，2.76% 对满窗口 0.086% 大 32 倍；reduction kernel 归 6.4。 |
| `fa-b200-parity` | correctness-premise | old=7:1; new=7:2; visible; claim=C11. 2.274× 是芯片级峰值比，混入 SM 数与时钟差异；B200 SM 数未披露，乘到每 SM 比值上隐含 SM parity 假设；论文每 SM doubles 约 2×、比值约 100%，两种设定结论相同。 |
| `fa-fa4-exp-estimate` | correctness-premise | old=7:2; new=7:4; visible; claim=C11. 软件 exp 是量级估算：FP32 128 results/cycle 对 SFU 16，8 FFMA=0.0625 cycle 与 SFU 持平，4 FFMA=0.03125 才更便宜；多项式次数/精度以论文为准。 |
| `fa-hardware-inventory` | audit | old=1:2; new=1:2; collapsed; claim=C2. H100 SXM 库存（132 SM、3352 GB/s、989.5 TFLOPS、228/227 KB shared、65536 regs）与 running example 是审计基准，保留在查证层。 |
| `fa-config-baseline` | audit | old=1:3; new=1:3; collapsed; claim=C2. FA2 hdim128 128×64×4 warps、FA3 128×128×n_stage=2×2 MMA+1 load、两处芯片级峰值比、KB=1024B/GB/s=1e9 是配置与换算基准。 |
| `fa-symbol-translation` | audit | old=1:4; new=1:4; collapsed; claim=C2. T_M/T_N 非序列长 T、B_r/B_c 翻译、M_SRAM 非消息字节 M、S 段数 vs n_stage 等符号约定。 |
| `fa-review-scope` | audit | old=1:5; new=1:5; collapsed; claim=C2. online softmax/IO 定理/split-KV/cascade/FA2/FA3 策略只回顾不重推；本章增量清单。 |
| `fa-source-version` | audit | old=1:6; new=1:6; collapsed; claim=C2. repo commit b038b4974f26（2026-11-23），file:line 按 2026-11-25 fresh tarball 核实；FA2/FA3/FA4 目录范围与逐行讲解边界。 |
| `fa-eight-warp-comparison` | audit | old=3:11; new=3:17; visible; claim=C6. 8-warp 128×128/128×64 寄存器可行（约 188 regs）但实测慢 28%；L269 文字「256 x 64」与实际注掉行不符；预算排除与性能注掉是两件事。 |
| `fa-occupancy-example` | audit | old=3:12; new=3:18; visible; claim=C6. 252 regs 按 warp 256 粒度取整 → 8192/block×4=32768，2 blocks/SM；shared 3；O=0.125；低 occupancy 靠 cp.async+ILP。 |
| `fa-fa2-code-anchors` | audit | old=4:1–4:10; new=4:1–4:10; visible; claim=C8. FA2 grid/causal/shared/逆序/五段/softmax/exp2 的 file:line 与三段 fence 原文全部保留。 |
| `fa-fa2-nonmatmul` | audit | old=4:10; new=4:10; visible; claim=C8. 跨线程 sum 延后、终除变倒数乘、每迭代省 2 条 shfl×行数是机制性读数，保留原推导。 |
| `fa-fa3-code-anchors` | audit | old=5:1–5:10; new=5:1–5:14; visible; claim=C9. FA3 角色/pipeline/IntraWG/pingpong/FP8/scheduler 的 file:line 与两段 fence 原文全部保留。 |
| `fa-fa4-cute-source` | audit | old=7:3; new=7:5; visible; claim=C11. CuTeDSL、根 README L82 引句与 cute/README L3/L8/L20 同义表述、blackwell_helpers.py 与 sm90/100/120 文件锚全部保留。 |
| `fa-tmem-hardware` | audit | old=7:2; new=7:4; visible; claim=C11. tcgen05 TMEM 512×128×32-bit=256 KB/CTA 是 1.3 已介绍的硬件事实，属审计值。 |
| `fa-l2-measured-pointer` | audit | old=6:9; new=6:15; visible; claim=C10. 实测 L2 修正归 11.2；本章只给无 L2 上界与方向性结论。 |
| `fa-boundary-scope` | audit | old=8:1–8:3; new=8:1–8:3; visible; claim=C12. 反向 kernel/dropout/softcap 不在 scope；去处表与跨章衔接保留。 |
| `fa-summary-index` | audit | old=总结:2; new=总结:2; collapsed; claim=C13. 总结后的长论断与公式索引是唯一折叠的总结表；总结 prose、练习和参考保持展开。 |
| `fa-exercise-setups` | audit | old=练习:1; new=练习:1; visible; claim=C13. 练习 1–4 的计算/证明/代码设定、预测步骤、答案校验和源码日期全部保留且展开。 |
| `fa-references-preserved` | audit | old=参考:1; new=参考:1; visible; claim=C13. 11 条参考的引文、arXiv/repo/commit/tag、证据等级与跨维度指引全部保留。 |

## Rulings and explanatory additions

- Opening: a single framing sentence prepended to old `1:1` states that IO theory and the GPU implementation compare different resource limits; the repeated thesis sentence and stray space were removed. A `<!-- premise:fa-14x-workload-scope -->` marker sits before the §1 heading, so the opening 14.2× comparison carries one visible `data-caveat-id` for its 单头、非 causal workload scope without shifting the folded §1 blocks. It introduces no new inline math and no new numeric token; every number it uses (`4096`, `128`, `255`, `7.1`, `14.2`) already exists in the baseline.
- §1 folding is in place: `1:2–1:6` become `查证/深读` blockquotes at the same ordinals (`wrap-in-place`, collapsed). Keeping them in place avoids a cross-section move and keeps the opening conflict first. The audit labels are the only explicit disclosure labels; no correctness premise is folded.
- §3 physical objects: the new prose block (`3:1`) is trimmed to the O/S/P register accumulators and their physical location, avoiding the Q/K/V false start that duplicated the next conserved paragraph. The following conserved paragraph keeps the three-tile residency list and now begins `单缓冲设定下`. The new symbols use the chapter-consistent `$...$` delimiters, so the exact new inline tokens are registered in `explanatoryMath` (`$acc_s$` twice plus seven distinct tokens). The first registered figure remains `afterHeading §3`, i.e. after §2 and before display (4).
- Premise markers are new prose blocks. They shift later block ordinals within the same section; every shifted old block is recorded as `move-within-section` with `defaultVisibility: visible`. No block moves across an H2/H3. The `fa-14x-workload-scope` marker sits in section 0 before the §1 heading, so it attaches to the visible H2 and does not shift the §1 block map.
- `duplicate-of` is not used. There are no deleted blocks: 36 `keep`, 42 `move-within-section`, 6 `wrap-in-place` (five §1 disclosures plus the summary table), 84 old blocks covered exactly once. Caveats: 22 `correctness-premise` + 17 `audit` = 39 entries.
- Summary table: native `<details class="learning-details" data-learning-details="查证">` preserves the table block. Two formatting dependencies are load-bearing and pinned by `site/tests/wf-gpu-pilot.test.mjs`: **no blank line** between the closing summary prose (`…供查阅。`) and `<details>` (otherwise the table's conserved ordinal changes), and **one blank line** between `<p>本章论断与公式索引</p>` and the `| 论断 | …` header (otherwise Markdown renders literal pipes inside the open raw details).
- No formula, code walkthrough, citation, exercise answer, cross-reference, or correctness premise was removed or reworded in substance. Displays (1)–(8), their numbering and relative order, and all three fences are byte-identical to the baseline.
- Figure dispositions are exactly the five fixed in the task brief; zero automatic figures, zero `source-only`, zero duplicate anchors.

## Machine-readable conservation ledger

```json
{
  "version": 1,
  "chapter": "gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md",
  "moves": [
    {"old": "0:0", "new": "0:0", "type": "keep"},
    {"old": "0:1", "new": "0:1", "type": "keep"},
    {"old": "1:0", "new": "1:0", "type": "keep"},
    {"old": "1:1", "new": "1:1", "type": "keep"},
    {"old": "1:2", "new": "1:2", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "1:3", "new": "1:3", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "1:4", "new": "1:4", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "1:5", "new": "1:5", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "1:6", "new": "1:6", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "2:0", "new": "2:0", "type": "keep"},
    {"old": "2:1", "new": "2:1", "type": "keep"},
    {"old": "2:2", "new": "2:2", "type": "keep"},
    {"old": "2:3", "new": "2:3", "type": "keep"},
    {"old": "2:4", "new": "2:5", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "2:5", "new": "2:6", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "2:6", "new": "2:7", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "2:7", "new": "2:9", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "2:8", "new": "2:10", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:0", "new": "3:0", "type": "keep"},
    {"old": "3:1", "new": "3:3", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:2", "new": "3:5", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:3", "new": "3:6", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:4", "new": "3:7", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:5", "new": "3:9", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:6", "new": "3:10", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:7", "new": "3:12", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:8", "new": "3:14", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:9", "new": "3:15", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:10", "new": "3:16", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:11", "new": "3:17", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:12", "new": "3:18", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:13", "new": "3:19", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:14", "new": "3:21", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "3:15", "new": "3:23", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "4:0", "new": "4:0", "type": "keep"},
    {"old": "4:1", "new": "4:1", "type": "keep"},
    {"old": "4:2", "new": "4:2", "type": "keep"},
    {"old": "4:3", "new": "4:3", "type": "keep"},
    {"old": "4:4", "new": "4:4", "type": "keep"},
    {"old": "4:5", "new": "4:5", "type": "keep"},
    {"old": "4:6", "new": "4:6", "type": "keep"},
    {"old": "4:7", "new": "4:7", "type": "keep"},
    {"old": "4:8", "new": "4:8", "type": "keep"},
    {"old": "4:9", "new": "4:9", "type": "keep"},
    {"old": "4:10", "new": "4:10", "type": "keep"},
    {"old": "4:11", "new": "4:11", "type": "keep"},
    {"old": "5:0", "new": "5:0", "type": "keep"},
    {"old": "5:1", "new": "5:1", "type": "keep"},
    {"old": "5:2", "new": "5:2", "type": "keep"},
    {"old": "5:3", "new": "5:4", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:4", "new": "5:5", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:5", "new": "5:6", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:6", "new": "5:7", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:7", "new": "5:9", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:8", "new": "5:11", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:9", "new": "5:13", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "5:10", "new": "5:14", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:0", "new": "6:0", "type": "keep"},
    {"old": "6:1", "new": "6:2", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:2", "new": "6:4", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:3", "new": "6:5", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:4", "new": "6:6", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:5", "new": "6:8", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:6", "new": "6:10", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:7", "new": "6:12", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:8", "new": "6:14", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:9", "new": "6:15", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "6:10", "new": "6:16", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "7:0", "new": "7:0", "type": "keep"},
    {"old": "7:1", "new": "7:2", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "7:2", "new": "7:4", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "7:3", "new": "7:5", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "7:4", "new": "7:6", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "8:0", "new": "8:0", "type": "keep"},
    {"old": "8:1", "new": "8:1", "type": "keep"},
    {"old": "8:2", "new": "8:2", "type": "keep"},
    {"old": "8:3", "new": "8:3", "type": "keep"},
    {"old": "总结:0", "new": "总结:0", "type": "keep"},
    {"old": "总结:1", "new": "总结:1", "type": "keep"},
    {"old": "总结:2", "new": "总结:2", "type": "wrap-in-place", "defaultVisibility": "collapsed"},
    {"old": "练习:0", "new": "练习:0", "type": "keep"},
    {"old": "练习:1", "new": "练习:1", "type": "keep"},
    {"old": "参考:0", "new": "参考:0", "type": "keep"},
    {"old": "参考:1", "new": "参考:1", "type": "keep"}
  ],
  "explanatoryMath": [
    "$acc_s$",
    "$acc_s$",
    "$S = Q \\cdot K^{\\top}$",
    "$T_M \\times T_N$",
    "$acc_o$",
    "$O = PV$",
    "$T_M \\times d_{\\mathrm{head}}$",
    "$P$"
  ],
  "caveats": [
    {"id": "fa-14x-workload-scope", "classification": "correctness-premise", "text": "old=1:1; new=1:0; visible; claim=C1. 14.2× 比较只对「单头、非 causal」的 KV 流量设定成立；causal/GQA/multi-head 修正见 §6，不能把这个常数外推到别的 workload。"},
    {"id": "fa-online-softmax-exact", "classification": "correctness-premise", "text": "old=2:4; new=2:5; visible; claim=C3. 式 (1)(2) 是精确恒等而非近似：换基准因子 ≤1，归纳证明在 models 4.1 §5.2，本章不复述。"},
    {"id": "fa-theorem-translation", "classification": "correctness-premise", "text": "old=2:7; new=2:9; visible; claim=C4. d→d_head、M→M_SRAM=S_sh/bytes；定理假设 tile 仅受 SRAM 限制且循环序 KV outer，GPU 实现两条都改。"},
    {"id": "fa-kv-separate", "classification": "correctness-premise", "text": "old=3:1; new=3:3; visible; claim=C5. K/V 是两份独立 shared tile（式 (4) 系数 2）；multi-stage 再乘 n_stage。"},
    {"id": "fa-svt-view", "classification": "correctness-premise", "text": "old=3:2; new=3:5; visible; claim=C5. sVt 是同一 shared 的 layout 视图，不复制第二份 V；epilogue O 复用 Q 缓冲，预算不加项。"},
    {"id": "fa-fa3-smem-limit", "classification": "correctness-premise", "text": "old=3:5; new=3:9; visible; claim=C5. FA3 multi-stage 160 KB 落在 227 KB 内只剩 1 block/SM；L35 的 128×192 触顶前提是 MmaPV_is_RS。"},
    {"id": "fa-raux", "classification": "correctness-premise", "text": "old=3:7; new=3:12; visible; claim=C6. R_aux=28 是教学假设（row_max/row_sum 8 + 其余约 20）；acc 每 fp32 1 reg、P 每 2 元素 1 reg、n_th=128；252/255 只剩 3。"},
    {"id": "fa-prop1-assumptions", "classification": "correctness-premise", "text": "old=3:8; new=3:14; visible; claim=C6. 命题 1 的前提：单缓冲、累加器驻寄存器、occupancy 层约束、T_M 须为 MMA atom 铺砌整数倍。"},
    {"id": "fa-fa3-register-budget", "classification": "correctness-premise", "text": "old=3:14; new=3:21; visible; claim=C7. FA3 两 MMA WG 各 64 行；acc_o 64 + acc_s 64 + P 32 = 160；Load 24 / Mma 240，128×24+256×240=64512≤65536，1 block/SM。"},
    {"id": "fa-mla-output-budget", "classification": "correctness-premise", "text": "old=3:15; new=3:23; visible; claim=C7. MLA decode 输出 64×512 fp32=32768 regs=R_file/2；两份输出放不下，故单输出 seesaw。"},
    {"id": "fa-pipeline-type", "classification": "correctness-premise", "text": "old=5:3; new=5:4; visible; claim=C9. 讲解配置用 cutlass::PipelineTmaAsync 系，不是 Blackwell UMMA 的 PipelineTmaUmmaAsync；K/V 各一条 pipeline，EVICT_LAST 是 L2 提示。"},
    {"id": "fa-intrawg-vs-scheduler", "classification": "correctness-premise", "text": "old=5:7; new=5:9; visible; claim=C9. IntraWGOverlap 是 bool 模板参数（L33，tile_size 派生）；UseSchedulerBarrier 是 L352-355 门控式；调度只改执行顺序，不改式 (1)(2) 的数学。"},
    {"id": "fa-sfu-tc-teaching", "classification": "correctness-premise", "text": "old=5:8; new=5:11; visible; claim=C9. 每 KV tile exp2 16384、SFU 16/cycle、1.83 GHz → 559.6 ns；S+PV TC 1119 ns；CUDA core 的 rescale/max/sum/P 转换按低阶略去是教学设定；66.7% 是串行天花板，74.8% 是报告值对照。"},
    {"id": "fa-fp8-rs", "classification": "correctness-premise", "text": "old=5:9; new=5:13; visible; claim=C9. FP8 wgmma B 只支持 K-major，V 需 Transpose_V；MmaPV must be RS if FP8（static_assert）；Q 走 shared 因寄存器带宽。"},
    {"id": "fa-traffic-no-l2", "classification": "correctness-premise", "text": "old=6:1; new=6:2; visible; claim=C10. 式 (8) 是无可复用 L2 的上界设定（按 4.3 式 (3)）；L2 跨 CTA 复用把实际 KV 流量压到式 (8) 之下，实测修正归 11.2。"},
    {"id": "fa-prop2-conditions", "classification": "correctness-premise", "text": "old=6:2; new=6:4; visible; claim=C10. 命题 2 前提：causal、T 被 tile 整除、σ∈[1,g]；非整除边界与 σ 成立条件留作练习 3。"},
    {"id": "fa-sigma-ideal-sharing", "classification": "correctness-premise", "text": "old=6:5; new=6:8; visible; claim=C10. σ=g=4 是完美共享的理想化上界（教学假设），σ=1 是无共享下界，实测落在两者之间；prefill 的 σ 介于 1 与 g。"},
    {"id": "fa-naive-storage-form", "classification": "correctness-premise", "text": "old=6:6; new=6:10; visible; claim=C10. naive 对照按展开形 H_q=32 计；按 KV 存储形 H_kv=8 则 QKV/O 83.89 MB、naive 2231.37 MB、省 6.48×，结论稳健。"},
    {"id": "fa-packgqa-prefill", "classification": "correctness-premise", "text": "old=6:7; new=6:12; visible; claim=C10. PackGQA causal prefill 把 token 粒度变细，KV 重读次数近似守恒（练习 3(d)：4160/4224=0.985），收益主要在 decode 侧。"},
    {"id": "fa-split-kv-eta", "classification": "correctness-premise", "text": "old=6:8; new=6:14; visible; claim=C10. split-KV η 用 inference 3.1 的 decode 设定但 T 取本章 4096；η 反比 T，2.76% 对满窗口 0.086% 大 32 倍；reduction kernel 归 6.4。"},
    {"id": "fa-b200-parity", "classification": "correctness-premise", "text": "old=7:1; new=7:2; visible; claim=C11. 2.274× 是芯片级峰值比，混入 SM 数与时钟差异；B200 SM 数未披露，乘到每 SM 比值上隐含 SM parity 假设；论文每 SM doubles 约 2×、比值约 100%，两种设定结论相同。"},
    {"id": "fa-fa4-exp-estimate", "classification": "correctness-premise", "text": "old=7:2; new=7:4; visible; claim=C11. 软件 exp 是量级估算：FP32 128 results/cycle 对 SFU 16，8 FFMA=0.0625 cycle 与 SFU 持平，4 FFMA=0.03125 才更便宜；多项式次数/精度以论文为准。"},
    {"id": "fa-hardware-inventory", "classification": "audit", "text": "old=1:2; new=1:2; collapsed; claim=C2. H100 SXM 库存（132 SM、3352 GB/s、989.5 TFLOPS、228/227 KB shared、65536 regs）与 running example 是审计基准，保留在查证层。"},
    {"id": "fa-config-baseline", "classification": "audit", "text": "old=1:3; new=1:3; collapsed; claim=C2. FA2 hdim128 128×64×4 warps、FA3 128×128×n_stage=2×2 MMA+1 load、两处芯片级峰值比、KB=1024B/GB/s=1e9 是配置与换算基准。"},
    {"id": "fa-symbol-translation", "classification": "audit", "text": "old=1:4; new=1:4; collapsed; claim=C2. T_M/T_N 非序列长 T、B_r/B_c 翻译、M_SRAM 非消息字节 M、S 段数 vs n_stage 等符号约定。"},
    {"id": "fa-review-scope", "classification": "audit", "text": "old=1:5; new=1:5; collapsed; claim=C2. online softmax/IO 定理/split-KV/cascade/FA2/FA3 策略只回顾不重推；本章增量清单。"},
    {"id": "fa-source-version", "classification": "audit", "text": "old=1:6; new=1:6; collapsed; claim=C2. repo commit b038b4974f26（2026-11-23），file:line 按 2026-11-25 fresh tarball 核实；FA2/FA3/FA4 目录范围与逐行讲解边界。"},
    {"id": "fa-eight-warp-comparison", "classification": "audit", "text": "old=3:11; new=3:17; visible; claim=C6. 8-warp 128×128/128×64 寄存器可行（约 188 regs）但实测慢 28%；L269 文字「256 x 64」与实际注掉行不符；预算排除与性能注掉是两件事。"},
    {"id": "fa-occupancy-example", "classification": "audit", "text": "old=3:12; new=3:18; visible; claim=C6. 252 regs 按 warp 256 粒度取整 → 8192/block×4=32768，2 blocks/SM；shared 3；O=0.125；低 occupancy 靠 cp.async+ILP。"},
    {"id": "fa-fa2-code-anchors", "classification": "audit", "text": "old=4:1–4:10; new=4:1–4:10; visible; claim=C8. FA2 grid/causal/shared/逆序/五段/softmax/exp2 的 file:line 与三段 fence 原文全部保留。"},
    {"id": "fa-fa2-nonmatmul", "classification": "audit", "text": "old=4:10; new=4:10; visible; claim=C8. 跨线程 sum 延后、终除变倒数乘、每迭代省 2 条 shfl×行数是机制性读数，保留原推导。"},
    {"id": "fa-fa3-code-anchors", "classification": "audit", "text": "old=5:1–5:10; new=5:1–5:14; visible; claim=C9. FA3 角色/pipeline/IntraWG/pingpong/FP8/scheduler 的 file:line 与两段 fence 原文全部保留。"},
    {"id": "fa-fa4-cute-source", "classification": "audit", "text": "old=7:3; new=7:5; visible; claim=C11. CuTeDSL、根 README L82 引句与 cute/README L3/L8/L20 同义表述、blackwell_helpers.py 与 sm90/100/120 文件锚全部保留。"},
    {"id": "fa-tmem-hardware", "classification": "audit", "text": "old=7:2; new=7:4; visible; claim=C11. tcgen05 TMEM 512×128×32-bit=256 KB/CTA 是 1.3 已介绍的硬件事实，属审计值。"},
    {"id": "fa-l2-measured-pointer", "classification": "audit", "text": "old=6:9; new=6:15; visible; claim=C10. 实测 L2 修正归 11.2；本章只给无 L2 上界与方向性结论。"},
    {"id": "fa-boundary-scope", "classification": "audit", "text": "old=8:1–8:3; new=8:1–8:3; visible; claim=C12. 反向 kernel/dropout/softcap 不在 scope；去处表与跨章衔接保留。"},
    {"id": "fa-summary-index", "classification": "audit", "text": "old=总结:2; new=总结:2; collapsed; claim=C13. 总结后的长论断与公式索引是唯一折叠的总结表；总结 prose、练习和参考保持展开。"},
    {"id": "fa-exercise-setups", "classification": "audit", "text": "old=练习:1; new=练习:1; visible; claim=C13. 练习 1–4 的计算/证明/代码设定、预测步骤、答案校验和源码日期全部保留且展开。"},
    {"id": "fa-references-preserved", "classification": "audit", "text": "old=参考:1; new=参考:1; visible; claim=C13. 11 条参考的引文、arXiv/repo/commit/tag、证据等级与跨维度指引全部保留。"}
  ]
}
```