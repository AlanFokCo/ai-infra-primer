# inference 4.1 W-F1 static learning-path ledger

- Task BASE: `2760cb41f325df9b5cce919541483f520ebc9e8d`.
- Fixed conservation baseline: `7aadeb7a0d811a236cf440fa2574dd157828721a`.
- Scope: only inference 4.1 static source order, four existing figure presentation fields, tests, and this ledger. Task 1 added no interaction or automatic figure; Task 2 then upgraded the existing `staticVsContinuous` hero in place to a build-time-pre-rendered mini stepper (single registration, no automatic figure; see Figure map and Task 2 ruling).

## Figure map

| Figure | Anchor | Presentation | Workload / role |
| --- | --- | --- | --- |
| `staticVsContinuous` | `replacesBlock:0` | `hero` | W-F1 Task 2 final: mini-only interactive learning figure. Shared compute `site/scripts/lib/figures/learning/continuous-batching.mjs`; stepper `iter-0…iter-8`, default `iter-3`; desktop+mobile SVGs and all textual states pre-rendered at build time, client only toggles serialized states. Aggregate/gain/padding/system-comparison panels removed from the figure and kept as static Markdown examples. |
| `orcaIteration` | `afterHeading /^## 2\. /` | `reference` | Orca loop, FCFS, reservation lookup |
| `selectiveBatching` | `replacesBlock:1` | `support` | 7-token Split/Attention/Merge mechanism |
| `stepLoop` | `replacesBlock:2` | `support` | waiting/running and schedule→execute→update |

Automatic figures: **0**. `source-only` entries: **0**. Duplicate registrations: **0**.

## Claim ledger

| Claim | Content | old → new | Source | Figure / workload / default | Caveats | Check |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | mini timeline 与空转/队头阻塞图示 | 1:12–13 → 1:4–5；新增解释 1:1–3 | Yu et al. 2022 [B]；ASCII fence 原文 | staticVsContinuous / mini / hero | cb-mini-workload-scope | fence 0 原文与序号；两句先于图 |
| C2 | static 定义与三类浪费 | 1:2–3 → 1:6–7 | 原 prose/list，无新增证据 | staticVsContinuous 提供观察背景 | — | 逐块语义复核 |
| C3 | aggregate slot 利用率 | 1:1,1:4–7 → 1:8–14 | 原式 (1)、命题 1 与数值 | 静态 Markdown；不新增图 | cb-aggregate-workload-scope; cb-eta-slot-accounting | 960/4096≈23.4%；display+符号不拆 |
| C4 | padding 独立配置与折算 | 1:8–10 → 1:15–20 | 原式 (2)、NVIDIA [C]、原数值 | 无新图 | cb-padding-workload-scope; cb-padding-flops-approximation; cb-padding-hardware-example | 式 (2) 原文；数值/引用多重集 |
| C5 | aggregate 队头等待 | 1:11 → 1:22 | 原 §4 式 (3) 回指 | mini 不用于证明此数值 | cb-hol-aggregate-step-time | 512×5.13 ms≈2.6 s；scope 重读 |
| C6 | Orca 迭代调度、FCFS 与预留 | 2:1–10 → 2:1–12 | Yu et al. 2022 [B]；原论文条款 | orcaIteration / mini+reservation / reference | cb-orca-fcfs-service-order; cb-orca-reservation; cb-orca-os-analogy(audit) | 引用守恒；前提默认可见 |
| C7 | selective batching 条件等价性与流量 | 3:1–12 → 3:1–14 | Orca [B]、models 2.4、原几何 | selectiveBatching / 7-token 例 / support | cb-selective-position-wise; cb-selective-kv-isolation; cb-selective-gemm-example(audit) | fence 1 原文；命题与反例保留；不加隔离 mask 才改变输出，显式 mask 下可等价合批 |
| C8 | continuous 每步机制与步时 | 4:1–10 → 4:1–12 | 原式 (3)、vLLM 配置与 1.2 回指 | stepLoop / mechanism / support | cb-step-bandwidth-bound; cb-step-geometry-example | fence 2 原文；5.13 ms 口径重读 |
| C9 | 1/η、aggregate 增益与 Orca 校准 | 4:11–17 → 4:13–24 | Yu et al. 2022 [B]；原式 (4) | 静态 prose；不新增控制；新增 4:17 比较范围块 | cb-eta-assumptions; cb-aggregate-gain-example; cb-orca-system-comparison; cb-equal-step | 1/0.234≈4.27；36.9× 系统级；同一有用 token 产出量与同一 B（队列非空） |
| C10 | vLLM V1 代码主路径 | 5:1–11 → 5:1–11 | vLLM repo [A]；2026-11-23 main | stepLoop 的机制对照 | cb-vllm-source-version(audit); cb-vllm-async-variant(audit); cb-overlap-semantics | Python fence 3 与 file:line 全部保留 |
| C11 | SGLang 两批对象与 overlap | 6:1–9 → 6:1–11 | SGLang repo [A]；2026-11-23 main | stepLoop 的机制对照 | cb-sglang-chunked-merge; cb-overlap-semantics; cb-sglang-source-version(audit) | Python fence 4 与表格保留 |
| C12 | 迭代级调度边界 | 7:1–3 → 7:1–4 | 原跨章指针 | 无图 | cb-iteration-limits; cb-speculative-verify-pointer(audit) | 三项边界与 verify 指针展开 |
| C13 | 总结、练习与参考 | 总结:1–2 → 总结:1–2；其余 keep | 原公式索引、答案与参考 | 无图 | cb-summary-index(audit); cb-exercise-setups(audit) | 仅总结表折叠；练习/参考逐字保留 |

## Caveat inventory

The machine-readable inventory below is complete for all correctness premises, short `坑/提点`, assumptions, idealizations, limitations, workload/accounting boundaries, source-version scopes, the summary disclosure, and exercise setups. Each `correctness-premise` ID has exactly one visible source `premise` comment; audit entries do not require premise markers.

| ID | Classification | Inventory text (old/new, visibility, claim, meaning) |
| --- | --- | --- |
| `cb-mini-workload-scope` | correctness-premise | old=1:12–13; new=1:3; visible; claim=C1. mini timeline 只观察 R1–R4 与 iter3 到达的 R5，不把另一组 aggregate 请求的 23.4% 套入这张时间线。 |
| `cb-aggregate-workload-scope` | correctness-premise | old=1:1; new=1:9; visible; claim=C3. aggregate workload 与 mini timeline 分开：8 条同时到达、输出 7×64+512，960/4096≈23.4% 只属于这组请求。 |
| `cb-eta-slot-accounting` | correctness-premise | old=1:4–5; new=1:11–12; visible; claim=C3. 式 (1) 按每步每 slot 至多一个有用的输出 token 计；η 是 slot-步利用率，不是排队利用率 ρ。 |
| `cb-padding-workload-scope` | correctness-premise | old=1:8; new=1:16; visible; claim=C4. padding prompt configuration 是独立配置，既不是 mini timeline，也不是 aggregate workload。 |
| `cb-padding-flops-approximation` | correctness-premise | old=1:9; new=1:18; visible; claim=C4. padding FLOPs 只按 prefill 线性项近似，attention 二次项另计。 |
| `cb-padding-hardware-example` | correctness-premise | old=1:10; new=1:20; visible; claim=C4. padding 折算使用原章 8B 参数口径、只计层参数与输出头、50% 峰值算力及 H100 教学假设。 |
| `cb-hol-aggregate-step-time` | correctness-premise | old=1:11; new=1:22; visible; claim=C5. 512 步与约 2.6 s 队头等待只属于 aggregate workload，并沿用 §4 的 5.13 ms/步教学步时。 |
| `cb-orca-fcfs-service-order` | correctness-premise | old=2:6; new=2:7; visible; claim=C6. iteration-level FCFS 约束获得服务的顺序，不保证早到请求先完成。 |
| `cb-orca-reservation` | correctness-premise | old=2:7–9; new=2:8–11; visible; claim=C6. Orca 按 max_tokens 一次性预留以避免死锁；输出远短于预留时 reservation 浪费压低并发，paged 按需加抢占是另一路线。 |
| `cb-selective-position-wise` | correctness-premise | old=3:8; new=3:9; visible; claim=C7. 命题 2 的等价性由行独立性保证；attention 需显式隔离 mask 保持逐序列可见集，才能等价合批。 |
| `cb-selective-kv-isolation` | correctness-premise | old=3:10; new=3:12; visible; claim=C7. 跨序列 attention 必须隔离 KV 与 causal mask，否则可见集和 softmax 归一化域改变并泄漏内容。 |
| `cb-step-bandwidth-bound` | correctness-premise | old=4:9; new=4:10; visible; claim=C8. 式 (3) 是忽略 attention 计算与 kernel 开销的带宽下界；等步时近似在平均序列长漂移时失效。 |
| `cb-step-geometry-example` | correctness-premise | old=4:10; new=4:12; visible; claim=C8. 5.13 ms 使用原章 Llama-3.1-8B 几何、bf16、H100 HBM 与平均在批序列长的教学设定。 |
| `cb-eta-assumptions` | correctness-premise | old=4:11–13; new=4:13–16; visible; claim=C9. 1/η 仅在同一有用 token 产出量（ΣT_o,i）与同一 B（等待队列由后续请求保持非空）、饱和到达、等步时近似、纯 decode 且两边同略 prefill 步时成立。 |
| `cb-aggregate-gain-example` | correctness-premise | old=4:14; new=4:19; visible; claim=C9. 4.27×、2.62/0.62 s 与 366/1561 tokens/s 是 §1 aggregate workload 在上述前提下的结构例，不是 mini 实测。 |
| `cb-orca-system-comparison` | correctness-premise | old=4:15–16; new=4:20–22; visible; claim=C9. Orca 36.9× 是同延迟下对 FasterTransformer 的系统级比较，含其他机制与浪费，不能与式 (4) 直接画等号。 |
| `cb-equal-step` | correctness-premise | old=4:17; new=4:24; visible; claim=C9. 序列长方差大时等步时近似失效，式 (4) 可偏乐观或偏悲观，精确估计需逐步更新组成与步时。 |
| `cb-sglang-chunked-merge` | correctness-premise | old=6:4; new=6:5; visible; claim=C11. SGLang prefill 批合入 running 时，未完成的 chunked 请求是明确例外。 |
| `cb-overlap-semantics` | correctness-premise | old=5:9,6:8; new=5:9,6:10; visible; claim=C10,C11. async/overlap 只改变调度与前向的时序重叠，不改变每步重选 batch 的迭代级语义。 |
| `cb-iteration-limits` | correctness-premise | old=7:2; new=7:3; visible; claim=C12. 迭代级调度仍不消除长 prefill 独占、CPU 调度开销与 prefill/decode 结构资源竞争。 |
| `cb-orca-os-analogy` | audit | old=2:10; new=2:12; visible; claim=C6. 操作系统时间片类比及 KB/GB 上下文体积对照是辅助解释，保留原位置语义。 |
| `cb-selective-gemm-example` | audit | old=3:11–12; new=3:13–14; visible; claim=C7. 7 token、QKV 几何、bf16、权重流量和 ridge 数值是教学算例与审计口径，未改算。 |
| `cb-vllm-source-version` | audit | old=5:1–11; new=5:1–11; visible; claim=C10. vLLM file:line、2026-11-23 main 与机制例证级范围全部保留。 |
| `cb-vllm-async-variant` | audit | old=5:9; new=5:9; visible; claim=C10. step_with_batch_queue 的在途步与架构指针属于版本审计补充。 |
| `cb-sglang-source-version` | audit | old=6:1–9; new=6:1–11; visible; claim=C11. SGLang file:line、2026-11-23 main、批对象与 overlap 指针全部保留。 |
| `cb-speculative-verify-pointer` | audit | old=7:3; new=7:4; visible; claim=C12. 投机 verify 的多 token prefill 形态及 4.4/4.5 指针原样保留。 |
| `cb-summary-index` | audit | old=总结:2; new=总结:2; collapsed; claim=C13. 总结后的长论断与公式索引是唯一折叠的总结表；总结 prose、练习和参考保持展开。 |
| `cb-exercise-setups` | audit | old=练习:1–4; new=练习:1–4; visible; claim=C13. 练习的计算/证明设定、池配置、预测步骤、答案校验和源码日期全部保留且展开。 |

## Rulings and explanatory additions

- Ruling: the summary table uses native `<details><summary>查证</summary>` rather than a literal `> **查证**` blockquote. The fixed gate allows kind changes only between prose and callout; converting a table to a blockquote would fail `block kind changed`. Native details preserve the table block, rendered disclosure behavior, and collapsed default. Cost if wrong: literal source form differs from the brief and requires reviewer acceptance.
- Load-bearing blank lines in 总结: there must be **no** blank line between the closing 总结 prose (`…供查阅。`) and `<details>`; that adjacency keeps the summary table itself at conserved block `总结:2`. There **must** be a blank line between `<p>本章论断与公式索引</p>` and the `| 论断 | 回指 |` header so Markdown parses the table while the raw `<details>` is open. A formatter that inserts a line before `<details>` splits `总结:2` into new prose/table blocks and fails the fixed gate; one that removes the line before the table renders literal pipes. This dependency is protected by `site/tests/wf-inference-pilot.test.mjs`.
- Ruling: opening mini prose and premise comments are new prose blocks allowed by the gate. All 94 old blocks are mapped exactly once; no `duplicate-of` is used.
- Explanatory inline addition: `$7×64+512$` restates the existing aggregate output configuration in the static example; it is registered exactly in `explanatoryMath`.
- Ruling (W-F1 Task 2): the hero is upgraded in place (same `replacesBlock:0` anchor, single registration) to a mini-only stepper consuming the shared compute. Mini static accounting is `17/32` over R1–R4 only (R5 excluded, no reported R5 output length, no continuous utilization); the aggregate `960/4096≈23.4%`, `1/η` gain and padding figures never appear in the figure or its serialized spec. Per the ARIA debt ruling, the outer `role="img"` scene label carries the mini distinction per state; no per-panel AT label is claimed, and the native-details textual equivalents carry all nine states.

## Task 3 factual errata (independent-review round 1)

- **Attention condition (S2-1).** 命题 2, 总结, the summary table, and the `selectiveBatching` support callout now condition the changed-output claim on **不加隔离 mask**, and state that an explicit block-diagonal / varlen mask preserving each sequence's visible set lets batched attention match per-sequence computation. Formulas, citations, and numeric identities are unchanged.
- **`1/η` premise (S2-3).** The “先给结论” sentence now names 等步时近似 alongside 同一有用 token 产出量、同一 batch 内请求数、饱和到达 and 纯 decode.
- **120-step scope (S2-6).** The §4 example now says 120 steps is the saturated steady-state equivalent step count for producing 960 useful tokens with later arrivals refilling freed slots; it is not the completion latency of the same eight requests (512-token request alone needs 512 decode steps). The gate-pinned symbol paragraph after display (4) is byte-unchanged; the comparison-scope clarification is a new prose block immediately after it (`4:17`), so old blocks `4:14–4:17` shift to new `4:19/4:20/4:22/4:24`.
- **Rendered wording / counts.** The stale “ASCII 重绘 / 三种浪费” sentence is replaced with rendered-SVG legend wording; useful/idle counts are labelled as revealed-window values alongside the ratio; the generic reset control is renamed `回到默认` without changing the approved `iter-3` default.

## Machine-readable conservation ledger

```json
{
  "version": 1,
  "chapter": "inference/04-scheduling-and-batching/01-continuous-batching.md",
  "moves": [
    {
      "old": "0:0",
      "new": "0:0",
      "type": "keep"
    },
    {
      "old": "0:1",
      "new": "0:1",
      "type": "keep"
    },
    {
      "old": "1:0",
      "new": "1:0",
      "type": "keep"
    },
    {
      "old": "1:1",
      "new": "1:9",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:2",
      "new": "1:6",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:3",
      "new": "1:7",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:4",
      "new": "1:11",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:5",
      "new": "1:12",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:6",
      "new": "1:14",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:7",
      "new": "1:13",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:8",
      "new": "1:16",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:9",
      "new": "1:18",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:10",
      "new": "1:20",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:11",
      "new": "1:22",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:12",
      "new": "1:5",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "1:13",
      "new": "1:4",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "2:0",
      "new": "2:0",
      "type": "keep"
    },
    {
      "old": "2:1",
      "new": "2:1",
      "type": "keep"
    },
    {
      "old": "2:2",
      "new": "2:2",
      "type": "keep"
    },
    {
      "old": "2:3",
      "new": "2:3",
      "type": "keep"
    },
    {
      "old": "2:4",
      "new": "2:4",
      "type": "keep"
    },
    {
      "old": "2:5",
      "new": "2:5",
      "type": "keep"
    },
    {
      "old": "2:6",
      "new": "2:7",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "2:7",
      "new": "2:8",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "2:8",
      "new": "2:9",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "2:9",
      "new": "2:11",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "2:10",
      "new": "2:12",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "3:0",
      "new": "3:0",
      "type": "keep"
    },
    {
      "old": "3:1",
      "new": "3:1",
      "type": "keep"
    },
    {
      "old": "3:2",
      "new": "3:2",
      "type": "keep"
    },
    {
      "old": "3:3",
      "new": "3:3",
      "type": "keep"
    },
    {
      "old": "3:4",
      "new": "3:4",
      "type": "keep"
    },
    {
      "old": "3:5",
      "new": "3:5",
      "type": "keep"
    },
    {
      "old": "3:6",
      "new": "3:6",
      "type": "keep"
    },
    {
      "old": "3:7",
      "new": "3:7",
      "type": "keep"
    },
    {
      "old": "3:8",
      "new": "3:9",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "3:9",
      "new": "3:10",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "3:10",
      "new": "3:12",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "3:11",
      "new": "3:13",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "3:12",
      "new": "3:14",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:0",
      "new": "4:0",
      "type": "keep"
    },
    {
      "old": "4:1",
      "new": "4:1",
      "type": "keep"
    },
    {
      "old": "4:2",
      "new": "4:2",
      "type": "keep"
    },
    {
      "old": "4:3",
      "new": "4:3",
      "type": "keep"
    },
    {
      "old": "4:4",
      "new": "4:4",
      "type": "keep"
    },
    {
      "old": "4:5",
      "new": "4:5",
      "type": "keep"
    },
    {
      "old": "4:6",
      "new": "4:6",
      "type": "keep"
    },
    {
      "old": "4:7",
      "new": "4:7",
      "type": "keep"
    },
    {
      "old": "4:8",
      "new": "4:8",
      "type": "keep"
    },
    {
      "old": "4:9",
      "new": "4:10",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:10",
      "new": "4:12",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:11",
      "new": "4:13",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:12",
      "new": "4:14",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:13",
      "new": "4:16",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:14",
      "new": "4:19",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:15",
      "new": "4:20",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:16",
      "new": "4:22",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "4:17",
      "new": "4:24",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "5:0",
      "new": "5:0",
      "type": "keep"
    },
    {
      "old": "5:1",
      "new": "5:1",
      "type": "keep"
    },
    {
      "old": "5:2",
      "new": "5:2",
      "type": "keep"
    },
    {
      "old": "5:3",
      "new": "5:3",
      "type": "keep"
    },
    {
      "old": "5:4",
      "new": "5:4",
      "type": "keep"
    },
    {
      "old": "5:5",
      "new": "5:5",
      "type": "keep"
    },
    {
      "old": "5:6",
      "new": "5:6",
      "type": "keep"
    },
    {
      "old": "5:7",
      "new": "5:7",
      "type": "keep"
    },
    {
      "old": "5:8",
      "new": "5:8",
      "type": "keep"
    },
    {
      "old": "5:9",
      "new": "5:9",
      "type": "keep"
    },
    {
      "old": "5:10",
      "new": "5:10",
      "type": "keep"
    },
    {
      "old": "5:11",
      "new": "5:11",
      "type": "keep"
    },
    {
      "old": "6:0",
      "new": "6:0",
      "type": "keep"
    },
    {
      "old": "6:1",
      "new": "6:1",
      "type": "keep"
    },
    {
      "old": "6:2",
      "new": "6:2",
      "type": "keep"
    },
    {
      "old": "6:3",
      "new": "6:3",
      "type": "keep"
    },
    {
      "old": "6:4",
      "new": "6:5",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "6:5",
      "new": "6:6",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "6:6",
      "new": "6:7",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "6:7",
      "new": "6:8",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "6:8",
      "new": "6:10",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "6:9",
      "new": "6:11",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "7:0",
      "new": "7:0",
      "type": "keep"
    },
    {
      "old": "7:1",
      "new": "7:1",
      "type": "keep"
    },
    {
      "old": "7:2",
      "new": "7:3",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "7:3",
      "new": "7:4",
      "type": "move-within-section",
      "defaultVisibility": "visible"
    },
    {
      "old": "总结:0",
      "new": "总结:0",
      "type": "keep"
    },
    {
      "old": "总结:1",
      "new": "总结:1",
      "type": "keep"
    },
    {
      "old": "总结:2",
      "new": "总结:2",
      "type": "wrap-in-place",
      "defaultVisibility": "collapsed"
    },
    {
      "old": "练习:0",
      "new": "练习:0",
      "type": "keep"
    },
    {
      "old": "练习:1",
      "new": "练习:1",
      "type": "keep"
    },
    {
      "old": "练习:2",
      "new": "练习:2",
      "type": "keep"
    },
    {
      "old": "练习:3",
      "new": "练习:3",
      "type": "keep"
    },
    {
      "old": "练习:4",
      "new": "练习:4",
      "type": "keep"
    },
    {
      "old": "参考:0",
      "new": "参考:0",
      "type": "keep"
    },
    {
      "old": "参考:1",
      "new": "参考:1",
      "type": "keep"
    }
  ],
  "explanatoryMath": [
    "$7×64+512$"
  ],
  "caveats": [
    {
      "id": "cb-mini-workload-scope",
      "classification": "correctness-premise",
      "text": "old=1:12–13; new=1:3; visible; claim=C1. mini timeline 只观察 R1–R4 与 iter3 到达的 R5，不把另一组 aggregate 请求的 23.4% 套入这张时间线。"
    },
    {
      "id": "cb-aggregate-workload-scope",
      "classification": "correctness-premise",
      "text": "old=1:1; new=1:9; visible; claim=C3. aggregate workload 与 mini timeline 分开：8 条同时到达、输出 7×64+512，960/4096≈23.4% 只属于这组请求。"
    },
    {
      "id": "cb-eta-slot-accounting",
      "classification": "correctness-premise",
      "text": "old=1:4–5; new=1:11–12; visible; claim=C3. 式 (1) 按每步每 slot 至多一个有用的输出 token 计；η 是 slot-步利用率，不是排队利用率 ρ。"
    },
    {
      "id": "cb-padding-workload-scope",
      "classification": "correctness-premise",
      "text": "old=1:8; new=1:16; visible; claim=C4. padding prompt configuration 是独立配置，既不是 mini timeline，也不是 aggregate workload。"
    },
    {
      "id": "cb-padding-flops-approximation",
      "classification": "correctness-premise",
      "text": "old=1:9; new=1:18; visible; claim=C4. padding FLOPs 只按 prefill 线性项近似，attention 二次项另计。"
    },
    {
      "id": "cb-padding-hardware-example",
      "classification": "correctness-premise",
      "text": "old=1:10; new=1:20; visible; claim=C4. padding 折算使用原章 8B 参数口径、只计层参数与输出头、50% 峰值算力及 H100 教学假设。"
    },
    {
      "id": "cb-hol-aggregate-step-time",
      "classification": "correctness-premise",
      "text": "old=1:11; new=1:22; visible; claim=C5. 512 步与约 2.6 s 队头等待只属于 aggregate workload，并沿用 §4 的 5.13 ms/步教学步时。"
    },
    {
      "id": "cb-orca-fcfs-service-order",
      "classification": "correctness-premise",
      "text": "old=2:6; new=2:7; visible; claim=C6. iteration-level FCFS 约束获得服务的顺序，不保证早到请求先完成。"
    },
    {
      "id": "cb-orca-reservation",
      "classification": "correctness-premise",
      "text": "old=2:7–9; new=2:8–11; visible; claim=C6. Orca 按 max_tokens 一次性预留以避免死锁；输出远短于预留时 reservation 浪费压低并发，paged 按需加抢占是另一路线。"
    },
    {
      "id": "cb-selective-position-wise",
      "classification": "correctness-premise",
      "text": "old=3:8; new=3:9; visible; claim=C7. 命题 2 的等价性由行独立性保证；attention 需显式隔离 mask 保持逐序列可见集，才能等价合批。"
    },
    {
      "id": "cb-selective-kv-isolation",
      "classification": "correctness-premise",
      "text": "old=3:10; new=3:12; visible; claim=C7. 跨序列 attention 必须隔离 KV 与 causal mask，否则可见集和 softmax 归一化域改变并泄漏内容。"
    },
    {
      "id": "cb-step-bandwidth-bound",
      "classification": "correctness-premise",
      "text": "old=4:9; new=4:10; visible; claim=C8. 式 (3) 是忽略 attention 计算与 kernel 开销的带宽下界；等步时近似在平均序列长漂移时失效。"
    },
    {
      "id": "cb-step-geometry-example",
      "classification": "correctness-premise",
      "text": "old=4:10; new=4:12; visible; claim=C8. 5.13 ms 使用原章 Llama-3.1-8B 几何、bf16、H100 HBM 与平均在批序列长的教学设定。"
    },
    {
      "id": "cb-eta-assumptions",
      "classification": "correctness-premise",
      "text": "old=4:11–13; new=4:13–16; visible; claim=C9. 1/η 仅在同一有用 token 产出量（ΣT_o,i）与同一 B（等待队列由后续请求保持非空）、饱和到达、等步时近似、纯 decode 且两边同略 prefill 步时成立。"
    },
    {
      "id": "cb-aggregate-gain-example",
      "classification": "correctness-premise",
      "text": "old=4:14; new=4:19; visible; claim=C9. 4.27×、2.62/0.62 s 与 366/1561 tokens/s 是 §1 aggregate workload 在上述前提下的结构例，不是 mini 实测。"
    },
    {
      "id": "cb-orca-system-comparison",
      "classification": "correctness-premise",
      "text": "old=4:15–16; new=4:20–22; visible; claim=C9. Orca 36.9× 是同延迟下对 FasterTransformer 的系统级比较，含其他机制与浪费，不能与式 (4) 直接画等号。"
    },
    {
      "id": "cb-equal-step",
      "classification": "correctness-premise",
      "text": "old=4:17; new=4:24; visible; claim=C9. 序列长方差大时等步时近似失效，式 (4) 可偏乐观或偏悲观，精确估计需逐步更新组成与步时。"
    },
    {
      "id": "cb-sglang-chunked-merge",
      "classification": "correctness-premise",
      "text": "old=6:4; new=6:5; visible; claim=C11. SGLang prefill 批合入 running 时，未完成的 chunked 请求是明确例外。"
    },
    {
      "id": "cb-overlap-semantics",
      "classification": "correctness-premise",
      "text": "old=5:9,6:8; new=5:9,6:10; visible; claim=C10,C11. async/overlap 只改变调度与前向的时序重叠，不改变每步重选 batch 的迭代级语义。"
    },
    {
      "id": "cb-iteration-limits",
      "classification": "correctness-premise",
      "text": "old=7:2; new=7:3; visible; claim=C12. 迭代级调度仍不消除长 prefill 独占、CPU 调度开销与 prefill/decode 结构资源竞争。"
    },
    {
      "id": "cb-orca-os-analogy",
      "classification": "audit",
      "text": "old=2:10; new=2:12; visible; claim=C6. 操作系统时间片类比及 KB/GB 上下文体积对照是辅助解释，保留原位置语义。"
    },
    {
      "id": "cb-selective-gemm-example",
      "classification": "audit",
      "text": "old=3:11–12; new=3:13–14; visible; claim=C7. 7 token、QKV 几何、bf16、权重流量和 ridge 数值是教学算例与审计口径，未改算。"
    },
    {
      "id": "cb-vllm-source-version",
      "classification": "audit",
      "text": "old=5:1–11; new=5:1–11; visible; claim=C10. vLLM file:line、2026-11-23 main 与机制例证级范围全部保留。"
    },
    {
      "id": "cb-vllm-async-variant",
      "classification": "audit",
      "text": "old=5:9; new=5:9; visible; claim=C10. step_with_batch_queue 的在途步与架构指针属于版本审计补充。"
    },
    {
      "id": "cb-sglang-source-version",
      "classification": "audit",
      "text": "old=6:1–9; new=6:1–11; visible; claim=C11. SGLang file:line、2026-11-23 main、批对象与 overlap 指针全部保留。"
    },
    {
      "id": "cb-speculative-verify-pointer",
      "classification": "audit",
      "text": "old=7:3; new=7:4; visible; claim=C12. 投机 verify 的多 token prefill 形态及 4.4/4.5 指针原样保留。"
    },
    {
      "id": "cb-summary-index",
      "classification": "audit",
      "text": "old=总结:2; new=总结:2; collapsed; claim=C13. 总结后的长论断与公式索引是唯一折叠的总结表；总结 prose、练习和参考保持展开。"
    },
    {
      "id": "cb-exercise-setups",
      "classification": "audit",
      "text": "old=练习:1–4; new=练习:1–4; visible; claim=C13. 练习的计算/证明设定、池配置、预测步骤、答案校验和源码日期全部保留且展开。"
    }
  ]
}
```
