# gpu 6.3 FlashAttention kernel — W-F1 Task 4 verification evidence

- Status: **Task 4 fix rounds 1–2 complete; teaching, factual, and engineering scoped re-reviews are CLEAN.** All three cold-reader logs and the three initial specialist reports are on disk; the S2 findings were closed in the fix commits and confirmed by scoped re-review. No push.
- Branch: `wf/learning-experience`
- Task 4 BASE: `9b8377a52ce98b7455e0e5653b3efa73737bb394`
- Commits: `8e0fb10` factual errata (overlap scope + external report comparison); `f821297` verification/fix hardening; `8cf0cc4` legacy anchor restoration + fresh evidence. This document is finalized by the docs-only Task 4 closing commit (SHA assigned at commit time).
- Fixed conservation baseline: `7aadeb7a0d811a236cf440fa2574dd157828721a`
- Verification date: 2026-12-21
- Scope: gpu `06-low-precision-attention-kernels/03-flashattention-kernel` pilot only. No other chapter, global CSS, implementation redesign, push, or subagent dispatch.
- New page preview (left running for controller-run readers): `http://localhost:4321/ai-infra-primer/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/` (PID 77973, current `site/dist`, log `site/qa/wf1-gpu-preview-4321.log`).
- Old page preview (left running for the parallel old reader): `http://localhost:4323/ai-infra-primer/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/` (baseline worktree at `7aadeb7`, PID 73068, `astro preview --port 4323`).

This document records actual commands and measured values. It does **not** authorize W-F2 calibration, W-F3 rollout, or any book-wide change.

## Figure map and registrations

| Figure | Anchor | Presentation | Role |
| --- | --- | --- | --- |
| `faTileBudget` | `afterHeading /^## 3\. /` | `hero` | Interactive `parameters` tile-budget explorer. Four discrete presets `tm64-tn64`, `tm128-tn64` (default), `tm192-tn64`, `tm128-tn128`; desktop + mobile SVGs and four textual tables pre-rendered at build time. |
| `fa2Mainloop` | `replacesBlock: 0` | `support` | Static FA2 mainloop (Q outer / KV inner + online rescale). |
| `fa3Pingpong` | `afterHeading /^## 5\. /` | `hero` | Interactive `stepper` FA3 phase stepper. Five states `serial`, `wg1-softmax` (default), `wg2-softmax`, `next-tile`, `summary`; desktop + mobile SVGs and five textual tables pre-rendered. |
| `faTraffic` | `afterHeading /^## 6\. /` | `support` | Static exact HBM traffic / theorem comparison. |
| `fa4Asym` | `afterHeading /^## 7\. /` | `reference` | FA4 asymmetric scaling, inside the reference disclosure. |

Automatic figures: **0**. `source-only`: **0**. Duplicate registrations: **0**. Built page contains exactly one `data-learning-kind="parameters"` and one `data-learning-kind="stepper"`. Built-page canonical pairing `S-GEMM(n)+PV-GEMM(n+1)`: **18** occurrences; swapped `S-GEMM(n+1)+PV-GEMM(n)`: **0**.

## Step 1 — gate, lint, tests, fresh build, census, links, Pagefind, geometry, search, route QA

All commands from `/Users/alanfok/ai-infra-primer`; logs are under `site/qa/` (gitignored).

```bash
python3 scripts/wf-gate.py gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md \
  --base 7aadeb7a0d811a236cf440fa2574dd157828721a \
  --ledger docs/reviews/w-f/gpu-06-03-flashattention-kernel.md
# GATE OK (fixed base 7aadeb7a…), exit 0

bash scripts/lint-chapter.sh gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md
# LINT OK, exit 0

npm --prefix site test
# tests 176 / pass 176 / fail 0 (duration ~97.1 s)

npm --prefix site run build:content
# models 51/10, training 39/9, inference 37/9, gpu 41/11, cluster 35/10

npm --prefix site run build
# 265 page(s) built, Complete

node site/scripts/fig-overflow-census.mjs
# [fig-census] figures 1091 | violating texts 50 | figures 43
# zero 03-flashattention / fa3 / pingpong / tile entries; identical to Task-2/Task-3 baseline

node site/scripts/check-links.mjs
# 265 pages / 11003 internal references / OK

cd site && npx pagefind --site dist
# 203 pages / 137841 words / 1 language

node site/scripts/qa-chapter-geometry.mjs --expect=new --retries=0 \
  --out=site/qa/wf1-gpu-geometry-full.json
# expect=new 章=203 测量=406 尝试=406 重试=0 恢复=0 最终结构失败=0
# firstParagraphVisible=false=78 控制台错误=178 (pre-existing W-F0 debt)
# gpu 6.3 desktop + mobile: structuralFailures=[], consoleErrors=0, firstParagraphVisible=true

cd site && node scripts/qa-search-details.mjs --out=qa/wf1-gpu-search-details.json
# 检查=25 失败=0 未捕获异常=0 控制台错误=0

cd site && node scripts/qa-print-details.mjs --browser=chromium --out=qa/wf1-gpu-print-chromium.json
# 检查=18 失败=0 NOT_VERIFIED=0
cd site && node scripts/qa-print-details.mjs --browser=firefox --out=qa/wf1-gpu-print-firefox.json
# 检查=15 失败=0 NOT_VERIFIED=0

cd site && node scripts/qa-learning-figure.mjs \
  --route=/ai-infra-primer/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/ \
  --out=qa/wf1-gpu-task4-route.json
# checks=119 failures=0 (tile parameters + FA3 stepper, both layouts, keyboard, reduced motion, no-JS/print, dark, intermediate widths, neutral tag/reset, single summary label)
cd site && node scripts/qa-learning-figure.mjs \
  --route=/ai-infra-primer/inference/04-scheduling-and-batching/01-continuous-batching/ \
  --out=qa/wf1-gpu-inference-regression.json
# checks=38 failures=0
cd site && node scripts/qa-learning-figure.mjs --out=qa/wf1-gpu-dummy-regression.json
# checks=38 failures=0 runtimeBytes=9291

cd site && node scripts/qa-figure-palette.mjs --self-test   # PASS (bad pair fails as required)
cd site && node scripts/qa-figure-palette.mjs --mode light   # PASS
cd site && node scripts/qa-figure-palette.mjs --mode dark    # PASS
```

Freshness/build-order: `build:content` ran before `build`; the capture scripts additionally fail closed when the generated chapter is newer than the built page. The Task-2 `writeIfChanged` / STALE-DIST fixes remain green through the full suite and the real-route QA.

Geometry debt is reported, not hidden: **78** first-paragraph-not-fully-visible cases (37 desktop + 41 mobile) and **178** console-error measurements are the same pre-existing W-F0 baseline recorded in `docs/reviews/w-f/wf0-verification.md`; they are not new structural failures. GPU 6.3 contributes neither.

## Step 2 — interactive capture and assertions (`site/scripts/qa-wf1-gpu-capture.mjs`)

```bash
node site/scripts/qa-wf1-gpu-capture.mjs --out=site/qa/wf1-gpu-capture.json
# checks=67 failures=0 (Chrome 159.0.8154.112)
```

The script serves `site/dist` under `/ai-infra-primer`, refuses stale dist, and asserts at 1440×900 and 390×844:

### First screen (measured, scroll 0)

| Viewport | h1 | hook | §1 h2 | complete prose sentences | First paragraph | Document overflow |
| --- | --- | --- | --- | --- | --- | --- |
| 1440×900 | visible | visible | visible (top 501) | **5 complete** (sentence 1 ends `不是定理算错。`; sentence 2 ends `≈ 2.37 × 10⁶ 元素。` at bottom 713) | begins at 555, ends 964 — **not fully inside the fold** | 0 px |
| 390×844 | visible | visible | visible (top 506) | **2 complete** (sentence 2 ends at bottom **839 of 844**, near the fold) | begins at 588, ends 1311 — **not fully inside the fold** | 0 px |

Both figures are present (one parameters, one stepper); there is no horizontal document overflow. The capture now measures the text range of every `。`-terminated sentence and asserts **at least two complete sentences** are inside the viewport, not merely that the paragraph starts. The opening paragraph itself is long by design and is **not** fully visible; the mobile `差 14.2 倍` payoff is below the fold, while the desktop payoff is visible. These are measured facts, not overclaims.

### Default tile preset

- `data-active = tm128-tn64`.
- Panel text: `T_M=128 · T_N=64` (desktop) / `128×64` (mobile), `64 KiB`, `252 / 255`, `余 3`, `R_aux=28`, `可行`.
- Live summary: one `T_M=128 · T_N=64（书默认）` label followed by `FA2 配置…64 KiB…252/255…余 3`; the state prefix is no longer duplicated.
- Static `fig-tag` is state-neutral: `tile 预算：Q/K/V shared 三份与每线程 register 两条上限`. It contains no `64/227`, `252/255`, `T_M=128`, `64 KiB`, or `252`, so selecting 192×64 no longer leaves a default-only title above the updated panel. Reset restores the default panel/summary while the tag remains neutral.

### All four tile presets (desktop + mobile, real route)

| Preset | Shared | Registers / 255 | Verdict |
| --- | --- | --- | --- |
| `tm64-tn64` | 48 KiB (21%) | 140 / 255, 余 115 | 可行 |
| `tm128-tn64` | 64 KiB (28%) | 252 / 255, 余 3 | 可行 (register-bound) |
| `tm192-tn64` | 80 KiB (35%) | 364 / 255, 超限 109 | 不可行 (hatched over-limit segment) |
| `tm128-tn128` | 96 KiB (42%) | 348 / 255, 超限 93 | 不可行 (hatched over-limit segment) |

All four values were asserted in both the desktop and mobile pre-rendered panels and visually inspected.

### All five FA3 states (desktop + mobile, real route)

| State | Asserted text |
| --- | --- |
| `serial` | **SVG panel:** `559.6 ns`, `1119.0 ns`, `66.7%`, `74.8%`, `本教学设定`, `外部报告`, `空闲`. **Text-equivalent/live state label:** `串行对照（无重叠）` (the label is not repeated in the SVG summary after de-duplication). |
| `wg1-softmax` | `559.6 ns`, `1119.0 ns`, `66.7%`, `74.8%`, `softmax(n)`, `S+PV(n)` |
| `wg2-softmax` | `559.6 ns`, `1119.0 ns`, `66.7%`, `74.8%`, `softmax(n)`, `S+PV(n)` |
| `next-tile` | `S-GEMM(n)+PV-GEMM(n+1)`, `softmax(n)`, `IntraWGOverlap`, `wg_wait=-1` |
| `summary` | `66.7%`, `74.8%`, `对照非新测量`, `IntraWGOverlap`, `必要`, `不是 H100 硬件上限` |

The serial state shows WG2 idle (hatched) in its SFU phase; pingpong states keep exactly one TC lane and the complementary SFU/TC phases. `next-tile` uses the canonical `S-GEMM(n)+PV-GEMM(n+1)` pairing. Reset restores `wg1-softmax` and its live summary. Every live summary now carries its state label once (the stored summary no longer repeats the label). The overlap wording qualifies the omitted CUDA-core terms, marks 74.8% as an external report comparison, and states that overlap is necessary to exceed the serial teaching ceiling without attributing the whole residual to overlap or claiming a universal H100 ceiling.

### Reduced motion, no-JS, print, and built-page final text

- Reduced motion: tile has no play control and 4 text states; FA3 play disabled, 5 text states, manual next works, no SMIL in either figure.
- No-JS: closed details expose 0 textual states on screen; controls hidden; defaults `tm128-tn64` / `wg1-softmax`; mobile pre-renders selected.
- Print from closed details: `details.open === false` while all 4 tile and all 5 FA3 textual states become visible.
- Built-page final callouts: tile question `增大 tile 会先撞哪条资源上限？`, FA3 question `为什么串行执行到不了报告的 74.8%？`, state-neutral tile tag, FA3 visible tag/band `本教学设定串行上限 66.7% < 外部报告 74.8%`, canonical pairing 18 / swapped 0, final text values `64 KiB`, `252 / 255`, `559.6`, `1119.0`, `66.7%`, `74.8%`, `对照，非新测量`, and no stale `差额只能来自重叠` / universal-ceiling copy.
- Legacy anchors are byte-exact: tile `#sig-tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128` and FA3 `#sig-FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%`. The visible tile tag comes from a separate `visibleTitle` field, so the neutral copy does not change anchor generation.

## Step 3 — screenshots and evidence paths (all `site/qa/`, gitignored)

| Evidence | Path |
| --- | --- |
| New desktop first screen 1440×900 | `wf1-gpu-new-desktop-first-screen.png` |
| New mobile first screen 390×844 | `wf1-gpu-new-mobile-first-screen.png` |
| Default and four tile presets (desktop) | `wf1-gpu-capture-desktop-tile-{tm64-tn64,tm128-tn64,tm192-tn64,tm128-tn128}.png` |
| Default and four tile presets (mobile) | `wf1-gpu-capture-mobile-tile-{…}.png` |
| Five FA3 states (desktop) | `wf1-gpu-capture-desktop-fa3-{serial,wg1-softmax,wg2-softmax,next-tile,summary}.png` |
| Five FA3 states (mobile) | `wf1-gpu-capture-mobile-fa3-{…}.png` |
| Reduced motion | `wf1-gpu-new-reduced.png` |
| No-JS first screen | `wf1-gpu-new-nojs-screen.png` |
| Print from closed details | `wf1-gpu-new-print-{tile,fa3}-closed.png` |
| Capture report | `wf1-gpu-capture.json` (+ `wf1-gpu-capture.log`) |
| Route/search/print/geometry JSON | `wf1-gpu-task4-route.json`, `wf1-gpu-search-details.json`, `wf1-gpu-print-{chromium,firefox}.json`, `wf1-gpu-geometry-full.json` |

## Step 4 — old/new comparable full-page evidence

New full-page captures were produced with the same chunk-and-stitch method used for the prepared old baseline:

```bash
node site/scripts/qa-wf1-gpu-new-full-capture.mjs --expect-branch=$(git rev-parse HEAD)
# fails closed on generated-vs-dist mtime, non-200, or wrong learning-figure counts
# validates current HEAD is a descendant of Task 4 base 9b8377a
# validates old metadata baselineSha === 7aadeb7
# desktop 1440x25362, 29 chunks, status 200, errors 0, stepper=1 parameters=1
# mobile  390x40806, 49 chunks, status 200, errors 0, stepper=1 parameters=1
# metadata → site/qa/wf1-gpu-new-capture.json (taskBaseSha + branchSha recorded)
# merged   → site/qa/wf1-gpu-old-new-capture.json
```

| Side | Viewport | Page size | Learning figures | Errors | Evidence |
| --- | --- | --- | --- | --- | --- |
| old (`7aadeb7`) | 1440×900 | 1440×26890 | 0 | 0 | `wf1-gpu-old-desktop-full.png` |
| old (`7aadeb7`) | 390×844 | 390×44163 | 0 | 0 | `wf1-gpu-old-mobile-full.png` |
| new (Task 4 HEAD; exact SHA in JSON) | 1440×900 | 1440×25362 | 1 parameters + 1 stepper | 0 | `wf1-gpu-new-desktop-full.png` |
| new (Task 4 HEAD; exact SHA in JSON) | 390×844 | 390×40806 | 1 parameters + 1 stepper | 0 | `wf1-gpu-new-mobile-full.png` |

Old/new height deltas: desktop **−1528 px**, mobile **−3357 px**; document scroll width unchanged (1440 and 390). Height changes reflect the new pilot layout and are not a quality metric. `wf1-gpu-new-capture.json` records `taskBaseSha` and the exact `branchSha` at capture time (inspect the JSON; no SHA is hardcoded here), and zero capture errors. The script's meaningful pins are the Task-base ancestor check and the old-baseline `7aadeb7` check; `--expect-branch=$(git rev-parse HEAD)` is a self-check, not an independent pin.

Capture limitations, stated honestly:

- Tall pages (>8192 CSS px) repeat content in Chromium `fullPage` screenshots, so both sides were captured as viewport-height scroll chunks and stitched with `sharp`. Sticky site chrome was made static and the fixed reading-progress bar hidden for the stitched frames; content layout is otherwise unchanged. The captures are comparable but not pixel-identical to a live scroll.
- The prepared baseline notes record a pre-existing old-mobile KaTeX horizontal-overflow condition. The old capture's own document metrics report `scrollWidth = clientWidth = 390` (no page-level overflow), so this is a localized formula/scroll condition, not introduced by this pilot and **not repaired** here.
- The old page has no learning figures (`learningSpecCount = 0`, `stepperCount = 0`); the new page has `learningSpecCount = 2`, `stepperCount = 1`, `parametersCount = 1`.

## Step 5 — cold readers, old/new rubric, and independent reviews (RUN)

All three cold readers ran in fresh, source-blind contexts under the controller (no source Markdown or writer notes). The specialist reviewers read the source/code and evidence as required. The logs are complete. This document records their outcomes without claiming causal learning gains.

### New-page cold readers (two, fresh context)

| Reader | Log / page | Q1 shared vs registers | Q2 `R_aux=28` / 192×64 = 364 regs / 80 KiB | Q3 serial 66.7% vs overlap | Q4 idealized σ=g, no-L2, B200 parity | Q5 online softmax exactness |
| --- | --- | --- | --- | --- | --- | --- |
| Reader 1 (normal page) | `.superpowers/.../cold-reader-1.md`; desktop 1440×900 + mobile 390×844 | Correct | Correct, including printed 80 KiB | Correct; distinguishes cross-WG overlap | Correct locations (§6 table/prose, §7 parenthetical); notes FA4 is collapsed | Correct algebraic exactness; notes non-bit-exact hardware rounding |
| Reader 2 (figure-only) | `.superpowers/.../cold-reader-2.md`; two heroes only | Correct | Correct | Correct | **Not derivable** — §6/§7 scope boundary | **Not derivable** — §2 scope boundary |

Reader 2's Q4/Q5 are **legitimate scope boundaries, not failures**: the figure-only view contained only the §3 tile hero and §5 FA3 hero. The reader explicitly refused to import hidden premises from outside the figure-only view, which is the correct behavior. The heroes were **not** expanded with σ/no-L2/B200/online-softmax content. Q1–Q3 are the figure-only scope.

### Old-page reader and same-rubric comparison

Rubric (applied identically after the logs were read; 0 wrong/missing, 1 partly correct, 2 correct and complete): old **9/10**, new **10/10**. The only difference is Q2: the old page printed 364 but not 80 KiB, so the old reader had to substitute into equation (4); the new §3 hero prints both in the same state. Q1, Q3, Q4, Q5 are 2/2 on both sides.

| Arm | Log | Q1 | Q2 | Q3 | Q4 | Q5 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old fixed baseline `7aadeb7`, :4323 | `.superpowers/.../cold-reader-old.md` | 2 | 1 | 2 | 2 | 2 | **9 / 10** |
| New page, :4321 | `.superpowers/.../cold-reader-1.md` | 2 | 2 | 2 | 2 | 2 | **10 / 10** |
| New figure-only scope test | `.superpowers/.../cold-reader-2.md` | 2 | 2 | 2 | scope | scope | not scored |

Comparison record: `.superpowers/.../old-new-teaching-comparison.md` (dated 2026-12-21; reader logs predate errata commit `8e0fb10`). Limitations retained: different agents, **n=1 per side**, no real-user research, no causal-gain claim, old reader was 1440-only, and **Q3 was answered on the pre-errata page** (the later errata qualified the ceiling wording but did not change the 66.7% math); **Q4–Q5 source wording is unchanged**, so those answers are within reader variance rather than evidence of a page fix. Do not claim all of Q3–Q5 were unchanged after the errata. The old desktop dossier dominates the first screen and the old mobile screen does not reach §1; the new page puts §1 plus two complete sentences on both first screens (mobile second sentence near the fold), while the mobile 14.2× payoff remains below the fold.

### Independent specialist reviews (initial reports + scoped re-review CLEAN)

| Review | Log | Initial verdict | Scoped re-review |
| --- | --- | --- | --- |
| Teaching | `.superpowers/.../teaching-review.md` | No S1; three S2 (tile tag, overlap overclaim, stale verification status); physical-object sequencing and W-E voice pass; first-screen requirement passes | **CLEAN** |
| Factual | `.superpowers/.../factual-review.md` | No S1; no chapter numeric/formula error; S2 capture-guard and stale-reader-status findings | **CLEAN** |
| Engineering | `.superpowers/.../engineering-review.md` | No S1; no S1/S2 in product code; one S2 full-page capture guard | **CLEAN** |

The scoped re-reviews independently confirmed the exact tile/FA3 `data-fig` anchors on the built page, the qualified FA3 visible band/aria, the full-capture fail-closed guard/counts/SHA pins, and the fresh-build evidence rather than inherited logs.

### S2 findings and closures in this round

| ID | Finding | Closure |
| --- | --- | --- |
| S2-1 | New full-page capture lacked STALE DIST, HTTP 200 and figure-count assertions, and SHA validation | Added generated-vs-dist guard, `status===200`, `learningSpec=2 / stepper=1 / parameters=1`, Task-base ancestor check, old-baseline SHA check, and recorded `branchSha`. |
| S2-2 | Static tile `fig-tag` kept default numbers after selecting 192×64 | Tag is now state-neutral via a separate `visibleTitle` (`tile 预算：Q/K/V shared 三份与每线程 register 两条上限`) while the exact legacy title/anchor is preserved; route/capture QA prove 192×64 has no `T_M=128`/`64 KiB`/`252`, reset restores the default panel/summary, and both tile/FA3 `data-fig` anchors are byte-exact. |
| S2-3 | Overlap prose overclaimed causality and a universal H100 ceiling | Separate factual errata commit `8e0fb10`; see `docs/reviews/w-f/gpu-06-03-errata-overlap-scope.md`. Formulas/numeric identities unchanged; gate remains green. |
| S2-4 | Verification still said readers/reviews NOT RUN and had no rubric | This section records complete logs, paths, old 9/10 vs new 10/10, and the limitations. |

No S1 was found. The implementation closure is recorded here and the three specialist scoped re-reviews are **CLEAN**; no open S1/S2 remains.

### Deferred S3 / accepted scope boundaries (still visible)

- `R_aux` sensitivity check (the 192 rejection survives `R_aux=0`, but the page does not print that check).
- Exact-algebra vs hardware-rounding qualifier in the main text (reader variance; not changed by the pilot).
- Unexplained `+1024` shared-occupancy term.
- no-L2 vs `σ=1` proximity in §6.
- FA3 default opens on phase A rather than serial (deliberate plan pin).
- Duplicate/default ARIA conclusions (figure-only medium was a screenshot; aria-label disclosure not exercised).
- Stitched-capture sticky-chrome limitation; old-mobile KaTeX overflow; freshness-test serial-lane/full-dist isolation.
- Premises in prose rather than on the heroes and the collapsed FA4 reference are correct behavior, not gaps.

## Browser and environment limitations

- Chrome (`channel: 'chrome'`, 159.0.8154.112) exercised geometry, both interactive figures, keyboard, reduced motion, no-JS, print, search, and captures. The palette check is **Node-only** (`qa-figure-palette.mjs` reads `tokens.css`), not a Chrome run.
- Firefox (Playwright build) ran the print/details gate, which hardcodes the GPU 6.3 route and includes a no-JS phase: **15 checks / 0 failures**. The interactive learning figures, their keyboard controls, and their no-JS fallback were **not verified in Firefox**.
- WebKit/Safari was not run: **NOT VERIFIED**.
- The no-JS print visibility check uses Chrome print-media emulation; the Chromium JS arm additionally performs a real `page.pdf()` round-trip. This is not a full PDF/browser print matrix.

## Explicit non-authorization

This checkpoint prepares evidence only. It does **not** authorize W-F2 calibration, W-F3 rollout, any other chapter change, a global CSS change, a push, or a merge. The controller must obtain both rendered-pilot reviews from the user before any further rollout decision.
