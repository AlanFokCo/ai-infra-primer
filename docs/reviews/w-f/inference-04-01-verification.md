# inference 4.1 continuous batching — W-F1 Task 3 verification evidence

- Status: Task 3 + independent-review fix rounds 1–2 complete. Commits `ec3556f`, `141f2e9`, `fce3c96`; this evidence-closing pass is documentation/setup only. Teaching round 1, factual round 2, and engineering round 2 are **CLEAN**; no open S1/S2. No push.
- Branch: `wf/learning-experience`
- Task 3 BASE: `c90848e5b05708b8b2ccb6b7bfc46e27aa3214ee`
- Current HEAD at this pass: `fce3c96`; the evidence-closing commit is the commit containing this updated file (its SHA is assigned at commit time; published history is not amended).
- Fixed conservation baseline: `7aadeb7a0d811a236cf440fa2574dd157828721a`
- Verification date: 2026-12-20
- Scope: inference `04-scheduling-and-batching/01-continuous-batching` pilot only; no other chapter content changed. One global `≤30rem` chapter-head spacing rule affects all chapters on narrow phones; the full 203×2 geometry gate is clean. No new dependency, rollout, or push.

This document records actual commands and limitations. It does not authorize W-F2/W-F3.

## Review verdicts and round-2 engineering finding

- **Teaching review (round 1): CLEAN.** No S1; S2 findings closed. W-E cross-style verdict PASS with the fixes.
- **Factual review (round 2): CLEAN.** No S1/S2; independently recomputed `17/32`, `960/4096`, `1/η`, padding, fences, caveats, and the rebuilt callout. Three S3 residuals were sent back and are fixed in the docs (ledger 4:14→4:17 narrative, `ΣT_o,i`/B caveat wording, S2-vs-S3 closure language).
- **Engineering review (round 2): CLEAN.** Round 1 found verification-baseline S2-7 plus S3s; round 2 found the stale-dist S2 below and confirmed closure after the correct-order rebuild. Independent checks: rebuilt callout lines `633.4`/`512.8` ≤ 720; full gate `203 chapters / 406 measurements / 0 structural failures / 0 retries`; pre-existing debt unchanged at `78` first-paragraph and `178` console-error cases.

### Engineering round-2 root cause: stale dist, not figure overflow

Observed on the round-1 build:

- Built `site/dist/.../01-continuous-batching/index.html` mtime `20:58:03`; generated chapter `site/src/generated/chapters/.../01-continuous-batching.md` mtime `20:58:09`.
- Built page contained the **old long** selective-batching callout; its first line measured `x=48, width=687.6, right=735.6` against `viewBox` width 720.
- `fig-check` (direct figure source render) already fit because it bypassed generated content.

Root cause: `build-content.mjs` bakes registered figures (including this callout) into generated Markdown. An edit to `inference-part04.mjs` requires `build:content` *before* `astro build`. The round-1 sequence ran `build:content` at `20:56:35`, edited the figure at `20:57:34`, then ran only `npm run build` at `20:58:03`. Later, `npm test` ran `build-content.test.mjs`, regenerating generated Markdown at `20:58:09`. Capture and route QA then served the stale dist built from the long callout.

Round-2 correction (no figure change to hide the bug):

1. `npm --prefix site run build:content && npm --prefix site run build` in that order; verified generated `21:12:22` ≤ dist `21:12:52`.
2. Built-page bbox after rebuild: first line `right=633.4`, second `right=512.8`, both ≤ 720; text is the final short callout.
3. `qa-wf1-pilot-capture.mjs` now fails closed when generated Markdown is newer than dist, and asserts the built callout is the final short version and fits `viewBox` 720 on the actual page.

## Figure map

| Figure | Anchor | Presentation | Workload / role |
| --- | --- | --- | --- |
| `staticVsContinuous` | `replacesBlock:0` | `hero` | Mini-only interactive stepper. Shared compute `site/scripts/lib/figures/learning/continuous-batching.mjs`; states `iter-0…iter-8`; default `iter-3`; desktop + mobile SVGs and all nine textual states pre-rendered at build time. R1–R4 = 2/4/3/8 token; R5 arrives at iter3. `17/32` is iter-8-only static accounting over R1–R4 (R5 excluded). |
| `orcaIteration` | `afterHeading /^## 2\. /` | `reference` | Orca loop, FCFS service order, max-token reservation. |
| `selectiveBatching` | `replacesBlock:1` | `support` | 7-token Split/Attention/Merge, weight-traffic comparison, conditional attention equivalence. |
| `stepLoop` | `replacesBlock:2` | `support` | waiting/running set and schedule → execute → update loop. |

Automatic figures: **0**. `source-only`: **0**. Duplicate registrations: **0**. The pilot page contains exactly one `.fig-learning[data-learning-kind="stepper"]`.

## Cold-reader logs (initial Task 3)

Two fresh-context readers ran before this fix round. Full logs: `.superpowers/sdd/2026-12-14-wf1-inference-continuous-batching-pilot/cold-reader-1.md` (full page) and `cold-reader-2.md` (figure-only).

| Reader | Q1 R5 at iter3 vs static | Q2 why mini cannot total 23.4% / named workload | Q3 three assumptions for 1/η | Q4 attention/KV normalization | Confusions recorded |
| --- | --- | --- | --- | --- | --- |
| Reader 1 (full page) | Correct | Correct: mini 17/32; aggregate 8× (7×64+512) gives 960/4096≈23.4% | Correct three assumptions; noted the opening “先给结论” named only two | Correct, including the “不加隔离 mask” condition | `重置` returned to iter3; `空转` vs `未揭示` both dashed; Proposition 2 wording broader than its counterexample |
| Reader 2 (figure-only) | Correct | Not derivable from hero: it points to §1 静态例 but does not name the aggregate workload | Not derivable from hero | Not derivable from hero | Same reset and idle/future confusions; later noted KVs are absent from the hero |

Figure-only adjudication: Q2–Q4 are legitimate scope boundaries, not wrong answers. The hero stays scoped to R5/static-vs-continuous; aggregate/gain/attention teaching remains in §1/§3/§4 prose. The normal-page reader answered all four correctly.

## Independent-review initial findings and implemented fixes

Full reports: `.superpowers/sdd/2026-12-14-wf1-inference-continuous-batching-pilot/{teaching,factual,engineering}-review.md`; consolidated: `task-3-review.md`. No S1. **All seven S2 are closed by the three clean gates.** S3 status is mixed: the closed items are listed below; the deferred list remains open and visible. **Do not read “S3” here as all closed.**

| ID | Finding | Implemented fix | Verification |
| --- | --- | --- | --- |
| S2-1 | Unconditional attention-merge claim was false | 命题 2, 总结, summary table, and the `selectiveBatching` callout now condition changed output on **不加隔离 mask** and state that an explicit block-diagonal/varlen mask preserving each sequence's visible set makes batched attention equivalent. | Gate + focused tests; rendered support figure inspected (`site/qa/figs-inference-part04/fig-2.png`). |
| S2-2 | Occupied-idle and future cells shared a misleading dashed encoding | `iterCell('idle')` now uses a muted `--fig-data-fill-strong` fill plus a diagonal hatch (non-color secondary cue); future is a very faint outline (`opacity 0.32`); legend and textual equivalents say `空转（占用）`. | New focused test; palette light/dark PASS; desktop + mobile renders inspected. |
| S2-3 | `1/η` conclusion omitted 等步时近似 | The “先给结论” sentence now names 同一有用 token 产出量、同一 batch 内请求数、饱和到达、等步时近似、只算 decode. | Gate/lint; prose read. |
| S2-4 | `重置` returned to iter-3, not iter-0 | Generic control renamed `回到默认`; default remains `iter-3`; no second timeline. | Emitter test, route QA label check, capture screenshot. |
| S2-5 | Mobile 390×844 cut the second prose sentence at the fold | Narrow-phone (`max-width: 30rem`) chapter-head spacing tightened: head/breadcrumb/subtitle/ledger margins, hook margin, reference-layer padding, and h2 bottom margin. Desktop rules untouched. | Committed capture asserts the first **two prose blocks are fully inside** 390×844; geometry still passes. |
| S2-6 | 120-step example could read as eight-request completion latency | The §4 example now states 120 steps is the saturated steady-state equivalent step count for 960 useful tokens with later arrivals refilling freed slots, not the completion latency of the same eight requests; a new prose block after display (4) states the comparison is same useful-token output and same B with a non-empty waiting queue. | Gate/lint. **Constraint:** the symbol paragraph after display (4) is byte-pinned by the fixed gate (`display symbol-table attachment changed` on any edit), so the clarification is immediately after it rather than inside it. Formulas/numbers unchanged. |
| S2-7 | Verification falsely claimed no baseline artifact existed | Corrected: `site/qa/fig-review-inference/t027-norm-t3500.png` (+ `index.json` i:27) is the 2026-11-23 pre-pilot interim mixed-workload crop; `site/qa/figs-inference-part04/fig-0.png` was the pre-Task-3 mini render (11/12 with `仅 R1–R4`, old idle encoding). A matched pre-W-F1 **full-page** capture was absent before this closing wave and is now supplied by the new old/new captures. | `site/qa/wf1-pilot-before-fig0-c90848e.png` regenerated from HEAD `c90848e` after this round's `fig-check` overwrote `fig-0.png`; byte size 175239 matches the review-era artifact. |

S3 status — closed (confirmed by the clean gates):

- Stale “ASCII 重绘 / 三种浪费” sentence replaced with rendered-SVG wording (“空转与队头阻塞的时间线对照如上…图例见 SVG”).
- Intermediate useful/idle counts carry the same revealed-window qualifier as the ratio; the accounting line groups scope + useful + idle + ratio.
- The previously vacuous `check(..., true)` after print wait now measures `open` and `visibleText === 9` and asserts them.
- Capture moved from `/tmp/wf1/capture.mjs` to committed `site/scripts/qa-wf1-pilot-capture.mjs` with deterministic paths, a full `checkLog`, try/finally cleanup, and a stale-dist mtime guard.
- Leakage wording narrowed to **no aggregate numeric values** (`23.4`, `960/4096`, `4.27`, bare `960`/`4096`); the intentional scope pointer `聚合利用率属另一组 workload（§1 静态例）` is disclosed, not denied.
- Ledger 4:17 comparison-block identity, C7/C9 ranges, and `ΣT_o,i`/B caveat wording synced; proof sketch says `不加隔离 mask 时`.

S3 deferred / explicitly out of this wave (still open; not claimed closed): pinned `同一 workload` residual with immediate disambiguation; scoped re-review artifact locations; persistent completion outlines; static R5 row column alignment; pre-arrival annotations; optional aggregate workload naming in the figure-only pointer; desktop/mobile ARIA duplication; **`1561` tokens/s rounding from displayed `0.62 s`**; double raw-parse cost; dual-location overlap premise. No new implementation redesign in this wave.

Out-of-scope S3 notes for final review:

- Route QA reads `site/dist` but has no generated-vs-dist freshness guard; only the committed capture script fails closed on a stale dist.
- Capture pass-time bbox values are asserted (`≤ 720`) but not written into the JSON on success; the exact `633.4`/`512.8` numbers come from a separate one-off built-page measurement.
- The capture’s “final short callout” check couples to exact copy substrings; a future copy edit must update both figure and assertion.
- The ≤30rem chapter-head CSS is global. The full 203×2 gate is clean (`0` structural failures, `0` retries), but the debt counts (`78` first-paragraph, `178` console errors) remain the pre-existing W-F0 baseline.

## Step 1 — fixed-base gate, lint, tests, build, figure/browser QA

All commands from `/Users/alanfok/ai-infra-primer`:

```bash
python3 scripts/wf-gate.py inference/04-scheduling-and-batching/01-continuous-batching.md \
  --base 7aadeb7a0d811a236cf440fa2574dd157828721a \
  --ledger docs/reviews/w-f/inference-04-01-continuous-batching.md
# GATE OK (fixed base 7aadeb7a…), exit 0

bash scripts/lint-chapter.sh inference/04-scheduling-and-batching/01-continuous-batching.md
# LINT OK, exit 0

npm --prefix site test
# tests 120 / pass 120 / fail 0

cd site && node --test tests/continuous-batching-learning.test.mjs tests/learning-figure.test.mjs \
  tests/figure-workloads.test.mjs tests/learning-details.test.mjs tests/wf-inference-pilot.test.mjs
# tests 58 / pass 58 / fail 0

python3 -m pytest scripts/test_wf_gate.py -q
# 28 passed

npm --prefix site run build:content
# 203 chapters / 49 Parts (inference 37/9)

npm --prefix site run build
# 265 pages, Complete

node site/scripts/fig-overflow-census.mjs
# figures 1091 | violating texts 50 | figures 43; pilot figure absent from violations

cd site && node scripts/qa-figure-palette.mjs --mode light   # PASS
cd site && node scripts/qa-figure-palette.mjs --mode dark    # PASS

cd site && node scripts/fig-check.mjs inference-part04
# 25 figures rendered; selective-batching callout inspected for overflow/clipping

node site/scripts/check-links.mjs
# 265 pages / 11003 internal references; OK

cd site && npx pagefind --site dist
# 203 pages / 137793 words

node site/scripts/qa-chapter-geometry.mjs --expect=new \
  --chapters=inference/04-scheduling-and-batching/01-continuous-batching --retries=0 \
  --out=site/qa/wf1-pilot-geometry.json
# desktop 1440×900 ok; mobile 390×844 ok; 2 measurements / 0 retries / 0 structural failures / 0 console errors

node site/scripts/qa-chapter-geometry.mjs --expect=new \
  --out=site/qa/wf-geometry-wf1-round2.json
# full gate after fresh build: 203 chapters / 406 measurements / 0 retries / 0 structural failures
# firstParagraphVisible=false=78 and consoleErrorCount=178 are the pre-existing W-F0 debt, not new failures

cd site && node scripts/qa-search-details.mjs --out=qa/wf1-search-details.json
# 25 checks / 0 failures / 0 uncaught / 0 console errors

cd site && node scripts/qa-learning-figure.mjs \
  --route=/ai-infra-primer/inference/04-scheduling-and-batching/01-continuous-batching/ \
  --out=qa/wf1-pilot-learning.json
# checks=38 failures=0; includes closed-details print checks and 回到默认 label check

cd site && node scripts/qa-learning-figure.mjs --out=qa/wf1-pilot-learning-dummy.json
# dummy regression preserved: checks=38 failures=0 runtimeBytes=9291

cd site && node scripts/qa-print-details.mjs --browser=chromium --out=qa/wf1-print-chromium.json
# Chrome 159.0.8154.112: 18 checks / 0 failures
cd site && node scripts/qa-print-details.mjs --browser=firefox --out=qa/wf1-print-firefox.json
# Firefox 159.0: 15 checks / 0 failures
```

Geometry transparency: during round 1, the first geometry invocation failed the desktop attempt with a 20 s `page.goto` harness timeout while two preview servers were live on 4321/4322. Both were killed and one clean preview restarted on 4321; the rerun passed. The round-2 full gate ran on one clean preview: 203 chapters / 406 measurements / 0 retries / 0 structural failures, with the same 78 first-paragraph and 178 console-error debt as W-F0.

## Step 2 — rendered before/after evidence

### Baseline artifacts (corrected)

- `site/qa/fig-review-inference/t027-norm-t3500.png` and `index.json` entry `i:27`: 2026-11-23 audit crop of `04-scheduling-and-batching/01-continuous-batching#block0` showing the **interim mixed-workload** pre-pilot figure. This is the pre-pilot before-state.
- `site/qa/figs-inference-part04/fig-0.png`: pre-Task-3 mini render (ratio `11/12（仅 R1–R4）`, old empty-outline idle encoding), cited by the engineering review at 20:21. This round's `fig-check` overwrote it at 20:57 with the after render. A byte-size-matching pre-Task-3 render was regenerated from committed HEAD `c90848e` in an isolated temp worktree and preserved as `site/qa/wf1-pilot-before-fig0-c90848e.png`.
- A matched **pre-W-F1 full-page** before/after capture was absent before this closing wave and is now supplied by `site/qa/wf1-old-{desktop,mobile}-full.png` / `wf1-new-{desktop,mobile}-full.png`; no baseline was fabricated.

### Committed reproducible capture

```bash
node site/scripts/qa-wf1-pilot-capture.mjs --out=site/qa/wf1-pilot-capture.json
# checks=36 failures=0 (Chrome 159.0.8154.112); JSON contains all 36 names
```

It serves `site/dist` under `/ai-infra-primer`, refuses a dist older than generated Markdown, and asserts, at 1440×900 and 390×844:

- First section heading visible; §1's **two specific opening paragraphs** (`先看 mini timeline…`, `R5 在 iter3 到达…`) are fully inside the viewport (mobile fix).
- The built `selectiveBatching` callout is the final short version and both measured lines fit `viewBox` 720 (after: 633.4 / 512.8; before: 735.6).
- Default stepper state `iter-3`; no horizontal overflow.
- Exactly 20 `[data-caveat-id]` premises CSS-visible, 0 inside `<details>`.
- Stepper text and serialized spec contain no aggregate numeric values: `23.4`, `4.27`, and bare `960`/`4096` are all checked; textual equivalents closed by default.
- Aggregate static example contains `960`, `4096`, `23.4%` and has no `.fig-learning` ancestor.
- Reduced motion: play disabled, manual switching works, 9 text states, no SMIL.
- No-JS: iter-3, controls hidden, closed details show 0 text states; print media shows all 9 with `details.open === false`.

Evidence paths (all `site/qa/`, gitignored):

| Evidence | Path |
| --- | --- |
| Pre-pilot interim figure crop (2026-11-23) | `site/qa/fig-review-inference/t027-norm-t3500.png` |
| Regenerated pre-Task-3 mini render | `site/qa/wf1-pilot-before-fig0-c90848e.png` |
| Current part04 figure renders | `site/qa/figs-inference-part04/fig-0.png` … `fig-24.png` |
| Desktop/mobile first screen | `site/qa/wf1-pilot-{desktop,mobile}-first-screen.png` |
| Desktop/mobile default iter-3 | `site/qa/wf1-pilot-{desktop,mobile}-iter3.png` |
| Aggregate static example (view + element) | `site/qa/wf1-pilot-{desktop,mobile}-aggregate{,-view}.png` |
| Reduced motion | `site/qa/wf1-pilot-{desktop,mobile}-reduced.png` |
| No-JS closed screen | `site/qa/wf1-pilot-{desktop,mobile}-nojs-screen.png` |
| Print from closed details | `site/qa/wf1-pilot-{desktop,mobile}-print-closed.png` |
| Capture JSON | `site/qa/wf1-pilot-capture.json` |
| Geometry / route / search / print JSON | `site/qa/wf1-pilot-geometry.json`, `wf1-pilot-learning.json`, `wf1-search-details.json`, `wf1-print-{chromium,firefox}.json` |

Logs: `/tmp/wf1/*.log` (ephemeral; all commands above are reproducible). Round-2 full geometry JSON: `site/qa/wf-geometry-wf1-round2.json`.

## Ratio and encoding evidence

- iter-3 `11/12`, iter-5 `14/20` labels carry `截至当前已揭示窗口，R1–R4`; useful/idle counts carry the same scope.
- iter-8 `17/32` is labelled `R1–R4 全程`; no earlier state reports `17/32`.
- Occupied-idle: muted fill + diagonal hatch; future: very faint empty outline. Legend and text equivalents state `空转（占用）`. Palette validator passes light/dark; desktop/mobile renders inspected.
- Reset control text is `回到默认`; default state remains `iter-3`.

## Browser / environment status

- **Chrome** (`channel: 'chrome'`, 159.0.8154.112): geometry, route interaction, no-JS, reduced-motion, print, capture, palette, search all pass.
- **Firefox** (Playwright 159.0): generic W-F0 print/details gate passes 15/15. The pilot route itself was **not** exercised in Firefox; pilot-route Firefox behavior is **NOT VERIFIED**.
- **WebKit/Safari**: not run; **NOT VERIFIED**.

## Step 3 / Step 4 status

- Cold readers: **RUN** (two readers; logs summarized above). The normal-page reader answered all four; the figure-only reader correctly reported Q2–Q4 as not derivable from the isolated hero. Figure-only scope adjudication accepted; no topic was added to the hero.
- Independent reviews: teaching round 1 **CLEAN**, factual round 2 **CLEAN**, engineering round 2 **CLEAN**; no open S1/S2. Round-2 engineering closure covers the stale-dist build-order fix, rebuilt callout `633.4`/`512.8`, and full `406/406` geometry with unchanged `78`/`178` debt.

## Working tree at finalization

Code/chapter work is committed in `ec3556f` and `141f2e9`. This final pass is documentation-only (verification, ledger errata notes, gitignored task report); no chapter, figure, runtime, test, or build change.

## Final whole-branch review — old/new teaching comparison (phase A setup)

Baseline rendered at fixed SHA `7aadeb7a0d811a236cf440fa2574dd157828721a` in an isolated worktree (`$CLAUDE_JOB_DIR/tmp/wf1-base-7aadeb7`), current branch HEAD untouched. Baseline build log: `site/qa/wf1-final-baseline-build.log` (265 pages, Complete). Old page is served by the baseline preview on port 4323:

- URL: `http://localhost:4323/ai-infra-primer/inference/04-scheduling-and-batching/01-continuous-batching/`
- Preview process/task: PID `63636`, background task `b74tijouk`; log `site/qa/wf1-final-baseline-preview.log`. The preview was stopped after capture; the baseline worktree and all old/new evidence are retained for the final reviewer.

Comparable full-page evidence (`site/scripts/qa-wf1-old-new-capture.mjs`, Chrome 159.0.8154.112):

| Side | Viewport | Page size | Stepper present | Evidence |
| --- | --- | --- | --- | --- |
| old (`7aadeb7`) | 1440×900 | 1440×17577 | no | `site/qa/wf1-old-desktop-full.png` |
| old (`7aadeb7`) | 390×844 | 390×26286 | no | `site/qa/wf1-old-mobile-full.png` |
| new (`fce3c96` + this pass) | 1440×900 | 1440×17419 | yes | `site/qa/wf1-new-desktop-full.png` |
| new (`fce3c96` + this pass) | 390×844 | 390×26192 | yes | `site/qa/wf1-new-mobile-full.png` |

Capture metadata: `site/qa/wf1-old-new-capture.json`. No baseline was fabricated; the old page is the actual fixed-SHA build.

### Fresh old-page reader and same-rubric score — COMPLETE

Fresh-context Chrome reader log: `.superpowers/sdd/2026-12-14-wf1-inference-continuous-batching-pilot/cold-reader-old.md`. Independent teaching comparison: `old-new-teaching-comparison.md`. Same four questions, one explicit 0/1/2 rubric applied identically; no weight tuning after answers.

| Rubric item | Old reader | New normal reader (`cold-reader-1.md`) |
| --- | --- | --- |
| Q1 R5 iter3 vs static | **2** | **2** |
| Q2 mini 23.4% / named workload | **2** | **2** |
| Q3 three 1/η assumptions | **2** | **2** |
| Q4 attention/KV normalization | **2** | **2** |
| **Total** | **8/8** | **8/8 — tie** |

No score-superiority, causal, or real-user claim. The new normal log **predates the final S2 fixes**, so it is not a fresh post-fix reader and cannot establish post-fix superiority.

Presentation/learning-path comparison (visually evidenced, not measured benefit):

- **Old:** aggregate/formula first, static composite figure at §1 end; figure title implies η=23.4%/4.27× while drawn rows are R1–R4 (17/32), requiring the reader to infer workload separation; no stepper; mobile first screen dominated by expanded metadata and aggregate prose.
- **New:** mechanism-first mini example → hero stepper → static definition → explicitly separated aggregate example; workload reconciliation in text and figure; 9-state stepper with text equivalents; mobile first screen shows hook, §1 heading, and both opening paragraphs; the hero follows below the fold.
- **Unchanged:** four reference/support figure roles and anchors.

Independent teaching verdict: **the V2.1 old-render comparison requirement is closed**, with the stated limitations (n=1 per side, different agent readers, content tie 8/8, new log pre-fix).

### Fresh final-dist link/Pagefind evidence

```bash
node site/scripts/check-links.mjs
# 265 pages / 11003 internal references / OK
cd site && npx pagefind --site dist
# 203 pages / 137793 words
```

These replace the pre-corrective-build links/pagefind evidence. Timestamped logs: `site/qa/wf1-final-links-20261220-214654.log`, `site/qa/wf1-final-pagefind-20261220-214655.log`.
