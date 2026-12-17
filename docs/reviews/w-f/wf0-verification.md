# W-F0 foundation verification

## Gate result and fixed references

- **W-F0 documented verification gate: CLOSED on complete fresh-browser shard+retry geometry coverage.** This is not a claim that the monolithic geometry runner passed; all four monolithic attempts failed as detailed below. The controller must independently review the runner-reliability concern before W-F1.
- Branch: `wf/learning-experience`. Implementation BASE/HEAD for this verification: `a70658f3e6447c2c19494d46641fa2b1eec2d28c`.
- Fixed conservation baseline: `7aadeb7a0d811a236cf440fa2574dd157828721a` (`qa/wf-baseline.json`).
- Environment: Node `v24.15.0`, npm `11.12.1`, Python `3.9.12`, local Chrome `158.0.8127.91`.
- The two pre-existing Astro previews were reused; no preview or user Chrome process was stopped. No browser was downloaded.

## 1. Content, fixed-base and site suites

```bash
for dim in models training inference gpu cluster; do
  for f in $(git ls-files "$dim/**/*.md"); do
    bash scripts/lint-chapter.sh "$f" || exit 1
  done
done
python3 -m unittest scripts/test_wf_gate.py -v
npm --prefix site test
npm --prefix site run qa
```

Results, all from fresh Task 7 runs:

| Check | Result |
| --- | --- |
| Chapter lint | **203/203 LINT OK**: models 51, training 39, inference 37, GPU 41, cluster 35. |
| `scripts/test_wf_gate.py` | **22/22 PASS**, including loss visible after later commits against the fixed base and real fixed-baseline loading. |
| Full Node suite | **83/83 PASS**, 0 fail/skipped. This includes workload labels, marker/orphan/fence fail-closed behavior, source-without-registration failure, metadata/reference presentation, learning dispatch and legacy byte compatibility. |
| Content/Astro build | Exit 0; 203 chapters/49 Parts; **265 pages built** in 583.07s. |
| Pagefind 1.6.0 | **203 pages / 137744 words** indexed. |
| Internal links | **265 pages / 11003 references**, `check-links OK`. |
| Screenshot QA | **114** `[qa] ... ok` checks; `[qa] 全部通过`. |

The only build warnings were the pre-existing Shiki plaintext fallbacks: `cuda` twice and `promql` once. No new build warning was introduced.

Representative images were opened and inspected: `site/qa/desktop-ch-attention.png`, `mobile-ch-attention.png`, `wf-task4-search-hit.png`, `wf-task4-search-fallback.png`, `wf-task4-print-nojs-chromium.png`, `wf-task6-learning-desktop.png`, and `wf-task6-learning-mobile-390.png`.

## 2. Search, learning runtime, palette and print

| Command | Fresh result |
| --- | --- |
| `node site/scripts/qa-search-details.mjs` | Exit 0; **23/23 PASS**, 0 uncaught exceptions and 0 console errors. Real Pagefind navigation preserved path/`?q`, opened anchors, exposed/scrolled/focused the SHA, and covered term fallback, visible no-match fallback, keyboard operation, defaults and no-layer early return. |
| `node site/scripts/qa-learning-figure.mjs` | Exit 0; **34/34 PASS**, `runtimeBytes=9150`, 0 page/console errors. Covered no autoplay, native controls/keyboard, playback/pause/offscreen pause, reduced motion, mobile/static/no-JS states, textual equivalents, dark tokens and legacy compatibility. |
| `node site/scripts/qa-figure-palette.mjs --self-test` | Exit 0; light/dark palettes passed; the deliberate close blue pair was rejected for CVD and normal-vision separation as required. |
| `node site/scripts/qa-print-details.mjs --browser=chromium` | Exit 0; Chrome 158; **18/18 PASS**, 0 NOT_VERIFIED. Covered closed-details no-JS print CSS, all four open-state restoration combinations, isolated afterprint, real PDF before/after-print events and a nonempty PDF. |

## 3. Complete 203-chapter geometry evidence

### Coverage used for the gate

Five fresh-browser dimension shards plus one explicitly disclosed focused retry produced `site/qa/wf-geometry-final-coverage.json`. The final-fix wave committed the previously uncommitted aggregation process as `site/scripts/aggregate-chapter-geometry.mjs`, with exact source hashes in `qa/wf-geometry-sources.json` and a deterministic compact summary in `qa/wf-geometry-coverage-summary.json`. Reproduce it from the repository root:

```bash
node site/scripts/aggregate-chapter-geometry.mjs \
  --config=qa/wf-geometry-sources.json \
  --out=site/qa/wf-geometry-final-coverage.json \
  --summary=qa/wf-geometry-coverage-summary.json
```

Result: exit 0 / `PASS`.

```text
chapterCount=203
measured=406
uniqueRouteViewports=406
missing=0
structuralFailures=0 (selected passing results)
recoveredRetries=1 (models interpretability desktop; source failure retained)
firstParagraphFalseCount=78
consoleErrorCount=178
firstParagraphExceptionSetMatches=true
consoleErrorMultisetMatches=true
```

The validator fails closed on missing or hash-changed inputs, malformed report/count structure, duplicate shard coverage, unknown or missing route/viewports, unrecovered structural failures, and changes to the adjudicated 78/178 debt. `site/tests/geometry-aggregation.test.mjs` exercises the positive recovered-retry path and the missing-input, changed-hash, missing-viewport and unrecovered-failure negative paths. The full output explicitly says it is derived evidence, **not a monolithic runner result**. Every manifest route has a passing result at both 1440×900 and 390×844; no route/viewport is omitted.

| Shard/retry | Result |
| --- | --- |
| Models, 51 chapters / 102 measurements | Completed with one desktop keyboard-toggle failure at `models/04-modern-architectures/07-interpretability-primer`; 36 first-paragraph exceptions and the same 178 legacy console errors. |
| Focused retry of that models route | Exit 0; **2/2 measurements PASS**, 0 structural failures. Thus every models measurement has a passing result. |
| Training | Exit 0; **39 chapters / 78 measurements**, 0 structural failures, 19 first-paragraph exceptions, 0 console errors. |
| Inference | Exit 0; **37 chapters / 74 measurements**, 0 structural failures, 11 first-paragraph exceptions, 0 console errors. |
| GPU | Exit 0; **41 chapters / 82 measurements**, 0 structural failures, 0 first-paragraph exceptions, 0 console errors. |
| Cluster | Exit 0; **35 chapters / 70 measurements**, 0 structural failures, 12 first-paragraph exceptions, 0 console errors. |

### Monolithic attempts — not hidden and not presented as passes

The required command was attempted four times:

```bash
node site/scripts/qa-chapter-geometry.mjs --expect=new \
  --out=site/qa/wf-geometry-final.json
```

1. **Attempt 1, port 4321:** completed all 406 measurements, exit 1 with two keyboard failures: desktop `cluster/03-training-orchestration/01-training-operator-jobset` (prerequisites) and mobile `gpu/06-low-precision-attention-kernels/01-low-precision-formats` (prerequisites). Log `/tmp/wf0-geometry.log`; JSON preserved as `/tmp/wf0-geometry-attempt1.json`. A focused rerun of both chapters passed **4/4 measurements**.
2. **Attempt 2, serial port 4321:** aborted at mobile `training/02-optimizers/02-adam-and-adamw` with `page.goto: Timeout 30000ms exceeded`; before abort it also recorded a desktop anchors keyboard failure at `cluster/03-training-orchestration/01-training-operator-jobset`. Log `/tmp/wf0-geometry-serial.log`. Three fresh-session focused repetitions of that keyboard route and the timeout route each passed **4/4 measurements** (12/12 total).
3. **Attempt 3, port 4322:** aborted at mobile `inference/08-distributed-and-pd/02-pd-disaggregation` with the same 30s `networkidle` timeout; before abort it recorded a desktop prerequisites keyboard failure at `cluster/10-production-integration/02-end-to-end-cluster-builds`. Log `/tmp/wf0-geometry-4322.log`.
4. **Attempt 4, serial port 4321 after the complete shard proof:** completed all 406 measurements, exit 1 with two keyboard failures: desktop `training/01-autograd-and-backprop/03-mixed-precision` (prerequisites) and desktop `cluster/10-production-integration/01-component-linkage-panorama` (anchors). Log `/tmp/wf0-geometry-final-monolithic.log`; current `site/qa/wf-geometry-final.json`. It again reported the same 78 first-paragraph and 178 console-error cases.

The varying routes, successful focused reruns and green fresh-browser shards establish complete route/viewport coverage while exposing timing sensitivity in the long single-browser harness. No source or test was patched to suppress these failures, and no monolithic exit-0 claim is made. **Final reviewer:** triage the monolithic runner reliability concern explicitly.

## 4. Existing exceptions and warnings

### 78 first-paragraph exceptions — pre-existing and adjudicated

The final coverage has **37 desktop + 41 mobile = 78** `firstParagraphVisible=false` cases, exactly the Task 3 route/viewport set. Task 3's per-case DOM probe found one uniform cause: one registered legacy `figure.fig` (296–474px) sits between the first H2 and first paragraph. In every case the first H2 and hook remain visible, there is no horizontal overflow, and the reference disclosures are closed and keyboard-operable. These remain accepted W-F0 legacy-placement debt for later per-chapter opt-in migration; they are not structural geometry failures and are not claimed as migrated-chapter acceptance. Every row remains enumerated in `summary.firstParagraphExceptions` in the geometry JSON rather than hidden in an average.

### 178 console errors — pre-existing and unchanged

The **178** errors occur on the same four `models/10-audio-speech` chapters at both viewports. They are invalid SVG `rx` color values from legacy `part10.mjs:46`: `#cbb98d` ×126, `#aebcd2` ×28, `#c6c0af` ×14 and `#cf9d92` ×10. The route set matches Task 3/4. This is recorded figure debt, not a new W-F0 regression and not suppressed output.

## 5. Browser coverage and open gates

- **Chromium/Chrome 158:** verified only for the checks and viewports documented above.
- **Firefox: NOT VERIFIED.** Playwright executable `/Users/alanfok/Library/Caches/ms-playwright/firefox-1572/firefox/Nightly.app/Contents/MacOS/firefox` has `exists=false`.
- **WebKit: NOT VERIFIED.** Playwright executable `/Users/alanfok/Library/Caches/ms-playwright/webkit-2388/pw_run.sh` has `exists=false`.
- No cross-browser equivalence is claimed. Per spec §5.4, **W-F1 remains blocked until Firefox/WebKit verification is available**.

### Historical Task 6 minor — closed in the final fix wave

The original Task 7 finding was that `qa-learning-figure.mjs` Phase E opened `.fig-learning-equivalent` for the no-JS screen-reachability assertion and immediately emulated print without closing it, making the learning print check vacuous. This paragraph is retained as the historical finding, not the current behavior. As recorded in §7 item 4, the fixed test now opens details to prove reachability, closes them and asserts zero visible textual states on screen, then emulates print and asserts both states become visible. The final learning gate passes 38/38 checks; the separate production Chromium metadata-print gate remains 18/18.

## 6. Side effects and independent-review handoff

- `site/public/og.png` was regenerated by `qa-shots` but is byte-identical to HEAD: worktree and HEAD blob `ca2f3d6528dd111086cd7adc8df0765a9412d11e`. It was not committed or reverted.
- Other generated outputs are ignored: `site/dist/`, Pagefind output, screenshots/PDF and `site/qa/wf-geometry-*.json`.
- No textbook content, production source or QA source was changed by Task 7. This verification record is the only tracked file in the commit.
- Evidence explicitly covers moving-HEAD false-pass resistance, workload labels, metadata indexing, search reveal, marker/orphan fail-closed behavior, source-fallback absence, mobile/no-JS/reduced-motion and Chromium print.
- No subagent/reviewer was dispatched. Independent whole-W-F0 review remains with the controller; this record is not independent approval. No push was performed.

## 7. Final-review fix wave — implementation evidence, scoped re-review pending

Fix base: `1166ba6`. The complete four merge blockers, three pilot blockers and two compatible minor findings were implemented by one fix implementer without chapter-content migration, new runtime dependencies or subagents. This section is implementation/self-review evidence, not independent closure approval; W-F1 remains blocked and Firefox/WebKit remain NOT VERIFIED.

1. Repository conservation now derives a known bare-repository context from dimension reference rows containing GitHub repository identities. Real prose `THUDM/GLM` and `zai-org/GLM` tampering fails, a real prose-preserving edit passes, and `FLOP/byte` is not recaptured.
2. Mapped displays compare their exact post-display symbol-table attachment. A plain-text table swap fails; move-together and separation tests still pass. No attachment-edit ledger exception was needed.
3. Premise attachment rejects disclosure descendants inside wrappers as well as direct details targets/ancestors. Wrapped native-details and generated reference-details negative tests fail closed.
4. The learning no-JS check now closes textual details after proving screen reachability, asserts zero visible text states on screen, then emulates print and waits for/asserts both states visible.
5. Learning SVG emission rejects SMIL `animate`, `animateMotion`, `animateTransform` and `set`. Animated dummy unit/build-browser fixtures prove rejection. Signature animation/opacity selectors are scoped to `.fig-sig`, with a browser probe showing no learning animation and a positive control preserving legacy `sig-pop` animation.
6. Geometry navigation uses `domcontentloaded` plus required-DOM/font waits, each route/viewport/attempt has a fresh browser context, keyboard toggles wait for open/closed states, and retries are bounded to `--retries=0..3` (default 1). Every attempt, recovered retry and final failure is reported. A forced unreachable-server negative run retained all four failed attempts and exited 1; excessive retries exit 2. The repaired full monolithic command below completed 203 chapters / 406 measurements with **406 attempts, 0 retries, 0 structural failures**, while retaining the exact 78/178 adjudicated debt:

   ```bash
   node site/scripts/qa-chapter-geometry.mjs --expect=new --retries=1 \
     --out=site/qa/wf-geometry-fixed-monolithic.json
   ```

   Log: `/tmp/wf0-geometry-fixed-monolithic.log`. The previous four monolithic accounts above are unchanged, and the prior failed `site/qa/wf-geometry-final.json` remains SHA-256 `c3cceb5f093ef2461b547dd2e681a384abe3cc6a05d758897caad02f19f50ecd`.
7. Any duplicate DOM anchor now fails, including legacy/legacy `afterHeading` and `replacesBlock` registrations.
8. Search reveal adds programmatic `tabIndex=-1` only to noninteractive targets. Native links keep natural focusability; the real folded `NVIDIA, PTX ISA` link has `tabIndex=0`, receives reveal focus and is reachable by sequential Tab navigation.
9. The reproducible aggregator, hash-pinned source manifest and deterministic compact summary are documented in §3 and committed as `site/scripts/aggregate-chapter-geometry.mjs`, `qa/wf-geometry-sources.json` and `qa/wf-geometry-coverage-summary.json`.

Focused/full results from this fix wave: Python **26/26 PASS**; Node **92/92 PASS**; all **203/203 chapter lints PASS**; both real fixed-base CLI false-positive checks `GATE OK`; search **25/25 PASS**; learning browser/build checks **38/38 PASS**; aggregator positive/negative tests **4/4 PASS** and production aggregation `PASS`; full isolated monolithic geometry **406/406 PASS with no retry**. Pre-existing Shiki warnings and the adjudicated 78 first-paragraph / 178 SVG-console debt are not suppressed or claimed as fixed.

Final integrated `npm --prefix site run qa`: exit 0; content rebuild remained 203 chapters / 49 Parts; Astro built **265 pages**; Pagefind indexed **203 pages / 137744 words**; check-links covered **265 pages / 11003 internal references** and printed `OK`; all **114** screenshot checks passed with `[qa] 全部通过`. The only warnings were the same pre-existing Shiki plaintext fallbacks (`cuda` twice, `promql` once). Log: `/tmp/wf0-final-fix-site-qa.log`.

## 8. Scoped residual closure — residual-task review pending

Base: `771b5dc`. This is a distinct residual closure task, not a claim that W-F0 is complete and not authorization to start pilots.

1. The rehype plugin now performs a post-fold traversal over every element carrying `data-caveat-id` and rejects disclosure descendants in raw caveat wrappers. Raw native-details and generated reference-details wrappers fail closed; raw visible wrappers, comment-attached visible premises and display-math premises remain valid.
2. Repository recognizers now record source occurrence spans. Overlapping spans are merged per normalized identity before constructing the Counter, while non-overlapping genuine repeats remain distinct. The real pilot bibliographic row and its equivalent layout both count `vllm-project/vllm` once and pass conservation; two separate code-span references count twice; tamper and slash-unit tests remain red/green as required.
3. §5's Task 6 print paragraph is now explicitly historical and points to the closed-screen/print-visible closure instead of describing the old test as current.

Residual verification: Python **28/28 PASS**, Node **95/95 PASS**, all **203/203 chapter lints PASS**, and both real fixed-base CLI checks `GATE OK`. Integrated `npm --prefix site run qa` exited 0 with 265 pages, 203 Pagefind pages / 137744 words, 11003 internal links OK and 114/114 screenshot checks; only the established three Shiki warnings appeared (`/tmp/wf0-residual-site-qa.log`). The committed shard aggregator also reran `PASS` with 203/406 coverage, zero missing/final failures and exact 78/178 debt matches. A fresh full monolithic geometry run completed **203 chapters / 406 measurements / 406 attempts / 0 retries / 0 structural failures**, with the same 78/178 debt (`site/qa/wf-geometry-residual-monolithic.json`, log `/tmp/wf0-residual-geometry.log`). Independent scoped residual-task review remains with the controller; Firefox/WebKit remain NOT VERIFIED and W-F1 remains blocked.
