# gpu 6.3 FlashAttention — errata: overlap scope and report comparison

- Status: factual errata applied as a standalone commit. No formula or numeric identity changed.
- Branch: `wf/learning-experience`; task BASE `9b8377a52ce98b7455e0e5653b3efa73737bb394`; fixed conservation baseline `7aadeb7a0d811a236cf440fa2574dd157828721a`.
- Date: 2026-12-21
- Finding: consolidated Task 4 review S2-3 (independent factual/teaching reports in `.superpowers/sdd/2026-12-14-wf1-gpu-flashattention-pilot/{factual,teaching}-review.md`).

## Defect

The §5 overlap paragraph and the FA3 exhibit summary claimed:

- `差额只能来自重叠` — the whole 74.8% − 66.7% residual was attributed to overlap, although TMA/barrier/epilogue/measurement terms were never decomposed.
- `不重叠，H100 上 FA 的 util 天花板就是 2/3` — a 66.7% value derived under a teaching model that omits CUDA-core rescale/max/sum/P-conversion terms was presented as a universal H100 hardware ceiling.
- The 74.8% report value was named as a “报告” but not explicitly marked as an external comparison rather than a chapter measurement.

## Correction

The chapter §5 paragraph and the FA3 shared-compute summary/values now:

- qualify the model scope: **66.7% is the serial TC utilization ceiling in this teaching setting (SFU/TC only, CUDA-core terms omitted), not an H100 hardware ceiling**;
- mark 74.8% as **an external report comparison, not a chapter measurement**;
- say **overlap is a necessary condition to exceed the serial teaching ceiling** without attributing the entire residual solely to overlap;
- state that **the remaining residual is not decomposed** (TMA/barrier/epilogue/measurement terms);
- keep the report row labelled `对照，非新测量`.

Files changed in this errata commit:

- `gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md` (§5 overlap paragraph)
- `site/scripts/lib/figures/learning/fa3-pingpong.mjs` (serial/summary exhibit wording; no arithmetic change)
- `site/tests/fa3-pingpong-learning.test.mjs` (focused guard against the old causal/universal wording)
- `docs/reviews/w-f/gpu-06-03-errata-overlap-scope.md` (this record)

## Unchanged numeric identities

Independently re-checked after the edit: `T_M·T_N = 16384`; SFU cycles `16384/16 = 1024`; SFU `1024/1.83 = 559.6 ns`; each GEMM `2·128³/7.496e12 = 559.5 ns`; S+PV `1119.0 ns`; SFU/TC `50.0%`; serial ceiling `1119.0/(1119.0+559.6) = 66.7%`; reported utilization `740/989.5 = 74.8%`. No display, fence, or formula changed.

## Verification of this errata commit

```bash
python3 scripts/wf-gate.py gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md \
  --base 7aadeb7a0d811a236cf440fa2574dd157828721a \
  --ledger docs/reviews/w-f/gpu-06-03-flashattention-kernel.md
# GATE OK, exit 0

bash scripts/lint-chapter.sh gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md
# LINT OK, exit 0 (after replacing the lint-banned word 口径 with 测量方式)

cd site && node --test tests/fa3-pingpong-learning.test.mjs
# 20 / 20 pass
```

The full suite, fresh build, real-route QA, and capture are rerun after the remaining Task 4 fixes; results are recorded in `docs/reviews/w-f/gpu-06-03-verification.md` and `task-4-report.md`.
