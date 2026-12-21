// W-F1 GPU Task 3 — shared FA3 phase compute for the fa3Pingpong learning stepper.
// Build-time only: the browser never runs this arithmetic; it only toggles the
// serialized states produced here (W-F0 static-first emitter).
//
// Scope (single source for SVG and every textual value): chapter 6.3 §5 H100 FA3
// teaching model, T_M = T_N = 128, 2 MMA warpgroups (WG1/WG2) + 1 TMA producer (WG0).
// Timing is a property of the hardware + tile, identical across all five states; the
// state-dependent part is the lane phase snapshot (who is on TC / SFU / TMA / idle).
//
// The 74.8% report (740/989.5) is a COMPARISON target, not a new measurement: the
// serial ceiling 66.7% is derived from the same SFU/TC times and shown to fall short.
//
// Two names govern two different things (chapter §5, never conflated here):
//   IntraWGOverlap   = bool template parameter (mainloop L33) → intra-WG fwd_step
//                      software pipeline (issue S-GEMM(n)+PV-GEMM(n+1), wg_wait=-1,
//                      then softmax(n)).
//   UseSchedulerBarrier = gating condition (L352-355) → whether the inter-WG named
//                      barrier token ring (warp_scheduler_barrier_sync/arrive) runs.

const TM = 128;
const TN = 128;
const SFU_PER_CYCLE = 16; // results/cycle/SM (chapter 1.2 Table 5)
const CLOCK_GHZ = 1.83;
const TC_TFLOPS_PER_SM = 7.496;
const REPORTED_TFLOPS = 740; // FA3 reported (inference 3.1 recap)
const PEAK_TFLOPS = 989.5; // H100 BF16 dense peak

const r1 = (x) => Math.round(x * 10) / 10;

/** Pure timing derivation from the chapter §5 formulas (state-independent). */
function deriveTiming() {
  const exp2Count = TM * TN; // 16384
  const sfuCycles = exp2Count / SFU_PER_CYCLE; // 1024
  const sfuNs = r1(sfuCycles / CLOCK_GHZ); // 559.6
  // Each GEMM 2*128*128*128 FLOPs at 7.496 TFLOPS/SM, rounded to 0.1 ns THEN summed.
  const gemmNs = r1((2 * TM * TN * TN) / (TC_TFLOPS_PER_SM * 1e12) * 1e9); // 559.5
  const tcNs = r1(gemmNs * 2); // S + PV = 1119.0
  const sfuTcPct = r1((sfuNs / tcNs) * 100); // 50.0
  const serialCeiling = r1((tcNs / (tcNs + sfuNs)) * 100); // 66.7
  const reportedUtil = r1((REPORTED_TFLOPS / PEAK_TFLOPS) * 100); // 74.8 (comparison)
  return { exp2Count, sfuCycles, sfuNs, gemmNs, tcNs, sfuTcPct, serialCeiling, reportedUtil };
}

const tma = (label, detail) => ({ unit: 'tma', label, detail });
const tc = (label, ns) => ({ unit: 'tc', label, ns });
const sfu = (label, ns) => ({ unit: 'sfu', label, ns });
const idle = (detail) => ({ unit: 'idle', label: '空闲', detail });

// Five discrete states, verbatim ids/order from the task brief. Each lane builder
// receives the fresh timing so every ns label is derived, never hardcoded.
const STATE_DEFS = [
  {
    id: 'serial',
    label: '串行对照（无重叠）',
    columns: (t) => [{ label: 'TC 相位', ns: t.tcNs }, { label: 'SFU 相位', ns: t.sfuNs }],
    lanes: (t) => [
      { wg: 'WG0', role: 'load', cells: [tma('TMA K/V(n)', '装载'), tma('TMA K/V(n)', '装载')] },
      { wg: 'WG1', role: 'mma', cells: [tc('TC S+PV(n)', t.tcNs), sfu('SFU softmax(n)', t.sfuNs)] },
      { wg: 'WG2', role: 'mma', cells: [idle('未交错'), idle('未交错')] },
    ],
    summary: (t) => `串行对照（无重叠）：WG1 先做 TC S+PV（${t.tcNs.toFixed(1)} ns）再做 SFU softmax（${t.sfuNs.toFixed(1)} ns），WG2 空闲。SFU 相位里 TC 空转，本教学设定（只计 SFU/TC、忽略 CUDA-core 项）的串行利用率上限 ${t.tcNs.toFixed(1)}/(${t.tcNs.toFixed(1)}+${t.sfuNs.toFixed(1)})=${t.serialCeiling}%，低于外部报告 ${t.reportedUtil}%（740/989.5，对照）。`,
    extraValues: () => [
      ['WG0（TMA producer）', '装载 K/V（横跨两相位）'],
      ['WG1（MMA）', 'TC S+PV → SFU softmax（顺序，无重叠）'],
      ['WG2（MMA）', '空闲（未交错：SFU 相位无人接 TC）'],
      ['本态结论', '串行教学上限 66.7% < 外部报告 74.8% —— 重叠是必需'],
    ],
  },
  {
    id: 'wg1-softmax',
    label: 'pingpong 相位 A：WG1 做 softmax',
    columns: () => [{ label: '当前相位（快照）' }],
    lanes: (t) => [
      { wg: 'WG0', role: 'load', cells: [tma('TMA K/V(n+1)', '预取下一 tile')] },
      { wg: 'WG1', role: 'mma', cells: [sfu('SFU softmax(n)', t.sfuNs)] },
      { wg: 'WG2', role: 'mma', cells: [tc('TC S+PV(n)', t.tcNs)] },
    ],
    summary: (t) => `pingpong 相位 A：WG1 做 SFU softmax(n)（${t.sfuNs.toFixed(1)} ns），WG2 占 TC S+PV(n)（${t.tcNs.toFixed(1)} ns），WG0 预取 K/V(n+1)。同一时刻只有一个 WG 占 TC；SFU 相位藏进另一个 WG 的 TC 相位。`,
    extraValues: () => [
      ['WG0（TMA producer）', 'TMA K/V(n+1)（预取下一 tile）'],
      ['WG1（MMA）', 'SFU softmax(n)'],
      ['WG2（MMA）', 'TC S+PV(n)'],
      ['重叠', 'WG1 的 SFU 相位藏进 WG2 的 TC 相位'],
    ],
  },
  {
    id: 'wg2-softmax',
    label: 'pingpong 相位 B：WG2 做 softmax',
    columns: () => [{ label: '当前相位（快照）' }],
    lanes: (t) => [
      { wg: 'WG0', role: 'load', cells: [tma('TMA K/V(n+1)', '继续')] },
      { wg: 'WG1', role: 'mma', cells: [tc('TC S+PV(n)', t.tcNs)] },
      { wg: 'WG2', role: 'mma', cells: [sfu('SFU softmax(n)', t.sfuNs)] },
    ],
    summary: (t) => `pingpong 相位 B：token 环交接，WG2 做 SFU softmax(n)（${t.sfuNs.toFixed(1)} ns），WG1 占 TC S+PV(n)（${t.tcNs.toFixed(1)} ns）。与相位 A 互补：两个 WG 的 TC 相位交替，谁也不排队。`,
    extraValues: () => [
      ['WG0（TMA producer）', 'TMA K/V(n+1)（继续）'],
      ['WG1（MMA）', 'TC S+PV(n)'],
      ['WG2（MMA）', 'SFU softmax(n)'],
      ['token 环', 'warp_scheduler_barrier_arrive/sync 交接，相位互换'],
    ],
  },
  {
    id: 'next-tile',
    label: '下一 KV tile：WG 内再藏一层',
    columns: () => [{ label: 'fwd_step 快照（WG 内重叠）' }],
    // Canonical fwd_step (chapter §5 / mainloop L1199): issue S-GEMM(n)+PV-GEMM(n+1)
    // (wg_wait=-1), then softmax(n). The TC lane holds that issued pair (PV leads one
    // block); the SFU lane does softmax(n) — never the swapped S(n+1)/PV(n) pairing.
    lanes: (t) => [
      { wg: 'WG0', role: 'load', cells: [tma('TMA K/V(n+1)', '预取')] },
      { wg: 'WG1', role: 'mma', cells: [tc('TC S(n)+PV(n+1)', t.tcNs)] },
      { wg: 'WG2', role: 'mma', cells: [sfu('SFU softmax(n)', t.sfuNs)] },
    ],
    summary: (t) => `下一 KV tile：IntraWGOverlap（bool 模板参数）在 WG 内再藏一层——fwd_step 发 S-GEMM(n)+PV-GEMM(n+1)（wg_wait=-1）后做 softmax(n)：TC 嚼 n 与 n+1 的矩阵乘时，SFU 做 n 的 softmax。UseSchedulerBarrier（L352-355 门控式）管 WG 间 token 环是否启用——两个名字管两件事。`,
    extraValues: () => [
      ['WG0（TMA producer）', 'TMA K/V(n+1)（预取）'],
      ['WG1（MMA）', 'TC S(n)+PV(n+1)（fwd_step 已发射对）'],
      ['WG2（MMA）', 'SFU softmax(n)'],
      ['IntraWGOverlap（模板参数）', 'WG 内 fwd_step 发 S-GEMM(n)+PV-GEMM(n+1)（wg_wait=-1）后做 softmax(n)'],
    ],
  },
  {
    id: 'summary',
    label: '总结：串行天花板 vs 报告',
    columns: () => [{ label: '相位 A' }, { label: '相位 B' }],
    lanes: (t) => [
      { wg: 'WG0', role: 'load', cells: [tma('TMA K/V(n+1)', '预取'), tma('TMA K/V(n+1)', '预取')] },
      { wg: 'WG1', role: 'mma', cells: [sfu('SFU softmax(n)', t.sfuNs), tc('TC S+PV(n)', t.tcNs)] },
      { wg: 'WG2', role: 'mma', cells: [tc('TC S+PV(n)', t.tcNs), sfu('SFU softmax(n)', t.sfuNs)] },
    ],
    summary: (t) => `静态总结：串行教学上限 ${t.serialCeiling}% < 外部报告 ${t.reportedUtil}%（740/989.5，对照非新测量）。报告值高于串行教学上限，说明串行不够：pingpong（UseSchedulerBarrier 门控 WG 间 token 环）把 SFU 相位藏进另一个 WG 的 TC 相位，IntraWGOverlap（模板参数）在 WG 内再藏一层，重叠是超过该上限的必要条件。本章不分解其余差额（TMA/barrier/epilogue/测量方式）；66.7% 只计 SFU/TC、忽略 CUDA-core 项，不是 H100 硬件上限。`,
    extraValues: (t) => [
      ['差额来源', '重叠是超过串行教学上限的必要条件；本章不分解其余差额（TMA/barrier/epilogue/测量方式）'],
      ['结论', `本教学设定（只计 SFU/TC、忽略 CUDA-core 项）串行上限 ${t.serialCeiling}%（2/3）；重叠是必需不是打磨；非 H100 硬件上限`],
    ],
  },
];

/**
 * Pure shared compute for one FA3 phase state. Single source of every number the
 * figure and its textual equivalents show. Unknown ids fail closed.
 * @param {string} stateId
 * @returns {{id:string, exp2Count:number, sfuCycles:number, sfuNs:number, gemmNs:number,
 *   tcNs:number, sfuTcPct:number, serialCeiling:number, reportedUtil:number,
 *   lanes:Array, columns:Array, summary:string, values:Array<[string,string]>}}
 */
export function computeFa3Phase(stateId) {
  const def = STATE_DEFS.find((s) => s.id === stateId);
  if (!def) throw new Error(`unknown fa3 phase state: ${String(stateId)}`);
  const t = deriveTiming();
  const lanes = def.lanes(t);
  const columns = def.columns(t);
  const summary = def.summary(t);
  const values = [
    ['exp2 次数（T_M×T_N=128×128）', String(t.exp2Count)],
    ['SFU cycles（16 results/cycle/SM）', String(t.sfuCycles)],
    ['SFU 时间 @1.83 GHz', `${t.sfuNs.toFixed(1)} ns`],
    ['S GEMM（2×128×128×128 FLOPs @7.496 TFLOPS/SM）', `${t.gemmNs.toFixed(1)} ns`],
    ['PV GEMM（同值）', `${t.gemmNs.toFixed(1)} ns`],
    ['S+PV TC 合计', `${t.tcNs.toFixed(1)} ns`],
    ['SFU/TC', `${t.sfuTcPct.toFixed(1)}%`],
    [`串行天花板 ${t.tcNs.toFixed(1)}/(${t.tcNs.toFixed(1)}+${t.sfuNs.toFixed(1)})`, `${t.serialCeiling}%`],
    ['报告利用率（对照，非新测量）740/989.5', `${t.reportedUtil}%`],
    ...def.extraValues(t),
  ];
  return { id: def.id, ...t, lanes, columns, summary, values };
}

/** Ordered discrete states for the stepper, derived from the shared compute. */
export function fa3PhaseStates() {
  return STATE_DEFS.map((def) => {
    const data = computeFa3Phase(def.id);
    return { id: data.id, label: def.label, summary: data.summary, values: data.values };
  });
}
