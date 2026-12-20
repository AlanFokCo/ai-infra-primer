// W-F1 inference pilot — shared mini-timeline compute for the continuous batching
// learning figure. Build-time only: the browser never runs this arithmetic; it only
// toggles the serialized states produced here.
//
// Workload (mini-only): R1–R4 output lengths [2,4,3,8] enter a static batch together;
// R5 arrives at iteration 3. This is the Orca Fig.1 mechanism timeline, NOT the
// chapter's aggregate workload (8 simultaneous, 7×64+512, η=960/4096≈23.4%). The
// aggregate facts stay in the static Markdown example; nothing here computes them.
// R5 has no reported output length, so it never finishes and no continuous
// utilization is computed.

const LENGTHS = [2, 4, 3, 8];
const IDS = ['R1', 'R2', 'R3', 'R4'];
const ITERATIONS = 8;
const R5_ARRIVAL = 3; // 1-based iteration when R5 arrives

// Normalize a numeric preset ID (3) or an `iter-N` state ID ('iter-3') to one
// integer clamped to 0…8. Non-finite input fails closed.
function normalizeIteration(value) {
  let n;
  if (typeof value === 'number') n = value;
  else if (typeof value === 'string') {
    const match = value.match(/^iter-(\d+)$/);
    n = match ? Number(match[1]) : Number(value);
  } else n = NaN;
  if (!Number.isFinite(n)) throw new Error(`invalid continuous mini iteration: ${String(value)}`);
  return Math.min(ITERATIONS, Math.max(0, Math.trunc(n)));
}

// Cell kinds per iteration column i (0-based, iteration i+1):
//   i >= n            -> 'future'  (not yet revealed by the stepper)
//   i <  length       -> 'useful'  (a real output token is computed)
//   i >= length       -> finished  ('idle' in static, 'done' in continuous)
function cellsFor(length, n, finishedKind) {
  const cells = [];
  for (let i = 0; i < ITERATIONS; i += 1) {
    if (i >= n) cells.push('future');
    else if (i < length) cells.push('useful');
    else cells.push(finishedKind);
  }
  return cells;
}

const SUMMARIES = [
  '批刚组成：R1–R4（输出 2/4/3/8 token）同时进入 static batch，R5 尚未到达；两种调度此刻看起来相同。',
  'iteration 1：四条请求都在做有用计算，还没有请求完成，static 与 continuous 暂无差别。',
  'iteration 2：R1 完成最后一个 token；从下一步起，两种调度对「已完成请求」的处理开始分岔。',
  'iteration 3：R5 到达。static 里 R1 已完成却仍占着 slot（空转），R5 必须等整批结束；continuous 里 R1 完成即离开，R5 在 iteration 边界立即补位。',
  'iteration 4：R3 也完成了。static 的空转 slot 继续累积，R5 仍在等待；continuous 里 R5 继续运行。',
  'iteration 5：R2 完成。static 只剩 R4 在做有用计算，其余 slot 空转；continuous 批内是 R4 与 R5。',
  'iteration 6：static 继续为已完成的 R1–R3 空转，R5 仍被挡在批外；continuous 的 R4、R5 正常推进。',
  'iteration 7：static 空转接近整批尾声，R5 依旧等待；continuous 无需等整批，R5 早已在跑。',
  'iteration 8：R4 完成，static 整批结束，R5 要到 iter9 才能进批。R1–R4 共 32 个 slot-步：有用 17、空转 15（17/32）；R5 全程等待，不计入这组数。',
];

/**
 * Shared compute for one mini-timeline state.
 * @param {number|string} iteration numeric preset ID or `iter-N` state ID
 * @returns {{id:string, staticRows:Array, continuousRows:Array, r5Static:string,
 *   r5Continuous:string, summary:string, values:Array<[string,string]>}}
 */
export function computeContinuousMini(iteration) {
  const n = normalizeIteration(iteration);
  const staticRows = IDS.map((id, i) => ({ id, length: LENGTHS[i], cells: cellsFor(LENGTHS[i], n, 'idle') }));
  const continuousRows = IDS.map((id, i) => ({ id, length: LENGTHS[i], cells: cellsFor(LENGTHS[i], n, 'done') }));
  const r5Static = n >= R5_ARRIVAL ? 'waiting' : 'not-arrived';
  const r5Continuous = n >= R5_ARRIVAL ? 'running' : 'not-arrived';

  // Static accounting over the revealed window only (R1–R4; R5 excluded).
  let useful = 0;
  let idle = 0;
  for (const row of staticRows) {
    for (const cell of row.cells) {
      if (cell === 'useful') useful += 1;
      else if (cell === 'idle') idle += 1;
    }
  }
  const revealed = n * IDS.length;
  const ratio = n === 0 ? '—' : `${useful}/${revealed}`;
  // Intermediate counts and ratios are explicitly revealed-window values; only
  // iteration 8 is the final R1–R4 total (17/32). Numbers and semantics unchanged.
  const windowScope = n === ITERATIONS
    ? 'R1–R4 全程'
    : n === 0
      ? '尚无已揭示窗口'
      : '截至当前已揭示窗口，R1–R4';

  const values = [
    ['当前 iteration', `${n} / 8`],
    [`static 有用 slot-步（${windowScope}）`, String(useful)],
    [`static 空转（占用）slot-步（${windowScope}）`, String(idle)],
    [`static 利用率（${windowScope}）`, ratio],
    ['R5 · static', r5Static === 'not-arrived' ? '未到达' : '等待整批（队头阻塞）'],
    ['R5 · continuous', r5Continuous === 'not-arrived' ? '未到达' : '补位运行中'],
  ];

  return {
    id: `iter-${n}`,
    staticRows,
    continuousRows,
    r5Static,
    r5Continuous,
    summary: SUMMARIES[n],
    values,
  };
}

/** Ordered discrete states iter-0…iter-8 for the stepper, derived from the shared compute. */
export function continuousMiniStates() {
  const states = [];
  for (let n = 0; n <= ITERATIONS; n += 1) {
    const data = computeContinuousMini(n);
    states.push({ id: data.id, label: `iter ${n}`, summary: data.summary, values: data.values });
  }
  return states;
}
