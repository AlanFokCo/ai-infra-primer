// W-F1 GPU pilot — shared tile-budget compute for the faTileBudget learning figure.
// Build-time only: the browser never runs this arithmetic; it only toggles the
// serialized states produced here (W-F0 static-first emitter).
//
// Scope (single source for SVG and every textual value): FA2 single-buffer teaching
// model from chapter 6.3 §3, fixed base d_head=128, bf16 (bytes=2), n_th=128 (4 warps),
// R_aux=28 (teaching assumption: row stats 8 + ~20 address/predicate/loop regs).
// Limits come from the chapter §1 H100 inventory already folded in 查证: single-block
// opt-in shared 232448 B (= 227 KiB, on-chip KiB = 1024 B) and 255 regs/thread.
// K and V are two separate shared tiles (式 (4) coefficient 2, `kSmemKVSize * 2`);
// sVt is a same-address transpose view and the epilogue O reuses the Q buffer, so
// neither adds a budget term. No new hardware claim and no continuous input: the UI
// exposes exactly the four discrete presets below (book default tm128-tn64 first among
// equals, initial state per the brief).

const REG_LIMIT = 255;
const SHARED_LIMIT = 232448; // H100 single-block opt-in ceiling (chapter §1 inventory)
const SHARED_KIB = SHARED_LIMIT / 1024; // 227 KiB exactly

// The four discrete presets, verbatim from the task brief. Order is the range order.
const PRESETS = [
  { id: 'tm64-tn64', tm: 64, tn: 64 },
  { id: 'tm128-tn64', tm: 128, tn: 64 },
  { id: 'tm192-tn64', tm: 192, tn: 64 },
  { id: 'tm128-tn128', tm: 128, tn: 128 },
];

const NOTES = {
  'tm64-tn64': '小一档（非书默认）：',
  'tm128-tn64': '书默认 FA2 配置（hdim128，4 warps）：',
  'tm192-tn64': 'T_M 加大到 192：',
  'tm128-tn128': 'T_N 加倍到 128：',
};

/**
 * Pure shared compute (式 (4)/(6) of chapter 6.3). Single source of every number the
 * figure and its textual equivalents show.
 * @param {{tm:number, tn:number, dhead?:number, bytes?:number, nth?:number, raux?:number}} p
 * @returns {{sharedBytes:number, sharedKiB:number, accumRegs:number, pRegs:number,
 *   auxRegs:number, totalRegs:number, remainingRegs:number, binding:'register'|'shared',
 *   valid:boolean}}
 */
export function computeFaTileBudget({ tm, tn, dhead = 128, bytes = 2, nth = 128, raux = 28 }) {
  const sharedBytes = (tm + 2 * tn) * dhead * bytes; // Q + K + V, K/V counted separately
  const sharedKiB = sharedBytes / 1024;
  const accumRegs = (tm * (dhead + tn)) / nth; // acc_o + acc_s, fp32, per thread
  const pRegs = (tm * tn) / (2 * nth); // P bf16 A operand: 2 elements per register
  const auxRegs = raux;
  const totalRegs = accumRegs + pRegs + auxRegs;
  const remainingRegs = REG_LIMIT - totalRegs;
  // Binding = the budget with the higher normalized utilization.
  const binding = totalRegs / REG_LIMIT >= sharedBytes / SHARED_LIMIT ? 'register' : 'shared';
  const valid = totalRegs <= REG_LIMIT && sharedBytes <= SHARED_LIMIT;
  return { sharedBytes, sharedKiB, accumRegs, pRegs, auxRegs, totalRegs, remainingRegs, binding, valid };
}

/**
 * Generic emitter compute(stateId) adapter: resolve one discrete preset, call the pure
 * compute, and derive every display string from that fresh result. Unknown ids fail
 * closed — there is no arbitrary continuous input.
 */
export function computeFaTileBudgetState(stateId) {
  const preset = PRESETS.find((p) => p.id === stateId);
  if (!preset) throw new Error(`unknown fa tile budget preset: ${String(stateId)}`);
  const { tm, tn } = preset;
  const result = computeFaTileBudget(preset);
  const { sharedBytes, sharedKiB, accumRegs, pRegs, auxRegs, totalRegs, remainingRegs, binding, valid } = result;

  const sharedPct = Math.round((sharedBytes / SHARED_LIMIT) * 100);
  const regPct = Math.round((totalRegs / REG_LIMIT) * 100);
  const remainder = remainingRegs >= 0 ? `余 ${remainingRegs}` : `超限 ${-remainingRegs}`;
  const sharedLabel = `${sharedKiB} KiB / ${SHARED_KIB} KiB（${sharedPct}%）${binding === 'shared' ? ' —— 绑定' : ' —— 松'}`;
  const regLabel = `${totalRegs} / ${REG_LIMIT}（${remainder}）${valid ? (binding === 'register' ? ' —— 紧（绑定）' : ' —— 松') : ' —— 不可行'}`;

  const overs = [];
  if (totalRegs > REG_LIMIT) overs.push(`register ${totalRegs}/${REG_LIMIT} 超限 ${-remainingRegs}`);
  if (sharedBytes > SHARED_LIMIT) overs.push(`shared ${sharedKiB} KiB 超 ${SHARED_KIB} KiB 上限`);
  const verdict = valid
    ? `可行 · ${binding} 绑定：register ${regPct}% 对 shared ${sharedPct}%——增大 tile 先撞 ${binding === 'register' ? `${REG_LIMIT} regs/thread` : `${SHARED_KIB} KiB shared`}`
    : `不可行 · ${overs.join('；')}${sharedBytes <= SHARED_LIMIT ? `；shared ${sharedKiB} KiB（${sharedPct}%）仍松` : ''}——先撞 ${binding}`;

  const summary = NOTES[preset.id] + (valid
    ? `shared ${sharedKiB} KiB 占 ${sharedPct}%，register ${accumRegs}+${pRegs}+${auxRegs}=${totalRegs}/${REG_LIMIT} 余 ${remainingRegs}——${binding} 绑定，两预算都满足。`
    : `shared ${sharedKiB} KiB 仍只占 ${sharedPct}%，register ${accumRegs}+${pRegs}+${auxRegs}=${totalRegs} 超限 ${-remainingRegs}——先撞 ${binding}，不可行。`);

  const values = [
    ['tile（T_M × T_N）', `${tm} × ${tn}`],
    ['shared 用量（Q+K+V，K/V 分计）', `${sharedKiB} KiB（${sharedBytes} B）/ ${SHARED_KIB} KiB · ${sharedPct}%`],
    ['O+S 累加器（fp32，驻寄存器）', `${accumRegs} regs/线程`],
    ['P（acc_s 转 bf16 的 A 操作数）', `${pRegs} regs/线程`],
    ['R_aux=28（行统计量+地址/谓词，教学假设）', `${auxRegs} regs/线程`],
    [`register 合计 / ${REG_LIMIT} 上限`, `${totalRegs} / ${REG_LIMIT}（${remainder}）`],
    ['绑定约束（归一化利用率）', `${binding}：register ${regPct}% 对 shared ${sharedPct}%`],
    ['可行性（两预算须同时满足）', valid ? '可行' : `不可行（${overs.join('；')}）`],
  ];

  return { id: preset.id, tm, tn, ...result, sharedPct, regPct, remainder, sharedLabel, regLabel, verdict, summary, values };
}

/** Ordered discrete presets for the parameters range, derived from the shared compute. */
export function faTileBudgetStates() {
  return PRESETS.map((preset) => {
    const data = computeFaTileBudgetState(preset.id);
    return {
      id: data.id,
      label: `T_M=${data.tm} · T_N=${data.tn}${preset.id === 'tm128-tn64' ? '（书默认）' : ''}`,
      summary: data.summary,
      values: data.values,
    };
  });
}
