// Part 1（01-foundations）场景图：替换各章 block 0 的 ASCII 网格 + 主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言对齐试点 gpu-p02.mjs / inference-part07.mjs。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id（fig-check 与 Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 覆盖 cap() 的 fill 属性 —— 显式 color 补 inline style 提权（沿试点先例，不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay = 0, dur = 1.8, r = 4) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy, fill = 'rgb(24 27 32 / 0.45)') => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="${fill}"/>`;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads) => {
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 渐变卡 + 标题/副标（三层字级）
const card = (UID, g, x, y, w, h, stroke, title, sub, { ts = 12, ss = 8.5, mono = false, tc = 'var(--ink)' } = {}) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  const cls = mono ? 'dia-title dia-mono' : 'dia-title';
  if (sub) {
    s += `<text class="${cls}" x="${x + w / 2}" y="${y + h / 2 - 3}" text-anchor="middle" font-size="${ts}" style="fill:${tc}">${esc(title)}</text>`;
    s += `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 13}" text-anchor="middle" font-size="${ss}">${esc(sub)}</text>`;
  } else {
    s += `<text class="${cls}" x="${x + w / 2}" y="${y + h / 2 + 4}" text-anchor="middle" font-size="${ts}" style="fill:${tc}">${esc(title)}</text>`;
  }
  return s;
};

// 设计化 callout：朱砂 wash 底 + 边框，取代密集 monospace dump
const callout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });

// 暖→冷 ramp（层级 / 代价梯度用）
const RAMP = [['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'], ['cool', '#eef1f4', '#e2e7ec'], ['cold', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd'], ['sealwash', '#f9eeea', '#f1d8cf'], ['data', '#f3f1ea', '#e8e4d8']];

// kit 节点卡 + 软阴影（role 浅染保留）
const mkNode = (body, nodes, UID, id, x, y, w, h, role, title, sub, ts = 12.5, ss = 8, mono = false) => {
  const n = node({ id, x, y, w, h, role, title, sub, mono, titleSize: ts, subSize: ss });
  nodes.push(n); body.push(`<g filter="url(#${UID}-sh)">${n.svg}</g>`);
  return n;
};

/* ============================================================
 * 1.1 §4 — teacher forcing：T 个位置一次前向并行打分（block 0）
 * 原文：输入 <bos> w1..w4 → 一次前向 → q1..q5（每个 ∈ Δ^(V−1)），
 * 监督目标 = 输入右移一位（w1..w4 <eos>），逐位置 −log q_t(w_t) 取平均 = 式 (4)
 * ============================================================ */
function teacherForcing() {
  const UID = 'tf';
  const body = [gradDefs(UID, RAMP)];
  const nodes = [];
  const CX = [138, 262, 386, 510, 634]; // 5 列中心
  const CW = 84; // 卡宽
  const colX = (i) => CX[i] - CW / 2;

  body.push(cap(96, 24, 'teacher forcing：条件一律用数据里的真实 token，T 个位置一次前向并行打分', { size: 12, color: 'var(--ink-soft)' }));
  CX.forEach((cx, i) => body.push(cap(cx, 48, `t = ${i + 1}`, { mono: true, size: 10.5, anchor: 'middle' })));

  // 行标签（左缘）
  body.push(cap(88, 82, '输入', { size: 11, anchor: 'end' }));
  body.push(cap(88, 221, '输出', { size: 11, anchor: 'end' }));
  body.push(cap(88, 235, 'q_t ∈ Δ^(V−1)', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(88, 278, '监督目标', { size: 11, anchor: 'end' }));
  body.push(cap(88, 292, '= 输入右移一位', { size: 9.5, anchor: 'end' }));
  body.push(cap(88, 330, '逐位置 loss', { size: 10, anchor: 'end' }));

  // 输入行：<bos> 为边界 token（cache 琥珀），w1..w4 为数据 token
  const inputs = ['<bos>', 'w₁', 'w₂', 'w₃', 'w₄'].map((t, i) =>
    mkNode(body, nodes, UID, `in${i}`, colX(i), 56, CW, 42, i === 0 ? 'cache' : 'data', t, null, 12.5, 8, true));

  // f_θ：一次前向（宽节点横贯 5 列）
  const fth = mkNode(body, nodes, UID, 'fth', 96, 118, 580, 52, 'op', '模型 f_θ：一次前向', '5 个位置并行打分，不需要逐位置串行', 12.5, 8.5, true);

  // 输出行 q_t（proj 蓝 = 输出头分布）
  const qs = ['q₁', 'q₂', 'q₃', 'q₄', 'q₅'].map((t, i) =>
    mkNode(body, nodes, UID, `q${i}`, colX(i), 204, CW, 42, 'proj', t, null, 12.5, 8, true));

  // 输入 → f_θ → q：5 条并行竖流，脉冲同发（并行的可视化）
  inputs.forEach((n, i) => {
    body.push(edge(n, [CX[i], 118], { nodes, portFrom: n.bottom, pulse: true, dur: 1.6, delay: i * 0.18, uid: UID, eid: `a${i}`, arrow: false }));
    body.push(edge([CX[i], 170], qs[i], { nodes, portTo: qs[i].top, pulse: true, dur: 1.6, delay: 0.5 + i * 0.18, uid: UID, eid: `b${i}`, arrow: false }));
  });

  // 监督目标行：w1..w4（与输入行错位一列 = 右移），<eos> 边界
  const targets = ['w₁', 'w₂', 'w₃', 'w₄', '<eos>'].map((t, i) =>
    mkNode(body, nodes, UID, `tg${i}`, colX(i), 260, CW, 32, i === 4 ? 'cache' : 'data', t, null, 12, 8, true));
  // q_t 与目标 w_t 配对（列内短边，不跨元素）
  qs.forEach((q, i) => body.push(edge(q, targets[i], { nodes, portFrom: q.bottom, portTo: targets[i].top, uid: UID, eid: `p${i}` })));

  // 逐位置 loss（朱砂小字）→ 汇流括号 → 式 (4)
  const lossY = 326;
  CX.forEach((cx, i) => {
    body.push(cap(cx, lossY, `−log q${['₁', '₂', '₃', '₄', '₅'][i]}(${['w₁', 'w₂', 'w₃', 'w₄', '<eos>'][i]})`, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(`<line class="dia-edge" x1="${cx}" y1="${lossY + 6}" x2="${cx}" y2="${lossY + 16}"/>`);
  });
  body.push(`<line class="dia-edge strong" x1="${CX[0]}" y1="${lossY + 16}" x2="${CX[4]}" y2="${lossY + 16}"/>`);
  body.push(`<line class="dia-edge strong" x1="386" y1="${lossY + 16}" x2="386" y2="${lossY + 26}"/>`);
  const nll = mkNode(body, nodes, UID, 'nll', 256, lossY + 26, 260, 40, 'attn', 'L = (1/T) Σ_t −log q_t(w_t)', '式 (4)：T 个分类问题取平均', 12, 8, true);
  body.push(callout(36, 402, 648, '训练并行：T 个分布一次出 ⇄ 生成串行：每个 token 一次前向 —— KV cache 的根源（2.4）', { h: 26, size: 10 }));

  return scene(720, 440, body, { label: 'teacher forcing：输入右移一位对齐监督目标，T 个位置一次前向并行' }).svg();
}

/* ============================================================
 * 1.2 §7 — 单层 FLOPs 逐项分解：attn 子层 + FFN 子层（block 0）
 * 原文（Llama-3.1-8B，per token）：QKV 50.3M · QK^T/PV 2Td · O proj 33.6M ·
 * FFN 352.3M（层内 81%）；层计 4.36×10^8 × L=32 = 1.396×10^10 = 2N（式 2 闭环）
 * ============================================================ */
function layerFlopsFlow() {
  const UID = 'ac';
  const body = [gradDefs(UID, RAMP)];
  const nodes = [];

  // 残差 stream 主干（左缘竖线）
  const TX = 72;
  const entry = mkNode(body, nodes, UID, 'x0', 26, 26, 92, 40, 'data', 'x (4096)', null, 12.5, 8, true);
  body.push(`<line class="dia-edge strong" x1="${TX}" y1="66" x2="${TX}" y2="316"/>`);
  body.push(easePulse(`M ${TX} 66 V 316`, 0, 4.5, 3.6));
  [78, 238].forEach((y) => body.push(`<circle cx="${TX}" cy="${y}" r="2.6" fill="var(--ink-soft)"/>`));

  // ---- 子层 1：attention ----
  body.push(gradCard(UID, 'panel', 116, 32, 560, 92, 'transparent', 14));
  body.push(zone({ x: 116, y: 32, w: 560, h: 92 }));
  body.push(cap(128, 50, 'attention 子层', { size: 10.5 }));
  const rn1 = mkNode(body, nodes, UID, 'rn1', 128, 56, 92, 44, 'norm', 'RMSNorm', null, 12.5);
  const qkv = mkNode(body, nodes, UID, 'qkv', 244, 56, 156, 44, 'proj', 'QKV proj', 'Q4096 K1024 V1024', 12.5, 8, true);
  const att = mkNode(body, nodes, UID, 'att', 424, 56, 120, 44, 'attn', 'QK^T · PV', 'causal', 12.5, 8, true);
  const opr = mkNode(body, nodes, UID, 'opr', 568, 56, 96, 44, 'proj', 'O proj', '2d²', 12.5, 8, true);
  // FLOPs 小注（组件正下方）
  body.push(cap(322, 116, '50.3M', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(484, 116, '2Td', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(616, 116, '33.6M', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // ---- 子层 2：FFN（SwiGLU 三矩阵）----
  body.push(gradCard(UID, 'panel', 116, 192, 536, 92, 'transparent', 14));
  body.push(zone({ x: 116, y: 192, w: 536, h: 92 }));
  body.push(cap(128, 210, 'FFN 子层（SwiGLU 三矩阵）', { size: 10.5 }));
  const rn2 = mkNode(body, nodes, UID, 'rn2', 128, 216, 92, 44, 'norm', 'RMSNorm', null, 12.5);
  const upg = mkNode(body, nodes, UID, 'upg', 244, 216, 150, 44, 'proj', 'up / gate', '→ 14336 ×2', 12.5, 8, true);
  const sil = mkNode(body, nodes, UID, 'sil', 418, 216, 84, 44, 'op', 'SiLU ⊙', null, 12.5, 8, true);
  const dwn = mkNode(body, nodes, UID, 'dwn', 526, 216, 110, 44, 'proj', 'down', '→ 4096', 12.5, 8, true);
  body.push(cap(440, 276, '352.3M = 6·d·d_ff', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 读边（tap → 子层）与子层内流（脉冲）
  body.push(edge([TX, 78], rn1, { nodes, portTo: rn1.left, uid: UID, eid: 't1', arrow: false }));
  body.push(edge(rn1, qkv, { nodes, pulse: true, dur: 1.4, delay: 0.15, uid: UID, eid: 'a1' }));
  body.push(edge(qkv, att, { nodes, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'a2' }));
  body.push(edge(att, opr, { nodes, pulse: true, dur: 1.4, delay: 0.65, uid: UID, eid: 'a3' }));
  body.push(edge([TX, 238], rn2, { nodes, portTo: rn2.left, uid: UID, eid: 't2', arrow: false }));
  body.push(edge(rn2, upg, { nodes, pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 'f1' }));
  body.push(edge(upg, sil, { nodes, pulse: true, dur: 1.4, delay: 1.35, uid: UID, eid: 'f2' }));
  body.push(edge(sil, dwn, { nodes, pulse: true, dur: 1.4, delay: 1.6, uid: UID, eid: 'f3' }));

  // 写回：子层输出 → ⊕（L 形回流通道，避让组件正下方的小注）
  const add = (cx, cy) =>
    `<circle cx="${cx}" cy="${cy}" r="9" fill="var(--paper)" stroke="var(--ink-soft)" stroke-width="1.3"/>` +
    `<text class="dia-mono" x="${cx}" y="${cy + 5}" text-anchor="middle" font-size="14" fill="var(--ink)">+</text>`;
  const r1 = `M 616 100 V 134 H ${TX + 9}`;
  const r2 = `M 581 260 V 292 H ${TX + 9}`;
  body.push(`<path class="dia-edge" d="${r1}"/>`);
  body.push(`<path class="dia-edge" d="${r2}"/>`);
  body.push(easePulse(r1, 0.9, 2.2));
  body.push(easePulse(r2, 1.85, 2.2));
  body.push(add(TX, 134), add(TX, 292));
  body.push(cap(TX - 14, 136, '残差写回', { size: 9.5, anchor: 'end' }));

  // 主干收尾：下一层
  body.push(`<polygon points="${TX},322 ${TX - 5},312 ${TX + 5},312" fill="var(--ink-soft)"/>`);
  body.push(cap(TX, 340, '下一层 ×32', { size: 10.5, anchor: 'middle' }));

  // 层内构成条（T=4096，attention 的 2Td 另计）：小段不写内联标签，统一图例行说明
  body.push(cap(196, 312, '层内 FLOPs 构成 @ T = 4096（attention 的 2Td 项另计）', { mono: true, size: 10.5 }));
  body.push(bars({
    x: 196, y: 322, h: 16, unit: 1.05,
    segs: [
      { w: 50.3, tone: 'soft' },
      { w: 33.6, tone: 'soft' },
      { w: 352.3, tone: 'seal' },
    ],
  }));
  body.push(cap(196, 356, 'QKV 50.3M · O proj 33.6M · FFN 352.3M（层内 81%）', { mono: true, size: 10 }));
  body.push(cap(36, 384, '层计 436M（不含 2Td）× L=32 = 1.396×10^10 = 2N —— 式 (2) 闭环', { mono: true, size: 11, color: 'var(--ink-soft)' }));
  body.push(callout(36, 394, 648, 'T 4096 → 131072 时 2Td：33.6M → 1.07×10^9，反超其余三行之和（第 6 节）', { h: 26, size: 10 }));

  return scene(720, 432, body, { label: '单层 shape 逐项分解：attention 与 FFN 两个子层各经 RMSNorm 读、残差写回，FLOPs 逐组件标注' }).svg();
}

/* ============================================================
 * 1.3 §2–§3 — log-log 下的幂律切片与 IsoFLOP 剖面（block 0）
 * 左：式 (2) 两个切片 E + A/N^α、E + B/D^β 弯向地板 E（E=1.69, A=406.4, α=0.34, B=410.7, β=0.28）
 * 右：固定 C 的剖面 g(N) = L(N, C/6N)，谷底 = compute-optimal（式 5）
 * ============================================================ */
function logLogScaling() {
  const UID = 'sl';
  const body = [gradDefs(UID, RAMP)];
  const E = 1.69, A = 406.4, AL = 0.34, B = 410.7, BE = 0.28;

  // 共享 y 映射：log10 L ∈ [0.18, 0.62] → y ∈ [228, 44]（地板 E 抬到 208，标签有位）
  const yOf = (L) => 228 - ((Math.log10(L) - 0.18) / 0.44) * 184;
  // 面板 A 的 x 映射：log10 x ∈ [7.5, 11.5] → [76, 340]
  const axA = (lx) => 76 + ((lx - 7.5) / 4) * 264;
  // 面板 B 的 x 映射：log10 N ∈ [7, 12] → [424, 700]
  const axB = (ln) => 424 + ((ln - 7) / 5) * 276;

  const sample = (f, lo, hi, step, ax) => {
    const pts = [];
    for (let v = lo; v <= hi + 1e-9; v += step) {
      const y = Math.max(44, yOf(f(v)));
      pts.push(`${ax(v).toFixed(1)} ${y.toFixed(1)}`);
    }
    return 'M' + pts.join(' L');
  };

  // 面板底卡（渐变纸面，坐标轴压在其上）
  body.push(gradCard(UID, 'panel', 60, 40, 300, 196, '#c6c0af', 8));
  body.push(gradCard(UID, 'panel', 408, 40, 300, 196, '#c6c0af', 8));

  /* ---- 面板 A（左）：两条切片 ---- */
  body.push(cap(76, 26, '① 式 (2) 的切片：另一项充分大时，log-log 下弯向地板', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(76, 38, 'log L', { mono: true, size: 10.5 }));
  // 坐标轴
  body.push(`<line class="dia-edge" x1="72" y1="44" x2="72" y2="228"/>`);
  body.push(`<line class="dia-edge" x1="72" y1="228" x2="344" y2="228"/>`);
  body.push(`<polygon points="72,40 67.5,48 76.5,48" fill="var(--ink-soft)"/>`);
  body.push(`<polygon points="348,228 340,223.5 340,232.5" fill="var(--ink-soft)"/>`);
  // 地板 E（标签带纸面光晕压在虚线上）
  body.push(`<line x1="72" y1="${yOf(E).toFixed(1)}" x2="344" y2="${yOf(E).toFixed(1)}" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.75"/>`);
  body.push(`<text x="80" y="${(yOf(E) + 13).toFixed(1)}" font-size="10.5" fill="var(--seal)" style="paint-order:stroke;stroke:var(--paper-raised);stroke-width:3.5">E = 1.69：不可约地板（语言本身的熵）</text>`);
  // 切片曲线（真实数值采样）
  const c1 = sample((v) => E + A * Math.pow(10, -AL * v), 7.5, 11.5, 0.1, axA);
  const c2 = sample((v) => E + B * Math.pow(10, -BE * v), 8.0, 11.5, 0.1, axA);
  body.push(`<path class="dia-edge strong" d="${c1}"/>`);
  body.push(`<path class="dia-edge strong" d="${c2}" style="stroke: rgb(168 50 40 / 0.55)"/>`);
  body.push(easePulse(c1, 0.2, 4.2, 3.4));
  body.push(easePulse(c2, 1.4, 4.2, 3.4));
  // 曲线标注（光晕压线，经典论文贴线标注）
  const halo = 'paint-order:stroke;stroke:var(--paper-raised);stroke-width:3.5';
  body.push(`<text x="250" y="146" font-size="10.5" font-family="IBM Plex Mono, monospace" text-anchor="middle" fill="var(--seal-deep)" style="${halo}">E + B/D^β（N 充分大）</text>`);
  body.push(`<text x="200" y="198" font-size="10.5" font-family="IBM Plex Mono, monospace" text-anchor="middle" fill="var(--ink-soft)" style="${halo}">E + A/N^α（D 充分大）</text>`);
  body.push(cap(208, 246, 'log x（x = N 或 D）', { mono: true, size: 10.5, anchor: 'middle' }));

  // 面板分隔
  body.push(`<line x1="384" y1="36" x2="384" y2="240" stroke="var(--rule-soft)" stroke-width="1"/>`);

  /* ---- 面板 B（右）：固定 C 的 IsoFLOP 剖面 ---- */
  body.push(cap(424, 26, '② 固定 C：g(N) = L(N, C/6N) 的剖面', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(424, 38, 'log L', { mono: true, size: 10.5 }));
  body.push(`<line class="dia-edge" x1="424" y1="44" x2="424" y2="228"/>`);
  body.push(`<line class="dia-edge" x1="424" y1="228" x2="700" y2="228"/>`);
  body.push(`<polygon points="424,40 419.5,48 428.5,48" fill="var(--ink-soft)"/>`);
  body.push(`<polygon points="704,228 696,223.5 696,232.5" fill="var(--ink-soft)"/>`);
  // 地板 E（右图同一条）
  body.push(`<line x1="424" y1="${yOf(E).toFixed(1)}" x2="700" y2="${yOf(E).toFixed(1)}" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.45"/>`);
  body.push(cap(696, 222, 'E', { mono: true, size: 10, anchor: 'end', color: 'var(--seal)' }));

  // g(N)：取 C 使谷底落在 log10 N ≈ 9.5（数值按式 (2) 实算）
  const C6 = Math.pow(10, 21.06); // C/6
  const g = (ln) => E + A * Math.pow(10, -AL * ln) + B * Math.pow(10, BE * (ln - 21.06));
  const uPath = sample(g, 7, 12, 0.08, axB);
  body.push(`<path class="dia-edge strong" d="${uPath}"/>`);
  body.push(easePulse(uPath, 0.4, 4.6, 3.4));

  // 谷底（数值解）
  let nv = 7, gv = Infinity;
  for (let ln = 7; ln <= 12; ln += 0.005) { const v = g(ln); if (v < gv) { gv = v; nv = ln; } }
  const vx = axB(nv), vy = yOf(gv);
  body.push(`<line x1="${vx.toFixed(1)}" y1="${(vy + 6).toFixed(1)}" x2="${vx.toFixed(1)}" y2="228" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3" opacity="0.6"/>`);
  body.push(`<circle class="sig-diag" style="--i:1" cx="${vx.toFixed(1)}" cy="${vy.toFixed(1)}" r="9" fill="none" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(`<circle cx="${vx.toFixed(1)}" cy="${vy.toFixed(1)}" r="4.5" fill="var(--seal)"/>`);
  body.push(`<text x="${(vx + 10).toFixed(1)}" y="223" font-size="10" font-family="IBM Plex Mono, monospace" fill="var(--seal-deep)" style="paint-order:stroke;stroke:var(--paper-raised);stroke-width:3.5">N_opt</text>`);

  // 两臂注记（含渐近斜率），避开曲线本体
  body.push(cap(432, 76, 'N 太小：A/N^α 涨（斜率 −α = −0.34）', { size: 10.5 }));
  body.push(cap(698, 100, 'N 太大（D 太小）：B/D^β 涨（+β = +0.28）', { size: 10.5, anchor: 'end' }));

  body.push(cap(562, 246, 'log N（此剖面 log D = log(C/6) − log N）', { mono: true, size: 10.5, anchor: 'middle' }));
  body.push(cap(424, 264, '谷底 = compute-optimal（式 5）', { size: 10.5, color: 'var(--seal-deep)' }));
  body.push(cap(424, 279, 'N_opt = G·(C/6)^0.45，D_opt = G⁻¹·(C/6)^0.55', { mono: true, size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 292, body, { label: 'log-log 坐标：左为式 (2) 两条切片弯向地板 E，右为固定算力下 loss 对 log N 的 U 形剖面' }).svg();
}

/* ============================================================
 * 1.1 §1 — 字符串到序列：确定映射 + 三个真实词表 + bos 约定
 * 原文：tok: Σ* → V^T 确定映射；V = 50257 / 128256 / 151936；
 *       151936 = 151643 + 26 再 padding；x₀ = bos 不计入序列
 * ============================================================ */
function vocabPipeline() {
  const UID = 'f11a';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '从字符串到序列：分词器是确定映射，token id 是全部数学的基本单元', { size: 12, color: 'var(--ink-soft)' }));

  // 映射链：字符串 → tok → id 序列
  body.push(card(UID, 'data', 36, 52, 140, 52, '#c6c0af', '原始字符串', 'Σ* 中任一有限串', { ts: 12, ss: 8.5 }));
  body.push(`<line class="dia-edge" x1="176" y1="78" x2="212" y2="78"/>`);
  body.push(arrowHead(216, 78, 1, 0));
  body.push(easePulse('M 176 78 H 212', 0, 1.0, 3.4));
  body.push(card(UID, 'cool', 216, 52, 170, 52, '#aebcd2', '分词器 tok', '同一字符串 → 同一序列', { ts: 12, ss: 8.5 }));
  body.push(`<line class="dia-edge" x1="386" y1="78" x2="422" y2="78"/>`);
  body.push(arrowHead(426, 78, 1, 0));
  body.push(easePulse('M 386 78 H 422', 0.35, 1.0, 3.4));
  body.push(gradCard(UID, 'panel', 426, 48, 258, 60, '#cbb98d'));
  const ids = [['x₀', 438, true], ['x₁', 478, false], ['x₂', 516, false], ['x_T', 570, false]];
  ids.forEach(([t, x, bos]) => {
    body.push(`<rect x="${x}" y="58" width="${t === 'x_T' ? 40 : 32}" height="30" rx="6" fill="${bos ? '#f5efe2' : '#f3f1ea'}" stroke="${bos ? '#cbb98d' : '#c6c0af'}" stroke-width="1.1"/>`);
    body.push(`<text class="dia-mono" x="${x + (t === 'x_T' ? 20 : 16)}" y="77" text-anchor="middle" font-size="11" fill="var(--ink)">${t}</text>`);
  });
  body.push(cap(556, 78, '…', { size: 12, anchor: 'middle' }));
  body.push(cap(580, 102, 'token id 序列：每个元素是一个整数下标', { size: 8.5, anchor: 'middle' }));
  body.push(cap(454, 102, 'bos', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 三个词表卡（条宽 ∝ V）
  body.push(cap(36, 124, '三个真实词表（config 值）：词表越大，每步的选项越多', { size: 10.5, color: 'var(--ink-soft)' }));
  const vocabs = [
    ['GPT-2 small', 50257, 1024, 'warm', '#cbb98d'],
    ['Llama-3.1-8B', 128256, 131072, 'mid', '#c6c0af'],
    ['Qwen3-8B', 151936, 40960, 'sealwash', '#cf9d92'],
  ];
  vocabs.forEach(([name, V, Tmax, g, stroke], i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, g, x, 132, 200, 94, stroke));
    body.push(cap(x + 16, 152, name, { size: 10.5, weight: '650' }));
    body.push(cap(x + 16, 174, `V = ${V}`, { mono: true, size: 14, color: 'var(--ink)' }));
    body.push(`<rect x="${x + 16}" y="182" width="${(V / 151936 * 168).toFixed(1)}" height="10" rx="3" fill="${i === 2 ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 16, 212, `窗口 T_max = ${Tmax}`, { mono: true, size: 8.5 }));
  });

  body.push(callout(36, 246, 648, 'Qwen3-8B：151936 = 151643 基础 token + 26 特殊 token，再向上 padding 对齐；x₀ = bos 是人为添加的边界，不计入序列', { h: 26, size: 9.5 }));
  return scene(720, 288, body, { label: '字符串经确定映射 tok 切成 token id 序列；三个模型词表 50257、128256、151936 与各自上下文窗口' }).svg();
}

/* ============================================================
 * 1.1 §2 — 上下文进，分布出：backbone → h → Wh+b → softmax → q
 * 原文：d = 4096；输出头 Llama 525336576（约 5.3 亿）/ Qwen 622329856（约 6.2 亿）；
 *       exp > 0 支持集全词表；先减 max logit 防溢出
 * ============================================================ */
function toSimplex() {
  const UID = 'f11b';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '模型的输出恒为一个分布：主干压缩上下文，输出头映射到概率单纯形', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    [36, 110, 'data', '上下文 x_<t', 't−1 个 token', '#c6c0af'],
    [170, 120, 'mid', '主干网络', '压成一个向量', '#c6c0af'],
    [314, 96, 'cool', 'h ∈ R^d', 'd = 4096', '#aebcd2'],
    [434, 120, 'cool', 'z = Wh + b', 'W: V×d · logits', '#aebcd2'],
    [578, 106, 'sealwash', 'softmax', '归一化', '#cf9d92'],
  ];
  chain.forEach(([x, w, g, t, s, stroke]) => body.push(card(UID, g, x, 52, w, 52, stroke, t, s, { ts: 11.5, ss: 8, mono: true })));
  const gaps = [[146, 170], [290, 314], [410, 434], [554, 578]];
  gaps.forEach(([a, b], i) => {
    body.push(`<line class="dia-edge" x1="${a}" y1="78" x2="${b - 4}" y2="78"/>`);
    body.push(arrowHead(b, 78, 1, 0));
    body.push(easePulse(`M ${a} 78 H ${b - 4}`, i * 0.3, 1.0, 3.2));
  });
  body.push(`<line class="dia-edge" x1="631" y1="104" x2="631" y2="136"/>`);
  body.push(arrowHead(631, 140, 0, 1));
  body.push(easePulse('M 631 104 V 136', 1.2, 1.0, 3.2));
  body.push(card(UID, 'sealwash', 578, 140, 106, 56, '#cf9d92', 'q ∈ Δ^(V−1)', 'V 个概率：非负、和为 1', { ts: 12, ss: 8, mono: true }));

  // 输出头参数规模
  body.push(cap(36, 132, '输出头自己就是一个 0.5B 量级的矩阵 —— 第 9 节 rank 瓶颈的来源', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 36, 140, 230, 72, '#c6c0af'));
  body.push(cap(52, 160, 'Llama-3.1-8B 输出头', { size: 10.5, weight: '650' }));
  body.push(cap(52, 178, '128256 × 4096', { mono: true, size: 10 }));
  body.push(cap(52, 196, '= 525336576（约 5.3 亿）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'panel', 282, 140, 230, 72, '#c6c0af'));
  body.push(cap(298, 160, 'Qwen3-8B 输出头', { size: 10.5, weight: '650' }));
  body.push(cap(298, 178, '151936 × 4096', { mono: true, size: 10 }));
  body.push(cap(298, 196, '= 622329856（约 6.2 亿）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // 单纯形：和为 1 的构成条（示意）
  body.push(cap(36, 228, '单纯形中一点：所有分量非负、加起来恰为 1（段宽示意）', { size: 9.5 }));
  body.push(bars({ x: 36, y: 234, h: 14, unit: 476, segs: [{ w: 0.4, tone: 'soft' }, { w: 0.25, tone: 'warm' }, { w: 0.15, tone: 'soft' }, { w: 0.1, tone: 'warm' }, { w: 0.06, tone: 'soft' }, { w: 0.04, tone: 'seal' }] }));
  body.push(callout(36, 268, 648, 'exp(z) > 0：每个 token 的概率严格大于 0（支持集 = 全词表）；实现里先减最大 logit 防溢出（坑）', { h: 26, size: 9.5 }));
  return scene(720, 312, body, { label: '上下文经主干压成 h，输出头 Wh+b 打分，softmax 归一化成词表上的分布；两个模型输出头各约 5.3 亿与 6.2 亿参数' }).svg();
}

/* ============================================================
 * 1.1 §5 — CE = H(p) + KL：地板与差距（式 6）
 * 原文：H(p) 不含 θ；CE ≥ H(p)；超出部分 = 浪费码长；
 *       MLE 方向 mean-seeking；0.1 nats ≈ 0.144 bits
 * ============================================================ */
function ceDecomp() {
  const UID = 'f11c';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '交叉熵拆成两段：数据的地板，加上模型的差距', { size: 12, color: 'var(--ink-soft)' }));

  // 构成条（示意宽度）：H(p) + KL
  body.push(gradCard(UID, 'cool', 36, 56, 380, 34, '#aebcd2', 6));
  body.push(cap(226, 78, 'H(p)：数据的熵 —— 不可约地板', { size: 11, anchor: 'middle' }));
  body.push(gradCard(UID, 'seal', 419, 56, 265, 34, '#a83228', 6));
  body.push(cap(551, 78, 'KL(p‖q)：模型差距', { size: 11, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(36, 112, 'CE(p, q) = H(p) + KL(p‖q)（式 6）', { mono: true, size: 11, color: 'var(--ink)' }));
  body.push(cap(684, 112, '段宽示意', { size: 8.5, anchor: 'end' }));

  // 三条工程结论
  const concl = [
    ['最小化 CE = 最小化 KL', 'H(p) 与 θ 无关'],
    ['loss 有地板', 'CE ≥ H(p)，降不到 0'],
    ['超出 = 浪费的码长', '每 token 比最优码多花'],
  ];
  concl.forEach(([t, s], i) => body.push(card(UID, 'panel', 36 + i * 224, 130, 200, 66, '#c6c0af', t, s, { ts: 10.5, ss: 8.5 })));

  body.push(cap(36, 216, '方向要紧：MLE 用 KL(p_data‖q) —— 要求覆盖数据的每个 mode（mean-seeking）', { size: 10 }));
  body.push(cap(36, 232, '反向 KL(q‖p_data) 允许收缩到少数 mode（mode-seeking），是蒸馏与后训练的对象', { size: 10, color: 'var(--ink-faint)' }));
  body.push(cap(36, 254, '单位换算：0.1 nats/token ≈ 0.144 bits/token', { mono: true, size: 10, color: 'var(--ink-soft)' }));
  return scene(720, 272, body, { label: '交叉熵等于数据熵加 KL 散度：地板由数据决定，超出部分是模型差距即浪费的码长' }).svg();
}

/* ============================================================
 * 1.1 §6 — PPL 的两个陷阱：uniform 基线 = V；跨 tokenizer 不可比
 * 原文：基线 50257 / 128256 / 151936；A 10 token CE 2.0 PPL 7.39，
 *       B 20 token CE 1.0 PPL 2.72，总 NLL 同 20 nats；bits per byte 修正
 * ============================================================ */
function pplTraps() {
  const UID = 'f11d';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, 'PPL = exp(CE)：等效猜选项数；两个陷阱让跨模型比较失效', { size: 12, color: 'var(--ink-soft)' }));

  // 左：uniform 基线条（宽 ∝ V）
  body.push(gradCard(UID, 'panel', 36, 44, 300, 180, '#c6c0af'));
  body.push(cap(52, 64, '陷阱一：乱猜基线 = 词表大小 V', { size: 10.5, color: 'var(--ink-soft)' }));
  [['GPT-2', 50257], ['Llama-3.1-8B', 128256], ['Qwen3-8B', 151936]].forEach(([name, V], i) => {
    const y = 84 + i * 36;
    body.push(cap(52, y + 10, name, { size: 9.5 }));
    body.push(`<rect x="140" y="${y}" width="${(V / 151936 * 140).toFixed(1)}" height="12" rx="3" fill="${i === 2 ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(140 + V / 151936 * 140 + 6, y + 10, `${V}`, { mono: true, size: 9.5 }));
  });
  body.push(cap(52, 208, '同一个「乱猜」，不同词表下 PPL 差 3 倍', { size: 9.5, color: 'var(--seal-deep)' }));

  // 右：tokenizer 陷阱（10 vs 20 个 token 格）
  body.push(gradCard(UID, 'panel', 360, 44, 324, 180, '#c6c0af'));
  body.push(cap(376, 64, '陷阱二：同一字符串，token 数不同', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(376, 94, 'A：10 token', { size: 9.5 }));
  for (let i = 0; i < 10; i++) body.push(`<rect x="${452 + i * 10}" y="85" width="8" height="10" rx="2" fill="#e8e4d8" stroke="#c6c0af" stroke-width="0.8"/>`);
  body.push(cap(560, 94, 'CE 2.0 → PPL 7.39', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(376, 130, 'B：20 token', { size: 9.5 }));
  for (let i = 0; i < 20; i++) body.push(`<rect x="${452 + i * 6.5}" y="121" width="5" height="10" rx="1.5" fill="#e8e4d8" stroke="#c6c0af" stroke-width="0.8"/>`);
  body.push(cap(586, 130, 'CE 1.0 → PPL 2.72', { mono: true, size: 9 }));
  body.push(cap(376, 160, '两者总 NLL 都是 20 nats：建模一样好', { size: 9.5 }));
  body.push(cap(376, 176, 'per-token PPL 却差 2.7 倍 —— B 只是摊到更多 token', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(376, 208, '格数 = token 数（10 对 20，真比例）', { size: 8.5 }));

  body.push(callout(36, 246, 648, '修正：bits per byte = 总 NLL 折 bits ÷ 原文字节数 —— tokenizer 从中消掉，跨模型可比', { h: 26, size: 10 }));
  body.push(cap(36, 292, '这也是 scaling law 论文把 CE 画在纵轴、全程固定 tokenizer 与测试集的原因（1.3）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 310, body, { label: '困惑度的两个陷阱：乱猜基线等于词表大小；同一字符串切 10 个与 20 个 token 时 per-token PPL 差 2.7 倍，bits per byte 可修正' }).svg();
}

/* ============================================================
 * 1.1 §7 — 三种目标统一为 (x', M, ℓ)：CLM / MLM / prefix-LM
 * 原文：M_CLM 下三角、M_prefix 前缀 2 双向；MLM 全 0 + 腐蚀输入；
 *       ℓ：CLM 全 1、MLM 仅被替换位置、prefix 仅续写区（T = 4 实例）
 * ============================================================ */
function maskUnify() {
  const UID = 'f11e';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '三种训练目标 = （输入 x′，可见性 M，loss mask ℓ）的三个取值', { size: 12, color: 'var(--ink-soft)' }));

  const chip = (x, y, txt, tone) => {
    const fill = tone === 'seal' ? 'var(--seal-wash)' : tone === 'off' ? 'var(--paper)' : '#f3f1ea';
    const stroke = tone === 'seal' ? 'var(--seal)' : '#c6c0af';
    return `<rect x="${x}" y="${y}" width="36" height="22" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
      `<text class="dia-mono" x="${x + 18}" y="${y + 15}" text-anchor="middle" font-size="9" fill="${tone === 'seal' ? 'var(--seal-deep)' : tone === 'off' ? 'var(--ink-faint)' : 'var(--ink)'}">${esc(txt)}</text>`;
  };
  const panels = [
    { x: 36, name: 'CLM（GPT 家族）', on: (i, j) => j <= i, xp: ['x₁', 'x₂', 'x₃', 'x₄'], xt: ['', '', '', ''], ell: ['1', '1', '1', '1'], et: ['', '', '', ''], d1: '下三角可见，每个位置都计损失', d2: '即本章式 (3)(4)' },
    { x: 254, name: 'MLM（BERT 家族）', on: () => true, xp: ['x₁', 'mask', 'x₃', 'mask'], xt: ['', 'seal', '', 'seal'], ell: ['0', '1', '0', '1'], et: ['off', 'seal', 'off', 'seal'], d1: '双向全可见，只预测被替换位置', d2: '输入被腐蚀（mask token）' },
    { x: 472, name: 'prefix-LM', on: (i, j) => (i < 2 ? j < 2 : j <= i), xp: ['x₁', 'x₂', 'x₃', 'x₄'], xt: ['', '', '', ''], ell: ['0', '0', '1', '1'], et: ['off', 'off', 'seal', 'seal'], d1: '前缀双向、续写因果', d2: '只在续写区计损失' },
  ];
  panels.forEach((p) => {
    body.push(gradCard(UID, 'panel', p.x, 44, 212, 256, '#c6c0af'));
    body.push(cap(p.x + 16, 66, p.name, { size: 11, weight: '650' }));
    body.push(matrix({ x: p.x + 16, y: 78, n: 4, cell: 18, gap: 3, on: p.on }));
    body.push(cap(p.x + 112, 96, 'M', { mono: true, size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
    body.push(cap(p.x + 16, 176, '输入 x′', { size: 9 }));
    p.xp.forEach((t, i) => body.push(chip(p.x + 16 + i * 44, 182, t, p.xt[i])));
    body.push(cap(p.x + 16, 222, 'loss mask ℓ', { size: 9 }));
    p.ell.forEach((t, i) => body.push(chip(p.x + 16 + i * 44, 228, t, p.et[i])));
    body.push(cap(p.x + 16, 268, p.d1, { size: 8.5 }));
    body.push(cap(p.x + 16, 284, p.d2, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 320, '矩阵：实心 = 可见，虚线 = 屏蔽；行 i 是被影响的位置，列 j 是被看的位置（T = 4 实例）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 332, 648, '可见性语义由 M 承担、腐蚀语义由 x′ 承担；CLM 时式 (8) 退化为 q(x_t | x_<t)', { h: 26, size: 9.5 }));
  return scene(720, 372, body, { label: 'CLM、MLM、prefix-LM 三种目标统一为输入序列、可见性矩阵与 loss mask 的三个取值，T 等于 4 的矩阵实例' }).svg();
}

/* ============================================================
 * 1.1 §8 — 采样整形：temperature 改变尖锐度，top-p 按质量切尾
 * 原文：τ→0 argmax（重复循环）、τ=1 尾部噪声、τ→∞ 均匀；
 *       top-p 集合随分布形状自适应（式 9/10）；祖先采样 = 精确样本
 * ============================================================ */
function samplingShape() {
  const UID = 'f11f';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '两个整形旋钮：温度改变尖锐度，top-p 按概率质量切掉尾部', { size: 12, color: 'var(--ink-soft)' }));

  // 左：三个温度下的分布形状（柱高示意）
  body.push(gradCard(UID, 'panel', 36, 44, 320, 200, '#c6c0af'));
  body.push(cap(52, 64, '温度 τ：logits 缩放后再 softmax（式 9）', { size: 10.5, color: 'var(--ink-soft)' }));
  const dists = [
    { x: 56, h: [60, 4, 4, 4, 4, 4], lab: 'τ→0：argmax', note: '贪心链退化成重复循环', peak: true },
    { x: 160, h: [40, 28, 16, 10, 6, 4], lab: 'τ=1：原分布', note: '长尾低质量 token 积少成多' },
    { x: 264, h: [16, 16, 16, 16, 16, 16], lab: 'τ→∞：均匀', note: '所有比值趋于 1' },
  ];
  dists.forEach((d) => {
    body.push(`<line class="dia-edge" x1="${d.x - 4}" y1="150" x2="${d.x + 78}" y2="150"/>`);
    d.h.forEach((h, i) => {
      body.push(`<rect x="${d.x + i * 13}" y="${150 - h}" width="9" height="${h}" rx="2" fill="${d.peak && i === 0 ? 'var(--seal)' : '#c9c4b8'}"/>`);
    });
    body.push(cap(d.x + 37, 166, d.lab, { size: 9, anchor: 'middle' }));
    body.push(cap(d.x + 37, 180, d.note, { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(52, 226, '柱高示意；τ 越小分布越尖，越大越平', { size: 8.5 }));

  // 右：top-p 两种分布下的保留集合
  body.push(gradCard(UID, 'panel', 380, 44, 304, 200, '#c6c0af'));
  body.push(cap(396, 64, 'top-p：累积质量 ≥ p 的最小前缀（式 10）', { size: 10.5, color: 'var(--ink-soft)' }));
  const cases = [
    { base: 120, h: [50, 30, 8, 4, 2, 1], keep: 2, lab: '分布尖锐：S 只有一两个元素' },
    { base: 196, h: [20, 18, 16, 14, 12, 10], keep: 5, lab: '分布平坦：S 放大，按质量切' },
  ];
  cases.forEach((c) => {
    body.push(`<line class="dia-edge" x1="396" y1="${c.base}" x2="500" y2="${c.base}"/>`);
    c.h.forEach((h, i) => {
      const kept = i < c.keep;
      body.push(`<rect x="${400 + i * 17}" y="${c.base - h}" width="12" height="${h}" rx="2" fill="${kept ? 'var(--seal)' : '#e8e4d8'}" stroke="${kept ? '#a83228' : '#c6c0af'}" stroke-width="0.8" opacity="${kept ? 1 : 0.7}"/>`);
    });
    body.push(cap(516, c.base - 26, '保留 S：重归一', { size: 8.5, color: 'var(--seal-deep)' }));
    body.push(cap(516, c.base - 10, '集合外清零', { size: 8.5 }));
    body.push(cap(396, c.base + 16, c.lab, { size: 8.5 }));
  });
  body.push(cap(396, 232, 'p = 0.9 示例；柱高示意，保留格数按形状自适应', { size: 8.5 }));

  body.push(callout(36, 268, 648, '祖先采样：从 q 逐位置采样再拼回上下文 —— 式 (3) 反过来用，得到模型分布的精确样本', { h: 26, size: 9.5 }));
  body.push(cap(36, 314, '两个旋钮可叠加：先按式 (9) 整形，再按式 (10) 截断；生成系统工程见 inference 维度', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 332, body, { label: '温度从 argmax 到均匀改变分布尖锐度；top-p 在尖锐分布只保留一两个元素、平坦分布保留更多，按概率质量切尾' }).svg();
}

/* ============================================================
 * 1.1 §9 — softmax 瓶颈：rank(log P) ≤ d + 2
 * 原文：Z = HWᵀ + e_N bᵀ；log P = Z − u1ᵀ；两次 rank-1 修正；
 *       Qwen3-8B d=4096 → 上限 4098 对满秩 151936（<3%）；MoS 见 2.2
 * ============================================================ */
function rankBottleneck() {
  const UID = 'f11g';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '输出头的表示上限：rank(log P) ≤ d + 2，与词表大小无关', { size: 12, color: 'var(--ink-soft)' }));

  // 分解链：H × Wᵀ → rank ≤ d，再加两次 rank-1 修正
  body.push(card(UID, 'cool', 36, 52, 120, 56, '#aebcd2', 'H', 'N×d 隐状态', { ts: 13, ss: 8.5, mono: true }));
  body.push(cap(166, 84, '×', { size: 14, anchor: 'middle' }));
  body.push(card(UID, 'cool', 180, 52, 120, 56, '#aebcd2', 'Wᵀ', 'd×V 输出头', { ts: 13, ss: 8.5, mono: true }));
  body.push(`<line class="dia-edge" x1="300" y1="80" x2="320" y2="80"/>`);
  body.push(arrowHead(324, 80, 1, 0));
  body.push(easePulse('M 300 80 H 320', 0.2, 1.0, 3.2));
  body.push(card(UID, 'mid', 324, 52, 150, 56, '#c6c0af', 'HWᵀ', '乘积 rank ≤ d', { ts: 13, ss: 8.5, mono: true }));
  body.push(cap(486, 84, '+', { size: 14, anchor: 'middle' }));
  body.push(card(UID, 'sealwash', 498, 52, 186, 56, '#cf9d92', '两次 rank-1 修正', '偏置 e_N·bᵀ + 行归一化 u·1ᵀ', { ts: 10.5, ss: 8 }));
  body.push(cap(36, 134, 'log P = Z − u·1ᵀ：rank ≤ d + 2（不含 bias 时收紧为 d + 1）—— 式 (11)', { mono: true, size: 11, color: 'var(--seal-deep)' }));

  // 上限 vs 满秩（真比例条）
  body.push(cap(36, 160, '代入 Qwen3-8B：d = 4096，V = 151936', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 184, 'rank 上限', { size: 9.5 }));
  body.push(`<rect x="130" y="174" width="${(4098 / 151936 * 520).toFixed(1)}" height="12" rx="3" fill="var(--seal)"/>`);
  body.push(cap(152, 184, '4098', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 210, '满秩', { size: 9.5 }));
  body.push(`<rect x="130" y="200" width="520" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(656, 210, '151936', { mono: true, size: 9.5 }));
  body.push(cap(130, 234, '上限不到词表大小的 3% —— 真实语言接近满秩，残差永远拟合不了', { size: 10, color: 'var(--seal-deep)' }));

  body.push(callout(36, 250, 648, '增加数据、加深主干都无效：瓶颈在输出头的线性结构；MoS 用多个低秩头的凸组合抬 rank（2.2）', { h: 26, size: 9.5 }));
  return scene(720, 292, body, { label: 'log 概率矩阵分解为 H 乘 W 转置加两次 rank-1 修正，rank 上限 d+2；Qwen3-8B 上限 4098 对满秩 151936 不到 3%' }).svg();
}

/* ============================================================
 * 1.2 §1 — DeepSeek-V3 的四个数与三个公式
 * 原文：671B 总参数 / 37B 激活 / 14.8T token / 2.788M H800 GPU-hours
 *       （pre 2664K + extension 119K + post 5K）；2N / 6ND / 2N bytes
 * ============================================================ */
function realBill() {
  const UID = 'f12a';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, 'DeepSeek-V3 的四个数，靠三个公式串起来', { size: 12, color: 'var(--ink-soft)' }));

  const nums = [
    ['671B', '总参数', 'warm', '#cbb98d'],
    ['37B', '每 token 激活', 'sealwash', '#cf9d92'],
    ['14.8T', '预训练 token', 'cool', '#aebcd2'],
    ['2.788M', 'H800 GPU-hours', 'mid', '#c6c0af'],
  ];
  nums.forEach(([t, s, g, stroke], i) => body.push(card(UID, g, 36 + i * 168, 48, 156, 68, stroke, t, s, { ts: 16, ss: 9, mono: true })));
  body.push(cap(540, 130, 'pre 2664K + ext 119K + post 5K', { mono: true, size: 7.5 }));
  body.push(cap(36, 148, 'N = 非 embedding 参数（MoE 取激活 37B），D = 训练 token 总数', { size: 9.5, color: 'var(--ink-faint)' }));

  const formulas = [
    ['前向 ≈ 2N', '每 token FLOPs'],
    ['C ≈ 6ND', '训练总计算量'],
    ['参数 = 2N bytes', 'bf16 存储'],
  ];
  formulas.forEach(([t, s], i) => body.push(card(UID, 'panel', 36 + i * 224, 158, 200, 56, '#c6c0af', t, s, { ts: 12.5, ss: 8.5, mono: true })));
  body.push(easePulse('M 136 214 V 232', 0.3, 1.2, 3.4));
  body.push(easePulse('M 360 214 V 232', 0.6, 1.2, 3.4));
  body.push(easePulse('M 584 214 V 232', 0.9, 1.2, 3.4));

  body.push(gradCard(UID, 'cool', 36, 232, 648, 44, '#aebcd2'));
  body.push(cap(52, 250, 'pre-training 2664K GPU-hours ↔ 14.8T token 可以互相核对', { size: 10.5, weight: '650' }));
  body.push(cap(52, 266, '第 9 节用三步完成这个核对：每 token 训练量 → 对齐工时 → 交叉验证', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 292, 648, '2.788M 是 GPU-hours，不是货币总成本 —— 两者不能直接互换', { h: 26, size: 10 }));
  return scene(720, 336, body, { label: 'DeepSeek-V3 四个披露数字：671B 总参数、37B 激活、14.8T token、2.788M GPU-hours，由 2N、6ND、2N bytes 三个公式联系' }).svg();
}

/* ============================================================
 * 1.2 §2 — FLOPs = 2mnk：从一次内积数起
 * 原文：Y_ij 要 k 次乘法 + k−1 次加法；mn(2k−1) ≈ 2mnk；
 *       FMA 一条指令一次乘加；4096→14336 = 117440512
 * ============================================================ */
function matmul2mnk() {
  const UID = 'f12b';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '一次矩阵乘法的计算量：从一次内积数起，2mnk', { size: 12, color: 'var(--ink-soft)' }));

  // 左：X × W → Y 网格，高亮一行一列与一个输出元素
  const grid = (gx, gy, rows, cols, hotRow, hotCol, hotCell) => {
    let s = '';
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const hot = hotCell && hotCell[0] === i && hotCell[1] === j;
      const warm = (hotRow === i) || (hotCol === j);
      s += `<rect x="${gx + j * 19}" y="${gy + i * 19}" width="16" height="16" rx="3" fill="${hot ? 'var(--seal-wash)' : warm ? '#f3ecdc' : '#f3f1ea'}" stroke="${hot ? 'var(--seal)' : warm ? '#cbb98d' : '#c6c0af'}" stroke-width="${hot ? 1.4 : 1}"/>`;
    }
    return s;
  };
  body.push(cap(40, 58, 'X: m×k', { mono: true, size: 9 }));
  body.push(grid(40, 64, 3, 4, 1, null, null));
  body.push(cap(128, 96, '×', { size: 13, anchor: 'middle' }));
  body.push(cap(146, 58, 'W: k×n', { mono: true, size: 9 }));
  body.push(grid(146, 64, 4, 3, null, 1, null));
  body.push(cap(216, 96, '=', { size: 13, anchor: 'middle' }));
  body.push(cap(234, 58, 'Y: m×n', { mono: true, size: 9 }));
  body.push(grid(234, 64, 3, 3, null, null, [1, 1]));
  body.push(cap(40, 156, '一个元素 Y_ij = X 的第 i 行 · W 的第 j 列', { size: 9.5 }));
  body.push(cap(40, 172, 'k 次乘法 + (k−1) 次加法 = 2k−1', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(40, 196, 'm = token 数（训练时是 batch 的 B·T）', { size: 9.5 }));
  body.push(cap(40, 212, 'k = 收缩维，n = 输出维', { size: 9.5, color: 'var(--ink-faint)' }));

  // 右：计数链
  body.push(card(UID, 'cool', 330, 56, 354, 52, '#aebcd2', 'mn 个元素 × (2k−1)', 'FLOPs(XW) = mn(2k−1) ≈ 2mnk（式 1）', { ts: 12, ss: 8.5, mono: true }));
  body.push(card(UID, 'panel', 330, 120, 354, 48, '#c6c0af', 'k 取千位量级时 2k−1 ≈ 2k', '相对误差 < 0.1%，全书忽略', { ts: 10.5, ss: 8.5 }));
  body.push(card(UID, 'warm', 330, 180, 354, 52, '#cbb98d', '硬件按 FMA 执行', '一条指令 = 一次乘加 = 2 FLOPs；1 MAC = 2 FLOPs', { ts: 10.5, ss: 8 }));
  body.push(easePulse('M 507 108 V 120', 0.2, 1.0, 3.2));
  body.push(easePulse('M 507 168 V 180', 0.6, 1.0, 3.2));

  body.push(cap(36, 252, '具体形状：单 token 通过 4096 → 14336 的投影', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 270, '2 × 4096 × 14336 = 117440512 FLOPs —— 第 3 节 FFN up 投影用同一组数', { mono: true, size: 10.5, color: 'var(--seal-deep)' }));
  body.push(callout(36, 286, 648, '训练时 m = B·T：teacher forcing 一次前向并行打分全部位置，per token = 总量 ÷ token 数', { h: 26, size: 9.5 }));
  return scene(720, 330, body, { label: '矩阵乘法每个输出元素是长度 k 的内积：k 次乘加共 2k−1 次运算，mn 个元素得 2mnk；硬件按 FMA 计数' }).svg();
}

/* ============================================================
 * 1.2 §3 — 前向 2N：每参数恰好一次 FMA；embedding 查表 vs 输出头
 * 原文：FLOPs = 2kn 恰为参数量 2 倍；输出头 1.05×10^9 约占 7%；
 *       形状无关命题；elementwise O(d) 忽略
 * ============================================================ */
function fwd2N() {
  const UID = 'f12c';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '前向 2N：每个参数每 token 恰好参与一次乘加', { size: 12, color: 'var(--ink-soft)' }));

  // 左：单个线性层
  body.push(gradCard(UID, 'panel', 36, 44, 320, 150, '#c6c0af'));
  body.push(cap(52, 64, '一个线性层 y = xW（单 token）', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'data', 52, 78, 70, 36, '#c6c0af', 'x: 1×k', null, { ts: 10, mono: true }));
  body.push(`<line class="dia-edge" x1="122" y1="96" x2="146" y2="96"/>`);
  body.push(arrowHead(150, 96, 1, 0));
  body.push(card(UID, 'cool', 150, 78, 90, 36, '#aebcd2', 'W: k×n', null, { ts: 10, mono: true }));
  body.push(`<line class="dia-edge" x1="240" y1="96" x2="264" y2="96"/>`);
  body.push(arrowHead(268, 96, 1, 0));
  body.push(card(UID, 'cool', 268, 78, 70, 36, '#aebcd2', 'y: 1×n', null, { ts: 10, mono: true }));
  body.push(easePulse('M 122 96 H 146', 0.1, 0.9, 3));
  body.push(easePulse('M 240 96 H 264', 0.5, 0.9, 3));
  body.push(cap(52, 140, 'W 有 kn 个参数 → FLOPs = 2kn', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 158, '恰好 2 倍：每个参数参与一次 FMA', { size: 9.5 }));
  body.push(cap(52, 180, '逐层求和即式 (2)：FLOPs_fwd ≈ 2N', { mono: true, size: 10 }));

  // 右：两个 V×d 矩阵的不同待遇
  body.push(gradCard(UID, 'panel', 380, 44, 304, 150, '#c6c0af'));
  body.push(cap(396, 64, '两个 V×d 矩阵，计算量完全不同', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'data', 396, 76, 272, 32, '#c6c0af', 6));
  body.push(cap(408, 96, '输入 embedding：查表（gather）', { size: 9.5 }));
  body.push(cap(656, 96, '0 FLOPs', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'sealwash', 396, 114, 272, 32, '#cf9d92', 6));
  body.push(cap(408, 134, '输出头：完整 matmul', { size: 9.5 }));
  body.push(cap(656, 134, '2Vd', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(396, 166, 'Llama 输出头每 token 1.05×10^9，约占前向 7%', { size: 9 }));
  body.push(cap(396, 182, 'shape 相同、内存里各占一份 Vd —— 别混淆', { size: 8.5, color: 'var(--ink-faint)' }));

  // 底：形状无关
  body.push(gradCard(UID, 'cool', 36, 212, 648, 44, '#aebcd2'));
  body.push(cap(52, 230, 'FLOPs 与形状无关：24 层宽模型 vs 48 层窄模型，参数量相同 → 计算量相同', { size: 10, weight: '650' }));
  body.push(cap(52, 246, '深浅取舍改变的是并行度、优化行为与表达结构，不是这个数', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 272, 648, 'RMSNorm、SiLU、residual add 每层每 token 只有 O(d) 次，相对 2N 低约一个 d 因子，忽略；attention 打分第 6 节另计', { h: 26, size: 9.5 }));
  return scene(720, 316, body, { label: '线性层 FLOPs 恰为参数量两倍，逐层求和得前向 2N；输入 embedding 查表零 FLOPs，输出头是完整 matmul 约占前向 7%' }).svg();
}

/* ============================================================
 * 1.2 §6 — attention 二次项：2LTd 随 T 增长，T* ≈ 53K 追平
 * 原文：T 4096/32768/131072 → 1.07e9/8.59e9/3.44e10，占前向 6.7%/36%/70%；
 *       FlashAttention 不减 FLOPs
 * ============================================================ */
function attnQuad() {
  const UID = 'f12d';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, 'attention 的计算量随 T² 上涨：长上下文下反超参数项', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(130, 52, 'attention 占每 token 完整前向的比例（分母含 attention 本身；参数项 2N + 输出头 ≈ 1.50×10^10，条宽真比例）', { size: 9.5, color: 'var(--ink-soft)' }));

  const rows = [
    [4096, 6.7, '1.07×10^9'],
    [32768, 36, '8.59×10^9'],
    [131072, 70, '3.44×10^10'],
  ];
  rows.forEach(([T, pct, val], i) => {
    const y = 62 + i * 50;
    body.push(cap(36, y + 12, `T = ${T}`, { mono: true, size: 10 }));
    body.push(`<rect x="130" y="${y}" width="440" height="16" rx="4" fill="#e8e4d8" stroke="#c6c0af" stroke-width="0.8"/>`);
    body.push(`<rect class="sig-bar" style="--i:${i * 0.6}" x="130" y="${y}" width="${(pct / 100 * 440).toFixed(1)}" height="16" rx="4" fill="var(--seal)"/>`);
    body.push(cap(578, y + 12, `${pct}%`, { mono: true, size: 10, color: 'var(--seal-deep)' }));
    body.push(cap(628, y + 12, val, { mono: true, size: 8.5 }));
  });
  body.push(cap(130, 226, '交叉点 T* = N/(Ld) ≈ 5.3×10^4（53K）：attention 追平参数项 2N', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 248, 'GQA 共享 K/V 削减的是投影参数与 KV cache，不削减打分与加权和 —— 式 (6) 的 d 仍是 4096', { size: 9.5 }));
  body.push(callout(36, 264, 648, 'FlashAttention 不减少这些 FLOPs —— 它只把 T×T 打分矩阵从显存里消掉，省的是内存与访存带宽（4.1）', { h: 26, size: 9.5 }));
  return scene(720, 306, body, { label: '三个序列长度下 attention 占每 token 完整前向 6.7%、36%、70%（分母含 attention 本身），交叉点约 53K；FlashAttention 省内存不减 FLOPs' }).svg();
}

/* ============================================================
 * 1.2 §8 — 显存四项预算：参数 / 激活 / KV cache / 优化器态
 * 原文：16 GB 地板；B8 T4096 256 GiB、T131072 138 MB/token P 占 97%；
 *       满窗 KV 16 GiB；优化器 128→80 GB；训练权重相关 ≈16N = 8× 推理
 * ============================================================ */
function memFour() {
  const UID = 'f12e';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '显存的四项独立预算，各有各的压缩手段', { size: 12, color: 'var(--ink-soft)' }));

  const items = [
    { x: 36, y: 48, g: 'warm', stroke: '#cbb98d', t: '① 参数：2N bytes（bf16）', big: '≈ 16 GB', d: 'Llama-3.1-8B：8.03×10^9 × 2 —— 推理显存的地板', lever: '压缩：fp32 4N → bf16 2N → 4-bit N/2' },
    { x: 372, y: 48, g: 'cool', stroke: '#aebcd2', t: '② 激活：B·T·L·(65536+16T)×2', big: '256 GiB / step', d: 'B=8、T=4096；T=131072 时 138 MB/token，P 占 97%', lever: '压缩：激活检查点 / FlashAttention' },
    { x: 36, y: 184, g: 'sealwash', stroke: '#cf9d92', t: '③ KV cache：2·L·H_kv·d_head·T·B·b', big: '16 GiB', d: '满窗 131072、B=1、bf16 —— 与权重同量级', lever: '压缩：MQA / GQA / MLA（4.1）' },
    { x: 372, y: 184, g: 'mid', stroke: '#c6c0af', t: '④ 优化器态：(4+2c)·N bytes', big: '128 → 80 GB', d: 'fp32 矩估计 c=4 → 8-bit 矩估计 c=1（权重相关合计）', lever: '压缩：8-bit 矩估计 / ZeRO 分片' },
  ];
  items.forEach((it) => {
    body.push(gradCard(UID, it.g, it.x, it.y, 312, 120, it.stroke));
    body.push(cap(it.x + 16, it.y + 24, it.t, { size: 10.5, weight: '650' }));
    body.push(cap(it.x + 16, it.y + 50, it.big, { mono: true, size: 15, color: 'var(--ink)' }));
    body.push(cap(it.x + 16, it.y + 70, it.d, { size: 8.5 }));
    body.push(cap(it.x + 16, it.y + 92, it.lever, { size: 8.5, color: 'var(--seal-deep)' }));
  });

  body.push(cap(36, 332, '训练权重相关显存 ≈ 16N bytes（fp32 矩估计）= 推理权重预算的 8 倍', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(callout(36, 348, 648, '四项互相独立：量化移动①、重计算压住②、GQA/MLA 压缩③、8-bit 矩估计缩小④', { h: 26, size: 9.5 }));
  return scene(720, 392, body, { label: '显存四项预算：参数 16 GB、激活 256 GiB 每 step、KV cache 满窗 16 GiB、优化器态 128 到 80 GB，各有压缩手段' }).svg();
}

/* ============================================================
 * 1.2 §9 — 两个锚点逐项算：Llama 参数闭环 + DeepSeek 三步核对
 * 原文：41.9M + 176.2M = 218.1M ×32 = 6.98B；+2×525M = 8.03B；
 *       3.29e24 ÷ (2.664M×3600) = 3.43e14；1543 token/s × 222G 交叉验证
 * ============================================================ */
function anchorsReconcile() {
  const UID = 'f12f';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '两个锚点逐项算：参数闭环，GPU-hours 核对', { size: 12, color: 'var(--ink-soft)' }));

  // 左：Llama 逐项
  body.push(gradCard(UID, 'panel', 36, 44, 320, 280, '#c6c0af'));
  body.push(cap(52, 66, 'Llama-3.1-8B：config 字段逐项乘出', { size: 10.5, color: 'var(--ink-soft)' }));
  const rows = [
    ['每层 attention（Q+KV+O）', '41.9M', false],
    ['每层 FFN（3·d·d_ff）', '176.2M', false],
    ['层计 × 32 层', '6.98B', true],
    ['embedding + 独立输出头', '2 × 525M', false],
    ['总参数', '8.03B', true],
  ];
  rows.forEach(([lab, val, hot], i) => {
    const y = 88 + i * 22;
    body.push(cap(52, y, lab, { size: 9.5 }));
    body.push(cap(340, y, val, { mono: true, size: 9.5, anchor: 'end', color: hot ? 'var(--seal-deep)' : 'var(--ink)', weight: hot ? '650' : undefined }));
  });
  body.push(`<line x1="52" y1="192" x2="340" y2="192" stroke="var(--rule)" stroke-width="1"/>`);
  body.push(cap(52, 210, '前向 2N + 2Vd ≈ 1.50×10^10 /token', { mono: true, size: 9.5 }));
  body.push(cap(52, 228, '训练 6N + 6Vd ≈ 4.50×10^10 /token', { mono: true, size: 9.5 }));
  body.push(cap(52, 246, '权重 8.03×10^9 × 2 = 1.61×10^10 bytes', { mono: true, size: 9.5 }));
  body.push(cap(52, 264, '= 16 GB，与第 8 节①闭环', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 288, '层参数 vs 总参数（真比例）', { size: 8.5 }));
  body.push(`<rect x="52" y="296" width="${(6.98 / 8.03 * 288).toFixed(1)}" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(`<rect x="${52 + 6.98 / 8.03 * 288 + 3}" y="296" width="${(1.05 / 8.03 * 288).toFixed(1)}" height="12" rx="3" fill="var(--seal)"/>`);

  // 右：DeepSeek 三步
  body.push(gradCard(UID, 'panel', 380, 44, 304, 280, '#c6c0af'));
  body.push(cap(396, 66, 'DeepSeek-V3：三步核对', { size: 10.5, color: 'var(--ink-soft)' }));
  const steps = [
    ['① 算每 token 训练量', '6 × 37B = 222G FLOPs', '前向 74G'],
    ['② 对齐工时与语料', '3.29×10^24 ÷ (2.664M × 3600)', '= 3.43×10^14 FLOPS / 卡'],
    ['③ 交叉验证', '1543 token/s × 222G', '= 3.43×10^14，与②一致'],
  ];
  steps.forEach(([t, l2, l3], i) => {
    const y = 78 + i * 74;
    body.push(gradCard(UID, i === 2 ? 'sealwash' : 'cool', 396, y, 272, 64, i === 2 ? '#cf9d92' : '#aebcd2', 8));
    body.push(cap(408, y + 18, t, { size: 9.5, weight: '650' }));
    body.push(cap(408, y + 36, l2, { mono: true, size: 9 }));
    body.push(cap(408, y + 54, l3, { size: 9, color: 'var(--seal-deep)' }));
    if (i < 2) {
      body.push(`<line class="dia-edge" x1="532" y1="${y + 64}" x2="532" y2="${y + 70}"/>`);
      body.push(arrowHead(532, y + 74, 0, 1));
      body.push(easePulse(`M 532 ${y + 64} V ${y + 70}`, 0.3 + i * 0.5, 0.9, 3));
    }
  });

  body.push(callout(36, 346, 648, '误用全训练 2.788M 小时会得到 3.27×10^14 —— 只差 5%，但范围已经混了', { h: 26, size: 9.5 }));
  body.push(cap(36, 394, 'MoE 本质：总参数 84 倍、权重 1.34 TB 对 16 GB；per-token 前向只 4.9 倍（74G 对 15G）—— 内存与计算解耦', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 412, body, { label: 'Llama 参数逐项加出 8.03B 与 16 GB 闭环；DeepSeek-V3 三步核对得每卡持续 3.43×10^14 FLOPS 并交叉验证' }).svg();
}

/* ============================================================
 * 1.2 §10 — 算术强度：decode ≈1 / batch ≈B / prefill ≈T 对 GPU 脊点
 * 原文：峰值 FLOPS ÷ 带宽比 1 高两个数量级以上；decode 带宽瓶颈；
 *       训练 ∝ B·T
 * ============================================================ */
function intensityAxis() {
  const UID = 'f12g';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '算术强度 = FLOPs ÷ 访存字节：决定带宽还是算力先卡住', { size: 12, color: 'var(--ink-soft)' }));

  // 区域带 + 数轴（log，位置示意）
  body.push(`<rect x="60" y="96" width="340" height="54" rx="8" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8" opacity="0.55"/>`);
  body.push(`<rect x="400" y="96" width="260" height="54" rx="8" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8" opacity="0.7"/>`);
  body.push(cap(230, 118, '带宽瓶颈：算力大量闲置', { size: 10.5, anchor: 'middle' }));
  body.push(cap(530, 118, '计算瓶颈', { size: 10.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="150" x2="656" y2="150"/>`);
  body.push(arrowHead(660, 150, 1, 0));
  const ticks = [[100, 'decode ≈ 1'], [260, 'batch ≈ B'], [420, 'GPU 脊点'], [580, 'prefill ≈ T']];
  ticks.forEach(([x, lab], i) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="145" x2="${x}" y2="155"/>`);
    body.push(`<circle cx="${x}" cy="150" r="4" fill="${i === 2 ? 'var(--seal)' : 'var(--ink-soft)'}"/>`);
    body.push(cap(x, 170, lab, { mono: i < 3, size: 9.5, anchor: 'middle' }));
  });
  body.push(cap(60, 186, 'log 轴，位置示意；脊点 = 峰值 FLOPS ÷ 显存带宽，比 1 高两个数量级以上', { size: 8.5 }));
  body.push(easePulse('M 100 150 H 580', 0.3, 3.2, 3.6));

  const cards = [
    ['decode：2N ÷ 2N ≈ 1', '每 token 读一遍全部权重'],
    ['batched decode：≈ B', '2NB FLOPs，权重仍只读一遍'],
    ['prefill：≈ T', '2NT FLOPs，权重只读一遍'],
  ];
  cards.forEach(([t, s], i) => body.push(card(UID, 'panel', 36 + i * 224, 198, 200, 56, '#c6c0af', t, s, { ts: 10, ss: 8, mono: true })));
  body.push(callout(36, 272, 648, '同一份权重、不同阶段、不同瓶颈 —— prefill/decode 分开调度定价；训练强度 ∝ B·T，所以追求大 batch', { h: 26, size: 9.5 }));
  return scene(720, 316, body, { label: '算术强度数轴：decode 约 1、批处理约 B、prefill 约 T，GPU 脊点比 1 高两个数量级，左侧带宽瓶颈右侧计算瓶颈' }).svg();
}

/* ============================================================
 * 1.3 §1 — 三条幂律：log-log 直线，10 倍投入换固定比例
 * 原文：α_N 0.076（×10 → ×0.84）、α_D 0.095、α_C 0.050（×10 → ×0.89）；
 *       测量条件互斥；无拐点无饱和
 * ============================================================ */
function powerLaws() {
  const UID = 'f13a';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '三条幂律：log-log 下是直线，10 倍投入换固定比例的下降', { size: 12, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 60, 52, 636, 190, '#c6c0af', 8));

  // 坐标：logx ∈ [0,2] → x 76..680；logL 降 0.25 → y 56..230
  const X = (u) => 76 + u * 302;
  const Y = (v) => 230 - (v / 0.30) * 174;
  body.push(`<line class="dia-edge" x1="76" y1="56" x2="76" y2="230"/>`);
  body.push(`<line class="dia-edge" x1="76" y1="230" x2="680" y2="230"/>`);
  body.push(arrowHead(76, 54, 0, -1));
  body.push(arrowHead(684, 230, 1, 0));
  body.push(cap(76, 48, 'log L', { mono: true, size: 10 }));
  [[0, '×1'], [1, '×10'], [2, '×100']].forEach(([u, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(u)}" y1="230" x2="${X(u)}" y2="235"/>`);
    body.push(cap(X(u), 248, lab, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  body.push(cap(378, 264, '资源投入（N / D / C，log 刻度）', { size: 10, anchor: 'middle' }));

  // 三条直线（斜率 = −α，起点为示意截距）
  const laws = [
    { a: 0.076, b: 0.22, stroke: 'var(--ink)', dash: '', lab: 'L(N)：斜率 −0.076，×10 → ×0.84' },
    { a: 0.095, b: 0.27, stroke: 'rgb(168 50 40 / 0.75)', dash: '', lab: 'L(D)：斜率 −0.095' },
    { a: 0.050, b: 0.13, stroke: 'var(--ink-soft)', dash: '5 4', lab: 'L(C)：斜率 −0.050，×10 → ×0.89' },
  ];
  laws.forEach((l, i) => {
    const d = `M ${X(0)} ${Y(l.b).toFixed(1)} L ${X(2)} ${Y(l.b - 2 * l.a).toFixed(1)}`;
    body.push(`<path d="${d}" fill="none" stroke="${l.stroke}" stroke-width="1.7"${l.dash ? ` stroke-dasharray="${l.dash}"` : ''}/>`);
    if (i === 0) body.push(easePulse(d, 0.3, 3.6, 3.4));
  });
  // 图例（右上角，避开曲线）
  laws.forEach((l, i) => {
    const y = 72 + i * 16;
    body.push(`<line x1="452" y1="${y - 4}" x2="476" y2="${y - 4}" stroke="${l.stroke}" stroke-width="1.7"${l.dash ? ` stroke-dasharray="${l.dash}"` : ''}/>`);
    body.push(cap(484, y, l.lab, { size: 9 }));
  });

  body.push(cap(76, 288, '测量条件：L(N) 数据充足训到收敛；L(D) 模型足够大取 early stopping 最优 —— 各自假设另两个不构成瓶颈', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 302, 648, '没有拐点、没有饱和：规模即收益；但收益递减是幂律式的 —— 10 倍算力换不到 11% 的 loss 下降', { h: 26, size: 9.5 }));
  return scene(720, 344, body, { label: '三条单变量幂律在 log-log 坐标下是斜率负 α 的直线：参数 10 倍 loss 乘 0.84，算力 10 倍乘 0.89' }).svg();
}

/* ============================================================
 * 1.3 §3 — 分配律：N_opt ∝ C^0.45、D_opt ∝ C^0.55，a+b=1
 * 原文：G ≈ 1.34；Table 2 三法 a ∈ [0.46,0.50]、b ∈ [0.50,0.54]；
 *       20 token/参数不是不变量。三个预算的数值按式 (5)(6) 实算
 * ============================================================ */
function allocationSplit() {
  const UID = 'f13b';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '预算分配律：模型与数据近似各按 √C 增长', { size: 12, color: 'var(--ink-soft)' }));

  // 左：三个预算下的 N_opt / D_opt（log 宽度示意）
  body.push(gradCard(UID, 'panel', 36, 44, 380, 220, '#c6c0af'));
  body.push(cap(52, 66, '三个预算下的最优分配（式 (5)(6) 解出，G ≈ 1.34）', { size: 10, color: 'var(--ink-soft)' }));
  const budgets = [
    ['C=10^23', 1.34e10, 1.24e12],
    ['C=10^24', 3.78e10, 4.41e12],
    ['C=10^25', 1.06e11, 1.57e13],
  ];
  const wOf = (v) => (Math.log10(v) - 9) * 52;
  budgets.forEach(([lab, N, D], i) => {
    const y = 84 + i * 50;
    body.push(cap(52, y + 12, lab, { mono: true, size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${i * 0.5}" x="130" y="${y}" width="${wOf(N).toFixed(1)}" height="12" rx="3" fill="#aebcd2"/>`);
    body.push(cap(130 + wOf(N) + 6, y + 10, N >= 1e11 ? `${(N / 1e11).toFixed(1)}×10^11` : `${(N / 1e10).toFixed(1)}×10^10`, { mono: true, size: 8 }));
    body.push(`<rect class="sig-bar" style="--i:${i * 0.5 + 0.25}" x="130" y="${y + 16}" width="${wOf(D).toFixed(1)}" height="12" rx="3" fill="#cbb98d"/>`);
    body.push(cap(130 + wOf(D) + 6, y + 26, D >= 1e13 ? `${(D / 1e13).toFixed(1)}×10^13` : `${(D / 1e12).toFixed(1)}×10^12`, { mono: true, size: 8 }));
  });
  body.push(cap(52, 248, '条宽 log 示意；C ×10 → N ×2.8、D ×3.5（a≈0.45，b≈0.55）', { size: 8.5 }));

  // 右：指数与三法弥散
  body.push(gradCard(UID, 'panel', 440, 44, 244, 220, '#c6c0af'));
  body.push(cap(456, 66, '分配指数', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(456, 92, 'a + b = 1', { mono: true, size: 14, color: 'var(--ink)' }));
  body.push(cap(456, 112, 'a = β/(α+β) ≈ 0.45', { mono: true, size: 9.5 }));
  body.push(cap(456, 128, 'b = α/(α+β) ≈ 0.55', { mono: true, size: 9.5 }));
  body.push(cap(456, 152, '三法弥散（Table 2）：', { size: 9.5 }));
  body.push(cap(456, 168, 'a ∈ [0.46, 0.50]', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(456, 184, 'b ∈ [0.50, 0.54]', { mono: true, size: 10 }));
  body.push(cap(456, 208, '弥散本身就是测量精度的一部分', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(456, 224, '「20 token/参数」不是不变量：D/N 随 C 缓变', { size: 8.5 }));
  body.push(cap(456, 248, '约束自动满足：6·N_opt·D_opt = C', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 286, 648, '数据指数 β 更小，数据拿到的份额更大：预算增长时略偏向数据 —— 而不是 Kaplan 的「大头给模型」', { h: 26, size: 9.5 }));
  return scene(720, 330, body, { label: '三个预算下 N_opt 与 D_opt 按 0.45 与 0.55 次幂增长，a+b=1 保证约束满足；三法弥散 a 在 0.46 到 0.50' }).svg();
}

/* ============================================================
 * 1.3 §5 — 全生命周期：TC = 6ND + 2NQ，打平 Q* ≈ 3×10^13
 * 原文：Meta 8B×15T L1.948 推理 15G；optimal 35B×3.3T L1.925 推理 69G；
 *       8B 到 1.925 需 48T（2.2×10^24，3.2 倍）；Q* ≈ 2× 训练数据量
 * ============================================================ */
function lifecycleCost() {
  const UID = 'f13c';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '训练最优 ≠ 部署最优：推理量 Q 进入目标，最优模型向小偏移', { size: 12, color: 'var(--ink-soft)' }));

  // 左：两个方案
  body.push(gradCard(UID, 'panel', 36, 44, 300, 200, '#c6c0af'));
  body.push(cap(52, 66, 'Llama-3.1-8B · 训练预算同为 6.8×10^23', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'sealwash', 52, 76, 268, 64, '#cf9d92', 8));
  body.push(cap(64, 94, 'Meta 实际：8B × 15T', { size: 10.5, weight: '650' }));
  body.push(cap(64, 112, 'L ≈ 1.948 · 推理 15G/token', { mono: true, size: 8.5 }));
  body.push(cap(64, 128, '到 L=1.925 需 48T（训练费 3.2 倍）', { size: 8 }));
  body.push(gradCard(UID, 'cool', 52, 150, 268, 64, '#aebcd2', 8));
  body.push(cap(64, 168, 'compute-optimal：35B × 3.3T', { size: 10.5, weight: '650' }));
  body.push(cap(64, 186, 'L ≈ 1.925 · 推理 69G/token', { mono: true, size: 8.5 }));
  body.push(cap(64, 202, '推理每 token 贵 4.6 倍', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 234, '过度训练：有意训到远超 compute-optimal 的 D', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：TC(Q) 两条线交于 Q*
  body.push(gradCard(UID, 'panel', 360, 44, 324, 200, '#c6c0af'));
  body.push(cap(376, 66, '总计算量 TC = 6ND + 2NQ（式 8）', { size: 10, color: 'var(--ink-soft)' }));
  const QX = (lq) => 396 + (lq - 12) * 88;
  const TY = (lt) => 200 - (lt - 23.5) * 50;
  body.push(`<line class="dia-edge" x1="396" y1="80" x2="396" y2="200"/>`);
  body.push(`<line class="dia-edge" x1="396" y1="200" x2="660" y2="200"/>`);
  body.push(arrowHead(664, 200, 1, 0));
  const tcA = (lq) => Math.log10(2.2e24 + 1.5e10 * Math.pow(10, lq));
  const tcB = (lq) => Math.log10(6.8e23 + 6.9e10 * Math.pow(10, lq));
  const pathOf = (f) => {
    const pts = [];
    for (let lq = 12; lq <= 15.001; lq += 0.1) pts.push(`${QX(lq).toFixed(1)} ${TY(f(lq)).toFixed(1)}`);
    return 'M' + pts.join(' L');
  };
  const pA = pathOf(tcA), pB = pathOf(tcB);
  body.push(`<path d="${pA}" fill="none" stroke="var(--seal)" stroke-width="1.7"/>`);
  body.push(`<path d="${pB}" fill="none" stroke="var(--ink)" stroke-width="1.7"/>`);
  body.push(easePulse(pA, 0.3, 3.4, 3.2));
  // 交点 Q* ≈ 2.81e13（log 13.45）
  const qx = QX(13.45), qy = TY(tcA(13.45));
  body.push(`<line x1="${qx.toFixed(1)}" y1="${qy.toFixed(1)}" x2="${qx.toFixed(1)}" y2="200" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3" opacity="0.6"/>`);
  body.push(`<circle class="sig-diag" style="--i:1" cx="${qx.toFixed(1)}" cy="${qy.toFixed(1)}" r="8" fill="none" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(`<circle cx="${qx.toFixed(1)}" cy="${qy.toFixed(1)}" r="4" fill="var(--seal)"/>`);
  body.push(cap(404, 96, '打平 Q* ≈ 3×10^13', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(404, 110, '≈ 训练数据量的 2 倍', { size: 8.5 }));
  body.push(`<path d="M 492 106 L ${(qx - 7).toFixed(1)} ${(qy - 7).toFixed(1)}" fill="none" stroke="var(--seal)" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.6"/>`);
  body.push(`<line x1="560" y1="168" x2="578" y2="168" stroke="var(--seal)" stroke-width="1.7"/>`);
  body.push(cap(584, 172, '8B 过度训练', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(656, 76, '35B 训练最优', { size: 8.5, anchor: 'end' }));
  [12, 13, 14, 15].forEach((lq) => body.push(cap(QX(lq), 214, `10^${lq}`, { mono: true, size: 8, anchor: 'middle' })));
  body.push(cap(528, 234, '终身推理量 Q（token，log）', { size: 8.5, anchor: 'middle' }));

  body.push(callout(36, 268, 648, '开放权重模型的实际 Q 远超 Q* —— 过度训练全生命周期更省钱；compute-optimal 律是训练预算的最优，不是部署的最优', { h: 26, size: 9.5 }));
  body.push(cap(36, 316, '边际视角：减小 N 省 2Q FLOPs 推理费，代价是追加数据保 loss —— Q 越大，最优点越偏向小模型', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 334, body, { label: '两个方案的全生命周期总计算量随推理量 Q 变化，交于打平点 Q* 约 3×10^13 token；超过后过度训练的 8B 方案更省' }).svg();
}

/* ============================================================
 * 1.3 §6 — MoE：N_act 付 FLOPs，N_tot 装容量
 * 原文：DeepSeekMoE 16B（2.8B 激活）约 40% 计算量达 LLaMA2-7B 性能；
 *       fine-grained C(n,k)→C(mn,mk)；共享 expert；内存与通信照付
 * ============================================================ */
function moeScaling() {
  const UID = 'f13d';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, 'MoE 拆开 N 的两个角色：激活参数付 FLOPs，总参数装容量', { size: 12, color: 'var(--ink-soft)' }));

  // 左：总参数 vs 激活（真比例）
  body.push(gradCard(UID, 'panel', 36, 44, 320, 180, '#c6c0af'));
  body.push(cap(52, 66, 'DeepSeekMoE 16B：总参数 vs 激活（真比例）', { size: 10, color: 'var(--ink-soft)' }));
  body.push(`<rect x="52" y="80" width="288" height="16" rx="4" fill="#c9c4b8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="52" y="80" width="${(2.8 / 16 * 288).toFixed(1)}" height="16" rx="4" fill="var(--seal)"/>`);
  body.push(cap(52, 114, '总 N_tot = 16B', { mono: true, size: 9.5 }));
  body.push(cap(170, 114, '激活 N_act = 2.8B', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 138, 'C ≈ 6·N_act·D：FLOPs 只按激活部分计', { size: 9.5 }));
  body.push(cap(52, 156, '容量项 A/N^α 由 N_tot ≫ N_act 摊薄', { size: 9.5 }));
  body.push(cap(52, 174, '→ 同等 FLOPs 下 loss 曲线系统性低于 dense', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 196, '共享 expert 常驻激活；m 倍细保持 N_act 不变', { size: 9 }));
  body.push(cap(52, 212, 'fine-grained：C(n,k) → C(mn,mk)，专家子集更多', { size: 9 }));

  // 右：40% 锚点（真比例）
  body.push(gradCard(UID, 'panel', 380, 44, 304, 180, '#c6c0af'));
  body.push(cap(396, 66, '锚点：达到 LLaMA2-7B 的下游性能', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(396, 96, 'LLaMA2-7B', { size: 9.5 }));
  body.push(`<rect x="490" y="86" width="180" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(676, 96, '100%', { mono: true, size: 9 }));
  body.push(cap(396, 130, 'DeepSeekMoE 16B', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="490" y="120" width="72" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(568, 130, '≈ 40%', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(396, 158, '计算量约为 dense 基线的 40%（论文摘要）', { size: 9.5 }));
  body.push(cap(396, 176, '条宽真比例（100% 对 40%）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(396, 204, '路由与负载均衡、expert 并行通信是另外的代价', { size: 9 }));

  body.push(callout(36, 246, 648, '「免费」的容量只指不进 FLOPs —— 总参数的内存（1.2 式 7）、路由与通信照付；上限由内存与通信决定', { h: 26, size: 9.5 }));
  body.push(cap(36, 294, 'compute-optimal 推导仍是式 (3)–(5)：N 换 N_act，系数换 MoE 家族的拟合值', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 312, body, { label: 'DeepSeekMoE 16B 总参数中只有 2.8B 激活付 FLOPs；以约 40% 计算量达到 LLaMA2-7B 性能，容量由总参数承担' }).svg();
}

/* ============================================================
 * 1.3 §7 — 涌现的测量学：平滑 p(N) 经 EM = p^L 放大成跳变
 * 原文：p 0.80→0.95（+0.15），L=8 时 EM 0.168→0.663（+0.50）；
 *       涌现点随 L 右移；地板 ~1/n；92%+ 案例两类 metric；Pythia 154 checkpoints
 *       c,k 按练习 4 定标：p(10^9)=0.90、p(10^11)=0.99 → k=0.5, c≈3162
 * ============================================================ */
function emergenceArtifact() {
  const UID = 'f13e';
  const body = [gradDefs(UID, RAMP)];
  body.push(cap(36, 24, '平滑的能力 + 非线性的计分 = 视觉上的相变', { size: 12, color: 'var(--ink-soft)' }));

  const C = 3162, K = 0.5;
  const pOf = (ln) => 1 - C * Math.pow(10, -K * ln);

  // 左：per-token 正确率平滑上升
  body.push(gradCard(UID, 'panel', 36, 44, 280, 220, '#c6c0af'));
  body.push(cap(52, 66, 'per-token 正确率 p(N)：平滑幂律', { size: 10, color: 'var(--ink-soft)' }));
  const LX = (ln) => 60 + (ln - 8) * 78.7;
  const PY = (p) => 220 - ((p - 0.6) / 0.4) * 140;
  body.push(`<line class="dia-edge" x1="60" y1="80" x2="60" y2="220"/>`);
  body.push(`<line class="dia-edge" x1="60" y1="220" x2="296" y2="220"/>`);
  const pPts = [];
  for (let ln = 8; ln <= 11.001; ln += 0.1) pPts.push(`${LX(ln).toFixed(1)} ${PY(pOf(ln)).toFixed(1)}`);
  const pPath = 'M' + pPts.join(' L');
  body.push(`<path d="${pPath}" fill="none" stroke="var(--ink)" stroke-width="1.7"/>`);
  body.push(easePulse(pPath, 0.3, 3.2, 3.2));
  // 0.80 → 0.95 两个标记点（ln 8.4 / 9.6）
  [[8.4, 0.80], [9.6, 0.95]].forEach(([ln, p]) => {
    body.push(`<circle cx="${LX(ln).toFixed(1)}" cy="${PY(p).toFixed(1)}" r="4" fill="var(--seal)"/>`);
  });
  body.push(cap(LX(8.4) + 10, PY(0.8) + 16, '0.80', { mono: true, size: 8.5 }));
  body.push(cap(LX(9.6) + 8, PY(0.95) - 8, '0.95', { mono: true, size: 8.5 }));
  body.push(cap(52, 244, 'p 平滑上升 0.80 → 0.95（+0.15）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 258, 'log N（8 → 11）', { mono: true, size: 8 }));

  // 右：EM = p^L，L 越大跳变越右移
  body.push(gradCard(UID, 'panel', 340, 44, 344, 220, '#c6c0af'));
  body.push(cap(356, 66, 'Exact Match = p^L：题目越长，跳变越右移', { size: 10, color: 'var(--ink-soft)' }));
  const RX = (ln) => 364 + (ln - 8) * 98.7;
  const EY = (e) => 220 - e * 140;
  body.push(`<line class="dia-edge" x1="364" y1="80" x2="364" y2="220"/>`);
  body.push(`<line class="dia-edge" x1="364" y1="220" x2="660" y2="220"/>`);
  // 地板区（示意）
  body.push(`<rect x="364" y="208" width="296" height="12" fill="var(--seal-wash)" opacity="0.6"/>`);
  body.push(cap(386, 216, '地板 ~1/n（示意）', { size: 7.5, color: 'var(--seal-deep)' }));
  const Ls = [[1, 'var(--ink-soft)', '5 4'], [8, 'var(--seal)', ''], [64, 'var(--ink)', '']];
  let em8Path = '';
  Ls.forEach(([L, stroke, dash]) => {
    const pts = [];
    for (let ln = 8; ln <= 11.001; ln += 0.05) pts.push(`${RX(ln).toFixed(1)} ${EY(Math.pow(pOf(ln), L)).toFixed(1)}`);
    const d = 'M' + pts.join(' L');
    if (L === 8) em8Path = d;
    body.push(`<path d="${d}" fill="none" stroke="${stroke}" stroke-width="1.6"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`);
  });
  // 脉冲与 L=8 曲线共用同一采样点列，保证脉冲点贴线（不离线）
  body.push(easePulse(em8Path, 0.6, 3.0, 3.2));
  body.push(cap(656, 74, 'L=1', { mono: true, size: 8.5, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(656, 104, 'L=8', { mono: true, size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(656, 140, 'L=64', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(356, 244, 'L=8：EM 从 0.168 跳到 0.663（+0.50）—— 放大 3 倍多', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(356, 258, '过渡宽度与 L 无关；L 只平移涌现点；地板下与全错不可区分', { size: 8.5 }));

  body.push(cap(36, 292, '92%+ 的报告案例落在 Exact Match / Multiple-Choice Grade 之下；换连续 metric 重画，跳变消失', { size: 10 }));
  body.push(callout(36, 308, 648, '检验靠 checkpoint 密度：Pythia 16 模型 × 154 checkpoints、OLMo 2 数据日志全开放 —— 平滑还是跳变可直接分辨', { h: 26, size: 9.5 }));
  return scene(720, 352, body, { label: 'per-token 正确率平滑上升，Exact Match 取 p 的 L 次方后变成右移的跳变曲线；地板区与阈值化制造相变视觉效果' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    slug: '01-foundations/01-formulation',
    replacesBlock: 0,
    title: 'teacher forcing：一次前向，T 个位置并行',
    svg: teacherForcing,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    replacesBlock: 0,
    title: '单层 FLOPs 逐项分解：两个子层与残差写回',
    svg: layerFlopsFlow,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    replacesBlock: 0,
    title: 'log-log 下的幂律切片与 IsoFLOP 剖面',
    svg: logLogScaling,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 1\. 样本空间/,
    title: '字符串到序列：确定映射与三个词表',
    svg: vocabPipeline,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 2\. 模型定义/,
    title: '上下文进，分布出：主干与输出头',
    svg: toSimplex,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 5\. 信息论视角/,
    title: 'CE = H(p) + KL：地板与差距',
    svg: ceDecomp,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 6\. Perplexity/,
    title: 'PPL 的两个陷阱：词表与 tokenizer',
    svg: pplTraps,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 7\. CLM/,
    title: '三种目标统一：可见性 M 与 loss mask ℓ',
    svg: maskUnify,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 8\. 采样生成/,
    title: '温度与 top-p：两个整形旋钮',
    svg: samplingShape,
  },
  {
    slug: '01-foundations/01-formulation',
    afterHeading: /^## 9\. Softmax 瓶颈/,
    title: 'rank ≤ d + 2：输出头的表示上限',
    svg: rankBottleneck,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 1\. 真实成本/,
    title: '四个数与三个公式：真实成本',
    svg: realBill,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 2\. 矩阵乘法的计算量/,
    title: 'FLOPs = 2mnk：从一次内积数起',
    svg: matmul2mnk,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 3\. 前向/,
    title: '前向 2N：每参数一次乘加',
    svg: fwd2N,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 6\. attention 的二次项/,
    title: 'attention 随 T² 增长：53K 追平',
    svg: attnQuad,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 8\. 显存的四项预算/,
    title: '显存四项预算与压缩手段',
    svg: memFour,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 9\. 实例演算/,
    title: '两个锚点逐项算：闭环与核对',
    svg: anchorsReconcile,
  },
  {
    slug: '01-foundations/02-compute-accounting',
    afterHeading: /^## 10\. 计算与访存的会合/,
    title: '算术强度：带宽还是算力先卡住',
    svg: intensityAxis,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    afterHeading: /^## 1\. 幂律形式/,
    title: '三条幂律：log-log 直线',
    svg: powerLaws,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    afterHeading: /^## 3\. compute-optimal 分配/,
    title: '分配律：模型与数据各按 √C 增长',
    svg: allocationSplit,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    afterHeading: /^## 5\. inference-aware/,
    title: '全生命周期：打平 Q* 与过度训练',
    svg: lifecycleCost,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    afterHeading: /^## 6\. MoE 的 scaling/,
    title: 'MoE：激活付 FLOPs，总参数装容量',
    svg: moeScaling,
  },
  {
    slug: '01-foundations/03-scaling-laws',
    afterHeading: /^## 7\. Emergence/,
    title: '涌现的测量学：平滑能力被计分放大',
    svg: emergenceArtifact,
  },
];
