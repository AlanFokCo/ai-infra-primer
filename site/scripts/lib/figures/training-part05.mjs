// training Part 5（05-model-parallelism）场景图：替换各章无语言围栏 ASCII 块 + 无图主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs / training-part01.mjs
// （渐变卡 + feDropShadow 软阴影 + 暖→冷 ramp + 朱砂强调代价 + sig-bar 生长条 + spline 缓动脉冲 + 设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 CSS 给静态终态。
// 数字与机制措辞全部来自章节原文（5.1 式 (1)-(11)、5.2 式 (1)-(5)、5.3 式 (1)-(11)、5.4 式 (1)-(4)、5.5 式 (1)-(5)）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 渐变卡 + 居中标题/副标
const card = (UID, g, x, y, w, h, stroke, title, sub, { tsize = 12, mono = true, tcolor, ssize = 9, scolor } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${sub ? y + h / 2 - 3 : y + h / 2 + 4}" text-anchor="middle" font-size="${tsize}"${tcolor ? ` style="fill:${tcolor}" fill="${tcolor}"` : ''}>${esc(title)}</text>`);
  if (sub) out.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="${ssize}"${scolor ? ` style="fill:${scolor}" fill="${scolor}"` : ''}>${esc(sub)}</text>`);
  return out.join('');
};

// 左名 / 右值 双栏扫读行卡
const rowCard = (UID, g, x, y, w, h, stroke, name, sub, value, vsub, { hot = false, vsize = 12, nsize = 12.5 } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 14}" y="${y + 21}" font-size="${nsize}">${esc(name)}</text>`);
  if (sub) out.push(`<text class="dia-sub dia-mono" x="${x + 14}" y="${y + 38}" font-size="9">${esc(sub)}</text>`);
  out.push(`<text class="dia-mono" x="${x + w - 14}" y="${y + 21}" text-anchor="end" font-size="${vsize}"${hot ? ' style="fill:var(--seal-deep)" fill="var(--seal-deep)" font-weight="650"' : ''}>${esc(value)}</text>`);
  if (vsub) out.push(`<text class="dia-sub dia-mono" x="${x + w - 14}" y="${y + 38}" text-anchor="end" font-size="8.5">${esc(vsub)}</text>`);
  return out.join('');
};

// 设计化 callout 条（取代密集 monospace dump）
const callout = (x, y, w, text, { tone = 'seal', size = 10 } = {}) => {
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  return `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>` +
    cap(x + 12, y + 17, text, { size, color });
};

/* ============================================================
 * 5.1 §2（block 0）— 列切 / 行切两条通信规则
 * 列切：前向无通信、反向 dX = Σ G_p A_pᵀ = 1 次 AR（[m,k]）；
 * 行切：前向 Y = Σ X_p A_p = 1 次 AR（[m,n]）、反向全本地
 * ============================================================ */
function colVsRow() {
  const UID = 'tr51a';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'Y = XA 只有两种切法，通信位置由 matmul 反向（1.2 式 2）直接决定', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 46, '两种切法传的都不是参数，而是激活或其梯度——「TP 通信搬激活」的出处', { size: 10 }));

  // ---- 左：列切 ----
  body.push(zone({ x: 32, y: 60, w: 316, h: 232, label: '列切：A 按列分块（column parallel）' }));
  body.push(`<rect class="dia-mx-on" x="56" y="92" width="26" height="40" rx="3"/>`);
  body.push(cap(66, 146, 'X [m,k]', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(66, 160, '两卡全量复制', { size: 9, anchor: 'middle' }));
  body.push(cap(96, 112, '×', { size: 13, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<rect class="dia-mx-hot" x="112" y="92" width="20" height="40" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="134" y="92" width="20" height="40" rx="3"/>`);
  body.push(cap(137, 146, 'A₀│A₁ [k, n/2]', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(137, 160, '按列分块', { size: 9, anchor: 'middle' }));

  body.push(card(UID, 'cool', 196, 84, 138, 38, '#aebcd2', 'rank0：Y₀ = X·A₀', '[m, n/2] 输出分片', { tsize: 10.5, ssize: 9 }));
  body.push(card(UID, 'cool', 196, 130, 138, 38, '#aebcd2', 'rank1：Y₁ = X·A₁', '[m, n/2] 输出分片', { tsize: 10.5, ssize: 9 }));
  body.push(`<path class="dia-edge" d="M 156 112 C 172 112, 180 103, 196 103"/>`);
  body.push(`<path class="dia-edge" d="M 156 112 C 172 112, 180 149, 196 149"/>`);
  body.push(easePulse('M 156 112 C 172 112, 180 103, 196 103', 0.2, 1.6));
  body.push(easePulse('M 156 112 C 172 112, 180 149, 196 149', 0.4, 1.6));
  body.push(arrowHead(196, 103, 1, 0));
  body.push(arrowHead(196, 149, 1, 0));

  body.push(card(UID, 'ok', 52, 186, 282, 40, '#a9bfa9', '前向：无通信', 'Y = [Y₀|Y₁] 逻辑拼接，下游逐位置算子直接用分片', { tsize: 11.5, mono: false, ssize: 9 }));
  body.push(card(UID, 'bad', 52, 234, 282, 44, '#cf9d92', '反向：1 次 all-reduce', 'dX = G₀A₀ᵀ + G₁A₁ᵀ · 消息 [m,k]', { tsize: 11.5, tcolor: 'var(--seal-deep)', ssize: 9.5 }));

  // ---- 右：行切 ----
  body.push(zone({ x: 372, y: 60, w: 316, h: 232, label: '行切：A 按行分块（row parallel）' }));
  body.push(`<rect class="dia-mx-hot" x="392" y="88" width="44" height="18" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="392" y="108" width="44" height="18" rx="3"/>`);
  body.push(cap(414, 146, 'A₀/A₁ [k/2,n]', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(414, 160, '按行分块', { size: 9, anchor: 'middle' }));
  body.push(cap(450, 112, '×', { size: 13, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<rect class="dia-mx-hot" x="464" y="88" width="13" height="40" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="479" y="88" width="13" height="40" rx="3"/>`);
  body.push(cap(505, 146, 'X₀│X₁ [m,k/2]', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(505, 160, '沿收缩维同步切', { size: 9, anchor: 'middle' }));

  body.push(card(UID, 'cool', 548, 84, 130, 38, '#aebcd2', 'rank0：X₀·A₀', '部分和 [m, n]', { tsize: 10.5, ssize: 9 }));
  body.push(card(UID, 'cool', 548, 130, 130, 38, '#aebcd2', 'rank1：X₁·A₁', '部分和 [m, n]', { tsize: 10.5, ssize: 9 }));
  body.push(`<path class="dia-edge" d="M 494 112 C 512 112, 528 103, 548 103"/>`);
  body.push(`<path class="dia-edge" d="M 494 112 C 512 112, 528 149, 548 149"/>`);
  body.push(easePulse('M 494 112 C 512 112, 528 103, 548 103', 0.3, 1.6));
  body.push(easePulse('M 494 112 C 512 112, 528 149, 548 149', 0.5, 1.6));
  body.push(arrowHead(548, 103, 1, 0));
  body.push(arrowHead(548, 149, 1, 0));

  body.push(card(UID, 'bad', 392, 186, 282, 40, '#cf9d92', '前向：1 次 all-reduce', 'Y = X₀A₀ + X₁A₁ · 消息 [m,n]', { tsize: 11.5, tcolor: 'var(--seal-deep)', ssize: 9.5 }));
  body.push(card(UID, 'ok', 392, 234, 282, 44, '#a9bfa9', '反向：无通信', 'dX_p = G·A_pᵀ、dA_p = X_pᵀ·G 全本地', { tsize: 11.5, mono: false, ssize: 9.5 }));

  body.push(callout(36, 306, 648, '边界张量每卡完整：X（列切输入）或 G（行切下游梯度）必有一方复制——这份冗余是 5.2 SP 要消掉的对象'));
  body.push(cap(36, 348, 'Megatron 的切法只有一招：列切层接行切层，让列切的输出分片恰好是行切的输入分片，中间永不拼接（§4-5）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: '列切与行切对照：列切前向无通信、反向一次 all-reduce 消息 [m,k]；行切前向一次 all-reduce 消息 [m,n]、反向全本地；边界张量每卡复制' }).svg();
}

/* ============================================================
 * 5.1 §6（block 1）— 一层 TP 全貌：f/g 位置图
 * 两支路各 f 入口 g 出口；前向 g×2、反向 f×2 = 每层 4 次 AR，消息 [b,s,h]
 * ============================================================ */
function tpLayerMap() {
  const UID = 'tr51b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['op', '#f0f0f4', '#e4e4ec']]));

  body.push(cap(36, 26, '一层 transformer 的 TP 通信位置（每卡视角）：每层 4 次 all-reduce', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 44, 'f = 前向恒等 / 反向 AR；g = 前向 AR / 反向恒等。复制区段（残差 / RMSNorm / dropout）各卡全量 [b,s,h]', { size: 9.5 }));

  body.push(card(UID, 'warm', 36, 150, 76, 56, '#cbb98d', 'x', '[b,s,h]', { tsize: 14, ssize: 9.5 }));
  const x = node({ id: 'x', x: 36, y: 150, w: 76, h: 56 });
  nodes.push(x);

  const branch = (y, tag, mids) => {
    body.push(card(UID, 'chip', 152, y, 46, 44, '#c6c0af', 'f', '反向 AR', { tsize: 14, ssize: 8.5 }));
    const f = node({ id: `f${tag}`, x: 152, y, w: 46, h: 44 });
    nodes.push(f);
    let prev = f;
    mids.forEach((m, i) => {
      body.push(card(UID, m.g, m.x, y, m.w, 44, m.stroke, m.title, m.sub, { tsize: m.ts ?? 11.5, mono: m.mono ?? true, ssize: 9 }));
      const n = node({ id: `${tag}m${i}`, x: m.x, y, w: m.w, h: 44 });
      nodes.push(n);
      body.push(edge(prev, n, { nodes, pulse: true, dur: 1.7, delay: 0.15 * i + (tag === 'b' ? 0.5 : 0), uid: UID, eid: `${tag}${i}` }));
      prev = n;
    });
    body.push(card(UID, 'bad', 622, y, 46, 44, '#cf9d92', 'g', '前向 AR', { tsize: 14, tcolor: 'var(--seal-deep)', ssize: 8.5, scolor: 'var(--seal-deep)' }));
    const g = node({ id: `g${tag}`, x: 622, y, w: 46, h: 44 });
    nodes.push(g);
    body.push(edge(prev, g, { nodes, pulse: true, dur: 1.7, delay: 0.6 + (tag === 'b' ? 0.5 : 0), uid: UID, eid: `${tag}g` }));
    return { f, g };
  };

  const b1 = branch(72, 'a', [
    { x: 218, w: 128, g: 'cool', stroke: '#aebcd2', title: 'QKV 列切', sub: '[h, 3h/t]' },
    { x: 362, w: 128, g: 'warm', stroke: '#cbb98d', title: '逐 head attention', sub: '按 head 切 · 免通信', ts: 11, mono: false },
    { x: 506, w: 100, g: 'cool', stroke: '#aebcd2', title: 'out proj 行切', sub: '[h/t, h]', ts: 10.5 },
  ]);
  const b2 = branch(184, 'b', [
    { x: 218, w: 128, g: 'cool', stroke: '#aebcd2', title: 'W₁ 列切', sub: '[h, d_ff/t]' },
    { x: 362, w: 128, g: 'op', stroke: '#b6b6c4', title: 'φ 逐位置', sub: '免通信（逐字精确）', mono: false },
    { x: 506, w: 100, g: 'cool', stroke: '#aebcd2', title: 'W₂ 行切', sub: '[d_ff/t, h]', ts: 10.5 },
  ]);

  body.push(edge(x, b1.f, { nodes, portFrom: x.right, portTo: b1.f.left, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'x0', arrow: false }));
  body.push(edge(x, b2.f, { nodes, portFrom: x.right, portTo: b2.f.left, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'x1', arrow: false }));

  // 残差弧：从 x 绕过支路，汇到 g 之后的加和点（虚线，无脉冲——残差是恒等旁路）
  body.push(`<path class="dia-edge dash" d="M 74 150 V 64 Q 74 56 82 56 H 682 Q 690 56 690 64 V 86"/>`);
  body.push(arrowHead(690, 86, 0, 1));
  body.push(`<circle cx="690" cy="94" r="8" fill="var(--paper-raised)" stroke="var(--ink-soft)" stroke-width="1.3"/>`);
  body.push(cap(690, 98, '+', { size: 11, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge" x1="668" y1="94" x2="682" y2="94"/>`);
  body.push(cap(690, 118, '+残差', { size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 74 206 V 246 Q 74 254 82 254 H 682 Q 690 254 690 246 V 214"/>`);
  body.push(arrowHead(690, 214, 0, -1));
  body.push(`<circle cx="690" cy="206" r="8" fill="var(--paper-raised)" stroke="var(--ink-soft)" stroke-width="1.3"/>`);
  body.push(cap(690, 210, '+', { size: 11, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge" x1="668" y1="206" x2="682" y2="206"/>`);
  body.push(cap(690, 190, '+残差', { size: 9, anchor: 'middle' }));

  body.push(cap(360, 288, '前向通信 g × 2；反向通信 f × 2 —— 每层 4 次 all-reduce，消息同为 [b,s,h]', { size: 11.5, anchor: 'middle', color: 'var(--seal-deep)', weight: 600 }));
  body.push(cap(360, 308, '消息量 M_msg = 2bsh bytes（式 9）；单层单 micro-batch 合计 8bsh，全模型 8bshL；每卡再乘 2(t−1)/t（式 10）', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(360, 328, '405B 实例：NVLink 约 17 ms 对 360 ms 计算可藏；同一字节量搬上 IB 约 300 ms 藏不住 ⇒ TP ≤ 8、留节点内', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  return scene(720, 340, body, { label: '一层 TP 全貌：attention 与 MLP 两支路各以 f 进、g 出，残差虚线汇到 g 后加和点，每层 4 次 all-reduce 消息 [b,s,h]' }).svg();
}

/* ============================================================
 * 5.1 §3（afterHeading）— f/g 共轭恒等算子：2×2 语义 + 链上位置
 * ============================================================ */
function fgConjugate() {
  const UID = 'tr51c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'f 与 g 互为共轭：一个方向恒等，另一个方向 all-reduce——通信点恰好互补', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 52, 316, 124, '#cbb98d'));
  body.push(cap(52, 76, 'f：贴在列切层的输入前', { size: 13, weight: 650 }));
  body.push(cap(52, 100, '前向：恒等，x 原样通过（每卡拿到全量输入）', { size: 10 }));
  body.push(cap(52, 120, '反向：all-reduce，把输入梯度的 t 个部分和求和', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 152, '∂L/∂x = AllReduce(∂L/∂f)　（式 5）', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 52, 316, 124, '#aebcd2'));
  body.push(cap(384, 76, 'g：贴在行切层的输出后', { size: 13, weight: 650 }));
  body.push(cap(384, 100, '前向：all-reduce，部分和求和成完整输出', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(384, 120, '反向：恒等，归约后的 G 各卡一致、原样回传', { size: 10 }));
  body.push(cap(384, 152, 'g(x) = AllReduce(x)　（式 6）', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  // 链上位置
  const chain = [
    ['cx', 36, 88, 'chip', '#c6c0af', 'X 全量', '[m,k]'],
    ['cf', 164, 52, 'warm', '#cbb98d', 'f', null],
    ['cm', 256, 200, 'cool', '#aebcd2', '列切 → 逐位置 → 行切', null],
    ['cg', 496, 52, 'bad', '#cf9d92', 'g', null],
    ['cy', 588, 96, 'chip', '#c6c0af', 'Y 完整', '[m,n]'],
  ];
  chain.forEach(([id, x, w, g, stroke, title, sub]) => {
    body.push(card(UID, g, x, 200, w, 40, stroke, title, sub, { tsize: id === 'cm' ? 10.5 : 12, mono: id !== 'cm', ssize: 8.5, tcolor: id === 'cg' ? 'var(--seal-deep)' : undefined }));
    nodes.push(node({ id, x, y: 200, w, h: 40 }));
  });
  for (let i = 0; i < chain.length - 1; i++) {
    const a = nodes[i], b = nodes[i + 1];
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: i }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  }

  body.push(callout(36, 254, 648, '归约语义是求和不是平均：「除以度数」是 DDP 梯度平均的事；f/g 把 TP 组的反向绑成同步步进'));
  body.push(cap(36, 296, '前向函数与单卡逐项相等，反向梯度与「单卡反向再按分片切走」逐项一致——是恒等，不是近似', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 304, body, { label: 'f/g 共轭算子：f 前向恒等反向 all-reduce 贴列切输入前，g 前向 all-reduce 反向恒等贴行切输出后；链上位置 X→f→列切逐位置行切→g→Y；求和不是平均' }).svg();
}

/* ============================================================
 * 5.1 §4（afterHeading）— MLP 两刀错开：d_ff 公共轴 + 逐位置免通信边界
 * ============================================================ */
function mlpNoConcat() {
  const UID = 'tr51d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['op', '#f0f0f4', '#e4e4ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'MLP 两刀错开：W₁ 列切接 W₂ 行切，中间维 d_ff 是公共轴——分片直接对接，永不拼接', { size: 12.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['mx', 36, 80, 'warm', '#cbb98d', 'X 全量', '[m,h]'],
    ['m1', 140, 96, 'cool', '#aebcd2', 'W₁ 列切', '[h, d_ff/t]'],
    ['mh', 260, 104, 'chip', '#c6c0af', 'H_p 分片', '[m, d_ff/t]'],
    ['mp', 388, 76, 'op', '#b6b6c4', 'φ 逐位置', '免通信'],
    ['m2', 488, 96, 'cool', '#aebcd2', 'W₂ 行切', '[d_ff/t, h]'],
    ['mg', 608, 48, 'bad', '#cf9d92', 'g', '前向 AR'],
  ];
  chain.forEach(([id, x, w, g, stroke, title, sub], i) => {
    body.push(card(UID, g, x, 64, w, 44, stroke, title, sub, { tsize: i === 5 ? 13 : 11, mono: true, ssize: 8.5, tcolor: i === 5 ? 'var(--seal-deep)' : undefined, scolor: i === 5 ? 'var(--seal-deep)' : undefined }));
    nodes.push(node({ id, x, y: 64, w, h: 44 }));
  });
  for (let i = 0; i < chain.length - 1; i++) {
    body.push(edge(nodes[i], nodes[i + 1], { nodes, pulse: true, dur: 1.2, delay: i * 0.25, uid: UID, eid: i }));
    body.push(arrowHead(nodes[i + 1].left[0], nodes[i + 1].left[1], 1, 0));
  }

  // 对齐面板：列切输出分片 = 行切输入分片
  body.push(gradCard(UID, 'chip', 36, 136, 300, 88, '#c6c0af'));
  body.push(`<rect class="dia-mx-hot" x="60" y="160" width="22" height="44" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="86" y="160" width="22" height="44" rx="3"/>`);
  body.push(cap(124, 176, 'H = [H₁|H₂]：列切输出', { size: 9.5 }));
  body.push(cap(124, 194, '沿 d_ff 拼接轴分片', { size: 9.5 }));
  body.push(cap(352, 186, '=', { size: 15, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'chip', 368, 136, 316, 88, '#c6c0af'));
  body.push(`<rect class="dia-mx-hot" x="392" y="158" width="44" height="20" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="392" y="182" width="44" height="20" rx="3"/>`);
  body.push(cap(452, 176, 'W₂ 按行分块：输入沿 d_ff', { size: 9.5 }));
  body.push(cap(452, 194, '收缩轴切——两个切口共用 d_ff', { size: 9.5 }));

  body.push(card(UID, 'ok', 36, 240, 316, 36, '#a9bfa9', 'φ 逐元素：分片内闭合 ⇒ 免通信', '逐字精确，不是近似', { tsize: 10.5, mono: false, ssize: 8.5 }));
  body.push(card(UID, 'bad', 368, 240, 316, 36, '#cf9d92', '跨分量耦合 ⇒ 免通信立即失效', 'softmax 沿 d_ff / RMSNorm 沿 h 都是反例', { tsize: 10.5, mono: false, tcolor: 'var(--seal-deep)', ssize: 8.5, scolor: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '这就是 norm 必须留在 TP 区段之外的原因；5.2 会从反方向用到这个约束', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 304, body, { label: 'MLP 链 X→W₁列切→H_p 分片→φ 逐位置→W₂行切→g；列切输出沿 d_ff 拼接轴分片等于行切输入沿 d_ff 收缩轴分片；逐元素免通信、跨分量耦合失效' }).svg();
}

/* ============================================================
 * 5.1 §5（afterHeading）— attention 按 head 切：a=8、t=2 示意
 * softmax 封闭在单 head 内；QKV 列切对齐 head 边界、out proj 行切
 * ============================================================ */
function headSplit() {
  const UID = 'tr51e';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['chip', '#f4f0e3', '#ece4d0'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'attention 按 head 切：softmax 封闭在单个 head 内，head 之间零依赖——切分精确、免通信', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 46, '示意：a = 8 个 head、t = 2 张卡，每卡 a/t = 4 个 head（式 8：O_j 只依赖 Q_j, K_j, V_j）', { size: 10 }));

  body.push(zone({ x: 48, y: 58, w: 312, h: 76, label: 'card0：head 0–3' }));
  body.push(zone({ x: 368, y: 58, w: 312, h: 76, label: 'card1：head 4–7' }));
  for (let i = 0; i < 8; i++) {
    const x = i < 4 ? 60 + i * 76 : 380 + (i - 4) * 76;
    const g = i < 4 ? 'cool' : 'warm';
    const stroke = i < 4 ? '#aebcd2' : '#cbb98d';
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.15).toFixed(2)}">` + gradCard(UID, g, x, 84, 64, 40, stroke, 8) +
      `<text class="dia-title dia-mono" x="${x + 32}" y="100" text-anchor="middle" font-size="10.5">head ${i}</text>` +
      `<text class="dia-sub dia-mono" x="${x + 32}" y="116" text-anchor="middle" font-size="8.5">Q K V 本地</text></g>`);
  }

  body.push(card(UID, 'chip', 36, 152, 316, 60, '#c6c0af', 'card0 支路', 'f → QKV 列切 [h, 3h/t] → 4 head 本地算 → out proj 行切 [h/t, h] → g', { tsize: 11.5, mono: false, ssize: 8.5 }));
  body.push(card(UID, 'chip', 368, 152, 316, 60, '#c6c0af', 'card1 支路', '切口对齐 head 边界；attention core 全程无通信，两端各 1 次 AR', { tsize: 11.5, mono: false, ssize: 8.5 }));

  body.push(card(UID, 'ok', 36, 232, 316, 36, '#a9bfa9', '硬约束：t 整除 head 数 a', 'head 是切分的最小单元', { tsize: 10.5, mono: false, ssize: 8.5 }));
  body.push(card(UID, 'warm', 368, 232, 316, 36, '#cbb98d', 'GQA：a_kv 成为第二道约束', 'a_kv < t 时 KV 侧只能复制（§8）', { tsize: 10.5, mono: false, ssize: 8.5 }));

  body.push(cap(36, 292, '参数：W_QKV 与 W_O 各 h² 量级（MHA），每卡约 4h²/t；与 MLP 的 8h²/t 相加，单层约 12h²/t', { size: 10 }));
  body.push(cap(36, 310, 'RoPE 逐位置、逐 head 内变换不影响结论；跨位置耦合只有 softmax 的 key 维，而 key 维在单 head 内完整', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 320, body, { label: 'attention 按 head 切：8 个 head 分两卡各 4 个，QKV 列切对齐 head 边界、out proj 行切，attention core 免通信；t 整除 a，GQA 下 a_kv 第二约束' }).svg();
}

/* ============================================================
 * 5.1 §8（afterHeading）— GQA / MLA：切不动的部分只能复制
 * ============================================================ */
function gqaKvRep() {
  const UID = 'tr51f';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'GQA 与 MLA 让「按 head 切」的覆盖面缩小：切不动的部分只能复制', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'cool', 36, 52, 316, 150, '#aebcd2'));
  body.push(cap(52, 76, 'GQA：8 KV head 对 t = 16', { size: 12, weight: 650 }));
  body.push(cap(52, 98, 'Q 侧每卡 a/t 个 head 照常分片；KV 侧无 head 可切', { size: 9.5 }));
  body.push(card(UID, 'warm', 52, 110, 130, 36, '#cbb98d', 'rank 0', 'Q 分片 + 完整 KV', { tsize: 10.5, ssize: 8.5 }));
  body.push(cap(196, 132, '…', { size: 12, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(card(UID, 'warm', 210, 110, 130, 36, '#cbb98d', 'rank 15', 'Q 分片 + 完整 KV', { tsize: 10.5, ssize: 8.5 }));
  body.push(cap(52, 168, 'KV 投影参数占比 a_kv/(2a)：8B 几何下 1/8，复制代价有界', { size: 9 }));
  body.push(cap(52, 186, '激活侧：每卡要为全部 a_kv 个 KV head 存 K/V', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 368, 52, 316, 150, '#cbb98d'));
  body.push(cap(384, 76, 'MLA：全部 head 共享低秩 latent', { size: 12, weight: 650 }));
  body.push(cap(384, 98, 'latent 投影（h → d_c = 512，远小于 h = 7168）', { size: 9.5 }));
  body.push(card(UID, 'bad', 384, 110, 284, 36, '#cf9d92', 'latent 每卡复制', '不是「某个 head 的参数」，无处可切', { tsize: 10.5, mono: false, tcolor: 'var(--seal-deep)', ssize: 8.5, scolor: 'var(--seal-deep)' }));
  body.push(cap(384, 168, '可按 head 切的只剩 Q 侧与 per-head 吸收矩阵', { size: 9 }));
  body.push(cap(384, 186, '被复制的 latent 激活还随 s 线性涨', { size: 9, color: 'var(--seal-deep)' }));

  body.push(callout(36, 222, 648, 'V3 不用 TP 的三条合流：MLA 可切份额小 + 参数大头已被 EP 切走 + 通信成本随 t 线性涨（式 11）——本书分析'));
  body.push(cap(36, 266, '论文配置：16 路 PP、64 路 EP、ZeRO-1 DP，原文 "without using costly tensor parallelism"', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 280, body, { label: 'GQA 下 KV head 不足 t 时每 rank 复制完整 KV，参数占比 a_kv/(2a) 代价有界；MLA 低秩 latent 被全部 head 共享只能每卡复制；V3 不用 TP 三条合流' }).svg();
}

/* ============================================================
 * 5.1 §9（afterHeading）— 激活系数分解：10 冗余 / 24/t / 5as/(ht)
 * 条宽按系数 6 px/单位；5as/h 项示意宽度（符号项无定值）
 * ============================================================ */
function actRedundancy() {
  const UID = 'tr51g';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'TP 后的激活系数：34 + 5as/h 里只有两项被切走，系数 10 那份在每卡冗余', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 46, '无并行每层 sbh(34 + 5as/h) bytes → TP 后 sbh(10 + 24/t + 5as/(ht))（1.4 逐算子计算，arXiv:2205.05198）', { size: 9.5 }));

  const rows = [
    ['bad', '#cf9d92', 64, '系数 10：复制区段', '两个 norm 输入 4sbh、三处 dropout 掩码、残差侧逐位置张量', 10, '每卡冗余一份', true],
    ['cool', '#aebcd2', 120, '切前 24 → 切后 24/t：TP 区段', 'QKV / attention / out proj、MLP 两线性 + 激活函数', 24, '被 TP 切走', false],
    ['warm', '#cbb98d', 176, '切前 5as/h → 切后 5as/(ht)：scores 类', '随 s² 涨的中间量（FlashAttention 内核下本就不物化）', 5, '被 TP 切走（示意宽）', false],
  ];
  rows.forEach(([g, stroke, y, name, sub, coef, val, hot], i) => {
    body.push(gradCard(UID, g, 36, y, 648, 48, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 20}" font-size="12">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 38}" font-size="9">${sub}</text>`);
    const w = coef * 6;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="430" y="${y + 16}" width="${w}" height="16" rx="3" fill="${hot ? `url(#${UID}-seal)` : g === 'cool' ? '#aebcd2' : '#cbb98d'}"/>`);
    body.push(cap(430 + w + 8, y + 28, val, { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 236, '条宽按切前系数 6 px/单位（10 → 60 px、24 → 144 px）；5as/h 是符号项，画 30 px 示意宽', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 248, 648, '消掉系数 10 的办法：复制区段沿序列维切给各卡（SP）——5.2 证明这次搬家通信量一分不涨', { tone: 'ink' }));
  body.push(cap(36, 292, '三态很干净：参数、梯度、AdamW 两阶矩按物理分片除 t，每卡 16N/t bytes；没有暂态取回、没有梯度归并', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 304, body, { label: '激活系数分解：10 复制区段每卡冗余（norm 输入 dropout 掩码残差），24/t 与 5as/(ht) 被 TP 切走；SP 消掉系数 10 通信量不涨；三态 16N/t' }).svg();
}

/* ============================================================
 * 5.2 §2（block 0）— TP-only vs TP+SP：all-reduce 拆半重摆，逐字节恒等
 * ============================================================ */
function tpVsSp() {
  const UID = 'tr52a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['op', '#f0f0f4', '#e4e4ec'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'SP 不引入新通信：把每次 all-reduce 拆成两半，分别摆到 TP 区段的两个边界上', { size: 12.5, color: 'var(--ink-soft)' }));

  const col = (cx, tag, rows) => {
    body.push(zone({ x: cx - 14, y: 52, w: 300, h: 234, label: tag }));
    let prev = null;
    rows.forEach((r, i) => {
      const y = 80 + i * 52;
      body.push(card(UID, r.g, cx, y, 272, 42, r.stroke, r.title, r.sub, { tsize: r.ts ?? 11.5, mono: r.mono ?? true, ssize: 9 }));
      const n = node({ id: `${tag}${i}`, x: cx, y, w: 272, h: 42 });
      nodes.push(n);
      if (prev) {
        body.push(edge(prev, n, { nodes, portFrom: prev.bottom, portTo: n.top, pulse: true, dur: 1.2, delay: 0.2 + i * 0.25, uid: UID, eid: `${tag}${i}`, arrow: false }));
      }
      prev = n;
    });
  };

  col(56, 'TP-only（5.1）', [
    { g: 'warm', stroke: '#cbb98d', title: 'x 全量复制 [b,s,h]', sub: '复制区段：norm / dropout / 残差', ts: 11 },
    { g: 'chip', stroke: '#c6c0af', title: '入口 f：恒等', sub: '无通信' },
    { g: 'cool', stroke: '#aebcd2', title: 'TP 区段', sub: 'QKV 列切 → attn/MLP → 行切', mono: false },
    { g: 'bad', stroke: '#cf9d92', title: '出口 g：all-reduce', sub: '每卡 2(t−1)/t · M' },
  ]);
  col(392, 'TP + SP', [
    { g: 'warm', stroke: '#cbb98d', title: 'x_shard [b,s/t,h]', sub: '复制区段沿序列维切 t 份', ts: 11 },
    { g: 'cool', stroke: '#aebcd2', title: '入口 g：all-gather', sub: '每卡 (t−1)/t · M（聚齐全量）' },
    { g: 'cool', stroke: '#aebcd2', title: 'TP 区段（不变）', sub: 'QKV 列切 → attn/MLP → 行切', mono: false },
    { g: 'bad', stroke: '#cf9d92', title: '出口 ḡ：reduce-scatter', sub: '每卡 (t−1)/t · M（求和并散片）', ts: 11 },
  ]);

  body.push(callout(36, 296, 648, '每方向每块：2(t−1)/t·M = (t−1)/t·M + (t−1)/t·M —— 逐字节相等', { tone: 'ink' }));
  body.push(cap(36, 340, '换来：复制区段全部激活除以 t——系数 10 那份被切走：sbh(10+24/t+5as/(ht)) → sbh(34+5as/h)/t（论文 Table 2）', { size: 10 }));

  return scene(720, 356, body, { label: 'TP-only 与 TP+SP 对照：入口 f 恒等换成 g all-gather、出口 all-reduce 换成 ḡ reduce-scatter，每方向每块字节数逐字节相等，复制区段激活除以 t' }).svg();
}

/* ============================================================
 * 5.2 §3（block 1）— Ring Attention 轮转网格（c=4，机制照原文逐格）
 * j = (i−r) mod 4；causal 命中 j ≤ i
 * ============================================================ */
function ringAttention() {
  const UID = 'tr52b';
  const body = [];
  body.push(gradDefs(UID, [['hit', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'Ring Attention（c = 4）：K/V 块沿环轮转，每段 query 在 c−1 步内见过全部 K/V 块', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, '每步发当前 K/V 块给下一卡、收上一卡的块（与当步计算重叠）', { size: 10 }));
  body.push(cap(700, 44, '✗ = causal 下整块被 mask', { size: 9.5, anchor: 'end' }));
  body.push(cap(700, 60, '倾斜与两种修法见 §4', { size: 9.5, anchor: 'end' }));

  const GX = 150, GY = 76, CWd = 118, CH = 42, CG2 = 8;
  for (let r = 0; r < 4; r++) body.push(cap(GX + r * (CWd + CG2) + CWd / 2, 84, `round ${r}`, { mono: true, size: 10, anchor: 'middle' }));
  for (let i = 0; i < 4; i++) {
    body.push(cap(GX - 14, GY + 14 + i * (CH + CG2) + CH / 2, `rank${i}`, { mono: true, size: 10.5, anchor: 'end' }));
    for (let r = 0; r < 4; r++) {
      const j = ((i - r) % 4 + 4) % 4; // 本轮持有的 KV 块
      const hit = j <= i; // causal：rank i 只需块 0..i
      const x = GX + r * (CWd + CG2), y = GY + 14 + i * (CH + CG2);
      if (hit) {
        body.push(`<g class="sig-cell" style="--i:${(0.3 + r * 0.55 + i * 0.12).toFixed(2)}">` +
          `<rect x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="7" fill="url(#${UID}-hit)" stroke="#cf9d92" stroke-width="1.1"/>` +
          `<text class="dia-mono" x="${x + CWd / 2}" y="${y + CH / 2 + 4}" text-anchor="middle" font-size="10.5" style="fill:var(--seal-deep)" fill="var(--seal-deep)" font-weight="650">Q${i} × K${j}V${j} ✓</text></g>`);
      } else {
        body.push(`<rect class="dia-mx-off" x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="7"/>`);
        body.push(cap(x + CWd / 2, y + CH / 2 + 4, `Q${i} × K${j}V${j} ✗`, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink-faint)' }));
      }
    }
  }

  body.push(cap(36, 306, '每卡内 (m, ℓ, O) 逐块合并（online softmax 引理，models 4.1）——c 步后与一次性全量 causal softmax·V 逐点相同', { size: 10.5 }));
  body.push(cap(36, 330, '每卡每层前向发送 ≈ 4·b·s·a_kv·d_head bytes（式 2），与 c 几乎无关；显存从 O(s) 降到 O(s/c) + 一块工作缓冲', { size: 10 }));
  body.push(cap(36, 350, '点对点流水而非阻塞集合通信：块越大算术强度越高，长序列恰是重叠最友好的区间', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: 'Ring Attention 轮转网格：4 rank × 4 round，本轮持有块 j=(i−r) mod 4，causal 命中 j≤i 点亮，✗ 整块被 mask；逐块 online softmax 合并精确' }).svg();
}

/* ============================================================
 * 5.2 §4（afterHeading）— causal 倾斜与两种修法
 * 连续切分 w_r=(r+1)u、max/均值=2c/(c+1)；zigzag 2c 半块首末配对恒为 (2c+1)u′
 * ============================================================ */
function causalBalance() {
  const UID = 'tr52c';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'causal 连续切分的倾斜：rank r 只需 K/V 块 0..r，工作量随块位次线性涨', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：连续切分工作量条（c=4，52 px/u）
  body.push(gradCard(UID, 'chip', 36, 56, 316, 196, '#c6c0af'));
  body.push(cap(52, 78, '连续切分（c = 4）', { size: 11, weight: 650 }));
  for (let r = 0; r < 4; r++) {
    const y = 92 + r * 32, w = (r + 1) * 52;
    body.push(cap(52, y + 12, `rank${r}`, { mono: true, size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${(r * 0.2).toFixed(2)}" x="110" y="${y}" width="${w}" height="16" rx="3" fill="${r === 3 ? `url(#${UID}-seal)` : '#cbb98d'}"/>`);
    body.push(cap(110 + w + 8, y + 12, `${r + 1}u`, { mono: true, size: 9, color: r === 3 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  }
  body.push(`<line class="dia-edge dash" x1="240" y1="88" x2="240" y2="212"/>`);
  body.push(cap(240, 226, '均值 2.5u', { size: 9, anchor: 'middle' }));
  body.push(cap(52, 244, 'max/均值 = 2c/(c+1) → 2（c=16 时 1.88）', { size: 9.5, color: 'var(--seal-deep)' }));

  // 右：zigzag 首末配对（2c=8 半块）
  body.push(gradCard(UID, 'chip', 368, 56, 316, 196, '#c6c0af'));
  body.push(cap(384, 78, 'zigzag：2c = 8 个半块首末配对', { size: 11, weight: 650 }));
  for (let i = 0; i < 4; i++) {
    const x = 384 + i * 72;
    body.push(`<g class="sig-cell" style="--i:${(0.3 + i * 0.2).toFixed(2)}">` + gradCard(UID, 'warm', x, 96, 56, 24, '#cbb98d', 6) +
      `<text class="dia-mono" x="${x + 28}" y="112" text-anchor="middle" font-size="9.5">块${i}</text></g>`);
    body.push(`<g class="sig-cell" style="--i:${(0.5 + i * 0.2).toFixed(2)}">` + gradCard(UID, 'cool', x, 150, 56, 24, '#aebcd2', 6) +
      `<text class="dia-mono" x="${x + 28}" y="166" text-anchor="middle" font-size="9.5">块${7 - i}</text></g>`);
    body.push(`<line class="dia-edge sig-cell" style="--i:${(0.7 + i * 0.2).toFixed(2)}" x1="${x + 28}" y1="120" x2="${x + 28}" y2="150" stroke="var(--seal-deep)"/>`);
  }
  body.push(cap(384, 196, 'rank r 持块 r 与 7−r，两块之和恒为 9u′', { size: 9.5 }));
  body.push(cap(384, 216, '倾斜比精确 = 1；驻留 s/c 与通信量不变', { size: 9.5 }));
  body.push(cap(384, 236, '早块算得少 + 晚块算得多，首末互补', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 268, 648, 'striped：位置按对 c 取余分给各卡（等距条带）——causal 三角被均匀采样，近似均衡（论文说法），不动 ring 收发节奏', { tone: 'ink' }));
  body.push(cap(36, 310, '两种修法都只改序列位置到 rank 的静态映射，不动 ring 机制；「整块跳过 ✗」会打乱同步收发节奏，重叠失效', { size: 9.5 }));
  body.push(cap(36, 328, '出处：striped / zigzag 均为后续工作，不在 Ring Attention 原文里', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 340, body, { label: 'causal 倾斜：连续切分 rank 工作量 1u 到 4u、均值 2.5u、max/均值 2c/(c+1) 趋于 2；zigzag 8 半块首末配对每对和恒为 9u′ 倾斜比 1；striped 取余条带近似均衡' }).svg();
}

/* ============================================================
 * 5.2 §5（afterHeading）— Ulysses all-to-all 换维 + Ring/Ulysses 通信对照
 * 合成几何 h=8192、s=131072、b=1：Ring ≈ 4 GB 饱和；Ulysses 8bsh/c
 * ============================================================ */
function ulyssesSwap() {
  const UID = 'tr52d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Ulysses：attention 前后各一次 all-to-all，把「沿序列切」换成「沿 head 切」，算完换回', { size: 12.5, color: 'var(--ink-soft)' }));

  const flow = [
    ['u1', 36, 180, 'warm', '#cbb98d', '[b, s/c, a·d_head]', '序列分片 · 全 head'],
    ['u2', 256, 100, 'bad', '#cf9d92', 'all-to-all', '换维'],
    ['u3', 396, 180, 'cool', '#aebcd2', '[b, s, (a/c)·d_head]', '完整序列 · a/c 个 head'],
    ['u4', 616, 68, 'warm', '#cbb98d', '本地 attn', '全序列精确'],
  ];
  flow.forEach(([id, x, w, g, stroke, title, sub], i) => {
    body.push(card(UID, g, x, 60, w, 56, stroke, title, sub, { tsize: i === 1 || i === 3 ? 11 : 11.5, mono: true, ssize: 8.5, tcolor: i === 1 ? 'var(--seal-deep)' : undefined, scolor: i === 1 ? 'var(--seal-deep)' : undefined }));
    nodes.push(node({ id, x, y: 60, w, h: 56 }));
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(nodes[i], nodes[i + 1], { nodes, pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: i }));
    body.push(arrowHead(nodes[i + 1].left[0], nodes[i + 1].left[1], 1, 0));
  }
  const back = 'M 650 116 C 650 152, 306 152, 306 116';
  body.push(`<path class="dia-edge dash" d="${back}"/>`);
  body.push(easePulse(back, 1.2, 2.0));
  body.push(arrowHead(306, 116, 0, -1));
  body.push(cap(480, 166, '输出换回：再一次 all-to-all → [b, s/c, h]，供行切投影与逐位置区段', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 196, '每卡每层前向发送（合成几何：h=8192、s=131072、b=1）：', { size: 10.5 }));
  const bars = [
    ['Ring（任意 c）', 400, '≈ 4 GB（饱和到常数）', 'cool', 210],
    ['Ulysses c=8', 100, '≈ 1 GB', 'warm', 234],
    ['Ulysses c=16', 50, '≈ 500 MB', 'warm', 258],
    ['Ulysses c=32', 25, '≈ 250 MB', 'seal', 282],
  ];
  bars.forEach(([lab, w, val, g, y], i) => {
    body.push(cap(140, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="150" y="${y}" width="${w}" height="14" rx="3" fill="${g === 'seal' ? `url(#${UID}-seal)` : g === 'cool' ? '#aebcd2' : '#cbb98d'}"/>`);
    body.push(cap(150 + w + 8, y + 11, val, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 306, '条宽按 100 px/GB 真实比例；Ring = 4bsh(c−1)/c（式 2），Ulysses = 8bsh(c−1)/c²（式 5）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 316, 648, '代价：单对消息 ∝ 1/c²，很快跌进延迟主导；c 不能超过 head 数 a（GQA 下 a_kv）——Ring 无 head 约束'));

  return scene(720, 352, body, { label: 'Ulysses 换维：序列分片全 head 经 all-to-all 成完整序列 a/c 个 head 本地精确 attention 再换回；Ring 约 4GB 饱和对 Ulysses c=8/16/32 约 1GB/500MB/250MB，条宽 100px/GB' }).svg();
}

/* ============================================================
 * 5.3 §2（block 0）— GPipe 甘特图：p=4、m=4、T=14（格点与章节围栏逐格一致）
 * ============================================================ */
const GP_PIPE = [
  ['F1', 'F2', 'F3', 'F4', '', '', '', '', '', '', 'B1', 'B2', 'B3', 'B4'],
  ['', 'F1', 'F2', 'F3', 'F4', '', '', '', '', 'B1', 'B2', 'B3', 'B4', ''],
  ['', '', 'F1', 'F2', 'F3', 'F4', '', '', 'B1', 'B2', 'B3', 'B4', '', ''],
  ['', '', '', 'F1', 'F2', 'F3', 'F4', 'B1', 'B2', 'B3', 'B4', '', '', ''],
];

function gpipeGantt() {
  const UID = 'tr53a';
  const body = [];

  body.push(cap(36, 28, 'GPipe：每个 stage 先跑完 m 个前向，再跑 m 个反向（p = 4，m = 4，T = 14）', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(684, 28, 'F = 前向　B = 反向', { size: 9, anchor: 'end' }));

  const X0 = 104, Y0 = 64, CWd = 40, CH = 30, G = 4;
  for (let t = 0; t < 14; t++) body.push(cap(X0 + t * (CWd + G) + CWd / 2, Y0 - 8, `${t + 1}`, { mono: true, size: 8.5, anchor: 'middle' }));
  GP_PIPE.forEach((row, i) => {
    body.push(cap(X0 - 14, Y0 + i * (CH + G) + CH / 2 + 4, `stage${i + 1}`, { mono: true, size: 10.5, anchor: 'end' }));
    row.forEach((cell, t) => {
      const x = X0 + t * (CWd + G), y = Y0 + i * (CH + G);
      if (!cell) {
        body.push(`<rect class="dia-mx-off" x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="5"/>`);
        return;
      }
      const isF = cell[0] === 'F';
      body.push(`<rect class="${isF ? 'dia-bar dia-bar-ink' : 'dia-bar dia-bar-seal'} sig-cell" style="--i:${(0.2 + t * 0.17).toFixed(2)}" x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="5"/>`);
      body.push(cap(x + CWd / 2, y + CH / 2 + 4, cell, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--paper)' }));
    });
  });
  // stage1 中段空闲（t5–t10）括注
  const midX1 = X0 + 4 * (CWd + G), midX2 = X0 + 10 * (CWd + G) - G;
  const by = Y0 + 4 * (CH + G) + 8;
  body.push(`<path class="dia-edge" d="M ${midX1} ${by - 4} V ${by} H ${midX2} V ${by - 4}"/>`);
  body.push(cap((midX1 + midX2) / 2, by + 16, 'stage1 中段空闲 6 格 = 气泡的一部分', { size: 9.5, anchor: 'middle' }));
  body.push(cap(608, by + 16, 't=14 后 flush：统一参数更新', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 268, 'makespan T = (m+p−1)(t_f+t_b)；气泡 = (p−1)(t_f+t_b)，占比 (p−1)/(m+p−1)（式 3/5）', { mono: true, size: 10.5 }));
  body.push(cap(36, 288, '消气泡靠 m 对 p 过采样；代价：每 stage 须为全部 m 个 in-flight micro-batch 存激活（峰值 m 份）', { size: 10.5 }));
  body.push(cap(36, 308, 'flush 保证同步语义与单机累加逐步相同；m ≥ 4p 时「几乎可忽略」，大 p 极限下算出来仍约 20% 空闲', { size: 10 }));

  return scene(720, 324, body, { label: 'GPipe 甘特图 p=4 m=4 T=14：全前向再全反向，stage1 中段空闲 6 格，气泡占比 (p−1)/(m+p−1)，峰值激活 m 份，flush 后统一参数更新' }).svg();
}

/* ============================================================
 * 5.3 §3（block 1）— 1F1B 甘特图：p=4、m=8、T=22（格点与章节围栏逐格一致）
 * B1 级联逐段错开一格；峰值 in-flight stage i ≤ p−i+1
 * ============================================================ */
const ONE_F1B = [
  ['F1', 'F2', 'F3', 'F4', '', '', '', 'B1', 'F5', 'B2', 'F6', 'B3', 'F7', 'B4', 'F8', 'B5', '', 'B6', '', 'B7', '', 'B8'],
  ['', 'F1', 'F2', 'F3', '', '', 'B1', 'F4', 'B2', 'F5', 'B3', 'F6', 'B4', 'F7', 'B5', 'F8', 'B6', '', 'B7', '', 'B8', ''],
  ['', '', 'F1', 'F2', '', 'B1', 'F3', 'B2', 'F4', 'B3', 'F5', 'B4', 'F6', 'B5', 'F7', 'B6', 'F8', 'B7', '', 'B8', '', ''],
  ['', '', '', 'F1', 'B1', 'F2', 'B2', 'F3', 'B3', 'F4', 'B4', 'F5', 'B5', 'F6', 'B6', 'F7', 'B7', 'F8', 'B8', '', '', ''],
];

function oneF1bGantt() {
  const UID = 'tr53b';
  const body = [];

  body.push(cap(36, 28, '1F1B：warmup 先跑 p−i 个 F → 稳态 F/B 交替 → cooldown 排空（p = 4，m = 8，T = 22）', { size: 12, color: 'var(--ink-soft)' }));

  const X0 = 104, Y0 = 56, CWd = 23, CH = 28, G = 3;
  for (let t = 0; t < 22; t += 2) body.push(cap(X0 + t * (CWd + G) + CWd / 2, Y0 - 8, `${t + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  const b1cells = [];
  ONE_F1B.forEach((row, i) => {
    body.push(cap(X0 - 14, Y0 + i * (CH + G) + CH / 2 + 4, `stage${i + 1}`, { mono: true, size: 10, anchor: 'end' }));
    row.forEach((cell, t) => {
      const x = X0 + t * (CWd + G), y = Y0 + i * (CH + G);
      if (!cell) {
        body.push(`<rect class="dia-mx-off" x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="4"/>`);
        return;
      }
      const isF = cell[0] === 'F';
      body.push(`<rect class="${isF ? 'dia-bar dia-bar-ink' : 'dia-bar dia-bar-seal'} sig-cell" style="--i:${(0.15 + t * 0.115).toFixed(2)}" x="${x}" y="${y}" width="${CWd}" height="${CH}" rx="4"/>`);
      body.push(cap(x + CWd / 2, y + CH / 2 + 3.5, cell, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper)' }));
      if (cell === 'B1') b1cells.push([x + CWd / 2, y + CH / 2]);
    });
  });
  // B1 级联斜线（stage4 → stage1，逐段错开一格）
  const d = `M ${b1cells[3][0]} ${b1cells[3][1]} L ${b1cells[2][0]} ${b1cells[2][1]} L ${b1cells[1][0]} ${b1cells[1][1]} L ${b1cells[0][0]} ${b1cells[0][1]}`;
  body.push(`<path class="dia-edge sig-dashflow" d="${d}" stroke="var(--seal-deep)" stroke-width="1.6"/>`);
  body.push(cap(210, 190, 'B1 级联错开一格', { size: 9, color: 'var(--seal-deep)', anchor: 'end' }));
  body.push(cap(684, 190, 'F = 前向　B = 反向', { size: 9, anchor: 'end' }));

  body.push(cap(36, 214, '气泡不变：T 与 GPipe 逐位相等（式 3）；变的是峰值激活——in-flight 从 m 份压到 stage i ≤ p−i+1 ≤ p 份（式 7）', { size: 10.5 }));
  body.push(cap(36, 234, '早反向 = 早释放：B(i,j) 只依赖 B(i+1,j) 与本段 F(i,j)，梯度一到就立刻反向、释放该 micro-batch 的激活', { size: 10 }));
  body.push(cap(36, 254, 'm ≫ p 时「气泡小」与「显存小」第一次同时可行；warmup 数 p−i 的作用是给显存封顶', { size: 10 }));

  return scene(720, 276, body, { label: '1F1B 甘特图 p=4 m=8 T=22：warmup 稳态 cooldown 三相，B1 级联逐段错开一格，气泡与 GPipe 相同，峰值激活不超过 p 份' }).svg();
}

/* ============================================================
 * 5.3 §4（block 2）— interleaved chunk 映射：p=4、v=2，蛇形前向路径
 * ============================================================ */
function interleavedMap() {
  const UID = 'tr53d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'interleaved 1F1B：每台设备持 v = 2 个不相邻层段（p = 4，共 8 chunk；16 层每 chunk 2 层）', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    { dev: 'device1', chunks: [{ id: 'c1', layers: '层 1–2' }, { id: 'c5', layers: '层 9–10' }] },
    { dev: 'device2', chunks: [{ id: 'c2', layers: '层 3–4' }, { id: 'c6', layers: '层 11–12' }] },
    { dev: 'device3', chunks: [{ id: 'c3', layers: '层 5–6' }, { id: 'c7', layers: '层 13–14' }] },
    { dev: 'device4', chunks: [{ id: 'c4', layers: '层 7–8' }, { id: 'c8', layers: '层 15–16' }] },
  ];
  const cardAt = {};
  rows.forEach((r, i) => {
    const y = 64 + i * 62;
    body.push(cap(96, y + 28, r.dev, { mono: true, size: 11, anchor: 'end' }));
    r.chunks.forEach((c, k) => {
      const x = 130 + k * 250;
      body.push(card(UID, k === 0 ? 'cool' : 'warm', x, y, 190, 46, k === 0 ? '#aebcd2' : '#cbb98d', `chunk ${c.id.slice(1)}`, c.layers, { tsize: 12.5, ssize: 10 }));
      const n = node({ id: c.id, x, y, w: 190, h: 46 });
      nodes.push(n); cardAt[c.id] = n;
    });
  });
  // 蛇形：第一遍 c1→c2→c3→c4（下行），折返 c4→c5（绕右侧），第二遍 c5→c6→c7→c8（下行）
  [['c1', 'c2'], ['c2', 'c3'], ['c3', 'c4']].forEach(([a, b], i) => {
    body.push(edge(cardAt[a], cardAt[b], { nodes, portFrom: cardAt[a].bottom, portTo: cardAt[b].top, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: i }));
    body.push(arrowHead(cardAt[b].top[0], cardAt[b].top[1], 0, 1));
  });
  const ret = 'M 320 273 Q 340 273 340 290 Q 340 306 360 306 H 670 Q 690 306 690 286 V 107 Q 690 87 670 87 H 570';
  body.push(`<path class="dia-edge strong" d="${ret}"/>`);
  body.push(easePulse(ret, 1.2, 2.2));
  body.push(arrowHead(570, 87, -1, 0));
  body.push(cap(580, 182, '折返 d4→d1', { size: 9, color: 'var(--seal-deep)', anchor: 'end' }));
  [['c5', 'c6'], ['c6', 'c7'], ['c7', 'c8']].forEach(([a, b], i) => {
    body.push(edge(cardAt[a], cardAt[b], { nodes, portFrom: cardAt[a].bottom, portTo: cardAt[b].top, pulse: true, dur: 1.2, delay: 1.5 + i * 0.3, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(cardAt[b].top[0], cardAt[b].top[1], 0, 1));
  });

  body.push(cap(36, 328, '一个 micro-batch 的前向两次横贯设备行：d1.c1 → … → d4.c4 → d1.c5 → … → d4.c8', { size: 10.5 }));
  body.push(cap(36, 348, '每 chunk 计算除以 v、流水线级数乘 v ⇒ 气泡除以 v（式 8）；代价：P2P 消息数与字节数乘 v；约束：m 须为 p 的整数倍', { size: 10 }));

  return scene(720, 364, body, { label: 'interleaved 设备-chunk 映射：4 设备各持 2 个不相邻 chunk，前向蛇形 d1.c1 到 d4.c4 折返 d1.c5 到 d4.c8，气泡除 v 通信乘 v' }).svg();
}

/* ============================================================
 * 5.3 §5（block 3）— Zero Bubble：B/W 拆分依赖 + 梯形 vs 平行四边形
 * ============================================================ */
function zeroBubble() {
  const UID = 'tr53c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['op', '#f0f0f4', '#e4e4ec']]));

  body.push(cap(36, 28, '把反向拆成 B 与 W：链式依赖只穿过 B，W 是调度器手里的自由填充物', { size: 12.5, color: 'var(--ink-soft)' }));

  const gy = node({ id: 'gy', x: 40, y: 60, w: 74, h: 44 });
  const bn = node({ id: 'bn', x: 170, y: 44, w: 168, h: 44 });
  const wn = node({ id: 'wn', x: 170, y: 112, w: 168, h: 44 });
  const prev = node({ id: 'prev', x: 382, y: 44, w: 120, h: 44 });
  const buf = node({ id: 'buf', x: 382, y: 112, w: 120, h: 44 });
  nodes.push(gy, bn, wn, prev, buf);
  body.push(card(UID, 'warm', 40, 60, 74, 44, '#cbb98d', 'g_y', '上游梯度', { tsize: 14, ssize: 9 }));
  body.push(card(UID, 'bad', 170, 44, 168, 44, '#cf9d92', 'B：g_x = (∂f/∂x)ᵀ g_y', 'input-grad · 链式依赖', { tsize: 10.5, ssize: 9.5, tcolor: 'var(--seal-deep)', scolor: 'var(--seal-deep)' }));
  body.push(card(UID, 'op', 170, 112, 168, 44, '#b6b6c4', 'W：g_W = (∂f/∂W)ᵀ g_y', 'weight-grad · 自由排序', { tsize: 10.5, ssize: 9.5 }));
  body.push(card(UID, 'cool', 382, 44, 120, 44, '#aebcd2', '传回前一 stage', '不可推迟', { tsize: 11, mono: false, ssize: 9.5 }));
  body.push(card(UID, 'chip', 382, 112, 120, 44, '#c6c0af', '本地梯度缓冲', '同 stage 终点', { tsize: 11, mono: false, ssize: 9.5 }));
  body.push(edge(gy, bn, { nodes, pulse: true, dur: 1.5, delay: 0.1, uid: UID, eid: 0, strong: true }));
  body.push(arrowHead(bn.left[0], bn.left[1], 1, 0));
  body.push(edge(gy, wn, { nodes, pulse: true, dur: 1.5, delay: 0.4, uid: UID, eid: 1, dash: true }));
  body.push(arrowHead(wn.left[0], wn.left[1], 1, 0));
  body.push(edge(bn, prev, { nodes, pulse: true, dur: 1.5, delay: 0.6, uid: UID, eid: 2, strong: true }));
  body.push(arrowHead(prev.left[0], prev.left[1], 1, 0));
  body.push(edge(wn, buf, { nodes, pulse: true, dur: 1.5, delay: 0.8, uid: UID, eid: 3, dash: true }));
  body.push(arrowHead(buf.left[0], buf.left[1], 1, 0));
  body.push(cap(40, 182, 'T_B + T_W = 2T_F，T_W < T_F < T_B（论文 Table 1）', { mono: true, size: 10 }));
  body.push(cap(40, 200, '打包成一个 backward() 会人为加长链上的串行段', { size: 10 }));

  // 图例
  body.push(`<rect x="40" y="216" width="12" height="12" rx="2" fill="var(--ink)"/>`);
  body.push(cap(58, 226, '= F/B 占用', { size: 9 }));
  body.push(`<rect x="140" y="216" width="12" height="12" rx="2" fill="var(--seal)"/>`);
  body.push(cap(158, 226, '= W 填充', { size: 9 }));
  body.push(`<rect class="dia-mx-off" x="230" y="216" width="12" height="12" rx="2"/>`);
  body.push(cap(248, 226, '= 空闲', { size: 9 }));

  // 右列：两种轮廓（梯形 vs 平行四边形）
  const mini = (ox, oy, pitch, label, rows, cols, wOf) => {
    body.push(cap(ox, oy - 10, label, { size: 10.5, color: 'var(--ink)', weight: 600 }));
    rows.forEach((band, i) => {
      const nCols = typeof cols === 'function' ? cols(i) : cols;
      for (let c = 0; c < nCols; c++) {
        const inB = c >= band[0] && c <= band[1];
        const inW = wOf && wOf(i, c);
        const x = ox + c * pitch, y = oy + i * 21;
        if (inW) body.push(`<rect class="dia-bar dia-bar-seal sig-cell" style="--i:${(1.2 + i * 0.2).toFixed(2)}" x="${x}" y="${y}" width="${pitch - 3}" height="16" rx="3"/>`);
        else if (inB) body.push(`<rect class="dia-bar dia-bar-ink sig-cell" style="--i:${(0.3 + c * 0.08).toFixed(2)}" x="${x}" y="${y}" width="${pitch - 3}" height="16" rx="3"/>`);
        else body.push(`<rect class="dia-mx-off" x="${x}" y="${y}" width="${pitch - 3}" height="16" rx="3"/>`);
      }
      body.push(cap(ox - 8, oy + i * 21 + 12, `s${i + 1}`, { mono: true, size: 8.5, anchor: 'end' }));
    });
  };
  mini(436, 236, 17, '1F1B（梯形）', [[0, 9], [1, 10], [2, 11], [3, 12]], 14, null);
  // ZB-H2 照章节围栏：每行 10 格 F/B + 4 格 W，W 紧贴 F/B（[i+10, i+13]），行宽 i+14、无中空无截断
  mini(436, 352, 14, 'ZB-H2（平行四边形）：W 填入尾部气泡', [[0, 9], [1, 10], [2, 11], [3, 12]], (i) => i + 14, (i, c) => c >= i + 10);

  body.push(callout(36, 448, 648, '等时长假设：气泡 1F1B → ZB-H1 剩 1/3 → ZB-H2 = 0；显存 p·M_B → (2p−1)·M_B（约两倍）', { tone: 'ink' }));
  body.push(cap(48, 488, 'ZB-H2 的 optimizer 同步走 post-validation 旁路：step 前只做逐段部分归约，全局校验推迟到下一轮 warmup（§4）', { size: 9.5 }));

  return scene(720, 492, body, { label: 'Zero Bubble：g_y 分两路，B 产 input-grad 链式传回前一 stage 不可推迟，W 产 weight-grad 本地缓冲自由排序；1F1B 梯形对 ZB-H2 平行四边形 W 填尾部气泡' }).svg();
}

/* ============================================================
 * 5.3 §6（block 4）— DualPipe：双向对灌 + chunk 内计算通信重叠
 * ============================================================ */
function dualPipe() {
  const UID = 'tr53e';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'DualPipe：micro-batch 从两端对灌，计算与通信互相重叠——填气泡之外的第二个目标', { size: 12.5, color: 'var(--ink-soft)' }));

  // 双向流水线：8 rank
  body.push(cap(360, 50, '方向 →：mb 1..10 从 rank1 灌到 rank8', { size: 9.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="92" y1="56" x2="640" y2="56"/>`);
  body.push(arrowHead(640, 56, 1, 0));
  body.push(easePulse('M 92 56 H 640', 0.2, 2.4));
  for (let i = 0; i < 8; i++) {
    const x = 60 + i * 76;
    body.push(card(UID, 'cool', x, 64, 64, 32, '#aebcd2', `rank${i + 1}`, null, { tsize: 10 }));
  }
  body.push(`<line class="dia-edge strong" x1="640" y1="104" x2="92" y2="104"/>`);
  body.push(arrowHead(92, 104, -1, 0));
  body.push(easePulse('M 640 104 H 92', 0.8, 2.4));
  body.push(cap(360, 120, '方向 ←：mb 11..20 从 rank8 灌到 rank1（调度对称）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(36, 146, '每个 rank 持正向段 + 反向段两份模型：参数显存 ×2（大 EP 下专家参数大头已被 EP 切走，这份 ×2 不显著）', { size: 9.5 }));

  // chunk 内重叠：正/反两条泳道错排，计算盖住对侧通信
  body.push(zone({ x: 36, y: 164, w: 648, h: 104, label: 'chunk 内：一对方向相反的正/反 chunk 并排执行' }));
  const lane = (y, segs) => segs.forEach(([x, w, g, stroke, label], i) => {
    body.push(`<g class="sig-cell" style="--i:${(0.3 + i * 0.25 + (y > 200 ? 0.4 : 0)).toFixed(2)}">` + gradCard(UID, g, x, y, w, 26, stroke, 6) +
      `<text class="dia-sub dia-mono" x="${x + w / 2}" y="${y + 17}" text-anchor="middle" font-size="8"${g === 'bad' ? ' style="fill:var(--seal-deep)" fill="var(--seal-deep)"' : ''}>${label}</text></g>`);
  });
  lane(188, [
    [52, 140, 'cool', '#aebcd2', 'attention'],
    [196, 120, 'bad', '#cf9d92', 'all-to-all dispatch'],
    [320, 140, 'cool', '#aebcd2', 'MLP'],
    [464, 120, 'bad', '#cf9d92', 'all-to-all combine'],
    [588, 80, 'chip', '#c6c0af', 'PP 通信'],
  ]);
  lane(222, [
    [52, 120, 'bad', '#cf9d92', 'all-to-all dispatch'],
    [176, 140, 'cool', '#aebcd2', 'backward-for-input'],
    [320, 120, 'bad', '#cf9d92', 'all-to-all combine'],
    [444, 140, 'warm', '#cbb98d', 'backward-for-weights'],
  ]);
  body.push(cap(360, 282, '一路算 attention/MLP 时，另一路在跑 all-to-all——手工调配 SM 比例，all-to-all 被对侧计算盖住', { size: 9.5, anchor: 'middle' }));

  body.push(callout(36, 296, 648, '气泡 (p/2−1)(F&B+B−3W)：级差从 p−1 砍到 p/2−1；峰值激活 p+1 份（只多 1/p）；参数 ×2', { tone: 'ink' }));
  body.push(cap(36, 338, '约束：p、m 为偶数；气泡与激活不随 m 增长——「大 batch 稀释气泡」在这里失效。V3：PP16 × EP64，2048 H800', { size: 9.5 }));

  return scene(720, 352, body, { label: 'DualPipe：mb 1..10 正向与 11..20 反向对灌 8 rank，每 rank 两段模型参数 ×2；chunk 内 attention/dispatch/MLP/combine 与对侧反向 chunk 错排重叠，气泡级差 p/2−1，峰值激活 p+1' }).svg();
}

/* ============================================================
 * 5.3 §7（afterHeading）— 五种调度「显存 ↔ 气泡」交换光谱
 * p=4、m=8、v=2、等时长假设；激活条 24px/份、气泡条 6px/%
 * ============================================================ */
function scheduleSpectrum() {
  const UID = 'tr53f';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '五种调度的「显存 ↔ 气泡」交换（p = 4、m = 8、v = 2，等时长假设）', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(180, 56, '峰值激活（份）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(460, 56, '气泡占比', { size: 9.5, color: 'var(--ink-faint)' }));

  const rows = [
    ['GPipe', '显存随 m 涨；flush 同步语义', 8, 'm·a = 8a', 27, '3/11 ≈ 27%', false],
    ['1F1B', 'warmup p−i 个 F；气泡同 GPipe', 4, '≤ p·a = 4a', 27, '3/11 ≈ 27%', false],
    ['interleaved 1F1B', 'v = 2；通信 ×v；m 为 p 整数倍', 4, '≤ p·a 量级', 16, '≈ 16%（再除 v）', false],
    ['ZB-H1 / ZB-1p', 'W 需可独立排程；M_W 暂存', 4, 'p·M_B = 4M_B', 11, '≈ 11%（1/3）', false],
    ['ZB-H2 / ZB-2p', 'm 够大；同步走 post-validation', 7, '(2p−1)M_B', 0, '0', true],
    ['DualPipe', '参数 ×2；p、m 偶数', 5, '(p+1)a = 5a', null, '(p/2−1)(F&B+B−3W)', false],
  ];
  rows.forEach(([name, sub, copies, aval, pct, bval, hot], i) => {
    const y = 64 + i * 44;
    body.push(cap(36, y + 14, name, { size: 10.5, weight: 650 }));
    body.push(cap(36, y + 30, sub, { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="180" y="${y + 4}" width="${copies * 24}" height="14" rx="3" fill="${hot ? `url(#${UID}-seal)` : '#aebcd2'}"/>`);
    body.push(cap(180 + copies * 24 + 8, y + 15, aval, { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    if (pct !== null) {
      body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.15).toFixed(2)}" x="460" y="${y + 4}" width="${Math.max(2, pct * 6)}" height="14" rx="3" fill="${pct === 0 ? '#a9bfa9' : '#cbb98d'}"/>`);
      body.push(cap(460 + Math.max(2, pct * 6) + 8, y + 15, bval, { mono: true, size: 9 }));
    } else {
      body.push(cap(460, y + 15, bval, { mono: true, size: 8.5 }));
    }
  });

  body.push(cap(36, 332, '激活条 24 px/份；气泡条 6 px/%，按等时长假设与式 (5)(8) 及论文 Table 2 计算；DualPipe 气泡见 §6 公式', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 340, body, { label: '调度光谱：GPipe 8a 对 1F1B 4a 气泡同 27%，interleaved 再除 v 约 16%，ZB-H1 同峰值 4M_B 气泡 11%，ZB-H2 7M_B 零气泡，DualPipe 5a 参数 ×2' }).svg();
}

/* ============================================================
 * 5.4 §1（block 0）— EP 一次 MoE 前向：两次 all-to-all
 * permute 复制 → dispatch → 本地 expert FFN（各卡不等批量）→ combine 加权归约
 * ============================================================ */
function epForward() {
  const UID = 'tr54a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'EP 组内一次 MoE 层前向（e = 4 卡、N_e = 8 expert、每卡 2 个、top-2 示意）', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 44, 'permute：按 (token, expert) 对把隐状态复制成 k 份（dispatch 矩阵 P；式 1）', { size: 10 }));

  const X4 = [46, 220, 394, 566];
  const loads = [0.55, 0.95, 0.35, 0.75];
  const t1 = X4.map((x, j) => {
    body.push(card(UID, 'warm', x, 58, 130, 40, '#cbb98d', `card${j} 本地 token`, 'X [n, d]', { tsize: 11, mono: false, ssize: 9.5 }));
    const n = node({ id: `t${j}`, x, y: 58, w: 130, h: 40 });
    nodes.push(n); return n;
  });
  body.push(zone({ x: 32, y: 126, w: 664, h: 42, label: 'all-to-all dispatch · X′ = P·X：按路由精确投递，没有归约语义', tone: 'seal' }));
  const t2 = X4.map((x, j) => {
    body.push(card(UID, 'cool', x, 192, 130, 44, '#aebcd2', `card${j}：E${2 * j}·E${2 * j + 1}`, '本地 expert FFN', { tsize: 11, ssize: 9.5 }));
    const n = node({ id: `e${j}`, x, y: 192, w: 130, h: 44 });
    nodes.push(n);
    body.push(`<rect class="dia-bar dia-bar-warm sig-bar" style="--i:${(0.8 + j * 0.3).toFixed(1)}" x="${x + 70}" y="246" width="${(50 * loads[j]).toFixed(1)}" height="10" rx="4"/>`);
    body.push(cap(x + 70, 270, `R${j} 批量`, { size: 8.5 }));
    return n;
  });
  body.push(zone({ x: 32, y: 286, w: 664, h: 42, label: 'all-to-all combine · Y = Pᵀ(W ⊙ F(X′))：按 w_ti 加权归约，归约在本地', tone: 'seal' }));
  const t3 = X4.map((x, j) => {
    body.push(card(UID, 'warm', x, 352, 130, 38, '#cbb98d', `card${j} 输出 Y`, '回 token 原位', { tsize: 11, mono: false, ssize: 9.5 }));
    const n = node({ id: `y${j}`, x, y: 352, w: 130, h: 38 });
    nodes.push(n); return n;
  });

  for (let j = 0; j < 4; j++) {
    const cx = X4[j] + 65;
    body.push(edge(t1[j], [cx, 126], { nodes, portFrom: t1[j].bottom, pulse: true, dur: 1.4, delay: j * 0.2, uid: UID, eid: `d${j}`, arrow: false }));
    body.push(edge([cx, 168], t2[j], { nodes, portTo: t2[j].top, pulse: true, dur: 1.4, delay: 0.4 + j * 0.2, uid: UID, eid: `e${j}`, arrow: false }));
    body.push(edge(t2[j], [cx, 286], { nodes, portFrom: t2[j].bottom, pulse: true, dur: 1.4, delay: 0.8 + j * 0.2, uid: UID, eid: `c${j}`, arrow: false }));
    body.push(edge([cx, 328], t3[j], { nodes, portTo: t3[j].top, pulse: true, dur: 1.4, delay: 1.2 + j * 0.2, uid: UID, eid: `y${j}`, arrow: false }));
  }

  body.push(cap(36, 420, '通信上界：每 token 每层 2kd 元素（bf16 合 4kd bytes）；层时间正比于 max_j R_j——负载不均是尾延迟问题（式 4）', { size: 10.5 }));
  body.push(cap(36, 440, 'k ≪ e 是 MoE 常态（V3：k = 8 对 e = 64），按路由投递严格优于 all-gather；V3 实例 229 KB × 58 层；批量条宽 ∝ R_j（示意值）', { size: 10 }));

  return scene(720, 456, body, { label: 'EP 前向四 band：本地 token 经 all-to-all dispatch 按路由投递到 expert 所在卡，本地 FFN 各卡批量不等，all-to-all combine 加权归约回 token 原位；每 token 每层 2kd 元素' }).svg();
}

/* ============================================================
 * 5.4 §2（afterHeading）— 副本粒度：逐 expert → 卡级 → 节点级 → 组限定
 * V3：e=64、k=8；条宽 40 px/份
 * ============================================================ */
function hitDedup() {
  const UID = 'tr54b';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '副本粒度决定 IB 流量：从逐 expert 到逐节点，V3 的组限定把扇出压到 ≤4', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, '均衡路由、k ≪ e 时 E[D] ≈ k − C(k,2)/e，几乎不打折；去重的收益在更粗的粒度上', { size: 10 }));
  body.push(cap(684, 48, '条宽 40 px/份', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  const rows = [
    ['逐 (token, expert) 对：k = 8 份（Megatron 式 permute）', 8, '上界即精确值', 'cool', 64],
    ['卡级去重：E[D] = e(1−(1−1/e)^k) ≈ 7.6', 7.6, '只省约 5%', 'warm', 120],
    ['节点级去重：8(1−(7/8)^8) ≈ 5.3 个节点', 5.3, '省约 1/3', 'warm', 176],
    ['组限定 M = 4：4(1−(3/4)^8) ≈ 3.6 个节点', 3.6, '再降约 31%（5.25 → 3.6）', 'seal', 232],
  ];
  rows.forEach(([name, copies, val, g, y], i) => {
    body.push(cap(36, y + 12, name, { size: 10.5 }));
    const w = copies * 40;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="36" y="${y + 20}" width="${w.toFixed(0)}" height="14" rx="3" fill="${g === 'seal' ? `url(#${UID}-seal)` : g === 'cool' ? '#aebcd2' : '#cbb98d'}"/>`);
    body.push(cap(36 + w + 8, y + 31, val, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(callout(36, 276, 648, 'node-limited routing 不改每 token 的 expert 数，改的是副本粒度与扇出——路由规则为通信服务', { tone: 'ink' }));

  return scene(720, 312, body, { label: '副本粒度四级：逐 expert 8 份、卡级去重 7.6 省 5%、节点级 5.3 省三分之一、组限定 M=4 得 3.6 再降 31%；条宽 40px/份' }).svg();
}

/* ============================================================
 * 5.4 §3（afterHeading）— capacity factor：命中 + padding 的定长 buffer
 * 示意 20 槽 = 命中 16 + padding 4（CF = 1.25 → 浪费 20%）；溢出 → drop
 * ============================================================ */
function capacityCF() {
  const UID = 'tr54c';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'capacity factor：把命中波动兑换成固定算力过配——溢出丢数据，padding 丢算力', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 56, '一个 expert 的定长 buffer（示意 20 槽：命中 16 + padding 4，CF = 1.25，C_e = ⌈CF·T_batch/N_e⌉）', { size: 10 }));

  for (let i = 0; i < 20; i++) {
    const x = 36 + i * 28;
    if (i < 16) body.push(`<rect class="sig-cell" style="--i:${(0.2 + i * 0.06).toFixed(2)}" x="${x}" y="68" width="24" height="24" rx="4" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
    else body.push(`<rect class="dia-mx-off" x="${x}" y="68" width="24" height="24" rx="4"/>`);
  }
  for (let i = 0; i < 3; i++) {
    body.push(`<rect class="sig-cell" style="--i:${(1.6 + i * 0.15).toFixed(2)}" x="${612 + i * 28}" y="68" width="24" height="24" rx="4" fill="url(#${UID}-seal)"/>`);
  }
  body.push(cap(652, 110, '溢出 → drop', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(652, 124, '输出取零', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(`<rect x="36" y="106" width="12" height="12" rx="2" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
  body.push(cap(54, 116, '命中：过 GEMM', { size: 9 }));
  body.push(`<rect class="dia-mx-off" x="160" y="106" width="12" height="12" rx="2"/>`);
  body.push(cap(178, 116, 'padding 零行：照样过 GEMM', { size: 9 }));
  body.push(`<rect x="360" y="106" width="12" height="12" rx="2" fill="url(#${UID}-seal)"/>`);
  body.push(cap(378, 116, 'drop：靠 residual 穿层，router 梯度断供', { size: 9 }));

  body.push(rowCard(UID, 'bad', 36, 150, 648, 44, '#cf9d92', '丢弃 drop', '溢出 token 的该层输出取零，仅靠 residual 穿层', '丢数据与梯度信号', null, { hot: true, vsize: 11 }));
  body.push(rowCard(UID, 'warm', 36, 200, 648, 44, '#cbb98d', 'padding', '浪费率 = 1 − R̄/C_e；CF = 1.25 且理想均衡 ≈ 20%', '丢算力', null, { vsize: 11 }));
  body.push(rowCard(UID, 'cool', 36, 250, 648, 44, '#aebcd2', 'dropless 第三条路', '按实际命中变长组批（grouped GEMM 按 expert 分段）', '消除两者', '代价：变长 kernel 与负载监控复杂度', { vsize: 11 }));

  body.push(cap(36, 312, 'CF 是负载波动的缓冲预分配，不是质量旋钮：压向 1 溢出率升，调大 padding 浪费升', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 324, body, { label: 'capacity buffer 示意 20 槽命中 16 加 padding 4，CF=1.25 浪费 20%，溢出 3 token drop 输出取零梯度断供；dropless 变长组批消除两者' }).svg();
}

/* ============================================================
 * 5.4 §4（afterHeading）— 木桶命题：热点卡 = 尾延迟
 * 实例 n=65536、k=2、e=64：均衡 2048 → 偏斜 8192，层时长 ×4
 * ============================================================ */
function skewTail() {
  const UID = 'tr54d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['chip', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '木桶命题：一层 MoE 的墙上时间由最慢的卡决定，偏斜直接乘进层时长', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'chip', 36, 52, 316, 170, '#c6c0af'));
  body.push(cap(52, 74, '式 (4) 实例：n = 65536、k = 2、e = 64', { size: 9.5 }));
  body.push(cap(52, 92, '均衡：每卡 nk/e', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.1" x="52" y="98" width="73" height="16" rx="3" fill="#aebcd2"/>`);
  body.push(cap(133, 110, '2048', { mono: true, size: 9 }));
  body.push(cap(52, 132, '偏斜：某卡 R_j 涨到 4 倍', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.35" x="52" y="138" width="292" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(336, 150, '8192', { mono: true, size: 9, anchor: 'end', color: 'var(--paper-raised)' }));
  body.push(cap(52, 180, '其余 63 张卡空等 → 层时长 ×4', { size: 10, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(52, 200, '条宽 ∝ R_j（0.0356 px/副本）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'chip', 368, 52, 316, 170, '#c6c0af'));
  body.push(cap(384, 74, '热点卡在三个环节制造延迟', { size: 9.5 }));
  const steps = [
    ['s1', 80, 'dispatch 接收端', '入口带宽与接收 buffer 先饱和'],
    ['s2', 130, 'expert FFN', '热点卡 batch 大、算得慢'],
    ['s3', 180, 'combine 回程', '再堵一次'],
  ];
  steps.forEach(([id, y, title, sub], i) => {
    body.push(card(UID, i === 1 ? 'bad' : 'cool', 384, y, 284, 36, i === 1 ? '#cf9d92' : '#aebcd2', title, sub, { tsize: 10.5, mono: false, ssize: 8.5, tcolor: i === 1 ? 'var(--seal-deep)' : undefined, scolor: i === 1 ? 'var(--seal-deep)' : undefined }));
    nodes.push(node({ id, x: 384, y, w: 284, h: 36 }));
    if (i > 0) {
      body.push(edge(nodes[i - 1], nodes[i], { nodes, portFrom: nodes[i - 1].bottom, portTo: nodes[i].top, pulse: true, dur: 1.2, delay: 0.3 + i * 0.4, uid: UID, eid: i, arrow: false }));
    }
  });

  body.push(callout(36, 240, 648, '偏置 b_i 只参与选择、不进权重与计算图：队列长度的离散积分控制器（超载扣、欠载加）', { tone: 'ink' }));
  body.push(cap(36, 282, 'V3：γ = 1e-3 符号步作用于前 14.3T tokens，末 500B 关闭；α = 1e-4 sequence-wise 损失兜底；推理侧另靠冗余 expert 复制热点', { size: 9.5 }));
  body.push(cap(36, 300, '诊断两端：router 负载统计 max f_i 与分布熵（模型侧）↔ max_j R_j（系统侧）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 312, body, { label: '木桶：均衡每卡 2048 对偏斜热点 8192 层时长 ×4，条宽正比 R_j；热点卡堵 dispatch 接收、expert FFN、combine 三环节；偏置是队列长度积分控制器' }).svg();
}

/* ============================================================
 * 5.4 §6（afterHeading）— V3 EP64 部署：一组 = 一节点 + 两级转发
 * ============================================================ */
function v3Deploy() {
  const UID = 'tr54e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'V3 的 EP64 部署：256 expert 分 8 组，一组就是一节点——路由规则为通信服务', { size: 12.5, color: 'var(--ink-soft)' }));

  for (let i = 0; i < 8; i++) {
    const x = 36 + i * 82;
    const hot = i % 2 === 0; // 示意：该 token 命中的 ≤4 个节点
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.12).toFixed(2)}">` + gradCard(UID, 'cool', x, 56, 72, 44, hot ? 'var(--seal)' : '#aebcd2', 8) +
      `<text class="dia-title" x="${x + 36}" y="74" text-anchor="middle" font-size="10.5">节点${i}</text>` +
      `<text class="dia-sub dia-mono" x="${x + 36}" y="90" text-anchor="middle" font-size="8.5">32 expert</text></g>`);
  }
  body.push(cap(36, 118, '8 组 × 32 expert = 256 routed expert，每卡 4 个；一组恰是一台 8 卡节点（朱砂框 = 示意命中的 ≤4 节点）', { size: 9.5 }));
  body.push(card(UID, 'warm', 36, 130, 250, 32, '#cbb98d', '每 token 先选 4 组，再在组内选 8 expert', null, { tsize: 9.5, mono: false }));
  body.push(cap(300, 150, '→ IB 副本 ≤ 4 份（逐节点，不是逐 expert 的 8 份）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 170, w: 648, h: 96, label: '两级转发：IB 与 NVLink 两段带宽流水重叠' }));
  const hop = [
    ['h0', 52, 96, 'warm', '#cbb98d', '发送卡', null],
    ['h1', 182, 92, 'bad', '#cf9d92', 'IB 50 GB/s', null],
    ['h2', 308, 128, 'cool', '#aebcd2', '目标节点同序号 GPU', null],
    ['h3', 470, 104, 'warm', '#cbb98d', 'NVLink 160 GB/s', null],
    ['h4', 608, 60, 'cool', '#aebcd2', '目标卡', 'expert'],
  ];
  hop.forEach(([id, x, w, g, stroke, title, sub], i) => {
    body.push(card(UID, g, x, 200, w, 40, stroke, title, sub, { tsize: i === 2 ? 9.5 : 10, mono: i === 1 || i === 3, ssize: 8, tcolor: i === 1 ? 'var(--seal-deep)' : undefined }));
    nodes.push(node({ id, x, y: 200, w, h: 40 }));
    if (i > 0) {
      body.push(edge(nodes[i - 1], nodes[i], { nodes, pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: i }));
      body.push(arrowHead(nodes[i].left[0], nodes[i].left[1], 1, 0));
    }
  });
  body.push(cap(36, 276, '回程 combine 对称：NVLink 归拢、IB 回传并累加；内核只占 20/132 个 SM，与计算流重叠', { size: 9.5 }));

  body.push(card(UID, 'chip', 36, 292, 200, 32, '#c6c0af', '20/132 SM 专责通信', null, { tsize: 9.5, mono: false }));
  body.push(card(UID, 'chip', 252, 292, 200, 32, '#c6c0af', '通信-计算 ≈ 1:1（复算 1.1）', null, { tsize: 9.5, mono: false }));
  body.push(card(UID, 'chip', 468, 292, 216, 32, '#c6c0af', '每节点平均 3.2 expert，可扩到 13', null, { tsize: 9.5, mono: false }));
  body.push(cap(36, 338, '内核开源为 DeepEP；DualPipe 把 all-to-all 列为一等重叠对象（5.3 §6）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 340, body, { label: 'V3 部署：8 节点各 32 expert 一组即一节点，token 选 4 组 IB 副本 ≤4；两级转发发送卡经 IB 50 到同序号 GPU 再经 NVLink 160 到 expert 所在卡；20/132 SM、通信计算约 1:1' }).svg();
}

/* ============================================================
 * 5.5 §3（block 0）— rank 编号几何：四族组的 stride 分层括号
 * rank = i_tp + 2·i_cp + 4·i_pp + 8·i_dp（herd Figure 5 顺序）
 * ============================================================ */
function rankGeometry() {
  const UID = 'tr55a';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '16 rank 的分组几何：rank = i_tp + 2·i_cp + 4·i_pp + 8·i_dp，stride 越小通信组越相邻', { size: 12, color: 'var(--ink-soft)' }));

  const X0 = 60, CWd = 32, G = 4, Y0 = 60;
  for (let r = 0; r < 16; r++) {
    const x = X0 + r * (CWd + G);
    body.push(gradCard(UID, 'cool', x, Y0, CWd, 30, '#aebcd2', 7));
    body.push(`<text class="dia-title dia-mono" x="${x + CWd / 2}" y="${Y0 + 20}" text-anchor="middle" font-size="11.5">${r}</text>`);
  }
  // 每族只画含 GPU0 的示例一对（照章节围栏 └──CP──┘）；GPU0 侧四条竖线微微扇形错开，
  // 深层族的竖线在左、浅层族的横线从右侧出发——互不穿越，配对成员可读。
  const families = [
    { name: 'TP stride 1', stride: 1, y: 108, tone: 'var(--seal-deep)', dx: 4.5 },
    { name: 'CP stride 2', stride: 2, y: 132, tone: 'rgb(24 27 32 / 0.5)', dx: 1.5 },
    { name: 'PP stride 4', stride: 4, y: 156, tone: 'rgb(24 27 32 / 0.5)', dx: -1.5 },
    { name: 'DP stride 8', stride: 8, y: 180, tone: 'var(--seal-deep)', dx: -4.5 },
  ];
  families.forEach((f, fi) => {
    const x1 = X0 + CWd / 2 + f.dx, x2 = X0 + f.stride * (CWd + G) + CWd / 2;
    body.push(`<path class="sig-cell" style="--i:${(0.3 + fi * 0.5).toFixed(2)}" d="M ${x1} ${Y0 + 30} V ${f.y} H ${x2} V ${Y0 + 30}" fill="none" stroke="${f.tone}" stroke-width="1.4"/>`);
    body.push(cap(650, f.y + 4, f.name, { mono: true, size: 9, color: f.tone }));
  });
  body.push(cap(36, 200, '每族只画含 GPU0 的示例一对，其余配对按同一 stride 依次平移得到', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 216, 'Llama-3 论文 Figure 5 实例：GPU0 与 GPU1 同 TP 组、与 GPU2 同 CP 组、与 GPU4 同 PP 组、与 GPU8 同 DP 组', { size: 10.5 }));
  body.push(cap(36, 236, '通信越频繁的维度放越小的 stride：TP 每层 4 次 all-reduce 收进节点内 NVLink；PP 只传边界激活，放最大 stride 跨节点', { size: 10 }));

  return scene(720, 252, body, { label: '16 rank 四族组 stride 分层括号：TP stride 1 相邻同节点、CP 2、PP 4、DP 8 跨节点；GPU0 与 1/2/4/8 分别同 TP/CP/PP/DP 组' }).svg();
}

/* ============================================================
 * 5.5 §2.1（afterHeading）— TP vs PP 通信强度：41 对 3 GB/s
 * 条宽 8 px/(GB/s)；405B 阶段一配置
 * ============================================================ */
function tpPpIntensity() {
  const UID = 'tr55b';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '405B 配置下 TP 与 PP 的通信强度差约一个数量级，且只有 TP 压在关键路径上', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, '8192 GPU：t=8、c=1、p=16、d=64；L_p ≈ 8 层/stage，τ = 262144 tokens/GPU/step，step ≈ 11.6 s', { size: 9.5 }));
  body.push(cap(684, 72, '条宽 8 px/(GB/s)', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(cap(36, 89, 'TP（按 ring 计）', { size: 10.5, weight: 650 }));
  body.push(`<rect class="sig-bar" style="--i:0.1" x="180" y="76" width="328" height="18" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(516, 89, '≈ 41 GB/s', { mono: true, size: 10, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(180, 110, '逐层串行、压关键路径、不可 overlap；消息体 24 GB/s × ring 系数 1.75', { size: 9 }));

  body.push(cap(36, 141, 'PP（内部 stage）', { size: 10.5, weight: 650 }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="180" y="128" width="24" height="18" rx="3" fill="#aebcd2"/>`);
  body.push(cap(212, 141, '≈ 3 GB/s', { mono: true, size: 10 }));
  body.push(cap(180, 162, '可被流水调度掩盖；与 p 无关——每卡只接触自己的两个边界', { size: 9 }));

  body.push(card(UID, 'bad', 36, 184, 316, 60, '#cf9d92', 'TP 放跨节点 IB 50 GB/s', '独占八成以上，DP/PP/CP 无处安放 ⇒ 必须留节点内，t ≤ 8', { tsize: 11, mono: false, tcolor: 'var(--seal-deep)', ssize: 8.5, scolor: 'var(--seal-deep)' }));
  body.push(card(UID, 'ok', 368, 184, 316, 60, '#a9bfa9', 'TP 放节点内 NVLink 900 GB/s', '只占约 5%，落在可藏区间', { tsize: 11, mono: false, ssize: 8.5 }));

  body.push(cap(36, 268, 'PP ≈ 3 GB/s 只占跨节点链路 6%——可以跨节点；TP/PP 强度之比 = L_p ≈ 8，还没算关键路径差别', { size: 10 }));
  body.push(callout(36, 284, 648, 'DP 约 4N ≈ 1.6e12 bytes/step：平铺 IB 要 32 s > 11.6 s step——靠分层拓扑与 bucket overlap 消化，放最外层', { tone: 'ink' }));

  return scene(720, 320, body, { label: 'TP 约 41 GB/s 对 PP 约 3 GB/s，条宽 8px 每 GB/s；TP 放 IB 独占八成必须留节点内，放 NVLink 只占 5%；DP 4N 平铺要 32s 靠分层与 overlap' }).svg();
}

/* ============================================================
 * 5.5 §4（afterHeading）— 四家真实配置对照
 * ============================================================ */
function configMatrix() {
  const UID = 'tr55c';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['chip', '#f4f0e3', '#ece4d0'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '四家真实配置：没有一家为「先进」而多开一个维度', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(rowCard(UID, 'cool', 36, 56, 648, 56, '#aebcd2', 'Llama-3 405B（8192/16384 H100）', '三阶段同 t=8、p=16；一个 replica = 128 卡 = 16 节点', 'TP8 · CP1/16 · PP16 · DP64/128/8', 'FSDP（ZeRO-2 同族）；阶段三 seq 131072', { vsize: 10.5 }));
  body.push(rowCard(UID, 'warm', 36, 120, 648, 56, '#cbb98d', 'DeepSeek-V3（2048 H800）', '不用 TP：MLA + FP8 + 显存工程；NVLink 只有 IB 的 3.2×', 'PP16 · EP64（跨 8 节点）· ZeRO-1', 'd=128、d_e=2（本书换算）；node-limited M=4', { vsize: 10.5 }));
  body.push(rowCard(UID, 'chip', 36, 184, 648, 56, '#c6c0af', 'Kimi K2（32 节点倍数 × 8 H800）', '拒绝 DualPipe（参数 ×2 太贵）；interleaved + 多 warmup 藏 EP', 'PP16(virtual) · EP16 · ZeRO-1', '每卡全状态约 30 GB；配置可弹性复用', { vsize: 10.5 }));
  body.push(rowCard(UID, 'ok', 36, 248, 648, 56, '#a9bfa9', 'OLMo 2（≤1024 H100）', '32B 以下、seq ≤4096：DP 家族决策树已够用', '纯 HSDP（t=c=p=e=1）', '栈里有五套并行原语，配方只用了 DP', { vsize: 10.5 }));

  body.push(cap(36, 322, '显存把度数往大推，通信把度数往小拉——四家配置全落在这条夹缝里（§6 决策流程）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 336, body, { label: '四家配置：Llama-3 TP8 CP1/16 PP16 DP64/128/8 FSDP；DSv3 PP16 EP64 ZeRO-1 不用 TP；K2 PP16 virtual EP16 ZeRO-1 每卡 30GB；OLMo2 纯 HSDP' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', replacesBlock: 0, title: '列切 / 行切：两条通信规则', svg: colVsRow },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', replacesBlock: 1, title: '一层 TP 全貌：f/g 位置与 4 次 all-reduce', svg: tpLayerMap },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', afterHeading: /^## 3\. /, title: 'f/g 共轭：一个方向恒等，另一个方向 all-reduce', svg: fgConjugate },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', afterHeading: /^## 4\. /, title: 'MLP 两刀错开：d_ff 公共轴，分片直接对接', svg: mlpNoConcat },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', afterHeading: /^## 5\. /, title: 'attention 按 head 切：单 head 内闭合，免通信', svg: headSplit },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', afterHeading: /^## 8\. /, title: 'GQA / MLA：切不动的部分只能复制', svg: gqaKvRep },
  { dim: 'training', slug: '05-model-parallelism/01-tensor-parallelism', afterHeading: /^## 9\. /, title: '激活系数分解：10 冗余 / 24/t / 5as/(ht)', svg: actRedundancy },
  { dim: 'training', slug: '05-model-parallelism/02-sequence-and-context-parallelism', replacesBlock: 0, title: 'TP-only vs TP+SP：通信逐字节恒等', svg: tpVsSp },
  { dim: 'training', slug: '05-model-parallelism/02-sequence-and-context-parallelism', replacesBlock: 1, title: 'Ring Attention：K/V 轮转网格', svg: ringAttention },
  { dim: 'training', slug: '05-model-parallelism/02-sequence-and-context-parallelism', afterHeading: /^## 4\. /, title: 'causal 倾斜：连续切分 vs zigzag 首末配对', svg: causalBalance },
  { dim: 'training', slug: '05-model-parallelism/02-sequence-and-context-parallelism', afterHeading: /^## 5\. /, title: 'Ulysses 换维：通信随 1/c 降，消息有延迟地板', svg: ulyssesSwap },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', replacesBlock: 0, title: 'GPipe：全前向再全反向', svg: gpipeGantt },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', replacesBlock: 1, title: '1F1B：气泡不动，峰值激活 ≤ p', svg: oneF1bGantt },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', replacesBlock: 2, title: 'interleaved：设备 × chunk 蛇形映射', svg: interleavedMap },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', replacesBlock: 3, title: 'Zero Bubble：B/W 拆分与轮廓', svg: zeroBubble },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', replacesBlock: 4, title: 'DualPipe：双向对灌，计算盖住通信', svg: dualPipe },
  { dim: 'training', slug: '05-model-parallelism/03-pipeline-parallelism', afterHeading: /^## 7\. /, title: '调度光谱：显存 ↔ 气泡的交换', svg: scheduleSpectrum },
  { dim: 'training', slug: '05-model-parallelism/04-expert-parallelism', replacesBlock: 0, title: 'EP：一次 MoE 前向的两次 all-to-all', svg: epForward },
  { dim: 'training', slug: '05-model-parallelism/04-expert-parallelism', afterHeading: /^## 2\. /, title: '副本粒度：逐 expert → 卡 → 节点 → 组限定', svg: hitDedup },
  { dim: 'training', slug: '05-model-parallelism/04-expert-parallelism', afterHeading: /^## 3\. /, title: 'capacity factor：溢出丢数据，padding 丢算力', svg: capacityCF },
  { dim: 'training', slug: '05-model-parallelism/04-expert-parallelism', afterHeading: /^## 4\. /, title: '木桶：热点卡 = 尾延迟，偏斜乘进层时长', svg: skewTail },
  { dim: 'training', slug: '05-model-parallelism/04-expert-parallelism', afterHeading: /^## 6\. /, title: 'V3 EP64 部署：一组 = 一节点，两级转发', svg: v3Deploy },
  { dim: 'training', slug: '05-model-parallelism/05-combining-strategies', replacesBlock: 0, title: 'rank 编号几何：四族组的 stride 分层', svg: rankGeometry },
  { dim: 'training', slug: '05-model-parallelism/05-combining-strategies', afterHeading: /^### 2\.1 /, title: 'TP vs PP 通信强度：41 对 3 GB/s', svg: tpPpIntensity },
  { dim: 'training', slug: '05-model-parallelism/05-combining-strategies', afterHeading: /^## 4\. /, title: '四家真实配置：各开哪几维', svg: configMatrix },
];
