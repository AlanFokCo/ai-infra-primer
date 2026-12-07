// Part 10（10-audio-speech）场景图：替换四章共 10 个 ASCII 块（replacesBlock，序号见 CENSUS.md）
// + 为无图主要节新增 afterHeading 签名图。规范见 STYLE.md / QUALITY.md；组件库见 figure-kit.mjs。
// 视觉语言对齐试点 gpu-p02.mjs：渐变卡 + feDropShadow 软阴影、左名/右指标、暖→冷 ramp、
// 朱砂强调代价/陷阱、sig-bar 生长条、缓动脉冲（calcMode spline）、设计化 callout。
// 脉冲渐变一律引用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro / fig-check 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 静态终态由 figure.css 全局处理。

import { scene, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿试点先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的缓动脉冲（kit 只支持自动贝塞尔；L 形/折线通道用 path 直写）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影（与试点同一 ramp）
const P10_GRADS = {
  data: ['#f7edde', '#f0e1c8', '#cbb98d'],
  proj: ['#ecf0f6', '#dfe6ef', '#aebcd2'],
  attn: ['#f8ebe6', '#f1d8cf', '#cf9d92'],
  cache: ['#f5efe2', '#ece0c8', '#cbb98d'],
  op: ['#f0f0f4', '#e4e4ec', '#b6b6c4'],
  plain: ['#fbf7ef', '#f4ecdd', '#c6c0af'],
  panel: ['#fbf7ef', '#f4ecdd', '#cbb98d'],
  seal: ['#c4503f', '#a83228', '#a83228'],
};
const p10Defs = (uid) => {
  const g = Object.entries(P10_GRADS).map(([k, [a, b]]) => `<linearGradient id="${uid}-${k}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${uid}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (uid, role, x, y, w, h, rx = 10) =>
  `<g filter="url(#${uid}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${uid}-${role})" stroke="${P10_GRADS[role][2]}" stroke-width="1.1"/></g>`;

// 渐变节点卡：与 kit node 相同的端口/文字布局，返回对象可直接喂 kit edge
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
function card(uid, { id, x, y, w, h = 64, role = 'plain', title, sub, mono = false, titleSize = 14.5, subSize = 11 }) {
  const cx = x + w / 2;
  const lines = [];
  if (title) lines.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${cx}" y="${sub ? y + h / 2 - 4 : y + h / 2 + 5}" text-anchor="middle" font-size="${titleSize}">${esc(title)}</text>`);
  if (sub) lines.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${cx}" y="${y + h / 2 + 16}" text-anchor="middle"${subSize ? ` font-size="${subSize}"` : ''}>${esc(sub)}</text>`);
  return {
    id, x, y, w, h,
    right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h],
    svg: gradCard(uid, role, x, y, w, h, 12) + lines.join(''),
  };
}

// 残差/求和圆圈 ⊕
const addDot = (cx, cy) =>
  `<circle cx="${cx}" cy="${cy}" r="9" fill="var(--paper)" stroke="var(--ink-soft)" stroke-width="1.3"/>` +
  `<text class="dia-mono" x="${cx}" y="${cy + 5}" text-anchor="middle" font-size="14" fill="var(--ink)">+</text>`;

// 设计化 callout（seal-wash 底，取代密集 monospace dump）
const callout = (x, y, w, text, { h = 26, size = 10, dy = 17 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + dy, text, { size, color: 'var(--seal-deep)' });

/* ============================================================
 * 10.1 §4（block 0）— neural codec 共用骨架：Enc → z → RVQ → codes → Σ → Dec
 * 原文：24 kHz → 总 stride 320 → 75 fps latent；RVQ r₁=z, eᵢ=Qᵢ(rᵢ), rᵢ₊₁=rᵢ−eᵢ；
 * ẑ = Σᵢ eᵢ；训练期另挂 multi-scale STFT 判别器（式 9）；bitrate 式 (7)
 * ============================================================ */
function codecSkeleton() {
  const UID = 'p10a';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 26, 'SoundStream / EnCodec / DAC 共用骨架：波形 ⇄ latent ⇄ 每帧 n_q 个码；判别器只在训练期挂', { size: 12, color: 'var(--ink-soft)' }));

  // 左列（编码方向，自上而下）
  const x = card(UID, { id: 'x', x: 36, y: 44, w: 124, h: 44, role: 'data', title: 'x[n]', sub: '24 kHz 波形', mono: true });
  const enc = card(UID, { id: 'enc', x: 36, y: 116, w: 124, h: 48, role: 'op', title: 'Encoder', sub: '总 stride 320' });
  const z = card(UID, { id: 'z', x: 36, y: 200, w: 124, h: 48, role: 'cache', title: 'z ∈ R^{T′×d}', sub: 'fps = 75', mono: true, titleSize: 12.5 });
  [x, enc, z].forEach((n) => { nodes.push(n); body.push(n.svg); });

  // 中：RVQ 残差链 + 码芯片
  body.push(zone({ x: 222, y: 84, w: 288, h: 196, label: 'RVQ（共 n_q 级）' }));
  const qs = [], ks = [];
  for (let i = 0; i < 4; i++) {
    const q = card(UID, { id: `q${i}`, x: 238 + i * 68, y: 120, w: 52, h: 40, role: 'op', title: `Q${['₁', '₂', '₃', '₄'][i]}`, mono: true, titleSize: 13 });
    const k = card(UID, { id: `k${i}`, x: 238 + i * 68, y: 196, w: 52, h: 32, role: 'data', title: `k${['₁', '₂', '₃', '₄'][i]}`, mono: true, titleSize: 12 });
    nodes.push(q, k); qs.push(q); ks.push(k);
    body.push(q.svg, k.svg);
  }
  body.push(cap(430, 112, '残差 r₁ = z，rᵢ₊₁ = rᵢ − eᵢ', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(366, 268, '每帧 n_q 个码 (k₁,…,k_{n_q}) —— 比特流本体', { size: 10, anchor: 'middle' }));
  body.push(cap(498, 142, '…', { mono: true, size: 13, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 右列（解码方向，自下而上）
  const sum = card(UID, { id: 'sum', x: 566, y: 200, w: 124, h: 44, role: 'attn', title: 'ẑ = Σᵢ eᵢ', sub: '查表求和', mono: true });
  const dec = card(UID, { id: 'dec', x: 566, y: 116, w: 124, h: 48, role: 'op', title: 'Decoder', sub: '转置卷积镜像' });
  const xh = card(UID, { id: 'xh', x: 566, y: 44, w: 124, h: 44, role: 'data', title: 'x̂[n]', sub: '重建波形', mono: true });
  [sum, dec, xh].forEach((n) => { nodes.push(n); body.push(n.svg); });

  // 编码流
  body.push(edge(x, enc, { nodes, portFrom: x.bottom, portTo: enc.top, pulse: true, dur: 1.6, uid: UID, eid: 'a' }));
  body.push(arrowHead(98, 116, 0, 1));
  body.push(edge(enc, z, { nodes, portFrom: enc.bottom, portTo: z.top, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(98, 200, 0, 1));
  body.push(edge(z, qs[0], { nodes, portFrom: z.right, portTo: qs[0].left, pulse: true, dur: 1.8, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(238, 140, 1, 0));
  // 残差链（Q 间横边 = 残差传递）
  for (let i = 0; i < 3; i++) {
    body.push(edge(qs[i], qs[i + 1], { nodes, pulse: true, dur: 1.2, delay: 0.6 + i * 0.25, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(238 + (i + 1) * 68, 140, 1, 0));
  }
  // Q → 码
  qs.forEach((q, i) => {
    body.push(edge(q, ks[i], { nodes, portFrom: q.bottom, portTo: ks[i].top, uid: UID, eid: `q${i}` }));
    body.push(arrowHead(264 + i * 68, 196, 0, 1));
  });
  // 码 → 汇流排 → 求和（重建侧；避免连线横穿码芯片）
  ks.forEach((k, i) => {
    body.push(`<line class="dia-edge" x1="${264 + i * 68}" y1="228" x2="${264 + i * 68}" y2="246"/>`);
  });
  body.push('<line class="dia-edge" x1="264" y1="246" x2="540" y2="246"/>');
  body.push('<path class="dia-edge" d="M 540 246 C 552 246, 556 222, 566 222"/>');
  body.push(pathPulse('M 264 246 H 540 C 552 246, 556 222, 566 222', { dur: 2.2, delay: 1.2 }));
  body.push(arrowHead(566, 222, 1, 0));
  body.push(edge(sum, dec, { nodes, portFrom: sum.top, portTo: dec.bottom, pulse: true, dur: 1.6, delay: 1.6, uid: UID, eid: 'd' }));
  body.push(arrowHead(628, 164, 0, -1));
  body.push(edge(dec, xh, { nodes, portFrom: dec.top, portTo: xh.bottom, pulse: true, dur: 1.6, delay: 1.9, uid: UID, eid: 'e' }));
  body.push(arrowHead(628, 88, 0, -1));

  // 判别器（训练期，虚线挂在 x̂ 上）
  body.push(zone({ x: 330, y: 292, w: 360, h: 76, label: '训练期：multi-scale STFT 判别器 {D_s}（式 9）', tone: 'seal' }));
  body.push(cap(346, 334, '五个窗长 2048…128：长窗盯音高结构、短窗盯瞬态', { size: 9.5 }));
  body.push(cap(346, 350, 'L_adv = Σ_s ℓ(D_s(|STFT(x)|), D_s(|STFT(x̂)|))', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge dash" d="M 662 88 C 700 130, 700 220, 686 292"/>`);
  body.push(cap(676, 330, '作用于 x̂', { size: 9.5, anchor: 'end' }));

  // bitrate 面板（左下，设计化 callout 取代散排 monospace）
  body.push(gradCard(UID, 'panel', 36, 292, 272, 88, '#cbb98d'));
  body.push(cap(52, 312, '码率 b = n_q · log₂K · fps（式 7）', { mono: true, size: 11, color: 'var(--ink)' }));
  body.push(cap(52, 332, 'SoundStream：8 × 10 × 75 = 6 kbps', { mono: true, size: 10 }));
  body.push(cap(52, 350, '只传前 m 级即低码率档（dropout 训练顺带给出）', { size: 9.5 }));
  body.push(cap(52, 368, 'EnCodec 五挡：1.5 – 24 kbps', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: 'neural codec 骨架：Encoder 到 latent，RVQ 逐级量化出码，查表求和后 Decoder 镜像重建' }).svg();
}

/* ============================================================
 * 10.1 §5.1（block 1）— Mimi split-RVQ：语义 VQ 与声学 RVQ 并联求和
 * 原文：ẑ = e_sem + Σᵢ eᵢ（式 11）；蒸馏 L = Σ(1−cos(g(e_sem), u_t))（式 12，对齐 WavLM）；
 * n_q = 8（1+7）、K = 2048（11 bit）、12.5 fps → 1.1 kbps / 100 tok/s（式 13）
 * ============================================================ */
function mimiSplit() {
  const UID = 'p10b';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 24, 'split-RVQ：语义一路、声学一路并联，输出求和 —— 蒸馏只作用在语义支路，声学链专心补重建', { size: 12, color: 'var(--ink-soft)' }));

  const z = card(UID, { id: 'z', x: 36, y: 116, w: 110, h: 56, role: 'cache', title: 'latent z', sub: '12.5 fps', mono: true, titleSize: 13 });
  nodes.push(z); body.push(z.svg);
  body.push(cap(91, 192, '总 stride 1920', { size: 9, anchor: 'middle' }));

  // 语义支路（上）
  const qsem = card(UID, { id: 'qsem', x: 224, y: 52, w: 150, h: 48, role: 'proj', title: 'Q_sem（语义 VQ）', sub: '单级 plain VQ', mono: true, titleSize: 12 });
  const wavlm = card(UID, { id: 'wavlm', x: 440, y: 30, w: 150, h: 42, role: 'data', title: 'WavLM u_t', sub: '50 Hz → pool ×4', mono: true, titleSize: 12 });
  [qsem, wavlm].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(cap(407, 44, '蒸馏教师', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 声学支路（下）：RVQ ×7 残差链（画 Q₁ Q₂ … Q₇）
  body.push(zone({ x: 208, y: 150, w: 316, h: 92, label: '声学 RVQ ×7：逐级残差 e₁..e₇' }));
  const q1 = card(UID, { id: 'q1', x: 224, y: 182, w: 54, h: 38, role: 'op', title: 'Q₁', mono: true, titleSize: 13 });
  const q2 = card(UID, { id: 'q2', x: 296, y: 182, w: 54, h: 38, role: 'op', title: 'Q₂', mono: true, titleSize: 13 });
  const q7 = card(UID, { id: 'q7', x: 440, y: 182, w: 54, h: 38, role: 'op', title: 'Q₇', mono: true, titleSize: 13 });
  [q1, q2, q7].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(cap(376, 206, '⋯', { mono: true, size: 15, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 求和与出口
  const sum = card(UID, { id: 'sum', x: 566, y: 118, w: 140, h: 52, role: 'attn', title: 'ẑ = e_sem + Σᵢeᵢ', sub: '式 (11)', mono: true, titleSize: 11 });
  nodes.push(sum); body.push(sum.svg);
  body.push(addDot(552, 142));
  body.push(cap(636, 192, '→ decoder', { mono: true, size: 10, anchor: 'middle' }));

  // 边
  body.push(edge(z, qsem, { nodes, portFrom: z.top, portTo: qsem.left, pulse: true, dur: 1.8, uid: UID, eid: 'a' }));
  body.push(edge(z, q1, { nodes, portFrom: z.right, portTo: q1.left, pulse: true, dur: 1.8, delay: 0.2, uid: UID, eid: 'b' }));
  body.push(arrowHead(224, 201, 1, 0));
  body.push(edge(q1, q2, { nodes, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'c1' }));
  body.push(arrowHead(296, 201, 1, 0));
  body.push(edge(qsem, [544, 138], { nodes, portFrom: qsem.right, pulse: true, dur: 2.0, delay: 0.8, uid: UID, eid: 'd', arrow: false }));
  body.push(edge(q7, [544, 146], { nodes, portFrom: q7.right, pulse: true, dur: 2.0, delay: 1.0, uid: UID, eid: 'e', arrow: false }));
  body.push(edge([561, 142], sum, { nodes, portTo: sum.left, uid: UID, eid: 'sum' }));
  body.push(arrowHead(566, 144, 1, 0));
  body.push(cap(448, 124, 'e_sem', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(536, 180, 'e₇', { mono: true, size: 9.5, anchor: 'start' }));
  // 蒸馏虚线（语义支路 ↔ WavLM 教师；走低弧避开标题行）
  body.push(`<path class="dia-edge dash" d="M 374 68 C 402 58, 414 54, 440 51"/>`);

  // 底部数字面板
  body.push(gradCard(UID, 'panel', 36, 262, 648, 62, '#cbb98d'));
  body.push(cap(52, 280, 'n_q = 8（1 语义 + 7 声学）· K = 2048（11 bit）· 12.5 fps → 8×11×12.5 = 1.1 kbps（式 13）', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(cap(52, 298, 'token rate = 8 × 12.5 = 100 tok/s —— 10.4 全双工数学（80 ms 栅格）的地基', { size: 10.5 }));
  body.push(cap(52, 316, '蒸馏：L = Σ_t (1 − cos(g(e_sem), u_t))（式 12）—— 只拉语义支路对齐 WavLM', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 336, body, { label: 'Mimi split-RVQ：语义 VQ 与七级声学 RVQ 并联，求和进 decoder' }).svg();
}

/* ============================================================
 * 10.2 §2.3（block 0）— CTC 状态网格与三类步进
 * 原文：y = ab → y′ = (∅,a,∅,b,∅)，S = 5；s_{t+1}−s_t ∈ {0,1,2}；
 * 起点 s∈{1,2}、终点 s∈{S−1,S}（式 9/11）；紧约束 T ≥ U + 重复处数
 * ============================================================ */
function ctcGrid() {
  const UID = 'p10c';
  const body = [p10Defs(UID)];

  body.push(cap(36, 24, 'y = ab → y′ = (∅, a, ∅, b, ∅)，S = 5；节点 (t,s) 权重 = P_t(y′_s)，路径概率 = 途经节点连乘', { size: 12, color: 'var(--ink-soft)' }));

  const XS = [120, 230, 340, 450, 550]; // t = 1..4, T
  const YS = { 5: 76, 4: 122, 3: 168, 2: 214, 1: 260 }; // 行：s 越大越靠上
  const SYM = { 1: '∅', 2: 'a', 3: '∅', 4: 'b', 5: '∅' };

  // 网格底板
  body.push(gradCard(UID, 'panel', 96, 48, 480, 236, '#c6c0af'));

  // 轴标签
  XS.forEach((x, i) => body.push(cap(x, 66, i === 4 ? 't = T' : `t = ${i + 1}`, { mono: true, size: 10, anchor: 'middle' })));
  for (let s = 1; s <= 5; s++) {
    body.push(cap(64, YS[s] + 4, `s=${s}`, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(cap(88, YS[s] + 4, SYM[s], { mono: true, size: 12, anchor: 'middle', color: SYM[s] === '∅' ? 'var(--ink-faint)' : 'var(--seal)' }));
  }
  // 全部格点
  for (let t = 0; t < 5; t++) {
    for (let s = 1; s <= 5; s++) {
      body.push(`<circle cx="${XS[t]}" cy="${YS[s]}" r="3" fill="var(--ink-faint)" opacity="0.45"/>`);
    }
  }
  // 起点/终点候选（式 9/11 的自由度）
  [[0, 1], [0, 2]].forEach(([t, s]) => body.push(`<circle cx="${XS[t]}" cy="${YS[s]}" r="8" fill="none" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`));
  [[4, 4], [4, 5]].forEach(([t, s]) => body.push(`<circle cx="${XS[t]}" cy="${YS[s]}" r="8" fill="none" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`));
  body.push(cap(120, 296, '起点 s ∈ {1, 2}（式 9）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(550, 44, '终点 s ∈ {S−1, S}（式 11）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 示例路径 π = (∅, a, a, b, ∅)：覆盖三类步进
  const P = [[0, 1], [1, 2], [2, 2], [3, 4], [4, 5]];
  const seg = (a, b) => `M ${XS[a[0]]} ${YS[a[1]]} L ${XS[b[0]]} ${YS[b[1]]}`;
  const durs = [1.6, 1.6, 1.8, 1.6];
  for (let i = 0; i < 4; i++) {
    body.push(`<path d="${seg(P[i], P[i + 1])}" fill="none" stroke="var(--seal)" stroke-width="2" stroke-linecap="round"/>`);
    body.push(pathPulse(seg(P[i], P[i + 1]), { dur: durs[i], delay: i * 0.55, r: 3.8 }));
  }
  P.forEach(([t, s]) => body.push(`<circle cx="${XS[t]}" cy="${YS[s]}" r="4.6" fill="var(--seal)"/>`));

  // 步进注记（沿路径就地标注）
  body.push(cap(170, 280, '↗ s→s+1：恒合法', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push('<line x1="175" y1="268" x2="175" y2="241" stroke="var(--rule)" stroke-width="0.8"/>');
  body.push(cap(240, 195, '═ 停留 s→s：重复帧，被 B 合并吸收', { size: 9.5, anchor: 'middle' }));
  body.push(cap(375, 106, '║ s→s+2：y′₄ = b ≠ a = y′₂，跳格开放', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push('<line x1="395" y1="110" x2="395" y2="164" stroke="var(--rule)" stroke-width="0.8" stroke-dasharray="2 3"/>');
  body.push(cap(500, 70, '↗ s→s+1', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(600, 180, 'π = (∅, a, a, b, ∅)', { mono: true, size: 9.5, anchor: 'start' }));
  body.push(cap(600, 198, 'B(π) = ab ✓', { mono: true, size: 9.5, anchor: 'start', color: 'var(--ink-faint)' }));

  // 底部约束（设计化 callout）
  body.push(callout(36, 308, 648, '可达带：t 帧至多走到 s = 2t；紧约束 T ≥ U + 重复处数（每处重复标签强制消耗一帧 blank）', { size: 10 }));
  body.push(cap(36, 348, '枚举 ∼ C(T,U) 不可行 → 前向 DP 在 O(T·U) 精确边缘化（§2.4 式 8–11）', { size: 10.5, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: 'CTC 状态网格：扩展标签序列上的单调行走，三类步进与起终点自由度' }).svg();
}

/* ============================================================
 * 10.2 §4.2（block 1）— RNN-T 二维格点：右移 = blank，上移 = 发标签
 * 原文：α(t,u) 递推（式 18）；终止 P(y|x) = α(T,U)·P(∅|T,U)（式 19）；
 * 同帧可连续上移多发 → 无 T≥U 约束；joint h = tanh(Wf·f_t + Wg·g_u + b)（式 17）
 * ============================================================ */
function rnntLattice() {
  const UID = 'p10d';
  const body = [p10Defs(UID)];

  body.push(cap(36, 24, '格点 (t,u)：发射分布 P(k | t,u)（式 17）—— u 携带标签历史 g_u，复杂性从转移规则搬进发射概率', { size: 12, color: 'var(--ink-soft)' }));

  const XS = [130, 240, 350, 460]; // t = 1,2,3,T
  const YS = [252, 196, 140, 84]; // u = 0,1,2,U
  const TL = ['t = 1', 't = 2', 't = 3', 't = T'];
  const UL = ['u = 0', 'u = 1', 'u = 2', 'u = U'];

  // 格点底板
  body.push(gradCard(UID, 'panel', 106, 62, 396, 224, '#c6c0af'));
  XS.forEach((x, i) => body.push(cap(x, 276, TL[i], { mono: true, size: 10, anchor: 'middle' })));
  YS.forEach((y, i) => body.push(cap(100, YS[i] + 4, UL[i], { mono: true, size: 9.5, anchor: 'end' })));

  // 全部合法迁移（浅色底）
  for (let t = 0; t < 4; t++) {
    for (let u = 0; u < 4; u++) {
      if (t < 3) body.push(`<line class="dia-edge" x1="${XS[t]}" y1="${YS[u]}" x2="${XS[t + 1]}" y2="${YS[u]}" opacity="0.5"/>`);
      if (u < 3) body.push(`<line class="dia-edge" x1="${XS[t]}" y1="${YS[u]}" x2="${XS[t]}" y2="${YS[u + 1]}" opacity="0.5"/>`);
    }
  }
  // 格点
  for (let t = 0; t < 4; t++) {
    for (let u = 0; u < 4; u++) {
      body.push(`<circle cx="${XS[t]}" cy="${YS[u]}" r="3.4" fill="var(--paper-raised)" stroke="var(--ink-soft)" stroke-width="1"/>`);
    }
  }

  // 示例路径：(1,0) →∅→ (2,0) →y₁→ (2,1) →∅→ (3,1) →y₂→ (3,2) →∅→ (T,2) →y_U→ (T,U)
  const path = [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2], [3, 3]];
  const seg = (a, b) => `M ${XS[a[0]]} ${YS[a[1]]} L ${XS[b[0]]} ${YS[b[1]]}`;
  for (let i = 0; i < path.length - 1; i++) {
    body.push(`<path d="${seg(path[i], path[i + 1])}" fill="none" stroke="var(--seal)" stroke-width="2" stroke-linecap="round"/>`);
    body.push(pathPulse(seg(path[i], path[i + 1]), { dur: 1.5, delay: i * 0.45, r: 3.8 }));
  }
  path.forEach(([t, u]) => body.push(`<circle cx="${XS[t]}" cy="${YS[u]}" r="4.4" fill="var(--seal)"/>`));
  // 迁移标签
  body.push(cap(185, 244, '∅', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(252, 228, 'y₁', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(295, 188, '∅', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(362, 172, 'y₂', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(405, 132, '∅', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(472, 116, 'y_U', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  // 终点：须以 ∅ 迁移收尾（式 19）
  body.push(`<circle cx="${XS[3]}" cy="${YS[3]}" r="9" fill="none" stroke="var(--seal)" stroke-width="1.3" stroke-dasharray="3 3"/>`);
  body.push(cap(482, 70, '终点再以 ∅ 收尾', { size: 9.5, anchor: 'start', color: 'var(--seal-deep)' }));

  // 右侧规则注记
  body.push(cap(530, 150, '→ blank 迁移：消费一帧', { size: 10, anchor: 'start' }));
  body.push(cap(530, 170, '↑ 标签迁移：发 y_{u+1}，留原帧', { size: 10, anchor: 'start' }));
  body.push(cap(530, 190, '同帧可连续上移多发', { size: 10, anchor: 'start', color: 'var(--seal-deep)' }));
  body.push(cap(530, 206, '→ 无 CTC 的 T ≥ U 约束', { size: 10, anchor: 'start', color: 'var(--seal-deep)' }));

  // 底部递推与成本（设计化 callout）
  body.push(callout(36, 292, 648, 'α(t,u) = α(t−1,u)·P(∅|t−1,u) + α(t,u−1)·P(y_u|t,u−1)（式 18）—— 两类来源互斥且穷尽', { size: 10 }));
  body.push(cap(36, 332, 'P(y|x) = α(T,U)·P(∅|T,U)（式 19）；成本：O(TU) 次 joint softmax，logit 张量 [T, U+1, |V|+1]（u 从 0 到 U）', { mono: true, size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 344, body, { label: 'RNN-T 二维格点：右移消费帧、上移发标签，路径为两者的任意交错' }).svg();
}

/* ============================================================
 * 10.3 §2（block 0）— 级联 TTS 管线：G2P → duration → LR 展开 → acoustic → vocoder
 * 原文：LR((h_u),(d_u)) 纯复制展开（式 3，T = Σd_u）；variance adaptor + pitch/energy（式 4）
 * ============================================================ */
function ttsCascade() {
  const UID = 'p10e';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 24, '级联 = 把说话方式 z 拆成显式模块：duration 钉节奏骨架（式 3），pitch/energy 补韵律色彩（式 4）', { size: 12, color: 'var(--ink-soft)' }));

  // Row A：文本 → G2P → 音素 → duration
  const txt = card(UID, { id: 'txt', x: 36, y: 44, w: 84, h: 42, role: 'data', title: '文本', titleSize: 13 });
  const g2p = card(UID, { id: 'g2p', x: 156, y: 44, w: 84, h: 42, role: 'op', title: 'G2P', mono: true });
  const pho = card(UID, { id: 'pho', x: 276, y: 44, w: 120, h: 42, role: 'data', title: 'y₁..y_U', sub: '音素序列', mono: true });
  const dur = card(UID, { id: 'dur', x: 436, y: 44, w: 150, h: 42, role: 'proj', title: 'duration model', sub: 'forced alignment', mono: true, titleSize: 12 });
  [txt, g2p, pho, dur].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(txt, g2p, { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'a' }));
  body.push(arrowHead(156, 65, 1, 0));
  body.push(edge(g2p, pho, { nodes, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'b' }));
  body.push(arrowHead(276, 65, 1, 0));
  body.push(edge(pho, dur, { nodes, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'c' }));
  body.push(arrowHead(436, 65, 1, 0));
  body.push(cap(511, 106, 'd = (3, 1, 2)：每音素帧数', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));

  // LR 区：h_u 复制展开为 T 帧
  body.push(zone({ x: 36, y: 126, w: 470, h: 176, label: 'length regulator：h_u 重复 d_u 次（式 3，纯复制、无参数）' }));
  const hs = [
    { t: 'h₁', d: 3, y: 156 },
    { t: 'h₂', d: 1, y: 204 },
    { t: 'h₃', d: 2, y: 252 },
  ].map((h, i) => {
    const n = card(UID, { id: `h${i}`, x: 64, y: h.y, w: 64, h: 40, role: 'data', title: h.t, sub: `d = ${h.d}`, mono: true, titleSize: 12.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  // 每个音素一行：h_u 向右复制展开 d_u 帧（行内链式，连线不跨芯片）
  const rowsF = [
    { y: 160, xs: [212, 260, 308], t: 'h₁' },
    { y: 208, xs: [212], t: 'h₂' },
    { y: 256, xs: [212, 260], t: 'h₃' },
  ];
  let fi = 0;
  rowsF.forEach((r, i) => {
    const hn = nodes.find((n) => n.id === `h${i}`);
    const fs = r.xs.map((fx) => {
      const f = card(UID, { id: `f${fi++}`, x: fx, y: r.y, w: 38, h: 32, role: 'cache', title: r.t, mono: true, titleSize: 10.5 });
      nodes.push(f); body.push(f.svg);
      return f;
    });
    body.push(edge(hn, fs[0], { nodes, portFrom: hn.right, portTo: fs[0].left, pulse: true, dur: 1.6, delay: 0.6 + i * 0.3, uid: UID, eid: `lr${i}` }));
    body.push(arrowHead(r.xs[0], r.y + 16, 1, 0));
    for (let k = 0; k < fs.length - 1; k++) {
      body.push(edge(fs[k], fs[k + 1], { nodes, uid: UID, eid: `cp${i}${k}` }));
      body.push(arrowHead(r.xs[k + 1], r.y + 16, 1, 0));
    }
    body.push(cap(r.xs[r.xs.length - 1] + (r.xs.length === 1 ? 70 : 52), r.y + 20, `× ${r.xs.length}`, { mono: true, size: 9, color: 'var(--ink-faint)' }));
  });
  body.push(cap(494, 290, 'T = Σ d_u = 6 帧', { mono: true, size: 9.5, anchor: 'end' }));

  // variance adaptor（侧输入）
  const va = card(UID, { id: 'va', x: 546, y: 146, w: 140, h: 48, role: 'op', title: 'variance adaptor', sub: '+ pitch · energy', mono: true, titleSize: 11.5 });
  nodes.push(va); body.push(va.svg);
  body.push(edge(va, [258, 224], { nodes, portFrom: va.left, uid: UID, eid: 'va' }));
  body.push(arrowHead(258, 224, -1, 0));
  body.push(cap(616, 212, 'pitch/energy 逐帧加（不止加一帧）', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  // Row B：frames → acoustic → mel → vocoder → 波形
  const ac = card(UID, { id: 'ac', x: 120, y: 316, w: 140, h: 44, role: 'proj', title: 'acoustic model', mono: true, titleSize: 12 });
  const mel = card(UID, { id: 'mel', x: 300, y: 316, w: 110, h: 44, role: 'data', title: 'mel', sub: 'x ∈ R^{T×K}', mono: true });
  const voc = card(UID, { id: 'voc', x: 450, y: 316, w: 100, h: 44, role: 'op', title: 'vocoder', mono: true, titleSize: 12 });
  const wav = card(UID, { id: 'wav', x: 590, y: 316, w: 100, h: 44, role: 'data', title: 'x̂[n]', sub: '波形', mono: true });
  [ac, mel, voc, wav].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([300, 288], ac, { nodes, portTo: ac.top, pulse: true, dur: 1.8, delay: 1.4, uid: UID, eid: 'f2a', arrow: false }));
  body.push(arrowHead(190, 316, 0, 1));
  body.push(edge(ac, mel, { nodes, pulse: true, dur: 1.4, delay: 1.7, uid: UID, eid: 'am' }));
  body.push(arrowHead(300, 338, 1, 0));
  body.push(edge(mel, voc, { nodes, pulse: true, dur: 1.4, delay: 1.9, uid: UID, eid: 'mv' }));
  body.push(arrowHead(450, 338, 1, 0));
  body.push(edge(voc, wav, { nodes, pulse: true, dur: 1.4, delay: 2.1, uid: UID, eid: 'vw' }));
  body.push(arrowHead(590, 338, 1, 0));

  return scene(720, 384, body, { label: '级联 TTS：G2P 出音素，duration 定帧数，length regulator 复制展开，acoustic model 出 mel，vocoder 出波形' }).svg();
}

/* ============================================================
 * 10.3 §6（block 1）— VALL-E 两阶段：AR 出第一层码，NAR 逐层精修
 * 原文：式 (15) 按层链式分解；式 (16) 第一层 AR 逐帧；式 (17) j=2..8 层内 T 帧并行；
 * 步数：摊平 8T 严格串行 → T 步 AR + 7 趟并行（75 fps 档 ≈ 600 → 75+7）
 * ============================================================ */
function valleTwoStage() {
  const UID = 'p10f';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 24, '按量化器层链式分解（式 15）：第 1 层 AR 逐帧（式 16），第 2..8 层 NAR 层内并行（式 17）', { size: 12, color: 'var(--ink-soft)' }));

  // 条件输入
  body.push(zone({ x: 24, y: 44, w: 150, h: 180, label: '条件输入' }));
  const y = card(UID, { id: 'y', x: 44, y: 70, w: 110, h: 44, role: 'data', title: '音素序列 y', mono: true, titleSize: 12 });
  const pr = card(UID, { id: 'pr', x: 44, y: 140, w: 110, h: 52, role: 'cache', title: 'C̃_{:,1}', sub: '3 秒 prompt', mono: true, titleSize: 12 });
  [y, pr].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(cap(99, 212, '第一层码', { size: 9, anchor: 'middle' }));

  // Stage 1：AR LM 逐帧串行
  body.push(zone({ x: 200, y: 44, w: 210, h: 180, label: 'AR LM（decoder-only，式 16）' }));
  const chips = [];
  for (let i = 0; i < 4; i++) {
    const c = card(UID, { id: `c${i}`, x: 222 + i * 44, y: 84, w: 36, h: 34, role: 'cache', title: `c${['₁', '₂', '₃', '₄'][i]}`, mono: true, titleSize: 11 });
    nodes.push(c); chips.push(c); body.push(c.svg);
  }
  for (let i = 0; i < 3; i++) {
    body.push(edge(chips[i], chips[i + 1], { nodes, pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: `ar${i}` }));
    body.push(arrowHead(222 + (i + 1) * 44, 101, 1, 0));
  }
  body.push(cap(306, 142, '逐帧串行 t = 1..T', { size: 9.5, anchor: 'middle' }));
  const c1 = card(UID, { id: 'c1', x: 222, y: 160, w: 168, h: 34, role: 'cache', title: 'c_{:,1}（第一层全 T 帧就绪）', mono: true, titleSize: 10.5 });
  nodes.push(c1); body.push(c1.svg);
  body.push(edge(y, [222, 101], { nodes, portFrom: y.right, uid: UID, eid: 'in1' }));
  body.push(edge(pr, [222, 110], { nodes, portFrom: pr.right, uid: UID, eid: 'in2' }));
  body.push(cap(36, 250, '3 秒 prompt = 前缀条件化：音色从序列条件流入，无 speaker embedding', { size: 10 }));

  // Stage 2：NAR LM 逐层推进、层内并行
  body.push(zone({ x: 450, y: 44, w: 246, h: 180, label: 'NAR LM：j = 2..8 逐层（式 17）' }));
  const rows = [{ j: 2, y: 76 }, { j: 3, y: 104 }, { j: 4, y: 132 }];
  rows.forEach((r, ri) => {
    body.push(cap(466, r.y + 14, `j=${r.j}`, { mono: true, size: 9.5 }));
    for (let c = 0; c < 4; c++) {
      body.push(`<rect class="dia-mx-warm sig-cell" style="--i:${(1.0 + ri * 0.35).toFixed(2)}" x="${500 + c * 34}" y="${r.y}" width="28" height="20" rx="3"/>`);
    }
  });
  body.push(cap(573, 166, '⋮', { mono: true, size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(466, 194, 'j=8', { mono: true, size: 9.5 }));
  for (let c = 0; c < 4; c++) {
    body.push(`<rect class="dia-mx-warm sig-cell" style="--i:2.1" x="${500 + c * 34}" y="180" width="28" height="20" rx="3"/>`);
  }
  body.push(cap(573, 216, '层内 T 帧并行，层间串行', { size: 9.5, anchor: 'middle' }));
  body.push(edge(c1, [450, 150], { nodes, portFrom: c1.right, pulse: true, dur: 1.8, delay: 0.9, uid: UID, eid: 's12' }));
  body.push(arrowHead(450, 150, 1, 0));
  body.push(cap(420, 138, '条件：c_{:,<j} 全部', { size: 9, anchor: 'middle' }));

  // 出口
  const dec = card(UID, { id: 'dec', x: 280, y: 300, w: 150, h: 44, role: 'op', title: 'codec decoder', mono: true, titleSize: 12 });
  const wav = card(UID, { id: 'wav', x: 480, y: 300, w: 110, h: 44, role: 'data', title: 'x̂[n]', sub: '波形', mono: true });
  [dec, wav].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(`<path class="dia-edge" d="M 573 224 V 280 H 355 V 300"/>`);
  body.push(pathPulse('M 573 224 V 280 H 355 V 300', { dur: 2.2, delay: 1.6 }));
  body.push(arrowHead(355, 300, 0, 1));
  body.push(edge(dec, wav, { nodes, pulse: true, dur: 1.4, delay: 2.0, uid: UID, eid: 'dw' }));
  body.push(arrowHead(480, 322, 1, 0));

  body.push(callout(36, 356, 648, '串行步数：摊平 8T ≈ 600 步/秒 → T 步 AR + 7 趟层内并行 ≈ 75 + 7（75 fps 档）', { size: 10.5 }));

  return scene(720, 396, body, { label: 'VALL-E 两阶段：AR 逐帧生成第一层码，NAR 逐层并行精修第 2 至 8 层' }).svg();
}

/* ============================================================
 * 10.3 §7（block 2）— CosyVoice 三段式：LLM → semantic tokens → FM → HiFi-GAN
 * 原文：token 为 supervised semantic tokens（ASR encoder 内插 VQ）；FM 以 tokens +
 * speaker embedding 为条件回归 mel；HiFi-GAN 复用 §3；token rate 25 Hz
 * ============================================================ */
function cosyPipeline() {
  const UID = 'p10g';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 24, 'LM 拿语言先验与 in-context，FM + vocoder 拿音质 —— codec 的 RVQ 层级被整个绕开（单流逐帧）', { size: 12, color: 'var(--ink-soft)' }));

  // Row 1：文本 → LLM → semantic tokens
  const txt = card(UID, { id: 'txt', x: 36, y: 64, w: 84, h: 48, role: 'data', title: '文本', titleSize: 13 });
  const llm = card(UID, { id: 'llm', x: 160, y: 64, w: 150, h: 48, role: 'attn', title: 'LLM', sub: 'text-to-token · AR', mono: true });
  const tok = card(UID, { id: 'tok', x: 340, y: 64, w: 160, h: 48, role: 'cache', title: 'semantic tokens', sub: 'ASR encoder 内插 VQ', mono: true, titleSize: 12 });
  [txt, llm, tok].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(txt, llm, { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'a' }));
  body.push(arrowHead(160, 88, 1, 0));
  body.push(edge(llm, tok, { nodes, pulse: true, dur: 1.4, delay: 0.25, uid: UID, eid: 'b' }));
  body.push(arrowHead(340, 88, 1, 0));

  // speaker 条件（侧输入）
  const spk = card(UID, { id: 'spk', x: 530, y: 96, w: 150, h: 34, role: 'cache', title: 'speaker embedding', mono: true, titleSize: 10.5 });
  nodes.push(spk); body.push(spk.svg);

  // Row 2：FM → mel → HiFi-GAN → 波形
  const fm = card(UID, { id: 'fm', x: 520, y: 165, w: 160, h: 52, role: 'proj', title: 'conditional FM decoder', sub: '→ mel（OT 路径）', mono: true, titleSize: 11.5 });
  const mel = card(UID, { id: 'mel', x: 340, y: 170, w: 110, h: 42, role: 'data', title: 'mel', mono: true });
  const hfg = card(UID, { id: 'hfg', x: 160, y: 170, w: 130, h: 42, role: 'op', title: 'HiFi-GAN', sub: '§3 部件复用', mono: true });
  const wav = card(UID, { id: 'wav', x: 36, y: 170, w: 90, h: 42, role: 'data', title: 'x̂[n]', sub: '波形', mono: true });
  [fm, mel, hfg, wav].forEach((n) => { nodes.push(n); body.push(n.svg); });

  // tokens→FM 条件边：走 speaker 卡左侧空隙下行、卡底与 FM 顶之间横穿，不穿卡体（P09 68fb84a 先例）
  const tokFmD = 'M 500 88 H 506 Q 512 88 512 94 V 142 Q 512 148 518 148 H 539 Q 545 148 545 154 V 165';
  body.push(`<path class="dia-edge" d="${tokFmD}"/>`);
  body.push(pathPulse(tokFmD, { dur: 1.8, delay: 0.5, r: 3.4 }));
  body.push(arrowHead(545, 165, 0, 1));
  body.push(edge(spk, fm, { nodes, portFrom: spk.bottom, portTo: fm.top, uid: UID, eid: 'spk' }));
  body.push(edge(fm, mel, { nodes, portFrom: fm.left, portTo: mel.right, pulse: true, dur: 1.6, delay: 0.9, uid: UID, eid: 'fm' }));
  body.push(arrowHead(450, 191, -1, 0));
  body.push(edge(mel, hfg, { nodes, portFrom: mel.left, portTo: hfg.right, pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'mh' }));
  body.push(arrowHead(290, 191, -1, 0));
  body.push(edge(hfg, wav, { nodes, portFrom: hfg.left, portTo: wav.right, pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'hw' }));
  body.push(arrowHead(126, 191, -1, 0));

  body.push(gradCard(UID, 'panel', 36, 234, 648, 44, '#cbb98d'));
  body.push(cap(52, 252, 'CosyVoice 2：token 25 Hz ⇒ AR 段每秒 25 步；token 来源：多语 ASR encoder 内的 VQ 瓶颈（supervised semantic tokens）', { size: 10.5 }));
  body.push(cap(52, 270, 'CosyVoice 2：chunk-aware causal FM 一套权重四档 mask，流式/非流式同模型（式 18）', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 292, body, { label: 'CosyVoice 三段式：LLM 出语义 token，FM 以 token 与说话人条件回归 mel，HiFi-GAN 出波形' }).svg();
}

/* ============================================================
 * 10.3 §8（block 3）— F5-TTS infilling：上下文干净段 + 挖空段，filler 文本轴
 * 原文：挖空段 x_t（噪声→数据），损失只算 m=1（式 21）；文本 filler 补齐至 T（式 19）；
 * x_t = (1−t)x₀ + tε，u_t = ε − x₀（式 20）
 * ============================================================ */
function f5Infilling() {
  const UID = 'p10h';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 24, 'infilling：mask 位置即任务指定符 —— TTS / 编辑 / 去噪同一模型；对齐被写进输入（filler，式 19）', { size: 12, color: 'var(--ink-soft)' }));

  // mel 帧轴
  body.push(cap(36, 64, 'mel 帧轴 t = 1..T', { mono: true, size: 10 }));
  body.push(cap(80, 78, '上下文段：干净 x₀（条件输入）', { size: 10, anchor: 'start' }));
  body.push(cap(330, 78, '挖空段：x_t（噪声 → 数据，m = 1 处计损失）', { size: 10, anchor: 'start', color: 'var(--seal-deep)' }));
  const ctxChips = [], mskChips = [];
  for (let i = 0; i < 4; i++) {
    const c = card(UID, { id: `x0_${i}`, x: 80 + i * 58, y: 88, w: 52, h: 40, role: 'data', title: 'x₀', mono: true, titleSize: 12 });
    const m = card(UID, { id: `xt_${i}`, x: 330 + i * 58, y: 88, w: 52, h: 40, role: 'attn', title: 'x_t', mono: true, titleSize: 12 });
    nodes.push(c, m); ctxChips.push(c); mskChips.push(m);
    body.push(c.svg, m.svg);
  }
  body.push(`<line x1="310" y1="60" x2="310" y2="136" stroke="var(--rule)" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(edge(ctxChips[3], mskChips[0], { nodes, dash: true, pulse: true, dur: 1.8, uid: UID, eid: 'ctx' }));
  body.push(cap(310, 152, '双向上下文作条件流入', { size: 9.5, anchor: 'middle' }));

  // 文本轴：filler 补齐至 T —— 与 mel 轴同为 8 格、逐列对齐（式 19）；目标 4 字符恰落 4 个挖空格
  body.push(cap(36, 190, '文本轴：参考 chars + 目标 chars，filler 补齐至 T、与 mel 轴逐位对齐（式 19）', { mono: true, size: 10 }));
  const CHARS = ['r', 'e', 'f', '─', '目', '标', '文', '本'];
  const CHX = [80, 138, 196, 254, 330, 388, 446, 504];
  CHARS.forEach((c, i) => {
    const filler = c === '─';
    const n = card(UID, { id: `ch${i}`, x: CHX[i], y: 204, w: 52, h: 30, role: filler ? 'plain' : 'data', title: c, mono: filler, titleSize: 11.5 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(`<line x1="310" y1="198" x2="310" y2="240" stroke="var(--rule)" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(edge([490, 204], [490, 128], { nodes, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 'cond' }));
  body.push(arrowHead(490, 128, 0, -1));
  body.push(cap(504, 172, '条件 c（ConvNeXt V2 精炼）', { size: 9.5, anchor: 'start' }));

  // 底部
  body.push(gradCard(UID, 'panel', 36, 246, 648, 44, '#cbb98d'));
  body.push(cap(52, 264, '训练 = 随机挖一段学回填；zero-shot 推理 = 目标整句挖掉（条件：参考音频 + 参考/目标文本）', { size: 10.5 }));
  body.push(cap(52, 282, 'x_t = (1−t)·x₀ + t·ε，u_t = ε − x₀（式 20）；L = ‖(v_θ(x_t^(m), t, c) − u_t) ⊙ m‖²（式 21）', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 302, body, { label: 'F5-TTS infilling：上下文段给干净 x0 作条件，挖空段从噪声回归数据，损失只计挖空段' }).svg();
}

/* ============================================================
 * 10.4 §4.1（block 0）— 12.5 Hz 栅格上的三流并行
 * 原文：用户流 aᵘ 为观测（Mimi 实时供给）；模型文本 w（depth 0）与模型音频 aᵐ（depth 1..8）
 * 为生成目标；c_s = Temporal(x_{<s}) 只含 ≤ s−1 帧全流 token，同帧用户码本不进本帧生成
 * ============================================================ */
function moshiStreams() {
  const UID = 'p10i';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 22, '80 ms 栅格（12.5 Hz）上三条流并行；同帧三流互为「同时」—— 模型帧 s 最早反映用户 ≤ s−1 帧', { size: 12, color: 'var(--ink-soft)' }));

  const CX = [180, 320, 460, 600]; // 帧 s-2, s-1, s, s+1
  const FL = ['s−2', 's−1', 's', 's+1'];
  CX.forEach((x, i) => {
    body.push(cap(x, 44, FL[i], { mono: true, size: 10, anchor: 'middle' }));
    body.push(`<line x1="${x}" y1="54" x2="${x}" y2="262" stroke="var(--rule-soft)" stroke-width="1" stroke-dasharray="2 5"/>`);
  });

  // 泳道标签
  body.push(cap(142, 90, '用户流 aᵘ', { size: 10, anchor: 'end' }));
  body.push(cap(142, 104, '（观测 · Mimi 实时供给）', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(142, 165, '模型文本 w', { size: 10, anchor: 'end' }));
  body.push(cap(142, 179, '（Inner Monologue · depth 0）', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(142, 240, '模型音频 aᵐ', { size: 10, anchor: 'end' }));
  body.push(cap(142, 254, '（8 码本 · depth 1..8）', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  // 用户流：观测点 + 实时供给线
  body.push('<line class="dia-edge strong" x1="180" y1="92" x2="648" y2="92"/>');
  body.push('<polygon points="656,92 646,88 646,96" fill="var(--ink-soft)"/>');
  CX.forEach((x, i) => {
    body.push(`<circle class="sig-step" style="--i:${i * 0.4}" cx="${x}" cy="92" r="5" fill="var(--ink)"/>`);
  });
  body.push(pathPulse('M 180 92 H 648', { dur: 4.2, r: 3.4 }));

  // 模型流：w / aᵐ 在 s−1、s 两帧已生成，s+1 尚未
  const wChips = [], amChips = [];
  [['s−1', 320], ['s', 460]].forEach(([t, x], i) => {
    const w = card(UID, { id: `w${i}`, x: x - 32, y: 150, w: 64, h: 34, role: 'proj', title: `w_{${t}}`, mono: true, titleSize: 11 });
    const a = card(UID, { id: `a${i}`, x: x - 32, y: 224, w: 64, h: 36, role: 'attn', title: '8 码本', mono: true, titleSize: 10.5 });
    nodes.push(w, a); wChips.push(w); amChips.push(a);
    body.push(w.svg, a.svg);
  });
  [600].forEach((x) => {
    body.push(`<rect x="${x - 32}" y="150" width="64" height="34" rx="10" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>`);
    body.push(`<rect x="${x - 32}" y="224" width="64" height="36" rx="10" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>`);
  });

  // 上下文瓶颈 c：c_{s-1} → c_s 沿轨推进；c_s 供给本帧生成
  [320, 460].forEach((x, i) => {
    body.push(`<circle cx="${x}" cy="124" r="8" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2"/>`);
    body.push(cap(i === 0 ? 306 : 474, 112, i === 0 ? 'c_{s−1}' : 'c_s', { mono: true, size: 9.5, anchor: i === 0 ? 'end' : 'start', color: 'var(--seal-deep)' }));
  });
  body.push('<line class="dia-edge strong" x1="328" y1="124" x2="452" y2="124"/>');
  body.push(arrowHead(452, 124, 1, 0));
  body.push(pathPulse('M 328 124 H 452', { dur: 2.0, delay: 0.4, r: 3.4 }));
  // c → 本帧 w（直下）与 aᵐ（绕过 w 卡）
  [320, 460].forEach((x, i) => {
    body.push(`<path class="dia-edge" d="M ${x} 132 V 150"/>`);
    body.push(arrowHead(x, 150, 0, 1));
    const around = `M ${x + 9} 130 C ${x + 38} 148, ${x + 42} 196, ${x + 18} 222`;
    body.push(`<path class="dia-edge" d="${around}"/>`);
    body.push(arrowHead(x + 18, 222, -0.4, 1));
    body.push(pathPulse(`M ${x} 132 V 150`, { dur: 1.2, delay: 0.8 + i * 0.5, r: 3.2 }));
    body.push(pathPulse(around, { dur: 1.6, delay: 1.1 + i * 0.5, r: 3.2 }));
  });
  // 历史全流 → c_s（含 ≤ s−1 帧用户码）
  body.push('<path class="dia-edge dash" d="M 326 96 C 370 108, 412 112, 451 121"/>');

  // 底部注记
  body.push(callout(36, 278, 648, '同帧用户码本不进本帧生成 —— 一帧反应滞后正是 §6.2「2 帧 = 160 ms」的结构来源', { size: 10.5 }));
  body.push(cap(36, 318, '● = 输入观测；↓ = 该帧生成；c_s = Temporal(x_{<s})：只含 ≤ s−1 帧的全流 token', { size: 10.5, color: 'var(--ink-faint)' }));

  return scene(720, 330, body, { label: 'Moshi 三流并行：用户流观测、模型文本与音频在 80ms 栅格上逐帧生成' }).svg();
}

/* ============================================================
 * 10.4 §4.3（block 1）— RQ-Transformer 一帧的生成流
 * 原文：c_s → Depth step 0（文本头）→ … → step 8（码本 8 头），e(·) 逐级回注（式 6）；
 * 帧末 v_s = Σ 全流 embedding（含本帧用户码），h_s = Temporal(v_{≤s})，c_{s+1} = W_o h_s（式 5）
 * ============================================================ */
function rqFrame() {
  const UID = 'p10j';
  const body = [p10Defs(UID)];
  const nodes = [];

  body.push(cap(36, 22, 'c_s 由上一帧末备好（式 5）；帧内 9 步 = 链式法则对固定深度序的逐字展开，无近似（式 6）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：c_s
  const cs = card(UID, { id: 'cs', x: 36, y: 64, w: 96, h: 44, role: 'op', title: 'c_s', sub: '帧 s 上下文', mono: true });
  nodes.push(cs); body.push(cs.svg);

  // 中：Depth 链
  body.push(zone({ x: 180, y: 40, w: 290, h: 232, label: 'Depth Transformer（小：6 层 · d = 1024）' }));
  const s0 = card(UID, { id: 's0', x: 206, y: 66, w: 238, h: 36, role: 'proj', title: 'step 0：P(w_s | c_s) — 文本头', mono: true, titleSize: 10.5 });
  const s1 = card(UID, { id: 's1', x: 206, y: 118, w: 238, h: 36, role: 'proj', title: 'step 1：P(aᵐ_{s,1} | c_s, w_s) — 码本 1', mono: true, titleSize: 10 });
  const s8 = card(UID, { id: 's8', x: 206, y: 206, w: 238, h: 36, role: 'proj', title: 'step 8：P(aᵐ_{s,8} | c_s, w_s, aᵐ_{s,<8})', mono: true, titleSize: 9.5 });
  [s0, s1, s8].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(cap(368, 186, '⋮ 逐级自回归', { size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(cs, s0, { nodes, portFrom: cs.right, portTo: s0.left, pulse: true, dur: 1.6, uid: UID, eid: 'c0' }));
  body.push(arrowHead(206, 84, 1, 0));
  body.push(edge(s0, s1, { nodes, portFrom: s0.bottom, portTo: s1.top, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'd1' }));
  body.push(arrowHead(325, 118, 0, 1));
  body.push(cap(336, 112, 'e(w_s)', { mono: true, size: 9 }));
  body.push(edge(s1, s8, { nodes, portFrom: s1.bottom, portTo: s8.top, dash: true, uid: UID, eid: 'd2' }));
  body.push(arrowHead(325, 206, 0, 1));
  body.push(cap(336, 168, 'e(aᵐ_{s,1}) ↘', { mono: true, size: 9 }));

  // 右：帧末闭环
  body.push(zone({ x: 510, y: 40, w: 190, h: 250, label: '帧末（式 5）' }));
  const all = card(UID, { id: 'all', x: 524, y: 66, w: 166, h: 40, role: 'data', title: 'aᵘ_s · w_s · aᵐ_s', sub: '本帧全流 token', mono: true, titleSize: 10.5 });
  const sum = card(UID, { id: 'sum', x: 524, y: 124, w: 166, h: 40, role: 'attn', title: 'v_s = Σ 全流 embedding', mono: true, titleSize: 10.5 });
  const tmp = card(UID, { id: 'tmp', x: 524, y: 184, w: 166, h: 44, role: 'attn', title: 'h_s = Temporal(v_{≤s})', sub: '帧级因果 Transformer', mono: true, titleSize: 10.5 });
  const cn = card(UID, { id: 'cn', x: 524, y: 246, w: 166, h: 36, role: 'cache', title: 'c_{s+1} = W_o h_s', mono: true, titleSize: 10.5 });
  [all, sum, tmp, cn].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(all, sum, { nodes, portFrom: all.bottom, portTo: sum.top, uid: UID, eid: 'as' }));
  body.push(arrowHead(607, 124, 0, 1));
  body.push(edge(sum, tmp, { nodes, portFrom: sum.bottom, portTo: tmp.top, pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'st' }));
  body.push(arrowHead(607, 184, 0, 1));
  body.push(edge(tmp, cn, { nodes, portFrom: tmp.bottom, portTo: cn.top, pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'tc' }));
  body.push(arrowHead(607, 246, 0, 1));
  body.push('<line class="dia-edge strong" x1="607" y1="282" x2="607" y2="304"/>');
  body.push('<polygon points="607,310 602,300 612,300" fill="var(--ink-soft)"/>');
  body.push(cap(626, 306, '→ 帧 s+1', { size: 9.5, anchor: 'start' }));
  // 本帧生成物回写帧末求和
  body.push(edge(s8, sum, { nodes, portFrom: s8.right, portTo: sum.left, pulse: true, dur: 2.0, delay: 0.9, uid: UID, eid: 'fb' }));
  body.push(arrowHead(524, 144, 1, 0));
  body.push(cap(478, 178, 'w_s, aᵐ 回写 →', { size: 9, anchor: 'end' }));

  // 底部成本面板
  body.push(gradCard(UID, 'panel', 36, 322, 648, 44, '#cbb98d'));
  body.push(cap(52, 340, '每帧成本：Temporal 1 步 + Depth 9 步 ≪ 展平基线 17 token 步；随 S 增长项的 Q² = 289 倍乘子降回 1 倍', { size: 10.5 }));
  body.push(cap(52, 358, 'KV cache：Temporal 每帧 +1 条；Depth cache 帧内 ≤ 9 条、帧末作废（10 分钟对话的 cache 读取量少 17×）', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 378, body, { label: 'RQ-Transformer 一帧：c_s 经 9 步深度自回归出文本与 8 码本，帧末求和回 Temporal 产 c_{s+1}' }).svg();
}

/* ============================================================
 * 10.1 §1（afterHeading）— 采样率三档 + PCM vs codec 压缩量级
 * 原文：f_max = f_s/2（式 1）；16k/24k/44.1k 三档；24k×16bit = 384 kbps；
 * SoundStream 6 kbps = 64×；16k PCM 256 kbps，X-codec2 0.8 kbps = 320×
 * ============================================================ */
function samplingTiers() {
  const UID = 'p10k';
  const body = [p10Defs(UID)];
  body.push(cap(36, 26, '采样率就是带宽预算：f_max = f_s / 2（式 1）—— 三档各管一类信号', { size: 12, color: 'var(--ink-soft)' }));

  const tiers = [
    [36, '16 kHz', '上限 8 kHz · 语音识别', '语音信息集中在低频，8 kHz 已富余'],
    [256, '24 kHz', '上限 12 kHz · 合成与 codec 主流', 'neural codec 的标准输入档'],
    [476, '44.1 kHz', '上限 22.05 kHz · 音乐', '高频泛音才需要这档带宽'],
  ];
  tiers.forEach(([x, name, use, note]) => {
    body.push(gradCard(UID, 'data', x, 48, 208, 78, '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + 16}" y="76" font-size="16">${name}</text>`);
    body.push(cap(x + 16, 96, use, { size: 10, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 114, note, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // 压缩量级对照（条长 ∝ 码率，1.1 px/kbps，两行各对同采样率 PCM）
  body.push(gradCard(UID, 'panel', 36, 146, 648, 150, '#cbb98d'));
  body.push(cap(52, 168, '压缩的量级参照：PCM 码率 = 采样率 × 位宽（16 bit 单声道）', { size: 10.5, color: 'var(--ink-soft)' }));
  const rows = [
    [186, '24 kHz PCM', 384 * 1.1, '384 kbps', 'ink', false],
    [210, 'SoundStream', 6 * 1.1, '6 kbps（64× 压缩）', 'seal', true],
    [240, '16 kHz PCM', 256 * 1.1, '256 kbps', 'ink', false],
    [264, 'X-codec2', 2, '0.8 kbps（320× 压缩）', 'seal', true],
  ];
  rows.forEach(([y, lab, w, val, tone, hot], i) => {
    body.push(cap(52, y + 11, lab, { mono: true, size: 9.5, anchor: 'start' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="170" y="${y}" width="${Math.max(2, w).toFixed(1)}" height="14" rx="3" fill="${tone === 'seal' ? 'var(--seal)' : 'var(--ink)'}" opacity="${hot ? 1 : 0.8}"/>`);
    body.push(cap(170 + Math.max(2, w) + 8, y + 11, val, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(52, 288, '条长 ∝ 码率（1.1 px/kbps）；X-codec2 条不足 1 px，按最小 2 px 画、数值标在旁边', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 306, 648, '选 f_s 就是选带宽预算：采样率乘进每秒样本数，再乘进后续每个环节的算力与码率', { size: 10 }));
  return scene(720, 344, body, { label: '采样率三档 16k/24k/44.1k 与 Nyquist 上限；PCM 384/256 kbps 对照 SoundStream 6 kbps 与 X-codec2 0.8 kbps 的压缩条' }).svg();
}

/* ============================================================
 * 10.1 §3.1（afterHeading）— HuBERT 自举循环：k-means 教师 + masked prediction
 * 原文：第 b 轮三步（聚类 → mask → 预测，式 6）；100 簇起步、两轮迭代；与 MLM 同构
 * ============================================================ */
function hubertLoop() {
  const UID = 'p10l';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'HuBERT 自举循环：聚类给标签，掩码预测练表征，表征变干净再聚类 —— 共两轮', { size: 12, color: 'var(--ink-soft)' }));

  const a = card(UID, { id: 'a', x: 60, y: 64, w: 140, h: 50, role: 'data', title: '当前表征', titleSize: 13 });
  const b = card(UID, { id: 'b', x: 280, y: 64, w: 150, h: 50, role: 'op', title: 'k-means 聚类', sub: '第 b 轮教师', titleSize: 12.5 });
  const c = card(UID, { id: 'c', x: 510, y: 64, w: 150, h: 50, role: 'cache', title: '簇标签 z^(b)', sub: '逐帧离散', mono: true, titleSize: 12.5 });
  const d = card(UID, { id: 'd', x: 430, y: 190, w: 230, h: 56, role: 'proj', title: 'mask 部分帧 → 预测标签（式 6）', titleSize: 10.5 });
  const e = card(UID, { id: 'e', x: 110, y: 190, w: 190, h: 56, role: 'attn', title: '更干净的隐层表征', titleSize: 12.5 });
  [a, b, c, d, e].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(edge(a, b, { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'ab' }));
  body.push(arrowHead(280, 89, 1, 0));
  body.push(edge(b, c, { nodes, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'bc' }));
  body.push(arrowHead(510, 89, 1, 0));
  body.push(edge(c, d, { nodes, portFrom: c.bottom, portTo: d.top, pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 'cd' }));
  body.push(arrowHead(545, 190, 0, 1));
  body.push(edge(d, e, { nodes, portFrom: d.left, portTo: e.right, pulse: true, dur: 1.6, delay: 0.9, uid: UID, eid: 'de' }));
  body.push(arrowHead(300, 218, -1, 0));
  body.push(edge(e, a, { nodes, portFrom: e.top, portTo: a.bottom, pulse: true, dur: 1.6, delay: 1.2, uid: UID, eid: 'ea' }));
  body.push(arrowHead(130, 114, 0, -1));
  body.push(cap(360, 152, '第 b 轮 → 第 b+1 轮：标签越来越好', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 262, 648, 44, '#cbb98d'));
  body.push(cap(52, 280, '起步教师：100 簇 k-means；与 MLM（3.1 式 (4)）同构 —— 词表换成簇表，掩码预测照搬', { size: 10.5 }));
  body.push(cap(52, 298, 'semantic token 共性：抓内容、弃细节，不配 decoder、不能解码回波形', { size: 10, color: 'var(--ink-faint)' }));
  return scene(720, 320, body, { label: 'HuBERT 迭代闭环：表征经 k-means 得簇标签，mask 预测训练出更干净表征，再进入下一轮聚类' }).svg();
}

/* ============================================================
 * 10.1 §6.1（afterHeading）— 六家 codec 对照：token rate 条 + bitrate
 * 原文：§6.1 表六行；token rate = fps × n_q；b = n_q log₂K fps（式 7）；
 * Mimi 100 vs SoundStream 600 tok/s = 6 倍成本差
 * ============================================================ */
function codecSix() {
  const UID = 'p10m';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, '六家 codec 落在同一张网格：b = n_q · log₂K · fps（式 7）；token rate = fps × n_q 定 LM 侧成本', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 40, 648, 292, '#cbb98d'));
  body.push(cap(52, 58, 'codec', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(170, 58, 'fps × n_q → token rate（条长 ∝ tok/s，0.22 px）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(668, 58, 'bitrate', { mono: true, size: 9.5, anchor: 'end', color: 'var(--ink-faint)' }));

  const rows = [
    ['SoundStream', '75 × 8 = 600', 600, '6 kbps（3–18 可变）', false],
    ['EnCodec', '75 × 8 = 600', 600, '1.5–24 kbps', false],
    ['DAC', '86 × 9 = 774', 774, '7.75 kbps', false],
    ['Mimi', '12.5 × 8 = 100', 100, '1.1 kbps', true],
    ['WavTokenizer', '75 × 1 = 75', 75, '0.9（0.48）kbps', true],
    ['X-codec2', '50 × 1 = 50', 50, '0.8 kbps', true],
  ];
  rows.forEach(([name, formula, rate, br, hot], i) => {
    const y = 68 + i * 44;
    if (i > 0) body.push(`<line x1="52" y1="${y - 6}" x2="668" y2="${y - 6}" stroke="var(--rule-soft)" stroke-width="0.8"/>`);
    body.push(cap(52, y + 18, name, { size: 11, weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink)' }));
    body.push(cap(170, y + 18, formula, { mono: true, size: 9.5 }));
    const w = Math.max(2, rate * 0.22);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.18).toFixed(2)}" x="330" y="${y + 6}" width="${w.toFixed(1)}" height="14" rx="3" fill="${hot ? 'var(--seal)' : 'var(--ink)'}" opacity="${hot ? 1 : 0.75}"/>`);
    body.push(cap(330 + w + 8, y + 18, `${rate} tok/s`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(668, y + 18, br, { mono: true, size: 9.5, anchor: 'end' }));
  });

  body.push(callout(36, 344, 648, 'Mimi 之后「codec 为 LM 服务」成为显式目标：低 token rate 优先于保真冗余；100 vs 600 tok/s = 6 倍成本差', { size: 10 }));
  body.push(cap(36, 388, 'EnCodec 条按 8 码本档画；码本数 2–32 可变，token rate 相应 150–2400 tok/s；WavTokenizer 另有 40 fps 档', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 400, body, { label: '六家 neural codec 对照行：fps 乘 n_q 得 token rate 比例条，右侧 bitrate；Mimi/WavTokenizer/X-codec2 低 token rate 朱砂强调' }).svg();
}

/* ============================================================
 * 10.2 §1（afterHeading）— 长度不匹配与三条路线
 * 原文：100 fps vs ~10 fps；对齐是缺失中间变量；九成帧三种去处；CTC/RNN-T/AED
 * ============================================================ */
function asrMismatch() {
  const UID = 'p10n';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'ASR 的第一约束：1 秒 ≈ 100 声学帧 → 约 10 个标签，帧到标签的对齐事先未知', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 60, '声学帧（100 fps，示意画 30 格）', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let i = 0; i < 30; i++) {
    body.push(`<rect class="sig-cell" style="--i:${(i * 0.05).toFixed(2)}" x="${36 + i * 11}" y="70" width="8" height="26" rx="2" fill="var(--ink)" opacity="0.75"/>`);
  }
  body.push(cap(415, 157, '文本标签（~10 fps）', { size: 9.5, anchor: 'end', color: 'var(--ink-faint)' }));
  for (let i = 0; i < 10; i++) {
    body.push(gradCard(UID, 'data', 36 + i * 28, 140, 24, 26, '#cbb98d', 6));
    body.push(cap(48 + i * 28, 157, `y${i + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  // 未知对齐：多对一单调映射（虚线示意）
  body.push(`<path class="dia-edge dash" d="M 60 96 C 58 112, 50 126, 48 140"/>`);
  body.push(`<path class="dia-edge dash" d="M 150 96 C 140 112, 112 126, 104 140"/>`);
  body.push(`<path class="dia-edge dash" d="M 280 96 C 260 112, 208 126, 188 140"/>`);
  body.push(cap(36, 182, '对齐 = 缺失的中间变量（多对一、单调）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 420, 60, 264, 110, '#cbb98d'));
  body.push(cap(436, 84, 'T/U ≈ 10：九成帧没有对应标签', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(436, 106, '三种去处：', { size: 9.5 }));
  body.push(cap(436, 124, 'blank 吸收（CTC/RNN-T）', { size: 9.5 }));
  body.push(cap(436, 142, 'attention 聚合（AED）', { size: 9.5 }));
  body.push(cap(436, 160, 'projector 下采样（LLM-based）', { size: 9.5 }));

  const routes = [
    [36, 'CTC（§2）', '显式路径集合，精确求和', 'blank 吸收多余帧 · 天然流式'],
    [256, 'RNN-T（§4）', '二维格点 + 输出依赖', '一帧可发多标签 · 天然流式'],
    [476, 'AED（§6）', 'cross-attention 软对齐', '自回归 decoder · 需 chunk 改造'],
  ];
  routes.forEach(([x, t, s1, s2]) => {
    body.push(gradCard(UID, 'proj', x, 200, 208, 84, '#aebcd2'));
    body.push(cap(x + 16, 224, t, { size: 12, weight: '650' }));
    body.push(cap(x + 16, 246, s1, { size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 266, s2, { size: 9, color: 'var(--ink-faint)' }));
  });
  return scene(720, 310, body, { label: 'ASR 长度不匹配：100 帧对 10 标签、对齐未知；九成无标签帧的三种去处与 CTC/RNN-T/AED 三路线' }).svg();
}

/* ============================================================
 * 10.2 §3（afterHeading）— CTC + attention hybrid：一份编码器两份监督
 * 原文：式 (16) L = λL_CTC + (1−λ)L_att；CTC 补对齐先验、attention 补输出依赖；joint decoding
 * ============================================================ */
function hybridHeads() {
  const UID = 'p10o';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, '一份 encoder、两份监督：CTC 补对齐先验，attention 补输出依赖（ESPnet 配方）', { size: 12, color: 'var(--ink-soft)' }));

  const enc = card(UID, { id: 'enc', x: 60, y: 80, w: 160, h: 64, role: 'op', title: 'shared encoder', sub: '双向 / 因果皆可', titleSize: 12.5 });
  const ctc = card(UID, { id: 'ctc', x: 320, y: 56, w: 190, h: 52, role: 'proj', title: 'CTC 头', sub: '单调对齐监督（式 6）', titleSize: 13 });
  const att = card(UID, { id: 'att', x: 320, y: 140, w: 190, h: 52, role: 'attn', title: 'attention decoder', sub: '输出依赖 + 语言先验', titleSize: 12 });
  [enc, ctc, att].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(enc, ctc, { nodes, pulse: true, dur: 1.6, uid: UID, eid: 'ec' }));
  body.push(arrowHead(320, 82, 1, 0));
  body.push(edge(enc, att, { nodes, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 'ea' }));
  body.push(arrowHead(320, 166, 1, 0));

  body.push(gradCard(UID, 'panel', 540, 56, 144, 136, '#cbb98d'));
  body.push(cap(556, 80, 'L = λ·L_CTC', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(cap(556, 96, '  + (1−λ)·L_att', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(cap(556, 114, '（式 16）', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 138, 'λ=1 纯 CTC', { size: 9.5 }));
  body.push(cap(556, 156, 'λ=0 纯 attention', { size: 9.5 }));
  body.push(cap(556, 180, '解码：λ 加权联合打分', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 224, 648, '纯 AED 无单调约束，长输入/噪声下会跳读、复读、漏读；CTC 把 encoder 表征约束在单调坐标系里', { size: 10 }));
  body.push(cap(36, 272, '流式场景里 CTC 分支还兼职触发与端点检测（§7）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 290, body, { label: 'hybrid：同一 encoder 并挂 CTC 头与 attention decoder，损失按 λ 加权，解码联合打分' }).svg();
}

/* ============================================================
 * 10.2 §6.1（afterHeading）— Whisper 30 秒定长窗：3000 帧 → 1500 位置
 * 原文：式 (20)；large-v3 d_model 1280 / decoder 32 层 20 头；
 * 收益 batch 形状恒定；代价 (30−L)/30 填充浪费（12 秒例 → 60%）+ 长音频切缝
 * ============================================================ */
function whisperWindow() {
  const UID = 'p10p';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'Whisper 的 30 秒定长窗：形状恒定换工程简单，代价是填充与切缝', { size: 12, color: 'var(--ink-soft)' }));

  // 窗条：12 秒语音 + 18 秒填充（616 px = 30 s，20.53 px/s）
  body.push(gradCard(UID, 'panel', 36, 50, 648, 54, '#cbb98d'));
  body.push(`<rect x="52" y="62" width="246" height="30" rx="6" fill="url(#${UID}-data)" stroke="#cbb98d" stroke-width="1"/>`);
  body.push(`<rect x="298" y="62" width="370" height="30" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(cap(175, 81, '12 秒语音', { size: 10, anchor: 'middle', color: 'var(--ink)' }));
  body.push(cap(483, 81, '18 秒零填充', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 122, '0', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(298, 122, '12 s', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(668, 122, '30 s', { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  // 式 (20) 链
  const f = card(UID, { id: 'f', x: 36, y: 140, w: 130, h: 40, role: 'data', title: '3000 mel 帧', mono: true, titleSize: 11.5 });
  const p = card(UID, { id: 'p', x: 300, y: 140, w: 160, h: 40, role: 'cache', title: '1500 encoder 位置', mono: true, titleSize: 11.5 });
  [f, p].forEach((n) => body.push(n.svg));
  body.push(edge(f, p, { nodes: [f, p], pulse: true, dur: 1.6, uid: UID, eid: 'fp' }));
  body.push(arrowHead(300, 160, 1, 0));
  body.push(cap(233, 146, 'conv stem', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(233, 156, 'stride 2', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(233, 190, '（式 20）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 490, 132, 194, 56, '#cbb98d'));
  body.push(cap(506, 152, 'large-v3：d_model 1280', { mono: true, size: 9.5 }));
  body.push(cap(506, 170, 'decoder 32 层 · 20 头', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'plain', 36, 200, 316, 72, '#c6c0af'));
  body.push(cap(52, 222, '收益：batch 形状恒定', { size: 11, weight: '650' }));
  body.push(cap(52, 242, '3000 进、1500 出，padding/packing 归零', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 260, '68 万小时弱监督数据任意乱序成批', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'attn', 368, 200, 316, 72, '#cf9d92'));
  body.push(cap(384, 222, '代价：填充与切缝', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 242, '短音频：12 秒例 → 60% 计算打在填充上', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 260, '长音频：按段切缝，重复与漏字', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 290, body, { label: 'Whisper 30 秒窗：12 秒语音加 18 秒填充，3000 mel 帧经 stride 2 到 1500 位置；收益与代价双卡' }).svg();
}

/* ============================================================
 * 10.2 §7（afterHeading）— chunk attention 可见性与延迟区间
 * 原文：式 (22) j ≤ ceil(t/C)C + L；逐帧延迟 [L, L+C]×10 ms；
 * 练习 2(c) 例 C=16、L=8 → 80–240 ms；Whisper 30 秒窗与流式不兼容
 * ============================================================ */
function chunkStream() {
  const UID = 'p10q';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'chunk attention：query 只看本块 + lookahead —— 逐帧延迟落在 [L, L+C]×10 ms', { size: 12, color: 'var(--ink-soft)' }));

  // 左：mask 矩阵（例 C=4、L=2，8×8）
  body.push(gradCard(UID, 'panel', 36, 44, 300, 240, '#cbb98d'));
  body.push(cap(52, 64, '例：C=4、L=2（墨格 = 可见，式 22）', { size: 9.5, color: 'var(--ink-faint)' }));
  const cell = 22, gap = 3, x0 = 64, y0 = 78;
  for (let j = 0; j < 8; j++) body.push(cap(x0 + j * (cell + gap) + cell / 2, y0 - 4, `j${j + 1}`, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  for (let t = 0; t < 8; t++) {
    body.push(cap(x0 - 8, y0 + t * (cell + gap) + cell / 2 + 3, `t${t + 1}`, { mono: true, size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
    const lim = Math.ceil((t + 1) / 4) * 4 + 2;
    for (let j = 0; j < 8; j++) {
      const on = j + 1 <= lim;
      body.push(`<rect class="${on ? 'sig-cell' : ''}" style="--i:${(t * 0.12 + j * 0.03).toFixed(2)}" x="${x0 + j * (cell + gap)}" y="${y0 + t * (cell + gap)}" width="${cell}" height="${cell}" rx="3" fill="${on ? 'var(--ink)' : 'none'}" stroke="${on ? 'none' : 'var(--rule)'}" stroke-dasharray="${on ? '' : '2 3'}" opacity="${on ? 0.85 : 1}"/>`);
    }
  }

  // 右：延迟区间（例 C=16、L=8，0.8 px/ms）
  body.push(gradCard(UID, 'panel', 360, 44, 324, 240, '#cbb98d'));
  body.push(cap(376, 64, '延迟区间（例：C=16、L=8，hop 10 ms）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(376, 92, '块尾帧（下界）：L×10 ms', { size: 10 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="376" y="100" width="64" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(448, 112, '80 ms', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(376, 140, '块首帧（上界）：(L+C)×10 ms', { size: 10 }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="376" y="148" width="192" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(576, 160, '240 ms', { mono: true, size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(376, 196, '逐帧延迟在 80–240 ms 之间；', { size: 9.5 }));
  body.push(cap(376, 214, 'L 每加一帧换 10 ms 延迟，精度-延迟在直线上选点', { size: 9.5 }));
  body.push(cap(376, 240, '条长 0.8 px/ms（教学估算）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(376, 262, 'CTC/RNN-T 天然流式：encoder 因果化即可', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 296, 648, 'Whisper 的 30 秒窗本身就是 30 秒右上下文，与流式不兼容 → 回 CTC/RNN-T 主干，或用 hybrid', { size: 10 }));
  return scene(720, 340, body, { label: 'chunk attention 可见性矩阵（C=4、L=2 例）与逐帧延迟上下界条（C=16、L=8 例 80–240 ms）' }).svg();
}

/* ============================================================
 * 10.2 §9（afterHeading）— LLM-based ASR 组件链与 8.1 同构
 * 原文：encoder → projector（宽度 + k 帧拼 1）→ LLM；式 (23)；
 * 收益最强文本先验；代价自回归延迟 + 对齐隐式（ForcedAligner）
 * ============================================================ */
function llmAsr() {
  const UID = 'p10r';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'LLM-based ASR：audio encoder → projector → LLM，与 8.1 视觉链逐槽同构', { size: 12, color: 'var(--ink-soft)' }));

  const enc = card(UID, { id: 'enc', x: 36, y: 60, w: 170, h: 64, role: 'op', title: 'audio encoder', sub: '帧级特征 f(x) ∈ R^{T′×d_a}', titleSize: 12.5, subSize: 8.5 });
  const proj = card(UID, { id: 'proj', x: 250, y: 60, w: 190, h: 64, role: 'proj', title: 'projector', sub: 'd_a → d_llm · k 帧拼 1 软 token', titleSize: 12.5, subSize: 8.5 });
  const llm = card(UID, { id: 'llm', x: 484, y: 60, w: 200, h: 64, role: 'attn', title: 'LLM', sub: '条件文本生成（式 23）', titleSize: 13 });
  [enc, proj, llm].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(enc, proj, { nodes, pulse: true, dur: 1.6, uid: UID, eid: 'ep' }));
  body.push(arrowHead(250, 92, 1, 0));
  body.push(edge(proj, llm, { nodes, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 'pl' }));
  body.push(arrowHead(484, 92, 1, 0));
  body.push(cap(360, 146, 'v ∈ R^{M×d_llm}（M ≤ T′）拼进 LLM 输入嵌入，与文本 prompt 混排', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(36, 170, '8.1 对照：vision encoder → connector → LLM（8.1 式 (2)）—— connector 学空间对齐，不补内容', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'plain', 36, 186, 316, 76, '#c6c0af'));
  body.push(cap(52, 208, '收益：最强输出先验内置', { size: 11, weight: '650' }));
  body.push(cap(52, 228, '标点、断句、领域术语、语码转换', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 246, 'CTC 要外挂 shallow fusion 的，这里是默认值', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'attn', 368, 186, 316, 76, '#cf9d92'));
  body.push(cap(384, 208, '代价：延迟税 + 隐式对齐', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 228, '自回归解码把延迟加回来；对齐不免费给出', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 246, 'Qwen3-ForcedAligner 独立产品即是证据', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 280, body, { label: 'LLM-based ASR 三级组件链与 8.1 视觉链同构；收益为内置文本先验，代价为自回归延迟与隐式对齐' }).svg();
}

/* ============================================================
 * 10.3 §1（afterHeading）— 一对多映射与 z 的三种安置
 * 原文：P(x|y) T≫U（式 1）；潜变量 z 吸收说话方式（式 2）；级联/LM/FM 三路线
 * ============================================================ */
function ttsLatent() {
  const UID = 'p10s';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'TTS 是一对多：同一文本无数种合法读法 —— 说话方式 z 必须有人安置（式 2）', { size: 12, color: 'var(--ink-soft)' }));

  const y = card(UID, { id: 'y', x: 36, y: 100, w: 110, h: 50, role: 'data', title: '文本 y', sub: '约 10 fps', titleSize: 13 });
  nodes.push(y); body.push(y.svg);
  const reads = [
    [50, '读法 1：快 · 平调'],
    [100, '读法 2：慢 · 升调'],
    [150, '读法 3：重音 · 停顿'],
  ];
  reads.forEach(([ry, t], i) => {
    const n = card(UID, { id: `r${i}`, x: 220, y: ry, w: 180, h: 40, role: 'cache', title: t, sub: 'mel 100 fps · 长度/韵律各不同', titleSize: 10.5, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    body.push(edge(y, n, { nodes, pulse: true, dur: 1.6, delay: i * 0.3, uid: UID, eid: `yr${i}` }));
    body.push(arrowHead(220, ry + 20, 1, 0));
  });

  body.push(gradCard(UID, 'panel', 36, 210, 364, 36, '#cbb98d'));
  body.push(cap(52, 232, 'P(x|y) = ∫ P(x|y,z) p(z|y) dz（式 2）', { mono: true, size: 10.5, color: 'var(--ink)' }));

  const places = [
    [50, '级联：z 拆成显式模块', 'duration / pitch / energy 逐旋钮（§2）'],
    [120, 'LM：z 压进 softmax 分布', 'codec token + prompt 前缀（§6–§7）'],
    [190, 'FM：z 交给噪声与 infilling', '对齐写进输入构造（§8）'],
  ];
  places.forEach(([py, t, s]) => {
    body.push(gradCard(UID, 'proj', 440, py, 244, 60, '#aebcd2'));
    body.push(cap(456, py + 24, t, { size: 11, weight: '650' }));
    body.push(cap(456, py + 44, s, { size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 268, 648, '三条路线共用一个出口：mel 或 codec token 最后都要回波形 —— vocoder 是公共部件（§3–§4）', { size: 10 }));
  return scene(720, 310, body, { label: 'TTS 一对多：同一文本扇出三种读法；潜变量 z 的三种安置方案——级联显式模块、LM softmax 分布、FM 噪声与 infilling' }).svg();
}

/* ============================================================
 * 10.3 §3（afterHeading）— MPD 质数周期折叠：1D → 2D 竖直条纹
 * 原文：式 (5) X_p[i,j] = x[i·p+j]；周期 [2,3,5,7,11]；合数可归约到质因子；
 * 2D kernel 同时看相位轴与周期轴
 * ============================================================ */
function mpdFold() {
  const UID = 'p10t';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'MPD 折叠：1D 波形按周期 p 重排成 2D —— 相距一个周期的样本变成同列上下相邻，周期性变竖直条纹', { size: 12, color: 'var(--ink-soft)' }));

  const pat = [0.9, 0.35, -0.4, -0.85, 0.05];
  // 左：1D 波形（40 样本 = 8 周期 × p=5）
  body.push(gradCard(UID, 'panel', 36, 44, 300, 190, '#cbb98d'));
  body.push(cap(52, 64, '1D：相距 p=5 的样本强相关，小 kernel 看不见', { size: 9, color: 'var(--ink-faint)' }));
  let d = '';
  for (let n = 0; n < 40; n++) {
    const v = pat[n % 5] + 0.02 * Math.floor(n / 5);
    const x = 52 + n * 6.7, y = 140 - 38 * v;
    d += (n === 0 ? 'M' : 'L') + `${x.toFixed(1)} ${y.toFixed(1)} `;
  }
  body.push(`<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="1.3"/>`);
  body.push(`<line x1="52" y1="140" x2="313" y2="140" stroke="var(--rule)" stroke-width="0.8"/>`);
  // 高亮一个周期（样本 10..14）
  body.push(`<rect x="${52 + 10 * 6.7 - 3}" y="92" width="${4 * 6.7 + 6}" height="96" rx="4" fill="none" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(cap(152, 208, '一个周期 p=5', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 224, 'x[n]，n = 0..39（8 个周期）', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  // 折叠箭头
  body.push(`<path class="dia-edge strong" d="M 342 130 H 378"/>`);
  body.push(arrowHead(378, 130, 1, 0));
  body.push(pathPulse('M 342 130 H 378', { dur: 1.4, r: 3.4 }));
  body.push(cap(360, 116, '折叠（式 5）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 右：2D 网格（8 行 × 5 列，竖直条纹）
  body.push(gradCard(UID, 'panel', 384, 44, 300, 190, '#cbb98d'));
  body.push(cap(400, 60, 'X_p[i,j] = x[i·p+j]：列 = 相位，行 = 周期', { size: 9, color: 'var(--ink-faint)' }));
  const gx = 412, gy = 76, cs = 16, gp = 3;
  for (let j = 0; j < 5; j++) body.push(cap(gx + j * (cs + gp) + cs / 2, gy - 5, `j${j}`, { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  for (let i = 0; i < 8; i++) {
    for (let j = 0; j < 5; j++) {
      const v = pat[j] + 0.02 * i;
      const op = (0.15 + 0.75 * (v + 1) / 2).toFixed(2);
      body.push(`<rect class="sig-cell" style="--i:${(i * 0.1 + j * 0.04).toFixed(2)}" x="${gx + j * (cs + gp)}" y="${gy + i * (cs + gp)}" width="${cs}" height="${cs}" rx="2" fill="var(--ink)" fill-opacity="${op}"/>`);
    }
  }
  // 2D kernel 覆盖两轴
  body.push(`<rect x="${gx + 1 * (cs + gp) - 2}" y="${gy + 2 * (cs + gp) - 2}" width="${3 * cs + 2 * gp + 4}" height="${3 * cs + 2 * gp + 4}" rx="4" fill="none" stroke="var(--seal)" stroke-width="1.5"/>`);
  body.push(cap(560, 100, '2D kernel 一次', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(560, 116, '同时看两个轴：', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(560, 132, '横向相位 + 纵向演化', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(560, 164, '同相位列彼此相似', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(560, 180, '→ 竖直条纹，周期保真', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(560, 196, '变成局部可感知', { size: 9, color: 'var(--ink-faint)' }));

  // 底部：质数周期
  body.push(gradCard(UID, 'panel', 36, 250, 648, 100, '#cbb98d'));
  body.push(cap(52, 272, '周期取质数 [2, 3, 5, 7, 11]：五个判别器各盯一族不可互相归约的周期结构', { size: 10.5, color: 'var(--ink-soft)' }));
  [2, 3, 5, 7, 11].forEach((p, i) => {
    body.push(gradCard(UID, 'data', 52 + i * 70, 284, 56, 30, '#cbb98d', 8));
    body.push(cap(80 + i * 70, 304, `p=${p}`, { mono: true, size: 11, anchor: 'middle' }));
  });
  body.push(cap(420, 296, '合数可归约：4 → 2 折叠后再合并', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(420, 314, '6 → 2 × 3；质数不浪费判别器预算', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 338, 'MSD 同族思路：时域多尺度池化，粗盯包络、细盯波形（与 10.1 式 9 的时频多窗互补）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 366, body, { label: 'MPD 折叠：1D 准周期波形按 p=5 重排成 8 行 5 列网格呈竖直条纹，2D kernel 同时看相位与周期两轴；底部质数周期芯片' }).svg();
}

/* ============================================================
 * 10.3 §4（afterHeading）— snake 激活曲线 + 混叠折叠 + 低通对策
 * 原文：式 (9)(10)；24 kHz 下 15 kHz 谐波混叠到 9 kHz；
 * 消融 SMOS 4.20→4.15（p<0.01）、PESQ 3.574→3.472、MCD 0.418→0.462
 * ============================================================ */
function snakeAlias() {
  const UID = 'p10u';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'snake 激活：单调主趋势 + 周期起伏；周期先验的另一面是混叠，要配低通截掉', { size: 12, color: 'var(--ink-soft)' }));

  // 左：snake 曲线（α=1，x∈[-4,4]，36 px/unit，y 中心 150、18 px/unit）
  body.push(gradCard(UID, 'panel', 36, 44, 320, 200, '#cbb98d'));
  body.push(cap(52, 64, 'f_α(x) = x + sin²(αx)/α（式 9，α=1）', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 80, '形状示意，非数据图', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(`<line x1="52" y1="150" x2="340" y2="150" stroke="var(--rule)" stroke-width="0.8"/>`);
  let idn = '';
  for (let i = 0; i <= 80; i++) {
    const xv = -4 + i * 0.1;
    const x = 52 + (xv + 4) * 36, y = 150 - 18 * xv;
    idn += (i === 0 ? 'M' : 'L') + `${x.toFixed(1)} ${y.toFixed(1)} `;
  }
  body.push(`<path d="${idn}" fill="none" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  let sn = '';
  for (let i = 0; i <= 160; i++) {
    const xv = -4 + i * 0.05;
    const f = xv + Math.sin(xv) ** 2;
    const x = 52 + (xv + 4) * 36, y = 150 - 18 * f;
    sn += (i === 0 ? 'M' : 'L') + `${x.toFixed(1)} ${y.toFixed(1)} `;
  }
  body.push(`<path d="${sn}" fill="none" stroke="var(--seal)" stroke-width="1.8"/>`);
  body.push(cap(252, 84, 'snake', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(300, 190, '恒等 x（参考）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 232, '导数 f′ = 1 + sin(2αx) ∈ [0,2]：无死区、自带周期（式 10）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：混叠折叠（0..24 kHz，11.17 px/kHz，轴 y 150）
  body.push(gradCard(UID, 'panel', 380, 44, 304, 200, '#cbb98d'));
  body.push(cap(396, 64, '高于 f_s/2 的分量折叠回可听带（10.1 式 1）', { size: 9, color: 'var(--ink-faint)' }));
  const fx = (f) => 400 + f * 11.17;
  body.push(`<line x1="400" y1="150" x2="668" y2="150" stroke="var(--ink-soft)" stroke-width="1"/>`);
  [0, 12, 24].forEach((f) => {
    body.push(`<line x1="${fx(f)}" y1="146" x2="${fx(f)}" y2="154" stroke="var(--ink-soft)" stroke-width="1"/>`);
    body.push(cap(fx(f), 170, `${f}`, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(668, 184, 'f / kHz', { mono: true, size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(`<line x1="${fx(12)}" y1="86" x2="${fx(12)}" y2="150" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  body.push(cap(fx(12), 196, 'Nyquist 12 kHz', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<circle cx="${fx(15)}" cy="150" r="4" fill="var(--seal)"/>`);
  body.push(`<circle cx="${fx(9)}" cy="150" r="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(`<path class="dia-edge strong" d="M ${fx(15)} 142 C ${fx(14)} 100, ${fx(10)} 100, ${fx(9)} 142" stroke="var(--seal)"/>`);
  body.push(arrowHead(fx(9), 142, -0.2, 1));
  body.push(pathPulse(`M ${fx(15)} 142 C ${fx(14)} 100, ${fx(10)} 100, ${fx(9)} 142`, { dur: 2.0, r: 3.2 }));
  body.push(cap(fx(15) + 8, 110, '15 kHz 生成谐波', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(fx(9) - 8, 110, '9 kHz 虚假分量', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(396, 224, '24 − 15 = 9 kHz：落在可听带内，上采样栈逐级放大', { size: 8.5, color: 'var(--ink-faint)' }));

  // 底部：对策与消融
  body.push(gradCard(UID, 'panel', 36, 260, 648, 80, '#cbb98d'));
  body.push(cap(52, 282, '对策：snake 配 low-pass filter 抗混叠，谐波能量在折叠发生前截掉', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 304, '去滤波器消融：MUSDB18 分布外 SMOS 4.20 → 4.15（p<0.01）；LibriTTS PESQ 3.574 → 3.472、MCD 0.418 → 0.462', { mono: true, size: 9 }));
  body.push(cap(52, 324, '小数点级稳定掉点、分布外统计显著 —— 混叠分量是录音条件相关的，截掉它等于删掉一类跨域偏移', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 356, body, { label: 'snake 激活曲线单调加周期起伏；24 kHz 下 15 kHz 谐波折叠到 9 kHz 的混叠示意；低通对策与消融数字' }).svg();
}

/* ============================================================
 * 10.3 §5（afterHeading）— VITS 统一训练图：后验/先验+flow/MAS/decoder
 * 原文：式 (11) ELBO；式 (12) flow 先验（训练 f⁻¹、采样 f）；式 (13) MAS 取 max；
 * 式 (14) 五项总目标；硬指派给 duration predictor 监督
 * ============================================================ */
function vitsGraph() {
  const UID = 'p10v';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'VITS：对齐、声学、vocoder 并进同一个 ELBO —— 模块边界变成损失项（式 11–14）', { size: 12, color: 'var(--ink-soft)' }));

  const spec = card(UID, { id: 'spec', x: 36, y: 60, w: 120, h: 44, role: 'data', title: '线性谱', sub: '训练时可见', titleSize: 12 });
  const post = card(UID, { id: 'post', x: 36, y: 130, w: 120, h: 48, role: 'op', title: '后验编码器', sub: 'q_φ(z|x)', titleSize: 11.5 });
  const z = card(UID, { id: 'z', x: 36, y: 208, w: 120, h: 44, role: 'cache', title: '帧级 latent z', titleSize: 11.5 });
  const pho = card(UID, { id: 'pho', x: 200, y: 60, w: 120, h: 44, role: 'data', title: '音素编码 c', titleSize: 12 });
  const prior = card(UID, { id: 'prior', x: 200, y: 130, w: 120, h: 48, role: 'proj', title: '先验编码器', sub: 'μ_θ, σ_θ | c, A', titleSize: 11.5, subSize: 8.5 });
  const flow = card(UID, { id: 'flow', x: 200, y: 208, w: 120, h: 44, role: 'proj', title: 'flow f', sub: '弯高斯 → 逼近后验', titleSize: 12, subSize: 8 });
  const mas = card(UID, { id: 'mas', x: 360, y: 130, w: 150, h: 64, role: 'attn', title: 'MAS 硬对齐', sub: '单调集合上取 max（式 13）', titleSize: 12, subSize: 8.5 });
  const kl = card(UID, { id: 'kl', x: 360, y: 218, w: 150, h: 44, role: 'plain', title: 'KL：后验 vs 先验', sub: '式 (11) 第二项', titleSize: 10.5, subSize: 8.5 });
  const dec = card(UID, { id: 'dec', x: 36, y: 286, w: 120, h: 48, role: 'op', title: 'HiFi-GAN 式', sub: 'decoder z → 波形', titleSize: 11.5, subSize: 8.5 });
  const wav = card(UID, { id: 'wav', x: 200, y: 286, w: 120, h: 44, role: 'data', title: 'x̂[n] 波形', titleSize: 12 });
  [spec, post, z, pho, prior, flow, mas, kl, dec, wav].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(edge(spec, post, { nodes, portFrom: spec.bottom, portTo: post.top, pulse: true, dur: 1.4, uid: UID, eid: 'sp' }));
  body.push(arrowHead(96, 130, 0, 1));
  body.push(edge(post, z, { nodes, portFrom: post.bottom, portTo: z.top, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'pz' }));
  body.push(arrowHead(96, 208, 0, 1));
  body.push(edge(pho, prior, { nodes, portFrom: pho.bottom, portTo: prior.top, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'cp' }));
  body.push(arrowHead(260, 130, 0, 1));
  body.push(edge(prior, flow, { nodes, portFrom: prior.bottom, portTo: flow.top, pulse: true, dur: 1.4, delay: 0.5, uid: UID, eid: 'pf' }));
  body.push(arrowHead(260, 208, 0, 1));
  // z→MAS：抬到 flow 卡顶上方走线，不穿卡（与 prior→flow 竖边一次正交 crossing）
  const zmD = 'M 156 230 C 172 230, 178 195, 196 195 H 330 C 348 195, 350 162, 360 162';
  body.push(`<path class="dia-edge" d="${zmD}"/>`);
  body.push(pathPulse(zmD, { dur: 1.8, delay: 0.7, r: 3.4 }));
  body.push(arrowHead(360, 162, 1, 0));
  body.push(`<path class="dia-edge dash" d="M 435 130 C 420 104, 350 104, 320 142"/>`);
  body.push(arrowHead(320, 142, -0.4, 1));
  body.push(cap(378, 100, 'A* 回填先验', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(flow, kl, { nodes, portFrom: flow.right, portTo: kl.left, uid: UID, eid: 'fk' }));
  body.push(edge(z, dec, { nodes, portFrom: z.bottom, portTo: dec.top, pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 'zd' }));
  body.push(arrowHead(96, 286, 0, 1));
  body.push(edge(dec, wav, { nodes, pulse: true, dur: 1.4, delay: 1.3, uid: UID, eid: 'dw' }));
  body.push(arrowHead(200, 308, 1, 0));

  // 右侧读法面板
  body.push(gradCard(UID, 'panel', 540, 60, 144, 274, '#cbb98d'));
  body.push(cap(556, 84, '方向性细节：', { size: 10, weight: '650' }));
  body.push(cap(556, 104, '训练用 f⁻¹ 估值', { size: 9.5 }));
  body.push(cap(556, 122, '采样用 f：z = f(ε)', { size: 9.5 }));
  body.push(cap(556, 150, '对照 CTC：', { size: 10, weight: '650' }));
  body.push(cap(556, 170, '识别侧求和（软）', { size: 9.5 }));
  body.push(cap(556, 188, '合成侧取 max（硬）', { size: 9.5 }));
  body.push(cap(556, 216, '硬指派给出显式 d_u，', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 232, '监督 stochastic', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 248, 'duration predictor；', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 264, '推理采样 d_u →', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 280, '同一文本韵律多样', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(556, 308, '代价：中间表示不可', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(556, 324, '单独换，换 vocoder 重训', { size: 9, color: 'var(--seal-deep)' }));

  // 底部五项损失
  body.push(cap(36, 356, '总目标五项（式 14）：梯度从波形判别器一路回流到文本编码器', { size: 10, color: 'var(--ink-soft)' }));
  ['L_recon mel L1', 'L_kl（含 flow）', 'L_dur 时长', 'L_adv 对抗', 'λ_fm L_fm'].forEach((t, i) => {
    body.push(gradCard(UID, i >= 3 ? 'attn' : 'data', 36 + i * 132, 366, 120, 26, i >= 3 ? '#cf9d92' : '#cbb98d', 8));
    body.push(cap(96 + i * 132, 383, t, { mono: true, size: 9, anchor: 'middle' }));
  });
  return scene(720, 404, body, { label: 'VITS 训练图：后验编码器出 z，先验编码器加 flow，MAS 取硬对齐回填，z 经 HiFi-GAN 式 decoder 出波形；底部五项损失' }).svg();
}

/* ============================================================
 * 10.3 §9（afterHeading）— FACodec 四子空间分解 + CLN 音色注入
 * 原文：式 (22)；prosody 1×1024 / content 2×1024 / detail 3×1024；8 维瓶颈；
 * 逐流监督 + GRL 交叉清洗 + detail dropout；生成侧四条 diffusion 链
 * ============================================================ */
function facodecSplit() {
  const UID = 'p10w';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'FACodec：把语音显式拆成四个子空间，各配独立码本 —— 克隆 = 换 timbre 条件、保 content 流', { size: 12, color: 'var(--ink-soft)' }));

  const x = card(UID, { id: 'x', x: 36, y: 90, w: 90, h: 48, role: 'data', title: 'x', sub: '16 kHz 波形', titleSize: 13, subSize: 8.5 });
  const enc = card(UID, { id: 'enc', x: 150, y: 90, w: 110, h: 48, role: 'op', title: 'encoder E', sub: '下采样 200 → 80 fps', titleSize: 11, subSize: 8 });
  [x, enc].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(x, enc, { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'xe' }));
  body.push(arrowHead(150, 114, 1, 0));

  const subs = [
    [50, 'prosody z_p', '1 × 1024 · F0 监督', 'proj'],
    [100, 'content z_c', '2 × 1024 · 音素监督', 'proj'],
    [150, 'detail z_d', '3 × 1024 · 无监督 + dropout', 'cache'],
    [210, 'timbre h_t', '整句级全局向量 · 说话人监督', 'cache'],
  ];
  subs.forEach(([sy, t, s, role], i) => {
    const n = card(UID, { id: `s${i}`, x: 300, y: sy, w: 170, h: 40, role, title: t, sub: s, titleSize: 11, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    body.push(edge(enc, n, { nodes, pulse: i < 3, dur: 1.6, delay: 0.3 + i * 0.2, uid: UID, eid: `es${i}` }));
    body.push(arrowHead(300, sy + 20, 1, 0));
  });
  body.push(cap(385, 264, '量化前先投到 8 维瓶颈再查码本（挤掉他流信息）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 求和 + CLN + decoder
  body.push(addDot(520, 120));
  const cln = card(UID, { id: 'cln', x: 540, y: 96, w: 140, h: 48, role: 'proj', title: 'CLN 注入音色', sub: 'z_p+z_c+z_d 求和', titleSize: 11, subSize: 8.5 });
  const dec = card(UID, { id: 'dec', x: 540, y: 170, w: 140, h: 44, role: 'op', title: 'decoder D', sub: '镜像 encoder', titleSize: 11.5, subSize: 8.5 });
  [cln, dec].forEach((n) => { nodes.push(n); body.push(n.svg); });
  [50, 100, 150].forEach((sy, i) => {
    body.push(`<path class="dia-edge" d="M 470 ${sy + 20} C 495 ${sy + 20}, 500 120, 511 120"/>`);
  });
  body.push(edge([529, 120], cln, { nodes, portTo: cln.left, uid: UID, eid: 'ac' }));
  body.push(arrowHead(540, 120, 1, 0));
  // h_t 条件边：走 decoder 卡下方、右侧绕行进 CLN 右缘，不穿 decoder 卡体
  body.push(`<path class="dia-edge dash" d="M 470 230 C 480 230, 482 244, 492 244 H 694 Q 700 244 700 238 V 126 Q 700 120 694 120 H 680"/>`);
  body.push(arrowHead(680, 120, -1, 0));
  body.push(cap(505, 260, 'h_t 条件', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(cln, dec, { nodes, portFrom: cln.bottom, portTo: dec.top, pulse: true, dur: 1.6, delay: 1.2, uid: UID, eid: 'cd' }));
  body.push(arrowHead(610, 170, 0, 1));
  body.push(cap(610, 236, 'x̂ 重建波形', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 276, 648, 70, '#cbb98d'));
  body.push(cap(52, 298, '解耦三件：逐流监督（F0 / 音素 / 说话人）· GRL 交叉清洗（罚夹带他流信息）· detail dropout（随机置零 z_d）', { size: 9.5 }));
  body.push(cap(52, 320, '生成侧镜像：duration / prosody / content / detail 各一条 diffusion 链顺序生成，timbre 以 prompt 的 h_t 注入', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 338, '可控性极端形态：内容、韵律、音色、细节各有独立旋钮；代价是四条生成链的复合复杂度', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 360, body, { label: 'FACodec 分解链：encoder 出 prosody/content/detail 三子流与全局 timbre 向量，求和后 CLN 注入音色进 decoder' }).svg();
}

/* ============================================================
 * 10.4 §2（afterHeading）— TMRoPE：物理时间轴 + 块交错 + 绝对 t 坐标
 * 原文：式 (1) 块交错；式 (2) t = floor(τ/Δ₀)；80 ms 量子实例：
 * 第 3 个音频帧（160 ms）坐标 2，同时段视频帧同坐标；M-RoPE 视频 t 按帧序对照
 * ============================================================ */
function tmropeTime() {
  const UID = 'p10x';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, 'TMRoPE：音频/视频共享绝对时间坐标 t = ⌊τ/Δ₀⌋ —— 跨模态相对位置 = 物理时间差', { size: 12, color: 'var(--ink-soft)' }));

  // 物理时间轴（0..320 ms，1.9 px/ms，起点 x=70）
  body.push(gradCard(UID, 'panel', 36, 44, 648, 116, '#cbb98d'));
  body.push(cap(52, 62, '物理时间（Δ₀ = 80 ms；音频 12.5 Hz，视频帧示意）', { size: 9, color: 'var(--ink-faint)' }));
  const tx = (ms) => 70 + ms * 1.9;
  [0, 80, 160, 240].forEach((ms, i) => {
    body.push(gradCard(UID, 'proj', tx(ms) - 24, 72, 48, 24, '#aebcd2', 6));
    body.push(cap(tx(ms), 88, `a${['₀', '₁', '₂', '₃'][i]}`, { mono: true, size: 10, anchor: 'middle' }));
  });
  [0, 160].forEach((ms, i) => {
    body.push(gradCard(UID, 'cache', tx(ms) - 24, 104, 48, 24, '#cbb98d', 6));
    body.push(cap(tx(ms), 120, `v${['₀', '₁'][i]}`, { mono: true, size: 10, anchor: 'middle' }));
  });
  body.push(`<line x1="${tx(160)}" y1="96" x2="${tx(160)}" y2="104" stroke="var(--seal)" stroke-width="1.5"/>`);
  body.push(cap(tx(160) + 32, 101, '同一物理时段 → 同一 t 坐标', { size: 8.5, color: 'var(--seal-deep)' }));
  [0, 80, 160, 240, 320].forEach((ms) => {
    body.push(`<line x1="${tx(ms)}" y1="132" x2="${tx(ms)}" y2="138" stroke="var(--ink-soft)" stroke-width="1"/>`);
    body.push(cap(tx(ms), 150, `${ms}`, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(692, 150, 'ms', { mono: true, size: 8, anchor: 'start', color: 'var(--ink-faint)' }));

  // 序列块交错（式 1，Δ = 160 ms）
  body.push(gradCard(UID, 'panel', 36, 172, 648, 70, '#cbb98d'));
  body.push(cap(52, 190, '序列按时间窗交错（式 1，Δ = 160 ms）：同一窗内的多模态证据相邻', { size: 9.5, color: 'var(--ink-faint)' }));
  const blocks = [
    [52, ['a₀', 'a₁', 'v₀', 't₀']],
    [368, ['a₂', 'a₃', 'v₁', 't₁']],
  ];
  blocks.forEach(([bx, toks]) => {
    body.push(`<rect x="${bx}" y="200" width="280" height="32" rx="8" fill="none" stroke="var(--rule)" stroke-dasharray="4 4"/>`);
    toks.forEach((t, i) => {
      const role = t[0] === 'a' ? 'proj' : t[0] === 'v' ? 'cache' : 'data';
      body.push(gradCard(UID, role, bx + 10 + i * 66, 205, 56, 22, P10_GRADS[role][2], 6));
      body.push(cap(bx + 38 + i * 66, 220, t, { mono: true, size: 9.5, anchor: 'middle' }));
    });
  });
  body.push(cap(346, 220, '…', { mono: true, size: 12, anchor: 'middle', color: 'var(--ink-faint)' }));

  // t 坐标对照
  body.push(gradCard(UID, 'panel', 36, 254, 648, 76, '#cbb98d'));
  body.push(cap(52, 276, 'TMRoPE t：a₀→0 · a₁→1 · a₂→2 · a₃→3 · v₀→0 · v₁→2（与 a₂ 同步）', { mono: true, size: 10, color: 'var(--ink)' }));
  body.push(cap(52, 300, 'M-RoPE 对照：视频 t 按帧序 v₀→0 · v₁→1 —— 丢掉音画同步的几何事实', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 320, '纯文本段 TMRoPE 与 1D RoPE 逐点相同（8.2 文本一致性推论）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 342, 648, '块交错让证据相邻，绝对时间轴让模型感知同时 —— 序列侧与位置侧是同一个设计的两半', { size: 10 }));
  return scene(720, 380, body, { label: 'TMRoPE：物理时间轴上音频视频帧共享 t 坐标，序列按时间窗块交错，底部 TMRoPE 与 M-RoPE 坐标对照' }).svg();
}

/* ============================================================
 * 10.4 §3.1（afterHeading）— Thinker-Talker 双轨：hidden 直读
 * 原文：式 (3) u_s = [e(w_π(s)); h_π(s)]；句子级等待 → chunk 级等待；
 * hidden 携带「怎么说」，文本只有「说什么」
 * ============================================================ */
function thinkerTalker() {
  const UID = 'p10y';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, 'Thinker-Talker：Talker 直读 Thinker 的 hidden —— 句子级等待变 chunk 级等待', { size: 12, color: 'var(--ink-soft)' }));

  const th = card(UID, { id: 'th', x: 36, y: 60, w: 150, h: 56, role: 'attn', title: 'Thinker（LLM）', sub: '理解 + 文本生成', titleSize: 12 });
  nodes.push(th); body.push(th.svg);
  const ws = [], hs = [];
  for (let i = 0; i < 4; i++) {
    const w = card(UID, { id: `w${i}`, x: 220 + i * 70, y: 64, w: 56, h: 30, role: 'proj', title: `w${['₁', '₂', '₃', '₄'][i]}`, mono: true, titleSize: 11 });
    const h = card(UID, { id: `h${i}`, x: 220 + i * 70, y: 104, w: 56, h: 26, role: 'cache', title: `h${['₁', '₂', '₃', '₄'][i]}`, mono: true, titleSize: 10 });
    nodes.push(w, h); ws.push(w); hs.push(h);
    body.push(w.svg, h.svg);
    body.push(`<line class="dia-edge" x1="${248 + i * 70}" y1="94" x2="${248 + i * 70}" y2="104"/>`);
  }
  body.push(edge(th, ws[0], { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'tw' }));
  body.push(arrowHead(220, 79, 1, 0));
  body.push(cap(520, 84, '逐 token 产出文本 + hidden', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(520, 118, 'hidden 未经词表瓶颈', { size: 9, color: 'var(--ink-faint)' }));

  const ta = card(UID, { id: 'ta', x: 36, y: 180, w: 150, h: 56, role: 'proj', title: 'Talker', sub: '双轨 AR 语音生成', titleSize: 12.5 });
  const us = card(UID, { id: 'us', x: 220, y: 180, w: 180, h: 44, role: 'data', title: 'u_s = [e(w_π(s)); h_π(s)]', sub: '双轨拼接（式 3）', mono: true, titleSize: 10, subSize: 8.5 });
  const cc = card(UID, { id: 'cc', x: 440, y: 180, w: 110, h: 44, role: 'cache', title: 'codec code', mono: true, titleSize: 11.5 });
  const voc = card(UID, { id: 'voc', x: 590, y: 180, w: 94, h: 44, role: 'op', title: 'vocoder', titleSize: 11.5 });
  [ta, us, cc, voc].forEach((n) => { nodes.push(n); body.push(n.svg); });
  hs.forEach((h, i) => {
    body.push(`<path class="dia-edge" d="M ${248 + i * 70} 130 C ${248 + i * 70} 156, 310 158, 310 180"/>`);
  });
  body.push(arrowHead(310, 180, 0, 1));
  body.push(pathPulse('M 318 130 C 318 156, 310 158, 310 180', { dur: 1.8, delay: 0.5, r: 3.2 }));
  // e(w) 喂入边：w₄ 右缘绕 h 曲线右侧进 u_s 顶（式 3 的文本 embedding 输入，虚线区别于 h 实线）
  const ewD = 'M 486 79 C 502 79, 500 104, 496 124 C 490 152, 424 162, 390 180';
  body.push(`<path class="dia-edge dash" d="${ewD}"/>`);
  body.push(arrowHead(390, 180, 0, 1));
  body.push(pathPulse(ewD, { dur: 1.8, delay: 0.9, r: 3.2 }));
  body.push(cap(500, 146, '文本 embedding e(w)', { size: 8.5, anchor: 'start', color: 'var(--ink-faint)' }));
  body.push(edge(ta, us, { nodes, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'tu' }));
  body.push(arrowHead(220, 202, 1, 0));
  body.push(edge(us, cc, { nodes, pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'uc' }));
  body.push(arrowHead(440, 202, 1, 0));
  body.push(edge(cc, voc, { nodes, pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 'cv' }));
  body.push(arrowHead(590, 202, 1, 0));

  body.push(gradCard(UID, 'panel', 36, 250, 648, 60, '#cbb98d'));
  body.push(cap(52, 272, '级联：TTS 等整句文本出齐（句子级等待）；这里：首个 chunk 的若干 token + TTFT 即可出声', { size: 10 }));
  body.push(cap(52, 294, 'hidden 携带「怎么说」（韵律/音色走向），纯文本只有「说什么」—— 绕过文本瓶颈', { size: 10, color: 'var(--seal-deep)' }));
  return scene(720, 326, body, { label: 'Thinker 逐 token 产文本与 hidden，Talker 双轨拼接直读 hidden 生成 codec code 经 vocoder 出声' }).svg();
}

/* ============================================================
 * 10.4 §3.2（afterHeading）— 两代 Omni vocoder 对照
 * 原文：2.5 = block-wise DiT（FM→mel）+ modified BigVGAN 两级；
 * 3 = Code2Wav 因果 ConvNet 一级直达，12.5 Hz 单帧即时；MTP 并行残差码本
 * ============================================================ */
function qwenVocoder() {
  const UID = 'p10z';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, '两代 Omni 的 vocoder 路径没有公共件：2.5 两级 FM+BigVGAN，3 一级因果 ConvNet 直达', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 66, 'Qwen2.5-Omni', { size: 11, weight: '650' }));
  const c1 = card(UID, { id: 'c1', x: 36, y: 76, w: 100, h: 44, role: 'cache', title: 'codec code', mono: true, titleSize: 10.5 });
  const dit = card(UID, { id: 'dit', x: 166, y: 76, w: 160, h: 44, role: 'proj', title: 'block-wise DiT', sub: 'FM：code → mel', mono: true, titleSize: 11.5, subSize: 8.5 });
  const mel = card(UID, { id: 'mel', x: 356, y: 76, w: 70, h: 44, role: 'data', title: 'mel', mono: true, titleSize: 12 });
  const bv = card(UID, { id: 'bv', x: 456, y: 76, w: 120, h: 44, role: 'op', title: 'BigVGAN', sub: 'mel → 波形（modified）', mono: true, titleSize: 11.5, subSize: 8 });
  const w1 = card(UID, { id: 'w1', x: 606, y: 76, w: 78, h: 44, role: 'data', title: 'x̂[n]', mono: true, titleSize: 12 });
  [c1, dit, mel, bv, w1].forEach((n) => { nodes.push(n); body.push(n.svg); });
  [[c1, dit, 166], [dit, mel, 356], [mel, bv, 456], [bv, w1, 606]].forEach(([a, b, bx], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.3, delay: i * 0.3, uid: UID, eid: `l1${i}` }));
    body.push(arrowHead(bx, 98, 1, 0));
  });
  body.push(cap(360, 136, '两级串联 + FM 多步采样：各压一段首包延迟；块注意力让右上下文有界、可按块出 mel', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 162, 'Qwen3-Omni', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  const c2 = card(UID, { id: 'c2', x: 36, y: 172, w: 100, h: 44, role: 'cache', title: 'codec code', mono: true, titleSize: 10.5 });
  const c2w = card(UID, { id: 'c2w', x: 166, y: 172, w: 220, h: 44, role: 'attn', title: 'Code2Wav 因果 ConvNet', sub: '单帧即时 · 12.5 Hz code rate', titleSize: 11.5, subSize: 8.5 });
  const w2 = card(UID, { id: 'w2', x: 606, y: 172, w: 78, h: 44, role: 'data', title: 'x̂[n]', mono: true, titleSize: 12 });
  [c2, c2w, w2].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(c2, c2w, { nodes, pulse: true, dur: 1.3, uid: UID, eid: 'l2a' }));
  body.push(arrowHead(166, 194, 1, 0));
  body.push(edge(c2w, w2, { nodes, pulse: true, dur: 1.8, delay: 0.4, uid: UID, eid: 'l2b' }));
  body.push(arrowHead(606, 194, 1, 0));
  body.push(cap(496, 184, 'mel 中间态与第二级一并取消', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 232, '因果 ConvNet 无右上下文：单个 80 ms 帧到达即可出声', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 252, 'Qwen3 Talker：AR 主链逐帧产 codec 帧 + MTP 头并行铺残差码本（4.5）—— 对照 Moshi 帧内深度（§4.6）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 266, 648, '坑：两代混写即事实错误 —— 2.5 = DiT（FM→mel）+ BigVGAN 两级；3 = Code2Wav 一级直达', { size: 10 }));
  return scene(720, 306, body, { label: '两代 Omni vocoder 对照泳道：2.5 经 DiT 出 mel 再 BigVGAN，3 经 Code2Wav 因果 ConvNet 直达波形' }).svg();
}

/* ============================================================
 * 10.4 §5（afterHeading）— AudioLM 帧外分层 vs GLM-4-Voice 单码本
 * 原文：式 (9) semantic→coarse→fine；GLM 175 bps = 1×14×12.5、K=16384、式 (10) 交错；
 * K=1 删去 Depth/delay；Moshi 帧内深度为第三解
 * ============================================================ */
function audiolmGlm() {
  const UID = 'p10aa';
  const body = [p10Defs(UID)];
  const nodes = [];
  body.push(cap(36, 24, '「一帧多码」的另外两条路：AudioLM 帧外分层，GLM-4-Voice 单码本删繁', { size: 12, color: 'var(--ink-soft)' }));

  // 左：AudioLM 三级串行
  body.push(gradCard(UID, 'panel', 36, 44, 316, 220, '#cbb98d'));
  body.push(cap(52, 62, 'AudioLM：帧外分层（级间条件）', { size: 10, weight: '650' }));
  const stages = [
    [72, 'semantic token AR', 'w2v-BERT 系 · 内容骨架（式 9）', 'proj'],
    [132, 'coarse acoustic AR', '前几个码本 · 条件于 semantic', 'cache'],
    [192, 'fine acoustic AR', '其余码本 · 条件于 coarse + semantic', 'cache'],
  ];
  stages.forEach(([sy, t, s, role], i) => {
    const n = card(UID, { id: `st${i}`, x: 52, y: sy, w: 284, h: 44, role, title: t, sub: s, titleSize: 11.5, subSize: 8.5 });
    nodes.push(n); body.push(n.svg);
    if (i > 0) {
      body.push(edge(nodes[i - 1], n, { nodes, portFrom: nodes[i - 1].bottom, portTo: n.top, pulse: true, dur: 1.4, delay: i * 0.4, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(194, sy, 0, 1));
    }
  });
  body.push(cap(52, 252, '三次串行生成 · 无流式对话能力', { size: 9, color: 'var(--seal-deep)' }));

  // 右：GLM-4-Voice 单流交错
  body.push(gradCard(UID, 'panel', 368, 44, 316, 220, '#cbb98d'));
  body.push(cap(384, 62, 'GLM-4-Voice：K=1 单码本（式 10 交错）', { size: 10, weight: '650' }));
  [[80, '文本块', '音频 token ×12.5/s'], [124, '文本块', '音频 token ×12.5/s']].forEach(([by, t1, t2], i) => {
    body.push(gradCard(UID, 'data', 384, by, 120, 32, '#cbb98d', 8));
    body.push(cap(444, by + 20, t1, { size: 10, anchor: 'middle' }));
    body.push(gradCard(UID, 'cache', 520, by, 148, 32, '#cbb98d', 8));
    body.push(cap(594, by + 20, t2, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="504" y1="${by + 16}" x2="520" y2="${by + 16}"/>`);
    body.push(arrowHead(520, by + 16, 1, 0));
  });
  body.push(cap(528, 176, '块长 Δ = 延迟粒度旋钮', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'plain', 384, 186, 284, 62, '#c6c0af', 8));
  body.push(cap(400, 204, '175 bps = 1 × 14 × 12.5 · K = 16384', { mono: true, size: 9.5, color: 'var(--ink)' }));
  body.push(cap(400, 222, 'K=1 → Depth 级与 delay 交错都不需要', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(400, 240, '标准 decoder-only 逐 token 建模即可', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 276, 648, 'Moshi 用帧内深度（RQ）解同一问题，保住 12.5 Hz 实时栅格；三条路共享低帧率前提', { size: 10 }));
  body.push(cap(36, 322, 'GLM 代价：单码本 14 bit 同时装内容与声学细节，保真冗余低于多码本（10.1 式 7）；ASR 蒸馏出身用内容优先对冲', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 340, body, { label: 'AudioLM 三级帧外分层与 GLM-4-Voice 单码本交错并排：一帧多码问题的两种删法' }).svg();
}

/* ============================================================
 * 10.4 §6.1（afterHeading）— 半双工 vs 全双工：turn 假设的有与无
 * 原文：式 (11) 一次性条件生成 vs 式 (4) 每帧取值；静音是显式输出状态；
 * always-listen/always-talk；turn 结构是学出来的边缘行为
 * ============================================================ */
function duplexForm() {
  const UID = 'p10ab';
  const body = [p10Defs(UID)];
  body.push(cap(36, 24, '半双工等「说完」，全双工每帧取值 —— turn 结构是学出来的边缘行为，不是外加控制', { size: 12, color: 'var(--ink-soft)' }));

  // 左：半双工
  body.push(gradCard(UID, 'panel', 36, 44, 316, 200, '#cbb98d'));
  body.push(cap(52, 64, '半双工（级联 / turn-based）', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'data', 52, 78, 180, 26, '#cbb98d', 6));
  body.push(cap(142, 95, '用户整段话语', { size: 9.5, anchor: 'middle' }));
  body.push(`<line x1="240" y1="72" x2="240" y2="110" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(cap(240, 122, '端点检测', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'attn', 252, 78, 84, 26, '#cf9d92', 6));
  body.push(cap(294, 95, '模型响应', { size: 9.5, anchor: 'middle' }));
  body.push(cap(52, 146, '外部信号触发 · 不建模重叠/抢话', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'plain', 52, 160, 284, 36, '#c6c0af', 8));
  body.push(cap(194, 182, 'P(aᵐ | aᵘ_completed)（式 11）', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(52, 222, '对话动力学全部在分布之外', { size: 9, color: 'var(--seal-deep)' }));

  // 右：全双工 80 ms 栅格
  body.push(gradCard(UID, 'panel', 368, 44, 316, 200, '#cbb98d'));
  body.push(cap(384, 64, '全双工（Moshi 式）：80 ms 栅格每帧取值', { size: 10.5, weight: '650' }));
  body.push(cap(384, 82, '用户流：每帧照常进（always-listen）', { size: 8.5, color: 'var(--ink-faint)' }));
  for (let i = 0; i < 8; i++) {
    body.push(`<rect class="sig-cell" style="--i:${(i * 0.15).toFixed(2)}" x="${384 + i * 36}" y="88" width="30" height="20" rx="4" fill="var(--ink)" opacity="0.8"/>`);
  }
  body.push(cap(384, 126, '模型流：每帧照常生成（always-talk）', { size: 8.5, color: 'var(--ink-faint)' }));
  const model = ['静音', '静音', '静音', '语音', '语音', '静音', '嗯', '静音'];
  model.forEach((t, i) => {
    const speech = t === '语音', back = t === '嗯';
    body.push(`<rect class="sig-cell" style="--i:${(0.6 + i * 0.15).toFixed(2)}" x="${384 + i * 36}" y="132" width="30" height="20" rx="4" fill="${speech ? 'var(--seal-wash)' : back ? 'var(--seal)' : 'none'}" stroke="${speech || back ? 'var(--seal)' : 'var(--rule)'}" stroke-width="1" stroke-dasharray="${speech || back ? '' : '2 3'}"/>`);
    body.push(cap(399 + i * 36, 146, t, { size: 7.5, anchor: 'middle', color: back ? 'var(--paper-raised)' : speech ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(cap(384, 170, '「嗯」= backchannel，与用户语音重叠', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'plain', 384, 180, 284, 36, '#c6c0af', 8));
  body.push(cap(526, 202, '静音 = 显式输出状态（式 4）', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(384, 232, '没有 turn 变量，turn 结构是边缘行为', { size: 9, color: 'var(--seal-deep)' }));

  body.push(callout(36, 256, 648, 'always-listen + always-talk：话轮交接、backchannel、打断全部是联合分布里的事件统计', { size: 10 }));
  body.push(cap(36, 302, '训练支点：静音/pad 可监督 + Fisher 全双工微调灌入真实重叠统计（§4.5）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 320, body, { label: '半双工一次性条件生成对照全双工每帧取值：用户流每帧进、模型流多数帧静音、backchannel 重叠' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '10-audio-speech/01-audio-representations', replacesBlock: 0, title: 'neural codec 骨架：Enc → RVQ → Dec', svg: codecSkeleton },
  { slug: '10-audio-speech/01-audio-representations', replacesBlock: 1, title: 'Mimi split-RVQ：语义/声学并联求和', svg: mimiSplit },
  { slug: '10-audio-speech/02-asr', replacesBlock: 0, title: 'CTC 状态网格与三类步进', svg: ctcGrid },
  { slug: '10-audio-speech/02-asr', replacesBlock: 1, title: 'RNN-T 二维格点：右移 / 上移', svg: rnntLattice },
  { slug: '10-audio-speech/03-tts', replacesBlock: 0, title: '级联管线：duration + LR 复制展开', svg: ttsCascade },
  { slug: '10-audio-speech/03-tts', replacesBlock: 1, title: 'VALL-E：AR 第一层 + NAR 逐层精修', svg: valleTwoStage },
  { slug: '10-audio-speech/03-tts', replacesBlock: 2, title: 'CosyVoice：LLM + FM + HiFi-GAN', svg: cosyPipeline },
  { slug: '10-audio-speech/03-tts', replacesBlock: 3, title: 'F5-TTS：infilling 与 filler 对齐', svg: f5Infilling },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', replacesBlock: 0, title: '12.5 Hz 栅格上的三流并行', svg: moshiStreams },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', replacesBlock: 1, title: 'RQ-Transformer：一帧的 9 步深度生成', svg: rqFrame },
  { slug: '10-audio-speech/01-audio-representations', afterHeading: /^## 1\. 数字音频/, title: '采样率三档与压缩量级：384 → 6 → 0.8 kbps', svg: samplingTiers },
  { slug: '10-audio-speech/01-audio-representations', afterHeading: /^### 3\.1 HuBERT/, title: 'HuBERT 自举循环：聚类 → 掩码预测 → 再聚类', svg: hubertLoop },
  { slug: '10-audio-speech/01-audio-representations', afterHeading: /^### 6\.1 六家/, title: '六家 codec：token rate 与 bitrate 同网格', svg: codecSix },
  { slug: '10-audio-speech/02-asr', afterHeading: /^## 1\. 形式化/, title: '100 帧对 10 标签：对齐缺失与三条路线', svg: asrMismatch },
  { slug: '10-audio-speech/02-asr', afterHeading: /^## 3\. CTC \+ attention hybrid/, title: 'hybrid：一份编码器、两份监督', svg: hybridHeads },
  { slug: '10-audio-speech/02-asr', afterHeading: /^### 6\.1 前端与/, title: 'Whisper 30 秒窗：3000 帧 → 1500 位置', svg: whisperWindow },
  { slug: '10-audio-speech/02-asr', afterHeading: /^## 7\. 流式识别/, title: 'chunk attention：可见性与延迟区间', svg: chunkStream },
  { slug: '10-audio-speech/02-asr', afterHeading: /^## 9\. LLM-based ASR/, title: 'LLM-based ASR：与 8.1 逐槽同构', svg: llmAsr },
  { slug: '10-audio-speech/03-tts', afterHeading: /^## 1\. 形式化/, title: '一对多映射：z 的三种安置', svg: ttsLatent },
  { slug: '10-audio-speech/03-tts', afterHeading: /^## 3\. HiFi-GAN/, title: 'MPD 折叠：周期性变竖直条纹', svg: mpdFold },
  { slug: '10-audio-speech/03-tts', afterHeading: /^## 4\. BigVGAN/, title: 'snake 激活与混叠折叠', svg: snakeAlias },
  { slug: '10-audio-speech/03-tts', afterHeading: /^## 5\. VITS/, title: 'VITS：整条级联并成一个 ELBO', svg: vitsGraph },
  { slug: '10-audio-speech/03-tts', afterHeading: /^## 9\. 其他路线/, title: 'FACodec：四子空间分解与音色注入', svg: facodecSplit },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', afterHeading: /^## 2\. 时间对齐/, title: 'TMRoPE：绝对时间坐标与块交错', svg: tmropeTime },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', afterHeading: /^### 3\.1 Talker/, title: 'Thinker-Talker：hidden 直读双轨', svg: thinkerTalker },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', afterHeading: /^### 3\.2 vocoder/, title: '两代 vocoder：两级 FM vs 一级直达', svg: qwenVocoder },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', afterHeading: /^## 5\. 分层与单流/, title: 'AudioLM 分层 vs GLM-4-Voice 单码本', svg: audiolmGlm },
  { slug: '10-audio-speech/04-speech-llm-and-duplex', afterHeading: /^### 6\.1 形式化/, title: '半双工 vs 全双工：turn 的有与无', svg: duplexForm },
];
