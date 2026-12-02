// Part 5（05-case-studies）场景图：替换各章无语言围栏 ASCII 块 + 主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs / part04.mjs（渐变卡 + feDropShadow
// 软阴影、左名/右值双栏、暖→冷 ramp、朱砂 seal-wash callout、easePulse 缓动脉冲、sig-bar 生长条、三层字级）。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s、sig-cell --i ≤ 2.8、sig-bar --i ≤ 8（fig-check 3.5s 截图时刻语义完整）。
// 数字与机制措辞全部来自章节原文；比例条均带「条长 ∝ …」尺度注。

import { scene, node, edge, zone, cap as kitCap, matrix, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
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

// 朱砂 callout 条（代价 / 陷阱 / 注意）
const sealCallout = (x, y, w, text, h = 26, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });

// 纸面汇总条（公式 / 合计）
const sumBar = (x, y, w, text, h = 26, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { mono: true, size, weight: '650' });

// 左名 / 右值双栏卡（扫读）
const statCard = (UID, g, x, y, w, h, stroke, name, sub, metric, msub, hot = false) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 14}" y="${y + 22}" font-size="13">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub" x="${x + 14}" y="${y + 40}" font-size="9.5">${sub}</text>`);
  if (metric) out.push(`<text class="dia-mono" x="${x + w - 14}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`);
  if (msub) out.push(`<text class="dia-sub dia-mono" x="${x + w - 14}" y="${y + 40}" text-anchor="end" font-size="9">${msub}</text>`);
  return out.join('');
};

// 比例条行：label（左）+ 生长条（∝ value/max）+ 值（右）
const pbar = (UID, { x, y, label, value, max, w, tone = '#c9c4b8', delay = 0, suffix = '', hot = false, labelW = 120, grad = null }) => {
  const bw = Math.max(2, (value / max) * w);
  const fill = grad ? `url(#${UID}-${grad})` : tone;
  return cap(x, y + 11, label, { mono: true, size: 9.5, anchor: 'start', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }) +
    `<rect class="sig-bar" style="--i:${delay.toFixed(2)}" x="${x + labelW}" y="${y}" width="${bw.toFixed(1)}" height="14" rx="3" fill="${fill}"/>` +
    cap(x + labelW + bw + 8, y + 11, `${value}${suffix}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' });
};

// 小芯片（token / 头 / 块）
const chip = (x, y, w, h, text, { fill = '#f3f1ea', stroke = '#c6c0af', color = 'var(--ink)', size = 10.5, mono = true, cls = '', style = '', rx = 7 } = {}) =>
  `<rect class="${cls}" style="${style}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
  `<text class="${mono ? 'dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + size * 0.36}" text-anchor="middle" font-size="${size}" fill="${color}">${text}</text>`;

const SUBS = ['₁', '₂', '₃', '₄', '₅', '₆'];

/* ============================================================
 * 5.1 §5.2（block 0）— iRoPE：48 层 = 12 × 4 层周期
 * RoPE 层 ×3 在 8192 chunk 内打分（相对位移恒 < 8192，RoPE 不出域）；
 * NoPE 层 ×1 全局可见集，score 乘对数温度 m(t)（式 8）补偿长程熵稀释；FFN 与层型正交。
 * ============================================================ */
function llamaIrope() {
  const UID = 'p5ir';
  const body = [gradDefs(UID, [['rope', '#f5efe2', '#ece1cb'], ['nope', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd'], ['op', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'Llama-4 文本侧 48 层 = 12 × 4 层周期：每 4 层里 3 层只看近处、1 层看全部历史', { size: 12, color: 'var(--ink-soft)' }));

  // 左：4 层周期渐变卡
  body.push(gradCard(UID, 'panel', 36, 46, 200, 200, '#cbb98d'));
  body.push(cap(50, 66, '一个 4 层周期（×12）', { size: 10, color: 'var(--ink-faint)' }));
  const ROW_Y = [78, 122, 166, 210];
  ROW_Y.forEach((y, i) => {
    const isNope = i === 3;
    body.push(gradCard(UID, isNope ? 'nope' : 'rope', 50, y, 172, 36, isNope ? '#cf9d92' : '#cbb98d', 8));
    body.push(`<text class="dia-title" x="62" y="${y + 16}" font-size="11.5">${isNope ? 'NoPE 层（不旋转）' : 'RoPE 层（旋转）'}</text>`);
    body.push(`<text class="dia-sub" x="62" y="${y + 30}" font-size="8.5">${isNope ? '看全部历史 · score × m(t)' : '只看最近 8192 个位置'}</text>`);
  });

  // 右：逐层可见集（query 居右端）
  body.push(cap(288, 62, '每层能看到的范围（query 在最右端）', { size: 10.5 }));
  const AX0 = 288, AX1 = 668;
  ROW_Y.forEach((y0, i) => {
    const Y = y0 + 18;
    body.push(`<line class="dia-edge" x1="${AX0}" y1="${Y}" x2="${AX1}" y2="${Y}"/>`);
    const isNope = i === 3;
    if (isNope) {
      body.push(`<rect class="dia-mx-hot sig-cell" style="--i:1.6" x="${AX0}" y="${Y - 5}" width="${AX1 - AX0}" height="10" rx="4"/>`);
      body.push(cap(470, Y - 10, '全部历史（千万级）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
      body.push(easePulse(`M ${AX0} ${Y} H ${AX1}`, 0.8, 2.8));
    } else {
      body.push(`<rect class="dia-mx-hot sig-cell" style="--i:${(i * 0.4).toFixed(1)}" x="${AX1 - 92}" y="${Y - 5}" width="92" height="10" rx="4"/>`);
      body.push(cap(AX1 - 46, Y - 10, '最近 8192', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    }
    body.push(`<circle cx="${AX1}" cy="${Y}" r="3" fill="var(--seal)"/>`);
    body.push(edge([222, Y], [AX0, Y], { pulse: true, dur: 1.8, delay: i * 0.3, uid: UID, eid: i, arrow: false }));
  });
  body.push(cap(288, 112, 'RoPE 层：相对位移恒 < 8192，旋转角度不出训练域', { size: 10 }));
  body.push(cap(288, 250, 'NoPE 层：score × m(t)（式 8 对数温度），补偿长程熵稀释 Δ ≥ ln T', { size: 10 }));

  // 下：FFN 侧（与层型正交）
  body.push(gradCard(UID, 'panel', 36, 268, 648, 76, '#c6c0af'));
  body.push(cap(50, 284, 'FFN 侧与层型正交（式 5/6）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(statCard(UID, 'op', 50, 292, 300, 44, '#aebcd2', 'Scout · 层层 MoE', '16 routed + 1 shared', 'top-1', null));
  body.push(statCard(UID, 'op', 366, 292, 304, 44, '#aebcd2', 'Maverick · 隔层 MoE', '128 routed + 1 shared', 'top-1', null));

  body.push(cap(36, 356, 'Scout 另叠 llama3 式 scaling（factor 16 × original 8192 → 基窗 131072）；Maverick rope_scaling = null', { mono: true, size: 9.5 }));
  return scene(720, 370, body, { label: 'iRoPE：每 4 层周期 3 层 RoPE 只看最近 8192、1 层 NoPE 看全部历史并乘对数温度；FFN 侧 Scout 层层 MoE、Maverick 隔层 MoE' }).svg();
}

/* ============================================================
 * 5.1 §5.3（block 1）— early fusion 多模态
 * image [H,W,3] → patch 14（448² → 1024）→ vision tower（34 层，1408）
 * → pixel_shuffle 0.5（1024 → 256）→ projector → 与文本同一 embedding 空间 → 同一条 residual stream（48 层）
 * ============================================================ */
function llamaEarlyFusion() {
  const UID = 'p5ef';
  const body = [gradDefs(UID, [['data', '#f3f1ea', '#e9e5da'], ['attn', '#f5efe2', '#ece1cb'], ['op', '#ecf0f6', '#dfe6ef'], ['proj', '#f8ebe6', '#f1d8cf'], ['stream', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'early fusion：视觉 tower 在模型内部，图像 token 与文本走同一条流水线', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 12) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 9));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub dia-mono" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('data', 36, 64, 100, 56, '#c6c0af', 'image', '[H, W, 3]', 12);
  card('attn', 192, 64, 172, 56, '#cbb98d', 'vision tower', '34 层 · hidden 1408', 12);
  card('op', 420, 64, 146, 56, '#aebcd2', 'pixel shuffle', 'ratio 0.5 → ×0.25', 12);
  card('proj', 622, 64, 84, 56, '#cf9d92', 'projector', null, 11);
  body.push(cap(164, 56, 'patch 14 → 1024', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(392, 56, '1024 → 256', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(594, 56, '对齐 embedding', { size: 9.5, anchor: 'middle' }));

  body.push(gradCard(UID, 'data', 36, 196, 128, 44, '#c6c0af', 9));
  body.push(`<text class="dia-title" x="100" y="214" text-anchor="middle" font-size="12">文本 token</text>`);
  body.push(`<text class="dia-sub dia-mono" x="100" y="230" text-anchor="middle" font-size="9">text ids</text>`);
  body.push(gradCard(UID, 'stream', 192, 192, 514, 52, '#cbb98d', 9));
  body.push(`<text class="dia-title" x="449" y="212" text-anchor="middle" font-size="13">同一条 residual stream（48 层）</text>`);
  body.push(`<text class="dia-sub" x="449" y="230" text-anchor="middle" font-size="9.5">视觉 token 从第 1 层起与文本互相可见（同一套 attention，含 iRoPE）</text>`);

  body.push(edge([136, 92], [192, 92], { pulse: true, dur: 1.8, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(192, 92, 1, 0));
  body.push(edge([364, 92], [420, 92], { pulse: true, dur: 1.8, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(420, 92, 1, 0));
  body.push(edge([566, 92], [622, 92], { pulse: true, dur: 1.8, delay: 0.6, uid: UID, eid: 2 }));
  body.push(arrowHead(622, 92, 1, 0));
  body.push(edge([664, 120], [664, 192], { pulse: true, dur: 1.8, delay: 0.9, uid: UID, eid: 3, arrow: false }));
  body.push(arrowHead(664, 192, 0, 1));
  body.push(edge([164, 218], [192, 218], { pulse: true, dur: 1.8, delay: 1.1, uid: UID, eid: 4 }));
  body.push(arrowHead(192, 218, 1, 0));

  body.push(sealCallout(36, 262, 648, '代价：448×448 图以 256 token 进流，图像 token 全程付 48 层 FLOPs 与 cache；收益：跨模态交互从浅层开始', 26, 9.5));
  return scene(720, 300, body, { label: 'early fusion：图像经 patch 14、vision tower 34 层、pixel shuffle 0.5、projector 后与文本 token 同一条 48 层 residual stream' }).svg();
}

/* ============================================================
 * 层栈模板：dense 前导 + MoE 主体 + 训练期外挂/控制回路
 * 渐变分区卡 + 左层数条 + 节点卡链 + 缓动脉冲（V3 / GLM-4.6 / K2 共用）
 * ============================================================ */
const ZONE_Y = [62, 156, 284];
const ZONE_H = [84, 118, 84];
const CARD_Y = [94, 192, 316];

function stackFigure(UID, cfg) {
  const body = [gradDefs(UID, [['dense', '#f5efe2', '#ece1cb'], ['moe', '#ecf0f6', '#dfe6ef'], ['seal', '#f8ebe6', '#f1d8cf'], ['attn', '#f5efe2', '#ece1cb'], ['op', '#f0f0f4', '#e4e4ec'], ['proj', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 30, cfg.title, { size: 12.5, color: 'var(--ink-soft)', weight: 600 }));
  body.push(cap(36, 48, cfg.subtitle, { mono: true, size: 10 }));

  for (let r = 0; r < 3; r++) {
    const y = ZONE_Y[r], h = ZONE_H[r];
    const g = r === 0 ? 'dense' : r === 1 ? 'moe' : 'seal';
    const stroke = r === 0 ? '#cbb98d' : r === 1 ? '#aebcd2' : '#cf9d92';
    // 左侧层数条（生长）
    if (r < 2) {
      body.push(`<rect class="sig-bar" style="--i:${(r * 0.4).toFixed(1)}" x="36" y="${y}" width="56" height="${h}" rx="6" fill="${r === 0 ? '#cbb98d' : '#aebcd2'}" opacity="0.85"/>`);
      body.push(cap(64, y + h / 2 + 4, cfg.segCounts[r], { mono: true, size: 12, anchor: 'middle', color: 'var(--ink)' }));
    } else {
      body.push(`<rect x="36" y="${y}" width="56" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="5 4"/>`);
      body.push(cap(64, y + h / 2 + 4, cfg.segCounts[r], { mono: true, size: 12, anchor: 'middle', color: 'var(--seal-deep)' }));
    }
    // 渐变分区卡 + 节点卡链
    body.push(gradCard(UID, g, 160, y, 536, h, stroke, 12));
    body.push(cap(176, y + 20, cfg.zones[r].label, { size: 10, color: r === 2 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    const cards = cfg.rows[r].map((c, i) => {
      const n = node({ id: `${UID}r${r}c${i}`, x: c.x, y: CARD_Y[r], w: c.w, h: 44, role: c.role, title: c.title, sub: c.sub, mono: c.mono ?? false, titleSize: c.titleSize ?? 12.5 });
      body.push(n.svg);
      return n;
    });
    for (let i = 1; i < cards.length; i++) {
      body.push(edge(cards[i - 1], cards[i], { pulse: true, dur: 1.8, delay: r * 0.5 + i * 0.25, uid: UID, eid: `c${r}${i}` }));
    }
    if (cards.length) {
      body.push(edge([92, y + h / 2], cards[0], { pulse: true, dur: 1.6, delay: r * 0.4, uid: UID, eid: `s${r}`, arrow: false }));
    }
    if (cfg.extras?.[r]) body.push(cfg.extras[r]);
  }
  if (cfg.foot) body.push(cap(36, ZONE_Y[2] + ZONE_H[2] + 20, cfg.foot, { size: 10 }));
  return scene(720, 398, body, { label: cfg.aria }).svg();
}

/* ============ 5.2 §3.3 — DeepSeek-V3 层栈（block 0） ============ */
function deepseekV3Stack() {
  return stackFigure('p5v3', {
    title: 'DeepSeek-V3 层栈：61 层 = 3 dense + 58 MoE（+ MTP ×1）',
    subtitle: 'd = 7168 · untied 词表 · 复算合计 ≈ 671.6B ≈ 671B（§3.3）',
    segCounts: ['3 层', '58 层', '×1'],
    zones: [
      { label: '层 1–3 · dense（first_k_dense_replace = 3）' },
      { label: '层 4–61 · MoE ×58（moe_layer_freq = 1）' },
      { label: '训练期外挂 · MTP ×1（D = 1）' },
    ],
    rows: [
      [
        { x: 176, w: 230, role: 'attn', title: 'MLA', sub: 'cache 576 元素/token/层' },
        { x: 446, w: 210, role: 'proj', title: 'SwiGLU FFN', sub: 'd_ff = 18432', mono: true },
      ],
      [
        { x: 176, w: 150, role: 'attn', title: 'MLA', sub: '同 dense 层' },
        { x: 356, w: 170, role: 'op', title: 'router', sub: 'sigmoid · 256 选 8', mono: true },
        { x: 556, w: 130, role: 'proj', title: '256+1 experts', sub: 'd_ff = 2048', mono: true, titleSize: 11.5 },
      ],
      [
        { x: 176, w: 180, role: 'op', title: '拼接投影', sub: '投影 14336 → 7168', mono: true },
        { x: 396, w: 180, role: 'attn', title: '一个完整 block', sub: '共享 Emb / OutHead' },
      ],
    ],
    extras: [
      null,
      matrix({ x: 176, y: 246, n: 1, m: 8, cell: 13, gap: 3, on: () => false, hot: (i, j) => j < 4, warm: (i, j) => j >= 4 }) +
        cap(312, 259, '组限定：8 组选 4 组 → 单 token 目标节点 ≤ 4', { size: 10 }),
      cap(592, 344, '推理可整体弃置', { size: 10, color: 'var(--seal-deep)' }),
    ],
    foot: 'MTP ≈ 0.69B 训练期参与、推理可弃 —— 「训练时多付、推理时收回」；词表侧 2Vd ≈ 1.85B',
    aria: 'DeepSeek-V3 层栈：3 个 dense 前导层、58 个 MoE 层与训练期 MTP 模块的构成',
  });
}

/* ============ 5.4 §4 — GLM-4.6 层栈（block 1） ============ */
function glmStack() {
  return stackFigure('p5g6', {
    title: 'GLM-4.6 层栈：92 层 = 3 dense + 89 MoE（+ MTP ×1）',
    subtitle: 'd = 5120 · GQA g = 12 · 官方 355B/32B 含 MTP、不含词表',
    segCounts: ['3 层', '89 层', '×1'],
    zones: [
      { label: '层 1–3 · dense（first_k_dense_replace = 3）' },
      { label: '层 4–92 · MoE ×89' },
      { label: '训练期外挂 · MTP ×1（整件 MoE 层，D = 1）' },
    ],
    rows: [
      [
        { x: 176, w: 240, role: 'attn', title: 'GQA 96Q/8KV × 128', sub: 'QK-Norm + QKV bias', mono: true, titleSize: 11.5 },
        { x: 456, w: 200, role: 'proj', title: 'SwiGLU FFN', sub: 'd_ff = 12288', mono: true },
      ],
      [
        { x: 176, w: 150, role: 'attn', title: 'GQA', sub: '同 dense 层' },
        { x: 356, w: 170, role: 'op', title: 'router', sub: '160 选 8 · 归一 ×2.5' },
        { x: 556, w: 130, role: 'proj', title: '160+1 experts', sub: 'd_ff = 1536', mono: true, titleSize: 11.5 },
      ],
      [
        { x: 176, w: 180, role: 'op', title: '拼接投影', sub: '投影 10240 → 5120', mono: true },
        { x: 396, w: 190, role: 'attn', title: '完整 MoE 层', sub: '161 expert + attention' },
      ],
    ],
    extras: [
      null,
      cap(176, 259, 'RoPE θ = 10⁶ · partial 0.5（旋 64 维）· rope_scaling = null —— 原生覆盖 202752', { size: 10 }),
      cap(602, 344, '推理可整体弃置', { size: 10, color: 'var(--seal-deep)' }),
    ],
    foot: '词表 151552 × 5120 × 2 ≈ 1.55B 不入官方合计；MTP 弃置后激活 32.4B → 32.0B',
    aria: 'GLM-4.6 层栈：3 个 dense 前导层、89 个 MoE 层与整件 MoE 层构成的 MTP 模块',
  });
}

/* ============ 5.5 §3/§4 — Kimi-K2 层栈（block 0） ============ */
function kimiK2Stack() {
  return stackFigure('p5k2', {
    title: 'Kimi-K2 层栈：61 层 = 1 dense + 60 MoE（+ MuonClip 回路）',
    subtitle: 'd = 7168 · architectures = DeepseekV3ForCausalLM —— 架构类整体复用（§2.3）',
    segCounts: ['1 层', '60 层', 'γ'],
    zones: [
      { label: '层 1 · dense（first_k_dense_replace = 1）' },
      { label: '层 2–61 · MoE ×60' },
      { label: '训练期控制回路 · MuonClip（式 4，非梯度）' },
    ],
    rows: [
      [
        { x: 176, w: 230, role: 'attn', title: 'MLA', sub: 'cache 576 元素/token/层' },
        { x: 446, w: 210, role: 'proj', title: 'SwiGLU FFN', sub: 'd_ff = 18432', mono: true },
      ],
      [
        { x: 176, w: 150, role: 'attn', title: 'MLA', sub: '同 dense 层' },
        { x: 356, w: 170, role: 'op', title: 'router', sub: 'sigmoid · 384 选 8', mono: true },
        { x: 556, w: 130, role: 'proj', title: '384+1 experts', sub: 'd_ff = 2048', mono: true, titleSize: 11.5 },
      ],
      [
        { x: 176, w: 150, role: 'attn', title: '逐头监控 S_max', sub: 'qk-logit 峰值', titleSize: 11.5 },
        { x: 356, w: 170, role: 'op', title: 'γ = min(1, τ/S_max)', sub: 'τ = 100 越阈触发', mono: true, titleSize: 11 },
        { x: 556, w: 130, role: 'proj', title: 'W_Q,W_K × √γ', sub: '步后 · 非梯度', mono: true, titleSize: 11 },
      ],
    ],
    extras: [
      null,
      cap(176, 259, 'n_group = 1：V3 的 8 组选 4 组限定取消 —— 通信拓扑成本的另一个取点（§5）', { size: 10 }),
      null,
    ],
    foot: 'MuonClip 逐头作用于全部 MLA 层、config 无字段：稳定性技术不一定有 config 签名（§4）',
    aria: 'Kimi-K2 层栈：1 个 dense 前导层、60 个 MoE 层，外挂 MuonClip 逐头控制回路',
  });
}

/* ============================================================
 * 5.3 §4.2（block 0）— Qwen3-Next：config → layer_types → 层装配
 * num_hidden_layers 48 + full_attention_interval 4 → layer_types[i] = full (i+1)%4==0 否则 linear
 * → 36 × [GDN → MoE] / 12 × [GatedAttn → MoE]；rope_theta 1e7 只作用于 full 层
 * ============================================================ */
function qwenAssembly() {
  const UID = 'p5qw';
  const body = [gradDefs(UID, [['cfg', '#f3f1ea', '#e9e5da'], ['op', '#ecf0f6', '#dfe6ef'], ['attn', '#f5efe2', '#ece1cb'], ['proj', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'config 两个字段 → 派生 layer_types → modeling 逐层装配', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'cfg', 36, 120, 150, 76, '#c6c0af', 9));
  body.push(`<text class="dia-title dia-mono" x="111" y="150" text-anchor="middle" font-size="13">config.json</text>`);
  body.push(`<text class="dia-sub dia-mono" x="111" y="170" text-anchor="middle" font-size="9.5">48 层 · interval 4</text>`);
  body.push(gradCard(UID, 'op', 248, 120, 160, 76, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="328" y="150" text-anchor="middle" font-size="12.5">layer_types[i]</text>`);
  body.push(`<text class="dia-sub dia-mono" x="328" y="170" text-anchor="middle" font-size="9.5">(i+1)%4==0 → full</text>`);
  body.push(edge([186, 158], [248, 158], { pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(248, 158, 1, 0));

  // 层型序列：12 格 = 3 个周期（linear ×3 + full ×1）
  body.push(cap(36, 224, '层型序列（每 4 层 1 个 full）', { size: 10 }));
  for (let i = 0; i < 12; i++) {
    const full = (i + 1) % 4 === 0;
    body.push(`<rect class="${full ? 'dia-mx-hot sig-cell' : 'dia-mx-warm sig-cell'}" style="--i:${(0.3 + i * 0.12).toFixed(2)}" x="${36 + i * 15}" y="232" width="12" height="13" rx="2.5"/>`);
  }
  body.push(cap(36, 262, '36 linear + 12 full = 48', { mono: true, size: 10 }));
  body.push(cap(36, 290, 'MTP 挂在主干之上，不占 48 层预算（§2.4）', { size: 10 }));

  // 右上：linear 分支
  body.push(gradCard(UID, 'panel', 452, 56, 244, 116, '#cbb98d', 12));
  body.push(cap(468, 76, '36 × linear_attention', { size: 10, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'attn', 468, 92, 104, 60, '#cbb98d', 8));
  body.push(`<text class="dia-title dia-mono" x="520" y="116" text-anchor="middle" font-size="13">GDN</text>`);
  body.push(`<text class="dia-sub dia-mono" x="520" y="134" text-anchor="middle" font-size="9">state 128²</text>`);
  body.push(gradCard(UID, 'proj', 592, 92, 92, 60, '#cf9d92', 8));
  body.push(`<text class="dia-title dia-mono" x="638" y="116" text-anchor="middle" font-size="13">MoE</text>`);
  body.push(`<text class="dia-sub dia-mono" x="638" y="134" text-anchor="middle" font-size="9">512 top-10</text>`);
  body.push(edge([572, 122], [592, 122], { pulse: true, dur: 1.6, delay: 0.7, uid: UID, eid: 1 }));
  body.push(cap(468, 164, 'k:16×128 → v:32×128 · conv 4', { mono: true, size: 9 }));

  // 右下：full 分支
  body.push(gradCard(UID, 'panel', 452, 196, 244, 116, '#cf9d92', 12));
  body.push(cap(468, 216, '12 × full_attention', { size: 10, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'attn', 468, 232, 104, 60, '#cbb98d', 8));
  body.push(`<text class="dia-title" x="520" y="256" text-anchor="middle" font-size="11.5">Gated Attn</text>`);
  body.push(`<text class="dia-sub" x="520" y="274" text-anchor="middle" font-size="9">输出门 · g=8</text>`);
  body.push(gradCard(UID, 'proj', 592, 232, 92, 60, '#cf9d92', 8));
  body.push(`<text class="dia-title dia-mono" x="638" y="256" text-anchor="middle" font-size="13">MoE</text>`);
  body.push(`<text class="dia-sub" x="638" y="274" text-anchor="middle" font-size="9">同上</text>`);
  body.push(edge([572, 262], [592, 262], { pulse: true, dur: 1.6, delay: 0.9, uid: UID, eid: 2 }));
  body.push(cap(468, 304, '16Q/2KV × 256 · RoPE 旋 64 维 · θ = 1e7', { mono: true, size: 9 }));

  body.push(edge([408, 140], [468, 110], { pulse: true, dur: 1.8, delay: 0.25, uid: UID, eid: 3 }));
  body.push(edge([408, 176], [468, 250], { pulse: true, dur: 1.8, delay: 0.45, uid: UID, eid: 4 }));
  body.push(cap(432, 128, '×36', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(436, 214, '×12', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  body.push(cap(36, 330, 'rope_theta = 1e7：所有 full 层共享频率 base；GDN 层不吃 RoPE —— 四件套全部来自前面各章零件箱（§2.4）', { size: 10 }));
  return scene(720, 344, body, { label: 'Qwen3-Next：config 两字段派生 48 项 layer_types，装配 36 个 GDN 层与 12 个 full attention 层' }).svg();
}

/* ============================================================
 * 5.4 §2.1（block 0）— GLM 2021 最小实例：Part A / Part B
 * Part A：x1 [M] x4 [M] x6（双向）；Part B：[s] x2 x3 [s] x5（乱序 span，span 内因果）
 * p1 = 空白地址；p2 = 空内偏移；ℓ 只落 span 内容 token（监督位）
 * ============================================================ */
function glmParts() {
  const UID = 'p5gm';
  const body = [gradDefs(UID, [['data', '#f3f1ea', '#e9e5da'], ['mask', '#f5efe2', '#ece1cb'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 28, 'GLM 最小实例：span 塌缩成 [M] 得 Part A，乱序拼接成 Part B（3.1 §4.3 同例）', { size: 12, color: 'var(--ink-soft)' }));

  // Part A
  body.push(cap(48, 52, 'Part A · 全双向', { size: 11.5, color: 'var(--ink)', weight: 600 }));
  body.push(gradCard(UID, 'panel', 48, 64, 320, 64, '#cbb98d', 12));
  const toksA = ['x₁', '[M]', 'x₄', '[M]', 'x₆'];
  const centersA = [];
  toksA.forEach((t, i) => {
    const x = 58 + i * 66;
    centersA.push(x + 22);
    body.push(chip(x, 78, 44, 34, t, { fill: t === '[M]' ? 'url(#' + UID + '-mask)' : 'url(#' + UID + '-data)', stroke: t === '[M]' ? '#cbb98d' : '#c6c0af', size: 12.5 }));
  });

  body.push(`<line x1="384" y1="44" x2="384" y2="200" stroke="rgb(24 27 32 / 0.28)" stroke-width="1.1" stroke-dasharray="5 6"/>`);

  // Part B
  body.push(cap(398, 52, 'Part B · 乱序 span（span 内因果）', { size: 11.5, color: 'var(--ink)', weight: 600 }));
  body.push(gradCard(UID, 'seal', 396, 64, 188, 64, '#cf9d92', 12));
  body.push(gradCard(UID, 'seal', 594, 64, 122, 64, '#cf9d92', 12));
  const toksB = ['[s]', 'x₂', 'x₃', '[s]', 'x₅'];
  const centersB = [];
  const cardsB = [];
  toksB.forEach((t, i) => {
    const x = 402 + i * 66;
    centersB.push(x + 22);
    const n = node({ id: `b${i}`, x, y: 78, w: 44, h: 34, role: t === '[s]' ? 'cache' : 'data', title: t, mono: true, titleSize: 12.5 });
    cardsB.push(n); body.push(n.svg);
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(cardsB[i], cardsB[i + 1], { pulse: true, dur: 1.4, delay: 0.4 + i * 0.45, uid: UID, eid: i }));
  }
  body.push(cap(490, 143, 'span 1', { size: 9.5, anchor: 'middle' }));
  body.push(cap(655, 143, 'span 2', { size: 9.5, anchor: 'middle' }));

  // 位置/监督 id 行
  const rows = [
    { name: 'p1', a: ['0', '1', '2', '3', '4'], b: ['1', '1', '1', '3', '3'] },
    { name: 'p2', a: ['0', '0', '0', '0', '0'], b: ['0', '1', '2', '0', '1'] },
    { name: 'ℓ', a: ['0', '0', '0', '0', '0'], b: ['0', '1', '1', '0', '1'] },
  ];
  rows.forEach((r, ri) => {
    const y = 162 + ri * 17;
    body.push(cap(36, y, r.name, { mono: true, size: 10 }));
    r.a.forEach((v, i) => body.push(cap(centersA[i], y, v, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink-faint)' })));
    r.b.forEach((v, i) => {
      const hot = r.name === 'ℓ' && v === '1';
      body.push(cap(centersB[i], y, v, { mono: true, size: 10.5, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: hot ? 700 : undefined }));
    });
  });

  body.push(cap(36, 226, 'p1 = 空白地址 · p2 = 空内偏移 · ℓ = 监督位（只落 span 内容 token，3.1 §4.3）', { size: 10 }));
  body.push(sealCallout(36, 238, 648, '同一权重集：Part A 双向理解 + Part B 因果生成；代价 = 564 前向位置换 77 监督位（CLM 的 7.3×，§2.1）', 26, 9.5));
  return scene(720, 276, body, { label: 'GLM：Part A 双向、Part B 乱序 span 因果，p1/p2 二维寻址，ℓ 标记被监督的 span 内容' }).svg();
}

/* ============================================================
 * 5.6 §2.2（block 0）— per-token cache 斜率与 1M 窗整窗数字
 * 五行数字照抄；条长按斜率线性（条长 ∝ KiB/token）；色 = 三条路线 + GLM 对照
 * ============================================================ */
function cacheSlopes() {
  const UID = 'p5cb';
  const body = [gradDefs(UID, [['ink', '#c9c4b8', '#b3ada0'], ['soft', '#cbb98d', '#b3a077'], ['warm', '#cf9d92', '#bd8577'], ['seal', '#c4503f', '#a83228']], true)];
  body.push(cap(36, 30, '每 token cache 斜率（bf16，全量驻留）与 1M 窗整窗数字', { size: 12.5, color: 'var(--ink-soft)', weight: 600 }));
  body.push(cap(180, 56, '斜率（条长 ∝ KiB/token）', { size: 10 }));
  body.push(cap(508, 56, '整窗数字', { size: 10 }));

  const rows = [
    { name: 'GLM-4.6', v: 368, grad: 'ink', main: '@1M → 368 GiB', sub: '声明窗 202752 → 71.1 GiB' },
    { name: 'Llama-4 Scout', v: 192, grad: 'soft', main: '@1M → 192 GiB', sub: '@10M 全量 ≈ 1.9 TiB/序列' },
    { name: 'DeepSeek-V3.2', v: 68.6, grad: 'warm', main: '@1M → 68.6 GiB', sub: '工作窗 131072 → 9.2 GB' },
    { name: 'Qwen3-Next', v: 24, grad: 'seal', main: '@1M → 24 GiB', sub: '+ 36 MiB 定长状态（GDN）' },
    { name: 'Kimi Linear', v: 7.9, grad: 'seal', main: '@1M → 7.9 GiB', sub: '+ 20 MiB 定长（4.4 §7）' },
  ];
  rows.forEach((r, i) => {
    const ym = 84 + i * 42;
    body.push(cap(36, ym - 1, r.name, { mono: true, size: 11.5, color: 'var(--ink)' }));
    body.push(cap(36, ym + 15, `${r.v} KiB/token`, { mono: true, size: 10 }));
    const w = Math.max(2, r.v * 0.82);
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.9).toFixed(1)}" x="180" y="${ym - 8}" width="${w.toFixed(1)}" height="16" rx="4" fill="url(#${UID}-${r.grad})"/>`);
    body.push(cap(508, ym - 1, r.main, { mono: true, size: 11, color: 'var(--ink)' }));
    body.push(cap(508, ym + 15, r.sub, { size: 10 }));
  });

  body.push(`<line x1="36" y1="276" x2="684" y2="276" stroke="var(--rule-soft)" stroke-width="1"/>`);
  const legend = [
    { x: 36, grad: 'ink', text: '纯 GQA（不压斜率）' },
    { x: 172, grad: 'soft', text: 'chunk + NoPE（压可见窗）' },
    { x: 336, grad: 'warm', text: 'MLA + DSA（压斜率 / 压读取）' },
    { x: 530, grad: 'seal', text: 'linear + full hybrid（压层数）' },
  ];
  legend.forEach((l) => {
    body.push(`<rect x="${l.x}" y="285" width="12" height="12" rx="2.5" fill="url(#${UID}-${l.grad})"/>`);
    body.push(cap(l.x + 18, 295, l.text, { size: 10 }));
  });
  return scene(720, 308, body, { label: '五家模型每 token cache 斜率对比：纯 GQA 最大，hybrid 最小，条长按斜率线性' }).svg();
}

/* ============================================================
 * 5.6 §4.2（block 1）— config.json → configuration_*.py → modeling_*.py
 * 三落点：*Attention.forward / *MLP/*MoE block / *Model/*ForCausalLM
 * ============================================================ */
function readingPath() {
  const UID = 'p5rp';
  const body = [gradDefs(UID, [['data', '#f3f1ea', '#e9e5da'], ['op', '#ecf0f6', '#dfe6ef'], ['proj', '#f8ebe6', '#f1d8cf'], ['attn', '#f5efe2', '#ece1cb'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 30, 'config → configuration → modeling：声明值如何成为真实计算图', { size: 12.5, color: 'var(--ink-soft)', weight: 600 }));

  const c1 = node({ id: 'c1', x: 40, y: 64, w: 180, h: 60, role: 'data', title: 'config.json', sub: '声明值', mono: true, titleSize: 13 });
  const c2 = node({ id: 'c2', x: 280, y: 64, w: 200, h: 60, role: 'op', title: 'configuration_*.py', sub: '默认值 + 派生字段', mono: true, titleSize: 12 });
  const c3 = node({ id: 'c3', x: 540, y: 64, w: 166, h: 60, role: 'proj', title: 'modeling_*.py', sub: '真实计算图', mono: true, titleSize: 12.5 });
  body.push(c1.svg, c2.svg, c3.svg);
  body.push(edge(c1, c2, { pulse: true, dur: 1.8, delay: 0, uid: UID, eid: 0 }));
  body.push(edge(c2, c3, { pulse: true, dur: 1.8, delay: 0.3, uid: UID, eid: 1 }));
  body.push(cap(250, 56, '逐字段读入', { size: 10, anchor: 'middle' }));
  body.push(cap(510, 56, '派生（layer_types 等）', { size: 10, anchor: 'middle' }));

  body.push(cap(36, 158, 'modeling_*.py 的三处落点（各配本书实例）', { size: 10.5 }));
  const t1 = node({ id: 't1', x: 36, y: 176, w: 210, h: 80, role: 'attn', title: '*Attention.forward', sub: '投影 shape · RoPE 施加 · cache 读写', mono: true, titleSize: 11.5, subSize: 9.5 });
  const t2 = node({ id: 't2', x: 258, y: 176, w: 210, h: 80, role: 'op', title: '*MLP / *MoE block', sub: '打分 → top-k → 归一 → 加权', mono: true, titleSize: 11.5, subSize: 9.5 });
  const t3 = node({ id: 't3', x: 480, y: 176, w: 210, h: 80, role: 'plain', title: '*Model / *ForCausalLM', sub: '层栈装配 · norm 拓扑 · tying · MTP 挂点', mono: true, titleSize: 11, subSize: 9.5 });
  body.push(t1.svg, t2.svg, t3.svg);
  [t1, t2, t3].forEach((t, i) => {
    body.push(edge(c3, t, { portFrom: c3.bottom, portTo: t.top, pulse: true, dur: 2.0, delay: 0.6 + i * 0.3, uid: UID, eid: `f${i}` }));
  });

  body.push(cap(36, 282, 'shared expert 是否常驻、归一化位置（norm_topk_prob）：config 字段各有代码落点（5.3 §4.3「config 一句话 = 代码三行」）', { size: 10 }));
  return scene(720, 296, body, { label: 'HF 阅读路径：config 声明值经 configuration 派生，落到 modeling 的 attention、MoE、model 三处' }).svg();
}

/* ============================================================
 * 5.1 §3（afterHeading）— GQA-8：KV 头数 64 → 8，cache 同步除 8
 * 70B：L=80、D=128、bf16、T=4096；MHA-64 反事实 vs GQA-8 实装；权重 138 GB 参照。
 * ============================================================ */
function gqaCache() {
  const UID = 'p5gqa';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']], true)];
  body.push(cap(36, 28, 'Llama-2 70B：把 KV 头数从 64 减到 8，cache 与读取带宽同步除 8', { size: 12, color: 'var(--ink-soft)' }));

  body.push(statCard(UID, 'bad', 36, 46, 316, 64, '#cf9d92', 'MHA-64（反事实）', 'H_kv = 64 · 每头独占一对 K/V', '2.5 MiB/token', 'T=4096 单序列 10 GiB', true));
  body.push(statCard(UID, 'ok', 368, 46, 316, 64, '#a9bfa9', 'GQA-8（实装）', 'H_kv = 8 · 8 个 Q 头共享一对', '320 KiB/token', 'T=4096 单序列 1.25 GiB'));

  body.push(cap(36, 140, 'B = 32 并发 cache（条长 ∝ GiB；权重 bf16 ≈ 138 GB 参照）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 150, label: 'MHA-64', value: 320, max: 320, w: 300, grad: 'seal', labelW: 90, suffix: ' GiB', hot: true }));
  body.push(pbar(UID, { x: 36, y: 176, label: 'GQA-8', value: 40, max: 320, w: 300, grad: 'warm', delay: 0.2, labelW: 90, suffix: ' GiB' }));
  body.push(cap(36, 212, 'MHA 下 cache 是权重的约 2.5 倍，GQA-8 把它压到 0.3 倍——旗舰才装得进同一份显存', { size: 9.5 }));

  body.push(sealCallout(36, 228, 648, 'cache 压力 ∝ L·T·B：旗舰 L 翻倍、又是服务成本主承担者，墙先撞到它；式 (1) 里 H_kv 是架构侧唯一能动的因子', 26, 9.5));
  body.push(cap(36, 274, '代价写在表示里：K 侧行空间从 64 份塌到 8 份；GQA-8 质量与 MHA 几乎重合、decode 速度接近 MQA（Pareto 中间点）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 292, body, { label: 'GQA-8 把 KV 头数 64 减到 8：每 token 2.5 MiB 降到 320 KiB，B=32 并发 320 GiB 降到 40 GiB，权重 138 GB 参照' }).svg();
}

/* ============================================================
 * 5.1 §4.1（afterHeading）— vocab 32000 → 128256：代价随规模变号
 * 2Vd：8B 档 1.05B（13.1%）vs 405B 档 4.2B（1.0%）；chars/token 3.17→3.94，token −19.5%。
 * ============================================================ */
function vocabScale() {
  const UID = 'p5vs';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['panel', '#fbf7ef', '#f4ecdd'], ['ok', '#ecf2ec', '#dfe9df']], true)];
  body.push(cap(36, 28, '词表 32000 → 128256：小模型付得多，旗舰几乎免费', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 56, '参数成本 2Vd（占该档总参数，条长 ∝ %）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 66, label: '8B 档', value: 13.1, max: 13.1, w: 200, grad: 'seal', labelW: 70, suffix: '%', hot: true }));
  body.push(cap(36, 96, '2Vd ≈ 1.05B（32K 时 0.26B，净增约 0.79B）', { mono: true, size: 9 }));
  body.push(pbar(UID, { x: 36, y: 110, label: '405B 档', value: 1.0, max: 13.1, w: 200, grad: 'warm', delay: 0.2, labelW: 70, suffix: '%' }));
  body.push(cap(36, 140, '2Vd ≈ 4.2B —— 同一绝对值，占比随 Ld 反比稀释', { mono: true, size: 9 }));

  body.push(gradCard(UID, 'ok', 380, 46, 304, 110, '#a9bfa9'));
  body.push(cap(396, 68, 'token 数收益（与规模无关）', { size: 11, weight: 650 }));
  body.push(cap(396, 90, 'chars/token：3.17 → 3.94', { mono: true, size: 10 }));
  body.push(cap(396, 110, '同一语料 token 数 −19.5%（式 3：T′ ≈ 0.805 T）', { size: 9.5 }));
  body.push(cap(396, 130, '每字符前向 FLOPs：4.5 → 3.8（×10⁹，约 −15%）', { size: 9.5 }));
  body.push(cap(396, 148, '训练 6ND 的 D、decode 串行步数、attention O(T²) 全线打八折', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 176, 648, '命题：词表升级的相对参数代价随规模反比下降——8B 档 13.1% vs 405B 档 1.0%；token 八折收益却与规模无关', 26, 9.5));
  body.push(cap(36, 222, '第三项代价不随规模摊薄：长尾冷启动（稀有 token 的 embedding 行梯度更新更稀）；多语言覆盖是 128K 的主要收益面', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 240, body, { label: '词表升级代价随规模变号：2Vd 占比 8B 档 13.1% 对 405B 档 1.0%，chars/token 3.17 到 3.94 使 token 数减 19.5%' }).svg();
}

/* ============================================================
 * 5.1 §4.2（afterHeading）— base 抬 50 倍：最慢波长罩住窗口
 * λ_max = 2π·base^{(D-2)/D}，D=128；base 1e4 → 5.4e4（窗 2048，1/26）；5e5 → 2.6e6（窗 131072，1/20）。
 * ============================================================ */
function ropeBase() {
  const UID = 'p5rb';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['wave', '#cbb98d', '#b3a077'], ['win', '#c4503f', '#a83228'], ['op', '#ecf0f6', '#dfe6ef']])];
  body.push(cap(36, 28, 'RoPE base 抬 50 倍：最慢通道波长罩住窗口，窗内依然转不完一圈', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    { y: 56, name: 'Llama-1 · base 10⁴', lam: 'λ_max ≈ 5.4×10⁴', win: '窗 2048', ratio: 1 / 26, rt: '窗 / 波长 ≈ 1/26' },
    { y: 130, name: 'Llama-3.1 · base 5×10⁵', lam: 'λ_max ≈ 2.6×10⁶', win: '窗 131072', ratio: 1 / 20, rt: '窗 / 波长 ≈ 1/20' },
  ];
  rows.forEach((r, i) => {
    body.push(gradCard(UID, 'panel', 36, r.y, 648, 60, '#cbb98d'));
    body.push(cap(52, r.y + 20, r.name, { size: 11, weight: 650 }));
    body.push(cap(52, r.y + 38, r.lam, { mono: true, size: 9.5 }));
    // 波长条（示意全长）+ 窗段（按 窗/波长 比例）
    const bx = 300, bw = 300;
    body.push(`<rect x="${bx}" y="${r.y + 16}" width="${bw}" height="14" rx="3" fill="url(#${UID}-wave)" opacity="0.5"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.3).toFixed(1)}" x="${bx}" y="${r.y + 16}" width="${(bw * r.ratio).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-win)"/>`);
    body.push(cap(bx + bw + 12, r.y + 27, r.rt, { mono: true, size: 9 }));
    body.push(cap(bx, r.y + 48, `${r.win}（朱砂段）在波长（赭色全长）内只占一小段——角度不出训练域`, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 208, '条长为示意：赭色 = 最慢通道波长，朱砂段按「窗 / 波长」真实比例绘制', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'op', 36, 222, 648, 40, '#aebcd2'));
  body.push(cap(52, 240, '训练侧配 staged extension：8K 出发分六阶段扩到 128K', { size: 10 }));
  body.push(cap(52, 255, '405B 扩窗预算约 800B tokens——买的是逐段可校验的过程控制，不是 FLOPs 节省', { size: 9, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 274, 648, 'base 抬 50 倍，「窗长 / 最慢波长」比值保持同一量级（1/26 → 1/20）：慢通道角度不出训练域，外推失效被结构性避开', 26, 9.5));
  return scene(720, 312, body, { label: 'RoPE base 从 1e4 到 5e5：最慢波长 5.4e4 到 2.6e6，窗长占比 1/26 到 1/20 保持同量级，配六阶段扩窗' }).svg();
}

/* ============================================================
 * 5.1 §6（afterHeading）— Scout 参数核对：107.7B + 小项 ≈ 109B
 * routed 96.6 + shared 6.0 + attn 3.0 + emb 2.07 + vision 0.8；激活 ≈ 17.2B ≈ 17B。
 * ============================================================ */
function scoutLedger() {
  const UID = 'p5sl';
  const body = [gradDefs(UID, [['routed', '#cbb98d', '#b3a077'], ['shared', '#cf9d92', '#bd8577'], ['attn', '#aebcd2', '#9fb0c6'], ['emb', '#c9c4b8', '#b3ada0'], ['vis', '#c4503f', '#a83228']], true)];
  body.push(cap(36, 28, 'Scout 参数核对：逐项加出 ≈ 107.7B，对 blog 109B 闭合到约 1B 余量', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '总参侧（条长 ∝ B 参数；每 expert 三矩阵 3×5120×8192 ≈ 125.8M）', { size: 9.5 }));

  const rows = [
    { label: 'routed 16×48', v: 96.6, grad: 'routed' },
    { label: 'shared 48', v: 6.0, grad: 'shared' },
    { label: 'attention 48', v: 3.0, grad: 'attn' },
    { label: 'emb + 输出头', v: 2.07, grad: 'emb' },
    { label: 'vision tower', v: 0.8, grad: 'vis' },
  ];
  rows.forEach((r, i) => {
    body.push(pbar(UID, { x: 36, y: 60 + i * 26, label: r.label, value: r.v, max: 96.6, w: 320, grad: r.grad, delay: i * 0.2, labelW: 130, suffix: ' B' }));
  });
  body.push(sumBar(36, 196, 648, '合计 ≈ 107.7B + projector / norm 增益 → blog 109B（余量约 1B）', 26, 10.5));
  body.push(sumBar(36, 230, 648, '激活侧：attn 3.0 + 1 routed + 1 shared（2×6.0）+ emb 2.07 ≈ 17.2B ≈ blog 17B', 26, 10));
  body.push(sealCallout(36, 264, 648, '两个 blog 数字同时对上 = 这套字段读法的自洽性检验；「17B active」可读为文本侧每 token 激活，不含 vision tower', 26, 9.5));
  return scene(720, 302, body, { label: 'Scout 参数核对：routed 96.6B、shared 6.0B、attention 3.0B、词表 2.07B、vision 0.8B 合计 107.7B 对 109B，激活 17.2B 对 17B' }).svg();
}

/* ============================================================
 * 5.2 §3.4（afterHeading）— 2.788M H800 GPU-hours 的三个切分
 * 2664K + 119K + 5K = 2788K；6ND 核对取 2664K → 3.43e14，误用 2788K → 3.27e14（差 5%）。
 * ============================================================ */
function costSplit() {
  const UID = 'p5cs';
  const body = [gradDefs(UID, [['pre', '#cbb98d', '#b3a077'], ['ext', '#aebcd2', '#9fb0c6'], ['post', '#cf9d92', '#bd8577'], ['seal', '#c4503f', '#a83228']], true)];
  body.push(cap(36, 28, 'V3 训练成本 2.788M H800 GPU-hours：三个统计范围别混', { size: 12, color: 'var(--ink-soft)' }));

  // 堆叠条（条长 ∝ K GPU-hours）
  body.push(cap(36, 52, '全训练合计（条长 ∝ K GPU-hours）', { size: 9.5 }));
  const segs = [
    { v: 2664, grad: 'pre', t: 'pre-training 2664K' },
    { v: 119, grad: 'ext', t: 'extension 119K' },
    { v: 5, grad: 'post', t: 'post 5K' },
  ];
  let sx = 36; const scale = 600 / 2788;
  const centers = [];
  segs.forEach((s, i) => {
    const w = s.v * scale;
    centers.push(sx + w / 2);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.3).toFixed(1)}" x="${sx.toFixed(1)}" y="62" width="${w.toFixed(1)}" height="22" rx="3" fill="url(#${UID}-${s.grad})"/>`);
    sx += w;
  });
  // 标签对齐到段：宽段（pre）直接置于其下；细段（extension/post）用引线牵到下方同色块标签，避免映错段
  const labelX = [36, 300, 470];
  segs.forEach((s, i) => {
    if (i > 0) {
      const railY = i === 1 ? 89 : 93;
      body.push(`<path d="M ${centers[i].toFixed(1)} 84 V ${railY} H ${labelX[i] + 6} V 96" fill="none" stroke="rgb(24 27 32 / 0.35)" stroke-width="1"/>`);
    }
    body.push(`<rect x="${labelX[i]}" y="96" width="12" height="12" rx="2.5" fill="url(#${UID}-${s.grad})"/>`);
    body.push(cap(labelX[i] + 18, 106, s.t, { mono: true, size: 9 }));
  });
  body.push(sumBar(36, 120, 648, '2664K + 119K + 5K = 2788K（论文 Table 1 全训练合计，不是 pre-training 单项）', 26, 10));

  body.push(cap(36, 170, '与 14.8T token 核对 6ND：只能取 pre-training 2664K', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 180, label: '取 2664K', value: 3.43, max: 3.43, w: 280, grad: 'pre', labelW: 90, suffix: '×10¹⁴ FLOPS/卡' }));
  body.push(pbar(UID, { x: 36, y: 206, label: '误用 2788K', value: 3.27, max: 3.43, w: 280, grad: 'seal', delay: 0.2, labelW: 90, suffix: '×10¹⁴（差 5%）', hot: true }));
  body.push(sealCallout(36, 236, 648, 'GPU-hours 是算力 × 时间，不是货币；不含数据生产、人力、失败实验与推理基建。转述前先问：全训练还是 pre-training？', 26, 9.5));
  return scene(720, 274, body, { label: 'V3 成本 2788K 等于 2664K 加 119K 加 5K；6ND 核对取 2664K 得 3.43e14，误用 2788K 得 3.27e14 差 5%' }).svg();
}

/* ============================================================
 * 5.2 §3.5（afterHeading）— FP8 细粒度 scaling：outlier 只绑架自己的 block
 * per-tensor amax=6 → 1e-4 小元素归零；128×128 block 各自 amax；E4M3、1×128 tile、online。
 * ============================================================ */
function fp8Blocks() {
  const UID = 'p5fp';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['cell', '#f3f1ea', '#e9e5da'], ['hot', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'FP8 细粒度 scaling：outlier 只抬高自己所在 block 的 scale，其余不受牵连', { size: 12, color: 'var(--ink-soft)' }));

  // 左：per-tensor 被绑架
  body.push(gradCard(UID, 'bad', 36, 46, 316, 150, '#cf9d92'));
  body.push(cap(52, 68, 'per-tensor 单一 scale（被 outlier 绑架）', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++) {
    const hot = r === 1 && c === 5;
    body.push(`<rect x="${52 + c * 36}" y="${80 + r * 26}" width="32" height="22" rx="3" fill="${hot ? 'url(#' + UID + '-hot)' : 'url(#' + UID + '-cell)'}" stroke="${hot ? '#a83228' : '#c6c0af'}" stroke-width="0.8"/>`);
  }
  body.push(cap(52, 192, 'amax = 6 定 scale → 10⁻⁴ 小元素压进 denormal 乃至归零，误差近 100%', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：block 各自 scale
  body.push(gradCard(UID, 'ok', 368, 46, 316, 150, '#a9bfa9'));
  body.push(cap(384, 68, '128×128 block 各自取 amax', { size: 10.5, weight: 650 }));
  for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++) {
    const hot = r === 1 && c === 5;
    const inBlock = (r >= 1 && r <= 2 && c >= 4 && c <= 6);
    body.push(`<rect x="${384 + c * 36}" y="${80 + r * 26}" width="32" height="22" rx="3" fill="${hot ? 'url(#' + UID + '-hot)' : 'url(#' + UID + '-cell)'}" stroke="${inBlock ? '#cbb98d' : '#c6c0af'}" stroke-width="${inBlock ? 1.4 : 0.8}"/>`);
  }
  body.push(cap(384, 192, 'outlier 只抬高自己 block；其余 block 有效精度不受牵连', { size: 8.5 }));

  body.push(sumBar(36, 210, 648, '格式 E4M3（1 符号 + 4 指数 + 3 尾数）· activation 1×128 tile / weight 128×128 block · online amax（不用 delayed）', 26, 9.5));
  body.push(sealCallout(36, 244, 648, '敏感模块豁免：embedding / 输出头 / MoE gate / norm / attention 保持 BF16/FP32；Tensor Core 部分和定期升 FP32 累加', 26, 9.5));
  return scene(720, 282, body, { label: 'FP8 细粒度 scaling：per-tensor 单一 scale 被 outlier 绑架使小元素归零，128×128 block 各自 amax 把影响局域化' }).svg();
}

/* ============================================================
 * 5.2 §3.6（afterHeading）— YaRN f40：32 个旋转通道分三段
 * 11 最快不动 / 12 走 ramp / 9 最慢全压 40 倍；4096×40=163840；mscale ≈1.87；两阶段扩窗 119K。
 * ============================================================ */
function yarnRamp() {
  const UID = 'p5yr';
  const body = [gradDefs(UID, [['fast', '#ecf2ec', '#dfe9df'], ['ramp', '#f5efe2', '#ece1cb'], ['slow', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'YaRN factor 40：32 个旋转通道按频率分三段处理', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 54, '32 个旋转通道（快 → 慢）', { size: 10 }));
  for (let i = 0; i < 32; i++) {
    const g = i < 11 ? 'fast' : i < 23 ? 'ramp' : 'slow';
    const stroke = i < 11 ? '#a9bfa9' : i < 23 ? '#cbb98d' : '#cf9d92';
    body.push(`<rect class="sig-cell" style="--i:${(0.2 + i * 0.06).toFixed(2)}" x="${36 + i * 20}" y="62" width="17" height="26" rx="3" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1"/>`);
  }
  body.push(cap(140, 106, '11 个最快通道：不动', { size: 9.5, anchor: 'middle' }));
  body.push(cap(370, 106, '12 个：走 ramp', { size: 9.5, anchor: 'middle' }));
  body.push(cap(590, 106, '9 个最慢：全压 40 倍', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 122, 648, 56, '#cbb98d'));
  body.push(cap(52, 142, '4096 × 40 = 163840 = max_position_embeddings', { mono: true, size: 10.5 }));
  body.push(cap(52, 160, 'mscale 温度修正：s = 40 时 logits 放大 (0.1 ln 40 + 1)² ≈ 1.87 倍', { size: 9.5 }));
  body.push(cap(52, 174, 'beta_fast 32 / beta_slow 1 的三段 ramp（4.6 §2.3 逐通道拆解）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 192, 648, '训练侧两阶段扩窗：4K → 32K → 128K，占 119K H800 GPU-hours（≈ pre-training 2664K 的 4.5%）', 26, 9.5));
  body.push(cap(36, 238, 'staged extension 买的是逐段可校验的过程控制，不是 FLOPs 节省——这是它在 V3 上的成本量级', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 256, body, { label: 'YaRN f40：32 通道分 11 不动、12 ramp、9 压 40 倍三段，4096×40=163840，mscale 约 1.87，两阶段扩窗 119K' }).svg();
}

/* ============================================================
 * 5.2 §4（afterHeading）— DSA：cache 全量驻留不变，每步只读选中行
 * 576 元素/token 全量驻留；indexer 选 top-2048；decode 144 MB vs 9.2 GB（64×）；sparse-from-dense 两阶段。
 * ============================================================ */
function dsaSparse() {
  const UID = 'p5ds';
  const body = [gradDefs(UID, [['cache', '#f5efe2', '#ece1cb'], ['sel', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd'], ['op', '#ecf0f6', '#dfe6ef'], ['warm', '#cbb98d', '#b3a077']], true)];
  body.push(cap(36, 28, 'DSA：cache 全量驻留不变，每步只读 indexer 选中的 2048 行', { size: 12, color: 'var(--ink-soft)' }));

  // 左：全量 cache  resident + 选中行
  body.push(gradCard(UID, 'cache', 36, 46, 300, 120, '#cbb98d'));
  body.push(cap(52, 66, '61 层 × 576 元素/token 全量驻留', { size: 10 }));
  for (let i = 0; i < 16; i++) {
    const sel = i === 3 || i === 7 || i === 11;
    body.push(`<rect class="${sel ? 'sig-cell' : ''}" style="--i:${(0.3 + i * 0.05).toFixed(2)}" x="${52 + (i % 8) * 34}" y="${80 + Math.floor(i / 8) * 30}" width="30" height="24" rx="3" fill="${sel ? 'url(#' + UID + '-sel)' : 'url(#' + UID + '-cache)'}" stroke="${sel ? '#a83228' : '#cbb98d'}" stroke-width="1"/>`);
  }
  body.push(cap(52, 150, 'indexer 逐 token 打分 → 取 top-2048（朱砂 = 选中行）', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：读取对比
  body.push(cap(368, 62, 'decode 每步主路读取（条长 ∝ MB，@131072）', { size: 9.5 }));
  body.push(pbar(UID, { x: 368, y: 72, label: '全量', value: 9200, max: 9200, w: 200, grad: 'warm', labelW: 60, suffix: ' MB' }));
  body.push(pbar(UID, { x: 368, y: 98, label: 'DSA', value: 144, max: 9200, w: 200, grad: 'sel', delay: 0.2, labelW: 60, suffix: ' MB', hot: true }));
  body.push(cap(368, 130, '9.2 GB → 144 MB（64×）；减的是带宽与 FLOPs，不是 cache 容量', { size: 9 }));

  // 下：sparse-from-dense 两阶段
  body.push(gradCard(UID, 'op', 36, 180, 316, 60, '#aebcd2'));
  body.push(cap(52, 200, '① dense warm-up：冻结主模型、只训 indexer', { size: 9.5 }));
  body.push(cap(52, 216, '目标 = 主模型跨头聚合 attention 分布的 KL 蒸馏', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'op', 368, 180, 316, 60, '#aebcd2'));
  body.push(cap(384, 200, '② 解冻全模型 sparse 续训', { size: 9.5 }));
  body.push(cap(384, 216, 'lr 7.3e-6 · 15000 步 · 每步 480 条 128K ≈ 0.94T token', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(edge([352, 210], [368, 210], { pulse: true, dur: 1.6, delay: 0.5, uid: UID, eid: 0 }));
  body.push(arrowHead(368, 210, 1, 0));
  body.push(sealCallout(36, 252, 648, '起点是 V3.1-Terminus 的 128K dense checkpoint：「免训练稀疏」在这条路线上不成立；质量与 Terminus 各基准持平', 26, 9.5));
  return scene(720, 290, body, { label: 'DSA：576 元素全量驻留，indexer 选 top-2048 行使 decode 读取 9.2 GB 降到 144 MB；sparse-from-dense 两阶段续训' }).svg();
}

/* ============================================================
 * 5.3 §2.1（afterHeading）— GQA 全系化：262K 窗口的前提
 * 235B L=94 H_kv=4 → 188 KiB/token、整窗 47 GiB vs MHA 752 GiB（×16）；8B 144 KiB/token、5.6 GiB。
 * ============================================================ */
function qwenGqa() {
  const UID = 'p5qg';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']], true)];
  body.push(cap(36, 28, 'Qwen2 起全系 GQA：262K 窗口的前提，不是优化', { size: 12, color: 'var(--ink-soft)' }));

  body.push(statCard(UID, 'ok', 36, 46, 316, 64, '#a9bfa9', 'Qwen3-235B（g=16）', 'L=94 · H_kv=4 · 64/4 heads', '188 KiB/token', '整窗 262144 ≈ 47 GiB'));
  body.push(statCard(UID, 'panel', 368, 46, 316, 64, '#cbb98d', 'Qwen3-8B（g=4）', 'L=36 · H_kv=8 · 32/8 heads', '144 KiB/token', '整窗 40960 ≈ 5.6 GiB'));

  body.push(cap(36, 140, '235B 整窗 cache（条长 ∝ GiB，T=262144）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 150, label: 'MHA 反事实', value: 752, max: 752, w: 300, grad: 'seal', labelW: 110, suffix: ' GiB', hot: true }));
  body.push(pbar(UID, { x: 36, y: 176, label: 'GQA-4 实装', value: 47, max: 752, w: 300, grad: 'warm', delay: 0.2, labelW: 110, suffix: ' GiB' }));
  body.push(cap(36, 212, 'MHA 恰乘 g=16 倍——单条序列就超出任何单卡 HBM；GQA 把斜率压到 1/16', { size: 9.5 }));

  body.push(sealCallout(36, 228, 648, '组数逐代收紧：8B 档 g=4 → 旗舰 g=16。模型越大、目标窗越长，KV 侧压缩越激进；decode 读取带宽也同步除 g', 26, 9.5));
  body.push(cap(36, 274, '代价机制同 4.1：g 组共享 = KV 子空间检索自由度除 g，质量端靠 Q/KV 头数总量冗余兜底', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 292, body, { label: 'Qwen GQA 全系化：235B 整窗 47 GiB 对 MHA 反事实 752 GiB，g 从 8B 档 4 收紧到旗舰 16' }).svg();
}

/* ============================================================
 * 5.3 §2.2（afterHeading）— QK-Norm：logit 被结构封顶 ±11.3
 * q,k → RMSNorm → ‖q̂‖=‖k̂‖=√d_k → Cauchy-Schwarz + 旋转保范 → |z| ≤ √128 ≈ 11.3。
 * ============================================================ */
function qkNormBound() {
  const UID = 'p5qn';
  const body = [gradDefs(UID, [['data', '#f3f1ea', '#e9e5da'], ['op', '#ecf0f6', '#dfe6ef'], ['bound', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'QK-Norm：logit 被结构封顶在 ±11.3，与位置差、输入幅度都无关', { size: 12, color: 'var(--ink-soft)' }));

  // 推导链
  const chain = [
    { x: 36, w: 110, g: 'data', t: 'q, k', s: '单头投影输出' },
    { x: 186, w: 130, g: 'op', t: 'RMSNorm', s: '单位增益' },
    { x: 356, w: 150, g: 'op', t: '‖q̂‖ = ‖k̂‖ = √d_k', s: '旋转保范' },
    { x: 546, w: 138, g: 'bound', t: '|z| ≤ √d_k', s: 'Cauchy–Schwarz' },
  ];
  chain.forEach((c, i) => {
    body.push(gradCard(UID, c.g, c.x, 50, c.w, 56, i === 3 ? '#cf9d92' : '#aebcd2', 9));
    body.push(`<text class="dia-title dia-mono" x="${c.x + c.w / 2}" y="74" text-anchor="middle" font-size="11.5">${c.t}</text>`);
    body.push(`<text class="dia-sub" x="${c.x + c.w / 2}" y="92" text-anchor="middle" font-size="9">${c.s}</text>`);
    if (i < 3) {
      const nx = chain[i + 1].x;
      body.push(edge([c.x + c.w, 78], [nx, 78], { pulse: true, dur: 1.6, delay: i * 0.3, uid: UID, eid: i }));
      body.push(arrowHead(nx, 78, 1, 0));
    }
  });
  body.push(cap(36, 128, 'd_k = 128 → 全部 logit 落在 [−11.3, 11.3]：softmax 饱和区被结构性排除，不再依赖训练运气', { size: 10 }));

  // 两条路线对照
  body.push(gradCard(UID, 'ok', 36, 142, 316, 76, '#a9bfa9'));
  body.push(cap(52, 162, 'QK-Norm（Qwen3 / Gemma 3）', { size: 10.5, weight: 650 }));
  body.push(cap(52, 180, 'logit 算之前归一化输入', { size: 9.5 }));
  body.push(cap(52, 196, '幅度信息从 score 拿掉，score 完全由方向（夹角）决定', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bound', 368, 142, 316, 76, '#cf9d92'));
  body.push(cap(384, 162, 'soft-capping（Gemma 2 独占）', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(384, 180, 'logit 算之后压形状 c·tanh(z/c)', { size: 9.5 }));
  body.push(cap(384, 196, '保留 ‖q‖·‖k‖ 相对大小再截断，尾部梯度衰减', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 232, 648, '换掉的是 bias 的逐通道常数位移自由度（RMSNorm 无 re-centering，均值方向信息移除）；bias 参数本身微不足道（235B 每层 9216 个）', 26, 9.5));
  body.push(cap(36, 278, '实质：把「logit 稳定」从可学参数手里收归结构。带可学增益时上界如何变化，留作练习 2', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 296, body, { label: 'QK-Norm 推导链：q k 经 RMSNorm 与旋转保范由 Cauchy-Schwarz 得 logit 上界根号 d_k 约 11.3，对照 soft-capping' }).svg();
}

/* ============================================================
 * 5.3 §2.3（afterHeading）— upcycling 四步：复制 → shuffle → 切片 → 50% 重初始化
 * 源 Qwen2-7B（3584/28层/18944）；57B total / 14B active；router 从零。
 * ============================================================ */
function upcycleSteps() {
  const UID = 'p5uc';
  const body = [gradDefs(UID, [['s1', '#f3f1ea', '#e9e5da'], ['s2', '#f5efe2', '#ece1cb'], ['s3', '#ecf0f6', '#dfe6ef'], ['s4', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'upcycling：从 dense checkpoint 移植 MoE 权重的四步（Qwen2-57B-A14B）', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    { x: 36, g: 's1', n: '① 复制', d: 'FFN 复制 ⌈n·h_E/h_FFN⌉ 份', s: '保证可切出 n 个 expert 总宽' },
    { x: 200, g: 's2', n: '② shuffle', d: '每份拷贝沿中间维 shuffle', s: '逐拷贝不同，保证多样性' },
    { x: 364, g: 's3', n: '③ 切片', d: '切出 n 个 expert', s: '丢弃剩余维度' },
    { x: 528, g: 's4', n: '④ 重初始化', d: '每个 expert 50% 参数随机重置', s: '另一半继承 dense 值' },
  ];
  steps.forEach((st, i) => {
    body.push(gradCard(UID, st.g, st.x, 50, 146, 92, i === 3 ? '#cf9d92' : '#cbb98d', 9));
    body.push(`<text class="dia-title" x="${st.x + 14}" y="72" font-size="12">${st.n}</text>`);
    body.push(`<text class="dia-sub" x="${st.x + 14}" y="92" font-size="9">${st.d}</text>`);
    body.push(`<text class="dia-sub" x="${st.x + 14}" y="108" font-size="8.5" fill="var(--ink-faint)">${st.s}</text>`);
    if (i < 3) {
      body.push(edge([st.x + 146, 96], [steps[i + 1].x, 96], { pulse: true, dur: 1.6, delay: i * 0.35, uid: UID, eid: i }));
      body.push(arrowHead(steps[i + 1].x, 96, 1, 0));
    }
  });
  body.push(cap(36, 162, 'router 打分投影不继承任何旧权重，随机初始化；attention 与 embedding 与源逐项同 shape，直接继承', { size: 9.5 }));

  body.push(gradCard(UID, 'panel', 36, 176, 648, 52, '#cbb98d'));
  body.push(cap(52, 196, '源模型明文：report §2.2.3「Qwen2-57B-A14B is upscaled from Qwen2-7B」', { size: 10 }));
  body.push(cap(52, 214, 'shape 互证：57B-A14B = hidden 3584 / 28 层 / FFN 18944，与 Qwen2-7B 逐项一致（Qwen1.5-32B 是 5120/64/27392）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 242, 648, '对称性在初始化时刻就人为打破：shuffle 使各 expert 拿不同切片，50% 重初始化再去掉切片内一半相关性——不是朴素拷贝', 26, 9.5));
  body.push(cap(36, 288, '数字：57B total / 14B active。归属纠正：旗舰级实例是 Qwen2，非 Moonlight（论文全文 0 次提及 upcycling）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 306, body, { label: 'upcycling 四步：复制、shuffle、切片、50% 重初始化，源为 Qwen2-7B，router 从零，对称性初始化时打破' }).svg();
}

/* ============================================================
 * 5.3 §3（afterHeading）— vocab 151936：压缩率换 token，参数占比随规模稀释
 * 151643 + 26 = 151936；T = B/ρ_tok 反比；2Vd ≈ 1.24B：8B 15% → 235B 0.5% → Next 0.8%。
 * ============================================================ */
function qwenVocab() {
  const UID = 'p5qv';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['panel', '#fbf7ef', '#f4ecdd'], ['op', '#ecf0f6', '#dfe6ef']], true)];
  body.push(cap(36, 28, 'vocab 151936：压缩率换 token 数，参数占比随规模稀释', { size: 12, color: 'var(--ink-soft)' }));

  // 左：压缩率反比
  body.push(gradCard(UID, 'panel', 36, 46, 316, 116, '#cbb98d'));
  body.push(cap(52, 66, 'T = B / ρ_tok（token 数与压缩率严格反比）', { size: 10 }));
  body.push(cap(52, 88, '800 MB 语料：', { size: 9.5 }));
  body.push(cap(52, 106, '4 bytes/token → 2 亿 token', { mono: true, size: 9.5 }));
  body.push(cap(52, 124, '2 bytes/token → 4 亿 token（翻倍）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 146, 'byte fallback 保底：CJK 字符 3 字节，词表覆盖不到按 3 byte token', { size: 8, color: 'var(--ink-faint)' }));

  // 右：2Vd 占比稀释
  body.push(cap(368, 62, '词表参数 2Vd ≈ 1.24B（d=4096，条长 ∝ 占比%）', { size: 9.5 }));
  body.push(pbar(UID, { x: 368, y: 72, label: '8B 档', value: 15, max: 15, w: 180, grad: 'seal', labelW: 70, suffix: '%', hot: true }));
  body.push(pbar(UID, { x: 368, y: 98, label: '235B 档', value: 0.5, max: 15, w: 180, grad: 'warm', delay: 0.2, labelW: 70, suffix: '%' }));
  body.push(pbar(UID, { x: 368, y: 124, label: 'Next d=2048', value: 0.8, max: 15, w: 180, grad: 'warm', delay: 0.4, labelW: 70, suffix: '%' }));
  body.push(cap(368, 156, 'Next 词表参数降到约 0.62B；多语言大词表是小模型奢侈、旗舰零头', { size: 8.5 }));

  body.push(sumBar(36, 176, 648, '151643 条目 + 26 特殊 token = 151936（向上 padding 对齐）；四代同一 byte-level BPE tokenizer', 26, 9.5));
  body.push(sealCallout(36, 210, 648, '输出头每 token 2Vd ≈ 1.24 GFLOPs + 对 V 的 softmax，约占整机前向 8%；初始 loss 地板 ln 151936 ≈ 11.9', 26, 9.5));
  body.push(cap(36, 256, '收益：同一文本 T 下降、训练 6ND 的 D 下降；非拉丁文字收益最陡（拉丁 fallback 下界 1 token/字符，CJK 是 3）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 274, body, { label: 'Qwen vocab 151936：压缩率反比换 token 数，2Vd 占比 8B 档 15% 稀释到 235B 档 0.5%，输出头约占前向 8%' }).svg();
}

/* ============================================================
 * 5.4 §2.2（afterHeading）— 退化角：m=1、span=后缀 → prefix-LM
 * p1 恒等于唯一空白地址（无信息），p2 退化为后缀内偏移；RoPE 是更优参数化。
 * ============================================================ */
function degenerateCorner() {
  const UID = 'p5dc';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#f8ebe6', '#f1d8cf'], ['op', '#ecf0f6', '#dfe6ef'], ['data', '#f3f1ea', '#e9e5da']])];
  body.push(cap(36, 28, '2D 位置编码的退出：服务形态落在 GLM objective 的退化角上', { size: 12, color: 'var(--ink-soft)' }));

  // 左：一般 GLM
  body.push(gradCard(UID, 'panel', 36, 46, 300, 110, '#cbb98d'));
  body.push(cap(52, 66, '一般 GLM（多空白）', { size: 10.5, weight: 650 }));
  body.push(cap(52, 88, 'p1 = 空白地址（在填哪个空）', { size: 9.5 }));
  body.push(cap(52, 106, 'p2 = 空内偏移（空内第几个）', { size: 9.5 }));
  body.push(cap(52, 128, '两维都有信息载荷', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 146, '理解 + 生成同体', { size: 9, color: 'var(--ink-faint)' }));

  body.push(edge([336, 100], [384, 100], { pulse: true, dur: 1.8, delay: 0.3, uid: UID, eid: 0 }));
  body.push(arrowHead(384, 100, 1, 0));
  body.push(cap(360, 90, 'm=1', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 116, 'span=后缀', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 右：退化角
  body.push(gradCard(UID, 'seal', 384, 46, 300, 110, '#cf9d92'));
  body.push(cap(400, 66, '退化角 = prefix-LM（对话服务）', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(400, 88, 'p1 恒等于唯一空白地址 → 无信息', { size: 9.5 }));
  body.push(cap(400, 106, 'p2 = 后缀内偏移 = CLM 位置', { size: 9.5 }));
  body.push(cap(400, 128, '给定 prompt、自回归续写', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(400, 146, '位置需求与 CLM 完全相同', { size: 9, color: 'var(--ink-faint)' }));

  // RoPE 更优
  body.push(gradCard(UID, 'op', 36, 170, 648, 52, '#aebcd2'));
  body.push(cap(52, 190, 'RoPE 是该需求的更优参数化：① score 只依赖位置差（相对性）② 不需要查表参数 ③ 外推代价可算', { size: 9.5 }));
  body.push(cap(52, 208, 'config 痕迹：2D 位置字段缺席、rope_theta = 10⁶ 出现——「退化角成为主用法」的序列化证据', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 236, 648, '边界：config 只能证明架构件退出，证明不了 objective 退出——blank infilling 是数据侧构造，在 config 里不留字段', 26, 9.5));
  return scene(720, 274, body, { label: 'GLM 退化角：m=1 span=后缀时退化为 prefix-LM，p1 无信息 p2 等于 CLM 位置，RoPE 更优，config 只证架构件退出' }).svg();
}

/* ============================================================
 * 5.4 §2.4（afterHeading）— θ=1e6 + partial 0.5：λ_max≈4.1M 原生罩住 202752
 * GQA g=12：368 KiB/token、71.1 GiB vs MHA 854 GiB；rope_scaling=null。
 * ============================================================ */
function glmNative() {
  const UID = 'p5gn';
  const body = [gradDefs(UID, [['wave', '#cbb98d', '#b3a077'], ['win', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']], true)];
  body.push(cap(36, 28, 'GLM-4.6：θ=10⁶ + partial 0.5，λ_max ≈ 4.1M 原生罩住 202752 窗', { size: 12, color: 'var(--ink-soft)' }));

  // 波长 vs 窗
  body.push(cap(36, 54, '最慢旋转通道波长（旋 64 维，条长为示意；朱砂段按 窗/波长 真实比例）', { size: 9.5 }));
  body.push(`<rect x="36" y="62" width="560" height="16" rx="3" fill="url(#${UID}-wave)" opacity="0.5"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="36" y="62" width="${(560 * 0.05).toFixed(1)}" height="16" rx="3" fill="url(#${UID}-win)"/>`);
  body.push(cap(608, 74, '窗 202752', { mono: true, size: 9 }));
  body.push(cap(36, 96, 'λ_max ≈ 4.1×10⁶，窗口占最慢波长约 5.0%；rope_scaling = null → 原生覆盖成立', { size: 9.5 }));
  body.push(cap(36, 114, '对照 DeepSeek-V3：θ=10⁴ 必须外挂 YaRN factor 40 才到 163840', { size: 9, color: 'var(--ink-faint)' }));

  // GQA cache
  body.push(cap(36, 142, 'GQA g=12 整窗 cache（条长 ∝ GiB，T=202752）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 152, label: 'MHA 反事实', value: 854, max: 854, w: 300, grad: 'seal', labelW: 110, suffix: ' GiB', hot: true }));
  body.push(pbar(UID, { x: 36, y: 178, label: 'GQA-12 实装', value: 71.1, max: 854, w: 300, grad: 'warm', delay: 0.2, labelW: 110, suffix: ' GiB' }));
  body.push(cap(36, 214, '每 token 368 KiB；g=12 介于 Llama-3.1-70B（g=8）与 Qwen3-235B（g=16）之间', { size: 9.5 }));

  body.push(sealCallout(36, 230, 648, '200K 级窗口同样把 GQA 从优化变成前提；partial 0.5 与 V3 的 64/192 同刻度不同处境——GLM 纯 GQA 无 MLA 吸收需求', 26, 9.5));
  return scene(720, 268, body, { label: 'GLM-4.6 原生覆盖：θ=1e6 partial 0.5 使 λ_max 约 4.1M 罩住 202752 窗占 5%，GQA g=12 整窗 71.1 GiB 对 MHA 854 GiB' }).svg();
}

/* ============================================================
 * 5.4 §3（afterHeading）— 无 paper 怎么读：四步
 * config diff 定架构（4.5→4.6 仅 ctx；4.6→4.7 零差异）；前代 report 定数字；旁证标日期；配方不断言。
 * ============================================================ */
function noPaperSteps() {
  const UID = 'p5np';
  const body = [gradDefs(UID, [['s1', '#f3f1ea', '#e9e5da'], ['s2', '#f5efe2', '#ece1cb'], ['s3', '#ecf0f6', '#dfe6ef'], ['s4', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, '无 paper 模型怎么读：GLM-4.6/4.7 示范的四步', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    { x: 36, g: 's1', n: '① 拉 config diff', d: '与最近前代逐字段对照', s: '4.5→4.6 仅 ctx；4.6→4.7 零差异' },
    { x: 200, g: 's2', n: '② 找前代 report', d: '参数/配方数字引前代', s: '355B/32B 以结构一致为前提' },
    { x: 364, g: 's3', n: '③ 旁证标日期', d: 'model card / API 旁证', s: '全部标日期、按 [W] 降级' },
    { x: 528, g: 's4', n: '④ 配方不断言', d: '训练配方类断言', s: '无 paper 时不做' },
  ];
  steps.forEach((st, i) => {
    body.push(gradCard(UID, st.g, st.x, 50, 146, 92, i === 3 ? '#cf9d92' : '#cbb98d', 9));
    body.push(`<text class="dia-title" x="${st.x + 14}" y="72" font-size="11.5">${st.n}</text>`);
    body.push(`<text class="dia-sub" x="${st.x + 14}" y="92" font-size="9">${st.d}</text>`);
    body.push(`<text class="dia-sub" x="${st.x + 14}" y="108" font-size="8" fill="var(--ink-faint)">${st.s}</text>`);
    if (i < 3) {
      body.push(edge([st.x + 146, 96], [steps[i + 1].x, 96], { pulse: true, dur: 1.6, delay: i * 0.35, uid: UID, eid: i }));
      body.push(arrowHead(steps[i + 1].x, 96, 1, 0));
    }
  });

  body.push(gradCard(UID, 'panel', 36, 156, 648, 52, '#cbb98d'));
  body.push(cap(52, 176, '事实样式：GLM-4.6 README 只有 58 行——0 个参数数字、5 个链接指向 GLM-4.5 资源', { size: 10 }));
  body.push(cap(52, 194, 'GLM-4.7 连 arXiv 条目都没有；能力宣称引 OpenRouter 旁证（ctx 标称 204800，标日期）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 222, 648, '「新模型发布即有新事实源」的直觉在迭代线上不成立——发布物的信息量要用行数与指针数衡量', 26, 9.5));
  body.push(cap(36, 268, '数值断言要么落到 config（架构字段），要么落到 4.5 report（参数与配方）；5.6 把同一流程展开成通用 checklist', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 286, body, { label: '无 paper 四步：config diff 定架构、前代 report 定数字、旁证标日期降级、配方不断言；README 58 行 0 数字' }).svg();
}

/* ============================================================
 * 5.4 §4（afterHeading）— 355.2B 闭合复算：残差 0.2B 反证两个字段
 * experts 341.9 + attn 12.7 + dense 0.57 + router 0.07 = 355.2 vs 官方 355（0.06%）。
 * ============================================================ */
function glmClosure() {
  const UID = 'p5gc';
  const body = [gradDefs(UID, [['exp', '#cbb98d', '#b3a077'], ['attn', '#aebcd2', '#9fb0c6'], ['dense', '#c9c4b8', '#b3ada0'], ['router', '#cf9d92', '#bd8577'], ['seal', '#c4503f', '#a83228']], true)];
  body.push(cap(36, 28, 'GLM-4.6 参数复算：355.2B 对官方 355B 闭合到 0.06%，反证两个未单列字段', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '式 (4) 四个分项（条长 ∝ B 参数；含 MTP、不含词表）', { size: 9.5 }));

  const rows = [
    { label: 'experts 90×161', v: 341.9, grad: 'exp' },
    { label: 'attention 93', v: 12.7, grad: 'attn' },
    { label: 'dense FFN 3', v: 0.57, grad: 'dense' },
    { label: 'router 90', v: 0.07, grad: 'router' },
  ];
  rows.forEach((r, i) => {
    body.push(pbar(UID, { x: 36, y: 60 + i * 26, label: r.label, value: r.v, max: 341.9, w: 320, grad: r.grad, delay: i * 0.2, labelW: 130, suffix: ' B' }));
  });
  body.push(sumBar(36, 172, 648, '合计 ≈ 355.2B vs 官方 355B：残差 0.2B（约 0.06%）= QKV bias 1.3M + norm 增益 + MTP 拼接小项', 26, 10));
  body.push(cap(36, 216, '闭合反证：shared expert 与 routed 同宽 1536（否则总和溢出 355B）、MTP 恰为一层；词表 2Vd ≈ 1.55B 不入合计', { size: 9.5 }));
  body.push(sumBar(36, 228, 648, '激活侧 ≈ 32.4B ≈ 官方 32B；推理弃置 MTP 后 ≈ 32.0B', 26, 10));
  body.push(sealCallout(36, 262, 648, '反面提醒：漏读 dense FFN 与 MTP 字段会留下不超过 4.9B 的「无归属残差」（复算 ≈4.5B）——两字段都在 config 里，补读后收敛到 0.2B', 26, 9.5));
  return scene(720, 300, body, { label: 'GLM-4.6 闭合复算：experts 341.9B、attention 12.7B、dense 0.57B、router 0.07B 合计 355.2B 对 355B 残差 0.06%，激活 32.4B' }).svg();
}

/* ============================================================
 * 5.5 §2.2（afterHeading）— MuonClip：逐头监控 logit 峰值，越阈缩回阈值
 * S_max^h = max z；γ = min(1, τ/S_max)，τ=100；W_QC,W_KC ×√γ、W_QR ×γ、共享 W_KR 不动；步后非梯度。
 * ============================================================ */
function muonClip() {
  const UID = 'p5mc';
  const body = [gradDefs(UID, [['mon', '#f5efe2', '#ece1cb'], ['gamma', '#ecf0f6', '#dfe6ef'], ['apply', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'MuonClip = Muon + QK-clip：逐头监控 logit 峰值，越阈就把参数缩回阈值', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    { x: 36, w: 170, g: 'mon', t: '逐头监控 S_max', s: 'batch 内 logit 峰值', stroke: '#cbb98d' },
    { x: 250, w: 180, g: 'gamma', t: 'γ = min(1, τ/S_max)', s: 'τ = 100 越阈触发', stroke: '#aebcd2' },
    { x: 474, w: 210, g: 'apply', t: '步后缩放参数', s: 'W_QC,W_KC ×√γ · W_QR ×γ', stroke: '#cf9d92' },
  ];
  cards.forEach((c, i) => {
    body.push(gradCard(UID, c.g, c.x, 50, c.w, 64, c.stroke, 9));
    body.push(`<text class="dia-title dia-mono" x="${c.x + c.w / 2}" y="76" text-anchor="middle" font-size="11.5">${c.t}</text>`);
    body.push(`<text class="dia-sub" x="${c.x + c.w / 2}" y="96" text-anchor="middle" font-size="9">${c.s}</text>`);
    if (i < 2) {
      body.push(edge([c.x + c.w, 82], [cards[i + 1].x, 82], { pulse: true, dur: 1.6, delay: i * 0.3, uid: UID, eid: i }));
      body.push(arrowHead(cards[i + 1].x, 82, 1, 0));
    }
  });
  // 控制回路（虚线返回，非梯度）
  const back = 'M 579 114 V 138 H 121 V 114';
  body.push(`<path class="dia-edge dash" d="${back}"/>`);
  body.push(easePulse(back, 0.9, 2.2));
  body.push(arrowHead(121, 114, 0, -1));
  body.push(cap(36, 158, '共享 W_KR 不动：位置项 γ 只能整个压在逐头 q^R 上（共享件按头缩放会串扰其余头）；回路步后生效、非梯度', { size: 9 }));

  body.push(sumBar(36, 170, 648, '例：某头峰值 200、τ=100 → γ=1/2，内容侧两因子各乘约 0.707 → 该头总分恰好压回 100', 26, 9.5));
  body.push(sumBar(36, 204, 648, '触发曲线：前 70k 步 12.7% 的头被触发 → 其后全部峰值低于阈值 → 控制器自退役', 26, 9.5));
  body.push(cap(36, 244, '稳态不是不动点而是贴壁振荡（极限环），与 aux-loss-free 偏置结构相同；QK-Norm 不适用 MLA（K 由共享 latent 重建、无物化 K 可归一）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 256, 648, 'config 无 QK-Norm / soft-capping 字段——稳定性技术不一定有 config 签名；MuonClip 作用在训练循环的权重上', 26, 9.5));
  return scene(720, 294, body, { label: 'MuonClip 控制回路：逐头监控 S_max，γ=min(1,τ/S_max) 步后缩放 W_QC W_KC 根号γ、W_QR γ、共享 W_KR 不动，τ=100，70k 步后自退役' }).svg();
}

/* ============================================================
 * 5.5 §2.4（afterHeading）— Kimi Linear：20 KDA + 7 full，cache 只剩层数比
 * 27 层（前 24 严格 3:1 + 第 27 层 full）；KDA 定长 20 MiB；1M 整窗 7.9 GiB vs 全 MLA 30.4 GiB（−75%）。
 * ============================================================ */
function kimiLinear() {
  const UID = 'p5kl';
  const body = [gradDefs(UID, [['kda', '#ecf0f6', '#dfe6ef'], ['full', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']], true)];
  body.push(cap(36, 28, 'Kimi Linear：20 KDA + 7 full，cache −75% 就是层数比 7/27', { size: 12, color: 'var(--ink-soft)' }));

  // 27 层条
  body.push(cap(36, 52, '27 层 hybrid（前 24 层严格 3:1，第 27 层额外加一个 full）', { size: 9.5 }));
  for (let i = 0; i < 27; i++) {
    const isFull = (i < 24 && (i + 1) % 4 === 0) || i === 26;
    body.push(`<rect class="sig-cell" style="--i:${(0.2 + i * 0.05).toFixed(2)}" x="${36 + i * 24}" y="60" width="21" height="26" rx="3" fill="url(#${UID}-${isFull ? 'full' : 'kda'})" stroke="${isFull ? '#cf9d92' : '#aebcd2'}" stroke-width="1"/>`);
  }
  body.push(cap(150, 104, 'KDA（定长状态，与 T 无关）', { size: 9, anchor: 'middle' }));
  body.push(cap(560, 104, 'full = MLA + NoPE（付斜率）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // cache 对比
  body.push(cap(36, 132, '1M 上下文整窗 cache（条长 ∝ GiB）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 142, label: '全 MLA 反事实', value: 30.4, max: 30.4, w: 300, grad: 'warm', labelW: 120, suffix: ' GiB' }));
  body.push(pbar(UID, { x: 36, y: 168, label: 'Kimi Linear', value: 7.9, max: 30.4, w: 300, grad: 'seal', delay: 0.2, labelW: 120, suffix: ' GiB', hot: true }));
  body.push(cap(36, 204, '20 KDA 层合计 20 MiB 定长 + 7 full 层每 token 7.9 KiB；读取比值约 3.9× 且随 T 拉大，decode 吞吐 6.3×', { size: 9.5 }));

  body.push(sealCallout(36, 220, 648, '1M 窗口的成本结构不允许全量 full attention——hybrid 是把窗口推进一位数量级的结构条件；full 层 NoPE 因 KDA 已破位置对称', 26, 9.5));
  body.push(cap(36, 266, '训练两档勿混：公平对照 1.4T tokens / 发布档 5.7T tokens（对齐 Moonlight）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 284, body, { label: 'Kimi Linear 27 层 20 KDA 加 7 full，1M 整窗 7.9 GiB 对全 MLA 30.4 GiB，cache 减 75% 等于层数比，decode 6.3 倍' }).svg();
}

/* ============================================================
 * 5.5 §3.2（afterHeading）— heads 128→64：省投影与打分，cache 一分不省
 * attention 187M→101.1M/层；cache 576 元素（512+64）不变；68.6 KiB/token、9.2 GB @131072。
 * ============================================================ */
function k2Heads() {
  const UID = 'p5kh';
  const body = [gradDefs(UID, [['save', '#ecf2ec', '#dfe9df'], ['keep', '#f5efe2', '#ece1cb'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'K2 heads 128 → 64：省的是投影与打分，cache 一分不省', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'save', 36, 46, 316, 116, '#a9bfa9'));
  body.push(cap(52, 68, '省下来的（heads 减半）', { size: 11, weight: 650 }));
  body.push(cap(52, 90, 'attention 每层 187M → 101.1M', { mono: true, size: 10 }));
  body.push(cap(52, 110, 'q/o 投影参数减半', { size: 9.5 }));
  body.push(cap(52, 128, 'score 侧计算 FLOPs 减半', { size: 9.5 }));
  body.push(cap(52, 148, 'num_attention_heads：128 → 64', { mono: true, size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'keep', 368, 46, 316, 116, '#cbb98d'));
  body.push(cap(384, 68, '没省的（MLA cache 与头数无关）', { size: 11, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(384, 90, 'cache 576 元素/token/层 = 512 + 64', { mono: true, size: 10 }));
  body.push(cap(384, 110, '每 token 68.6 KiB（61 层）', { size: 9.5 }));
  body.push(cap(384, 128, 'T=131072 整窗 ≈ 9.2 GB（与 V3 同）', { size: 9.5 }));
  body.push(cap(384, 148, 'decode 每步把 9.2 GB 完整读一遍', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 176, 648, 'MLA cache 由 latent 秩（512）与 rope 维（64）决定，与 head 数解耦——heads 减半不省 cache', 26, 10));
  body.push(cap(36, 220, '要压每步读取，只有两条结构路线：', { size: 10 }));
  body.push(gradCard(UID, 'panel', 36, 230, 316, 44, '#cbb98d'));
  body.push(cap(52, 248, '压层数 / 行数：hybrid', { size: 10 }));
  body.push(cap(52, 264, 'Kimi Linear / K3（4.4 §7）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'panel', 368, 230, 316, 44, '#cbb98d'));
  body.push(cap(384, 248, '压每步读取：稀疏检索 DSA', { size: 10 }));
  body.push(cap(384, 264, 'DeepSeek-V3.2（4.2 §6 / 5.2 §4）', { size: 8.5, color: 'var(--ink-faint)' }));
  return scene(720, 288, body, { label: 'K2 heads 128 到 64 省 attention 187M 到 101.1M 与 score FLOPs，但 MLA cache 576 元素不变整窗 9.2 GB，压读取靠 hybrid 或 DSA' }).svg();
}

/* ============================================================
 * 5.6 §2.1（afterHeading）— 五家全勤 MoE：服务认激活，容量认总参
 * ρ 谱 15.6→9.0→5.5→3.75→3.7%；FLOPs 倍数 8.5/17.9/28.6/46.6/56×；TC = 6N_act D + 2N_act Q。
 * ============================================================ */
function moeConverge() {
  const UID = 'p5mv';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['panel', '#fbf7ef', '#f4ecdd']], true)];
  body.push(cap(36, 28, '五家全勤 MoE：服务成本认激活参数，容量认总参数', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'TC = 6·N_act·D（训练）+ 2·N_act·Q（推理）；loss 由 N_tot 与数据摊薄，不进 FLOPs 目标', 26, 10));

  body.push(cap(36, 92, '激活比 ρ 谱（条长 ∝ %）与等总参 dense 的 per-token FLOPs 倍数 N_e/(k+K_s)', { size: 9.5 }));
  const rows = [
    { name: 'Llama-4 Scout', rho: 15.6, mult: '8.5×' },
    { name: 'GLM-4.6', rho: 9.0, mult: '17.9×' },
    { name: 'DeepSeek-V3.2', rho: 5.5, mult: '28.6×' },
    { name: 'Qwen3-Next', rho: 3.75, mult: '46.6×' },
    { name: 'Kimi K3', rho: 3.7, mult: '56×' },
  ];
  rows.forEach((r, i) => {
    const y = 102 + i * 26;
    body.push(cap(36, y + 11, r.name, { mono: true, size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.3).toFixed(1)}" x="170" y="${y}" width="${(r.rho / 15.6 * 240).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-${i === 0 ? 'warm' : 'seal'})"/>`);
    body.push(cap(170 + (r.rho / 15.6 * 240) + 8, y + 11, `${r.rho}%`, { mono: true, size: 9.5 }));
    body.push(cap(560, y + 11, `FLOPs ${r.mult}`, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  });
  body.push(cap(36, 244, 'Q 越大的服务方，最优解越把 N_tot/N_act 拉大——不是某家偏好，是式 (1) 在大 Q 下的唯一方向', { size: 9.5 }));
  body.push(sealCallout(36, 258, 648, '式 (1) 只给方向；三个工程旋钮每家自己填：router 均衡机制、前导 dense 层端点（V3/GLM 取 3、K2 取 1）、all-to-all 通信', 26, 9.5));
  return scene(720, 296, body, { label: '五家 MoE 收敛：激活比 15.6 到 3.7 percent，FLOPs 倍数 8.5 到 56 倍，TC 只认激活参数，三个工程旋钮各家自填' }).svg();
}

/* ============================================================
 * 5.6 §2.3（afterHeading）— MTP：接受率 85–90%，每前向多产 ~1.85–1.9 token
 * α = 1−D_TV；E = (1−α^{γ+1})/(1−α)，γ=1 → E=1+α；无损 min(1,p/q)；三家明装。
 * ============================================================ */
function mtpAccept() {
  const UID = 'p5mt';
  const body = [gradDefs(UID, [['data', '#f3f1ea', '#e9e5da'], ['op', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'MTP 普及：接受率 85–90%，每前向多产约 1.85–1.9 个 token', { size: 12, color: 'var(--ink-soft)' }));

  // 接受率 → 期望产出
  body.push(gradCard(UID, 'data', 36, 50, 200, 60, '#c6c0af', 9));
  body.push(`<text class="dia-title dia-mono" x="136" y="74" text-anchor="middle" font-size="12">α = 1 − D_TV(p, q)</text>`);
  body.push(`<text class="dia-sub" x="136" y="94" text-anchor="middle" font-size="9">逐位置接受率</text>`);
  body.push(gradCard(UID, 'op', 280, 50, 220, 60, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="390" y="74" text-anchor="middle" font-size="11.5">E = (1−α^(γ+1))/(1−α)</text>`);
  body.push(`<text class="dia-sub" x="390" y="94" text-anchor="middle" font-size="9">γ=1（D=1）→ E = 1 + α</text>`);
  body.push(gradCard(UID, 'ok', 544, 50, 140, 60, '#a9bfa9', 9));
  body.push(`<text class="dia-title dia-mono" x="614" y="74" text-anchor="middle" font-size="12">≈ 1.85–1.9</text>`);
  body.push(`<text class="dia-sub" x="614" y="94" text-anchor="middle" font-size="9">token/前向 · 1.8× TPS</text>`);
  body.push(edge([236, 80], [280, 80], { pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(280, 80, 1, 0));
  body.push(edge([500, 80], [544, 80], { pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(544, 80, 1, 0));
  body.push(cap(36, 130, 'V3 实测第二 token 接受率 85–90%；例 α=0.87 → E=1.87。无损：接受规则 min(1, p(x)/q(x)) 保证输出分布精确等于 p', { size: 9.5 }));

  // 三家明装
  body.push(cap(36, 156, '公开列装三家（草稿零额外成本 + 无损 + 正交，任何谱系都能后挂）', { size: 10 }));
  const inst = [
    { x: 36, t: 'DeepSeek V3 起', s: 'D=1，[A]' },
    { x: 250, t: 'Qwen3-Next', s: 'model card 列装，[W]' },
    { x: 464, t: 'GLM-4.5/4.6', s: '整件 MoE 层（161 expert）' },
  ];
  inst.forEach((c) => {
    body.push(gradCard(UID, 'panel', c.x, 166, 200, 52, '#cbb98d', 9));
    body.push(`<text class="dia-title" x="${c.x + 14}" y="188" font-size="11">${c.t}</text>`);
    body.push(`<text class="dia-sub" x="${c.x + 14}" y="206" font-size="8.5">${c.s}</text>`);
  });
  body.push(sealCallout(36, 232, 648, 'Llama-4 与 K2/K3 的 config / report 均无 MTP 签名——「无签名」不等于不存在，只等于公开证据边界到此为止', 26, 9.5));
  body.push(cap(36, 278, '是否已挂以各家 config / report 签名为准，不以传闻为准；MTP 挂主干之上不占层数预算，与全部架构轴正交', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 296, body, { label: 'MTP 接受率 α=1−D_TV 期望产出 E=1+α 约 1.85 到 1.9 token 每前向 1.8 倍 TPS，无损规则 min(1,p/q)，三家明装' }).svg();
}

/* ============ 注册表（既有 replacesBlock 序号不动） ============ */
export const FIGURES = [
  { slug: '05-case-studies/01-llama-lineage', replacesBlock: 0, title: 'iRoPE：12 × 4 层周期与可见集分工', svg: llamaIrope },
  { slug: '05-case-studies/01-llama-lineage', replacesBlock: 1, title: 'early fusion：视觉 token 进同一条 residual stream', svg: llamaEarlyFusion },
  { slug: '05-case-studies/02-deepseek', replacesBlock: 0, title: 'DeepSeek-V3 层栈：3 dense + 58 MoE + MTP', svg: deepseekV3Stack },
  { slug: '05-case-studies/03-qwen', replacesBlock: 0, title: 'Qwen3-Next：config → layer_types → 层装配', svg: qwenAssembly },
  { slug: '05-case-studies/04-glm', replacesBlock: 0, title: 'GLM objective：Part A / Part B 最小实例', svg: glmParts },
  { slug: '05-case-studies/04-glm', replacesBlock: 1, title: 'GLM-4.6 层栈：3 dense + 89 MoE + MTP', svg: glmStack },
  { slug: '05-case-studies/05-kimi-moonshot', replacesBlock: 0, title: 'Kimi-K2 层栈：1 dense + 60 MoE + MuonClip', svg: kimiK2Stack },
  { slug: '05-case-studies/06-cross-lab-comparison', replacesBlock: 0, title: '五家 cache 斜率与 1M 窗整窗数字', svg: cacheSlopes },
  { slug: '05-case-studies/06-cross-lab-comparison', replacesBlock: 1, title: 'config → configuration → modeling 阅读路径', svg: readingPath },
  // ---- 主要节补图（afterHeading 精确命中一行）----
  { slug: '05-case-studies/01-llama-lineage', afterHeading: /^## 3\. Llama-2/, title: 'GQA-8：KV 头数 64→8，cache 同步除 8', svg: gqaCache },
  { slug: '05-case-studies/01-llama-lineage', afterHeading: /^### 4\.1 /, title: 'vocab 128K：代价随规模变号', svg: vocabScale },
  { slug: '05-case-studies/01-llama-lineage', afterHeading: /^### 4\.2 /, title: 'RoPE base 抬 50 倍：最慢波长罩住窗口', svg: ropeBase },
  { slug: '05-case-studies/01-llama-lineage', afterHeading: /^## 6\. /, title: 'Scout 参数核对：107.7B ≈ 109B、激活 ≈ 17B', svg: scoutLedger },
  { slug: '05-case-studies/02-deepseek', afterHeading: /^### 3\.4 /, title: '2.788M GPU-hours 的三个切分', svg: costSplit },
  { slug: '05-case-studies/02-deepseek', afterHeading: /^### 3\.5 /, title: 'FP8 细粒度 scaling：outlier 只绑架自己的 block', svg: fp8Blocks },
  { slug: '05-case-studies/02-deepseek', afterHeading: /^### 3\.6 /, title: 'YaRN f40：32 通道分三段', svg: yarnRamp },
  { slug: '05-case-studies/02-deepseek', afterHeading: /^## 4\. /, title: 'DSA：cache 全量驻留，每步只读选中行', svg: dsaSparse },
  { slug: '05-case-studies/03-qwen', afterHeading: /^### 2\.1 /, title: 'GQA 全系化：262K 窗口的前提', svg: qwenGqa },
  { slug: '05-case-studies/03-qwen', afterHeading: /^### 2\.2 /, title: 'QK-Norm：logit 结构封顶 ±11.3', svg: qkNormBound },
  { slug: '05-case-studies/03-qwen', afterHeading: /^### 2\.3 /, title: 'upcycling 四步：复制→shuffle→切片→重初始化', svg: upcycleSteps },
  { slug: '05-case-studies/03-qwen', afterHeading: /^## 3\. /, title: 'vocab 151936：压缩率换 token，占比随规模稀释', svg: qwenVocab },
  { slug: '05-case-studies/04-glm', afterHeading: /^### 2\.2 /, title: '退化角：m=1、span=后缀 → prefix-LM', svg: degenerateCorner },
  { slug: '05-case-studies/04-glm', afterHeading: /^### 2\.4 /, title: 'θ=1e6 + partial 0.5：原生罩住 202752', svg: glmNative },
  { slug: '05-case-studies/04-glm', afterHeading: /^## 3\. /, title: '无 paper 怎么读：四步', svg: noPaperSteps },
  { slug: '05-case-studies/04-glm', afterHeading: /^## 4\. /, title: '355.2B 闭合复算：残差 0.06% 反证字段', svg: glmClosure },
  { slug: '05-case-studies/05-kimi-moonshot', afterHeading: /^### 2\.2 MuonClip/, title: 'MuonClip：越阈把参数缩回阈值', svg: muonClip },
  { slug: '05-case-studies/05-kimi-moonshot', afterHeading: /^### 2\.4 /, title: 'Kimi Linear：20 KDA + 7 full，cache 只剩层数比', svg: kimiLinear },
  { slug: '05-case-studies/05-kimi-moonshot', afterHeading: /^### 3\.2 /, title: 'heads 128→64：省投影与打分，不省 cache', svg: k2Heads },
  { slug: '05-case-studies/06-cross-lab-comparison', afterHeading: /^### 2\.1 /, title: '五家全勤 MoE：服务认激活，容量认总参', svg: moeConverge },
  { slug: '05-case-studies/06-cross-lab-comparison', afterHeading: /^### 2\.3 /, title: 'MTP：接受率 85–90%，每前向多产 ~1.9 token', svg: mtpAccept },
];