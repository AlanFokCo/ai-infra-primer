// training Part 3（03-loss-functions）场景图：替换 ASCII 块 + 为无图主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言对齐试点 gpu-p02.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 固定 id；所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。
// 内容（数字/shape/机制）源自章节；条按真比例或显式尺度注。

import { scene, edge, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse。
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）。fill 可传入朱砂色，与灰色轴箭头区分。
const arrowHead = (x, y, dx, dy, fill = 'rgb(24 27 32 / 0.45)') => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="${fill}"/>`;
};

// 渐变 defs + 软阴影。
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 设计化 callout（朱砂 wash）取代密集 monospace dump。
const sealCallout = (x, y, w, h, lines) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size: 9.5, color: 'var(--seal-deep)' })));
  return out.join('');
};
const sunkBand = (x, y, w, h, lines) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size: 10, weight: '650' })));
  return out.join('');
};

/* ============================================================
 * 3.1 §1（block 0）— CE 数据流：shape 讲解 + V 维放大 + mask
 * ============================================================ */
function cePipeline() {
  const UID = 't3a';
  const body = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e9e6dc'], ['proj', '#ecf0f6', '#dfe6ef'], ['op', '#f0f0f4', '#e4e4ec'], ['warm', '#f5efe2', '#ece2cc'], ['res', '#f9eeea', '#f1dcd4']]));

  body.push(cap(36, 28, '训练侧 CE 数据流：logits 在词表维 V 上放大，mask 只挑监督位置、不省计算', { size: 12, color: 'var(--ink-soft)' }));

  // 主链（左栏渐变卡，纵向缓动脉冲）
  const CX = 168, CW = 224, CH = 46;
  const chain = [
    ['data', 52, 'H [B, T, d]', '隐状态（d = model width）'],
    ['proj', 116, 'LM 头 matmul', 'W_out [d, V]'],
    ['data', 180, 'logits z [B, T, V]', '未归一化（文档写明）'],
    ['op', 244, '行内 logsumexp', '式 (3) · autocast 下 fp32'],
    ['data', 308, '逐 token ℓ [B, T]', '−z_y + logsumexp(z)'],
    ['res', 372, 'L 标量', '式 (2)：Σ m·ℓ / N_tok'],
  ];
  const ports = [];
  chain.forEach(([g, y, title, sub], i) => {
    const x = CX - CW / 2;
    body.push(gradCard(UID, g, x, y, CW, CH, g === 'res' ? '#cf9d92' : g === 'proj' ? '#aebcd2' : g === 'op' ? '#b6b6c4' : '#c6c0af'));
    body.push(cap(CX, y + 19, title, { mono: true, size: 12, anchor: 'middle', weight: '650' }));
    body.push(cap(CX, y + 36, sub, { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
    ports.push([CX, y, y + CH]);
    if (i > 0) {
      const prevBottom = ports[i - 1][2];
      const d = `M ${CX} ${prevBottom} V ${y}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.25, 1.2));
      body.push(arrowHead(CX, y, 0, 1));
    }
  });

  // 右栏代价徽标（左名/右值双栏扫读，朱砂强调 V 维放大）
  body.push(gradCard(UID, 'warm', 330, 116, 354, 46, '#cbb98d'));
  body.push(cap(346, 135, '输出头投影 FLOPs', { size: 10.5, weight: '650' }));
  body.push(cap(668, 135, '2·B·T·d·V', { mono: true, size: 11, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(346, 152, 'V = 128256 放大的第一站', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'warm', 330, 180, 354, 46, '#cbb98d'));
  body.push(cap(346, 199, 'logits 字节（bf16）', { size: 10.5, weight: '650' }));
  body.push(cap(668, 199, '2·B·T·V', { mono: true, size: 11, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(346, 216, 'B=8、T=4096 → 7.83 GiB；不物化版本见 1.2 §10', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'op', 330, 244, 354, 46, '#b6b6c4'));
  body.push(cap(346, 263, '这一段保持 fp32', { size: 10.5, weight: '650' }));
  body.push(cap(668, 263, 'save 按 4 字节', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(346, 280, 'autocast 把 softmax / CE 类留在 fp32（§3）', { size: 9, color: 'var(--ink-faint)' }));

  // mask 侧入（ℓ → L 之间）
  body.push(gradCard(UID, 'warm', 330, 343, 200, 40, '#cbb98d'));
  body.push(cap(430, 360, 'mask m [B, T]', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(430, 375, 'prompt 段不计（models 8.3）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  const md = 'M 330 363 H 176';
  body.push(`<path class="dia-edge dash" d="${md}"/>`);
  body.push(arrowHead(176, 363, -1, 0));
  body.push(cap(204, 357, '⊙', { mono: true, size: 13, anchor: 'middle' }));

  body.push(sealCallout(36, 436, 648, 26, ['屏蔽的是监督，不是计算：被 mask 的位置照常前向、照常产生 logits，只是不进式 (2)']));
  body.push(cap(36, 480, 'mean 按未屏蔽数归一：4 条序列 × 4096 位置 × 屏蔽一半 → 分母 N_tok = 8192', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 494, body, { label: 'CE 数据流：隐状态经 LM 头投影为 logits（2BTdV FLOPs、2BTV 字节，V=128256 放大），行内 logsumexp（fp32）后得逐 token 损失，mask 侧入后归约为标量 L；屏蔽监督不屏蔽计算，mean 按未屏蔽数 N_tok 归一' }).svg();
}

/* ============================================================
 * 3.1 §2（afterHeading）— logsumexp 数值稳定：max 减法
 * ============================================================ */
function logsumexpStable() {
  const UID = 't3b';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'logsumexp 数值稳定：先减去行内最大值 m，exp 永不溢出（式 3）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：直接算 exp 的溢出天花板（数轴）
  body.push(gradCard(UID, 'bad', 36, 52, 316, 150, '#cf9d92'));
  body.push(cap(52, 74, '直接算 exp(z)：撞上数值天花板', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  // 数轴 z: 0..96 映射 x 52..336
  const zx = (z) => 52 + (z / 96) * 284;
  body.push(`<line class="dia-edge strong" x1="52" y1="120" x2="336" y2="120"/>`);
  body.push(arrowHead(336, 120, 1, 0));
  body.push(cap(340, 124, 'z', { mono: true, size: 9 }));
  [[11, 'fp16 顶'], [88, 'fp32/bf16 顶']].forEach(([z, lab]) => {
    body.push(`<line class="dia-edge" x1="${zx(z)}" y1="114" x2="${zx(z)}" y2="126"/>`);
    body.push(cap(zx(z), 140, lab, { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(cap(zx(z), 152, `z≈${z}`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(`<rect x="${zx(88)}" y="112" width="${336 - zx(88)}" height="16" rx="3" fill="url(#${UID}-seal)" opacity="0.8"/>`);
  body.push(cap(52, 176, 'e⁸⁸ ≈ 1.7×10³⁸，fp32 上限约 3.4×10³⁸', { mono: true, size: 8.5 }));
  body.push(cap(52, 190, 'fp16 更早：上限 65504，z≈11 即溢出', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：先减 m（两行条形，max→0）
  body.push(gradCard(UID, 'ok', 368, 52, 316, 150, '#a9bfa9'));
  body.push(cap(384, 74, '先减行内最大值 m：每项落回 (0, 1]', { size: 11, weight: '650' }));
  const heights = [34, 22, 14, 8, 4];
  const bx = 392;
  heights.forEach((h, i) => {
    body.push(`<rect x="${bx + i * 30}" y="${118 - h}" width="22" height="${h}" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.7"/>`);
  });
  body.push(cap(bx + 11, 128, 'm', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(560, 100, '减 m', { size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge strong" d="M 548 110 H 572"/>`);
  body.push(arrowHead(572, 110, 1, 0));
  // 右条与左条真比例（同乘 e^{−m}，最大项 = 1）：[34,22,14,8,4] × 12/34。
  [12, 7.8, 4.9, 2.8, 1.4].forEach((nh, i) => {
    body.push(`<rect x="${580 + i * 20}" y="${118 - nh}" width="14" height="${nh}" rx="2" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.7"/>`);
  });
  body.push(cap(384, 150, '最大值恰为 0，和夹在 [1, V]；右条与左条同比例（最大项 = 1）', { size: 8.5 }));
  body.push(cap(384, 164, '取 log ∈ [0, log V]；下溢为 0 的项本就趋零，无害', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 190, 'logsumexp = m + log Σ e^(z−m)，永不溢出', { mono: true, size: 9, weight: '650' }));

  // 底：确定区间 + 量级
  body.push(sunkBand(36, 218, 648, 26, ['logsumexp 被限制在 [m, m + log V]：V = 128256 时 log V ≈ 11.8，余量只有十几个 nat']));
  body.push(cap(36, 268, '与 attention softmax（models 2.3 §4）是同一技巧的对偶：那边在概率域逐行归一，这边在 log 域操作、不物化概率', { size: 9.5 }));
  body.push(cap(36, 286, '共用平移不变性；式 (3) 对 z_j 求导回到 p_j，与 −z_y 合成 1.2 式 (5) 的 p − e_y', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 300, 648, 26, ['混合精度下这一段不是 bf16：autocast 保持 fp32，所以 §3 显存里 log_softmax 的 save 按 4 字节计']));

  return scene(720, 340, body, { label: 'logsumexp 稳定：直接算 exp 在 fp16 z≈11、fp32 z≈88 溢出；先减行内最大值 m 使每项落回 (0,1]、和夹在 [1,V]、log∈[0,log V]，logsumexp∈[m,m+log V]，V=128256 时 log V≈11.8；与 attention softmax 对偶，求导回 p_j' }).svg();
}

/* ============================================================
 * 3.1 §3（afterHeading）— fused/chunked CE 显存：8BTV vs 2McV
 * ============================================================ */
function fusedMemory() {
  const UID = 't3c';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#eef1f4', '#e2e7ec'], ['c', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'fused CE 显存：朴素路径 8BTV vs 分块 2M_cV —— 块长就是显存旋钮（真比例，16 px = 1 GiB）', { size: 12, color: 'var(--ink-soft)' }));

  // 堆叠条（真比例 16px/GiB）：B=1 / B=8 / FLCE
  const U = 16, X = 150;
  const rows = [
    ['B=1 朴素', [[0.98, 'a'], [1.96, 'b'], [0.98, 'c']], 3.91, 64],
    ['B=8 朴素', [[7.83, 'a'], [15.66, 'b'], [7.83, 'c']], 31.31, 106],
    ['FLCE 分块', [[0.49, 'seal']], 0.49, 148],
  ];
  rows.forEach(([lab, segs, total, y]) => {
    body.push(cap(140, y + 12, lab, { size: 9.5, anchor: 'end', weight: '650' }));
    let cx = X;
    segs.forEach(([v, g], i) => {
      const w = v * U;
      body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${cx}" y="${y}" width="${w}" height="16" rx="2" fill="url(#${UID}-${g})"/>`);
      cx += w;
    });
    body.push(cap(cx + 8, y + 12, `${total} GiB`, { mono: true, size: 9.5, color: lab.includes('FLCE') ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: '650' }));
  });
  // 图例
  const leg = [['bf16 logits 2BTV', 'a'], ['fp32 save 4BTV', 'b'], ['梯度 buffer 2BTV', 'c']];
  let lx = 150;
  leg.forEach(([t, g]) => {
    body.push(`<rect x="${lx}" y="176" width="12" height="12" rx="2" fill="url(#${UID}-${g})"/>`);
    body.push(cap(lx + 16, 186, t, { size: 8.5 }));
    lx += 16 + t.length * 8.5 + 24;
  });
  body.push(cap(150, 206, 'FLCE 增量峰值 2M_cV = 0.49 GiB，与 B 无关（M_c = 2048，Liger 典型块长）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 220, 648, 26, ['B=8 省下约 31 GiB ≈ 一张 H100 80GB 显存的近四成；峰值从 O(BTV) 压到 O(M_cV)']));

  // 分块机制 strip
  body.push(cap(36, 270, '分块机制（1.2 §10）：logits 永不全量物化', { size: 10.5, weight: '650' }));
  const steps = ['分块投影', '块内 logsumexp', '逐块 loss 与 p−e_y 梯度'];
  let sx = 36;
  steps.forEach((t, i) => {
    const w = 150;
    body.push(gradCard(UID, 'ok', sx, 282, w, 34, '#a9bfa9', 8));
    body.push(cap(sx + w / 2, 303, t, { size: 9.5, anchor: 'middle' }));
    if (i < 2) { body.push(`<path class="dia-edge strong" d="M ${sx + w} 299 H ${sx + w + 20}"/>`); body.push(arrowHead(sx + w + 20, 299, 1, 0)); body.push(easePulse(`M ${sx + w} 299 H ${sx + w + 20}`, 0.3 + i * 0.3, 1.1)); }
    sx += w + 20;
  });
  body.push(cap(540, 303, '桌上只放当前这一叠', { size: 9, color: 'var(--ink-faint)' }));

  // 三处接口分工
  body.push(cap(36, 344, '三处生产接口各管一段（不互斥，可叠加）', { size: 10.5, weight: '650' }));
  const ifs = [
    ['torch', '语义基准', ['reduction / mask /', 'label_smoothing 以 docstring 为准']],
    ['Liger', '单卡显存', ['不吃 logits，吃隐状态+头权重', 'O(BTV)→O(M_cV)']],
    ['Megatron', '词表切分', ['V 维随 TP 分片；3 次 [B,T]', 'all-reduce，通信与 V 无关']],
  ];
  ifs.forEach(([name, role, lines], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'b', x, 356, 206, 62, '#aebcd2'));
    body.push(cap(x + 12, 376, name, { mono: true, size: 11, weight: '650' }));
    body.push(cap(x + 194, 376, role, { size: 9.5, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
    body.push(cap(x + 12, 394, lines[0], { size: 8 }));
    body.push(cap(x + 12, 408, lines[1], { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 440, 'FLOPs 不省（反向仍是两处 matmul）；省的是显存与访存。Liger 实测：吞吐 +20% / 显存 −60% [A]', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 456, body, { label: 'fused CE 显存真比例条：B=1 朴素 3.91 GiB、B=8 朴素 31.31 GiB（bf16 logits+fp32 save+梯度 buffer 堆叠）vs FLCE 分块 0.49 GiB 与 B 无关；省约 31 GiB≈H100 四成；分块投影→块内 logsumexp→逐块梯度；torch 语义/Liger 单卡显存/Megatron 词表切分三接口；FLOPs 不省' }).svg();
}

/* ============================================================
 * 3.1 §4（afterHeading）— label smoothing：削峰 + 有限制动
 * ============================================================ */
function labelSmoothing() {
  const UID = 't3d';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'label smoothing：目标峰削掉一成，把推压终点从无穷远收到有限置信度（ε = 0.1）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：目标分布改写（one-hot vs smoothed）
  body.push(gradCard(UID, 'warm', 36, 52, 316, 130, '#cbb98d'));
  body.push(cap(52, 74, '目标分布：one-hot → 混合均匀', { size: 10.5, weight: '650' }));
  // one-hot spike
  body.push(`<rect x="60" y="92" width="26" height="60" rx="3" fill="url(#${UID}-seal)"/>`);
  for (let i = 1; i < 8; i++) body.push(`<rect x="${60 + i * 30}" y="151" width="22" height="1" rx="0.5" fill="#c9c4b8"/>`);
  body.push(cap(73, 166, '目标=1', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(200, 110, '→', { size: 14, anchor: 'middle' }));
  // smoothed
  body.push(`<rect x="232" y="98" width="26" height="54" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d"/>`);
  for (let i = 1; i < 5; i++) body.push(`<rect x="${232 + i * 22}" y="151" width="16" height="1" rx="0.5" fill="#cbb98d"/>`);
  body.push(cap(245, 166, '0.9', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(52, 176, '其余 128255 位各分到 ε/V < 百万分之一；短条是基线刻痕，非真比例', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：梯度变号点（数轴 p_y 0..1）
  body.push(gradCard(UID, 'ok', 368, 52, 316, 130, '#a9bfa9'));
  body.push(cap(384, 74, '目标位梯度在哪里归零', { size: 10.5, weight: '650' }));
  const px = (p) => 392 + p * 248;
  body.push(`<line class="dia-edge strong" x1="392" y1="118" x2="660" y2="118"/>`);
  body.push(arrowHead(660, 118, 1, 0));
  body.push(cap(664, 122, 'p_y', { mono: true, size: 8.5 }));
  body.push(cap(px(0), 132, '0', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(px(1), 132, '1', { mono: true, size: 8, anchor: 'middle' }));
  // LS brake at 0.9
  body.push(`<circle cx="${px(0.9)}" cy="118" r="5" fill="var(--seal)"/>`);
  body.push(cap(px(0.9), 104, 'LS 制动点 ≈0.9', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  // naive at 1
  body.push(`<circle cx="${px(1)}" cy="118" r="5" fill="none" stroke="var(--ink-soft)" stroke-width="1.6"/>`);
  body.push(cap(px(1), 148, '朴素 CE 只在 1 归零', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(384, 170, '梯度 p_y − (1−ε+ε/V) 在 0.9 变号；朴素 p_y − 1 推到底', { size: 8.5 }));

  // 底：有限 gap + 地板
  body.push(sunkBand(36, 198, 648, 26, ['最优 logit gap ≈ log(V(1−ε)/ε) ≈ 14.0 nats（有限常数）；loss 地板抬到 H(q\') ≈ 1.50 nats']));
  body.push(sealCallout(36, 236, 648, 26, ['开了 LS 的曲线与没开的不能直接比 loss 绝对值——地板不同；公开 LLM 预训练配方披露中无 LS']));
  body.push(cap(36, 282, '家族对照：LS 改目标分布，focal loss 改逐样本梯度权重 (1−p_t)^γ；LLM 每 token 都计梯度，无 focal 针对的易负样本淹没结构', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 300, body, { label: 'label smoothing：one-hot 目标峰 1 削到 0.9、其余 128255 位各 ε/V；目标位梯度在 p_y≈0.9 变号（朴素 CE 只在 1 归零）；最优 logit gap≈14.0 nats 有限、地板 H(q\')≈1.50 nats，开 LS 曲线不可直接比绝对值；LS 改目标分布对照 focal 改梯度权重' }).svg();
}

/* ============================================================
 * 3.1 §5（afterHeading）— z-loss：方向分工 + 自稳定 + 注入点
 * ============================================================ */
function zlossDirections() {
  const UID = 't3e';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'z-loss 与 CE 各管一段：CE 盲于平移方向，z-loss 把 log Z 拉回 0', { size: 12, color: 'var(--ink-soft)' }));

  // 左：方向分解（平移轴 vs 相对平面）
  body.push(gradCard(UID, 'cool', 36, 52, 316, 150, '#aebcd2'));
  body.push(cap(52, 74, 'V 个自由度的分工', { size: 10.5, weight: '650' }));
  // 平移轴（水平）
  body.push(`<line class="dia-edge strong" x1="70" y1="150" x2="320" y2="150"/>`);
  body.push(arrowHead(320, 150, 1, 0));
  body.push(cap(322, 166, '平移方向 1', { mono: true, size: 8.5, anchor: 'end' }));
  // 相对平面（垂直示意）
  body.push(`<line class="dia-edge" x1="120" y1="150" x2="120" y2="96"/>`);
  body.push(arrowHead(120, 96, 0, -1));
  body.push(cap(128, 100, '相对方向（V−1 个）', { size: 8.5 }));
  // CE 梯度在相对平面（⊥ 平移）。inline style 提权：CSS .dia-edge.strong 会覆盖 stroke 属性。
  body.push(`<path class="dia-edge strong" d="M 120 150 L 120 108" style="stroke:var(--seal);stroke-width:2.2"/>`);
  body.push(arrowHead(120, 108, 0, -1, 'var(--seal)'));
  body.push(cap(150, 120, 'CE 梯度 p−e_y', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 132, '⟨g_CE, 1⟩ = 0（完全盲）', { mono: true, size: 8, color: 'var(--ink-faint)' }));
  // z-loss 梯度沿平移（朱砂向量 + 朱砂箭头，与灰色轴及其箭头区分）
  body.push(`<path class="dia-edge strong" d="M 180 150 L 280 150" style="stroke:var(--seal);stroke-width:2.2"/>`);
  body.push(arrowHead(280, 150, 1, 0, 'var(--seal)'));
  body.push(cap(230, 144, 'z-loss 2 log Z·p', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 186, 'CE 管 V−1 个相对方向，z-loss 管剩下的平移方向', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：log Z 自稳定曲线（指数回归 0，两侧）
  body.push(gradCard(UID, 'ok', 368, 52, 316, 150, '#a9bfa9'));
  body.push(cap(384, 74, 'log Z 指数回归 0（式 8）', { size: 10.5, weight: '650' }));
  const ox = 400, oy = 146, sw = 250, sh = 44;
  body.push(`<line class="dia-edge" x1="${ox}" y1="${oy}" x2="${ox + sw}" y2="${oy}"/>`);
  body.push(cap(ox + sw + 10, oy + 4, 't', { mono: true, size: 8.5 }));
  body.push(cap(ox - 6, oy - sh + 4, 'log Z', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(ox - 6, oy + 4, '0', { mono: true, size: 8, anchor: 'end' }));
  const curve = (sign) => {
    let d = '';
    for (let i = 0; i <= 40; i++) {
      const t = i / 40, v = sign * Math.exp(-3 * t);
      const x = ox + t * sw, y = oy - v * sh;
      d += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
    }
    return d;
  };
  body.push(`<path class="dia-edge strong" d="${curve(1)}" style="stroke:var(--seal);stroke-width:2"/>`);
  body.push(`<path class="dia-edge strong" d="${curve(-1)}" style="stroke:#aebcd2;stroke-width:2"/>`);
  body.push(easePulse(curve(1), 0.3, 2.0));
  body.push(`<circle cx="${ox + sw}" cy="${oy}" r="4" fill="var(--seal)"/>`);
  body.push(cap(ox + sw - 4, oy - 10, '不动点 log Z=0（Z=1）', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 214, '变号时力反转，两侧都指向 0；越尖锐回归越快', { size: 8.5, color: 'var(--ink-faint)' }));

  // 底左：系数量级条（真比例， confined 左栏）
  body.push(cap(36, 226, '系数为什么小：原始梯度量级（真比例，8 px = 1 单位）', { size: 10, weight: '650' }));
  const U = 8, bx = 150;
  [['CE 逐坐标 ≤1', 1, 'cool'], ['z-loss 原始 ≈23.5', 23.5, 'seal'], ['×c_z=0.001 后 ≈0.024', 0.024, 'ok']].forEach(([lab, v, g], i) => {
    const y = 238 + i * 22;
    body.push(cap(140, y + 11, lab, { size: 8.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${bx}" y="${y}" width="${Math.max(2, v * U)}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    if (g === 'ok') body.push(cap(bx + 8, y + 11, '≈CE 的 2%', { size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(36, 312, 'log V≈11.8 → 逐坐标 2×11.8≈23.5；c_z 压到 10⁻³–10⁻⁵', { size: 8.5, color: 'var(--ink-faint)' }));

  // 底右：注入点三 chips
  body.push(cap(384, 226, '注入点：loss 端 vs 前向内部', { size: 10, weight: '650' }));
  const inj = [
    ['z-loss', 'loss 端加性罚', '推理时扔掉即可', 'warm'],
    ['QK-norm', '前向 q,k 归一', '推理时必须在场', 'cool'],
    ['soft-capping', '前向 c·tanh(z/c)', '推理时必须在场', 'cool'],
  ];
  inj.forEach(([name, where, infer, g], i) => {
    const y = 238 + i * 26;
    body.push(gradCard(UID, g, 384, y, 300, 22, g === 'warm' ? '#cbb98d' : '#aebcd2', 6));
    body.push(cap(394, y + 15, name, { mono: true, size: 9, weight: '650' }));
    body.push(cap(470, y + 15, where, { size: 8 }));
    body.push(cap(674, y + 15, infer, { size: 8, anchor: 'end', color: g === 'warm' ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  body.push(cap(36, 344, 'ST-MoE 消融：router z-loss 3/3 稳定且质量无损；压低 logit 幅度也压住 bf16 指数输入误差（精度协同）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: 'z-loss 方向分工：CE 梯度 p−e_y 垂直平移方向（内积 0）管 V−1 相对方向，z-loss 2 log Z·p 沿平移方向；log Z 指数回归不动点 0、变号力反转；系数量级条 CE≤1 vs z-loss 原始 23.5 vs ×0.001 后 0.024≈2%；注入点 z-loss loss 端推理可扔、QK-norm/soft-capping 前向内部推理必须在场' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— 辅助 loss：加权 = 梯度量级配比
 * ============================================================ */
function auxWeighting() {
  const UID = 't3f';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '辅助 loss 加权：调的是梯度量级配比，不是 loss 数值配比（式 9）', { size: 12, color: 'var(--ink-soft)' }));

  // 总损失卡 + 梯度和
  body.push(gradCard(UID, 'warm', 36, 52, 320, 56, '#cbb98d'));
  body.push(cap(196, 76, 'L_tot = L_CE + Σ λ_k L_k', { mono: true, size: 12, anchor: 'middle', weight: '650' }));
  body.push(cap(196, 96, 'ST-MoE：L_CE + c_B·L_B + c_z·L_Z', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 356 80 H 392"/>`);
  body.push(arrowHead(392, 80, 1, 0));
  body.push(easePulse('M 356 80 H 392', 0.2, 1.2));
  body.push(gradCard(UID, 'cool', 392, 52, 292, 56, '#aebcd2'));
  body.push(cap(538, 76, '梯度 = 各项梯度之和', { size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(538, 96, 'autograd 线性性（1.1）→ λ 调梯度配比', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 梯度量级条（真比例 24px/单位）
  body.push(cap(36, 136, '量级参照：先看梯度范数，再谈 loss 值配比（真比例，24 px = 1 单位）', { size: 10, weight: '650' }));
  const U = 24, bx = 170;
  [['CE 梯度', 1, 'cool'], ['z-loss 原始 ≈20×', 20, 'seal'], ['z-loss ×0.001 ≈2%', 0.02, 'ok']].forEach(([lab, v, g], i) => {
    const y = 148 + i * 24;
    body.push(cap(160, y + 12, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${bx}" y="${y}" width="${Math.max(2, v * U)}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    if (g === 'ok') body.push(cap(bx + 8, y + 12, '≈0.02（CE 的 2%）', { size: 8.5, color: 'var(--seal-deep)' }));
  });

  // 共享归约
  body.push(gradCard(UID, 'ok', 36, 232, 648, 50, '#a9bfa9'));
  body.push(cap(52, 252, '统计量共享：z-loss 要的 log Z 与 CE 的 logsumexp 是同一个标量', { size: 10, weight: '650' }));
  body.push(cap(52, 270, 'fused 实现同一趟行内归约顺带产出它（块结构加一个标量累加器），不必为 z-loss 重扫 [M, V]', { size: 9, color: 'var(--ink-faint)' }));

  // 三条工程接口 chips
  const chips = [['归一化与 CE 同坑', '变长 micro-batch 踩 1.5 式 (4) 陷阱'], ['batch 统计敏感', 'MoE aux 的 f_i/P_i 随并行切分变'], ['日志分行记录', '只有分开后的 CE 跨配置可比']];
  chips.forEach(([t, s], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'warm', x, 296, 206, 48, '#cbb98d'));
    body.push(cap(x + 12, 316, t, { size: 9.5, weight: '650' }));
    body.push(cap(x + 12, 334, s, { size: 8, color: 'var(--ink-faint)' }));
  });

  return scene(720, 360, body, { label: '辅助 loss 加权：L_tot=L_CE+Σλ_kL_k 梯度为各项之和，λ 调梯度量级配比；真比例条 CE 1 vs z-loss 原始 20× vs ×0.001 后 0.02≈2%；log Z 与 logsumexp 共享一趟归约不重扫 [M,V]；归一化同坑/batch 统计敏感/日志分行三接口' }).svg();
}

/* ============================================================
 * 3.2 §6（block 0）— DPO 数据流（TRL 设定）
 * ============================================================ */
function dpoDataflow() {
  const UID = 't3g';
  const body = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e9e6dc'], ['proj', '#ecf0f6', '#dfe6ef'], ['plain', '#f0f0f4', '#e4e4ec'], ['res', '#f9eeea', '#f1dcd4'], ['warm', '#f5efe2', '#ece2cc']]));

  body.push(cap(36, 28, 'DPO 一轮前向：chosen / rejected 对半拼批，双模型各跑一次，logits 全程不物化（TRL）', { size: 12, color: 'var(--ink-soft)' }));

  // Row 1：样本 → tokenize → 拼批
  body.push(gradCard(UID, 'data', 36, 52, 140, 48, '#c6c0af'));
  body.push(cap(106, 74, '(x, y_w, y_l)', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(106, 90, '偏好对样本', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'plain', 226, 56, 104, 40, '#b6b6c4'));
  body.push(cap(278, 80, 'tokenize', { mono: true, size: 10.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'data', 386, 48, 300, 56, '#c6c0af'));
  body.push(cap(536, 70, 'batch = [chosen 半批 ; rejected 半批]', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(536, 90, 'completion_mask：prompt 段 0 / response 段 1', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 176 76 H 226"/>`); body.push(arrowHead(226, 76, 1, 0)); body.push(easePulse('M 176 76 H 226', 0, 1.2));
  body.push(`<path class="dia-edge strong" d="M 330 76 H 386"/>`); body.push(arrowHead(386, 76, 1, 0)); body.push(easePulse('M 330 76 H 386', 0.25, 1.2));

  // Row 2：双前向
  body.push(gradCard(UID, 'proj', 416, 140, 120, 48, '#aebcd2'));
  body.push(cap(476, 162, 'π_θ 前向', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(476, 178, 'policy', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'plain', 566, 140, 120, 48, '#b6b6c4'));
  body.push(cap(626, 162, 'π_ref 前向', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(626, 178, '冻结', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 510 104 V 140"/>`); body.push(arrowHead(510, 140, 0, 1)); body.push(easePulse('M 510 104 V 140', 0.5, 1.2));
  body.push(`<path class="dia-edge strong" d="M 600 104 V 140"/>`); body.push(arrowHead(600, 140, 0, 1)); body.push(easePulse('M 600 104 V 140', 0.65, 1.2));

  // Row 3：fused LM head zone
  body.push(`<rect class="dia-zone dia-zone-seal" x="390" y="210" width="320" height="86" rx="14"/>`);
  body.push(cap(406, 228, 'fused head', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'proj', 406, 238, 140, 42, '#aebcd2'));
  body.push(cap(476, 256, 'logp_θ（w / l）', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(476, 272, 'response 段求和', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'plain', 556, 238, 140, 42, '#b6b6c4'));
  body.push(cap(626, 256, 'logp_ref（w / l）', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(626, 272, 'response 段求和', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 476 188 V 238"/>`); body.push(arrowHead(476, 238, 0, 1)); body.push(easePulse('M 476 188 V 238', 0.9, 1.2));
  body.push(`<path class="dia-edge strong" d="M 626 188 V 238"/>`); body.push(arrowHead(626, 238, 0, 1)); body.push(easePulse('M 626 188 V 238', 1.0, 1.2));
  body.push(cap(36, 306, '分 tile 过输出头、按 label 出逐 token logp', { size: 9 }));
  body.push(cap(36, 322, 'logits 全程不物化（fused LM head）', { size: 9, color: 'var(--ink-faint)' }));

  // Row 4：logratio
  body.push(gradCard(UID, 'proj', 400, 330, 220, 46, '#aebcd2'));
  body.push(cap(510, 350, 'logratio = logp_θ − logp_ref', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(510, 366, 'chosen / rejected 各一', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 476 280 V 330"/>`); body.push(arrowHead(476, 330, 0, 1)); body.push(easePulse('M 476 280 V 330', 1.25, 1.2));
  body.push(`<path class="dia-edge strong" d="M 626 280 C 626 305, 560 305, 560 330"/>`); body.push(arrowHead(560, 330, 0, 1)); body.push(easePulse('M 626 280 C 626 305, 560 305, 560 330', 1.35, 1.2));

  // Row 5：loss
  body.push(gradCard(UID, 'res', 360, 406, 300, 48, '#cf9d92'));
  body.push(cap(510, 428, 'L = −log σ(β·(logratio_w − logratio_l))', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(510, 444, '式 (3) 代入 DPO 重参数化，推导见 9.3', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 510 376 V 406"/>`); body.push(arrowHead(510, 406, 0, 1)); body.push(easePulse('M 510 376 V 406', 1.6, 1.2));

  // 左侧注记
  body.push(cap(36, 160, '对半拼接共享 prompt 前缀：', { size: 9 }));
  body.push(cap(36, 176, '一次前向同时产出两支 logp，', { size: 9 }));
  body.push(cap(36, 192, 'kernel 利用率按一个 batch 计', { size: 9 }));
  body.push(cap(36, 240, 'offline：期望取自静态偏好集，', { size: 9 }));
  body.push(cap(36, 256, 'π_ref 是被求值的固定函数', { size: 9 }));
  body.push(cap(36, 272, '（precompute 后训练期不驻留）', { size: 9 }));

  body.push(sealCallout(36, 470, 648, 26, ['坑：batch 必须前半 chosen、后半 rejected；交错混排会配错序列——不报错、loss 照降，目标已静默换掉']));
  body.push(cap(36, 514, '序列级 logp 是求和而非平均（sum(dim=1)）：长回答总 logp 天然更低 → 长度偏置；平均化正是 SimPO 出发点（9.3）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 528, body, { label: 'DPO 数据流：偏好对 tokenize 后对半拼批（completion_mask），policy 与 ref 双前向经 fused LM head 产出序列级 logp（response 段求和、logits 不物化），logratio 之差进 sigmoid 损失；坑=batch 布局必须前半 chosen 后半 rejected，求和致长度偏置' }).svg();
}

/* ============================================================
 * 3.2 §1（afterHeading）— 三种数据接口
 * ============================================================ */
function threeInterfaces() {
  const UID = 't3h';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#ecf0f6', '#dfe6ef'], ['c', '#f5efe2', '#ece2cc']]));

  body.push(cap(36, 28, '后训练目标只用三种数据接口：接口决定目标函数能看见什么', { size: 12, color: 'var(--ink-soft)' }));

  const cols = [
    ['a', '示范', '(x, y*)', '给定 prompt 的标准回答', '只携带「正确回答是什么」', 'SFT-CE', '#cbb98d'],
    ['b', 'pairwise 偏好', '(x, y_w, y_l)', '同一 prompt 下一对回答', '只携带「谁更好」', 'RM / DPO 家族', '#aebcd2'],
    ['c', '带奖励的采样', '(x, {y_i, r_i})', '当前策略采出的回答+标量奖励', '携带「行为分布+逐样本标量」', 'PPO / GRPO', '#cbb98d'],
  ];
  cols.forEach(([g, name, shape, desc, carries, obj, stroke], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 52, 206, 150, stroke));
    body.push(cap(x + 103, 76, name, { size: 11.5, anchor: 'middle', weight: '650' }));
    body.push(cap(x + 103, 98, shape, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(cap(x + 12, 120, desc, { size: 8.5 }));
    body.push(cap(x + 12, 150, carries, { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(gradCard(UID, g, x + 30, 172, 146, 26, stroke, 6));
    body.push(cap(x + 103, 189, '→ ' + obj, { size: 9, anchor: 'middle', weight: '650' }));
  });

  body.push(sunkBand(36, 222, 648, 26, ['目标函数的数学形态是接口的下游：能表达什么偏好、能识别什么参数、要不要养采样引擎，接口选定时就定了']));
  body.push(cap(36, 268, '记号：prompt x、response y、策略 π_θ(y|x)、参考策略 π_ref；优势/组大小等 RL 记号到 8.x 引入', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 286, body, { label: '三种数据接口：示范 (x,y*)→SFT-CE 携带正确回答；pairwise 偏好 (x,y_w,y_l)→RM/DPO 携带谁更好；带奖励采样 (x,{y_i,r_i})→PPO/GRPO 携带行为分布加标量；接口决定目标能看见什么，数学形态是接口下游' }).svg();
}

/* ============================================================
 * 3.2 §2（afterHeading）— Bradley-Terry 推导 + sigmoid + 梯度力
 * ============================================================ */
function bradleyTerry() {
  const UID = 't3i';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'Bradley-Terry：成对偏好概率 = reward 差的 sigmoid（三步推导）', { size: 12, color: 'var(--ink-soft)' }));

  // 三步链
  const steps = [['效用模型', 'U_i = r + ε_i，ε~Gumbel'], ['Gumbel 差卷积', '差的 CDF 闭式 = logistic'], ['pairwise 特例', 'P = σ(r_w − r_l)']];
  let sx = 36;
  steps.forEach(([t, s], i) => {
    const w = 200;
    body.push(gradCard(UID, i === 2 ? 'ok' : 'warm', sx, 52, w, 48, i === 2 ? '#a9bfa9' : '#cbb98d'));
    body.push(cap(sx + w / 2, 72, `${i + 1}. ${t}`, { size: 10.5, anchor: 'middle', weight: '650' }));
    body.push(cap(sx + w / 2, 90, s, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    if (i < 2) { body.push(`<path class="dia-edge strong" d="M ${sx + w} 76 H ${sx + w + 16}"/>`); body.push(arrowHead(sx + w + 16, 76, 1, 0)); body.push(easePulse(`M ${sx + w} 76 H ${sx + w + 16}`, 0.2 + i * 0.3, 1.1)); }
    sx += w + 16;
  });

  // sigmoid 曲线（真比例）
  body.push(gradCard(UID, 'cool', 36, 116, 400, 160, '#aebcd2'));
  body.push(cap(52, 138, 'σ(Δ)：reward 差 → 胜率', { size: 10.5, weight: '650' }));
  const ox = 70, oy = 250, sw = 330, sh = 100;
  const X = (d) => ox + ((d + 4) / 8) * sw;
  const Y = (p) => oy - p * sh;
  body.push(`<line class="dia-edge" x1="${ox}" y1="${oy}" x2="${ox + sw}" y2="${oy}"/>`);
  body.push(`<line class="dia-edge" x1="${X(0)}" y1="${oy}" x2="${X(0)}" y2="${Y(1)}"/>`);
  body.push(cap(ox + sw + 4, oy + 4, 'Δ', { mono: true, size: 8.5 }));
  body.push(cap(X(0), oy + 14, '0', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(ox - 6, Y(1) + 4, '1', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(ox - 6, Y(0.5) + 4, '0.5', { mono: true, size: 8, anchor: 'end' }));
  let d = '';
  for (let i = 0; i <= 60; i++) {
    const dd = -4 + (i / 60) * 8, p = 1 / (1 + Math.exp(-dd));
    d += (i === 0 ? 'M' : 'L') + X(dd).toFixed(1) + ' ' + Y(p).toFixed(1) + ' ';
  }
  body.push(`<path class="dia-edge strong" d="${d}" style="stroke:var(--seal);stroke-width:2"/>`);
  // 点标签放点的右下方：曲线单调上升，右上方的标签会被曲线穿过。
  [[0.693, 2 / 3, 'Δ=0.693 → 2/3'], [2.2, 0.9, 'Δ=2.2 → ≈0.9'], [0, 0.5, 'Δ=0 → 0.5']].forEach(([dd, p, lab]) => {
    body.push(`<circle cx="${X(dd)}" cy="${Y(p)}" r="4" fill="var(--seal)"/>`);
    body.push(cap(X(dd) + 6, Y(p) + 16, lab, { size: 8, color: 'var(--seal-deep)' }));
  });
  // 底注下移出卡外，避开 x 轴刻度 '0'（235,264）。
  body.push(cap(52, 286, 'reward 单位是 log-odds：差 1 nat = odds ×e', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：RM 梯度力（判反概率）
  body.push(gradCard(UID, 'ok', 452, 116, 232, 160, '#a9bfa9'));
  body.push(cap(468, 138, 'RM 梯度力 = 判反概率', { size: 10.5, weight: '650' }));
  body.push(cap(468, 158, '∂L/∂r_w = σ(Δ) − 1', { mono: true, size: 9 }));
  const U = 150, gx = 560;
  // Δ=0 是平局（P=0.5），不是判反；σ(2)−1 ≈ −0.119，标注用约值。
  [['Δ=0（未判对）', 0.5, '−0.5'], ['Δ=2（判对）', 0.119, '≈−0.12']].forEach(([lab, v, disp], i) => {
    const y = 176 + i * 30;
    body.push(cap(556, y + 11, lab, { size: 8.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${gx}" y="${y}" width="${v * U}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
    body.push(cap(gx + v * U + 6, y + 11, disp, { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(468, 250, '判得越错拉力越大（2→0 放大 4×）', { size: 8.5 }));
  body.push(cap(468, 264, '难样本加权内生，无需 focal 手工调制', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 300, 'Luce 选择公理路径：两候选比值与集合其余成员无关，取 w=e^r 退化回同式——生成机制与公理化刻画在同一 sigmoid 会合', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 318, body, { label: 'Bradley-Terry 三步：效用模型 U=r+Gumbel 噪声→Gumbel 差卷积得 logistic→pairwise 特例 P=σ(r_w−r_l)；sigmoid 真比例曲线标 Δ=0.693→2/3、2.2→0.9、0→0.5，reward 单位 log-odds；RM 梯度力=判反概率 Δ=0 时 1/2、Δ=2 时 ≈1/8，难样本加权内生' }).svg();
}

/* ============================================================
 * 3.2 §3（afterHeading）— reward 平移不可识别（gauge）
 * ============================================================ */
function shiftGauge() {
  const UID = 't3j';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'reward 平移不可识别：逐 prompt 加常数 c(x)，偏好数据完全分辨不出（式 6）', { size: 12, color: 'var(--ink-soft)' }));

  // 两面板：r 与 r'=r+c(x)，每面板两 prompt 各两候选条
  const panel = (x, g, title, vals, stroke) => {
    body.push(gradCard(UID, g, x, 52, 316, 150, stroke));
    body.push(cap(x + 16, 74, title, { mono: true, size: 10.5, weight: '650' }));
    const U = 5.5, base = 176;
    vals.forEach(([prompt, a, b], pi) => {
      const px = x + 30 + pi * 150;
      body.push(cap(px + 40, 96, prompt, { size: 9, anchor: 'middle', weight: '650' }));
      [[a, 'a/c'], [b, 'b/d']].forEach(([v, lab], i) => {
        const h = v * U;
        body.push(`<rect x="${px + i * 44}" y="${base - h}" width="34" height="${h}" rx="3" fill="url(#${UID}-${g === 'warm' ? 'warm' : 'cool'})" stroke="${stroke}" stroke-width="0.8"/>`);
        body.push(cap(px + i * 44 + 17, base - h - 5, `${v}`, { mono: true, size: 8.5, anchor: 'middle' }));
      });
      body.push(cap(px + 40, base + 16, '差 1 → σ(1)≈0.731', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
    });
  };
  panel(36, 'warm', '真实 r', [['prompt x₁', 2, 1], ['prompt x₂', 5, 4]], '#cbb98d');
  panel(368, 'cool', "r' = r + c(x)：c(x₁)=10, c(x₂)=−3", [['prompt x₁', 12, 11], ['prompt x₂', 2, 1]], '#aebcd2');

  // 跨 prompt 翻转
  body.push(sealCallout(36, 218, 648, 40, ['逐 prompt 内偏好概率逐位相同（差都是 1）；但跨 prompt 断言被整个翻转：r 下 x₂ 普遍更好，r\' 下 x₁ 普遍更好', '任何规模的 pairwise 数据都分不清 r 与 r\'——数据里没有的东西，再多数据也学不出来']));

  body.push(cap(36, 282, 'pairwise 数据只识别到等价类 [r] = {r + c(x)}：逐 prompt 加性常数是自由规范（gauge）；两面板条高同尺度 ∝ reward', { size: 9.5 }));
  body.push(cap(36, 300, 'gauge 恰好是 DPO 闭式解里的 log Z(x)：代入式 (3) 逐项消去 → reward 可重参数化为策略对数比（9.3）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 314, 648, 26, ['RM 分值不能跨 prompt 比：「只留 r>3」假设了数据中本没有的可比性；合法用法只有同 prompt 内排序']));

  return scene(720, 354, body, { label: 'reward 平移不可识别：真实 r（x₁:a2,b1;x₂:c5,d4）与 r\'=r+c(x)（c(x₁)=10,c(x₂)=−3 → x₁:12,11;x₂:2,1）逐 prompt 内差都是 1、σ(1)≈0.731 相同，但跨 prompt 排序翻转；只识别到等价类 [r]={r+c(x)}，gauge 即 DPO 的 log Z(x)；RM 分值不可跨 prompt 比' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— InfoNCE 接口：负样本 = batch
 * ============================================================ */
function infonceInterface() {
  const UID = 't3k';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '对比目标接口：负样本就是整个 batch —— 类别数 = batch 大小（式 7）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：BT 两候选
  body.push(gradCard(UID, 'warm', 36, 52, 180, 150, '#cbb98d'));
  body.push(cap(126, 74, 'BT：2 个候选', { size: 10.5, anchor: 'middle', weight: '650' }));
  body.push(`<rect x="70" y="96" width="44" height="44" rx="6" fill="url(#${UID}-seal)"/>`);
  body.push(cap(92, 122, '正', { size: 10, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(`<rect x="128" y="96" width="44" height="44" rx="6" fill="#d8d5cc"/>`);
  body.push(cap(150, 122, '负', { size: 10, anchor: 'middle' }));
  body.push(cap(126, 166, '每对候选上的二分类', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(126, 182, 'σ(r_w − r_l)', { mono: true, size: 9, anchor: 'middle' }));

  // 右：InfoNCE B×B 矩阵（对角正样本）
  body.push(gradCard(UID, 'cool', 232, 52, 452, 150, '#aebcd2'));
  body.push(cap(248, 74, 'InfoNCE：B 个候选（示意 8×8，对角线 = 正样本对）', { size: 10.5, weight: '650' }));
  const n = 8, cell = 12, gap = 2, mx = 250, my = 84;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const hot = i === j;
      body.push(`<rect class="${hot ? 'dia-mx-hot' : 'dia-mx-off'}" x="${mx + j * (cell + gap)}" y="${my + i * (cell + gap)}" width="${cell}" height="${cell}" rx="2"/>`);
    }
  }
  body.push(cap(mx + n * (cell + gap) + 16, my + 30, 'anchor i 行：', { size: 9 }));
  body.push(cap(mx + n * (cell + gap) + 16, my + 46, '对角格 = positive', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(mx + n * (cell + gap) + 16, my + 62, '其余 B−1 格 = negatives', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(mx + n * (cell + gap) + 16, my + 86, 'B=32768 →', { mono: true, size: 9 }));
  body.push(cap(mx + n * (cell + gap) + 16, my + 102, '32767 个负样本/anchor', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  // 底：规模对照 + 工程
  body.push(sunkBand(36, 218, 648, 26, ['同一棵 softmax 树上的两片叶子：BT 2 候选、InfoNCE B 候选；梯度同为 p − e_y，logsumexp 稳定与 fp32 保护复用 3.1']));
  body.push(cap(36, 268, '训练侧工程：负样本数即 batch 大小，跨卡靠 all-gather 扩充负样本池（通信原语见 4.1）', { size: 9.5 }));
  body.push(cap(36, 286, '后训练主要把它当数据构造与评估工具（检索负样本、构造偏好对），不直接作策略目标', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 304, body, { label: 'InfoNCE 接口：BT 2 候选二分类对照 InfoNCE B×B 相似度矩阵对角线为正样本对、其余 B−1 为负样本；B=32768 时每 anchor 32767 负样本；类别数=batch 大小随批漂移；梯度 p−e_y、数值纪律复用 3.1；跨卡 all-gather 扩负样本池' }).svg();
}

/* ============================================================
 * 3.2 §5（afterHeading）— 在线/离线分界：期望取自谁
 * ============================================================ */
function onlineOffline() {
  const UID = 't3l';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '在线/离线分界：只看目标期望下的采样分布是谁（判据一条）', { size: 12, color: 'var(--ink-soft)' }));

  // 判定卡
  body.push(gradCard(UID, 'warm', 250, 52, 220, 44, '#cbb98d'));
  body.push(cap(360, 78, '目标期望取自谁', { size: 11, anchor: 'middle', weight: '650' }));

  // 左支：on-policy
  body.push(`<path class="dia-edge strong" d="M 300 96 C 250 116, 200 116, 160 136"/>`);
  body.push(arrowHead(160, 136, 0, 1)); body.push(easePulse('M 300 96 C 250 116, 200 116, 160 136', 0.2, 1.4));
  body.push(cap(160, 106, '当前策略 π_θ / π_old', { size: 8.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'seal', 36, 136, 250, 60, '#a83228'));
  body.push(cap(161, 158, 'on-policy（在线）', { size: 11, anchor: 'middle', weight: '650', color: 'var(--paper-raised)' }));
  body.push(cap(161, 176, '参数一更新旧样本失效，必须重采', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(161, 190, '→ 必须配 rollout 基础设施', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(36, 214, '推理引擎 / 权重同步 / staleness 管理（8.5）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右支：offline
  body.push(`<path class="dia-edge strong" d="M 420 96 C 470 116, 520 116, 560 136"/>`);
  body.push(arrowHead(560, 136, 0, 1)); body.push(easePulse('M 420 96 C 470 116, 520 116, 560 136', 0.4, 1.4));
  body.push(cap(560, 106, '静态数据集 D', { size: 8.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'ok', 434, 136, 250, 60, '#a9bfa9'));
  body.push(cap(559, 158, 'offline（离线）', { size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(559, 176, 'π_θ 只被求值，不从它采样', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(559, 190, '→ 一台纯训练栈就够', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(434, 214, 'DPO 每步算 log π_θ(y_w|x)，但不生成新样本', { size: 8.5, color: 'var(--ink-faint)' }));

  // 实例 chips
  body.push(cap(36, 244, '四个正例 + 一个边界', { size: 10, weight: '650' }));
  const ex = [['SFT', 'offline', 'ok'], ['DPO', 'offline', 'ok'], ['PPO', 'on-policy', 'seal'], ['GRPO', 'on-policy', 'seal'], ['RFT', '单轮 offline', 'warm']];
  ex.forEach(([name, tag, g], i) => {
    const x = 36 + i * 132;
    body.push(gradCard(UID, g, x, 256, 122, 40, g === 'seal' ? '#a83228' : g === 'ok' ? '#a9bfa9' : '#cbb98d', 8));
    body.push(cap(x + 61, 274, name, { mono: true, size: 10, anchor: 'middle', weight: '650', color: g === 'seal' ? 'var(--paper-raised)' : undefined }));
    body.push(cap(x + 61, 289, tag, { size: 8, anchor: 'middle', color: g === 'seal' ? 'var(--paper-raised)' : 'var(--ink-faint)' }));
  });

  body.push(sealCallout(36, 312, 648, 26, ['判据落在「采样」而非「求值」：「从 π_θ 生成新样本」这一个动作的存废，决定要不要养 rollout 引擎']));
  body.push(cap(36, 356, 'RFT 每轮先采再筛再 SFT：单轮内数据冻结即 offline，跨轮分布漂移带 on-policy 味；按判据落 offline（9.4）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 372, body, { label: '在线离线分界：期望取自当前策略 π_θ/π_old→on-policy 必须重采配 rollout 基础设施；取自静态数据集 D→offline π_θ 只被求值纯训练栈够；实例 SFT/DPO offline、PPO/GRPO on-policy、RFT 单轮 offline；判据落在采样而非求值' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    replacesBlock: 0,
    title: 'CE 数据流：V 维放大 × mask 挑监督（N_tok 归一）',
    svg: cePipeline,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    afterHeading: /^## 2\. /,
    title: 'logsumexp 稳定：减行内最大值，exp 永不溢出（[m, m+log V]）',
    svg: logsumexpStable,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    afterHeading: /^## 3\. /,
    title: 'fused CE 显存：8BTV vs 2M_cV（B=8 省 ≈31 GiB）+ 三接口',
    svg: fusedMemory,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    afterHeading: /^## 4\. /,
    title: 'label smoothing：削峰一成 → 有限制动（gap≈14 nats / 地板≈1.50）',
    svg: labelSmoothing,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    afterHeading: /^## 5\. /,
    title: 'z-loss：CE 盲于平移、z-loss 锁 log Z→0；系数量级与注入点',
    svg: zlossDirections,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/01-ce-family',
    afterHeading: /^## 6\. /,
    title: '辅助 loss 加权 = 梯度量级配比（z-loss ×0.001 → ≈2%）',
    svg: auxWeighting,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    replacesBlock: 0,
    title: 'DPO 数据流：对半拼批 × 双前向 × fused head（logits 不物化）',
    svg: dpoDataflow,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    afterHeading: /^## 1\. /,
    title: '三种数据接口：示范 / pairwise 偏好 / 带奖励采样',
    svg: threeInterfaces,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    afterHeading: /^## 2\. /,
    title: 'Bradley-Terry：三步推导 → σ(r_w−r_l)；RM 梯度力 = 判反概率',
    svg: bradleyTerry,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    afterHeading: /^## 3\. /,
    title: 'reward 平移不可识别：逐 prompt 加常数，跨 prompt 排序翻转',
    svg: shiftGauge,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    afterHeading: /^## 4\. /,
    title: 'InfoNCE 接口：负样本 = batch（B=32768 → 32767 负样本）',
    svg: infonceInterface,
  },
  {
    dim: 'training',
    slug: '03-loss-functions/02-preference-and-contrastive-objectives',
    afterHeading: /^## 5\. /,
    title: '在线/离线分界：期望取自谁 → 要不要 rollout 引擎',
    svg: onlineOffline,
  },
];
