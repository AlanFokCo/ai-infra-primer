// Part 2（02-transformer-anatomy）场景图：替换各章需画块的 ASCII 网格 + 为主要节补签名图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+双栏扫读+缓动脉冲+朱砂 callout）。
// 跳过：04 block 0（prefill/decode 伪代码 → 算法面板）、05 block 1（yarn config JSON）。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 固定 id；所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。

import { scene, node, edge, zone, cap as kitCap, bars, matrix, PULSE_GRAD_ID } from '../figure-kit.mjs';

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

// 残差加和圆圈
const addDot = (cx, cy) =>
  `<circle cx="${cx}" cy="${cy}" r="9" fill="var(--paper)" stroke="var(--ink-soft)" stroke-width="1.3"/>` +
  `<text class="dia-mono" x="${cx}" y="${cy + 5}" text-anchor="middle" font-size="14" fill="var(--ink)">+</text>`;

// 双向箭头（encoder 的 ↕）
const darrow = (x, y1, y2) =>
  `<line class="dia-edge" x1="${x}" y1="${y1}" x2="${x}" y2="${y2}"/>` +
  `<polygon points="${x},${y1} ${x - 3.5},${y1 + 6} ${x + 3.5},${y1 + 6}" fill="var(--ink-soft)"/>` +
  `<polygon points="${x},${y2} ${x - 3.5},${y2 - 6} ${x + 3.5},${y2 - 6}" fill="var(--ink-soft)"/>`;

// 朱砂 callout 条（坑/注意）
const sealCallout = (x, y, w, text, h = 26) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size: 10, color: 'var(--seal-deep)' });

// 纸面沉底总结条
const sunkStrip = (x, y, w, text, h = 26) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { mono: true, size: 10.5, weight: '650' });

/* ============================================================
 * 2.1 §1（block 0）— 一次 forward 全景
 * ============================================================ */
function overviewForward() {
  const UID = 'p2ov';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['cache', '#f5efe2', '#ece0c8'], ['norm', '#ecf2ec', '#dfe9df'], ['attn', '#f9eeea', '#f1d8cf'], ['op', '#f0f0f4', '#e4e4ec'], ['proj', '#ecf0f6', '#dfe6ef']]));

  body.push(cap(36, 26, '一次 forward：整数 id 进，逐位置的概率分布出（2.1 式 (1) 的整机形态）', { size: 12.5, color: 'var(--ink-soft)' }));

  const ids = node({ id: 'ids', x: 270, y: 40, w: 180, h: 36, role: 'data', title: 'token ids x₁..x_T', sub: '[B, T]', mono: true, titleSize: 12.5, subSize: 10 });
  const emb = node({ id: 'emb', x: 270, y: 98, w: 180, h: 42, role: 'cache', title: 'E ∈ R^{V×d}', sub: '查表 gather · 不做乘加', mono: true, titleSize: 12.5, subSize: 10 });
  const x0 = node({ id: 'x0', x: 270, y: 162, w: 180, h: 40, role: 'data', title: 'x⁽⁰⁾ [B, T, d]', sub: 'residual stream 起点', mono: true, titleSize: 12.5, subSize: 10 });
  [ids, emb, x0].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(ids, emb, { nodes, portFrom: ids.bottom, portTo: emb.top, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'e1' }));
  body.push(edge(emb, x0, { nodes, portFrom: emb.bottom, portTo: x0.top, pulse: true, dur: 1.5, delay: 0.2, uid: UID, eid: 'e2' }));

  body.push(zone({ x: 90, y: 222, w: 540, h: 168, label: '' }));
  body.push(cap(160, 244, 'decoder layer ℓ · 同一结构重复 L 次', { mono: true, size: 10.5, color: 'var(--ink-faint)' }));
  body.push(cap(614, 240, '式 (1)：x ← x + f(LN(x))', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<path class="dia-edge" d="M 360 202 V 212 H 140 V 240"/>`);
  body.push(easePulse('M 360 202 V 212 H 140 V 240', 0.35, 1.6));
  body.push(`<line class="dia-edge strong" x1="140" y1="240" x2="140" y2="390"/>`);
  body.push(easePulse('M 140 240 V 390', 0.5, 3.0));
  const rn1 = node({ id: 'rn1', x: 190, y: 248, w: 110, h: 42, role: 'norm', title: 'RMSNorm₁', titleSize: 12.5 });
  const att = node({ id: 'att', x: 350, y: 248, w: 160, h: 42, role: 'attn', title: 'Attn_ℓ', sub: '唯一跨位置混合', mono: true, subSize: 10 });
  const rn2 = node({ id: 'rn2', x: 190, y: 316, w: 110, h: 42, role: 'norm', title: 'RMSNorm₂', titleSize: 12.5 });
  const ffn = node({ id: 'ffn', x: 350, y: 316, w: 160, h: 42, role: 'op', title: 'FFN_ℓ', sub: '逐位置变换', mono: true, subSize: 10 });
  [rn1, att, rn2, ffn].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([140, 269], rn1, { nodes, portTo: rn1.left, uid: UID, eid: 't1', arrow: false }));
  body.push(edge(rn1, att, { nodes, pulse: true, dur: 1.4, delay: 0.7, uid: UID, eid: 'a1' }));
  body.push(edge([140, 337], rn2, { nodes, portTo: rn2.left, uid: UID, eid: 't2', arrow: false }));
  body.push(edge(rn2, ffn, { nodes, pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'f1' }));
  const w1 = 'M 510 269 H 566 V 292 H 149';
  const w2 = 'M 510 337 H 566 V 372 H 149';
  body.push(`<path class="dia-edge" d="${w1}"/>`);
  body.push(`<path class="dia-edge" d="${w2}"/>`);
  body.push(easePulse(w1, 1.0, 2.0));
  body.push(easePulse(w2, 1.8, 2.0));
  body.push(addDot(140, 292), addDot(140, 372));

  body.push(`<path class="dia-edge" d="M 140 390 V 428 H 170"/>`);
  body.push(easePulse('M 140 390 V 428 H 170', 2.1, 1.6));
  const fn = node({ id: 'fn', x: 170, y: 428, w: 130, h: 44, role: 'norm', title: 'final RMSNorm', sub: 'x⁽ᶠ⁾ [B, T, d]', mono: true, titleSize: 10.5, subSize: 9 });
  const wu = node({ id: 'wu', x: 340, y: 428, w: 150, h: 44, role: 'proj', title: 'z = W_U · x', sub: 'logits [B, T, V]', mono: true, titleSize: 12, subSize: 9.5 });
  const q = node({ id: 'q', x: 516, y: 428, w: 186, h: 44, role: 'proj', title: 'q_θ(· | x_{<t})', sub: '∈ Δ^{V−1} · softmax 逐位置', mono: true, titleSize: 11.5, subSize: 9 });
  [fn, wu, q].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(fn, wu, { nodes, pulse: true, dur: 1.4, delay: 2.3, uid: UID, eid: 'o1' }));
  body.push(edge(wu, q, { nodes, pulse: true, dur: 1.4, delay: 2.5, uid: UID, eid: 'o2' }));

  body.push(cap(36, 502, '结构二分：attention 是唯一跨位置（在 T 维上）混合信息的算子；embedding、norm、FFN、输出头、残差加全部逐位置独立', { size: 10.5 }));
  body.push(cap(36, 522, '参数只住三处：E、每层两个子层内部的投影矩阵、W_U —— tie = false 时 E 与 W_U 是独立的两份 V×d（2.2 §9）', { size: 10.5 }));

  return scene(720, 540, body, { label: '一次 forward 全景：ids 经 embedding 查表、L 层归一化读加法写 residual stream、final norm 与输出头到逐位置分布；attention 唯一跨位置' }).svg();
}

/* ============================================================
 * 2.1 §5（afterHeading）— 设计约束三指标：attention vs recurrent
 * ============================================================ */
function designTradeoff() {
  const UID = 'p2dt';
  const body = [];
  body.push(gradDefs(UID, [['attn', '#ecf2ec', '#dfe9df'], ['rec', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 26, '为什么是 attention：原文 Table 1 三指标打分 —— 用 T² 的计算与内存，买 O(1) 的并行度与路径长度', { size: 12, color: 'var(--ink-soft)' }));

  // 三指标双栏对照卡（左 attention 右 recurrent）
  const rows = [
    ['每层计算量', 'O(T²·d)', 'O(T·d²)', 'T < d 时 attention 反而更省；交叉点 T = d'],
    ['串行操作数', 'O(1)', 'O(T)', 'T² 个 score 互不依赖，一次铺开；recurrent 必须逐步等'],
    ['最大路径长度', 'O(1)', 'O(T)', '位置 1 到位置 T：attention 一次 score，recurrent 走 T−1 步'],
  ];
  rows.forEach(([name, a, r, note], i) => {
    const y = 50 + i * 78;
    body.push(gradCard(UID, 'cool', 36, y, 648, 66, '#aebcd2'));
    body.push(`<text class="dia-title" x="52" y="${y + 24}" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 46}" font-size="9.5">${note}</text>`);
    body.push(`<text class="dia-mono" x="430" y="${y + 26}" text-anchor="end" font-size="13" fill="var(--ink)" font-weight="650">attention ${a}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 26}" text-anchor="end" font-size="13" fill="var(--seal-deep)" font-weight="650">recurrent ${r}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="430" y="${y + 46}" text-anchor="end" font-size="9">跨位置一次读全前缀</text>`);
    body.push(`<text class="dia-sub dia-mono" x="668" y="${y + 46}" text-anchor="end" font-size="9">隐状态逐步传递</text>`);
  });

  // 交叉点生长条：causal 2T²d = 2Td² → T = d
  body.push(cap(36, 300, '计算量交叉点（causal，d = 4096）：T = d 时两侧相等，T 更长 attention 更贵 —— 它赢的是上面后两行', { size: 10 }));
  body.push(cap(150, 322, 'T = 1024', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="311" width="26" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(194, 322, 'attention 更省', { size: 9 }));
  body.push(cap(150, 344, 'T = 4096', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="333" width="104" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(272, 344, '交叉点 T = d', { size: 9, weight: '650' }));
  body.push(cap(150, 366, 'T = 16384', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="160" y="355" width="416" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(584, 366, 'attention 更贵', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 388, '条长 ∝ T（1:4:16）；现代训练 T 从数千到十余万，已越过交叉点', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sunkStrip(36, 400, 648, '一句话：T 在数千到数万时交易划算；T 继续涨，重新谈判它的是 4.1–4.4（KV 压缩 / 稀疏 / 线性化 / hybrid）'));

  return scene(720, 440, body, { label: '设计约束三指标：attention 对 recurrent 在每层计算量、串行操作数、最大路径长度三行打分，O(1) 并行与路径换 T² 计算；计算量交叉点 T=d' }).svg();
}

/* ============================================================
 * 2.1 §6（afterHeading）— recurrence 的两条数学代价
 * ============================================================ */
function recurrenceCost() {
  const UID = 'p2rc';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['chain', '#f8ebe6', '#f1d8cf'], ['state', '#f7edde', '#f0e1c8'], ['attn', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'recurrence 的两条代价：依赖链不可并行 + 固定维状态的信息瓶颈', { size: 12.5, color: 'var(--ink-soft)' }));

  // 代价一：串行链 h1→h2→…→hT
  body.push(gradCard(UID, 'chain', 36, 48, 648, 96, '#cf9d92'));
  body.push(cap(52, 70, '代价一 · 关键路径长 T：h_t 必须等 h_{t−1} 就绪，任何调度都压不短', { size: 10.5, color: 'var(--seal-deep)' }));
  const hx = [70, 160, 250, 340];
  hx.forEach((x, i) => {
    const n = node({ id: `h${i}`, x, y: 84, w: 64, h: 34, role: 'op', title: `h${i + 1}`, mono: true, titleSize: 12 });
    nodes.push(n); body.push(n.svg);
    if (i < 3) { body.push(edge([x + 64, 101], [x + 90, 101], { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `c${i}` })); body.push(arrowHead(x + 90, 101, 1, 0)); }
  });
  body.push(cap(430, 105, '… → h_T', { mono: true, size: 12 }));
  body.push(cap(52, 134, '序列加长一倍，墙上时间跟着涨一倍，加卡救不了时间维；attention 一层内全部 score 同时可算，链长 O(1)', { size: 9.5 }));

  // 代价二：固定维状态 vs 增长前缀
  body.push(gradCard(UID, 'state', 36, 160, 316, 130, '#cbb98d'));
  body.push(cap(52, 182, '代价二 · 信息瓶颈', { size: 11, weight: '650' }));
  body.push(cap(52, 202, '前缀 x_≤t 有 V^t 种取值，需求随 t 线性涨', { size: 9.5 }));
  body.push(cap(52, 220, '状态 h_t 维度 d_h 固定，容量被封顶', { size: 9.5 }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="52" y="232" width="120" height="16" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="54" y="234" width="116" height="12" rx="3" fill="url(#${UID}-state)"/>`);
  body.push(cap(112, 244, '容量 ≈ 32·d_h bits', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0.25" x="180" y="232" width="150" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(255, 244, '需求 t·log₂V（随 t 涨）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(52, 272, 't·log₂V > 32·d_h 后映射必然多对一，旧信息被挤出', { size: 9, color: 'var(--ink-faint)' }));

  // 对照：attention 直接读全前缀
  body.push(gradCard(UID, 'attn', 368, 160, 316, 130, '#a9bfa9'));
  body.push(cap(384, 182, '对照 · attention 不压缩', { size: 11, weight: '650' }));
  body.push(cap(384, 202, '位置 t 的 query 直接读全部前缀的 K/V', { size: 9.5 }));
  body.push(cap(384, 220, '信息不经过固定维瓶颈，路径 O(1)', { size: 9.5 }));
  body.push(cap(384, 244, '代价：把「不压缩」物化成随 t 线性增长的', { size: 9.5 }));
  body.push(cap(384, 262, 'KV cache（1.2 第 8 节第三项，推导在 2.4）', { size: 9.5 }));
  body.push(cap(384, 280, '—— 用随长度增长的内存替代信息瓶颈', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sunkStrip(36, 306, 648, '算例（GPT-2 词表 V=50257、d_h=4096、fp32）：交叉点 t ≈ 8400，此后每写入一个新 token 都要覆盖旧内容'));
  body.push(cap(36, 350, '这是上界估算，不是不可能定理：实际熵率远低于 log₂V；但「容量与 t 无关、需求与 t 成正比」这个结构性事实不变', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: 'recurrence 两代价：串行依赖链 h1 到 hT 关键路径长 T 不可并行；固定维状态容量 32d_h bits 对增长需求 t log2 V 的信息瓶颈，交叉点约 8400；attention 直接读全前缀以 KV cache 替代' }).svg();
}

/* ============================================================
 * 2.1 §7（block 1）— 三种架构形态
 * ============================================================ */
function threeForms() {
  const UID = 'p2tf';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['enc', '#ecf0f6', '#dfe6ef'], ['dec', '#f0f0f4', '#e4e4ec'], ['data', '#f3f1ea', '#e8e4d8']]));

  body.push(cap(24, 24, '同一套 residual stream + attention 组件，按可见性 mask 与连接方式组装成三种形态（§7）', { size: 12, color: 'var(--ink-soft)' }));

  const ZX = [24, 252, 480], ZW = 216;
  body.push(zone({ x: ZX[0], y: 42, w: ZW, h: 232, label: 'encoder-only · M ≡ 0 双向' }));
  body.push(zone({ x: ZX[1], y: 42, w: ZW, h: 232, label: 'encoder-decoder' }));
  body.push(zone({ x: ZX[2], y: 42, w: ZW, h: 232, label: 'decoder-only · M = 下三角' }));

  const ax = [46, 88, 130, 172];
  ax.forEach((x, i) => {
    const n = node({ id: `a_t${i}`, x, y: 76, w: 34, h: 28, role: 'data', title: `x${i + 1}`, mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });
  const encA = node({ id: 'encA', x: 52, y: 152, w: 144, h: 44, role: 'op', title: '[enc 层 ×L]', mono: true, titleSize: 12 });
  const outA = node({ id: 'outA', x: 52, y: 218, w: 144, h: 40, role: 'proj', title: '每位置向量', sub: '分类 / 检索', titleSize: 11.5, subSize: 10 });
  [encA, outA].forEach((n) => { nodes.push(n); body.push(n.svg); });
  ax.forEach((x) => body.push(darrow(x + 17, 108, 148)));
  body.push(darrow(124, 200, 214));

  const src = node({ id: 'src', x: 268, y: 86, w: 56, h: 34, role: 'data', title: 'src', mono: true, titleSize: 11.5 });
  const encB = node({ id: 'encB', x: 348, y: 82, w: 104, h: 42, role: 'op', title: '[enc ×L]', sub: 'M ≡ 0', mono: true, titleSize: 11.5, subSize: 10 });
  const tgt = node({ id: 'tgt', x: 268, y: 172, w: 56, h: 34, role: 'data', title: 'tgt', mono: true, titleSize: 11.5 });
  const decB = node({ id: 'decB', x: 348, y: 168, w: 104, h: 42, role: 'op', title: '[dec ×L]', sub: '下三角 + cross', mono: true, titleSize: 11.5, subSize: 9.5 });
  [src, encB, tgt, decB].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(src, encB, { nodes, pulse: true, dur: 1.8, delay: 0, uid: UID, eid: 'b1' }));
  body.push(edge(tgt, decB, { nodes, pulse: true, dur: 1.8, delay: 0.3, uid: UID, eid: 'b2' }));
  body.push(edge(encB, decB, { nodes, portFrom: encB.bottom, portTo: decB.top, pulse: true, dur: 1.8, delay: 0.6, uid: UID, eid: 'b3', strong: true }));
  body.push(cap(462, 130, 'cross-attn：', { size: 9, anchor: 'end' }));
  body.push(cap(462, 142, 'K/V 来自 enc 输出', { size: 9, anchor: 'end' }));
  body.push(cap(400, 238, '▼ 预测目标序列', { size: 10, anchor: 'middle' }));

  const cx = [502, 546, 590, 634];
  cx.forEach((x, i) => {
    const n = node({ id: `c_t${i}`, x, y: 76, w: 34, h: 28, role: 'data', title: `x${i + 1}`, mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
    if (i < 3) body.push(edge([x + 34, 90], [x + 44, 90], { nodes, pulse: true, dur: 1.4, delay: i * 0.25, uid: UID, eid: `c${i}` }));
  });
  const decC = node({ id: 'decC', x: 510, y: 152, w: 144, h: 44, role: 'op', title: '[dec 层 ×L]', mono: true, titleSize: 12 });
  nodes.push(decC); body.push(decC.svg);
  cx.forEach((x, i) => body.push(edge([x + 17, 104], [x + 17, 152], { nodes, pulse: true, dur: 1.5, delay: 0.4 + i * 0.15, uid: UID, eid: `cd${i}`, arrow: false })));
  body.push(cap(582, 228, '▼ 预测下一 token', { size: 10, anchor: 'middle' }));

  body.push(cap(132, 298, 'BERT 家族', { size: 10.5, anchor: 'middle' }));
  body.push(cap(360, 298, 'T5 · Transformer 原文（翻译）', { size: 10.5, anchor: 'middle' }));
  body.push(cap(588, 298, 'GPT · Llama · OLMo · Qwen · DeepSeek', { size: 9.5, anchor: 'middle', mono: true }));
  body.push(sealCallout(24, 312, 672, '训练信号密度：CLM 对长度 T 的序列给出 T 个监督位置 —— 同样文本预算下 decoder-only 榨出的梯度信号最多', 26));

  return scene(720, 350, body, { label: '三种架构形态：encoder-only 双向每位置向量、encoder-decoder 带 cross-attn 读 enc 输出、decoder-only 因果预测下一 token；CLM 训练信号密度最高' }).svg();
}

/* ============================================================
 * 2.2 §1+§2（block 0）— 字符串 → bytes → tokens → embedding
 * ============================================================ */
function tokenPipeline() {
  const UID = 'p2tk';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['cache', '#f5efe2', '#ece0c8'], ['proj', '#ecf0f6', '#dfe6ef'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(28, 24, '从字符串到向量：数据进模型的第一段链路（§1）；tokenizer 训练 = 一次性压缩问题求解（§2）', { size: 12, color: 'var(--ink-soft)' }));

  const s1 = node({ id: 's1', x: 28, y: 54, w: 104, h: 52, role: 'data', title: '"newest"', sub: '原始字符串', mono: true, titleSize: 12, subSize: 10 });
  const s2 = node({ id: 's2', x: 182, y: 54, w: 196, h: 52, role: 'data', title: '[110, 101, 119, 101, 115, 116]', sub: 'byte 序列 · 256 基元', mono: true, titleSize: 10, subSize: 9.5 });
  const s3 = node({ id: 's3', x: 428, y: 54, w: 116, h: 52, role: 'data', title: '["new", "est"]', sub: 'token → id', mono: true, titleSize: 10.5, subSize: 10 });
  const s4 = node({ id: 's4', x: 594, y: 54, w: 112, h: 52, role: 'cache', title: 'e_t = E_{id,:}', sub: '查表 · 不做乘加', mono: true, titleSize: 10.5, subSize: 9.5 });
  const s5 = node({ id: 's5', x: 594, y: 142, w: 120, h: 48, role: 'proj', title: 'embedding [T, d]', sub: 'stream 起点（2.1 式 1）', mono: true, titleSize: 10, subSize: 8.5 });
  [s1, s2, s3, s4, s5].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(s1, s2, { nodes, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'p1' }));
  body.push(cap(157, 46, 'UTF-8 编码', { size: 9.5, anchor: 'middle' }));
  body.push(edge(s2, s3, { nodes, pulse: true, dur: 1.6, delay: 0.25, uid: UID, eid: 'p2' }));
  body.push(cap(403, 46, 'BPE 切分', { size: 9.5, anchor: 'middle' }));
  body.push(edge(s3, s4, { nodes, pulse: true, dur: 1.6, delay: 0.5, uid: UID, eid: 'p3' }));
  body.push(cap(569, 46, '查表', { size: 9.5, anchor: 'middle' }));
  body.push(edge(s4, s5, { nodes, portFrom: s4.bottom, portTo: s5.top, pulse: true, dur: 1.4, delay: 0.75, uid: UID, eid: 'p4' }));

  // 副板：BPE 贪心压缩（四轮真实手算例 79→70→61→54→47），条高 ∝ 语料总长（1.05 px/符号）
  body.push(zone({ x: 28, y: 142, w: 556, h: 168, label: 'BPE 训练 = 贪心压缩（§2 手算例，条高 ∝ 符号总长）' }));
  const rounds = [
    { v: 79, m: '—', tag: '轮 0' },
    { v: 70, m: 'e+s→es', tag: '轮 1 · 9 次' },
    { v: 61, m: 'es+t→est', tag: '轮 2 · 9 次' },
    { v: 54, m: 'l+o→lo', tag: '轮 3 · 7 次' },
    { v: 47, m: 'lo+w→low', tag: '轮 4 · 7 次' },
  ];
  const base = 276, scale = 1.05;
  rounds.forEach((r, i) => {
    const bx = 216 + i * 74, bh = r.v * scale;
    body.push(`<rect class="dia-bar dia-bar-warm sig-bar" style="--i:${(i * 0.35).toFixed(2)}" x="${bx}" y="${base - bh}" width="52" height="${bh}" rx="3"/>`);
    body.push(cap(bx + 26, base - bh - 6, String(r.v), { mono: true, size: 10, anchor: 'middle', color: 'var(--ink)' }));
    body.push(cap(bx + 26, base + 14, r.m, { mono: true, size: 9, anchor: 'middle' }));
    body.push(cap(bx + 26, base + 27, r.tag, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(`<line class="dia-edge" x1="204" y1="${base}" x2="570" y2="${base}"/>`);
  body.push(cap(198, 262, '语料符号总长', { size: 9, anchor: 'end' }));

  body.push(cap(28, 328, '一次加权频次 c 的 merge 把 c 处「两符号」换成「一符号」：语料总长恰减 c —— 79 → 47（−40%）；merge 可组合 → token 带层级结构', { size: 10 }));
  body.push(cap(28, 346, 'byte-level 起点（256 个基元）：任何字符串皆可编码，OOV 机制上不存在', { size: 10 }));
  body.push(cap(28, 364, 'GPT-2 词表 50257 = 256 + 50000 merge + 1 特殊 token；CJK 单字最坏 3 token（§3）', { size: 10 }));

  return scene(720, 378, body, { label: '字符串经 UTF-8、BPE 切分、embedding 查表进入模型；副板为 BPE 四轮 merge 的语料压缩，条高按符号总长 79 到 47 比例绘制' }).svg();
}

/* ============================================================
 * 2.2 §7（afterHeading）— vocab size 三方权衡
 * ============================================================ */
function vocabTradeoff() {
  const UID = 'p2vt';
  const body = [];
  body.push(gradDefs(UID, [['seq', '#ecf2ec', '#dfe9df'], ['param', '#f8ebe6', '#f1d8cf'], ['learn', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 26, '词表取 5 万还是 26 万：V 同时拉扯三个方向，五档真实取值是不同数据配比下的最优解', { size: 12, color: 'var(--ink-soft)' }));

  // 三方权衡卡
  const cards = [
    ['seq', 36, 'V 大 ⇒ T 小', '序列长度一侧', ['merge 越多压缩越高，', '同字节文本 token 更少；', 'attention O(T²d) 与', '串行 decode 步数随 T 省'], '把 V 往大推', '#a9bfa9'],
    ['param', 252, 'V 大 ⇒ 开销大', '参数与 softmax 一侧', ['untied 时 embedding +', '输出头共 2Vd；', 'Llama-3.1-8B 为 1.05B，', '占 8.03B 的 13.1%'], '把 V 往小压', '#cf9d92'],
    ['learn', 468, 'V 大 ⇒ 难学', '长尾学习一侧', ['词表越大长尾越长，', '低频 token 行更新少', '（cold rows）；', 'uniform 基线 ln V 抬高'], '把 V 往小压', '#cbb98d'],
  ];
  cards.forEach(([g, x, title, sub, lines, force, stroke]) => {
    body.push(gradCard(UID, g, x, 48, 216, 150, stroke));
    body.push(`<text class="dia-title" x="${x + 14}" y="72" font-size="12.5">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="90" font-size="9.5">${sub}</text>`);
    lines.forEach((w, i) => body.push(cap(x + 14, 112 + i * 16, w, { size: 8.8 })));
    body.push(`<text class="dia-mono" x="${x + 14}" y="186" font-size="10" fill="${force.includes('大') ? 'var(--ink-soft)' : 'var(--seal-deep)'}" font-weight="650">${force}</text>`);
  });

  // 五档词表生长条（∝ V，0.0016 px/单位 → 50257≈80, 262144≈419）
  body.push(cap(36, 222, '五档真实词表（条长 ∝ V）：不是「越大越好」的爬坡，而是三方权衡的不同取点', { size: 10 }));
  const vocabs = [['GPT-2', 50257], ['Llama-3.1', 128256], ['Qwen3', 151936], ['Gemma 2', 256128], ['Gemma 3', 262144]];
  vocabs.forEach(([name, v], i) => {
    const y = 236 + i * 24;
    body.push(cap(130, y + 11, name, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="140" y="${y}" width="${(v * 0.0016).toFixed(1)}" height="14" rx="3" fill="${i === 0 ? '#c9c4b8' : '#aebcd2'}"/>`);
    body.push(cap(140 + v * 0.0016 + 8, y + 11, String(v), { mono: true, size: 9 }));
  });

  body.push(sunkStrip(36, 366, 648, 'Llama-3.1-8B：2Vd = 2×128256×4096 = 1.05×10⁹ 参数（占 13.1%）；输出头每 token 前向同为 2Vd FLOPs，约占 7%'));
  body.push(cap(36, 410, '多语言与代码占比不同，最优 V 不同：CJK 单字最坏 3 token，覆盖不足直接抬高该语言 fertility（§6）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 424, body, { label: 'vocab size 三方权衡：V 大则序列 T 小但参数 softmax 开销大且长尾难学；五档真实词表 50257 到 262144 条长按比例，Llama 2Vd 占 13.1%' }).svg();
}

/* ============================================================
 * 2.2 §9（afterHeading）— weight tying：一份参数干两份活
 * ============================================================ */
function tyingGradients() {
  const UID = 'p2ty';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['E', '#f5efe2', '#ece0c8'], ['out', '#f8ebe6', '#f1d8cf'], ['in', '#ecf0f6', '#dfe6ef'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'weight tying：输出头与输入 embedding 共享同一矩阵 E，一份参数干两份活，两路梯度互相拉扯', { size: 12, color: 'var(--ink-soft)' }));

  // 共享矩阵 E 居中
  const E = node({ id: 'E', x: 280, y: 120, w: 160, h: 64, role: 'cache', title: 'E = W_U', sub: '共享词表矩阵 V×d', mono: true, titleSize: 13, subSize: 10 });
  nodes.push(E); body.push(E.svg);

  // 输出角色（左上）：每个位置更新每一行
  body.push(gradCard(UID, 'out', 36, 56, 220, 76, '#cf9d92'));
  body.push(`<text class="dia-title" x="52" y="80" font-size="12">输出角色（分类器）</text>`);
  body.push(`<text class="dia-sub" x="52" y="98" font-size="9.5">梯度 Σ r_t·h_tᵀ，r_t = q_t − δ</text>`);
  body.push(`<text class="dia-sub" x="52" y="116" font-size="9.5">每个位置更新每一行（非目标行也 >0）</text>`);
  body.push(edge([256, 94], E, { nodes, portTo: E.left, pulse: true, dur: 1.5, delay: 0.2, uid: UID, eid: 'o' }));
  body.push(arrowHead(E.left[0], E.left[1], 1, 0));

  // 输入角色（左下）：只在出现时更新该行
  body.push(gradCard(UID, 'in', 36, 176, 220, 76, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="200" font-size="12">输入角色（特征）</text>`);
  body.push(`<text class="dia-sub" x="52" y="218" font-size="9.5">梯度 Σ o_tᵀ·g_t，只在 x_t = v 时</text>`);
  body.push(`<text class="dia-sub" x="52" y="236" font-size="9.5">更新第 v 行（稀疏，cold rows）</text>`);
  body.push(edge([256, 214], E, { nodes, portTo: E.left, pulse: true, dur: 1.5, delay: 0.6, uid: UID, eid: 'i' }));
  body.push(arrowHead(E.left[0], E.left[1], 1, 0));

  // 右侧：两个角色对同一向量的不同需求
  body.push(gradCard(UID, 'warm', 464, 56, 220, 196, '#cbb98d'));
  body.push(`<text class="dia-title" x="480" y="80" font-size="12">同一行 E_v 的两难</text>`);
  body.push(cap(480, 102, '作分类器：要与「应当预测 v」', { size: 9.5 }));
  body.push(cap(480, 118, '的隐状态方向对齐', { size: 9.5 }));
  body.push(cap(480, 140, '作输入特征：要编码「v 出现了」', { size: 9.5 }));
  body.push(cap(480, 156, '对后续预测有用的信息', { size: 9.5 }));
  body.push(cap(480, 180, '高频功能词：输入信息量低、', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(480, 196, '作目标出现频繁 → 两方向不重合', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(480, 220, 'tied 行被迫折中；untie 让两份', { size: 9.5 }));
  body.push(cap(480, 236, '几何各自收敛', { size: 9.5 }));
  body.push(edge(E, [464, 154], { nodes, portFrom: E.right, pulse: true, dur: 1.5, delay: 1.0, uid: UID, eid: 'r' }));
  body.push(arrowHead(464, 154, 1, 0));

  body.push(sunkStrip(36, 272, 648, '式 (10)：∂L/∂E = Σ r_t·h_tᵀ（输出）+ Σ o_tᵀ·g_t（输入）；参数量从 2Vd 降为 Vd'));
  body.push(cap(36, 314, 'GPT-2 tied：层参数 84.9M + 词表 38.6M ≈ 123.5M（通行 124M）；untie 要多约 31% 参数', { size: 9.5 }));
  body.push(cap(36, 332, '现代 8B 锚点（Llama-3.1 / Qwen3 / OLMo-2）tie_word_embeddings 全 false：2Vd 只占 13%–15%，买得起了', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 348, body, { label: 'weight tying 两路梯度：输出角色每位置更新每行、输入角色只在出现时更新该行，共享 E 被迫折中；参数量 2Vd 降 Vd，GPT-2 tied 124M，现代 8B 全 untied' }).svg();
}

/* ============================================================
 * 2.2 §11（block 1）— BLT：熵驱动的动态 patch
 * ============================================================ */
function bltEntropy() {
  const UID = 'p2blt';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['op', '#f0f0f4', '#e4e4ec'], ['attn', '#f9eeea', '#f1d8cf']]));

  body.push(cap(28, 24, 'BLT：码本不冻结 —— patch 边界由逐位熵驱动，算力按不确定性分配（§11，熵值为示意）', { size: 12, color: 'var(--ink-soft)' }));

  // 熵条 + byte 行（示意熵值，条高 ∝ 熵；阈值 12）
  const H = [5, 4, 5, 22, 17, 5, 4, 6];
  const bx = (i) => 52 + i * 66;
  body.push(`<line x1="40" y1="52" x2="566" y2="52" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>`);
  body.push(cap(574, 55, '熵阈值', { size: 9, color: 'var(--seal)' }));
  H.forEach((h, i) => {
    const hot = h > 12;
    body.push(`<rect class="dia-bar ${hot ? 'dia-bar-seal' : 'dia-bar-warm'} sig-bar" style="--i:${(i * 0.18).toFixed(2)}" x="${bx(i) + 10}" y="${64 - h}" width="32" height="${h}" rx="2"/>`);
    const n = node({ id: `b${i}`, x: bx(i), y: 74, w: 52, h: 32, role: 'data', title: `b${i + 1}`, mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(596, 94, '…', { mono: true, size: 13 }));
  [243, 375].forEach((x) => {
    body.push(`<line x1="${x}" y1="68" x2="${x}" y2="116" stroke="var(--seal)" stroke-width="1.4" stroke-dasharray="3 3"/>`);
  });
  body.push(cap(243, 130, '✂', { size: 11, anchor: 'middle', color: 'var(--seal)' }));
  body.push(cap(375, 130, '✂', { size: 11, anchor: 'middle', color: 'var(--seal)' }));

  const p1 = node({ id: 'p1', x: 52, y: 138, w: 184, h: 36, role: 'cache', title: '[b1 b2 b3]', mono: true, titleSize: 11 });
  const p2 = node({ id: 'p2', x: 250, y: 138, w: 118, h: 36, role: 'cache', title: '[b4 b5]', mono: true, titleSize: 11 });
  const p3 = node({ id: 'p3', x: 382, y: 138, w: 184, h: 36, role: 'cache', title: '[b6 b7 b8]', mono: true, titleSize: 11 });
  [p1, p2, p3].forEach((n) => { nodes.push(n); body.push(n.svg); });
  [[144, 1], [309, 3], [474, 5]].forEach(([x, i]) => {
    body.push(edge([x, 106], [x, 138], { nodes, pulse: true, dur: 1.4, delay: 0.3 + i * 0.2, uid: UID, eid: `g${i}`, arrow: false }));
  });
  body.push(cap(340, 192, 'patch 长度随可预测性变化：可预测区段合并、高不确定区段细切', { size: 10, anchor: 'middle' }));

  const enc = node({ id: 'enc', x: 60, y: 216, w: 160, h: 46, role: 'op', title: 'byte encoder', sub: '轻量 · patch → 向量', mono: true, titleSize: 11.5, subSize: 9.5 });
  const lat = node({ id: 'lat', x: 300, y: 210, w: 200, h: 56, role: 'attn', title: 'latent transformer', sub: '大 · 主算力在 patch 级', mono: true, titleSize: 12, subSize: 9.5 });
  const dec = node({ id: 'dec', x: 566, y: 216, w: 140, h: 46, role: 'op', title: 'byte decoder', sub: '轻量 · 逐 byte 展开', mono: true, titleSize: 11.5, subSize: 9.5 });
  [enc, lat, dec].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([140, 174], enc, { nodes, portTo: enc.top, pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 'e0' }));
  body.push(edge(enc, lat, { nodes, pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 'e1' }));
  body.push(edge(lat, dec, { nodes, pulse: true, dur: 1.6, delay: 1.2, uid: UID, eid: 'e2' }));

  body.push(cap(28, 296, '对照静态码本：byte 序列 ≈ 4× token 序列长 → byte 侧只能轻量；2Vd 词表矩阵整体消失（§7 第二项）', { size: 10.5 }));
  body.push(cap(28, 314, 'FLOP 对齐 scaling 对照（至 8B 参数 / 4T bytes）：固定推理 FLOPs 下追平或超过 BPE 基线', { size: 10.5 }));

  return scene(720, 328, body, { label: 'BLT：逐位熵超阈值处切出变长 patch（熵值示意），轻量 byte 编解码夹住大 latent transformer；2Vd 词表矩阵消失' }).svg();
}

/* ============================================================
 * 2.3 §2（block 0）— 单头 scaled dot-product attention
 * ============================================================ */
function attnSingleHead() {
  const UID = 'p2a1';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['proj', '#ecf0f6', '#dfe6ef'], ['attn', '#f9eeea', '#f1d8cf']]));

  body.push(cap(28, 24, 'scaled dot-product attention：同一份 x 读三次、读出三个角色（式 3–4）', { size: 12, color: 'var(--ink-soft)' }));

  const X = node({ id: 'X', x: 24, y: 128, w: 120, h: 56, role: 'data', title: 'X [B, T, d]', sub: 'RMSNorm(x) 输出', mono: true, titleSize: 11.5, subSize: 9.5 });
  const Q = node({ id: 'Q', x: 210, y: 36, w: 140, h: 42, role: 'proj', title: 'Q [B, T, d_k]', mono: true, titleSize: 11.5 });
  const K = node({ id: 'K', x: 210, y: 128, w: 140, h: 42, role: 'proj', title: 'K [B, T, d_k]', mono: true, titleSize: 11.5 });
  const V = node({ id: 'V', x: 210, y: 220, w: 140, h: 42, role: 'proj', title: 'V [B, T, d_k]', mono: true, titleSize: 11.5 });
  [X, Q, K, V].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(X, Q, { nodes, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'q' }));
  body.push(arrowHead(210, 57, 0, 1));
  body.push(cap(176, 52, 'W^Q', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(edge(X, K, { nodes, pulse: true, dur: 1.6, delay: 0.15, uid: UID, eid: 'k' }));
  body.push(arrowHead(210, 149, 1, 0));
  body.push(cap(176, 122, 'W^K', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(edge(X, V, { nodes, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'v' }));
  body.push(arrowHead(210, 241, 0, 1));
  body.push(cap(176, 236, 'W^V', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(280, 100, '要找什么', { size: 9, anchor: 'middle' }));
  body.push(cap(280, 192, '广告什么', { size: 9, anchor: 'middle' }));
  body.push(cap(280, 284, '交付什么', { size: 9, anchor: 'middle' }));

  const S = node({ id: 'S', x: 420, y: 64, w: 170, h: 56, role: 'attn', title: 'S = QKᵀ/√d_k', sub: '[B, T, T] · 随 T² 增长', mono: true, titleSize: 12, subSize: 9.5 });
  const P = node({ id: 'P', x: 420, y: 168, w: 170, h: 46, role: 'attn', title: 'P [B, T, T]', sub: '行和为 1', mono: true, titleSize: 11.5, subSize: 10 });
  const O = node({ id: 'O', x: 420, y: 260, w: 170, h: 46, role: 'data', title: 'O = PV', sub: '[B, T, d_k]', mono: true, titleSize: 12, subSize: 10 });
  [S, P, O].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(Q, [420, 80], { nodes, pulse: true, dur: 1.6, delay: 0.45, uid: UID, eid: 'qs' }));
  body.push(arrowHead(420, 80, 1, 0));
  body.push(edge(K, [420, 104], { nodes, pulse: true, dur: 1.6, delay: 0.55, uid: UID, eid: 'ks' }));
  body.push(arrowHead(420, 104, 1, 0));
  body.push(edge(S, P, { nodes, pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'sp' }));
  body.push(arrowHead(420, 191, 1, 0));
  body.push(cap(610, 148, 'softmax 逐行（式 2）', { size: 9.5, anchor: 'middle' }));
  body.push(edge(P, O, { nodes, pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'po' }));
  body.push(arrowHead(420, 283, 1, 0));
  body.push(edge(V, [420, 295], { nodes, pulse: true, dur: 1.8, delay: 0.7, uid: UID, eid: 'vo', strong: true }));
  body.push(arrowHead(420, 295, 1, 0));
  body.push(cap(392, 292, '加权和', { size: 9, anchor: 'end' }));

  body.push(cap(28, 326, 'score 经低秩双线性透镜：⟨q_t, k_s⟩ = x_t·(W^Q W^Kᵀ)·x_s —— d = 4096、d_k = 128 时即 d 维内容的 3% 截面（§2）', { size: 10.5 }));
  body.push(cap(28, 344, '缩放 1/√d_k 不是调参产物：Var(q·k) = d_k（§3 四步推导链），幂次 1/2 唯一', { size: 10.5 }));

  return scene(720, 360, body, { label: '单头 attention：X 经三投影得 Q/K/V（要找/广告/交付），打分 S=QKᵀ/√d_k、softmax 得 P、加权和 O=PV；score 是 rank-128 低秩透镜' }).svg();
}

/* ============================================================
 * 2.3 §3（afterHeading）— √d_k 四步推导链
 * ============================================================ */
function sqrtChain() {
  const UID = 'p2sq';
  const body = [];
  body.push(gradDefs(UID, [['s1', '#f7edde', '#f0e1c8'], ['s2', '#f8ebe6', '#f1d8cf'], ['s3', '#eef1f4', '#e2e7ec'], ['s4', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 26, '为什么除数恰好是 √d_k：方差 → 饱和 → Jacobian → 梯度消失，四步推出幂次 1/2 唯一', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s1', '① 方差', 'Var(q·k) = d_k', ['d_k 个独立零均值项之和', 'd_k=128：score≈O(11)'], '#cbb98d'],
    ['s2', '② 饱和', 'p_max ≈ 0.8–0.94', ['不缩放：中位 key', '权重 ~1e-18（机器零）'], '#cf9d92'],
    ['s3', '③ Jacobian', 'J = diag(p) − ppᵀ', ['∂L/∂z_j = p_j(g_j − ḡ)', '行和为 0'], '#aebcd2'],
    ['s4', '④ 梯度消失', '‖∂L/∂z‖∞ ≤ 2ε‖g‖∞', ['饱和亏空 ε 压制整行', 'one-hot 行梯度死胡同'], '#cf9d92'],
  ];
  steps.forEach(([g, name, formula, lines, stroke], i) => {
    const x = 36 + i * 165;
    body.push(gradCard(UID, g, x, 50, 156, 104, stroke));
    body.push(`<text class="dia-title" x="${x + 12}" y="74" font-size="12">${name}</text>`);
    body.push(`<text class="dia-mono" x="${x + 12}" y="96" font-size="10.5" fill="var(--ink)" font-weight="650">${formula}</text>`);
    body.push(cap(x + 12, 116, lines[0], { size: 8.5 }));
    body.push(cap(x + 12, 130, lines[1], { size: 8.5 }));
    if (i < 3) { body.push(edge([x + 156, 102], [x + 165, 102], { pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `s${i}` })); body.push(arrowHead(x + 165, 102, 1, 0)); }
  });

  // 缩放前后对照条
  body.push(gradCard(UID, 'ok', 36, 176, 648, 96, '#a9bfa9'));
  body.push(cap(52, 198, '缩放 z/√d_k 让 Var = 1：softmax 落回敏感区，每个 key 都握非零权重', { size: 10.5, weight: '650' }));
  body.push(cap(150, 222, '不缩放 p_max', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="211" width="420" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(588, 222, '≈0.94 近 one-hot', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(150, 246, '缩放后 p_max', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="235" width="4" height="14" rx="2" fill="#a9bfa9"/>`);
  body.push(cap(172, 246, '≈ 0.009（接近均匀起步）', { mono: true, size: 9 }));
  body.push(cap(52, 264, '条长 ∝ p_max；d_k=128、T=4096 代入', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkStrip(36, 288, 648, '幂次 1/2 唯一：α=0 方差随 d_k 涨→饱和；α=1 方差→0→恒均匀检索消失；α=1/2 让方差与 d_k 无关'));
  body.push(cap(36, 330, 'A1 是初始化近似；训练中 logit 增长超出它 → QK-Norm 封顶（2.7 §7）。RoPE 正交旋转不改范数，方差结论原样成立（2.5）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 344, body, { label: '√d_k 四步推导链：方差 d_k、饱和 p_max 0.8-0.94、Jacobian diag(p)-ppᵀ、梯度消失 2ε 压制；缩放后 p_max 0.009，幂次 1/2 唯一' }).svg();
}

/* ============================================================
 * 2.3 §5（block 1）— multi-head：32 个低秩透镜并行
 * ============================================================ */
function attnMultiHead() {
  const UID = 'p2a2';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['proj', '#ecf0f6', '#dfe6ef'], ['attn', '#f9eeea', '#f1d8cf']]));

  body.push(cap(28, 24, 'multi-head：H 个 rank-128 透镜并行，concat 后一次 W^O 汇合（式 11，Llama-3.1-8B 数值）', { size: 12, color: 'var(--ink-soft)' }));

  const X = node({ id: 'X', x: 20, y: 140, w: 116, h: 52, role: 'data', title: 'X [B, T, 4096]', mono: true, titleSize: 10.5 });
  const QKV = node({ id: 'QKV', x: 170, y: 128, w: 160, h: 64, role: 'proj', title: 'W_q / W_k / W_v', sub: '各 d×d 整拼成块', mono: true, titleSize: 11.5, subSize: 10 });
  [X, QKV].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(X, QKV, { nodes, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'x' }));
  body.push(cap(420, 34, 'view/transpose → [B, 32, T, 128] · 每 head 独立打分', { mono: true, size: 9 }));

  const heads = [
    { id: 'h1', y: 46, t: 'head 1', s: 'S_1 → P_1 → O_1' },
    { id: 'h2', y: 118, t: 'head 2', s: 'S_2 → P_2 → O_2' },
    { id: 'hd', y: 190, t: '⋮', s: '… 共 32 个 …' },
    { id: 'h32', y: 262, t: 'head 32', s: 'S_32 → P_32 → O_32' },
  ];
  const delays = [0.2, 0.35, 0.5, 0.65];
  heads.forEach((hh, i) => {
    const n = node({ id: hh.id, x: 430, y: hh.y, w: 150, h: 48, role: 'attn', title: hh.t, sub: hh.s, mono: true, titleSize: 11.5, subSize: 9 });
    nodes.push(n); body.push(n.svg);
    body.push(edge(QKV, n, { nodes, portFrom: QKV.right, pulse: true, dur: 1.7, delay: delays[i], uid: UID, eid: `h${i}` }));
  });

  const cc = node({ id: 'cc', x: 618, y: 140, w: 92, h: 64, role: 'proj', title: 'concat', sub: '+ W^O', mono: true, titleSize: 11.5, subSize: 10 });
  nodes.push(cc); body.push(cc.svg);
  heads.forEach((hh, i) => {
    body.push(edge(hh.id, cc, { nodes, portTo: cc.left, pulse: true, dur: 1.7, delay: 0.9 + delays[i] * 0.5, uid: UID, eid: `o${i}` }));
  });
  body.push(cap(664, 228, '→ [B, T, 4096]', { mono: true, size: 9.5, anchor: 'middle' }));

  body.push(cap(28, 332, '参数量：三块 QKV + W^O = 4d²，与 H 无关（H 加倍则 d_k 减半，H·d_k = d）—— OLMo-2-7B 恰为 4d²（真 MHA）', { size: 10.5 }));
  body.push(cap(28, 350, '唯一随 H 变的开销项：scores 内存 ∝ H；各头只在 W^O 处汇合一次 —— multi-head ≠ ensemble', { size: 10.5 }));

  return scene(720, 366, body, { label: 'multi-head attention：32 个 rank-128 头各自独立打分，concat 后过 W^O；参数 4d² 与 H 无关，唯一随 H 变的是 scores 内存' }).svg();
}

/* ============================================================
 * 2.4 §4.4（block 1）— decode 步 t 的 cache 读写
 * ============================================================ */
function kvDecodeStep() {
  const UID = 'p2kv';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['proj', '#ecf0f6', '#dfe6ef'], ['cache', '#f5efe2', '#ece0c8'], ['attn', '#f9eeea', '#f1d8cf']]));

  body.push(cap(28, 24, 'decode 步 t（单层）：q 只用一次、K/V 追加进 cache、score 只有单行（§4.4 shape 逐行讲解）', { size: 12, color: 'var(--ink-soft)' }));

  const xt = node({ id: 'xt', x: 24, y: 150, w: 110, h: 50, role: 'data', title: 'x_t', sub: '[B, 1, 4096]', mono: true, titleSize: 12, subSize: 9.5 });
  const qkv = node({ id: 'qkv', x: 178, y: 144, w: 120, h: 56, role: 'proj', title: 'QKV 投影', sub: '只算当前 token', mono: true, titleSize: 11.5, subSize: 9.5 });
  const qt = node({ id: 'qt', x: 350, y: 44, w: 160, h: 46, role: 'data', title: 'q_t [B, 32, 1, 128]', sub: '只用一次，用完就丢（§4.3）', mono: true, titleSize: 10, subSize: 9.5 });
  const kt = node({ id: 'kt', x: 350, y: 124, w: 160, h: 40, role: 'data', title: 'k_t [B, 8, 1, 128]', mono: true, titleSize: 10.5 });
  const vt = node({ id: 'vt', x: 350, y: 196, w: 160, h: 40, role: 'data', title: 'v_t [B, 8, 1, 128]', mono: true, titleSize: 10.5 });
  [xt, qkv, qt, kt, vt].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(xt, qkv, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'x' }));
  body.push(edge(qkv, qt, { nodes, pulse: true, dur: 1.5, delay: 0.2, uid: UID, eid: 'q' }));
  body.push(edge(qkv, kt, { nodes, pulse: true, dur: 1.5, delay: 0.35, uid: UID, eid: 'k' }));
  body.push(edge(qkv, vt, { nodes, pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 'v' }));

  body.push(zone({ x: 556, y: 100, w: 148, h: 150, label: 'cache · 每层一份', tone: 'seal' }));
  const cK = node({ id: 'cK', x: 566, y: 126, w: 128, h: 42, role: 'cache', title: 'K [B, 8, t, 128]', mono: true, titleSize: 9.5 });
  const cV = node({ id: 'cV', x: 566, y: 184, w: 128, h: 42, role: 'cache', title: 'V [B, 8, t, 128]', mono: true, titleSize: 9.5 });
  [cK, cV].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(kt, cK, { nodes, pulse: true, dur: 1.4, delay: 0.7, uid: UID, eid: 'ka' }));
  body.push(edge(vt, cV, { nodes, pulse: true, dur: 1.4, delay: 0.85, uid: UID, eid: 'va' }));
  body.push(cap(552, 118, '按 t 维追加', { size: 9, anchor: 'end' }));

  const sc = node({ id: 'sc', x: 350, y: 272, w: 160, h: 50, role: 'attn', title: 's_t = q_tKᵀ/√D', sub: '[B, 32, 1, t] · 单行', mono: true, titleSize: 10.5, subSize: 9 });
  const ot = node({ id: 'ot', x: 590, y: 272, w: 116, h: 48, role: 'data', title: 'o_t = p_tV', sub: '[B, 32, 1, 128]', mono: true, titleSize: 10, subSize: 9 });
  const wo = node({ id: 'wo', x: 590, y: 340, w: 116, h: 44, role: 'proj', title: 'concat+W^O', sub: '→ [B, 1, 4096]', mono: true, titleSize: 9.5, subSize: 9 });
  [sc, ot, wo].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(`<path class="dia-edge" d="M 366 90 V 108 H 334 V 272 H 380"/>`);
  body.push(easePulse('M 366 90 V 108 H 334 V 272 H 380', 1.0, 2.2));
  body.push(`<path class="dia-edge strong" d="M 566 147 H 548 V 262 H 510 V 272"/>`);
  body.push(easePulse('M 566 147 H 548 V 262 H 510 V 272', 1.15, 2.2));
  body.push(`<path class="dia-edge strong" d="M 633 226 V 272"/>`);
  body.push(easePulse('M 633 226 V 272', 1.3, 2.2));
  body.push(cap(548, 256, '这一步读出全部历史', { size: 9, anchor: 'end' }));
  body.push(edge(sc, ot, { nodes, pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'so' }));
  body.push(cap(550, 288, 'softmax → p_t', { size: 9, anchor: 'middle' }));
  body.push(edge(ot, wo, { nodes, portFrom: ot.bottom, portTo: wo.top, pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'ow' }));

  body.push(cap(28, 366, 'decode 步不需要 mask：第 t 行的可见集 = cache 的全部列（s ≤ t 是 cache 的定义域），未来列尚不存在', { size: 10.5 }));
  body.push(cap(28, 384, '本步 attention FLOPs：每层 4td（式 8）；与并行前向逐项相同 —— cache 买的是「不重算」的墙钟，不是 FLOPs', { size: 10.5 }));

  return scene(720, 400, body, { label: 'decode 单步：当前 token 投影出 q/k/v，k/v 按 t 维追加进 cache，q 对全量 cache 打单行 score，读出全部历史；不需要 mask' }).svg();
}

/* ============================================================
 * 2.4 §5（afterHeading）— cache size 公式逐项 + 实例
 * ============================================================ */
function cacheSize() {
  const UID = 'p2cs';
  const body = [];
  body.push(gradDefs(UID, [['f', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['warm', '#f5efe2', '#ece0c8']]));

  body.push(cap(36, 26, 'KV cache 占多少显存：七个因子相乘，随序列长度线性增长（式 9）', { size: 12, color: 'var(--ink-soft)' }));

  // 公式因子链
  body.push(sunkStrip(36, 44, 648, 'Mem_KV = 2 · L · H_kv · d_head · T · B · b  bytes', 28));
  const factors = [
    ['2', ['K 与 V', '两份']], ['L', ['每层', '独立一份']], ['H_kv', ['KV 头数']], ['d_head', ['head 维', '128']],
    ['T', ['序列长', '（线性涨）']], ['B', ['batch', '序列数']], ['b', ['每元素字节', 'bf16=2']],
  ];
  factors.forEach(([sym, lines], i) => {
    const x = 36 + i * 93;
    const fg = i === 4 ? 'var(--paper-raised)' : 'var(--ink-faint)';
    body.push(gradCard(UID, i === 4 ? 'seal' : 'f', x, 84, 88, 64, i === 4 ? '#a83228' : '#cbb98d', 8));
    body.push(`<text class="dia-mono" x="${x + 44}" y="110" text-anchor="middle" font-size="13" fill="${i === 4 ? 'var(--paper-raised)' : 'var(--ink)'}" font-weight="650">${sym}</text>`);
    body.push(cap(x + 44, 130, lines[0], { size: 8, anchor: 'middle', color: fg }));
    if (lines[1]) body.push(cap(x + 44, 141, lines[1], { size: 8, anchor: 'middle', color: fg }));
  });

  // 实例生长条（∝ GiB，8 px/GiB）
  body.push(cap(36, 176, '满窗实例（bf16、B=1，条长 ∝ cache 总量）：GQA 4:1 在 cache 上是精确 4 倍削减', { size: 10 }));
  const inst = [
    ['Llama-3.1-8B（GQA 8）', 16, '#aebcd2', '128 KiB/token'],
    ['Llama-3.1-70B', 40, '#9fb0c6', '320 KiB/token'],
    ['8B 反事实 MHA（32）', 64, 'var(--seal)', '512 KiB/token'],
    ['OLMo-2-7B（MHA, T=4096）', 2, '#c9c4b8', '512 KiB/token'],
  ];
  inst.forEach(([name, gib, fill, per], i) => {
    const y = 190 + i * 26;
    body.push(cap(210, y + 11, name, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.18).toFixed(2)}" x="220" y="${y}" width="${gib * 5}" height="15" rx="3" fill="${fill}"/>`);
    body.push(cap(220 + gib * 5 + 8, y + 11, `${gib} GiB · ${per}`, { mono: true, size: 9, color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(sealCallout(36, 304, 648, 'cache 与权重是并列两大显存项：8B 权重 bf16 约 16 GB，满窗单序列 cache 16 GiB —— 一条长上下文请求与整个模型权重同量级', 30));
  body.push(cap(36, 352, 'B 条并发把 cache 乘 B 而权重不变：B=32 时 8B 满窗 cache 达 512 GiB。MQA（H_kv=1）再推到底只剩 2 GiB', { size: 9.5 }));
  body.push(cap(36, 370, '后续工作围绕式 (9)：4.1 KV 压缩（GQA/MLA）、4.2 稀疏（DSA）、inference 2.1/2.4/2.3（paging/offload/量化）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 386, body, { label: 'cache size 七因子 2·L·H_kv·d_head·T·B·b；满窗实例 8B GQA 16GiB、70B 40GiB、MHA 反事实 64GiB、OLMo 2GiB，条长按 GiB 比例；cache 与权重同量级' }).svg();
}

/* ============================================================
 * 2.4 §6（afterHeading）— prefill vs decode 算术强度
 * ============================================================ */
function intensityRoofline() {
  const UID = 'p2ir';
  const body = [];
  body.push(gradDefs(UID, [['pre', '#ecf2ec', '#dfe9df'], ['dec', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'prefill 受算力限制、decode 受带宽限制：算术强度 I = FLOPs ÷ 访存字节，ridge ≈ 10² FLOP/byte', { size: 12, color: 'var(--ink-soft)' }));

  // 两阶段双栏卡
  body.push(gradCard(UID, 'pre', 36, 48, 316, 120, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="72" font-size="13">prefill（一次并行前向）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="92" font-size="10">I ≈ 2N·T_p / 2N = T_p（式 10）</text>`);
  body.push(cap(52, 112, 'T_p 个 token 大 matmul 一次打完，', { size: 9.5 }));
  body.push(cap(52, 128, '权重只读一遍、激活被摊销', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="52" y="152" font-size="11" fill="var(--ink)" font-weight="650">prompt 上千 → I ~ 10³ ≫ ridge</text>`);
  body.push(cap(336, 152, 'compute-bound', { size: 10, anchor: 'end', color: 'var(--ink-soft)', weight: '650' }));

  body.push(gradCard(UID, 'dec', 368, 48, 316, 120, '#cf9d92'));
  body.push(`<text class="dia-title" x="384" y="72" font-size="13">decode（每步 1 token）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="384" y="92" font-size="10">I = (2N+4Ltd)/(2N+2LH_kv·d_head·t·b)</text>`);
  body.push(cap(384, 112, '每步读全部权重 + 全量 cache，', { size: 9.5 }));
  body.push(cap(384, 128, '只为 1 个 token 服务', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="384" y="152" font-size="11" fill="var(--seal-deep)" font-weight="650">满窗 I ≈ 2.5 ≪ ridge（式 11）</text>`);
  body.push(cap(668, 152, 'memory-bound', { size: 10, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));

  // 强度轴（log 示意）：decode 1 → 2.5，batch 饱和 4.9，ridge 100，prefill 1000
  body.push(cap(36, 196, '算术强度轴（log 示意，非按数值比例）：decode 整个窗口都在 ridge 左侧', { size: 10 }));
  body.push(`<line class="dia-edge strong" x1="60" y1="230" x2="680" y2="230"/>`);
  body.push(arrowHead(680, 230, 1, 0));
  const ticks = [['1', 80, 'decode t→0'], ['2.5', 180, 'decode 满窗'], ['4.9', 260, 'batch 饱和上界'], ['10²', 430, 'ridge'], ['10³', 600, 'prefill']];
  ticks.forEach(([lab, x, note], i) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="225" x2="${x}" y2="235"/>`);
    body.push(cap(x, 250, lab, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(x, 264, note, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(`<rect x="60" y="216" width="370" height="8" rx="4" fill="var(--seal)" opacity="0.25"/>`);
  body.push(cap(245, 212, 'memory-bound 区', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect x="430" y="216" width="250" height="8" rx="4" fill="#a9bfa9" opacity="0.35"/>`);
  body.push(cap(555, 212, 'compute-bound 区', { size: 9, anchor: 'middle' }));

  body.push(sunkStrip(36, 284, 648, 'batch 的作用与边界（式 12）：B 小 I≈B；B 大到 cache 主导后饱和于 (2N+4Ltd)/(2LH_kv·d_head·t·b) ≈ 4.9'));
  body.push(cap(36, 326, '长上下文里 batch 对强度的提升被 cache 读取封顶，「凑 batch」有效区间在短中端；调度与定价因此分离', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 342, body, { label: 'prefill compute-bound（I≈T_p~10³）对 decode memory-bound（满窗 I≈2.5），ridge 10²；batch 饱和上界 4.9，强度轴 log 示意' }).svg();
}

/* ============================================================
 * 2.5 §3（afterHeading）— 相对位置偏置族：T5 分桶 vs ALiBi 直线
 * ============================================================ */
function relativeBias() {
  const UID = 'p2rb';
  const body = [];
  body.push(gradDefs(UID, [['t5', '#f7edde', '#f0e1c8'], ['alibi', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 26, '相对位置偏置族：不动 q/k/v，只在 score 上加只依赖位移的偏置 b(i−j)（式 5）', { size: 12, color: 'var(--ink-soft)' }));

  // T5 分桶（左）
  body.push(gradCard(UID, 't5', 36, 48, 316, 176, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="72" font-size="12.5">T5：log 分桶查表</text>`);
  body.push(cap(52, 92, '32 桶、每桶一个可学标量，跨层共享', { size: 9.5 }));
  // 单方向恰 16 桶：0–7 精确各一桶，8–15 log 区；>128 不是第 17 桶，注记箭头并入末桶 15
  let bx = 52;
  for (let b = 0; b < 16; b++) {
    const precise = b < 8;
    const last = b === 15;
    body.push(`<rect class="sig-cell" style="--i:${(b * 0.08).toFixed(2)}" x="${bx}" y="104" width="14" height="22" rx="3" fill="${last ? 'var(--seal-wash)' : precise ? '#f3ecdc' : '#ece0c8'}" stroke="${last ? 'var(--seal)' : '#cbb98d'}" stroke-width="${last ? 1 : 0.9}"/>`);
    body.push(cap(bx + 7, 119, String(b), { mono: true, size: 7, anchor: 'middle', color: last ? 'var(--seal-deep)' : undefined }));
    bx += 16;
  }
  // >128 注记：箭头指向 15 号格右缘，不占桶位
  body.push(`<line x1="326" y1="115" x2="314" y2="115" stroke="var(--seal)" stroke-width="1.1"/>`);
  body.push(`<polygon points="308,115 314,112 314,118" fill="var(--seal)"/>`);
  body.push(cap(328, 119, '>128', { mono: true, size: 7.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 146, '0–7 精确各一桶、8–15 log 粗分；距离区间宽 ∝ √2（格为桶号、等宽）', { size: 9 }));
  body.push(cap(52, 166, '外推：距离 >128 全落末桶，函数有定义但', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 182, '分辨率归零 ——「不死，但变瞎」', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 206, '桶边界 8·2^(k/2)：11.3/16/22.6/32/45.3/64/90.5/128', { mono: true, size: 8, color: 'var(--ink-faint)' }));

  // ALiBi 直线（右）
  body.push(gradCard(UID, 'alibi', 368, 48, 316, 176, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="72" font-size="12.5">ALiBi：固定直线惩罚</text>`);
  body.push(cap(384, 92, 's_ij = ⟨q_i,k_j⟩/√d_head − m_h·(i−j)', { mono: true, size: 9.5 }));
  // 两条 slope 直线（近陡远缓）
  body.push(`<line class="dia-edge" x1="384" y1="150" x2="668" y2="150"/>`);
  body.push(`<path d="M 384 110 L 500 150" stroke="var(--seal)" stroke-width="1.6" fill="none"/>`);
  body.push(`<path d="M 384 110 L 668 150" stroke="#aebcd2" stroke-width="1.6" fill="none"/>`);
  body.push(cap(505, 120, 'm=2⁻¹ 陡（看近）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(600, 132, 'm=2⁻⁸ 缓（看远）', { size: 8.5 }));
  body.push(cap(384, 170, 'slope 公比 2^(−8/H) 几何级数；H=32 跨 ≈215 倍', { size: 9 }));
  body.push(cap(384, 190, '外推：同一直线延自变量，函数处处有定义，', { size: 9.5 }));
  body.push(cap(384, 206, '有效感受野自动收缩回训练尺度', { size: 9.5 }));

  body.push(sunkStrip(36, 240, 648, '共同点：零新增内容参数、位置只决定「谁被注意」不决定「交出什么」；mask 管可见性，b 管可见集内的位置先验'));
  body.push(cap(36, 282, 'ALiBi 是有意注入的「近端饱和」，用固定直线换掉学出来的位置结构；RoPE（§4）则让位置以 d/2 个频率乘性进入内积、与内容耦合', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 298, body, { label: '相对位置偏置族：T5 log 分桶 32 桶近精确远粗分、超 128 落末桶分辨率归零；ALiBi 固定直线 slope 几何级数、处处有定义感受野自动收缩' }).svg();
}

/* ============================================================
 * 2.5 §4.3/§4.5（block 0）— R_m 块对角 + 频率轴
 * ============================================================ */
function ropeBlockDiag() {
  const UID = 'p2rp';
  const body = [];
  body.push(gradDefs(UID, [['blk', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f5efe2', '#ece0c8']]));

  body.push(cap(28, 24, 'R_m = d/2 个 2D 旋转块的块对角矩阵（d = 8 示意）· 频率几何级数（式 12/16）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 300, h: 224 }));
  const blk = (bx, by, th) => {
    const cells = [['c', 0, 0], ['−s', 1, 0], ['s', 0, 1], ['c', 1, 1]];
    cells.forEach(([t, j, i]) => {
      body.push(`<rect class="dia-mx-on" x="${bx + j * 30}" y="${by + i * 30}" width="26" height="26" rx="4" opacity="0.85"/>`);
      body.push(cap(bx + j * 30 + 13, by + i * 30 + 18, t, { mono: true, size: 12, anchor: 'middle', color: 'var(--paper)' }));
    });
    body.push(cap(bx + 66, by + 34, th, { mono: true, size: 11, anchor: 'start', color: 'var(--ink-soft)' }));
  };
  blk(64, 72, 'θ₀');
  blk(140, 140, 'θ₁');
  blk(216, 208, 'θ₂');
  body.push(cap(206, 196, '⋱', { mono: true, size: 14, anchor: 'middle' }));
  body.push(cap(46, 288, '每块 = 式 (9) 的 2D 旋转（c = cos mθ_j，s = sin mθ_j）', { size: 9.5 }));
  body.push(cap(46, 304, 'θ₀ > θ₁ > …；只 2d 个非零元 → 预存 cos/sin 两表', { size: 9.5 }));

  body.push(cap(380, 52, '频率轴（log 刻度）· θ_j = base^(−2j/d)', { mono: true, size: 10.5, color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge strong" x1="400" y1="110" x2="682" y2="110"/>`);
  body.push('<polygon points="690,110 680,105.5 680,114.5" fill="var(--ink-soft)"/>');
  for (let i = 0; i < 12; i++) {
    const x = 400 + i * 25.5;
    body.push(`<circle class="sig-cell" style="--i:${(0.2 + i * 0.14).toFixed(2)}" cx="${x.toFixed(1)}" cy="110" r="5" fill="var(--ink)"/>`);
  }
  body.push(cap(400, 132, 'j = 0 · λ₀ = 2π', { mono: true, size: 9.5 }));
  body.push(cap(400, 148, '快通道 · 局部次序', { size: 10 }));
  body.push(cap(680, 132, 'λ_max = 2π·base^(1−2/d)', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(680, 148, '慢通道 · 全局位置', { size: 10, anchor: 'end' }));
  body.push(cap(380, 178, 'λ_j = 2π·base^(2j/d)：对数刻度等距铺满 —— 位置的多尺度展开', { mono: true, size: 9.5 }));
  body.push(cap(380, 204, '锚点波长表（d_head = 128 → 64 通道）', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(380, 222, 'Llama-3.1 / OLMo-2：base 5×10⁵ → λ_max ≈ 2.6×10⁶', { mono: true, size: 9.5 }));
  body.push(cap(380, 238, 'Qwen3：base 10⁶ → λ_max ≈ 5.1×10⁶', { mono: true, size: 9.5 }));
  body.push(cap(380, 254, 'DeepSeek-V3：base 10⁴、只旋 64 维 → 32 通道（§4.7）', { mono: true, size: 9.5 }));
  body.push(cap(400, 280, 'base = 把频率轴对齐到目标窗口的旋钮', { size: 10 }));
  body.push(cap(400, 296, '窗内不满圈的慢通道 = 外推失败部位（§6）', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 318, body, { label: 'RoPE 块对角旋转矩阵（d=8 示意三个 2D 旋转块）与对数频率轴：快通道局部次序到慢通道全局位置，base 是对齐窗口的旋钮' }).svg();
}

/* ============================================================
 * 2.6 §1（block 0）— 两矩阵 FFN：d → 4d → d
 * ============================================================ */
function ffnStandard() {
  const UID = 'p2ff';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['proj', '#ecf0f6', '#dfe6ef'], ['op', '#f0f0f4', '#e4e4ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(40, 24, '两矩阵 FFN：逐位置 d → 4d → d（式 1；原文工作点 d = 512、d_ff = 2048）', { size: 12, color: 'var(--ink-soft)' }));

  const x = node({ id: 'x', x: 210, y: 46, w: 180, h: 44, role: 'data', title: 'x [B, T, d]', sub: 'RMSNorm₂ 的输出', mono: true, titleSize: 12, subSize: 10 });
  const hp = node({ id: 'hp', x: 120, y: 126, w: 360, h: 52, role: 'proj', title: 'h_pre [B, T, 4d]', sub: '扩张：d → 4d', mono: true, titleSize: 12.5, subSize: 10 });
  const hh = node({ id: 'hh', x: 120, y: 218, w: 360, h: 52, role: 'op', title: 'h = σ(h_pre) [B, T, 4d]', sub: 'σ 逐元素 · shape 不变', mono: true, titleSize: 12, subSize: 10 });
  const fo = node({ id: 'fo', x: 210, y: 306, w: 180, h: 44, role: 'data', title: 'FFN(x) [B, T, d]', sub: '残差加回 stream', mono: true, titleSize: 11.5, subSize: 10 });
  [x, hp, hh, fo].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(x, hp, { nodes, portFrom: x.bottom, portTo: hp.top, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'e1' }));
  body.push(cap(316, 112, 'xW₁ + b₁ · W₁ ∈ R^{d×4d}', { mono: true, size: 10 }));
  body.push(edge(hp, hh, { nodes, portFrom: hp.bottom, portTo: hh.top, pulse: true, dur: 1.5, delay: 0.25, uid: UID, eid: 'e2' }));
  body.push(cap(284, 202, 'σ 逐元素', { size: 10, anchor: 'end' }));
  body.push(edge(hh, fo, { nodes, portFrom: hh.bottom, portTo: fo.top, pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 'e3' }));
  body.push(cap(316, 294, 'hW₂ + b₂ · W₂ ∈ R^{4d×d}', { mono: true, size: 10 }));

  // 右列双栏指标
  body.push(gradCard(UID, 'warm', 516, 46, 180, 220, '#cbb98d'));
  body.push(cap(530, 68, '逐位置：B·T 个位置摊平', { size: 9.5 }));
  body.push(cap(530, 84, '过同一组 W₁, W₂', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="530" y="112" font-size="10" fill="var(--ink)">参数 2·d·4d = 8d²/层</text>`);
  body.push(cap(530, 130, '≈ 2/3 层参数（2.1 §4）', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="530" y="158" font-size="10" fill="var(--ink)">per-token FLOPs</text>`);
  body.push(`<text class="dia-mono" x="530" y="174" font-size="10" fill="var(--ink)">= 4·d·d_ff = 16d²</text>`);
  body.push(cap(530, 202, 'bias：GPT-2 为 True；', { size: 9.5 }));
  body.push(cap(530, 218, 'Llama-3.1 全 False', { size: 9.5 }));
  body.push(cap(530, 246, '整机参数大头在 FFN', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(40, 380, '现代配方：σ 换 SwiGLU、矩阵两变三（下一图）；「这 2/3 参数买了什么」→ §4 的 key-value 记忆视角', { size: 10.5 }));

  return scene(720, 396, body, { label: 'FFN 标准形：逐位置两层 MLP，先扩张到 4d 再收缩回 d；参数 8d²/层约占 2/3，per-token FLOPs 16d²' }).svg();
}

/* ============================================================
 * 2.6 §3（block 1）— SwiGLU 门控数据流
 * ============================================================ */
function swigluFlow() {
  const UID = 'p2sw';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['proj', '#ecf0f6', '#dfe6ef'], ['op', '#f0f0f4', '#e4e4ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(28, 24, 'SwiGLU：门与值两路独立投影，逐元素相乘（式 5–6）—— 矩阵从两个变三个', { size: 12, color: 'var(--ink-soft)' }));

  const x = node({ id: 'x', x: 24, y: 130, w: 100, h: 52, role: 'data', title: 'x [B,T,d]', mono: true, titleSize: 10.5 });
  const g = node({ id: 'g', x: 170, y: 48, w: 140, h: 46, role: 'proj', title: '门路 xW', sub: '[B, T, d_ff′]', mono: true, titleSize: 11.5, subSize: 9.5 });
  const sw = node({ id: 'sw', x: 350, y: 48, w: 130, h: 46, role: 'op', title: 'Swish₁', sub: 'u·σ(u) = SiLU', mono: true, titleSize: 12 });
  const v = node({ id: 'v', x: 170, y: 212, w: 140, h: 46, role: 'proj', title: '值路 xV', sub: '不过非线性', mono: true, titleSize: 11.5, subSize: 10 });
  [x, g, sw, v].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(x, g, { nodes, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'xg' }));
  body.push(edge(x, v, { nodes, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'xv' }));
  body.push(edge(g, sw, { nodes, pulse: true, dur: 1.4, delay: 0.25, uid: UID, eid: 'gs' }));

  body.push(addDot(536, 140).replace('>+<', '>⊙<'));
  body.push(edge(sw, [523, 134], { nodes, pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 'sj' }));
  body.push(edge(v, [523, 146], { nodes, pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 'vj' }));
  body.push(cap(470, 112, '⊙ 逐元素乘', { size: 9, anchor: 'middle' }));

  const h = node({ id: 'h', x: 566, y: 112, w: 110, h: 52, role: 'data', title: 'h', sub: '[B, T, d_ff′]', mono: true, titleSize: 12.5, subSize: 9 });
  const fo = node({ id: 'fo', x: 520, y: 216, w: 170, h: 44, role: 'data', title: 'FFN(x) = h·W₂', sub: '[B, T, d] · 加回 stream', mono: true, titleSize: 11, subSize: 9.5 });
  [h, fo].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([549, 140], h, { nodes, portTo: h.left, pulse: true, dur: 1.4, delay: 0.75, uid: UID, eid: 'jh' }));
  body.push(edge(h, fo, { nodes, portFrom: h.bottom, portTo: fo.top, pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'hf' }));
  body.push(cap(636, 200, 'W₂ ∈ R^{d_ff′×d}', { mono: true, size: 9, anchor: 'middle' }));

  body.push(cap(28, 292, '双路梯度（式 7）：∂h/∂v = σ(g)、∂h/∂g = σ′(g)·v —— g = −2 时值路梯度 0.12、门路仍 0.31：门关着，门自己照样学', { size: 10 }));
  body.push(cap(28, 310, '等参数（式 8）：3·d·d_ff′ = 2·d·d_ff ⟹ d_ff′ = 8d/3 = 10922.67 → 取 256 倍数：OLMo-2 11008 = 43×256', { mono: true, size: 10 }));
  body.push(cap(28, 328, '三家对照（§3.3）：OLMo-2 11008 ≈ 2.69d（贴规则）· Qwen3 12288 = 3d · Llama-3.1 14336 = 3.5d（宽 31%）', { size: 10 }));

  return scene(720, 344, body, { label: 'SwiGLU：门路经 Swish、值路线性，逐元素相乘后过 down 投影；双路梯度互救，等参数 d_ff′=8d/3，三家对照' }).svg();
}

/* ============================================================
 * 2.6 §4（afterHeading）— FFN 作为 key-value 记忆
 * ============================================================ */
function ffnMemory() {
  const UID = 'p2fm';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['key', '#f7edde', '#f0e1c8'], ['val', '#ecf0f6', '#dfe6ef'], ['op', '#f0f0f4', '#e4e4ec'], ['warm', '#f5efe2', '#ece0c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'FFN 那 2/3 层参数买了什么：逐隐单元展开，它就是一张内容寻址的键值记忆表（式 9）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(sunkStrip(36, 44, 648, 'FFN(x) = Σ_i σ(k_i · x) · v_i —— k_i = W₁ 第 i 列（key），v_i = W₂ 第 i 行（value）', 28));

  // 查表机制：输入 x 与全部 key 算内积 → σ 系数 → value 加权和
  const xin = node({ id: 'xin', x: 36, y: 92, w: 90, h: 44, role: 'data', title: 'x', sub: '单位置向量', mono: true, titleSize: 13, subSize: 9 });
  nodes.push(xin); body.push(xin.svg);
  const entries = [
    { y: 88, k: 'k₁', v: 'v₁', c: 'σ(k₁·x)', hot: true },
    { y: 138, k: 'k₂', v: 'v₂', c: 'σ(k₂·x)', hot: false },
    { y: 188, k: 'k₃', v: 'v₃', c: 'σ(k₃·x)', hot: true },
  ];
  entries.forEach((e, i) => {
    body.push(gradCard(UID, 'key', 160, e.y, 70, 38, '#cbb98d', 8));
    body.push(`<text class="dia-mono" x="195" y="${e.y + 24}" text-anchor="middle" font-size="11">${e.k}</text>`);
    body.push(gradCard(UID, 'op', 250, e.y, 90, 38, '#b6b6c4', 8));
    body.push(`<text class="dia-mono" x="295" y="${e.y + 24}" text-anchor="middle" font-size="10">${e.c}</text>`);
    body.push(gradCard(UID, 'val', 360, e.y, 70, 38, '#aebcd2', 8));
    body.push(`<text class="dia-mono" x="395" y="${e.y + 24}" text-anchor="middle" font-size="11">${e.v}</text>`);
    body.push(edge(xin, [160, e.y + 19], { nodes, pulse: true, dur: 1.4, delay: i * 0.25, uid: UID, eid: `k${i}`, arrow: false }));
    body.push(edge([230, e.y + 19], [250, e.y + 19], { nodes, pulse: true, dur: 1.0, delay: 0.3 + i * 0.25, uid: UID, eid: `c${i}`, arrow: false }));
    body.push(edge([340, e.y + 19], [360, e.y + 19], { nodes, pulse: true, dur: 1.0, delay: 0.5 + i * 0.25, uid: UID, eid: `v${i}`, arrow: false }));
  });
  body.push(cap(160, 240, 'key（参数，训练后固定）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(295, 240, '取出系数（无归一化）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(395, 240, 'value（写回 stream）', { size: 8.5, anchor: 'middle' }));
  // 加权和输出
  const out = node({ id: 'out', x: 470, y: 138, w: 110, h: 44, role: 'data', title: 'FFN(x)', sub: 'Σ 系数·value', mono: true, titleSize: 12, subSize: 9 });
  nodes.push(out); body.push(out.svg);
  entries.forEach((e, i) => body.push(edge([430, e.y + 19], out, { nodes, portTo: out.left, pulse: true, dur: 1.3, delay: 0.7 + i * 0.2, uid: UID, eid: `o${i}`, arrow: false })));
  body.push(cap(525, 200, '加权和（可多条目同时开大）', { size: 8.5, anchor: 'middle' }));

  // 右：与 attention 对照 + 三条证据
  body.push(gradCard(UID, 'warm', 600, 88, 84, 150, '#cbb98d', 8));
  body.push(cap(612, 108, '对照', { size: 9.5, weight: '650' }));
  body.push(cap(612, 126, 'attention：', { size: 8 }));
  body.push(cap(612, 138, 'key 数据依赖', { size: 8 }));
  body.push(cap(612, 150, 'softmax 归一', { size: 8 }));
  body.push(cap(612, 170, 'FFN：', { size: 8 }));
  body.push(cap(612, 182, 'key 参数固定', { size: 8 }));
  body.push(cap(612, 194, 'σ 无归一化', { size: 8 }));
  body.push(cap(612, 214, '条目数', { size: 8 }));
  body.push(cap(612, 226, 'd_ff×L', { mono: true, size: 8.5 }));

  // 三条证据卡
  const ev = [
    ['稀疏激活', ['绝大多数 key 内积落 σ 近零区，', '激活质量集中在少数 key']],
    ['模式分层', ['浅层 key 表面模式（词形/前后缀），', '深层 key 语义模式（话题/组合）']],
    ['value 可读回词表', ['v_i 乘输出头（logit lens），诱导', '分布集中在能接续该 key 的 token']],
  ];
  ev.forEach(([t, lines], i) => {
    const x = 36 + i * 219;
    body.push(gradCard(UID, i === 0 ? 'key' : 'val', x, 258, 210, 70, i === 0 ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title" x="${x + 12}" y="280" font-size="11">${t}</text>`);
    body.push(cap(x + 12, 298, lines[0], { size: 8.3 }));
    body.push(cap(x + 12, 312, lines[1], { size: 8.3 }));
  });

  body.push(sealCallout(36, 342, 648, 'Llama-3.1-8B：32 × 14336 = 458752 条参数化记忆；条目训练后固定，上下文只能决定取出哪些，不能改写条目', 26));
  body.push(cap(36, 386, '证据为 [B] 级（ReLU 激活 T5 系）；但式 (9) 本身是恒等式，任何两矩阵 FFN 都可这样读。MoE（4.5）= 等 FLOPs 换容量', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: 'FFN 键值记忆：输入与全部 key 算内积过 σ 得系数、value 加权和；key 参数固定无归一化，458752 条；稀疏激活、模式分层、value 读回词表三证据' }).svg();
}

/* ============================================================
 * 2.7 §5（block 0）— Post-LN vs Pre-LN 结构与初始化梯度剖面
 * ============================================================ */
function prePostLN() {
  const UID = 'p2ln';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['post', '#f8ebe6', '#f1d8cf'], ['pre', '#ecf2ec', '#dfe9df'], ['norm', '#e9efe9', '#dfe9df'], ['op', '#f0f0f4', '#e4e4ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(24, 24, 'LN 摆放决定梯度命运：恒等通路的存亡（式 9/13 · Xiong et al. Theorem 1 + 扩展分析）', { size: 12, color: 'var(--ink-soft)' }));

  // Post-LN（左）
  body.push(zone({ x: 24, y: 44, w: 340, h: 150, label: 'Post-LN：x ← LN(x + f(x))' }));
  const xl = node({ id: 'xl', x: 40, y: 100, w: 56, h: 36, role: 'data', title: 'x_l', mono: true, titleSize: 11.5 });
  const fl = node({ id: 'fl', x: 120, y: 150, w: 72, h: 34, role: 'op', title: 'f_l', mono: true, titleSize: 11.5 });
  const lnp = node({ id: 'lnp', x: 262, y: 100, w: 56, h: 36, role: 'norm', title: 'LN', mono: true, titleSize: 11.5 });
  [xl, fl, lnp].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(xl, [228, 118], { nodes, portFrom: xl.right, uid: UID, eid: 'pd' }));
  body.push(edge(xl, fl, { nodes, portFrom: xl.bottom, portTo: fl.left, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'pf' }));
  body.push(`<path class="dia-edge" d="M 192 167 H 238 V 127"/>`);
  body.push(easePulse('M 192 167 H 238 V 127', 0.55, 1.6));
  body.push(addDot(238, 118));
  body.push(edge([248, 118], lnp, { nodes, portTo: lnp.left, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'pl' }));
  body.push(`<path class="dia-edge arrowed" d="M 318 118 H 334"/>`);
  body.push(cap(362, 110, 'x_{l+1}', { mono: true, size: 10, anchor: 'end' }));
  body.push(cap(36, 214, '恒等通路被 LN 逐层重标定打断（式 8 不成立）', { size: 10, color: 'var(--seal-deep)' }));

  // Pre-LN（右）
  body.push(zone({ x: 384, y: 44, w: 336, h: 150, label: 'Pre-LN：x ← x + f(LN(x))' }));
  const xr = node({ id: 'xr', x: 400, y: 100, w: 56, h: 36, role: 'data', title: 'x_l', mono: true, titleSize: 11.5 });
  const lnr = node({ id: 'lnr', x: 452, y: 150, w: 56, h: 34, role: 'norm', title: 'LN', mono: true, titleSize: 11.5 });
  const fr = node({ id: 'fr', x: 536, y: 150, w: 72, h: 34, role: 'op', title: 'f_l', mono: true, titleSize: 11.5 });
  [xr, lnr, fr].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(xr, [584, 118], { nodes, portFrom: xr.right, uid: UID, eid: 'qd' }));
  body.push(edge(xr, lnr, { nodes, portFrom: xr.bottom, portTo: lnr.left, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'ql' }));
  body.push(edge(lnr, fr, { nodes, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'qf' }));
  body.push(`<path class="dia-edge" d="M 608 167 H 664 V 118 H 614"/>`);
  body.push(easePulse('M 608 167 H 664 V 118 H 614', 0.7, 1.8));
  body.push(addDot(604, 118));
  body.push(`<path class="dia-edge arrowed" d="M 614 118 H 640"/>`);
  body.push(cap(644, 122, 'x_{l+1}', { mono: true, size: 10 }));
  body.push(cap(396, 214, '恒等通路直达（式 8 成立）：梯度经 I 项原样到达每一层', { size: 10 }));

  // 梯度剖面（条高示意量级）
  body.push(cap(24, 248, '参数梯度量级（初始化；末层 FFN 上界为定理，其余各层为扩展分析；条高示意）', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(24, 282, 'Post-LN', { mono: true, size: 10.5 }));
  const ph = [30, 25, 20, 15, 11, 8];
  ph.forEach((hh, i) => {
    body.push(`<rect class="dia-bar ${i < 2 ? 'dia-bar-seal' : 'dia-bar-soft'} sig-bar" style="--i:${(i * 0.22).toFixed(2)}" x="${110 + i * 44}" y="${290 - hh}" width="36" height="${hh}" rx="3"/>`);
  });
  body.push(`<line class="dia-edge" x1="104" y1="290" x2="392" y2="290"/>`);
  body.push(cap(110, 304, '输出端大', { size: 9.5 }));
  body.push(cap(392, 304, '向输入端衰减', { size: 9.5, anchor: 'end' }));
  body.push(cap(420, 284, '末层上界 O(d·√ln d) · 与 L 无关', { mono: true, size: 10 }));

  body.push(cap(24, 344, 'Pre-LN', { mono: true, size: 10.5 }));
  for (let i = 0; i < 6; i++) {
    body.push(`<rect class="dia-bar dia-bar-ink sig-bar" style="--i:${(1.4 + i * 0.12).toFixed(2)}" x="${110 + i * 44}" y="${352 - 18}" width="36" height="18" rx="3"/>`);
  }
  body.push(`<line class="dia-edge" x1="104" y1="352" x2="392" y2="352"/>`);
  body.push(cap(110, 366, '各层大致均匀', { size: 9.5 }));
  body.push(cap(420, 340, 'O(d·√(ln d / L)) · 随 L 衰减', { mono: true, size: 10 }));
  body.push(cap(420, 356, 'd=4096：L=32 → ÷5.7 · L=128 → ÷11', { mono: true, size: 9.5 }));

  body.push(sealCallout(24, 384, 672, '方向：衰减朝向输入端（非「浅层爆炸」）；Post-LN 深堆叠 ⇒ warmup 是数学必然（§5.4），Pre-LN 可省', 26));

  return scene(720, 422, body, { label: 'Post-LN 与 Pre-LN 接线对照：Post-LN 恒等通路被 LN 打断、梯度输出端大向输入衰减、上界 O(d√ln d) 与 L 无关；Pre-LN 恒等直达、各层均匀、O(d√(ln d/L))' }).svg();
}

/* ============================================================
 * 2.7 §7（afterHeading）— QK-Norm：把 logit 增长封顶
 * ============================================================ */
function qkNormCap() {
  const UID = 'p2qk';
  const body = [];
  body.push(gradDefs(UID, [['run', '#f8ebe6', '#f1d8cf'], ['cap', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'QK-Norm：√d_k 只管初始化，训练中 logit 会长大 —— 把归一化搬进 attention 内部封顶', { size: 12, color: 'var(--ink-soft)' }));

  // 失控链
  body.push(gradCard(UID, 'run', 36, 48, 648, 70, '#cf9d92'));
  body.push(cap(52, 70, '失控链：‖q‖,‖k‖ 随训练漂移 → ⟨q,k⟩ 幅度乘 g² → softmax 重新滑进饱和区 → 梯度被亏空 ε 压制', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 92, 'g² ≈ √d_k = 11.3（g ≈ 3.4）时 std 回到 11 量级 = 2.3 §3.2 未缩放的饱和区', { size: 9.5 }));
  body.push(cap(52, 108, '√d_k 缩放只保证初始化 Var(s)=1，对训练中的范数增长没有任何机制封顶', { size: 9, color: 'var(--ink-faint)' }));

  // 两条封顶路线双栏
  body.push(gradCard(UID, 'cap', 36, 132, 316, 130, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="156" font-size="12.5">QK-Norm（Gemma 3 / OLMo 2）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="176" font-size="9.5">s = ⟨RMSNorm(q), RMSNorm(k)⟩/√d_k</text>`);
  body.push(cap(52, 196, '归一化后 ‖q‖=‖k‖=√d_k，Cauchy-Schwarz：', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="52" y="216" font-size="11" fill="var(--ink)" font-weight="650">|s| ≤ √d_k = 11.3（d_k=128，逐 head）</text>`);
  body.push(cap(52, 236, 'OLMo 2 全投影维变体：逐 head 最坏界松到 H√d_k', { size: 9 }));
  body.push(cap(52, 252, '增长被关进可学增益 γ 里：尺度小、可监控', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'warm', 368, 132, 316, 130, '#cbb98d'));
  body.push(`<text class="dia-title" x="384" y="156" font-size="12.5">soft-capping（仅 Gemma 2）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="384" y="176" font-size="9.5">z′ = c·tanh(z/c)</text>`);
  body.push(cap(384, 196, '|z′| < c 硬有界；导数 1−tanh²(z/c) 处处非零', { size: 9.5 }));
  body.push(cap(384, 216, 'attn c=50.0 / final c=30.0', { mono: true, size: 10 }));
  body.push(cap(384, 236, '|z|=c 衰减到 0.42、2c 约 0.07、3c 约 0.01', { size: 9 }));
  body.push(cap(384, 252, '越界梯度渐弱但不归零（对比 clip 界外砍死）', { size: 9, color: 'var(--ink-faint)' }));

  // 梯度衰减生长条（soft-capping，∝ 衰减值）
  body.push(cap(36, 286, 'soft-capping 界外梯度衰减（条长 ∝ 1−tanh²(z/c)）：不是断供，是按 tanh 平方收紧', { size: 10 }));
  [['|z|=c', 0.42], ['|z|=2c', 0.07], ['|z|=3c', 0.01]].forEach(([lab, v], i) => {
    const y = 300 + i * 22;
    body.push(cap(120, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="130" y="${y}" width="${(v * 600).toFixed(1)}" height="13" rx="3" fill="#cbb98d"/>`);
    body.push(cap(130 + v * 600 + 8, y + 11, v.toFixed(2), { mono: true, size: 9 }));
  });

  body.push(sealCallout(36, 372, 648, '归属务必准确：Gemma 2 只有 soft-capping（无 QK-norm）；Gemma 3 以 QK-norm 取代它。50.0/30.0 两个常数不要写到 Gemma 3 头上', 28));

  return scene(720, 412, body, { label: 'QK-Norm 封顶：训练中 logit 失控链，RMSNorm(q/k) 给 |s|≤√d_k=11.3 逐 head 硬界；soft-capping 仅 Gemma 2，c·tanh(z/c) attn50/final30，梯度渐弱不归零' }).svg();
}

/* ============================================================
 * 2.8 §1（block 0）— 一个 block 的完整接线（Llama-3.1-8B）
 * ============================================================ */
function blockWiring() {
  const UID = 'p2bw';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['norm', '#ecf2ec', '#dfe9df'], ['proj', '#ecf0f6', '#dfe6ef'], ['op', '#f0f0f4', '#e4e4ec'], ['attn', '#f9eeea', '#f1d8cf'], ['data', '#f3f1ea', '#e8e4d8']]));

  const xl = node({ id: 'xl', x: 6, y: 4, w: 150, h: 36, role: 'data', title: 'x⁽ˡ⁻¹⁾ [B, T, 4096]', mono: true, titleSize: 10 });
  const xo = node({ id: 'xo', x: 6, y: 358, w: 160, h: 38, role: 'data', title: 'x⁽ˡ⁾ [B, T, 4096]', mono: true, titleSize: 10.5 });
  // zone 先画：输入卡不透明，盖住虚线角，避免分区虚线穿卡
  body.push(zone({ x: 110, y: 22, w: 596, h: 124 }));
  [xl, xo].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(`<line class="dia-edge strong" x1="86" y1="40" x2="86" y2="358"/>`);
  body.push(easePulse('M 86 40 V 358', 0, 4.5));

  body.push(cap(126, 55, 'attention 子层（式 2）', { size: 10 }));
  body.push(cap(700, 55, 'GQA：K/V 8 头广播到 32', { size: 10, anchor: 'end' }));
  const rn1 = node({ id: 'rn1', x: 126, y: 58, w: 92, h: 52, role: 'norm', title: 'RMSNorm₁', titleSize: 11.5 });
  const qk = node({ id: 'qk', x: 242, y: 58, w: 110, h: 52, role: 'proj', title: 'QKV 投影', sub: 'Q4096·K1024·V1024', mono: true, titleSize: 11.5, subSize: 8.5 });
  const rp = node({ id: 'rp', x: 376, y: 58, w: 88, h: 52, role: 'op', title: 'RoPE', sub: '只作用 q,k', mono: true, titleSize: 11.5, subSize: 9 });
  const cr = node({ id: 'cr', x: 488, y: 58, w: 118, h: 52, role: 'attn', title: 'softmax(QKᵀ/√D+M)·V', sub: 'causal', mono: true, titleSize: 9, subSize: 9 });
  const wo = node({ id: 'wo', x: 630, y: 58, w: 70, h: 52, role: 'proj', title: 'W^O', sub: 'concat 32 头', mono: true, titleSize: 11.5, subSize: 8.5 });
  [rn1, qk, rp, cr, wo].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([86, 84], rn1, { nodes, portTo: rn1.left, uid: UID, eid: 't1', arrow: false }));
  body.push(edge(rn1, qk, { nodes, pulse: true, dur: 1.3, delay: 0.2, uid: UID, eid: 'a1' }));
  body.push(edge(qk, rp, { nodes, pulse: true, dur: 1.3, delay: 0.4, uid: UID, eid: 'a2' }));
  body.push(edge(rp, cr, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'a3' }));
  body.push(edge(cr, wo, { nodes, pulse: true, dur: 1.3, delay: 0.8, uid: UID, eid: 'a4' }));
  const w1 = 'M 665 110 V 168 H 95';
  body.push(`<path class="dia-edge" d="${w1}"/>`);
  body.push(easePulse(w1, 1.1, 2.2));
  body.push(addDot(86, 168));

  body.push(zone({ x: 110, y: 196, w: 596, h: 118, label: 'FFN 子层（式 3）· SwiGLU 三矩阵' }));
  const rn2 = node({ id: 'rn2', x: 126, y: 230, w: 92, h: 52, role: 'norm', title: 'RMSNorm₂', titleSize: 11.5 });
  const gu = node({ id: 'gu', x: 242, y: 230, w: 150, h: 52, role: 'proj', title: 'gate / up 投影', sub: '[B, T, 14336] ×2', mono: true, titleSize: 11.5, subSize: 9 });
  const sl = node({ id: 'sl', x: 416, y: 230, w: 90, h: 52, role: 'op', title: 'SiLU ⊙', mono: true, titleSize: 11.5 });
  const dw = node({ id: 'dw', x: 530, y: 230, w: 110, h: 52, role: 'proj', title: 'down 投影', sub: '→ [B, T, 4096]', mono: true, titleSize: 11.5, subSize: 9 });
  [rn2, gu, sl, dw].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge([86, 256], rn2, { nodes, portTo: rn2.left, uid: UID, eid: 't2', arrow: false }));
  body.push(edge(rn2, gu, { nodes, pulse: true, dur: 1.3, delay: 1.5, uid: UID, eid: 'f1' }));
  body.push(edge(gu, sl, { nodes, pulse: true, dur: 1.3, delay: 1.7, uid: UID, eid: 'f2' }));
  body.push(edge(sl, dw, { nodes, pulse: true, dur: 1.3, delay: 1.9, uid: UID, eid: 'f3' }));
  const w2 = 'M 585 282 V 330 H 95';
  body.push(`<path class="dia-edge" d="${w2}"/>`);
  body.push(easePulse(w2, 2.2, 2.2));
  body.push(addDot(86, 330));

  body.push(cap(24, 408, '「归一化读、加法写」（式 1）：组件可替换（RoPE↔ALiBi · SwiGLU↔GELU · GQA↔MHA），stream 层结论逐项保留', { size: 10.5 }));

  return scene(720, 422, body, { label: 'decoder block 接线：trunk 残差主干，attention 子层 RMSNorm₁→QKV→RoPE→causal softmax→W^O 加回，FFN 子层 RMSNorm₂→gate/up→SiLU⊙→down 加回' }).svg();
}

/* ============================================================
 * 2.8 §1/§6（block 1）— 整机栈 + 参数五住处逐项核对
 * ============================================================ */
function wholeStack() {
  const UID = 'p2ws';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e4d8'], ['op', '#f0f0f4', '#e4e4ec'], ['norm', '#ecf2ec', '#dfe9df'], ['proj', '#ecf0f6', '#dfe6ef'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(28, 24, '整机栈（式 4）：参数只住五处 —— 右侧逐个计入即 §6 的个位级核对', { size: 12, color: 'var(--ink-soft)' }));

  const ids = node({ id: 'ids', x: 36, y: 30, w: 170, h: 36, role: 'data', title: 'ids [B, T]', mono: true, titleSize: 11.5 });
  const x0 = node({ id: 'x0', x: 36, y: 94, w: 170, h: 40, role: 'data', title: 'x⁽⁰⁾ [B, T, d]', sub: 'E 查表（gather）', mono: true, titleSize: 11.5, subSize: 10 });
  const bk = node({ id: 'bk', x: 36, y: 158, w: 170, h: 100, role: 'op', title: '× L 个 block', sub: '式 (1)–(3) · L = 32', mono: true, titleSize: 12.5, subSize: 10 });
  const rf = node({ id: 'rf', x: 36, y: 282, w: 170, h: 36, role: 'norm', title: 'RMSNorm_f', sub: 'γ_f', mono: true, titleSize: 11, subSize: 10 });
  const lg = node({ id: 'lg', x: 36, y: 342, w: 170, h: 40, role: 'proj', title: 'z = W_U·x', sub: 'logits [B, T, V]', mono: true, titleSize: 11.5, subSize: 10 });
  const q = node({ id: 'q', x: 252, y: 342, w: 172, h: 40, role: 'proj', title: 'q_θ(· | x_{<t})', sub: 'softmax 逐位置', mono: true, titleSize: 11, subSize: 10 });
  [ids, x0, bk, rf, lg, q].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(ids, x0, { nodes, portFrom: ids.bottom, portTo: x0.top, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'e1' }));
  body.push(cap(216, 88, 'gather · 0 FLOPs', { mono: true, size: 9 }));
  body.push(edge(x0, bk, { nodes, portFrom: x0.bottom, portTo: bk.top, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'e2' }));
  body.push(edge(bk, rf, { nodes, portFrom: bk.bottom, portTo: rf.top, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'e3' }));
  body.push(edge(rf, lg, { nodes, portFrom: rf.bottom, portTo: lg.top, pulse: true, dur: 1.4, delay: 0.6, uid: UID, eid: 'e4' }));
  body.push(edge(lg, q, { nodes, pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'e5' }));
  body.push(cap(113, 274, 'x⁽ᴸ⁾ [B, T, d]', { mono: true, size: 9, anchor: 'end' }));

  // 右侧参数逐项核对板（双栏：住处 / 数量）
  body.push(gradCard(UID, 'warm', 440, 30, 268, 252, '#cbb98d'));
  body.push(cap(456, 52, '参数住处 · 式 (6)(7)（Llama-3.1-8B）', { size: 10, color: 'var(--ink-soft)' }));
  const rows = [
    ['E：V·d', '525,336,576'],
    ['×L：attn 2.5d² + FFN 3·d·d_ff', ''],
    ['+ γ₁,γ₂ = 8,192 / 层', ''],
    ['层计 218,112,000 × 32', '6,979,584,000'],
    ['γ_f', '4,096'],
    ['W_U：V·d（untied）', '525,336,576'],
  ];
  rows.forEach(([name, val], i) => {
    const y = 74 + i * 26;
    body.push(cap(456, y, name, { mono: true, size: 9 }));
    if (val) body.push(cap(696, y, val, { mono: true, size: 9, anchor: 'end', color: 'var(--ink)' }));
  });
  body.push(`<line class="dia-edge" x1="452" y1="232" x2="696" y2="232"/>`);
  body.push(cap(456, 254, 'Σ = 8,030,261,248', { mono: true, size: 12, color: 'var(--seal-deep)', weight: '700' }));
  body.push(cap(696, 254, '≈ 8.03×10⁹', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(456, 272, '「8B」名实相符 · 式 (7)', { size: 9.5 }));

  body.push(`<path class="dia-edge dash" d="M 150 82 C 260 76, 360 70, 440 64"/>`);
  body.push(`<path class="dia-edge dash" d="M 206 208 C 300 182, 380 140, 440 114"/>`);
  body.push(`<path class="dia-edge dash" d="M 206 300 C 300 274, 380 198, 440 170"/>`);
  body.push(`<path class="dia-edge dash" d="M 206 370 C 300 334, 380 238, 440 202"/>`);

  body.push(cap(440, 306, '对照 OLMo-2-7B：7,298,617,344', { mono: true, size: 9.5 }));
  body.push(cap(440, 322, '（每层 4 个 norm：QK-norm 两份增益）', { size: 9.5 }));
  body.push(cap(28, 398, 'norm 增益 (2L+1)·d = 266,240 计入才到个位（占 0.0033%）；速算 12Ld² 管量级与偏差签名、式 (6) 管个位 —— §6 的分工', { size: 10 }));

  return scene(720, 412, body, { label: '整机栈：embedding、32 层 block、final norm、输出头；右侧参数五住处逐项核对合计 8,030,261,248，对照 OLMo-2-7B 7,298,617,344' }).svg();
}

/* ============================================================
 * 2.8 §7（afterHeading）— 并行块：两分支读同一输入
 * ============================================================ */
function parallelBlock() {
  const UID = 'p2pb';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['serial', '#eef1f4', '#e2e7ec'], ['par', '#ecf2ec', '#dfe9df'], ['norm', '#e9efe9', '#dfe9df'], ['attn', '#f9eeea', '#f1d8cf'], ['op', '#f0f0f4', '#e4e4ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, '并行块（PaLM / GPT-J / Falcon）：两分支读同一份归一化输入、输出同时加回（式 8）', { size: 12, color: 'var(--ink-soft)' }));

  // 串行（左）
  body.push(gradCard(UID, 'serial', 36, 48, 316, 150, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="72" font-size="12">串行块（式 1，Llama 主配方）</text>`);
  const sn = node({ id: 'sn', x: 52, y: 84, w: 70, h: 30, role: 'norm', title: 'Norm₁', mono: true, titleSize: 10 });
  const sa = node({ id: 'sa', x: 140, y: 84, w: 70, h: 30, role: 'attn', title: 'Attn', mono: true, titleSize: 10 });
  const sn2 = node({ id: 'sn2', x: 52, y: 130, w: 70, h: 30, role: 'norm', title: 'Norm₂', mono: true, titleSize: 10 });
  const sf = node({ id: 'sf', x: 140, y: 130, w: 70, h: 30, role: 'op', title: 'FFN', mono: true, titleSize: 10 });
  [sn, sa, sn2, sf].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(sn, sa, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's1' }));
  body.push(edge(sa, [230, 99], { nodes, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 's2', arrow: false }));
  body.push(cap(240, 103, '⊕ 写回', { size: 9 }));
  body.push(edge(sn2, sf, { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 's3' }));
  body.push(edge(sf, [230, 145], { nodes, pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 's4', arrow: false }));
  body.push(cap(240, 149, '⊕ 写回', { size: 9 }));
  body.push(cap(52, 180, 'FFN 读到的是 attention 写过的 x̃；每层 2 个 norm、2 次 all-reduce', { size: 8.8, color: 'var(--ink-faint)' }));

  // 并行（右）
  body.push(gradCard(UID, 'par', 368, 48, 316, 150, '#a9bfa9'));
  body.push(`<text class="dia-title" x="384" y="72" font-size="12">并行块（式 8）</text>`);
  const pn = node({ id: 'pn', x: 384, y: 100, w: 70, h: 30, role: 'norm', title: 'Norm', mono: true, titleSize: 10 });
  const pa = node({ id: 'pa', x: 490, y: 84, w: 70, h: 30, role: 'attn', title: 'Attn', mono: true, titleSize: 10 });
  const pf = node({ id: 'pf', x: 490, y: 130, w: 70, h: 30, role: 'op', title: 'FFN', mono: true, titleSize: 10 });
  [pn, pa, pf].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(pn, pa, { nodes, pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 'p1' }));
  body.push(edge(pn, pf, { nodes, pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 'p2' }));
  body.push(edge(pa, [600, 99], { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'p3', arrow: false }));
  body.push(edge(pf, [600, 145], { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'p4', arrow: false }));
  body.push(`<path class="dia-edge" d="M 600 99 V 145"/>`);
  body.push(`<path class="dia-edge" d="M 600 122 H 611"/>`);
  body.push(addDot(620, 122));
  body.push(cap(636, 126, '⊕ 一次', { size: 9 }));
  body.push(cap(384, 180, '两分支同读 Norm(x)；每层 1 个 norm、all-reduce 合并为 1 次', { size: 8.8, color: 'var(--ink-faint)' }));

  // GEMM 合并生长条（∝ 列宽）
  body.push(cap(36, 222, 'GEMM 变大变少（Llama-3.1-8B 形状，条长 ∝ 输出列宽）：', { size: 10 }));
  body.push(cap(150, 244, '串行 QKV', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="233" width="${(6144 * 0.011).toFixed(1)}" height="13" rx="3" fill="#aebcd2"/>`);
  body.push(cap(160 + 6144 * 0.011 + 8, 244, 'd×6144', { mono: true, size: 9 }));
  body.push(cap(150, 266, '串行 gate/up', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.15" x="160" y="255" width="${(28672 * 0.011).toFixed(1)}" height="13" rx="3" fill="#aebcd2"/>`);
  body.push(cap(160 + 28672 * 0.011 + 8, 266, 'd×28672', { mono: true, size: 9 }));
  body.push(cap(150, 288, '并行拼一次', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="160" y="277" width="${(34816 * 0.011).toFixed(1)}" height="13" rx="3" fill="var(--seal)"/>`);
  body.push(cap(160 + 34816 * 0.011 + 8, 288, '4096×34816', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(sunkStrip(36, 306, 648, '式 (5) 的 FLOPs 一项不动 —— 省的是 GEMM 发射、调度气泡与 all-reduce（2→1），不是计算；恒等通路保留（2.7 式 8）'));
  body.push(cap(36, 348, '梯度：串行 FFN 要过 attention 的 Jacobian 回流（间接路径），并行删掉这条跨分支边；损失的是层内接力，不是层间接力', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 362, body, { label: '并行块对串行块：两分支同读一份 Norm 输出、一次加回，norm 2→1、all-reduce 2→1，QKV 与 gate/up 拼成 4096×34816 大 GEMM；FLOPs 不变恒等通路保留' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '02-transformer-anatomy/01-overview', replacesBlock: 0, title: '一次 forward 全景：ids → stream → 逐位置分布', svg: overviewForward },
  { slug: '02-transformer-anatomy/01-overview', afterHeading: /^## 5\. /, title: '设计约束三指标：用 T² 买 O(1) 并行与路径', svg: designTradeoff },
  { slug: '02-transformer-anatomy/01-overview', afterHeading: /^## 6\. /, title: 'recurrence 的两条代价：串行链 + 信息瓶颈', svg: recurrenceCost },
  { slug: '02-transformer-anatomy/01-overview', replacesBlock: 1, title: '三种架构形态：mask 与连接方式的差异', svg: threeForms },
  { slug: '02-transformer-anatomy/02-tokenization-and-embeddings', replacesBlock: 0, title: '字符串 → bytes → tokens → embedding', svg: tokenPipeline },
  { slug: '02-transformer-anatomy/02-tokenization-and-embeddings', afterHeading: /^## 7\. /, title: 'vocab size 三方权衡：五档真实取值', svg: vocabTradeoff },
  { slug: '02-transformer-anatomy/02-tokenization-and-embeddings', afterHeading: /^## 9\. /, title: 'weight tying：一份参数两路梯度', svg: tyingGradients },
  { slug: '02-transformer-anatomy/02-tokenization-and-embeddings', replacesBlock: 1, title: 'BLT：熵驱动的动态 patch', svg: bltEntropy },
  { slug: '02-transformer-anatomy/03-attention-mechanism', replacesBlock: 0, title: '单头 attention 数据流与 T² score', svg: attnSingleHead },
  { slug: '02-transformer-anatomy/03-attention-mechanism', afterHeading: /^## 3\. /, title: '√d_k 四步推导链：方差→饱和→Jacobian→梯度消失', svg: sqrtChain },
  { slug: '02-transformer-anatomy/03-attention-mechanism', replacesBlock: 1, title: 'multi-head：32 个低秩透镜并行', svg: attnMultiHead },
  { slug: '02-transformer-anatomy/04-causality-and-kv-cache', replacesBlock: 1, title: 'decode 步 t 的 cache 读写', svg: kvDecodeStep },
  { slug: '02-transformer-anatomy/04-causality-and-kv-cache', afterHeading: /^## 5\. /, title: 'cache size 七因子与满窗实例', svg: cacheSize },
  { slug: '02-transformer-anatomy/04-causality-and-kv-cache', afterHeading: /^## 6\. /, title: 'prefill vs decode：算术强度分野', svg: intensityRoofline },
  { slug: '02-transformer-anatomy/05-positional-encoding', afterHeading: /^## 3\. /, title: '相对位置偏置族：T5 分桶 vs ALiBi 直线', svg: relativeBias },
  { slug: '02-transformer-anatomy/05-positional-encoding', replacesBlock: 0, title: 'R_m 块对角结构与频率轴', svg: ropeBlockDiag },
  { slug: '02-transformer-anatomy/06-ffn', replacesBlock: 0, title: '两矩阵 FFN：d → 4d → d', svg: ffnStandard },
  { slug: '02-transformer-anatomy/06-ffn', replacesBlock: 1, title: 'SwiGLU 门控数据流', svg: swigluFlow },
  { slug: '02-transformer-anatomy/06-ffn', afterHeading: /^## 4\. /, title: 'FFN 作为 key-value 记忆', svg: ffnMemory },
  { slug: '02-transformer-anatomy/07-norm-and-residual', replacesBlock: 0, title: 'Post-LN vs Pre-LN：恒等通路与梯度剖面', svg: prePostLN },
  { slug: '02-transformer-anatomy/07-norm-and-residual', afterHeading: /^## 7\. /, title: 'QK-Norm：把训练中的 logit 增长封顶', svg: qkNormCap },
  { slug: '02-transformer-anatomy/08-assembly', replacesBlock: 0, title: '一个 block 的完整接线（Llama-3.1-8B）', svg: blockWiring },
  { slug: '02-transformer-anatomy/08-assembly', replacesBlock: 1, title: '整机栈与参数五住处', svg: wholeStack },
  { slug: '02-transformer-anatomy/08-assembly', afterHeading: /^## 7\. /, title: '并行块：两分支读同一输入，省发射不省 FLOPs', svg: parallelBlock },
];