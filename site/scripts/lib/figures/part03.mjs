// Part 3（03-objectives-and-variants）场景图：替换三章共 7 个 ASCII 块 + 15 张主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow 软阴影、
// 左名/右值双栏、暖→冷 ramp、朱砂 seal-wash callout、easePulse 缓动脉冲、sig-bar 生长条、三层字级）。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s、sig-cell --i ≤ 2.8（fig-check 3.5s 截图时刻语义完整）。

import { scene, node, edge, zone, cap as kitCap, matrix, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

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

// 朱砂 callout 条（取代密集 monospace dump）
const sealCallout = (x, y, w, text, h = 26) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size: 10, color: 'var(--seal-deep)' });

// 小 token 芯片：tone ∈ data / ghost / hot(朱砂·腐蚀位) / warm(琥珀·起始符/span)
const TOK = {
  data: ['#f3f1ea', '#c6c0af', 'var(--ink)'],
  ghost: ['var(--paper-sunk)', 'var(--rule)', 'var(--ink-faint)'],
  hot: ['var(--seal-wash)', 'var(--seal)', 'var(--seal-deep)'],
  warm: ['#f3ecdc', '#cbb98d', 'var(--ink)'],
};
const tok = (x, y, w, h, text, tone = 'data', fs = 10.5, cls = '', style = '') => {
  const [fill, stroke, color] = TOK[tone];
  return (
    `<g${cls ? ` class="${cls}"` : ''}${style ? ` style="${style}"` : ''}>` +
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.1"/>` +
    `<text class="dia-mono" x="${x + w / 2}" y="${y + h / 2 + fs * 0.36}" font-size="${fs}" fill="${color}" text-anchor="middle" font-weight="600">${esc(text)}</text></g>`
  );
};

// ℓ 小方格：1 = 朱砂（计入损失，sig-cell 亮起），0 = 虚线空
const lsq = (cx, y, on, i) =>
  on
    ? `<rect class="dia-mx-hot sig-cell" style="--i:${Math.min(i, 2.8).toFixed(2)}" x="${cx - 4.5}" y="${y}" width="9" height="9" rx="2"/>`
    : `<rect class="dia-mx-off" x="${cx - 4.5}" y="${y}" width="9" height="9" rx="2"/>`;

/* ============================================================
 * 3.1 §1（block 0）：同一条 8 token 序列在五种 objective 下的 (x′, ℓ, M)
 * ============================================================ */
function fiveObjectives() {
  const UID = 'o5';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']])];
  const X0 = 130;
  body.push(cap(36, 26, '同一条 8 token 序列，五种 objective 各自怎么挖空、怎么限制可见、给哪些位置计分', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 61, '原序列 x', { mono: true, size: 11, color: 'var(--ink)' }));
  const ORIG = ['the', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'slept'];
  ORIG.forEach((t, i) => body.push(tok(X0 + i * 56, 44, 52, 26, t, 'ghost')));

  const lanes = [
    { name: 'CLM', sub: '式 (2) · 零腐蚀', toks: ORIG, tone: () => 'data', ell: () => 1, step: 56, w: 52, grid: { n: 6, on: (i, j) => j <= i } },
    { name: 'MLM', sub: '式 (3) · 80/10/10', toks: ['the', '[M]', 'sat', 'on', 'the', 'mat', 'and', '[M]'], tone: (i) => (i === 1 || i === 7 ? 'hot' : 'data'), ell: (i) => (i === 1 || i === 7 ? 1 : 0), step: 56, w: 52, grid: { n: 6, on: () => true } },
    { name: 'prefix-LM', sub: '式 (7) · 损失落后缀', toks: ORIG, tone: () => 'data', ell: (i) => (i >= 4 ? 1 : 0), step: 56, w: 52, grid: { n: 6, on: (i, j) => j <= i || j < 3 }, divider: { after: 3, left: '前缀 p=4 · 双向', right: '续写区 · 因果' } },
    { name: 'GLM', sub: '式 (8) · 乱序填空', toks: ['the', '[M]', 'on', 'the', 'mat', '[M]', 'slept', '[s]', 'cat', 'sat', '[s]', 'and'], tone: (i) => (i === 1 || i === 5 ? 'hot' : i === 7 || i === 10 ? 'warm' : 'data'), ell: (i) => (i === 8 || i === 9 || i === 11 ? 1 : 0), step: 36, w: 33, fs: 8.5, grid: { n: 6, on: (i, j) => (i < 3 && j < 3) || (i >= 3 && (j < 3 || j <= i)) }, divider: { after: 6, left: 'Part A · 双向', right: 'Part B · 乱序拼接' } },
    { name: 'T5', sub: '式 (12) · sentinel', toks: ['the', '<X>', 'on', 'the', 'mat', '<Y>', 'slept', '<X>', 'cat', 'sat', '<Y>', 'and', '<Z>'], tone: (i) => ([1, 5, 7, 10, 12].includes(i) ? 'hot' : 'data'), ell: (i) => (i >= 7 ? 1 : 0), step: 33.5, w: 31, fs: 8.5, grids2: true, divider: { after: 6, left: 'enc · M≡0', right: 'dec · 因果 + cross' } },
  ];

  lanes.forEach((L, li) => {
    const y = 94 + li * 60;
    body.push(cap(34, y + 16, L.name, { mono: true, size: 12, color: 'var(--ink)', weight: 600 }));
    body.push(cap(34, y + 30, L.sub, { size: 9 }));
    L.toks.forEach((t, i) => body.push(tok(X0 + i * L.step, y, L.w, 26, t, L.tone(i), L.fs ?? 10.5)));
    body.push(cap(X0 - 8, y + 40, 'ℓ', { mono: true, size: 9.5, anchor: 'end' }));
    L.toks.forEach((_, i) => body.push(lsq(X0 + i * L.step + L.w / 2, y + 32, L.ell(i), li * 0.4 + i * 0.08)));
    if (L.divider) {
      const dx = X0 + (L.divider.after + 1) * L.step - 4;
      body.push(`<line class="dia-edge dash" x1="${dx}" y1="${y + 2}" x2="${dx}" y2="${y + 44}"/>`);
      body.push(cap(X0, y - 8, L.divider.left, { size: 9 }));
      body.push(cap(dx + 6, y - 8, L.divider.right, { size: 9 }));
    }
    if (L.grids2) {
      body.push(matrix({ x: 584, y: y + 16, n: 2, cell: 7, gap: 2, on: () => true }));
      body.push(matrix({ x: 610, y: y - 6, n: 4, cell: 7, gap: 2, on: (i, j) => j <= i }));
      body.push(cap(614, y + 44, 'enc / dec', { mono: true, size: 8.5, anchor: 'middle' }));
    } else {
      body.push(matrix({ x: 596, y: y - 6, n: L.grid.n, cell: 7, gap: 2, on: L.grid.on }));
    }
  });

  body.push(cap(36, 392, 'M 网格 = 6×6 形状示意：实格 = 可见，虚格 = 屏蔽（T5 为 enc/dec 双网格）', { size: 10 }));
  body.push(tok(130, 404, 30, 16, '[M]', 'hot', 8.5));
  body.push(cap(166, 416, '腐蚀位 [M] / sentinel', { size: 9.5 }));
  body.push(tok(330, 404, 26, 16, '[s]', 'warm', 8.5));
  body.push(cap(362, 416, 'span 起始符', { size: 9.5 }));
  body.push(lsq(452, 407, 1, 0));
  body.push(cap(462, 416, 'ℓ = 1 计损', { size: 9.5 }));
  body.push(`<rect class="dia-mx-off" x="546" y="407" width="9" height="9" rx="2"/>`);
  body.push(cap(562, 416, 'ℓ = 0', { size: 9.5 }));
  body.push(sealCallout(36, 430, 648, '计分位置：CLM 全位置 · MLM 仅选中位（15%，此例 2/8）· prefix 后缀 · GLM 只落 span 内容 · T5 只落 target'));

  return scene(720, 468, body, { label: '五种 objective 在同一序列上的腐蚀输入、loss mask 与 attention mask 对照' }).svg();
}

/* ============================================================
 * 3.1 §4.3（block 1）：GLM 实例——spans [x2 x3]、[x5]，π = 恒等
 * ============================================================ */
function glm2dLayout() {
  const UID = 'glm';
  const body = [gradDefs(UID, [['a', '#f4f0e3', '#ece4d0'], ['b', '#f8ebe6', '#f1d8cf']])];
  const X0 = 70, STEP = 58, W = 52;
  const cx = (i) => X0 + i * STEP + W / 2;
  let e = 0;
  const E = () => e++;

  body.push(cap(36, 24, 'GLM 填空：每条 span 在输入里塌缩成一个 [M]，再乱序拼回 Part B；位置编码 = 空白地址 × 空内偏移', { size: 11, color: 'var(--ink-soft)' }));

  const ORIG = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6'];
  ORIG.forEach((t, i) => body.push(tok(X0 + i * STEP, 48, W, 26, t, (i === 1 || i === 2 || i === 4) ? 'warm' : 'ghost')));
  body.push(cap(56, 65, '原序列', { size: 10, anchor: 'end' }));
  const bracket = (x1, x2, label) =>
    `<path class="dia-edge" d="M${x1} 44 V40 H${x2} V44"/>` + cap((x1 + x2) / 2, 34, label, { size: 9, anchor: 'middle' });
  body.push(bracket(X0 + STEP, X0 + 2 * STEP + W, 'span · 起点 1'));
  body.push(bracket(X0 + 4 * STEP, X0 + 4 * STEP + W, 'span · 起点 4'));

  // zone 标签放分区底部空带（ℓ 行之下）：顶部带让给 x2/x3/x5 → [M] 的塌缩虚线边，互不穿字
  body.push(zone({ x: 62, y: 100, w: 296, h: 148 }));
  body.push(`<text class="dia-zone-label" x="78" y="242">${esc('Part A · 双向 · p⁽²⁾≡0')}</text>`);
  body.push(zone({ x: 366, y: 100, w: 286, h: 148, tone: 'seal' }));
  body.push(`<text class="dia-zone-label" x="382" y="242">${esc('Part B · 乱序 span（π = 恒等）')}</text>`);

  body.push(edge([cx(1), 74], [cx(1), 130], { dash: true, pulse: true, dur: 1.8, delay: 0, uid: UID, eid: E(), arrow: false }));
  body.push(edge([cx(2), 74], [cx(1) + 6, 130], { dash: true, pulse: true, dur: 1.8, delay: 0.2, uid: UID, eid: E(), arrow: false }));
  body.push(edge([cx(4), 74], [cx(3) + 6, 130], { dash: true, pulse: true, dur: 1.8, delay: 0.4, uid: UID, eid: E(), arrow: false }));

  const MAIN = ['x1', '[M]', 'x4', '[M]', 'x6', '[s]', 'x2', 'x3', '[s]', 'x5'];
  MAIN.forEach((t, i) => {
    const tone = (i === 1 || i === 3) ? 'hot' : (i === 5 || i === 8) ? 'warm' : 'data';
    body.push(tok(X0 + i * STEP, 136, W, 32, t, tone));
  });
  body.push(cap(56, 156, 'token', { mono: true, size: 10, anchor: 'end' }));

  const P1 = [0, 1, 2, 3, 4, 1, 1, 1, 3, 3];
  const P2 = [0, 0, 0, 0, 0, 0, 1, 2, 0, 1];
  const ELL = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1];
  body.push(cap(56, 192, 'p⁽¹⁾', { mono: true, size: 10, anchor: 'end' }));
  body.push(cap(56, 210, 'p⁽²⁾', { mono: true, size: 10, anchor: 'end' }));
  body.push(cap(56, 228, 'ℓ', { mono: true, size: 10, anchor: 'end' }));
  P1.forEach((v, i) => body.push(cap(cx(i), 192, String(v), { mono: true, size: 10.5, anchor: 'middle', color: i >= 5 ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: i >= 5 ? 600 : undefined })));
  P2.forEach((v, i) => body.push(cap(cx(i), 210, String(v), { mono: true, size: 10.5, anchor: 'middle', color: i >= 5 ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: i >= 5 ? 600 : undefined })));
  let k = 0;
  ELL.forEach((v, i) => body.push(lsq(cx(i), 218, v === 1, 0.3 + (v ? k++ : i) * 0.25)));

  body.push(cap(36, 264, 'Part B 的 p⁽¹⁾ = 所填空白 [M] 的地址 k（此例 1 与 3），p⁽²⁾ = 空内偏移（起始符 0）——「填哪个空、空内第几」两维寻址', { size: 10.5 }));
  body.push(cap(36, 282, '注入：e_t = E[x_t] + P⁽¹⁾[p⁽¹⁾] + P⁽²⁾[p⁽²⁾]（式 11）；Part A 的 p⁽²⁾≡0 兼任类型位（「我是上下文，不是填充」）', { size: 10.5 }));
  body.push(sealCallout(36, 294, 648, 'ℓ 只落 Part B 内容 token（x₂ x₃ x₅）；生成时在 [M] 位起逐 token 产出 (k, j)，直到该 span 结束符'));

  return scene(720, 336, body, { label: 'GLM blank infilling 的拼接布局与二维位置编码实例' }).svg();
}

/* ============================================================
 * 3.1 §5.1（block 2）：T5 sentinel——被掩 span 物理移出输入，按序移入 target
 * ============================================================ */
function t5Sentinel() {
  const UID = 't5s';
  const body = [gradDefs(UID, [['enc', '#eef1f4', '#e2e7ec'], ['dec', '#f8ebe6', '#f1d8cf']])];
  let e = 0;
  const E = () => e++;

  body.push(cap(36, 24, 'span corruption：选中的 span 在 enc 输入里换成 sentinel，被移除的内容按序搬进 dec target', { size: 11, color: 'var(--ink-soft)' }));

  const ORIG = ['the', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'slept'];
  ORIG.forEach((t, i) => body.push(tok(90 + i * 58, 44, 52, 26, t, (i === 1 || i === 2 || i === 6) ? 'warm' : 'ghost')));
  body.push(cap(84, 61, '原序列 x', { mono: true, size: 10.5, anchor: 'end' }));

  body.push(gradCard(UID, 'enc', 62, 92, 500, 68, '#aebcd2'));
  body.push(cap(78, 110, 'enc · M≡0', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(548, 110, '双向', { size: 9.5, anchor: 'end', color: 'var(--ink-faint)' }));
  const ENC = ['the', '<X>', 'on', 'the', 'mat', '<Y>', 'slept'];
  ENC.forEach((t, i) => body.push(tok(90 + i * 66, 122, 60, 28, t, (i === 1 || i === 5) ? 'hot' : 'data', 10)));
  const encCx = (i) => 90 + i * 66 + 30;

  body.push(gradCard(UID, 'dec', 62, 186, 500, 68, '#cf9d92'));
  body.push(cap(548, 204, 'dec · 因果 + cross', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  const DEC = ['<X>', 'cat', 'sat', '<Y>', 'and', '<Z>'];
  DEC.forEach((t, i) => body.push(tok(90 + i * 70, 216, 64, 28, t, (i === 0 || i === 3 || i === 5) ? 'hot' : 'data', 10)));
  const decCx = (i) => 90 + i * 70 + 32;

  body.push(edge([90 + 58 + 26, 70], [encCx(1) - 4, 118], { dash: true, pulse: true, dur: 1.7, delay: 0, uid: UID, eid: E(), arrow: false }));
  body.push(edge([90 + 2 * 58 + 26, 70], [encCx(1) + 4, 118], { dash: true, pulse: true, dur: 1.7, delay: 0.15, uid: UID, eid: E(), arrow: false }));
  body.push(edge([90 + 6 * 58 + 26, 70], [encCx(5) + 6, 118], { dash: true, pulse: true, dur: 1.7, delay: 0.3, uid: UID, eid: E(), arrow: false }));

  body.push(cap(294, 178, '被移除内容按序移入 target', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge([encCx(1) - 3, 150], [decCx(0) + 4, 212], { dash: true, uid: UID, eid: E(), arrow: false }));
  body.push(edge([encCx(1) + 3, 150], [decCx(1), 212], { strong: true, pulse: true, dur: 2.0, delay: 0.5, uid: UID, eid: E(), arrow: false }));
  body.push(edge([encCx(1) + 7, 150], [decCx(2), 212], { strong: true, pulse: true, dur: 2.0, delay: 0.65, uid: UID, eid: E(), arrow: false }));
  body.push(edge([encCx(5) - 3, 150], [decCx(3) + 4, 212], { dash: true, uid: UID, eid: E(), arrow: false }));
  body.push(edge([encCx(5) + 3, 150], [decCx(4), 212], { strong: true, pulse: true, dur: 2.0, delay: 0.8, uid: UID, eid: E(), arrow: false }));

  body.push(cap(decCx(5), 268, '<Z> = 收尾 sentinel', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(36, 288, 'sentinel = 词表 extra_id 保留位（论文词表 32000；checkpoint +100 = 32100）', { size: 10 }));
  body.push(sealCallout(36, 298, 648, 'T=512：m=77、n_s=26 → enc 长 461、target 长 104 ≈ 20%，decoder 计算同比例压缩；ℓ 只落 dec 序列'));

  return scene(720, 340, body, { label: 'T5 span corruption 的 sentinel 替换与 target 构造' }).svg();
}

/* ============================================================
 * 3.2 §7（block 0）：enc-dec 数据流（decode 第 t 步）
 * ============================================================ */
function encDecFlow() {
  const UID = 'ed';
  const body = [gradDefs(UID, [['encz', '#eef1f4', '#e2e7ec'], ['decz', '#f8ebe6', '#f1d8cf'], ['kv', '#f7edde', '#f0e1c8']])];
  const nodes = [];
  let e = 0;
  const E = () => e++;

  body.push(cap(36, 24, 'decode 第 t 步（逐层）：cross K/V 算一次、全程复用；self KV cache 随 t 线性涨', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 30, y: 46, w: 216, h: 314, label: 'encoder · M≡0 · 一次前向' }));
  ['x1', 'x2', '…', 'xS'].forEach((t, i) => body.push(tok(46 + i * 48, 84, 40, 28, t, t === '…' ? 'ghost' : 'data', 11)));
  const enc = node({ id: 'enc', x: 52, y: 140, w: 170, h: 44, role: 'attn', title: 'encoder stack', mono: true, titleSize: 12.5 });
  nodes.push(enc); body.push(enc.svg);
  body.push(cap(137, 178, 'M ≡ 0 · 全可见', { size: 9, anchor: 'middle' }));
  const hEnc = node({ id: 'henc', x: 52, y: 216, w: 170, h: 44, role: 'data', title: 'H^enc [S, d]', mono: true, titleSize: 12.5 });
  nodes.push(hEnc); body.push(hEnc.svg);
  body.push(cap(52, 290, '一次前向 · x 完整已知', { size: 9.5 }));
  body.push(cap(52, 306, 'M≡0 ⇒ 不可 AR 生成（§2）', { size: 9 }));
  [66, 114, 162, 210].forEach((x, i) => body.push(edge([x, 112], [137, 134], { pulse: true, dur: 1.8, delay: i * 0.15, uid: UID, eid: E(), arrow: false })));
  body.push(edge([137, 184], [137, 212], { pulse: true, strong: true, dur: 1.4, delay: 0.7, uid: UID, eid: E(), arrow: false }));

  const kv = node({ id: 'kv', x: 300, y: 140, w: 200, h: 64, role: 'cache', title: 'K^enc, V^enc', sub: '[S, d_head] · 每层一份', mono: true, titleSize: 12.5 });
  nodes.push(kv); body.push(kv.svg);
  body.push(edge([222, 238], [296, 176], { pulse: true, strong: true, dur: 2.0, delay: 1.0, uid: UID, eid: E(), arrow: false }));
  body.push(cap(226, 252, 'W^K, W^V 逐层', { mono: true, size: 9 }));
  body.push(cap(384, 224, '一次计算 · 全程复用', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 240, '定长 S · 不随 t 涨', { size: 9.5, anchor: 'end' }));

  body.push(zone({ x: 510, y: 46, w: 190, h: 314, label: 'decoder · 第 t 步' }));
  ['y1', 'y2', '…'].forEach((t, i) => body.push(tok(526 + i * 48, 84, 40, 28, t, t === '…' ? 'ghost' : 'data', 11)));
  const self = node({ id: 'self', x: 526, y: 140, w: 158, h: 40, role: 'attn', title: 'causal self-attn', mono: true, titleSize: 12 });
  const uT = node({ id: 'ut', x: 526, y: 196, w: 158, h: 36, role: 'data', title: 'u_t', mono: true, titleSize: 12 });
  const qt = node({ id: 'qt', x: 526, y: 248, w: 158, h: 36, role: 'proj', title: 'q_t = u_t · W^Q', mono: true, titleSize: 11.5 });
  [self, uT, qt].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(cap(605, 306, 'self KV cache 随 t 线性涨', { size: 9, anchor: 'middle' }));
  [546, 594, 642].forEach((x, i) => body.push(edge([x, 112], [605, 138], { pulse: true, dur: 1.6, delay: 0.3 + i * 0.15, uid: UID, eid: E(), arrow: false })));
  body.push(edge([605, 180], [605, 196], { pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: E(), arrow: false }));
  body.push(edge([605, 232], [605, 248], { pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: E(), arrow: false }));

  const op = node({ id: 'op', x: 300, y: 248, w: 200, h: 48, role: 'attn', title: 'cross-attn → o_t', mono: true, titleSize: 12 });
  nodes.push(op); body.push(op.svg);
  body.push(cap(400, 290, 'softmax(q_t K^encᵀ /√d) V^enc', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge([400, 204], [400, 244], { pulse: true, strong: true, dur: 1.6, delay: 1.3, uid: UID, eid: E(), arrow: false }));
  body.push(cap(414, 230, '每步读同一份', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(edge([526, 266], [504, 272], { pulse: true, dur: 1.4, delay: 1.6, uid: UID, eid: E(), arrow: false }));
  const out = node({ id: 'out', x: 300, y: 324, w: 200, h: 36, role: 'data', title: 'o_t → FFN → 下一层', mono: true, titleSize: 11.5 });
  nodes.push(out); body.push(out.svg);
  body.push(edge([400, 296], [400, 320], { pulse: true, dur: 1.4, delay: 2.0, uid: UID, eid: E(), arrow: false }));

  body.push(cap(36, 388, 'cross-attn 无 mask（可见集恒为 {1..S}）；decoder 唯一的 mask 是 self-attn 下三角 —— prefix-LM 块结构的两种参数化', { size: 10 }));
  body.push(sealCallout(36, 398, 648, 'cache（T5-base，bf16，S=512）：cross ≈ 1.8×10⁷ B（≈18 MiB）恒定；self 在 t=512 同量级、此后线性超过'));

  return scene(720, 440, body, { label: 'encoder-decoder 的 decode 数据流：cross K/V 定长复用，self cache 随步增长' }).svg();
}

/* ============================================================
 * 3.2 §10（block 1）：ModernBERT-base 层栈（22 层，global 周期 3）
 * ============================================================ */
function modernBertStack() {
  const UID = 'mb';
  const body = [gradDefs(UID, [['g', '#f9eeea', '#f1d8cf'], ['l', '#f0f0f4', '#e4e4ec'], ['head', '#e9edf3', '#d9e1ea']])];

  body.push(cap(28, 22, 'ModernBERT-base：22 层 local/global 交替 · unpad 入栈 · tied MLM head —— 形态不变（M≡0+MLM），零件全换', { size: 11, color: 'var(--ink-soft)' }));

  const outH = node({ id: 'mlm', x: 200, y: 32, w: 320, h: 36, role: 'proj', title: 'MLM head · tied Emb', sub: 'vocab 50368 · 表征形状不变', mono: true, titleSize: 12 });
  body.push(outH.svg);
  const inp = node({ id: 'inp', x: 200, y: 348, w: 320, h: 40, role: 'data', title: 'unpad 拼接 [ΣᵢTᵢ, 768]', sub: '边界 cu_seqlens · varlen', mono: true, titleSize: 12 });
  body.push(inp.svg);

  const ROWS = [
    { label: 'layer 21', g: true, y: 80 }, { label: 'layer 20', g: false, y: 114 },
    { label: 'layer 19', g: false, y: 148 }, { label: 'layer 18', g: true, y: 182 },
    { label: 'layer 2', g: false, y: 252 }, { label: 'layer 1', g: false, y: 286 },
    { label: 'layer 0', g: true, y: 320 },
  ];
  body.push(cap(360, 228, '⋮ 周期重复（G L L）', { size: 9.5, anchor: 'middle' }));
  const order = [6, 5, 4, 3, 2, 1, 0];
  ROWS.forEach((r, idx) => {
    const i = order[idx];
    body.push(
      `<g class="sig-cell" style="--i:${(0.15 + i * 0.18).toFixed(2)}">` +
      `<rect x="220" y="${r.y}" width="280" height="26" rx="8" fill="url(#${UID}-${r.g ? 'g' : 'l'})" stroke="${r.g ? '#cf9d92' : '#b6b6c4'}" stroke-width="1.1"/>` +
      `<text class="dia-mono" x="234" y="${r.y + 17}" font-size="10.5" fill="var(--ink)">${r.label} · ${r.g ? 'global attn' : 'local attn'}</text>` +
      `<text class="dia-mono" x="488" y="${r.y + 17}" font-size="8.5" fill="var(--ink-faint)" text-anchor="end">${r.g ? 'θ = 1.6×10⁵' : 'θ = 10⁴'}</text>` +
      `</g>`
    );
  });

  // 前向 bus 顶/底加水平接头：unpad 卡左缘 → bus → MLM head 卡左缘（不再两端悬空）
  body.push(`<path class="dia-edge strong" d="M 200 368 H 120 V 50 H 200"/>`);
  body.push(arrowHead(200, 50, 1, 0));
  body.push(easePulse('M 200 368 H 120 V 50 H 200', 0, 3.2));
  [93, 127, 161, 195, 265, 299, 333].forEach((y) => body.push(`<line class="dia-edge" x1="120" y1="${y}" x2="218" y2="${y}"/>`));
  body.push(cap(120, 396, '前向 ↑', { size: 9.5, anchor: 'middle' }));

  body.push(`<rect x="530" y="92" width="20" height="14" rx="4" fill="url(#${UID}-g)" stroke="#cf9d92" stroke-width="1.1"/>`);
  body.push(cap(556, 103, 'global attn（M≡0）· 全序列混合', { size: 9.5 }));
  body.push(cap(556, 119, 'RoPE θ = 1.6×10⁵（长波远程）', { size: 9 }));
  body.push(`<rect x="530" y="140" width="20" height="14" rx="4" fill="url(#${UID}-l)" stroke="#b6b6c4" stroke-width="1.1"/>`);
  body.push(cap(556, 151, 'local attn · 总窗 128（每侧 64）', { size: 9.5 }));
  body.push(cap(556, 167, 'RoPE θ = 10⁴（高频分辨）', { size: 9 }));
  body.push(cap(530, 205, 'global 周期 3：层 0,3,…,21', { size: 9.5, color: 'var(--ink)' }));
  body.push(cap(530, 221, '（8 层 global / 14 层 local）', { size: 9 }));
  body.push(cap(530, 255, 'unpadding：attention 计算量', { size: 9.5, color: 'var(--ink)' }));
  body.push(cap(530, 271, 'B·T_max² → ΣᵢTᵢ²', { mono: true, size: 9 }));
  body.push(cap(530, 305, '22 层 · hidden 768 · 12 heads', { mono: true, size: 9 }));
  body.push(cap(530, 321, 'ctx 8192 · vocab 50368', { mono: true, size: 9 }));

  return scene(720, 412, body, { label: 'ModernBERT-base 层栈：local/global 交替与双 RoPE base' }).svg();
}

/* ============================================================
 * 3.3 §4（block 0）：s_K 布局（K = 2，情感分类例）
 * ============================================================ */
function iclLayout() {
  const UID = 'icl';
  const body = [gradDefs(UID, [['seg', '#f3f1ea', '#e9e5d8'], ['pf', '#f7edde', '#f0e1c8']])];

  body.push(cap(36, 24, 's_K = τ(x₁,y₁) ⊕ τ(x₂,y₂) ⊕ τ(x_q)（式 2 · K = 2，情感分类例）——演示写进 prompt，参数不动', { size: 11.5, color: 'var(--ink-soft)' }));

  const segCard = (x, header, l1, l2, l2tone) =>
    gradCard(UID, 'seg', x, 48, 200, 96, '#c6c0af', 12) +
    cap(x + 100, 68, header, { mono: true, size: 10, anchor: 'middle' }) +
    cap(x + 100, 94, l1, { size: 11.5, anchor: 'middle', color: 'var(--ink)' }) +
    cap(x + 100, 118, l2, { size: 11.5, anchor: 'middle', color: l2tone });
  body.push(segCard(40, 'τ(x₁, y₁)', '输入: 节奏拖沓', '标签: 负（y₁）', 'var(--seal-deep)'));
  body.push(segCard(256, 'τ(x₂, y₂)', '输入: 摄影极佳', '标签: 正（y₂）', 'var(--seal-deep)'));
  body.push(segCard(472, 'τ(x_q)', '输入: 值回票价', '标签: ____', 'var(--ink-faint)'));
  body.push(cap(248, 100, '⊕', { mono: true, size: 14, anchor: 'middle' }));
  body.push(cap(464, 100, '⊕', { mono: true, size: 14, anchor: 'middle' }));

  body.push(gradCard(UID, 'pf', 40, 156, 632, 56, '#cbb98d'));
  body.push(cap(56, 176, 'prefill 一次付清 · s_K 的 KV cache 常驻会话', { size: 10, color: 'var(--ink)' }));
  body.push(cap(56, 196, '2·L·H_kv·d_head·|s_K|·b 字节（2.4 式 9，B=1）· 同一会话后续 query 复用同一份 cache', { mono: true, size: 9 }));

  const yhat = node({ id: 'yhat', x: 536, y: 240, w: 120, h: 44, role: 'attn', title: 'ŷ = 正', sub: 'argmax / 采样', mono: true, titleSize: 13, subSize: 9.5 });
  body.push(yhat.svg);
  body.push(edge([572, 144], [596, 236], { pulse: true, strong: true, dur: 1.8, delay: 0.4, uid: UID, eid: 0, arrow: false }));
  body.push(cap(596, 294, '模型续写位：ŷ ~ p_θ(· | s_K)', { mono: true, size: 9.5, anchor: 'middle' }));

  body.push(cap(40, 246, '无梯度：θ 逐 bit 不变（§4）', { size: 10, color: 'var(--ink)' }));
  body.push(cap(40, 264, '信息通道只有 token —— 无任务 embedding 旁路', { size: 10 }));
  body.push(cap(40, 282, '「学习」只发生在激活：KV cache + residual stream（§2）', { size: 10 }));
  body.push(sealCallout(40, 302, 632, 'K=0 zero-shot · K=1 one-shot · K≥2 few-shot；多数任务 few>one>zero，差距随规模扩大（GPT-3 报告）'));

  return scene(720, 340, body, { label: 'ICL 的 prompt 布局：两段演示加查询，prefill 一次付清，续写位产出标签' }).svg();
}

/* ============================================================
 * 3.3 §6（block 1）：induction head 两层回路
 * ============================================================ */
function inductionLayout() {
  const UID = 'ind';
  const body = [gradDefs(UID, [['l2', '#f8ebe6', '#f1d8cf'], ['l1', '#eef1f4', '#e2e7ec']])];
  let e = 0;
  const E = () => e++;

  body.push(cap(36, 22, '任务原型：[A][B] … [A] 之后该接 [B]——「上次 A 后面跟的是 B」，两层两头分工（式 6/7）', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 40, y: 36, w: 660, h: 128, label: '第 2 层 · induction head（在位置 t 工作）' }));
  const lg = node({ id: 'lg', x: 572, y: 68, w: 120, h: 36, role: 'attn', title: 'logit(B) ↑', sub: 'W_U 抬升', mono: true, titleSize: 12.5 });
  const qc = node({ id: 'qc', x: 408, y: 72, w: 120, h: 36, role: 'proj', title: 'query(t)', sub: '我是 A', mono: true, titleSize: 12.5 });
  const kc = node({ id: 'kc', x: 250, y: 72, w: 140, h: 36, role: 'cache', title: 'key(i+1)', sub: '前驱是 A', mono: true, titleSize: 12.5 });
  [lg, qc, kc].forEach((n) => body.push(n.svg));
  body.push(cap(399, 66, 'prefix match', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge([408, 90], [392, 90], { dash: true, strong: true, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: E(), arrow: false }));

  const SEQ = [null, '[A]', '[B]', null, '[A]', '[B]'];
  SEQ.forEach((t, i) => {
    const cxI = 140 + i * 74 + 32;
    if (t === null) body.push(cap(cxI, 199, '…', { mono: true, size: 14, anchor: 'middle' }));
    else {
      const tone = i === 4 ? 'warm' : i === 5 ? 'hot' : 'data';
      body.push(tok(140 + i * 74, 180, 64, 30, t, tone, 12, i === 5 ? 'sig-cell' : '', i === 5 ? '--i:1.6' : ''));
    }
  });
  body.push(cap(246, 236, 'i', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(320, 236, 'i+1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(468, 236, 't', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(542, 236, 't+1（预测）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(320, 250, 'stream：我是 B + 前驱是 A', { size: 8.5, anchor: 'middle' }));

  body.push(edge([468, 180], [468, 112], { pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: E(), arrow: false }));
  body.push(edge([320, 180], [320, 112], { pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: E(), arrow: false }));

  const copyPath = 'M 336 178 C 380 120, 420 120, 460 178';
  body.push(`<path class="dia-edge strong" style="stroke: rgb(168 50 40 / 0.55)" d="${copyPath}"/>`);
  body.push(easePulse(copyPath, 0.9, 2.0));
  body.push(cap(56, 150, 'copy：value(i+1) = B → 写入 t 的 stream', { size: 9.5, color: 'var(--seal-deep)' }));

  const lgPath = 'M 484 178 C 560 168, 600 128, 632 104';
  body.push(`<path class="dia-edge" d="${lgPath}"/>`);
  body.push(easePulse(lgPath, 1.4, 1.8));

  body.push(zone({ x: 40, y: 258, w: 660, h: 56, label: '第 1 层 · previous-token head' }));
  // 浅弧只走 token 底与下标标签之间的空带（y211..216），不再穿过 i / i+1 标签与 stream 注记
  const prevPath = 'M 246 211 C 262 218, 304 218, 320 211';
  body.push(`<path class="dia-edge dash" d="${prevPath}"/>`);
  body.push(easePulse(prevPath, 0, 1.6));
  body.push(cap(352, 306, 'A⁽¹⁾_{j+1, j} ≈ 1：把前驱表征拷进当前 stream（式 6）', { size: 9 }));

  body.push(cap(36, 336, 'prefix matching：QK 组合双线性型 = 「token 相等」检测器（式 7）；copying：OV 搬运 B 的表征', { size: 9.5 }));
  body.push(sealCallout(36, 346, 648, '测量：随机序列重复两遍，induction score = pattern 落在偏移对角线的 mass；Pythia 上与 few-shot 分数同步起跳'));

  return scene(720, 388, body, { label: 'induction head 两层回路：前驱拷贝、前缀匹配、复制写入、logit 抬升' }).svg();
}

/* ============================================================
 * 3.1 §3（afterHeading）— MLM 出题：15% 选中 + 80/10/10 三支 + 地板 0.9H
 * ============================================================ */
function mlmBranches() {
  const UID = 'mlm';
  const body = [gradDefs(UID, [['mask', '#f7edde', '#f0e1c8'], ['rand', '#eef1f4', '#e2e7ec'], ['keep', '#ecf2ec', '#dfe9df'], ['w', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'MLM 怎么出题：先按 15% 选位置，选中位再掷 80/10/10 三支腐蚀——未选中位原样进入输入', { size: 11.5, color: 'var(--ink-soft)' }));

  // 选中行
  const ORIG = ['the', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'slept'];
  ORIG.forEach((t, i) => body.push(tok(96 + i * 66, 44, 60, 26, t, (i === 1 || i === 7) ? 'hot' : 'ghost', 10)));
  body.push(cap(88, 61, '原序列', { size: 10, anchor: 'end' }));
  body.push(cap(96, 86, '15% 选中（此例 2/8）：cat、slept 被问；其余 6 位原样保留、不计损失', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 360 92 V 108"/>`);
  body.push(easePulse('M 360 92 V 108', 0, 1.2));
  body.push(arrowHead(360, 108, 0, 1));

  // 三支卡
  const branches = [
    ['mask', 36, '#cbb98d', '80%', '[MASK] 支', '替换为 [MASK]', '地板 H(x_t | ctx)', '不携带答案信息，只能靠上下文'],
    ['rand', 255, '#aebcd2', '10%', '随机词支', 'u ~ Unif(V) 随机替换', '地板 H(x_t | ctx)', 'u 与答案独立，同样只能靠上下文'],
    ['keep', 474, '#a9bfa9', '10%', '保留支', '原样保留 x_t', '地板 0', '显示的就是答案本身，照抄即中'],
  ];
  branches.forEach(([g, x, stroke, w, name, sub, floor, note], i) => {
    body.push(gradCard(UID, g, x, 116, 210, 104, stroke));
    body.push(gradCard(UID, 'w', x + 12, 126, 46, 22, '#c6c0af', 6));
    body.push(cap(x + 35, 141, w, { mono: true, size: 11, anchor: 'middle', weight: 650 }));
    body.push(cap(x + 68, 141, name, { size: 11.5, color: 'var(--ink)', weight: 650 }));
    body.push(cap(x + 12, 166, sub, { mono: true, size: 9.5 }));
    body.push(cap(x + 12, 186, floor, { mono: true, size: 10, color: i === 2 ? 'var(--ink-soft)' : 'var(--seal-deep)', weight: 600 }));
    body.push(cap(x + 12, 206, note, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // 加权地板条
  body.push(cap(36, 248, '期望损失 = 三支加权（式 5）：0.8·H + 0.1·H + 0.1·0 = 0.9·H —— 分支可知情形的下界', { size: 10.5, color: 'var(--ink-soft)' }));
  const BX = 36, BW = 440;
  body.push(`<rect class="sig-bar" style="--i:0" x="${BX}" y="258" width="${BW * 0.8}" height="18" rx="3" fill="url(#${UID}-mask)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="${BX + BW * 0.8}" y="258" width="${BW * 0.1}" height="18" rx="3" fill="url(#${UID}-rand)"/>`);
  body.push(`<rect x="${BX + BW * 0.9}" y="258" width="${BW * 0.1}" height="18" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="2 3"/>`);
  body.push(cap(BX + BW * 0.4, 271, '0.8·H', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(BX + BW * 0.85, 271, '0.1·H', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(BX + BW + 10, 271, '= 0.9·H', { mono: true, size: 11, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '已达最优的模型，MLM 读数天然比「纯 mask」目标低约 10%——比较数字前要先剥掉这个常数（与模型质量无关）', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 310, 648, '[MASK] 在预训练输入占 12%，下游 fine-tuning 占 0 —— 80/10/10 用两支真实 token 把查询接口铺回真实分布'));
  body.push(sealCallout(36, 342, 648, '监督密度：MLM 只有 15% 位置计损失，CLM 是 100%——差约 6.7×；ELECTRA 的 RTD 正是从监督密度这一项出发（3.2）'));

  return scene(720, 384, body, { label: 'MLM 出题流程：15% 选中位置，选中位按 80/10/10 三支腐蚀，加权地板 0.9H；[MASK] 输入率 12% 对下游 0，监督密度 15% 对 CLM 100%' }).svg();
}

/* ============================================================
 * 3.1 §5.2（afterHeading）— T5 span 长度：定总量均匀切分 → 几何分布
 * ============================================================ */
function spanComposition() {
  const UID = 'spc';
  const body = [gradDefs(UID, [['keep', '#f3f1ea', '#e9e5d8'], ['noise', '#c4503f', '#a83228'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'T5 span 长度不是逐位抽签，而是定总量的随机分割：m 个腐蚀 token 均匀切成 n_s 段', { size: 11.5, color: 'var(--ink-soft)' }));

  // T=512 条：keep/noise 交替（示意）
  body.push(cap(36, 52, 'T = 512：m = 77 腐蚀 token 切成 n_s = 26 段，与 435 保留 token 交替拼接（段长为示意）', { size: 9.5, color: 'var(--ink-faint)' }));
  const segs = [40, 14, 52, 10, 34, 18, 60, 12, 46, 16, 38, 10, 56, 14, 30, 12, 48, 16, 26, 10, 44, 12, 36, 14, 22, 8];
  const segScale = (648 - 2 * segs.length) / segs.reduce((a, b) => a + b, 0);
  let sx = 36;
  segs.forEach((w, i) => {
    const noise = i % 2 === 1;
    const ww = w * segScale;
    body.push(`<rect x="${sx.toFixed(1)}" y="60" width="${ww.toFixed(1)}" height="20" rx="2" fill="${noise ? `url(#${UID}-noise)` : `url(#${UID}-keep)`}" stroke="${noise ? '#a83228' : '#c6c0af'}" stroke-width="0.8"/>`);
    sx += ww + 2;
  });
  body.push(cap(36, 96, '朱砂 = 腐蚀段（移入 target）· 纸面 = 保留段（留在 enc 输入）', { size: 9, color: 'var(--ink-faint)' }));

  // 长度守恒卡
  body.push(gradCard(UID, 'card', 36, 110, 316, 64, '#cbb98d'));
  body.push(cap(52, 132, 'enc 输入长', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 154, '512 − 77 + 26 = 461', { mono: true, size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(336, 143, 'sentinel 占位', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'card', 368, 110, 316, 64, '#cf9d92'));
  body.push(cap(384, 132, 'target 长', { size: 11, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(384, 154, '77 + 26 + 1 = 104', { mono: true, size: 12, color: 'var(--seal-deep)' }));
  body.push(cap(668, 143, '≈ 原序列 20%', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  // 几何分布条
  body.push(cap(36, 202, '单条 span 长度 ℓ 的边缘分布：大 m 极限下相邻项之比 → 1 − 1/μ，即渐近 Geometric(1/μ)，μ = 3', { size: 10, color: 'var(--ink-soft)' }));
  const probs = [1 / 3, 2 / 9, 4 / 27, 8 / 81, 16 / 243, 32 / 729, 64 / 2187, 128 / 6561];
  const HMAX = 84, BX = 60;
  probs.forEach((p, k) => {
    const bh = p * HMAX * 2.6;
    const x = BX + k * 62;
    body.push(`<rect class="sig-bar" style="--i:${(k * 0.12).toFixed(2)}" x="${x}" y="${296 - bh}" width="40" height="${bh.toFixed(1)}" rx="3" fill="${k === 0 ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 20, 310, `ℓ=${k + 1}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(cap(x + 20, 292 - bh, p.toFixed(2), { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(610, 250, 'P(ℓ=k) =', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(610, 266, '(1/3)(2/3)^{k−1}', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(610, 288, '「平均 span 长 3」', { size: 9, anchor: 'middle' }));
  body.push(cap(610, 302, '的实际分布形态', { size: 9, anchor: 'middle' }));

  body.push(sealCallout(36, 326, 648, 'target 仅原序列约 20% → decoder 计算同比例压缩；loss 支撑 104 位 vs CLM 同序列 512（§8 分母差异）'));

  return scene(720, 368, body, { label: 'T5 span 定总量均匀切分：T=512 时 m=77 切成 26 段，enc 长 461、target 长 104；单条 span 长度渐近几何分布 Geometric(1/3)' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— UL2 mixture-of-denoisers
 * ============================================================ */
function ul2Modes() {
  const UID = 'ul2';
  const body = [gradDefs(UID, [['r', '#f7edde', '#f0e1c8'], ['x', '#f8ebe6', '#f1d8cf'], ['s', '#eef1f4', '#e2e7ec'], ['sw', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'UL2：把 objective 设计空间做成可采样的混合分布——三个去噪器族 + 一个模式切换符', { size: 11.5, color: 'var(--ink-soft)' }));

  const modes = [
    ['r', 36, '#cbb98d', '[R]', 'R-denoiser（regular）', 'T5 式短 span', 'μ ≈ 3 · r ≈ 15%', '常规填空，与 T5 span corruption 同族'],
    ['x', 255, '#cf9d92', '[X]', 'X-denoiser（extreme）', '长 span / 高破坏率', '均长数十 token · r ≈ 50%', '逼模型做长程再生，不是局部修补'],
    ['s', 474, '#aebcd2', '[S]', 'S-denoiser（sequential）', '不按 span，按切点', '保留前缀 · target = 后缀全文', 'prefix-LM / CLM 型目标，顺序续写'],
  ];
  modes.forEach(([g, x, stroke, sw, name, sub, param, note], i) => {
    body.push(gradCard(UID, g, x, 52, 210, 130, stroke));
    body.push(gradCard(UID, 'sw', x + 12, 62, 34, 24, '#c6c0af', 6));
    body.push(cap(x + 29, 78, sw, { mono: true, size: 11, anchor: 'middle', weight: 650, color: 'var(--seal-deep)' }));
    body.push(cap(x + 54, 78, name.split('（')[0], { size: 10.5, color: 'var(--ink)', weight: 650 }));
    body.push(cap(x + 12, 104, sub, { size: 10, color: 'var(--ink-soft)' }));
    body.push(cap(x + 12, 124, param, { mono: true, size: 9 }));
    body.push(cap(x + 12, 148, note, { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(x + 12, 166, '模式符拼在输入之前', { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // 加权和
  body.push(cap(36, 210, '训练目标 = 对 denoiser 的加权和（式 15）：', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'sw', 36, 220, 648, 40, '#c6c0af'));
  body.push(cap(360, 245, 'L_UL2 = Σ_k w_k · E_{x, ω~C_k}[ −Σ_j log q_θ(y_j | y_<j, x′; m_k) ]', { mono: true, size: 11, anchor: 'middle', color: 'var(--ink)' }));

  body.push(cap(36, 286, '机制关键：mode-switch token（[R]/[S]/[X]）把「当前是哪个 denoiser」写进上下文——同一组参数在不同模式下被显式条件化', { size: 9.5 }));
  body.push(cap(36, 304, '而不是隐式承担任务间干扰。UL2-20B 预训练用了 7 个 denoiser 的混合（同篇，[B] 无官方开源实现）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 318, 648, '对统一框架的意义：CLM 型与 MLM 型目标可以共居一个模型，代价只是输入侧多一个模式位'));

  return scene(720, 360, body, { label: 'UL2 三个去噪器族 R/X/S 与模式切换符，训练目标为加权和；CLM 型与 MLM 型目标共居一个模型' }).svg();
}

/* ============================================================
 * 3.1 §7（afterHeading）— 可生成判定：c ⊆ G ∪ I
 * ============================================================ */
function generabilityCheck() {
  const UID = 'gen';
  const body = [gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['no', '#f8ebe6', '#f1d8cf'], ['hdr', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, '能不能自回归生成，是一条可判定条件：第 τ 步的条件集 c 必须被「已生成 G ∪ 已知输入 I」盖住（式 16）', { size: 11, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'hdr', 36, 40, 648, 34, '#c6c0af'));
  body.push(cap(360, 62, 'c_{π(τ)} ⊆ G_τ ∪ I ，  G_τ = {π(1), …, π(τ−1)}', { mono: true, size: 11.5, anchor: 'middle', color: 'var(--ink)' }));

  const rows = [
    ['CLM', 'c_t = x_<t = G_t，条件恰好是已生成前缀', '能', true, '式 (16) 取等'],
    ['MLM', 'c_t = x′ 整条腐蚀序列，含未来位置真值（85% 未腐蚀）', '否', false, '任何只含过去的 G_τ 都盖不住'],
    ['prefix-LM', 'I = 前缀，续写区条件 = 前缀 + 已生成后缀', '后缀能', true, '续写区满足式 (16)'],
    ['GLM', 'I = Part A，span 逐条生成、span 内因果', '能', true, '条件 = x^c ∪ 已生成 span ∪ 本 span 前缀'],
    ['T5 / UL2', 'I = encoder 输入，decoder 因果', '能', true, '对 y | x′ 满足式 (16)'],
  ];
  rows.forEach(([name, cond, verdict, ok, note], i) => {
    const y = 86 + i * 52;
    body.push(gradCard(UID, ok ? 'ok' : 'no', 36, y, 648, 44, ok ? '#a9bfa9' : '#cf9d92'));
    body.push(cap(52, y + 19, name, { size: 11.5, color: 'var(--ink)', weight: 650 }));
    body.push(cap(52, y + 35, cond, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(668, y + 19, verdict, { mono: true, size: 12, anchor: 'end', color: ok ? 'var(--ink-soft)' : 'var(--seal-deep)', weight: 650 }));
    body.push(cap(668, y + 35, note, { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
  });

  body.push(sealCallout(36, 354, 648, 'MLM 的 pseudo-likelihood 连乘不满足链式嵌套 → 不是任何联合分布的分解；完整证明在 3.2', 30));

  return scene(720, 398, body, { label: '可生成判定式 16 逐族检查：CLM/prefix/GLM/T5 满足条件集被已生成与已知输入盖住，MLM 因含未来真值而违反' }).svg();
}

/* ============================================================
 * 3.1 §8（afterHeading）— PPL 跨 objective 不可比：三障碍
 * ============================================================ */
function pplBarriers() {
  const UID = 'ppl';
  const body = [gradDefs(UID, [['c1', '#f7edde', '#f0e1c8'], ['c2', '#eef1f4', '#e2e7ec'], ['c3', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 26, 'Perplexity 跨 objective 不可比：不是报告惯例，是三个独立的数学障碍', { size: 11.5, color: 'var(--ink-soft)' }));

  // 障碍一：支撑集
  body.push(gradCard(UID, 'c1', 36, 44, 648, 92, '#cbb98d'));
  body.push(cap(52, 66, '障碍一 · 支撑集不同', { size: 11.5, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 84, '三个平均对三个不同的位置集（T = 512）：', { size: 9.5, color: 'var(--ink-faint)' }));
  const sup = [['CLM 全位置', 512, '#c9c4b8'], ['MLM 选中位', 77, '#cbb98d'], ['T5 target', 104, '#cf9d92']];
  sup.forEach(([lab, v, c], i) => {
    const y = 94 + i * 13;
    body.push(cap(250, y + 9, lab, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="258" y="${y}" width="${v * 0.62}" height="10" rx="2" fill="${c}"/>`);
    body.push(cap(258 + v * 0.62 + 6, y + 9, String(v), { mono: true, size: 8.5 }));
  });
  body.push(cap(668, 116, '条长 ∝ 位置数', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));

  // 障碍二：地板
  body.push(gradCard(UID, 'c2', 36, 148, 648, 92, '#aebcd2'));
  body.push(cap(52, 170, '障碍二 · 条件不同 ⇒ 地板不同', { size: 11.5, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 190, '式 (17)：H(x_t | 除t外全真值) ≤ H(x_t | 前缀)，且 ≤ H(x_t | 腐蚀输入 x′) ≤ H(x_t)', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 210, 'MLM 地板落在中间区间，keep 支再压到约 0.9 倍；CLM 地板是 H(x_t | 前缀)', { size: 9.5 }));
  body.push(cap(52, 228, '两边地板之差是任务难度差，与模型质量无关——没有可对齐的零点', { size: 9.5, color: 'var(--seal-deep)' }));

  // 障碍三：pseudo-PPL
  body.push(gradCard(UID, 'c3', 36, 252, 648, 80, '#cf9d92'));
  body.push(cap(52, 274, '障碍三 · pseudo-PPL 不是 perplexity', { size: 11.5, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(52, 294, '逐位留一重掩的连乘不满足链式嵌套（式 18），不等于 exp(−T⁻¹ log P(x_{1:T}))', { size: 9.5 }));
  body.push(cap(52, 312, '它不具备「等效均匀分支因子」语义，与 CLM 的 PPL 不是同一泛函的两个取值', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 344, 648, '可比只剩三条：同 objective 内部比 PPL · 跨 objective 比下游任务 · 绝对标度用 bits/byte（MLM 给不出全序列似然）', 30));

  return scene(720, 388, body, { label: 'PPL 跨 objective 不可比的三个障碍：支撑集 512/77/104 不同、条件熵地板不同、pseudo-PPL 非联合似然' }).svg();
}

/* ============================================================
 * 3.2 §2（afterHeading）— M≡0 不可自回归生成：四路证明
 * ============================================================ */
function noGenProof() {
  const UID = 'ngp';
  const body = [gradDefs(UID, [['fut', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 26, 'M ≡ 0 为什么不能自回归生成：主线证条件分布里根本没有可用的链式因子，再逐一处理三种绕过方案', { size: 11, color: 'var(--ink-soft)' }));

  // 主线：attention 行正权重混入未来
  body.push(cap(36, 52, '主线 (i)：第一层 attention 第 t 行，α_tj > 0 对每个 j 成立 —— o_t 以正权重混入每一个未来位置的 value', { size: 9.5, color: 'var(--ink-soft)' }));
  const toks = ['x1', '…', 'x_t', 'x_{t+1}', '…', 'x_T'];
  toks.forEach((t, i) => body.push(tok(96 + i * 92, 62, 80, 26, t, i >= 3 ? 'hot' : (i === 2 ? 'warm' : 'ghost'), 10)));
  body.push(cap(88, 79, '序列', { size: 9.5, anchor: 'end' }));
  for (let i = 3; i < 6; i++) {
    const d = `M ${96 + 2 * 92 + 40} 88 C ${96 + 2 * 92 + 40} 104, ${96 + i * 92 + 40} 104, ${96 + i * 92 + 40} 92`;
    body.push(`<path class="dia-edge strong" style="stroke: rgb(168 50 40 / 0.5)" d="${d}"/>`);
    body.push(easePulse(d, 0.2 + (i - 3) * 0.2, 1.6));
  }
  body.push(cap(360, 118, '生成第 t 步时 x_>t 尚不存在 —— 这个条件分布连输入都凑不齐', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 四路卡
  const paths = [
    ['(i) 无可用因子', ['z_t = f(x_1,…,x_T) 依赖全序列；', '要 z_t 不依赖未来，唯一途径是', 'α_tj=0（j>t），即 M 回到下三角']],
    ['(ii) 无增量计算', ['追加第 T+1 个 token 经式 (3)', '改变所有历史 stream —— cache 里', '的 k_s,v_s 全部过期，「存了也错」']],
    ['(iii) 占位符无效', ['填常量得到 q(x_t | x_<t, 人造后缀)，', '是占位取值的函数；且训练 15% 占位', '与生成全占位分布不匹配']],
    ['(iv) 迭代精修是另一对象', ['以整条序列为状态的马氏链，无链式', '分解，不保证单点条件族与数据联合', '相容或收敛（4.8 扩散式）']],
  ];
  paths.forEach(([name, lines], i) => {
    const x = 36 + (i % 2) * 330, y = 132 + Math.floor(i / 2) * 86;
    body.push(gradCard(UID, 'fut', x, y, 318, 76, '#cf9d92'));
    body.push(cap(x + 14, y + 20, name, { size: 10.5, color: 'var(--seal-deep)', weight: 650 }));
    lines.forEach((ln, j) => body.push(cap(x + 14, y + 38 + j * 13, ln, { size: 8.5, color: 'var(--ink-soft)' })));
  });

  body.push(gradCard(UID, 'ok', 36, 312, 648, 40, '#a9bfa9'));
  body.push(cap(52, 337, '推论（反向读出）：causal mask 是「可生成」硬约束下信息量最大的 mask —— decoder-only 是这条约束的饱和解', { size: 10, color: 'var(--ink)' }));

  return scene(720, 368, body, { label: 'M≡0 不可自回归生成的四路证明：正权重混入未来值、无增量计算、占位符无效、迭代精修是另一对象；causal mask 为饱和解' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— NSP 失败机制：主题吸干连贯性
 * ============================================================ */
function nspConfusion() {
  const UID = 'nsp';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'NSP 的失败机制是任务混淆：随机负样本几乎必然主题跳变，「主题是否匹配」单独就够把准确率推高', { size: 11, color: 'var(--ink-soft)' }));

  // 分类面两信号
  body.push(gradCard(UID, 'bad', 36, 44, 316, 120, '#cf9d92'));
  body.push(cap(52, 66, 'IsNext / NotNext 分类面', { size: 11, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(52, 90, '主题相关性（topic）', { size: 10, color: 'var(--ink)' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="96" width="200" height="12" rx="3" fill="var(--seal)"/>`);
  body.push(cap(258, 106, '强 · 低阻路径', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 128, '连贯性（coherence）', { size: 10, color: 'var(--ink)' }));
  body.push(`<rect x="52" y="134" width="40" height="12" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="2 3"/>`);
  body.push(cap(98, 144, '弱 · 几乎不进梯度', { size: 8.5, color: 'var(--ink-faint)' }));

  // SOP 修正
  body.push(gradCard(UID, 'ok', 368, 44, 316, 120, '#a9bfa9'));
  body.push(cap(384, 66, 'ALBERT 的 SOP 修正', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(384, 88, '负样本 = 同一文档连续两句交换顺序', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(384, 108, '主题一致性由构造保证 → 分类面上只剩连贯性', { size: 9.5 }));
  body.push(cap(384, 130, '把易信号从负样本里剔除，任务才迫使模型学目标信号', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(384, 150, 'SOP 的存在本身就是对「任务混淆」诊断的确认', { size: 9, color: 'var(--ink-faint)' }));

  // RoBERTa 消融
  body.push(cap(36, 192, '证据是消融而不是论证 —— RoBERTa 四档对照（去掉 NSP 后下游整体持平或略升）：', { size: 10, color: 'var(--ink-soft)' }));
  const abl = [
    ['SEGMENT-PAIR', '保留 NSP', false], ['SENTENCE-PAIR', '保留 NSP', false],
    ['FULL-SENTENCES', '去掉 NSP', true], ['DOC-SENTENCES', '去掉 NSP', true],
  ];
  abl.forEach(([name, keep, drop], i) => {
    const x = 36 + i * 164;
    body.push(gradCard(UID, 'card', x, 202, 156, 50, drop ? '#a9bfa9' : '#c6c0af'));
    body.push(cap(x + 12, 222, name, { mono: true, size: 9, color: 'var(--ink)', weight: 600 }));
    body.push(cap(x + 12, 240, keep, { size: 9, color: drop ? 'var(--ink-soft)' : 'var(--ink-faint)' }));
  });
  body.push(cap(36, 272, '逐指标并非单调：SEGMENT→SENTENCE 时 SQuAD1.1 从 90.4 降到 88.7（两档都保留 NSP）——提升主要来自输入格式更换', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 286, 648, '结论：NSP 净贡献为零或负，BERT 收益全在 MLM 一侧；辅助 loss 不是免费的，设计错了会污染表示'));

  return scene(720, 328, body, { label: 'NSP 任务混淆：主题信号吸干连贯性，ALBERT SOP 剔除易信号修正，RoBERTa 四档消融证明净贡献≤0' }).svg();
}

/* ============================================================
 * 3.2 §5（afterHeading）— ALBERT 两个杠杆
 * ============================================================ */
function albertLevers() {
  const UID = 'alb';
  const body = [gradDefs(UID, [['before', '#c9c4b8', '#b3ada0'], ['after', '#c4503f', '#a83228'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'ALBERT 不动 mask、不动 objective，动参数布局：两个杠杆把 BERT-base 约 110M 压到约 12M 量级', { size: 11.5, color: 'var(--ink-soft)' }));
  const SC = 2.5; // px per M
  body.push(cap(668, 44, '条长 ∝ 参数量（1M ≈ 2.5px）', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));

  // 杠杆一
  body.push(cap(36, 66, '杠杆一 · embedding 分解：E = E₁E₂，插入瓶颈维 e = 128 ≪ d = 768', { size: 10.5, color: 'var(--ink)', weight: 650 }));
  body.push(cap(150, 91, 'BERT  Vd', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="80" width="${23.4 * SC}" height="16" rx="3" fill="url(#${UID}-before)"/>`);
  body.push(cap(160 + 23.4 * SC + 8, 92, '23.4M', { mono: true, size: 9.5 }));
  body.push(cap(150, 115, 'ALBERT  Ve+ed', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="104" width="${4.0 * SC}" height="16" rx="3" fill="url(#${UID}-after)"/>`);
  body.push(cap(160 + 4.0 * SC + 8, 116, '4.0M（削减约 83%）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(430, 92, '查表 h = E₁[x_t]·E₂：one-hot 查表无上下文混合，', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(430, 108, 'rank 需求远低于 d；词义空间(e)与表示空间(d)解耦', { size: 9, color: 'var(--ink-faint)' }));

  // 杠杆二
  body.push(cap(36, 152, '杠杆二 · 跨层参数共享：L 层共用一份参数，同一算子迭代 L 次', { size: 10.5, color: 'var(--ink)', weight: 650 }));
  body.push(cap(150, 177, '12 层不共享', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="160" y="166" width="${84.9 * SC}" height="16" rx="3" fill="url(#${UID}-before)"/>`);
  body.push(cap(160 + 84.9 * SC + 8, 178, '84.9M', { mono: true, size: 9.5 }));
  body.push(cap(150, 201, '共享后', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="160" y="190" width="${7.1 * SC}" height="16" rx="3" fill="url(#${UID}-after)"/>`);
  body.push(cap(160 + 7.1 * SC + 8, 202, '7.1M（每层 12d²）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // 合计
  body.push(gradCard(UID, 'card', 36, 224, 648, 48, '#c6c0af'));
  body.push(cap(52, 244, '两杠杆叠加：约 1.1×10⁸（110M）→ 约 1.2×10⁷（12M 量级）', { mono: true, size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 262, '代价：第 3 层与第 9 层被迫是同一个变换，逐层特化被牺牲；省下的预算换更大的 d', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 284, 648, '论文结论方向是参数效率（同下游性能下参数少约一个量级），不是同参数下的表达力提升'));

  return scene(720, 326, body, { label: 'ALBERT 两杠杆：embedding 分解 23.4M→4.0M、跨层共享 84.9M→7.1M，合计 110M→12M；代价是逐层特化被牺牲' }).svg();
}

/* ============================================================
 * 3.2 §6（afterHeading）— ELECTRA RTD
 * ============================================================ */
function electraRtd() {
  const UID = 'ele';
  const body = [gradDefs(UID, [['g', '#eef1f4', '#e2e7ec'], ['d', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd']])];
  const nodes = [];
  body.push(cap(36, 26, 'ELECTRA：小 generator 按 MLM 供负例，全尺寸 discriminator 逐位置判「是否被替换」——监督铺满全序列', { size: 11, color: 'var(--ink-soft)' }));

  const G = node({ id: 'G', x: 36, y: 56, w: 170, h: 56, role: 'proj', title: 'generator G（小）', sub: 'MLM 15% 腐蚀 · 宽 256', mono: true, titleSize: 11.5, subSize: 8.5 });
  const samp = node({ id: 'samp', x: 250, y: 56, w: 150, h: 56, role: 'op', title: '采样替换 token', sub: 'x^c_t ~ q_G(·|x̃)', mono: true, titleSize: 11, subSize: 8.5 });
  const D = node({ id: 'D', x: 444, y: 56, w: 240, h: 56, role: 'attn', title: 'discriminator D（全尺寸 encoder）', sub: '逐位置二分类 · 宽 768', mono: true, titleSize: 10.5, subSize: 8.5 });
  nodes.push(G, samp, D); body.push(G.svg, samp.svg, D.svg);
  body.push(edge(G, samp, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'g' }));
  body.push(arrowHead(samp.left[0], samp.left[1], 1, 0));
  body.push(edge(samp, D, { nodes, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(arrowHead(D.left[0], D.left[1], 1, 0));

  // 梯度隔断
  body.push(`<path class="dia-edge dash" style="stroke: var(--seal)" d="M 325 112 V 138"/>`);
  body.push(`<line x1="312" y1="125" x2="338" y2="125" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(cap(348, 129, '采样不可微 → L_D 梯度到不了 G（非对抗，各训各的）', { size: 9, color: 'var(--seal-deep)' }));

  // 密度对比
  body.push(cap(36, 166, '监督密度：L_D 支撑全部 T 个位置，L_MLM 只有 0.15T —— 同等吞吐下直接受训位置多 6.7×', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 191, 'MLM 15%', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="180" width="${0.15 * 400}" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(150, 215, 'RTD 100%', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="204" width="400" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(568, 216, '条长 ∝ 受训位置占比', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'card', 36, 236, 648, 62, '#c6c0af'));
  body.push(cap(52, 258, '总 loss = L_G + λ·L_D，论文取 λ = 50；最终拿去用的是 D，G 只是供负例的脚手架', { size: 10, color: 'var(--ink)' }));
  body.push(cap(52, 278, '负例难度自适应：G 会进步 → 负例越来越微妙 → D 的决策边界被迫贴近真实分布的细结构', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 292, 'G 刻意做小：太准会让 y 几乎全 0、D 没信号；太弱则负例过易学不到细表示', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 310, 648, '单点二分类监督（约 1 bit）远弱于 V 类分类，但密度 6.7× 把总量扳回——同算力对照一致高于同规模 MLM 系'));

  return scene(720, 352, body, { label: 'ELECTRA 两级结构：G 采样供负例、D 逐位置判别，采样隔断梯度非对抗；RTD 监督密度 100% 对 MLM 15%，λ=50' }).svg();
}

/* ============================================================
 * 3.2 §8（afterHeading）— enc-dec 参数与 token 效率
 * ============================================================ */
function encDecBudget() {
  const UID = 'edb';
  const body = [gradDefs(UID, [['enc', '#eef1f4', '#e2e7ec'], ['dec', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, '同宽度同深度对照：enc-dec 总层参数 336d²，对齐同参数的 decoder-only 为 28 层', { size: 11.5, color: 'var(--ink-soft)' }));

  // 参数构成
  body.push(gradCard(UID, 'enc', 36, 44, 200, 64, '#aebcd2'));
  body.push(cap(52, 66, 'encoder 12 层', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 88, '12 × 12d² = 144d²', { mono: true, size: 10.5 }));
  body.push(gradCard(UID, 'dec', 252, 44, 200, 64, '#cf9d92'));
  body.push(cap(268, 66, 'decoder 12 层', { size: 11, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(268, 88, '12 × 16d² = 192d²', { mono: true, size: 10.5 }));
  body.push(gradCard(UID, 'card', 468, 44, 216, 64, '#c6c0af'));
  body.push(cap(484, 66, '合计 336d²', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(484, 88, '= 28 层 decoder-only', { mono: true, size: 10 }));
  body.push(cap(36, 126, 'decoder 层多一组 cross-attention：self-only 层 12d²，decoder 层 16d²', { size: 9, color: 'var(--ink-faint)' }));

  // 生成侧 FLOPs
  body.push(cap(36, 156, '生成侧：每生成一个 token 只过 decoder 栈 —— decode 参数项约为 decoder-only 的 0.57×', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(170, 181, 'decoder-only 28 层', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="170" width="${336 * 0.9}" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(180 + 336 * 0.9 + 8, 182, '2×336d²', { mono: true, size: 9 }));
  body.push(cap(170, 205, 'enc-dec decode', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="194" width="${192 * 0.9}" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(180 + 192 * 0.9 + 8, 206, '2×192d² ≈ 0.57×', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 228, '「减半」被 cross-attention 子层吃掉一块；encoder 一次性编码成本摊到整条输出，输出越长越可忽略', { size: 9, color: 'var(--ink-faint)' }));

  // 理解侧
  body.push(gradCard(UID, 'card', 36, 242, 648, 48, '#c6c0af'));
  body.push(cap(52, 262, '理解侧：causal 每位置平均暴露 S/2，双向栈每位置恒见全部 S —— 同 12 层，encoder 上下文暴露量约 2×', { size: 10, color: 'var(--ink)' }));
  body.push(cap(52, 280, '参数相同，每 token 表征的信息进量翻倍：这是「理解任务参数效率双向栈更高」的粗略估计来源', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 302, 648, '输入输出可分离 → enc-dec 两头划算；输入输出同源同链（续写/对话）→ decoder-only 共享前缀计算，分离只剩开销'));

  return scene(720, 344, body, { label: 'enc-dec 参数 336d² 对 28 层 decoder-only；decode 参数项 0.57×，理解侧暴露量 2×；可分离任务两头划算' }).svg();
}

/* ============================================================
 * 3.3 §1（afterHeading）— 任务空间：条件任务 = CLM 切片
 * ============================================================ */
function taskSlice() {
  const UID = 'tsk';
  const body = [gradDefs(UID, [['c', '#f3f1ea', '#e9e5d8'], ['y', '#c4503f', '#a83228'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, '任何条件建模任务 p(y|c) 都可写成序列续写：把 c 与 y 拼成 z = c ⊕ y，链式法则给出 CLM 联合分布的一个切片', { size: 11, color: 'var(--ink-soft)' }));

  // z = c ⊕ y 条
  body.push(`<rect x="36" y="48" width="420" height="34" rx="8" fill="url(#${UID}-c)" stroke="#c6c0af" stroke-width="1.1"/>`);
  body.push(cap(246, 70, 'c：任务规范 + 输入（instruction / 演示 / query）', { size: 10, anchor: 'middle', color: 'var(--ink)' }));
  body.push(`<rect x="476" y="48" width="208" height="34" rx="8" fill="url(#${UID}-y)"/>`);
  body.push(cap(580, 70, 'y：输出段', { size: 10.5, anchor: 'middle', color: 'var(--paper-raised)', weight: 650 }));
  body.push(cap(466, 68, '⊕', { mono: true, size: 13, anchor: 'middle' }));
  body.push(cap(36, 100, '式 (1)：p(y|c) = ∏_t p(z_{|c|+t} | z_{<|c|+t}) —— 每个因子都是 CLM 前向在对应位置的 next-token 条件分布', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 118, '对应三元组取值：x′ = z 原样、M 取 causal 下三角、ℓ 只在 y 区段为 1 —— 纯 CLM 的一个 loss mask 取值', { size: 9.5, color: 'var(--ink-faint)' }));

  // 接口对照
  body.push(cap(36, 150, '任务接口的位置不同：', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'card', 36, 160, 316, 92, '#c6c0af'));
  body.push(cap(52, 182, 'encoder + 任务头（3.2）', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 202, '接口 = 参数：每任务一个 head', { size: 9.5 }));
  body.push(cap(52, 220, '适配新任务 = 梯度回路（fine-tune，权重改变）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 238, '条件结构由 head 参数化', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'y', 368, 160, 316, 92, '#a83228'));
  body.push(cap(384, 182, 'decoder-only', { size: 11, color: 'var(--paper-raised)', weight: 650 }));
  body.push(cap(384, 202, '接口 = 数据：prompt 文本（式 1）', { size: 9.5, color: 'var(--paper-raised)' }));
  body.push(cap(384, 220, '适配新任务 = 写 prompt（零梯度，权重不变）', { size: 9.5, color: 'var(--paper-raised)' }));
  body.push(cap(384, 238, '条件结构由序列拼接', { size: 9.5, color: 'var(--paper-raised)' }));

  body.push(sealCallout(36, 266, 648, '「接口是数据而不是参数」是 ICL 存在的前提；序列化必须输入在前输出在后，模板 τ 一致让模型识别同一任务实例列'));

  return scene(720, 308, body, { label: '条件任务等于 CLM 联合分布的切片：z=c⊕y 序列化，接口是数据不是参数，encoder 头对 decoder prompt' }).svg();
}

/* ============================================================
 * 3.3 §2（afterHeading）— 增量计算经济学
 * ============================================================ */
function cacheEconomics() {
  const UID = 'cec';
  const body = [gradDefs(UID, [['naive', '#c9c4b8', '#b3ada0'], ['cache', '#c4503f', '#a83228'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'KV cache 只适配 causal：可缓存性与因果性是同一性质的两面；ICL 恰好是「长 prompt + 短输出」形状', { size: 11, color: 'var(--ink-soft)' }));

  // FLOPs 对比
  body.push(cap(36, 54, '生成 T 个 token 的 attention 项（2.4 式 5 / 式 8）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(180, 79, '朴素逐 token（无 cache）', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="190" y="68" width="430" height="16" rx="3" fill="url(#${UID}-naive)"/>`);
  body.push(cap(628, 80, '≈ ⅔LT³d', { mono: true, size: 9 }));
  body.push(cap(180, 103, 'cache decode', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="190" y="92" width="${430 / 43.7}" height="16" rx="3" fill="url(#${UID}-cache)"/>`);
  body.push(cap(208, 104, '≈ 2LT²d', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 126, 'attention 项差约 T/3 倍；满窗 T = 131072 时约 4.4×10⁴ 倍（条长为示意，非按数值比例）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 144, '双向模型追加一个 token 会改变所有位置的 stream，下游全部重算 —— cache 无物可存（3.2 完整证明）', { size: 9.5 }));

  // 成本移位
  body.push(cap(36, 176, 'ICL 是一次成本移位：任务适配的代价从训练侧搬到推理侧', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'card', 36, 186, 300, 76, '#c6c0af'));
  body.push(cap(52, 208, 'fine-tune', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 228, '一次性训练成本：额外数据、额外优化、', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 244, '产出新权重（梯度回路）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cache', 384, 186, 300, 76, '#a83228'));
  body.push(cap(400, 208, 'ICL', { size: 11, color: 'var(--paper-raised)', weight: 650 }));
  body.push(cap(400, 228, '每请求 prefill 成本：K 个演示一次付清，', { size: 9, color: 'var(--paper-raised)' }));
  body.push(cap(400, 244, '同一会话后续 query 复用同一份 cache', { size: 9, color: 'var(--paper-raised)' }));
  body.push(`<path class="dia-edge strong" d="M 336 224 H 384"/>`);
  body.push(easePulse('M 336 224 H 384', 0.3, 1.4));
  body.push(arrowHead(384, 224, 1, 0));

  body.push(sealCallout(36, 276, 648, '物理载体：参数不动时，前向中唯一可写存储 = KV cache + 当前 token 的 residual stream（随序列线性增长）'));

  return scene(720, 318, body, { label: '增量计算经济学：朴素生成 attention 项 ⅔LT³d 对 cache decode 2LT²d，差 T/3 倍；ICL 把适配成本从训练侧移到推理侧 prefill' }).svg();
}

/* ============================================================
 * 3.3 §5（afterHeading）— linear attention ≡ 一步 GD
 * ============================================================ */
function linearAttnGd() {
  const UID = 'lag';
  const body = [gradDefs(UID, [['emb', '#f7edde', '#f0e1c8'], ['proj', '#e9edf3', '#d9e1ea'], ['out', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd'], ['ok', '#ecf2ec', '#dfe9df'], ['mid', '#f7edde', '#f0e1c8'], ['weak', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 26, 'von Oswald 构造：去掉 softmax 的 linear attention 层，可以逐项实现对演示做一步梯度下降', { size: 11.5, color: 'var(--ink-soft)' }));

  // 嵌入 + 投影
  body.push(gradCard(UID, 'emb', 36, 48, 200, 60, '#cbb98d'));
  body.push(cap(52, 70, '堆叠嵌入', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(52, 90, 'z_i = (x_i; y_i)，z_q = (x_q; 0)', { mono: true, size: 9 }));
  body.push(gradCard(UID, 'proj', 268, 48, 220, 60, '#aebcd2'));
  body.push(cap(284, 70, '分块选择投影', { size: 11, color: 'var(--ink)', weight: 650 }));
  body.push(cap(284, 90, 'W_K z_i = x_i · W_Q z_q = x_q', { mono: true, size: 9 }));
  body.push(cap(284, 102, 'W_V z_i = η·y_i', { mono: true, size: 9 }));
  body.push(gradCard(UID, 'out', 520, 48, 164, 60, '#cf9d92'));
  body.push(cap(536, 70, 'query 行输出', { size: 11, color: 'var(--seal-deep)', weight: 650 }));
  body.push(cap(536, 90, 'o_q = Σ η y_i⟨x_i, x_q⟩', { mono: true, size: 8.5 }));
  body.push(`<path class="dia-edge strong" d="M 236 78 H 268"/>`); body.push(arrowHead(268, 78, 1, 0));
  body.push(easePulse('M 236 78 H 268', 0, 1.2));
  body.push(`<path class="dia-edge strong" d="M 488 78 H 520"/>`); body.push(arrowHead(520, 78, 1, 0));
  body.push(easePulse('M 488 78 H 520', 0.3, 1.2));

  // 等式链
  body.push(gradCard(UID, 'card', 36, 124, 648, 40, '#c6c0af'));
  body.push(cap(360, 149, 'o_q = η Σ_i y_i (x_iᵀ x_q) = W₁ x_q ，  W₁ = η Σ_i y_i x_iᵀ（从 W₀=0 一步 GD，式 3/4）', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink)' }));

  // 三级证据
  body.push(cap(36, 192, '三篇证据强度要分级引用，同向但不同级：', { size: 10.5, color: 'var(--ink-soft)' }));
  const ev = [
    ['von Oswald', '构造性定理', ['在假设内精确成立', '（线性核、构造初始化）'], '#a9bfa9', 'ok'],
    ['Akyürek', '统计识别', ['训练真实 transformer，', '预测与 ridge/GD 贴合'], '#cbb98d', 'mid'],
    ['Dai', '类比 + 行为实验', ['meta-optimizer 视角，', 'ICL 对 fine-tune 行为对照'], '#cf9d92', 'weak'],
  ];
  ev.forEach(([name, kind, lines, stroke, g], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, g, x, 202, 208, 76, stroke));
    body.push(cap(x + 14, 224, name, { size: 11, color: 'var(--ink)', weight: 650 }));
    body.push(cap(x + 14, 242, kind, { size: 9.5, color: i === 0 ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
    lines.forEach((ln, j) => body.push(cap(x + 14, 260 + j * 13, ln, { size: 8.5, color: 'var(--ink-faint)' })));
  });

  body.push(sealCallout(36, 292, 648, '适用边界：等价只对线性核（无 softmax）精确；权重是构造出来的，定理不保证训练必然找到它；演示任务设为线性回归', 30));

  return scene(720, 336, body, { label: 'linear attention 逐项实现一步 GD：堆叠嵌入加分块选择投影使 o_q=W₁x_q；von Oswald 构造、Akyürek 识别、Dai 类比三级证据' }).svg();
}

/* ============================================================
 * 3.3 §7（afterHeading）— 演示信息构成 ablation
 * ============================================================ */
function demoAblation() {
  const UID = 'dab';
  const body = [gradDefs(UID, [['b1', '#cbb98d', '#b3a077'], ['b2', '#cf9d92', '#b87f72'], ['b3', '#c4503f', '#a83228'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, 'Min et al. ablation：逐项破坏演示的成分，看性能掉多少——映射本身不是演示信息的大头', { size: 11.5, color: 'var(--ink-soft)' }));

  const rows = [
    ['input↔label 映射', 'random label（映射破坏，其余保留）', '小幅下降', 60, 'b1'],
    ['input 分布', '换成分布外句子（映射保持）', '明显下降', 150, 'b2'],
    ['模板格式 / 演示整体', '格式破坏或演示移除', '下降最多', 240, 'b3'],
  ];
  rows.forEach(([comp, op, impact, w, g], i) => {
    const y = 52 + i * 60;
    body.push(cap(36, y + 14, comp, { size: 10.5, color: 'var(--ink)', weight: 650 }));
    body.push(cap(36, y + 32, op, { size: 9, color: 'var(--ink-faint)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="280" y="${y + 4}" width="${w}" height="20" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(280 + w + 10, y + 19, impact, { size: 10, color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: i === 2 ? 650 : undefined }));
  });
  body.push(cap(280, 244, '条长 = 性能下降幅度示意（非数值比例）；12 个模型、分类与多选任务族', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'card', 36, 258, 648, 56, '#c6c0af'));
  body.push(cap(52, 280, '含义：演示主要贡献 label 空间 + input 分布 + 格式 —— 帮模型从预训练的混合任务分布中识别当前任务', { size: 10, color: 'var(--ink)' }));
  body.push(cap(52, 298, '（task recognition），而不是把一条新映射学进前向', { size: 10, color: 'var(--ink)' }));

  body.push(sealCallout(36, 326, 648, '适用域：映射已被预训练覆盖的任务族。映射本身是新的时候（合成映射），random label 破坏致命，(a) 的 GD 侧刻画接管'));

  return scene(720, 368, body, { label: 'Min et al. 演示成分 ablation：破坏映射小幅下降、破坏 input 分布明显下降、破坏格式下降最多；演示主要贡献任务识别而非新映射' }).svg();
}

/* ============================================================
 * 3.3 §8（afterHeading）— 训练相变与 Pythia 底座
 * ============================================================ */
function phaseTransition() {
  const UID = 'pt';
  const body = [gradDefs(UID, [['win', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 26, '训练相变：few-shot ICL 分数的提升集中在一个窄窗口，且与 induction score 起跳窗口重合（Olsson et al.）', { size: 11, color: 'var(--ink-soft)' }));

  // 坐标轴
  const x0 = 70, y0 = 210, x1 = 470, yTop = 56;
  body.push(`<line class="dia-edge strong" x1="${x0}" y1="${y0}" x2="${x1}" y2="${y0}"/>`);
  body.push(`<line class="dia-edge strong" x1="${x0}" y1="${y0}" x2="${x0}" y2="${yTop}"/>`);
  body.push(arrowHead(x0, yTop, 0, -1));
  body.push(arrowHead(x1, y0, 1, 0));
  body.push(cap(x0 - 8, yTop + 4, '分数', { size: 9, anchor: 'end' }));
  body.push(cap(x1, y0 + 16, '训练步数（已见 token）', { size: 9, anchor: 'end' }));

  // 相变窗口
  const wx1 = 250, wx2 = 310;
  body.push(`<rect x="${wx1}" y="${yTop}" width="${wx2 - wx1}" height="${y0 - yTop}" fill="url(#${UID}-win)" opacity="0.6"/>`);
  body.push(cap((wx1 + wx2) / 2, yTop - 6, '窄窗口', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // few-shot 分数曲线（S 形跳变）
  const score = 'M 70 196 C 160 194, 220 190, 250 176 C 270 150, 290 96, 310 84 C 360 76, 420 72, 470 70';
  body.push(`<path class="dia-edge strong" style="stroke: var(--seal)" d="${score}"/>`);
  body.push(easePulse(score, 0.2, 2.6));
  // induction score 曲线（同步起跳，略低）
  const ind = 'M 70 202 C 160 200, 220 198, 250 188 C 272 168, 292 120, 310 108 C 360 100, 420 96, 470 94';
  body.push(`<path class="dia-edge dash" d="${ind}"/>`);
  body.push(easePulse(ind, 0.5, 2.6));
  body.push(cap(478, 70, 'few-shot 分数', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(478, 96, 'induction score', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(70, 232, '窗口位置在不同规模模型间按已见 token 数刻度大致对齐', { size: 9, color: 'var(--ink-faint)' }));

  // Pythia 底座
  body.push(gradCard(UID, 'card', 36, 248, 648, 52, '#c6c0af'));
  body.push(cap(52, 270, '公共底座 Pythia：16 个模型（70M–12B）× 每模型 154 个公开 checkpoints，数据与顺序完全一致', { size: 10, color: 'var(--ink)' }));
  body.push(cap(52, 288, '154 个训练过程采样点，正是分辨「平滑提升」与「相变跳变」所需的密度', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 312, 648, '两个方向判别标准不同：规模维度涌现多是 metric artifact（1.3 §7）；训练步数相变有 induction score 同步起跳作机制旁证，证据更强'));

  return scene(720, 354, body, { label: '训练相变：few-shot 分数与 induction score 在窄窗口同步起跳，Pythia 16 模型 154 checkpoints 提供训练过程采样密度' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  // ---- 既有 7 张场景替换（replacesBlock 序号不动）----
  { slug: '03-objectives-and-variants/01-objectives-and-masks', replacesBlock: 0, title: '五种 objective：同序列 (x′, ℓ, M) 对照', svg: fiveObjectives },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', replacesBlock: 1, title: 'GLM：span 塌缩与二维位置 (p⁽¹⁾, p⁽²⁾)', svg: glm2dLayout },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', replacesBlock: 2, title: 'T5 span corruption：sentinel 替换', svg: t5Sentinel },
  { slug: '03-objectives-and-variants/02-encoder-architectures', replacesBlock: 0, title: 'enc-dec 数据流：cross K/V 一次计算、全程复用', svg: encDecFlow },
  { slug: '03-objectives-and-variants/02-encoder-architectures', replacesBlock: 1, title: 'ModernBERT-base 层栈：local/global 交替', svg: modernBertStack },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', replacesBlock: 0, title: 's_K 布局：prefill 一次付清', svg: iclLayout },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', replacesBlock: 1, title: 'induction head：prefix match + copy 布局', svg: inductionLayout },
  // ---- 3.1 主要节补图 ----
  { slug: '03-objectives-and-variants/01-objectives-and-masks', afterHeading: /^## 3\. MLM/, title: 'MLM 出题：15% 选中 + 80/10/10 三支', svg: mlmBranches },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', afterHeading: /^### 5\.2 /, title: 'T5 span 长度：定总量切分 → 几何分布', svg: spanComposition },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', afterHeading: /^## 6\. UL2/, title: 'UL2：三个去噪器族 + 模式切换符', svg: ul2Modes },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', afterHeading: /^## 7\. /, title: '可生成判定：条件集被已生成 ∪ 已知盖住', svg: generabilityCheck },
  { slug: '03-objectives-and-variants/01-objectives-and-masks', afterHeading: /^## 8\. /, title: 'PPL 跨 objective 不可比：三个障碍', svg: pplBarriers },
  // ---- 3.2 主要节补图 ----
  { slug: '03-objectives-and-variants/02-encoder-architectures', afterHeading: /^## 2\. /, title: 'M≡0 不可自回归生成：四路证明', svg: noGenProof },
  { slug: '03-objectives-and-variants/02-encoder-architectures', afterHeading: /^## 4\. /, title: 'NSP 失败机制：主题吸干连贯性', svg: nspConfusion },
  { slug: '03-objectives-and-variants/02-encoder-architectures', afterHeading: /^## 5\. /, title: 'ALBERT 两个杠杆：分解 + 共享', svg: albertLevers },
  { slug: '03-objectives-and-variants/02-encoder-architectures', afterHeading: /^## 6\. /, title: 'ELECTRA：监督铺满全序列', svg: electraRtd },
  { slug: '03-objectives-and-variants/02-encoder-architectures', afterHeading: /^## 8\. /, title: 'enc-dec 参数与 token 效率', svg: encDecBudget },
  // ---- 3.3 主要节补图 ----
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', afterHeading: /^## 1\. /, title: '任务空间：条件任务 = CLM 切片', svg: taskSlice },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', afterHeading: /^## 2\. /, title: '增量计算经济学：cache 只适配 causal', svg: cacheEconomics },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', afterHeading: /^## 5\. /, title: 'linear attention ≡ 一步梯度下降', svg: linearAttnGd },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', afterHeading: /^## 7\. /, title: '演示的信息构成：映射不是大头', svg: demoAblation },
  { slug: '03-objectives-and-variants/03-decoder-only-and-icl', afterHeading: /^## 8\. /, title: '训练相变与 Pythia 底座', svg: phaseTransition },
];