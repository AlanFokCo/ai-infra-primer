// Part 9（09-video-generation）场景图：替换各章 ASCII 块 + 为无图主要节补签名图
// 规范见 STYLE.md / QUALITY.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs。
// 脉冲渐变统一引用页面级 PULSE_GRAD_ID（Chapter.astro 注入），不自建 per-scene id。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 CSS 收静态终态。
// 内容（数字/shape/机制）全部来自章节原文；标签讲人话。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径
const easePulse = (d, delay, dur = 1.8, r = 4) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy, color = 'rgb(24 27 32 / 0.45)') => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="${color}"/>`;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};

// 暖→冷 ramp + 朱砂强调代价/陷阱
const RAMPS = [
  ['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'],
  ['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'],
  ['seal', '#f8ebe6', '#f1d8cf'], ['hot', '#c4503f', '#a83228'],
  ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd'],
];
const STROKE = { warm: '#cbb98d', mid: '#c6c0af', cool: '#aebcd2', cool2: '#9fb0c6', seal: '#cf9d92', hot: '#a83228', ok: '#a9bfa9', panel: '#cbb98d' };
const stdDefs = (UID) => gradDefs(UID, RAMPS);
const card = (UID, role, x, y, w, h, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${role})" stroke="${STROKE[role]}" stroke-width="1.1"/></g>`;

// 卡内三/四层字级：标题 / 副标 / 注记
const cTitle = (x, y, t, size = 12.5, anchor = 'start', mono = false, color) =>
  `<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}"${color ? ` style="fill:${color}" fill="${color}"` : ''}>${esc(t)}</text>`;
const cSub = (x, y, t, size = 9.5, anchor = 'start', mono = true, color) =>
  `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}"${color ? ` style="fill:${color}" fill="${color}"` : ''}>${esc(t)}</text>`;

// 设计化 callout（取代密集 monospace dump）
const callout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, color: 'var(--seal-deep)' });

// 左名 / 右指标双栏扫读行
const row2 = (x, y, w, left, right, { size = 10, rsize = 9.5, hot = false } = {}) =>
  cap(x, y, left, { size, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }) +
  cap(x + w, y, right, { mono: true, size: rsize, anchor: 'end', color: hot ? 'var(--seal-deep)' : 'var(--ink)' });

// 生长条（sig-bar）+ 端点值
const growBar = (x, y, w, h, fill, i, { rx = 3 } = {}) =>
  `<rect class="sig-bar" style="--i:${i.toFixed(2)}" x="${x}" y="${y}" width="${Math.max(2, w)}" height="${h}" rx="${rx}" fill="${fill}"/>`;

const head = (t) => cap(36, 28, t, { size: 12.5, color: 'var(--ink-soft)' });

/* ============================================================
 * 9.1 §2（block 0）— Video VAE 全链：像素 ⇄ latent
 * ============================================================ */
function videoVaeChain() {
  const UID = 'p9a';
  const body = [stdDefs(UID)];
  body.push(head('Video VAE 全链：像素进、latent 出，时间维只向过去看'));

  // 编码路径（上排）
  body.push(card(UID, 'warm', 36, 56, 140, 64));
  body.push(cTitle(52, 78, '原始视频 V', 12.5));
  body.push(cSub(52, 96, '121×720×1280×3', 9.5));
  body.push(cSub(52, 112, 'bf16 ≈ 669 MB', 9));
  body.push(cap(106, 134, 'Wan 式「1+120 帧」（§2.3）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(card(UID, 'cool', 206, 56, 200, 64));
  body.push(cTitle(222, 78, 'Encoder：3D 因果卷积', 12));
  body.push(cSub(222, 96, '空间 ÷8 × ÷8 · 时间 τ=4 合 1', 9, 'start', false));
  body.push(cSub(222, 112, '通道 3 → 16 · RMSNorm', 9));

  body.push(card(UID, 'mid', 436, 56, 110, 64));
  body.push(cTitle(491, 82, 'μ, σ', 13, 'middle', true));
  body.push(cSub(491, 100, '对角高斯后验', 9, 'middle', false));

  // latent（主角）与去噪 / 重建（下排）
  body.push(card(UID, 'hot', 436, 168, 140, 64));
  body.push(cTitle(452, 190, 'z：31×90×160×16', 11, 'start', true, 'var(--paper-raised)'));
  body.push(cSub(452, 208, 'bf16 ≈ 14.3 MB', 9.5, 'start', true, 'var(--paper-raised)'));
  body.push(cSub(452, 224, '扩散只在这个空间里工作', 8.5, 'start', false, 'var(--paper-raised)'));

  body.push(card(UID, 'seal', 606, 168, 78, 64));
  body.push(cTitle(645, 192, 'DiT 去噪', 11, 'middle'));
  body.push(cSub(645, 210, '（9.2）', 9, 'middle'));

  body.push(card(UID, 'cool', 206, 168, 200, 64));
  body.push(cTitle(222, 190, 'Decoder：镜像上采样', 12));
  body.push(cSub(222, 208, '同样只向过去看', 9, 'start', false));
  body.push(cSub(222, 224, '逐块解成像素、流式吐出', 8.5, 'start', false));

  body.push(card(UID, 'warm', 36, 168, 140, 64));
  body.push(cTitle(52, 190, '重建 V̂', 12.5));
  body.push(cSub(52, 208, 'T×H×W×3', 9.5));

  const e = (a, b, delay, eid) => body.push(edge(a, b, { pulse: true, dur: 1.9, delay, uid: UID, eid }));
  e([176, 88], [206, 88], 0, 0);
  e([406, 88], [436, 88], 0.25, 1);
  body.push(edge([491, 120], [491, 168], { portFrom: [491, 120], portTo: [491, 168], pulse: true, dur: 1.6, delay: 0.5, uid: UID, eid: 2 }));
  body.push(arrowHead(491, 168, 0, 1));
  body.push(cap(426, 150, '采样 z = μ + σ⊙ε，再乘 scaling factor s', { size: 9.5, anchor: 'end' }));
  e([436, 200], [406, 200], 0.8, 3);
  e([206, 200], [176, 200], 1.05, 4);
  e([576, 200], [606, 200], 1.3, 5);
  [406, 176, 606].forEach((x) => body.push(arrowHead(x, 200, x === 606 ? 1 : -1, 0)));

  body.push(cap(36, 258, '数值体积 3.32×10⁸ → 7.14×10⁶：缩 46.5×（按 120 帧计；极限 48×，差额是首帧 +1）', { mono: true, size: 10.5, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'panel', 36, 272, 648, 62, 8));
  body.push(row2(52, 294, 616, 'attention 看的是 token 数 N = t·h·w', '按 τs² 缩（式 3）'));
  body.push(row2(52, 318, 616, '存储与带宽看的是数值体积', '按 3τs²/c 缩（式 4）'));
  body.push(cap(36, 356, 'c 是两者之间的兑换率：同样的压缩比下，通道更宽就能换更少的 token（§4 的 WFVAE 行）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 372, body, { label: 'Video VAE 全链：原始视频经 3D 因果卷积 encoder 得 μ 与 σ，采样并乘 scaling factor 得 latent，DiT 在 latent 空间去噪，decoder 镜像重建；数值体积缩 46.5 倍，token 数与数值体积按不同因子缩' }).svg();
}

/* ============================================================
 * 9.1 §2.1（block 1）— k_t = 3：对称 vs 因果 padding
 * ============================================================ */
function causalPadding() {
  const UID = 'p9b';
  const body = [stdDefs(UID)];
  body.push(head('时间核长 k_t = 3：补零方式决定输出能不能看到未来帧'));

  const chip = (x, y, w, label, pad = false) =>
    `<rect x="${x}" y="${y}" width="${w}" height="30" rx="6" fill="${pad ? 'var(--paper-sunk)' : 'var(--paper-raised)'}" stroke="${pad ? 'var(--rule)' : '#c6c0af'}" stroke-width="1.1"${pad ? ' stroke-dasharray="3 3"' : ''}/>` +
    `<text class="dia-mono" x="${x + w / 2}" y="${y + 19}" font-size="10.5" text-anchor="middle" fill="${pad ? 'var(--ink-faint)' : 'var(--ink)'}">${label}</text>`;
  const outCard = (x, y, label) => {
    body.push(card(UID, 'mid', x, y, 60, 30, 7));
    body.push(cTitle(x + 30, y + 20, label, 11, 'middle', true));
  };
  const thin = (d) => `<path class="dia-edge" d="${d}"/>`;
  const leak = (d) => `<path d="${d}" fill="none" stroke="var(--seal)" stroke-width="1.4" stroke-dasharray="4 3"/>`;

  /* 左：对称 padding（会读到未来） */
  body.push(card(UID, 'seal', 36, 48, 316, 200, 12));
  body.push(cTitle(52, 72, '对称 padding：两端都补', 11.5, 'start', false, 'var(--seal-deep)'));
  const sx = [52, 93, 134, 175, 216, 257, 298];
  body.push(chip(sx[0], 92, 36, '·', true));
  for (let i = 0; i < 5; i++) body.push(chip(sx[i + 1], 92, 36, `x${i}`));
  body.push(chip(sx[6], 92, 36, '·', true));
  outCard(81, 170, 'y[0]');
  outCard(163, 170, 'y[2]');
  body.push(thin('M 70 122 C 70 146, 111 150, 111 170'));
  body.push(thin('M 111 122 C 111 144, 111 152, 111 170'));
  body.push(leak('M 152 122 C 152 146, 111 150, 111 170'));
  body.push(easePulse('M 152 122 C 152 146, 111 150, 111 170', 0.2, 2.0, 3.2));
  body.push(thin('M 152 122 C 152 146, 193 150, 193 170'));
  body.push(thin('M 193 122 C 193 144, 193 152, 193 170'));
  body.push(leak('M 234 122 C 234 146, 193 150, 193 170'));
  body.push(easePulse('M 234 122 C 234 146, 193 150, 193 170', 0.6, 2.0, 3.2));
  body.push(cap(111, 220, '首帧读 x1（未来）✗', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(234, 220, 'y[2] 读 x3（未来）✗', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  /* 右：因果 padding（只向过去看） */
  body.push(card(UID, 'ok', 368, 48, 316, 200, 12));
  body.push(cTitle(384, 72, '因果 padding：只在左端补 2 帧', 11.5));
  const cx = [384, 425, 466, 507, 548, 589, 630];
  body.push(chip(cx[0], 92, 36, '·', true), chip(cx[1], 92, 36, '·', true));
  for (let i = 0; i < 5; i++) body.push(chip(cx[i + 2], 92, 36, `x${i}`));
  outCard(413, 170, 'y[0]');
  outCard(495, 170, 'y[2]');
  body.push(thin('M 402 122 C 402 146, 443 150, 443 170'));
  body.push(thin('M 443 122 C 443 144, 443 152, 443 170'));
  body.push(thin('M 484 122 C 484 144, 443 152, 443 170'));
  body.push(easePulse('M 484 122 C 484 144, 443 152, 443 170', 0, 2.0, 3.2));
  body.push(thin('M 484 122 C 484 148, 525 150, 525 170'));
  body.push(thin('M 525 122 C 525 144, 525 152, 525 170'));
  body.push(thin('M 566 122 C 566 144, 525 152, 525 170'));
  body.push(easePulse('M 525 122 C 525 144, 525 152, 525 170', 0.4, 2.0, 3.2));
  body.push(cap(443, 220, '首帧只含自己 ✓', { size: 9.5, anchor: 'middle' }));
  body.push(cap(566, 220, '只看过去与现在 ✓', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 274, '因果性只加在时间轴：空间维仍对称补零 —— DiT 对同帧空间双向可见，没有泄漏问题', { size: 10 }));
  body.push(cap(36, 292, 'y[0] 只含 x0 ⇒ 一张图像与它作为视频首帧得到同一个 latent，图视频混训才成立（§2.2）', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 308, body, { label: 'k_t=3 时间卷积两种补零：对称 padding 下 y[0] 读到 x1、y[2] 读到 x3 都是未来帧；因果 padding 左补两帧后 y[0] 只含 x0、y[2] 只读 x0 x1 x2' }).svg();
}

/* ============================================================
 * 9.1 §3（afterHeading）— 通用档三家 + 时长成本曲线
 * ============================================================ */
function vaeDurationCost() {
  const UID = 'p9c';
  const body = [stdDefs(UID)];
  body.push(head('同一段视频时长翻倍，attention 代价翻四倍（720p，(4, 8, 8) 档）'));

  const chips = [
    [36, 200, 'CogVideoX-2B/5B', '(4,8,8) · c=16 · s=0.7'],
    [252, 200, 'HunyuanVideo-13B', '(4,8,8) · c=16 · s=0.476986'],
    [468, 216, 'Wan2.1（1.3B/14B）', '(4,8,8) · c=16 · 论文 §4.1.1'],
  ];
  chips.forEach(([x, w, t, s], i) => {
    body.push(card(UID, 'warm', x, 52, w, 46, 8));
    body.push(cTitle(x + 14, 72, t, 11));
    body.push(cSub(x + 14, 88, s, 8.5));
  });
  body.push(cap(36, 116, '三家论文与 config 互证的通用档：数值压缩 R = 3τs²/c = 48×', { size: 9.5, color: 'var(--ink-faint)' }));

  // 左：N 线性；右：N² 二次（条长按数值等比）
  body.push(card(UID, 'panel', 36, 130, 316, 140, 10));
  body.push(cTitle(52, 152, 'token 数 N：随时长线性', 11));
  body.push(card(UID, 'panel', 368, 130, 316, 140, 10));
  body.push(cTitle(384, 152, 'attention 二次项 N²：随时长平方', 11));

  const rows = [[49, 187200, 3.50e10, '3.50×10¹⁰'], [81, 302400, 9.14e10, '9.14×10¹⁰'], [120, 446400, 1.99e11, '1.99×10¹¹'], [240, 878400, 7.72e11, '7.72×10¹¹']];
  rows.forEach(([T, N, N2, lab], i) => {
    const y = 176 + i * 24;
    body.push(cap(52, y + 4, `${T} 帧`, { mono: true, size: 9.5 }));
    body.push(growBar(104, y - 7, N * 1.935e-4, 12, '#cbb98d', i * 0.15));
    body.push(cap(336, y + 4, N.toLocaleString('en-US'), { mono: true, size: 9, anchor: 'end' }));
    body.push(cap(384, y + 4, `${T} 帧`, { mono: true, size: 9.5 }));
    body.push(growBar(436, y - 7, N2 * 2.202e-10, 12, i === 3 ? 'var(--seal)' : '#cf9d92', i * 0.15));
    body.push(cap(668, y + 4, lab, { mono: true, size: 9, anchor: 'end', color: i === 3 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 262, 't = 1 + (T−1)/4；每 latent 帧 90×160 = 14,400 token', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 262, '条长按 N² 等比：末行是首行的 22 倍', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 284, 648, '时长翻倍 ⇒ N 翻倍 ⇒ N² 翻四倍：这是长视频贵的代数根源，也是 9.2 拓扑取舍与 9.3 分块路线的出发点'));
  body.push(cap(36, 326, '首帧之后每 4 帧加 14,400 token；scaling factor 换 VAE 时须重测，否则 log-SNR 轴整体平移（7.6 §2）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 342, body, { label: '三家通用档 (4,8,8) c=16 互证；49/81/120/240 帧的 token 数线性增长 187200 到 878400，attention 二次项按平方增长 3.50e10 到 7.72e11 共 22 倍' }).svg();
}

/* ============================================================
 * 9.1 §5（afterHeading）— CogVideoX 六档消融：撞墙的是 τs²
 * ============================================================ */
function compressionWall() {
  const UID = 'p9d';
  const body = [stdDefs(UID)];
  body.push(head('CogVideoX 六档消融：撞墙的是 token 密度 τs²，不是数值压缩 R'));

  body.push(cap(200, 62, '数值压缩 R（式 4）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(400, 62, 'token 密度 τs²（决定 N 与每位点信息量）', { size: 9.5, color: 'var(--ink-faint)' }));

  const rows = [
    ['Baseline (1,8,8,4)', 48, 64, ''],
    ['A (4,8,8,8)', 96, 256, ''],
    ['B (4,8,8,16)', 48, 256, '预训练采用'],
    ['C (4,8,8,32)', 24, 256, ''],
    ['D (8,8,8,32)', 48, 512, ''],
    ['E (8,16,16,128)', 48, 2048, '收敛崩'],
  ];
  rows.forEach(([name, R, dens, tag], i) => {
    const y = 84 + i * 34;
    const hot = i === 5, ok = i === 2;
    body.push(cap(36, y, name, { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : undefined }));
    if (tag) body.push(cap(36, y + 13, tag, { size: 8.5, color: hot ? 'var(--seal)' : 'var(--ink-faint)' }));
    body.push(growBar(200, y - 11, R * 1.25, 14, ok ? '#a9bfa9' : '#c9c4b8', i * 0.12));
    body.push(cap(330, y, `${R}×`, { mono: true, size: 9 }));
    body.push(growBar(400, y - 11, dens * 0.12, 14, hot ? 'var(--seal)' : ok ? '#a9bfa9' : '#cf9d92', i * 0.12));
    body.push(cap(684, y, `${dens}`, { mono: true, size: 9, anchor: 'end', color: hot ? 'var(--seal-deep)' : undefined }));
  });

  body.push(callout(36, 288, 648, 'E 档把通道加到 128、R 压回 48×，仍救不回 τs² = 2048（B 档的 8 倍）——「convergence extremely difficult」'));
  body.push(cap(36, 330, '两条机制：重建误差封顶生成质量（VAE 侧，运动区域发虚）；每位点信息量上升让 DiT 回归变难（loss 停在高位平台）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 346, body, { label: 'CogVideoX 六档 VAE 消融：数值压缩 R 停在 24 到 96 区间，token 密度从 64 推到 2048；E 档 128 通道把 R 压回 48 倍仍收敛崩塌，预训练采用 B 档' }).svg();
}

/* ============================================================
 * 9.1 §6（afterHeading）— 720p 全链路实例
 * ============================================================ */
function memoryLedger() {
  const UID = 'p9e';
  const body = [stdDefs(UID)];
  body.push(head('720p × 5s × 24fps 全链路：存储缩 46×，算力仍在 PFLOPs 级'));

  const cards = [
    ['warm', '原始视频', '3.32×10⁸ 个数值', '332 MB（uint8）', '664 MB（bf16）'],
    ['warm', 'latent', '31×90×160×16', '7.14×10⁶ 个数值', '14.3 MB（bf16）'],
    ['mid', 'token 序列', 'N = 446,400', 't=31 · 90×160', 'patchify 等效边长 1'],
    ['hot', 'attention 单层', 'N² ≈ 1.99×10¹¹', '≈ 399 GB（bf16）', '4.1 PFLOPs（d=5120）'],
  ];
  cards.forEach(([role, t, a, b, c], i) => {
    const x = 36 + i * 166;
    body.push(card(UID, role, x, 56, 150, 88));
    const fg = role === 'hot' ? 'var(--paper-raised)' : undefined;
    body.push(cTitle(x + 14, 78, t, 12, 'start', false, fg));
    body.push(cSub(x + 14, 98, a, 9.5, 'start', true, fg));
    body.push(cSub(x + 14, 116, b, 9, 'start', true, fg));
    body.push(cSub(x + 14, 132, c, 8.5, 'start', role !== 'mid', fg));
    if (i < 3) {
      body.push(edge([x + 150, 100], [x + 166, 100], { pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: i }));
      body.push(arrowHead(x + 166, 100, 1, 0));
    }
  });

  body.push(card(UID, 'panel', 36, 168, 648, 72, 8));
  body.push(cTitle(52, 190, '两个对照（同一负载）', 10.5));
  body.push(row2(52, 212, 616, 'τ = 1 逐帧 2D VAE：N = 1,728,000', 'N² bf16 ≈ 5.97 TB（时间 4× 砍约 15×）', { rsize: 9 }));
  body.push(row2(52, 232, 616, 'Wan2.2 档 (4,16,16,48)：N = 111,600', 'N² ≈ 24.9 GB；配 d=3072 单层 ≈ 0.15 PFLOPs', { rsize: 9 }));

  body.push(callout(36, 256, 648, '末行对 Wan2.1-14B 的比值 ≈ 27× = VAE 贡献 16×（N² 缩 4²）× 主干宽度贡献 1.7×（5120/3072）'));
  body.push(cap(36, 300, '灵敏度：时长方向 N 线性、attention 二次；分辨率方向 N 二次、attention 四次 —— 1080p 约是 720p 的 5 倍', { size: 9.5 }));
  body.push(cap(36, 318, '压缩比核验 3.32×10⁸ / 7.14×10⁶ ≈ 46.5（极限 48×，差额是首帧 +1）；得分矩阵由 online softmax 分块，不实体化（4.1）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 334, body, { label: '720p 5 秒 24fps 全链路四级：原始视频 3.32e8 值 664MB、latent 7.14e6 值 14.3MB、token 446400、attention 单层 N² 1.99e11 约 399GB 与 4.1 PFLOPs；对照逐帧 2D VAE 5.97TB 与 Wan2.2 档 24.9GB' }).svg();
}

/* ============================================================
 * 9.2 §1（block 0）— spacetime patchify
 * ============================================================ */
function spacetimePatchify() {
  const UID = 'p9f';
  const body = [stdDefs(UID)];
  body.push(head('latent 网格 → token 序列：patchify 只做翻译，几乎不算力'));

  body.push(card(UID, 'warm', 36, 64, 146, 64));
  body.push(cTitle(52, 86, 'z [t×h×w×c]', 11.5, 'start', true));
  body.push(cSub(52, 104, '21×90×160×16', 9.5));
  body.push(cap(109, 146, 'Wan-VAE · 81 帧 720p', { size: 9, anchor: 'middle' }));

  body.push(card(UID, 'cool', 212, 64, 130, 64));
  body.push(cTitle(277, 86, '3D patchify', 12, 'middle'));
  body.push(cSub(277, 104, 'p_t × p × p', 9.5, 'middle'));
  body.push(cap(277, 146, '等效 p=1；CogVideoX p=2 → N÷4', { size: 8.5, anchor: 'middle' }));

  body.push(card(UID, 'mid', 372, 64, 130, 64));
  body.push(cTitle(437, 86, 'X [N×d]', 12, 'middle', true));
  body.push(cSub(437, 104, 'N = t·h·w', 9.5, 'middle'));

  body.push(card(UID, 'seal', 532, 64, 152, 64));
  body.push(cTitle(608, 86, 'L × DiT block', 12, 'middle'));
  body.push(cSub(608, 104, '§3–§6 的四种形态', 9, 'middle', false));
  body.push(cap(592, 150, '⊕ 3D RoPE 只旋转 q/k（§8）', { size: 8.5, anchor: 'end' }));

  body.push(edge([182, 96], [212, 96], { pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0 }));
  body.push(edge([342, 96], [372, 96], { pulse: true, dur: 1.5, delay: 0.3, uid: UID, eid: 1 }));
  body.push(edge([502, 96], [532, 96], { pulse: true, dur: 1.5, delay: 0.6, uid: UID, eid: 2 }));
  [212, 372, 532].forEach((x) => body.push(arrowHead(x, 96, 1, 0)));

  body.push(card(UID, 'panel', 36, 176, 460, 62, 8));
  body.push(row2(52, 198, 428, 'patchify 投影（每 patch 线性映射到 d）', '≈ 0.05 TFLOPs'));
  body.push(row2(52, 222, 428, '单层 attention（§2.5）', 'PFLOPs 级 —— 差四个数量级', { hot: true }));

  body.push(card(UID, 'cool', 532, 176, 152, 62));
  body.push(cTitle(608, 198, '逐 token 线性 → v_θ', 10.5, 'middle'));
  body.push(cSub(608, 216, 'FM 目标（7.5 式 22）', 8.5, 'middle', false));
  body.push(edge([608, 128], [608, 176], { pulse: true, dur: 1.5, delay: 0.9, uid: UID, eid: 3 }));
  body.push(arrowHead(608, 176, 0, 1));
  body.push(cap(608, 256, '→ unpatchify 回 [t×h×w×c]', { mono: true, size: 9, anchor: 'middle' }));

  body.push(callout(36, 274, 648, 'N = 302,400 ⇒ N² ≈ 9.1×10¹⁰ 项：图像 DiT（DC-AE f32）的 N 才 1,024，视频抬高近 300 倍、二次项近 10⁵ 倍'));

  return scene(720, 316, body, { label: 'latent 网格经 3D patchify 成 token 序列 X，过 L 层 DiT block，逐 token 线性层回归速度场再 unpatchify；patchify 约 0.05 TFLOPs 而单层 attention 是 PFLOPs 级' }).svg();
}

/* ============================================================
 * 9.2 §2.5（afterHeading）— 单层构成 → 单步 → 整段
 * ============================================================ */
function wanFullBlockCost() {
  const UID = 'p9g';
  const body = [stdDefs(UID)];
  body.push(head('二次项占 91%：Wan 14B 单步 82.3 PFLOPs 是这样堆出来的'));

  // 单层构成条（按占比等比，总宽 480）
  const segs = [['self-attn 二次项', 91.1, 'var(--seal)'], ['self-attn 投影', 3.1, '#cbb98d'], ['cross-attn', 1.7, '#aebcd2'], ['FFN', 4.2, '#c9c4b8']];
  let sx = 36;
  segs.forEach(([name, pct, fill], i) => {
    const w = pct * 3.48;
    body.push(growBar(sx, 60, w, 26, fill, i * 0.15, { rx: 2 }));
    sx += w;
  });
  body.push(cap(36, 102, '单层 FLOPs 构成（条长按占比等比，合计 2.06 PFLOPs）', { size: 9, color: 'var(--ink-faint)' }));

  const legend = [['self-attn 二次项', '1,873 TFLOPs', '91.1%', 'var(--seal)'], ['self-attn 投影', '63.4 TFLOPs', '3.1%', '#cbb98d'], ['cross-attn 全部', '34.9 TFLOPs', '1.7%', '#aebcd2'], ['FFN', '85.6 TFLOPs', '4.2%', '#c9c4b8']];
  legend.forEach(([name, f, pct, fill], i) => {
    const y = 126 + i * 22;
    body.push(`<rect x="36" y="${y - 9}" width="12" height="12" rx="3" fill="${fill}"/>`);
    body.push(cap(56, y, name, { size: 10 }));
    body.push(cap(300, y, f, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(cap(360, y, pct, { mono: true, size: 9.5, anchor: 'end', color: i === 0 ? 'var(--seal-deep)' : undefined }));
  });

  // 右：往上堆的三级
  body.push(card(UID, 'panel', 400, 56, 284, 150, 10));
  body.push(cTitle(416, 78, '从单层往上堆', 11));
  const ladder = [['单层合计', '2.06 PFLOPs'], ['×40 层 = 单步去噪', '82.3 PFLOPs'], ['×50 步 = 一段 81 帧', '≈ 4.1 EFLOPs']];
  ladder.forEach(([l, r], i) => {
    const y = 92 + i * 36;
    body.push(card(UID, i === 2 ? 'hot' : 'warm', 416, y, 252, 30, 7));
    const fg = i === 2 ? 'var(--paper-raised)' : undefined;
    body.push(cSub(430, y + 19, l, 9.5, 'start', false, fg));
    body.push(cSub(654, y + 19, r, 10, 'end', true, fg));
  });

  body.push(card(UID, 'panel', 36, 224, 648, 56, 8));
  body.push(row2(52, 246, 616, '同模型换 480p × 81 帧（N = 131,040）', '二次项 351.7 TFLOPs · 占比降到 81.5%'));
  body.push(cap(52, 268, 'N 减半再多一点：二次项缩 5.3 倍、线性项只缩 2.3 倍 —— 占比是（模型档 × 分辨率档）的联合函数', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 294, 648, '参数几乎全在逐 token 线性部分（每层 351.3M ×40 = 14.05B），attention 二次项零参数 —— N 是参数与算力的杠杆比'));

  return scene(720, 336, body, { label: 'Wan 14B 单层 FLOPs 构成条：self-attn 二次项 91.1% 1873 TFLOPs、投影 3.1%、cross-attn 1.7%、FFN 4.2%，合计 2.06 PFLOPs；乘 40 层得 82.3 PFLOPs 每步，乘 50 步约 4.1 EFLOPs；480p 档占比降到 81.5%' }).svg();
}

/* ============================================================
 * 9.2 §3（afterHeading）— expert adaLN：共享 attention + 分模态调制
 * ============================================================ */
function expertAdaln() {
  const UID = 'p9h';
  const body = [stdDefs(UID)];
  body.push(head('expert adaLN：attention 共享一套，调制系数按模态各一套'));

  body.push(card(UID, 'warm', 36, 56, 150, 48, 8));
  body.push(cTitle(52, 76, '文本 token', 11.5));
  body.push(cSub(52, 92, 'M = 226（T5-XXL）', 8.5));
  body.push(card(UID, 'cool', 196, 56, 280, 48, 8));
  body.push(cTitle(212, 76, '视频 token', 11.5));
  body.push(cSub(212, 92, 'N = 17,550（13×30×45，config 实测 p=2）', 8.5));
  body.push(card(UID, 'mid', 486, 56, 198, 48, 8));
  body.push(cTitle(502, 76, '拼接成单流序列', 11.5));
  body.push(cSub(502, 92, '17,776 个 token 一起做 attention', 8.5, 'start', false));
  body.push(edge([186, 80], [196, 80], { pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 0 }));
  body.push(edge([476, 80], [486, 80], { pulse: true, dur: 1.2, delay: 0.25, uid: UID, eid: 1 }));
  body.push(cap(36, 122, '文本段按真实 token 比例不足 1.3%，图中放大示意；拼接后 full 二次项 3.88 TFLOPs/层，比不拼文本高 2.6%', { size: 9, color: 'var(--ink-faint)' }));

  body.push(card(UID, 'seal', 36, 138, 300, 68));
  body.push(cTitle(52, 162, '单组 QKV full attention', 12));
  body.push(cSub(52, 180, '文本与视频自由耦合', 9.5, 'start', false));
  body.push(cSub(52, 196, '没有 cross-attn 的「文本只读」限制', 8.5, 'start', false));

  body.push(card(UID, 'panel', 360, 138, 324, 108, 10));
  body.push(cTitle(376, 160, '调制 MLP 按模态回归系数（式 6）', 11));
  body.push(card(UID, 'cool', 376, 172, 140, 30, 7));
  body.push(cSub(446, 191, 'γ_v, β_v, α_v', 10, 'middle'));
  body.push(card(UID, 'warm', 528, 172, 140, 30, 7));
  body.push(cSub(598, 191, 'γ_t, β_t, α_t', 10, 'middle'));
  body.push(cSub(376, 222, '视频模态一套标尺', 9, 'start', false));
  body.push(cSub(528, 222, '文本模态另一套标尺', 9, 'start', false));
  body.push(cSub(376, 238, '激活统计不同，共享 LN 系数会互相拉扯', 8.5, 'start', false));
  body.push(edge([336, 172], [360, 172], { pulse: true, dur: 1.4, delay: 0.5, uid: UID, eid: 2 }));
  body.push(arrowHead(360, 172, 1, 0));

  body.push(cap(36, 268, '「哪些参数按模态分」这条轴上，式 (6) 的位置恰好居中：', { size: 10 }));
  const axis = [['warm', 'adaLN-Zero（7.6 式 8）', '不分：单模态'], ['seal', 'expert adaLN（式 6）', '只分调制参数'], ['cool', 'MMDiT（7.6 式 10-12）', '连 QKV/MLP 都分']];
  axis.forEach(([role, t, s], i) => {
    const x = 36 + i * 222;
    body.push(card(UID, role, x, 280, 204, 52, 8));
    body.push(cTitle(x + 14, 300, t, 10.5));
    body.push(cSub(x + 14, 318, s, 9, 'start', false));
  });

  return scene(720, 348, body, { label: 'CogVideoX expert adaLN：文本 226 与视频 17550 token 拼接成 17776 的单流做共享 full attention，调制 MLP 按模态各回归一套 γ β α；在 adaLN-Zero 不分与 MMDiT 全分之间居中' }).svg();
}

/* ============================================================
 * 9.2 §4（block 1）— HunyuanVideo dual→single
 * ============================================================ */
function hunyuanStreams() {
  const UID = 'p9i';
  const body = [stdDefs(UID)];
  body.push(head('HunyuanVideo：前 20 层双流各持参数，后 40 层拼接共享'));

  body.push(zone({ x: 36, y: 48, w: 330, h: 210, label: '前段 · 双流 ×20' }));
  body.push(card(UID, 'warm', 52, 80, 96, 48, 8));
  body.push(cTitle(100, 100, 'x_v', 11.5, 'middle', true));
  body.push(cSub(100, 116, '视频 token', 8.5, 'middle', false));
  body.push(card(UID, 'warm', 52, 176, 96, 48, 8));
  body.push(cTitle(100, 196, 'x_t', 11.5, 'middle', true));
  body.push(cSub(100, 212, '文本 token', 8.5, 'middle', false));
  body.push(card(UID, 'cool', 164, 76, 96, 56, 8));
  body.push(cTitle(212, 98, 'QKV·MLP_v', 10, 'middle', true));
  body.push(cSub(212, 116, 'adaLN_v', 8.5, 'middle'));
  body.push(card(UID, 'cool', 164, 172, 96, 56, 8));
  body.push(cTitle(212, 194, 'QKV·MLP_t', 10, 'middle', true));
  body.push(cSub(212, 212, 'adaLN_t', 8.5, 'middle'));
  body.push(card(UID, 'seal', 276, 112, 76, 80, 8));
  body.push(cTitle(314, 144, '联合 attn', 11, 'middle'));
  body.push(cSub(314, 164, '[N+M]', 9, 'middle'));
  body.push(edge([148, 104], [164, 104], { pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 0, arrow: false }));
  body.push(edge([148, 200], [164, 200], { pulse: true, dur: 1.3, delay: 0.15, uid: UID, eid: 1, arrow: false }));
  body.push(edge([260, 104], [276, 132], { pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: 2 }));
  body.push(edge([260, 200], [276, 172], { pulse: true, dur: 1.3, delay: 0.45, uid: UID, eid: 3 }));
  body.push(cap(52, 244, '文本流逐层被视频去噪状态修正（双向）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 390, y: 48, w: 294, h: 210, label: '后段 · 单流 ×40' }));
  body.push(card(UID, 'mid', 406, 100, 100, 64, 8));
  body.push(cTitle(456, 126, '[x_v ; x_t]', 10.5, 'middle', true));
  body.push(cSub(456, 146, '拼接单流', 8.5, 'middle', false));
  body.push(card(UID, 'cool', 536, 100, 132, 64, 8));
  body.push(cTitle(602, 126, '共享 QKV·MLP', 11, 'middle'));
  body.push(cSub(602, 146, '单流 full attn', 8.5, 'middle', false));
  body.push(edge([506, 132], [536, 132], { pulse: true, dur: 1.3, delay: 1.0, uid: UID, eid: 5 }));
  body.push(arrowHead(536, 132, 1, 0));
  body.push(`<path class="dia-edge" d="M 602 164 V 196"/>`);
  body.push(arrowHead(602, 196, 0, 1));
  body.push(cap(602, 214, '出口只取视频流', { size: 9.5, anchor: 'middle' }));
  body.push(cap(406, 244, '文本 token 继续在序列内被读（7.6 §3(c)）', { size: 9.5 }));

  body.push(edge([352, 152], [406, 132], { strong: true, pulse: true, dur: 2.0, delay: 0.7, uid: UID, eid: 4 }));
  body.push(arrowHead(406, 132, 1, -0.37));

  body.push(cap(36, 286, '双倍参数只花在前段：文本条件在全局构图定型（高噪声段）之前完成对齐；后段共享 = 便宜地读已定型的条件', { size: 10 }));
  body.push(cap(36, 304, '代码默认 mm_double_blocks_depth = 20、mm_single_blocks_depth = 40（hyvideo/modules/models.py 实测）', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 320, body, { label: 'HunyuanVideo 前段 20 层双流各持 QKV MLP 与 adaLN 在拼接序列上联合 attention，后段 40 层共享一套参数，出口只取视频流' }).svg();
}

/* ============================================================
 * 9.2 §5（block 2）— Wan DiT block ×40
 * ============================================================ */
function wanBlock() {
  const UID = 'p9j';
  const body = [stdDefs(UID)];
  const TX = 80;
  body.push(head('Wan 一个 block：三个子层各写回残差，×40 层'));
  body.push(cSub(TX, 52, 'x [N × 5120]', 10, 'middle'));

  body.push(`<line class="dia-edge strong" x1="${TX}" y1="60" x2="${TX}" y2="380"/>`);
  body.push(easePulse(`M ${TX} 60 V 380`, 0, 4.6, 3.6));
  body.push(zone({ x: 150, y: 56, w: 300, h: 276, label: 'DiT block ×40（Wan2.1-14B）' }));

  const subs = [
    ['seal', 84, 'self-attn', '3D full + 3D RoPE · 40 头'],
    ['seal', 168, 'cross-attn', 'Q←x · K/V←umT5（长 512）'],
    ['cool', 252, 'FFN', '5120 → 13824 → 5120'],
  ];
  subs.forEach(([role, y, t, s]) => {
    body.push(card(UID, role, 180, y, 240, 52, 8));
    body.push(cTitle(200, y + 22, t, 12));
    body.push(cSub(200, y + 40, s, 9, 'start', false));
  });

  const taps = [110, 194, 278];
  taps.forEach((cy, i) => {
    body.push(`<circle cx="${TX}" cy="${cy}" r="2.6" fill="var(--ink-soft)"/>`);
    body.push(edge([TX, cy], [180, cy], { uid: UID, eid: `t${i}`, arrow: false }));
  });
  const returns = [[136, 152, 0.7], [220, 236, 1.5], [304, 320, 2.3]];
  returns.forEach(([y0, cy, delay], i) => {
    const d = `M 300 ${y0} V ${cy} H ${TX + 9}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, delay, 2.2));
    body.push(`<circle cx="${TX}" cy="${cy}" r="9" fill="var(--paper-raised)" stroke="var(--ink-soft)" stroke-width="1.3"/>`);
    body.push(`<text class="dia-mono" x="${TX}" y="${cy + 5}" text-anchor="middle" font-size="13" fill="var(--ink)">+</text>`);
  });
  body.push(cap(TX - 14, 154, '残差写回', { size: 9.5, anchor: 'end' }));

  // 右：单层成本占比（条长按占比等比，满刻度 100px = 100%）
  body.push(cap(460, 80, '单层成本占比（§2.5）', { size: 9.5 }));
  const shares = [['self 二次项', 91.1, 'var(--seal)'], ['self 投影', 3.1, '#cbb98d'], ['cross-attn', 1.7, '#aebcd2'], ['FFN', 4.2, '#c9c4b8']];
  shares.forEach(([name, pct, fill], i) => {
    const y = 96 + i * 18;
    body.push(cap(460, y, name, { size: 9 }));
    body.push(growBar(540, y - 9, pct, 10, fill, i * 0.12));
    body.push(cap(684, y, `${pct}%`, { mono: true, size: 9, anchor: 'end', color: i === 0 ? 'var(--seal-deep)' : undefined }));
  });

  body.push(card(UID, 'warm', 500, 190, 176, 52, 8));
  body.push(cTitle(516, 212, 'umT5-XXL 文本序列', 11));
  body.push(cSub(516, 230, 'M = 512 · 冻结只读', 9));
  body.push(edge([500, 216], [420, 194], { dash: true, pulse: true, dur: 2.2, delay: 0.9, uid: UID, eid: 'kv' }));
  body.push(cap(462, 232, 'K/V', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(460, 268, '时间条件走 adaLN 族调制（7.6 式 8）', { size: 9.5 }));

  body.push(`<path class="dia-edge" d="M ${TX} 380 H 172"/>`);
  body.push(arrowHead(180, 380, 1, 0));
  body.push(easePulse(`M ${TX} 332 V 380 H 174`, 2.8, 1.6));
  body.push(card(UID, 'cool', 180, 356, 240, 48, 8));
  body.push(cTitle(200, 376, '逐 token 线性层 → v_θ', 11.5));
  body.push(cSub(200, 394, 'FM：v* = ε − x₀（7.5 式 22）', 9));

  body.push(cap(36, 432, '单层 2.06 PFLOPs ×40 层 = 82.3 PFLOPs/步；×50 步 ≈ 4.1 EFLOPs 一段 81 帧视频', { mono: true, size: 10, color: 'var(--ink-soft)' }));
  body.push(callout(36, 444, 648, '二次项占 91%：这台机器主要在算 score 矩阵；文本条件只占 1.7%，设计空间不受成本约束（§7）'));

  return scene(720, 486, body, { label: 'Wan DiT block：残差主干依次读 self-attn、cross-attn（umT5 冻结 K/V）、FFN 并写回，右侧单层成本占比 91.1/3.1/1.7/4.2，出口逐 token 回归速度场；40 层 82.3 PFLOPs 每步' }).svg();
}

/* ============================================================
 * 9.2 §6.1（block 3）— SNR-split MoE
 * ============================================================ */
function snrSplitMoe() {
  const UID = 'p9k';
  const body = [stdDefs(UID)];
  body.push(head('Wan2.2 双 expert：按 SNR 阈值切换，全程只切一次'));

  body.push(card(UID, 'panel', 36, 48, 648, 150, 10));
  const px = (t) => 80 + (1 - t) * 560;
  const py = (t) => Math.max(62, Math.min(172, 118 - 2 * Math.log((1 - t) / t) * (110 / 14)));
  const pts = [];
  for (let t = 0.03; t <= 0.9701; t += 0.02) pts.push(`${px(t).toFixed(1)} ${py(t).toFixed(1)}`);
  const curve = 'M' + pts.join(' L');
  body.push(`<path class="dia-edge strong" d="${curve}"/>`);
  body.push(easePulse(curve, 0.2, 4.2, 3.6));
  body.push(cap(96, 72, 'log SNR = −2·logit(t)（式 7）', { mono: true, size: 9.5 }));
  body.push(`<line x1="260" y1="58" x2="260" y2="178" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.65"/>`);
  body.push(`<circle cx="260" cy="${py(1 - (260 - 80) / 560).toFixed(1)}" r="4" fill="var(--seal)"/>`);
  body.push(cap(272, 72, 't_moe（示意位置）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge strong" x1="80" y1="178" x2="640" y2="178"/>`);
  body.push(arrowHead(648, 178, 1, 0));
  body.push(cap(84, 192, 't = 1 · 纯噪声', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(360, 192, '采样方向：t 从 1 走到 0', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(636, 192, 't = 0 · 数据', { mono: true, size: 9, anchor: 'end' }));

  body.push(growBar(80, 212, 180, 16, 'var(--seal)', 0, { rx: 8 }));
  body.push(growBar(260, 212, 380, 16, '#aebcd2', 0.2, { rx: 8 }));
  body.push(cap(170, 246, 'high-noise expert · 管整体布局', { size: 10, anchor: 'middle' }));
  body.push(cap(450, 246, 'low-noise expert · 管细节精修', { size: 10, anchor: 'middle' }));

  body.push(card(UID, 'seal', 80, 262, 180, 48, 8));
  body.push(cTitle(170, 282, 'high-noise expert', 11, 'middle', true));
  body.push(cSub(170, 300, '≈14B · 去噪早期', 9, 'middle', false));
  body.push(card(UID, 'cool', 360, 262, 180, 48, 8));
  body.push(cTitle(450, 282, 'low-noise expert', 11, 'middle', true));
  body.push(cSub(450, 300, '≈14B · 去噪后期', 9, 'middle', false));

  body.push(cap(36, 336, '总参 27B（两份权重全程在显存）· 每步只激活 14B ≈ 52% —— 单步 FLOPs 与一台 14B dense 相同', { size: 10 }));
  body.push(cap(36, 354, '阈值按 SNR 定：SNR(t_moe) = SNR_min/2；换算 t* = 1/(1+√s*)（式 9）—— 对 schedule 变换不变', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 370, body, { label: 'Wan2.2 SNR 曲线随采样方向 t 从 1 到 0 单调上升，t_moe 阈值处从 high-noise expert 切到 low-noise expert 全程一次；总参 27B 每步激活 14B 约 52%' }).svg();
}

/* ============================================================
 * 9.2 §8（block 4）— 3D RoPE 频段切分
 * ============================================================ */
function ropeBands() {
  const UID = 'p9l';
  const body = [stdDefs(UID)];
  const X0 = 160, U = 7.4;
  body.push(head('64 个旋转对怎么分给 t/h/w 三轴：三家代码实测'));

  const rows = [
    ['Wan2.1 / 2.2', 60, [['t', 22, 'var(--seal)'], ['h', 21, 'var(--ink)'], ['w', 21, '#c9c4b8']], '近均匀'],
    ['HunyuanVideo', 116, [['t', 8, 'var(--seal)'], ['h', 28, 'var(--ink)'], ['w', 28, '#c9c4b8']], '空间加重'],
    ['Qwen2.5-VL（理解侧）', 172, [['t', 16, 'var(--seal)'], ['h', 24, 'var(--ink)'], ['w', 24, '#c9c4b8']], '折中'],
  ];
  rows.forEach(([name, y, segs, note], ri) => {
    body.push(cap(150, y + 18, name, { size: 9.5, anchor: 'end', color: 'var(--ink-soft)' }));
    let cx = X0;
    segs.forEach(([axis, n, fill], i) => {
      const w = n * U - 3;
      body.push(growBar(cx, y, w, 26, fill, ri * 0.15 + i * 0.05, { rx: 4 }));
      body.push(`<text class="dia-mono" x="${cx + w / 2}" y="${y + 17}" font-size="10" text-anchor="middle" fill="${fill === '#c9c4b8' ? 'var(--ink)' : 'var(--paper-raised)'}">${axis} · ${n}</text>`);
      cx += n * U;
    });
    body.push(cap(642, y + 18, note, { size: 9 }));
  });

  body.push(`<line class="dia-edge strong" x1="${X0}" y1="224" x2="634" y2="224"/>`);
  body.push(arrowHead(642, 224, 1, 0));
  body.push(cap(160, 246, '高频端（j 小 · 短波长）', { size: 9.5 }));
  body.push(cap(634, 246, '低频端（j 大 · 长波长）', { size: 9.5, anchor: 'end' }));
  body.push(cap(36, 274, 't 段都压在高频端：t 轴只到 13–33，短波长就够分辨；h/w 到 90–160，要长波长盖大位移（2.5 §4.5）', { size: 10 }));
  body.push(cap(36, 292, 't 恒定 ⇒ J_t 段贡献为零 ⇒ 图像桶与视频桶共用同一套切分，混训零改造（§8）', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 308, body, { label: '64 个旋转对按 t h w 三轴切段：Wan 22/21/21 近均匀、HunyuanVideo 8/28/28 空间加重、Qwen2.5-VL 16/24/24 折中；频率轴从高频到低频' }).svg();
}

/* ============================================================
 * 9.2 §9（afterHeading）— bucketing 五桶成本
 * ============================================================ */
function bucketing() {
  const UID = 'p9m';
  const body = [stdDefs(UID)];
  body.push(head('五个桶的单步成本差 63 倍：课程必须从低桶起步'));

  const buckets = [
    ['480p × 33 帧', 56160, 1.0], ['480p × 81 帧', 131040, 5.4],
    ['720p × 33 帧', 129600, 5.3], ['720p × 81 帧', 302400, 29.0],
    ['720p × 120 帧', 446400, 63.2],
  ];
  buckets.forEach(([name, N, rel], i) => {
    const y = 80 + i * 34;
    const hot = i === 4;
    body.push(cap(36, y, name, { size: 10, color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(cSub(36, y + 14, `N = ${N.toLocaleString('en-US')}`, 9));
    body.push(growBar(210, y - 12, rel * 6.01, 16, hot ? 'var(--seal)' : '#cf9d92', i * 0.15));
    body.push(cap(210 + rel * 6.01 + 8, y, `${rel.toFixed(1)}×`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(210, 62, 'full 二次项相对成本（N² 归一，条长按倍数等比）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(card(UID, 'panel', 36, 244, 648, 48, 8));
  body.push(row2(52, 264, 616, '最高桶激活内存（N = 446,400 · d = 5,120 · 40 层）', 'bf16 ≈ 183 GB —— 超过单卡显存'));
  body.push(cap(52, 284, '按 40×N×d×2 bytes 计，未计梯度检查点重算（1.2 §8 激活预算，bf16 ×2）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 306, 648, '梯度检查点与序列并行不是优化项，而是入场券；桶的选择同时拧动 FLOPs、激活内存、数据可得性、课程顺序'));

  return scene(720, 348, body, { label: '五个分辨率时长桶的 token 数与 full 二次项相对成本 1.0 5.4 5.3 29.0 63.2 倍，最高桶激活内存约 183GB 超过单卡显存' }).svg();
}
/* ============================================================
 * 9.3 §1.1（afterHeading）— T2I 初始化的三条兼容条件
 * ============================================================ */
function jointTrain() {
  const UID = 'p9n';
  const body = [stdDefs(UID)];
  body.push(head('T2I 权重为什么能直接初始化视频 DiT：三条退化性质'));

  const cards = [
    ['warm', 'latent 空间同一', '9.1 §2.2', ['因果 3D VAE 下，孤立图像的', '编码 = 它作为视频首帧的编码', 'scaling factor 一次标定两用']],
    ['cool', '位置编码退化', '9.2 §8', ['t 恒定 ⇒ 全部 token 的 Δt = 0', 'J_t 段对 score 贡献恒为零', '退化为两轴 RoPE-2D']],
    ['mid', 'attention 退化', '9.2 式 (2)', ['full 3D 作用在单帧序列上', '= 帧内空间 full attention', '成本公式逐字退化为图像 DiT']],
  ];
  cards.forEach(([role, t, ref, lines], i) => {
    const x = 36 + i * 224;
    body.push(card(UID, role, x, 56, 200, 116));
    body.push(cTitle(x + 16, 80, t, 12));
    body.push(cSub(x + 16, 98, ref, 9));
    lines.forEach((l, k) => body.push(cSub(x + 16, 120 + k * 17, l, 9, 'start', false)));
  });

  body.push(card(UID, 'panel', 36, 192, 648, 62, 8));
  body.push(cTitle(52, 214, '混训是两种数据各管一个正交能力轴', 11));
  body.push(row2(52, 238, 616, '图像桶：维持空间先验（纹理、构图、局部结构）', '视频桶：独供时间监督（帧间一致性）', { rsize: 10 }));

  body.push(callout(36, 270, 648, '目标函数零改动：图像样本以「单 latent 帧序列」的形态进入同一个 FM 损失（式 1），差异全在数据分布与桶调度'));
  body.push(cap(36, 312, '课程的成本依据：最低桶到最高桶单步差 63.2 倍（9.2 §9）—— 低分辨率短时长先行是让训练落在可行域的必要条件', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 328, body, { label: 'T2I 权重初始化视频 DiT 的三条兼容条件：latent 空间同一、位置编码退化为两轴、full 3D attention 退化为帧内空间；图像桶管空间先验视频桶管时间监督' }).svg();
}

/* ============================================================
 * 9.3 §2（afterHeading）— 视频 CFG：双分支 ×2
 * ============================================================ */
function videoCfg() {
  const UID = 'p9o';
  const body = [stdDefs(UID)];
  body.push(head('视频 CFG：每步两次前向，成本直接翻倍'));

  body.push(card(UID, 'cool', 36, 60, 200, 52, 8));
  body.push(cTitle(52, 82, '条件分支', 11.5));
  body.push(cSub(52, 100, 'v_θ(x_t, t, c)', 9.5));
  body.push(card(UID, 'warm', 36, 136, 200, 52, 8));
  body.push(cTitle(52, 158, '空条件分支', 11.5));
  body.push(cSub(52, 176, 'v_θ(x_t, t, ∅)', 9.5));

  body.push(card(UID, 'mid', 270, 98, 150, 60, 8));
  body.push(cTitle(345, 122, '引导方向 Δ', 11.5, 'middle'));
  body.push(cSub(345, 140, 'v(c) − v(∅)，统一放大 w', 8.5, 'middle', false));
  body.push(card(UID, 'hot', 456, 98, 228, 60, 8));
  body.push(cTitle(472, 122, 'ṽ = v(∅) + w·Δ', 12, 'start', true, 'var(--paper-raised)'));
  body.push(cSub(472, 140, '替换采样更新里的速度预测（式 2）', 8.5, 'start', false, 'var(--paper-raised)'));

  body.push(edge([236, 86], [270, 118], { pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0 }));
  body.push(edge([236, 162], [270, 138], { pulse: true, dur: 1.5, delay: 0.25, uid: UID, eid: 1 }));
  body.push(edge([420, 128], [456, 128], { pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 2 }));
  [270, 456].forEach((x, i) => body.push(arrowHead(x, i ? 128 : 128, 1, 0)));

  body.push(cap(36, 206, 'Δ 是定义在全部 latent 帧上的时空场；w 可推广为 w(t)，逐噪声水平选 tilt 指数（式 3）', { size: 9.5 }));
  body.push(cap(36, 224, '流式下文本侧 K/V 两分支可共享；视频侧从第一层就分叉，cache 与二次项成本双双 ×2', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(card(UID, 'panel', 36, 238, 648, 62, 8));
  body.push(row2(52, 260, 616, '单步（Wan 14B 几何，9.2 §2.5）', '82.3 → 164.6 PFLOPs', { hot: true }));
  body.push(row2(52, 284, 616, '50 步一段 81 帧视频', '4.1 → 8.2 EFLOPs', { hot: true }));

  body.push(callout(36, 314, 648, '少步学生再叠 CFG = 四步变八次：蒸馏阶段就把引导折进学生，推理时不再求第二次值（7.4 §4.5）'));

  return scene(720, 356, body, { label: '视频 CFG 双分支：条件与空条件两次前向求差得引导方向，乘 w 加回空条件；单步 82.3 变 164.6 PFLOPs，50 步 4.1 变 8.2 EFLOPs' }).svg();
}

/* ============================================================
 * 9.3 §3.2（block 0）— CausVid 非对称蒸馏
 * ============================================================ */
function causvidAsym() {
  const UID = 'p9p';
  const body = [stdDefs(UID)];
  body.push(head('CausVid：双向教师出 real score，因果学生被拉回数据分布（无 GAN）'));

  body.push(card(UID, 'seal', 60, 52, 230, 64));
  body.push(cTitle(76, 76, '双向教师（冻结）', 12));
  body.push(cSub(76, 96, '50 步 FM · Wan2.1-T2V-1.3B', 9));
  body.push(card(UID, 'cool', 480, 52, 190, 64));
  body.push(cTitle(496, 76, 's_data（real score）', 11, 'start', true));
  body.push(cSub(496, 96, '冻结教师在 x_t 上求值', 9, 'start', false));
  body.push(card(UID, 'warm', 60, 216, 210, 70));
  body.push(cTitle(76, 240, '因果学生 G_ψ', 12));
  body.push(cSub(76, 258, '块因果 mask · 只见过去 chunk', 9, 'start', false));
  body.push(cSub(76, 274, '逐 chunk 一步预测再拼接', 8.5, 'start', false));
  body.push(card(UID, 'cool', 480, 216, 190, 64));
  body.push(cTitle(496, 240, 's_ψ（fake score）', 11, 'start', true));
  body.push(cSub(496, 260, '在线网络 · DSM 并行训练', 9, 'start', false));

  body.push(edge([175, 116], [165, 216], { pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(165, 216, -0.1, 1));
  body.push(cap(185, 170, '① ODE 配对回归预训（式 4）', { size: 9.5 }));
  body.push(edge([290, 84], [480, 84], { pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(480, 84, 1, 0));
  body.push(cap(385, 72, '② 冻结，提供 real score', { size: 9.5, anchor: 'middle' }));
  body.push(edge([270, 236], [480, 236], { pulse: true, dur: 2.0, delay: 0.5, uid: UID, eid: 2 }));
  body.push(arrowHead(480, 236, 1, 0));
  body.push(cap(375, 206, '学生输出 x → 加噪到随机 t', { size: 9.5, anchor: 'middle' }));
  body.push(edge([575, 116], [575, 216], { pulse: true, dur: 2.0, delay: 0.7, uid: UID, eid: 3 }));
  body.push(arrowHead(575, 216, 0, 1));
  body.push(cap(585, 170, 'score 差', { size: 9.5 }));
  body.push(edge([480, 262], [270, 262], { strong: true, pulse: true, dur: 2.4, delay: 0.9, uid: UID, eid: 4 }));
  body.push(arrowHead(270, 262, -1, 0));
  body.push(cap(375, 302, '∇ = (s_ψ − s_data)·∂x/∂ψ（式 6 · 无 GAN）', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 330, '反传只穿过每 chunk 的一次前向；4 步复合只在推理（论文 Algorithm 2）', { size: 10 }));
  body.push(cap(36, 348, '教师 score 含全视频统计（含未来帧），学生只见过去 —— 全局一致性蒸进因果权重；不动点 p_ψ = p_data 不变', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: 'CausVid 非对称蒸馏：冻结双向教师提供 real score，因果学生逐 chunk 一步预测拼接成 x，加噪后由在线 fake score 网络评估，score 差经 Jacobian 回传，无 GAN' }).svg();
}

/* ============================================================
 * 9.3 §4.2（block 1）— KV cache 流式双层循环
 * ============================================================ */
function streamLoop() {
  const UID = 'p9q';
  const body = [stdDefs(UID)];
  body.push(head('流式生成：外层逐 chunk 推进，内层 4 步退火；历史 K/V 只读'));

  body.push(zone({ x: 36, y: 48, w: 170, h: 150, label: 'prefill（一次）' }));
  body.push(card(UID, 'cool', 50, 76, 142, 40, 8));
  body.push(cTitle(121, 100, '文本条件编码', 11, 'middle'));
  body.push(card(UID, 'warm', 50, 128, 142, 44, 8));
  body.push(cTitle(121, 148, '初始帧 latent', 11, 'middle'));
  body.push(cSub(121, 164, '（可选）', 8.5, 'middle', false));

  body.push(zone({ x: 226, y: 48, w: 220, h: 150, label: 'KV cache（只追加）' }));
  ['C₁', 'C₂', 'C₃'].forEach((t, i) => {
    body.push(card(UID, 'warm', 242 + i * 48, 84, 40, 26, 6));
    body.push(cTitle(262 + i * 48, 102, t, 10.5, 'middle', true));
  });
  body.push(cap(392, 102, '…', { mono: true, size: 13 }));
  body.push(cSub(242, 136, '干净 K/V：emit 时写一次', 9));
  body.push(cSub(242, 154, '之后被后续 chunk × 4 步反复读', 8.5, 'start', false));

  body.push(zone({ x: 466, y: 40, w: 218, h: 250, label: '外层 chunk k = 1..M' }));
  body.push(card(UID, 'mid', 482, 72, 186, 44, 8));
  body.push(cTitle(575, 90, 'x ← ε ~ N(0, I)', 10.5, 'middle', true));
  body.push(cSub(575, 106, '当前 chunk · t = 1', 8.5, 'middle', false));
  body.push(card(UID, 'cool', 482, 132, 160, 52, 8));
  body.push(cTitle(562, 152, 'G_ψ(x, s_j ; cache)', 10, 'middle', true));
  body.push(cSub(562, 170, '当前 chunk K/V 每步重算', 8, 'middle', false));
  body.push(card(UID, 'warm', 482, 224, 160, 44, 8));
  body.push(cTitle(562, 242, 'emit chunk k', 10.5, 'middle', true));
  body.push(cSub(562, 258, 't = 0 · 干净 K/V', 8.5, 'middle', false));
  const loop = 'M 642 144 C 678 144, 678 172, 642 172';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(easePulse(loop, 0.5, 1.2, 3.2));
  body.push(cap(676, 198, '内层 ×4：x ← x − h·v', { mono: true, size: 9, anchor: 'end' }));

  body.push(edge([192, 96], [226, 97], { pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0, arrow: false }));
  body.push(edge([192, 150], [226, 130], { pulse: true, dur: 1.5, delay: 0.3, uid: UID, eid: 1, arrow: false }));
  body.push(edge([575, 116], [562, 132], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 2 }));
  body.push(edge([562, 184], [562, 224], { pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 3 }));
  body.push(arrowHead(562, 224, 0, 1));
  body.push(edge([446, 97], [482, 158], { dash: true, pulse: true, dur: 1.8, delay: 0.6, uid: UID, eid: 4 }));
  body.push(cap(438, 124, '历史只读', { size: 9, anchor: 'end' }));
  body.push(edge([482, 246], [430, 130], { pulse: true, dur: 2.0, delay: 1.2, uid: UID, eid: 5 }));
  body.push(arrowHead(430, 130, -0.4, -1));
  body.push(cap(440, 216, '干净 K/V append', { mono: true, size: 9, anchor: 'end' }));

  body.push(cap(36, 316, '与 2.4 §3 逐项对应：prefill ↔ 文本条件＋初始帧；decode 一步 ↔ 外层一个 chunk；增量 = 内嵌 4 步扩散退火', { size: 10 }));
  body.push(cap(36, 334, '二次项总成本 K·2dN²(1+1/M) vs K_T·4dN² ≈ 1/25（步数 12.5× × 因果三角 2×，式 7）', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 350, body, { label: '流式生成双层循环：prefill 一次写文本与初始帧 K/V，外层逐 chunk 自回归、内层 4 步退火，emit 后干净 K/V 追加进 cache 供历史只读' }).svg();
}

/* ============================================================
 * 9.3 §5.2（block 2）— Diffusion Forcing 配置空间
 * ============================================================ */
function dfConfigSpace() {
  const UID = 'p9r';
  const body = [stdDefs(UID)];
  body.push(head('Diffusion Forcing：每个 token 自己的噪声水平，两个角点统一在同一目标里'));

  const CW = 26, GAP = 4;
  const cellAt = (x, y, v) => {
    if (v === 0)
      return `<rect class="dia-mx-off" x="${x}" y="${y}" width="${CW}" height="26" rx="4"/>` +
        cap(x + CW / 2, y + 17, '0', { mono: true, size: 10, anchor: 'middle' });
    if (v === 2)
      return `<rect x="${x}" y="${y}" width="${CW}" height="26" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.45"/>` +
        cap(x + CW / 2, y + 17, "s'", { mono: true, size: 10, anchor: 'middle', color: 'var(--seal)' });
    return `<rect class="dia-mx-hot" x="${x}" y="${y}" width="${CW}" height="26" rx="4"/>` +
      cap(x + CW / 2, y + 17, 's', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' });
  };
  const strip = (x0, y, vals) => vals.map((v, i) => cellAt(x0 + i * (CW + GAP), y, v)).join('');

  body.push(cTitle(40, 64, '角点一：全序列扩散', 10.5));
  body.push(strip(40, 88, [1, 1, 1, 1, 1, 1]));
  body.push(cSub(40, 140, '共享 t、联合退火', 9.5, 'start', false));
  body.push(cSub(40, 156, '9.2 的标准训练只覆盖这一截面', 8.5, 'start', false));

  body.push(cTitle(272, 64, '中间带：DF 训练覆盖', 10.5));
  body.push(strip(272, 88, [0, 0, 0, 1, 1, 1]));
  body.push(strip(272, 124, [0, 0, 2, 1, 1, 1]));
  body.push(cSub(272, 170, '上：流式配置，历史钉 0（§4 的输入）', 8.5, 'start', false));
  body.push(cSub(272, 186, '下：滑窗，近端历史留小噪声 s′>0', 8.5, 'start', false));

  body.push(cTitle(504, 64, '角点二：next-token', 10.5));
  body.push(strip(504, 88, [0, 0, 0, 0, 0, 1]));
  body.push(cSub(504, 140, '逐帧 AR（teacher forcing 扩散版）', 8.5, 'start', false));
  body.push(cSub(504, 156, '内层退火塌缩 → LLM 式点估计', 8.5, 'start', false));

  body.push(`<path class="dia-edge dash" d="M 220 101 H 268"/>`);
  body.push(`<path class="dia-edge dash" d="M 452 101 H 500"/>`);
  body.push(easePulse('M 220 101 H 268', 0.3, 1.8, 3.2));
  body.push(easePulse('M 452 101 H 500', 0.8, 1.8, 3.2));

  body.push(`<line class="dia-edge strong" x1="60" y1="212" x2="660" y2="212"/>`);
  body.push(arrowHead(668, 212, 1, 0));
  body.push(easePulse('M 60 212 H 660', 0.5, 5.4, 3.4));
  body.push(cap(60, 234, '全序列联合退火（共享 t 截面）', { size: 9.5 }));
  body.push(cap(360, 234, 'DF 训练分布覆盖整个配置空间（式 9）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(660, 234, '逐帧自回归（历史钉 0）', { size: 9.5, anchor: 'end' }));

  return scene(720, 250, body, { label: 'Diffusion Forcing 配置空间三个代表点：全序列共享 t 加噪、中间带历史干净当前有噪或滑窗留小噪声、逐帧 next-token 只噪当前；同一训练目标覆盖整个乘积空间' }).svg();
}

/* ============================================================
 * 9.3 §6（afterHeading）— Self-Forcing：训练测度 = 部署测度
 * ============================================================ */
function selfForcing() {
  const UID = 'p9s';
  const body = [stdDefs(UID)];
  body.push(head('Self-Forcing：训练时就用模型自己的历史，失配位置被消除'));

  const lane = (y, role, title, chips, note, delay) => {
    body.push(card(UID, role, 36, y, 648, 88, 10));
    body.push(cTitle(52, y + 22, title, 11.5, 'start', false, role === 'seal' ? 'var(--seal-deep)' : undefined));
    body.push(cap(668, y + 22, note, { size: 9.5, anchor: 'end', color: 'var(--ink-soft)' }));
    chips.forEach((t, i) => {
      body.push(card(UID, 'mid', 52 + i * 112, y + 36, 100, 32, 7));
      body.push(cSub(102 + i * 112, y + 56, t, 9.5, 'middle'));
    });
    body.push(edge([376, y + 52], [400, y + 52], { pulse: true, dur: 1.4, delay, uid: UID, eid: `l${y}` }));
    body.push(arrowHead(400, y + 52, 1, 0));
    body.push(card(UID, 'cool', 400, y + 32, 180, 40, 8));
    body.push(cTitle(490, y + 57, '预测 chunk k', 11, 'middle'));
  };
  lane(56, 'seal', 'teacher forcing（off-policy）', ['gt chunk 1', 'gt chunk 2', 'gt chunk 3'], '历史测度 = p（数据）', 0);
  lane(160, 'ok', 'Self-Forcing（on-policy）：训练时跑推理算法本身', ['自生成 1', '自生成 2', '自生成 3'], '历史测度 = q_θ（模型）', 0.4);

  body.push(card(UID, 'panel', 36, 264, 648, 56, 8));
  body.push(row2(52, 286, 616, '监督：整段自生成视频上的分布匹配（式 12）', '与 §3 同一台 DMD 机器'));
  body.push(cap(52, 308, '反传梯度截断：只穿过每帧最后一个去噪步，历史 KV cache embedding 的梯度 detach', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 334, 648, 'KV cache 在这里既是推理加速件也是训练机制：不用 cache，每推进一帧都要重算全历史，训练成本不可行'));

  return scene(720, 376, body, { label: 'Self-Forcing 对照 teacher forcing：上排历史来自数据分布 p，下排历史来自模型自 rollout 的 q_θ，训练测度与部署测度按构造一致，监督为整段视频级分布匹配并做梯度截断' }).svg();
}

/* ============================================================
 * 9.3 §8（afterHeading）— 长视频三路线
 * ============================================================ */
function longVideoRoutes() {
  const UID = 'p9t';
  const body = [stdDefs(UID)];
  body.push(head('一分钟 720p 的三条路：context 扩展一个去噪步就要 22.1 EFLOPs'));

  const cards = [
    ['warm', '路线一 · keyframe+插值', ['稀疏关键帧先行，区间后填', '区间之间可并行', '误差不沿时间轴复合', '上限：关键帧密度约束运动', '长程一致性 = 关键帧链质量']],
    ['cool', '路线二 · 分块 AR', ['历史条件 + KV cache 流式', 'SkyReels-V2 为当代代表', '已知敌人：exposure bias', '滑窗截断换有界成本', '时长原则上无界']],
    ['hot', '路线三 · context 扩展', ['1 分钟 720p@24fps', 'N ≈ 5.20×10⁶ token', '单层二次项 553 PFLOPs', '×40 层 ≈ 22.1 EFLOPs/步', '×50 步 ≈ 1.1 ZFLOPs/段']],
  ];
  cards.forEach(([role, t, lines], i) => {
    const x = 36 + i * 224;
    body.push(card(UID, role, x, 56, 200, 150));
    const fg = role === 'hot' ? 'var(--paper-raised)' : undefined;
    body.push(cTitle(x + 16, 80, t, 11, 'start', false, fg));
    lines.forEach((l, k) => body.push(cSub(x + 16, 104 + k * 20, l, 9, 'start', role === 'hot', fg)));
  });

  body.push(card(UID, 'panel', 36, 224, 648, 62, 8));
  body.push(row2(52, 246, 616, '81 帧整段视频全部 50 步总和（9.2 §2.5）', '4.1 EFLOPs'));
  body.push(row2(52, 270, 616, '一分钟视频的一个去噪步', '22.1 EFLOPs = 它的 5.4 倍', { hot: true }));

  body.push(callout(36, 302, 648, '裸 full attention 在分钟级不可行：要么稀疏化（9.2 §2.4 的 SUV 一系），要么退回路线一/二；当代系统多为组合'));

  return scene(720, 344, body, { label: '长视频三路线对照：keyframe 加插值可并行误差不复合、分块 AR 靠 KV cache 流式但受 exposure bias、context 扩展一分钟需 22.1 EFLOPs 每步是 81 帧整段 50 步总和的 5.4 倍' }).svg();
}

/* ============================================================
 * 9.4 §1.1（block 0）— I2V 输入拼接 36 = 16+16+4
 * ============================================================ */
function i2vConcat() {
  const UID = 'p9u';
  const body = [stdDefs(UID)];
  body.push(head('I2V 输入：36 = 16 + 16 + 4，只有第一层换权重'));

  const left = [
    ['warm', 56, 'x_t [t×h×w×16]', '噪声 latent'],
    ['mid', 120, 'z_c [t×h×w×16]', '锚点填 s·E(I_c)，其余 0'],
    ['cool', 184, 'm [t×h×w×4]', '帧 0 全 1（首尾帧再加末帧）'],
  ];
  left.forEach(([role, y, t, s]) => {
    body.push(card(UID, role, 36, y, 196, 52, 8));
    body.push(cTitle(52, y + 22, t, 10.5, 'start', true));
    body.push(cSub(52, y + 40, s, 8.5, 'start', false));
  });

  body.push(card(UID, 'panel', 280, 96, 190, 96, 10));
  body.push(cTitle(296, 118, '通道维拼接 → 36', 11.5));
  const segs = [[16, '#cbb98d', '16'], [16, '#aebcd2', '16'], [4, 'var(--seal)', '4']];
  let bx = 296;
  segs.forEach(([n, fill, lab], i) => {
    const w = n / 36 * 158;
    body.push(growBar(bx, 130, w, 20, fill, i * 0.15, { rx: 2 }));
    body.push(`<text class="dia-mono" x="${bx + w / 2}" y="${144}" font-size="9" text-anchor="middle" fill="${i === 2 ? 'var(--paper-raised)' : 'var(--ink)'}">${lab}</text>`);
    bx += w;
  });
  body.push(cSub(296, 172, '[x_t ; z_c ; m]（条长按通道数等比）', 8.5, 'start', false));

  body.push(card(UID, 'cool', 506, 96, 178, 68, 8));
  body.push(cTitle(595, 122, 'patchify + 线性投影', 11, 'middle'));
  body.push(cSub(595, 142, '仅第一层换权重 16→36', 8.5, 'middle', false));
  body.push(card(UID, 'seal', 506, 200, 178, 52, 8));
  body.push(cTitle(595, 222, 'X [N×d]', 11.5, 'middle', true));
  body.push(cSub(595, 240, '进时空 DiT（9.2）', 8.5, 'middle', false));

  [[82, 126], [146, 144], [210, 162]].forEach(([y0, y1], i) => {
    body.push(edge([232, y0], [280, y1], { pulse: true, dur: 1.7, delay: i * 0.2, uid: UID, eid: i }));
    body.push(arrowHead(280, y1, 1, 0));
  });
  body.push(edge([470, 130], [506, 130], { pulse: true, dur: 1.7, delay: 0.6, uid: UID, eid: 3 }));
  body.push(arrowHead(506, 130, 1, 0));
  body.push(edge([595, 164], [595, 200], { pulse: true, dur: 1.7, delay: 0.8, uid: UID, eid: 4 }));
  body.push(arrowHead(595, 200, 0, 1));

  body.push(cap(36, 274, 'm 的 4 通道 = 每个 latent 帧覆盖的 4 个原始帧位是否 preserved（按 Wan-VAE 时间 stride 重排，论文 §5.1.1）', { size: 9.5 }));
  body.push(cap(36, 292, '第一层参数 +20×5120 ≈ 1.0×10⁵（14B 的百万分之七）；每步投影 +0.06 TFLOPs（单层 2.06 PFLOPs 的零头）', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 310, '新增投影层零初始化 ⇒ 训练起点不扰动基座；锚点集合取空集就退回纯 T2V（§2 的同一原则）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 326, body, { label: 'I2V 输入侧：噪声 latent 16 通道、条件 latent 16 通道、锚点 mask 4 通道按通道维拼接成 36，patchify 后仅第一层换权重进入时空 DiT' }).svg();
}

/* ============================================================
 * 9.4 §2（afterHeading）— zero-conv：门先开、支路后动
 * ============================================================ */
function zeroConvGate() {
  const UID = 'p9v';
  const body = [stdDefs(UID)];
  body.push(head('zero-conv：门先开、支路后动 —— 起点严格等于原模型'));

  const r1 = [['warm', 36, 100, '条件图 c', '逐帧 dense map'], ['mid', 160, 110, 'zero-conv W₁', '零初始化'], ['cool', 294, 150, '可训练副本 F_c', '基座副本 · 输入 x + Z(c)'], ['mid', 468, 110, 'zero-conv W₂', '零初始化']];
  r1.forEach(([role, x, w, t, s]) => {
    body.push(card(UID, role, x, 64, w, 48, 8));
    body.push(cTitle(x + w / 2, 84, t, 10.5, 'middle'));
    body.push(cSub(x + w / 2, 100, s, 8.5, 'middle', false));
  });
  [[136, 160], [270, 294], [444, 468]].forEach(([a, b], i) => {
    body.push(edge([a, 88], [b, 88], { pulse: true, dur: 1.4, delay: i * 0.25, uid: UID, eid: i }));
    body.push(arrowHead(b, 88, 1, 0));
  });
  body.push(cap(536, 132, 'W₂ = 0 ⇒ 输出恒零', { size: 9, color: 'var(--seal-deep)' }));

  body.push(card(UID, 'warm', 36, 160, 100, 48, 8));
  body.push(cTitle(86, 180, '输入 x', 10.5, 'middle'));
  body.push(cSub(86, 196, '基座输入', 8.5, 'middle', false));
  body.push(card(UID, 'cool2', 160, 160, 200, 48, 8));
  body.push(cTitle(260, 180, '基座 F（冻结 Θ）', 11, 'middle'));
  body.push(cSub(260, 196, '预训练权重一行不动', 8.5, 'middle', false));
  // x 同时喂进基座与副本（式 4：F_c(x + Z(c))）
  body.push(edge([136, 184], [160, 184], { pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 10 }));
  body.push(arrowHead(160, 184, 1, 0));
  body.push(`<path class="dia-edge" d="M 86 160 V 136 H 369 V 112"/>`);
  body.push(arrowHead(369, 112, 0, -1));
  body.push(easePulse('M 86 160 V 136 H 369 V 112', 0.5, 2.2));
  body.push(cap(150, 130, 'x 也喂进副本（式 4 的加法）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge" d="M 523 112 V 140 H 420 V 175"/>`);
  body.push(arrowHead(420, 175, 0, 1));
  body.push(easePulse('M 523 112 V 140 H 420 V 175', 0.8, 2.0));
  body.push(edge([360, 184], [411, 184], { uid: UID, eid: 8, arrow: false }));
  body.push(`<circle cx="420" cy="184" r="9" fill="var(--paper-raised)" stroke="var(--ink-soft)" stroke-width="1.3"/>`);
  body.push(`<text class="dia-mono" x="420" y="189" text-anchor="middle" font-size="13" fill="var(--ink)">+</text>`);
  body.push(edge([429, 184], [468, 184], { pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 9 }));
  body.push(arrowHead(468, 184, 1, 0));
  body.push(card(UID, 'ok', 468, 160, 150, 48, 8));
  body.push(cTitle(543, 180, '输出 y', 11, 'middle'));
  body.push(cSub(543, 196, '起点 = 基座输出（式 4）', 8.5, 'middle', false));

  body.push(card(UID, 'panel', 36, 232, 648, 84, 10));
  body.push(row2(52, 256, 616, '门先开：∂Z/∂W = u ≠ 0、∂Z/∂b = 1', '副本随机初始化保证 u ≠ 0', { rsize: 9 }));
  body.push(row2(52, 280, 616, '支路后动：流进 Θ_c 与内层 W₁ 的梯度要乘 W₂', '第一步严格为零', { rsize: 9, hot: true }));
  body.push(cap(52, 304, '训练顺序被自动排好：先学「门开多大」，再学「门里给什么」', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 330, 648, '同一原则的三个实例：adaLN-Zero（调制 MLP 末层）、zero-conv（支路两端）、LoRA（右因子 B = 0）—— 起点即原模型'));

  return scene(720, 372, body, { label: 'ControlNet 支路：条件图经零初始化 W₁ 与输入 x 相加后进可训练副本（式 4），副本输出经零初始化 W₂ 加回冻结基座的残差；x 同时喂进基座；起点 W₂ 为零输出恒零，门处梯度非零先开、流进副本的梯度为零后动' }).svg();
}

/* ============================================================
 * 9.4 §3（afterHeading）— Plücker 射线几何与 6 通道
 * ============================================================ */
function pluckerRays() {
  const UID = 'p9w';
  const body = [stdDefs(UID)];
  body.push(head('Plücker 射线：每个像素一条射线，6 个通道装下方向与位置'));

  body.push(card(UID, 'panel', 36, 56, 380, 180, 10));
  // 几何：光心 o、射线方向 d、世界原点 O 到射线的垂距 = ‖o×d‖
  body.push(`<rect x="136" y="96" width="28" height="20" rx="4" fill="url(#${UID}-cool2)" stroke="#9fb0c6" stroke-width="1"/>`);
  body.push(cap(150, 88, '相机光心 o_f', { size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge strong" d="M 150 110 L 380 149"/>`);
  body.push(arrowHead(380, 149, 1, 0.17));
  body.push(easePulse('M 150 110 L 380 149', 0.2, 2.2, 3.4));
  body.push(cap(196, 168, 'd：单位方向（不含平移）', { size: 9 }));
  body.push(`<circle cx="330" cy="210" r="3.5" fill="var(--ink)"/>`);
  body.push(cap(330, 228, '世界原点 O', { size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 341 143 L 330 210"/>`);
  body.push(cap(346, 182, 'o×d', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 212, '射线上任取一点 q = o + λd，moment 不变', { size: 9, color: 'var(--ink-faint)' }));

  body.push(card(UID, 'panel', 436, 56, 248, 180, 10));
  body.push(cTitle(452, 78, '6 通道 dense map', 11.5));
  ['d_x', 'd_y', 'd_z'].forEach((t, i) => {
    body.push(card(UID, 'cool', 452 + i * 72, 92, 64, 30, 6));
    body.push(cSub(484 + i * 72, 111, t, 9.5, 'middle'));
  });
  body.push(cSub(452, 140, '方向 3 通道：旋转落在这里', 9, 'start', false));
  ['m_x', 'm_y', 'm_z'].forEach((t, i) => {
    body.push(card(UID, 'seal', 452 + i * 72, 150, 64, 30, 6));
    body.push(cSub(484 + i * 72, 169, t, 9.5, 'middle'));
  });
  body.push(cSub(452, 198, 'moment 3 通道：平移落在这里', 9, 'start', false));
  body.push(cSub(452, 222, 'm = o × d，与 latent 网格逐位对齐', 8.5, 'start', false));

  body.push(cap(36, 258, '‖o×d‖ 恰为世界原点到射线的距离；相机停在原点时所有射线过原点，moment 分量全零 —— 偏离原点后才携带信息', { size: 10 }));
  body.push(cap(36, 276, '旋转与平移分置两半 ⇒ 推拉的平移量与环绕的旋转量在条件空间里可区分、可复合', { size: 10, color: 'var(--ink-faint)' }));
  body.push(cap(36, 294, 'CameraCtrl：Plücker 图序列经独立相机编码器注入基座，不动基座权重（与 §2 同一原则）', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 310, body, { label: 'Plücker 射线几何：相机光心 o 沿单位方向 d 的射线，世界原点到射线的垂距等于 o 叉 d 的模；六通道 dense map 前三为方向后三为 moment，与 latent 网格逐位对齐' }).svg();
}

/* ============================================================
 * 9.4 §5（afterHeading）— inversion 与 null-text 两个场
 * ============================================================ */
function inversionNulltext() {
  const UID = 'p9x';
  const body = [stdDefs(UID)];
  body.push(head('反演与再生成走的是两个场：null-text 逐步把偏差吸收掉'));

  body.push(card(UID, 'panel', 36, 52, 648, 176, 10));
  body.push(cap(80, 74, '数据端 x₀', { size: 9.5, anchor: 'middle' }));
  body.push(cap(640, 74, '噪声端 x_T', { size: 9.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="80" y1="100" x2="640" y2="100"/>`);
  body.push(arrowHead(648, 100, 1, 0));
  body.push(easePulse('M 80 100 H 640', 0.2, 3.0));
  body.push(cap(360, 92, '反演：w = 1，存下 pivot 轨迹 {x_t*}（式 7）', { size: 9.5, anchor: 'middle' }));
  const wav = 'M 640 190 C 520 202, 400 176, 280 194 C 200 204, 140 186, 80 190';
  body.push(`<path class="dia-edge strong" d="${wav}" stroke="var(--seal)" stroke-opacity="0.75"/>`);
  body.push(arrowHead(80, 190, -1, 0));
  body.push(easePulse(wav, 0.6, 3.0));
  body.push(cap(360, 166, '再生成：w > 1 的引导场，轨迹系统性偏离', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  [220, 500].forEach((x, i) => {
    const y2 = [197, 196][i];
    body.push(`<path d="M ${x} 104 V ${y2}" fill="none" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3" opacity="0.7"/>`);
    body.push(`<circle cx="${x}" cy="${y2}" r="3" fill="var(--seal)"/>`);
  });
  body.push(cap(640, 216, '编辑时 x_T 与 {∅_t} 不变，只把 c 换成目标 prompt c′', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(cap(36, 250, '∅_t 是条件空间里每步一个的自由偏置，恰好吸收「引导场 vs 反演场」在该步的残差 —— 不碰权重、不碰轨迹（式 9）', { size: 10 }));
  body.push(card(UID, 'panel', 36, 264, 648, 56, 8));
  body.push(row2(52, 286, 616, '代价：inversion K 步 + 每步小内循环 + 再生成 K 步', '全部按视频的 N 计费（练习 4）'));
  body.push(cap(52, 308, '零训练、逐样本付费 —— 与 §6 权重侧路线（一次训练、多次复用）互补', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 334, 648, '误差经 Jacobian 复合（式 8）：full 3D 下局部误差下一步扩散到全部 token，时间维表现为闪烁与漂移'));

  return scene(720, 376, body, { label: '视频编辑两条轨迹：上排 w=1 反演存 pivot，下排 w>1 再生成系统性偏离，虚线为逐步优化空条件 embedding 吸收的残差；代价为反演加逐步优化加再生成全部按视频 token 数计费' }).svg();
}

/* ============================================================
 * 9.4 §7（block 1）— keyframe 链
 * ============================================================ */
function keyframeChain() {
  const UID = 'p9y';
  const body = [stdDefs(UID)];
  body.push(head('keyframe 链：段间只经一张接口帧传一致性'));

  const nodes = [
    ['warm', 36, 44, 'I₁', ''], ['cool', 104, 140, '段 1 生成', 'p(V₁ | I₁, c₁)'],
    ['mid', 268, 48, 'V₁', ''], ['warm', 340, 44, 'I₂', ''],
    ['cool', 408, 140, '段 2 生成', 'p(V₂ | I₂, c₂)'], ['mid', 572, 48, 'V₂', ''],
  ];
  nodes.forEach(([role, x, w, t, s]) => {
    body.push(card(UID, role, x, 88, w, 56, 8));
    body.push(cTitle(x + w / 2, s ? 110 : 120, t, s ? 11 : 12, 'middle', !s));
    if (s) body.push(cSub(x + w / 2, 128, s, 8.5, 'middle'));
  });
  const gaps = [[80, 104], [244, 268], [316, 340], [384, 408], [548, 572]];
  gaps.forEach(([a, b], i) => {
    body.push(edge([a, 116], [b, 116], { pulse: true, dur: 1.5, delay: i * 0.28, uid: UID, eid: i }));
    body.push(arrowHead(b, 116, 1, 0));
  });
  body.push(cap(328, 80, 'last(Dec(V₁))', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge([620, 116], [650, 116], { dash: true, arrow: false, uid: UID, eid: 9 }));
  body.push(cap(666, 121, '…', { mono: true, size: 14, anchor: 'middle' }));

  body.push(`<path class="dia-edge" d="M 174 144 V 158"/>`);
  body.push(`<path class="dia-edge" d="M 362 144 V 158"/>`);
  body.push(cap(174, 174, '首尾帧接口（§1.4）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(362, 174, '或独立 T2I：硬切镜头', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 206, '段间无 attention：不在关键帧里的信息（身份细节、光照、画风）可以逐段漂移，且沿链复合（与 9.3 exposure bias 同族）', { size: 10 }));
  body.push(cap(36, 224, '成本可加：总成本 = 各段之和，无跨段二次项；独立关键帧的段可全部并行', { size: 10, color: 'var(--ink-faint)' }));

  return scene(720, 240, body, { label: 'keyframe 链：每段以关键帧与镜头 prompt 独立生成，上一段末帧经 VAE decode 作下一段首帧，或独立 T2I 图形成硬切镜头' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '09-video-generation/01-video-vae', replacesBlock: 0, title: '像素 ⇄ latent 全链：V → μ,σ → z → V̂', svg: videoVaeChain },
  { slug: '09-video-generation/01-video-vae', replacesBlock: 1, title: 'k_t = 3 时间卷积：对称补零会读到未来，因果补零只向过去看', svg: causalPadding },
  { slug: '09-video-generation/01-video-vae', afterHeading: /^## 3\. 典型配置与 token 数/, title: '时长翻倍，attention 代价翻四倍', svg: vaeDurationCost },
  { slug: '09-video-generation/01-video-vae', afterHeading: /^## 5\. 压缩率的边界/, title: '六档消融：撞墙的是 token 密度 τs²，不是 R', svg: compressionWall },
  { slug: '09-video-generation/01-video-vae', afterHeading: /^## 6\. 实例/, title: '720p 全链路：存储缩 46×，算力仍在 PFLOPs 级', svg: memoryLedger },
  { slug: '09-video-generation/02-spatiotemporal-dit', replacesBlock: 0, title: 'spacetime patchify：网格翻译成序列，几乎不算力', svg: spacetimePatchify },
  { slug: '09-video-generation/02-spatiotemporal-dit', afterHeading: /^### 2\.5 /, title: '二次项占 91%：单步 82.3 PFLOPs 怎么堆出来', svg: wanFullBlockCost },
  { slug: '09-video-generation/02-spatiotemporal-dit', afterHeading: /^## 3\. CogVideoX/, title: 'expert adaLN：attention 共享、调制按模态分', svg: expertAdaln },
  { slug: '09-video-generation/02-spatiotemporal-dit', replacesBlock: 1, title: 'HunyuanVideo：前 20 层双流，后 40 层共享', svg: hunyuanStreams },
  { slug: '09-video-generation/02-spatiotemporal-dit', replacesBlock: 2, title: 'Wan 一个 block：三个子层各写回残差', svg: wanBlock },
  { slug: '09-video-generation/02-spatiotemporal-dit', replacesBlock: 3, title: 'SNR-split MoE：阈值处切换，全程只一次', svg: snrSplitMoe },
  { slug: '09-video-generation/02-spatiotemporal-dit', replacesBlock: 4, title: '64 个旋转对怎么分给 t/h/w 三轴', svg: ropeBands },
  { slug: '09-video-generation/02-spatiotemporal-dit', afterHeading: /^## 9\. 分辨率/, title: '五个桶单步成本差 63 倍：课程从低桶起步', svg: bucketing },
  { slug: '09-video-generation/03-training-and-acceleration', afterHeading: /^### 1\.1 /, title: 'T2I 权重初始化的三条兼容条件', svg: jointTrain },
  { slug: '09-video-generation/03-training-and-acceleration', afterHeading: /^## 2\. 视频 CFG/, title: '视频 CFG：每步两次前向，成本翻倍', svg: videoCfg },
  { slug: '09-video-generation/03-training-and-acceleration', replacesBlock: 0, title: 'CausVid：双向教师出 score，因果学生被拉回数据分布', svg: causvidAsym },
  { slug: '09-video-generation/03-training-and-acceleration', replacesBlock: 1, title: '流式双层循环：chunk 自回归 × 4 步退火', svg: streamLoop },
  { slug: '09-video-generation/03-training-and-acceleration', replacesBlock: 2, title: 'Diffusion Forcing：两个角点统一在同一目标里', svg: dfConfigSpace },
  { slug: '09-video-generation/03-training-and-acceleration', afterHeading: /^## 6\. Self-Forcing/, title: 'Self-Forcing：训练测度 = 部署测度', svg: selfForcing },
  { slug: '09-video-generation/03-training-and-acceleration', afterHeading: /^## 8\. 长视频三路线/, title: '长视频三路线：分钟级 context 扩展不可行', svg: longVideoRoutes },
  { slug: '09-video-generation/04-control-and-editing', replacesBlock: 0, title: 'I2V 输入：36 = 16 + 16 + 4', svg: i2vConcat },
  { slug: '09-video-generation/04-control-and-editing', afterHeading: /^## 2\. ControlNet/, title: 'zero-conv：门先开、支路后动', svg: zeroConvGate },
  { slug: '09-video-generation/04-control-and-editing', afterHeading: /^## 3\. 相机控制/, title: 'Plücker 射线：6 通道装下方向与位置', svg: pluckerRays },
  { slug: '09-video-generation/04-control-and-editing', afterHeading: /^## 5\. 视频编辑/, title: '反演与再生成是两个场：∅_t 逐步吸收偏差', svg: inversionNulltext },
  { slug: '09-video-generation/04-control-and-editing', replacesBlock: 1, title: 'keyframe 链：段间只经接口帧传一致性', svg: keyframeChain },
];