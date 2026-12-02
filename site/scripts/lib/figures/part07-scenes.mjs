// Part 7（07-diffusion-image-generation）场景图：替换各章无语言围栏 ASCII 块
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 part01.mjs。
// part07.mjs 的 5 张插入式签名图（噪声日程/SDE-ODE 轨迹/CFG 几何/路径几何/MMDiT 矩阵）不动，
// 本模块画各章 ASCII 原块的内容。数字、shape、机制措辞全部取自对应章节原文。

import { scene, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影（视觉语言基准 gpu-p02.mjs / part06.mjs）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 12) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 角色 → 暖→冷 ramp 渐变与描边
const ROLE_GRADS = [
  ['data', '#f7edde', '#f0e1c8'], ['proj', '#ecf0f6', '#dfe6ef'],
  ['attn', '#f6e9e5', '#efd9d2'], ['norm', '#ecf2ec', '#dfe9df'],
  ['cache', '#eef1f4', '#e2e7ec'], ['op', '#f4f0e3', '#ece4d0'],
  ['plain', '#fbf7ef', '#f4ecdd'],
];
const ROLE_STROKE = { data: '#cbb98d', proj: '#aebcd2', attn: '#cf9d92', norm: '#a9bfa9', cache: '#9fb0c6', op: '#cbb98d', plain: '#c6c0af' };

// 渐变节点卡：与 kit node() 同端口/同文字布局，边连线照常工作
const gnode = (UID, { id, x, y, w, h = 64, role = 'plain', title, sub, mono = false, titleSize = 14.5, subSize }) => {
  const cx = x + w / 2;
  const stroke = ROLE_STROKE[role] ?? '#c6c0af';
  let svg = gradCard(UID, role, x, y, w, h, stroke);
  if (title) svg += `<text class="dia-title${mono ? ' dia-mono' : ''}" x="${cx}" y="${sub ? y + h / 2 - 4 : y + h / 2 + 5}" text-anchor="middle" font-size="${titleSize}">${title}</text>`;
  if (sub) svg += `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${cx}" y="${y + h / 2 + 16}" text-anchor="middle"${subSize ? ` font-size="${subSize}"` : ''}>${sub}</text>`;
  return { id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h], svg };
};

// 朱砂 callout / 纸面汇总条（设计化注记取代密集 monospace dump）
const sealCallout = (x, y, w, text, h = 26, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });
const sumBar = (x, y, w, text, h = 26, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { mono: true, size, weight: '650', color: 'var(--ink)' });

// 缓动脉冲（spline 配速），引用页面级固定 PULSE_GRAD_ID；reduced-motion 由 CSS 隐藏 dia-pulse
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;

// 实心小三角箭头：尖端 (x,y)，运动方向单位向量 (ux,uy)
const tri = (x, y, ux, uy, s = 7, fill = 'var(--ink-soft)') => {
  const px = -uy, py = ux;
  const bx = x - s * ux, by = y - s * uy, w = s * 0.42;
  return (
    `<polygon points="${x.toFixed(1)},${y.toFixed(1)} ${(bx + w * px).toFixed(1)},${(by + w * py).toFixed(1)} ` +
    `${(bx - w * px).toFixed(1)},${(by - w * py).toFixed(1)}" fill="${fill}"/>`
  );
};

/* ============================================================
 * 7.1 §8 — 本 Part 章节地图（block 0）
 * 原文：7.1 → {7.2, 7.5}；6.3 已备 latent/tokenizer → 7.6；7.2 → 7.3 ← 7.5；
 *       7.3 → 7.4；{7.4, 7.6} → 7.7 收口。依赖序即写作与阅读序。
 * ============================================================ */
function chapterMap() {
  const UID = 'p7map';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  const m71 = add(gnode(UID, { id: 'm71', x: 275, y: 16, w: 170, h: 42, role: 'attn', title: '7.1 家族地图（本章）', titleSize: 12.5 }));

  body.push(zone({ x: 24, y: 76, w: 240, h: 330, label: '推导链' }));
  const m72 = add(gnode(UID, { id: 'm72', x: 44, y: 104, w: 200, h: 58, role: 'proj', title: '7.2 DDPM 完整推导', sub: '前向闭式 · ELBO → L_simple', titleSize: 12.5, subSize: 10 }));
  const m73 = add(gnode(UID, { id: 'm73', x: 44, y: 212, w: 200, h: 58, role: 'proj', title: '7.3 Score 与 SDE/ODE', sub: 'DSM 等价 · PF-ODE · 精确似然', titleSize: 12.5, subSize: 10 }));
  const m74 = add(gnode(UID, { id: 'm74', x: 44, y: 320, w: 200, h: 58, role: 'proj', title: '7.4 采样器与 Guidance', sub: 'DDIM · CFG · solver · 蒸馏族', titleSize: 12.5, subSize: 10 }));
  body.push(cap(40, 398, '离散（DDPM）→ 连续（SDE/ODE）→ 采样成本', { size: 9.5 }));

  const m75 = add(gnode(UID, { id: 'm75', x: 310, y: 104, w: 200, h: 58, role: 'proj', title: '7.5 Flow Matching', sub: 'conditional FM · 线性路径', titleSize: 12.5, subSize: 10 }));

  body.push(zone({ x: 500, y: 16, w: 212, h: 194, label: '工作空间与架构' }));
  const m63 = add(gnode(UID, { id: 'm63', x: 516, y: 48, w: 180, h: 32, role: 'cache', title: '6.3 latent / tokenizer（已备）', mono: true, titleSize: 10.5 }));
  const m76 = add(gnode(UID, { id: 'm76', x: 516, y: 104, w: 180, h: 58, role: 'proj', title: '7.6 LDM / DiT / MMDiT', sub: 'latent 空间 · 条件化 · 架构', titleSize: 12, subSize: 10 }));

  const m77 = add(gnode(UID, { id: 'm77', x: 230, y: 424, w: 320, h: 52, role: 'data', title: '7.7 T2I 系统与 AR 生图（收口）', sub: 'SD3 / SDXL / Imagen · LlamaGen / VAR / MaskGIT', titleSize: 12.5, subSize: 10 }));

  // 依赖流（脉冲方向 = 阅读序）
  body.push(edge(m71, m72, { nodes, portFrom: m71.bottom, portTo: m72.top, pulse: true, dur: 2.2, uid: UID, eid: 0 }));
  body.push(edge(m71, m75, { nodes, portFrom: m71.bottom, portTo: m75.top, pulse: true, dur: 2.2, delay: 0.3, uid: UID, eid: 1 }));
  body.push(edge(m63, m76, { nodes, portFrom: m63.bottom, portTo: m76.top, dash: true, uid: UID, eid: 2 }));
  body.push(edge(m72, m73, { nodes, portFrom: m72.bottom, portTo: m73.top, pulse: true, dur: 2.2, delay: 0.5, uid: UID, eid: 3 }));
  body.push(edge(m75, [214, 212], { nodes, portFrom: m75.bottom, pulse: true, dur: 2.6, delay: 0.7, uid: UID, eid: 4 }));
  body.push(edge(m73, m74, { nodes, portFrom: m73.bottom, portTo: m74.top, pulse: true, dur: 2.2, delay: 0.9, uid: UID, eid: 5 }));
  body.push(edge(m74, [320, 424], { nodes, portFrom: m74.bottom, pulse: true, dur: 2.6, delay: 1.1, uid: UID, eid: 6 }));
  body.push(edge(m76, [500, 424], { nodes, portFrom: m76.bottom, pulse: true, dur: 3.0, delay: 1.1, uid: UID, eid: 7 }));

  body.push(cap(40, 496, '依赖序即阅读序：7.2 → 7.3 → 7.4 推导链；7.5 第二套参数化汇入 7.3；6.3 → 7.6 给空间与架构；7.7 系统收口', { size: 11 }));

  return scene(720, 512, body, { label: 'Part 7 章节依赖地图：7.2 到 7.4 推导链、7.5 汇入、6.3 到 7.6、7.7 收口' }).svg();
}

/* ============================================================
 * 7.2 §1 — 前向 q 链 / 反向 p_θ 链 + 跳步直达（block 0）
 * 原文：q(x_t|x_{t-1}) = N(√α_t·x_{t-1}, β_t·I)；p_θ(x_{t-1}|x_t) = N(μ_θ(x_t,t), σ_t²·I)；
 *       q(x_t|x_0) = N(√ᾱ_t·x_0, (1−ᾱ_t)·I)（式 5）；训练并行、采样串行，T = 1000。
 * ============================================================ */
function ddpmChain() {
  const UID = 'p7chain';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  body.push(cap(36, 30, '前向 q（固定，无参数）：q(x_t | x_{t−1}) = N(√α_t · x_{t−1},  β_t · I)', { mono: true, size: 11 }));

  const Y = 104, H = 46;
  const x0 = add(gnode(UID, { id: 'x0', x: 36, y: Y, w: 84, h: H, role: 'data', title: 'x_0', mono: true }));
  const x1 = add(gnode(UID, { id: 'x1', x: 168, y: Y, w: 72, h: H, role: 'plain', title: 'x_1', mono: true }));
  const x2 = add(gnode(UID, { id: 'x2', x: 288, y: Y, w: 72, h: H, role: 'plain', title: 'x_2', mono: true }));
  const xd = add(gnode(UID, { id: 'xd', x: 396, y: Y, w: 56, h: H, role: 'plain', title: '···', mono: true }));
  const xT1 = add(gnode(UID, { id: 'xT1', x: 488, y: Y, w: 84, h: H, role: 'plain', title: 'x_{T−1}', mono: true, titleSize: 12 }));
  const xT = add(gnode(UID, { id: 'xT', x: 620, y: Y, w: 84, h: H, role: 'cache', title: 'x_T', sub: '≈ N(0, I)', mono: true, subSize: 10 }));

  // 跳步直达（式 5）：x_0 → x_t 闭式，弧形虚线
  const jump = 'M 78 104 C 200 60, 420 60, 530 104';
  body.push(`<path class="dia-edge dash" d="${jump}"/>`);
  body.push(tri(530, 102, 0.55, 0.83, 7));
  body.push(pathPulse(jump, { dur: 3.6, uid: UID, r: 3.6 }));
  body.push(cap(304, 50, '跳步直达（§2.2）：q(x_t | x_0) = N(√ᾱ_t · x_0, (1−ᾱ_t) · I)（式 5）', { mono: true, size: 10, anchor: 'middle' }));

  // 前向 q 边（脉冲 = 加噪方向）
  const chain = [x0, x1, x2, xd, xT1, xT];
  for (let i = 0; i < chain.length - 1; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 2.0, delay: i * 0.35, uid: UID, eid: `q${i}` }));
    const mx = (chain[i].x + chain[i].w + chain[i + 1].x) / 2;
    body.push(cap(mx, Y - 10, 'q', { mono: true, size: 9.5, anchor: 'middle' }));
  }

  // 反向 p_θ 弧（下凸，方向右 → 左 = 去噪生成）
  for (let i = 1; i < chain.length; i++) {
    const a = chain[i], b = chain[i - 1];
    const ax = a.x + a.w / 2, bx = b.x + b.w / 2, yb = Y + H;
    const d = `M ${ax} ${yb} C ${ax} ${yb + 30}, ${bx} ${yb + 30}, ${bx} ${yb + 2}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(tri(bx, yb + 1, 0, -1, 6));
    body.push(pathPulse(d, { dur: 2.8, delay: i * 0.3, uid: UID, r: 3.6 }));
    body.push(cap((ax + bx) / 2, yb + 26, 'p_θ', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  }
  body.push(cap(36, 214, '反向 p_θ（学习）：p_θ(x_{t−1} | x_t) = N(μ_θ(x_t, t), σ_t² · I)（式 10）— 采样串行 T = 1000 步', { mono: true, size: 11, color: 'var(--seal-deep)' }));

  body.push(cap(78, 248, '数据端 t = 0', { size: 10.5, anchor: 'middle' }));
  body.push(cap(704, 248, '噪声端 t = T（连续记号 t = 1）', { size: 10.5, anchor: 'end' }));

  // 不对称：训练并行 vs 采样串行
  body.push(zone({ x: 36, y: 264, w: 316, h: 62 }));
  body.push(cap(52, 288, '训练：x_0 与 t 一步合成 x_t（式 6）', { size: 11 }));
  body.push(cap(52, 307, '任意 t 并行采出 —— 类似 1.1 teacher forcing', { size: 10.5 }));
  body.push(zone({ x: 368, y: 264, w: 316, h: 62 }));
  body.push(cap(384, 288, '采样：x_T 起 ancestral T 步串行（式 10）', { size: 11 }));
  body.push(cap(384, 307, '每步一次网络评估 = 1000 次 NFE（→ 7.4 整章）', { size: 10.5 }));

  return scene(720, 344, body, { label: 'DDPM 前向加噪链与反向去噪链：跳步直达使训练并行、采样串行' }).svg();
}

/* ============================================================
 * 7.2 §4.4 — 训练循环 vs 采样循环（block 1）
 * 原文：训练 = repeat{x_0 ~ p_data；t ~ Uniform{1..T}；ε ~ N(0,I)；x_t = √ᾱx_0+√(1−ᾱ)ε（式 6）；
 *       对 ‖ε−ε_θ(x_t,t)‖² 一步梯度下降} until 收敛；
 *       采样 = x_T ~ N(0,I)；for t=T..1：z ~ N(0,I)（t=1 时 z=0）；x_{t-1} = (1/√α_t)(x_t
 *       − β_t/√(1−ᾱ_t)·ε_θ(x_t,t)) + σ_t·z（式 10)(18)）；return x_0。
 * ============================================================ */
function ddpmTrainSample() {
  const UID = 'p7ts';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  /* ---- 左：训练（并行）---- */
  body.push(zone({ x: 20, y: 44, w: 336, h: 244, label: '训练（ε-参数化 + L_simple）— 并行' }));
  const sx0 = add(gnode(UID, { id: 'sx0', x: 36, y: 84, w: 88, h: 36, role: 'data', title: 'x_0 ~ p_data', mono: true, titleSize: 10 }));
  const st = add(gnode(UID, { id: 'st', x: 132, y: 84, w: 88, h: 36, role: 'plain', title: 't ~ U{1..T}', mono: true, titleSize: 10 }));
  const seps = add(gnode(UID, { id: 'seps', x: 228, y: 84, w: 88, h: 36, role: 'plain', title: 'ε ~ N(0, I)', mono: true, titleSize: 10 }));
  const comp = add(gnode(UID, { id: 'comp', x: 126, y: 148, w: 116, h: 44, role: 'op', title: '合成 x_t（式 6）', titleSize: 11 }));
  const enet = add(gnode(UID, { id: 'enet', x: 36, y: 216, w: 120, h: 46, role: 'attn', title: 'ε_θ(x_t, t)', sub: '一次前向', mono: true, titleSize: 11.5, subSize: 10 }));
  const loss = add(gnode(UID, { id: 'loss', x: 216, y: 216, w: 124, h: 46, role: 'attn', title: '‖ε − ε_θ‖²', sub: '一步梯度下降', mono: true, titleSize: 11.5, subSize: 10 }));

  body.push(edge(sx0, [155, 148], { nodes, portFrom: sx0.bottom, pulse: true, dur: 1.6, uid: UID, eid: 't0' }));
  body.push(edge(st, [184, 148], { nodes, portFrom: st.bottom, pulse: true, dur: 1.6, delay: 0.15, uid: UID, eid: 't1' }));
  body.push(edge(seps, [213, 148], { nodes, portFrom: seps.bottom, pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 't2' }));
  body.push(edge(comp, enet, { nodes, portFrom: comp.bottom, portTo: enet.top, pulse: true, dur: 1.6, delay: 0.5, uid: UID, eid: 't3' }));
  body.push(edge(enet, loss, { nodes, pulse: true, dur: 1.6, delay: 0.7, uid: UID, eid: 't4' }));
  body.push(edge(seps, [278, 216], { nodes, portFrom: seps.bottom, dash: true, uid: UID, eid: 't5' }));
  // repeat 回路（虚线）：loss → 回到采样源
  const loopT = 'M 278 262 L 278 281 L 80 281 L 80 124';
  body.push(`<path class="dia-edge dash" d="${loopT}"/>`);
  body.push(tri(80, 124, 0, -1, 6));
  body.push(cap(182, 273, 'repeat … until 收敛（式 26 直译）', { mono: true, size: 9.5, anchor: 'middle' }));

  /* ---- 右：采样（串行）---- */
  body.push(zone({ x: 364, y: 44, w: 336, h: 244, label: '采样（ancestral，T 步串行）' }));
  const xT = add(gnode(UID, { id: 'xT', x: 382, y: 84, w: 100, h: 40, role: 'cache', title: 'x_T ~ N(0, I)', mono: true, titleSize: 10 }));
  const sen = add(gnode(UID, { id: 'sen', x: 382, y: 158, w: 110, h: 48, role: 'attn', title: 'ε_θ(x_t, t)', sub: '1 次 NFE / 步', mono: true, titleSize: 11, subSize: 10 }));
  const upd = add(gnode(UID, { id: 'upd', x: 548, y: 158, w: 136, h: 48, role: 'op', title: 'x_{t−1} 更新', sub: '式 (10)(18)', mono: true, titleSize: 11.5, subSize: 10 }));
  const zz = add(gnode(UID, { id: 'zz', x: 548, y: 232, w: 136, h: 34, role: 'plain', title: 'z ~ N(0,I)（t=1 时 z=0）', mono: true, titleSize: 9.5 }));
  const x0o = add(gnode(UID, { id: 'x0o', x: 596, y: 84, w: 96, h: 40, role: 'data', title: 'return x_0', mono: true, titleSize: 10.5 }));

  body.push(edge(xT, sen, { nodes, portFrom: xT.bottom, portTo: sen.top, pulse: true, dur: 1.8, uid: UID, eid: 's0' }));
  body.push(edge(sen, upd, { nodes, pulse: true, dur: 1.8, delay: 0.25, uid: UID, eid: 's1' }));
  body.push(edge(zz, upd, { nodes, portFrom: zz.top, portTo: upd.bottom, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 's2' }));
  // 串行回路：x_{t−1} → 下一步的 x_t
  const loopS = 'M 612 158 C 612 122, 462 118, 452 154';
  body.push(`<path class="dia-edge strong" d="${loopS}"/>`);
  body.push(tri(452, 155, -0.18, 0.98, 6));
  body.push(pathPulse(loopS, { dur: 2.2, delay: 0.7, uid: UID, r: 3.6 }));
  body.push(cap(534, 116, 't ← t−1 · 重复 T 次', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(edge(upd, x0o, { nodes, portFrom: [646, 158], portTo: x0o.bottom, pulse: true, dur: 1.8, delay: 1.0, uid: UID, eid: 's3' }));
  body.push(cap(668, 146, 't=1 后', { size: 9, anchor: 'middle' }));

  body.push(cap(24, 316, '训练三行核心 = 抽 t、采样式合成 x_t、MSE 回归 ε —— 简单到不像 1000 层模型的目标函数', { size: 11 }));
  body.push(cap(24, 334, '采样每步一次网络评估：T = 1000 次 NFE —— 7.4 的全部采样器与蒸馏工作都在砍这项成本', { size: 11 }));

  return scene(720, 350, body, { label: 'DDPM 训练循环（并行合成监督）与采样循环（T 步串行）对照' }).svg();
}

/* ============================================================
 * 7.2 §5.3 — ε_θ 的 I/O 契约：U-Net 下-上采样 + skip（block 2）
 * 原文：x_t [B,3,32,32] 与 t [B]（sinusoidal embedding）进 U-Net → ε_θ(x_t,t) 同 shape；
 *       down 32²→16²→8²→4²（ResBlock×N，每块注入 t）；mid ResBlock+self-attn；up 4²→…→32²（skip 拼接）。
 * ============================================================ */
function unetContract() {
  const UID = 'p7unet';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  const xt = add(gnode(UID, { id: 'xt', x: 24, y: 56, w: 108, h: 46, role: 'data', title: 'x_t', sub: '[B,3,32,32]', mono: true, subSize: 10 }));
  const tt = add(gnode(UID, { id: 'tt', x: 24, y: 220, w: 108, h: 36, role: 'plain', title: 't  [B]', mono: true, titleSize: 12 }));
  const emb = add(gnode(UID, { id: 'emb', x: 24, y: 272, w: 108, h: 42, role: 'norm', title: 'sinusoidal', sub: 'embedding', mono: true, titleSize: 11, subSize: 10 }));

  body.push(zone({ x: 156, y: 16, w: 436, h: 300, label: 'U-Net（输入输出同 shape 契约）' }));
  // down 列（左）→ mid（底）→ up（右）
  const d32 = add(gnode(UID, { id: 'd32', x: 190, y: 56, w: 84, h: 34, role: 'proj', title: '32²', mono: true, titleSize: 12 }));
  const d16 = add(gnode(UID, { id: 'd16', x: 190, y: 120, w: 84, h: 34, role: 'proj', title: '16²', mono: true, titleSize: 12 }));
  const d8 = add(gnode(UID, { id: 'd8', x: 190, y: 184, w: 84, h: 34, role: 'proj', title: '8²', mono: true, titleSize: 12 }));
  const mid = add(gnode(UID, { id: 'mid', x: 330, y: 236, w: 140, h: 46, role: 'attn', title: 'mid：4²', sub: 'ResBlock + self-attn', mono: true, titleSize: 12, subSize: 9.5 }));
  const u8 = add(gnode(UID, { id: 'u8', x: 500, y: 184, w: 84, h: 34, role: 'proj', title: '8²', mono: true, titleSize: 12 }));
  const u16 = add(gnode(UID, { id: 'u16', x: 500, y: 120, w: 84, h: 34, role: 'proj', title: '16²', mono: true, titleSize: 12 }));
  const u32 = add(gnode(UID, { id: 'u32', x: 500, y: 56, w: 84, h: 34, role: 'proj', title: '32²', mono: true, titleSize: 12 }));

  body.push(edge(xt, d32, { nodes, pulse: true, dur: 1.6, uid: UID, eid: 'i0' }));
  body.push(edge(d32, d16, { nodes, portFrom: d32.bottom, portTo: d16.top, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'd1' }));
  body.push(edge(d16, d8, { nodes, portFrom: d16.bottom, portTo: d8.top, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'd2' }));
  body.push(edge(d8, mid, { nodes, portFrom: d8.bottom, portTo: [360, 236], pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 'd3' }));
  body.push(edge(mid, u8, { nodes, portFrom: [440, 236], portTo: u8.bottom, pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 'u0' }));
  body.push(edge(u8, u16, { nodes, portFrom: u8.top, portTo: u16.bottom, pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'u1' }));
  body.push(edge(u16, u32, { nodes, portFrom: u16.top, portTo: u32.bottom, pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'u2' }));

  // skip 拼接（水平虚线，细节直达）
  const skips = [
    ['d32', 'u32', 73], ['d16', 'u16', 137], ['d8', 'u8', 201],
  ];
  skips.forEach(([a, b, yy], i) => {
    const d = `M 274 ${yy} L 500 ${yy}`;
    body.push(`<path class="dia-edge dash" d="${d}"/>`);
    body.push(tri(498, yy, 1, 0, 6));
    body.push(pathPulse(d, { dur: 2.2, delay: 0.3 + i * 0.3, uid: UID, r: 3.2 }));
  });
  body.push(cap(387, 166, 'skip 拼接：细节直达', { size: 9.5, anchor: 'middle' }));
  body.push(cap(232, 230, 'down：ResBlock × N', { size: 9.5, anchor: 'middle' }));

  const eo = add(gnode(UID, { id: 'eo', x: 600, y: 56, w: 108, h: 46, role: 'attn', title: 'ε_θ(x_t, t)', sub: '[B,3,32,32]', mono: true, titleSize: 11, subSize: 10 }));
  body.push(edge(u32, eo, { nodes, pulse: true, dur: 1.6, delay: 1.4, uid: UID, eid: 'o0' }));

  // t 注入：emb → 每个 ResBlock（汇一条虚线进 mid 区，文字说明）
  const tinj = 'M 132 293 C 220 293, 280 268, 330 262';
  body.push(edge(tt, emb, { nodes, portFrom: tt.bottom, portTo: emb.top, uid: UID, eid: 'e0' }));
  body.push(`<path class="dia-edge dash" d="${tinj}"/>`);
  body.push(pathPulse(tinj, { dur: 2.6, uid: UID, r: 3.2 }));
  body.push(cap(170, 312, 't 经 scale-shift 注入每个 ResBlock（7.6 adaLN 是它的推广）', { size: 9.5 }));

  body.push(cap(24, 340, '同 shape 契约 ⇒ 下-上采样 + skip：细节走 skip 直达，语义在 bottleneck 处理（结构详拆连同 DiT 路线 → 7.6）', { size: 11 }));
  body.push(cap(24, 358, '本章只需要 I/O 契约：x_t 与 ε_θ 同为 [B, C, H, W]；条件只有标量 t（文本等条件的注入机制是 7.6 的主题）', { size: 10.5 }));

  return scene(720, 374, body, { label: 'DDPM U-Net 契约：下采样-上采样加 skip 拼接，t 经 sinusoidal embedding 注入每个 ResBlock' }).svg();
}

/* ============================================================
 * 7.3 §4–§6 — 前向 SDE 与两条反向动力学（block 0）
 * 原文：前向 SDE dx = f dt + g dW（固定无参数，t:0→1），密度演化 Fokker-Planck（式 16）；
 *       反向（采样 t:1→0）唯一未知量 s_θ ≈ ∇log p_t：逆时 SDE（式 17，随机）与 PF-ODE（式 20，确定）。
 * ============================================================ */
function sdeOdeMap() {
  const UID = 'p7sde';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  const x0 = add(gnode(UID, { id: 'x0', x: 30, y: 148, w: 104, h: 52, role: 'data', title: 'x_0', sub: 'p_data', mono: true }));
  const x1 = add(gnode(UID, { id: 'x1', x: 586, y: 148, w: 104, h: 52, role: 'cache', title: 'x_1', sub: '≈ N(0, I)', mono: true }));

  // 前向 SDE：上方拱（t: 0 → 1 加噪）
  const fwd = 'M 82 148 C 82 108, 634 108, 634 148';
  body.push(`<path class="dia-edge strong" d="${fwd}"/>`);
  body.push(pathPulse(fwd, { dur: 3.6, uid: UID }));
  body.push(cap(360, 66, '前向 SDE（固定，无参数）· 加噪 t: 0 → 1：dx = f(x,t) dt + g(t) dW', { mono: true, size: 11, anchor: 'middle' }));
  body.push(cap(360, 86, '密度演化：Fokker-Planck（式 16）—— VP / VE 只是 (f, g) 的选取（式 13/15）', { size: 10, anchor: 'middle' }));

  // 反向动力学分区：两条方程竖排，x_1 右侧扇入、左出汇回 x_0（无交叉）
  body.push(zone({ x: 150, y: 196, w: 420, h: 148, tone: 'seal' }));
  const sde = add(gnode(UID, { id: 'sde', x: 330, y: 214, w: 224, h: 46, role: 'attn', title: '逆时 SDE（式 17）· 随机', sub: 'dx=[f−g²s_θ]dt+g dW̄', mono: true, titleSize: 10.5, subSize: 9.5 }));
  const ode = add(gnode(UID, { id: 'ode', x: 330, y: 282, w: 224, h: 46, role: 'attn', title: 'PF-ODE（式 20）· 确定', sub: 'dx/dt = f − ½g²s_θ', mono: true, titleSize: 10.5, subSize: 9.5 }));

  body.push(edge(x1, sde, { nodes, portFrom: x1.bottom, portTo: sde.right, pulse: true, dur: 2.4, uid: UID, eid: 'r0' }));
  body.push(edge(x1, ode, { nodes, portFrom: [638, 200], portTo: ode.right, pulse: true, dur: 2.4, delay: 0.35, uid: UID, eid: 'r1' }));
  body.push(edge(sde, [100, 200], { nodes, portFrom: sde.left, pulse: true, dur: 2.4, delay: 0.5, uid: UID, eid: 'r2' }));
  body.push(edge(ode, [74, 200], { nodes, portFrom: ode.left, pulse: true, dur: 2.4, delay: 0.85, uid: UID, eid: 'r3' }));

  body.push(cap(166, 234, 'Euler–Maruyama 离散', { size: 9.5 }));
  body.push(cap(166, 248, '≈ DDPM ancestral（7.2）', { size: 9.5 }));
  body.push(cap(166, 300, 'Euler = DDIM σ=0（7.4）', { size: 9.5 }));
  body.push(cap(166, 314, 'Heun / DPM-Solver（7.4）', { size: 9.5 }));
  body.push(cap(166, 338, '反向动力学（采样 t: 1→0）· 唯一未知量 s_θ ≈ ∇log p_t', { mono: true, size: 10 }));

  body.push(cap(24, 366, '整个框架只需要一个网络 s_θ(x, t)，其余全是闭式动力学（§5 合龙）—— §7：同一网络、同一边缘族，', { size: 11 }));
  body.push(cap(24, 384, '全部采样器是这两条方程的不同离散化；PF-ODE 另给精确似然：散度积分（式 23）', { size: 11 }));

  return scene(720, 398, body, { label: 'score-SDE 全景：前向 SDE 加噪，反向走逆时 SDE 或 PF-ODE，唯一未知量是 score' }).svg();
}

/* ============================================================
 * 7.4 §1 — ancestral 采样环：T 步 = T 次 NFE（block 0）
 * 原文：x_T ~ N(0,I)；for t=T..1：ε_θ = 网络前向(x_t,t)（1 次 NFE）；
 *       x̂_0 = (x_t − √(1−ᾱ_t)ε_θ)/√ᾱ_t（Tweedie，7.3 式 10）；z ~ N(0,I)（t=1 时 z=0）；
 *       x_{t-1} = (1/√α_t)(x_t − β_t/√(1−ᾱ_t)ε_θ) + σ_t·z；return x_0。
 * ============================================================ */
function ancestralLoop() {
  const UID = 'p7loop';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  const xT = add(gnode(UID, { id: 'xT', x: 24, y: 120, w: 100, h: 46, role: 'cache', title: 'x_T ~ N(0, I)', mono: true, titleSize: 10 }));

  body.push(zone({ x: 150, y: 36, w: 470, h: 226, label: 'ancestral 采样环（7.2 §4.4）· 每步 1 次 NFE' }));
  const xt = add(gnode(UID, { id: 'xt', x: 176, y: 120, w: 100, h: 48, role: 'data', title: 'x_t', sub: '当前噪声图', mono: true, subSize: 10 }));
  const en = add(gnode(UID, { id: 'en', x: 316, y: 66, w: 140, h: 48, role: 'attn', title: 'ε_θ(x_t, t)', sub: '网络前向 · 1 次 NFE', mono: true, titleSize: 11.5, subSize: 10 }));
  const upd = add(gnode(UID, { id: 'upd', x: 496, y: 118, w: 104, h: 48, role: 'op', title: 'x_{t−1} 更新', sub: '式 (10)(18)', mono: true, titleSize: 11, subSize: 10 }));
  const zz = add(gnode(UID, { id: 'zz', x: 490, y: 202, w: 104, h: 30, role: 'plain', title: 'z ~ N(0, I)', mono: true, titleSize: 10.5 }));
  const tw = add(gnode(UID, { id: 'tw', x: 160, y: 204, w: 196, h: 32, role: 'plain', title: 'x̂_0 = (x_t − √(1−ᾱ_t)·ε_θ) / √ᾱ_t', mono: true, titleSize: 9 }));

  // 环：x_t → ε_θ → 更新 → x_{t−1} 回到 x_t
  body.push(edge(xt, en, { nodes, portFrom: xt.top, portTo: en.left, pulse: true, dur: 1.8, uid: UID, eid: 'l0' }));
  body.push(edge(en, upd, { nodes, portFrom: en.right, portTo: upd.top, pulse: true, dur: 1.8, delay: 0.25, uid: UID, eid: 'l1' }));
  const back = 'M 548 166 C 548 200, 226 200, 226 172';
  body.push(`<path class="dia-edge strong" d="${back}"/>`);
  body.push(tri(226, 172, 0, -1, 6));
  body.push(pathPulse(back, { dur: 2.4, delay: 0.55, uid: UID, r: 3.6 }));
  body.push(cap(387, 186, 't ← t−1 · 重复 T 次（串行）', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(edge(zz, upd, { nodes, portFrom: zz.top, portTo: upd.bottom, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'l2' }));

  // Tweedie 读出（虚线，不进环）
  body.push(edge(en, tw, { nodes, portFrom: en.bottom, portTo: [258, 204], dash: true, uid: UID, eid: 'l3' }));
  body.push(cap(160, 252, 'Tweedie 读出（7.3 式 10）· 不进环', { size: 9 }));

  const x0 = add(gnode(UID, { id: 'x0', x: 624, y: 120, w: 84, h: 46, role: 'data', title: 'return x_0', mono: true, titleSize: 10 }));
  body.push(edge(xT, xt, { nodes, portFrom: xT.right, portTo: xt.left, pulse: true, dur: 1.8, uid: UID, eid: 'l4' }));
  body.push(edge(upd, x0, { nodes, portFrom: upd.right, portTo: x0.left, pulse: true, dur: 1.8, delay: 1.0, uid: UID, eid: 'l5' }));
  body.push(cap(612, 108, 't=1 后出环', { size: 9, anchor: 'middle' }));

  body.push(cap(24, 288, '原生 DDPM = 1000 次串行 NFE：§2 换离散化（DDIM）· §3 换阶数（DPM-Solver）', { size: 11 }));
  body.push(cap(24, 306, '§4 加引导（CFG，每步 2 次 NFE）· §5 换模型（蒸馏族）—— 接口不变：一切只经 ε_θ(x_t, t) 接触模型', { size: 11 }));

  return scene(720, 322, body, { label: 'ancestral 采样环：每步一次网络评估加噪回注，T 步串行，Tweedie 只读出' }).svg();
}

/* ============================================================
 * 7.4 §3.2 — 步数-质量曲线族（block 1）
 * 原文：ancestral 随机在 <100 步误差急升；DDIM η 越小低步数段越好；DPM-Solver K=1/2/3
 *       阶数平移整条曲线（1→2 收益 ≫ 2→3，10–20 NFE 甜区）；蒸馏学生在 1–4 步极左端单独一条。
 * ============================================================ */
function nfeQuality() {
  const UID = 'p7nfe';
  const body = [gradDefs(UID, ROLE_GRADS)];

  // 坐标轴：x = NFE（log10 0..3 → 92..690），y = 质量（上 = 好，36..232）
  body.push(`<line class="dia-edge" x1="92" y1="36" x2="92" y2="232"/>`);
  body.push(tri(92, 32, 0, -1, 7));
  body.push(`<line class="dia-edge" x1="92" y1="232" x2="700" y2="232"/>`);
  body.push(tri(704, 232, 1, 0, 7));
  body.push(cap(56, 46, '质量 ↑', { size: 11, anchor: 'middle' }));
  body.push(cap(700, 268, 'NFE（log 轴）', { mono: true, size: 10, anchor: 'end' }));
  const X = (v) => 92 + (Math.log10(v) / 3) * 598;
  [[1, '1'], [4, '4'], [10, '10'], [50, '50'], [100, '100'], [1000, '1000']].forEach(([v, s]) => {
    body.push(`<line class="dia-edge" x1="${X(v)}" y1="228" x2="${X(v)}" y2="236"/>`);
    body.push(cap(X(v), 250, s, { mono: true, size: 9.5, anchor: 'middle' }));
  });

  // 曲线族（示意形状，非实测描点；右端同网络质量收敛）
  const curves = [
    { d: 'M 291 190 C 360 148, 400 116, 430 102 C 520 82, 600 74, 690 70', cls: 'dia-edge strong', stroke: '#a9a498' },
    { d: 'M 211 186 C 260 160, 280 150, 291 144 C 340 122, 400 104, 690 66', cls: 'dia-edge dash', stroke: '#8b867a' },
    { d: 'M 211 156 C 260 134, 280 128, 291 122 C 360 100, 480 84, 690 62', cls: 'dia-edge', stroke: '#8b867a' },
    { d: 'M 211 138 C 270 118, 291 112, 330 102 C 430 86, 560 72, 690 58', cls: 'dia-edge strong', stroke: null },
    { d: 'M 211 114 C 270 100, 291 96, 330 90 C 430 78, 560 66, 690 54', cls: 'dia-edge strong', stroke: null },
    { d: 'M 211 106 C 270 94, 291 90, 330 86 C 430 74, 560 62, 690 50', cls: 'dia-edge strong', stroke: null },
    { d: 'M 92 78 C 140 82, 180 88, 211 94', cls: 'dia-edge strong', stroke: 'var(--seal)' },
  ];
  curves.forEach((c) => {
    const style = c.stroke ? ` style="stroke:${c.stroke}"` : '';
    body.push(`<path class="${c.cls}" d="${c.d}"${style}/>`);
  });
  // ancestral 在 <10 步继续急坠（虚线延出）
  body.push(`<path class="dia-edge dash" d="M 291 190 C 268 206, 250 220, 236 228" style="stroke:#a9a498"/>`);
  body.push(pathPulse(curves[0].d, { dur: 5.2, uid: UID, r: 3.4 }));
  body.push(pathPulse(curves[4].d, { dur: 4.2, delay: 0.8, uid: UID, r: 3.4 }));
  body.push(pathPulse(curves[6].d, { dur: 2.2, delay: 0.4, uid: UID, r: 3.4 }));

  // ≤4 步分界（曲率是墙）
  body.push(`<line x1="211" y1="40" x2="211" y2="228" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 4" opacity="0.55"/>`);
  body.push(cap(219, 46, '≤4 步：轨迹曲率是墙 → §5 蒸馏 / reflow', { size: 9.5, color: 'var(--seal-deep)' }));

  // 图例（左下空区，线样 + 文字）
  const legend = [
    ['DDPM ancestral（随机）', '#a9a498', false],
    ['DDIM η=1（虚）/ η=0（实）', '#8b867a', true],
    ['DPM-Solver K=1 / 2 / 3', null, false],
    ['蒸馏学生（§5）：1–4 步', 'var(--seal)', false],
  ];
  legend.forEach(([s, c, dash], i) => {
    const y = 158 + i * 18;
    if (i === 1) {
      // DDIM 两条曲线同色，以虚/实区分：图例并排画两段线样，避免色/线型交叉错配
      body.push(`<line x1="100" y1="${y - 3}" x2="111" y2="${y - 3}" stroke="${c}" stroke-width="1.6" stroke-dasharray="4 3"/>`);
      body.push(`<line x1="114" y1="${y - 3}" x2="125" y2="${y - 3}" stroke="${c}" stroke-width="1.6"/>`);
    } else {
      body.push(`<line x1="100" y1="${y - 3}" x2="124" y2="${y - 3}" stroke="${c ?? 'rgb(24 27 32 / 0.45)'}" stroke-width="1.6"${dash ? ' stroke-dasharray="4 3"' : ''}/>`);
    }
    body.push(cap(130, y, s, { mono: true, size: 9.5 }));
  });
  body.push(cap(100, 140, '同一网络：阶数平移整条曲线', { size: 9.5 }));
  body.push(cap(100, 126, '（1→2 收益 ≫ 2→3）', { size: 9 }));

  // ancestral 读法注记
  body.push(cap(450, 116, 'ancestral：步数 <100 误差急升', { size: 9.5 }));
  body.push(cap(450, 130, '随机项在低步数不再被平均掉', { size: 9.5 }));
  body.push(cap(450, 158, '10–20 NFE：solver 甜区', { size: 9.5 }));

  body.push(cap(92, 272, '示意形状，非实测描点；各曲线交点的定量位置见各论文原表（§3.2）', { size: 10 }));

  return scene(720, 286, body, { label: 'NFE-质量曲线族：随机采样低步数崩、DDIM 与 solver 阶数平移、蒸馏在极左端' }).svg();
}

/* ============================================================
 * 7.5 §1 — flow map 与 pushforward（block 0）
 * 原文：p_0 = p_data、p_1 = N(0,I)；每个点沿 dx/dt = u_t(x)（式 1）；轨迹互不相交（ODE 解唯一）；
 *       p_t = [ψ_t]* p_0（式 2 pushforward）；边界条件只钉两端；采样方向 t: 1 → 0。
 * ============================================================ */
function flowMap() {
  const UID = 'p7flow';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  // t 轴
  body.push(`<line class="dia-edge strong" x1="80" y1="44" x2="640" y2="44"/>`);
  body.push(tri(646, 44, 1, 0, 7));
  body.push(cap(80, 32, 't: 0（数据端）', { mono: true, size: 10 }));
  body.push(cap(640, 32, 't: 1（噪声端）', { mono: true, size: 10, anchor: 'end' }));
  body.push(cap(360, 60, '前向 = 加噪 t: 0 → 1 · 采样方向相反：t: 1 → 0', { size: 10, anchor: 'middle' }));

  const p0 = add(gnode(UID, { id: 'p0', x: 28, y: 120, w: 110, h: 54, role: 'data', title: 'p_0 = p_data', sub: 'x_0', mono: true, titleSize: 11, subSize: 10 }));
  const p1 = add(gnode(UID, { id: 'p1', x: 582, y: 120, w: 110, h: 54, role: 'cache', title: 'p_1 = N(0, I)', sub: 'x_1 = ε', mono: true, titleSize: 11, subSize: 10 }));

  // 三条互不相交的轨迹（层流）
  const flows = [
    'M 138 133 C 300 108, 420 104, 582 128',
    'M 138 147 C 300 143, 420 141, 582 145',
    'M 138 161 C 300 186, 420 190, 582 162',
  ];
  flows.forEach((d, i) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 4.2, delay: i * 0.7, uid: UID, r: 3.4 }));
  });
  // 沿轨迹的样本点 ●（t = 1/3、2/3 处，三次贝塞尔求值）
  const bezPts = [
    [[138, 133], [300, 108], [420, 104], [582, 128]],
    [[138, 147], [300, 143], [420, 141], [582, 145]],
    [[138, 161], [300, 186], [420, 190], [582, 162]],
  ];
  const evalBez = (pts, t) => {
    const u = 1 - t;
    const x = u ** 3 * pts[0][0] + 3 * u * u * t * pts[1][0] + 3 * u * t * t * pts[2][0] + t ** 3 * pts[3][0];
    const y = u ** 3 * pts[0][1] + 3 * u * u * t * pts[1][1] + 3 * u * t * t * pts[2][1] + t ** 3 * pts[3][1];
    return [x, y];
  };
  bezPts.forEach((pts) => {
    [1 / 3, 2 / 3].forEach((t) => {
      const [x, y] = evalBez(pts, t);
      body.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="var(--ink-soft)"/>`);
    });
  });

  // 中间密度截面
  body.push(`<line x1="360" y1="90" x2="360" y2="204" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  body.push(cap(360, 84, 'p_t = [ψ_t]* p_0（式 2 pushforward）', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(360, 218, '密度连续变形：p_0 → p_t → p_1', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 252, '每个点沿 dx/dt = u_t(x) 运动（式 1）· ODE 解唯一 ⇒ 轨迹互不相交 ⇒ 生成是确定性映射（固定 x_1 即固定输出）', { size: 11 }));
  body.push(cap(36, 272, '边界条件只钉两端（p_0、p_1）；u_t 可为任意网络（U-Net / DiT）—— 不需要可逆层（对照 7.1 §5 离散 flow）', { size: 11 }));

  return scene(720, 288, body, { label: 'CNF：速度场把 p_data 连续推前到高斯噪声，轨迹互不相交' }).svg();
}

/* ============================================================
 * 7.5 §6 — 条件轨迹（直线交叉）vs 边际 ODE 轨迹（弯曲绕行）（block 1）
 * 原文：条件轨迹固定端点对：直线、恒速 ε−x₀（式 21）；不同端点对的直线互相交叉，
 *       边际场 u_t = E[ε−x₀ | x_t] 在交叉处取后验平均 —— 学到的 ODE 轨迹仍弯（比 VP 少）。
 * ============================================================ */
function condVsMarginal() {
  const UID = 'p7cv';
  const body = [gradDefs(UID, ROLE_GRADS)];

  /* ---- 左：条件轨迹 ---- */
  body.push(zone({ x: 16, y: 44, w: 336, h: 196, label: '条件轨迹（固定端点对）：直线 · 恒速 ε−x₀（式 21）' }));
  const SL = [[48, 96, 'x₀'], [48, 140, 'x₀′'], [48, 184, 'x₀″']];
  const EL = [[328, 176, 'ε'], [328, 140, 'ε′'], [328, 104, 'ε″']];
  SL.forEach(([x, y, s]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="3" fill="var(--ink)"/>`);
    body.push(cap(x - 8, y + 4, s, { mono: true, size: 10.5, anchor: 'end' }));
  });
  EL.forEach(([x, y, s]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="3" fill="var(--ink)"/>`);
    body.push(cap(x + 8, y + 4, s, { mono: true, size: 10.5 }));
  });
  const condLines = [
    'M 48 96 L 328 176',
    'M 48 140 L 328 140',
    'M 48 184 L 328 104',
  ];
  condLines.forEach((d, i) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 3.2, delay: i * 0.5, uid: UID, r: 3.4 }));
  });
  body.push(`<circle cx="188" cy="140" r="5" fill="none" stroke="var(--seal)" stroke-width="1.3"/>`);
  body.push(cap(188, 124, '交叉处：后验混合', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(48, 226, 't: 0 → 1（训练回归的目标 = 各线的恒定速度）', { mono: true, size: 9.5 }));

  /* ---- 右：边际 ODE 轨迹 ---- */
  body.push(zone({ x: 368, y: 44, w: 336, h: 196, label: '边际 ODE 轨迹：u_t = E[ε−x₀ | x_t]（弯曲）' }));
  const SR = [[400, 96, 'x₀'], [400, 140, 'x₀′'], [400, 184, 'x₀″']];
  const ER = [[680, 176, 'ε'], [680, 140, 'ε′'], [680, 104, 'ε″']];
  SR.forEach(([x, y, s]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="3" fill="var(--ink)"/>`);
    body.push(cap(x - 8, y + 4, s, { mono: true, size: 10.5, anchor: 'end' }));
  });
  ER.forEach(([x, y, s]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="3" fill="var(--ink)"/>`);
    body.push(cap(x + 8, y + 4, s, { mono: true, size: 10.5 }));
  });
  const margPaths = [
    'M 400 96 C 500 88, 580 96, 680 104',
    'M 400 140 C 460 140, 520 178, 680 140',
    'M 400 184 C 500 192, 580 184, 680 176',
  ];
  margPaths.forEach((d, i) => {
    body.push(`<path class="dia-edge strong" d="${d}" style="stroke: rgb(168 50 40 / 0.5)"/>`);
    body.push(pathPulse(d, { dur: 3.2, delay: i * 0.5 + 0.25, uid: UID, r: 3.4 }));
  });
  // 条件线交叉处（幽灵标记）：边际轨迹弯曲绕行、互不相交
  body.push(`<circle cx="540" cy="140" r="9" fill="none" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="2 3" opacity="0.7"/>`);
  body.push(cap(540, 112, '绕开交叉区', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(400, 226, 't: 0 → 1（学到的 v_θ 生成的轨迹，采样反向 1 → 0）', { mono: true, size: 9.5 }));

  body.push(cap(24, 268, '直线交叉 ⇒ 边际场在交叉处取后验平均 ⇒ 边际 ODE 轨迹仍弯，只是比 VP 路径弯得少（§10 的分析）', { size: 11 }));
  body.push(cap(24, 288, '交叉越多（数据多峰、维度高）边际越弯；reflow：用当前模型自产 (x₀, ε̂) 端点对再训一轮，', { size: 11 }));
  body.push(cap(24, 306, '新端点对的连线天然贴近已有轨迹、交叉减少 —— 逐轮拉直（7.4 §5.4）', { size: 11 }));

  return scene(720, 322, body, { label: '条件轨迹是交叉直线，边际 ODE 轨迹因后验平均而弯曲绕行' }).svg();
}

/* ============================================================
 * 7.6 §1 — 像素 ↔ latent：扩散的两阶段分工（block 0）
 * 原文：z₀ = s·E(x) [4,64,64]，前向加噪闭式直达任意 t（z_t = √ᾱ_t z₀ + √(1−ᾱ_t)ε），
 *       采样在 latent 上走 K 步，ẑ₀ 经 D(ẑ₀/s) 一次 decoder 前向回像素；s = 0.18215（§2）。
 * ============================================================ */
function latentPipeline() {
  const UID = 'p7lat';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  body.push(zone({ x: 16, y: 60, w: 144, h: 168, label: '像素空间' }));
  const x = add(gnode(UID, { id: 'x', x: 28, y: 100, w: 120, h: 44, role: 'data', title: 'x', sub: '[3, 512, 512]', mono: true, subSize: 10 }));
  const xh = add(gnode(UID, { id: 'xh', x: 28, y: 168, w: 120, h: 44, role: 'data', title: 'x̂', sub: '[3, 512, 512]', mono: true, subSize: 10 }));

  body.push(zone({ x: 244, y: 60, w: 392, h: 168, tone: 'seal', label: 'latent 空间（扩散的工作空间）' }));
  const z0 = add(gnode(UID, { id: 'z0', x: 258, y: 100, w: 110, h: 48, role: 'proj', title: 'z₀ = s·E(x)', sub: '[4, 64, 64]', mono: true, titleSize: 11, subSize: 10 }));
  const zt = add(gnode(UID, { id: 'zt', x: 402, y: 100, w: 104, h: 48, role: 'cache', title: 'z_t', sub: '加噪 · 任意 t', mono: true, subSize: 10 }));
  const dn = add(gnode(UID, { id: 'dn', x: 532, y: 100, w: 104, h: 48, role: 'attn', title: '去噪网络', sub: 'ε_θ / v_θ', mono: true, titleSize: 12, subSize: 10 }));
  const zh0 = add(gnode(UID, { id: 'zh0', x: 532, y: 168, w: 104, h: 44, role: 'proj', title: 'ẑ₀', sub: '去噪完成', mono: true, subSize: 10 }));

  body.push(edge(x, z0, { nodes, pulse: true, dur: 2.0, uid: UID, eid: 'e' }));
  body.push(cap(203, 108, 'E（6.3）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(203, 140, '感知压缩 · 一次前向', { size: 9, anchor: 'middle' }));
  body.push(edge(z0, zt, { nodes, pulse: true, dur: 1.8, delay: 0.3, uid: UID, eid: 'f' }));
  body.push(edge(zt, dn, { nodes, pulse: true, dur: 1.8, delay: 0.55, uid: UID, eid: 'g' }));
  // 采样自环：K 步串行
  const selfLoop = 'M 548 100 C 556 74, 612 74, 620 100';
  body.push(`<path class="dia-edge strong" d="${selfLoop}"/>`);
  body.push(tri(620, 100, 0.35, 0.94, 6));
  body.push(pathPulse(selfLoop, { dur: 2.0, delay: 0.8, uid: UID, r: 3.4 }));
  body.push(cap(584, 70, '采样 K 步（串行，7.4/7.5）', { size: 9.5, anchor: 'middle' }));
  body.push(edge(dn, zh0, { nodes, portFrom: dn.bottom, portTo: zh0.top, pulse: true, dur: 1.8, delay: 1.1, uid: UID, eid: 'h' }));
  // decoder 回程
  const dec = 'M 532 190 C 420 190, 260 190, 152 190';
  body.push(`<path class="dia-edge" d="${dec}"/>`);
  body.push(tri(152, 190, -1, 0, 6));
  body.push(pathPulse(dec, { dur: 2.8, delay: 1.4, uid: UID, r: 3.6 }));
  body.push(cap(340, 208, 'D(ẑ₀ / s)：一次 decoder 前向（仅采样结束跑一次）', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 252, 'z_t = √ᾱ_t · z₀ + √(1−ᾱ_t) · ε —— 前向加噪闭式直达任意 t（7.2 式 5/6 的 latent 版）；s = 0.18215（§2 单位方差化）', { size: 10.5 }));
  body.push(cap(36, 272, '位点 512² = 262144 → 64² = 4096（f8：64× 削减）· L_simple / L_RF 把 x₀ 换成 z₀ 原样成立（latent 化对扩散数学透明）', { size: 10.5 }));
  body.push(cap(36, 290, 'autoencoder 训练一次、被任意多轮扩散实验复用（摊销）—— 感知压缩归 autoencoder，语义压缩归 latent 上的扩散', { size: 10.5 }));

  return scene(720, 304, body, { label: 'LDM 两阶段：autoencoder 感知压缩，扩散在 latent 空间加噪去噪' }).svg();
}

/* ============================================================
 * 7.6 §7.1 — MMDiT 一个 block 的双流数据流（block 1）
 * 原文：Z ∈ R[N,d]（图像 latent token）、Y ∈ R[M,d]（文本 token）各过 adaLN(c) 与各自 QKV 权重；
 *       序列维拼接 → S = QKᵀ/√d_h 联合 softmax → 拆回 O_z/O_y → 各自 W_out 残差 + MLP；
 *       c = pooled 文向 + emb(t)；出口只有 Z，Y 只被读、不出图。
 * ============================================================ */
function mmditFlow() {
  const UID = 'p7mm';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  const c = add(gnode(UID, { id: 'c', x: 270, y: 14, w: 180, h: 34, role: 'cache', title: 'c = pooled 文向 + emb(t)', mono: true, titleSize: 10 }));
  const Z = add(gnode(UID, { id: 'Z', x: 80, y: 64, w: 170, h: 44, role: 'data', title: 'Z ∈ R[N,d]', sub: '图像 latent token', mono: true, subSize: 10 }));
  const Y = add(gnode(UID, { id: 'Y', x: 470, y: 64, w: 170, h: 44, role: 'proj', title: 'Y ∈ R[M,d]', sub: '文本 token', mono: true, subSize: 10 }));
  const az = add(gnode(UID, { id: 'az', x: 80, y: 128, w: 170, h: 38, role: 'norm', title: 'adaLN_z(c)', mono: true, titleSize: 11.5 }));
  const ay = add(gnode(UID, { id: 'ay', x: 470, y: 128, w: 170, h: 38, role: 'norm', title: 'adaLN_y(c)', mono: true, titleSize: 11.5 }));
  const qz = add(gnode(UID, { id: 'qz', x: 80, y: 186, w: 170, h: 40, role: 'proj', title: 'QKV^z = Z·W^z', sub: '图像流自持权重', mono: true, titleSize: 11, subSize: 10 }));
  const qy = add(gnode(UID, { id: 'qy', x: 470, y: 186, w: 170, h: 40, role: 'proj', title: 'QKV^y = Y·W^y', sub: '文本流自持权重', mono: true, titleSize: 11, subSize: 10 }));
  const cat = add(gnode(UID, { id: 'cat', x: 300, y: 206, w: 120, h: 44, role: 'op', title: '拼接 [N+M]', sub: '序列维', mono: true, titleSize: 11, subSize: 10 }));
  const joint = add(gnode(UID, { id: 'joint', x: 280, y: 276, w: 160, h: 52, role: 'attn', title: 'S = QKᵀ/√d_h', sub: 'softmax 跨 N+M 个 key', mono: true, titleSize: 11.5, subSize: 9.5 }));
  const zUpd = add(gnode(UID, { id: 'zUpd', x: 70, y: 352, w: 190, h: 44, role: 'data', title: 'Z += α_z⊙O_z·W_O^z ；+ MLP_z', mono: true, titleSize: 9.5 }));
  const yUpd = add(gnode(UID, { id: 'yUpd', x: 460, y: 352, w: 190, h: 44, role: 'proj', title: 'Y += α_y⊙O_y·W_O^y ；+ MLP_y', mono: true, titleSize: 9.5 }));

  // 条件广播（虚线）
  body.push(`<path class="dia-edge dash" d="M 330 48 C 330 96, 240 88, 240 126"/>`);
  body.push(`<path class="dia-edge dash" d="M 390 48 C 390 96, 480 88, 480 126"/>`);
  // 主流
  body.push(edge(Z, az, { nodes, portFrom: Z.bottom, portTo: az.top, pulse: true, dur: 1.5, uid: UID, eid: 'z0' }));
  body.push(edge(az, qz, { nodes, portFrom: az.bottom, portTo: qz.top, pulse: true, dur: 1.5, delay: 0.15, uid: UID, eid: 'z1' }));
  body.push(edge(Y, ay, { nodes, portFrom: Y.bottom, portTo: ay.top, pulse: true, dur: 1.5, uid: UID, eid: 'y0' }));
  body.push(edge(ay, qy, { nodes, portFrom: ay.bottom, portTo: qy.top, pulse: true, dur: 1.5, delay: 0.15, uid: UID, eid: 'y1' }));
  body.push(edge(qz, cat, { nodes, portFrom: qz.right, portTo: cat.left, pulse: true, dur: 1.8, delay: 0.35, uid: UID, eid: 'c0' }));
  body.push(edge(qy, cat, { nodes, portFrom: qy.left, portTo: cat.right, pulse: true, dur: 1.5, delay: 0.35, uid: UID, eid: 'c1' }));
  body.push(edge(cat, joint, { nodes, portFrom: cat.bottom, portTo: joint.top, pulse: true, dur: 1.6, delay: 0.55, uid: UID, eid: 'j0' }));
  body.push(edge(joint, zUpd, { nodes, portFrom: [310, 328], portTo: zUpd.top, pulse: true, dur: 1.8, delay: 0.75, uid: UID, eid: 'o0' }));
  body.push(edge(joint, yUpd, { nodes, portFrom: [400, 328], portTo: yUpd.top, pulse: true, dur: 1.8, delay: 0.75, uid: UID, eid: 'o1' }));
  body.push(cap(218, 340, 'O_z = O[:N]', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(494, 340, 'O_y = O[N:]', { mono: true, size: 9, anchor: 'middle' }));

  // 联合矩阵 2×2 分块小图（S_yz = 文读图，cross-attn 没有的对称块）
  const MX = 478, MY = 262, CS = 26, CG = 3;
  const cells = [
    [0, 0, 'zz', false], [1, 0, 'zy', true], [0, 1, 'yz', true], [1, 1, 'yy', false],
  ];
  cells.forEach(([j, i, s, hot]) => {
    const cx = MX + j * (CS + CG), cy = MY + i * (CS + CG);
    body.push(
      `<rect class="${hot ? 'dia-mx-hot' : 'dia-mx-on'}"${hot && s === 'yz' ? ' style="--i:0" class="dia-mx-hot sig-diag"' : ''} x="${cx}" y="${cy}" width="${CS}" height="${CS}" rx="5"/>` +
      cap(cx + CS / 2, cy + CS / 2 + 3.5, s, { mono: true, size: 9, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--paper)' })
    );
  });
  body.push(cap(MX, MY - 8, '式 11 分块', { mono: true, size: 9 }));
  body.push(cap(MX, MY + 2 * (CS + CG) + 12, 'S_yz：文读图（双向）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(24, 416, '双向：S_yz 是 cross-attn 没有的对称块（与 §3 (a) 的本质差异）· 出口只有 Z（末端 adaLN + 线性层 → v_θ），', { size: 11 }));
  body.push(cap(24, 434, 'Y 只被读、不出图 —— 文本流逐层被图像去噪状态修正，是手段不是产出；每个 block × L 层', { size: 11 }));

  return scene(720, 448, body, { label: 'MMDiT 双流数据流：各自 QKV、拼接序列联合 attention、拆回各自更新' }).svg();
}

/* ============================================================
 * 7.7 §1 — SD3 整机数据流（block 0）
 * 原文：prompt → CLIP-L + OpenCLIP-G（sequence 特征维拼接；pooled ⊕ emb(t) = adaLN 条件 c）
 *       + T5-XXL（sequence 序列维拼进 Y）→ 条件序列 Y；z_1 = ε → patchify → Z → MMDiT × L
 *       → v_θ(Z, t, c)；每步 ṽ = v(∅) + w·(v(c) − v(∅))（CFG），z ← z − h·ṽ；
 *       z_0 → ÷ scaling factor → VAE decoder → 像素图。
 * ============================================================ */
function sd3Pipeline() {
  const UID = 'p7sd3';
  const body = [gradDefs(UID, ROLE_GRADS)];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };

  /* ---- 左：文本条件（三 encoder）---- */
  body.push(zone({ x: 16, y: 16, w: 246, h: 352, label: '文本条件（三 encoder，7.6 §4）' }));
  const prompt = add(gnode(UID, { id: 'prompt', x: 32, y: 52, w: 90, h: 34, role: 'plain', title: 'prompt', mono: true, titleSize: 11 }));
  const cl = add(gnode(UID, { id: 'cl', x: 60, y: 116, w: 160, h: 34, role: 'proj', title: 'CLIP-L', sub: '123M', mono: true, titleSize: 11.5, subSize: 10 }));
  const og = add(gnode(UID, { id: 'og', x: 60, y: 158, w: 160, h: 34, role: 'proj', title: 'OpenCLIP-G', sub: '695M', mono: true, titleSize: 11.5, subSize: 10 }));
  const t5 = add(gnode(UID, { id: 't5', x: 60, y: 200, w: 160, h: 34, role: 'proj', title: 'T5-XXL', sub: '4.7B', mono: true, titleSize: 11.5, subSize: 10 }));
  const Y = add(gnode(UID, { id: 'Y', x: 36, y: 256, w: 196, h: 44, role: 'proj', title: '条件序列 Y（文本流）', sub: 'CLIP 特征维拼 + T5 序列维拼', titleSize: 11, subSize: 9.5 }));
  const c = add(gnode(UID, { id: 'c', x: 36, y: 312, w: 196, h: 34, role: 'cache', title: 'c = pooled ⊕ emb(t)', mono: true, titleSize: 9.5 }));

  // prompt 分发总线（右侧绕行，避免穿过 encoder 卡）
  body.push(`<path class="dia-edge" d="M 122 69 L 238 69"/>`);
  body.push(pathPulse('M 122 69 L 238 69', { dur: 1.4, uid: UID, r: 3.4 }));
  const bus = [
    ['M 238 69 C 238 110, 230 133, 222 133', 0.1],
    ['M 238 69 C 242 140, 232 175, 222 175', 0.25],
    ['M 238 69 C 246 170, 236 217, 222 217', 0.4],
  ];
  bus.forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.6, delay: dl, uid: UID, r: 3.4 }));
  });
  // encoder → Y：左口出、贴左缘下汇入 Y.top（不穿卡）
  const fan = [
    ['M 60 133 C 36 190, 56 246, 100 256', 0.5],
    ['M 60 175 C 44 216, 84 250, 134 256', 0.65],
    ['M 60 217 C 66 240, 110 252, 168 256', 0.8],
  ];
  fan.forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.8, delay: dl, uid: UID, r: 3.4 }));
  });
  // pooled 支路（虚线）：CLIP-L + OpenCLIP-G → c
  body.push(`<path class="dia-edge dash" d="M 70 150 C 30 220, 50 280, 90 310"/>`);
  body.push(`<path class="dia-edge dash" d="M 70 192 C 40 240, 66 290, 116 310"/>`);
  body.push(cap(40, 358, 'pooled：CLIP-L + OpenCLIP-G', { size: 9 }));

  /* ---- 中：采样循环 ---- */
  body.push(zone({ x: 292, y: 16, w: 300, h: 352, tone: 'seal', label: '采样循环 ×K（t: 1 → 0）' }));
  const z1 = add(gnode(UID, { id: 'z1', x: 316, y: 56, w: 100, h: 40, role: 'cache', title: 'z_1 = ε', sub: '~ N(0, I)', mono: true, titleSize: 11, subSize: 10 }));
  const pat = add(gnode(UID, { id: 'pat', x: 316, y: 120, w: 100, h: 36, role: 'op', title: 'patchify', mono: true, titleSize: 11.5 }));
  const Z = add(gnode(UID, { id: 'Z', x: 316, y: 180, w: 100, h: 40, role: 'data', title: 'Z', sub: '图像流 token', mono: true, subSize: 9.5 }));
  const mm = add(gnode(UID, { id: 'mm', x: 316, y: 252, w: 140, h: 84, role: 'attn', title: 'MMDiT × L', sub: 'Y 被读也被更新', titleSize: 12.5, subSize: 10 }));
  const v = add(gnode(UID, { id: 'v', x: 480, y: 272, w: 100, h: 40, role: 'proj', title: 'v_θ(Z, t, c)', mono: true, titleSize: 10 }));
  const upd = add(gnode(UID, { id: 'upd', x: 480, y: 180, w: 100, h: 40, role: 'op', title: 'z ← z − h·ṽ', mono: true, titleSize: 10.5 }));

  body.push(edge(z1, pat, { nodes, portFrom: z1.bottom, portTo: pat.top, pulse: true, dur: 1.6, uid: UID, eid: 's0' }));
  body.push(edge(pat, Z, { nodes, portFrom: pat.bottom, portTo: Z.top, pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 's1' }));
  body.push(edge(Z, mm, { nodes, portFrom: Z.bottom, portTo: mm.top, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 's2' }));
  body.push(edge(mm, v, { nodes, pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 's3' }));
  body.push(edge(v, upd, { nodes, portFrom: v.top, portTo: upd.bottom, pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 's4' }));
  body.push(edge(upd, Z, { nodes, portFrom: upd.left, portTo: Z.right, pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 's5' }));
  body.push(cap(530, 168, 'K 步串行', { size: 9.5, anchor: 'middle' }));
  body.push(edge(Y, mm, { nodes, portFrom: Y.right, portTo: mm.left, pulse: true, dur: 2.2, delay: 0.5, uid: UID, eid: 'c0' }));
  body.push(edge(c, mm, { nodes, portFrom: c.right, portTo: [316, 318], pulse: true, dur: 2.2, delay: 0.65, uid: UID, eid: 'c1' }));

  /* ---- 右：解码列（循环收敛后走一次）---- */
  const z0 = add(gnode(UID, { id: 'z0', x: 616, y: 56, w: 96, h: 38, role: 'data', title: 'z_0', mono: true }));
  const ds = add(gnode(UID, { id: 'ds', x: 616, y: 120, w: 96, h: 36, role: 'op', title: '÷ s 还原', titleSize: 11 }));
  const vae = add(gnode(UID, { id: 'vae', x: 616, y: 180, w: 96, h: 40, role: 'norm', title: 'VAE decoder', mono: true, titleSize: 9.5 }));
  const img = add(gnode(UID, { id: 'img', x: 616, y: 244, w: 96, h: 40, role: 'data', title: '像素图 x̂', titleSize: 11.5 }));

  const exit = 'M 530 180 C 530 75, 560 75, 612 75';
  body.push(`<path class="dia-edge strong" d="${exit}"/>`);
  body.push(tri(612, 75, 1, 0.02, 6));
  body.push(pathPulse(exit, { dur: 2.6, delay: 1.3, uid: UID, r: 3.6 }));
  body.push(cap(538, 52, '循环收敛（t = 0）', { size: 9.5 }));
  body.push(edge(z0, ds, { nodes, portFrom: z0.bottom, portTo: ds.top, pulse: true, dur: 1.6, delay: 1.5, uid: UID, eid: 'd0' }));
  body.push(edge(ds, vae, { nodes, portFrom: ds.bottom, portTo: vae.top, pulse: true, dur: 1.6, delay: 1.65, uid: UID, eid: 'd1' }));
  body.push(edge(vae, img, { nodes, portFrom: vae.bottom, portTo: img.top, pulse: true, dur: 1.6, delay: 1.8, uid: UID, eid: 'd2' }));
  body.push(cap(656, 302, 'decoder 仅采样结束跑一次', { size: 9, anchor: 'middle' }));

  body.push(cap(24, 386, '每步：ṽ = v(∅) + w·(v(c) − v(∅))（CFG，7.4 §4.2）· 生成目标 = rectified flow（7.5 §6），回归 ε − z₀', { size: 10.5 }));

  return scene(720, 402, body, { label: 'SD3 整机：三文本编码器出条件序列与 c，latent 经 patchify 进 MMDiT 循环采样，VAE 解码出图' }).svg();
}

/* ============================================================
 * 7.7 §5 — VAR：next-scale 尺度链（block 1）
 * 原文：r_1..r_10：1×1 → 2×2 → 3×3 → … → 16×16，共享 codebook V = 4096；
 *       条件前缀 = 全部更粗尺度的完整 map；p(r_k | r_{<k})：r_k 内 h_k·w_k 位点一步并行；
 *       重建 ẑ = Σ_k upsample（查表向量）。256² 档：Σ h_k w_k = 680 token、K = 10。
 * ============================================================ */
function varScales() {
  const UID = 'p7var';
  const body = [gradDefs(UID, ROLE_GRADS)];

  body.push(cap(340, 38, 'p(r_k | r_{<k})：r_k 内 h_k·w_k 个位点一步并行（式 6）· 共享 codebook V = 4096', { mono: true, size: 9.5, anchor: 'middle' }));

  // 尺度卡：r_1 / r_2 / r_3 / ··· / r_10（格点数 = 真实分辨率）
  const CY = 64, CH = 130;
  const cards = [
    { name: 'r_1', x: 36, w: 96, n: 1, cell: 26 },
    { name: 'r_2', x: 166, w: 96, n: 2, cell: 22 },
    { name: 'r_3', x: 292, w: 96, n: 3, cell: 15 },
    { name: '···', x: 414, w: 56, dots: true },
    { name: 'r_10', x: 504, w: 156, n: 16, cell: 6.5 },
  ];
  cards.forEach((cd, ci) => {
    body.push(`<rect x="${cd.x}" y="${CY}" width="${cd.w}" height="${CH}" rx="12" fill="var(--paper-raised)" stroke="rgb(24 27 32 / 0.22)" stroke-width="1.2"/>`);
    const cx = cd.x + cd.w / 2;
    body.push(cap(cx, CY - 10, cd.name, { mono: true, size: 12, anchor: 'middle', color: 'var(--ink)' }));
    if (cd.dots) {
      body.push(cap(cx, CY + CH / 2 + 5, '···', { mono: true, size: 15, anchor: 'middle' }));
      return;
    }
    const gap = cd.n === 16 ? 1.5 : 4;
    const total = cd.n * cd.cell + (cd.n - 1) * gap;
    const ox = cx - total / 2, oy = CY + CH / 2 - total / 2;
    for (let i = 0; i < cd.n; i++) {
      for (let j = 0; j < cd.n; j++) {
        body.push(
          `<rect class="dia-mx-on sig-cell" style="--i:${(ci * 0.5 + (i + j) * 0.02).toFixed(2)}" x="${(ox + j * (cd.cell + gap)).toFixed(1)}" y="${(oy + i * (cd.cell + gap)).toFixed(1)}" width="${cd.cell}" height="${cd.cell}" rx="2"/>`
        );
      }
    }
    body.push(cap(cx, CY + CH + 20, `${cd.n}×${cd.n}`, { mono: true, size: 10, anchor: 'middle' }));
  });

  // 链：r_1 → r_2 → r_3 → ··· → r_10（尺度自回归）
  const chainEdges = [[132, 166], [262, 292], [388, 414], [470, 504]];
  chainEdges.forEach(([a, b], i) => {
    const d = `M ${a} ${CY + CH / 2} L ${b} ${CY + CH / 2}`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(tri(b - 1, CY + CH / 2, 1, 0, 6));
    body.push(pathPulse(d, { dur: 1.6, delay: i * 0.4, uid: UID, r: 3.4 }));
  });

  // 条件前缀：全部更粗尺度的完整 map → r_k（虚线拱）
  const pre1 = 'M 84 194 C 200 250, 420 250, 548 198';
  const pre2 = 'M 214 194 C 320 240, 460 240, 564 198';
  [pre1, pre2].forEach((d, i) => {
    body.push(`<path class="dia-edge dash" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 3.2, delay: 0.5 + i * 0.4, uid: UID, r: 3.2 }));
  });
  body.push(tri(548, 198, 0.42, -0.91, 6));
  body.push(tri(564, 198, 0.42, -0.91, 6));
  body.push(cap(330, 272, '条件前缀 = 全部更粗尺度的完整 map（block 因果：尺度间因果、尺度内双向）', { size: 9.5, anchor: 'middle' }));

  body.push(cap(24, 296, '重建：ẑ = Σ_k upsample（查表向量）—— tokenizer 是多尺度 VQ（残差量化同 6.3 §5 RVQ 家族）', { size: 11 }));
  body.push(cap(24, 314, '256² 档：尺度序列 1,2,3,4,5,6,8,10,13,16 · 总 token Σ h_k w_k = 680，串行仅 K = 10 步（raster AR：256 步）', { size: 11 }));

  return scene(720, 330, body, { label: 'VAR：从 1×1 到 16×16 的尺度自回归，每步全位点并行，前缀是全部更粗尺度' }).svg();
}

/* ============================================================
 * 7.7 §7 — MaskGIT：置信度 remask 的迭代并行解码（block 2）
 * 原文：t=0 全 mask；每轮全位点并行预测 → 按置信度保留 n_t 个继续 mask；
 *       n_t = ⌈γ(t/T)·N⌉，γ 为 cos schedule（前期大批兑现、后期小步精修）；t=T 时 n=0。
 * ============================================================ */
function maskgitRounds() {
  const UID = 'p7mgit';
  const body = [gradDefs(UID, ROLE_GRADS)];

  const CELL = 17, GAP = 4, COLS = 7, ROWS = 2;
  const GW = COLS * CELL + (COLS - 1) * GAP; // 143
  const grids = [
    { x: 36, t: 't = 0', n: 'n = N', committed: [] },
    { x: 208, t: 't = 1', n: 'n = ⌈γN⌉', committed: [4] },
    { x: 380, t: 't = 2', n: 'n = ⌈γN⌉', committed: [4, 9] },
    { x: 552, t: 't = T', n: 'n = 0', committed: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] },
  ];
  grids.forEach((g, gi) => {
    const cx = g.x + GW / 2;
    body.push(cap(cx, 46, g.t, { mono: true, size: 11, anchor: 'middle', color: 'var(--ink)' }));
    for (let k = 0; k < COLS * ROWS; k++) {
      const i = Math.floor(k / COLS), j = k % COLS;
      const on = g.committed.includes(k);
      const xx = g.x + j * (CELL + GAP), yy = 64 + i * (CELL + GAP);
      if (on) {
        body.push(
          `<rect class="dia-mx-hot sig-cell" style="--i:${(gi * 0.55 + k * 0.04).toFixed(2)}" x="${xx}" y="${yy}" width="${CELL}" height="${CELL}" rx="3"/>`
        );
      } else {
        body.push(`<rect class="dia-mx-on" x="${xx}" y="${yy}" width="${CELL}" height="${CELL}" rx="3"/>`);
      }
    }
    body.push(cap(cx, 140, g.n, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  // 轮间箭头（脉冲 = 一轮解码）
  [[179, 208], [351, 380]].forEach(([a, b], i) => {
    const d = `M ${a} 92 L ${b} 92`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(tri(b - 1, 92, 1, 0, 6));
    body.push(pathPulse(d, { dur: 1.6, delay: i * 0.5, uid: UID, r: 3.4 }));
  });
  body.push(cap(537, 96, '…', { mono: true, size: 15, anchor: 'middle' }));
  const dLast = 'M 545 92 L 552 92';
  body.push(`<path class="dia-edge strong" d="${dLast}"/>`);

  // 图例
  body.push(`<rect class="dia-mx-on" x="36" y="160" width="14" height="14" rx="3"/>`);
  body.push(cap(56, 171, '= mask（未兑现）', { size: 10 }));
  body.push(`<rect class="dia-mx-hot" x="196" y="160" width="14" height="14" rx="3"/>`);
  body.push(cap(216, 171, '已兑现（本轮按置信度保留）', { size: 10 }));

  body.push(cap(36, 200, '每轮三步：(a) 被 mask 位点并行预测分布并采样 → (b) 算置信度（可加温度噪声调多样性）→ (c) 置信度最低的一批重新 mask', { size: 10.5 }));
  body.push(cap(36, 220, '留下的 mask 数由 schedule 定：n_t = ⌈γ(t/T)·N⌉，γ = cos —— 前期降得慢、每轮只定一小批；后期加快、大批兑现（式 8）', { size: 10.5 }));
  body.push(cap(700, 171, '14 格示意 N = 256，格数非按 cos 逐点描', { size: 9, anchor: 'end' }));
  body.push(cap(36, 238, 'MaskGIT：8 轮一张 256² 图（甜点 8–12 轮，ImageNet FID 6.18）vs raster AR 256 步严格串行 —— 每轮保留「收回重出」的权利', { size: 10.5 }));

  return scene(720, 254, body, { label: 'MaskGIT 迭代并行解码：全 mask 出发，每轮并行预测并按置信度重掩码' }).svg();
}

// 左名 / 右指标双栏卡（扫读）
const statCard = (UID, g, x, y, w, h, stroke, name, sub, metric, msub, hot = false) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`;
  if (sub) s += `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9.5">${sub}</text>`;
  if (metric) s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`;
  if (msub) s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${msub}</text>`;
  return s;
};
const figTitle = (t) => cap(36, 28, t, { size: 12.5, color: 'var(--ink-soft)' });

/* ============================================================
 * 7.1 §7（afterHeading）— 五家族的两轴定位
 * ============================================================ */
function familyMap() {
  const UID = 'p7fam';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('五家族放进同一张坐标：似然可算性 × 采样步数（§7 总表的图形读法）'));
  // 轴
  body.push(`<line class="dia-edge" x1="70" y1="300" x2="690" y2="300"/>`);
  body.push(tri(694, 300, 1, 0, 7));
  body.push(`<line class="dia-edge" x1="70" y1="300" x2="70" y2="60"/>`);
  body.push(tri(70, 56, 0, -1, 7));
  body.push(cap(690, 318, '采样步数 →', { size: 10, anchor: 'end' }));
  body.push(cap(62, 66, '似然', { size: 10, anchor: 'end' }));
  // y 三档参考线
  [[92, '精确'], [172, '下界'], [252, '无']].forEach(([y, s]) => {
    body.push(`<line x1="70" y1="${y}" x2="690" y2="${y}" stroke="var(--rule)" stroke-dasharray="3 4"/>`);
    body.push(cap(64, y + 4, s, { size: 9.5, anchor: 'end' }));
  });
  // x 两档
  body.push(cap(210, 318, '1 步 / 一次逆映射', { size: 9.5, anchor: 'middle' }));
  body.push(cap(540, 318, '串行 / 迭代多步', { size: 9.5, anchor: 'middle' }));
  const cards = [
    ['proj', 120, 70, 200, 'Flow', '精确 MLE', '1 步逆映射', ''],
    ['proj', 440, 70, 230, 'AR', '精确 MLE', 'T 步串行', ''],
    ['norm', 120, 150, 200, 'VAE', 'ELBO 下界', '1 步', ''],
    ['attn', 440, 150, 230, 'Diffusion / FM', 'ELBO；精确但贵', '迭代多步', '1000→个位数'],
    ['cache', 120, 230, 200, 'GAN', '无似然', '1 步', ''],
  ];
  cards.forEach(([g, x, y, w, name, sub, m, ms]) => {
    body.push(statCard(UID, g, x, y, w, 44, ROLE_STROKE[g], name, sub, m, ms));
  });
  body.push(sealCallout(36, 336, 648, 'Diffusion 付迭代成本，换回归目标的训练稳定与 mode 覆盖；GAN 的一次前向以稳定与覆盖为代价', 26, 9.5));
  return scene(720, 376, body, { label: '五家族两轴定位：似然可算性纵轴、采样步数横轴，AR/Flow 精确、VAE/Diffusion 下界、GAN 无' }).svg();
}

/* ============================================================
 * 7.2 §4.1（afterHeading）— ELBO 三项分解
 * ============================================================ */
function elboThree() {
  const UID = 'p7elbo';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('ELBO 三项分解（式 21）：端点匹配 + 逐时去噪匹配 + 重建，各自可算性不同'));
  const rows = [
    ['cache', 60, 'L_T 端点匹配', 'KL(q(x_T|x_0) ‖ p(x_T))', '≈ 0.06 nats', '常数，扔掉', true],
    ['attn', 130, 'L_{t−1} 逐时去噪', 'Σ KL(后验 ‖ 模型反向)', '主战场', '高斯 KL 闭式 → ε 回归', false],
    ['norm', 200, 'L_0 重建', 'E[−log p_θ(x_0|x_1)]', '离散高斯', '像素落回量化 bin', false],
  ];
  rows.forEach(([g, y, name, sub, m, ms, hot]) => {
    body.push(statCard(UID, g, 36, y, 648, 52, ROLE_STROKE[g], name, sub, m, ms, hot));
  });
  body.push(sumBar(36, 268, 648, 'L_vlb = L_T + Σ_{t=2..T} L_{t−1} + L_0；只有 L_{t−1} 含 θ，是训练的主项', 26, 10));
  body.push(sealCallout(36, 302, 648, 'L_T 不含 θ 且数值≈0；L_0 不参与 ε 化简——复杂度全部集中到逐时去噪项', 26, 9.5));
  return scene(720, 342, body, { label: 'ELBO 三项：L_T 端点常数约 0.06 nats、L_{t-1} 逐时去噪主战场、L_0 离散高斯重建' }).svg();
}

/* ============================================================
 * 7.2 §4.3（afterHeading）— 严格 ELBO 权重 vs L_simple
 * ============================================================ */
function snrWeight() {
  const UID = 'p7wt';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('严格 ELBO 的逐时权重 w_t（式 25）：近 50 倍压在小 t 端；L_simple 把权重整个扔掉'));
  // 坐标：x=t(1..1000)→90..660, y=w(0..0.5)→230..70
  const X = (t) => 90 + (t / 1000) * 570;
  const Y = (w) => 230 - (w / 0.5) * 160;
  body.push(`<line class="dia-edge" x1="90" y1="230" x2="670" y2="230"/>`);
  body.push(tri(674, 230, 1, 0, 7));
  body.push(`<line class="dia-edge" x1="90" y1="230" x2="90" y2="62"/>`);
  body.push(tri(90, 58, 0, -1, 7));
  body.push(cap(670, 248, 't →', { size: 10, anchor: 'end' }));
  body.push(cap(96, 50, 'w_t', { size: 10, anchor: 'middle' }));
  [[0.5, '0.500'], [0.0102, '0.0102']].forEach(([w, s]) => {
    body.push(`<line x1="86" y1="${Y(w)}" x2="90" y2="${Y(w)}" stroke="var(--rule)"/>`);
    body.push(cap(82, Y(w) + 4, s, { mono: true, size: 9, anchor: 'end' }));
  });
  // 严格 ELBO 衰减曲线（w_1=0.5 → w_T=0.0102）
  const strict = `M ${X(1)} ${Y(0.5)} C ${X(200)} ${Y(0.18)}, ${X(500)} ${Y(0.05)}, ${X(1000)} ${Y(0.0102)}`;
  body.push(`<path class="dia-edge strong" d="${strict}" style="stroke:var(--seal)"/>`);
  body.push(pathPulse(strict, { dur: 4.0, r: 3.4 }));
  // L_simple 平线（相对权重恒 1，示意归一）
  body.push(`<line x1="${X(1)}" y1="${Y(0.25)}" x2="${X(1000)}" y2="${Y(0.25)}" stroke="#8b867a" stroke-width="1.6" stroke-dasharray="5 4"/>`);
  body.push(cap(X(520), Y(0.25) - 8, 'L_simple：扔掉 w_t，各 t 等权（示意平线）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(X(120), Y(0.42), '严格 ELBO：w_1≈0.500', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(X(700), Y(0.06), 'w_T≈0.0102', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(sealCallout(36, 268, 648, '首末相差约 49 倍：严格 ELBO 重压「像素微调回 bin」的小 t 步；L_simple 把容量挪去「半噪声里恢复结构」', 26, 9.5));
  return scene(720, 308, body, { label: '严格 ELBO 权重 w_t 从 0.500 衰减到 0.0102（约 49 倍），L_simple 为平线恒 1' }).svg();
}

/* ============================================================
 * 7.3 §3（afterHeading）— DSM：边缘 score = 条件 score 后验均值
 * ============================================================ */
function dsmAverage() {
  const UID = 'p7dsm';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('Vincent 定理的直觉（式 7）：x_t 处的真坡度 = 各可能来源 x_0 的箭头按后验加权平均'));
  const xt = gnode(UID, { id: 'xt', x: 300, y: 150, w: 120, h: 48, role: 'attn', title: 'x_t', sub: '加噪样本', mono: true, subSize: 10 });
  body.push(xt.svg);
  const src = [
    ['x_0⁽¹⁾', 60, 64, 'proj'], ['x_0⁽²⁾', 60, 144, 'proj'], ['x_0⁽³⁾', 60, 224, 'proj'],
  ];
  src.forEach(([t, x, y, g], i) => {
    const n = gnode(UID, { id: 's' + i, x, y, w: 110, h: 40, role: g, title: t, mono: true, titleSize: 12 });
    body.push(n.svg);
    const d = `M 170 ${y + 20} C 240 ${y + 20}, 240 174, 300 174`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 2.2, delay: i * 0.3, r: 3.4 }));
    body.push(tri(298, 174, 1, 0, 6));
    body.push(cap(200, y + 12, '条件 score', { size: 9, anchor: 'middle' }));
  });
  const out = gnode(UID, { id: 'out', x: 500, y: 150, w: 180, h: 48, role: 'norm', title: '∇log q_t(x_t)', sub: '边缘 score = 后验均值', mono: true, titleSize: 11, subSize: 9.5 });
  body.push(out.svg);
  const dOut = 'M 420 174 L 500 174';
  body.push(`<path class="dia-edge strong" d="${dOut}"/>`);
  body.push(pathPulse(dOut, { dur: 1.8, delay: 0.9, r: 3.6 }));
  body.push(tri(498, 174, 1, 0, 6));
  body.push(cap(460, 162, '加权平均', { size: 9, anchor: 'middle' }));
  body.push(sumBar(36, 276, 648, '高斯核下条件 score = −ε/√(1−ᾱ_t)（式 8）：回归靶随采样式当场给出，训练不另付网络评估', 26, 9.5));
  body.push(sealCallout(36, 310, 648, '所以 DSM 不是近似目标：每个样本回归「给定 x_0 的确定箭头」，x_0 的随机性在期望里平均成真 score', 26, 9.5));
  return scene(720, 350, body, { label: 'DSM：多个来源 x_0 的条件 score 箭头汇入 x_t，加权平均得边缘 score；高斯核下回归靶为注入噪声' }).svg();
}

/* ============================================================
 * 7.3 §8（afterHeading）— EDM 三轴解耦
 * ============================================================ */
function edmAxes() {
  const UID = 'p7edm';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('EDM 把设计空间拆成互不纠缠的三轴：调任何一个不必重证其余'));
  const rows = [
    ['proj', 60, '网络预处理', 'D = c_skip·x + c_out·F(c_in·x; c_noise)', '单位方差', '端点恒等旁路接管'],
    ['norm', 130, '损失权重 + σ 采样', 'λ(σ) = 1/c_out²；log-normal 采 σ', '跨 σ 均匀', '哪些噪声水平多训'],
    ['attn', 200, '采样器', 'PF-ODE + Heun 二阶', '2 NFE/步', '阶数是质量/NFE 旋钮'],
  ];
  rows.forEach(([g, y, name, sub, m, ms]) => {
    body.push(statCard(UID, g, 36, y, 648, 52, ROLE_STROKE[g], name, sub, m, ms));
  });
  body.push(sumBar(36, 268, 648, 'σ 坐标：VP 时 σ(t) = SNR(t)^(−1/2)（式 26）；7.2 的三种参数化是预处理外壳的特例位置', 26, 9.5));
  body.push(sealCallout(36, 302, 648, 'schedule、参数化、权重、求解器在方程层面互相正交——这是统一框架付给工程的直接红利', 26, 9.5));
  return scene(720, 342, body, { label: 'EDM 三轴：网络预处理、损失权重与 σ 采样、采样器，互相正交' }).svg();
}

/* ============================================================
 * 7.4 §2.3（afterHeading）— DDIM 的 η 滑杆
 * ============================================================ */
function ddimSlider() {
  const UID = 'p7eta';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('DDIM 的 η 滑杆：σ_t = η·√β̃_t 在两个端点之间滑动，边缘分布始终不变'));
  // 滑杆
  body.push(`<line class="dia-edge strong" x1="120" y1="150" x2="600" y2="150"/>`);
  body.push(`<circle cx="360" cy="150" r="7" fill="var(--seal)" stroke="var(--paper-raised)" stroke-width="2"/>`);
  body.push(cap(360, 130, 'η ∈ [0,1]：随机性滑杆', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  const left = gnode(UID, { id: 'l', x: 40, y: 190, w: 220, h: 56, role: 'proj', title: 'η = 0 · DDIM', sub: 'σ=0 全确定 · 式 (5)', mono: true, titleSize: 12, subSize: 9.5 });
  const right = gnode(UID, { id: 'r', x: 460, y: 190, w: 220, h: 56, role: 'cache', title: 'η = 1 · DDPM', sub: 'σ=√β̃ 收回 ancestral', mono: true, titleSize: 12, subSize: 9.5 });
  body.push(left.svg, right.svg);
  body.push(`<line class="dia-edge" x1="120" y1="150" x2="120" y2="190"/>`);
  body.push(`<line class="dia-edge" x1="600" y1="150" x2="600" y2="190"/>`);
  body.push(cap(120, 172, '旧噪声全保留', { size: 9, anchor: 'middle' }));
  body.push(cap(600, 172, '新噪声补足', { size: 9, anchor: 'middle' }));
  body.push(pathPulse('M 120 150 L 600 150', { dur: 3.2, r: 3.4 }));
  body.push(sumBar(36, 268, 648, '跳步免重训：式 (5) 只用 (ᾱ_t, ᾱ_{t−1}) 两端点量，任取子序列直接跳，NFE 同比例下降', 26, 9.5));
  body.push(sealCallout(36, 302, 648, '确定性端误差全是截断（可数值分析）；随机端靠多步平均——低 NFE 区间确定性占优', 26, 9.5));
  return scene(720, 342, body, { label: 'DDIM η 滑杆：η=0 全确定 DDIM、η=1 收回 DDPM ancestral，边缘不变、跳步免重训' }).svg();
}

/* ============================================================
 * 7.4 §5.2（afterHeading）— consistency 自一致性
 * ============================================================ */
function consistency() {
  const UID = 'p7cm';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('自一致性（式 26）：同一条 PF-ODE 轨迹上的所有点，映到同一个终点 x_0'));
  // 轨迹曲线 noise→data
  const traj = 'M 90 90 C 240 100, 400 150, 560 210';
  body.push(`<path class="dia-edge strong" d="${traj}"/>`);
  body.push(pathPulse(traj, { dur: 3.6, r: 3.6 }));
  body.push(cap(90, 76, 'x_1（噪声端）', { mono: true, size: 10 }));
  // 轨迹上两点
  [[200, 98, 'x_t'], [380, 142, "x_t'"]].forEach(([x, y, s], i) => {
    body.push(`<circle cx="${x}" cy="${y}" r="5" fill="var(--seal)" stroke="var(--paper-raised)" stroke-width="1.5"/>`);
    body.push(cap(x, y - 12, s, { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
    const d = `M ${x} ${y} C ${x + 60} ${y + 60}, 480 210, 556 214`;
    body.push(`<path class="dia-edge dash" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 2.4, delay: 0.4 + i * 0.4, r: 3.2 }));
  });
  const x0 = gnode(UID, { id: 'x0', x: 560, y: 190, w: 120, h: 44, role: 'data', title: 'x_0', sub: 'f(x_0,0)=x_0', mono: true, subSize: 9 });
  body.push(x0.svg);
  body.push(cap(300, 250, 'f(x_t,t) = f(x_t′,t′)：两处输出一致', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(sumBar(36, 268, 648, '1 步即 x_0 = f(x_1,1)；中途重启（积到 t′ 再加噪重映）免费得 2/4 步档，无需重训', 26, 9.5));
  body.push(sealCallout(36, 302, 648, '边界条件做成恒等式（c_skip(0)=1, c_out(0)=0）：网络不用学「复制输入」，梯度无衰减直达', 26, 9.5));
  return scene(720, 342, body, { label: 'consistency：同一 ODE 轨迹上 x_t 与 x_t′ 都映到同一 x_0，边界条件恒等' }).svg();
}

/* ============================================================
 * 7.5 §3（afterHeading）— 两点数据集的边际场平均
 * ============================================================ */
function twoPoint() {
  const UID = 'p7tp';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('最小例子：两点数据集在 x=0 处条件速度互相抵消，边际场 u_t(0)=E[ε]=0'));
  const a = gnode(UID, { id: 'a', x: 60, y: 120, w: 130, h: 48, role: 'proj', title: '+a 来源', sub: '条件速度 ε−a', mono: true, subSize: 9.5 });
  const b = gnode(UID, { id: 'b', x: 530, y: 120, w: 130, h: 48, role: 'proj', title: '−a 来源', sub: '条件速度 ε+a', mono: true, subSize: 9.5 });
  const c = gnode(UID, { id: 'c', x: 290, y: 120, w: 140, h: 48, role: 'attn', title: 'x = 0', sub: '后验各占一半', mono: true, subSize: 9.5 });
  body.push(a.svg, b.svg, c.svg);
  const d1 = 'M 190 144 L 290 144';
  const d2 = 'M 530 144 L 430 144';
  body.push(`<path class="dia-edge" d="${d1}"/>`);
  body.push(`<path class="dia-edge" d="${d2}"/>`);
  body.push(pathPulse(d1, { dur: 2.0, r: 3.4 }));
  body.push(pathPulse(d2, { dur: 2.0, delay: 0.3, r: 3.4 }));
  body.push(tri(288, 144, 1, 0, 6));
  body.push(tri(432, 144, -1, 0, 6));
  body.push(cap(360, 196, '对称 ⇒ 两条件速度平均后抵消 ⇒ 轨迹在此减速让路', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 216, '靠近 (1−t)a 处后验偏向单源，恢复单源速度', { size: 9.5, anchor: 'middle' }));
  body.push(sumBar(36, 248, 648, '边际场处处是后验加权平均、权重随 x 连续变化——直线条件路径叠加出弯曲边际轨迹', 26, 9.5));
  body.push(sealCallout(36, 282, 648, 'u_t 含后验 p(x_0|x_t)、后验含数据分布：所以边际场「写得出、算不出」，必须换条件靶（§4）', 26, 9.5));
  return scene(720, 322, body, { label: '两点数据集：x=0 处两来源条件速度抵消、边际场为零，靠近单源恢复单源速度' }).svg();
}

/* ============================================================
 * 7.5 §8（afterHeading）— logit-normal 压中段 + shift
 * ============================================================ */
function logitShift() {
  const UID = 'p7ln';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('SD3 的两个 t 旋钮：logit-normal 把样本预算压中段；分辨率 shift 把整条曲线向噪声端平移'));
  // 密度曲线：x=t(0..1)→90..450, y 密度
  const X = (t) => 90 + t * 360;
  body.push(`<line class="dia-edge" x1="90" y1="200" x2="460" y2="200"/>`);
  body.push(tri(464, 200, 1, 0, 7));
  body.push(cap(460, 218, 't →', { size: 10, anchor: 'end' }));
  // uniform 平线
  body.push(`<line x1="${X(0.02)}" y1="160" x2="${X(0.98)}" y2="160" stroke="#8b867a" stroke-width="1.4" stroke-dasharray="5 4"/>`);
  body.push(cap(X(0.5), 150, '均匀：摊到两端', { size: 9, anchor: 'middle' }));
  // logit-normal 钟形（中峰）
  const bell = `M ${X(0.02)} 198 C ${X(0.25)} 196, ${X(0.35)} 90, ${X(0.5)} 88 C ${X(0.65)} 90, ${X(0.75)} 196, ${X(0.98)} 198`;
  body.push(`<path class="dia-edge strong" d="${bell}" style="stroke:var(--seal)"/>`);
  body.push(pathPulse(bell, { dur: 3.4, r: 3.4 }));
  body.push(cap(X(0.5), 76, 'logit-normal(0,1)：压中段', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(X(0.5), 236, '中段 SNR≈1：构图/物体/文字在此决定', { size: 9, anchor: 'middle' }));
  // 右：shift 示意
  body.push(`<line class="dia-edge strong" x1="500" y1="120" x2="680" y2="120"/>`);
  body.push(tri(684, 120, 1, 0, 7));
  body.push(cap(500, 104, 't', { mono: true, size: 10 }));
  body.push(cap(680, 104, '1', { mono: true, size: 10, anchor: 'end' }));
  body.push(`<circle cx="560" cy="120" r="5" fill="#8b867a"/>`);
  body.push(`<circle cx="640" cy="120" r="5" fill="var(--seal)"/>`);
  const dShift = 'M 560 120 C 590 96, 610 96, 640 120';
  body.push(`<path class="dia-edge dash" d="${dShift}"/>`);
  body.push(pathPulse(dShift, { dur: 2.2, r: 3.2 }));
  body.push(tri(638, 118, 0.6, 0.8, 6));
  body.push(cap(600, 88, 'shift s=3', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(600, 146, 'logit(t′)=logit(t)+log s', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(600, 166, '1024² 档：向噪声端平移', { size: 9, anchor: 'middle' }));
  body.push(sealCallout(36, 268, 648, '两个旋钮都在 logit/log-SNR 轴上是线性运算：先采 t 再平移到 t′，复合顺序不影响解读', 26, 9.5));
  return scene(720, 308, body, { label: 'logit-normal 钟形密度压中段对照均匀平线；分辨率 shift 把 t 向噪声端平移（logit 加 log s）' }).svg();
}

/* ============================================================
 * 7.6 §2（afterHeading）— scaling factor = log-SNR 平移
 * ============================================================ */
function scaleShift() {
  const UID = 'p7sf';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('错误的 latent 尺度 = 把整条 noise schedule 在 log-SNR 轴上悄悄平移 2·ln σ_z'));
  // log-SNR 轴
  body.push(`<line class="dia-edge" x1="90" y1="210" x2="670" y2="210"/>`);
  body.push(tri(674, 210, 1, 0, 7));
  body.push(cap(670, 228, 'log-SNR →', { size: 10, anchor: 'end' }));
  // t 纵轴：上 = 噪声端（t=1）、下 = 数据端（t=0），与 log-SNR 横轴配对读
  body.push(`<line class="dia-edge" x1="90" y1="210" x2="90" y2="70"/>`);
  body.push(tri(90, 66, 0, -1, 7));
  body.push(cap(82, 76, 't ↑', { size: 10, anchor: 'end' }));
  // nominal 曲线
  const nom = 'M 110 90 C 250 100, 400 150, 640 196';
  body.push(`<path class="dia-edge strong" d="${nom}" style="stroke:var(--seal)"/>`);
  body.push(pathPulse(nom, { dur: 3.6, r: 3.4 }));
  body.push(cap(150, 78, '名义 schedule（单位方差假设）', { size: 9.5, color: 'var(--seal-deep)' }));
  // 未缩放：整体右移（σ_z>1 → SNR_eff 更大 → 同 t 更靠数据端）
  const off = 'M 190 90 C 330 100, 480 150, 660 196';
  body.push(`<path class="dia-edge dash" d="${off}" style="stroke:#8b867a"/>`);
  body.push(cap(430, 120, '未缩放：平移 2·ln σ_z', { size: 9.5, anchor: 'middle' }));
  // 平移箭头
  const dArr = 'M 300 130 L 380 130';
  body.push(`<path class="dia-edge" d="${dArr}"/>`);
  body.push(tri(378, 130, 1, 0, 6));
  body.push(sumBar(36, 248, 648, 's = 1/σ̂_z = 0.18215（σ̂_z≈5.49）：预乘 z 把 SNR_eff 拉回名义值，schedule 恢复设计语义', 26, 9.5));
  body.push(sealCallout(36, 282, 648, '换 VAE 必重测 latent 逐分量标准差并同步换 s 与 decode 侧除法——否则质量静默劣化、无报错', 26, 9.5));
  return scene(720, 322, body, { label: 'scaling factor：未缩放 latent 使 log-SNR 曲线整体平移 2 ln σ_z，s=0.18215 拉回名义' }).svg();
}

/* ============================================================
 * 7.6 §3（afterHeading）— 四路条件注入
 * ============================================================ */
function condRoutes() {
  const UID = 'p7cond';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('条件注入四路：注入位置 / 增量参数 / 逐层开销 / 条件是否被逐层更新'));
  const rows = [
    ['attn', 56, 'cross-attention', '每 block 插一层', 'O(NM)', '文本静态只读'],
    ['norm', 116, '通道 concat', '仅输入层', '≈0', '需空间对齐'],
    ['proj', 176, 'in-context 拼接', '整条序列', 'N²→(N+M)²', '条件逐层更新'],
    ['cache', 236, 'adaLN(-Zero) 调制', '不进序列，调 LN', '≈0', '静态全局向量'],
  ];
  rows.forEach(([g, y, name, sub, m, ms]) => {
    body.push(statCard(UID, g, 36, y, 648, 48, ROLE_STROKE[g], name, sub, m, ms));
  });
  body.push(sealCallout(36, 300, 648, 'DiT 同主干消融：adaLN-Zero FID 最好且几乎免费；cross-attn 与 in-context 多付算力却没换来质量', 26, 9.5));
  return scene(720, 340, body, { label: '四路条件注入对照：cross-attention、concat、in-context、adaLN 调制的位置/开销/条件更新' }).svg();
}

/* ============================================================
 * 7.7 §2（afterHeading）— SDXL micro-conditioning + base/refiner
 * ============================================================ */
function sdxlSplit() {
  const UID = 'p7sdxl';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('SDXL：micro-conditioning 把裁剪坐标写进条件；base+refiner 沿 t 轴分工'));
  // 条件 chips
  const chips = ['原尺寸 (h_0,w_0)', '裁剪坐标 (c_y,c_x)', '目标尺寸 (h_t,w_t)'];
  chips.forEach((s, i) => {
    body.push(gradCard(UID, 'plain', 36 + i * 220, 56, 200, 34, '#c6c0af', 8));
    body.push(cap(136 + i * 220, 77, s, { size: 9.5, anchor: 'middle' }));
  });
  body.push(cap(360, 108, 'Fourier 嵌入 → 拼进 time embedding 通路（式 1/2）', { size: 9.5, anchor: 'middle' }));
  // t 轴分工
  body.push(`<line class="dia-edge strong" x1="80" y1="170" x2="640" y2="170"/>`);
  body.push(tri(644, 170, 1, 0, 7));
  body.push(cap(80, 156, 't=1 噪声', { mono: true, size: 9.5 }));
  body.push(cap(640, 156, 't=0 数据', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="163" width="330" height="14" rx="4"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="410" y="163" width="230" height="14" rx="4"/>`);
  body.push(cap(245, 196, 'base 2.6B：构图', { size: 9.5, anchor: 'middle' }));
  body.push(cap(525, 196, 'refiner：低噪声段精修纹理', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(410, 156, 't_s 切换', { mono: true, size: 9, anchor: 'middle' }));
  body.push(sumBar(36, 224, 648, '推理固定 (c_y,c_x)=(0,0)、(h_0,w_0)=(h_t,w_t)：采样落在「全幅构图」条件模式——标注替代丢弃', 26, 9.5));
  body.push(sealCallout(36, 258, 648, '沿 t 轴分工同构 MoE 沿 token 轴：两个专家各只在自己擅长的噪声区间分配容量', 26, 9.5));
  return scene(720, 298, body, { label: 'SDXL：尺寸/裁剪坐标作微条件，base 负责高噪声构图、refiner 负责低噪声精修，沿 t 轴切换' }).svg();
}

/* ============================================================
 * 7.7 §3（afterHeading）— Imagen 像素级联 + 误差隔离
 * ============================================================ */
function imagenCascade() {
  const UID = 'p7img';
  const body = [gradDefs(UID, ROLE_GRADS)];
  body.push(figTitle('Imagen 像素级联（式 3）：64² 定构图 → 256² → 1024² 补细节；SR 训练时对条件图加噪做误差隔离'));
  const stages = [
    ['proj', 40, 'base 64²', '全局构图', 'text-conditional'],
    ['norm', 260, 'SR 64→256', '局部补全', '条件=上采样低清+文本'],
    ['attn', 480, 'SR 256→1024', '高频纹理', '条件=上采样低清+文本'],
  ];
  stages.forEach(([g, x, name, sub, ms], i) => {
    body.push(statCard(UID, g, x, 70, 200, 56, ROLE_STROKE[g], name, sub, '', ms));
    if (i < 2) {
      const d = `M ${x + 200} 98 L ${x + 220} 98`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(pathPulse(d, { dur: 1.6, delay: i * 0.4, r: 3.4 }));
      body.push(tri(x + 218, 98, 1, 0, 6));
    }
  });
  body.push(cap(360, 150, '训练 SR：低清条件图加少量高斯噪声 + 噪声水平作额外条件', { size: 9.5, anchor: 'middle' }));
  body.push(cap(360, 170, '推理 SR：输入干净低清图、条件拨到最低增广档', { size: 9.5, anchor: 'middle' }));
  body.push(sumBar(36, 200, 648, '与 LDM 对照：同一份复杂度，LDM 压进表示空间（单模型 latent），Imagen 摊进模型链（像素级联）', 26, 9.5));
  body.push(sealCallout(36, 234, 648, '误差隔离：下游按「上游输出有噪」建模，SR 学会不全信输入高频、按文本自己重画细节', 26, 9.5));
  return scene(720, 274, body, { label: 'Imagen 三级像素级联 64→256→1024，SR 训练加噪做误差隔离、推理用干净低清图' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '07-diffusion-image-generation/01-generative-model-map', replacesBlock: 0, title: 'Part 7 章节地图：推导链与收口', svg: chapterMap },
  { slug: '07-diffusion-image-generation/02-ddpm', replacesBlock: 0, title: '前向 q 链 / 反向 p_θ 链：跳步直达', svg: ddpmChain },
  { slug: '07-diffusion-image-generation/02-ddpm', replacesBlock: 1, title: '训练循环 vs 采样循环', svg: ddpmTrainSample },
  { slug: '07-diffusion-image-generation/02-ddpm', replacesBlock: 2, title: 'ε_θ 的 I/O 契约：U-Net 下-上采样 + skip', svg: unetContract },
  { slug: '07-diffusion-image-generation/03-score-sde', replacesBlock: 0, title: '前向 SDE 与两条反向动力学', svg: sdeOdeMap },
  { slug: '07-diffusion-image-generation/04-sampling-and-guidance', replacesBlock: 0, title: 'ancestral 采样环：T 步 = T 次 NFE', svg: ancestralLoop },
  { slug: '07-diffusion-image-generation/04-sampling-and-guidance', replacesBlock: 1, title: '步数-质量曲线：solver 阶数与蒸馏', svg: nfeQuality },
  { slug: '07-diffusion-image-generation/05-flow-matching', replacesBlock: 0, title: 'flow map：密度的 pushforward', svg: flowMap },
  { slug: '07-diffusion-image-generation/05-flow-matching', replacesBlock: 1, title: '条件直线 vs 边际弯曲', svg: condVsMarginal },
  { slug: '07-diffusion-image-generation/06-latent-diffusion-and-dit', replacesBlock: 0, title: '像素 → latent：扩散的两阶段分工', svg: latentPipeline },
  { slug: '07-diffusion-image-generation/06-latent-diffusion-and-dit', replacesBlock: 1, title: 'MMDiT 一个 block 的双流数据流', svg: mmditFlow },
  { slug: '07-diffusion-image-generation/07-t2i-systems-and-ar-image', replacesBlock: 0, title: 'SD3 整机数据流', svg: sd3Pipeline },
  { slug: '07-diffusion-image-generation/07-t2i-systems-and-ar-image', replacesBlock: 1, title: 'VAR：next-scale 的尺度链', svg: varScales },
  { slug: '07-diffusion-image-generation/07-t2i-systems-and-ar-image', replacesBlock: 2, title: 'MaskGIT：置信度 remask 的迭代并行解码', svg: maskgitRounds },
  { slug: '07-diffusion-image-generation/01-generative-model-map', afterHeading: /^## 7\. 五家族对照总表/, title: '五家族的两轴定位：似然 × 采样步数', svg: familyMap },
  { slug: '07-diffusion-image-generation/02-ddpm', afterHeading: /^### 4\.1 ELBO 三项分解/, title: 'ELBO 三项分解：端点 / 逐时 / 重建', svg: elboThree },
  { slug: '07-diffusion-image-generation/02-ddpm', afterHeading: /^### 4\.3 SNR weighting/, title: '严格 ELBO 权重 vs L_simple', svg: snrWeight },
  { slug: '07-diffusion-image-generation/03-score-sde', afterHeading: /^## 3\. Denoising score matching/, title: 'DSM：边缘 score = 条件 score 后验均值', svg: dsmAverage },
  { slug: '07-diffusion-image-generation/03-score-sde', afterHeading: /^## 8\. 工程化收口/, title: 'EDM 三轴解耦', svg: edmAxes },
  { slug: '07-diffusion-image-generation/04-sampling-and-guidance', afterHeading: /^### 2\.3 两个端点/, title: 'DDIM 的 η 滑杆', svg: ddimSlider },
  { slug: '07-diffusion-image-generation/04-sampling-and-guidance', afterHeading: /^### 5\.2 consistency models/, title: 'consistency：轨迹自一致性', svg: consistency },
  { slug: '07-diffusion-image-generation/05-flow-matching', afterHeading: /^## 3\. FM 目标/, title: '两点数据集：边际场是后验平均', svg: twoPoint },
  { slug: '07-diffusion-image-generation/05-flow-matching', afterHeading: /^## 8\. /, title: 'logit-normal 压中段 + 分辨率 shift', svg: logitShift },
  { slug: '07-diffusion-image-generation/06-latent-diffusion-and-dit', afterHeading: /^## 2\. Scaling factor/, title: 'scaling factor = log-SNR 轴平移', svg: scaleShift },
  { slug: '07-diffusion-image-generation/06-latent-diffusion-and-dit', afterHeading: /^## 3\. 条件注入三机制/, title: '四路条件注入对照', svg: condRoutes },
  { slug: '07-diffusion-image-generation/07-t2i-systems-and-ar-image', afterHeading: /^## 2\. SDXL/, title: 'SDXL：微条件 + base/refiner 分工', svg: sdxlSplit },
  { slug: '07-diffusion-image-generation/07-t2i-systems-and-ar-image', afterHeading: /^## 3\. Imagen/, title: 'Imagen 像素级联与误差隔离', svg: imagenCascade },
];
