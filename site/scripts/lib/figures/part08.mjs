// Part 8（08-multimodal-llm）场景图：替换各章无语言围栏 ASCII 块 + 无图主要节的签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow 软阴影 + 缓动脉冲 + 设计化 callout）。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro / fig-check 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 figure.css 统一降级。
// part08-10.mjs 的两张 Part08 插入图（8.1 三接入点、8.5 三路线）在同文件内单独升级，注册表不动。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影（标准角色调色：暖→冷 ramp，朱砂强调代价/陷阱）
const STD_GRADS = [
  ['data', '#f7edde', '#f0e1c8'], ['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#ecf0f6', '#dfe6ef'],
  ['op', '#f0f0f4', '#e4e4ec'], ['cache', '#f5efe2', '#ece0c8'], ['norm', '#ecf2ec', '#dfe9df'],
  ['plain', '#fbf7ef', '#f4ecdd'], ['cool', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'],
  ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'],
];
const STROKES = { data: '#cbb98d', attn: '#cf9d92', proj: '#aebcd2', op: '#b6b6c4', cache: '#cbb98d', norm: '#a9bfa9', plain: '#c6c0af', cool: '#9fb0c6', ok: '#a9bfa9', bad: '#cf9d92', seal: '#a83228', warm: '#b3a077' };
const gradDefs = (UID) =>
  `<defs>${STD_GRADS.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('')}` +
  `<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
const gradCard = (UID, g, x, y, w, h, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${STROKES[g]}" stroke-width="1.1"/></g>`;

// 渐变节点卡：与 kit node 同几何/同端口/同字级阶梯，副标显式字号防溢框
const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
function gnode(UID, role, { id, x, y, w, h = 56, title, sub, mono = false, titleSize = 12.5, subSize = 10 }) {
  const cx = x + w / 2;
  const lines = [];
  if (title) lines.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${cx}" y="${sub ? y + h / 2 - 4 : y + h / 2 + 5}" text-anchor="middle" font-size="${titleSize}">${esc(title)}</text>`);
  if (sub) lines.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${cx}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="${subSize}">${esc(sub)}</text>`);
  return {
    id, x, y, w, h,
    right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h],
    svg: gradCard(UID, role, x, y, w, h, 12) + lines.join(''),
  };
}

// 手工路径上的缓动脉冲（spline 配速：端点慢中段快），渐变引用页面级固定 id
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

// 设计化 callout：朱砂底 = 代价/陷阱/关键结论；纸面底 = 公式汇总
const sealCallout = (x, y, w, h, text, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, color: 'var(--seal-deep)' });
const sumBar = (x, y, w, h, text, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { mono: true, size, weight: '650' });

/* ============================================================
 * 8.1 §2 — 组件链：vision encoder → connector → LLM（block 0）
 * ============================================================ */
function componentChain() {
  const UID = 'c81a';
  const body = [gradDefs(UID)];
  const nodes = [];
  const X = 120, W = 210;

  body.push(cap(36, 28, '三段链（式 2）：v = φ(z_img)——继承两份预训练资产，新增训练只发生在接缝 φ', { size: 12, color: 'var(--ink-soft)' }));

  const defs = [
    { id: 'x', y: 40, h: 40, role: 'data', title: 'x_img [H, W, 3]', mono: true, note: '输入图像 · 像素空间' },
    { id: 'enc', y: 100, h: 44, role: 'attn', title: 'vision encoder', mono: true, sub: '视觉塔 · ViT 族（6.1）', note: '冻结或微调（§5）· 对比预训练资产（6.2）' },
    { id: 'z', y: 162, h: 40, role: 'data', title: 'z_img [N, d_v]', mono: true, note: 'N = HW/p²（6.1 式 3）· 进 LLM 只取 patch tokens' },
    { id: 'phi', y: 224, h: 44, role: 'proj', title: 'connector φ', mono: true, sub: 'd_v → d_llm · N → M', note: '式 (2)：换宽度、可改 token 数；家族归 8.2' },
    { id: 'v', y: 286, h: 40, role: 'data', title: 'v [M, d_llm]', mono: true, note: 'M：每图视觉 token 数——透传 M = N、瓶颈 M = B' },
    { id: 'llm', y: 348, h: 44, role: 'attn', title: 'LLM（语言塔）', sub: 'decoder-only · 全套结构复用', note: '接入三选一（§3）；多图/视频 = 同一形式推广' },
  ];
  const ns = defs.map((d) => {
    const n = gnode(UID, d.role, { id: d.id, x: X, y: d.y, w: W, h: d.h, title: d.title, sub: d.sub, mono: d.mono ?? false, titleSize: 13, subSize: 10.5 });
    nodes.push(n); body.push(n.svg);
    return { ...d, n };
  });

  // 接缝 φ 高亮（虚线分区；标注放左侧留白，避免压节点文字）
  body.push(zone({ x: 96, y: 216, w: 258, h: 60, tone: 'seal' }));
  body.push(cap(88, 240, '接缝 φ', { size: 10.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(88, 256, '唯一必训组件', { size: 10.5, anchor: 'end', color: 'var(--seal-deep)' }));

  // 右侧注记
  ns.forEach((d) => body.push(cap(400, d.y + d.h / 2 + 4, d.note, { size: 10.5 })));

  // 竖向主链：脉冲逐段下行
  for (let i = 0; i < ns.length - 1; i++) {
    body.push(edge(ns[i].n, ns[i + 1].n, { nodes, portFrom: ns[i].n.bottom, portTo: ns[i + 1].n.top, pulse: true, dur: 1.6, delay: i * 0.35, uid: UID, eid: i, arrow: false }));
  }

  body.push(sealCallout(36, 408, 648, 26, '为什么分三段：视觉塔已吃过 4 亿图文对、LLM 已吃过万亿 token；端到端单塔要把两份能力重学一遍（§2）'));
  return scene(720, 442, body, { label: 'VLM 三段组件链：vision encoder 到 connector 到 LLM，接缝 φ 是唯一必训组件' }).svg();
}

/* ============================================================
 * 8.1 §3.1 — input-level 序列布局（block 1，式 3）
 * ============================================================ */
function inputLevelLayout() {
  const UID = 'c81b';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 30, '式 (3)：v 当作 M 个「外来 token」的 embedding 行，展开到 <image> 占位符位置', { size: 12, color: 'var(--ink-soft)' }));

  const segs = [
    { id: 'sys', x: 40, w: 104, role: 'plain', title: 'sys tokens', mono: true },
    { id: 'u1', x: 156, w: 128, role: 'data', title: 'user prompt 前半', mono: true, ts: 11.5 },
    { id: 'v', x: 291, w: 160, role: 'proj', title: 'v₁ … v_M', mono: true, sub: 'M 个视觉 embedding 行', ss: 10 },
    { id: 'u2', x: 465, w: 128, role: 'data', title: 'user prompt 后半', mono: true, ts: 11.5 },
  ];
  const ns = segs.map((s) => {
    const n = gnode(UID, s.role, { id: s.id, x: s.x, y: 84, w: s.w, h: 46, title: s.title, sub: s.sub, mono: s.mono ?? false, titleSize: s.ts ?? 13, subSize: s.ss ?? 10 });
    nodes.push(n); body.push(n.svg);
    return n;
  });

  // 占位符展开处标注（v 段上方）
  body.push(`<line class="dia-edge" x1="371" y1="66" x2="371" y2="82"/>`);
  body.push(cap(371, 60, '<image> 占位符展开处', { size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 因果 LLM 横贯
  const llm = gnode(UID, 'attn', { id: 'llm', x: 150, y: 190, w: 420, h: 52, title: '因果 LLM', sub: '同一份 causal mask · 位置编码 · next-token loss', subSize: 10.5 });
  nodes.push(llm); body.push(llm.svg);

  const targets = [200, 290, 380, 470];
  ns.forEach((n, i) => {
    body.push(edge(n, [targets[i], 190], { nodes, portFrom: n.bottom, pulse: true, dur: 1.8, delay: i * 0.2, uid: UID, eid: i, arrow: false }));
  });

  body.push(cap(36, 272, '对 LLM 而言，图像 = 一段「不在词表里、但形状合法的 embedding 行序列」（§3.1）', { size: 11 }));
  body.push(sealCallout(36, 284, 648, 26, '代价：M 个 token 全额占 context 与 KV cache（§4）；LLM 必须参与训练（§5）'));
  return scene(720, 318, body, { label: 'input-level 接入：视觉 embedding 展开进输入序列，因果 LLM 照旧处理' }).svg();
}

/* ============================================================
 * 8.1 §3.2（afterHeading）— gated xattn：零初始化恒等 + 门可学开
 * ============================================================ */
function gatedXattn() {
  const UID = 'c81c';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '冻结 LLM 层间插新层：文本隐状态经 cross-attention 读视觉特征；门零初始化，起步等于原模型', { size: 12, color: 'var(--ink-soft)' }));

  const spine = [
    { id: 'l0', y: 56, role: 'plain', title: 'LLM 层（冻结）', sub: '原参数一行不动' },
    { id: 'x0', y: 116, role: 'attn', title: '插入层：gated xattn', sub: 'tanh(α)·XAttn + tanh(α′)·FFN' },
    { id: 'l1', y: 176, role: 'plain', title: 'LLM 层（冻结）', sub: '文本 token 在此看不到图像' },
    { id: 'x1', y: 236, role: 'attn', title: '插入层：gated xattn', sub: 'α, α′ 逐层可学 · 零初始化' },
    { id: 'l2', y: 296, role: 'plain', title: 'LLM 层（冻结）', sub: '输入序列长度仍是 T' },
  ];
  const ns = spine.map((s) => {
    const n = gnode(UID, s.role, { id: s.id, x: 36, y: s.y, w: 210, h: 48, title: s.title, sub: s.sub, titleSize: 12, subSize: 9.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < ns.length - 1; i++) {
    body.push(edge(ns[i], ns[i + 1], { nodes, portFrom: ns[i].bottom, portTo: ns[i + 1].top, pulse: true, dur: 1.4, delay: i * 0.25, uid: UID, eid: i, arrow: false }));
  }

  const z = gnode(UID, 'data', { id: 'z', x: 470, y: 150, w: 214, h: 56, title: 'z_img（视觉 K/V）', sub: '每插入层各算一次 · decode 全程复用', titleSize: 12, subSize: 9.5 });
  nodes.push(z); body.push(z.svg);
  [ns[1], ns[3]].forEach((n, i) => {
    body.push(edge(z, n, { nodes, portFrom: z.left, portTo: n.right, pulse: true, dur: 1.8, delay: 0.5 + i * 0.4, uid: UID, eid: `z${i}` }));
    body.push(arrowHead(n.right[0], n.right[1], -1, 0));
  });
  body.push(cap(470, 232, '视觉不占输入位置：KV cache 长度仍是 T，不是 T + M', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(470, 250, '融合只发生在插入层——交互深度由插入层数量与位置决定', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 360, 648, 26, 'h ← h + tanh(α)·XAttn(h, z_img)：tanh(0) = 0 ⇒ 起步逐点等于原冻结 LLM（式 4–6）'));
  body.push(sealCallout(36, 396, 648, 26, '门在零点斜率为 1：第一步就收满额梯度，新结构「从零被学开」而不是一上手就扰动预训练权重'));
  return scene(720, 430, body, { label: 'Flamingo gated xattn：冻结 LLM 层间插入零初始化门控 cross-attention，起步恒等原模型，视觉 K/V 不占输入序列' }).svg();
}

/* ============================================================
 * 8.1 §4（afterHeading）— token 预算：窗口 / 显存 / 算力三重消耗
 * ============================================================ */
function tokenBudget() {
  const UID = 'c81d';
  const body = [gradDefs(UID)];

  body.push(cap(36, 28, '每个视觉 token 同时消耗窗口长度、显存与 prefill 算力——先看每图三个标准数', { size: 12, color: 'var(--ink-soft)' }));

  // 面板 A：每图 token（1 px = 12.5 tokens）
  body.push(cap(36, 56, '每图进 LLM 的视觉 token 数（input-level，M = N）', { size: 10.5, weight: '650' }));
  const rowsA = [
    ['224 档单图（初代 LLaVA）', 256, 'cool'],
    ['336 档单图（LLaVA-1.5 起）', 576, 'cool'],
    ['AnyRes 4 切 + 缩略图（CLIP-336）', 2880, 'warm'],
    ['AnyRes 4 切 + 缩略图（SigLIP-384）', 3645, 'warm'],
  ];
  rowsA.forEach(([lab, v, g], i) => {
    const y = 70 + i * 26;
    body.push(cap(240, y + 11, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="250" y="${y}" width="${(v * 0.08).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(250 + v * 0.08 + 8, y + 11, `${v}`, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  });
  body.push(cap(250, 186, '尺度：1 px = 12.5 token', { size: 8.5, color: 'var(--ink-faint)' }));

  // 面板 B：视频 vs 窗口（1 px = 250 tokens）
  body.push(cap(36, 214, '视频把乘法乘上时间轴，对照 context 硬预算', { size: 10.5, weight: '650' }));
  const rowsB = [
    ['1 min @1fps × 256/帧', 15360, 'seal'],
    ['Qwen2.5-VL-7B 窗口', 128000, 'cool'],
  ];
  rowsB.forEach(([lab, v, g], i) => {
    const y = 228 + i * 26;
    body.push(cap(190, y + 11, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.6 + i * 0.15).toFixed(2)}" x="200" y="${y}" width="${(v * 0.004).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    if (g === 'seal') body.push(cap(200 + v * 0.004 + 8, y + 11, `${v}`, { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
    else body.push(cap(708, y + 11, `${v}`, { mono: true, size: 9.5, anchor: 'end', color: 'var(--ink-soft)' }));
  });
  body.push(cap(200, 292, '尺度：1 px = 250 token', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(430, 236, '十张 AnyRes 4 切图 = 28800；', { size: 9.5 }));
  body.push(cap(430, 250, '30 页扫描 PDF 按 4 切 = 86400，窗口见底', { size: 9.5 }));

  body.push(sealCallout(36, 310, 648, 40, 'KV cache 按 token 计：28 层 × 2(K+V) × 4 KV head × 128 头维 × 2 B(bf16) = 57344 B ≈ 56 KB；2880 token 的图仅 KV 增量约 165 MB', 9));
  body.push(cap(36, 368, 'prefill 的 attention 配对数还按 T² 计——token 预算是硬约束，8.2 的压缩技术全部对着它做除法', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 380, body, { label: 'token 预算：每图 256/576/2880/3645 与视频 15360 对照 128000 窗口，KV cache 56 KB/token，2880 token 图约 165 MB' }).svg();
}

/* ============================================================
 * 8.2 §3.1 — Q-Former 结构逐行讲解（block 0）
 * ============================================================ */
function qformerFlow() {
  const UID = 'c82a';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(30, 26, 'Q-Former（BLIP-2）：N = 576 个 patch → 恒 32 个输出——不是映射而是取舍（式 3–7）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 24, y: 110, w: 190, h: 96, label: '冻结 ViT（梯度不回传）' }));
  const zimg = gnode(UID, 'data', { id: 'z', x: 40, y: 134, w: 158, h: 48, title: 'z_img [N × d_v]', mono: true, sub: '冻结 ViT · N = 576', titleSize: 12.5, subSize: 10 });
  nodes.push(zimg); body.push(zimg.svg);

  body.push(zone({ x: 246, y: 40, w: 318, h: 316 }));
  body.push(cap(262, 350, 'Q-Former（约 1.9 亿参数）', { mono: true, size: 10.5 }));
  const q = gnode(UID, 'proj', { id: 'q', x: 300, y: 62, w: 160, h: 44, title: 'Q：32 个可学 query', sub: '[32 × 768]', titleSize: 12, subSize: 10 });
  const sa = gnode(UID, 'attn', { id: 'sa', x: 280, y: 132, w: 240, h: 48, title: '共享 self-attn [Q; U]', mono: true, sub: '参数共享 · mask 按目标切换', titleSize: 12.5, subSize: 10 });
  const xa = gnode(UID, 'op', { id: 'xa', x: 280, y: 212, w: 220, h: 48, title: 'XAttn(LN(Q′), z_img)', mono: true, sub: '隔层插入 · K/V 来自冻结 ViT', titleSize: 11.5, subSize: 10 });
  const qo = gnode(UID, 'data', { id: 'qo', x: 280, y: 292, w: 150, h: 44, title: 'Q_out [32 × 768]', mono: true, titleSize: 12 });
  [q, sa, xa, qo].forEach((n) => { nodes.push(n); body.push(n.svg); });

  const u = gnode(UID, 'data', { id: 'u', x: 580, y: 62, w: 120, h: 44, title: 'U [T × 768]', mono: true, sub: '文本 token', titleSize: 12.5, subSize: 10 });
  const tout = gnode(UID, 'plain', { id: 'to', x: 576, y: 132, w: 128, h: 48, title: '文本侧输出', sub: 'ITC / ITM / ITG', subSize: 10 });
  const wp = gnode(UID, 'proj', { id: 'wp', x: 576, y: 228, w: 110, h: 44, title: '线性投影', sub: '到 d_llm · stage 2', titleSize: 12.5, subSize: 9.5 });
  const v = gnode(UID, 'data', { id: 'v', x: 576, y: 292, w: 112, h: 44, title: 'v [32 × d_llm]', mono: true, sub: '拼进 LLM 前缀', titleSize: 11, subSize: 9.5 });
  [u, tout, wp, v].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(edge(q, sa, { nodes, portFrom: q.bottom, portTo: [380, 132], pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 0, arrow: false }));
  body.push(edge(u, [480, 132], { nodes, portFrom: u.bottom, pulse: true, dur: 1.6, delay: 0.35, uid: UID, eid: 1, arrow: false }));
  body.push(edge(zimg, xa, { nodes, portFrom: zimg.right, portTo: xa.left, pulse: true, dur: 2.0, delay: 0.6, uid: UID, eid: 2 }));
  body.push(arrowHead(xa.left[0], xa.left[1], 1, 0));
  body.push(cap(206, 200, '作为 K/V（隔层）', { size: 10, color: 'var(--ink-faint)' }));
  body.push(edge(sa, xa, { nodes, portFrom: [360, 180], portTo: [360, 212], pulse: true, dur: 1.6, delay: 0.9, uid: UID, eid: 3, arrow: false }));
  body.push(edge(sa, tout, { nodes, portFrom: sa.right, portTo: tout.left, pulse: true, dur: 1.6, delay: 0.7, uid: UID, eid: 4 }));
  body.push(arrowHead(tout.left[0], tout.left[1], 1, 0));
  body.push(edge(xa, qo, { nodes, portFrom: [390, 260], portTo: [355, 292], pulse: true, dur: 1.6, delay: 1.2, uid: UID, eid: 5, arrow: false }));
  body.push(edge(qo, wp, { nodes, portFrom: qo.right, portTo: wp.left, pulse: true, dur: 1.4, delay: 1.4, uid: UID, eid: 6 }));
  body.push(arrowHead(wp.left[0], wp.left[1], 1, 0));
  body.push(edge(wp, v, { nodes, portFrom: wp.bottom, portTo: v.top, pulse: true, dur: 1.4, delay: 1.55, uid: UID, eid: 7 }));
  body.push(arrowHead(v.top[0], v.top[1], 0, 1));

  body.push(sealCallout(30, 372, 660, 26, '「文本永远看不到图像特征」：唯一通道 = 32 × 768 瓶颈；取舍函数靠三目标从 129M 对学出（§3.4）'));
  return scene(720, 406, body, { label: 'Q-Former：可学 query 瓶颈与共享 self-attn，文本侧只能经 32 个 query 读图像' }).svg();
}

/* ============================================================
 * 8.2 §3.2 — 三目标的注意力 mask（block 1）
 * ============================================================ */
function qformerMasks() {
  const UID = 'c82b';
  const body = [gradDefs(UID)];
  body.push(cap(36, 28, '同一套参数服务三目标，只换共享 self-attn 的可见性 mask（按论文 Figure 2 重绘）', { size: 12, color: 'var(--ink-soft)' }));

  const CELL = 34, PITCH = 40;
  const panels = [
    { x: 64, title: 'ITC（对比）', on: (i, j) => i === j, tri: null, sub: ['queries 与文本互不可见'] },
    { x: 296, title: 'ITM（匹配）', on: () => true, tri: null, sub: ['全双向、互相可见'] },
    { x: 528, title: 'ITG（生成）', on: (i, j) => !(i === 0 && j === 1), tri: [1, 1], sub: ['queries 不见文本；', '文本见全部 queries + causal'] },
  ];
  panels.forEach((p, pi) => {
    body.push(gradCard(UID, 'plain', p.x - 16, 36, 190, 162, 12));
    body.push(cap(p.x, 56, p.title, { mono: true, size: 13, color: 'var(--ink)', weight: 600 }));
    const x0 = p.x + 44, y0 = 86;
    ['Q', 'T'].forEach((t, j) => body.push(cap(x0 + j * PITCH + CELL / 2, y0 - 8, t, { mono: true, size: 11, anchor: 'middle', color: 'var(--ink-soft)' })));
    ['Q', 'T'].forEach((t, i) => body.push(cap(x0 - 12, y0 + i * PITCH + 22, t, { mono: true, size: 11, anchor: 'end', color: 'var(--ink-soft)' })));
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        const x = x0 + j * PITCH, y = y0 + i * PITCH;
        const delay = ((i * 2 + j) * 0.25 + pi * 0.4).toFixed(2);
        if (p.tri && p.tri[0] === i && p.tri[1] === j) {
          body.push(`<rect class="dia-mx-off" x="${x}" y="${y}" width="${CELL}" height="${CELL}" rx="4"/>`);
          body.push(`<polygon class="sig-cell" style="--i:${delay}" points="${x},${y} ${x + CELL},${y} ${x},${y + CELL}" fill="var(--ink)"/>`);
        } else {
          body.push(`<rect class="${p.on(i, j) ? 'dia-mx-on' : 'dia-mx-off'} sig-cell" style="--i:${delay}" x="${x}" y="${y}" width="${CELL}" height="${CELL}" rx="4"/>`);
        }
      }
    }
    p.sub.forEach((s, k) => body.push(cap(p.x, 172 + k * 15, p.sub[k], { size: 10 })));
  });

  body.push(cap(64, 224, '■ 可见 · □ 不可见 · ◤ 下三角 causal（2.4 式 1 惯例）', { size: 10.5 }));
  body.push(cap(64, 244, '读出端：ITC 取 max_k ⟨z̄_q⁽ᵏ⁾, z̄_t⟩（式 4/5）· ITM 逐对二分类（式 6）· ITG caption LM（式 7）', { size: 10.5 }));
  return scene(720, 264, body, { label: 'Q-Former 三目标的注意力可见性 mask：ITC 对角、ITM 全双向、ITG 文本 causal' }).svg();
}

/* ============================================================
 * 8.2 §4（afterHeading）— Perceiver resampler：变长进、定长出
 * ============================================================ */
function resamplerFixed() {
  const UID = 'c82f';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, 'Perceiver resampler：变长视觉特征进、固定 64 个 latent 出——二次项挡在 LLM 之外', { size: 12, color: 'var(--ink-soft)' }));

  const frames = [
    { id: 'f0', y: 64, title: '帧 1 特征', sub: 'N 个 patch' },
    { id: 'f1', y: 116, title: '帧 2 特征', sub: 'N 个 patch' },
    { id: 'f2', y: 168, title: '… 帧 F 特征', sub: '拼时间位置编码后一起当 K/V' },
  ];
  const fs = frames.map((f) => {
    const n = gnode(UID, 'data', { id: f.id, x: 36, y: f.y, w: 170, h: 44, title: f.title, sub: f.sub, titleSize: 12, subSize: 9.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(cap(36, 236, '视频：F 帧 × N 展平，长度随片长涨', { size: 9.5, color: 'var(--ink-faint)' }));

  const xa = gnode(UID, 'op', { id: 'xa', x: 260, y: 116, w: 190, h: 56, title: 'cross-attn：X 读 z_img', sub: 'X = 64 个可学 latent 作 query', titleSize: 12, subSize: 9.5 });
  const out = gnode(UID, 'cool', { id: 'out', x: 500, y: 116, w: 184, h: 56, title: 'V [64 × d]', mono: true, sub: 'M = B = 64，与 N 无关', titleSize: 13, subSize: 10 });
  nodes.push(xa, out); body.push(xa.svg, out.svg);
  fs.forEach((f, i) => body.push(edge(f, xa, { nodes, portFrom: f.right, portTo: xa.left, pulse: true, dur: 1.6, delay: i * 0.25, uid: UID, eid: i, arrow: false })));
  body.push(edge(xa, out, { nodes, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'o' }));
  body.push(arrowHead(out.left[0], out.left[1], 1, 0));
  body.push(cap(500, 196, '之上再堆 latent 自注意力与 FFN 构成 resampler 塔', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 252, 648, 26, '每层 score 矩阵 B × N：复杂度 O(BNd)，而非视觉侧全自注意力的 O(N²d)'));
  body.push(sealCallout(36, 288, 648, 26, '与 Q-Former 同族但分工不同：取舍函数交给下游 LLM 的图文交叉注意力目标端到端学（8.1 接入点 b）'));
  return scene(720, 322, body, { label: 'Perceiver resampler：F 帧变长特征作 K/V，64 个可学 latent 作 query，输出定长 64，复杂度 O(BNd)' }).svg();
}

/* ============================================================
 * 8.2 §5.1 — pixel shuffle：2×2 邻域 → 通道 ×4 → 投影（block 2）
 * 左 24×24 真网格（每格 1 patch，hot = 2×2 邻域）；右 12×12 真网格
 * ============================================================ */
function pixelShuffle() {
  const UID = 'c82c';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '式 (9)(10)：2×2 邻域在通道维上拼接再投影——拼接无损、取舍集中在 W', { size: 12, color: 'var(--ink-soft)' }));

  // 左：24×24 真网格（每格 = 1 patch），hot 2×2 = 被合并的邻域
  body.push(cap(56, 52, 'z_img：24 × 24 × d_v（N = 576）', { mono: true, size: 10.5 }));
  const G = 24, CELL = 5, PITCH = 6, GX = 56, GY = 64;
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const hot = r >= 8 && r <= 9 && c >= 8 && c <= 9;
      body.push(`<rect class="${hot ? 'dia-mx-hot sig-cell' : ''}" ${hot ? `style="--i:${((r + c) * 0.05).toFixed(2)}"` : ''} x="${GX + c * PITCH}" y="${GY + r * PITCH}" width="${CELL}" height="${CELL}" rx="1.5" ${hot ? '' : 'fill="var(--paper-sunk)" stroke="var(--rule)" stroke-width="0.6"'}/>`);
    }
  }
  body.push(cap(GX + 72, 224, 'N = 576（每格 1 patch）', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(56, 240, '朱砂 2×2 = 一个被合并的邻域，虚线取它进 4 个特征', { size: 9, color: 'var(--seal-deep)' }));

  // 中：2×2 邻域 → 4 个特征 → 通道拼接
  const chips = ['z_{2i, 2j}', 'z_{2i, 2j+1}', 'z_{2i+1, 2j}', 'z_{2i+1, 2j+1}'].map((t, i) => {
    const n = gnode(UID, 'data', { id: `c${i}`, x: 250, y: 56 + i * 30, w: 150, h: 24, title: t, mono: true, titleSize: 10.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge([200, 117], chips[0], { nodes, portTo: chips[0].left, dash: true, arrow: false, uid: UID, eid: 'p' }));

  const cat = gnode(UID, 'op', { id: 'cat', x: 430, y: 84, w: 140, h: 56, title: '通道维拼接', sub: '12×12 × 4d_v · 无损', titleSize: 12.5, subSize: 10 });
  const wproj = gnode(UID, 'proj', { id: 'w', x: 442, y: 170, w: 116, h: 48, title: 'W: 4d_v→d_llm', mono: true, sub: '唯一可训处', titleSize: 11.5, subSize: 10 });
  [cat, wproj].forEach((n) => { nodes.push(n); body.push(n.svg); });
  chips.forEach((c, i) => body.push(edge(c, [434, 112], { nodes, portFrom: c.right, pulse: true, dur: 1.4, delay: 0.2 + i * 0.15, uid: UID, eid: `s${i}`, arrow: false })));
  body.push(edge(cat, wproj, { nodes, portFrom: cat.bottom, portTo: wproj.top, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'cw', arrow: false }));

  // 右：12×12 真网格（每格 = 1 合并后 token）
  body.push(cap(576, 52, 'v：12 × 12（M = 144）', { mono: true, size: 10.5 }));
  const RX = 576, RY = 64, RP = 11, RC = 9;
  for (let r = 0; r < 12; r++) {
    for (let c = 0; c < 12; c++) {
      body.push(`<rect class="sig-cell" style="--i:${(1 + (r + c) * 0.06).toFixed(2)}" x="${RX + c * RP}" y="${RY + r * RP}" width="${RC}" height="${RC}" rx="2" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.8"/>`);
    }
  }
  body.push(cap(RX + 66, 224, 'M = 576/4 = 144', { mono: true, size: 10, anchor: 'middle' }));
  body.push(edge(wproj, [RX, 118], { nodes, portFrom: wproj.right, pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'wv', arrow: false }));

  body.push(cap(56, 272, 'token ×r²（÷4）、通道 ×4 互抵守恒；LLM 端 attention 二次项 ×1/16、逐 token 线性项 ×1/4', { size: 11 }));
  body.push(cap(56, 292, 'InternVL pixel_shuffle(0.5) · Qwen spatial_merge = 2（等效 patch 14 → 28）', { size: 10.5 }));
  return scene(720, 310, body, { label: 'pixel shuffle：24×24 网格中 2×2 邻域拼成 4 通道特征再投影，token 数除以 4、通道乘 4' }).svg();
}

/* ============================================================
 * 8.2 §6（afterHeading）— 固定分辨率的信息损失：resize 低通 + 保留需求
 * ============================================================ */
function resolutionLoss() {
  const UID = 'c82g';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '固定 336 档：resize 是不可逆低通——小字在 patchify 之前就糊了，576 个 token 忠实继承损失', { size: 12, color: 'var(--ink-soft)' }));

  const src = gnode(UID, 'data', { id: 'src', x: 36, y: 64, w: 150, h: 64, title: '文档原图', sub: '1568 × 1176', titleSize: 12.5, subSize: 10 });
  const dst = gnode(UID, 'bad', { id: 'dst', x: 240, y: 64, w: 150, h: 64, title: 'resize 进 336×336', sub: '缩放比 336/1568 ≈ 0.214', titleSize: 12, subSize: 9.5 });
  nodes.push(src, dst); body.push(src.svg, dst.svg);
  body.push(edge(src, dst, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(dst.left[0], dst.left[1], 1, 0));
  body.push(cap(36, 152, '12 px 高的字符 → 12 × 0.214 ≈ 2.6 px', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 170, '字符笔画是高频信号，低通第一个砍掉它', { size: 9.5, color: 'var(--ink-faint)' }));

  // 放大 4× 的单个 patch：14 px 边长里混进约 5 行字
  body.push(gradCard(UID, 'plain', 430, 56, 254, 128, 12));
  body.push(cap(446, 78, '一个 patch 放大 4× 看（边长 14 px）', { size: 10, weight: '650' }));
  body.push(`<rect x="446" y="90" width="56" height="56" rx="4" fill="var(--paper-sunk)" stroke="var(--seal)" stroke-width="1.2"/>`);
  for (let i = 0; i < 5; i++) {
    body.push(`<rect x="450" y="${94 + i * 10.4}" width="48" height="5.2" rx="1" fill="var(--ink)" opacity="${0.75 - i * 0.08}"/>`);
  }
  body.push(cap(516, 106, '5 行字的像素加进同一个 token 输入', { size: 9.5 }));
  body.push(cap(516, 122, 'patch 嵌入是线性混合（6.1 式 2）', { size: 9.5 }));
  body.push(cap(516, 138, '下游 connector 无法再把它们分开', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(446, 170, '损失发生在 resize，不在 connector', { size: 9.5, color: 'var(--ink-faint)' }));

  // 保留需求对照（1 px = 25 tokens）
  body.push(cap(36, 214, '要在 patch 粒度保住原图全部可分辨结构，需要多少 token？', { size: 10.5, weight: '650' }));
  const rows = [
    ['固定 336 档实际产出', 576, 'cool'],
    ['保细节所需 (1568/14)×(1176/14) = 112×84', 9408, 'seal'],
  ];
  rows.forEach(([lab, v, g], i) => {
    const y = 228 + i * 26;
    body.push(cap(300, y + 11, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="310" y="${y}" width="${(v * 0.04).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(310 + v * 0.04 + 8, y + 11, `${v}`, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(310, 292, '尺度：1 px = 25 token；9408 / 576 ≈ 16.3×', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 310, 648, 26, '三条出路：切块保局部全分辨率（§7）、不 resize 变长 patchify（§8）、视觉塔吃任意分辨率（§10）——共同代价是 M 上涨'));
  return scene(720, 344, body, { label: '固定分辨率损失：1568×1176 缩到 336 使 12 px 字符变 2.6 px，一个 14 px patch 混约 5 行字；保细节需 9408 token 为 576 的 16.3 倍' }).svg();
}

/* ============================================================
 * 8.2 §7 — AnyRes tiling（block 3）
 * ============================================================ */
function anyresTiling() {
  const UID = 'c82d';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(30, 26, 'AnyRes（LLaVA-NeXT → OneVision）：不硬 resize 整图——切块保局部全分辨率 + 缩略图保全局', { size: 12, color: 'var(--ink-soft)' }));

  const src = gnode(UID, 'data', { id: 'src', x: 24, y: 96, w: 104, h: 56, title: '原图', sub: '1568 × 1176', titleSize: 13, subSize: 10 });
  const pick = gnode(UID, 'op', { id: 'pick', x: 148, y: 96, w: 140, h: 56, title: '选网格（式 11）', sub: '先 max e 平局 min ρ', titleSize: 12, subSize: 9.5 });
  nodes.push(src, pick); body.push(src.svg, pick.svg);

  body.push(zone({ x: 308, y: 28, w: 266, h: 232, label: 'k = 4 块 + 1 缩略图' }));
  const tilePos = [[322, 52], [446, 52], [322, 116], [446, 116]];
  const tiles = tilePos.map(([x, y], i) => {
    const n = gnode(UID, 'data', { id: `t${i}`, x, y, w: 110, h: 48, title: `块 ${i + 1}`, sub: '336×336 → 576', titleSize: 12.5, subSize: 9.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  const thumb = gnode(UID, 'cache', { id: 'th', x: 322, y: 180, w: 234, h: 44, title: '缩略图：整图 → 336×336', sub: '576 tokens（全局）', titleSize: 12, subSize: 10 });
  nodes.push(thumb); body.push(thumb.svg);
  body.push(cap(322, 246, '每块独立过同一 ViT · 块内原生 24×24 PE', { size: 9.5 }));

  const vseq = gnode(UID, 'proj', { id: 'v', x: 584, y: 72, w: 120, h: 52, title: 'v 序列', sub: '(k+1)·N = 2880', titleSize: 13, subSize: 9.5 });
  const llm = gnode(UID, 'attn', { id: 'llm', x: 584, y: 168, w: 120, h: 52, title: 'LLM', sub: '视觉段 2880', titleSize: 13, subSize: 10 });
  nodes.push(vseq, llm); body.push(vseq.svg, llm.svg);

  body.push(edge(src, pick, { nodes, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(pick.left[0], pick.left[1], 1, 0));
  body.push(edge(pick, tiles[0], { nodes, portFrom: pick.right, portTo: tiles[0].left, pulse: true, dur: 1.5, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(tiles[0].left[0], tiles[0].left[1], 1, 0));
  body.push(cap(278, 64, '切 k 块', { size: 9.5, anchor: 'middle' }));
  // 缩略图支路：原图整图缩放（虚线，避让选网格）
  body.push(edge(src, thumb, { nodes, portFrom: src.bottom, portTo: thumb.left, dash: true, arrow: false, uid: UID, eid: 2 }));
  body.push(cap(150, 200, '整图缩放', { size: 9.5 }));
  const vy = [92, 96, 104, 116];
  // 右列两块（块2/块4）右缘直连 v 序列；左列两块（块1/块3）走两行之间的间隙母线绕行，
  // 避免同行直连横穿右列邻卡卡身（几何必然：2×2 并列 + v 序列在右）。
  body.push(edge(tiles[1], [584, vy[1]], { nodes, portFrom: tiles[1].right, pulse: true, dur: 1.5, delay: 0.72, uid: UID, eid: 'v1', arrow: false }));
  body.push(edge(tiles[3], [584, vy[3]], { nodes, portFrom: tiles[3].right, pulse: true, dur: 1.5, delay: 0.96, uid: UID, eid: 'v3', arrow: false }));
  const busTop = `M432 76 L432 106 L568 106 L568 ${vy[0]} L584 ${vy[0]}`;
  const busBot = `M432 140 L432 110 L572 110 L572 ${vy[2]} L584 ${vy[2]}`;
  body.push(`<path class="dia-edge" d="${busTop}"/>`);
  body.push(pathPulse(busTop, { dur: 1.5, delay: 0.6 }));
  body.push(`<path class="dia-edge" d="${busBot}"/>`);
  body.push(pathPulse(busBot, { dur: 1.5, delay: 0.84 }));
  body.push(edge(thumb, [584, 124], { nodes, portFrom: thumb.right, pulse: true, dur: 1.5, delay: 1.1, uid: UID, eid: 'vt', arrow: false }));
  body.push(edge(vseq, llm, { nodes, portFrom: vseq.bottom, portTo: llm.top, pulse: true, dur: 1.5, delay: 1.3, uid: UID, eid: 8, arrow: false }));

  body.push(cap(30, 288, 'M = (k+1)·N = 5 × 576 = 2880（式 12）；视觉塔前向 ×(k+1)、二次项按 2880 平方放大', { size: 11 }));
  body.push(cap(30, 308, 'raster 序拼接、行间可学 newline 向量；LLaVA-OneVision 换 SigLIP-384：5 × 729 = 3645', { size: 10.5 }));
  return scene(720, 324, body, { label: 'AnyRes：切块加缩略图，token 总数 (k+1)·576 = 2880' }).svg();
}

/* ============================================================
 * 8.2 §8（afterHeading）— naive dynamic resolution：token 随分辨率涨落
 * ============================================================ */
function naiveDynamic() {
  const UID = 'c82h';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, 'naive dynamic resolution：不切块、不缩放——原图直接 patchify，token 数随分辨率自然涨落', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    { id: 's0', role: 'data', title: '(H, W) 原图', sub: '等比调到 28 的整数倍' },
    { id: 's1', role: 'op', title: 'patchify p = 14', sub: 'H/14 × W/14 个 patch' },
    { id: 's2', role: 'attn', title: 'ViT · 2D RoPE', sub: '变长序列 · 无表可插值' },
    { id: 's3', role: 'proj', title: 'spatial merge 2×2', sub: '即 r = 0.5 档 shuffle' },
    { id: 's4', role: 'cool', title: 'M = HW/784', sub: '分辨率就是算力旋钮', mono: true },
  ];
  const ns = steps.map((s, i) => {
    const n = gnode(UID, s.role, { id: s.id, x: 36 + i * 135, y: 64, w: 120, h: 56, title: s.title, sub: s.sub, mono: s.mono ?? false, titleSize: 11.5, subSize: 9 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < ns.length - 1; i++) {
    body.push(edge(ns[i], ns[i + 1], { nodes, pulse: true, dur: 1.3, delay: i * 0.25, uid: UID, eid: i }));
    body.push(arrowHead(ns[i + 1].left[0], ns[i + 1].left[1], 1, 0));
  }
  body.push(sumBar(36, 140, 648, 26, '实例 1344×672：96×48 = 4608 patch → merge 后 48×24 = 1152 token（式 13）'));
  body.push(cap(36, 186, '视觉塔 O(N²) 的对策：32 层里大部分 window attention（112 px = 8×8 patch），全局只在第 [7, 15, 23, 31] 层', { size: 9.5, color: 'var(--ink-faint)' }));

  // 同一张 1344×672 图的四方案对照（1 px = 10 tokens）
  body.push(cap(36, 214, '同一张 1344×672 图（宽高比 2:1），四方案每图 token 数', { size: 10.5, weight: '650' }));
  const rows = [
    ['固定 336（宽高比被压坏）', 576, 'cool'],
    ['AnyRes 选 (1,2) + 缩略图', 1728, 'warm'],
    ['Qwen2-VL 系 p14 + merge 2', 1152, 'ok'],
    ['Pixtral p16 无 merge', 3528, 'bad'],
  ];
  rows.forEach(([lab, v, g], i) => {
    const y = 228 + i * 24;
    body.push(cap(240, y + 11, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="250" y="${y}" width="${(v * 0.1).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(250 + v * 0.1 + 8, y + 11, `${v}`, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  });
  body.push(cap(250, 336, '尺度：1 px = 10 token', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(430, 336, 'Qwen 系把 LLM 端预算压到 Pixtral 的约 1/3（1152/3528）', { size: 9.5 }));
  return scene(720, 350, body, { label: 'naive dynamic resolution 管线：patchify 14、变长 ViT 2D RoPE、merge 2×2 得 M=HW/784；1344×672 四方案 576/1728/1152/3528 对照' }).svg();
}

/* ============================================================
 * 8.2 §9.2 — M-RoPE 频段切分 [16, 24, 24]（block 4）
 * ============================================================ */
function mropeSections() {
  const UID = 'c82e';
  const body = [gradDefs(UID)];

  body.push(cap(40, 28, 'head 维 128 = 64 个 2D 旋转块（角度 = 轴坐标 × θ_j）；mrope_section = [16, 24, 24]（config 实测）', { size: 12, color: 'var(--ink-soft)' }));

  const X0 = 60, PITCH = 9.375, CW = 8, Y = 92, H = 36;
  const segs = [
    { j0: 0, j1: 15, cls: 'dia-mx-hot', name: 't 段 · j = 0…15（16 块）', angle: '角度 t·θ_j（最高频）', lam: 'λ：2π → ≈1.6×10²', color: 'var(--seal-deep)' },
    { j0: 16, j1: 39, cls: 'dia-mx-on', name: 'h 段 · j = 16…39（24 块）', angle: '角度 h·θ_j', lam: 'λ：≈2.0×10² → ≈2.8×10⁴', color: 'var(--ink)' },
    { j0: 40, j1: 63, cls: 'dia-mx-warm', name: 'w 段 · j = 40…63（24 块）', angle: '角度 w·θ_j（最低频）', lam: 'λ：≈3.5×10⁴ → ≈5.1×10⁶', color: 'var(--ink-soft)' },
  ];
  segs.forEach((s) => {
    const xa = X0 + s.j0 * PITCH, xb = X0 + (s.j1 + 1) * PITCH;
    body.push(`<line class="dia-edge" x1="${xa}" y1="86" x2="${xb - 2}" y2="86"/>`);
    body.push(`<line class="dia-edge" x1="${xa}" y1="82" x2="${xa}" y2="90"/>`);
    body.push(`<line class="dia-edge" x1="${xb - 2}" y1="82" x2="${xb - 2}" y2="90"/>`);
    body.push(cap((xa + xb) / 2, 74, s.name, { mono: true, size: 10.5, anchor: 'middle', color: s.color }));
    body.push(cap((xa + xb) / 2, 158, s.angle, { size: 10, anchor: 'middle' }));
    body.push(cap((xa + xb) / 2, 176, s.lam, { mono: true, size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  for (let j = 0; j < 64; j++) {
    const seg = j < 16 ? segs[0] : j < 40 ? segs[1] : segs[2];
    body.push(`<rect class="${seg.cls} sig-cell" style="--i:${(j * 0.03).toFixed(2)}" x="${(X0 + j * PITCH).toFixed(1)}" y="${Y}" width="${CW}" height="${H}" rx="2"/>`);
  }
  [[0, '0'], [16, '16'], [40, '40'], [64, '63']].forEach(([j, label]) => {
    const x = j === 64 ? X0 + 64 * PITCH - 2 : X0 + j * PITCH;
    body.push(`<line class="dia-edge" x1="${x}" y1="${Y + H}" x2="${x}" y2="${Y + H + 5}"/>`);
    body.push(cap(x, Y + H + 16, label, { mono: true, size: 9, anchor: j === 64 ? 'end' : 'middle' }));
  });

  body.push(cap(60, 204, 'λ_j = 2π·base^{2j/d_h} = 2π·10^{3j/32}（base = 10⁶，d_h = 128）；三段共用同一条几何级数', { mono: true, size: 10.5 }));
  body.push(cap(60, 224, '读法：空间两轴拿低频长波长 = 全局坐标；t 轴 16 个高频通道承局部时间次序（§9.2）', { size: 10.5 }));
  return scene(720, 240, body, { label: 'M-RoPE：64 个旋转块按 t/h/w 三段切分 16/24/24，波长从 2π 到约 5.1×10⁶' }).svg();
}

/* ============================================================
 * 8.3 §1.1 — loss masking：loss 只落在 response（block 0，式 1）
 * ============================================================ */
function lossMasking() {
  const UID = 'c83a';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '式 (1)：L = −Σ_s m_s·log p(x_s | x_<s)——VLM 没有新 loss，全部新东西在 m_s 怎么取', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 32, y: 62, w: 496, h: 88, label: '条件段：建 KV、供 attend，不计 loss' }));
  body.push(zone({ x: 538, y: 62, w: 150, h: 88, label: 'response：计 loss', tone: 'seal' }));

  const segs = [
    { id: 'sys', x: 42, w: 96, role: 'plain', title: 'system', mono: true, m: 'm_s = 0', hot: false },
    { id: 'u1', x: 148, w: 110, role: 'data', title: 'user 前半', mono: true, m: 'm_s = 0', hot: false },
    { id: 'v', x: 268, w: 130, role: 'proj', title: 'v₁ … v_M', mono: true, m: 'm_s = 0', hot: false },
    { id: 'u2', x: 408, w: 110, role: 'data', title: 'user 后半', mono: true, m: 'm_s = 0', hot: false },
    { id: 'resp', x: 528, w: 150, role: 'attn', title: 'assistant 回答', m: 'm_s = 1', hot: true },
  ];
  segs.forEach((s) => {
    const n = gnode(UID, s.role, { id: s.id, x: s.x, y: 96, w: s.w, h: 44, title: s.title, mono: s.mono ?? false, titleSize: 12.5 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(s.x + s.w / 2, 162, s.m, { mono: true, size: 10.5, anchor: 'middle', color: s.hot ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: s.hot ? 600 : undefined }));
  });

  // 梯度回流：mask 不挡梯度——response 的 loss 顺着 attention 回传到 connector
  const back = 'M 603 96 C 603 42, 333 42, 333 92';
  body.push(`<path class="dia-edge dash" d="${back}"/>`);
  body.push(`<polygon points="333,96 329,88 337,88" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(back, { dur: 2.2, delay: 1.0, r: 3.6 }));
  body.push(cap(468, 48, '梯度顺着 attention 回传到 connector——mask 只作用于 loss（§1.2）', { size: 10.5, anchor: 'middle', color: 'var(--ink-soft)' }));

  body.push(cap(36, 192, 'labels 填 −100：视觉 token 无 ground truth（softmax 给不出标签）、prompt 是条件非目标', { size: 11 }));
  body.push(cap(36, 212, '被 mask 位置不省 forward：照常过全部 L 层、建 KV cache、被 response attend（§1.2）', { size: 11 }));
  body.push(sealCallout(36, 226, 648, 26, 'η = Σm_s/S ≈ 150/3530 ≈ 4%（AnyRes 4 切 + 短回答）⇒ packing 与 dense caption 提 η（§1.3）'));
  return scene(720, 260, body, { label: 'loss masking：只有 response 位置计 loss，条件段建 KV 供 attend，梯度照常回传' }).svg();
}

/* ============================================================
 * 8.3 §2 — 三阶段配方：对齐 → 指令 → 偏好（block 1）
 * ============================================================ */
function stageRecipe() {
  const UID = 'c83b';
  const body = [gradDefs(UID)];

  body.push(cap(36, 26, '同一个式 (1) 跑三个阶段：换数据、换冻结开关（LLaVA 系 / Qwen2.5-VL / Molmo 的共同骨架）', { size: 12, color: 'var(--ink-soft)' }));

  const stages = [
    {
      x: 24, w: 216, label: 'stage 1 · 对齐预训练',
      chips: [{ t: 'ViT 冻', r: 'cache', w: 56 }, { t: 'LLM 冻', r: 'cache', w: 62 }, { t: 'φ 训', r: 'proj', w: 56 }],
      lines: ['只训 connector：梯度只经 v 回传', '数据：caption 对（558K 条）', '学空间对齐，不学内容补全', '产物：会看图写 caption、指令为零'],
    },
    {
      x: 264, w: 216, label: 'stage 2 · 指令微调',
      chips: [{ t: 'ViT 冻', r: 'cache', w: 56 }, { t: 'LLM 训', r: 'proj', w: 62 }, { t: 'φ 训', r: 'proj', w: 56 }],
      lines: ['解冻 LLM + connector', '数据：多任务指令混合（665K）', '必含一份纯文本——防遗忘', '模板与 special token 定型（§3.3）'],
    },
    {
      x: 504, w: 200, label: 'stage 3 · 偏好对齐',
      chips: [{ t: '冻结开关同 stage 2', r: 'plain', w: 130 }],
      lines: ['数据：chosen / rejected 对', '图像即锚点：核对对象存在性', '负样本：注入不存在对象/错属性', '治理「先验压过视觉证据」（§4）'],
    },
  ];
  stages.forEach((s) => {
    body.push(zone({ x: s.x, y: 40, w: s.w, h: 196, label: s.label }));
    let cx = s.x + 12;
    s.chips.forEach((c) => {
      const n = gnode(UID, c.r, { id: `${s.label}${c.t}`, x: cx, y: 96, w: c.w, h: 30, title: c.t, titleSize: 10.5 });
      body.push(n.svg);
      cx += c.w + 6;
    });
    s.lines.forEach((l, i) => body.push(cap(s.x + 12, 150 + i * 18, l, { size: 10 })));
  });

  body.push(edge([240, 138], [264, 138], { pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 0 }));
  body.push(arrowHead(264, 138, 1, 0));
  body.push(edge([480, 138], [504, 138], { pulse: true, dur: 1.6, delay: 0.5, uid: UID, eid: 1 }));
  body.push(arrowHead(504, 138, 1, 0));

  body.push(sealCallout(36, 252, 648, 26, '先对齐空间 → 再学任务格式 → 最后校准行为偏好：冻结逐段放开、数据从粗到精（§2.4）'));
  return scene(720, 286, body, { label: '三阶段训练配方：对齐只训 connector、指令微调解冻 LLM、偏好对齐校准幻觉' }).svg();
}

/* ============================================================
 * 8.3 §3.1（afterHeading）— <image> 占位 → 展开 → 屏蔽
 * ============================================================ */
function placeholderExpand() {
  const UID = 'c83c';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '占位、展开、屏蔽三件事：ids 里一个 <image>，collate 后变成 M 行视觉 embedding', { size: 12, color: 'var(--ink-soft)' }));

  const row1 = [
    { x: 36, w: 90, t: 'sys', r: 'plain' },
    { x: 132, w: 130, t: 'user 前半', r: 'data' },
    { x: 268, w: 90, t: '<image>', r: 'bad' },
    { x: 364, w: 130, t: 'user 后半', r: 'data' },
    { x: 500, w: 184, t: 'assistant 回答', r: 'attn' },
  ];
  body.push(cap(36, 62, '① ids 序列（长度 S）：占位符只占一个位置', { size: 10, weight: '650' }));
  row1.forEach((c, i) => {
    const n = gnode(UID, c.r, { id: `a${i}`, x: c.x, y: 72, w: c.w, h: 36, title: c.t, mono: i === 2, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(`<path class="dia-edge strong" d="M 313 108 V 130"/>`);
  body.push(pathPulse('M 313 108 V 130', { dur: 1.2, delay: 0.3, r: 3.6 }));
  body.push(arrowHead(313, 130, 0, 1));
  body.push(cap(326, 124, '② collate 按 8.1 式 (3) 展开成 M 行（查表之后整段替换）', { size: 9.5 }));

  const row2 = [
    { x: 36, w: 90, t: 'E(s)…', r: 'plain' },
    { x: 132, w: 130, t: 'E(s)…', r: 'data' },
    { x: 268, w: 226, t: 'v₁ … v_M（M 行）', r: 'proj' },
    { x: 500, w: 184, t: 'E(s)… + 回答', r: 'attn' },
  ];
  row2.forEach((c, i) => {
    const n = gnode(UID, c.r, { id: `b${i}`, x: c.x, y: 136, w: c.w, h: 36, title: c.t, mono: i < 3, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(36, 190, '展开后长度 S + M − 1：attention、位置编码、loss mask 都作用在展开后的序列上', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 216, '③ labels 同步：占位符与视觉段恒为 −100', { size: 10, weight: '650' }));
  const row3 = [
    { x: 36, w: 226, t: '−100 −100 −100 …', r: 'plain' },
    { x: 268, w: 226, t: '−100 … −100（M 个）', r: 'plain' },
    { x: 500, w: 184, t: '回答 token 逐位揭开', r: 'ok' },
  ];
  row3.forEach((c, i) => {
    const n = gnode(UID, c.r, { id: `c${i}`, x: c.x, y: 226, w: c.w, h: 36, title: c.t, mono: i < 2, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(sealCallout(36, 280, 648, 40, '坑：在 embedding 查表之前替换占位符 id——查出来是一行废值，图像特征被静默写成垃圾，loss 不报错；整段替换必须在查表之后', 9.5));
  return scene(720, 328, body, { label: 'image 占位符展开：ids 一个位置 collate 展开成 M 行 embedding，labels 视觉段恒 −100，替换必须在查表之后' }).svg();
}

/* ============================================================
 * 8.3 §4.3（afterHeading）— VCD：减掉「不看图也会说的成分」
 * ============================================================ */
function vcdDecode() {
  const UID = 'c83d';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, 'VCD：并行跑一个视觉受损条件，把「不看图也会说的成分」从主分布里减掉（式 4）', { size: 12, color: 'var(--ink-soft)' }));

  const img = gnode(UID, 'data', { id: 'img', x: 36, y: 64, w: 180, h: 52, title: '原图条件', sub: '输出头 logit ℓ_img', titleSize: 12, subSize: 10 });
  const noi = gnode(UID, 'bad', { id: 'noi', x: 36, y: 140, w: 180, h: 52, title: '扩散加噪图', sub: '视觉内容摧毁 → ℓ_noise', titleSize: 12, subSize: 9.5 });
  const mix = gnode(UID, 'op', { id: 'mix', x: 280, y: 100, w: 220, h: 56, title: '(1+α)·ℓ_img − α·ℓ_noise', mono: true, sub: 'softmax → 对比后分布', titleSize: 12, subSize: 10 });
  nodes.push(img, noi, mix); body.push(img.svg, noi.svg, mix.svg);
  body.push(edge(img, mix, { nodes, portFrom: img.right, portTo: [280, 116], pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0, arrow: false }));
  body.push(edge(noi, mix, { nodes, portFrom: noi.right, portTo: [280, 140], pulse: true, dur: 1.5, delay: 0.3, uid: UID, eid: 1, arrow: false }));

  // 示意分布：4 个候选 token 上的三组柱（非真实 logit）
  body.push(gradCard(UID, 'plain', 540, 56, 144, 150, 12));
  body.push(cap(552, 76, '示意分布（4 候选）', { size: 9.5, weight: '650' }));
  // 三组并列小柱（每组 4 候选，组宽 40；示意分布，非真实 logit）
  const groups = [
    { x: 552, vals: [34, 22, 10, 6], fill: 'var(--ink)', lab: '主' },
    { x: 596, vals: [26, 24, 14, 10], fill: '#cbb98d', lab: '受损' },
    { x: 640, vals: [40, 12, 4, 2], fill: 'var(--seal)', lab: '对比' },
  ];
  groups.forEach((g, gi) => {
    g.vals.forEach((v, i) => {
      body.push(`<rect class="sig-bar" style="--i:${(gi * 0.25 + i * 0.06).toFixed(2)}" x="${g.x + i * 9}" y="${168 - v}" width="7" height="${v}" rx="1.5" fill="${g.fill}"/>`);
    });
    body.push(cap(g.x + 16, 182, g.lab, { size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(552, 196, '接地 token 被相对抬高', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(sumBar(36, 216, 648, 26, '受损条件下视觉证据被抽掉，剩下主要是语言先验与共现偏差——减法恰压掉这部分（对照式 3 的 G_t）'));
  body.push(sealCallout(36, 252, 648, 40, '候选集截断：只在原分布高置信的候选上施加对比，集外置零——否则近零概率 token 的 logit 差会被放大成奇异峰', 9.5));
  body.push(cap(36, 310, '代价：每步 decode 两次前向（原条件 + 受损条件），推理成本翻倍；α 逐任务调。治本仍在数据与训练侧', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 322, body, { label: 'VCD 对比解码：原图与加噪图两路 logit 按 (1+α)ℓ_img−αℓ_noise 相减，候选集截断防奇异峰，每步两次前向' }).svg();
}

/* ============================================================
 * 8.4 §1/§4 — 视频管线：token 省在三个位置（block 0）
 * ============================================================ */
function videoPipeline() {
  const UID = 'c84a';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(30, 26, '总量：S_vid = F · M（式 1）；1 min @ 1 fps × 256 = 15,360——压缩三位置，差别在谁的前向被省掉', { size: 12, color: 'var(--ink-soft)' }));

  const spine = [
    { id: 'vid', y: 40, h: 38, role: 'data', title: '视频 T 秒', mono: true },
    { id: 'samp', y: 100, h: 42, role: 'op', title: '帧采样（§2）', sub: 'uniform / dynamic FPS', mono: true, ts: 12.5, ss: 10 },
    { id: 'rgb', y: 164, h: 40, role: 'data', title: 'F 帧 RGB', mono: true, sub: 'F ≈ T·fps', ts: 12.5, ss: 10 },
    { id: 'vit', y: 246, h: 42, role: 'attn', title: 'ViT', mono: true, sub: '序列 (F/τ_p)·N', ts: 13, ss: 10 },
    { id: 'tok', y: 310, h: 40, role: 'data', title: '特征 token', sub: 'F/c_t × M 个', mono: true, ts: 12.5, ss: 10 },
    { id: 'llm', y: 378, h: 44, role: 'attn', title: 'LLM', mono: true, sub: 'context 硬预算 128K', ts: 13, ss: 10 },
  ];
  const ns = spine.map((s) => {
    const n = gnode(UID, s.role, { id: s.id, x: 50, y: s.y, w: 190, h: s.h, title: s.title, sub: s.sub, mono: s.mono ?? false, titleSize: s.ts ?? 12.5, subSize: s.ss ?? 10 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < ns.length - 1; i++) {
    body.push(edge(ns[i], ns[i + 1], { nodes, portFrom: ns[i].bottom, portTo: ns[i + 1].top, pulse: true, dur: 1.5, delay: i * 0.3, uid: UID, eid: i, arrow: false }));
  }

  const cards = [
    { y: 193, seg: 224, title: '位置一：输入侧 3D patch（τ_p = 2，式 6）', line: 'τ_p 帧合一的无损重排：差分进通道，ViT 序列 ÷τ_p——encoder 侧就省' },
    { y: 268, seg: 299, title: '位置二：encoder 后时空 pooling ÷c_t（式 7）', line: 'encoder 成本照付；LLM 侧 ÷c_t、attention 二次项 ÷c_t²（LLaVA-OneVision）' },
    { y: 344, seg: 375, title: '位置三：temporal queries resampler → 定长 B（§4.3）', line: '瓶颈取舍可学；视觉段长度与片长解耦——长视频最激进方案（Flamingo）' },
  ];
  cards.forEach((c, i) => {
    body.push(zone({ x: 290, y: c.y, w: 414, h: 62, tone: 'seal' }));
    body.push(cap(302, c.y + 22, c.title, { size: 11.5, color: 'var(--ink)', weight: 600 }));
    body.push(cap(302, c.y + 44, c.line, { size: 10.5 }));
    body.push(edge([145, c.seg], [290, c.seg], { dash: true, arrow: false, uid: UID, eid: `c${i}` }));
  });

  body.push(cap(30, 448, '+ (t,h,w) 三元组进 LLM（§3）：τ_f = round(t_f·ν)，ν = 2——采样与编码由「秒」咬合', { size: 11 }));
  return scene(720, 466, body, { label: '视频理解管线与三个时间压缩位置：输入侧 3D patch、encoder 后 pooling、connector 侧 resampler' }).svg();
}

/* ============================================================
 * 8.4 §2（afterHeading）— 帧采样两条规则的结构性缺陷
 * ============================================================ */
function frameSampling() {
  const UID = 'c84b';
  const body = [gradDefs(UID)];

  body.push(cap(36, 28, '两条采样规则各有一个结构性缺陷：固定帧数让间隔随片长变稀；固定 fps 让帧数撞预算', { size: 12, color: 'var(--ink-soft)' }));

  // uniform F=8：短片的间隔够密，长片的间隔漏事件
  const lane = (y, label, ticks, eventMiss) => {
    body.push(cap(36, y - 8, label, { size: 10, weight: '650' }));
    body.push(`<line class="dia-edge strong" x1="36" y1="${y}" x2="684" y2="${y}"/>`);
    ticks.forEach((t) => {
      body.push(`<line class="dia-edge" x1="${t}" y1="${y - 5}" x2="${t}" y2="${y + 5}"/>`);
      body.push(`<circle cx="${t}" cy="${y}" r="3" fill="var(--ink)"/>`);
    });
    if (eventMiss) {
      body.push(`<rect class="sig-cell" style="--i:0.6" x="${eventMiss[0]}" y="${y - 9}" width="${eventMiss[1] - eventMiss[0]}" height="18" rx="4" fill="var(--seal-wash)" stroke="var(--seal)"/>`);
    }
  };
  const shortTicks = Array.from({ length: 8 }, (_, i) => 36 + i * 92.6);
  lane(76, 'uniform F = 8 · 60 s 片：间隔 7.5 s', shortTicks, null);
  const longTicks = Array.from({ length: 8 }, (_, i) => 36 + i * 92.6);
  lane(140, 'uniform F = 8 · 600 s 片：间隔 75 s', longTicks, [36 + 3 * 92.6 + 20, 36 + 3 * 92.6 + 44]);
  body.push(cap(36 + 3 * 92.6 + 32, 168, '1 s 事件落在两采样点之间 = 丢（混叠）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 190, '刻度为采样帧；朱砂带 = 时长 δ = 1 s 的事件（带宽示意放大，非轨比例）。固定 F ⇒ 时间分辨率随片长退化', { size: 9.5, color: 'var(--ink-faint)' }));

  // dynamic fps：分辨率与片长解耦，但 F 线性涨
  body.push(gradCard(UID, 'ok', 36, 208, 316, 84, 12));
  body.push(cap(52, 230, 'dynamic FPS（固定 fps）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 248, 'F ≈ T·fps：间隔恒定，事件不漏', { size: 9.5 }));
  body.push(cap(52, 266, '代价：F 随 T 线性涨，直接撞式 (1) 预算', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'bad', 368, 208, 316, 84, 12));
  body.push(cap(384, 230, '预算约束下的可行 fps（式 3）', { size: 10.5, weight: '650' }));
  body.push(cap(384, 248, 'fps* = min(fps_max, (S_budget−S_text)/(T·M))', { mono: true, size: 9 }));
  body.push(cap(384, 266, '10 s 片用 2 fps，10 min 片被迫 0.2 fps', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sumBar(36, 308, 648, 26, '混叠界（式 2）：F ≥ T/δ——一分钟片定位一秒级事件需 F ≥ 60；十分钟 ⇒ F ≥ 600'));
  body.push(cap(36, 352, 'Apollo Finding 2：控制测试帧数后，fps 采样在训练与推理两侧均优于 uniform frame-count', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 364, body, { label: '帧采样对照：uniform F=8 在 600 s 片间隔 75 s 漏掉 1 s 事件（混叠），dynamic fps 间隔恒定但帧数撞预算，混叠界 F≥T/δ' }).svg();
}

/* ============================================================
 * 8.4 §3（afterHeading）— 绝对时间编码：尺子不随采样率漂移
 * ============================================================ */
function absoluteTime() {
  const UID = 'c84c';
  const body = [gradDefs(UID)];

  body.push(cap(36, 28, '把秒写进 t 轴：τ_f = round(t_f·ν)，ν = 2——同一对事件的 id 差不再随采样率漂移（式 4/5）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 56, '同一对相隔 5 s 的事件，放进两种片长（dynamic FPS 下 fps 不同）', { size: 10.5, weight: '650' }));

  // 帧序号尺子：id 差 = Δt·fps，随片长漂移
  body.push(gradCard(UID, 'bad', 36, 70, 316, 116, 12));
  body.push(cap(52, 92, '帧序号规则（Qwen2-VL）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 112, '10 s 片 @2 fps：id 差 = 5×2 = 10', { mono: true, size: 9.5 }));
  body.push(cap(52, 130, '10 min 片 @0.2 fps：id 差 = 5×0.2 = 1', { mono: true, size: 9.5 }));
  body.push(cap(52, 152, '同一物理间隔，读数差 10×——尺子随片长漂移', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 170, '模型要先知道本片 fps 才能读出「过了多久」', { size: 9, color: 'var(--ink-faint)' }));

  // 绝对时间尺子：id 差 ≈ ν·Δt，恒定
  body.push(gradCard(UID, 'ok', 368, 70, 316, 116, 12));
  body.push(cap(384, 92, '绝对时间规则（Qwen2.5-VL）', { size: 10.5, weight: '650' }));
  body.push(cap(384, 112, '10 s 片 @2 fps：id 差 ≈ 2×5 = 10', { mono: true, size: 9.5 }));
  body.push(cap(384, 130, '10 min 片 @0.2 fps：id 差 ≈ 2×5 = 10', { mono: true, size: 9.5 }));
  body.push(cap(384, 152, '两次取整误差合计 ≤ 1 id，与 fps 无关', { size: 9.5 }));
  body.push(cap(384, 170, '采样率从位置语义里被消掉', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 202, 648, 26, 'RoPE score 只含相对位移 ⇒ 模型从 attention 相位读到的是帧数差 vs 秒数差（8.2 式 17 的 t 段）'));
  body.push(cap(36, 248, '三层收益：监督一致（标注「12.0 s」对应相位差恒为 12ν）；t 段 16 个高频通道承细粒度时差；快放慢放留下真实节奏痕迹', { size: 9.5 }));
  body.push(sealCallout(36, 266, 648, 26, '帧序号 + dynamic FPS = 监督自带噪声：同一标注在不同片长下对应不同相位差；绝对时间把采样与编码用「秒」咬合'));
  return scene(720, 300, body, { label: '绝对时间编码对照：帧序号规则下 5 s 事件在 2 fps 与 0.2 fps 片 id 差 10 对 1 漂移，绝对时间 ν=2 恒为 10 误差 ≤1 id' }).svg();
}

/* ============================================================
 * 8.5 §4.1 — Janus：解耦双 encoder + 共享 AR 主干（block 0）
 * ============================================================ */
function janusDecoupled() {
  const UID = 'c85a';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(30, 26, '理解要不变性、生成要充分性（式 8/9）——解耦编码器、共享主干', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 20, y: 40, w: 330, h: 104, label: '理解方向（连续特征）' }));
  const x = gnode(UID, 'data', { id: 'x', x: 36, y: 78, w: 70, h: 36, title: 'x', mono: true, titleSize: 12.5 });
  const sig = gnode(UID, 'attn', { id: 'sig', x: 126, y: 74, w: 100, h: 44, title: 'SigLIP 塔', sub: '连续特征', titleSize: 12.5, subSize: 10 });
  const mlp = gnode(UID, 'proj', { id: 'mlp', x: 246, y: 74, w: 70, h: 44, title: 'MLP', mono: true, titleSize: 12.5 });
  [x, sig, mlp].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(x, sig, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(sig.left[0], sig.left[1], 1, 0));
  body.push(edge(sig, mlp, { nodes, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 1 }));
  body.push(arrowHead(mlp.left[0], mlp.left[1], 1, 0));

  body.push(zone({ x: 20, y: 164, w: 330, h: 130, label: '生成方向（离散 code）' }));
  const vqe = gnode(UID, 'op', { id: 'vqe', x: 36, y: 226, w: 100, h: 44, title: 'VQ encoder', mono: true, titleSize: 11.5 });
  const code = gnode(UID, 'cache', { id: 'code', x: 156, y: 226, w: 112, h: 44, title: '图像 code', sub: '训练时作序列段', titleSize: 12.5, subSize: 9.5 });
  [vqe, code].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(vqe, code, { nodes, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 2 }));
  body.push(arrowHead(code.left[0], code.left[1], 1, 0));
  body.push(edge(x, vqe, { nodes, portFrom: x.bottom, portTo: vqe.top, dash: true, arrow: false, uid: UID, eid: 3 }));

  const trunk = gnode(UID, 'attn', { id: 'trunk', x: 430, y: 110, w: 130, h: 64, title: '共享 AR 主干', sub: '统一词表 · 单 softmax', titleSize: 13, subSize: 10 });
  const out = gnode(UID, 'data', { id: 'out', x: 592, y: 110, w: 112, h: 64, title: '文本/图像 code', mono: true, sub: 'AR 产出', titleSize: 10.5, subSize: 9.5 });
  const vqd = gnode(UID, 'op', { id: 'vqd', x: 600, y: 206, w: 100, h: 44, title: 'VQ decoder', mono: true, titleSize: 11.5 });
  const xhat = gnode(UID, 'data', { id: 'xhat', x: 600, y: 266, w: 100, h: 36, title: 'x̂ 像素', mono: true, titleSize: 12 });
  [trunk, out, vqd, xhat].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(edge(mlp, [455, 110], { nodes, portFrom: mlp.right, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 4, arrow: false }));
  body.push(cap(372, 86, 'v', { mono: true, size: 11, color: 'var(--ink-soft)' }));
  body.push(edge(code, [455, 174], { nodes, portFrom: code.right, pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 5, arrow: false }));
  body.push(cap(262, 286, 'code 作序列段', { size: 9.5 }));
  body.push(edge(trunk, out, { nodes, pulse: true, dur: 1.4, delay: 0.7, uid: UID, eid: 6 }));
  body.push(arrowHead(out.left[0], out.left[1], 1, 0));
  body.push(edge(out, vqd, { nodes, portFrom: out.bottom, portTo: vqd.top, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 7, arrow: false }));
  body.push(edge(vqd, xhat, { nodes, portFrom: vqd.bottom, portTo: xhat.top, pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 8, arrow: false }));

  body.push(sealCallout(30, 314, 660, 26, '代价：接口成本部分回归——两个 encoder + 各自 connector/tokenizer；统一范围收缩到主干（Janus-1.3B / Pro-7B）'));
  return scene(720, 348, body, { label: 'Janus：理解连续、生成离散，解耦编码器共享主干，接口成本部分回归' }).svg();
}

/* ============================================================
 * 8.5 §2.2（afterHeading）— VQ 信息瓶颈：整数上界 vs 连续通道
 * ============================================================ */
function vqBottleneck() {
  const UID = 'c85e';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(36, 28, '离散路线把每图信息上限写成整数：N·log₂K = 4096 × 15 = 61440 bit（式 4）', { size: 12, color: 'var(--ink-soft)' }));

  const img = gnode(UID, 'data', { id: 'img', x: 36, y: 70, w: 90, h: 44, title: '512² 图', mono: true, titleSize: 12 });
  const vq = gnode(UID, 'op', { id: 'vq', x: 160, y: 70, w: 120, h: 44, title: 'VQ tokenizer', sub: 'K = 32768 · f8', titleSize: 11.5, subSize: 9.5 });
  nodes.push(img, vq); body.push(img.svg, vq.svg);
  body.push(edge(img, vq, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(vq.left[0], vq.left[1], 1, 0));

  // id 网格（示意 8×8，实际 64×64）
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      body.push(`<rect class="sig-cell" style="--i:${((r + c) * 0.06).toFixed(2)}" x="${320 + c * 10}" y="${64 + r * 10}" width="8" height="8" rx="1.5" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.7"/>`);
    }
  }
  body.push(edge(vq, [320, 104], { nodes, portFrom: vq.right, pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: 1, arrow: false }));
  body.push(cap(360, 160, '示意 8×8；实际 64×64 = 4096 个 id', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(`<rect class="sig-bar" style="--i:0.5" x="430" y="80" width="254" height="20" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(557, 94, '61440 bit 硬上界', { mono: true, size: 10, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(430, 118, '主干学得再好，也只能在码本张成的子空间里选图', { size: 9.5 }));
  body.push(cap(430, 134, 'tokenizer 重建质量（rFID）= 全系统保真上限', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 36, 180, 316, 84, 12));
  body.push(cap(52, 202, '连续 latent 对照（f8 16ch）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 220, '64×64 位点 × 16 通道，没有这种硬上界', { size: 9.5 }));
  body.push(cap(52, 238, '容量受重建训练精度与数值精度限制', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 180, 316, 84, 12));
  body.push(cap(384, 202, '理解侧的量化税', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 220, '理解本可用连续特征（语义直通、无码本）', { size: 9.5 }));
  body.push(cap(384, 238, '为统一多付一次它本不必付的量化损失（8.1 §1）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 280, 648, 40, '税率由 K 与 f 定：大词表下 collapse 死锁更凶，LFQ 的熵正则为此存在（6.3 式 23）；Janus 的回答是税不交了——各用各的 encoder（§4）', 9.5));
  return scene(720, 328, body, { label: 'VQ 信息瓶颈：4096 个 id 乘 log2 32768 得 61440 bit 硬上界，连续 latent 无此上界，理解侧多付量化税' }).svg();
}

/* ============================================================
 * 8.5 §3（afterHeading）— Chameleon：四失效点四味药 + 配方随规模重组
 * ============================================================ */
function chameleonStability() {
  const UID = 'c85f';
  const body = [gradDefs(UID)];

  body.push(cap(36, 28, '混合模态从头训会发散，且发散有结构：四个尺度自由度，四味药（按论文）', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    ['attention logit 漂移', 'q,k 范数自由漂移 → softmax 饱和', 'QK-Norm：|s| ≤ √d_k', '头维 128 ⇒ 上界约 11（式 5）'],
    ['FFN block 范数增长', 'Pre-LN 恒等主干加性堆积', 'norm 重排：Norm 管子层输出', '增量先压回单位尺度再累加（式 6）'],
    ['输出 logit 整体平移', 'log Z 无力约束，有效温度漂移', 'z-loss：μ = 10⁻⁵ 罚 (log Z)²', '锐化只能靠相对差距（式 7）'],
    ['一般性训练不稳（7B）', '去 dropout 的 ablation 即发散', 'dropout 0.1：子层输出之后', 'SFT 降 0.05；34B 不用'],
  ];
  rows.forEach(([f, fs, r, rs], i) => {
    const y = 64 + i * 56;
    body.push(gradCard(UID, 'bad', 36, y, 300, 44, 10));
    body.push(`<text class="dia-title" x="52" y="${y + 18}" font-size="11.5" style="fill:var(--seal-deep)">${f}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 34}" font-size="9">${fs}</text>`);
    body.push(`<path class="dia-edge strong" d="M 336 ${y + 22} H 372"/>`);
    body.push(arrowHead(376, y + 22, 1, 0));
    body.push(gradCard(UID, 'ok', 380, y, 304, 44, 10));
    body.push(`<text class="dia-title" x="396" y="${y + 18}" font-size="11.5">${r}</text>`);
    body.push(`<text class="dia-sub" x="396" y="${y + 34}" font-size="9">${rs}</text>`);
  });

  body.push(gradCard(UID, 'plain', 36, 300, 316, 44, 10));
  body.push(`<text class="dia-title" x="52" y="318" font-size="11.5">7B = QK-Norm + dropout + z-loss</text>`);
  body.push(`<text class="dia-sub" x="52" y="334" font-size="9">三者缺一不可（论文 Figure 消融）</text>`);
  body.push(gradCard(UID, 'plain', 368, 300, 316, 44, 10));
  body.push(`<text class="dia-title" x="384" y="318" font-size="11.5">34B = QK-Norm + z-loss + norm 重排</text>`);
  body.push(`<text class="dia-sub" x="384" y="334" font-size="9">重排与 dropout 部分互替</text>`);

  body.push(sealCallout(36, 356, 648, 26, 'QK-Norm 两档都不可省；去掉图像支路的纯文本对照不发散——发散是混合模态特有的范数竞争'));
  return scene(720, 390, body, { label: 'Chameleon 稳定性四失效点四味药：QK-Norm、norm 重排、z-loss、dropout；7B 与 34B 配方重组，重排与 dropout 部分互替' }).svg();
}

/* ============================================================
 * 8.5 §6.1 — Transfusion 序列布局（block 1，式 12/14）
 * ============================================================ */
function transfusionSequence() {
  const UID = 'c85b';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(40, 28, '式 (12)：文本 embedding 与加噪 patch latent 混排同一条序列；BOI/EOI 是普通 special token', { size: 12, color: 'var(--ink-soft)' }));

  const chips = [
    { t: 'E(s_a)', x: 46, w: 56, role: 'data' },
    { t: 'E(s)', x: 110, w: 56, role: 'data' },
    { t: 'BOI', x: 174, w: 52, role: 'cache' },
    { t: 'x̃⁽¹⁾', x: 234, w: 64, role: 'proj' },
    { t: 'x̃⁽²⁾', x: 306, w: 64, role: 'proj' },
    { t: 'x̃⁽³⁾', x: 378, w: 64, role: 'proj' },
    { t: '…', x: 450, w: 36, role: 'plain' },
    { t: 'EOI', x: 494, w: 52, role: 'cache' },
    { t: 'E(s)', x: 554, w: 56, role: 'data' },
    { t: 'E(s)', x: 618, w: 56, role: 'data' },
  ];
  chips.forEach((c, i) => {
    const n = gnode(UID, c.role, { id: `c${i}`, x: c.x, y: 84, w: c.w, h: 40, title: c.t, mono: true, titleSize: 12 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(40, 66, '离散位置', { size: 10 }));
  body.push(cap(360, 72, '连续 patch 位置（式 13 前向加噪，同图共享一个 t）', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(520, 140, '协议追加·不计 CE', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // loss 归属括号（EOI 不在 CE 括号内：协议追加、非 CE 目标）
  const bracket = (x1, x2, y) =>
    `<line class="dia-edge strong" x1="${x1}" y1="${y}" x2="${x2}" y2="${y}"/>` +
    `<line class="dia-edge strong" x1="${x1}" y1="${y}" x2="${x1}" y2="${y - 6}"/>` +
    `<line class="dia-edge strong" x1="${x2}" y1="${y}" x2="${x2}" y2="${y - 6}"/>`;
  body.push(bracket(46, 226, 150));
  body.push(bracket(234, 486, 150));
  body.push(bracket(554, 674, 150));
  body.push(cap(136, 170, 'softmax 头 + CE', { size: 10, anchor: 'middle' }));
  body.push(cap(360, 170, '噪声头 + ε 回归', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(614, 170, 'softmax 头 + CE', { size: 10, anchor: 'middle' }));

  const loss = gnode(UID, 'attn', { id: 'loss', x: 230, y: 204, w: 260, h: 46, title: 'L = L_LM + λ·L_DDPM（式 14）', mono: true, titleSize: 12.5 });
  nodes.push(loss); body.push(loss.svg);
  [[136, 300], [360, 360], [614, 420]].forEach(([fx, tx], i) => {
    body.push(edge([fx, 156], [tx, 204], { uid: UID, eid: `l${i}`, arrow: false }));
  });

  body.push(cap(40, 282, '同一次前向：位置类型不相交——文本位走 softmax 头、patch 位走噪声头，两头不共享参数', { size: 11 }));
  body.push(cap(40, 302, '梯度只交汇于主干，λ 配平两 loss 量级（§6.2）；patch = 连续 VAE latent + t embedding', { size: 11 }));
  return scene(720, 318, body, { label: 'Transfusion 混合序列：文本 CE 与 patch 噪声回归，EOI 协议追加不计 CE' }).svg();
}

/* ============================================================
 * 8.5 §6.3 — Transfusion mask：因果 + 块内双向（block 2，式 15/16）
 * ============================================================ */
function transfusionMask() {
  const UID = 'c85c';
  const body = [gradDefs(UID)];

  body.push(cap(36, 26, '式 (15)：M_ij = 1 ⟺ j ≤ i（因果）或 i,j 同属一个图像块 B_k——去噪要全图视野、LM 要因果', { size: 12, color: 'var(--ink-soft)' }));

  const labels = ['w1', 'w2', 'BOI', 'p1', 'p2', 'p3', 'EOI', 'w3'];
  const N = 8, CELL = 24, PITCH = 27, X0 = 100, Y0 = 64;
  labels.forEach((t, j) => body.push(cap(X0 + j * PITCH + CELL / 2, Y0 - 10, t, { mono: true, size: 10, anchor: 'middle', color: 'var(--ink-soft)' })));
  labels.forEach((t, i) => body.push(cap(X0 - 10, Y0 + i * PITCH + 17, t, { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' })));
  const inBlock = (k) => k >= 3 && k <= 5;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const causal = j <= i;
      const extra = inBlock(i) && inBlock(j) && j > i;
      if (!causal && !extra) {
        body.push(`<rect class="dia-mx-off" x="${X0 + j * PITCH}" y="${Y0 + i * PITCH}" width="${CELL}" height="${CELL}" rx="3"/>`);
      } else {
        body.push(`<rect class="${extra ? 'dia-mx-hot' : 'dia-mx-on'} sig-cell" style="--i:${((i + j) * 0.05).toFixed(2)}" x="${X0 + j * PITCH}" y="${Y0 + i * PITCH}" width="${CELL}" height="${CELL}" rx="3"/>`);
      }
    }
  }
  body.push(`<rect class="dia-zone dia-zone-seal" x="178" y="142" width="87" height="87" rx="6"/>`);

  // 右侧面板：规则与无泄漏命题
  body.push(gradCard(UID, 'plain', 372, 52, 320, 196, 12));
  body.push(cap(384, 74, '行 = query · 列 = key（8 位置实例）', { size: 11.5, color: 'var(--ink)', weight: 600 }));
  body.push(`<rect class="dia-mx-on" x="384" y="86" width="12" height="12" rx="3"/>`);
  body.push(cap(404, 96, '因果项：一切位置可见历史', { size: 10.5 }));
  body.push(`<rect class="dia-mx-hot" x="384" y="112" width="12" height="12" rx="3"/>`);
  body.push(cap(404, 122, '块内项新增：同图 patch 互相全见', { size: 10.5 }));
  body.push(cap(384, 146, 'BOI / EOI 按文本位置处理（只走因果项）', { size: 10.5 }));
  body.push(`<line class="dia-edge" x1="384" y1="160" x2="680" y2="160"/>`);
  body.push(cap(384, 180, '块内双向为什么不泄漏标签（式 16）', { size: 11.5, color: 'var(--ink)', weight: 600 }));
  body.push(cap(384, 200, '各 patch 噪声独立采样：ε⁽ʲ⁾ ⊥ ε⁽ⁱ⁾', { size: 10.5 }));
  body.push(cap(384, 218, 'H(ε⁽ⁱ⁾ | {x_t⁽ʲ}_j≠i, prefix) = H(ε⁽ⁱ)', { mono: true, size: 10.5 }));
  body.push(cap(384, 236, '可见的是加噪未来——可见内容里不含答案', { size: 10.5 }));

  body.push(cap(36, 304, 'Emu3 严格 AR：目标是干净 id，见未来 = 泄漏答案本身', { size: 10.5 }));
  body.push(cap(36, 322, 'Show-o：可见干净 id 是条件、目标是被掩位置（BERT 式合法）· Transfusion：见加噪未来、目标是噪声', { size: 10.5 }));
  return scene(720, 338, body, { label: 'Transfusion attention mask：因果加图像块内双向，块内无泄漏因噪声独立采样' }).svg();
}

/* ============================================================
 * 8.5 §6.4 — Transfusion 生图回路（block 3）
 * ============================================================ */
function transfusionLoop() {
  const UID = 'c85d';
  const body = [gradDefs(UID)];
  const nodes = [];

  body.push(cap(30, 26, '生图回路（§6.4）：文本前缀 KV cache 全程复用；去噪在主干内跑——无独立 U-Net 塔', { size: 12, color: 'var(--ink-soft)' }));

  const s1 = gnode(UID, 'data', { id: 's1', x: 24, y: 108, w: 124, h: 52, title: '① 文本 AR decode', sub: '直到 BOI · KV 复用', titleSize: 11.5, subSize: 9.5 });
  const s2 = gnode(UID, 'data', { id: 's2', x: 172, y: 108, w: 124, h: 52, title: '② 追加 n 个 patch 位', sub: '纯噪声（t = 1 端）', titleSize: 11, subSize: 9.5 });
  const s3 = gnode(UID, 'attn', { id: 's3', x: 330, y: 108, w: 124, h: 52, title: '主干前向 → ε_θ', sub: '改写 patch · 块内双向', titleSize: 11.5, subSize: 9.5 });
  const s4 = gnode(UID, 'op', { id: 's4', x: 584, y: 108, w: 112, h: 52, title: '④ 追加 EOI', sub: '机械追加·切回 LM', titleSize: 11.5, subSize: 9.5 });
  const s5 = gnode(UID, 'proj', { id: 's5', x: 580, y: 196, w: 116, h: 48, title: '⑤ VAE decoder', mono: true, sub: '→ 像素；文本续 AR', titleSize: 11, subSize: 9.5 });
  [s1, s2, s3, s4, s5].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(zone({ x: 312, y: 72, w: 248, h: 148, label: '③ T 步去噪循环（无 cache）', tone: 'seal' }));

  body.push(edge(s1, s2, { nodes, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(s2.left[0], s2.left[1], 1, 0));
  body.push(edge(s2, s3, { nodes, pulse: true, dur: 1.5, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(s3.left[0], s3.left[1], 1, 0));
  body.push(edge(s3, s4, { nodes, pulse: true, dur: 2.2, delay: 1.4, uid: UID, eid: 2 }));
  body.push(arrowHead(s4.left[0], s4.left[1], 1, 0));
  body.push(edge(s4, s5, { nodes, portFrom: s4.bottom, portTo: s5.top, pulse: true, dur: 1.5, delay: 1.7, uid: UID, eid: 3, arrow: false }));

  // 去噪回流：每步反向更新改写 patch 输入（无 cache，全量前向）
  const loop = 'M 454 146 C 505 196, 279 196, 330 146';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(pathPulse(loop, { dur: 2.2, delay: 0.8, r: 3.6 }));
  body.push(cap(392, 210, '每步全量前向 ×T（数十步档）', { size: 10, anchor: 'middle' }));

  body.push(sumBar(30, 244, 660, 26, '成本（式 17）：C_TF ≈ S₀ + T·n（深度 T、每步宽 n）vs C_AR ≈ S₀ + N（深度 N，Emu3 档 4096）'));
  return scene(720, 278, body, { label: 'Transfusion 生图：T 步主干内去噪循环，patch 段无 cache，文本前缀 KV 复用' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '08-multimodal-llm/01-vlm-architecture-taxonomy', replacesBlock: 0, title: '组件链：vision encoder → connector → LLM', svg: componentChain },
  { slug: '08-multimodal-llm/01-vlm-architecture-taxonomy', replacesBlock: 1, title: 'input-level 拼接：v 展开进输入序列（式 3）', svg: inputLevelLayout },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', replacesBlock: 0, title: 'Q-Former：32 个可学 query 的定长瓶颈', svg: qformerFlow },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', replacesBlock: 1, title: '三目标的注意力 mask：ITC / ITM / ITG', svg: qformerMasks },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', replacesBlock: 2, title: 'pixel shuffle：2×2 合并，token ÷4 通道 ×4', svg: pixelShuffle },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', replacesBlock: 3, title: 'AnyRes：k 块 + 缩略图，M = (k+1)·576', svg: anyresTiling },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', replacesBlock: 4, title: 'M-RoPE 频段切分：(16, 24, 24)', svg: mropeSections },
  { slug: '08-multimodal-llm/03-training-objectives', replacesBlock: 0, title: 'loss masking：loss 只落在 response（式 1）', svg: lossMasking },
  { slug: '08-multimodal-llm/03-training-objectives', replacesBlock: 1, title: '三阶段配方：对齐 → 指令 → 偏好', svg: stageRecipe },
  { slug: '08-multimodal-llm/04-video-understanding', replacesBlock: 0, title: '视频管线：token 省在三个位置', svg: videoPipeline },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', replacesBlock: 0, title: 'Janus：解耦双 encoder + 共享 AR 主干', svg: janusDecoupled },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', replacesBlock: 1, title: 'Transfusion 序列：BOI/EOI 包夹连续 patch（式 12）', svg: transfusionSequence },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', replacesBlock: 2, title: 'Transfusion mask：因果 + 块内双向（式 15）', svg: transfusionMask },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', replacesBlock: 3, title: 'Transfusion 生图回路：T 步主干内去噪', svg: transfusionLoop },
  { slug: '08-multimodal-llm/01-vlm-architecture-taxonomy', afterHeading: /^### 3\.2 /, title: 'gated xattn：零初始化恒等，门从零被学开', svg: gatedXattn },
  { slug: '08-multimodal-llm/01-vlm-architecture-taxonomy', afterHeading: /^## 4\. token 预算/, title: 'token 预算：窗口、显存、算力三重消耗', svg: tokenBudget },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', afterHeading: /^## 4\. Perceiver/, title: 'resampler：变长进、定长 64 出', svg: resamplerFixed },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', afterHeading: /^## 6\. 固定分辨率/, title: '固定 336 丢了多少信息：一个 patch 混 5 行字', svg: resolutionLoss },
  { slug: '08-multimodal-llm/02-connectors-and-resolution', afterHeading: /^## 8\. Qwen2-VL/, title: 'naive dynamic resolution：M = HW/784', svg: naiveDynamic },
  { slug: '08-multimodal-llm/03-training-objectives', afterHeading: /^### 3\.1 /, title: '占位、展开、屏蔽：image 进序列的三件事', svg: placeholderExpand },
  { slug: '08-multimodal-llm/03-training-objectives', afterHeading: /^### 4\.3 /, title: 'VCD：减掉不看图也会说的成分', svg: vcdDecode },
  { slug: '08-multimodal-llm/04-video-understanding', afterHeading: /^## 2\. 帧采样/, title: '帧采样：混叠界与预算约束', svg: frameSampling },
  { slug: '08-multimodal-llm/04-video-understanding', afterHeading: /^## 3\. 绝对时间编码/, title: '绝对时间：尺子不随采样率漂移', svg: absoluteTime },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', afterHeading: /^### 2\.2 /, title: 'VQ 瓶颈：61440 bit 的整数上界', svg: vqBottleneck },
  { slug: '08-multimodal-llm/05-unified-understanding-generation', afterHeading: /^## 3\. Chameleon/, title: 'Chameleon：四失效点四味药', svg: chameleonStability },
];