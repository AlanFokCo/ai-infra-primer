// inference Part 3（03-inference-operators）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow + 双栏扫读 + 设计化 callout）。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id；pulse delay < 3.5s；sig-bar --i ≤ 2.6。
// 块序号 = 该章第 N 个无语言围栏（0 计）；带语言伪代码围栏不画（管线自动算法面板）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/></circle>`;

const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影（gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 常用色板
const PAL = [
  ['warm', '#f7edde', '#f0e1c8'], ['neutral', '#f4f0e3', '#ece4d0'],
  ['cool', '#eef1f4', '#e2e7ec'], ['cooler', '#e9edf2', '#d9e1ea'],
  ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'],
  ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd'],
];
const ST = { warm: '#cbb98d', neutral: '#c6c0af', cool: '#aebcd2', cooler: '#9fb0c6', ok: '#a9bfa9', bad: '#cf9d92', seal: '#a83228', panel: '#cbb98d' };

// 居中渐变卡（title + sub）
const card = (UID, g, x, y, w, h, title, sub, o = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, ST[g] ?? '#c6c0af', o.rx ?? 10)];
  const ts = o.tsize ?? 12, ss = o.ssize ?? 9;
  const tc = o.tcolor ? ` fill="${o.tcolor}"` : '';
  const mono = o.mono ? ' dia-mono' : '';
  if (sub) {
    out.push(`<text class="dia-title${mono}" x="${x + w / 2}" y="${y + h / 2 - 4}" text-anchor="middle" font-size="${ts}"${tc}>${title}</text>`);
    out.push(`<text class="dia-sub${o.smono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="${ss}">${sub}</text>`);
  } else {
    out.push(`<text class="dia-title${mono}" x="${x + w / 2}" y="${y + h / 2 + 5}" text-anchor="middle" font-size="${ts}"${tc}>${title}</text>`);
  }
  return out.join('');
};
// 左名 / 右指标 双栏扫读渐变卡
const card2 = (UID, g, x, y, w, h, lt, ls, rt, rs, o = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, ST[g] ?? '#c6c0af')];
  out.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="${o.tsize ?? 13}">${lt}</text>`);
  if (ls) out.push(`<text class="dia-sub${o.lmono ? ' dia-mono' : ''}" x="${x + 16}" y="${y + 40}" font-size="${o.ssize ?? 9.5}">${ls}</text>`);
  out.push(`<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="${o.rsize ?? 12}" fill="${o.rcolor ?? 'var(--ink-soft)'}"${o.rweight ? ` font-weight="${o.rweight}"` : ''}>${rt}</text>`);
  if (rs) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="${o.ssize ?? 9.5}">${rs}</text>`);
  return out.join('');
};
// 设计化 callout（取代密集 monospace dump）
const callout = (x, y, w, text, o = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${o.h ?? 26}" rx="6" fill="${o.fill ?? 'var(--seal-wash)'}" stroke="${o.stroke ?? 'var(--seal)'}" stroke-opacity="0.35"/>` +
  cap(x + 12, y + (o.h ?? 26) / 2 + 4, text, { size: o.size ?? 10, color: o.color ?? 'var(--seal-deep)' });
// 比例生长条 + 值标签（默认右侧；o.above 置条上方左对齐；o.anchor 控制对齐）
const bar = (x, y, w, h, fill, i, label, lx, o = {}) =>
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(2, w)}" height="${h}" rx="3" fill="${fill}"/>` +
  (label ? (o.above
    ? cap(x, y - 6, label, { mono: o.mono !== false, size: o.size ?? 9, color: o.color })
    : cap(lx ?? x + Math.max(2, w) + 8, y + h / 2 + 4, label, { mono: o.mono !== false, size: o.size ?? 9, color: o.color, anchor: o.anchor })) : '');

/* ============================================================
 * 3.1 §2（block 0）— split-KV 数据流
 * ============================================================ */
function splitKvFlow() {
  const UID = 'i3a';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'split-KV：把 KV 维变成并行维（B=1、H_kv=8、S=14）—— 112 个 CTA 铺满 A100 的 108 个 SM', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 40, w: 648, h: 78, label: 'KV 序列 T = 131072（逻辑连续 · 物理按块散落 2.1）—— 切段只是视图，不搬数据' }));
  const segW = 42, segX = 56;
  for (let i = 0; i < 14; i++) {
    const hot = i === 0 || i === 1 || i === 13;
    body.push(`<rect x="${segX + i * (segW + 2)}" y="74" width="${segW}" height="20" rx="4" fill="${hot ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${hot ? 'var(--seal)' : '#c6c0af'}" stroke-width="1"/>`);
  }
  body.push(cap(segX + 21, 88, '1', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(segX + 65, 88, '2', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(segX + 13 * 44 + 21, 88, '14', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(56, 110, '每段 ⌈131072/14⌉ = 9363 token · 每段 × 8 KV head → n_CTA = B·H_kv·S = 112（式 1）', { mono: true, size: 9.5 }));
  const mk = (x, t) => card(UID, 'bad', x, 140, 158, 56, t, '段内 online softmax', { mono: true, tsize: 12, ssize: 9 });
  body.push(mk(52, 'split 1 · 段内 FA'), mk(236, 'split 2 · 段内 FA'), mk(510, 'split 14 · 段内 FA'));
  body.push(cap(452, 172, '⋯', { size: 14, anchor: 'middle' }));
  [[77, 0], [121, 0.25], [641, 0.5]].forEach(([ax, dl], i) => {
    const tx = [52, 236, 510][i] + 79;
    body.push(edge([ax, 94], [tx, 140], { pulse: true, dur: 1.3, delay: dl, uid: UID, eid: `k${i}` }));
    body.push(arrowHead(tx, 140, 0, 1));
  });
  [52, 236, 510].forEach((x, i) => {
    body.push(card(UID, 'warm', x, 226, 158, 34, `(O_${[1, 2, 14][i]}, LSE_${[1, 2, 14][i]})`, null, { mono: true, tsize: 11.5 }));
    body.push(edge([x + 79, 196], [x + 79, 226], { pulse: true, dur: 1, delay: 0.7 + i * 0.2, uid: UID, eid: `w${i}` }));
    body.push(arrowHead(x + 79, 226, 0, 1));
  });
  body.push(cap(452, 247, '⋯', { size: 12, anchor: 'middle' }));
  body.push(card(UID, 'cool', 180, 296, 250, 52, 'reduction kernel：⊕ 归约（式 3）', 'm = max(LSEᵢ, LSEⱼ) · w = exp(LSE − m)', { tsize: 12.5, ssize: 9, smono: true }));
  body.push(card(UID, 'bad', 510, 296, 158, 52, '(O, LSE)', '与不切逐位相同（命题 1）', { mono: true, tsize: 13, ssize: 9 }));
  [52, 236, 510].forEach((x, i) => {
    body.push(edge([x + 79, 260], [230 + i * 75, 296], { pulse: true, dur: 1.1, delay: 1.3 + i * 0.2, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(230 + i * 75, 296, 0, 1));
  });
  body.push(edge([430, 322], [510, 322], { pulse: true, dur: 1.2, delay: 2.0, uid: UID, eid: 'ro' }));
  body.push(arrowHead(510, 322, 1, 0));
  body.push(callout(36, 360, 648, '坑：LSE 一律 fp32 —— bf16 舍入使权重失真、输出随 split 数漂移，batch invariance 同时被破坏'));
  body.push(cap(36, 402, '数值例 x=(1,2,5,−1)：LSE₁=2.3133 / LSE₂=5.0025 → w₁=0.0679、w₂=1 → O=(1.8853, 0.9783)，与全行 softmax 逐位相同', { mono: true, size: 9.5 }));
  body.push(cap(36, 420, '归约开销（式 4）：M_red ≈ 451.5 KiB/层，占 KV 读 512 MiB 的 0.086% —— 归约是小头，并行度是主项', { size: 10 }));
  body.push(cap(36, 438, 'e2e 按 Amdahl 折扣：8B B=1 上界 ≈ 2.1×；博客 34B 长窗口设置 attention 50× / e2e 8×', { size: 10 }));
  return scene(720, 452, body, { label: 'split-KV：KV 序列切 14 段视图，各段并行 FlashAttention 产出 O 与 LSE 状态，归约核按 LSE 加权合并成与不切逐位相同的输出' }).svg();
}

/* ============================================================
 * 3.1 §4（block 1）— cascade 两级
 * ============================================================ */
function cascadeTwoLevel() {
  const UID = 'i3b';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'cascade 两级 attention（B=4 共享前缀 P · 行块=4 示意）：前缀读一遍、后缀各读各的、⊕ 合并', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 320, h: 224, label: '级 1：前缀 P（T_p=2048）· 大行块 BSR' }));
  body.push(card(UID, 'warm', 52, 128, 128, 60, '前缀 P 的 KV', '读一遍进 shared memory', { tsize: 12, ssize: 8.5 }));
  [76, 120, 164, 208].forEach((y, i) => {
    body.push(card(UID, 'cool', 224, y, 116, 32, `q${i + 1} → (O_P, LSE_P)`, null, { mono: true, tsize: 9.5 }));
    body.push(edge([180, 158], [224, y + 16], { pulse: true, dur: 1.4, delay: i * 0.2, uid: UID, eid: `p${i}` }));
    body.push(arrowHead(224, y + 16, 1, 0));
  });
  body.push(cap(196, 254, '4 个 query 共享一次前缀读取', { size: 9, anchor: 'middle' }));
  body.push(zone({ x: 376, y: 44, w: 308, h: 224, label: '级 2：独立后缀 Uᵢ · 1×1 块 BSR' }));
  [76, 120, 164, 208].forEach((y, i) => {
    body.push(card(UID, 'bad', 392, y, 276, 32, `U${i + 1}（T_s=256）→ (O_U, LSE_U)`, null, { mono: true, tsize: 10 }));
  });
  body.push(cap(530, 254, '每个 query 走 global / L2 读自己的后缀', { size: 9, anchor: 'middle' }));
  body.push(card(UID, 'cool', 180, 292, 360, 46, 'merge_state（式 3）逐 query：前缀状态 ⊕ 后缀状态', 'Vᵢ = P ⊔ Uᵢ 不相交并 → 输出 = 全量 attention（命题 2）', { tsize: 12, ssize: 9 }));
  body.push(edge([196, 268], [280, 292], { pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'm1' }));
  body.push(arrowHead(280, 292, 0, 1));
  body.push(edge([530, 268], [440, 292], { pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'm2' }));
  body.push(arrowHead(440, 292, 0, 1));
  body.push(cap(360, 356, '前缀 HBM 读取：B 次 → ⌈B/行块⌉ 次（前缀不可变保证共享状态合法）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(52, 386, 'B=32 · T_p=2048 · T_s=256 · κL=128 KiB（式 5）· 条长比例 512px = 9 GiB', { size: 9.5 }));
  body.push(bar(52, 394, 512, 14, '#c9c4b8', 0, 'M_naive = 9 GiB', 572));
  body.push(bar(52, 416, 14, 14, 'var(--seal)', 0.4, null));
  body.push(bar(69, 416, 57, 14, '#cbb98d', 0.6, 'M_cas ≈ 256 MiB 前缀 + 1 GiB 后缀 = 1.25 GiB —— 省 86.1%', 134));
  body.push(callout(36, 440, 648, 'IO 省 86% ≠ e2e 省 86%：实测 ITL −13.73%（8B · n=4）—— Amdahl 折扣 + 短序列 attention 份额低'));
  body.push(cap(36, 482, '与 2.2 正交：prefix caching 省容量与 prefill（跨时间复用），cascade 省同步内前缀重复读（跨请求带宽共享），可叠加', { size: 9.5 }));
  return scene(720, 496, body, { label: 'cascade 两级：四个 query 共享一次前缀 KV 读取算前缀状态，各请求独立算后缀状态，merge state 合并；前缀流量从 B 份压到一份' }).svg();
}

/* ============================================================
 * 3.1 §7（block 2）— DSA decode 选择链
 * ============================================================ */
function dsaSelectChain() {
  const UID = 'i3c';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'DSA decode 选择链（V4.1 设置 T=131072 · K=512）：稀疏化把带宽瓶颈搬到 indexer K', { size: 12, color: 'var(--ink-soft)' }));
  const chain = [
    ['warm', 'indexer K cache [T, 128] / 层', '头间共享一份 · bf16 教学设置（生产 MXFP4）'],
    ['cool', 'indexer 打分 → scores [T]', 'DeepGEMM mqa_logits（3.3）· ReLU 加权内积'],
    ['cool', 'candidate_block_max：b_c=16 池化 → 块分数 [T/16]', '块级 TopK 选 K_b 块 → 压实 K_b×16 列'],
    ['cool', 'DeepSelect token TopK（K = 512）', 'Scan / Filter / Compact · 每元素恰读一遍'],
    ['neutral', 'restore：block_id×16 + offset → indices [B, s_q, 512]', '页地址已 bake · kernel 不再消费块表'],
    ['bad', 'sparse MLA decode（FlashMLA）：只 gather 512 行', '输出 (O, LSE) · 全量的 0.39%'],
  ];
  chain.forEach(([g, t, s], i) => {
    body.push(card(UID, g, 216, 48 + i * 62, 330, 48, t, s, { tsize: 11.5, ssize: 8.5 }));
    if (i < 5) {
      body.push(edge([381, 96 + i * 62], [381, 110 + i * 62], { pulse: true, dur: 1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
      body.push(arrowHead(381, 110 + i * 62, 0, 1));
    }
  });
  const L = ['全量 T 行', '全历史逐 token 打分', '预选：K_b ≥ K+1 才精确', '期望处理 ≈ 16% T（式 9）', '与 2.1 式 (3) 同一个算术', '主路只读选中行'];
  const R = ['128 维 ≪ 主路 512', '但读取是全量 T', '最后有效块强制 +inf', '2–20× torch.topk', '无效位置 −1', '256× 稀疏'];
  L.forEach((t, i) => body.push(cap(204, 76 + i * 62, t, { size: 9, anchor: 'end', color: i === 2 ? 'var(--seal-deep)' : undefined })));
  R.forEach((t, i) => body.push(cap(558, 76 + i * 62, t, { size: 9, color: i === 1 ? 'var(--seal-deep)' : undefined })));
  body.push(callout(36, 424, 648, '读取量（式 10）：主路 20 MiB/步（全量对照 5 GiB）· indexer 1.25 GiB = 64× 主路 —— 瓶颈搬家'));
  body.push(cap(36, 466, '换 MXFP4 indexer（0.53125 字节/元素）→ ≈340 MiB，仍 17× 主路、较 bf16 省 3.76× —— indexer 精度/格式成为新杠杆（2.3 / 3.2）', { size: 10 }));
  return scene(720, 480, body, { label: 'DSA 选择链：indexer 对全历史打分，块级预选压实候选，DeepSelect 选出 512 行，还原页地址后稀疏 MLA 只 gather 选中行；瓶颈搬到 indexer 读取' }).svg();
}

/* ============================================================
 * 3.1 §3（afterHeading）— FA1/FA2/FA3 三代：改并行与流水，不改数学
 * ============================================================ */
function faGenerations() {
  const UID = 'i3m';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'FA1 → FA2 → FA3：改的是「谁算哪块、何时算」，不是 attention 的数学对象', { size: 12, color: 'var(--ink-soft)' }));
  const gens = [
    ['neutral', 'FA1', 'batch × head × query 块', '同步两趟循环', 25, 40, '理论峰值 25–40%'],
    ['warm', 'FA2', '减 non-matmul · seq 维跨 block', 'warp 间 partitioning', 50, 73, 'A100 50–73% · 225 TFLOPs/s'],
    ['cool', 'FA3', 'warp-specialization 异步重叠', 'ping-pong 交错 · FP8 块量化', 75, 75, 'H100 FP16 740 TFLOPs/s（75%）'],
  ];
  gens.forEach(([g, name, l1, l2, lo, hi, rep], i) => {
    const y = 48 + i * 78;
    body.push(card2(UID, g, 36, y, 300, 62, name, l1, '', l2, { tsize: 14, ssize: 9 }));
    // 利用率条：浅色 0→hi 总量 + 深色 lo→hi 报告区间（0–100% → 300px）
    body.push(`<rect x="356" y="${y + 22}" width="300" height="16" rx="3" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="356" y="${y + 22}" width="${hi * 3}" height="16" rx="3" fill="#e4d9be"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25 + 0.1).toFixed(2)}" x="${356 + lo * 3}" y="${y + 22}" width="${Math.max(0, (hi - lo) * 3)}" height="16" rx="3" fill="${i === 2 ? 'var(--seal)' : '#cbb98d'}"/>`);
    if (lo === hi) body.push(`<circle cx="${356 + hi * 3}" cy="${y + 30}" r="5" fill="var(--seal)"/>`);
    body.push(cap(356, y + 54, rep, { mono: true, size: 9 }));
    body.push(cap(664, y + 16, lo === hi ? `${hi}%` : `${lo}–${hi}%`, { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  });
  body.push(cap(356, 40, '报告利用率区间（条长 = 区间，0–100% 比例）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 292, 648, '三代数学对象不变（精确等价）—— 命题 1 的归约正确性与代际无关，§2 的开销计算可跨 FA2/FA3/FlashInfer/FlashMLA 复用'));
  body.push(cap(36, 334, 'FA3 在 H100：FA2 仅 35% util（异步硬件未被同步调度利用）→ FA3 提升 1.5–2.0×；FP8 近 1.2 PFLOPs/s、数值误差比基线 FP8 低 2.6×', { size: 9.5 }));
  body.push(cap(36, 352, '一致性核对：740 / 989.5 = 74.8% ≈ 75%（H100 BF16 dense 峰值取官方 datasheet）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 366, body, { label: 'FA 三代利用率区间条 25–40、50–73、75 百分比，策略卡列出各代并行与流水改动，数学对象不变故归约正确性跨代复用' }).svg();
}

/* ============================================================
 * 3.1 §5（afterHeading）— FlashMLA 寄存器预算 → seesaw
 * ============================================================ */
function flashmlaSeesaw() {
  const UID = 'i3n';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'FlashMLA：一份输出占半个寄存器文件，ping-pong 放不下 → 输出竖切两半做「跷跷板」', { size: 12, color: 'var(--ink-soft)' }));
  // 寄存器预算条（65536 → 612px）
  body.push(cap(52, 56, 'SM 寄存器文件 65,536 个（32-bit）· 条长比例 612px = 65536', { size: 9.5 }));
  body.push(bar(52, 64, 306, 18, '#cbb98d', 0, '一份输出 64×512 fp32 = 32,768（占一半）', 366));
  body.push(bar(52, 92, 612, 18, 'var(--seal)', 0.3, null));
  body.push(cap(52, 124, '两份输出（ping-pong）= 65,536，再加其余状态 → 溢出', { size: 9.5, color: 'var(--seal-deep)' }));
  // seesaw：两个半区 + 共享 max
  body.push(zone({ x: 36, y: 128, w: 648, h: 128, label: 'seesaw：输出竖切 O_L / O_R（各 64×256 = 16,384 寄存器），两个 warpgroup 各持一半' }));
  body.push(card(UID, 'warm', 60, 168, 180, 52, 'O_L（warpgroup 0）', '半区 online softmax', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'cool', 480, 168, 180, 52, 'O_R（warpgroup 1）', '半区 online softmax', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'neutral', 270, 168, 180, 52, '共享 running max m', '每轮取两个 KV block', { tsize: 12, ssize: 9 }));
  body.push(edge([240, 194], [270, 194], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'l' }));
  body.push(edge([450, 194], [480, 194], { pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'r' }));
  body.push(cap(360, 244, '半区更新乘「自上次更新以来 max 位移的累积因子」= exp(m_old − m_new) ≤ 1', { size: 9.5, anchor: 'middle' }));
  body.push(callout(36, 268, 648, '正确性 = online softmax 不变量按半区维护：两半贡献落在同一全局 max 基准，与命题 1 两 block 合并结构相同'));
  body.push(cap(36, 310, 'K block 64×576 = 512 latent + 64 rope；576 = 9×64 → 拆 9 次 64×64 TMA copy，第一份落地即启动第一段 GEMM', { size: 9.5 }));
  body.push(cap(36, 328, '性能：至多 660 TFlops（H800 throttled 峰值 865 的 76%）、80% tensor core 利用率；memory-bound 3 TB/s，比旧 ping-pong 慢约 2%', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 342, body, { label: 'FlashMLA 寄存器预算：一份输出占 65536 的一半、两份溢出；输出竖切 O_L O_R 两 warpgroup 共享 running max 做 seesaw，半区按 online softmax 不变量更新' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— (O, LSE) 标准状态 × 三个合并消费方
 * ============================================================ */
function lseStateInterface() {
  const UID = 'i3o';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'LSE 是标准输出而非可选项：attention kernel 返回「可合并状态」，不是「返回 O 的函数」', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'warm', 250, 60, 220, 64, '(O, LSE) attention state', 'FlashInfer canonical output · ⊕ canonical reduction', { tsize: 13, ssize: 8.5 }));
  const consumers = [
    ['cool', 36, 'split-KV 归约（§2）', 'S 段 partial 按 LSE 加权'],
    ['cool', 262, 'cascade 合并（§4）', '前缀状态 ⊕ 后缀状态'],
    ['cool', 488, '跨实例 partial 合并（8.x）', 'PD 分离 / context parallel'],
  ];
  consumers.forEach(([g, x, t, s], i) => {
    body.push(card(UID, g, x, 190, 196, 56, t, s, { tsize: 11.5, ssize: 8.5 }));
    body.push(edge([360, 124], [x + 98, 190], { pulse: true, dur: 1.3, delay: 0.3 + i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(x + 98, 190, 0, 1));
  });
  body.push(cap(360, 258, '同一个 ⊕ 算子服务三种合并', { size: 9.5, anchor: 'middle' }));
  body.push(callout(36, 268, 648, 'vLLM max_num_splits 三态：0 = FA3 启发式（非 CG 兼容）· full graph = 固定上界 · batch-invariant = 1（禁分裂）'));
  body.push(cap(36, 310, '固定 split 数才能预分配中间 buffer、才能 capture 进 CUDA Graph；=1 要顺序确定，>1 要形状静态，两约束各管一件事', { size: 9.5 }));
  return scene(720, 326, body, { label: 'O 与 LSE 作为标准 attention 状态输出，经同一个合并算子服务 split-KV 归约、cascade 合并、跨实例 partial 合并三个消费方' }).svg();
}

/* ============================================================
 * 3.2 §1（block 0）— 三族量化算法
 * ============================================================ */
function quantThreeFamilies() {
  const UID = 'i3d';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, '三族量化算法：同一个目标 min ‖WX − ŴX‖²，三种改量化映射的方式', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'cool', 230, 44, 260, 52, 'min ‖WX − ŴX‖²', '层重建误差（Ŵ = 量化后权重）', { mono: true, tsize: 14, ssize: 9.5 }));
  const fam = [
    ['bad', 36, 'GPTQ', '改舍入决策 · 二阶误差补偿', '量化一列 → 误差按逆 Hessian', '补偿到未量化列，再量化下一列'],
    ['ok', 260, 'AWQ', '改量化格点 · 逐通道缩放', '放大 salient 权重 ×s、激活 ÷s', '等价变换下相对舍入误差下降'],
    ['warm', 484, 'SmoothQuant / LLM.int8', '改分布形状 · outlier 处理', '迁移：激活 outlier 摊到权重', '隔离：outlier 维走 fp16'],
  ];
  fam.forEach(([g, x, t, s, l1, l2], i) => {
    body.push(card(UID, g, x, 146, 200, 76, t, s, { tsize: 12.5, ssize: 9 }));
    body.push(cap(x + 100, 236, l1, { size: 9, anchor: 'middle' }));
    body.push(cap(x + 100, 250, l2, { size: 9, anchor: 'middle' }));
    body.push(edge([360, 96], [x + 100, 146], { pulse: true, dur: 1.4, delay: i * 0.3, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(x + 100, 146, 0, 1));
  });
  body.push(zone({ x: 36, y: 268, w: 424, h: 52, label: 'weight-only（W4A16）：省权重读带宽，利好 memory-bound decode' }));
  body.push(cap(52, 306, 'bf16 → 4 bit：权重读字节 ÷4、同 batch 强度 ×4（1.2 式 4）', { size: 9.5 }));
  body.push(zone({ x: 484, y: 268, w: 200, h: 52, label: 'W8A8：权重激活同压 INT8' }));
  body.push(cap(500, 306, '标准 INT8 GEMM 即可', { size: 9.5 }));
  body.push(callout(36, 336, 648, '三族并非互斥：GPTQ/AWQ 走 weight-only，SmoothQuant/LLM.int8 走 W8A8；格式字节计算（§2）是所有路线共用的底座'));
  return scene(720, 376, body, { label: '量化三族算法从共同层重建目标分出：GPTQ 改舍入决策、AWQ 改量化格点、SmoothQuant 与 LLM.int8 改分布形状，分别落在 weight-only 与 W8A8 两条路线' }).svg();
}

/* ============================================================
 * 3.2 §2（afterHeading）— 量化格点与格式字节
 * ============================================================ */
function quantLatticeBytes() {
  const UID = 'i3e';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, '量化格式：一个 INT4 权重实际占几字节 —— 格点映射 + scale 摊薄（基准层 W 4096×4096 · bf16 = 32 MiB）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 340, h: 180, label: '对称格点（式 1）：Δ = absmax / 2^(q−1)' }));
  const ax = 64, aw = 284, ay = 130;
  body.push(`<line class="dia-edge strong" x1="${ax}" y1="${ay}" x2="${ax + aw}" y2="${ay}"/>`);
  for (let k = 0; k <= 8; k++) {
    const x = ax + k * (aw / 8);
    body.push(`<line class="dia-edge" x1="${x}" y1="${ay - 5}" x2="${x}" y2="${ay + 5}"/>`);
    if (k % 2 === 0) body.push(cap(x, ay + 20, (k * 0.125).toFixed(3).replace(/0+$/, '').replace(/\.$/, '.0'), { mono: true, size: 8.5, anchor: 'middle' }));
  }
  body.push(cap(ax + aw / 16, ay - 12, 'Δ = 0.125', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  const wx = ax + 0.6 * aw, qx = ax + 0.625 * aw;
  body.push(`<circle cx="${wx}" cy="${ay - 34}" r="4" fill="var(--ink)"/>`);
  body.push(cap(wx + 8, ay - 38, 'w = 0.6', { mono: true, size: 9.5 }));
  body.push(edge([wx, ay - 30], [qx, ay - 6], { pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'q' }));
  body.push(`<circle cx="${qx}" cy="${ay}" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(64, 176, 'q=4 · absmax=1.0：落格点 0.625（5×0.125）· 舍入误差 0.025', { size: 9.5 }));
  body.push(cap(64, 194, '对称格点 [−8, 7]（负侧多一格）；非对称（式 2）加 zero-point', { size: 9 }));
  body.push(cap(64, 210, '→ scale 开销翻倍（GPTQ 用 min-max，AWQ 用 absmax）', { size: 9 }));
  body.push(zone({ x: 396, y: 44, w: 288, h: 180, label: '粒度 = 哪些元素共享一个 Δ' }));
  const gx = 412, gw = 256;
  const gran = [
    [90, 'per-tensor：整矩阵 1 个 scale', 'one'],
    [126, 'per-channel：每输出通道 1 个', 'rows'],
    [162, 'group：每 g=128 输入通道（AWQ/GPTQ）', 'group'],
    [198, 'block：32×32 二维块（V3/V4.1）', 'block'],
  ];
  gran.forEach(([y, lab, kind]) => {
    body.push(cap(gx, y - 4, lab, { size: 8.5 }));
    if (kind === 'one') body.push(`<rect x="${gx}" y="${y}" width="${gw}" height="14" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1"/>`);
    if (kind === 'rows') for (let r = 0; r < 2; r++) body.push(`<rect x="${gx}" y="${y + r * 8}" width="${gw}" height="6" rx="2" fill="${r ? '#f3ecdc' : 'var(--seal-wash)'}" stroke="${r ? '#cbb98d' : 'var(--seal)'}" stroke-width="0.8"/>`);
    if (kind === 'group') for (let s = 0; s < 4; s++) body.push(`<rect x="${gx + s * 65}" y="${y}" width="61" height="14" rx="3" fill="${s === 1 ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${s === 1 ? 'var(--seal)' : '#c6c0af'}" stroke-width="1"/>`);
    if (kind === 'block') for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) body.push(`<rect x="${gx + c * 65}" y="${y + r * 8}" width="61" height="6" rx="2" fill="${r === 0 && c === 2 ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${r === 0 && c === 2 ? 'var(--seal)' : '#c6c0af'}" stroke-width="0.8"/>`);
  });
  body.push(cap(36, 252, 'bytes_elem（式 3）= (k·bytes_data + bytes_scale + bytes_zp)/k · group 对称开销（式 4）= 16/(gq) · 条长比例 512px = 32 MiB', { mono: true, size: 9.5 }));
  body.push(cap(52, 282, 'bf16', { size: 9.5 }));
  body.push(bar(110, 272, 512, 14, '#c9c4b8', 0, '32 MiB', 630));
  body.push(cap(52, 306, 'INT4-g128', { size: 9.5 }));
  body.push(bar(110, 296, 128, 14, 'var(--ink)', 0.2, null));
  body.push(bar(241, 296, 4, 14, 'var(--seal)', 0.6, '8 MiB 数据 + 256 KiB scale = 8.25 MiB → 3.88×（开销 3.125%，非对称 6.25%）', 254));
  body.push(callout(36, 326, 648, '块格式把 scale 收进格式：MXFP8 1.03125 · MXFP4 0.53125 · NVFP4 0.5625 字节/元素；粒度越细 outlier 只抬高自己组的 scale'));
  body.push(cap(36, 368, 'V4.1 权重块 32×32 FP8 + ue8m0：(1024+1)/1024 ≈ 1.00098 字节/元素；g 是精度收益与 scale 开销的折中旋钮', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 382, body, { label: '量化格式：对称格点把权重就近映到 Δ 间隔格点；粒度四档决定 scale 数量；INT4 加 g128 scale 合计 8.25 MiB，对 bf16 压缩 3.88 倍' }).svg();
}

/* ============================================================
 * 3.2 §3（block 1）— GPTQ 误差补偿 toy + B=128 块更新
 * ============================================================ */
function gptqCompensation() {
  const UID = 'i3f';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'GPTQ：已量化列的误差按逆 Hessian 补偿到未量化列（toy w=(0.6, 0.24) · 格点 {0, 0.5, 1.0}）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 400, h: 236, label: '误差补偿（式 7）：δ_F = −(e_q / [H⁻¹]_qq) · [H⁻¹]_F,q' }));
  const ax = 76, aw = 320, ay = 150;
  body.push(`<line class="dia-edge strong" x1="${ax}" y1="${ay}" x2="${ax + aw}" y2="${ay}"/>`);
  [[0, '0'], [0.5, '0.5'], [1.0, '1.0']].forEach(([v, lab]) => {
    const x = ax + v * aw;
    body.push(`<line class="dia-edge" x1="${x}" y1="${ay - 7}" x2="${x}" y2="${ay + 7}"/>`);
    body.push(cap(x, ay + 24, lab, { mono: true, size: 10, anchor: 'middle' }));
  });
  const w1x = ax + 0.6 * aw, q1x = ax + 0.5 * aw;
  body.push(`<circle cx="${w1x}" cy="${ay - 40}" r="4" fill="var(--ink)"/>`);
  body.push(cap(w1x + 8, ay - 44, 'w₁ = 0.6', { mono: true, size: 9.5 }));
  body.push(edge([w1x, ay - 36], [q1x + 3, ay - 8], { pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'q1' }));
  body.push(arrowHead(q1x + 3, ay - 8, 0, 1));
  body.push(cap(150, ay - 66, '先量化列 1：落 0.5 · e₁ = 0.1', { size: 9.5, color: 'var(--seal-deep)' }));
  const w2x = ax + 0.24 * aw, c2x = ax + 0.29 * aw;
  body.push(`<circle cx="${w2x}" cy="${ay + 44}" r="4" fill="var(--ink)"/>`);
  body.push(cap(w2x - 8, ay + 48, 'w₂ = 0.24', { mono: true, size: 9.5, anchor: 'end' }));
  const comp = `M ${w2x} ${ay + 44} L ${c2x} ${ay + 44}`;
  body.push(`<path class="sig-dashflow" d="${comp}" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(pathPulse(comp, { dur: 1.2, delay: 0.9 }));
  body.push(arrowHead(c2x, ay + 44, 1, 0));
  body.push(cap(c2x + 16, ay + 48, '+δ₂ = 0.05 → 0.29', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(edge([c2x, ay + 40], [q1x + 6, ay + 8], { pulse: true, dur: 1.4, delay: 1.5, uid: UID, eid: 'q2' }));
  body.push(arrowHead(q1x + 6, ay + 8, 0, -1));
  body.push(cap(252, ay + 74, '再量化落 0.5', { size: 9.5, anchor: 'middle' }));
  body.push(cap(52, 248, 'H = 2XXᵀ = [[4,2],[2,4]] · [H⁻¹]₁₁ = 1/3 · [H⁻¹]₂₁ = −1/6', { mono: true, size: 9.5 }));
  body.push(cap(52, 266, 'δ₂ = −(0.1/(1/3))×(−1/6) = +0.05 —— 列 2 逐权重误差 0.24→0.26 反涨，输出误差反降', { size: 9 }));
  body.push(zone({ x: 456, y: 44, w: 228, h: 236, label: '输出 MSE ½eᵀHe（式 5 目标）' }));
  const base = 236, sc = 560;
  body.push(`<rect class="sig-bar" style="--i:0.3" x="492" y="${base - 0.1832 * sc}" width="56" height="${0.1832 * sc}" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(520, base - 0.1832 * sc - 8, '0.1832', { mono: true, size: 10, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0.7" x="592" y="${base - 0.1032 * sc}" width="56" height="${0.1032 * sc}" rx="3" fill="var(--seal)"/>`);
  body.push(cap(620, base - 0.1032 * sc - 8, '0.1032', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(520, base + 18, 'RTN', { size: 10, anchor: 'middle' }));
  body.push(cap(620, base + 18, 'GPTQ', { size: 10, anchor: 'middle' }));
  body.push(cap(520, base + 34, 'ŵ=(0.5, 0.0)', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(620, base + 34, 'ŵ=(0.5, 0.5)', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(570, 120, '−43.7%', { size: 13, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(zone({ x: 36, y: 296, w: 648, h: 84, label: '工程三步松弛：任意列序（H_F 全行共享）· B=128 Lazy Batch-Updates · Cholesky 预计算' }));
  [52, 214, 376, 538].forEach((x, i) => {
    body.push(`<rect x="${x}" y="330" width="140" height="24" rx="5" fill="${i === 0 ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${i === 0 ? 'var(--seal)' : '#c6c0af'}" stroke-width="1.1"/>`);
    body.push(cap(x + 70, 346, ['块 0（128 列）', '块 1（128 列）', '⋯', '块 31'][i], { mono: true, size: 9.5, anchor: 'middle' }));
  });
  const glob = 'M 192 360 H 660';
  body.push(`<path class="dia-edge dash" d="${glob}"/>`);
  body.push(pathPulse(glob, { dur: 2, delay: 1.2 }));
  body.push(arrowHead(660, 360, 1, 0));
  body.push(cap(122, 372, '块内逐列量化 · 只更新本块后续列', { size: 8.5, anchor: 'middle' }));
  body.push(cap(430, 372, '块末：累积误差 E 全局更新所有剩余列', { size: 8.5, anchor: 'middle' }));
  body.push(callout(36, 396, 648, '复杂度 O(d_out·d_in³) → O(max{d_out·d_in², d_in³})：逆更新每列一次而非每权重一次（基准层降 4096×）；dampening λ = 1% 平均对角'));
  body.push(cap(36, 438, '补偿利用的是误差经 X 的相关结构，不是逐权重误差最小 —— 这就是「二阶」相对 RTN 的全部改进（H 对角占优时退化为 RTN）', { size: 9.5 }));
  return scene(720, 452, body, { label: 'GPTQ 玩具例：列 1 量化误差 0.1 按逆 Hessian 补偿列 2 加 0.05 再量化，输出 MSE 从 0.1832 降到 0.1032；工程上 B128 块内更新加 Cholesky 预计算' }).svg();
}

/* ============================================================
 * 3.2 §5（block 2）— SmoothQuant 迁移
 * ============================================================ */
function smoothquantMigration() {
  const UID = 'i3g';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'SmoothQuant：把激活 outlier 的量化难度迁移到权重（α=0.5 · outlier 通道 m_X=100 · m_W=1）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'cool', 52, 64, 180, 56, '激活 X · 通道 j', 'max 100（outlier ~100×）', { tsize: 12.5, ssize: 9 }));
  body.push(card(UID, 'ok', 330, 64, 180, 56, '平滑 X̂ · 通道 j', 'max 100/10 = 10', { tsize: 12.5, ssize: 9 }));
  body.push(card(UID, 'warm', 52, 156, 180, 56, '权重 W · 通道 j', 'max 1（分布平坦）', { tsize: 12.5, ssize: 9 }));
  body.push(card(UID, 'ok', 330, 156, 180, 56, '调整 Ŵ · 通道 j', 'max 1×10 = 10', { tsize: 12.5, ssize: 9 }));
  body.push(edge([232, 92], [330, 92], { pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'x' }));
  body.push(arrowHead(330, 92, 1, 0));
  body.push(cap(281, 80, '÷s = 10', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge([232, 184], [330, 184], { pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 'w' }));
  body.push(arrowHead(330, 184, 1, 0));
  body.push(cap(281, 172, '×s = 10', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(zone({ x: 548, y: 64, w: 136, h: 148, tone: 'seal', label: '难度均分' }));
  body.push(cap(616, 108, '都 = 10', { size: 14, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(616, 130, '√(m_X·m_W)', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(616, 150, '= √100', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(616, 176, '命题 4：同通道内', { size: 8.5, anchor: 'middle' }));
  body.push(cap(616, 190, '权重/激活均分', { size: 8.5, anchor: 'middle' }));
  body.push(edge([510, 92], [548, 92], { pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'j1' }));
  body.push(edge([510, 184], [548, 184], { pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'j2' }));
  body.push(cap(52, 240, 's_j = absmax(X_j)^α / absmax(W_j)^(1−α)（式 15）= 100^0.5 = 10 · α=0.5 是 OPT/BLOOM sweet spot（GLM-130B 取 0.75）', { mono: true, size: 9.5 }));
  body.push(cap(52, 272, 'per-tensor INT8 有效级数 = 256 × mᵢ/m（正常通道 mᵢ=1）· 条长比例 128px = 25.6 级', { size: 9.5 }));
  body.push(bar(52, 282, 13, 14, '#c9c4b8', 0, '迁移前 m=100 → ≈2.56 级（信息基本尽毁）', 74));
  body.push(bar(52, 304, 128, 14, 'var(--seal)', 0.5, '迁移后 m=10 → 25.6 级（10× 改善；α=1 才满级 256）', 188));
  body.push(callout(36, 336, 648, '全精度等价（式 14）：(W diag(s))(diag(s)⁻¹ X) = WX —— diag(s)⁻¹ 离线融进前一层 LayerNorm，运行时零额外 scaling'));
  body.push(cap(36, 378, '正常通道 m_X=m_W=1 → s=1、max 仍 1：均分的是同一通道内的难度，不是跨通道激活幅度拉平（命题 4）', { size: 9.5 }));
  body.push(cap(36, 396, '对照 LLM.int8()：outlier 维隔离走 fp16（mixed-precision 硬件难高效）vs SmoothQuant 摊平后全矩阵统一 INT8（标准 GEMM）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 410, body, { label: 'SmoothQuant 迁移：激活除以 s 权重乘以 s，outlier 通道两边最大幅度都变成几何平均 10，正常通道有效量化级数从 2.56 升到 25.6，变换离线融合' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— AWQ 缩放等价 × s=2 甜区
 * ============================================================ */
function awqScaling() {
  const UID = 'i3p';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'AWQ：放大 salient 权重 ×s、激活 ÷s —— 全精度等价，量化后相对误差按 1/s 下降', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'cool', 36, 48, 300, 56, '(W diag(s))(diag(s)⁻¹ X) = WX', '命题 3：全精度严格等价（结合律 + 对角互逆）', { mono: true, tsize: 12, ssize: 9 }));
  body.push(card(UID, 'bad', 380, 48, 304, 56, 'Q(W diag(s))(diag(s)⁻¹ X) ≠ WX', '量化打破等式 —— AWQ 选 s 让打破后的误差最小', { mono: true, tsize: 12, ssize: 9 }));
  body.push(edge([336, 76], [380, 76], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'q' }));
  body.push(arrowHead(380, 76, 1, 0));
  body.push(cap(36, 130, '误差比（式 11）= (Δ′/Δ)·(1/s)；放大单个 salient 元素通常不改组内最大值 → Δ′≈Δ，比值由 1/s 主导', { size: 10 }));
  body.push(cap(36, 152, 's=2 → 比值 ≈0.5：salient 通道相对误差减半（不是绝对误差变小，是除以 s 后变小）', { size: 10, color: 'var(--seal-deep)' }));
  // s 甜区 PPL 条（0–25 → 480px）
  body.push(cap(52, 186, 'OPT-6.7B INT3-g128 · 1% salient 通道乘 s（表 2 设置）· 条长比例 480px = 25 PPL', { size: 9.5 }));
  const rows = [[1, 23.54, '#c9c4b8', 's=1（RTN）23.54'], [2, 11.92, 'var(--seal)', 's=2 最优 11.92（8.2% 组 Δ 变，Δ′/Δ=1.038）'], [4, 12.36, '#cbb98d', 's=4 反弹 12.36（21.2% 组 Δ 变，Δ′/Δ=1.213）']];
  rows.forEach(([s, v, f, lab], i) => {
    const y = 196 + i * 26;
    body.push(cap(44, y + 12, `s=${s}`, { mono: true, size: 9, anchor: 'end' }));
    body.push(bar(52, y, v * 19.2, 16, f, 0.2 + i * 0.2, lab, 52 + v * 19.2 + 8));
  });
  body.push(callout(36, 286, 648, 's 不能无限大：放大 salient 元素可能让它变成组内最大值、抬高 Δ′，非 salient 通道误差被 Δ′/Δ 放大 —— 最优在 s=2'));
  body.push(cap(36, 328, 'salient 由激活幅度定（不是权重 L2 范数）：0.1%–1% 通道就能把 PPL 从 43.2 压到 13.0（图 2 设置）；α 用 grid search（grid 20）定标', { size: 9.5 }));
  return scene(720, 342, body, { label: 'AWQ 缩放全精度等价但量化打破等式，误差比由 1/s 主导；s=1/2/4 的 PPL 条 23.54/11.92/12.36 显示 s=2 甜区，再大非 salient 误差反超' }).svg();
}

/* ============================================================
 * 3.2 §6（afterHeading）— LLM.int8() outlier 维 fp16 分解
 * ============================================================ */
function llmInt8Decomp() {
  const UID = 'i3q';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'LLM.int8()：outlier 特征维隔离走 fp16，其余 >99.9% 走 int8（结构例 X=[20,1] · W=[0.5,0.5]ᵀ）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'bad', 36, 48, 200, 52, '特征 0 = outlier（20）', '隔离走 fp16：20×0.5 = 10（精确）', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'ok', 36, 120, 200, 52, '特征 1 = 正常（1）', 'int8：1×0.5 = 0.5（本例落格点）', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'cool', 300, 84, 180, 52, 'fp16 累加和 = 10.5', '与真值 20×0.5+1×0.5 一致', { tsize: 12, ssize: 9 }));
  body.push(edge([236, 74], [300, 100], { pulse: true, dur: 1.3, delay: 0.2, uid: UID, eid: 'o' }));
  body.push(edge([236, 146], [300, 120], { pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'n' }));
  body.push(arrowHead(300, 100, 1, 0));
  body.push(arrowHead(300, 120, 1, 0));
  body.push(card(UID, 'neutral', 520, 84, 164, 52, '整行 int8 对照', 'Δ=20/127≈0.157 → 1 落 0.945', { tsize: 11.5, ssize: 8.5 }));
  body.push(cap(602, 152, '误差 0.055：outlier 抬高步长、', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(602, 166, '正常值精度被牺牲', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 200, 'outlier 判据：幅度 ≥6.0、影响 ≥25% 层、≥6% 序列维；6.7B 相变后 outlier 集中 ≤6–7 个特征维（~0.1% 特征）', { size: 10 }));
  body.push(cap(36, 222, '置零 outlier：top-1 概率质量降 >20%、PPL 恶化 600–1000%；置零同量随机特征只降 ≤0.3% —— outlier 是预测性能承载者', { size: 10 }));
  body.push(callout(36, 244, 648, '「无退化」限定 8-bit + outlier fp16 分解，不外推 4 bit：|O|≤7 只多占 ~0.1% 内存，BLOOM-176B 内存降 1.96×、保 16-bit PPL'));
  body.push(cap(36, 286, '对照 SmoothQuant：隔离要 mixed-precision kernel（硬件难高效），摊平只要离线改权重（标准 INT8 GEMM）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 300, body, { label: 'LLM.int8 分解：outlier 特征 20 走 fp16 得精确 10、正常特征 1 走 int8 得 0.5，和 10.5 等于真值；整行 int8 对照因 outlier 抬高步长产生 0.055 误差' }).svg();
}

/* ============================================================
 * 3.2 §7（afterHeading）— V3 blockwise → V4.1 MXFP4 expert
 * ============================================================ */
function fp8fp4Deploy() {
  const UID = 'i3r';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'FP8/FP4 部署：粒度细 16×、scale 4→1 字节、expert FP8→FP4 —— 每元素字节怎么变', { size: 12, color: 'var(--ink-soft)' }));
  const rows = [
    ['warm', 'V3 非 expert', '128×128 块 + fp32 scale', 1.00024, '开销 ≈0.024%'],
    ['cool', 'V4.1 非 expert', '32×32 块 + ue8m0 scale', 1.00098, '开销 ≈0.098%（V3 的 4×）'],
    ['bad', 'V4.1 routed expert', 'MXFP4 per-32 ue8m0（E2M1）', 0.53125, '对 FP8 再砍半'],
  ];
  body.push(cap(306, 56, '每元素字节（式 3）· 条长比例 360px = 1.0 字节', { size: 9.5 }));
  rows.forEach(([g, name, sub, v, note], i) => {
    const y = 66 + i * 62;
    body.push(card2(UID, g, 36, y, 250, 52, name, sub, v.toFixed(5), note, { tsize: 12.5, ssize: 8.5, rsize: 12, rcolor: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)', rweight: i === 2 ? '650' : undefined }));
    body.push(bar(306, y + 18, v * 360, 16, i === 2 ? 'var(--seal)' : '#cbb98d', 0.2 + i * 0.2, null));
  });
  body.push(callout(36, 262, 648, '真正的位宽下探在 expert：routed expert 占参数大头（V4.1 384 routed + 1 shared），压它收益最大；attention/非 expert 保 FP8'));
  body.push(cap(36, 304, 'ue8m0 纯指数 scale：乘除是精确指数加减、不引入额外量化误差；SM100 用 packed UE8M0（4 个/int）、SM90 用 FP32 scale', { size: 9.5 }));
  body.push(cap(36, 322, '更细的块把 outlier 限制在更小范围（精度收益），代价是 scale 开销升 —— 块粒度是折中旋钮', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 336, body, { label: 'V3 与 V4.1 非 expert 每元素字节约 1.00024 与 1.00098 几乎相同，V4.1 routed expert 换 MXFP4 降到 0.53125 砍半；scale 开销 0.024% 升 0.098%' }).svg();
}

/* ============================================================
 * 3.2 §8（afterHeading）— 质量锚是条件论断：OPT-66B 位宽悬崖
 * ============================================================ */
function qualityCliff() {
  const UID = 'i3s';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, '没有普适「无损」：OPT-66B WikiText-2 PPL 随位宽与算法的悬崖（条长比例 432px = 120 PPL）', { size: 12, color: 'var(--ink-soft)' }));
  const rows = [
    ['全精度', 9.34, '#c9c4b8', '9.34'],
    ['GPTQ 4bit', 9.55, '#cbb98d', '9.55'],
    ['GPTQ 4bit + act-order', 9.34, '#a9bfa9', '9.34（追平 full）'],
    ['RTN 4bit', 110, 'var(--seal)', '110（崩坏）'],
  ];
  rows.forEach(([name, v, f, lab], i) => {
    const y = 56 + i * 34;
    body.push(cap(190, y + 13, name, { size: 9.5, anchor: 'end' }));
    body.push(bar(200, y, Math.max(3, v * 3.6), 18, f, 0.15 + i * 0.2, lab, 200 + Math.max(3, v * 3.6) + 8, { color: i === 3 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(200, 200, '3bit RTN → PPL 上千（超出比例尺，箭头示意）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<path class="dia-edge strong" d="M 200 210 H 653"/>`);
  body.push(arrowHead(660, 210, 1, 0));
  body.push(callout(36, 232, 648, '收益数字都是「特定模型 × 位宽 × 粒度 × 任务」的论文自报结果：GPTQ 4bit 追平 full 是条件论断，不是普适定理'));
  body.push(cap(36, 274, '评估两层：perplexity（严格）与 task benchmark（zero-shot）要分别报；校准集分布偏移也会改变质量（「无损」隐含校准与部署同分布）', { size: 9.5 }));
  return scene(720, 288, body, { label: 'OPT-66B PPL 条：全精度与 GPTQ 4bit 加 act-order 约 9.34、GPTQ 4bit 9.55、RTN 4bit 110 崩坏、3bit RTN 上千超尺，说明量化无损是条件论断' }).svg();
}

/* ============================================================
 * 3.3 §2（afterHeading）— W4A16 dequant 融 mainloop × regime 翻转
 * ============================================================ */
function w4a16Mainloop() {
  const UID = 'i3i';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'W4A16 GEMM：dequant 融进 mainloop —— 字节节省只在 memory-bound 区兑现（H100 · [4096,4096] 层）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 648, h: 132, label: '朴素做法物化中间矩阵（节省被吃掉）vs Marlin：tile 载入后寄存器内即时还原' }));
  body.push(card(UID, 'warm', 52, 80, 110, 34, 'INT4 权重', null, { mono: true, tsize: 11 }));
  body.push(card(UID, 'cool', 222, 80, 120, 34, 'dequant kernel', null, { mono: true, tsize: 11 }));
  body.push(card(UID, 'neutral', 402, 80, 170, 34, 'FP16 中间矩阵 · 落 HBM', null, { tsize: 10.5 }));
  body.push(card(UID, 'cool', 622, 80, 50, 34, 'GEMM', null, { mono: true, tsize: 10 }));
  [[162, 222], [342, 402], [572, 622]].forEach(([a, b], i) => {
    body.push(edge([a, 97], [b, 97], { pulse: true, dur: 1.1, delay: i * 0.2, uid: UID, eid: `n${i}` }));
    body.push(arrowHead(b, 97, 1, 0));
  });
  body.push(cap(281, 76, '读 4-bit 写 16-bit', { size: 8, anchor: 'middle' }));
  body.push(cap(587, 76, '再读一遍', { size: 8, anchor: 'middle' }));
  body.push(card(UID, 'warm', 52, 130, 110, 34, 'INT4 tile 载入', null, { tsize: 10.5 }));
  body.push(card(UID, 'ok', 222, 130, 180, 34, '寄存器 dequant → FP16', null, { tsize: 10.5 }));
  body.push(card(UID, 'cool', 462, 130, 130, 34, 'tensor core 计算', null, { tsize: 10.5 }));
  [[162, 222], [402, 462]].forEach(([a, b], i) => {
    body.push(edge([a, 147], [b, 147], { pulse: true, dur: 1.1, delay: 0.6 + i * 0.25, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(b, 147, 1, 0));
  });
  body.push(cap(608, 151, '中间结果', { size: 8.5 }));
  body.push(cap(608, 164, '不落 HBM', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 202, 'B=16（两侧 memory-bound）· 条长比例 300px = 10 μs：bf16 33.6 MB → 10.0 μs；INT4 8.65 MB → 2.58 μs；计算 0.54 μs ≪ 2.58', { size: 9.5 }));
  body.push(bar(52, 210, 300, 13, '#c9c4b8', 0, 'bf16 10.0 μs', 360));
  body.push(bar(52, 227, 77, 13, 'var(--seal)', 0.3, 'INT4 2.58 μs → 加速 ≈ 3.88× 成立', 137, { color: 'var(--seal-deep)' }));
  body.push(cap(52, 268, 'B=128 > B_max≈76（式 2）：INT4 计算 4.34 μs > 带宽 2.58 → 翻转 compute-bound；bf16 仍 memory-bound 10.0 μs', { size: 9.5 }));
  body.push(bar(52, 276, 300, 13, '#c9c4b8', 0, 'bf16 10.0 μs', 360));
  body.push(bar(52, 293, 130, 13, '#cbb98d', 0.6, 'INT4 卡在计算 4.34 μs → 加速缩到 2.31×（字节还在省，瓶颈换了边）', 190));
  body.push(callout(36, 326, 648, 'bytes_weight = q/8 + bytes_scale/g = 0.515625（4.125 bit）· S_ideal = 16/4.125 ≈ 3.88；B_max = R·bytes_weight/2 ≈ 76'));
  body.push(cap(36, 368, 'Marlin 近理想加速保持到 16–32（此前 kernel 仅 1–2），64–128 仍显著，vLLM e2e 至多 2.8×；差距在工程：双流水线同时饱和才兑现', { size: 9.5 }));
  body.push(cap(36, 386, 'tiling 随 token 数自适应 → 非 batch-invariant（3.4）；权重须离线 reshuffle，直接喂原始 GPTQ 张量不工作', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 400, body, { label: 'W4A16 两条执行路径对比：朴素 dequant 物化 FP16 中间矩阵多一遍 HBM 流量，Marlin 在 mainloop 寄存器内还原直喂 tensor core；batch 超过 76 后瓶颈翻到算力侧加速缩水' }).svg();
}

/* ============================================================
 * 3.3 §4（block 0）— grouped GEMM 两种 layout
 * ============================================================ */
function groupedGemmLayouts() {
  const UID = 'i3h';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'MoE grouped GEMM 两种 layout（每卡 E/e=4 个本地 expert · M_blk=128）：padding 发生在 M 轴（token 维）', { size: 12, color: 'var(--ink-soft)' }));
  const M = [32, 17, 128, 5], pad = [96, 111, 0, 123];
  const segX = (i) => 52 + i * 152;
  const rowPx = 148 / 128;
  body.push(zone({ x: 36, y: 44, w: 648, h: 126, label: 'contiguous（训练 fwd / prefill：CPU 知道每个 M_j）—— token 按 expert 排序拼接，每段对齐 M_blk' }));
  M.forEach((m, i) => {
    const x = segX(i), vw = m * rowPx;
    body.push(bar(x, 86, vw, 26, 'var(--ink)', i * 0.25, null));
    if (pad[i] > 0) body.push(`<rect x="${x + vw + 1}" y="86" width="${pad[i] * rowPx - 1}" height="26" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
    body.push(cap(x + 74, 80, `expert ${i}`, { size: 9, anchor: 'middle' }));
    body.push(cap(x + 74, 128, `M=${m} + pad ${pad[i]}`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  [0, 128, 256, 384, 512].forEach((off, i) => {
    body.push(cap(52 + i * 152 - (i === 4 ? 4 : 0), 152, String(off), { mono: true, size: 8.5, anchor: i === 0 ? 'start' : i === 4 ? 'end' : 'middle' }));
  });
  body.push(cap(360, 166, 'offsets = [0,128,256,384,512] · 形状 [512, K] 随路由变 → 动态 shape', { size: 8.5, anchor: 'middle' }));
  body.push(zone({ x: 36, y: 186, w: 648, h: 124, label: 'masked（decode + CUDA Graph：CPU 不知道 M_j）—— 静态容量 buffer + GPU 侧 mask' }));
  M.forEach((m, i) => {
    const x = segX(i), vw = m * rowPx;
    body.push(`<rect x="${x}" y="226" width="148" height="26" rx="3" fill="var(--paper-raised)" stroke="#c6c0af" stroke-width="1.1"/>`);
    body.push(bar(x, 226, vw, 26, 'var(--seal)', 0.8 + i * 0.25, null));
    body.push(cap(x + 74, 220, '容量 C', { size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 74, 268, `有效 ${m}（mask）`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(52, 290, '形状 [4, C, K] 静态 · kernel 只算有效 block · buffer 形状不变 → 可被 CUDA Graph 捕获（典型输入 = DeepEP low-latency 输出）', { size: 9 }));
  body.push(callout(36, 326, 648, 'padding（式 3）：w = 330/512 = 64.5% = 1 − 45.5/128；V3 decode μ=32 → w=75% 精确；prefill μ=512 → ≈11.0% —— decode 小 M 是重灾区', { size: 9.5 }));
  body.push(cap(36, 368, 'masked 不消除块粒度浪费（不足一 tile 仍按整块算），消除的是 CPU 同步与动态 shape；选型：prefill contiguous · decode+CG masked', { size: 9.5 }));
  body.push(cap(36, 386, '容量代价（式 4）：4×1024×7168×1 = 29.4 MB/层/rank，是有效数据 0.92 MB 的 32× —— 绝对值小，块粒度计算浪费才是主成本', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 400, body, { label: 'grouped GEMM 两种布局：contiguous 按 expert 拼接每段补齐到 128 行、形状动态；masked 静态容量加 GPU 侧 mask 可图捕获；小 batch 下 padding 浪费高达 75%' }).svg();
}

/* ============================================================
 * 3.3 §5（afterHeading）— Mega MoE 融合重叠 × EP 拐点
 * ============================================================ */
function megaMoeEpKnee() {
  const UID = 'i3j';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'Fused MoE：Mega MoE 把通信重叠进计算 —— EP 扩张存在拐点 e* = A/F（V3 教学参数）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 648, h: 78, label: '未融合：五段独立 kernel 串行，通信时间全暴露 τ ≈ τ_comm + τ_gemm' }));
  const chain = [['warm', 52, 'EP dispatch'], ['cool', 180, 'grouped GEMM1'], ['neutral', 308, 'SwiGLU'], ['cool', 436, 'grouped GEMM2'], ['warm', 564, 'EP combine']];
  chain.forEach(([g, x, t], i) => {
    body.push(card(UID, g, x, 74, 108, 34, t, null, { tsize: 10.5 }));
    if (i < 4) {
      body.push(edge([x + 108, 91], [chain[i + 1][1], 91], { pulse: true, dur: 1, delay: i * 0.25, uid: UID, eid: `u${i}` }));
      body.push(arrowHead(chain[i + 1][1], 91, 1, 0));
    }
  });
  body.push(zone({ x: 36, y: 134, w: 648, h: 96, tone: 'seal', label: 'Mega MoE：单 mega-kernel（FP8×FP4 / FP8×FP8）' }));
  body.push(card(UID, 'bad', 52, 164, 380, 40, 'dispatch + linear1/2 + SwiGLU + combine 融进一个 kernel', 'τ ≈ max(τ_comm, τ_gemm) + ε —— 取 max，不再相加', { tsize: 11.5, ssize: 9 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="466" y="170" width="186" height="13" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="466" y="188" width="186" height="13" rx="3"/>`);
  body.push(cap(559, 164, '通信与计算同时跑（重叠）', { size: 8.5, anchor: 'middle' }));
  body.push(pathPulse('M 466 176 H 652', { dur: 1.8, delay: 0.8 }));
  body.push(cap(52, 216, 'scale-up 域内（NVLink）τ_comm 小到藏进计算；跨域 RDMA 延迟藏不住 —— 域内通用解，非跨域通用解（官方披露 doc L285）', { size: 8.5 }));
  const X = (e) => 90 + Math.log2(e / 8) * 140;
  const Y = (t) => 372 - t * 4.69;
  body.push(`<line class="dia-edge strong" x1="90" y1="372" x2="660" y2="372"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="372" x2="90" y2="244"/>`);
  body.push(arrowHead(660, 372, 1, 0));
  body.push(arrowHead(90, 244, 0, -1));
  body.push(cap(84, 250, 'τ (ms)', { mono: true, size: 8.5, anchor: 'end' }));
  [8, 16, 32, 64, 128].forEach((e) => {
    body.push(`<line class="dia-edge" x1="${X(e)}" y1="367" x2="${X(e)}" y2="377"/>`);
    body.push(cap(X(e), 390, String(e), { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(cap(370, 406, 'EP 度 e（#DP = #EP 耦合扩张）', { size: 9, anchor: 'middle' }));
  const ae = [[8, 24.4], [16, 12.2], [32, 6.1], [64, 3.05], [128, 1.52]];
  body.push(`<path class="dia-edge dash" d="M ${ae.map(([e, t]) => `${X(e)} ${Y(t)}`).join(' L ')}"/>`);
  body.push(cap(150, Y(16.5), 'A/e（带宽项）', { size: 8.5 }));
  body.push(`<line x1="90" y1="${Y(6.1)}" x2="650" y2="${Y(6.1)}" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(656, Y(6.1) + 3, 'F = 6.1', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  const tau = [[8, 24.5], [16, 12.5], [32, 6.72], [64, 7.36], [128, 8.64]];
  const td = `M ${tau.map(([e, t]) => `${X(e)} ${Y(t)}`).join(' L ')}`;
  body.push(`<path class="dia-edge strong" d="${td}"/>`);
  body.push(pathPulse(td, { dur: 2.6, delay: 0.4 }));
  tau.forEach(([e, t], i) => {
    const knee = e === 32;
    body.push(`<circle cx="${X(e)}" cy="${Y(t)}" r="${knee ? 5 : 3.5}" fill="${knee ? 'var(--seal)' : 'var(--ink)'}"/>`);
    body.push(cap(X(e) + (i === 0 ? 8 : 0), Y(t) - 9, t.toFixed(2).replace(/0$/, ''), { mono: true, size: 8.5, anchor: i === 0 ? 'start' : 'middle', color: knee ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(cap(X(32), Y(6.72) + 20, 'e* = A/F = 32（最小值）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(480, 258, 'τ(e) = max(A/e, F) + g(e)', { mono: true, size: 9, anchor: 'middle' }));
  body.push(callout(36, 424, 648, 'A = 195.2 ms（654 GB fp8 ÷ 3.35 TB/s）· F = 6.1 ms · g(e) = 0.02(e−1) ms（教学参数）；e ≥ e* 后带宽项不再贡献下降'));
  body.push(cap(36, 466, '官方披露：EP > 32 带宽不再是瓶颈、通信/同步开销主导（doc L295）；Mega MoE 把 g(e) 重叠进计算外推拐点 —— 但 g(e) 自身增长终会主导', { size: 9.5 }));
  return scene(720, 480, body, { label: 'Mega MoE 把 dispatch 到 combine 五段融进单 kernel 使通信与计算重叠；EP 步时曲线在 e 等于 32 处取最小值，再扩张通信开销主导步时回升' }).svg();
}

/* ============================================================
 * 3.3 §3（afterHeading）— W8A8/FP8 两个 regime 各 2×
 * ============================================================ */
function fp8TwoRegime() {
  const UID = 'i3t';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'W8A8/FP8：字节减半 + 峰值翻倍 —— 小 batch 省带宽、大 batch 省算力，两个 regime 各 2×', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 56, 'B=16（memory-bound）· 条长比例 300px = 10 μs', { size: 9.5 }));
  body.push(bar(52, 64, 300, 15, '#c9c4b8', 0, 'bf16 33.6 MB · 10.0 μs', 360));
  body.push(bar(52, 85, 150, 15, 'var(--seal)', 0.25, 'FP8 16.8 MB · 5.01 μs（字节减半）', 210, { color: 'var(--seal-deep)' }));
  body.push(cap(52, 122, 'B=512（compute-bound）· 同一比例尺 300px = 10 μs', { size: 9.5 }));
  body.push(bar(52, 130, 522, 15, '#c9c4b8', 0, 'bf16 17.4 μs', 313, { anchor: 'middle', color: 'var(--ink)', size: 9 }));
  body.push(bar(52, 151, 260, 15, 'var(--seal)', 0.5, 'FP8 8.68 μs', 182, { anchor: 'middle', color: 'var(--paper-raised)', size: 9 }));
  body.push(cap(320, 162, '峰值 989.5→1979 TFLOPS 翻倍', { size: 9, color: 'var(--seal-deep)' }));
  body.push(card(UID, 'cool', 520, 48, 164, 56, '临界 batch 不变', 'B_max ≈ 295（对消）', { tsize: 12, ssize: 9 }));
  body.push(cap(520, 120, '峰值翻倍、字节减半，两效应对消', { size: 8.5 }));
  body.push(callout(36, 186, 648, 'FP8 的价值不是「更早进 compute-bound」，而是同 batch 下两个 regime 都快 2×；scale 开销 0.024% 可略，买的是精度'));
  body.push(cap(36, 228, 'DeepGEMM 细粒度 scaling：SM90 要求 FP32 SF（软件 rescale）；SM100 要求 packed UE8M0（4 个/int，纯指数、乘 scale = 指数加法）', { size: 9.5 }));
  body.push(cap(36, 246, 'V4.1 expert 换 MXFP4：0.53125 字节/元素、对 bf16 3.76×；B200 FP4 峰值 9000 = BF16 2250 的 4× → SM100 上复制成 4× 量级', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 260, body, { label: 'FP8 在 B=16 带宽侧 10.0 降到 5.01 微秒、B=512 算力侧 17.4 降到 8.68 微秒各两倍，临界 batch 约 295 跨精度对消不变' }).svg();
}

/* ============================================================
 * 3.3 §6（afterHeading）— DeepEP：消息尺寸决定带宽还是延迟主导
 * ============================================================ */
function deepepLatency() {
  const UID = 'i3u';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'DeepEP：decode 消息小到 KB 级 → 延迟主导 → low-latency 纯 RDMA 绕过两阶段转发', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'warm', 36, 48, 300, 62, 'normal（high-throughput）', 'NVLink + RDMA 两阶段聚合转发', { tsize: 12.5, ssize: 9 }));
  body.push(cap(186, 126, '训练 / prefill：大消息带宽主导，两阶段把两段带宽都用满', { size: 9, anchor: 'middle' }));
  body.push(card(UID, 'cool', 380, 48, 304, 62, 'low-latency（decode）', '纯 RDMA 点对点 · hook 后台接收不占 SM', { tsize: 12.5, ssize: 9 }));
  body.push(cap(532, 126, 'decode：小消息延迟主导，两阶段多一跳延迟兑现不出带宽优势', { size: 9, anchor: 'middle' }));
  body.push(cap(52, 160, '带宽时间：V3 每卡经 NVLink 900 GB/s ／ V4.1 逐 peer 经 IB 50 GB/s · 条长比例 300px = 1.1 μs', { size: 9 }));
  body.push(bar(52, 168, 278, 15, '#cbb98d', 0, 'V3 每卡 0.92 MB/层 → 1.02 μs（带宽主导）', 338));
  body.push(bar(52, 189, 167, 15, 'var(--seal)', 0.3, 'V4.1 逐 peer 30.7 KB → 0.61 μs ≈ RDMA 单跳延迟', 227, { color: 'var(--seal-deep)' }));
  body.push(callout(36, 224, 648, '量化省带宽不省延迟：FP8 dispatch 字节减半、延迟项不动；V2.5 统一 EPBuffer，do_cpu_sync 分训练/prefill（True）vs decode（False）'));
  body.push(cap(36, 266, 'EP dispatch/combine 占 SM（V2.5 Notes：zero-SM RDMA EP 不支持）；对照 2.4 GDR swap-in 零 SM —— 两者版本与范围不同，勿混读', { size: 9.5 }));
  return scene(720, 280, body, { label: 'DeepEP normal 两阶段服务大消息、low-latency 纯 RDMA 服务 decode 小消息；V3 每卡 0.92MB 经 NVLink 900GB/s 带宽时间 1.02 微秒，V4.1 逐 peer 30.7KB 经 IB 50GB/s 为 0.61 微秒与 RDMA 单跳延迟同量级故延迟主导' }).svg();
}

/* ============================================================
 * 3.3 §7（afterHeading）— sampling logits 遍数 × fused penalties
 * ============================================================ */
function samplingPasses() {
  const UID = 'i3v';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'sampling：logits [B,V] 每遍 33.1 MB —— processor 链读几遍，融合就省几遍', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 56, 'B=64 · V=129280 · FP32 · 单遍 9.88 μs（3.35 TB/s）· 5 遍为教学假设 · 条长比例 480px = 50 μs', { size: 9.5 }));
  body.push(bar(52, 64, 474, 16, '#c9c4b8', 0, '5 个 processor 各一遍 = 49.4 μs', 534));
  body.push(bar(52, 88, 95, 16, 'var(--seal)', 0.3, 'fused penalties 单遍 = 9.88 μs（省 39.5 μs/step）', 155, { color: 'var(--seal-deep)' }));
  body.push(card(UID, 'cool', 36, 124, 300, 56, '消费链（1.4）', 'penalty → top-k/top-p/min-p → softmax → 采样', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'ok', 380, 124, 304, 56, 'DeepSelect TopK', '2–20× torch.topk · 度量 = 有效内存带宽', { tsize: 12, ssize: 9 }));
  body.push(callout(36, 200, 648, '采样 IO 与上下文长 T 无关：长 T 下占步时比例小、短 T 下占比升 —— 融合 kernel 的价值随 T 减小而上升'));
  body.push(cap(36, 242, '工程开关：sorted=False（不排序）、return_value=False（不输出值、约快 10%）；argmax 单遍归约、greedy 最便宜', { size: 9.5 }));
  return scene(720, 256, body, { label: 'sampling logits 五遍 49.4 微秒对融合 penalties 单遍 9.88 微秒省 39.5；采样 IO 与上下文长无关故短上下文融合价值更高' }).svg();
}

/* ============================================================
 * 3.3 §8（afterHeading）— 算子选型：精度 × 硬件 × batch 形态
 * ============================================================ */
function decisionFlow() {
  const UID = 'i3w';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, '算子选型落在三个变量：精度 × 硬件 × batch 形态 → 路线', { size: 12, color: 'var(--ink-soft)' }));
  const lanes = [
    ['warm', 'W4A16 INT4', 'Ampere/Ada · batch 16–32', 'Marlin（dequant 融 mainloop）'],
    ['cool', 'W8A8 FP8', 'SM90/SM100 · prefill/大 batch', 'DeepGEMM fp8_gemm_nt'],
    ['bad', 'FP4 expert', 'SM100 · MoE', 'DeepGEMM FP8×FP4 / Mega MoE'],
    ['neutral', 'MoE 训练/prefill', 'M_j 大 · CPU 同步可接受', 'contiguous grouped GEMM'],
    ['neutral', 'MoE decode+CG', 'M_j 小且动态', 'masked + DeepEP do_cpu_sync=False'],
    ['ok', '采样 top-k', 'CUDA/Ascend · fp32', 'DeepSelect + fused penalties'],
  ];
  lanes.forEach(([g, prec, cond, route], i) => {
    const y = 48 + i * 44;
    body.push(card(UID, g, 36, y, 150, 36, prec, null, { tsize: 11 }));
    body.push(cap(200, y + 12, cond, { size: 9 }));
    body.push(edge([186, y + 18], [430, y + 18], { pulse: true, dur: 1.2, delay: i * 0.15, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(430, y + 18, 1, 0));
    body.push(card(UID, 'cool', 430, y, 254, 36, route, null, { tsize: 10.5 }));
  });
  body.push(callout(36, 320, 648, 'scale-up 域内 MoE 任意 EP/batch → Mega MoE（通信重叠）；EP 跨域 decode 小消息 → DeepEP low-latency 语义'));
  return scene(720, 360, body, { label: '算子选型六条路线：W4A16 走 Marlin、W8A8 走 DeepGEMM、FP4 expert 走 Mega MoE、MoE 训练 contiguous、decode masked、采样 DeepSelect' }).svg();
}

/* ============================================================
 * 3.4 §3（block 0）— eager vs CUDA Graph vs piecewise
 * ============================================================ */
function cudaGraphPiecewise() {
  const UID = 'i3k';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'eager vs CUDA Graph（decode 一步 n_ker ≈ 330 × t_launch 5 μs = 1.65 ms —— B=1 步时的 34.3%）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 44, w: 648, h: 92, label: 'eager：CPU 逐个提交，GPU 间隙 = CPU 提交开销' }));
  body.push(cap(52, 82, 'CPU', { mono: true, size: 9 }));
  for (let i = 0; i < 6; i++) {
    body.push(`<rect x="${92 + i * 62}" y="70" width="52" height="16" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/>`);
    body.push(cap(118 + i * 62, 82, 'launch', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  }
  body.push(cap(478, 82, '⋯ ×330', { mono: true, size: 9 }));
  body.push(cap(52, 112, 'GPU', { mono: true, size: 9 }));
  for (let i = 0; i < 6; i++) {
    body.push(`<rect x="${100 + i * 62}" y="100" width="40" height="16" rx="3" fill="var(--paper-raised)" stroke="#c6c0af" stroke-width="0.9"/>`);
    body.push(cap(120 + i * 62, 112, `k${i + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(478, 112, '⋯（间隙 = 提交）', { size: 8.5 }));
  body.push(cap(540, 126, '步时 = τ_GPU + 330×t_launch', { mono: true, size: 8.5 }));
  body.push(zone({ x: 36, y: 148, w: 648, h: 84, label: 'CUDA Graph：DAG 一次录制（capture），整体重放（replay）' }));
  body.push(cap(52, 186, 'CPU', { mono: true, size: 9 }));
  body.push(`<rect x="92" y="174" width="150" height="16" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/>`);
  body.push(cap(167, 186, 'replay（一次提交）', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 216, 'GPU', { mono: true, size: 9 }));
  for (let i = 0; i < 8; i++) {
    body.push(`<rect x="${92 + i * 46}" y="204" width="44" height="16" rx="3" fill="var(--paper-raised)" stroke="#c6c0af" stroke-width="0.9"/>`);
    body.push(cap(114 + i * 46, 216, i < 3 ? `k${i + 1}` : i === 7 ? 'k330' : '⋯', { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(pathPulse('M 92 212 H 460', { dur: 1.8, delay: 0.3 }));
  body.push(cap(478, 216, '录好的 DAG 连续执行', { size: 8.5 }));
  body.push(cap(540, 226, '省 ≈ 329×5 μs = 1.645 ms/step', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 36, y: 244, w: 648, h: 104, tone: 'seal', label: 'piecewise：在 attention 算子处切分（动态 shape 排除在图外）—— 逐层重复' }));
  body.push(card(UID, 'cool', 52, 276, 180, 44, 'norm+qkv+cast 子图', 'replay（静态 shape）', { tsize: 11, ssize: 8.5 }));
  body.push(card(UID, 'bad', 268, 276, 180, 44, 'attention（eager）', '读当前 T / block table', { tsize: 11, ssize: 8.5 }));
  body.push(card(UID, 'cool', 484, 276, 180, 44, 'o+FFN+norm 子图', 'replay（静态 shape）', { tsize: 11, ssize: 8.5 }));
  [[232, 268], [448, 484]].forEach(([a, b], i) => {
    body.push(edge([a, 298], [b, 298], { pulse: true, dur: 1.2, delay: 0.8 + i * 0.4, uid: UID, eid: `p${i}` }));
    body.push(arrowHead(b, 298, 1, 0));
  });
  body.push(cap(358, 336, '切分点 = splitting_ops（vLLM 默认 attention 算子列表）；grid 依赖序列长的 kernel 捕进图会按旧参数执行', { size: 8.5, anchor: 'middle' }));
  body.push(callout(36, 364, 648, '静态三要求：指针固定 · shape/grid 固定 · kernel 序列固定；内容动态合法：replay 读 buffer 当前内容，新数据写进同一 buffer 即可'));
  body.push(cap(36, 406, 'vLLM CUDAGraphMode 默认 FULL_AND_PIECEWISE：decode 批 full graph · prefill/混合批 piecewise；batch 向上 pad 到最小可用捕获 size', { size: 9.5 }));
  body.push(cap(36, 424, '坑：replay 读的是捕获时的指针 —— 新输入必须 copy 进捕获 buffer（cudagraph_copy_inputs），否则输出不随输入变', { size: 9.5, color: 'var(--seal-deep)' }));
  return scene(720, 438, body, { label: 'eager 每 kernel 一次 CPU 提交留间隙，CUDA Graph 一次重放整张 DAG；piecewise 在 attention 处切分，静态段 replay 动态 attention eager 执行' }).svg();
}

/* ============================================================
 * 3.4 §7（block 1）— NanoFlow 设备内 nano-batch 流水
 * ============================================================ */
function nanoflowPipeline() {
  const UID = 'i3l';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'NanoFlow 设备内 nano-batch 流水（3 nano-batch × 3 类执行单元；τ_c=6 / τ_m=4 / τ_n=2 ms 教学参数）', { size: 12, color: 'var(--ink-soft)' }));
  const lanes = ['compute 单元', 'memory 单元', 'network 单元'];
  body.push(zone({ x: 36, y: 44, w: 648, h: 106, label: '串行（eager 整批）：三类资源轮流忙、互相闲 —— 一批 12 ms' }));
  lanes.forEach((l, i) => body.push(cap(52, 82 + i * 26, l, { size: 9 })));
  // 与流水区同一时间比例尺 22px = 1 ms：串行一批 12 ms = 264px
  body.push(bar(140, 70, 132, 17, 'var(--ink)', 0, 'GEMM 6 ms', 206, { mono: false, size: 8.5, color: 'var(--paper-raised)', anchor: 'middle' }));
  body.push(`<rect x="272" y="70" width="132" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(bar(272, 96, 88, 17, '#cbb98d', 0.3, 'attn 4 ms', 316, { mono: false, size: 8.5, anchor: 'middle' }));
  body.push(`<rect x="140" y="96" width="132" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(`<rect x="360" y="96" width="44" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(bar(360, 122, 44, 17, 'var(--seal)', 0.6, 'comm 2 ms', 412, { mono: false, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(`<rect x="140" y="122" width="220" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(cap(420, 82, '时间比例尺 22px = 1 ms（两区同尺）', { size: 8.5 }));
  body.push(cap(420, 110, '首批输出在 t=12 ms（C1 完成）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 36, y: 162, w: 648, h: 118, label: 'nano-batch 流水：G/A/C = 各 nano-batch 的 GEMM / attention / comm 段（按时间比例）' }));
  lanes.forEach((l, i) => body.push(cap(52, 200 + i * 26, l, { size: 9 })));
  const T = (t) => 140 + t * 22;
  [[0, 'G1'], [6, 'G2'], [12, 'G3']].forEach(([t, lab], i) => {
    body.push(bar(T(t), 188, 132, 17, 'var(--ink)', i * 0.3, lab, T(t) + 66, { size: 9, color: 'var(--paper-raised)', anchor: 'middle' }));
  });
  body.push(`<rect x="${T(18)}" y="188" width="88" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  [[6, 'A1'], [12, 'A2'], [18, 'A3']].forEach(([t, lab], i) => {
    body.push(bar(T(t), 214, 88, 17, '#cbb98d', 0.3 + i * 0.3, lab, T(t) + 44, { size: 9, anchor: 'middle' }));
  });
  body.push(`<rect x="140" y="214" width="132" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(`<rect x="${T(22)}" y="214" width="44" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  [[10, 'C1'], [16, 'C2'], [22, 'C3']].forEach(([t, lab], i) => {
    body.push(bar(T(t), 240, 44, 17, 'var(--seal)', 0.6 + i * 0.3, lab, T(t) + 22, { size: 8.5, color: 'var(--paper-raised)', anchor: 'middle' }));
  });
  body.push(`<rect x="140" y="240" width="220" height="17" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(pathPulse(`M ${T(0)} 196 H ${T(18)}`, { dur: 2.4, delay: 0.5 }));
  body.push(cap(T(6), 272, '填充 12 ms', { size: 8, anchor: 'middle' }));
  body.push(cap(330, 272, '稳态每 6 ms 出一批 · 3 批 24 ms（串行 36 ms）', { size: 8.5 }));
  body.push(cap(T(21), 272, '排空 6 ms', { size: 8, anchor: 'middle' }));
  body.push(callout(36, 296, 648, 'F_max = (τ_c+τ_m+τ_n)/max ≤ 3（式 4）：本例 12/6 = 2×；资源越不均衡上界越低；干扰折扣使实测 1.91×、达 optimal 50–72%'));
  body.push(cap(36, 338, 'nano-batch 流水也是异步调度的算子层基础：SGLang overlap scheduler（6.2）与 DeepInfer 异步调度承此路线（doc L334）', { size: 9.5 }));
  return scene(720, 352, body, { label: 'NanoFlow 流水：串行时三类执行单元轮流忙共 12 毫秒，切成三个 nano-batch 后阶梯重叠，稳态每 6 毫秒产出一批，理想加速上界为三段和除以最长段' }).svg();
}

/* ============================================================
 * 3.4 §2（afterHeading）— 融合 IO：decode launch 主导 / prefill IO 主导
 * ============================================================ */
function fusionIO() {
  const UID = 'i3x';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'pointwise 链融合：HBM 流量 2nS → 2S（省 2(n−1)S）；但 decode 小 tensor 上 launch 项才是大头', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'neutral', 36, 48, 300, 56, '未融合：n 个算子各读 S 写 S', 'IO = 2nS（中间结果落 HBM）', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'ok', 380, 48, 304, 56, '融合：中间留片上', 'IO = 2S（只首读尾写）', { tsize: 12, ssize: 9 }));
  body.push(edge([336, 76], [380, 76], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'f' }));
  body.push(arrowHead(380, 76, 1, 0));
  body.push(cap(52, 130, 'decode B=64（RMSNorm+quant，64 处）· 条长比例 480px = 320 μs', { size: 9.5 }));
  body.push(bar(52, 140, 30, 15, '#cbb98d', 0, 'IO 项 20 μs（0.13%）', 90));
  body.push(bar(52, 172, 480, 15, 'var(--seal)', 0.3, 'launch 项 320 μs（2.1%）= IO 的 16 倍', 0, { above: true, color: 'var(--seal-deep)' }));
  body.push(cap(52, 206, 'prefill T=4096（同 64 处）· IO 项主导 · 条长比例 480px = 1.28 ms', { size: 9.5 }));
  body.push(bar(52, 224, 480, 15, '#cbb98d', 0.5, 'IO 项 1.28 ms（占 66.5 ms 的 1.9%）', 0, { above: true }));
  body.push(callout(36, 252, 648, '融合不是无条件免费：中间结果有 fan-out（被两个下游消费）时，融进一支会迫使另一支重算或重新物化；L2 命中也使实际节省缩水'));
  body.push(cap(36, 294, '判断融合值不值：先问 tensor 多大、链多长 —— decode 小 tensor launch 主导，prefill 大 tensor IO 主导', { size: 9.5 }));
  return scene(720, 308, body, { label: '融合把 pointwise 链 HBM 流量从 2nS 降到 2S；decode 小 tensor 上 launch 项 320 微秒是 IO 项 20 微秒的 16 倍，prefill 大 tensor 上 IO 项 1.28 毫秒主导' }).svg();
}

/* ============================================================
 * 3.4 §4（afterHeading）— torch.compile：Dynamo/Inductor × graph break
 * ============================================================ */
function torchCompileBreak() {
  const UID = 'i3y';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'torch.compile：Dynamo 捕获 FX graph + guards，Inductor lowering 成融合 Triton kernel', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'cool', 36, 48, 150, 52, 'Python 字节码', 'Dynamo 前端', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'warm', 226, 48, 150, 52, 'FX graph + guards', 'shape/dtype/常量假设', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'ok', 416, 48, 150, 52, 'Inductor 后端', 'lowering → 融合 Triton', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'neutral', 606, 48, 78, 52, 'kernel', '数减半', { tsize: 11, ssize: 8.5 }));
  [[186, 226], [376, 416], [566, 606]].forEach(([a, b], i) => {
    body.push(edge([a, 74], [b, 74], { pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b, 74, 1, 0));
  });
  body.push(zone({ x: 36, y: 124, w: 648, h: 84, tone: 'seal', label: 'graph break：数据依赖控制流 / 不支持 op → 图切断、断点段回退 eager' }));
  body.push(card(UID, 'ok', 60, 156, 180, 40, 'y = x*2+1（pointwise）', '可进图、可融合', { tsize: 10.5, ssize: 8.5 }));
  body.push(card(UID, 'bad', 280, 156, 180, 40, 'if y.sum() > 0', '运行时才知 → break', { tsize: 10.5, ssize: 8.5 }));
  body.push(card(UID, 'ok', 500, 156, 160, 40, '两侧各自成图', '分支判断 eager', { tsize: 10.5, ssize: 8.5 }));
  body.push(edge([240, 176], [280, 176], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'b1' }));
  body.push(edge([460, 176], [500, 176], { pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'b2' }));
  body.push(callout(36, 224, 648, '编译与图捕获正交：compile 减 kernel 数（融合）+ 特化 shape，graph 减每次 launch 成本；合并把 330 压到约 150 再 replay，1.65 ms 趋零'));
  body.push(cap(36, 266, 'guard 失效（batch 越过假设区间）触发 recompile，成本计入启动与抖动；VLLM_COMPILE 加 caching/piecewise/shape 特化/custom passes', { size: 9.5 }));
  return scene(720, 280, body, { label: 'torch.compile 由 Dynamo 捕获 FX graph 加 guards、Inductor 融合成 Triton；数据依赖 if 造成 graph break 断点回退 eager；编译与图捕获正交' }).svg();
}

/* ============================================================
 * 3.4 §5（afterHeading）— TileLang：调度空间与数据流解耦
 * ============================================================ */
function tilelangDecouple() {
  const UID = 'i3z';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'TileLang：用户写数据流，编译器负责调度 —— 调度空间与数据流解耦的声明式 DSL', { size: 12, color: 'var(--ink-soft)' }));
  body.push(card(UID, 'warm', 36, 48, 300, 76, '数据流（用户写）', 'tile 在 DRAM ↔ SRAM 搬运', { tsize: 12.5, ssize: 9.5 }));
  body.push(cap(186, 116, 'tile 上执行一串计算', { size: 9, anchor: 'middle' }));
  body.push(card(UID, 'cool', 380, 48, 304, 76, '调度空间（编译器定）', 'thread binding · layout', { tsize: 12.5, ssize: 9.5 }));
  body.push(cap(532, 116, 'tensorize · pipeline', { size: 9, anchor: 'middle' }));
  body.push(edge([336, 86], [380, 86], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'd' }));
  body.push(arrowHead(380, 86, 1, 0));
  body.push(cap(358, 76, '解耦', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 146, 'TileKernels 实证：数十个 TileLang 算子（MoE routing/cast/dequant、fused SwiGLU+quant、Engram gating、mHC、RoPE）', { size: 9.5 }));
  body.push(cap(36, 162, '多数接近硬件算力或带宽极限，已用于内部训练与推理', { size: 9.5 }));
  body.push(callout(36, 176, 648, '手写 Marlin 八项技术每个 kernel 一遍代价太高；声明式路线让编译器复用调度优化，多硬件后端（NVIDIA + Ascend）运行时自动选择'));
  body.push(cap(36, 218, 'DeepInfer custom ops（tilelang_ops/）与 FlashMLA fused kernel 亦基于 TileLang；tile→thread/warp 映射与指令选择归 gpu 4.3 / 5.4', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 232, body, { label: 'TileLang 把用户写的数据流（tile 搬运与计算）与编译器定的调度空间（thread binding layout tensorize pipeline）解耦，TileKernels 数十算子接近硬件极限' }).svg();
}

/* ============================================================
 * 3.4 §6（afterHeading）— batch-invariant：固定 split-K 的占用率代价
 * ============================================================ */
function batchInvariantCost() {
  const UID = 'i3A';
  const body = [gradDefs(UID, PAL)];
  body.push(cap(36, 26, 'batch-invariant：固定 reduction 顺序换 bitwise 可复现 —— 代价是小 batch 放弃最优并行度', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 56, 'GEMV [1,K]×[K,4096] · 132 SM · 占用率条（0–100% → 480px）', { size: 9.5 }));
  body.push(bar(52, 64, 115, 16, 'var(--seal)', 0, '固定分区：32 block / 132 SM = 24%', 175, { color: 'var(--seal-deep)' }));
  body.push(bar(52, 96, 466, 16, '#a9bfa9', 0.3, 'split-K×4：128 block ≈ 97%（但份数随 batch 自适应 = 漂移源）', 0, { above: true }));
  body.push(cap(36, 126, 'batch-invariant 必须对所有 batch 用同一保守分区 → 小 batch 吞吐下降；确定性与自适应分区不可兼得', { size: 10 }));
  body.push(cap(52, 156, '博客实测 Qwen-3-8B 单 GPU · 条长比例 480px = 60 s', { size: 9.5 }));
  body.push(bar(52, 164, 208, 15, '#a9bfa9', 0.5, 'vLLM 默认 26 s', 268));
  body.push(bar(52, 185, 440, 15, 'var(--seal)', 0.7, '未优化确定性版 55 s（2.1×）', 500, { color: 'var(--seal-deep)' }));
  body.push(bar(52, 206, 336, 15, '#cbb98d', 0.9, '改进 attention kernel 后 42 s（1.6×）', 396));
  body.push(callout(36, 240, 648, '三类含 reduction 算子固定顺序：RMSNorm 单 block 一行 · matmul 固定 tile+split-K 禁 atomicAdd · attention 固定 KV split'));
  body.push(cap(36, 282, '用途：调试/评测/可复现生产/true on-policy RL（采样器与训练器 bitwise 一致 → KL=0）；纯吞吐场景关 —— 1.3 SLO 操作点选择', { size: 9.5 }));
  return scene(720, 296, body, { label: 'batch-invariant 固定分区使 GEMV 占用率仅 24% 对比自适应 split-K 97%；博客实测确定性版 55 秒对默认 26 秒膨胀 2.1 倍，改进后 42 秒' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', replacesBlock: 0, title: 'split-KV：KV 切段并行 × (O, LSE) 状态归约', svg: splitKvFlow },
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', replacesBlock: 1, title: 'cascade 两级：前缀读一遍 × 后缀各读各的 × ⊕ 合并', svg: cascadeTwoLevel },
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', replacesBlock: 2, title: 'DSA 选择链：indexer 全量打分 → 两级 TopK → 稀疏 gather', svg: dsaSelectChain },
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', afterHeading: /^## 3\. /, title: 'FA 三代：改并行与流水不改数学 × 利用率区间', svg: faGenerations },
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', afterHeading: /^## 5\. /, title: 'FlashMLA：寄存器预算放不下 ping-pong → 输出竖切 seesaw', svg: flashmlaSeesaw },
  { dim: 'inference', slug: '03-inference-operators/01-decode-attention-kernels', afterHeading: /^## 6\. /, title: '(O, LSE) 标准状态 × 三个合并消费方', svg: lseStateInterface },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', replacesBlock: 0, title: '三族量化算法：同一重建目标 × 三种改映射', svg: quantThreeFamilies },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', afterHeading: /^## 2\. /, title: '量化格点与格式字节：Δ 映射 × 粒度四档 × scale 摊薄', svg: quantLatticeBytes },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', replacesBlock: 1, title: 'GPTQ 误差补偿：逆 Hessian 分摊 × MSE −43.7% × B=128 块更新', svg: gptqCompensation },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', replacesBlock: 2, title: 'SmoothQuant 迁移：α=0.5 难度均分 × 有效级数 10×', svg: smoothquantMigration },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', afterHeading: /^## 4\. /, title: 'AWQ 缩放等价 × s=2 甜区（误差比 1/s）', svg: awqScaling },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', afterHeading: /^## 6\. /, title: 'LLM.int8()：outlier 维 fp16 分解 × 整行 int8 对照', svg: llmInt8Decomp },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', afterHeading: /^## 7\. /, title: 'FP8/FP4 部署：V3 blockwise → V4.1 MXFP4 expert 字节计算', svg: fp8fp4Deploy },
  { dim: 'inference', slug: '03-inference-operators/02-weight-quantization', afterHeading: /^## 8\. /, title: '质量锚是条件论断：OPT-66B 位宽悬崖', svg: qualityCliff },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 2\. /, title: 'W4A16：dequant 融 mainloop × batch 越界瓶颈换边', svg: w4a16Mainloop },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', replacesBlock: 0, title: 'grouped GEMM 两 layout：contiguous 动态拼接 vs masked 静态容量', svg: groupedGemmLayouts },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 5\. /, title: 'Mega MoE 通信重叠 × EP 拐点 τ(e) = max(A/e, F) + g(e)', svg: megaMoeEpKnee },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 3\. /, title: 'W8A8/FP8：两个 regime 各 2× × 临界 batch 对消', svg: fp8TwoRegime },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 6\. /, title: 'DeepEP：消息尺寸决定带宽还是延迟主导', svg: deepepLatency },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 7\. /, title: 'sampling logits 遍数 × fused penalties 省 39.5 μs', svg: samplingPasses },
  { dim: 'inference', slug: '03-inference-operators/03-quantized-gemm-and-moe-kernels', afterHeading: /^## 8\. /, title: '算子选型：精度 × 硬件 × batch 形态 → 路线', svg: decisionFlow },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', replacesBlock: 0, title: 'eager vs CUDA Graph vs piecewise：launch 开销与动态 shape 切分', svg: cudaGraphPiecewise },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', replacesBlock: 1, title: 'NanoFlow nano-batch 流水：Σ/max ≤ 3 的设备内重叠', svg: nanoflowPipeline },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', afterHeading: /^## 2\. /, title: '融合 IO：2nS→2S × decode launch 主导 / prefill IO 主导', svg: fusionIO },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', afterHeading: /^## 4\. /, title: 'torch.compile：Dynamo/Inductor × graph break', svg: torchCompileBreak },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', afterHeading: /^## 5\. /, title: 'TileLang：调度空间与数据流解耦', svg: tilelangDecouple },
  { dim: 'inference', slug: '03-inference-operators/04-fusion-and-graph-capture', afterHeading: /^## 6\. /, title: 'batch-invariant：固定 split-K 的占用率代价', svg: batchInvariantCost },
];