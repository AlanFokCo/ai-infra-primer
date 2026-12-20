// inference Part 4（04-scheduling-and-batching）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+左名右值+缓动脉冲+朱砂 callout）。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id；pulse delay < 3.5s；sig-cell/sig-bar --i ≤ 2.6。
// 块序号 = 该章第 N 个无语言围栏（0 计）；带语言伪代码围栏不画（管线自动算法面板）。
// R2：12 张既有图升级 + 13 张无图主要节补图（4.1 §2；4.2 §4/§5；4.3 §3/§6；4.4 §2/§3/§4/§6；4.5 §2/§3/§4/§6）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';
import { computeContinuousMini, continuousMiniStates } from './learning/continuous-batching.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性（类选择器 > 表现属性）——
// 显式传 color 时补 inline style 提权，保证朱砂强调 / 深底白字真正生效（不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 底部朱砂 callout（设计化，取代密集 monospace dump）；传数组则双行 h40
const sealCallout = (y, text, { h = 26, size = 10 } = {}) => {
  const lines = Array.isArray(text) ? text : [text];
  const hh = lines.length > 1 ? 40 : h;
  return `<rect x="36" y="${y}" width="648" height="${hh}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
    lines.map((t, i) => cap(48, y + 16 + i * 16, t, { size, color: 'var(--seal-deep)' })).join('');
};

// 左名/右值双栏渐变卡（扫读）
const dualCard = (UID, g, x, y, w, h, stroke, name, sub, right, rsub, hot = false) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`;
  if (sub) s += `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9">${sub}</text>`;
  if (right) s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${right}</text>`;
  if (rsub) s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${rsub}</text>`;
  return s;
};

// iteration 格（mini 时间线用）：useful=有用计算(ink) idle=空转(虚线) done=完成离开(norm)
// join=补位(seal) future=未揭示(淡虚线)。学习图构建期双布局预渲染、不做签名动画（无 sig-cell/SMIL）。
const iterCell = (x, y, kind, { w = 48, h = 18 } = {}) => {
  if (kind === 'useful') return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="var(--ink)"/>`;
  if (kind === 'join') return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="var(--seal)"/>`;
  if (kind === 'done') return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="var(--fig-norm-fill)" stroke="var(--fig-norm-stroke)" stroke-width="1"/>`;
  // occupied-idle: muted fill + diagonal hatch (secondary, non-color cue) so a finished
  // slot cannot be mistaken for the empty future outline.
  if (kind === 'idle') {
    const hatch = `M${x + 5} ${y + h - 4} L${x + w - 5} ${y + 4} M${x + Math.round(w * 0.45)} ${y + h - 4} L${x + w - 5} ${y + 4}`;
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="var(--fig-data-fill-strong)" stroke="var(--rule)" stroke-dasharray="3 3"/>` +
      `<path d="${hatch}" fill="none" stroke="var(--ink-faint)" stroke-width="1" opacity="0.7"/>`;
  }
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="none" stroke="var(--rule-soft)" stroke-dasharray="2 3" opacity="0.32"/>`;
};

/* ============================================================
 * 4.1 §1（block 0）— static vs continuous mini 时间线（Orca Fig.1 结构：R1–R4 + R5@iter3）
 * W-F1：mini-only 交互学习图。共享 compute 在 learning/continuous-batching.mjs；
 * 聚合（960/4096≈23.4%）/增益/padding 事实保留在章 §1 的静态 Markdown 例，不在本图。
 * 构建期把 iter-0…iter-8 × desktop/mobile 全部预渲染，客户端只切换序列化状态。
 * ============================================================ */
function staticVsContinuous(options = {}) {
  const layout = options.layout ?? 'desktop';
  const state = options.state ?? 'iter-3';
  const data = computeContinuousMini(Number(state.split('-')[1]));
  const n = Number(data.id.split('-')[1]);
  const mobile = layout === 'mobile';

  const val = (re) => data.values.find(([k]) => re.test(k))[1];
  const useful = val(/有用/);
  const idle = val(/空转/);
  const ratio = val(/利用率/);
  // Intermediate counts and ratios are revealed-window values; only iter-8 is the final total.
  const ratioScope = n === 8 ? 'R1–R4 全程' : n === 0 ? '尚无已揭示窗口' : '截至当前已揭示窗口，仅 R1–R4';
  const scopeShort = n === 8 ? 'R1–R4 全程' : n === 0 ? '尚无已揭示窗口' : 'R1–R4 · 截至当前已揭示窗口';
  const scopeMobile = n === 8 ? '全程' : n === 0 ? '尚无已揭示' : '已揭示窗口';
  const r5StaticText = data.r5Static === 'not-arrived' ? '尚未到达' : '等待整批（队头阻塞）';
  const r5ContinuousText = data.r5Continuous === 'not-arrived' ? '尚未到达' : '补位运行中';

  const G = mobile
    ? { W: 320, H: 482, zoneX: 4, zoneW: 312, labelX: 8, colX: (i) => 52 + i * 33, cellW: 29, cellH: 16,
        titleSize: 12, textSize: 11, headSize: 11, rowH: 22,
        sZoneY: 46, sZoneH: 150, sHeadY: 78, sRowY: 88, sR5Y: 182,
        cZoneY: 206, cZoneH: 158, cHeadY: 238, cRowY: 248, cR5Y: 344,
        acctY: 382, noteY: 416, legendY: 452 }
    : { W: 720, H: 452, zoneX: 36, zoneW: 648, labelX: 52, colX: (i) => 150 + i * 62, cellW: 48, cellH: 18,
        titleSize: 12, textSize: 9.5, headSize: 8.5, rowH: 24,
        sZoneY: 42, sZoneH: 158, sHeadY: 76, sRowY: 86, sR5Y: 182,
        cZoneY: 212, cZoneH: 168, cHeadY: 246, cRowY: 256, cR5Y: 360,
        acctY: 400, noteY: 420, legendY: 438 };

  const body = [];
  const t = (x, y, text, o = {}) => body.push(cap(x, y, text, { size: G.textSize, ...o }));

  // 标题 + 当前 iteration 徽标
  body.push(cap(G.zoneX, mobile ? 20 : 26,
    mobile ? 'mini 时间线：static vs continuous' : '机制示意（mini 时间线）：R1–R4 输出 2/4/3/8 token，R5 在 iter3 到达',
    { size: G.titleSize, color: 'var(--ink-soft)' }));
  if (mobile) body.push(cap(G.zoneX, 36, 'R1–R4 = 2/4/3/8 tok · R5 在 iter3 到达', { size: G.textSize, color: 'var(--ink-faint)' }));
  body.push(cap(G.W - (mobile ? 8 : 36), mobile ? 20 : 26, `iter ${n} / 8`,
    { mono: true, size: G.textSize, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));

  const headers = (headY) => {
    body.push(cap(G.colX(0) - (mobile ? 8 : 12), headY, 'iter', { mono: true, size: G.headSize, anchor: 'end', color: 'var(--ink-faint)' }));
    for (let i = 0; i < 8; i++) {
      const current = i === n - 1;
      body.push(cap(G.colX(i) + G.cellW / 2, headY, String(i + 1),
        { mono: true, size: G.headSize, anchor: 'middle', color: current ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: current ? '700' : undefined }));
    }
  };
  const rows = (rowY, rowsData) => {
    rowsData.forEach((row, r) => {
      const y = rowY + r * G.rowH;
      body.push(cap(G.labelX, y + G.cellH - 4, mobile ? row.id : `${row.id} (${row.length} tok)`, { size: G.textSize }));
      for (let i = 0; i < 8; i++) body.push(iterCell(G.colX(i), y, row.cells[i], { w: G.cellW, h: G.cellH }));
    });
  };

  /* ---- static ---- */
  body.push(zone({ x: G.zoneX, y: G.sZoneY, w: G.zoneW, h: G.sZoneH,
    label: mobile ? 'static：完成后仍占位（空转），新请求等整批' : 'static batching：同进同出 —— 完成后 slot 仍占着（空转），新请求等整批' }));
  headers(G.sHeadY);
  rows(G.sRowY, data.staticRows);
  body.push(cap(G.labelX, G.sR5Y + G.cellH - 4, 'R5', { size: G.textSize, color: 'var(--seal-deep)' }));
  body.push(cap(G.labelX + (mobile ? 26 : 34), G.sR5Y + G.cellH - 4,
    mobile ? (data.r5Static === 'not-arrived' ? '尚未到达' : 'iter3 到 · 等整批 → iter9 进批') : `↓iter3 到达 · ${r5StaticText} → iter9 才进批`,
    { size: mobile ? G.textSize : 9, color: 'var(--ink-soft)' }));

  /* ---- continuous ---- */
  body.push(zone({ x: G.zoneX, y: G.cZoneY, w: G.zoneW, h: G.cZoneH, tone: 'seal',
    label: mobile ? 'continuous：完成即离开、到达即补位' : 'continuous batching：每个 iteration 重选 batch —— 完成即离开、到达即补位' }));
  headers(G.cHeadY);
  rows(G.cRowY, data.continuousRows);
  body.push(cap(G.labelX, G.cR5Y + G.cellH - 4, 'R5', { size: G.textSize, color: 'var(--seal-deep)' }));
  for (let i = 2; i < 8; i++) body.push(iterCell(G.colX(i), G.cR5Y, i < n ? 'join' : 'future', { w: G.cellW, h: G.cellH }));
  if (!mobile) body.push(cap(G.colX(7) + G.cellW + 8, G.cR5Y + G.cellH - 4, '← 立即补位', { size: 9, color: 'var(--seal-deep)' }));

  /* ---- static 计数（仅 R1–R4）+ 边界说明 ---- */
  if (mobile) {
    t(G.zoneX, G.acctY, `static ${scopeMobile}（R1–R4）：有用 ${useful} · 空转（占用）${idle}`, { color: 'var(--ink-soft)' });
    t(G.zoneX, G.acctY + 16, `利用率 ${ratio}（${ratioScope}）`, { color: 'var(--ink-soft)' });
    t(G.zoneX, G.noteY, 'R5 长度未给出，不算 continuous 利用率', { color: 'var(--ink-faint)' });
    t(G.zoneX, G.noteY + 16, '聚合利用率属另一组 workload（§1 静态例）', { color: 'var(--ink-faint)' });
  } else {
    t(G.zoneX, G.acctY, `static（${scopeShort}）：有用 ${useful} · 空转（占用）${idle} · 利用率 ${ratio}`, { size: 10, color: 'var(--ink-soft)' });
    t(G.zoneX, G.noteY, 'R5 输出长度未给出，continuous 利用率不计算；聚合利用率属另一组 workload（§1 静态例），不在本图。', { size: 9, color: 'var(--ink-faint)' });
  }

  /* ---- 图例 ---- */
  const legend = [['useful', '有用计算'], ['idle', '空转（占用）'], ['done', '完成离开'], ['join', '补位'], ['future', '未揭示']];
  if (mobile) {
    let x = G.zoneX;
    legend.forEach(([kind, lab], i) => {
      const y = i < 3 ? G.legendY : G.legendY + 18;
      if (i === 3) x = G.zoneX;
      body.push(iterCell(x, y - 11, kind, { w: 14, h: 12 }));
      body.push(cap(x + 18, y, lab, { size: G.textSize, color: 'var(--ink-soft)' }));
      x += 18 + lab.length * G.textSize + 14;
    });
  } else {
    let x = G.zoneX;
    legend.forEach(([kind, lab]) => {
      body.push(iterCell(x, G.legendY - 11, kind, { w: 16, h: 12 }));
      body.push(cap(x + 22, G.legendY, lab, { size: 9, color: 'var(--ink-soft)' }));
      x += 22 + lab.length * 9 + 26;
    });
  }

  // 外层 scene aria-label 承担 mini 区分（根 role="img" 下不做 per-panel AT 声称）；
  // 文字等价态在原生 details 中完整可达。
  const label = `机制示意 mini 时间线（iteration ${n}/8）：R1–R4 输出 2/4/3/8 token。static batching 完成后 slot 仍占着（占用空转 ${idle}），R5 ${r5StaticText}；continuous batching 完成即离开、到达即补位，R5 ${r5ContinuousText}。static 有用 ${useful}、占用空转 ${idle}、利用率 ${ratio}（${ratioScope}）。聚合利用率属另一组 workload，不在本图。`;
  return scene(G.W, G.H, body, { label }).svg();
}

/* ============================================================
 * 4.1 §2（afterHeading）— Orca 三步循环 + 预留式准入 + FCFS
 * max_tokens 2048 预留 vs 实际 64；死锁；服务顺序≠完成顺序
 * ============================================================ */
function orcaIteration() {
  const UID = 'i4m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['step', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Orca 迭代级调度：每跑完一次前向就重选 batch；准入时按 max_tokens 一次性预留全部未来 slot', { size: 12, color: 'var(--ink-soft)' }));

  // 左：三步循环
  const s1 = node({ id: 's1', x: 36, y: 56, w: 210, h: 46, role: 'op', title: '① 选请求集合', sub: '从 request pool 挑本步要跑的', titleSize: 12, subSize: 8.5 });
  const s2 = node({ id: 's2', x: 36, y: 122, w: 210, h: 46, role: 'proj', title: '② 执行一个 iteration', sub: '委托引擎只跑一次前向', titleSize: 12, subSize: 8.5 });
  const s3 = node({ id: 's3', x: 36, y: 188, w: 210, h: 46, role: 'norm', title: '③ 接收结果', sub: '完成即返回客户端 · 释放资源', titleSize: 12, subSize: 8.5 });
  nodes.push(s1, s2, s3); body.push(s1.svg, s2.svg, s3.svg);
  body.push(edge(s1, s2, { nodes, portFrom: s1.bottom, portTo: s2.top, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(141, 122, 0, 1));
  body.push(edge(s2, s3, { nodes, portFrom: s2.bottom, portTo: s3.top, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(141, 188, 0, 1));
  const loop = 'M 36 211 H 22 V 79 H 36';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(easePulse(loop, 0.9, 1.8));
  body.push(arrowHead(36, 79, 1, 0));
  body.push(cap(34, 72, '下一步', { size: 8.5, anchor: 'end' }));
  body.push(cap(36, 254, '新到达的请求在下一个 iteration 边界就有机会进批', { size: 9, color: 'var(--ink-faint)' }));

  // 右上：FCFS 服务顺序 ≠ 完成顺序
  body.push(gradCard(UID, 'ok', 282, 56, 402, 88, '#a9bfa9'));
  body.push(cap(298, 78, 'iteration-level FCFS：早到者已执行的 iteration 数不少于晚到者', { size: 10, weight: '650' }));
  body.push(cap(298, 96, '约束的是获得服务的顺序，不是完成顺序——晚到的短请求可能先返回', { size: 9 }));
  body.push(cap(298, 118, 'R4（8 tok）', { mono: true, size: 8.5 }));
  for (let i = 0; i < 8; i++) body.push(`<rect x="${380 + i * 26}" y="108" width="22" height="12" rx="2" fill="var(--ink)"/>`);
  body.push(cap(298, 136, 'R5（2 tok，iter3 到）', { mono: true, size: 8.5 }));
  for (let i = 2; i < 4; i++) body.push(`<g class="sig-cell" style="--i:${(0.3 + (i - 2) * 0.2).toFixed(1)}"><rect x="${380 + i * 26}" y="126" width="22" height="12" rx="2" fill="url(#${UID}-seal)"/></g>`);
  body.push(cap(488, 136, '← iter5 就返回，早于 R4', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右下：预留式准入（条按 slot 数比例：2048→340px，64→10.6px）
  body.push(gradCard(UID, 'warm', 282, 160, 402, 100, '#cbb98d'));
  body.push(cap(298, 182, '准入旋钮：max_bs（批内上限）+ n_slots（KV slot 总数）', { size: 10, weight: '650' }));
  body.push(cap(298, 202, '按 max_tokens = 2048 一次性预留', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="298" y="208" width="340" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(298, 236, '实际只生成 64 token', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="298" y="242" width="10.6" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(316, 252, '占着 2048 slot 不放 → 并发被预留压小（条按 slot 数比例）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(sealCallout(276, '预留换无死锁：池满时若不预留，所有在批请求都差一个 token 的 KV 空间，谁也无法先完成，调度器发不出任何 iteration'));
  body.push(cap(36, 320, '代价是 reservation 浪费回归（2.1 式 (2)）；vLLM 走另一条路：paged 按需分配 + 抢占（2.1 命题 1：每请求浪费 ≤ 1 块；4.2）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 334, body, { label: 'Orca 三步循环选请求、执行一个迭代、接收结果；FCFS 约束服务顺序而非完成顺序，晚到短请求可先返回；准入按 max_tokens 2048 预留而实际只用 64，预留换无死锁但浪费回归' }).svg();
}

/* ============================================================
 * 4.1 §3（block 1）— selective batching：Split → 逐序列 Attn → Merge
 * A(2) B(3) C(2) → Flatten [7,4096]；权重一遍 5.03e7 B，I=7 vs 逐请求 2–3
 * ============================================================ */
function selectiveBatching() {
  const UID = 'i4b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['flat', '#eef1f4', '#e2e7ec'], ['merge', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'selective batching：与位置无关的算子摊平合批，attention 逐序列各算各的（Orca Fig.5：7 token 批）', { size: 12, color: 'var(--ink-soft)' }));

  const reqs = [['A', 76, '请求 A（2 tok）'], ['B', 128, '请求 B（3 tok）'], ['C', 180, '请求 C（2 tok）']].map(([id, y, title]) => {
    const n = node({ id, x: 36, y, w: 128, h: 36, role: 'data', title, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(gradCard(UID, 'flat', 208, 110, 138, 72, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="277" y="140" text-anchor="middle" font-size="12">Flatten [7, 4096]</text>`);
  body.push(`<text class="dia-sub" x="277" y="160" text-anchor="middle" font-size="9">QKV/FFN/LN 合批</text>`);
  const F = { id: 'F', x: 208, y: 110, w: 138, h: 72, right: [346, 146], left: [208, 146] };
  nodes.push(F);
  body.push(cap(277, 200, '权重只读一遍', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  reqs.forEach((r, i) => {
    body.push(edge(r, F, { nodes, pulse: true, dur: 1.3, delay: i * 0.2, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(F.left[0], F.left[1], 1, 0));
  });

  body.push(cap(372, 100, 'Split', { mono: true, size: 9.5, anchor: 'middle' }));
  const attns = [['aA', 76, 'Attn(A)：q[2] × KV_A'], ['aB', 128, 'Attn(B)：q[3] × KV_B'], ['aC', 180, 'Attn(C)：q[2] × KV_C']].map(([id, y, title]) => {
    const n = node({ id, x: 400, y, w: 168, h: 36, role: 'attn', title, mono: true, titleSize: 10 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  attns.forEach((a, i) => {
    body.push(edge(F, a, { nodes, pulse: true, dur: 1.3, delay: 0.6 + i * 0.2, uid: UID, eid: `a${i}` }));
    body.push(arrowHead(a.left[0], a.left[1], 1, 0));
  });
  body.push(cap(484, 232, '逐序列 · KV 私有 · causal mask 按序列定义', { size: 9, anchor: 'middle' }));

  body.push(gradCard(UID, 'merge', 614, 110, 70, 72, '#a9bfa9'));
  body.push(`<text class="dia-title dia-mono" x="649" y="140" text-anchor="middle" font-size="12">Merge</text>`);
  body.push(`<text class="dia-sub dia-mono" x="649" y="160" text-anchor="middle" font-size="8.5">[7, 4096]</text>`);
  const M = { id: 'M', x: 614, y: 110, w: 70, h: 72, right: [684, 146], left: [614, 146] };
  nodes.push(M);
  attns.forEach((a, i) => {
    body.push(edge(a, M, { nodes, pulse: true, dur: 1.3, delay: 1.2 + i * 0.2, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(M.left[0], M.left[1], 1, 0));
  });
  body.push(cap(649, 200, '→ FFN/LN…', { size: 9, anchor: 'middle' }));

  // 权重流量对比（条按字节比例：一遍 5.03e7 → 90px，三遍 → 270px）
  body.push(gradCard(UID, 'warm', 36, 252, 648, 88, '#cbb98d'));
  body.push(cap(52, 274, '合批不改 FLOPs，改的是权重流量：', { size: 10.5, weight: '650' }));
  body.push(cap(230, 296, '合批 GEMM [7,4096]×[4096,6144]', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="240" y="286" width="90" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(338, 297, '权重读一遍 ≈ 5.03×10⁷ B · I = 7 FLOP/byte', { mono: true, size: 8.5 }));
  body.push(cap(230, 318, '逐请求 3 次 GEMV', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="240" y="308" width="270" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(518, 319, '读 3 遍 · I 只有 2–3', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 334, '两者离 ridge ≈ 295 同样远，但访存流量差 3 倍；kernel launch 次数也省了（条按字节比例）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(354, [
    '命题 2：position-wise 算子任意划分「分块算再拼接 = 整批算」；attention 不加隔离 mask 时跨序列合并会改变输出并泄漏内容',
    '显式 block-diagonal / varlen mask 保持逐序列可见集时，attention 合批可与逐序列计算等价',
  ]));
  body.push(cap(36, 404, '反例：两序列 token 合进同一 attention 不加隔离 mask → 可见集扩到另一序列 KV、softmax 归一化域改变（前缀不可变命题保证逐序列计算正确，models 2.4）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 412, body, { label: 'selective batching：三条请求摊平成 7 行大张量合批跑投影与 FFN，attention 前 Split 逐序列私有 KV 计算，再 Merge 回整批；权重读一遍对三遍，强度 7 对 2 到 3' }).svg();
}

/* ============================================================
 * 4.1 §4（block 2）— 每步循环：waiting / running / 抢占 / schedule→execute→update
 * ============================================================ */
function stepLoop() {
  const UID = 'i4c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['wait', '#f7edde', '#f0e1c8'], ['run', '#e9edf2', '#d9e1ea'], ['op', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'continuous batching 每步循环：schedule → execute（一次前向）→ update，batch 组成在步边界重选', { size: 12, color: 'var(--ink-soft)' }));

  const NR = node({ id: 'NR', x: 36, y: 84, w: 84, h: 40, role: 'plain', title: 'new req', mono: true, titleSize: 11 });
  nodes.push(NR); body.push(NR.svg);
  body.push(gradCard(UID, 'wait', 158, 76, 158, 56, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="237" y="98" text-anchor="middle" font-size="13">waiting</text>`);
  body.push(`<text class="dia-sub" x="237" y="116" text-anchor="middle" font-size="8.5">到达未准入 · 不占 KV 块</text>`);
  const W = { id: 'W', x: 158, y: 76, w: 158, h: 56, right: [316, 104], left: [158, 104], bottom: [237, 132], top: [237, 76] };
  nodes.push(W);
  body.push(gradCard(UID, 'run', 408, 76, 158, 56, '#9fb0c6'));
  body.push(`<text class="dia-title dia-mono" x="487" y="98" text-anchor="middle" font-size="13">running</text>`);
  body.push(`<text class="dia-sub" x="487" y="116" text-anchor="middle" font-size="8.5">在批 · 持 KV 块 · 吃 token 预算</text>`);
  const R = { id: 'R', x: 408, y: 76, w: 158, h: 56, right: [566, 104], left: [408, 104], bottom: [487, 132], top: [487, 76] };
  nodes.push(R);
  const OUT = node({ id: 'OUT', x: 614, y: 84, w: 70, h: 40, role: 'plain', title: '返回', titleSize: 11 });
  nodes.push(OUT); body.push(OUT.svg);
  body.push(edge(NR, W, { nodes, pulse: true, dur: 1, delay: 0, uid: UID, eid: 'nw' }));
  body.push(arrowHead(W.left[0], W.left[1], 1, 0));
  body.push(edge(W, R, { nodes, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'wr' }));
  body.push(arrowHead(R.left[0], R.left[1], 1, 0));
  body.push(cap(362, 68, '准入：token 预算 + 块可用 + watermark', { size: 8.5, anchor: 'middle' }));
  body.push(edge(R, OUT, { nodes, pulse: true, dur: 1, delay: 1.6, uid: UID, eid: 'ro' }));
  body.push(arrowHead(OUT.left[0], OUT.left[1], 1, 0));
  body.push(cap(590, 78, '完成', { size: 8.5, anchor: 'middle' }));
  body.push(cap(649, 140, '块释放回池', { size: 8.5, anchor: 'middle' }));

  // 抢占回路（running → waiting，下方折线）
  const pre = 'M 487 132 V 164 H 237 V 132';
  body.push(`<path class="dia-edge dash" d="${pre}"/>`);
  body.push(easePulse(pre, 1.2, 2));
  body.push(arrowHead(237, 132, 0, -1));
  body.push(cap(362, 158, '抢占（4.2）：分配失败 → 选 victim · 释放块 · 重排队', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 每步循环三段
  body.push(zone({ x: 36, y: 188, w: 648, h: 92, label: '每步循环（vLLM EngineCore.step() 与 SGLang event_loop_normal 骨架相同）' }));
  const S = node({ id: 'S', x: 52, y: 218, w: 180, h: 44, role: 'op', title: 'schedule', sub: '定组成 · 分块（running 先）', mono: true, titleSize: 12, subSize: 8.5 });
  const E = node({ id: 'E', x: 270, y: 218, w: 190, h: 44, role: 'proj', title: 'execute', sub: '一次前向 + 采样', mono: true, titleSize: 12, subSize: 8.5 });
  const U = node({ id: 'U', x: 498, y: 218, w: 170, h: 44, role: 'op', title: 'update', sub: '追加 token · 判完成 · 释放', mono: true, titleSize: 12, subSize: 8.5 });
  [S, E, U].forEach((n) => { nodes.push(n); body.push(n.svg); });
  [[S, E], [E, U]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: 0.5 + i * 0.4, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  const loop = 'M 583 262 V 278 H 142 V 262';
  body.push(`<path class="dia-edge" d="${loop}"/>`);
  body.push(easePulse(loop, 1.4, 1.8));
  body.push(arrowHead(142, 262, 0, -1));
  body.push(cap(362, 274, '下一步（完成即补位闭合）', { size: 8, anchor: 'middle' }));

  // 底部：两个预算 chips + callout
  ['token 预算 max_num_batched_tokens', '并发上限 max_num_seqs', 'watermark 只约束 waiting 准入'].forEach((t, i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'op', x, 296, 206, 30, '#b6b6c4', 8));
    body.push(cap(x + 103, 315, t, { size: 8.5, anchor: 'middle' }));
  });
  body.push(sealCallout(340, 'vLLM V1：running 先、waiting 后；本步有抢占就不准入新请求（防「刚腾出的块被新请求吃掉」的振荡）'));
  body.push(cap(36, 384, '统一 token 视图：只盯 num_tokens_with_spec − num_computed_tokens 差值；prefill 是差值 = prompt 长的特例，decode 是差值 = 1 的特例', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 400, 'prefill 一步吃 prompt 长个 token、decode 每步吃 1 个 —— 两类请求在同一 token 预算下竞争（4.3 stall 的根源）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 412, body, { label: '每步循环：新请求进 waiting，经预算与块准入进 running，完成即返回释放块，分配失败触发抢占回 waiting；schedule execute update 三段逐迭代重选 batch，两个预算加水印约束准入' }).svg();
}

/* ============================================================
 * 4.2 §1（block 0）— 三队列架构：准入 / 抢占两路恢复
 * vLLM V1 无 swapped（只 recompute）；victim 选择随策略
 * ============================================================ */
function threeQueues() {
  const UID = 'i4d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['wait', '#f7edde', '#f0e1c8'], ['run', '#e9edf2', '#d9e1ea'], ['swap', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '三队列设计空间（vLLM 论文 §4.5）：抢占后两条恢复路 —— recompute 重算，或 swap 换出换回', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'wait', 60, 110, 160, 64, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="140" y="136" text-anchor="middle" font-size="14">waiting</text>`);
  body.push(`<text class="dia-sub" x="140" y="156" text-anchor="middle" font-size="8.5">到达 / 抢占重排队 · 不占 KV 块</text>`);
  const W = { id: 'W', x: 60, y: 110, w: 160, h: 64, right: [220, 142], left: [60, 142], top: [140, 110], bottom: [140, 174] };
  body.push(gradCard(UID, 'run', 480, 110, 160, 64, '#9fb0c6'));
  body.push(`<text class="dia-title dia-mono" x="560" y="136" text-anchor="middle" font-size="14">running</text>`);
  body.push(`<text class="dia-sub" x="560" y="156" text-anchor="middle" font-size="8.5">在批 · 持 KV 块 · 吃 token 预算</text>`);
  const R = { id: 'R', x: 480, y: 110, w: 160, h: 64, right: [640, 142], left: [480, 142], top: [560, 110], bottom: [560, 174] };
  body.push(gradCard(UID, 'swap', 480, 252, 160, 64, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="560" y="278" text-anchor="middle" font-size="14">swapped</text>`);
  body.push(`<text class="dia-sub" x="560" y="298" text-anchor="middle" font-size="8.5">KV 在 host · 块已释放 · 状态保留</text>`);
  const S = { id: 'S', x: 480, y: 252, w: 160, h: 64, right: [640, 284], left: [480, 284], top: [560, 252], bottom: [560, 316] };
  nodes.push(W, R, S);

  // 准入
  body.push(edge(W, R, { nodes, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'admit' }));
  body.push(arrowHead(R.left[0], R.left[1], 1, 0));
  body.push(cap(350, 128, '准入（预算 + 块 + watermark）', { size: 9.5, anchor: 'middle' }));

  // recompute 恢复：running 顶部 → waiting 顶部（上方折线，不与准入交叉）
  const rec = 'M 560 110 V 72 H 140 V 110';
  body.push(`<path class="dia-edge dash" d="${rec}"/>`);
  body.push(easePulse(rec, 0.6, 2.2));
  body.push(arrowHead(140, 110, 0, 1));
  body.push(cap(350, 64, 'recompute 恢复：释放 KV · 已算进度清零 · 重排队（恢复时一次 prefill）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 抢占 swap：running 底 → swapped 顶
  body.push(edge(R, S, { nodes, portFrom: R.bottom, portTo: S.top, pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'pre' }));
  body.push(arrowHead(S.top[0], S.top[1], 0, 1));
  body.push(cap(576, 212, '块分配失败 → 抢占', { size: 9, anchor: 'middle' }));
  body.push(cap(576, 226, '换出 KV 到 host（D2H）', { size: 9, anchor: 'middle' }));

  // swap-in：swapped 左 → running 底（左侧弧线，避开抢占竖线）
  const si = 'M 480 284 C 430 284, 430 190, 520 176';
  body.push(`<path class="dia-edge" d="${si}"/>`);
  body.push(easePulse(si, 1.6, 1.8));
  body.push(arrowHead(520, 176, 1, -0.3));
  body.push(cap(424, 232, 'swap-in 恢复：', { size: 9, anchor: 'end' }));
  body.push(cap(424, 246, '换回即从断点续跑', { size: 9, anchor: 'end' }));

  // victim 选择三 chips
  body.push(cap(36, 344, 'victim 选择随策略切换：', { size: 10, weight: '650' }));
  [['vLLM FCFS：抢最晚到达者', 36], ['vLLM PRIORITY：抢最低优先级且最晚到', 252], ['SGLang retract：最短输出先牺牲', 468]].forEach(([t, x], i) => {
    body.push(gradCard(UID, i === 2 ? 'wait' : 'swap', x, 352, 206, 30, i === 2 ? '#cbb98d' : '#aebcd2', 8));
    body.push(cap(x + 103, 371, t, { size: 8, anchor: 'middle' }));
  });

  body.push(sealCallout(396, '版本事实：vLLM V1 当前 main 没有 swapped 队列 —— 抢占直接释放块、请求插回 waiting 队头，只走 recompute；三队列是设计空间不是现役实现'));
  body.push(cap(36, 440, 'SGLang retract：释放设备 KV，可选留 host 备份（offload_kv），有备份从备份恢复、无备份且不可重建则 abort；机制与策略分离 —— 换策略不动块池', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 454, body, { label: '三队列状态机：waiting 经准入进 running，抢占两条恢复路，recompute 释放 KV 重排队，swap 换出到 host 成 swapped 再换回续跑；victim 选择随策略，V1 现役只走 recompute' }).svg();
}

/* ============================================================
 * 4.2 §2（afterHeading）— recompute vs swap 恢复成本 + β* 临界带宽
 * T=4096：133 ms vs 16.8 ms（7.9×）；β* 8.64→8.07→5.50 递减；有效带宽塌陷
 * ============================================================ */
function recomputeVsSwap() {
  const UID = 'i4e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['victim', '#f7edde', '#f0e1c8'], ['rc', '#eef1f4', '#e2e7ec'], ['sw', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '抢占恢复两条路：recompute 是一次 prefill，swap 是往返搬 KV —— 临界带宽 β* 随序列长递减（8B @H100）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'victim', 36, 76, 190, 64, '#cbb98d'));
  body.push(`<text class="dia-title" x="131" y="102" text-anchor="middle" font-size="12.5">被抢占请求</text>`);
  body.push(`<text class="dia-sub dia-mono" x="131" y="122" text-anchor="middle" font-size="9">T = 4096 · KV = 512 MiB</text>`);
  const V = { id: 'V', x: 36, y: 76, w: 190, h: 64, right: [226, 108], left: [36, 108] };
  nodes.push(V);
  body.push(dualCard(UID, 'rc', 300, 52, 372, 48, '#aebcd2', 'recompute：拼回 prompt 一次 prefill', '6.58×10¹³ FLOPs ÷ 494.75 TFLOPS（50% 峰值）', '≈ 133 ms', '重建全部位置的 KV'));
  body.push(dualCard(UID, 'sw', 300, 124, 372, 48, '#a9bfa9', 'swap：D2H 换出 + H2D 换回', '往返 1.07 GB ÷ 64 GB/s（Gen5 理论）', '≈ 16.8 ms', '理想拷贝下快 7.9×'));
  const RC = { id: 'RC', x: 300, y: 52, w: 372, h: 48, right: [672, 76], left: [300, 76] };
  const SW = { id: 'SW', x: 300, y: 124, w: 372, h: 48, right: [672, 148], left: [300, 148] };
  nodes.push(RC, SW);
  body.push(edge(V, RC, { nodes, portFrom: V.right, portTo: RC.left, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'rc' }));
  body.push(arrowHead(RC.left[0], RC.left[1], 1, 0));
  body.push(edge(V, SW, { nodes, portFrom: V.right, portTo: SW.left, pulse: true, dur: 1.5, delay: 0.4, uid: UID, eid: 'sw' }));
  body.push(arrowHead(SW.left[0], SW.left[1], 1, 0));
  body.push(cap(262, 70, '不是 T 次 decode', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // β*(T) 曲线：x 90..650（T 0..36000），y 208..300（β 0..9 GB/s）
  const X = (T) => 90 + (T / 36000) * 560;
  const Y = (b) => 300 - b * 10.2;
  body.push(`<line class="dia-edge strong" x1="90" y1="300" x2="660" y2="300"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="300" x2="90" y2="200"/>`);
  body.push(arrowHead(660, 300, 1, 0));
  body.push(arrowHead(90, 200, 0, -1));
  body.push(cap(84, 206, 'β* (GB/s)', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(660, 314, 'T', { mono: true, size: 9, anchor: 'end' }));
  [[4096, '4096'], [32768, '32768']].forEach(([t, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(t)}" y1="295" x2="${X(t)}" y2="305"/>`);
    body.push(cap(X(t), 318, lab, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  // β*(T) = 8.64·N/(N+L·T·d)：N=7.5e9, L·d=131072 → β*(T)=8.64/(1+T·1.7476e-5)
  const beta = (T) => 8.64 / (1 + T * 1.7476e-5);
  let d = '';
  for (let T = 0; T <= 36000; T += 1500) d += `${T === 0 ? 'M' : 'L'} ${X(T).toFixed(1)} ${Y(beta(T)).toFixed(1)} `;
  body.push(`<path class="dia-edge strong" d="${d}"/>`);
  body.push(pathPulse(d, { dur: 2.6, delay: 0.3 }));
  [[0, 8.64, 'T→0 上确界 8.64'], [4096, 8.07, '8.07'], [32768, 5.5, '5.50']].forEach(([t, b, lab], i) => {
    body.push(`<circle cx="${X(t)}" cy="${Y(b)}" r="4" fill="var(--seal)"/>`);
    body.push(cap(X(t) + (i === 0 ? 8 : 6), Y(b) - (i === 0 ? 16 : 8), lab, { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(400, 268, 'β* = κL·F_eff / (N + L·T·d_model)（式 3）严格单调递减 —— 长上下文更偏向 swap', { size: 9.5, anchor: 'middle' }));
  body.push(cap(400, 284, 'Gen5 理论 64 GB/s 远高于 β* → 理想计算 swap 赢；attention 二次项占比 6.7%（T=4096）→ 36%（T=32768）', { size: 9, anchor: 'middle' }));

  // 两档时间对比条（2 px/ms，比例一致）
  body.push(cap(36, 340, '恢复时间对比（条按时间比例，2 px/ms）：', { size: 9.5 }));
  body.push(cap(200, 357, 'T=4096 recompute', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="210" y="348" width="266" height="12" rx="3" fill="url(#${UID}-rc)" stroke="#aebcd2" stroke-width="0.8"/>`);
  body.push(cap(484, 358, '133 ms', { mono: true, size: 8.5 }));
  body.push(cap(200, 375, 'T=4096 swap', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="210" y="366" width="33.6" height="12" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(252, 376, '16.8 ms（7.9×）', { mono: true, size: 8.5 }));
  body.push(cap(560, 358, 'T=32768：', { mono: true, size: 8.5 }));
  body.push(cap(560, 376, '134 ms vs 1.56 s（11.6×）', { mono: true, size: 8.5 }));

  body.push(sealCallout(392, ['坑：β_pcie 是有效带宽不是理论 —— 小块按块 swap 效率塌陷（b=16 拷贝次数是 b=64 的 4×）', '论文 §7.3 实测 recompute ≤ 20% swap 延迟 → V1 默认 recompute：理想计算给方向，实测有效带宽定取舍'], { size: 9.5 }));
  body.push(cap(36, 448, '两项修正：prefix cache 命中压低 recompute（式 1 是上界）；133 ms ≈ 26 个整批 decode 步（5.13 ms/步）—— 抢占吞吐代价按频率摊', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 462, body, { label: '抢占恢复两条路的成本：recompute 是一次 prefill 约 133 毫秒，swap 往返 KV 约 16.8 毫秒；临界带宽曲线随序列长递减 8.64 到 5.50，但有效带宽塌陷使 V1 默认 recompute' }).svg();
}

/* ============================================================
 * 4.2 §3（block 1）— FastServe skip-join MLFQ + proactive swap
 * q1=8 逐级翻倍；512 token 经 504 步沉 Q7；KV 峰值 7×；swap 36ms 重叠
 * ============================================================ */
function fastserveMlfq() {
  const UID = 'i4f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['q', '#f4f0e3', '#ece4d0'], ['na', '#eef1f4', '#e2e7ec'], ['host', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'FastServe skip-join MLFQ：按预测的 prefill 时间选入队层级 —— 首迭代不被腰斩，抢占粒度 = 单个 token', { size: 12, color: 'var(--ink-soft)' }));

  // 队列阶梯
  const qs = [
    ['Q1（q=8）', 70, '短作业', 1, '完成即返回'],
    ['Q2（q=16）', 102, '中作业', 2, ''],
    ['Q3（q=32）', 134, '长作业', 4, 'quantum 耗尽 → 降级'],
    ['Q7', 182, '超长作业', 6, ''],
  ];
  qs.forEach(([lab, y, job, n, note], qi) => {
    body.push(cap(52, y + 14, lab, { mono: true, size: 9.5 }));
    body.push(gradCard(UID, 'q', 140, y, 220, 22, '#c6c0af', 6));
    for (let j = 0; j < n; j++) {
      body.push(`<g class="sig-cell" style="--i:${(qi * 0.3 + j * 0.12).toFixed(2)}"><rect x="${148 + j * 26}" y="${y + 5}" width="18" height="12" rx="2" fill="var(--seal)"/></g>`);
    }
    body.push(cap(372, y + (note ? 0 : 14), note || job, { size: 8.5, color: note ? 'var(--ink-faint)' : 'var(--ink-soft)' }));
  });
  body.push(cap(250, 168, '⋯（quantum 逐级翻倍）', { size: 8.5, anchor: 'middle' }));
  // 降级箭头（右侧）
  body.push(`<path class="dia-edge" d="M 366 92 V 100"/>`);
  body.push(arrowHead(366, 100, 0, 1));
  body.push(`<path class="dia-edge" d="M 366 124 V 132"/>`);
  body.push(arrowHead(366, 132, 0, 1));
  // 提升回路（左侧，Q7 → Q1）
  const prom = 'M 140 193 H 120 V 81 H 140';
  body.push(`<path class="dia-edge dash" d="${prom}"/>`);
  body.push(easePulse(prom, 1.0, 2.2));
  body.push(arrowHead(140, 81, 1, 0));
  body.push(cap(120, 214, '周期性提升防饥饿（阈值默认 300 ms）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  // skip-join 右面板
  body.push(gradCard(UID, 'na', 470, 64, 214, 44, '#aebcd2'));
  body.push(`<text class="dia-title" x="577" y="82" text-anchor="middle" font-size="11">新到达：profile t_init</text>`);
  body.push(`<text class="dia-sub" x="577" y="98" text-anchor="middle" font-size="8">输出未知，但迭代时间可预测</text>`);
  const sj = 'M 680 108 V 145 H 360';
  body.push(`<path class="dia-edge dash" d="${sj}"/>`);
  body.push(easePulse(sj, 0.5, 1.8));
  body.push(arrowHead(360, 145, -1, 0));
  body.push(cap(577, 128, 'skip：跳过所有 q < t_init 的队列', { size: 8.5, anchor: 'middle' }));
  body.push(cap(577, 166, '直接入满足 q_i ≥ t_init 的最高 Q_i', { size: 8.5, anchor: 'middle' }));
  body.push(cap(577, 182, '→ 第一次 iteration 在 quantum 内完成（命题 2）', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(577, 198, '例：t_init 落在 Q3 → 不抢占则队头阻塞回潮、', { size: 8, anchor: 'middle' }));
  body.push(cap(577, 210, '抢占则中间激活作废 —— skip-join 两难都避', { size: 8, anchor: 'middle' }));

  // proactive swap
  body.push(zone({ x: 36, y: 228, w: 648, h: 74, label: 'proactive swapping：低优先级队列 KV 主动换出，即将调度者提前换入 —— swap 移出关键路径' }));
  const PK = node({ id: 'PK', x: 52, y: 256, w: 150, h: 34, role: 'cache', title: 'pending KV（各队列）', titleSize: 10 });
  const HOST = node({ id: 'HOST', x: 280, y: 256, w: 120, h: 34, role: 'data', title: 'host 内存', titleSize: 10.5 });
  const NEXT = node({ id: 'NEXT', x: 478, y: 256, w: 190, h: 34, role: 'attn', title: '即将调度者：提前 swap-in', titleSize: 10 });
  [PK, HOST, NEXT].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(PK, HOST, { nodes, pulse: true, dur: 1.3, delay: 0.8, uid: UID, eid: 'out' }));
  body.push(arrowHead(HOST.left[0], HOST.left[1], 1, 0));
  body.push(cap(241, 268, 'swap-out', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge(HOST, NEXT, { nodes, pulse: true, dur: 1.3, delay: 1.4, uid: UID, eid: 'in' }));
  body.push(arrowHead(NEXT.left[0], NEXT.left[1], 1, 0));
  body.push(cap(439, 268, '与 running 计算重叠', { size: 8, anchor: 'middle' }));

  // 等待步数对比（0.5 px/步：8→4px，512→256px）
  body.push(cap(36, 326, '长短作业同时到达，短作业要等几步（q₁=8 逐级翻倍；条按步数比例）：', { size: 9.5 }));
  body.push(cap(170, 343, 'skip-join MLFQ', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="334" width="4" height="12" rx="2" fill="#a9bfa9"/>`);
  body.push(cap(192, 344, '8 步（最多等一个 Q1 quantum，长作业下沉不挡路）', { size: 8.5 }));
  body.push(cap(170, 361, 'FCFS', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="180" y="352" width="256" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(444, 362, '512 步（等长作业整条跑完）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(sealCallout(376, 'MLFQ 代价：在途 = running + pending，峰值 KV 可达 FCFS 7×（论文 Fig.8）；kill + recompute 低优先级会与饥饿提升组合成循环互杀死锁'));
  body.push(cap(36, 420, '量级（OPT-175B 16×A100）：单作业 KV 2.3 GB · decode 步 60 ms · swap 36 ms → 重叠藏进计算；端到端对照 vLLM 同延迟约束吞吐至多 31.4× / 17.9×（摘要）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 434, body, { label: 'FastServe 多级反馈队列：新请求按预测 prefill 时间跳级入队保证首迭代完整，长作业逐级下沉并周期提升防饥饿，pending KV 主动换出换入与计算重叠；同时到达下短作业最多等 8 步对 FCFS 512 步' }).svg();
}

/* ============================================================
 * 4.2 §4（afterHeading）— Llumnix 在线迁移：批量被 decode 掩盖 + 尾段停拷
 * T=4096：10.7 + 2.7 = 13.4 ms vs recompute 133 ms（~10× / 只暴露尾段 ~49×）
 * ============================================================ */
function llumnixMigration() {
  const UID = 'i4n';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['src', '#f7edde', '#f0e1c8'], ['dst', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Llumnix 跨实例在线迁移：请求带着 KV 搬家，边 decode 边拷 —— 暴露的只有最后一段停拷', { size: 12, color: 'var(--ink-soft)' }));

  const SRC = node({ id: 'SRC', x: 36, y: 60, w: 180, h: 56, role: 'cache', title: '源实例', sub: '负载高 / 碎片多', titleSize: 12.5, subSize: 9 });
  const DST = node({ id: 'DST', x: 504, y: 60, w: 180, h: 56, role: 'norm', title: '目的实例', sub: '收齐即续跑，源副本随后释放', titleSize: 12.5, subSize: 8.5 });
  nodes.push(SRC, DST); body.push(SRC.svg, DST.svg);
  const bulk = 'M 216 80 C 320 66, 400 66, 504 80';
  body.push(`<path class="dia-edge strong" d="${bulk}"/>`);
  body.push(easePulse(bulk, 0, 2.0));
  body.push(arrowHead(504, 80, 1, 0));
  body.push(cap(360, 62, '批量阶段：边 decode 边拷 KV（至多 3 阶段）', { size: 9, anchor: 'middle' }));
  body.push(cap(360, 100, 'T=4096 · KV 512 MiB · 50 GB/s → 10.7 ms 被掩盖', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  const tail = 'M 216 104 C 320 118, 400 118, 504 104';
  body.push(`<path class="dia-edge dash" d="${tail}"/>`);
  body.push(easePulse(tail, 0.8, 1.6));
  body.push(arrowHead(504, 104, 1, 0));
  body.push(cap(360, 132, '最后阶段：剩余 ≤16 块 × 64 × 128 KiB = 128 MiB，短暂停拷 ≈ 2.7 ms', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 成本对比条（2 px/ms：13.4→27，133→266；尾段 2.7→5.4）
  body.push(gradCard(UID, 'cool', 36, 152, 648, 108, '#aebcd2'));
  body.push(cap(52, 174, '迁移成本（式 4）= 单向 KV ÷ 带宽 + 尾段停拷；400 Gbps = 50 GB/s；条按时间比例（2 px/ms）', { size: 10, weight: '650' }));
  body.push(cap(200, 197, '迁移全量 13.4 ms', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="210" y="188" width="21.4" height="12" rx="3" fill="#a9bfa9"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="231.4" y="188" width="5.4" height="12" rx="2" fill="url(#${UID}-seal)"/>`);
  body.push(cap(246, 198, '10.7 批量（绿）+ 2.7 停拷（朱）≈ 13.4 ms → 比 recompute 便宜约 10×', { size: 8.5 }));
  body.push(cap(200, 219, '只暴露尾段 2.7 ms', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="210" y="210" width="5.4" height="12" rx="2" fill="url(#${UID}-seal)"/>`);
  body.push(cap(224, 220, '批量完全被 decode 掩盖时，比值约 49×', { size: 8.5 }));
  body.push(cap(200, 241, 'recompute 133 ms', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="210" y="232" width="266" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(484, 242, '同 T 对照', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(274, '单向传输，与 §2 往返 swap 差因子 2，场景不可互换；迁移不丢已生成 token —— 这是「迁移优于抢占重算」的定量依据（跨实例场景）'));
  body.push(cap(36, 318, '策略：Balanced 负载差收敛才迁 / Defrag 高低负载配对整理碎片；实测尾延迟改善一个数量级、高优先级至多快 1.5×、同尾延迟至多省 36% 成本（摘要）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 334, 'README 补充：对照按队列长度负载均衡，TTFT 均值 / P99 至多 4.6× / 9.1×、P99 TBT 改善 15%；编排归 8.5，KV 传输硬件归 8.3', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 348, body, { label: 'Llumnix 在线迁移：源实例边 decode 边把 KV 拷到目的实例，批量 10.7 毫秒被计算掩盖，最后 16 块停拷 2.7 毫秒；合计 13.4 毫秒比 recompute 133 毫秒便宜约 10 倍' }).svg();
}

/* ============================================================
 * 4.2 §5（afterHeading）— SGLang 九策略两族 + HRRN 响应比 + UNIBOOST 衰减
 * HRRN：A 9.77 / B 2.44 / C 0.98 / D 0；UNIBOOST：0.278 / 0.075 / 1.7e-4 s
 * ============================================================ */
function sglangPolicies() {
  const UID = 'i4o';
  const body = [];
  body.push(gradDefs(UID, [['ca', '#f7edde', '#f0e1c8'], ['cg', '#eef1f4', '#e2e7ec'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'SGLang 九种准入策略分两族：CacheAware 先看前缀命中，CacheAgnostic 不依赖匹配结果', { size: 12, color: 'var(--ink-soft)' }));

  // 左：CacheAware 5
  body.push(gradCard(UID, 'ca', 36, 52, 316, 158, '#cbb98d'));
  body.push(cap(52, 74, 'CacheAware 族（先做前缀匹配）', { size: 11, weight: '650' }));
  [['LPM', '命中越长越先跑 → 命中率最大化'], ['DFS_WEIGHT', 'radix 树 DFS 权重序 → 命中率最优'], ['HRRN', '响应比降序 → 命中率 + 防饥饿'], ['SHORTEST_PREFILL_FIRST', '未缓存工作量升序 → 平均 TTFT'], ['UNIBOOST', '虚拟到达时间升序 → 尾延迟感知']].forEach(([n, d], i) => {
    const y = 92 + i * 23;
    body.push(cap(52, y, n, { mono: true, size: 8.5, weight: '650' }));
    body.push(cap(186, y, d, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  // 右：CacheAgnostic 4
  body.push(gradCard(UID, 'cg', 368, 52, 316, 158, '#aebcd2'));
  body.push(cap(384, 74, 'CacheAgnostic 族（不看匹配）', { size: 11, weight: '650' }));
  [['FCFS', '到达序（可叠 priority）→ 公平基线'], ['LOF', 'max_new_tokens 降序 → 长输出先跑'], ['RANDOM', '随机 shuffle → 实验基线'], ['ROUTING_KEY', 'running 批中 key 频次降序 → 同 key 亲和']].forEach(([n, d], i) => {
    const y = 92 + i * 23;
    body.push(cap(384, y, n, { mono: true, size: 8.5, weight: '650' }));
    body.push(cap(470, y, d, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(384, 196, '旧文档五项（LPM/DFS/FCFS/LOF/RANDOM）已是子集', { size: 8, color: 'var(--ink-faint)' }));

  // 左下：HRRN 响应比增量条（16 px/单位）
  body.push(gradCard(UID, 'cg', 36, 226, 316, 118, '#aebcd2'));
  body.push(cap(52, 248, 'HRRN 响应比增量（式 5，processed=100000）', { size: 9.5, weight: '650' }));
  [['A · U=1024', 9.77], ['B · U=4096', 2.44], ['C · U=1024', 0.98], ['D · 新到', 0]].forEach(([lab, v], i) => {
    const y = 260 + i * 19;
    body.push(cap(130, y + 10, lab, { mono: true, size: 8, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="140" y="${y}" width="${Math.max(2, v * 16)}" height="12" rx="3" fill="${i === 0 ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(140 + Math.max(2, v * 16) + 6, y + 10, v.toFixed(2), { mono: true, size: 8, color: i === 0 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(52, 338, '序 A > B > C > D；A/C 同 U 保持 FCFS 相对序（命题 3）', { size: 8, color: 'var(--ink-faint)' }));

  // 右下：UNIBOOST boost 衰减条（600 px/s）
  body.push(gradCard(UID, 'ca', 368, 226, 316, 118, '#cbb98d'));
  body.push(cap(384, 248, 'UNIBOOST 虚拟提前量 b（式 6，默认参数）', { size: 9.5, weight: '650' }));
  [['U=100', 0.278], ['U=1000', 0.075], ['U=10000', 0.00017]].forEach(([lab, v], i) => {
    const y = 262 + i * 22;
    body.push(cap(446, y + 10, lab, { mono: true, size: 8, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.2).toFixed(2)}" x="456" y="${y}" width="${Math.max(2, v * 600)}" height="12" rx="3" fill="url(#${UID}-warm)"/>`);
    body.push(cap(456 + Math.max(2, v * 600) + 6, y + 10, `${v} s`, { mono: true, size: 8 }));
  });
  body.push(cap(384, 338, '长作业 b→0 保持 FCFS 位、永不饿死；b(0) 发散，源码 max(U,1) 兜底', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(358, ['两个公共机制：共享未缓存前缀的请求暂时压到队尾，等 leader 先把前缀算进缓存', 'waiting 超阈值时只在窗口 64 内做匹配（bounded LPM），控制每步匹配开销']));
  body.push(cap(36, 416, 'HRRN 用 token 时钟不依赖墙钟：waited/U = 等待秒数 ÷ 估计 prefill 时间（吞吐恒定时），多 rank 下排序天然一致', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 432, '防饥饿：新到者从响应比 1 起步，不能立即插到已大于 1 的等待请求前面；U 更小者 aging 更快，等待足够久可反超', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 446, body, { label: 'SGLang 九策略两族：CacheAware 五种看前缀命中，CacheAgnostic 四种不看；HRRN 响应比增量 A 9.77 B 2.44 C 0.98 D 0，UNIBOOST 提前量随工作量衰减到零，长请求不饿死' }).svg();
}

/* ============================================================
 * 4.3 §1（block 0）— stall 时间线：不开 vs 开 chunked prefill
 * T=32768 prefill 781ms 独占 → TBT 尖刺 52×；c_chunk=512 → 混合 20/21ms
 * 上排按时间比例 0.6 px/ms；下排混合 iteration 等宽示意（标注时长）
 * ============================================================ */
function stallTimeline() {
  const UID = 'i4g';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '长 prefill 独占一个 iteration → 同批 decode 的 TBT 尖刺 52 倍；切 chunk 混批后 TBT 有界（8B @H100 · B_D=64）', { size: 12, color: 'var(--ink-soft)' }));

  /* ---- 不开（按时间比例 0.6 px/ms：781→469，15→9） ---- */
  body.push(zone({ x: 36, y: 44, w: 648, h: 100, label: '不开 chunked prefill：T=32768 prompt 到达，prefill 独占 781 ms（峰值下界；条按时间比例）' }));
  body.push(`<g class="sig-bar" style="--i:0"><rect x="52" y="76" width="469" height="26" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.1"/></g>`);
  body.push(cap(286, 93, 'prefill 独占 781 ms（MFU=0.5 → 1.56 s）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect x="525" y="76" width="9" height="26" rx="2" fill="var(--ink)"/>`);
  body.push(`<rect x="538" y="76" width="9" height="26" rx="2" fill="var(--ink)"/>`);
  body.push(`<line class="dia-edge" x1="534" y1="102" x2="560" y2="116"/>`);
  body.push(cap(566, 120, 'decode 各 15 ms', { size: 8.5 }));
  body.push(cap(52, 126, '64 条 decode 的 TBT：', { size: 9.5 }));
  body.push(cap(286, 126, '781 ms（尖刺 ≈52×）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  /* ---- 开（等宽示意，每格标注时长） ---- */
  body.push(zone({ x: 36, y: 156, w: 648, h: 118, tone: 'seal', label: '开 chunked prefill：c_chunk=512 → 64 个 chunk，每 iteration 捎带全部 64 条 decode（等宽示意）' }));
  const mixed = [[52, '混合₁', '20 ms'], [172, '混合₂', '20 ms'], [352, '混合₆₄', '21 ms']];
  mixed.forEach(([x, lab, dur], i) => {
    body.push(`<g class="sig-cell" style="--i:${(i * 0.4).toFixed(1)}"><rect x="${x}" y="188" width="112" height="13" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/></g>`);
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.4).toFixed(1)}"><rect x="${x}" y="203" width="112" height="13" rx="3" fill="var(--ink)"/></g>`);
    body.push(cap(x + 56, 198, 'chunk 512 tok', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(cap(x + 56, 213, 'decode 64×1 tok', { size: 7.5, anchor: 'middle', color: 'var(--paper-raised)' }));
    body.push(cap(x + 56, 232, `${lab} ${dur}`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(312, 207, '⋯', { size: 12, anchor: 'middle' }));
  body.push(`<rect x="472" y="188" width="80" height="28" rx="4" fill="var(--paper-raised)" stroke="#c6c0af" stroke-width="1.1"/>`);
  body.push(cap(512, 206, 'decode 15 ms', { size: 8.5, anchor: 'middle' }));
  body.push(cap(512, 232, 'prefill 完成', { size: 8, anchor: 'middle' }));
  body.push(cap(568, 198, '每个 iteration 都产出', { size: 8.5 }));
  body.push(cap(568, 211, '1 token/序列 →', { size: 8.5 }));
  body.push(cap(568, 224, 'TBT = iteration 时长', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 256, 'TBT：20 / 20 / ⋯ / 21 / 15 ms —— 尖刺从 52× 压到 ≈1.4×（命题 2：stall-free 的 TBT 上界 = 最大 iteration 步时）', { size: 9 }));

  body.push(sealCallout(290, '机制：batch 是执行的原子单位，批内所有序列共享 iteration 时长（1.1 命题 1）—— T=4096 的 prefill 66.5 ms 已是 4.4× 尖刺，不是极端长度专利'));
  body.push(cap(36, 334, '两手合起来才 stall-free：chunking 给单 iteration 非 decode 工作量封顶 + 混合批保证 decode 每步产出；非抢占 —— 只改分批粒度', { size: 9.5 }));
  body.push(cap(36, 352, '尖刺按逐间隔 TBT 样本度量，不是请求级 TPOT 均值 —— 均值被几百个正常间隔稀释，尖刺看不见（1.1 坑注）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 366, body, { label: 'stall 时间线对照：不开 chunk 时长 prefill 独占迭代使 decode TBT 尖刺 52 倍，开 chunk 后每个混合迭代都带全部 decode，TBT 等于约 20 毫秒的步时' }).svg();
}

/* ============================================================
 * 4.3 §2（block 1）— 混合批 shape + piggyback
 * X[576,4096]；GEMM max(8.7,4.8)=8.7ms；attention 10.3ms；iteration 20.0ms
 * piggyback 省 3.9ms；B_D<317；三相条 24px/ms
 * ============================================================ */
function mixedBatchShape() {
  const UID = 'i4h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['x', '#f7edde', '#f0e1c8'], ['gemm', '#eef1f4', '#e2e7ec'], ['attn', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '混合批（c_chunk=512 + B_D=64）：GEMM 按 token 合批、attention 逐序列 —— decode 捎带权重读', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'x', 36, 88, 150, 64, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="111" y="114" text-anchor="middle" font-size="12.5">X [576, 4096]</text>`);
  body.push(`<text class="dia-sub" x="111" y="134" text-anchor="middle" font-size="8.5">512 prefill 行 + 64 decode 行</text>`);
  const X = { id: 'X', x: 36, y: 88, w: 150, h: 64, right: [186, 120], left: [36, 120], bottom: [111, 152], top: [111, 88] };
  nodes.push(X);

  body.push(gradCard(UID, 'gemm', 250, 52, 260, 56, '#aebcd2'));
  body.push(`<text class="dia-title" x="380" y="74" text-anchor="middle" font-size="12">QKV/O 投影 + FFN GEMM</text>`);
  body.push(`<text class="dia-sub" x="380" y="92" text-anchor="middle" font-size="8.5">576 行全部合批 · 权重读一遍 W = 16.1 GB</text>`);
  const G = { id: 'G', x: 250, y: 52, w: 260, h: 56, right: [510, 80], left: [250, 80] };
  nodes.push(G);
  body.push(edge(X, G, { nodes, portFrom: X.right, portTo: G.left, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'xg' }));
  body.push(arrowHead(G.left[0], G.left[1], 1, 0));
  body.push(cap(524, 70, 'GEMM 相：max(2N×576/F, W/BW)', { mono: true, size: 8.5 }));
  body.push(cap(524, 84, '= max(8.7, 4.8) = 8.7 ms', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(524, 98, 'compute-bound · decode 64 行搭', { size: 8.5 }));
  body.push(cap(524, 111, '同一次权重读 —— piggyback', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 250, y: 128, w: 434, h: 132, label: 'attention 相：逐序列拆开 —— 形状异构，padding 合批白算' }));
  const CA = node({ id: 'CA', x: 266, y: 158, w: 200, h: 48, role: 'attn', title: 'prefill chunk', sub: 'Q[512,32,128] × KV[c+512,8,128]', mono: true, titleSize: 11, subSize: 8 });
  const DA = node({ id: 'DA', x: 486, y: 158, w: 182, h: 48, role: 'attn', title: 'decode 序列 ×64', sub: 'Q[1,32,128] × 自己 KV[T̄ᵢ,8,128]', mono: true, titleSize: 11, subSize: 8 });
  [CA, DA].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(X, CA, { nodes, portFrom: X.bottom, portTo: CA.left, pulse: true, dur: 1.5, delay: 0.5, uid: UID, eid: 'xa' }));
  body.push(arrowHead(CA.left[0], CA.left[1], 1, 0));
  body.push(cap(266, 224, 'causal mask · varlen / paged kernel（3.1）', { size: 8.5 }));
  body.push(cap(486, 224, '各读各的 KV，不可共享', { size: 8.5 }));
  body.push(cap(266, 238, 'decode KV 读 64×0.537 GB = 34.4 GB → 10.3 ms（memory-bound）', { size: 8.5 }));
  body.push(cap(266, 250, 'chunk 自 attn 0.07 ms + decode attn 计算 0.14 ms，可忽略', { size: 8.5 }));

  // 三相条：24px/ms（比例一致）
  body.push(cap(52, 272, 'iteration ≈ GEMM 相 + attention 相 + τ_oh（式 2 两相集中模型；条按时间比例 24 px/ms）：', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0.2"><rect class="dia-bar dia-bar-ink" x="52" y="280" width="209" height="16" rx="3"/></g>`);
  body.push(cap(156, 292, 'GEMM 8.7 ms', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect class="dia-bar dia-bar-warm" x="264" y="280" width="247" height="16" rx="3"/></g>`);
  body.push(cap(387, 292, 'attention 10.3 ms', { size: 8.5, anchor: 'middle' }));
  body.push(`<g class="sig-bar" style="--i:0.8"><rect class="dia-bar dia-bar-seal" x="514" y="280" width="24" height="16" rx="3"/></g>`);
  body.push(cap(546, 292, 'τ_oh 1 ms', { mono: true, size: 9 }));
  body.push(cap(36, 312, 'iteration ≈ 8.7 + 10.3 + 1(τ_oh) = 20.0 ms = TBT（对比不切 781 ms 尖刺）', { mono: true, size: 9 }));

  // piggyback 边际面板
  body.push(gradCard(UID, 'x', 36, 326, 648, 62, '#cbb98d'));
  body.push(cap(52, 348, 'piggyback 边际成本：混合 20.0 − 纯 prefill 8.8 = 11.2 ms < 独立 decode 15.1 ms → 省 ≈3.9 ms', { size: 9.5, weight: '650' }));
  body.push(cap(52, 366, '主项 = 摊掉的权重读 4.8 − 1.0 = 3.8 ms；节省为正条件 B_D < WF/(2N_act·BW) ≈ 317（B_D=512 时边际反贵 2.9 ms）', { size: 9 }));
  body.push(cap(52, 382, '但 stall-free 延迟收益仍在：吞吐节省有条件，延迟有界无条件', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sealCallout(402, 'attention 相地板随 B_D 抬：64 → 119（容量上限）KV 读 34.4 → 63.9 GB、10.3 → 19.1 ms —— decode-maximal 也有吞吐-延迟权衡'));
  body.push(cap(36, 446, '操作点取多大 B_D 由 TBT SLO 反推；式 (2) 对 B_D 同样单调，§3 的区间代数原样适用', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 460, body, { label: '混合批数据流：576 行 token 矩阵 GEMM 全合批权重读一遍，attention 拆成 chunk 与 64 条 decode 各算各的；三相时间合计 20 毫秒，decode 搭权重读便车省 3.9 毫秒' }).svg();
}

/* ============================================================
 * 4.3 §3（afterHeading）— chunk size 可行区间 + 权衡表
 * 下界 74（attention 硬）/ 594（开销）/ 512（教学）；上界 2485（50ms SLO）
 * 权衡表：64→1338/16.1；128→1037/16.1；512→845/20.0；2048→797/43.4；8192→785/144.1
 * ============================================================ */
function chunkTradeoff() {
  const UID = 'i4p';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'chunk 切多小才够、切多小又太碎：上界来自 TBT SLO，下界来自效率 —— 可行区间约 [512, 2485]', { size: 12, color: 'var(--ink-soft)' }));

  // 区间轴（线性 0..2600 → x 60..676，0.237 px/token）
  const AX = (c) => 60 + c * 0.237;
  body.push(`<line class="dia-edge strong" x1="60" y1="88" x2="676" y2="88"/>`);
  body.push(arrowHead(676, 88, 1, 0));
  body.push(cap(676, 126, 'c_chunk (token)', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect x="${AX(512)}" y="80" width="${AX(2485) - AX(512)}" height="16" rx="4" fill="url(#${UID}-ok)" stroke="#a9bfa9" stroke-width="0.9"/>`);
  [[74, '硬下界 74', '#c9c4b8', 110, 'middle'], [512, '教学工作点 512', 'var(--seal)', 126, 'middle'], [594, '开销下界 ≈594', '#cbb98d', 110, 'middle'], [2485, 'SLO 上界 2485', '#a9bfa9', 110, 'end']].forEach(([c, lab, col, dy, anchor]) => {
    body.push(`<line class="dia-edge strong" x1="${AX(c)}" y1="76" x2="${AX(c)}" y2="100"/>`);
    body.push(`<circle cx="${AX(c)}" cy="88" r="3.4" fill="${col}"/>`);
    body.push(cap(AX(c) + (anchor === 'end' ? 4 : 0), dy, lab, { mono: true, size: 8.5, anchor, color: c === 512 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(400, 64, '50 ms SLO → 上界 2485（式 6 估 2489）；下界含自 attention 完整解 ≈588', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(368, 144, '区间可以为空：SLO 收紧到 20 ms → 上界 510 < 512，chunked prefill 独力无解 → PD 分离（8.2）/ 抢占（4.2）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 权衡表双列条（总时长 0.22 px/ms；TPOT 1.15 px/ms，各列内比例一致）
  body.push(gradCard(UID, 'cool', 36, 150, 648, 148, '#aebcd2'));
  body.push(cap(52, 172, '权衡表（T=32768）：总时长随 chunk 变大而降（效率），TPOT 随之而涨（stall）', { size: 10, weight: '650' }));
  body.push(cap(250, 190, 'prefill 总时长（纯 prefill，0.22 px/ms）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(560, 190, '混合 iteration TPOT（1.15 px/ms）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  const rows = [[64, 1338, 16.1], [128, 1037, 16.1], [512, 845, 20.0], [2048, 797, 43.4], [8192, 785, 144.1]];
  rows.forEach(([c, tot, tpot], i) => {
    const y = 200 + i * 19;
    const hot = c === 512;
    body.push(cap(66, y + 10, `c=${c}`, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : undefined, weight: hot ? '650' : undefined }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="110" y="${y}" width="${tot * 0.22}" height="12" rx="3" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(110 + tot * 0.22 + 6, y + 10, `${tot} ms`, { mono: true, size: 8 }));
    body.push(`<rect class="sig-bar" style="--i:${(0.1 + i * 0.15).toFixed(2)}" x="470" y="${y}" width="${tpot * 1.15}" height="12" rx="3" fill="${tpot > 50 ? 'url(#' + UID + '-seal)' : '#aebcd2'}"/>`);
    body.push(cap(470 + tpot * 1.15 + 6, y + 10, `${tpot} ms`, { mono: true, size: 8, color: tpot > 50 ? 'var(--seal-deep)' : undefined }));
  });

  body.push(sealCallout(312, ['attention FLOPs 守恒（命题 1，固定 284.5 ms）—— 效率损失不在多算，在前缀 KV 反复读', 'c=512 重读 135 GB，c=64 重读 1097 GB；chunk 减半，重读翻倍（式 4）']));
  body.push(cap(36, 370, 'TTFT 也付保费：781 → 845 ms（+8%，c=512 纯 prefill）；两个 SLO 都紧时联立求解（排队成分归 1.3）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 386, 'c=64/128 的 TPOT 同为 16.1 ms，因 GEMM 还在权重读地板下（c_chunk + B_D < 317）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: 'chunk size 可行区间 512 到 2485：attention 硬下界 74、开销下界 594、SLO 上界 2485；权衡表总时长随 chunk 增大而降、TPOT 而涨；FLOPs 守恒，损失在前缀 KV 重读' }).svg();
}

/* ============================================================
 * 4.3 §4（block 2）— DP all-reduce MIN：组预算取最紧 rank
 * rank1 50ms / rank2 40ms → MIN 40ms；c=8192→q=1012、c=65536→q=400
 * ============================================================ */
function dpQuotaMin() {
  const UID = 'i4i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['rank', '#f7edde', '#f0e1c8'], ['min', '#eef1f4', '#e2e7ec'], ['sol', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'DeepInfer compute-quota × DP all-reduce MIN：组预算取最紧的 rank —— 同预算、不同前缀、解出不同 chunk', { size: 12, color: 'var(--ink-soft)' }));

  const R1 = node({ id: 'R1', x: 36, y: 64, w: 184, h: 56, role: 'data', title: 'rank 1', sub: '本地 quota 50 ms · c = 8192', mono: true, titleSize: 12.5, subSize: 9 });
  const R2 = node({ id: 'R2', x: 36, y: 150, w: 184, h: 56, role: 'data', title: 'rank 2', sub: '本地 quota 40 ms · c = 65536', mono: true, titleSize: 12.5, subSize: 9 });
  const MIN = node({ id: 'MIN', x: 282, y: 104, w: 160, h: 62, role: 'op', title: 'all-reduce MIN', sub: '组预算 = 40 ms', mono: true, titleSize: 12.5, subSize: 9.5 });
  const SOL = node({ id: 'SOL', x: 502, y: 104, w: 182, h: 62, role: 'proj', title: '各按 40 ms 解式 (8)', sub: 'q* = 正根 · 向下取整 · cap 32768', titleSize: 11.5, subSize: 8.5 });
  [R1, R2, MIN, SOL].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(R1, MIN, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'r1' }));
  body.push(arrowHead(MIN.left[0], MIN.left[1], 1, 0));
  body.push(edge(R2, MIN, { nodes, pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: 'r2' }));
  body.push(arrowHead(MIN.left[0], MIN.left[1], 1, 0));
  body.push(edge(MIN, SOL, { nodes, pulse: true, dur: 1.3, delay: 0.8, uid: UID, eid: 'ms' }));
  body.push(arrowHead(SOL.left[0], SOL.left[1], 1, 0));

  const Q1 = node({ id: 'Q1', x: 502, y: 200, w: 182, h: 36, role: 'attn', title: 'c=8192 → q = 1012', mono: true, titleSize: 11.5 });
  const Q2 = node({ id: 'Q2', x: 502, y: 252, w: 182, h: 36, role: 'attn', title: 'c=65536 → q = 400', mono: true, titleSize: 11.5 });
  [Q1, Q2].forEach((n) => { nodes.push(n); body.push(n.svg); });
  body.push(edge(SOL, Q1, { nodes, portFrom: SOL.bottom, portTo: Q1.top, pulse: true, dur: 1.1, delay: 1.3, uid: UID, eid: 'q1' }));
  body.push(arrowHead(Q1.top[0], Q1.top[1], 0, 1));
  // Q2 走右侧外绕，避免竖线穿过 Q1 卡
  const q2p = 'M 684 135 H 696 V 270 H 684';
  body.push(`<path class="dia-edge" d="${q2p}"/>`);
  body.push(easePulse(q2p, 1.6, 1.6));
  body.push(arrowHead(684, 270, -1, 0));

  body.push(gradCard(UID, 'rank', 36, 216, 400, 92, '#cbb98d'));
  body.push(cap(52, 238, '为什么必须 MIN：', { size: 10, weight: '650' }));
  body.push(cap(52, 256, 'attention 各 rank 本地算；FFN/MoE 集合通信每步同步 →', { size: 9 }));
  body.push(cap(52, 272, '墙钟由最慢 rank 决定。预算宽的 rank 取大 chunk 会超装，', { size: 9 }));
  body.push(cap(52, 288, '全组等它 —— MIN 把组预算缩到最紧 rank 的容许', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sealCallout(322, '同步步时 = max(各 rank 实际步时) ≤ 预算（保守界）—— MIN 缩的是预算，不是直接缩 q；q 的缩减由式 (8) 逐 rank 完成'));
  body.push(cap(36, 366, '代价：有余裕的 rank 利用不足；缓解 = prefill 四长度档（<16K…≥256K）各设 quota cap，按上轮份额重分配（doc L137）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 382, '完整负载均衡分析归 7.4；quota 是每步消耗品：解出的 q 让这一步时间成本贴着预算走（doc L139 按剩余 quota pull work）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 396, body, { label: 'DP 组时间预算：两个 rank 本地 quota 经 all-reduce MIN 取最紧 40 毫秒，各 rank 按组预算解二次成本模型，前缀长的解出更小 chunk，同步步时有界' }).svg();
}

/* ============================================================
 * 4.3 §6（afterHeading）— 静态 chunk 漂出 SLO vs 动态 q(c)
 * 2048：43.4→60.9→67.6 ms vs 50ms；q(c)/q(0)≈0.47；c_hi 2485→1673
 * ============================================================ */
function dynamicChunk() {
  const UID = 'i4q';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '静态 chunk 会随前缀变长漂出 SLO；动态化 = 固定目标步时，把 chunk token 数解成前缀 c 的函数', { size: 12, color: 'var(--ink-soft)' }));

  // 左：固定 2048 的步时漂移（1.9 px/ms；50ms SLO 线 = 95px）
  body.push(gradCard(UID, 'bad', 36, 52, 316, 150, '#cf9d92'));
  body.push(cap(52, 74, '固定 c_chunk=2048：步时漂移（式 2）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  [['首 iteration', 43.4], ['c=24576', 60.9], ['末 chunk c=30720', 67.6]].forEach(([lab, v], i) => {
    const y = 88 + i * 26;
    body.push(cap(160, y + 11, lab, { mono: true, size: 8, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="170" y="${y}" width="${v * 1.9}" height="14" rx="3" fill="${v > 50 ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(344, y + 11, `${v} ms`, { mono: true, size: 8, anchor: 'end', color: v > 50 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(`<line x1="${170 + 50 * 1.9}" y1="82" x2="${170 + 50 * 1.9}" y2="164" stroke="var(--seal-deep)" stroke-width="1.2" stroke-dasharray="4 3"/>`);
  body.push(cap(170 + 50 * 1.9, 176, '50 ms SLO', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 192, '开头合规的 chunk size 在 prompt 中段漂出 SLO（条按时间比例）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：动态 q(c) 收缩（比例 0.47）
  body.push(gradCard(UID, 'ok', 368, 52, 316, 150, '#a9bfa9'));
  body.push(cap(384, 74, '动态 q(c)：chunk 应缩到约一半（式 9）', { size: 10.5, weight: '650' }));
  body.push(cap(470, 99, 'q(0)', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="480" y="90" width="180" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(470, 123, 'q(32768)', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="480" y="114" width="84.6" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(572, 125, '比值 ≈ 0.47', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 150, '每 token 成本：参数项 15.2 μs 不变，前缀 attention 项随 c 涨', { size: 8.5 }));
  body.push(cap(384, 166, 'c=32768 时合计 32.5 μs，是首 chunk 的 2.1 倍', { size: 8.5 }));
  body.push(cap(384, 192, '上界也随 c 降：c_hi 2485（c=0）→ 1673（c=24576）', { size: 8, color: 'var(--ink-faint)' }));

  // 三条路线 chips
  [['DeepInfer：固定时间预算，解完整二次式（§4）', 36], ['vLLM：adaptive threshold 按预算/请求数调', 252], ['Sarathi：动态 chunking 开关（研究侧）', 468]].forEach(([t, x]) => {
    body.push(gradCard(UID, 'cool', x, 216, 206, 34, '#aebcd2', 8));
    body.push(cap(x + 103, 237, t, { size: 7.8, anchor: 'middle' }));
  });

  body.push(sealCallout(264, ['共性：chunk size 是运行时变量，不是编译期常量；quota 是策略（给多少时间），二次求解是机制（装多少 token）', '调 SLO 只动 quota 数值，求解器与 kernel 栈不动 —— 策略变更不触发机制重验证']));
  body.push(cap(36, 322, 'prefix caching 交互：命中缩减有效 c —— 前缀 8192 命中一半，50 ms 预算的解从 1260 涨到 1412（+12%）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 338, '投机 verify 与 PD 分离的交互见 4.4 / 8.2：verify 成本与 chunking 计算结构相同，区间为空时 PD 分离从根上消除干扰', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 352, body, { label: '静态 chunk 2048 步时从 43.4 漂到 67.6 毫秒超出 50 毫秒 SLO；动态 q(c) 把 chunk 缩到约一半，三条路线 DeepInfer 二次求解、vLLM 自适应阈值、Sarathi 动态开关' }).svg();
}

/* ============================================================
 * 4.4 §1（block 0）— 一轮 draft-verify（γ=4）+ 接受
 * α=0.8 c=0.1：E[N_tok]=3.36、E[K]=2.36、F=2.40；verify 计算仅 1.7%
 * ============================================================ */
function draftVerifyRound() {
  const UID = 'i4j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['draft', '#f7edde', '#f0e1c8'], ['verify', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '一轮 draft-verify（γ=4 · α=0.8 · c=0.1）：便宜模型串行猜 4 个，target 一次前向并行验 5 个位置', { size: 12, color: 'var(--ink-soft)' }));

  // draft
  body.push(zone({ x: 36, y: 44, w: 648, h: 80, label: 'draft：M_q（0.8B）串行猜 γ=4 个 token，每步 ≈ c·T（便宜但只能串行）' }));
  const ds = [['x₁', 'x₁ ~ q(·|prefix)'], ['x₂', 'x₂ ~ q(·|prefix,x₁)'], ['x₃', 'x₃ ~ q(·|prefix,x₁,x₂)'], ['x₄', 'x₄ ~ q(·|prefix,x₁..x₃)']].map(([id, title], i) => {
    const n = node({ id, x: 52 + i * 158, y: 74, w: 142, h: 36, role: 'data', title, mono: true, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(ds[i], ds[i + 1], { nodes, pulse: true, dur: 1, delay: i * 0.3, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(ds[i + 1].left[0], ds[i + 1].left[1], 1, 0));
  }

  // verify
  body.push(zone({ x: 36, y: 136, w: 648, h: 92, label: 'verify：M_p（8B）一次前向打 γ+1=5 个位置（prefill 形态 · 权重仍只读一遍 ≈ T）' }));
  body.push(cap(52, 172, '输入 [prefix, x₁, x₂, x₃, x₄] → 输出 5 个位置分布 p₁..p₅（p₅ = bonus 位）', { mono: true, size: 9.5 }));
  const ps = [1, 2, 3, 4, 5].map((k, i) => {
    const title = k === 1 ? 'p1(·|prefix)' : `p${k}(·|prefix,x1..x${k - 1})`;
    const n = node({ id: `p${k}`, x: 52 + i * 126, y: 176, w: 110, h: 36, role: 'attn', title, mono: true, titleSize: k === 1 ? 9.5 : 8.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge([360, 124], [360, 136], { pulse: true, dur: 0.8, delay: 1.0, uid: UID, eid: 'dv' }));
  body.push(arrowHead(360, 136, 0, 1));

  // accept
  body.push(zone({ x: 36, y: 240, w: 648, h: 92, label: 'accept：逐位比 pᵢ 与 qᵢ —— 接受前 n 个，第 n+1 位从 p（或残差）采样（示意 n=3）' }));
  const acc = [
    [52, '接受 ✓', 'var(--seal-wash)', 'var(--seal)', 0.3],
    [178, '接受 ✓', 'var(--seal-wash)', 'var(--seal)', 0.6],
    [304, '接受 ✓', 'var(--seal-wash)', 'var(--seal)', 0.9],
    [430, '拒绝 → 残差采样', '#f3ecdc', '#cbb98d', 1.2],
    [556, 'bonus 位不用', 'none', 'var(--rule)', null],
  ];
  acc.forEach(([x, lab, fill, stroke, lit], i) => {
    const inner = `<rect x="${x}" y="270" width="112" height="30" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="1.1"${i === 4 ? ' stroke-dasharray="3 3"' : ''}/>` +
      `<text class="dia-sub dia-mono" x="${x + 56}" y="289" text-anchor="middle" font-size="9" fill="var(--ink)">${lab}</text>`;
    body.push(lit !== null ? `<g class="sig-cell" style="--i:${lit}">${inner}</g>` : inner);
  });
  body.push(cap(52, 320, '产出 = n 个 draft token + 1 个 target token（n≤γ）· 接受规则 min(1, p/q) + 残差 norm(max(0, p−q)) → 输出分布严格 = p（命题 1，任意 q）', { size: 9 }));

  // 底部指标 chips + callout
  [['E[N_tok] = 3.36 token/轮（含 bonus，式 5）', 36], ['E[K] = 2.36 被接受（式 6 = DSpark accepted）', 252], ['F = 3.36/1.4 = 2.40 → 墙钟降到 42%', 468]].forEach(([t, x]) => {
    body.push(gradCard(UID, 'ok', x, 348, 206, 34, '#a9bfa9', 8));
    body.push(cap(x + 103, 369, t, { size: 7.8, anchor: 'middle' }));
  });
  body.push(sealCallout(396, 'verify 5 token 计算仅 0.087 ms（4.97 ms 步时下界的 1.7%）→ 并行 verify 几乎不增墙钟；两种计数恒差 1（那个 target token）'));
  body.push(cap(36, 440, '最优 γ=6（F≈2.47）：分子随 γ 饱和、分母线性涨；存在 γ 使 F>1 当且仅当 α>c（命题 3）—— c≈0 路线（n-gram/检索）低 α 也正收益', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 454, body, { label: '一轮投机解码：draft 模型串行猜四个 token，target 一次前向并行验证五个位置，逐位拒绝采样接受前缀并在首个错误处残差重采样，期望产出 3.36 个 token，加速 2.40 倍' }).svg();
}

/* ============================================================
 * 4.4 §2（afterHeading）— 接受 + 残差修正：3-token 实例 + TV 距离
 * p=(0.5,0.3,0.2) q=(0.4,0.4,0.2)；min=(0.4,0.3,0.2)；残差=(0.1,0,0)→(1,0,0)
 * TV=0.1 → β=0.9；恒等式 min(a,b)+max(0,a-b)=a
 * ============================================================ */
function acceptResidual() {
  const UID = 'i4r';
  const body = [];
  body.push(gradDefs(UID, [['p', '#eef1f4', '#e2e7ec'], ['q', '#f7edde', '#f0e1c8'], ['ok', '#a9bfa9', '#8fae8f'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '接受 + 残差修正为什么恰好还原 target 分布：3-token 词表最小实例（教学实例）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：分组条（160 px/概率单位）
  body.push(gradCard(UID, 'p', 36, 52, 380, 206, '#aebcd2'));
  body.push(cap(52, 74, 'p = target · q = draft · min = 接受部分 · 残差 = 拒绝后重采', { size: 9, color: 'var(--ink-faint)' }));
  const groups = [['token a', 0.5, 0.4, 0.4, 0.1], ['token b', 0.3, 0.4, 0.3, 0], ['token c', 0.2, 0.2, 0.2, 0]];
  const S = 160;
  groups.forEach(([lab, p, q, mn, res], gi) => {
    const gx = 76 + gi * 116;
    const vals = [[p, 'p'], [q, 'q'], [mn, 'min'], [res, '残差']];
    vals.forEach(([v, kind], i) => {
      const x = gx + i * 24;
      const h = Math.max(2, v * S);
      const fill = kind === 'p' ? '#aebcd2' : kind === 'q' ? '#cbb98d' : kind === 'min' ? 'url(#' + UID + '-ok)' : 'url(#' + UID + '-seal)';
      body.push(`<rect class="sig-bar" style="--i:${(gi * 0.2 + i * 0.08).toFixed(2)}" x="${x}" y="${210 - h}" width="20" height="${h}" rx="3" fill="${fill}"/>`);
      body.push(cap(x + 10, 204 - h, v.toFixed(1), { mono: true, size: 7.5, anchor: 'middle' }));
    });
    body.push(cap(gx + 46, 226, lab, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  [['p', '#aebcd2'], ['q', '#cbb98d'], ['min(p,q)', '#a9bfa9'], ['max(0,p−q)', 'var(--seal)']].forEach(([lab, c], i) => {
    const x = 60 + i * 92;
    body.push(`<rect x="${x}" y="240" width="10" height="10" rx="2" fill="${c}"/>`);
    body.push(cap(x + 14, 249, lab, { mono: true, size: 7.5 }));
  });

  // 右：恒等式 + TV + 残差归一
  body.push(gradCard(UID, 'q', 432, 52, 252, 90, '#cbb98d'));
  body.push(cap(448, 74, '关键恒等式（命题 1 核心）', { size: 10, weight: '650' }));
  body.push(cap(448, 96, 'min(a,b) + max(0, a−b) = a', { mono: true, size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(448, 116, '接受路径 + 残差路径 = target 分布，逐 token 成立', { size: 8.5 }));
  body.push(cap(448, 132, '残差归一：Z = 0.1 → p̃ = (1, 0, 0)，拒绝后必采 a', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 432, 152, 252, 106, '#a9bfa9'));
  body.push(cap(448, 174, '接受率 = 1 − 总变差距离（命题 2）', { size: 10, weight: '650' }));
  body.push(cap(448, 196, 'TV = ½Σ|p−q| = 0.1 → β = 0.9', { mono: true, size: 10.5 }));
  body.push(cap(448, 216, 'p=q → TV=0 全接受；支撑不交 → TV=1 全拒绝', { size: 8.5 }));
  body.push(cap(448, 236, '提升接受率 = 缩小 draft 与 target 的分布距离', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(272, '坑：接受规则必须作用在 softmax（及 logits processor）之后的归一化概率上；直接比 logits 或未归一化值会破坏分布保持，偏差随温度变化'));
  body.push(cap(36, 316, 'q 越接近 p，接受率越高、残差路径越少用，但输出分布始终是 p；支撑不相交时每轮只产一个 token —— 无加速但无损（1.4 采样链）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 330, body, { label: '三词表实例：target 与 draft 分布逐 token 取 min 为接受部分，正部残差归一后重采；恒等式 min 加 max 正部等于 a 保证输出分布不变；总变差 0.1 对应接受率 0.9' }).svg();
}

/* ============================================================
 * 4.4 §3（afterHeading）— capped geometric 分布 + 期望产出
 * α=0.8 γ=4：P(N=k)=0.2/0.16/0.128/0.1024，P(N=5)=0.4096；E[N]=3.36 E[K]=2.36
 * ============================================================ */
function cappedGeometric() {
  const UID = 'i4s';
  const body = [];
  body.push(gradDefs(UID, [['bar', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '一轮产出几个 token：截断几何分布（α=0.8 · γ=4）—— 前 4 位首次拒绝，第 5 位全接受 + bonus', { size: 12, color: 'var(--ink-soft)' }));

  // 分布条（280 px/概率单位）
  body.push(gradCard(UID, 'bar', 36, 52, 400, 200, '#aebcd2'));
  body.push(cap(52, 74, 'P(N_tok = k)（式 4；条按概率比例）', { size: 10, weight: '650' }));
  const probs = [[1, 0.2], [2, 0.16], [3, 0.128], [4, 0.1024], [5, 0.4096]];
  probs.forEach(([k, p], i) => {
    const x = 76 + i * 70;
    const h = p * 280;
    const hot = k === 5;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${x}" y="${216 - h}" width="44" height="${h}" rx="4" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 22, 210 - h, p.toFixed(4).replace(/0+$/, '').replace(/\.$/, ''), { mono: true, size: 8, anchor: 'middle', color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(cap(x + 22, 232, `k=${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(236, 246, 'k=5：γ 个 draft 全接受，再产一个 bonus（概率 α⁴）', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 右：期望卡片
  body.push(dualCard(UID, 'ok', 452, 52, 232, 56, '#a9bfa9', 'E[N_tok]（式 5）', '(1−α⁵)/(1−α) = 3.3616', '≈ 3.36', '含 bonus'));
  body.push(dualCard(UID, 'ok', 452, 120, 232, 56, '#a9bfa9', 'E[K] = E[N]−1（式 6）', '被接受的 draft 数', '≈ 2.36', 'DSpark accepted 计数'));
  body.push(gradCard(UID, 'bar', 452, 188, 232, 64, '#aebcd2'));
  body.push(cap(468, 210, '两个极限', { size: 10, weight: '650' }));
  body.push(cap(468, 228, 'α→1：E[N]→γ+1=5（全接受）', { mono: true, size: 8.5 }));
  body.push(cap(468, 244, 'α→0：E[N]→1（退化为普通 decode）', { mono: true, size: 8.5 }));

  body.push(sealCallout(266, ['计数注：E[N_tok] 含拒绝位重采样 / bonus；DSpark 的 accepted 是 E[K]', '3.36 对 3.29 看似接近实则差一个 target token —— 对比前先对齐计数']));
  body.push(cap(36, 324, '尾和公式：E[N] = Σ P(N≥k) = Σ α^{k-1}；「产出至少 k 个」等价于「前 k−1 个 draft 全被接受」（逐位独立 Bernoulli，i.i.d. 假设）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 338, body, { label: '截断几何分布：产出 1 到 4 个 token 的概率逐级递减，全接受加 bonus 的第五位概率 0.4096 最高；期望产出 3.36 含 bonus，被接受 draft 数 2.36，两者恒差 1' }).svg();
}

/* ============================================================
 * 4.4 §4（afterHeading）— F(γ) 最优 draft 长度 + 存在性判据
 * γ1..8：1.64/2.03/2.27/2.40/2.46/2.47/2.45/2.40；最优 γ=6
 * c=0.3→γ3 F1.55；α0.5→γ2 F1.46；反例 c0.7 γ4 F0.885
 * ============================================================ */
function speedupGamma() {
  const UID = 'i4t';
  const body = [];
  body.push(gradDefs(UID, [['bar', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '加速比 F 随 draft 长度 γ 先升后降：分子（期望产出）饱和，分母（γc+1）线性涨 —— 存在最优 γ', { size: 12, color: 'var(--ink-soft)' }));

  // F(γ) 条（80 px/单位；F=1 基线）
  body.push(gradCard(UID, 'bar', 36, 52, 430, 210, '#aebcd2'));
  body.push(cap(52, 74, 'F(γ)（式 8，α=0.8 · c=0.1；条按倍数比例）', { size: 10, weight: '650' }));
  const fs = [1.64, 2.03, 2.27, 2.40, 2.46, 2.47, 2.45, 2.40];
  fs.forEach((f, i) => {
    const x = 66 + i * 49;
    const h = f * 62;
    const hot = i === 5;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${x}" y="${228 - h}" width="34" height="${h}" rx="4" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 17, 228 - h + 12, f.toFixed(2), { mono: true, size: 8, anchor: 'middle', color: hot ? 'var(--paper-raised)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
    body.push(cap(x + 17, 244, `γ=${i + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(`<line x1="56" y1="${228 - 62}" x2="460" y2="${228 - 62}" stroke="var(--seal-deep)" stroke-width="1" stroke-dasharray="4 3"/>`);
  body.push(cap(460, 162, 'F=1', { mono: true, size: 7.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(250, 258, '虚线 F=1（不加速）；最优 γ=6，F≈2.47；γ=4 的 2.40 已接近最优', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 右：成本比 / 接受率灵敏度
  body.push(gradCard(UID, 'warm', 482, 52, 202, 100, '#cbb98d'));
  body.push(cap(498, 74, 'draft 越贵，最优 γ 越小', { size: 10, weight: '650' }));
  body.push(cap(498, 96, 'c=0.3（draft 2.4B）：', { mono: true, size: 8.5 }));
  body.push(cap(498, 112, '最优 γ=3，F≈1.55', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(498, 132, 'α=0.5、c=0.1：', { mono: true, size: 8.5 }));
  body.push(cap(498, 148, '最优 γ=2，F≈1.46', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'bar', 482, 162, 202, 100, '#aebcd2'));
  body.push(cap(498, 184, 'c≈0 的极限（查表/检索）', { size: 10, weight: '650' }));
  body.push(cap(498, 206, 'F → (1−α^{γ+1})/(1−α)', { mono: true, size: 9 }));
  body.push(cap(498, 224, '上界 1/(1−α)，低 α 也正收益', { size: 8.5 }));
  body.push(cap(498, 244, 'n-gram 实测：α≈0.2、γ=3 → 1.25×', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(sealCallout(276, ['量词不可省：α>c 只保证「存在加速的 γ」—— c=0.7、γ=4 时 F=0.885<1（draft 太贵）', '但 γ=1 仍给 1.06>1；固定 γ 的判据是式 (9) 的逐项和，未必等价于 α>c']));
  body.push(cap(36, 334, '前提：verify γ+1 个 token 不增墙钟（算力有富余）；大 batch / 短上下文下前提失效，F 须按真实 verify 成本重算（§6）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 350, '实测 T5-XXL 2–3× 与式 (8) 量级一致；c≈0 路线即使 α 低也有正收益（n-gram / REST，§7）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: '加速比随 draft 长度先升后降，最优 γ 等于 6 约 2.47 倍；draft 越贵最优长度越小；接受率大于成本比只保证存在加速的长度，固定长度判据另算' }).svg();
}

/* ============================================================
 * 4.4 §5（block 1）— token tree + tree mask 可见集 + 覆盖率
 * top-2 展开两层 7 节点 ≡ 4 路径；覆盖率 68/77/81/84/85%（条高自 60% 起放大）
 * ============================================================ */
function tokenTreeVerify() {
  const UID = 'i4k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['root', '#f7edde', '#f0e1c8'], ['node', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'token tree 验证（top-2 展开两层）：一次前向打 7 个节点，等价于 4 条路径各自独立验证（SpecInfer）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, role, title, ts = 11) => {
    const n = node({ id, x, y, w, h, role, title, mono: true, titleSize: ts });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const root = mk('root', 48, 150, 110, 44, 'cache', 'root', 12);
  body.push(cap(103, 210, '已验证前缀', { size: 8.5, anchor: 'middle' }));
  const a1 = mk('a1', 226, 84, 76, 36, 'data', 'a₁');
  const b1 = mk('b1', 226, 224, 76, 36, 'data', 'b₁');
  const a2 = mk('a2', 366, 48, 70, 32, 'attn', 'a₂');
  const a3 = mk('a3', 366, 120, 70, 32, 'attn', 'a₃');
  const b2 = mk('b2', 366, 188, 70, 32, 'attn', 'b₂');
  const b3 = mk('b3', 366, 260, 70, 32, 'plain', 'b₃');
  const tree = [[root, a1], [root, b1], [a1, a2], [a1, a3], [b1, b2], [b1, b3]];
  tree.forEach(([a, b], i) => {
    const vert = Math.abs(b.left[1] - a.right[1]) > Math.abs(b.left[0] - a.right[0]);
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.4, delay: i * 0.18, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], vert ? 0 : 1, vert ? 1 : 0));
  });
  // 接受路径高亮（root→a1→a2）：朱砂虚线流动
  const hit = ['M 158 166 C 190 160, 196 106, 226 102', 'M 302 96 C 330 90, 338 70, 366 64'];
  hit.forEach((d, i) => {
    body.push(`<path class="sig-dashflow" d="${d}" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
    body.push(pathPulse(d, { dur: 1.5, delay: 1.2 + i * 0.4 }));
  });
  body.push(cap(250, 44, '例：接受路径 root-a₁-a₂', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(401, 302, '拒绝分支 KV 回滚', { size: 8, anchor: 'middle' }));
  body.push(cap(103, 236, '4 条路径：root-a₁-a₂ /', { size: 8, anchor: 'middle' }));
  body.push(cap(103, 248, 'root-a₁-a₃ / root-b₁-b₂ /', { size: 8, anchor: 'middle' }));
  body.push(cap(103, 260, 'root-b₁-b₃', { size: 8, anchor: 'middle' }));

  // 右：可见集卡
  body.push(zone({ x: 470, y: 44, w: 214, h: 118, label: 'tree mask 可见集 = 祖先 + 自身' }));
  body.push(cap(486, 84, 'a₂ → {root, a₁, a₂}', { mono: true, size: 10 }));
  body.push(cap(486, 102, 'b₃ → {root, b₁, b₃}', { mono: true, size: 10 }));
  body.push(cap(486, 124, '不含兄弟分支（b₁/b₂/b₃ ∉ a₂ 可见集）', { size: 8.5 }));
  body.push(cap(486, 140, '位置编码 = 路径深度（RoPE 相对位置一致）', { size: 8.5 }));
  body.push(cap(486, 154, '共享前缀 KV 已缓存 → 命题 4 逐层归纳等价', { size: 8.5 }));

  // 覆盖率条（Table 1）：条高 = (覆盖率−60%)×2.4，放大显示边际差异（尺度注）
  body.push(cap(470, 186, 'top-k 覆盖率（LLaMA-7B · Alpaca）', { size: 9 }));
  body.push(cap(470, 198, '条高自 60% 起放大；k 1→2 +9pp、4→5 +1pp', { size: 8 }));
  const cov = [[1, 68], [2, 77], [3, 81], [4, 84], [5, 85]];
  cov.forEach(([k, v], i) => {
    const x = 478 + i * 40, h = (v - 60) * 2.4;
    body.push(`<g class="sig-bar" style="--i:${(0.3 + i * 0.2).toFixed(1)}"><rect class="dia-bar dia-bar-${i === 1 ? 'seal' : 'soft'}" x="${x}" y="${266 - h}" width="28" height="${h}" rx="3"/></g>`);
    body.push(cap(x + 14, 280, `k=${k}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(cap(x + 14, 276 - h, `${v}%`, { mono: true, size: 8, anchor: 'middle', color: i === 1 ? 'var(--paper-raised)' : 'var(--ink)' }));
  });

  body.push(sealCallout(316, '命题 4：可见集恰为路径前缀 → 逐层 Q/K/V 与单独跑路径相同 → tree attention 输出 = 独立 causal 验证；mask 把树还原成逐路径验证'));
  body.push(cap(36, 360, '接受两条路：greedy 沿「子 token = target argmax」边下行取最长匹配前缀；stochastic MSS 多候选拒绝采样（残差更新，分布保持）', { size: 9 }));
  body.push(cap(36, 378, 'KV 语义：树前向为所有节点写 KV —— 接受路径继承共享前缀块、拒绝分支独占块归池（2.1 COW / 块表）；DFS 遍历更新共享 KV 免逐序列各存一份', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 392, body, { label: 'token tree：根为已验证前缀，top-2 展开两层共七节点，tree mask 让每节点只见祖先加自身，一次前向等价四条路径独立验证；分支覆盖率边际递减' }).svg();
}

/* ============================================================
 * 4.4 §6（afterHeading）— batch 下固定长度 verify 的浪费
 * T=256 B=128 γ4：640 verify vs 182 有效（71.5% 浪费）；9.71 vs 6.09 ms
 * DSpark：verified 5.00→3.2–4.4，accepted 3.29≈3.20，+4–7%
 * ============================================================ */
function batchVerifyWaste() {
  const UID = 'i4u';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '大 batch 下固定 γ 的浪费现形：verify 进入 compute-bound，每个低概率 token 都真实拉长墙钟', { size: 12, color: 'var(--ink-soft)' }));

  // 左：640 verify token 构成（比例条）
  body.push(gradCard(UID, 'bad', 36, 52, 316, 122, '#cf9d92'));
  body.push(cap(52, 74, '每步 verify 打 640 token（B=128 × γ+1=5）', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 92, 'α=0.3 → E[N]=1.4251，有效产出 ≈182 token', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="102" width="81" height="16" rx="3" fill="var(--ink)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="136" y="102" width="203" height="16" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/>`);
  body.push(cap(92, 114, '182', { mono: true, size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(237, 114, '浪费 458（71.5%）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 138, '有效 token 自身计算只需 2.77 ms，', { size: 9 }));
  body.push(cap(52, 154, '却被 640 token 的 verify 拖到 9.71 ms（条按 token 数比例）', { size: 9 }));

  // 右：compute vs bandwidth（20 px/ms）
  body.push(gradCard(UID, 'cool', 368, 52, 316, 122, '#aebcd2'));
  body.push(cap(384, 74, 'T=256 · B=128：计算反超带宽下界', { size: 10, weight: '650' }));
  body.push(cap(464, 99, 'verify 计算', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="474" y="90" width="194" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(474, 114, '9.71 ms', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(464, 131, '带宽下界', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="474" y="122" width="122" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(474, 146, '6.09 ms', { mono: true, size: 8.5 }));
  body.push(cap(384, 164, 'compute-bound：步时由计算决定（条按时间比例 20 px/ms）', { size: 8, color: 'var(--ink-faint)' }));

  // DSpark 变长 verify  chips
  body.push(cap(36, 196, 'DSpark 变长 verify（Confidence Head 预测接受率，砍低概率尾部）：', { size: 10, weight: '650' }));
  [['verified 5.00 → 3.2–4.4（约 −30%）', 36], ['accepted 3.29 vs 3.20（几乎不损）', 252], ['吞吐 +4–7%（60 并发 +5.4% / 72 +6.7%）', 468]].forEach(([t, x]) => {
    body.push(gradCard(UID, 'ok', x, 206, 206, 34, '#a9bfa9', 8));
    body.push(cap(x + 103, 227, t, { size: 7.8, anchor: 'middle' }));
  });

  body.push(sealCallout(254, ['单请求下这笔浪费看不见：verify 计算只占步时 1.7%，浪费的是闲置算力', '长上下文 KV 读主导分母也会掩盖它 —— 须短上下文大 batch 才暴露 compute-bound']));
  body.push(cap(36, 312, '运算量核对（Thm 3.11）：α=0.3、ĉ=0.1 → 总运算量是基线 3.79 倍，与「640 verify / 182 有效 ≈ 3.5」同量级', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 328, '被砍的本就大概率被拒，accepted 几乎不损；Confidence Head 结构与吞吐最优子集选择归 7.2', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 342, body, { label: '大 batch 固定 draft 长度：640 个 verify token 只有 182 个有效，浪费 71.5%；计算 9.71 毫秒超过带宽下界 6.09 毫秒；DSpark 变长 verify 砍尾部，吞吐加 4 到 7 个百分点' }).svg();
}

/* ============================================================
 * 4.5 §1（block 0）— EAGLE-1 feature 级自回归数据流
 * f̂_{i+1} = D(f_i, e_{i+1})；shifted embedding；c≈1/32 → F≈2.99
 * ============================================================ */
function eagleFeatureFlow() {
  const UID = 'i4l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['trunk', '#eef1f4', '#e2e7ec'], ['feat', '#f7edde', '#f0e1c8'], ['draft', '#f8ebe6', '#f1d8cf'], ['head', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'EAGLE-1 feature 级自回归：draft 预测 target 下一位置的隐藏态，配上实际采出 token 的 embedding 消不确定性', { size: 12, color: 'var(--ink-soft)' }));

  const TR = node({ id: 'TR', x: 36, y: 56, w: 180, h: 52, role: 'proj', title: 'target trunk（32 层）', sub: 'verify 时已算 · draft 不重跑', titleSize: 11.5, subSize: 8.5 });
  const FI = node({ id: 'FI', x: 36, y: 156, w: 180, h: 52, role: 'data', title: 'f_i', sub: '倒数第二层 feature（非末层）', mono: true, titleSize: 13, subSize: 8.5 });
  const XI = node({ id: 'XI', x: 36, y: 256, w: 180, h: 52, role: 'data', title: 'x_{i+1}', sub: '上一步实际采出的 token', mono: true, titleSize: 13, subSize: 8.5 });
  const EM = node({ id: 'EM', x: 268, y: 256, w: 160, h: 52, role: 'norm', title: 'embedding e_{i+1}', sub: 'shifted · 冻结复用 target 表', mono: true, titleSize: 11, subSize: 8 });
  const D = node({ id: 'D', x: 292, y: 150, w: 190, h: 64, role: 'attn', title: 'draft 网络 D（单层）', sub: 'f_hat(i+1) = D(f_i, e_i+1)', mono: true, titleSize: 12, subSize: 8.5 });
  const HD = node({ id: 'HD', x: 540, y: 150, w: 144, h: 64, role: 'proj', title: 'target LM head', sub: '冻结复用', titleSize: 12, subSize: 9 });
  const XO = node({ id: 'XO', x: 540, y: 256, w: 144, h: 52, role: 'data', title: 'x_{i+2}', sub: '~ head(f_hat(i+1))', mono: true, titleSize: 13, subSize: 9 });
  [TR, FI, XI, EM, D, HD, XO].forEach((n) => { nodes.push(n); body.push(n.svg); });

  body.push(edge(TR, FI, { nodes, portFrom: TR.bottom, portTo: FI.top, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'tf' }));
  body.push(arrowHead(FI.top[0], FI.top[1], 0, 1));
  body.push(edge(XI, EM, { nodes, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'xe' }));
  body.push(arrowHead(EM.left[0], EM.left[1], 1, 0));
  body.push(edge(FI, D, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'fd' }));
  body.push(arrowHead(D.left[0], D.left[1], 1, 0));
  body.push(edge(EM, D, { nodes, portFrom: EM.top, portTo: D.bottom, pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'ed' }));
  body.push(arrowHead(D.bottom[0], D.bottom[1], 0, -1));
  body.push(edge(D, HD, { nodes, pulse: true, dur: 1.3, delay: 1.2, uid: UID, eid: 'dh' }));
  body.push(arrowHead(HD.left[0], HD.left[1], 1, 0));
  body.push(edge(HD, XO, { nodes, portFrom: HD.bottom, portTo: XO.top, pulse: true, dur: 1.1, delay: 1.6, uid: UID, eid: 'hx' }));
  body.push(arrowHead(XO.top[0], XO.top[1], 0, 1));
  // 回灌回路（x=440 避开 embedding 卡）
  const fb = 'M 612 308 V 330 H 440 V 214';
  body.push(`<path class="dia-edge dash" d="${fb}"/>`);
  body.push(easePulse(fb, 2.0, 2.2));
  body.push(arrowHead(440, 214, 0, -1));
  body.push(cap(452, 326, '回灌下一步（feature 级自回归链）', { size: 9 }));
  body.push(cap(280, 228, '唯一训练部分（单层 decoder layer）', { size: 8.5, anchor: 'end' }));
  body.push(cap(230, 140, '仅凭 f_i 不知 x_{i+1} 采成什么 → 对所有可能取平均、不确定性回来；shifted embedding 消解它', { size: 8.5 }));

  // 底部：成本对比条（F 值，60 px/单位，两条同比例）+ callout
  body.push(gradCard(UID, 'feat', 36, 348, 648, 62, '#cbb98d'));
  body.push(cap(52, 370, '单层 draft c ≈ 1/32 ≈ 0.031（对照独立小模型 c=0.1）：', { size: 9.5, weight: '650' }));
  body.push(cap(170, 391, '独立小模型 F', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="382" width="144" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(332, 392, '2.40', { mono: true, size: 8.5 }));
  body.push(cap(430, 391, 'EAGLE F', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="440" y="382" width="179.4" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(627, 392, '2.99', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 404, '固定 α=0.8 只隔离 c 的贡献；feature 级 α 通常更高，两者叠加（条按 F 比例，60 px/单位）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(424, 'EAGLE 不改接受规则：仍是 4.4 命题 1 的标准拒绝采样，分布保持 —— 论文实测 LLaMA2-Chat 70B 2.7–3.5× 延迟加速、吞吐翻倍'));
  body.push(cap(36, 468, 'EAGLE-2：confidence（路径 draft 概率积）近似接受率、动态剪枝 top-m（前缀封闭）；EAGLE-3：training-time test + 多层 feature 融合（fc=3×hidden）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 482, body, { label: 'EAGLE-1 数据流：target 倒数第二层隐藏态配上一步实际采出 token 的 shifted embedding，喂单层 draft 网络预测下一隐藏态，经冻结 LM head 出 token 并回灌；成本比 0.031 加速 2.99 倍' }).svg();
}

/* ============================================================
 * 4.5 §2（afterHeading）— Medusa 多 heads + typical acceptance 反例
 * p(a)=0.6 p(b)=0.4，q(a)=1，τ=0.5 → 输出 (1,0) ≠ p；拒绝采样输出 (0.6,0.4)
 * ============================================================ */
function medusaTypical() {
  const UID = 'i4v';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['trunk', '#eef1f4', '#e2e7ec'], ['head', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Medusa：原模型顶上加多个预测头，各头独立猜未来位置；typical acceptance 是启发式截断，一般不保分布', { size: 12, color: 'var(--ink-soft)' }));

  // 上：heads 示意
  const TR = node({ id: 'TR', x: 36, y: 56, w: 150, h: 48, role: 'proj', title: '原模型 trunk', sub: '不动（Medusa-1 只训 heads）', titleSize: 11, subSize: 8 });
  nodes.push(TR); body.push(TR.svg);
  const heads = [['head 1 → t+2', 240], ['head 2 → t+3', 390], ['head 3 → t+4', 540]].map(([t, x], i) => {
    const n = node({ id: `h${i}`, x, y: 56, w: 130, h: 48, role: 'cache', title: t, sub: '非自回归 · 独立', mono: true, titleSize: 10.5, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  // 并行扇出：trunk 隐藏态经顶部总线同时喂三个 head（head 间独立，无串联数据流）
  body.push(`<path class="dia-edge" d="M 111 56 V 44 H 605"/>`);
  [305, 455, 605].forEach((x, i) => {
    body.push(`<path class="dia-edge" d="M ${x} 44 V 56"/>`);
    body.push(arrowHead(x, 56, 0, 1));
    body.push(easePulse(`M 111 56 V 44 H ${x} V 56`, i * 0.25, 1.6));
  });
  body.push(cap(360, 122, '三个 head 并行、互不依赖，各产出多个候选 → tree attention 组合成候选树（4.4 §5）→ 选最长「合理」前缀', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 下：两条接受规则对照（输出分布条，200 px/单位）
  body.push(gradCard(UID, 'bad', 36, 140, 316, 138, '#cf9d92'));
  body.push(cap(52, 162, 'typical acceptance（阈值 τ=0.5）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 180, 'p(a)=0.6 ≥ τ → 判 a 典型，恒接受；draft 恒提议 a', { size: 8.5 }));
  body.push(cap(120, 205, '输出 a', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="130" y="196" width="200" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(120, 225, '输出 b', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect x="130" y="216" width="2" height="12" rx="1" fill="#c9c4b8"/>`);
  body.push(cap(140, 226, '0 —— b 永不产出', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 250, '输出 (1, 0) ≠ target (0.6, 0.4)：分布被改变（命题 2 反例）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 266, '没有残差修正，接受分支确定性偏向高频 token', { size: 8, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 368, 140, 316, 138, '#a9bfa9'));
  body.push(cap(384, 162, '拒绝采样 + 残差（4.4 命题 1）', { size: 10.5, weight: '650' }));
  body.push(cap(384, 180, '以 min(1, 0.6/1)=0.6 接受 a；拒绝后从残差采 b', { size: 8.5 }));
  body.push(cap(452, 205, '输出 a', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="462" y="196" width="120" height="12" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(590, 206, '0.6', { mono: true, size: 8.5 }));
  body.push(cap(452, 225, '输出 b', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="462" y="216" width="80" height="12" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(550, 226, '0.4', { mono: true, size: 8.5 }));
  body.push(cap(384, 250, '输出恰为 (0.6, 0.4) = target：分布保持（条按概率比例）', { size: 8.5 }));
  body.push(cap(384, 266, '差别就在残差修正这一步', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(292, 'Medusa 以分布偏移换更长接受前缀与更简单实现；质量靠经验论证（perplexity / 下游任务），不是数学保证；加速 2.2–3.6×'));
  body.push(cap(36, 336, '选型分水岭：要无损选拒绝采样路线（Leviathan / Chen / EAGLE / REST / Draft & Verify / MTP）；要免残差计算、容忍轻微偏移选 Medusa，须按 workload 验证质量', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 350, body, { label: 'Medusa 多预测头并行、非自回归猜未来位置，typical acceptance 阈值截断：反例中 b 永不产出分布被改变；拒绝采样加残差修正输出恰等于 target 分布' }).svg();
}

/* ============================================================
 * 4.5 §3（afterHeading）— MTP nextn 模块作 draft
 * V3 nextn 1 / V4.1 nextn 3；c≈1/40=0.025；F=2.952/1.075≈2.75
 * ============================================================ */
function mtpNextn() {
  const UID = 'i4w';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['trunk', '#eef1f4', '#e2e7ec'], ['nextn', '#f7edde', '#f0e1c8'], ['tok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'MTP self-speculative：模型自带的 nextn 模块作 draft —— 复用 target 隐藏态，不重跑主干', { size: 12, color: 'var(--ink-soft)' }));

  const TR = node({ id: 'TR', x: 36, y: 64, w: 170, h: 56, role: 'proj', title: 'target 主干（40 层）', sub: 'verify 时已算出各位置隐藏态', titleSize: 11, subSize: 8 });
  const NX = node({ id: 'NX', x: 262, y: 64, w: 170, h: 56, role: 'cache', title: 'nextn 模块（1 层）', sub: '隐藏态 + 已采 token embedding', titleSize: 11, subSize: 8 });
  nodes.push(TR, NX); body.push(TR.svg, NX.svg);
  body.push(edge(TR, NX, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'tn' }));
  body.push(arrowHead(NX.left[0], NX.left[1], 1, 0));
  const chain = [['x₁', 488], ['x₂', 560], ['x₃', 632]].map(([t, x], i) => {
    const n = node({ id: t, x, y: 68, w: 52, h: 44, role: 'norm', title: t, mono: true, titleSize: 12 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(NX, chain[0], { nodes, pulse: true, dur: 1.1, delay: 0.5, uid: UID, eid: 'n0' }));
  body.push(arrowHead(chain[0].left[0], chain[0].left[1], 1, 0));
  body.push(edge(chain[0], chain[1], { nodes, pulse: true, dur: 1, delay: 0.9, uid: UID, eid: 'n1' }));
  body.push(arrowHead(chain[1].left[0], chain[1].left[1], 1, 0));
  body.push(edge(chain[1], chain[2], { nodes, pulse: true, dur: 1, delay: 1.3, uid: UID, eid: 'n2' }));
  body.push(arrowHead(chain[2].left[0], chain[2].left[1], 1, 0));
  const fb = 'M 658 112 V 136 H 347 V 120';
  body.push(`<path class="dia-edge dash" d="${fb}"/>`);
  body.push(easePulse(fb, 1.7, 1.8));
  body.push(arrowHead(347, 120, 0, -1));
  body.push(cap(500, 150, '链式回灌 γ=3 步即得 draft 序列（只跑 nextn，不跑主干）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 下：版本 + 成本指标
  body.push(gradCard(UID, 'nextn', 36, 170, 316, 96, '#cbb98d'));
  body.push(cap(52, 192, 'nextn 层数 = 链式 draft 的天然深度', { size: 10, weight: '650' }));
  body.push(cap(52, 214, 'V3：1 个 nextn 预测层（天然 γ=1）', { mono: true, size: 9 }));
  body.push(cap(52, 232, 'V4.1-Flash：num_nextn_predict_layers = 3 [W]', { mono: true, size: 9 }));
  body.push(cap(52, 252, '链式更深则接受率跌；深度受层数限', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'tok', 368, 170, 316, 96, '#a9bfa9'));
  body.push(cap(384, 192, '成本与加速（4.4 式 (8)，α=0.8 · γ=3）', { size: 10, weight: '650' }));
  body.push(cap(384, 214, 'c ≈ 1/40 = 0.025（按层权重占比估算）', { mono: true, size: 9 }));
  body.push(cap(384, 232, 'F = 期望产出/(γc+1) = 2.952/1.075 ≈ 2.75', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 252, 'MoE expert 权重分布不均，精确值依 profiling', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(280, '零额外 draft 训练 + 零额外主干计算：nextn 随主模型一起训练（模型侧目标归 models 4.5），推理时直接得到一个 c≈1/L 的 draft'));
  body.push(cap(36, 324, '与 EAGLE 互补：MTP 复用模型自带部件，EAGLE 外挂轻量网络；vLLM 实现 MTPSpeculator 经 load_eagle_model 加载 nextn、消费 target 隐藏态（§5 接口）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 338, body, { label: 'MTP nextn 模块拿 target 隐藏态加已采 token embedding 链式预测三步作 draft，不重跑主干；V3 一层 V4.1 三层，成本比 0.025 加速约 2.75 倍' }).svg();
}

/* ============================================================
 * 4.5 §4（afterHeading）— 免训练三路线：layer skip / REST / n-gram
 * layer skip c=0.5 F≈1.01（α0.9 时 1.38）；REST c≈0；n-gram α0.2 γ3 → 1.25×
 * ============================================================ */
function freeDraftRoutes() {
  const UID = 'i4x';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#eef1f4', '#e2e7ec'], ['c', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '三条免训练路线：draft 不训任何东西 —— 成本比 c 小或零，但接受率受候选来源覆盖面限制', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['a', 36, 'Draft & Verify（layer skip）', '同一模型跳过中间层作 draft', 'c ≈ 保留层占比 = 0.5（偏大）', '跳哪些层由 Bayesian optimization 搜索', '免辅助模型 · 免额外内存 · 输出一致'],
    ['b', 252, 'REST（检索）', '上下文最长后缀查 datastore', 'c ≈ 0（检索 + 查表，不跑 GPU 前向）', '续写构造 Trie、剪低频分支 → tree verify', 'datastore 可放 CPU / 盘，不占 HBM'],
    ['c', 468, 'n-gram（查表）', '只查 prompt / 近期上下文续写', 'c ≈ 0（REST 的退化形）', 'Leviathan §3.6 bigram 即此', '覆盖最窄，但零成本部署'],
  ];
  cards.forEach(([g, x, name, l1, l2, l3, l4]) => {
    body.push(gradCard(UID, g, x, 52, 206, 128, g === 'a' ? '#cbb98d' : g === 'b' ? '#aebcd2' : '#a9bfa9'));
    body.push(cap(x + 14, 74, name, { size: 10, weight: '650' }));
    body.push(cap(x + 14, 94, l1, { size: 8 }));
    body.push(cap(x + 14, 112, l2, { size: 8, color: 'var(--seal-deep)' }));
    body.push(cap(x + 14, 130, l3, { size: 8 }));
    body.push(cap(x + 14, 148, l4, { size: 8, color: 'var(--ink-faint)' }));
    body.push(cap(x + 14, 166, '', { size: 8 }));
  });

  // F 对比条（140 px/单位；F=1 基线）
  body.push(gradCard(UID, 'b', 36, 196, 648, 108, '#aebcd2'));
  body.push(cap(52, 218, '加速比对照（4.4 式 (8)；条按 F 比例，140 px/单位）', { size: 10, weight: '650' }));
  [['layer skip · α=0.7 γ=3', 1.01, false], ['layer skip · α=0.9 γ=3', 1.38, false], ['n-gram · α=0.2 γ=3（c≈0）', 1.25, true]].forEach(([lab, f, hot], i) => {
    const y = 230 + i * 22;
    body.push(cap(230, y + 10, lab, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="240" y="${y}" width="${f * 140}" height="13" rx="3" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(240 + f * 140 + 6, y + 10, `F≈${f}`, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : undefined }));
  });
  body.push(`<line x1="${240 + 140}" y1="224" x2="${240 + 140}" y2="296" stroke="var(--seal-deep)" stroke-width="1" stroke-dasharray="4 3"/>`);
  body.push(cap(240 + 140, 300, 'F=1', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(sealCallout(318, 'layer skip 的软肋：跳过一半层也只省一半计算，c=0.5 太大把 F 压到 1 附近 —— α>c 勉强满足不等于明显加速；要加速须 α 远高于 c'));
  body.push(cap(36, 362, '共性：免训练、部署门槛低、不占额外显存（REST 的 datastore 在 CPU/盘）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 378, 'datastore 越广覆盖越好（REST），纯查表覆盖最窄（n-gram）；c≈0 时低 α 也有正收益（4.4 §4 提点）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 392, body, { label: '免训练三路线：layer skip 成本比 0.5 加速仅 1.01，REST 检索与 n-gram 查表成本近零，n-gram 低接受率仍 1.25 倍；跳过一半层只省一半计算是 layer skip 软肋' }).svg();
}

/* ============================================================
 * 4.5 §6（afterHeading）— verify 的 prefill 形态改变调度
 * B=32 γ=4：verify 160 token，预算 512 → prefill 剩 352（不开投机剩 480）
 * ============================================================ */
function verifyScheduling() {
  const UID = 'i4y';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'verify 每请求每步打 γ+1 个 token（prefill 形态）—— token 预算、PD 配比、图捕获都要跟着改', { size: 12, color: 'var(--ink-soft)' }));

  // 左：预算构成对比（0.5 px/token，512→256px）
  body.push(gradCard(UID, 'bad', 36, 52, 380, 138, '#cf9d92'));
  body.push(cap(52, 74, 'token 预算 512 的构成（B=32 · γ=4；条按 token 数比例）', { size: 9.5, weight: '650' }));
  body.push(cap(130, 99, '开投机', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="140" y="90" width="80" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="223" y="90" width="176" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(180, 101, 'verify 160', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(311, 101, 'prefill chunk 352', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(130, 125, '不开投机', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="140" y="116" width="16" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.6" x="159" y="116" width="240" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(148, 140, 'decode 32', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(279, 127, 'prefill chunk 480', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(52, 162, '投机解码挤占 prefill 预算：长 prompt 的 TTFT 可能上升', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 178, '调度器须在「投机加速 decode」与「prefill 排队」之间权衡', { size: 8, color: 'var(--ink-faint)' }));

  // 右：三个调度含义
  body.push(gradCard(UID, 'cool', 432, 52, 252, 138, '#aebcd2'));
  body.push(cap(448, 74, '三个调度含义', { size: 10, weight: '650' }));
  body.push(cap(448, 96, '① 预算按 B(γ+1) 计，不是 B', { size: 9 }));
  body.push(cap(448, 116, '② PD 分离：verify 归 D 实例，', { size: 9 }));
  body.push(cap(460, 132, '但算力形态是 prefill → 配比含修正项', { size: 8.5 }));
  body.push(cap(448, 152, '③ 接受长度逐轮变 → 动态 shape', { size: 9 }));
  body.push(cap(460, 168, 'piecewise 图捕获 + 拒绝分支 KV 回滚', { size: 8.5 }));

  body.push(sealCallout(204, '坑：把投机 decode 步当普通 decode 步算预算，会低估每步负载 γ+1 倍 —— prefill chunk 被挤占、TTFT 尖刺，或 D 实例算力过载'));
  body.push(cap(36, 248, '自适应路线：在线估计接受率、动态调 verify 长度（vLLM acceptance_estimator；SGLang online_acceptance_estimator）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 264, 'oracle 上界：逐轮预知 β 而变 γ，改善因子比固定 γ 至多高约 60%（Leviathan §3.5）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 278, body, { label: '投机 verify 每步打 160 个 token，预算 512 留给 prefill 的从 480 缩到 352；PD 配比须含 verify 算力，动态 shape 要分段图捕获加 KV 回滚' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/01-continuous-batching',
    replacesBlock: 0,
    title: 'static vs continuous mini 时间线：空转/队头阻塞 vs 完成即离开、到达即补位（R1–R4 + iter3 到达的 R5）',
    presentation: 'hero',
    svg: staticVsContinuous,
    learning: {
      kind: 'stepper',
      initial: 'iter-3',
      states: continuousMiniStates,
      compute: computeContinuousMini,
      question: 'R5 为什么不能进入 static batch？',
    },
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/01-continuous-batching',
    afterHeading: /^## 2\. /,
    title: 'Orca 迭代级调度：三步循环 × 预留式准入（2048 预留 vs 64 实用）× FCFS 服务顺序',
    presentation: 'reference',
    svg: orcaIteration,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/01-continuous-batching',
    replacesBlock: 1,
    title: 'selective batching：Flatten 合批 × Split 逐序列 attention × Merge（权重一遍 vs 三遍）',
    presentation: 'support',
    svg: selectiveBatching,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/01-continuous-batching',
    replacesBlock: 2,
    title: '每步循环：waiting/running 双预算准入 × 抢占回路 × schedule→execute→update',
    presentation: 'support',
    svg: stepLoop,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/02-scheduler-and-preemption',
    replacesBlock: 0,
    title: '三队列设计空间：准入 × recompute 重排队 × swap 换出换回（V1 现役只走 recompute）',
    svg: threeQueues,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/02-scheduler-and-preemption',
    afterHeading: /^## 2\. /,
    title: 'recompute vs swap：一次 prefill 133 ms vs 往返 KV 16.8 ms × β* 临界带宽递减',
    svg: recomputeVsSwap,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/02-scheduler-and-preemption',
    replacesBlock: 1,
    title: 'FastServe skip-join MLFQ：按预测 prefill 时间入队 × 周期提升 × proactive swap',
    svg: fastserveMlfq,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/02-scheduler-and-preemption',
    afterHeading: /^## 4\. /,
    title: 'Llumnix 在线迁移：批量被 decode 掩盖 + 尾段停拷 2.7 ms（13.4 ms vs recompute 133 ms）',
    svg: llumnixMigration,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/02-scheduler-and-preemption',
    afterHeading: /^## 5\. /,
    title: 'SGLang 九策略两族：HRRN 响应比防饥饿 × UNIBOOST 提前量随工作量衰减',
    svg: sglangPolicies,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/03-chunked-prefill',
    replacesBlock: 0,
    title: 'stall 时间线：781 ms 尖刺 52× vs 混合批 TBT ≈ 20 ms',
    svg: stallTimeline,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/03-chunked-prefill',
    replacesBlock: 1,
    title: '混合批 shape：GEMM 合批 × attention 逐序列 × piggyback 三段时间（20.0 ms）',
    svg: mixedBatchShape,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/03-chunked-prefill',
    afterHeading: /^## 3\. /,
    title: 'chunk size 可行区间 [512, 2485]：SLO 给上界、效率给下界 × 权衡表',
    svg: chunkTradeoff,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/03-chunked-prefill',
    replacesBlock: 2,
    title: 'DP all-reduce MIN：组预算取最紧 rank × 同预算不同前缀解不同 q',
    svg: dpQuotaMin,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/03-chunked-prefill',
    afterHeading: /^## 6\. /,
    title: '动态 chunk size：静态 2048 漂出 50 ms SLO（43.4→67.6 ms）vs q(c) 缩到约一半',
    svg: dynamicChunk,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    replacesBlock: 0,
    title: '一轮 draft-verify：γ 串行 draft × 1 并行 verify × 接受前缀 + 残差（E[N]=3.36 · F=2.40）',
    svg: draftVerifyRound,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    afterHeading: /^## 2\. /,
    title: '接受 + 残差修正：3-token 实例逐位拆解 × 接受率 = 1 − 总变差距离（β=0.9）',
    svg: acceptResidual,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    afterHeading: /^## 3\. /,
    title: 'capped geometric：产出分布 × E[N]=3.36（含 bonus）vs E[K]=2.36（DSpark accepted）',
    svg: cappedGeometric,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    afterHeading: /^## 4\. /,
    title: '加速比 F(γ)：最优 γ=6（F≈2.47）× α>c 只是存在性判据',
    svg: speedupGamma,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    replacesBlock: 1,
    title: 'token tree：7 节点一次前向 ≡ 4 路径 causal × 可见集 = 祖先 + 自身',
    svg: tokenTreeVerify,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/04-speculative-decoding',
    afterHeading: /^## 6\. /,
    title: 'batch verify 浪费：640 验 182 有效（71.5%）× compute-bound × DSpark 变长 +4–7%',
    svg: batchVerifyWaste,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/05-speculative-systems',
    replacesBlock: 0,
    title: 'EAGLE-1 feature 自回归：f_i × shifted embedding → 单层 draft → 冻结 head（F≈2.99）',
    svg: eagleFeatureFlow,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/05-speculative-systems',
    afterHeading: /^## 2\. /,
    title: 'Medusa typical acceptance 反例：b 永不产出（分布改变）vs 拒绝采样 + 残差（分布保持）',
    svg: medusaTypical,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/05-speculative-systems',
    afterHeading: /^## 3\. /,
    title: 'MTP nextn 作 draft：复用隐藏态链式回灌 × V3 1 层 → V4.1 3 层（c≈0.025 · F≈2.75）',
    svg: mtpNextn,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/05-speculative-systems',
    afterHeading: /^## 4\. /,
    title: '免训练三路线：layer skip c=0.5 仅 F≈1.01 vs REST/n-gram c≈0（低 α 也正收益）',
    svg: freeDraftRoutes,
  },
  {
    dim: 'inference',
    slug: '04-scheduling-and-batching/05-speculative-systems',
    afterHeading: /^## 6\. /,
    title: 'verify 的调度含义：预算按 B(γ+1)（512 → prefill 剩 352）× PD 配比 × 动态 shape',
    svg: verifyScheduling,
  },
];