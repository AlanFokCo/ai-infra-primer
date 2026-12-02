// training Part 4（04-data-parallelism）场景图：替换 ASCII 块 + 为无图主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言对齐试点 gpu-p02.mjs / training-part03.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 固定 id；所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。
// 内容（数字/shape/机制）源自章节；条按真比例并显式尺度注（px/单位）。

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

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）。
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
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
// 生长条（渐变填充 + sig-bar 左端生长）。
const growBar = (UID, g, x, y, w, h, i, rx = 3) =>
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(2, w)}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})"/>`;

/* ============================================================
 * 4.1 §2.2（block 0）— ring all-reduce 两阶段
 * d=4：scatter-reduce 3 步后 r1c0/r2c1/r3c2/r0c3 全和；all-gather 3 步人人集齐。
 * 每 rank 2(d−1)/d·M ≈ 2M（式 2）；星型基线 2(d−1)M 随 d 线性膨胀。
 * ============================================================ */
function ringAllReduce() {
  const UID = 'tr41a';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['proj', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'ring all-reduce（d = 4）：scatter-reduce 收齐部分和 → all-gather 扩散全和', { size: 12, color: 'var(--ink-soft)' }));

  // 左：四 rank 环（顺时针 r0→r1→r2→r3→r0），渐变卡 + 缓动脉冲
  const R = [
    { x: 48, y: 64, t: 'rank 0', s: '收齐 c₃ 全和' },
    { x: 236, y: 64, t: 'rank 1', s: '收齐 c₀ 全和' },
    { x: 236, y: 176, t: 'rank 2', s: '收齐 c₁ 全和' },
    { x: 48, y: 176, t: 'rank 3', s: '收齐 c₂ 全和' },
  ];
  R.forEach((r) => {
    body.push(gradCard(UID, 'proj', r.x, r.y, 118, 52, '#9fb0c6'));
    body.push(`<text class="dia-title dia-mono" x="${r.x + 59}" y="${r.y + 22}" text-anchor="middle" font-size="13">${r.t}</text>`);
    body.push(`<text class="dia-sub" x="${r.x + 59}" y="${r.y + 40}" text-anchor="middle" font-size="10">${r.s}</text>`);
  });
  const ringEdges = [
    'M 166 90 H 236', 'M 295 116 V 176', 'M 236 202 H 166', 'M 107 176 V 116',
  ];
  ringEdges.forEach((d, i) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, i * 0.5, 2.0));
  });
  body.push(arrowHead(236, 90, 1, 0)); body.push(arrowHead(295, 176, 0, 1));
  body.push(arrowHead(166, 202, -1, 0)); body.push(arrowHead(107, 116, 0, -1));
  body.push(cap(201, 142, '每步发 M/d', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(48, 250, '顺时针绕环：发给 r+1、收自 r−1', { size: 9.5 }));
  body.push(cap(48, 278, '① 部分和逐块绕环累加 → 每 rank 持 1 个全和块', { size: 9 }));
  body.push(cap(48, 296, '② 全和块绕环转发 → 人人集齐 4 块', { size: 9 }));

  // 左下：发送系数 2(d−1)/d → 2（90 px/单位，真比例）
  body.push(cap(48, 322, '发送系数 2(d−1)/d：d=2 给 1，d→∞ 逼近 2（90 px/单位）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(96, 345, 'd=2', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'warm', 104, 336, 90, 12, 0.2));
  body.push(cap(202, 346, '1.0', { mono: true, size: 9 }));
  body.push(cap(96, 365, 'd=512', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'warm', 104, 356, 179.6, 12, 0.4));
  body.push(cap(292, 366, '≈2', { mono: true, size: 9 }));

  // 右：两阶段块持有矩阵（行=rank，列=块 c0..c3）
  const cellX = (j) => 492 + j * 22;
  body.push(gradCard(UID, 'cool', 360, 52, 324, 148, '#aebcd2'));
  body.push(cap(376, 72, '① scatter-reduce · d−1 = 3 步', { size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
  for (let j = 0; j < 4; j++) body.push(cap(cellX(j) + 8, 90, `c${j}`, { mono: true, size: 9, anchor: 'middle' }));
  for (let i = 0; i < 4; i++) {
    body.push(cap(484, 96 + i * 22 + 12, `r${i}`, { mono: true, size: 9, anchor: 'end' }));
    for (let j = 0; j < 4; j++) {
      const full = j === (i + 3) % 4; // r1c0 r2c1 r3c2 r0c3
      const cls = full ? 'dia-mx-hot sig-cell' : 'dia-mx-off';
      const sty = full ? ` style="--i:${(0.3 + i * 0.45).toFixed(2)}"` : '';
      body.push(`<rect class="${cls}"${sty} x="${cellX(j)}" y="${96 + i * 22}" width="16" height="16" rx="3"/>`);
    }
  }
  body.push(cap(522, 192, '每块在某 rank 集齐全部 d 份贡献', { size: 9, anchor: 'middle' }));

  body.push(gradCard(UID, 'warm', 360, 214, 324, 148, '#cbb98d'));
  body.push(cap(376, 234, '② all-gather · 3 步', { size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
  for (let j = 0; j < 4; j++) body.push(cap(cellX(j) + 8, 252, `c${j}`, { mono: true, size: 9, anchor: 'middle' }));
  for (let i = 0; i < 4; i++) {
    body.push(cap(484, 258 + i * 22 + 12, `r${i}`, { mono: true, size: 9, anchor: 'end' }));
    for (let j = 0; j < 4; j++) {
      body.push(`<rect class="dia-mx-warm sig-cell" style="--i:${(1.6 + i * 0.35 + j * 0.08).toFixed(2)}" x="${cellX(j)}" y="${258 + i * 22}" width="16" height="16" rx="3"/>`);
    }
  }
  body.push(cap(522, 354, '全和块绕环转发，人人集齐 c₀…c₃', { size: 9, anchor: 'middle' }));

  body.push(sealCallout(36, 376, 648, 40, [
    '每 rank 发送合计 2·(d−1)/d·M ≈ 2M bytes（式 2）——带宽项与 d 基本无关，这是 ring 撑到万卡的核心性质',
    '对照星型基线：rank 0 单点 2(d−1)·M 随 d 线性膨胀（7B bf16 梯度 M ≈ 13 GiB，d=512 收发各约 6.5 TiB、合计约 13 TiB）',
  ]));

  return scene(720, 424, body, { label: 'ring all-reduce：四 rank 顺时针环，scatter-reduce 矩阵对角点亮（r1c0/r2c1/r3c2/r0c3），all-gather 矩阵全亮；每 rank 约 2M 字节，发送系数随 d 逼近 2，星型基线随 d 线性膨胀' }).svg();
}

/* ============================================================
 * 4.1 §3.2（block 1）— bucket 就绪即通信、与反向重叠
 * L4→L1 反向计算条，桶就绪即挂异步 AR，finalize 收尾写回 .grad。
 * ============================================================ */
function bucketOverlap() {
  const UID = 'tr41b';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['op', '#f0f0f4', '#e4e4ec']]));

  body.push(cap(36, 28, 'DDP 反向期：梯度就绪即通信——桶按参数注册逆序依次就绪，all-reduce 与后续反向并行', { size: 12, color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="52" x2="684" y2="52"/>`);
  body.push(cap(684, 44, '时间 →', { size: 10, anchor: 'end' }));

  // Lane 1：GPU 反向计算（L4 → L1）
  body.push(cap(36, 92, 'GPU 计算', { size: 10.5 }));
  const layers = ['L4 bwd', 'L3 bwd', 'L2 bwd', 'L1 bwd'];
  const BX = 92, BW = 108, BG = 14;
  layers.forEach((t, i) => {
    const x = BX + i * (BW + BG);
    body.push(growBar(UID, 'cool', x, 76, BW, 22, (i * 0.4).toFixed(1), 5));
    body.push(cap(x + BW / 2, 91, t, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink)' }));
  });

  // bucket 就绪点
  body.push(cap(36, 132, 'bucket 就绪', { size: 10.5 }));
  layers.forEach((_, i) => {
    const x = BX + i * (BW + BG) + BW;
    body.push(`<circle class="sig-cell" style="--i:${(0.5 + i * 0.5).toFixed(2)}" cx="${x}" cy="126" r="5" fill="var(--seal)"/>`);
    body.push(cap(x, 148, `B${i}`, { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(36, 232, 'B0 = 反向最先就绪的一桶（首桶缩小至约 1 MB，通信尽早启动）', { size: 9 }));

  // Lane 2：通信流
  body.push(cap(36, 192, '通信流', { size: 10.5 }));
  layers.forEach((_, i) => {
    const x = BX + i * (BW + BG) + BW + 4;
    const w = BW + BG - 8;
    body.push(growBar(UID, 'seal', x, 176, w, 18, (0.8 + i * 0.4).toFixed(1), 5));
    body.push(cap(x + w / 2, 189, `AR(B${i})`, { mono: true, size: 9.5, anchor: 'middle', color: 'var(--paper-raised)' }));
    body.push(`<line class="dia-edge dash" x1="${x - 4}" y1="132" x2="${x}" y2="174"/>`);
  });

  // finalize
  body.push(gradCard(UID, 'op', 560, 210, 136, 44, '#b6b6c4'));
  body.push(`<text class="dia-title dia-mono" x="628" y="228" text-anchor="middle" font-size="12.5">finalize</text>`);
  body.push(`<text class="dia-sub" x="628" y="244" text-anchor="middle" font-size="9">等全部完成、写回 .grad</text>`);
  const finPath = 'M 684 194 L 628 210';
  body.push(`<path class="dia-edge" d="${finPath}"/>`);
  body.push(easePulse(finPath, 2.4, 1.4));
  body.push(arrowHead(628, 210, -0.6, 0.8));

  body.push(sealCallout(36, 270, 648, 56, [
    'hook 机制：每个参数的 AccumulateGrad 装同一 post-hook；桶内 hook 全触发 → 最后一个 hook 发异步 all-reduce，随即返回继续反向',
    'overlap 判据：桶通信耗时 ≤ 该桶就绪后的剩余反向时间；桶默认 25 MiB（论文 Fig. 2 的粒度-耗时实测）',
    'finalize 之后才轮到 clip → step → zero_grad；平均语义由 reducer 的 div_factor_ 在归约时折入（§3.2）',
  ]));

  return scene(720, 340, body, { label: 'DDP bucket overlap：反向按 L4 到 L1 推进，每桶就绪即发异步 all-reduce 与后续计算重叠，finalize 等全部完成写回梯度' }).svg();
}

/* ============================================================
 * 4.1 §1（afterHeading）— 平均梯度 = 大 batch 梯度
 * d=2 每 rank 2 序列：grad 1,3 / 5,7 → 本地 avg 2,6 → 跨 avg 4 = 大 batch (1+3+5+7)/4=4。
 * ============================================================ */
function gradientAverage() {
  const UID = 'tr41c';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '跨副本平均梯度 = 大 batch 梯度：同一条线性叠加，拆在空间（DP）与时间（accumulation）两个轴上', { size: 12, color: 'var(--ink-soft)' }));

  // 两个 rank 分片卡
  body.push(gradCard(UID, 'warm', 36, 56, 190, 96, '#cbb98d'));
  body.push(cap(52, 80, 'rank 0 · 分片 S₀', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(52, 102, '逐样本梯度 1, 3', { mono: true, size: 9.5 }));
  body.push(cap(52, 126, '本地平均 g₀ = 2', { mono: true, size: 10.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'warm', 36, 168, 190, 96, '#cbb98d'));
  body.push(cap(52, 192, 'rank 1 · 分片 S₁', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(52, 214, '逐样本梯度 5, 7', { mono: true, size: 9.5 }));
  body.push(cap(52, 238, '本地平均 g₁ = 6', { mono: true, size: 10.5, color: 'var(--seal-deep)' }));

  // 跨 rank 平均
  body.push(gradCard(UID, 'seal', 280, 112, 150, 96, '#a83228'));
  body.push(cap(355, 142, '跨 rank 平均', { size: 11.5, weight: '650', anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(355, 164, '(g₀ + g₁) / 2', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(355, 186, '= (2 + 6)/2 = 4', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--paper-raised)' }));

  // 大 batch
  body.push(gradCard(UID, 'cool', 480, 112, 204, 96, '#aebcd2'));
  body.push(cap(582, 142, '大 batch d·b = 4 序列', { size: 11, weight: '650', anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(582, 164, '(1 + 3 + 5 + 7) / 4', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(582, 186, '= 4 ✓ 同值', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(edge([226, 104], [280, 150], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(280, 150, 1, 0.3));
  body.push(edge([226, 216], [280, 172], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(280, 172, 1, -0.3));
  const eq = 'M 430 160 H 480';
  body.push(`<path class="dia-edge dash" d="${eq}"/>`);
  body.push(easePulse(eq, 0.7, 1.4));
  body.push(cap(455, 152, '相等', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 290, '同一条线性叠加：accumulation 在时间轴上把 batch 拆成 m 份（1.5），DP 在空间轴上拆成 d 份（本章）', { size: 9.5 }));
  body.push(cap(36, 308, '合成等效 batch B_tok = b·m·d·T（1.5 式 5）；三条等价前提：等权 · 逐样本独立 · 按有效 token 加权', { size: 9.5 }));
  body.push(sealCallout(36, 322, 648, 26, [
    '归约必须是求和/平均（线性）才匹配大 batch 语义；换成 max/median 等非线性归约，得到的量不再对应任何 batch 的梯度',
  ]));

  return scene(720, 360, body, { label: 'DP 平均梯度等价：rank0 梯度 1,3 本地平均 2，rank1 梯度 5,7 本地平均 6，跨 rank 平均 4 等于大 batch 四序列平均 4；accumulation 时间轴与 DP 空间轴合成等效 batch' }).svg();
}

/* ============================================================
 * 4.2 §2（block 0）— DP vs ZeRO-1 通信量严格相等
 * 两者每 rank 各 2N 元素；ZeRO-1 第二段从梯度换成更新后参数。
 * ============================================================ */
function dpVsZero1() {
  const UID = 'tr42a';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['data', '#f3f1ea', '#e9e6dc'], ['attn', '#f9eeea', '#f1dcd4'], ['op', '#f0f0f4', '#e4e4ec'], ['proj', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, '通信量不变性：DP 的一次 all-reduce = reduce-scatter + all-gather，ZeRO-1 让两段各落在本来就需要的事件上', { size: 12, color: 'var(--ink-soft)' }));

  const lane = (py, g, stroke, tag, stages, delayBase) => {
    body.push(gradCard(UID, g, 32, py, 656, 86, stroke));
    body.push(cap(48, py + 20, tag, { size: 11, weight: '650', color: 'var(--ink-soft)' }));
    const ns = stages.map((s, i) => {
      const x = 52 + i * 162, y = py + 26;
      body.push(gradCard(UID, s.g, x, y, 142, 48, s.stroke, 8));
      body.push(`<text class="dia-title${s.mono ? ' dia-mono' : ''}" x="${x + 71}" y="${y + 20}" text-anchor="middle" font-size="${s.ts}">${s.t}</text>`);
      body.push(`<text class="dia-sub" x="${x + 71}" y="${y + 37}" text-anchor="middle" font-size="9">${s.s}</text>`);
      return { x, y, cx: x + 71, right: [x + 142, y + 24], left: [x, y + 24] };
    });
    for (let i = 1; i < ns.length; i++) {
      const d = `M ${ns[i - 1].right[0]} ${ns[i - 1].right[1]} H ${ns[i].left[0]}`;
      body.push(`<path class="dia-edge" d="${d}"/>`);
      body.push(easePulse(d, delayBase + i * 0.3, 1.5));
      body.push(arrowHead(ns[i].left[0], ns[i].left[1], 1, 0));
    }
  };

  lane(46, 'cool', '#aebcd2', 'DP', [
    { g: 'data', stroke: '#c6c0af', t: '本地前向反向', s: '全量梯度', ts: 11.5 },
    { g: 'attn', stroke: '#cf9d92', t: 'all-reduce', s: 'RS+AG · 2N 元素', ts: 12, mono: true },
    { g: 'op', stroke: '#b6b6c4', t: '全量参数更新', s: '各 rank 同一份', ts: 11.5 },
    { g: 'proj', stroke: '#9fb0c6', t: '（无参数同步）', s: '参数本就全量', ts: 11 },
  ], 0);
  lane(158, 'warm', '#cbb98d', 'ZeRO-1', [
    { g: 'data', stroke: '#c6c0af', t: '本地前向反向', s: '全量梯度', ts: 11.5 },
    { g: 'attn', stroke: '#cf9d92', t: 'reduce-scatter', s: 'N 元素 → 自己分区', ts: 11, mono: true },
    { g: 'op', stroke: '#b6b6c4', t: '1/d 分区更新', s: '只更新自己的 fp32 分片', ts: 11 },
    { g: 'proj', stroke: '#9fb0c6', t: 'all-gather 参数', s: 'N 元素 · 拼回全量', ts: 11, mono: true },
  ], 0.4);

  body.push(sealCallout(36, 256, 648, 40, [
    '每 rank 通信量：2N = N + N，严格相等（论文 §7.2.1 "same communication volume as DP"）',
    '区别只有一个：第二段搬运的内容从「归约后的梯度」换成「更新后的参数」——同为 bf16、同 N 个元素',
  ]));

  return scene(720, 304, body, { label: 'DP 与 ZeRO-1 通信阶段对照：DP 走 all-reduce 后全量更新无参数同步，ZeRO-1 走 reduce-scatter 后分区更新再 all-gather 参数；每 rank 各 2N 元素严格相等' }).svg();
}

/* ============================================================
 * 4.2 §4.1（block 1）— ZeRO-3 逐层取回节奏
 * 前向正序 AG→用→释放；反向逆序再 AG；梯度 RS 归 owner；通信 3N = ×1.5（式 3）。
 * ============================================================ */
function zero3Rhythm() {
  const UID = 'tr42b';
  const body = [];
  body.push(gradDefs(UID, [['cache', '#f5efe2', '#ece2cc'], ['attn', '#f9eeea', '#f1dcd4'], ['data', '#f3f1ea', '#e9e6dc'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'ZeRO-3 一个 step 的取回时序：参数「聚 → 算 → 散」，反向再见一次参数（matmul 反向的硬输入）', { size: 12, color: 'var(--ink-soft)' }));

  // 前向链 L1→L4
  body.push(cap(36, 62, '前向（正序，可预取下一层）', { size: 10.5, color: 'var(--ink-soft)' }));
  for (let i = 0; i < 4; i++) {
    const x = 60 + i * 164;
    body.push(gradCard(UID, 'cache', x, 76, 64, 34, '#cbb98d', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 32}" y="90" text-anchor="middle" font-size="11">AG</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 32}" y="103" text-anchor="middle" font-size="9">L${i + 1}</text>`);
    body.push(gradCard(UID, 'attn', x + 76, 76, 76, 34, '#cf9d92', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 114}" y="97" text-anchor="middle" font-size="10.5">fwd L${i + 1}</text>`);
    const d = `M ${x + 64} 93 H ${x + 76}`;
    body.push(`<path class="dia-edge" d="${d}"/>`); body.push(easePulse(d, i * 0.4, 1.2));
    body.push(`<line class="dia-edge dash" x1="${x + 114}" y1="110" x2="${x + 114}" y2="156"/>`);
    body.push(cap(x + 118, 146, '释放', { size: 8.5, color: 'var(--ink-faint)' }));
    if (i < 3) {
      const c = `M ${x + 152} 93 H ${x + 164}`;
      body.push(`<path class="dia-edge" d="${c}"/>`); body.push(easePulse(c, 0.4 + i * 0.4, 1.2));
    }
  }

  // 常驻带
  body.push(gradCard(UID, 'data', 60, 156, 596, 40, '#c6c0af'));
  body.push(`<text class="dia-title dia-mono" x="358" y="172" text-anchor="middle" font-size="11">常驻显存（全 step）：2N/d 参数分片 + 12N/d 优化器分片 + 2N/d 梯度分片</text>`);
  body.push(`<text class="dia-sub" x="358" y="188" text-anchor="middle" font-size="9">暂态（不入常驻）：当前层全量参数 + 预取中的下一层——不随 d 缩</text>`);

  // 反向链 L4→L1
  body.push(cap(36, 230, '反向（逆序）：再 AG 一次；梯度 RS 归 owner', { size: 10.5, color: 'var(--ink-soft)' }));
  for (let i = 0; i < 4; i++) {
    const L = 4 - i, x = 60 + i * 164;
    body.push(gradCard(UID, 'cache', x, 244, 64, 34, '#cbb98d', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 32}" y="258" text-anchor="middle" font-size="11">AG</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 32}" y="271" text-anchor="middle" font-size="9">L${L}</text>`);
    body.push(gradCard(UID, 'attn', x + 76, 244, 76, 34, '#cf9d92', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 114}" y="265" text-anchor="middle" font-size="10.5">bwd L${L}</text>`);
    const d = `M ${x + 64} 261 H ${x + 76}`;
    body.push(`<path class="dia-edge" d="${d}"/>`); body.push(easePulse(d, 0.3 + i * 0.4, 1.2));
    body.push(`<rect class="dia-bar dia-bar-seal sig-cell" style="--i:${(1.0 + i * 0.4).toFixed(2)}" x="${x + 76}" y="284" width="76" height="10" rx="4"/>`);
    body.push(cap(x + 114, 306, `RS(L${L}) 梯度归 owner`, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    if (i < 3) {
      const c = `M ${x + 152} 261 H ${x + 164}`;
      body.push(`<path class="dia-edge" d="${c}"/>`); body.push(easePulse(c, 0.7 + i * 0.4, 1.2));
    }
  }

  body.push(sealCallout(36, 326, 648, 26, [
    '通信：前向 AG ≈ N + 反向 AG ≈ N + 梯度 RS ≈ N = 3N 元素 = DP 的 ×1.5 上限（式 3）；更新后参数同步 = 0',
  ]));

  return scene(720, 364, body, { label: 'ZeRO-3 逐层节奏：前向 L1 到 L4 每层 all-gather 用后释放回常驻分片，反向 L4 到 L1 再 all-gather 一次后梯度 reduce-scatter 归 owner；通信 3N 元素为 DP 的 1.5 倍上限' }).svg();
}

/* ============================================================
 * 4.2 §1（afterHeading）— ZeRO 三阶显存阶梯
 * DP 16N → Z1 4N+12N/d → Z2 2N+14N/d → Z3 16N/d；7.5B@d64 Table 1：120/31.4/16.6/1.88 GB。
 * 条真比例 3 px/GB，背景轨道示满 scale。
 * ============================================================ */
function zeroStageLadder() {
  const UID = 'tr42c';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'ZeRO 三阶：优化器状态 → 梯度 → 参数逐阶切分，每 rank 常驻显存逐阶下降（7.5B @ d=64，论文 Table 1）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(180, 52, '条长 ∝ 每 rank 模型状态（3 px/GB，灰轨道 = 120 GB 满 scale）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(556, 52, '每 rank GB', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(660, 52, '通信/rank', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  const rows = [
    ['DP 基线', 120, 'seal', '#a83228', '120 GB', '2N', 'var(--paper-raised)'],
    ['ZeRO-1', 31.4, 'warm', '#cbb98d', '31.4 GB', '2N', 'var(--ink)'],
    ['ZeRO-2', 16.6, 'cool', '#aebcd2', '16.6 GB', '2N', 'var(--ink)'],
    ['ZeRO-3', 1.88, 'ok', '#a9bfa9', '1.88 GB', '3N (×1.5)', 'var(--ink)'],
  ];
  rows.forEach(([lab, gb, g, stroke, val, comm, tc], i) => {
    const y = 64 + i * 60;
    body.push(cap(170, y + 20, lab, { size: 11, anchor: 'end', weight: '650', color: 'var(--ink-soft)' }));
    body.push(`<rect x="180" y="${y}" width="360" height="28" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)" stroke-width="0.6"/>`);
    body.push(growBar(UID, g, 180, y, gb * 3, 28, (i * 0.25).toFixed(2), 4));
    body.push(cap(556, y + 20, val, { mono: true, size: 10.5, color: 'var(--ink-soft)' }));
    body.push(cap(660, y + 20, comm, { mono: true, size: 9.5, anchor: 'middle', color: i === 3 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  body.push(cap(36, 300, '渐近（d 大）：DP 16N · ZeRO-1 ≈ 4N · ZeRO-2 ≈ 2N · ZeRO-3 16N/d 线性下降无地板', { size: 9.5 }));
  body.push(sealCallout(36, 316, 648, 40, [
    'ZeRO-1/2 通信与 DP 严格相等（2N 元素）；ZeRO-3 付 ×1.5 上限（3N）换 16N/d 的线性显存下降',
    '1T 模型 @ d=1024：ZeRO-3 每 rank 只要 15.6 GB——万亿参数在千卡上可训练',
  ]));

  return scene(720, 364, body, { label: 'ZeRO 三阶显存阶梯：DP 120GB、ZeRO-1 31.4GB、ZeRO-2 16.6GB、ZeRO-3 1.88GB（7.5B d=64），条按 3px/GB 真比例；通信 DP/Z1/Z2 各 2N，Z3 为 3N 即 1.5 倍' }).svg();
}

/* ============================================================
 * 4.2 §5.1（afterHeading）— ZeRO-Offload 唯一最优 GPU/CPU 二划分
 * GPU：fp16 参数 + FWD-BWD；CPU：fp16 梯度 + Update 超节点。通信下界 4N（梯度 2N 下 + 参数 2N 上）。
 * PCIe 32 GB/s → 10B 模型 1.25 s/step。DPU 藏 CPU 时间。
 * ============================================================ */
function offloadPartition() {
  const UID = 'tr42d';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['data', '#f3f1ea', '#e9e6dc'], ['op', '#f0f0f4', '#e4e4ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'ZeRO-Offload 唯一最优划分：fp16 参数 + 前向反向在 GPU，梯度 + fp32 状态 + 参数更新在 CPU', { size: 12, color: 'var(--ink-soft)' }));

  // GPU 面板
  body.push(gradCard(UID, 'cool', 36, 56, 300, 150, '#aebcd2'));
  body.push(cap(52, 78, 'GPU 侧', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'data', 52, 92, 120, 48, '#c6c0af', 8));
  body.push(`<text class="dia-title" x="112" y="112" text-anchor="middle" font-size="11">fp16 参数</text>`);
  body.push(`<text class="dia-sub dia-mono" x="112" y="129" text-anchor="middle" font-size="9">2N 常驻</text>`);
  body.push(gradCard(UID, 'op', 186, 92, 134, 48, '#b6b6c4', 8));
  body.push(`<text class="dia-title dia-mono" x="253" y="112" text-anchor="middle" font-size="11">FWD-BWD</text>`);
  body.push(`<text class="dia-sub" x="253" y="129" text-anchor="middle" font-size="9">前向反向 O(N·B)</text>`);
  body.push(cap(52, 164, '算力密集的前向反向留 GPU', { size: 9 }));
  body.push(cap(52, 182, 'fp16 参数固定 GPU（放 CPU 会把通信推到 6N）', { size: 8.5, color: 'var(--ink-faint)' }));

  // CPU 面板
  body.push(gradCard(UID, 'warm', 384, 56, 300, 150, '#cbb98d'));
  body.push(cap(400, 78, 'CPU 侧', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'data', 400, 92, 120, 48, '#c6c0af', 8));
  body.push(`<text class="dia-title" x="460" y="112" text-anchor="middle" font-size="11">fp16 梯度</text>`);
  body.push(`<text class="dia-sub" x="460" y="129" text-anchor="middle" font-size="9">2N · 产出即传</text>`);
  body.push(gradCard(UID, 'op', 534, 92, 134, 48, '#b6b6c4', 8));
  body.push(`<text class="dia-title" x="601" y="112" text-anchor="middle" font-size="10.5">Update 超节点</text>`);
  body.push(`<text class="dia-sub dia-mono" x="601" y="129" text-anchor="middle" font-size="8.5">fp32 master+m+v</text>`);
  body.push(cap(400, 164, 'O(N) 的参数更新 + fp32 状态放 CPU', { size: 9 }));
  body.push(cap(400, 182, 'CPU Adam 重写（SIMD+OpenMP）比 PyTorch 快 6 倍', { size: 8.5, color: 'var(--ink-faint)' }));

  // 跨切边通信
  const down = 'M 336 104 H 384', up = 'M 384 140 H 336';
  body.push(`<path class="dia-edge strong" d="${down}"/>`); body.push(easePulse(down, 0, 1.4)); body.push(arrowHead(384, 104, 1, 0));
  body.push(`<path class="dia-edge strong" d="${up}"/>`); body.push(easePulse(up, 0.5, 1.4)); body.push(arrowHead(336, 140, -1, 0));
  body.push(cap(360, 96, '梯度 2N', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 158, '参数 2N', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(sunkBand(36, 220, 648, 40, [
    '每 step CPU↔GPU 通信下界 4N bytes：梯度 2N 下行 + 更新后参数 2N 上行（CPU 更新 fp32 后 cast 回 fp16）',
    'PCIe 窄管：DGX-2 双向 32 GB/s → 10B 模型 4×10¹⁰ bytes ≈ 1.25 s/step（offload 的时间地板）',
  ]));
  body.push(cap(36, 280, '一步延迟更新（DPU）：第 t 步 CPU 用第 t−1 步梯度更新，GPU 同时跑第 t 步前向反向，把 CPU 时间藏进计算（吞吐至多再提 1.5×）', { size: 9.5 }));
  body.push(sealCallout(36, 296, 648, 40, [
    '三条约束依次收紧：CPU 算力（只有 O(N) 可下放）→ 通信下界（任何划分 ≥ 4N）→ 显存最大化（fp16 参数固定 GPU）',
    '只有大 batch（单 step 计算足够长）才藏得住 4N 搬运；多卡形态梯度先跨卡归约，各卡只下传自己分区的梯度',
  ]));

  return scene(720, 348, body, { label: 'ZeRO-Offload 唯一最优 GPU/CPU 二划分：GPU 留 fp16 参数与前向反向，CPU 扛 fp16 梯度与 fp32 Update 超节点；跨切边梯度 2N 下行参数 2N 上行合计 4N 下界，PCIe 32GB/s 下 10B 模型 1.25s，DPU 藏 CPU 时间' }).svg();
}

/* ============================================================
 * 4.2 §5.3（afterHeading）— ZeRO++ 三组件砍跨节点通信
 * qwZ M→0.5M（INT8）；hpZ M→0（节点内副本）；qgZ M→0.25M（INT4+归约前恢复）。3M→0.75M。
 * 条真比例 160 px/M。
 * ============================================================ */
function zeroPlusPlus() {
  const UID = 'tr42e';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['proj', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'ZeRO++ 三组件各砍一次集合通信：跨节点通信 3M → 0.75M（4 倍压缩）', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    [36, 'warm', '#cbb98d', 'qwZ · 量化权重通信', '前向 AG：FP16 → INT8', 'M → 0.5M', '块量化保训练精度'],
    [256, 'cool', '#aebcd2', 'hpZ · 分层权重分区', '反向 AG 只在节点内做', 'M → 0（节点内副本）', '节点内留一份副本，拿显存换通信'],
    [476, 'proj', '#9fb0c6', 'qgZ · 量化梯度通信', 'INT4 传输 + 归约前恢复全精度', 'M → 0.25M', '块量化保训练精度'],
  ];
  cards.forEach(([x, g, stroke, t, s1, s2, foot]) => {
    const w = x === 476 ? 208 : 200;
    body.push(gradCard(UID, g, x, 56, w, 110, stroke));
    body.push(cap(x + 16, 80, t, { size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 104, s1, { size: 9 }));
    body.push(cap(x + 16, 130, s2, { mono: true, size: 11, color: 'var(--seal-deep)' }));
    body.push(cap(x + 16, 152, foot, { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 196, '跨节点通信合计（条长 ∝ M，160 px/M）：', { size: 10 }));
  body.push(cap(150, 222, 'ZeRO-3', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'seal', 160, 208, 480, 18, 0.2, 4));
  body.push(cap(648, 222, '3M', { mono: true, size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 250, 'ZeRO++', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'ok', 160, 236, 120, 18, 0.45, 4));
  body.push(cap(288, 250, '0.75M = 0.5 + 0 + 0.25', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(160, 270, '160 px/M；4 倍跨节点压缩（论文摘要/§1）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 284, 648, 40, [
    '适用：跨节点低带宽集群（云环境以太网常 <100 Gbps），或每卡小 batch（等效 batch 撞收敛上限、卡数又多）',
    'qgZ 必须归约前恢复全精度——直接在低精度上归约会累积放大误差；hpZ 用一份副本的显存把节点内富余带宽用起来',
  ]));

  return scene(720, 336, body, { label: 'ZeRO++ 三组件：qwZ 权重 INT8 通信 M 到 0.5M，hpZ 节点内副本 M 到 0，qgZ 梯度 INT4 归约前恢复 M 到 0.25M；跨节点合计 3M 到 0.75M 即 4 倍压缩，条按 160px/M 真比例' }).svg();
}

/* ============================================================
 * 4.3 §3（block 0）— FSDP 单 unit 生命周期与预取重叠
 * 预取 AG(ℓ) 与 ℓ−1 计算重叠；AG 完成→前向→释放；反向再 AG→vjp→RS→释放。
 * 峰值 M = 16N/d + 2P_u(2+n_pf) + M_act + M_buf（式 2）。
 * ============================================================ */
function fsdpUnitLifecycle() {
  const UID = 'tr43a';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['soft', '#e7e5db', '#d9d6cc'], ['warm', '#f7edde', '#f0e1c8'], ['data', '#f3f1ea', '#e9e6dc']]));

  body.push(cap(36, 28, 'FSDP 单 unit 生命周期：预取与上 unit 计算重叠，用完即释放（逐 block 包装时 P_u ≈ N/L）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="52" x2="684" y2="52"/>`);
  body.push(cap(684, 44, '时间 →', { size: 10, anchor: 'end' }));

  // Lane 1：计算
  body.push(cap(36, 92, '计算', { size: 10.5 }));
  const comps = [
    { x: 92, w: 150, t: 'unit ℓ−1 计算', g: 'cool', tc: 'var(--ink)' },
    { x: 262, w: 150, t: 'unit ℓ 前向', g: 'seal', tc: 'var(--paper-raised)' },
    { x: 432, w: 100, t: 'ℓ+1 …', g: 'soft', tc: 'var(--ink)' },
    { x: 556, w: 88, t: 'unit ℓ 反向 vjp', g: 'seal', tc: 'var(--paper-raised)' },
  ];
  comps.forEach((c, i) => {
    body.push(growBar(UID, c.g, c.x, 76, c.w, 22, (i * 0.35).toFixed(2), 5));
    body.push(cap(c.x + c.w / 2, 91, c.t, { mono: true, size: 10, anchor: 'middle', color: c.tc }));
  });

  // Lane 2：通信
  body.push(cap(36, 142, '通信', { size: 10.5 }));
  const comms = [
    { x: 100, w: 134, t: 'AG(ℓ) 预取', g: 'warm', tc: 'var(--ink)', note: '与 ℓ−1 计算重叠', nx: 167 },
    { x: 440, w: 96, t: 'AG(ℓ) 再取', g: 'warm', tc: 'var(--ink)', note: '', nx: 0 },
    { x: 648, w: 36, t: 'RS(ℓ)', g: 'seal', tc: 'var(--paper-raised)', note: '梯度归约并分片', nx: 652 },
  ];
  comms.forEach((c, i) => {
    body.push(growBar(UID, c.g, c.x, 126, c.w, 18, (0.4 + i * 0.5).toFixed(2), 5));
    body.push(cap(c.x + c.w / 2, 139, c.t, { mono: true, size: 9.5, anchor: 'middle', color: c.tc }));
    if (c.note) body.push(cap(c.nx, 166, c.note, { size: 8.5, anchor: 'middle' }));
  });

  // 生命周期里程碑
  body.push(cap(36, 196, 'unit ℓ 状态', { size: 10.5 }));
  const ms = [
    { x: 262, lx: 252, t: 'AG 完成 → 全量就绪' },
    { x: 412, lx: 402, t: '前向完 → 释放（reshard）' },
    { x: 644, lx: 684, t: '反向完 → RS → 释放', anchor: 'end' },
  ];
  ms.forEach((m, i) => {
    body.push(`<circle class="sig-cell" style="--i:${(1.0 + i * 0.5).toFixed(2)}" cx="${m.x}" cy="192" r="4.5" fill="var(--seal)"/>`);
    body.push(cap(m.lx, 210, m.t, { size: 9, anchor: m.anchor || 'start' }));
  });

  // 常驻带
  body.push(gradCard(UID, 'data', 32, 222, 656, 40, '#c6c0af'));
  body.push(cap(48, 247, '常驻（全 step）：分片参数 2N/d + 分片梯度 2N/d + optimizer 态 12N/d', { mono: true, size: 10.5, color: 'var(--ink-soft)' }));

  body.push(sealCallout(36, 274, 648, 40, [
    '峰值显存（式 2）：M_peak = 16N/d + 2·P_u·(2 + n_pf) + M_act + M_buf',
    '7B · d=8 · L=32 · n_pf=1：常驻 ≈ 13.0 GiB，暂态 ≈ 1.2 GiB（仅常驻 9%）——「全分片 ≈ 显存 ÷d」在逐 block 粒度下成立',
  ]));

  return scene(720, 326, body, { label: 'FSDP 单 unit 生命周期：预取 all-gather 与上 unit 计算重叠，前向完释放，反向再 all-gather 后 vjp 再 reduce-scatter 释放；常驻分片加暂态构成峰值显存式 2' }).svg();
}

/* ============================================================
 * 4.3 §1（afterHeading）— hybrid sharding：组内分片 + 组间复制
 * 分片组 F 收进节点（NVLink AG/RS），复制组间 all-reduce 分片梯度。
 * 跨机流量 2M(W−1)/(GW) ≈ 全复制的 1/G。8 卡组/512 全局 → 1/8。条 160 px/M。
 * ============================================================ */
function hybridSharding() {
  const UID = 'tr43b';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['proj', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'hybrid sharding：分片组收进节点内（NVLink），跨机只剩复制组的分片梯度 all-reduce', { size: 12, color: 'var(--ink-soft)' }));

  const nodePanel = (x, tag) => {
    body.push(gradCard(UID, 'cool', x, 56, 300, 130, '#aebcd2'));
    body.push(cap(x + 16, 78, tag, { size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
    for (let i = 0; i < 4; i++) {
      const cx = x + 16 + i * 62;
      body.push(gradCard(UID, 'proj', cx, 92, 52, 40, '#9fb0c6', 8));
      body.push(`<text class="dia-title dia-mono" x="${cx + 26}" y="116" text-anchor="middle" font-size="10">r${i}</text>`);
    }
    body.push(cap(x + 270, 116, '…', { size: 13, anchor: 'middle' }));
    body.push(cap(x + 150, 152, '组内：all-gather / reduce-scatter 走 NVLink', { size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 150, 170, '分片组 F = 8（一个节点）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  };
  nodePanel(36, '节点 0 · 分片组');
  nodePanel(384, '节点 1 · 分片组');

  const cross = 'M 336 120 H 384';
  body.push(`<path class="dia-edge strong" d="${cross}" stroke="var(--seal)"/>`);
  body.push(easePulse(cross, 0.3, 1.5));
  body.push(easePulse('M 384 120 H 336', 1.05, 1.5));
  body.push(arrowHead(384, 120, 1, 0));
  body.push(arrowHead(336, 120, -1, 0));
  body.push(cap(360, 110, '跨机双向', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 212, '跨机流量对照（每 GPU，M = 参数量；条长 ∝ 流量，160 px/M）：', { size: 10 }));
  body.push(cap(150, 236, '全复制', { size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'seal', 160, 224, 320, 16, 0.2, 4));
  body.push(cap(488, 236, '≈ 2M', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(150, 264, 'hybrid (G=8)', { size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'ok', 160, 252, 40, 16, 0.45, 4));
  body.push(cap(208, 264, '≈ 2M/8 = 0.25M', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(160, 284, '总流量与全分片同量级（约 3M），只是大部分搬进节点内；跨机只剩复制组 all-reduce', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 298, 648, 26, [
    '分片组 8 卡（一个节点）、全局 512 卡 → 跨机流量降到全复制的约 1/8；这就是「分片组贴节点边界」的算术依据（论文 §3.2.2）',
  ]));

  return scene(720, 336, body, { label: 'hybrid sharding：两个节点各含 F=8 分片组，组内 all-gather/reduce-scatter 走 NVLink，跨机只剩复制组分片梯度 all-reduce；跨机流量从全复制 2M 降到 2M/8，条按 160px/M 真比例' }).svg();
}

/* ============================================================
 * 4.3 §2（afterHeading）— FlatParameter：flatten-concat-chunk
 * 参数揉成一维张量，padding ≤ F−1，切 F 块每 rank 一块。粒度=显存-吞吐旋钮；33M 元素悬崖。
 * ============================================================ */
function flatParam() {
  const UID = 'tr43c';
  const body = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e9e6dc'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['proj', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, 'FlatParameter：flatten → concat → 补零 → 切成 F 块，一个 FSDP unit 的全部参数合成一个通信单元', { size: 12, color: 'var(--ink-soft)' }));

  // 参数卡（宽度示意不同参数量）
  const params = [[36, 60, 'W₁'], [106, 50, 'W₂'], [166, 70, 'W₃']];
  params.forEach(([x, w, t]) => {
    body.push(gradCard(UID, 'data', x, 56, w, 36, '#c6c0af', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="79" text-anchor="middle" font-size="11">${t}</text>`);
  });
  const a1 = 'M 236 74 H 270';
  body.push(`<path class="dia-edge" d="${a1}"/>`); body.push(easePulse(a1, 0, 1.2)); body.push(arrowHead(270, 74, 1, 0));

  // concat + pad 条
  body.push(gradCard(UID, 'warm', 270, 56, 210, 36, '#cbb98d', 8));
  // 内段宽与左侧参数卡 W₁60 / W₂50 / W₃70 逐一同宽，flatten-concat 的等量关系可见
  body.push(`<rect x="278" y="64" width="60" height="20" rx="3" fill="url(#${UID}-data)"/>`);
  body.push(`<rect x="340" y="64" width="50" height="20" rx="3" fill="url(#${UID}-data)"/>`);
  body.push(`<rect x="392" y="64" width="70" height="20" rx="3" fill="url(#${UID}-data)"/>`);
  body.push(`<rect x="464" y="64" width="8" height="20" rx="2" fill="var(--seal)"/>`);
  body.push(cap(308, 78, 'W₁', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(365, 78, 'W₂', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(427, 78, 'W₃', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(375, 110, 'flatten + concat + 右端补零（≤ F−1 元素）', { size: 8.5, anchor: 'middle' }));
  const a2 = 'M 480 74 H 510';
  body.push(`<path class="dia-edge" d="${a2}"/>`); body.push(easePulse(a2, 0.3, 1.2)); body.push(arrowHead(510, 74, 1, 0));

  // chunk F=4
  for (let i = 0; i < 4; i++) {
    const x = 510 + i * 48;
    body.push(gradCard(UID, 'proj', x, 56, 44, 36, '#9fb0c6', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 22}" y="79" text-anchor="middle" font-size="10">r${i}</text>`);
  }
  body.push(cap(604, 110, '切成 F=4 等长块，每 rank 持一块', { size: 8.5, anchor: 'middle' }));

  // 粒度旋钮
  body.push(cap(36, 150, '粒度 = 显存-吞吐旋钮（方向相反）：', { size: 10 }));
  body.push(gradCard(UID, 'ok', 36, 164, 300, 70, '#a9bfa9'));
  body.push(cap(52, 188, 'unit 切得细', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(52, 210, 'unshard 暂态小', { size: 9.5 }));
  body.push(cap(52, 226, '但集合通信次数多、吞吐差', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'warm', 384, 164, 300, 70, '#cbb98d'));
  body.push(cap(400, 188, 'unit 切得粗', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(400, 210, '集合通信次数少、消息大', { size: 9.5 }));
  body.push(cap(400, 226, '但暂态大（整模一个 unit → 39.1 GiB）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 256, '实测悬崖（论文 §3）：固定总通信量约 2³⁰ 个 fp32 元素，单次 all-gather 跌破 33M 元素后总通信时间快速上升', { size: 9.5 }));
  body.push(sealCallout(36, 272, 648, 40, [
    '「flat」的理由不在数学，在 NCCL 的粒度-效率曲线：消息越大，启动与延迟的固定成本摊得越薄',
    'FSDP2 删掉 FlatParameter 改逐参数 DTensor；通信粒度靠「同组参数复制进连续缓冲、合并成一次大消息」补回（§5）',
  ]));

  return scene(720, 324, body, { label: 'FlatParameter：参数 W1W2W3 经 flatten-concat 右端补零再切成 F=4 块每 rank 一块；粒度是显存-吞吐旋钮，细 unit 暂态小但通信多，粗 unit 反之；单次 all-gather 跌破 33M 元素总时间快速上升' }).svg();
}

/* ============================================================
 * 4.4 §6（block 0）— DP/ZeRO/FSDP 家族决策树
 * 显存五项 vs 容量；字节÷带宽 vs 单步计算。同能装下取浅分片；可行 d = 显存下界 × 通信上界。
 * ============================================================ */
function memoryDecisionTree() {
  const UID = 'tr44a';
  const body = [];
  body.push(gradDefs(UID, [['op', '#f0f0f4', '#e4e4ec'], ['data', '#f3f1ea', '#e9e6dc'], ['proj', '#e9edf2', '#d9e1ea'], ['attn', '#f9eeea', '#f1dcd4'], ['cache', '#f5efe2', '#ece2cc'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '每个节点的判定只有一行：显存五项 vs 标称容量；字节 ÷ 带宽 vs 单步计算', { size: 12, color: 'var(--ink-soft)' }));

  const card = (x, y, w, h, g, stroke, t, s, ts = 12) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke));
    body.push(`<text class="dia-title${/^[A-Za-z0-9]/.test(t) ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 - 3}" text-anchor="middle" font-size="${ts}">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${s}</text>`);
  };

  card(36, 48, 236, 52, 'op', '#b6b6c4', '三态 + 激活 + buffer', '装进单卡？（式 1 逐项代入）', 12);
  card(356, 48, 150, 48, 'data', '#c6c0af', 'DDP', '实现最简 · bucket overlap', 13);
  card(540, 48, 156, 48, 'proj', '#9fb0c6', 'ZeRO-1', '通信同 DDP，省 12N/d', 13);
  const e0 = 'M 272 74 H 356';
  body.push(`<path class="dia-edge" d="${e0}"/>`); body.push(easePulse(e0, 0.1, 1.4)); body.push(arrowHead(356, 74, 1, 0));
  body.push(cap(314, 66, '16N 装得下', { size: 9, anchor: 'middle' }));
  const e1 = 'M 506 72 H 540';
  body.push(`<path class="dia-edge" d="${e1}"/>`); body.push(easePulse(e1, 0.4, 1.4)); body.push(arrowHead(540, 72, 1, 0));
  body.push(cap(523, 42, '想削 optimizer 态', { size: 8, anchor: 'middle' }));

  card(356, 124, 236, 48, 'proj', '#9fb0c6', 'ZeRO-2 / FSDP reshard=False', '2N + 14N/d · 通信仍 ≈ 4N', 10.5);
  const e2 = 'M 154 100 C 154 148, 250 148, 356 148';
  body.push(`<path class="dia-edge" d="${e2}"/>`); body.push(easePulse(e2, 0.6, 1.6)); body.push(arrowHead(356, 148, 1, 0));
  body.push(cap(318, 140, '2N+14N/d 装得下', { size: 9, anchor: 'end' }));
  body.push(cap(474, 192, '生产实例：Llama-3 405B 的 FSDP 即此档（不前向后重分片参数）', { size: 9, anchor: 'middle' }));

  card(356, 208, 236, 48, 'attn', '#cf9d92', 'ZeRO-3 / FSDP reshard=True', '16N/d · 无地板 · 通信 ×1.5', 10.5);
  const e3 = 'M 154 100 C 154 232, 250 232, 356 232';
  body.push(`<path class="dia-edge" d="${e3}"/>`); body.push(easePulse(e3, 0.8, 1.7)); body.push(arrowHead(356, 232, 1, 0));
  body.push(cap(318, 224, '还不行', { size: 9, anchor: 'end' }));

  // ZeRO-3 三条补救（左竖脊 + 短横支）
  const SPINE = 330;
  body.push(`<path class="dia-edge dash" d="M 386 256 C 360 268, ${SPINE} 272, ${SPINE} 288 L ${SPINE} 411"/>`);
  const rem = [
    [272, '通信顶不住 → hybrid / HSDP', '分片组收进节点，跨机 ÷ d_s（4.3 式 1）'],
    [330, '峰值仍超 → 先动激活', 'selective → full ckpt（+2–7% / +30–40%）'],
    [388, '加卡也不可行 → CPU offload', 'ZeRO-Offload（4.2 §5）· PCIe 下界 4N/step'],
  ];
  rem.forEach(([y, t, s], i) => {
    card(372, y, 324, 46, 'cool', '#aebcd2', t, s, 10.5);
    const d = `M ${SPINE} ${y + 23} H 372`;
    body.push(`<path class="dia-edge" d="${d}"/>`); body.push(easePulse(d, 1.2 + i * 0.25, 1.2)); body.push(arrowHead(372, y + 23, 1, 0));
  });

  // 判定线之外
  card(36, 344, 236, 60, 'cache', '#cbb98d', '判定线之外 → TP / PP（第 5 章）', '激活或单步延迟成瓶颈；组合见 5.5', 10.5);
  const e9 = 'M 154 100 V 344';
  body.push(`<path class="dia-edge dash" d="${e9}"/>`); body.push(easePulse(e9, 1.2, 1.8)); body.push(arrowHead(154, 344, 0, 1));

  body.push(sealCallout(36, 442, 648, 26, [
    '总则：同样装得下时取分片更浅的（ZeRO-1/2 通信与 DDP 相同）；可行 d 区间 = 显存下界 × 通信上界',
  ]));

  return scene(720, 476, body, { label: '显存决策树：三态加激活加 buffer 装进单卡则 DDP 或 ZeRO-1，装不下逐阶到 ZeRO-2、ZeRO-3，ZeRO-3 再分 hybrid、动激活、CPU offload 三条补救，判定线之外引入 TP/PP；同能装下取浅分片' }).svg();
}

/* ============================================================
 * 4.4 §3（afterHeading）— 临界算例：70B Z3@d8 对 H200 141 GiB
 * 130.4 + 4.9 + 5.0 = 140.3，余量 0.7 GiB → 工程按放不下。条 4 px/GiB。
 * ============================================================ */
function criticalBudget() {
  const UID = 'tr44b';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '临界算例：70B ZeRO-3 @ d=8 对 H200（141 GiB），加到 140.3——只剩 0.7 GiB 余量', { size: 12, color: 'var(--ink-soft)' }));

  // 堆叠条（4 px/GiB）：三态 130.4 + 暂态 4.9 + 激活 5.0 = 140.3，容量线 141
  const X = 60, S = 4;
  body.push(cap(624, 56, 'H200 标称 141 GiB', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect x="${X}" y="70" width="${130.4 * S}" height="36" rx="3" fill="url(#${UID}-cool)"/>`);
  body.push(`<rect x="${X + 130.4 * S}" y="70" width="${4.9 * S}" height="36" fill="url(#${UID}-warm)"/>`);
  body.push(`<rect x="${X + 135.3 * S}" y="70" width="${5.0 * S}" height="36" fill="url(#${UID}-seal)"/>`);
  body.push(`<line class="dia-edge strong" x1="${X + 141 * S}" y1="62" x2="${X + 141 * S}" y2="114" stroke="var(--seal-deep)"/>`);
  body.push(cap(320, 93, '三态 130.4 GiB', { mono: true, size: 10, anchor: 'middle', color: 'var(--ink)' }));
  // 暂态/激活/余量 引线标注
  body.push(`<line class="dia-edge" x1="${X + 132.85 * S}" y1="106" x2="560" y2="130"/>`);
  body.push(cap(560, 142, '暂态 4.9', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge" x1="${X + 137.8 * S}" y1="106" x2="648" y2="130"/>`);
  body.push(cap(648, 142, '激活 5.0', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(624, 160, '余量 0.7', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(60, 178, '条长 ∝ GiB（4 px/GiB）：三态 130.4 + 暂态 4.9 + 激活 5.0 = 140.3 GiB', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 190, 648, 26, [
    '数字上成立，工程上按放不下处理——buffer、NCCL workspace 与 allocator 碎片没有任何裕度',
  ]));

  body.push(cap(36, 234, '出路：显存靠 d 加倍；hybrid 只省跨机流量、不降常驻', { size: 10 }));
  body.push(gradCard(UID, 'ok', 36, 244, 300, 56, '#a9bfa9'));
  body.push(cap(52, 268, 'd 加倍（70B @ 16）', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(52, 288, '三态 65.2 GiB，扣暂态与激活后余量约 66 GiB', { size: 9.5 }));
  body.push(gradCard(UID, 'cool', 384, 244, 300, 56, '#aebcd2'));
  body.push(cap(400, 268, '再叠 hybrid（若担心跨机通信）', { size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(400, 288, '常驻仍 16N/d 不降；跨机流量 ÷ 分片组大小（4.3 §1）', { size: 9 }));

  body.push(cap(36, 322, '同表下端：7B ZeRO-2 @ 8 对 H100，激活三档——全存 97 GiB（出局）/ selective 17 GiB（装下，+2–7%）/ full ckpt 1 GiB（+30–40%）', { size: 9 }));

  return scene(720, 344, body, { label: '临界算例：70B ZeRO-3 d=8 堆叠条三态 130.4 加暂态 4.9 加激活 5.0 等于 140.3 GiB，对 H200 141 GiB 容量线只剩 0.7 余量，工程按放不下；显存出路是 d 加倍到三态 65.2 GiB、余量约 66 GiB，hybrid 不降常驻只省跨机流量；7B 激活三档 97/17/1 GiB' }).svg();
}

/* ============================================================
 * 4.4 §4（afterHeading）— 通信显性化：计算 ∝ 1/d，通信与 d 无关 → 交点
 * d=8：计算 52s vs 通信 31ms（0.06%）；d=512：0.82s vs 0.56s（68%）；
 * Z3@d512 0.84s>0.82s 不成立；hybrid d_s=8 ≈70ms 落回可藏。条按各面板尺度注。
 * ============================================================ */
function commsCrossover() {
  const UID = 'tr44c';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['sealdeep', '#a83228', '#8a2620'], ['ok', '#ecf2ec', '#dfe9df'], ['compA', '#c9d3df', '#aebcd2'], ['compB', '#e3d5b8', '#cbb98d']]));

  body.push(cap(36, 28, '通信显性化：每 GPU 通信量与 d 无关，计算量随 d 反比下降 → 越过某度数通信顶到计算前面', { size: 12, color: 'var(--ink-soft)' }));

  // 面板 A：d=8（3 px/s）
  body.push(gradCard(UID, 'cool', 36, 52, 316, 140, '#aebcd2'));
  body.push(cap(52, 76, 'd=8 · 单节点（NVLink ~900 GB/s）', { size: 10, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(140, 106, '计算', { size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'compA', 150, 94, 156, 16, 0.2, 4));
  body.push(cap(314, 106, '52 s', { mono: true, size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(140, 132, '通信', { size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'seal', 150, 120, 2, 16, 0.4, 2));
  body.push(cap(160, 132, '31 ms · 占计算 0.06%', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 152, '3 px/s（计算条）；通信 31 ms 画最小可见宽', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 176, 'overlap 毫无压力', { size: 9.5, color: 'var(--seal-deep)' }));

  // 面板 B：d=512（160 px/s）
  body.push(gradCard(UID, 'warm', 384, 52, 300, 140, '#cbb98d'));
  body.push(cap(400, 76, 'd=512 · 跨节点（IB ~50 GB/s）', { size: 10, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(470, 106, '计算', { size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'compB', 480, 94, 131, 16, 0.2, 4));
  body.push(cap(619, 106, '0.82 s', { mono: true, size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(470, 132, '通信', { size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'seal', 480, 120, 90, 16, 0.4, 4));
  body.push(cap(578, 132, '0.56 s · 68%', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(480, 152, '160 px/s', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(400, 176, '藏不住的话，通信占 step 的 68%', { size: 9.5, color: 'var(--seal-deep)' }));

  // d=512 换策略（160 px/s 同尺度）
  body.push(cap(36, 214, '同一 d=512，换策略（通信时间，160 px/s 同尺度）：', { size: 10 }));
  body.push(cap(150, 236, 'ZeRO-3 (×1.5)', { size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'sealdeep', 160, 224, 134, 16, 0.2, 4));
  body.push(cap(302, 236, '0.84 s > 计算 0.82 s → 不成立', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 262, 'hybrid (d_s=8)', { size: 9.5, anchor: 'end' }));
  body.push(growBar(UID, 'ok', 160, 250, 11, 16, 0.45, 4));
  body.push(cap(180, 262, '≈ 70 ms → 落回可藏区间', { mono: true, size: 8.5, color: 'var(--ink-soft)' }));

  body.push(sealCallout(36, 288, 648, 40, [
    '命题：全局 batch 固定时，每 GPU 通信量与 d 无关、计算量随 d 反比降 → 存在交点度数（Llama-3：DP 64→128，MFU 43%→41%）',
    'ZeRO-3 的 ×1.5 与 hybrid 的 1/d_s 是这条曲线上的两个修正手柄；显存把策略推向深分片，通信把同一策略推回来',
  ]));

  return scene(720, 340, body, { label: '通信显性化：d=8 计算 52s 通信 31ms 占 0.06%，d=512 计算 0.82s 通信 0.56s 占 68%；同 d=512 ZeRO-3 通信 0.84s 超过计算不成立，hybrid d_s=8 降到 70ms 落回可藏；条按各面板 px/s 尺度注' }).svg();
}

/* ============================================================
 * 4.4 §5（afterHeading）— MFU：分母选择差一倍
 * DeepSeek-V3 反推 ~3.43e14 FLOPS → BF16 989 得 35% / FP8 1979 得 17%。四个设定开关。
 * 条 4 px/%。
 * ============================================================ */
function mfuDenominator() {
  const UID = 'tr44d';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['proj', '#e9edf2', '#d9e1ea'], ['coolbar', '#c9d3df', '#aebcd2']]));

  body.push(cap(36, 28, 'MFU = 有效吞吐 ÷ 硬件峰值：同一个训练，分母选择不同读数差一倍', { size: 12, color: 'var(--ink-soft)' }));

  // 左：DeepSeek-V3 反推
  body.push(gradCard(UID, 'cool', 36, 56, 300, 120, '#aebcd2'));
  body.push(cap(52, 80, 'DeepSeek-V3 · 由 GPU-hours 反推', { size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(52, 102, '14.8T tokens / 2.664M H800 GPU-hours', { mono: true, size: 8.5 }));
  body.push(cap(52, 122, '每万亿 token 180K GPU-hours', { mono: true, size: 8.5 }));
  body.push(cap(52, 146, '→ 每 GPU 有效 ~3.43×10¹⁴ FLOPS', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 166, '（6·N_act，N_act = 37B；不含重算/二次项）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：两个分母 → MFU 条（4 px/%）
  body.push(cap(384, 78, '同一有效吞吐，两个分母（条长 ∝ MFU，4 px/%）：', { size: 9.5 }));
  body.push(cap(480, 106, 'BF16 989', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'coolbar', 490, 94, 140, 18, 0.2, 4));
  body.push(cap(638, 108, '≈ 35%', { mono: true, size: 10.5, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(480, 138, 'FP8 1979', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(UID, 'seal', 490, 126, 68, 18, 0.45, 4));
  body.push(cap(566, 140, '≈ 17%', { mono: true, size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(490, 162, 'V3 的 GEMM 实跑 FP8，但 MFU 分母取哪档是约定', { size: 8.5, color: 'var(--ink-faint)' }));

  // 四个设定开关
  body.push(cap(36, 202, '横向比较任何两家前，先对齐四个设定开关：', { size: 10 }));
  const chips = [
    [36, '分子 N 或 N_act', 'MoE 差一个数量级'],
    [196, '含不含重算 FLOPs', 'full ckpt 差 4/3'],
    [356, 'dense 或 sparse 峰值', '差 2 倍'],
    [516, '分母按哪个精度档', 'BF16 vs FP8 再差 2 倍'],
  ];
  chips.forEach(([x, t, s], i) => {
    const w = i === 3 ? 168 : 150;
    body.push(gradCard(UID, 'proj', x, 214, w, 44, '#9fb0c6', 8));
    body.push(cap(x + 12, 234, t, { size: 9.5, weight: '650', color: 'var(--ink-soft)' }));
    body.push(cap(x + 12, 250, s, { size: 8.5 }));
  });

  body.push(sealCallout(36, 270, 648, 40, [
    'Llama-3 直报 BF16 MFU 38–43%（隐含峰值 ≈989–1000 TFLOPS）；OLMo 2 不报 MFU/GPU-hours，只给总 FLOPs 与原始日志',
    '四个开关全部对齐之前，「A 家 MFU 比 B 家高 5 个点」不能说明谁更高效',
  ]));

  return scene(720, 322, body, { label: 'MFU 分母选择：DeepSeek-V3 由 GPU-hours 反推每 GPU 约 3.43e14 FLOPS，除 BF16 峰值 989 得 35%、除 FP8 峰值 1979 得 17%，条按 4px/% 真比例；比较前对齐分子 N/N_act、重算、dense/sparse、精度档四个开关' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '04-data-parallelism/01-dp-and-ddp', replacesBlock: 0, title: 'ring all-reduce：scatter-reduce + all-gather', svg: ringAllReduce },
  { dim: 'training', slug: '04-data-parallelism/01-dp-and-ddp', replacesBlock: 1, title: 'DDP bucket overlap：梯度就绪即通信', svg: bucketOverlap },
  { dim: 'training', slug: '04-data-parallelism/01-dp-and-ddp', afterHeading: /^## 1\. /, title: 'DP 平均梯度 = 大 batch 梯度（空间 × 时间两轴）', svg: gradientAverage },
  { dim: 'training', slug: '04-data-parallelism/02-zero', replacesBlock: 0, title: 'DP vs ZeRO-1：通信量严格相等', svg: dpVsZero1 },
  { dim: 'training', slug: '04-data-parallelism/02-zero', replacesBlock: 1, title: 'ZeRO-3 逐层节奏：聚 → 算 → 散', svg: zero3Rhythm },
  { dim: 'training', slug: '04-data-parallelism/02-zero', afterHeading: /^## 1\. /, title: 'ZeRO 三阶显存阶梯（7.5B@d64：120→31.4→16.6→1.88 GB）', svg: zeroStageLadder },
  { dim: 'training', slug: '04-data-parallelism/02-zero', afterHeading: /^### 5\.1 /, title: 'ZeRO-Offload：GPU/CPU 唯一最优划分 + 4N 下界', svg: offloadPartition },
  { dim: 'training', slug: '04-data-parallelism/02-zero', afterHeading: /^### 5\.3 /, title: 'ZeRO++：跨节点通信 3M → 0.75M（4 倍压缩）', svg: zeroPlusPlus },
  { dim: 'training', slug: '04-data-parallelism/03-fsdp', replacesBlock: 0, title: 'FSDP 单 unit 生命周期与预取重叠', svg: fsdpUnitLifecycle },
  { dim: 'training', slug: '04-data-parallelism/03-fsdp', afterHeading: /^## 1\. /, title: 'hybrid sharding：组内分片 + 组间复制，跨机 ÷G', svg: hybridSharding },
  { dim: 'training', slug: '04-data-parallelism/03-fsdp', afterHeading: /^## 2\. /, title: 'FlatParameter：flatten-concat-chunk + 粒度旋钮', svg: flatParam },
  { dim: 'training', slug: '04-data-parallelism/04-memory-and-comms-accounting', replacesBlock: 0, title: 'DP / ZeRO / FSDP 家族决策树', svg: memoryDecisionTree },
  { dim: 'training', slug: '04-data-parallelism/04-memory-and-comms-accounting', afterHeading: /^## 3\. /, title: '临界算例：70B Z3@d8 对 H200 只剩 0.7 GiB', svg: criticalBudget },
  { dim: 'training', slug: '04-data-parallelism/04-memory-and-comms-accounting', afterHeading: /^## 4\. /, title: '通信显性化：计算 ∝ 1/d，通信与 d 无关 → 交点', svg: commsCrossover },
  { dim: 'training', slug: '04-data-parallelism/04-memory-and-comms-accounting', afterHeading: /^## 5\. /, title: 'MFU：分母选择差一倍（35% vs 17%）+ 四开关', svg: mfuDenominator },
];
