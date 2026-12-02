// gpu P5（05-kernel-compute-primitives）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉基准 gpu-p02.mjs（渐变卡+软阴影+生长条+缓动脉冲+设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// census：5.1 block0 reduction tree / block1 shfl_down / block2 Blelloch；
//         5.2 block0 嵌套循环（伪代码，不画）/ block1 五层实体 / block2 producer-consumer 体（伪代码，不画）/ block3 mainloop 时序；
//         5.3 block0 三变体 IO / block1 ln_fwd 五段（伪代码，不画）；5.4 block0 三类策略。
// 补图（afterHeading）：5.1 §4 grid 归约三方案 / 5.2 §8 利用率分解 / 5.3 §4 norm 结构 / 5.4 §4 register 预算悬崖。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p01/p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// SVG 文本转义（模板参数 <...> 等尖括号须转义，否则被当标签丢弃）
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// 设计化 callout（朱砂水洗底，取代密集 monospace dump）
const sealCallout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, color: 'var(--seal-deep)' });

/* ============================================================
 * 5.1 §2（block 0）— reduction tree + 四级归约（读一遍达下界）
 * ============================================================ */
function reductionTree() {
  const UID = 'g5a';
  const body = [];
  body.push(gradDefs(UID, [['leaf', '#f7edde', '#f0e1c8'], ['mid', '#eef1f4', '#e2e7ec'], ['root', '#c4503f', '#a83228'], ['h0', '#f7edde', '#f0e1c8'], ['h1', '#f4f0e3', '#ece4d0'], ['h2', '#eef1f4', '#e2e7ec'], ['h3', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, '求和快慢由搬运决定：每个数只从 HBM 读一次，就碰到 20.02 μs 的下界', { size: 12, color: 'var(--ink-soft)' }));

  // 左：8 个数二叉树
  body.push(zone({ x: 36, y: 44, w: 336, h: 192, label: '8 个数的小例子：7 次加法、3 层' }));
  const leafX = [56, 96, 136, 176, 216, 256, 296, 336];
  leafX.forEach((x, i) => {
    body.push(gradCard(UID, 'leaf', x - 15, 72, 30, 20, '#cbb98d', 5));
    body.push(cap(x, 86, `x${i}`, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  const l0 = [['a', 76], ['b', 156], ['c', 236], ['d', 316]];
  l0.forEach(([t, cx]) => {
    body.push(gradCard(UID, 'mid', cx - 18, 112, 36, 22, '#aebcd2', 6));
    body.push(cap(cx, 127, t, { mono: true, size: 10.5, anchor: 'middle' }));
  });
  const l1 = [['ab', 116], ['cd', 276]];
  l1.forEach(([t, cx]) => {
    body.push(gradCard(UID, 'mid', cx - 22, 152, 44, 22, '#aebcd2', 6));
    body.push(cap(cx, 167, t, { mono: true, size: 10.5, anchor: 'middle' }));
  });
  body.push(gradCard(UID, 'root', 170, 192, 52, 24, '#a83228', 6));
  body.push(cap(196, 208, 'abcd', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  // 叶 → 层0
  leafX.forEach((x, i) => {
    const cx = l0[Math.floor(i / 2)][1];
    const d = `M ${x} 92 C ${x} 102, ${cx} 102, ${cx} 112`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (i % 2 === 0) body.push(easePulse(d, i * 0.12, 1.3));
  });
  // 层0 → 层1 → 根
  [[76, 116], [156, 116], [236, 276], [316, 276]].forEach(([a, b], i) => {
    const d = `M ${a} 134 C ${a} 144, ${b} 142, ${b} 152`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 0.5 + i * 0.15, 1.3));
  });
  [[116, 196], [276, 196]].forEach(([a, b], i) => {
    const d = `M ${a} 174 C ${a} 184, ${b} 182, ${b} 192`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 1.1 + i * 0.2, 1.3));
  });
  body.push(cap(196, 230, '层0→1→2：4 / 2 / 1 次并行加法，结果汇到树顶', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 右：四级归约
  body.push(zone({ x: 392, y: 44, w: 292, h: 252, label: '同一个 kernel 的四级归约（256 线程/block）' }));
  const hier = [
    ['h0', 'register：每线程串行加 64 个数', '从 HBM 每个数只读一次', '#cbb98d'],
    ['h1', 'warp：32 线程 shuffle 5 步', '不碰 shared（§3）', '#c6c0af'],
    ['h2', 'block：8 个部分和过 shared', 'warp0 再 shuffle 3 步（§4）', '#aebcd2'],
    ['h3', 'grid：1024 个部分和末趟归约', 'atomic / 两趟 / cooperative', '#9fb0c6'],
  ];
  hier.forEach(([g, t, s, stroke], i) => {
    const y = 70 + i * 56;
    body.push(gradCard(UID, g, 408, y, 260, 48, stroke));
    body.push(`<text class="dia-title" x="424" y="${y + 20}" font-size="10.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="424" y="${y + 38}" font-size="8.5">${s}</text>`);
    if (i < 3) {
      body.push(arrowHead(538, y + 56, 0, 1));
      body.push(`<path class="dia-edge" d="M 538 ${y + 48} V ${y + 56}"/>`);
      body.push(easePulse(`M 538 ${y + 48} V ${y + 56}`, 0.4 + i * 0.3, 1.2));
    }
  });

  body.push(cap(36, 318, '主例 2^24 = 16777216 个 fp32：读 67.11 MB ÷ 3352 GB/s = 20.02 μs；部分和只写 4 KB（占 0.0061%）', { size: 10 }));
  body.push(cap(36, 338, 'work 一样、depth 差 70 万倍：串行要 16777215 步，平衡树只要 24 步；本 kernel 层级拼接约 81 步', { size: 10 }));
  body.push(sealCallout(36, 350, 648, '优化目标是省搬运不是省加法：强度 0.25 FLOP/byte，离 fp32 ridge≈20 差约 80 倍 → memory-bound'));
  body.push(cap(36, 394, 'Brent 调度：每线程先串行加 64 个，再把树的上层摊给并行——理想约 W/p + D ≈ 64+24 = 88 步（p = 262144 线程）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'reduction tree：8 个数二叉树 7 次加法 3 层，右侧 register warp block grid 四级归约，主例 2 的 24 次方个 fp32 读 67.11 MB 得 20.02 微秒下界，强度 0.25 远低于 ridge 20 属 memory-bound' }).svg();
}

/* ============================================================
 * 5.1 §3（block 1）— warp shuffle：down 形 lane 态 + butterfly + 流量对比
 * ============================================================ */
function warpShuffle() {
  const UID = 'g5b';
  const body = [];
  body.push(gradDefs(UID, [['cell', '#fbf7ef', '#f4ecdd'], ['hot', '#f8ebe6', '#f1d8cf'], ['bfly', '#f8ebe6', '#f1d8cf']]));
  const cx = [140, 212, 284, 356, 428, 500, 572, 644];

  body.push(cap(36, 26, 'warp shuffle 不碰 shared，直接在寄存器间换数：down 形结果聚到 lane0，xor 形每个 lane 都拿到和', { size: 12, color: 'var(--ink-soft)' }));

  // down 形 lane 态表
  body.push(zone({ x: 36, y: 44, w: 648, h: 142, label: '__shfl_down_sync：8 lane 小例（offset 4,2,1）；32 lane 全形 16,8,4,2,1 共 5 步' }));
  body.push(cap(48, 78, 'lane', { mono: true, size: 9 }));
  cx.forEach((x, i) => body.push(cap(x, 78, String(i), { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink)' })));
  const rows = [
    ['初始', ['x0', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7'], [0, 0, 0, 0, 0, 0, 0, 0]],
    ['off=4', ['x0+x4', 'x1+x5', 'x2+x6', 'x3+x7', 'x4', 'x5', 'x6', 'x7'], [0, 0, 0, 0, 1, 1, 1, 1]],
    ['off=2', ['x0+x4+x2+x6', 'x1+x5+x3+x7', 'x2+x6', 'x3+x7', '·', '·', '·', '·'], [0, 0, 0, 0, 1, 1, 1, 1]],
    ['off=1', ['Σx0..x7', '·', '·', '·', '·', '·', '·', '·'], [2, 1, 1, 1, 1, 1, 1, 1]],
  ];
  rows.forEach(([lab, cells, faint], ri) => {
    const y = 100 + ri * 24;
    body.push(cap(48, y, lab, { mono: true, size: 9 }));
    cells.forEach((t, ci) => {
      const hot = faint[ci] === 2;
      body.push(`<rect x="${cx[ci] - 34}" y="${y - 14}" width="68" height="19" rx="4" fill="${hot ? `url(#${UID}-hot)` : `url(#${UID}-cell)`}" stroke="${hot ? 'var(--seal)' : '#cbb98d'}" stroke-width="1"/>`);
      body.push(cap(cx[ci], y, t, { mono: true, size: 8.5, anchor: 'middle', color: faint[ci] === 1 ? 'var(--ink-faint)' : hot ? 'var(--seal-deep)' : 'var(--ink)' }));
    });
  });
  body.push(cap(36, 198, '图例：·＝该 lane 值不再跟踪，结果只取 lane0。越界不环绕（PG「will not wrap around」）：高位 lane 拿回自己的旧值，只有 lane0 轨迹干净', { size: 9.5 }));

  // butterfly 对照
  body.push(zone({ x: 36, y: 210, w: 648, h: 80, label: '__shfl_xor_sync：butterfly（每个 lane 都要结果的全归约）' }));
  cx.forEach((x, i) => {
    body.push(`<rect x="${x - 30}" y="250" width="60" height="20" rx="4" fill="url(#${UID}-bfly)" stroke="var(--seal)" stroke-width="1"/>`);
    body.push(cap(x, 264, 'Σ', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  // butterfly 第 0 步（⊕1）：相邻 lane 两两交换，用弧线表达配对而非链式直线
  for (let i = 0; i < 7; i += 2) {
    body.push(`<path class="dia-edge" d="M${cx[i]} 250 Q${(cx[i] + cx[i + 1]) / 2} 238 ${cx[i + 1]} 250"/>`);
  }
  body.push(cap(360, 282, 'butterfly：第 d 步 lane ℓ 与 ℓ⊕2^d 交换相加（图示 ⊕1 相邻对），5 步后每个 lane 都持全和（FA2 quad 行归约即 4 lane 子组）', { size: 9, anchor: 'middle' }));

  // shared 流量对比（生长条）
  body.push(cap(36, 306, 'block 级 shared 流量（命题 3，8 warp）：shuffle 方案只要 64 B，朴素 shared tree 要 4084 B', { size: 10.5 }));
  body.push(cap(150, 327, 'shuffle 64 B', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="316" width="${64 * 0.11}" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(150, 351, '朴素 4084 B', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="340" width="${4084 * 0.11}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(160 + 4084 * 0.11 + 8, 351, '省 63.8 倍', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(sealCallout(36, 364, 648, 'conflict 0（shared 流量 0）· barrier 1 对 8 · shuffle 吞吐 32 results/cycle/SM；redux.sync 加法仅 u32/s32 → fp32 求和仍走 shuffle tree', { h: 28, size: 9.5 }));

  return scene(720, 402, body, { label: 'warp shuffle：down 形八 lane 逐 offset 状态表 lane0 持全和，xor butterfly 每 lane 持全和，block 级 shared 流量 64 B 对朴素 4084 B 省 63.8 倍' }).svg();
}

/* ============================================================
 * 5.1 §4（afterHeading）— grid 归约三方案 + 确定性 + 精度
 * ============================================================ */
function gridReduce() {
  const UID = 'g5k';
  const body = [];
  body.push(gradDefs(UID, [['src', '#f7edde', '#f0e1c8'], ['a', '#f8ebe6', '#f1d8cf'], ['b', '#ecf2ec', '#dfe9df'], ['c', '#eef1f4', '#e2e7ec'], ['d', '#f4f0e3', '#ece4d0'], ['res', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'block 之间没有 shared、没有 barrier：grid 归约必须走 global 内存 + 显式同步，四条路各有取舍', { size: 12, color: 'var(--ink-soft)' }));

  // 源：1024 个 block partial
  body.push(gradCard(UID, 'src', 36, 50, 150, 44, '#cbb98d'));
  body.push(`<text class="dia-title" x="111" y="70" text-anchor="middle" font-size="11">1024 个 block 部分和</text>`);
  body.push(`<text class="dia-sub dia-mono" x="111" y="86" text-anchor="middle" font-size="8.5">每个 4 B，共 4 KB</text>`);

  // 四方案卡（左名/右确定性）
  const schemes = [
    ['a', 'atomic 单趟', '1 kernel · 1024 次同址 L2 RMW', '结果不可复现', '#cf9d92', true],
    ['b', 'two-pass 双 kernel', '2 kernel · 写+读 8 KB', '固定索引序 → 确定', '#a9bfa9', false],
    ['c', 'cooperative 单 kernel', '1 kernel · grid sync · 写+读 8 KB', '确定（需共驻留）', '#aebcd2', false],
    ['d', 'last-block 变体', '1 kernel · fence+取票 · 写+读 8 KB', '末 block 固定序 → 确定', '#c6c0af', false],
  ];
  schemes.forEach(([g, name, cost, det, stroke, bad], i) => {
    const y = 116 + i * 56;
    body.push(gradCard(UID, g, 220, y, 464, 48, stroke));
    body.push(`<text class="dia-title" x="236" y="${y + 20}" font-size="11.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="236" y="${y + 38}" font-size="8.5">${cost}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 29}" text-anchor="end" font-size="10" fill="${bad ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${bad ? ' font-weight="650"' : ''}>${det}</text>`);
    const d = `M 186 72 C 200 72, 206 ${y + 24}, 220 ${y + 24}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 0.2 + i * 0.3, 1.4));
    body.push(arrowHead(220, y + 24, 1, 0));
  });

  // 精度对比（串行 vs tree）
  body.push(cap(36, 354, 'tree 不仅快还更准：每个输入经过的加法次数决定舍入累积（fp32 单位舍入 2^-24）', { size: 10 }));
  body.push(cap(150, 375, '串行链', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="364" width="300" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(468, 375, '误差系数 ≈ 1（一阶界已无意义）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(150, 399, '平衡 tree', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="388" width="${24 * 1.4}" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(160 + 24 * 1.4 + 8, 399, '系数 24×2^-24 ≈ 1.43×10^-6', { size: 9 }));
  body.push(sealCallout(36, 412, 648, '例：2^24+2 个 1 求和，串行累加到 2^24 后停滞、吞掉末两个 1 得 16777216；tree 得真值 16777218——差 2 个整单位', { h: 28, size: 9.5 }));

  return scene(720, 450, body, { label: 'grid 归约四方案：atomic 单趟不可复现，two-pass cooperative last-block 确定，右侧标确定性；下方串行误差系数约 1 对平衡 tree 1.43e-6，2 的 24 次方加 2 个 1 串行吞项差 2' }).svg();
}

/* ============================================================
 * 5.1 §5（block 2）— Blelloch scan：up-sweep 树 + down-sweep 前缀
 * ============================================================ */
function blellochScan() {
  const UID = 'g5c';
  const body = [];
  body.push(gradDefs(UID, [['leaf', '#f7edde', '#f0e1c8'], ['mid', '#eef1f4', '#e2e7ec'], ['root', '#c4503f', '#a83228'], ['out', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'Blelloch scan 两趟：先向上归约出子块和，再向下把前缀分发回每个位置——2 倍 work 换 log 深度', { size: 12, color: 'var(--ink-soft)' }));

  // up-sweep 树
  body.push(zone({ x: 36, y: 44, w: 648, h: 178, label: 'up-sweep（右节点 += 左节点）：x = [1,2,3,4,5,6,7,8]' }));
  const leafX = [72, 154, 236, 318, 400, 482, 564, 646];
  const leafV = [1, 2, 3, 4, 5, 6, 7, 8];
  leafX.forEach((x, i) => {
    body.push(gradCard(UID, 'leaf', x - 16, 192, 32, 20, '#cbb98d', 5));
    body.push(cap(x, 206, String(leafV[i]), { mono: true, size: 10, anchor: 'middle' }));
  });
  const up0 = [[3, 113], [7, 277], [11, 441], [15, 605]];
  up0.forEach(([v, cx]) => {
    body.push(gradCard(UID, 'mid', cx - 20, 152, 40, 22, '#aebcd2', 6));
    body.push(cap(cx, 167, String(v), { mono: true, size: 10.5, anchor: 'middle' }));
  });
  const up1 = [[10, 195], [26, 523]];
  up1.forEach(([v, cx]) => {
    body.push(gradCard(UID, 'mid', cx - 22, 110, 44, 22, '#aebcd2', 6));
    body.push(cap(cx, 125, String(v), { mono: true, size: 10.5, anchor: 'middle' }));
  });
  body.push(gradCard(UID, 'root', 337, 74, 44, 24, '#a83228', 6));
  body.push(cap(359, 90, '36', { mono: true, size: 11.5, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  leafX.forEach((x, i) => {
    const cx = up0[Math.floor(i / 2)][1];
    const d = `M ${x} 192 C ${x} 182, ${cx} 184, ${cx} 174`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (i % 2 === 0) body.push(easePulse(d, 2.3, 2.4));
  });
  [[113, 195], [277, 195], [441, 523], [605, 523]].forEach(([a, b]) => {
    body.push(`<path class="dia-edge" d="M ${a} 152 C ${a} 142, ${b} 142, ${b} 132"/>`);
  });
  [[195, 359], [523, 359]].forEach(([a, b]) => {
    body.push(`<path class="dia-edge" d="M ${a} 110 C ${a} 100, ${b} 102, ${b} 98"/>`);
  });
  body.push(cap(392, 90, '根 = 总和 36 → 置根为 0', { size: 9, color: 'var(--seal-deep)' }));

  // down-sweep 结果
  body.push(cap(36, 246, 'down-sweep（左↔右 swap）把前缀分发下去 → exclusive scan y = [0,1,3,6,10,15,21,28]', { size: 10.5 }));
  const yV = [0, 1, 3, 6, 10, 15, 21, 28];
  leafX.forEach((x, i) => {
    body.push(`<rect x="${x - 26}" y="256" width="52" height="22" rx="4" fill="url(#${UID}-out)" stroke="var(--seal)" stroke-width="1"/>`);
    body.push(cap(x, 271, String(yV[i]), { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(360, 296, '核对：末项 28 + x[7]=8 = 总和 36 ✓；一次 swap 同时把前缀送给左子、给右子构造前缀（命题 5 不变式）', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 322, 'work/depth（命题 4）：up/down 各 n−1 次加法 + n−1 次交换，W = 2(n−1)、D = 2log₂n；2^24 给 33554430 加法 / 深度 48', { size: 10 }));
  body.push(sealCallout(36, 334, 648, '对 offset-doubling（work 约 4.03 亿）省 12 倍 work；scan 读+写 2n·bytes = 134.22 MB / 40.04 μs，恰是 reduction 的 2 倍', { h: 28, size: 9.5 }));

  return scene(720, 372, body, { label: 'Blelloch scan：up-sweep 二叉树归约出根总和 36，置根零后 down-sweep 交换分发前缀得 exclusive scan 0 1 3 6 10 15 21 28，work 两倍深度对数' }).svg();
}

/* ============================================================
 * 5.2 §3（block 1）— CUTLASS 五层实体 + tile 层级数据流
 * ============================================================ */
function cutlassHierarchy() {
  const UID = 'g5d';
  const body = [];
  body.push(gradDefs(UID, [['L0', '#eef1f4', '#e2e7ec'], ['L1', '#e9edf2', '#d9e1ea'], ['L2', '#ecf2ec', '#dfe9df'], ['L3', '#f4f0e3', '#ece4d0'], ['L4', '#f8ebe6', '#f1d8cf'], ['hbm', '#f5efe2', '#ece2cd'], ['shm', '#f7edde', '#f0e1c8'], ['tc', '#f8ebe6', '#f1d8cf'], ['reg', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 26, 'CUTLASS 4.9.0 五层实体（SM90）：device→kernel→collective→CuTe→instruction，tile 128×128×64', { size: 12, color: 'var(--ink-soft)' }));

  // 左：五层实体链
  const layers = [
    ['L0', 'device', 'GemmUniversal', 'gemm_universal.h L142/L289 · initialize L398', '#aebcd2'],
    ['L1', 'kernel', 'GemmUniversal<Mainloop,Epilogue,Sched>', 'sm90_gemm_tma_warpspecialized.hpp L65 · operator() L269', '#9fb0c6'],
    ['L2', 'collective', 'CollectiveMma + CollectiveEpilogue', 'sm90_mma_tma_gmma_ss_warpspecialized.hpp L72', '#a9bfa9'],
    ['L3', 'CuTe', 'TiledMMA / ThrMMA + Layout', 'mma_atom.hpp L211/L460 · layout.hpp L99', '#c6c0af'],
    ['L4', 'instruction', 'wgmma.mma_async m64n128k16', 'mma_sm90_gmma.hpp · bf16 SS 形 L2842', '#cf9d92'],
  ];
  layers.forEach(([g, name, ent, file, stroke], i) => {
    const y = 56 + i * 62;
    body.push(gradCard(UID, g, 36, y, 320, 52, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 21}" font-size="11">${name}：<tspan class="dia-mono" font-size="9.5">${esc(ent)}</tspan></text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 40}" font-size="7.5">${file}</text>`);
    if (i < 4) {
      body.push(`<path class="dia-edge" d="M 196 ${y + 52} V ${y + 62}"/>`);
      body.push(arrowHead(196, y + 62, 0, 1));
      body.push(easePulse(`M 196 ${y + 52} V ${y + 62}`, i * 0.3, 1.2));
    }
  });
  body.push(cap(36, 374, '2.x 显式目录 threadblock/warp/thread → 3.x/4.x collective + CuTe 代数（层级藏进模板组合）', { size: 9 }));

  // 右：tile 层级数据流
  body.push(zone({ x: 380, y: 44, w: 304, h: 322, label: 'tile 层级数据流（每 block 每 K tile）' }));
  const flow = [
    ['hbm', 'HBM → L2（TMA）', '32768 B 无 L2；有效 ÷11.49 ≈ 2852 B', '#cbb98d'],
    ['shm', 'shared（4 stage × 32768 B）', 'A/B 描述符直喂 · swizzle 落位', '#c6c0af'],
    ['tc', 'Tensor Core（wgmma ×8/tile）', 'shared→TC 49152 B（B 读两遍）· 96 B/cycle', '#cf9d92'],
    ['reg', 'register 累加器（fp32）', '128 regs/thread · k 方向归约 D 驻留', '#aebcd2'],
  ];
  flow.forEach(([g, t, s, stroke], i) => {
    const y = 70 + i * 68;
    body.push(gradCard(UID, g, 396, y, 272, 44, stroke));
    body.push(`<text class="dia-title dia-mono" x="412" y="${y + 19}" font-size="10.5">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="412" y="${y + 36}" font-size="8">${s}</text>`);
    if (i < 3) {
      body.push(`<path class="dia-edge" d="M 532 ${y + 44} V ${y + 68}"/>`);
      body.push(arrowHead(532, y + 68, 0, 1));
      body.push(easePulse(`M 532 ${y + 44} V ${y + 68}`, 0.4 + i * 0.4, 1.3));
    }
  });
  body.push(cap(396, 340, '强度 64 → 735（L2 波前修正，命题 1）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(396, 356, 'occupancy：shared 128 KB → 1 block/SM 绑定', { size: 9 }));

  body.push(cap(36, 398, '每 tile wgmma = (T_M/64)(T_N/128)(T_K/16) = 2×1×4 = 8 条；8×262144 = 2097152 FLOPs = 2×128×128×64 闭合（命题 2）', { size: 10 }));
  body.push(sealCallout(36, 410, 648, '512 cycles = 279.8 ns @1.83 GHz 与 t_comp 逐位吻合；SS fragment 是 64-bit 描述符不是数据，A/B 本体留在 shared', { h: 28, size: 9.5 }));

  return scene(720, 448, body, { label: 'CUTLASS 五层实体 device kernel collective CuTe instruction 自顶向下，右侧 tile 数据流 HBM 经 L2 到 shared 到 Tensor Core 到 register 累加器，每 tile 八条 wgmma' }).svg();
}

/* ============================================================
 * 5.2 §5（block 3）— SM90 warp-specialized mainloop 流水时序
 * ============================================================ */
function gemmMainloop() {
  const UID = 'g5e';
  const body = [];
  body.push(gradDefs(UID, [['prod', '#ecf2ec', '#dfe9df'], ['cons', '#f8ebe6', '#f1d8cf'], ['stage', '#f5efe2', '#ece2cd']]));

  body.push(cap(36, 26, 'SM90 mainloop（Stages=4 · T_K=64）：producer 发 TMA 搬数、consumer 发 wgmma 计算，release 滞后 1 个 tile', { size: 12, color: 'var(--ink-soft)' }));

  const X = (c) => 150 + c * 116;
  body.push(cap(140, 66, 'stage', { size: 9.5, anchor: 'end' }));
  for (let c = 0; c < 4; c++) body.push(cap(X(c) + 56, 66, c === 0 ? 'k' : `k+${c}`, { mono: true, size: 9.5, anchor: 'middle' }));

  // producer 泳道
  body.push(cap(140, 96, 'producer WG0', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(140, 110, '(warp0 elected)', { mono: true, size: 8, anchor: 'end' }));
  for (let c = 0; c < 4; c++) {
    body.push(gradCard(UID, 'prod', X(c), 80, 110, 30, '#a9bfa9', 7));
    body.push(cap(X(c) + 55, 99, `TMA A+B tile${c}`, { mono: true, size: 8.5, anchor: 'middle' }));
  }
  body.push(cap(200, 126, 'acq→2 条 op · expect_tx 32768', { mono: true, size: 8, anchor: 'end' }));

  // consumer 泳道
  body.push(cap(140, 162, 'consumer WG1', { mono: true, size: 9.5, anchor: 'end' }));
  for (let c = 0; c < 4; c++) {
    body.push(gradCard(UID, 'cons', X(c) + 30, 146, 110, 30, '#cf9d92', 7));
    body.push(cap(X(c) + 85, 165, `wgmma×8 tile${c}`, { mono: true, size: 8.5, anchor: 'middle' }));
  }
  body.push(cap(X(0) + 86, 192, 'wait→gemm→commit→wait<1>→release', { mono: true, size: 8, anchor: 'middle' }));

  // shared 缓冲环
  body.push(cap(140, 226, 'shared 缓冲', { mono: true, size: 9.5, anchor: 'end' }));
  for (let c = 0; c < 4; c++) {
    body.push(gradCard(UID, 'stage', X(c), 212, 110, 26, '#cbb98d', 6));
    body.push(cap(X(c) + 55, 229, `stage ${c}`, { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-soft)' }));
  }
  const ring = `M ${X(3) + 110} 225 H ${X(3) + 130} V 250 H ${X(0) - 10} V 225 H ${X(0)}`;
  body.push(`<path class="dia-edge dash" d="${ring}"/>`);
  body.push(easePulse(ring, 0.8, 2.6));
  body.push(cap(360, 264, '4 份循环复用（union：mainloop 与 epilogue 不同时用 shared）', { size: 9, anchor: 'middle' }));

  // producer→consumer 交接脉冲
  for (let c = 0; c < 3; c++) {
    const d = `M ${X(c) + 56} 110 C ${X(c) + 56} 128, ${X(c) + 86} 128, ${X(c) + 86} 146`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 0.3 + c * 0.4, 1.2));
  }

  body.push(sealCallout(36, 284, 648, 'release 时序：warpgroup_wait<1>（L547）先于 consumer_release（L551）—— wgmma 异步读 shared，提前 release 会覆写还在读的 tile', { h: 28, size: 9.5 }));
  body.push(cap(36, 330, 'pipeline 效率（4.4 命题 1）：无 L2 τ=1290.4 ns 装载主导；L2 波前修正 τ=279.8 ns 计算主导——同 kernel 流量假设换档，bound 翻转', { size: 10 }));
  body.push(cap(36, 350, 'L2 修正后 S_min = 1+⌈(261.6+112.3)/279.8⌉ = 3，Stages=4 留一份余量；cluster 2×1 multicast 再省 25%（1.610 GB）', { size: 10 }));

  return scene(720, 364, body, { label: 'SM90 mainloop 三泳道时序：producer 每 stage 发两条 TMA，consumer 错开发八条 wgmma，shared 四份循环，release 滞后一个 tile 防覆写' }).svg();
}

/* ============================================================
 * 5.2 §2（afterHeading）— L2 波前复用：把强度 64 抬过 ridge 295
 * ============================================================ */
function l2Wavefront() {
  const UID = 'g5f';
  const body = [];
  body.push(gradDefs(UID, [['f1', '#f4f0e3', '#ece4d0'], ['f2', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'L2 波前复用：单个 block 强度 64 低于 ridge 295，√132≈11.5 倍复用把 GEMM 推进平台区（补上 4.61 倍缺口）', { size: 12, color: 'var(--ink-soft)' }));

  // 波前网格：实心 r×c 方阵（132 block 全并发），行内共享 A、列内共享 B（命题 1）
  body.push(zone({ x: 36, y: 44, w: 300, h: 246, label: '波前 b=132 block（1 block/SM，实心方阵）' }));
  body.push(cap(186, 82, '实心方阵波前 r≈c≈√132≈11.49', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(186, 96, '示意 11 行 × 12 列 = 132 个 block', { size: 8.5, anchor: 'middle' }));
  const gx = 78, gy = 104, cw = 17, ch = 12, px = 19, py = 14, rows = 11, cols = 12;
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
    body.push(`<rect class="dia-mx-hot" x="${gx + j * px}" y="${gy + i * py}" width="${cw}" height="${ch}" rx="2"/>`);
  }
  // 第 0 行实线框 = 1 份 A tile 喂整行 c 个 block；第 0 列虚线框 = 1 份 B tile 喂整列 r 个 block
  body.push(`<rect x="${gx}" y="${gy}" width="${cols * px - (px - cw)}" height="${ch}" rx="2" fill="none" stroke="var(--seal-deep)" stroke-width="1.6"/>`);
  body.push(`<rect x="${gx}" y="${gy}" width="${cw}" height="${rows * py - (py - ch)}" rx="2" fill="none" stroke="var(--seal)" stroke-width="1.6" stroke-dasharray="3 2"/>`);
  body.push(cap(52, 272, '实线框：1 份 A tile 喂整行 c 个 block（行内共享）', { size: 8.5 }));
  body.push(cap(52, 286, '虚线框：1 份 B tile 喂整列 r 个 block（列内共享）', { size: 8.5 }));

  // 右：因子对比
  body.push(gradCard(UID, 'f1', 360, 56, 324, 52, '#c6c0af'));
  body.push(`<text class="dia-title" x="376" y="78" font-size="11">行优先 raster（c=32 封顶）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="376" y="96" font-size="9">因子 2b/(r+c) = 7.31 · 有效强度 467.7</text>`);
  body.push(gradCard(UID, 'f2', 360, 122, 324, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="376" y="144" font-size="11">方阵波前（r=c=√132）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="376" y="162" font-size="9">因子 11.49 · 有效强度 735.3 · 流量 186.9 MB</text>`);
  body.push(cap(360, 196, '命题 1：缩减因子 2b/(r+c)，方阵波前给 √b', { size: 9.5, color: 'var(--seal-deep)' }));

  // 强度条对 ridge
  body.push(cap(360, 224, '有效强度对 ridge 295（bf16）：', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="360" y="234" width="${64 * 0.32}" height="13" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(360 + 64 * 0.32 + 6, 244, '64（斜线区）', { mono: true, size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="360" y="252" width="${735 * 0.32}" height="13" rx="3" fill="var(--seal)"/>`);
  body.push(cap(360 + 735 * 0.32 + 6, 262, '735（平台区）', { mono: true, size: 8.5 }));
  body.push(`<line class="dia-edge strong" x1="${360 + 295 * 0.32}" y1="230" x2="${360 + 295 * 0.32}" y2="268"/>`);
  body.push(cap(360 + 295 * 0.32, 280, 'ridge 295', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 302, '带宽折算（方阵波前 + C 写 33.55 MB）：(186.9+33.55) MB ÷ 3352 GB/s = 65.8 μs < 算力地板 138.9 μs → compute-bound', { size: 10 }));
  body.push(cap(36, 322, '工作集核验：波前 panel ≈ 24.1 MB < L2 50 MB（容量侧成立）；raster/swizzle（sm90_tile_scheduler.hpp）是波前形状旋钮', { size: 10 }));
  body.push(sealCallout(36, 334, 648, '坑：拿 per-block 强度 64 断言 memory-bound——式 (2)(3) 是「无 L2 复用」上界设定，整 kernel bound 须用波前修正或实测', { h: 28, size: 9.5 }));

  return scene(720, 372, body, { label: 'L2 波前复用：132 block 实心方阵波前，每行 c 个 block 共享一份 A tile、每列 r 个 block 共享一份 B tile，缩减因子根号 132 约 11.49，有效强度 64 抬到 735 越过 ridge 295，bound 从 memory 翻到 compute' }).svg();
}

/* ============================================================
 * 5.2 §8（afterHeading）— MMA 利用率四因子分解
 * ============================================================ */
function mmaUtilization() {
  const UID = 'g5l';
  const body = [];
  body.push(gradDefs(UID, [['g', '#ecf2ec', '#dfe9df'], ['w', '#f7edde', '#f0e1c8'], ['m', '#eef1f4', '#e2e7ec'], ['e', '#f4f0e3', '#ece4d0'], ['res', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']], true));

  body.push(cap(36, 26, 'MMA 利用率拆成四个可核对的因子：形状填充 × 波次量化 × mainloop 忙碌 × epilogue 占比', { size: 12, color: 'var(--ink-soft)' }));

  // 四因子卡（横排，乘号连接）
  const fac = [
    ['g', 'U_geom', '1', '4096 被 128 整除，无 padding', '#a9bfa9'],
    ['w', 'U_wave', '0.9697', '末波只 100 block，32 个 SM 空转', '#cbb98d'],
    ['m', 'U_main', '1', 'L2 修正后计算主导，TC 满忙', '#aebcd2'],
    ['e', 'U_epi', '0.833', 'epilogue 串行占 0.2 t_main', '#c6c0af'],
  ];
  fac.forEach(([g, sym, val, note, stroke], i) => {
    const x = 36 + i * 162;
    body.push(gradCard(UID, g, x, 52, 150, 78, stroke));
    body.push(`<text class="dia-title dia-mono" x="${x + 75}" y="74" text-anchor="middle" font-size="11">${sym}</text>`);
    body.push(`<text class="dia-mono" x="${x + 75}" y="100" text-anchor="middle" font-size="17" fill="var(--ink)" font-weight="650">${val}</text>`);
    body.push(`<text class="dia-sub" x="${x + 75}" y="120" text-anchor="middle" font-size="7.5">${note}</text>`);
    if (i < 3) body.push(cap(x + 156, 95, '×', { size: 13, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  // 结果条
  body.push(gradCard(UID, 'res', 36, 148, 320, 46, '#a83228'));
  body.push(cap(52, 168, '合计 U ≈ 0.808', { size: 11, color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(52, 185, 'F_ach ≈ 989.5 × 0.808 = 799.6 TFLOPS', { mono: true, size: 9, color: 'var(--paper-raised)' }));
  body.push(gradCard(UID, 'bad', 380, 148, 304, 46, '#cf9d92'));
  body.push(cap(396, 168, '无 L2 复用：U ≈ 0.175', { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(396, 185, 'U_main = 279.8/1290.4 = 0.217 · 约 173 TFLOPS', { mono: true, size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(360, 214, 'L2 复用一项就值 4.6 倍利用率', { size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  // 利用率生长条对比
  body.push(cap(36, 244, 'achieved 对 peak（989.5 TFLOPS）：', { size: 9.5 }));
  body.push(cap(150, 265, '有 L2 复用', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="254" width="${0.808 * 480}" height="15" rx="3" fill="var(--seal)"/>`);
  body.push(cap(160 + 0.808 * 480 + 8, 265, '80.8%', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 291, '无 L2 复用', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="280" width="${0.175 * 480}" height="15" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(160 + 0.175 * 480 + 8, 291, '17.5%', { mono: true, size: 9.5 }));

  body.push(cap(36, 320, '4.61 恰是 ridge/强度 = 295/64 的 roofline 缺口：L2 因子 11.49 只需越过缺口就把 kernel 推进平台区，超出部分不再抬利用率', { size: 9.5 }));
  body.push(sealCallout(36, 332, 648, '公开锚：DeepGEMM「up to 1550 TFLOPS on H800」（FP8）÷ 峰值 1979 = 78.3%，与分解模型 80.8% 同量级；实测偏差归 11.2', { h: 28, size: 9.5 }));

  return scene(720, 370, body, { label: 'MMA 利用率四因子：U_geom 1 乘 U_wave 0.9697 乘 U_main 1 乘 U_epi 0.833 约 0.808 即 799.6 TFLOPS，无 L2 时 0.175，L2 复用值 4.6 倍，DeepGEMM 1550 对 1979 为 78.3 percent' }).svg();
}

/* ============================================================
 * 5.3 §2（block 0）— softmax 三变体 IO + online 增量更新
 * ============================================================ */
function softmaxVariants() {
  const UID = 'g5g';
  const body = [];
  body.push(gradDefs(UID, [['v0', '#f4f0e3', '#ece4d0'], ['v1', '#f7edde', '#f0e1c8'], ['v2', '#f8ebe6', '#f1d8cf'], ['m', '#eef1f4', '#e2e7ec'], ['l', '#f8ebe6', '#f1d8cf'], ['o', '#ecf2ec', '#dfe9df']], true));

  body.push(cap(36, 26, 'softmax 读几遍决定快慢：整行留在片上就达到读一遍写一遍的下界——差的全是搬运，不是计算', { size: 12, color: 'var(--ink-soft)' }));

  const variants = [
    ['v0', 'two-pass', '3 读 1 写', '↓x(max) ↓x(sum) ↓x(norm) ↑y', 268.44, 80.08, '#c9c4b8', '#c6c0af'],
    ['v1', 'online stream', '2 读 1 写', '↓x(max+sum 融合) ↓x(norm) ↑y', 201.33, 60.06, '#cbb98d', '#cbb98d'],
    ['v2', '行驻留', '1 读 1 写', '↓x(读进片上) [max→sum→norm] ↑y', 134.22, 40.04, 'var(--seal)', '#cf9d92'],
  ];
  variants.forEach(([g, name, rw, io, mb, us, bar, stroke], i) => {
    const y = 56 + i * 62;
    body.push(gradCard(UID, g, 36, y, 150, 48, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 21}" font-size="11.5">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 39}" font-size="9">${rw}</text>`);
    body.push(cap(200, y + 18, io, { mono: true, size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="200" y="${y + 26}" width="${mb * 1.3}" height="13" rx="3" fill="${bar}"/>`);
    body.push(cap(684, y + 36, `${mb} MB · ${us} μs`, { mono: true, size: 9, anchor: 'end' }));
  });
  body.push(cap(36, 248, '设定 4096×4096 fp32（n·bytes = 67.11 MB）；归约阶段 two-pass 读 2 遍对 online 读 1 遍，正是差额来源（命题 1）', { size: 9.5 }));

  // online 增量更新
  body.push(zone({ x: 36, y: 260, w: 648, h: 64, label: 'online 增量更新（式 2）：换基准因子 ≤1 是恒等变换，精确等价不引入近似' }));
  const m = node({ id: 'm', x: 52, y: 284, w: 180, h: 34, role: 'proj', title: 'm = max(m_old, 块 max)', mono: true, titleSize: 9.5 });
  const l = node({ id: 'l', x: 252, y: 284, w: 200, h: 34, role: 'attn', title: 'ℓ = e^(m_old−m)·ℓ_old + Σe^(x−m)', mono: true, titleSize: 8.5 });
  const o = node({ id: 'o', x: 472, y: 284, w: 196, h: 34, role: 'norm', title: 'O = e^(m_old−m)·O_old + Σe^(x−m)·v', mono: true, titleSize: 8.5 });
  body.push(m.svg, l.svg, o.svg);
  body.push(edge(m, l, { nodes: [m, l, o], pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'ml', arrow: false }));
  body.push(edge(l, o, { nodes: [m, l, o], pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'lo', arrow: false }));

  body.push(cap(36, 344, '行驻留条件 n_row·bytes ≤ shared 预算：4096 fp32 = 16 KB ≪ 227 KB opt-in；每 block 一行、256 线程各持 16 个数在 register', { size: 10 }));
  body.push(cap(36, 364, 'warp/block 归约映射（5.1）：线程内 16 串行 → shuffle 5 步 → 8 部分和进 shared 32 B → warp0 shuffle 3 步（shared 流量 64 B）', { size: 10 }));
  body.push(sealCallout(36, 376, 648, 'compute 侧：exp 走 SFU 16 results/cycle/SM，地板 4.34 μs ≪ 带宽地板 40.04 μs（9.2 倍裕量）→ memory-bound 确定', { h: 28, size: 9.5 }));
  body.push(cap(36, 422, 'exp2 trick（FA2 softmax.h L79/L86）：log2e 折进 scale，exp2f 对齐 SFU 原生 ex2，乘减融成单条 FFMA', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 434, body, { label: 'softmax 三变体 IO：two-pass 三读一写 268 MB，online 两读一写 201 MB，行驻留一读一写 134 MB 达下界；底部 online 增量更新 m ℓ O 换基准恒等' }).svg();
}

/* ============================================================
 * 5.3 §3（afterHeading）— Welford 在线方差 + Chan 并行合并
 * ============================================================ */
function welfordChan() {
  const UID = 'g5h';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['good', '#ecf2ec', '#dfe9df'], ['a', '#eef1f4', '#e2e7ec'], ['b', '#f4f0e3', '#ece4d0'], ['mg', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '方差不能拿 E[x²]−E[x]² 硬算：两个相近大数相减，fp32 算出 −8（真值 1.25）——Welford 改维护中心化平方和', { size: 12, color: 'var(--ink-soft)' }));

  // 左：朴素 vs Welford
  body.push(zone({ x: 36, y: 44, w: 320, h: 152, label: 'x = [10001,10002,10003,10004]（均值 10002.5）' }));
  body.push(gradCard(UID, 'bad', 52, 70, 288, 44, '#cf9d92'));
  body.push(cap(68, 90, '朴素 E[x²]−E[x]² = −8.0', { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<text class="dia-sub" x="68" y="106" font-size="8.5">两相近大数相减 · ulp 8 ≫ 真差 1.25</text>`);
  body.push(gradCard(UID, 'good', 52, 126, 288, 44, '#a9bfa9'));
  body.push(`<text class="dia-title" x="68" y="146" font-size="11">Welford M₂/c = 1.25 ✓</text>`);
  body.push(`<text class="dia-sub" x="68" y="162" font-size="8.5">累加中心化平方 (x−μ)² · 无大数相减</text>`);
  body.push(cap(196, 188, 'E[x²]≈1.0005×10⁸ 落在 ulp 8 的网格上，有效数字整体丢失', { size: 8.5, anchor: 'middle' }));

  // 右：Welford 状态 + Chan 合并
  body.push(zone({ x: 380, y: 44, w: 304, h: 152, label: 'Welford 增量（式 4）+ Chan 合并（式 5）' }));
  body.push(cap(396, 84, 'c←c+1 · δ=x−μ · μ←μ+δ/c', { mono: true, size: 9.5 }));
  body.push(cap(396, 100, 'M₂←M₂+δ·(x−μ_new)（命题 2 不变式）', { mono: true, size: 9.5 }));
  const a = node({ id: 'a', x: 396, y: 112, w: 130, h: 42, role: 'data', title: 'A=[1..4]', sub: 'c=4 μ=2.5 M₂=5', mono: true, titleSize: 9.5, subSize: 7.5 });
  const b = node({ id: 'b', x: 540, y: 112, w: 130, h: 42, role: 'data', title: 'B=[5..8]', sub: 'c=4 μ=6.5 M₂=5', mono: true, titleSize: 9.5, subSize: 7.5 });
  const mg = node({ id: 'mg', x: 448, y: 160, w: 176, h: 34, role: 'attn', title: '合并 μ=4.5 · M₂=42', mono: true, titleSize: 10 });
  body.push(a.svg, b.svg, mg.svg);
  body.push(edge(a, mg, { nodes: [a, b, mg], portFrom: a.bottom, portTo: mg.top, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'am', arrow: false }));
  body.push(edge(b, mg, { nodes: [a, b, mg], portFrom: b.bottom, portTo: mg.top, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'bm', arrow: false }));

  body.push(cap(36, 218, 'Chan 合并：M₂ = M₂,a + M₂,b + (μ_a−μ_b)²·c_a·c_b/c —— 5+5+(2.5−6.5)²×4×4/8 = 42，与 [1..8] 直算逐位相同（命题 3）', { size: 10 }));
  body.push(cap(36, 238, 'TE 归约层级（utils.cuh）：每 warp 基例 two-pass → warp 间 Chan 合并（warp_chan_upd_dynamic L672-701）→ 跨 CTA workspace+barrier', { size: 10 }));
  body.push(cap(36, 258, '数值稳定机制：M₂ 量级是方差本身（小），不是 E[x²]（大）——全程没有「两个大数相减」，消去无从发生', { size: 10, color: 'var(--seal-deep)' }));
  body.push(sealCallout(36, 270, 648, '坑：为省一趟归约用朴素公式，大偏移激活下 fp32 算出负方差/0 → rsqrt 得 NaN/Inf、loss 跳变；省归约的收益远小于数值崩溃的代价', { h: 28, size: 9.5 }));

  return scene(720, 308, body, { label: 'Welford 在线方差：朴素公式灾难消去算出负 8 而 Welford 给 1.25，右侧增量状态与 Chan 并行合并 A B 两组得均值 4.5 中心化平方和 42' }).svg();
}

/* ============================================================
 * 5.3 §4（afterHeading）— norm 归约结构 + 行驻留数据流 + 带宽下界
 * ============================================================ */
function normKernel() {
  const UID = 'g5m';
  const body = [];
  body.push(gradDefs(UID, [['ln', '#eef1f4', '#e2e7ec'], ['rms', '#ecf2ec', '#dfe9df'], ['stage', '#f7edde', '#f0e1c8'], ['out', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'LayerNorm / RMSNorm 与 softmax 同形：先归约再逐元素，行驻留后读一遍写一遍就达下界', { size: 12, color: 'var(--ink-soft)' }));

  // 左：LN vs RMS 归约结构
  body.push(gradCard(UID, 'ln', 36, 50, 320, 64, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="72" font-size="11.5">LayerNorm：要 mean + var 两个统计量</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="90" font-size="9">γ·(x−μ)/√(σ²+ε) + β</text>`);
  body.push(`<text class="dia-sub" x="52" y="106" font-size="8.5">Welford 一趟或 two-pass 两趟 · 每元素约 6 FLOP</text>`);
  body.push(gradCard(UID, 'rms', 36, 126, 320, 64, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="148" font-size="11.5">RMSNorm：只要 mean-square 一个</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="166" font-size="9">γ·x/√(Σx²/d + ε)</text>`);
  body.push(`<text class="dia-sub" x="52" y="182" font-size="8.5">少一个归约、少一次减法、少一个 β · 约 3 FLOP</text>`);

  // 右：TE 行驻留数据流（五段竖排）
  body.push(zone({ x: 380, y: 44, w: 304, h: 250, label: 'TE ln_fwd_tuned_kernel：每 CTA 多行，行驻留' }));
  const stages = [
    ['① 向量化 load + 转 fp32', 'bf16 输入 → compute_t fp32'],
    ['② Welford 统计 (μ, M₂)', 'Chan 合并（§3）'],
    ['③ rs = rsqrtf(rn·m2 + eps)', 'μ/rs 写回供反向'],
    ['④ 逐元素 normalize + γ/β', 'amax 追踪 → fp8 scale'],
    ['⑤ 向量化 store', 'γ/β 行循环外 load 一次、register 复用'],
  ];
  stages.forEach(([t, s], i) => {
    const y = 70 + i * 44;
    body.push(gradCard(UID, i === 4 ? 'out' : 'stage', 396, y, 272, 38, i === 4 ? '#cf9d92' : '#cbb98d', 7));
    body.push(`<text class="dia-title" x="410" y="${y + 16}" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="410" y="${y + 31}" font-size="8">${s}</text>`);
    if (i < 4) body.push(arrowHead(532, y + 44, 0, 1));
  });

  // 带宽下界（左栏内排布，避免与右栏 TE 五段相撞）
  body.push(cap(36, 214, '带宽下界（bf16，n=2^24）：读 33.55 + 写 33.55', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="224" width="${67.11 * 4}" height="15" rx="3" fill="var(--seal)"/>`);
  body.push(cap(36, 254, '= 67.11 MB ÷ 3352 GB/s = 20.02 μs', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 272, '每行 8 KB 行驻留轻松；强度 LN≈1.5、RMS≈0.75 FLOP/byte ≪ ridge 295', { size: 8.5 }));
  body.push(sealCallout(36, 306, 648, '优化杠杆与 softmax 同：少读几遍（行驻留）+ 融合下游算子（norm+residual+quant，5.4），不在算力', { h: 28, size: 9.5 }));

  return scene(720, 344, body, { label: 'norm kernel：LayerNorm 要 mean 加 var 两个统计量 RMSNorm 只要 mean-square，右侧 TE 行驻留五段 load 转 fp32 Welford rsqrt normalize store，bf16 读加写 67.11 MB 得 20.02 微秒下界 memory-bound' }).svg();
}

/* ============================================================
 * 5.4 §3（block 0）— 三类融合策略（驻留层 + 代表实体）
 * ============================================================ */
function fusionStrategies() {
  const UID = 'g5i';
  const body = [];
  body.push(gradDefs(UID, [['s0', '#f4f0e3', '#ece4d0'], ['s1', '#ecf2ec', '#dfe9df'], ['s2', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, '三类融合策略：各融不同的东西、各把中间值留在不同的片上层——免 HBM 往返是同一项计算', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['s0', '① 逐元素链', 'pointwise→pointwise→…', '中间值在 register', ['residual+ReLU · SiLU+mul', '量化 cast 链'], ['Inductor/Triton 自动生成'], '#c6c0af'],
    ['s1', '② reduction+逐元素', '归约→normalize→cast', '整行驻留 register/shared', ['LayerNorm/RMSNorm', '+γ/β+quant'], ['TE kernel（5.3）', '行驻留是前提'], '#a9bfa9'],
    ['s2', '③ GEMM epilogue', 'mainloop 累加器→bias/act/quant→store', '累加器在 register', ['CUTLASS ThreadEpilogueOp', '（5.2 §7）'], ['D=act(α·acc+β·C+bias)', '一趟写回'], '#cf9d92'],
  ];
  cards.forEach(([g, name, flow, layer, rep, note, stroke], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, g, x, 56, 204, 56, stroke));
    body.push(`<text class="dia-title" x="${x + 14}" y="78" font-size="11.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 14}" y="98" font-size="8">${flow}</text>`);
    body.push(zone({ x, y: 124, w: 204, h: 132 }));
    body.push(cap(x + 14, 146, layer, { size: 9.5, weight: '650', color: 'var(--ink)' }));
    body.push(cap(x + 14, 170, '代表：', { size: 9 }));
    rep.forEach((t, li) => body.push(cap(x + 14, 186 + li * 14, t, { size: 8.5 })));
    note.forEach((t, li) => body.push(cap(x + 14, 224 + li * 14, t, { size: 8.5, color: 'var(--ink-faint)' })));
    const d = `M ${x + 102} 112 V 124`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, i * 0.35, 1.3));
    body.push(arrowHead(x + 102, 124, 0, 1));
  });

  body.push(sealCallout(36, 274, 648, 'FlashAttention 是最大融合先例：S,P 从生到死在 SRAM，HBM 只读写 Q/K/V/O —— IO 从 Θ(T²) 降到 O(T²d²/M)，d=head 维、M=SRAM 元素容量（6.3）', { h: 28, size: 9.5 }));
  body.push(cap(36, 320, 'dequant 融合进 GEMM mainloop（Marlin W4A16）是更激进的一类（6.2）；三类都受 register/shared 预算约束（命题 2）', { size: 10 }));

  return scene(720, 334, body, { label: '三类融合策略：逐元素链中间值在 register，reduction 加逐元素整行驻留，GEMM epilogue 累加器在 register，各配代表实体' }).svg();
}

/* ============================================================
 * 5.4 §2（afterHeading）— 融合 IO 节省（k=4 链）+ 预算约束
 * ============================================================ */
function fusionSaving() {
  const UID = 'g5j';
  const body = [];
  body.push(gradDefs(UID, [['op', '#f4f0e3', '#ece4d0'], ['fz', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, '融合省的是中间 tensor 的写+读：k=4 链未融合搬 8×33.55=268.44 MB，融合后只剩首读尾写 67.11 MB', { size: 12, color: 'var(--ink-soft)' }));

  // 未融合链
  body.push(cap(36, 56, '未融合（k=4，每算子一读一写，中间 3 个 tensor 各写一次读一次）：', { size: 10 }));
  const ops = ['op1', 'op2', 'op3', 'op4'];
  ops.forEach((t, i) => {
    const x = 60 + i * 156;
    body.push(gradCard(UID, 'op', x, 68, 96, 34, '#c6c0af', 7));
    body.push(cap(x + 48, 89, t, { mono: true, size: 11, anchor: 'middle' }));
    if (i < 3) {
      const d = `M ${x + 96} 85 H ${x + 156}`;
      body.push(`<path class="dia-edge" d="${d}"/>`);
      body.push(easePulse(`M ${x + 96} 85 H ${x + 148}`, i * 0.3, 1.2));
      body.push(arrowHead(x + 156, 85, 1, 0));
      body.push(cap(x + 126, 78, '↓写↑读', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
      body.push(cap(x + 126, 116, 'HBM 往返', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
    }
  });
  body.push(cap(36, 134, '流量 2k·n·bytes = 8×33.55 = 268.44 MB（prefill T=4096 bf16）', { mono: true, size: 9.5 }));

  // 融合链
  body.push(cap(36, 162, '融合（中间值驻 register，HBM 只剩链首读 + 链尾写）：', { size: 10 }));
  body.push(gradCard(UID, 'fz', 60, 174, 560, 40, '#cf9d92'));
  body.push(`<text class="dia-title" x="340" y="199" text-anchor="middle" font-size="11.5">op1 → op2 → op3 → op4（一个 kernel，中间值不落 HBM）</text>`);
  body.push(`<path class="dia-edge" d="M 40 194 H 60"/>`);
  body.push(easePulse('M 40 194 H 60', 0.2, 1.4));
  body.push(cap(40, 186, '↓读', { mono: true, size: 8.5 }));
  body.push(`<path class="dia-edge" d="M 620 194 H 660"/>`);
  body.push(easePulse('M 620 194 H 660', 0.8, 1.4));
  body.push(arrowHead(660, 194, 1, 0));
  body.push(cap(648, 186, '↑写', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(36, 232, '流量 2n·bytes = 67.11 MB；节省 2(k−1)n·bytes = 201.33 MB / 60.06 μs（命题 1）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // decode vs prefill + 预算
  body.push(cap(36, 262, 'decode B=64（0.5 MiB）：k=4 省 3.15 MB / 0.94 μs，但省 3 次 launch ≈15 μs 是 IO 项 16 倍 → launch 主导', { size: 10 }));
  body.push(cap(36, 282, 'prefill T=4096（33.55 MB）：IO 项 60.06 μs 主导——判断融合值不值，先问 tensor 多大、链多长', { size: 10 }));
  body.push(sealCallout(36, 294, 648, '预算约束（命题 2）：R_th≈R₀+w；R₀=32→8 blocks，融合 w=64→R_th=96→2 blocks（occupancy 悬崖）；强压到 64 regs 则 spill 反噬', { h: 28, size: 9.5 }));
  body.push(cap(36, 340, '净收益：memory-bound 融合净赚（norm/softmax）；compute-bound 要权衡（GEMM epilogue 不占 mainloop TC 时间）；fan-out 使融合非无条件免费', { size: 9.5 }));

  return scene(720, 354, body, { label: '融合 IO 节省：k 等于 4 链未融合八遍 tensor 流量 268 MB，融合后首读尾写 67 MB 省 201 MB，decode launch 主导 prefill IO 主导，register 预算悬崖' }).svg();
}

/* ============================================================
 * 5.4 §4（afterHeading）— register 预算悬崖 + spill 反噬
 * ============================================================ */
function registerBudget() {
  const UID = 'g5n';
  const body = [];
  body.push(gradDefs(UID, [['base', '#ecf2ec', '#dfe9df'], ['fuse', '#f8ebe6', '#f1d8cf'], ['spill', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 26, '融合把中间值压进 register：链越长占用越多，跨过临界点 occupancy 阶跃下跌，强压则 spill 反噬', { size: 12, color: 'var(--ink-soft)' }));

  // 三档 register → blocks
  const tiers = [
    ['base', '基线逐元素 kernel', 'R₀ = 32 regs/thread', '8 blocks', 'occupancy 高', '#a9bfa9', 8],
    ['fuse', '融合 w=64 的链', 'R_th = 32+64 = 96', '2 blocks', 'occupancy 悬崖', '#cf9d92', 2],
    ['spill', '强压到 64 regs', '__launch_bounds__(256,4)', '4 blocks', '超额 32 regs 走 spill', '#cbb98d', 4],
  ];
  tiers.forEach(([g, name, reg, blk, note, stroke, nb], i) => {
    const y = 52 + i * 76;
    body.push(gradCard(UID, g, 36, y, 300, 64, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 22}" font-size="11">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 40}" font-size="9">${reg}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 56}" font-size="8.5">${note}</text>`);
    // 右侧 blocks 生长条（∝ resident blocks）
    body.push(cap(360, y + 22, 'resident blocks', { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="360" y="${y + 30}" width="${nb * 36}" height="18" rx="4" fill="${stroke}"/>`);
    body.push(cap(360 + nb * 36 + 8, y + 44, blk, { mono: true, size: 11, weight: '650', color: i === 1 ? 'var(--seal-deep)' : 'var(--ink)' }));
  });

  body.push(cap(36, 292, 'register 项 n_b ≤ ⌊R_file/(R_th·threads)⌋（3.4 式 (1)）：R_file=65536、256 threads/block，R_th 增则 n_b 减', { size: 9.5 }));
  body.push(sealCallout(36, 304, 648, 'spill 反噬：压 R_th 低于需求，超额中间值落 local memory（HBM backing），带宽掉约 160 倍——融合省的流量被 spill 流量反超', { h: 28, size: 9.5 }));
  body.push(cap(36, 350, '净收益判据：memory-bound 融合净赚（HBM 是瓶颈，省流量直接折时间）；compute-bound 要权衡（occupancy 降可能压 ILP/延迟隐藏）', { size: 10 }));

  return scene(720, 364, body, { label: 'register 预算悬崖：基线 R0 32 得 8 blocks，融合 w64 得 R_th 96 掉到 2 blocks，强压 64 regs 得 4 blocks 但超额 32 走 spill 带宽掉 160 倍反噬' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/01-reduction-scan',
    replacesBlock: 0,
    title: 'reduction tree：每个数只读一次达下界 —— 8 个数例 7 次加法 3 层，四级归约深度约 81',
    svg: reductionTree,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/01-reduction-scan',
    replacesBlock: 1,
    title: 'warp shuffle：down 形结果聚 lane0、xor 形每 lane 持和（shared 流量 64 B 对 4084 B）',
    svg: warpShuffle,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/01-reduction-scan',
    afterHeading: /^## 4\. /,
    title: 'grid 归约四方案：atomic 不可复现，two-pass/cooperative/last-block 确定；tree 还更准',
    svg: gridReduce,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/01-reduction-scan',
    replacesBlock: 2,
    title: 'Blelloch scan：up-sweep 归约子块和 + down-sweep 分发前缀（2 倍 work 换 log 深度）',
    svg: blellochScan,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/02-gemm-kernel-design',
    replacesBlock: 1,
    title: 'CUTLASS 五层实体 + tile 层级数据流：device→kernel→collective→CuTe→wgmma',
    svg: cutlassHierarchy,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/02-gemm-kernel-design',
    replacesBlock: 3,
    title: 'SM90 mainloop 流水：producer 发 TMA / consumer 发 wgmma，release 滞后 1 个 tile',
    svg: gemmMainloop,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/02-gemm-kernel-design',
    afterHeading: /^## 2\. /,
    title: 'L2 波前复用：√132≈11.49 倍把强度 64 抬到 735，bound 翻到 compute',
    svg: l2Wavefront,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/02-gemm-kernel-design',
    afterHeading: /^## 8\. /,
    title: 'MMA 利用率四因子分解：1×0.9697×1×0.833≈0.808，L2 复用一项值 4.6 倍',
    svg: mmaUtilization,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/03-softmax-layernorm-rmsnorm',
    replacesBlock: 0,
    title: 'softmax 三变体 IO：行驻留 1 读 1 写达下界，online 换基准恒等',
    svg: softmaxVariants,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/03-softmax-layernorm-rmsnorm',
    afterHeading: /^## 3\. /,
    title: 'Welford/Chan：朴素方差算出 −8 对 Welford 1.25，中心化 M₂ 免灾难消去',
    svg: welfordChan,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/03-softmax-layernorm-rmsnorm',
    afterHeading: /^## 4\. /,
    title: 'norm kernel：LN 要 mean+var、RMS 只要 mean-square，行驻留读一遍写一遍达下界',
    svg: normKernel,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/04-operator-fusion',
    replacesBlock: 0,
    title: '三类融合策略：逐元素链 / reduction+逐元素 / GEMM epilogue（各驻留层）',
    svg: fusionStrategies,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/04-operator-fusion',
    afterHeading: /^## 2\. /,
    title: '融合 IO 节省：k=4 省 201.33 MB / 60.06 μs —— (k−1) 个中间 tensor 免落地',
    svg: fusionSaving,
  },
  {
    dim: 'gpu',
    slug: '05-kernel-compute-primitives/04-operator-fusion',
    afterHeading: /^## 4\. /,
    title: 'register 预算悬崖：R₀=32→8 blocks，融合 R_th=96→2 blocks，强压则 spill 反噬',
    svg: registerBudget,
  },
];
