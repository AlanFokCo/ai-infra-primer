// gpu P10（10-fabric-and-scale-communication）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言对齐试点 gpu-p02.mjs（渐变卡+软阴影+缓动脉冲+设计化 callout+人话标签）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6；只用 dia-pulse/sig-bar（reduced-motion CSS 静态终态）。
// 数值硬规则：1:1 = 可重排无阻塞（非严格）；分层 ring 每 NIC 2(k-1)/k·M/8 vs 平环 2(n-1)/n·M；
//   SHARP 每 rank 发送 M（「up to 2×」上界披露非保证）；DeepEP 双锚 v1.2.1 机制 / main V2.5 接口（V1 hook ≠ 当前接口）；
//   ring 步拍 = 最慢边；overlap 阈值 BW 取环最慢边带宽。
// census：10.1 block0 两级 leaf-spine / block1 rail-optimized 4 rail；10.2 block0 分层 ring 三相；
//         10.3 block0 normal 两阶段（§4 ```c WarpRole 为伪代码不画）；
//         10.4 block0 双缓冲时序 / block1 逻辑环→物理 fabric（§3 两个 ```c 围栏不计）。
//         签名：10.2 §4 SHARP 网内聚合、10.3 §5 LL hook、10.3 §7 a2a incast。
//         新增 13 图补无图主要节（afterHeading 精确命中一行）：10.1 §3/§5/§6/§7、10.2 §5/§6/§7/§8、
//         10.3 §3/§6/§8、10.4 §3/§5。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿试点先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse。
const pathPulse = (d, { dur = 2.0, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/>` +
  `</circle>`;
const easePulse = (d, delay, dur = 1.8) => pathPulse(d, { dur, delay, r: 4 });

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影（沿试点 cacheHierarchy/amat 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;
// 设计化 callout：朱砂 wash 盒（坑/注意）与纸面 sunk 带（关键式）
const sealCallout = (x, y, w, h, lines) => {
  let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`;
  lines.forEach((t, i) => { s += cap(x + 12, y + 17 + i * 16, t, { size: 9.5, color: 'var(--seal-deep)' }); });
  return s;
};
const sunkBand = (x, y, w, h, text, mono = true) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { mono, size: 10.5, weight: '650' });

/* ============================================================
 * 10.1 §2（block 0）— 两级 leaf-spine 端口几何 + 规模上界
 * ============================================================ */
function fatTreeClos() {
  const UID = 'g10a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '两级 leaf-spine（1:1）：每 leaf 半口接 NIC、半口接 spine —— NIC 总数 = k²/2', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 648, 182, '#cbb98d'));
  body.push(cap(52, 70, '端口几何：k 口交换机，1:1 即每 leaf k/2 下行 + k/2 上行', { size: 9.5, color: 'var(--ink-faint)' }));
  const s1 = node({ id: 's1', x: 100, y: 84, w: 120, h: 36, role: 'op', title: 'spine_1', mono: true, titleSize: 10.5 });
  const s2 = node({ id: 's2', x: 300, y: 84, w: 120, h: 36, role: 'op', title: 'spine_2', mono: true, titleSize: 10.5 });
  const s3 = node({ id: 's3', x: 500, y: 84, w: 120, h: 36, role: 'op', title: 'spine_{k/2}', mono: true, titleSize: 10.5 });
  nodes.push(s1, s2, s3); body.push(s1.svg, s2.svg, s3.svg);
  body.push(cap(460, 106, '…', { size: 12, anchor: 'middle' }));
  const l1 = node({ id: 'l1', x: 60, y: 160, w: 100, h: 36, role: 'proj', title: 'leaf_1', mono: true, titleSize: 10.5 });
  const l2 = node({ id: 'l2', x: 220, y: 160, w: 100, h: 36, role: 'proj', title: 'leaf_2', mono: true, titleSize: 10.5 });
  const l3 = node({ id: 'l3', x: 440, y: 160, w: 100, h: 36, role: 'proj', title: 'leaf_k', mono: true, titleSize: 10.5 });
  nodes.push(l1, l2, l3); body.push(l1.svg, l2.svg, l3.svg);
  body.push(cap(380, 182, '…', { size: 12, anchor: 'middle' }));
  // NIC 组（每 leaf k/2 下行）
  [64, 224, 444].forEach((x0) => {
    for (let j = 0; j < 3; j++) body.push(`<rect x="${x0 + j * 28}" y="210" width="24" height="8" rx="2" fill="#ecf0f6" stroke="#aebcd2" stroke-width="0.8"/>`);
  });
  // leaf→NIC 下行边（半口接 NIC）
  [[110, [76, 104, 132]], [270, [236, 264, 292]], [490, [456, 484, 512]]].forEach(([cx, xs]) => {
    xs.forEach((nx) => body.push(`<line class="dia-edge" x1="${cx}" y1="196" x2="${nx}" y2="210" stroke-opacity="0.6"/>`));
  });
  body.push(cap(560, 218, 'NIC（每 leaf k/2 张）', { size: 8 }));
  // leaf→spine 上行（拓扑链接无向；高亮 leaf_1→spine_2 一条缓动脉冲）
  [['M 110 160 C 110 140, 160 140, 160 120', null], ['M 110 160 C 110 136, 360 140, 360 120', 0], ['M 110 160 C 110 132, 560 140, 560 120', null], ['M 270 160 C 270 140, 360 140, 360 120', null], ['M 490 160 C 490 140, 560 140, 560 120', null]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge${dl !== null ? ' strong' : ''}" d="${d}"/>`);
    if (dl !== null) { body.push(pathPulse(d, { dur: 1.4, delay: dl })); body.push(arrowHead(360, 120, 0, -1)); }
  });
  body.push(cap(36, 246, '每台 spine 的 k 口接全部 leaf（leaf 台数 ≤ k）；每 leaf k/2 上行接互异 spine → spine 台数 = k/2', { size: 9.5 }));

  // 规模上界表
  body.push(cap(36, 272, '层级', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(180, 272, '公式', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(330, 272, 'k=64', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(450, 272, 'k=144', { size: 9, color: 'var(--ink-faint)' }));
  const tiers = [
    ['两级', 'k²/2', '2048', '10368（XDR 手册逐字吻合）'],
    ['三级', 'k³/4', '65536', '两级 32×（多一层跳数）'],
    ['pattern', 'k^n_tier/2^(n_tier−1)', '每加一层 ×k/2', 'n=2/3 退化为上两式'],
  ];
  tiers.forEach(([a, b, c, d], i) => {
    const y = 294 + i * 22;
    body.push(cap(36, y, a, { size: 9.5 }));
    body.push(cap(180, y, b, { mono: true, size: 9.5 }));
    body.push(cap(330, y, c, { mono: true, size: 9.5 }));
    body.push(cap(450, y, d, { size: 9 }));
  });

  body.push(sunkBand(36, 356, 648, 26, 'NIC 总数 = k 台 leaf × k/2 口 = k²/2（命题 2，等号可达）—— k=144 代入得 10368'));
  body.push(cap(36, 400, 'radix k 是规模杠杆：k 翻倍，两级规模翻 4 倍、三级翻 8 倍 —— XDR 把 radix 从 64 推到 144 的意义（两层接 10368 NIC，保持最低跳数）', { size: 9.5 }));

  return scene(720, 416, body, { label: '两级 leaf-spine 1:1 端口几何：每 leaf 半口下行接 NIC 半口上行接全部 spine，NIC 总数 k 平方除 2，k=144 得 10368 与官方逐字吻合；三级 k 立方除 4 得 65536，radix 翻倍规模翻四倍' }).svg();
}

/* ============================================================
 * 10.1 §3（afterHeading）— 收敛比与全二分：1:1 割线速 vs 3:1 超售（新增）
 * ============================================================ */
function bisectionCut() {
  const UID = 'g10j';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, '收敛比 ρ = 下行口/上行口：1:1 任意对半割都线速，3:1 超售丢掉 2/3 二分带宽', { size: 12, color: 'var(--ink-soft)' }));

  // 左：1:1 割容量 ≥ 注入需求
  body.push(gradCard(UID, 'ok', 36, 48, 316, 140, '#a9bfa9'));
  body.push(cap(52, 70, '1:1（k=144：72 下行 + 72 上行）', { size: 11, weight: '650' }));
  for (let i = 0; i < 4; i++) {
    body.push(`<rect x="${52 + i * 24}" y="92" width="18" height="14" rx="3" fill="#a9bfa9"/>`);
    body.push(`<rect x="${246 + i * 24}" y="92" width="18" height="14" rx="3" fill="#a9bfa9"/>`);
  }
  body.push(`<line class="dia-edge dash" x1="194" y1="84" x2="194" y2="140"/>`);
  const flow1 = 'M 142 99 C 170 99, 210 99, 246 99';
  body.push(`<path class="dia-edge strong" d="${flow1}"/>`);
  body.push(easePulse(flow1, 0, 1.4));
  body.push(arrowHead(246, 99, 1, 0));
  body.push(cap(194, 124, '割', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(194, 156, '割容量 ≥ 注入需求', { size: 9, anchor: 'middle' }));
  body.push(cap(52, 176, '一半 NIC 向另一半线速发送，网络不卡（全二分）', { size: 8.5 }));

  // 右：3:1 割容量只有 1/3
  body.push(gradCard(UID, 'bad', 368, 48, 316, 140, '#cf9d92'));
  body.push(cap(384, 70, '3:1（k=64：48 下行 + 16 上行）', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  for (let i = 0; i < 4; i++) {
    body.push(`<rect x="${384 + i * 24}" y="92" width="18" height="14" rx="3" fill="#cf9d92"/>`);
    body.push(`<rect x="${578 + i * 24}" y="92" width="18" height="14" rx="3" fill="#cf9d92"/>`);
  }
  body.push(`<line class="dia-edge dash" x1="526" y1="84" x2="526" y2="140"/>`);
  const flow2 = 'M 474 99 C 500 99, 540 99, 578 99';
  body.push(`<path class="dia-edge strong" d="${flow2}"/>`);
  body.push(easePulse(flow2, 0.4, 1.4));
  body.push(arrowHead(578, 99, 1, 0));
  body.push(cap(526, 124, '割', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(526, 156, '割容量 = 需求的 1/3', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(384, 176, '上行口成瓶颈，二分带宽降到 1/3（超售）', { size: 8.5 }));

  // 二分带宽对比条
  body.push(cap(36, 214, '二分带宽对比（聚合割容量，不是单对峰值）：', { size: 10 }));
  body.push(cap(150, 237, '1:1', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="226" width="300" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(468, 237, '全值 = n_NIC/2 × r', { mono: true, size: 9.5 }));
  body.push(cap(150, 261, '3:1', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="250" width="100" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(268, 261, '只剩 1/3 —— 超售省上行端口与 spine 台数，丢全二分带宽', { size: 9.5 }));

  body.push(cap(36, 290, '超售的交换（k=64）：NIC 数 2048 → 3072（+50%），代价是每 NIC 平均跨割带宽 ÷3', { size: 10 }));
  body.push(sealCallout(36, 302, 648, 40, [
    '1:1 是「可重排无阻塞」：对整个流量矩阵存在线速路由，但新流可能要重排已有流的路径',
    '严格无阻塞 Clos 要求中平面数 ≥ 2k_down−1（每 leaf 输入口数的两倍减一）—— 谈「无阻塞」先分清哪一种',
  ]));
  body.push(cap(36, 360, '集合通信是全局流量（all-reduce 跨割流量大），超售 fabric 上集合带宽被割容量封顶 —— AI factory 推荐 1:1 fat-tree（官方逐字）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 376, body, { label: '收敛比与全二分：1:1 割容量不低于注入需求一半 NIC 线速互发，3:1 割容量只有需求三分之一二分带宽降到三分之一；超售 NIC 数 2048 到 3072 加五成换每 NIC 跨割带宽除三；1:1 是可重排无阻塞严格需 2k_down−1 中平面' }).svg();
}

/* ============================================================
 * 10.1 §4（block 1）— rail-optimized：每 GPU 一条 rail + 聚合 × NIC 数
 * ============================================================ */
function railOptimized() {
  const UID = 'g10b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'rail-optimized：每张 GPU 的 rail 接不同 leaf —— 同号跨机 1 交换跳，聚合带宽 × NIC 数', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 180, h: 208, label: 'node A' }));
  body.push(zone({ x: 504, y: 48, w: 180, h: 208, label: 'node B' }));
  for (let i = 0; i < 4; i++) {
    const y = 80 + i * 44;
    const ga = node({ id: `ga${i}`, x: 52, y, w: 64, h: 32, role: 'data', title: `GPU${i}`, mono: true, titleSize: 10 });
    const na = node({ id: `na${i}`, x: 132, y, w: 64, h: 32, role: 'proj', title: `NIC${i}`, mono: true, titleSize: 10 });
    const lf = node({ id: `lf${i}`, x: 300, y, w: 120, h: 32, role: 'op', title: `leaf（rail ${i}）`, mono: true, titleSize: 10 });
    const nb = node({ id: `nb${i}`, x: 520, y, w: 64, h: 32, role: 'proj', title: `NIC${i}`, mono: true, titleSize: 10 });
    const gb = node({ id: `gb${i}`, x: 600, y, w: 64, h: 32, role: 'data', title: `GPU${i}`, mono: true, titleSize: 10 });
    nodes.push(ga, na, lf, nb, gb); body.push(ga.svg, na.svg, lf.svg, nb.svg, gb.svg);
    body.push(`<line class="dia-edge" x1="116" y1="${y + 16}" x2="132" y2="${y + 16}"/>`);
    body.push(`<line class="dia-edge" x1="584" y1="${y + 16}" x2="600" y2="${y + 16}"/>`);
    const d1 = `M 196 ${y + 16} H 300`;
    const d2 = `M 420 ${y + 16} H 520`;
    body.push(`<path class="dia-edge" d="${d1}"/>`);
    body.push(pathPulse(d1, { dur: 1.3, delay: i * 0.3 }));
    body.push(arrowHead(300, y + 16, 1, 0));
    body.push(`<path class="dia-edge" d="${d2}"/>`);
    body.push(pathPulse(d2, { dur: 1.3, delay: i * 0.3 + 0.5 }));
    body.push(arrowHead(520, y + 16, 1, 0));
  }
  body.push(cap(360, 270, '示意 4 rail（8-GPU 节点 8 rail）· 各 rail 独立 leaf-spine 平面 · 节点内 GPU 经 NVSwitch 全互连', { size: 9, anchor: 'middle' }));

  // 跳数对比：三行 + 右侧跳数芯片
  const hops = [
    ['同号跨机（GPU_i↔GPU_i）走本 rail 的 leaf', '1 跳', 'ok', false],
    ['跨 rail 直接出口：leaf_i→spine→leaf_j', '3 跳', 'bad', true],
    ['PXN：先经 NVSwitch 域内搬到与目的同 rail 的本地 GPU 再出口（NVLink 9× 高，域内多搬一跳不亏）', '仍 1 跳', 'ok', false],
  ];
  hops.forEach(([t, chip, g, hot], i) => {
    const y = 296 + i * 24;
    body.push(cap(36, y, t, { size: i === 2 ? 8.5 : 9.5, color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(gradCard(UID, g, 628, y - 13, 56, 19, hot ? '#cf9d92' : '#a9bfa9', 6));
    body.push(cap(656, y, chip, { size: 9, anchor: 'middle', weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(sunkBand(36, 360, 648, 26, '聚合带宽（式 6）：BW_agg = 8×50 = 400 GB/s · 对 NVLink 注入 3600 GB/s = 9×'));
  body.push(cap(170, 405, '单 NIC 带宽项', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="394" width="${37.5 * 4}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(338, 405, '37.5 ms', { mono: true, size: 9.5 }));
  body.push(cap(170, 429, '8 rail 聚合', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="418" width="${4.6875 * 4}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(207, 429, '4.6875 ms —— 恰好 ÷8（n=16 节点、M=1 GB 节点粒度环）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 452, '成本侧：rail 间连接可以更轻（超售）—— PXN 把跨 rail 流量压到域内，端口预算省下来（blog 逐字）', { size: 9.5 }));
  body.push(sealCallout(36, 462, 648, 26, ['三层一致：物理接线 + PCIe 亲和（独立 x16，9.2）+ NCCL channel 映射 —— 任何一层错位，聚合带宽（式 6）打折']));

  return scene(720, 500, body, { label: 'rail-optimized 四 rail 示意：node A 与 node B 的同号 GPU 经各自 NIC 接同一台 rail leaf，跨机一跳；跨 rail 直走三跳，PXN 域内搬运后仍一跳；八 rail 聚合 400 GB/s 使节点粒度环带宽项 37.5 降到 4.6875 毫秒恰好除 8' }).svg();
}

/* ============================================================
 * 10.1 §5（afterHeading）— IB LID 查表 vs RoCE ECMP 哈希 + AR（新增）
 * ============================================================ */
function routingPaths() {
  const UID = 'g10k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ib', '#eef1f4', '#e2e7ec'], ['roce', '#f7edde', '#f0e1c8'], ['ar', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'IB 靠 SM 算好的 LID 转发表，RoCE 靠 IP 路由 + ECMP 哈希 —— adaptive routing 按队列深度动态选路', { size: 12, color: 'var(--ink-soft)' }));

  // 左：IB LID forwarding
  body.push(gradCard(UID, 'ib', 36, 48, 316, 120, '#aebcd2'));
  body.push(cap(52, 68, 'InfiniBand：LID 查表转发', { size: 11, weight: '650' }));
  const sm = node({ id: 'sm', x: 52, y: 78, w: 90, h: 40, role: 'op', title: 'SM', sub: '算转发表', titleSize: 10, subSize: 7.5 });
  const sw = node({ id: 'sw', x: 196, y: 78, w: 140, h: 40, role: 'proj', title: '交换机', sub: '目的 LID → 出端口', titleSize: 10, subSize: 7.5 });
  nodes.push(sm, sw); body.push(sm.svg, sw.svg);
  body.push(edge(sm, sw, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(196, 98, 1, 0));
  body.push(cap(52, 130, '数据面逐包查表，SM 不在数据路径上', { size: 8.5 }));
  body.push(cap(52, 146, '拓扑变化等 SM 重算；APM 可自动迁移路径', { size: 8.5 }));

  // 右：RoCE ECMP + UDP 熵
  body.push(gradCard(UID, 'roce', 368, 48, 316, 120, '#cbb98d'));
  body.push(cap(384, 68, 'RoCEv2：ECMP 五元组哈希', { size: 11, weight: '650' }));
  for (let i = 0; i < 3; i++) {
    body.push(gradCard(UID, 'ib', 384 + i * 30, 80, 26, 20, '#aebcd2', 5));
    body.push(cap(397 + i * 30, 94, `QP${i}`, { mono: true, size: 7.5, anchor: 'middle' }));
  }
  const hash = node({ id: 'hash', x: 486, y: 78, w: 90, h: 40, role: 'op', title: 'ECMP 哈希', sub: 'UDP 源端口逐 QP', titleSize: 9.5, subSize: 7 });
  nodes.push(hash); body.push(hash.svg);
  body.push(edge([474, 90], hash, { nodes, portTo: hash.left, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'q' }));
  [70, 90, 110].forEach((y, i) => {
    const d = `M 576 98 C 600 98, 610 ${y}, 640 ${y}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(arrowHead(640, y, 1, 0));
  });
  body.push(cap(648, 128, '上行路径', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(384, 130, '不同 QP 配不同源端口 → 哈希到不同上行路', { size: 8.5 }));
  body.push(cap(384, 146, '多 QP 流量摊开（NCCL 多 channel × 多 QP，8.4）', { size: 8.5 }));

  // 碰撞极化
  body.push(sunkBand(36, 184, 648, 26, '8 条流哈希到 8 条上行路径，全部错开的概率 8!/8⁸ = 40320/16777216 ≈ 0.0024 —— 碰撞几乎必然'));
  body.push(cap(36, 228, '期望每路径 1 条流，但方差使最热路径显著超载；流数越多越接近均匀（大数定律），少量大象流极易极化', { size: 9.5 }));

  // AR
  body.push(gradCard(UID, 'ar', 36, 242, 648, 72, '#cbb98d'));
  body.push(cap(52, 262, 'adaptive routing（AR）：按出口队列深度动态选路（逐包或逐 flowlet），绕开热点', { size: 10.5, weight: '650' }));
  body.push(cap(52, 280, 'Quantum-X800 官方规格含 AR；NCCL_IB_ADAPTIVE_ROUTING：IB 默认开 / RoCE 默认关（net_ib/init.cc L12）', { size: 9 }));
  body.push(cap(52, 296, 'AR 代价：同一 QP 的包可能走不同路径、乱序到达 —— RC 有序交付须接收侧按 PSN 重排序后再交付（重排序缓冲）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 332, '故障响应：IB = SM 重算 + APM；RoCE = IP 路由收敛（无 APM）—— 有序保证两者都是 RC PSN', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 348, body, { label: 'IB 由 SM 算目的 LID 到出端口转发表数据面逐包查表，RoCE 用 ECMP 五元组哈希 UDP 源端口逐 QP 熵源摊开多路径；8 流 8 路径全错开概率 0.0024 碰撞几乎必然；AR 按队列深度动态选路 IB 默认开 RoCE 默认关，乱序须 PSN 重排' }).svg();
}

/* ============================================================
 * 10.1 §6（afterHeading）— torus/fat-tree 二分对照 + NVL72 域边界（新增）
 * ============================================================ */
function topoSupernode() {
  const UID = 'g10l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#e9edf2', '#d9e1ea'], ['warm', '#f7edde', '#f0e1c8'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'torus 每节点二分带宽随规模收缩（2/k），fat-tree 恒定（1/2）—— 超节点外推 fabric 边界，不消灭 fabric', { size: 12, color: 'var(--ink-soft)' }));

  // 左：torus 网格 + 割
  body.push(gradCard(UID, 'cool', 36, 48, 316, 148, '#9fb0c6'));
  body.push(cap(52, 68, 'torus：k×k 直连环面（示意 4×4）', { size: 10.5, weight: '650' }));
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      const x = 76 + j * 30, y = 84 + i * 22;
      if (j < 3) {
        const cut = j === 1; // 割线穿过的横链
        body.push(`<line class="dia-edge${cut ? ' strong' : ''}" x1="${x + 4}" y1="${y}" x2="${x + 26}" y2="${y}"${cut ? ' style="stroke:var(--seal)"' : ''}/>`);
      }
      if (i < 3) body.push(`<line class="dia-edge" x1="${x}" y1="${y + 4}" x2="${x}" y2="${y + 18}"/>`);
      body.push(`<circle cx="${x}" cy="${y}" r="4" fill="#9fb0c6"/>`);
    }
  }
  // 环绕回链（col3→col0）：网格下方嵌套 U，同样被割线穿过
  for (let i = 0; i < 4; i++) {
    const y = 84 + i * 22, lx = 68 - i * 6, rx = 174 + i * 6, dip = 160 + i * 6;
    body.push(`<path class="dia-edge" d="M ${rx} ${y} C ${rx} ${dip}, ${lx} ${dip}, ${lx} ${y}" style="stroke:var(--seal)" stroke-opacity="0.75"/>`);
  }
  // 割线穿过网格中部（col1/col2 之间）：割断 4 直连横链 + 4 环绕链 = 2k
  body.push(`<line class="dia-edge dash" x1="121" y1="78" x2="121" y2="182" style="stroke:var(--seal)"/>`);
  body.push(cap(240, 100, '对半切一维：', { size: 9 }));
  body.push(cap(240, 116, '割断 2k 条链路', { size: 9, weight: '650' }));
  body.push(cap(240, 132, '（含环绕回来的 k 条）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(240, 148, '示意 4×4 割 8 条 = 2k', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 190, 'k=32（1024 节点）：二分 64 条，每节点摊 2/32 = 1/16 条', { size: 8.5 }));

  // 右：fat-tree 对照
  body.push(gradCard(UID, 'warm', 368, 48, 316, 148, '#cbb98d'));
  body.push(cap(384, 68, '1:1 fat-tree：同规模对照', { size: 10.5, weight: '650' }));
  [[420, 86], [540, 86]].forEach(([x, y]) => {
    body.push(`<rect x="${x}" y="${y}" width="70" height="16" rx="4" fill="#f0f0f4" stroke="#b6b6c4" stroke-width="0.9"/>`);
    body.push(cap(x + 35, y + 11, 'spine', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  [[396, 122], [486, 122], [576, 122]].forEach(([x, y]) => {
    body.push(`<rect x="${x}" y="${y}" width="70" height="16" rx="4" fill="#ecf0f6" stroke="#aebcd2" stroke-width="0.9"/>`);
    body.push(cap(x + 35, y + 11, 'leaf', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(`<path class="dia-edge" d="M 431 122 C 431 112, 455 112, 455 102"/>`);
  body.push(`<path class="dia-edge" d="M 521 122 C 521 112, 575 112, 575 102"/>`);
  body.push(cap(384, 156, 'k=32：二分 1024/2 = 512 条', { size: 9 }));
  body.push(cap(384, 170, '每节点摊恒定 1/2 条，不随规模收缩', { size: 8.5, color: 'var(--ink-faint)' }));

  // 二分对比条
  body.push(cap(36, 210, '二分带宽对比（k=32，1024 节点）：', { size: 10 }));
  body.push(cap(150, 233, 'torus', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="222" width="32" height="14" rx="3" fill="#9fb0c6"/>`);
  body.push(cap(200, 233, '64 条链路 · 每节点 1/16', { mono: true, size: 9.5 }));
  body.push(cap(150, 257, 'fat-tree', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="246" width="256" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(424, 257, '512 条链路 · 每节点 1/2 —— 8× 差', { mono: true, size: 9.5, weight: '650' }));

  body.push(cap(36, 276, 'torus 的补偿是邻居直连低延迟与布线局部性（适合邻居通信为主的负载）；全局集合通信仍选 fat-tree', { size: 9 }));
  body.push(cap(36, 292, 'dragonfly：组内全连接 + 组间稀疏全局链路，折中布线成本；对抗性流量拥塞全局链路，须配自适应路由（结构对照）', { size: 9 }));

  // NVL72 域边界
  body.push(gradCard(UID, 'panel', 36, 306, 648, 86, '#cbb98d'));
  body.push(cap(52, 326, 'GB200 NVL72 超节点：把 NVLink 域扩到机架尺度，域内/跨 fabric 带宽比 9×', { size: 10.5, weight: '650' }));
  const dom = node({ id: 'dom', x: 52, y: 336, w: 200, h: 44, role: 'attn', title: '72-GPU NVLink 域', sub: '130 TB/s 双向 · 域内不经 NIC', titleSize: 10.5, subSize: 8 });
  const fab = node({ id: 'fab', x: 300, y: 336, w: 200, h: 44, role: 'proj', title: '域外仍走 IB fabric', sub: 'CX8 SuperNIC · 每 GPU 100 GB/s', titleSize: 10.5, subSize: 8 });
  nodes.push(dom, fab); body.push(dom.svg, fab.svg);
  body.push(edge(dom, fab, { nodes, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(arrowHead(300, 358, 1, 0));
  body.push(gradCard(UID, 'warm', 560, 336, 108, 44, '#cbb98d', 8));
  body.push(cap(614, 354, '900/100 = 9×', { mono: true, size: 8.5, anchor: 'middle', weight: '650' }));
  body.push(cap(614, 370, '10368 NIC=144 机架', { mono: true, size: 8, anchor: 'middle' }));

  body.push(cap(36, 412, '域扩大 9× 让分层环跨域字节从 M/8 压到 M/72（8.2 §7）—— 慢链路流量再降 9×；NVLink5 最大域 576 GPU，再往外仍是 fabric 的地界', { size: 9.5 }));

  return scene(720, 428, body, { label: 'torus 对半切一维割断 2k 条链路每节点摊 2/k 随规模收缩，k=32 时 64 条对 fat-tree 512 条差 8 倍；dragonfly 组内全连接组间稀疏全局；NVL72 72-GPU 域 130 TB/s 双向域外仍走 IB fabric，域内跨 fabric 900 除 100 等于 9 倍，10368 NIC 等于 144 机架，跨域字节 M/8 压到 M/72' }).svg();
}

/* ============================================================
 * 10.1 §7（afterHeading）— rail 对齐三层一致 + 配置流（新增）
 * ============================================================ */
function railAlignment() {
  const UID = 'g10m';
  const body = [];
  body.push(gradDefs(UID, [['l1', '#f7edde', '#f0e1c8'], ['l2', '#eef1f4', '#e2e7ec'], ['l3', '#ecf2ec', '#dfe9df'], ['ib', '#eef1f4', '#e2e7ec'], ['roce', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, 'rail 对齐是三层一致的设计：物理接线、PCIe 亲和、通信库映射 —— 任何一层错位，聚合带宽打折', { size: 12, color: 'var(--ink-soft)' }));

  const layers = [
    ['l1', 48, '#cbb98d', '物理接线（§4）', 'GPU_i 配 NIC_i、NIC_i 接 leaf_i（每 rail 独立 leaf）', '同号同 rail', '各 rail 独立 leaf-spine 平面'],
    ['l2', 112, '#aebcd2', 'PCIe 亲和（9.2）', '每 GPU 的 NIC 挂本地 PCIe switch/root complex 下', '独立 x16 路径', 'GDR 三道门之一，不共享上游'],
    ['l3', 176, '#a9bfa9', 'NCCL channel 映射（10.2）', '拓扑检测把 channel 映射到 rail；IB_HCA 指定 rail/plane', '跨机边落不同 NIC', 'RAIL_POLICY 自动分配（2.30.5+）'],
  ];
  layers.forEach(([g, y, stroke, name, sub, r1, r2]) => {
    body.push(gradCard(UID, g, 36, y, 648, 56, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 22}" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 40}" font-size="9">${sub}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 22}" text-anchor="end" font-size="11" fill="var(--ink-soft)" font-weight="650">${r1}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 40}" text-anchor="end" font-size="9">${r2}</text>`);
  });
  body.push(`<path class="dia-edge strong" d="M 360 104 V 112"/>`);
  body.push(easePulse('M 360 104 V 112', 0, 1.0));
  body.push(`<path class="dia-edge strong" d="M 360 168 V 176"/>`);
  body.push(easePulse('M 360 168 V 176', 0.3, 1.0));

  // 两套配置流
  body.push(gradCard(UID, 'ib', 36, 252, 316, 76, '#aebcd2'));
  body.push(cap(52, 272, 'IB：topology file 驱动', { size: 10.5, weight: '650' }));
  body.push(cap(52, 290, 'topology 规划 → PTP excel → topology file', { size: 8.5 }));
  body.push(cap(52, 306, '→ SM 下发 → 确认；UFM 运行监控', { size: 8.5 }));
  body.push(gradCard(UID, 'roce', 368, 252, 316, 76, '#cbb98d'));
  body.push(cap(384, 272, 'RoCE：逐设备 QoS 配置', { size: 10.5, weight: '650' }));
  body.push(cap(384, 290, 'PFC 优先级 / DCBX 协商 + ECN 阈值', { size: 8.5 }));
  body.push(cap(384, 306, '+ IP 路由（无 SM，9.3 §8）', { size: 8.5 }));

  body.push(sealCallout(36, 344, 648, 26, ['任何一层错位：跨 rail 流量挤 spine，聚合带宽（式 6）被共享路径封顶 —— 9.2 命题 2 边界反例的网络侧对应']));
  body.push(cap(36, 388, '大规模 fabric 的调优实测（多作业干扰、万卡 all-reduce）归 10.2', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'rail 对齐三层一致：物理接线 GPU_i 配 NIC_i 接 leaf_i，PCIe 亲和独立 x16 挂本地 root complex，NCCL channel 映射跨机边落不同 NIC；IB 配置流 topology file 驱动对 RoCE 逐设备 QoS；任何一层错位聚合带宽被共享路径封顶' }).svg();
}

/* ============================================================
 * 10.2 §3（block 0）— 分层 ring 三相：节点内 RS + 机间 AR + 节点内 AG
 * ============================================================ */
function hierRing() {
  const UID = 'g10c';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, '分层 ring 三相（k=8 节点 × 8 GPU，rail-optimized）：每 NIC 流量与 n 解耦，只与 k 和 M/8 有关', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 56, w: 200, h: 150, label: '相 1 · 节点内 reduce-scatter' }));
  body.push(cap(52, 92, 'NVLink 环（8 rank，每节点独立）', { size: 9 }));
  body.push(cap(52, 110, 'GPU0→GPU1→…→GPU7→GPU0', { mono: true, size: 8.5 }));
  body.push(cap(52, 132, '每 GPU 持 M/8 分片的节点内全和', { size: 9 }));
  body.push(cap(52, 154, '跨机字节 0', { size: 9, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 260, y: 56, w: 200, h: 150, tone: 'seal', label: '相 2 · 机间 all-reduce' }));
  body.push(cap(276, 92, 'IB 环 k=8 节点 · 8 rail 并行', { size: 9 }));
  body.push(cap(276, 110, 'rail j: node0.GPUj→node1.GPUj', { mono: true, size: 8 }));
  body.push(cap(276, 126, '→…→node7.GPUj→node0.GPUj', { mono: true, size: 8 }));
  body.push(cap(276, 148, '归约 M/8 分片 · 每 rail 一跳 leaf', { size: 9 }));
  body.push(cap(276, 170, '8 NIC 全用', { size: 9, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 484, y: 56, w: 200, h: 150, label: '相 3 · 节点内 all-gather' }));
  body.push(cap(500, 92, 'NVLink 环（8 rank）', { size: 9 }));
  body.push(cap(500, 114, '把 M/8 全和分片扩回全量 M', { size: 9 }));
  body.push(cap(500, 136, '跨机字节 0', { size: 9, color: 'var(--seal-deep)' }));
  [[236, 260, 0.3], [460, 484, 0.9]].forEach(([x1, x2, dl]) => {
    const d = `M ${x1} 130 H ${x2}`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.0, delay: dl }));
    body.push(arrowHead(x2, 130, 1, 0));
  });

  // 每 NIC 流量对比
  body.push(cap(36, 232, '每 NIC 流量（命题 1a）：分层 2(k−1)/k·M/8，平环 2(n−1)/n·M —— 节点连续排的平环只喂一张 NIC', { size: 9.5 }));
  body.push(cap(170, 255, '分层 8 rail', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="244" width="${0.21875 * 160}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(223, 255, '218.75 MB', { mono: true, size: 9.5 }));
  body.push(cap(170, 279, '平环单通道', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="268" width="${1.96875 * 160}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(503, 279, '1.96875 GB —— 比值 9.0×', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  // 时间对比
  body.push(cap(36, 308, '时间对比（命题 1b）：T_lat = 14α_NVL + 2(k−1)α_NET = 224 μs；T_bw = NVLink 4.72 + NIC 4.375 ms', { size: 9.5 }));
  body.push(cap(170, 331, '分层 T_hier', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="180" y="320" width="${9.32 * 8}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(263, 331, '9.32 ms', { mono: true, size: 9.5 }));
  body.push(cap(170, 355, '平环单通道', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="180" y="344" width="${39.375 * 8}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(503, 355, '39.375 ms —— 加速 4.2×', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  body.push(sealCallout(36, 372, 648, 40, [
    '说明：分层三相是教学推导；NCCL 实际用多 channel 平环 + rail 映射逼近（每 NIC ≈0.246 GB 同量级），非显式三相 kernel',
    '边界反例：k=1（单节点）机间项 0、退化纯节点内 RS+AG —— 分层收益完全来自「把跨机流量摊到多 rail」',
  ]));

  return scene(720, 428, body, { label: '分层 ring 三相：节点内 NVLink reduce-scatter 得 M/8 节点内全和，机间 IB 环八 rail 并行归约分片，节点内 all-gather 扩回全量；每 NIC 218.75 MB 对平环 1.969 GB 比值 9 倍，总时间 9.32 对 39.375 毫秒加速 4.2 倍' }).svg();
}

/* ============================================================
 * 10.2 §4（afterHeading）— SHARP 网内聚合：聚合树 + 出口/延迟对比
 * ============================================================ */
function sharpAggregation() {
  const UID = 'g10d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'SHARP：把归约搬进 IB 交换机 —— 每 rank 只发一次自有 M（ring 约 2M），延迟项 O(log n)', { size: 12, color: 'var(--ink-soft)' }));

  const root = node({ id: 'root', x: 300, y: 56, w: 120, h: 40, role: 'attn', title: '根交换机 · 全和', titleSize: 10.5 });
  const m1 = node({ id: 'm1', x: 140, y: 132, w: 120, h: 36, role: 'op', title: '聚合节点', titleSize: 10.5 });
  const m2 = node({ id: 'm2', x: 460, y: 132, w: 120, h: 36, role: 'op', title: '聚合节点', titleSize: 10.5 });
  const r0 = node({ id: 'r0', x: 60, y: 208, w: 80, h: 32, role: 'data', title: 'rank · M', mono: true, titleSize: 9.5 });
  const r1 = node({ id: 'r1', x: 220, y: 208, w: 80, h: 32, role: 'data', title: 'rank · M', mono: true, titleSize: 9.5 });
  const r2 = node({ id: 'r2', x: 420, y: 208, w: 80, h: 32, role: 'data', title: 'rank · M', mono: true, titleSize: 9.5 });
  const r3 = node({ id: 'r3', x: 580, y: 208, w: 80, h: 32, role: 'data', title: 'rank · M', mono: true, titleSize: 9.5 });
  nodes.push(root, m1, m2, r0, r1, r2, r3); body.push(root.svg, m1.svg, m2.svg, r0.svg, r1.svg, r2.svg, r3.svg);
  // 上传（实线缓动脉冲）：rank → 聚合节点 → 根
  [['M 100 208 C 100 186, 170 186, 170 168', 0], ['M 260 208 C 260 186, 230 186, 230 168', 0.2], ['M 200 132 C 200 112, 330 112, 330 96', 0.5], ['M 460 208 C 460 186, 490 186, 490 168', 0.3], ['M 620 208 C 620 186, 550 186, 550 168', 0.5], ['M 520 132 C 520 112, 390 112, 390 96', 0.8]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: dl }));
  });
  body.push(arrowHead(170, 168, 0, -1)); body.push(arrowHead(230, 168, 0, -1)); body.push(arrowHead(330, 96, 0, -1));
  body.push(arrowHead(490, 168, 0, -1)); body.push(arrowHead(550, 168, 0, -1)); body.push(arrowHead(390, 96, 0, -1));
  // 广播（虚线下行）：根 → 聚合节点 → rank
  [['M 300 76 C 260 76, 200 100, 200 132'], ['M 420 76 C 460 76, 520 100, 520 132'], ['M 140 150 C 100 150, 100 180, 100 208'], ['M 260 150 V 208'], ['M 460 150 V 208'], ['M 580 150 C 620 150, 620 180, 620 208']].forEach(([d]) => {
    body.push(`<path class="dia-edge dash" d="${d}"/>`);
  });
  body.push(arrowHead(200, 132, 0, 1)); body.push(arrowHead(520, 132, 0, 1));
  body.push(arrowHead(100, 208, 0, 1)); body.push(arrowHead(260, 208, 0, 1)); body.push(arrowHead(460, 208, 0, 1)); body.push(arrowHead(620, 208, 0, 1));
  body.push(cap(36, 260, '上传：每 rank 自有 M 只发一次，聚合节点在交换机内归约子树部分和再上传；虚线 = 根全和 M 向下广播', { size: 9.5 }));

  // 出口流量对比
  body.push(cap(36, 288, 'n=64、M=1 GB、NIC 50 GB/s 出口流量（命题 2）：', { size: 10.5 }));
  body.push(cap(170, 311, 'ring 每 rank', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="300" width="${39.375 * 6}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(424, 311, '1.96875 GB → 39.375 ms', { mono: true, size: 9.5 }));
  body.push(cap(170, 335, 'SHARP 每 rank', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="324" width="${20 * 6}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(308, 335, '1 GB → 20 ms · 比 1.97（→2 上界）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  // 万卡延迟项
  body.push(cap(36, 364, '万卡延迟项（n=10240、α_NET=14 μs）：ring 2(n−1)α vs tree 族 2⌈log₂n⌉α', { size: 10.5 }));
  body.push(cap(170, 387, 'ring', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="180" y="376" width="${286.7 * 1.6}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(639, 370, '286.7 ms', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(170, 411, 'tree 族', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="180" y="400" width="3" height="14" rx="1.5" fill="url(#${UID}-seal)"/>`);
  body.push(cap(191, 411, '392 μs —— 731×：万卡小消息必须 tree/SHARP', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 440, 'NVLS 对照：NVLS = NVLink 域内 NVSwitch 归约、IB SHARP = 跨机；每 rank 发送均 M；NVLS_TREE + CollNet 可组合', { size: 9.5 }));
  body.push(sealCallout(36, 450, 648, 26, ['SAT 流式：大消息 >16 KB 阈值、小消息 OST 低延迟；「up to 2×」是上界披露非保证值（按端点注入带宽为瓶颈计）']));

  return scene(720, 492, body, { label: 'SHARP 聚合树：rank 上传自有 M 一次，交换机内聚合节点归约子树部分和，根得全和向下广播；n=64 出口 20 对 ring 39.375 毫秒，万卡延迟项 392 微秒对 ring 286.7 毫秒 731 倍；up to 2× 是上界披露非保证' }).svg();
}

/* ============================================================
 * 10.2 §5（afterHeading）— CollNet 集成：chain/direct + rail 硬要求（新增）
 * ============================================================ */
function collnetIntegration() {
  const UID = 'g10n';
  const body = [];
  body.push(gradDefs(UID, [['chain', '#eef1f4', '#e2e7ec'], ['direct', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, 'CollNet 把 SHARP 接进 NCCL：chain = 节点内链式归约 + 跨机 SHARP，direct = 端点直连聚合树', { size: 12, color: 'var(--ink-soft)' }));

  // chain 面板
  body.push(gradCard(UID, 'chain', 36, 48, 316, 120, '#aebcd2'));
  body.push(cap(52, 68, 'COLLNET_CHAIN（coll_net.cc L1613）', { size: 10.5, weight: '650', mono: true }));
  [52, 102, 152].forEach((x, i) => {
    body.push(`<rect x="${x}" y="84" width="40" height="22" rx="5" fill="#ecf0f6" stroke="#aebcd2" stroke-width="0.9"/>`);
    body.push(cap(x + 20, 99, `GPU${i}`, { mono: true, size: 8, anchor: 'middle' }));
    if (i < 2) { body.push(`<path class="dia-edge" d="M ${x + 40} 95 H ${x + 50}"/>`); body.push(arrowHead(x + 50, 95, 1, 0)); }
  });
  const sw1 = node({ id: 'sw1', x: 232, y: 80, w: 104, h: 30, role: 'attn', title: 'SHARP 交换机', titleSize: 9.5 });
  body.push(sw1.svg);
  body.push(edge([192, 95], sw1, { pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'c' }));
  body.push(arrowHead(232, 95, 1, 0));
  body.push(cap(52, 128, '节点内链式归约（NVLink）', { size: 8.5 }));
  body.push(cap(52, 144, '跨机段交给 SHARP 聚合树', { size: 8.5 }));

  // direct 面板
  body.push(gradCard(UID, 'direct', 368, 48, 316, 120, '#cbb98d'));
  body.push(cap(384, 68, 'COLLNET_DIRECT（coll_net.cc L1648）', { size: 10.5, weight: '650', mono: true }));
  [384, 434, 484].forEach((x, i) => {
    body.push(`<rect x="${x}" y="84" width="40" height="22" rx="5" fill="#f5efe2" stroke="#cbb98d" stroke-width="0.9"/>`);
    body.push(cap(x + 20, 99, `GPU${i}`, { mono: true, size: 8, anchor: 'middle' }));
    const d = `M ${x + 20} 84 C ${x + 20} 74, 590 74, 590 80`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
  });
  const sw2 = node({ id: 'sw2', x: 556, y: 80, w: 112, h: 30, role: 'attn', title: 'SHARP 聚合树', titleSize: 9.5 });
  body.push(sw2.svg);
  body.push(pathPulse('M 404 84 C 404 74, 590 74, 590 80', { dur: 1.4, delay: 0.3 }));
  body.push(cap(384, 128, '端点直连 SHARP 聚合树', { size: 8.5 }));
  body.push(cap(384, 144, 'sharedBuffersInit 建共享缓冲（L416）', { size: 8.5 }));

  body.push(sunkBand(36, 184, 648, 26, '启用：NCCL_COLLNET_ENABLE=1（默认 0，init.cc L67）· plugin 经 HPC-X 自动加载或源码构建（--with-sharp=PATH）'));

  // rail 硬要求
  body.push(gradCard(UID, 'bad', 36, 226, 648, 64, '#cf9d92'));
  body.push(cap(52, 246, 'rail 拓扑硬要求（集成页逐字，部署关键）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 264, '每 HCA rail 一条 aggregation streaming flow，各 server 同 rail 的 NIC 必须接同一台 leaf', { size: 9.5 }));
  body.push(cap(52, 280, 'rail 不对齐，SAT flow 建不起来 —— 这是 §3 rail-optimized 在 SHARP 侧的体现', { size: 9 }));

  body.push(cap(36, 312, '依赖清单：ConnectX-6 HDR+ / Quantum HDR switch+ / DOCA-Host GPUDirectRDMA Plugin / nv_peer_mem 模块 / NCCL 2.7.3+；SAT 流式聚合限单 communicator', { size: 9 }));
  body.push(sealCallout(36, 326, 648, 40, [
    '坑：leaf 不同 rail 时强开 CollNet SAT —— aggregation flow 建不起来，SHARP 初始化失败或回退 ring，日志报资源/拓扑错',
    '规避：先按 IB bring-up doc 核对「同 rail 同 leaf」，用 NCCL_TOPO_DUMP_FILE 导出拓扑核对 rail 映射，再开 SAT',
  ]));
  body.push(cap(36, 384, 'GDR 是 SHARP 端点直访 HBM 的底座（9.2）：nv_peer_mem 未加载同样挡 SHARP', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: 'CollNet 两种算法：chain 节点内链式归约加跨机 SHARP，direct 端点直连聚合树；启用需 NCCL_COLLNET_ENABLE=1 加 plugin；硬要求每 HCA rail 一条聚合流且各 server 同 rail NIC 接同一台 leaf，否则 SAT 建不起来；依赖 CX-6 HDR+ 与 nv_peer_mem' }).svg();
}

/* ============================================================
 * 10.2 §6（afterHeading）— 部署调优五层旋钮（新增）
 * ============================================================ */
function tuningStack() {
  const UID = 'g10o';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, '部署调优五层：拓扑 → 通道 → 算法/协议 → GDR/路由 → 可靠性（机制见 8.4，这里给部署设定）', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    ['a', 48, '#cbb98d', '拓扑', 'NCCL_TOPO_FILE / TOPO_DUMP_FILE', '虚拟拓扑喂入 / 导出核对', 'topo.cc L2006 / L2170'],
    ['b', 108, '#aebcd2', '通道', 'MAX_NCHANNELS · IB_HCA rail/plane · RAIL_POLICY · QPS_PER_CONNECTION', '多 channel 跨 NIC，跨机边落不同 rail', 'SuperNIC 自动 rail/plane（2.30.5+）'],
    ['a', 168, '#cbb98d', '算法/协议', 'NCCL_ALGO × NCCL_PROTO', 'Ring/Tree/NVLS/CollNet/PAT × LL/LL128/Simple', 'LL128 只在 NVLink（见下坑）'],
    ['b', 228, '#aebcd2', 'GDR/路由', 'NET_GDR_LEVEL · IB_ADAPTIVE_ROUTING', 'GDR 拓扑允许默认开', 'AR：IB 默认开 / RoCE 默认关'],
    ['a', 288, '#cbb98d', '可靠性', 'IB_TIMEOUT 20 · RETRY_CNT 7', '超时 ~4.3s 的重传机制', '过大掩盖故障、过小误判拥塞'],
  ];
  rows.forEach(([g, y, stroke, name, knobs, r1, r2]) => {
    body.push(gradCard(UID, g, 36, y, 648, 52, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 21}" font-size="12.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 39}" font-size="8">${knobs}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 21}" text-anchor="end" font-size="9.5">${r1}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 39}" text-anchor="end" font-size="8.5">${r2}</text>`);
  });
  [[100, 108, 0], [160, 168, 0.3], [220, 228, 0.6], [280, 288, 0.9]].forEach(([y1, y2, dl]) => {
    const d = `M 360 ${y1} V ${y2}`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.0));
  });

  body.push(cap(36, 362, 'channel 数增大到每 GPU 注入带宽饱和后不再增益（7.2 §3）；AR 让跨机流量在 fat-tree 多路径间散列，缓解拥塞热点（§7）', { size: 9.5 }));
  body.push(sealCallout(36, 372, 648, 40, [
    '坑：在不支持 128 B 写原子性的 PCIe 平台强开 NCCL_PROTO=LL128 —— flag 与 data 非原子到达、接收侧读半 line，数据损坏',
    'LL128 只在 NVLink（intraType 不高于 PATH_NVB）启用，isLL128Enabled 已门控，部署勿绕过',
  ]));

  return scene(720, 428, body, { label: '部署调优五层：拓扑 TOPO_FILE 喂入导出核对，通道多 channel 跨 NIC 加 IB_HCA rail plane 与 RAIL_POLICY，算法协议 ALGO 乘 PROTO 且 LL128 只在 NVLink，GDR 拓扑允许默认开 AR IB 开 RoCE 关，可靠性 IB_TIMEOUT 20 RETRY_CNT 7；PCIe 平台强开 LL128 数据损坏' }).svg();
}

/* ============================================================
 * 10.2 §7（afterHeading）— 多作业隔离三手段（新增）
 * ============================================================ */
function multiJobIsolation() {
  const UID = 'g10p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['a', '#eef1f4', '#e2e7ec'], ['b', '#f7edde', '#f0e1c8'], ['c', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 24, '多作业共享一张 fabric：要么空间分区，要么时间分片 —— 三个隔离手段', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 648, 76, '#cbb98d'));
  body.push(cap(52, 68, '同一 fabric / 同一 NVLink 域：共享介质', { size: 9.5, color: 'var(--ink-faint)' }));
  const ja = node({ id: 'ja', x: 52, y: 78, w: 120, h: 32, role: 'proj', title: '作业 A · a2a', titleSize: 10 });
  const jb = node({ id: 'jb', x: 192, y: 78, w: 140, h: 32, role: 'cache', title: '作业 B · all-reduce', titleSize: 10 });
  nodes.push(ja, jb); body.push(ja.svg, jb.svg);
  body.push(edge(ja, jb, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'x' }));
  body.push(arrowHead(192, 94, 1, 0));
  body.push(cap(360, 92, '共享 rail：a2a 突发性与全 bisection 需求互相挤占', { size: 9 }));
  body.push(cap(360, 108, '拥塞 → 有效带宽降 → 集合延迟涨（9.3）', { size: 9, color: 'var(--seal-deep)' }));

  const means = [
    ['a', 36, '#aebcd2', 'rail 分区', ['各作业占不同 rail/分区，', '流量天然隔离；', 'rail 间连接可以更轻', '（超售，省端口预算）']],
    ['b', 260, '#cbb98d', 'SHARPv3 多聚合树', ['同一拓扑建多棵聚合树，', '每作业一棵，归约流量', '在交换侧隔离 ——', '端点归约做不到']],
    ['c', 484, '#a9bfa9', '整超节点单 EP 组', ['NVLink 是共享带宽，', '多作业 a2a 互相干扰；', '整超节点作单 EP 组', '把干扰内部化（doc L297）']],
  ];
  means.forEach(([g, x, stroke, title, lines]) => {
    body.push(gradCard(UID, g, x, 148, 200, 100, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="170" font-size="11.5">${title}</text>`);
    lines.forEach((t, i) => body.push(cap(x + 16, 190 + i * 15, t, { size: 8.5 })));
  });

  body.push(cap(36, 272, '时间分片：调度错开集合窗口；SM 侧通信与计算争 SM，集合调度 + 计算重叠压暴露时间（kernel 调度归 11.2）', { size: 9.5 }));
  body.push(cap(36, 290, 'fabric 侧管带宽隔离与拥塞调参（ECN threshold / PFC priority / rate limiter，9.3）；作业级编排归 cluster 2.1/3.1', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 306, body, { label: '多作业共享 fabric 三个隔离手段：rail 分区各占不同 rail 流量天然隔离，SHARPv3 同拓扑多聚合树每作业一棵交换侧隔离，整超节点单 EP 组把 NVLink 干扰内部化；共享 rail 时 a2a 突发与全 bisection 需求互相挤占拥塞降有效带宽' }).svg();
}

/* ============================================================
 * 10.2 §8（afterHeading）— nccl-tests：algbw/busbw + 扫描读法（新增）
 * ============================================================ */
function busbwMeasure() {
  const UID = 'g10q';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'nccl-tests 两个读数：algbw = S/t，busbw = algbw × 因子 —— busbw 对硬件瓶颈，与 rank 数无关', { size: 12, color: 'var(--ink-soft)' }));

  // 左：因子表
  body.push(gradCard(UID, 'cool', 36, 48, 300, 150, '#aebcd2'));
  body.push(cap(52, 68, 'busbw 因子（PERFORMANCE.md 逐字）', { size: 10, weight: '650' }));
  const factors = [
    ['AllReduce', '2(n−1)/n'],
    ['ReduceScatter / AllGather / a2a', '(n−1)/n'],
    ['Broadcast / Reduce', '1'],
  ];
  factors.forEach(([name, f], i) => {
    const y = 94 + i * 30;
    body.push(cap(52, y, name, { size: 9 }));
    body.push(cap(320, y, f, { mono: true, size: 10, anchor: 'end', weight: '650' }));
  });
  body.push(cap(52, 182, 'busbw 对的是硬件瓶颈段：NVLink/PCI/QPI/网络', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：扫描读法示意
  body.push(gradCard(UID, 'panel', 352, 48, 332, 150, '#cbb98d'));
  body.push(cap(368, 68, '消息尺寸扫描读法（示意非按数值比例）', { size: 10, weight: '650' }));
  body.push(`<line class="dia-edge strong" x1="368" y1="170" x2="668" y2="170"/>`);
  body.push(`<line class="dia-edge strong" x1="368" y1="170" x2="368" y2="86"/>`);
  body.push(arrowHead(668, 170, 1, 0)); body.push(arrowHead(368, 86, 0, -1));
  body.push(cap(668, 184, '消息尺寸 8 B → 8 G', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  const curve = 'M 372 162 C 420 156, 460 104, 520 96 L 664 92';
  body.push(`<path class="dia-edge strong" d="${curve}"/>`);
  body.push(easePulse(curve, 0.2, 2.2));
  body.push(`<line class="dia-edge dash" x1="520" y1="92" x2="664" y2="92"/>`);
  body.push(cap(664, 86, 'per-rail NIC 线速 50 GB/s', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(380, 148, '小消息段：延迟主导', { size: 8 }));
  body.push(cap(560, 124, '大消息段：busbw 趋硬件瓶颈', { size: 8, anchor: 'middle' }));

  body.push(sunkBand(36, 214, 648, 26, '命令：all_reduce_perf -b 8 -e 8G -f 2 -g 1 · 多机经 MPI（1024-rank 例：-np 1024 -map-by ppr:8:node）'));
  body.push(cap(36, 262, '读法：busbw 远低于 50 → 查 rail 映射 / 多 channel / GDR / 拥塞（§6/§7）；域内则趋 NVLink 有效带宽', { size: 9.5 }));
  body.push(cap(36, 286, '万卡消息大小情形：大消息带宽项主导、ring 仍可用（带宽最优）；小消息延迟项主导、必须 tree/SHARP —— M_c = nα/β 随 n 涨，更多消息落延迟侧', { size: 9.5 }));
  body.push(cap(36, 310, '已发表锚：Summit 24576 GPU 双树对 ring 延迟最高 180× 改善（NCCL 2.4 blog，官方披露非新跑）', { size: 9 }));
  body.push(cap(36, 326, '180× 是实测系统级（含带宽项与重叠），731× 是纯延迟项理论比 —— 同方向，两个数勿混', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 342, body, { label: 'nccl-tests algbw 等于 S 除 t，busbw 等于 algbw 乘因子 AllReduce 2(n−1)/n、RS AG a2a (n−1)/n、Bcast Reduce 1；扫描小消息延迟主导大消息 busbw 趋 per-rail NIC 线速 50 GB/s；Summit 24576 GPU 双树对 ring 延迟 180 倍实测与 731 倍纯延迟理论比勿混' }).svg();
}

/* ============================================================
 * 10.3 §3（afterHeading）— a2a 语义：无归约 → SHARP 不适用 + 流量模式（新增）
 * ============================================================ */
function a2aSemantics() {
  const UID = 'g10r';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, 'a2a 是纯数据搬运：每对 rank 互换的内容各不相同，无归约语义 —— SHARP 交换机无从聚合', { size: 12, color: 'var(--ink-soft)' }));

  // 左：all-reduce 可聚合
  body.push(gradCard(UID, 'ok', 36, 48, 316, 88, '#a9bfa9'));
  body.push(cap(52, 68, 'all-reduce：有归约语义', { size: 10.5, weight: '650' }));
  [78, 96, 114].forEach((y) => body.push(`<rect x="52" y="${y - 8}" width="26" height="12" rx="3" fill="#a9bfa9"/>`));
  const merge = node({ id: 'merge', x: 130, y: 84, w: 70, h: 26, role: 'norm', title: '求和', titleSize: 10 });
  body.push(merge.svg);
  [78, 96, 114].forEach((y) => {
    const d = `M 78 ${y - 2} C 100 ${y - 2}, 110 97, 130 97`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
  });
  body.push(easePulse('M 78 94 C 100 94, 110 97, 130 97', 0, 1.3));
  body.push(`<rect x="230" y="90" width="26" height="12" rx="3" fill="var(--seal)"/>`);
  body.push(edge(merge, [230, 96], { pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'm' }));
  body.push(arrowHead(230, 96, 1, 0));
  body.push(cap(264, 100, '一份全和', { size: 8.5 }));
  body.push(cap(52, 128, '交换机能把多份数据求和成一份 → SHARP 适用（10.2）', { size: 8.5 }));

  // 右：a2a 各不相同
  body.push(gradCard(UID, 'bad', 368, 48, 316, 88, '#cf9d92'));
  body.push(cap(384, 68, 'a2a：纯数据搬运', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  const cols = ['#aebcd2', '#cbb98d', '#a9bfa9', '#cf9d92'];
  [78, 96, 114].forEach((y, i) => {
    body.push(`<rect x="384" y="${y - 7}" width="22" height="11" rx="3" fill="${cols[i]}"/>`);
    body.push(`<rect x="600" y="${y - 7}" width="22" height="11" rx="3" fill="${cols[(i + 1) % 4]}"/>`);
    const d = `M 406 ${y - 1} C 470 ${y - 1}, 530 ${114 - i * 18 - 1}, 600 ${114 - i * 18 - 1}`;
    body.push(`<path class="dia-edge" d="${d}" stroke-opacity="0.5"/>`);
  });
  body.push(easePulse('M 406 95 C 470 95, 530 95, 600 95', 0.2, 1.5));
  body.push(cap(430, 128, '每对内容不同，只能逐字节搬 → 必须定制 kernel（DeepEP）', { size: 8.5 }));

  body.push(sunkBand(36, 152, 648, 26, '消息量（8.1 命题 1）：每 rank 发送 (n−1)/n·M、每 peer M/n —— n=64、M=1 GB：0.984 GB / 15.625 MB'));
  body.push(cap(36, 200, 'EP 特化（式 1）：dispatch 输入 = B_local·k·d_model·bytes_act = 4096×8×7168×1.03125 = 242.2 MB/rank（逐副本）', { size: 9.5 }));
  body.push(cap(36, 218, '逐副本是 NVLink 域内转发量（每 expert 一份）；RDMA 跨机量按节点去重后 109.0 MB（每节点一份，§4 命题 1）—— 两个量落在不同链路', { size: 9 }));

  // 流量模式：ring 邻居 vs a2a 完全图
  body.push(gradCard(UID, 'cool', 36, 236, 316, 100, '#aebcd2'));
  body.push(cap(52, 254, 'ring all-reduce：邻居排列', { size: 9.5, weight: '650' }));
  const ringPts = [];
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i;
    ringPts.push([194 + 34 * Math.cos(a), 286 + 26 * Math.sin(a)]);
  }
  ringPts.forEach((p, i) => {
    const q = ringPts[(i + 1) % 6];
    body.push(`<line class="dia-edge strong" x1="${p[0].toFixed(1)}" y1="${p[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${q[1].toFixed(1)}"/>`);
  });
  ringPts.forEach((p) => body.push(`<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4" fill="#aebcd2"/>`));
  body.push(easePulse(`M ${ringPts[0][0].toFixed(1)} ${ringPts[0][1].toFixed(1)} L ${ringPts[1][0].toFixed(1)} ${ringPts[1][1].toFixed(1)}`, 0, 1.2));
  body.push(cap(52, 328, '2(n−1) 步转发，邻居链路持续均匀负载', { size: 8.5 }));

  body.push(gradCard(UID, 'warm', 368, 236, 316, 100, '#cbb98d'));
  body.push(cap(384, 254, 'a2a：完全图单跳直达', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  const a2aPts = [];
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i;
    a2aPts.push([526 + 34 * Math.cos(a), 286 + 26 * Math.sin(a)]);
  }
  for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) {
    body.push(`<line class="dia-edge" x1="${a2aPts[i][0].toFixed(1)}" y1="${a2aPts[i][1].toFixed(1)}" x2="${a2aPts[j][0].toFixed(1)}" y2="${a2aPts[j][1].toFixed(1)}" stroke-opacity="0.35"/>`);
  }
  a2aPts.forEach((p) => body.push(`<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4" fill="#cbb98d"/>`));
  body.push(easePulse(`M ${a2aPts[0][0].toFixed(1)} ${a2aPts[0][1].toFixed(1)} L ${a2aPts[3][0].toFixed(1)} ${a2aPts[3][1].toFixed(1)}`, 0.3, 1.4));
  body.push(cap(384, 328, '每 rank 同时向 n−1 个 peer 各发 M/n，无多步转发', { size: 8.5 }));

  body.push(cap(36, 356, '压力差两条：a2a 要全 bisection 带宽（任意对同时满带宽，10.1 fat-tree 1:1），ring 只要邻居链路；', { size: 9.5 }));
  body.push(cap(36, 374, 'a2a 有突发性与偏斜 incast（热 expert 多对一同时涌入，§7）—— NVSwitch 非阻塞对均匀流量线速，偏斜路由打破均衡', { size: 9.5 }));

  return scene(720, 390, body, { label: 'all-reduce 有归约语义交换机可求和 SHARP 适用，a2a 每对内容不同纯搬运必须定制 kernel；每 rank 发送 (n−1)/n·M 每 peer M/n，n=64 M=1GB 即 0.984GB 与 15.625MB；EP dispatch 逐副本 242.2MB 节点去重 RDMA 109MB；ring 邻居均匀负载对 a2a 完全图突发偏斜 incast' }).svg();
}

/* ============================================================
 * 10.3 §4（block 0）— DeepEP normal 两阶段 WarpRole + 节点去重
 * ============================================================ */
function deepepNormal() {
  const UID = 'g10e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'DeepEP normal 两阶段（v1.2.1 锚）：RDMA 发到远端同序号 GPU → NVLink 转发到 expert 卡', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 56, w: 200, h: 120, label: 'node A（源）' }));
  const gi = node({ id: 'gi', x: 52, y: 92, w: 168, h: 52, role: 'attn', title: 'GPU_i · kRDMASender', sub: 'nvshmemi_ibgda_put_nbi_warp', mono: true, titleSize: 10, subSize: 7.5 });
  nodes.push(gi); body.push(gi.svg);
  body.push(zone({ x: 420, y: 56, w: 264, h: 120, label: 'node B（目的）' }));
  const bi = node({ id: 'bi', x: 436, y: 92, w: 110, h: 52, role: 'proj', title: 'GPU_i', sub: 'Forwarder（L690）', mono: true, titleSize: 10.5, subSize: 7.5 });
  const bj = node({ id: 'bj', x: 584, y: 92, w: 84, h: 52, role: 'data', title: 'GPU_j', sub: 'kNVLReceivers', mono: true, titleSize: 10.5, subSize: 7 });
  nodes.push(bi, bj); body.push(bi.svg, bj.svg);
  const d1 = 'M 220 118 H 436';
  body.push(`<path class="dia-edge strong" d="${d1}"/>`);
  body.push(pathPulse(d1, { dur: 1.6, delay: 0 }));
  body.push(arrowHead(436, 118, 1, 0));
  body.push(cap(328, 104, '阶段 1 · RDMA 节点去重', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  const d2 = 'M 546 118 H 584';
  body.push(`<path class="dia-edge strong" d="${d2}"/>`);
  body.push(pathPulse(d2, { dur: 0.9, delay: 0.8 }));
  body.push(arrowHead(584, 118, 1, 0));
  body.push(cap(565, 84, '阶段 2', { size: 8, anchor: 'middle' }));
  body.push(cap(565, 136, 'NVLink', { mono: true, size: 8, anchor: 'middle' }));
  // 两阶段语义注记（全宽行，避开 zone 虚线竖边）
  body.push(cap(36, 188, '阶段 1 目的 = 同 nvl_rank=i（translate_dst_rdma_rank normal 分支译节点号，LL 分支译具体 GPU）', { size: 8.5 }));
  body.push(cap(36, 202, '阶段 2「RDMA consumers and NVL producers」（L690-691）：从 rdma_recv_buffer 取 token 经 NVLink 转发', { size: 8.5 }));

  // WarpRole 五角色
  body.push(cap(36, 222, 'WarpRole 五角色（internode.cu L370-376）：', { size: 10 }));
  const roles = [
    ['kRDMASender', 96, 'proj'], ['kRDMASenderCoordinator', 150, 'proj'], ['kRDMAAndNVLForwarder', 140, 'attn'],
    ['kForwarderCoordinator', 132, 'attn'], ['kNVLReceivers', 96, 'attn'],
  ];
  let rx = 36;
  roles.forEach(([t, w, role], i) => {
    const n = node({ id: `wr${i}`, x: rx, y: 234, w, h: 28, role, title: t, mono: true, titleSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    rx += w + 8;
  });
  body.push(cap(36, 280, '阶段 1 sender warps 7（L1008）· combine 对称（NVLink 归拢 + IB 回传，internode_combine L935）', { size: 9 }));

  // 节点去重流量对比
  body.push(cap(36, 304, '节点去重（命题 1）：RDMA 副本 = D_node（每命中节点一份）vs 逐 expert 直发 = D_card', { size: 10 }));
  body.push(cap(170, 327, '逐副本量', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="316" width="${242.2 * 1.2}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(479, 327, '242.2 MB（4096×8×7168×1.03125）', { mono: true, size: 9 }));
  body.push(cap(170, 351, '节点去重 RDMA', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="340" width="${109.0 * 1.2}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(319, 351, '109.0 MB（×3.6 节点）· 2.22×', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 376, 'V3 组限定：D_card 7.6 / D_node 3.6 = 2.11× —— 多份副本搬运留 NVLink 域（~160 GB/s），跨机只发去重一份', { size: 9.5 }));

  body.push(cap(36, 400, 'README 性能表（H800+CX7）：intranode EP8 153/158 GB/s（NVLink）；internode EP64 51/50 —— 趋 CX7 线速，RDMA 段喂满', { size: 9.5 }));
  body.push(sealCallout(36, 410, 648, 26, ['V2.5（main 锚）：hybrid 模式为两阶段后继（gin.put<ncclTeamTagRail>、multi-rail 友好）；接口逐行讲解归 §6 —— 勿把 V1 机制当当前接口']));

  return scene(720, 448, body, { label: 'DeepEP normal 两阶段：源 GPU_i 经 RDMA 把去重后每节点一份发到目的节点同 nvl_rank GPU_i，Forwarder 从 RDMA 缓冲消费经 NVLink 转发到 expert 卡 GPU_j；逐副本 242.2 MB 对节点去重 109 MB 省 2.22 倍，V3 组限定 7.6 除 3.6 等于 2.11 倍' }).svg();
}

/* ============================================================
 * 10.3 §5（afterHeading）— LL hook：SEND/RECV 相分离 + IBGDA + V2.5 注
 * ============================================================ */
function deepepLLHook() {
  const UID = 'g10f';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'DeepEP low-latency（v1.2.1 锚）：纯 RDMA 单跳 + hook 重叠 —— SEND 相只 issue，hook() 触发 RECV 相', { size: 12, color: 'var(--ink-soft)' }));

  // hook 时序
  body.push(`<line class="dia-edge strong" x1="36" y1="110" x2="660" y2="110"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="36" y="101" width="114" height="10" rx="5"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="150" y="101" width="330" height="10" rx="5"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="480" y="101" width="120" height="10" rx="5"/>`);
  body.push(pathPulse('M 150 110 H 480', { dur: 2.0, delay: 0.4 }));
  [[150], [480]].forEach(([x]) => body.push(`<line class="dia-edge" x1="${x}" y1="103" x2="${x}" y2="117"/>`));
  body.push(cap(93, 92, 'SEND 相', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(315, 92, 'RDMA 后台搬（接收侧零 SM）∥ 计算侧跑别的活', { size: 9.5, anchor: 'middle' }));
  body.push(cap(540, 92, 'RECV 相', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(93, 132, '只 issue 请求不接收', { size: 8.5, anchor: 'middle' }));
  body.push(cap(150, 148, '返回 hook', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(480, 148, '调 hook()', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(540, 132, '收数据（pull 式重叠）', { size: 8.5, anchor: 'middle' }));

  // IBGDA + 预注册
  body.push(zone({ x: 36, y: 166, w: 324, h: 92, label: 'IBGDA：GPU 直构 WQE，免 CPU proxy' }));
  body.push(cap(52, 200, 'mlx5_wqe_ctrl_seg GPU 直构（ibgda_device.cuh L63）', { mono: true, size: 8.5 }));
  body.push(cap(52, 218, 'put_nbi_warp L339 / quiet L495 · 单边 WRITE 语义', { mono: true, size: 8.5 }));
  body.push(cap(52, 240, 'GDR 数据面零拷贝 + IBGDA 控制面零 CPU', { size: 9, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 396, y: 166, w: 288, h: 92, label: '预注册 + 节点内漂移' }));
  body.push(cap(412, 200, 'num_rdma_bytes 预注册 + num_qps_per_rank=24 长驻', { size: 8.5 }));
  body.push(cap(412, 218, '2025.06 起 LL 节点内可用 NVLink（#173）', { size: 8.5 }));
  body.push(cap(412, 240, '「纯 RDMA」指跨机路径，非全部路径', { size: 9, color: 'var(--seal-deep)' }));

  // ΔT 对比
  body.push(cap(36, 284, '命题 2：ΔT = T_normal − T_LL = α_NVL + mβ_NVL（式 2）—— normal 两阶段多付一跳 NVLink', { size: 10 }));
  body.push(cap(170, 307, 'decode 30.72 KB', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="296" width="${2.19 * 40}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(276, 307, '2.19 μs ≈ α_NVL（带宽项可略）', { mono: true, size: 9 }));
  body.push(cap(170, 331, 'prefill 1 MB', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="320" width="${8.25 * 40}" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(518, 331, '8.25 μs', { mono: true, size: 9 }));
  body.push(cap(36, 356, '读数：小消息 LL 省一跳固定延迟赢延迟；大消息 normal 靠节点去重（命题 1）赢带宽 —— 两族各对应一种消息大小情形', { size: 9.5 }));

  // V2.5 版本漂移注
  body.push(zone({ x: 36, y: 372, w: 648, h: 92, tone: 'seal', label: '版本漂移注（main V2.5 锚）—— V1 hook 语义 ≠ 当前接口' }));
  body.push(cap(52, 406, 'V1 全移除：统一 EPBuffer（hybrid/direct）+ NCCL Gin GDAKI 后端，NVSHMEM 不再依赖（README L18）', { size: 9 }));
  body.push(cap(52, 424, 'EP dispatch/combine 占 SM（zero-SM RDMA EP 不支持）；V1「零 SM」仅指 LL 接收侧 —— 版本与范围都不同', { size: 9 }));
  body.push(cap(52, 442, '「IBGDA」V2.5 仅存注释、后端实为 Gin GDAKI；QP 解析 direct min(sms,9) / hybrid sms×16+1', { size: 9 }));

  return scene(720, 480, body, { label: 'DeepEP low-latency hook 时序：SEND 相只 issue RDMA 请求返回 hook，后台 RDMA 接收侧零 SM 与计算重叠，调 hook 触发 RECV 相；IBGDA GPU 直构 WQE 免 CPU proxy；decode 差 2.19 微秒约等于一跳固定延迟，prefill 8.25 微秒；V2.5 已移除 V1 改 EPBuffer 加 Gin 且 EP 占 SM' }).svg();
}

/* ============================================================
 * 10.3 §6（afterHeading）— V2.5 统一 EPBuffer + Gin 后端（新增）
 * ============================================================ */
function v25Unification() {
  const UID = 'g10s';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['old', '#eef1f4', '#e2e7ec'], ['new', '#f7edde', '#f0e1c8'], ['hy', '#ecf2ec', '#dfe9df'], ['di', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 24, 'V2.5（main 锚）：两族 API 统一成 EPBuffer，RDMA 后端换 NCCL Gin —— NVSHMEM 全移除', { size: 12, color: 'var(--ink-soft)' }));

  const v1 = node({ id: 'v1', x: 36, y: 48, w: 280, h: 60, role: 'plain', title: 'V1（v1.2.1）', sub: 'Buffer 单类：normal 两阶段 / LL hook 两族', titleSize: 12, subSize: 8.5 });
  const v25 = node({ id: 'v25', x: 384, y: 48, w: 300, h: 60, role: 'cache', title: 'V2.5 EPBuffer（ep.py L208）', sub: 'hybrid / direct 两模式 · 统一 dispatch/combine', titleSize: 12, subSize: 8.5 });
  nodes.push(v1, v25); body.push(v1.svg, v25.svg);
  body.push(edge(v1, v25, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'u' }));
  body.push(arrowHead(384, 78, 1, 0));
  body.push(cap(350, 68, '统一', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  // 两模式
  body.push(gradCard(UID, 'hy', 36, 132, 316, 88, '#a9bfa9'));
  body.push(cap(52, 152, 'hybrid = V1 normal 后继', { size: 10.5, weight: '650' }));
  body.push(cap(52, 170, '分层 RDMA + NVLink（节点去重），高带宽', { size: 8.5 }));
  body.push(cap(52, 186, 'multi-plane/multi-rail 友好（docstring 逐字）', { size: 8.5 }));
  body.push(cap(52, 204, 'gin.put<ncclTeamTagRail>（L179/L445）', { mono: true, size: 8.5 }));
  body.push(gradCard(UID, 'di', 368, 132, 316, 88, '#9fb0c6'));
  body.push(cap(384, 152, 'direct = V1 LL 后继', { size: 10.5, weight: '650' }));
  body.push(cap(384, 170, '纯 RDMA 单跳，低延迟', { size: 8.5 }));
  body.push(cap(384, 186, 'do_cpu_sync=False：GPU 侧计数 + 容量分配', { size: 8.5 }));
  body.push(cap(384, 204, 'QP = min(num_sms, 9)（少 QP 减 doorbell）', { mono: true, size: 8.5 }));

  body.push(sunkBand(36, 236, 648, 26, 'RDMA 后端：NVSHMEM IBGDA → NCCL Gin GDAKI（DOCA GPUNetIO）·「IBGDA」仅存注释'));
  body.push(cap(36, 282, 'EP dispatch/combine 占 SM（zero-SM RDMA EP 不支持，README L39）—— V1「零 SM」仅指 LL 接收侧，版本与范围都不同', { size: 9.5 }));
  body.push(cap(36, 300, 'QP 解析计算免 auto-tuning：direct min(sms,9) / hybrid sms×16+1；do_cpu_sync True 接 contiguous grouped GEMM、False 接 masked', { size: 9 }));
  body.push(cap(36, 324, '冗余 expert 原语：lb_prefetch_weights（L854）计算前预取权重 + scale、lb_reduce_grads（L886）归约 FP32 梯度回原 expert —— EPLB 通信原语（§8）', { size: 9 }));
  body.push(sealCallout(36, 338, 648, 40, [
    '坑：把 V2.5 注释里的「IBGDA」当 NVSHMEM IBGDA 读 —— 紧邻代码是 gin.put，后端实为 Gin GDAKI',
    '机制讲解锚 v1.2.1 的 ibgda_device.cuh 才是真 NVSHMEM IBGDA；照注释引 NVSHMEM 会张冠李戴',
  ]));
  body.push(cap(36, 396, 'Buffer 家族：EPBuffer / EngramBuffer（GPU/CPU 多层 RDMA fetch）/ PPBuffer（RDMA-only 流水 send/recv）/ BucketBuffer（CP/DP batched AG/RS/AR）', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 412, body, { label: 'V2.5 统一 EPBuffer：hybrid 为 normal 两阶段后继分层 RDMA 加 NVLink 走 gin.put rail team，direct 为 LL 后继纯 RDMA；后端 NVSHMEM IBGDA 换 NCCL Gin GDAKI，IBGDA 仅存注释；EP 占 SM zero-SM 不支持，QP 解析 direct min(sms,9) hybrid sms×16+1；lb_prefetch_weights 与 lb_reduce_grads 为 EPLB 原语' }).svg();
}

/* ============================================================
 * 10.3 §7（afterHeading）— a2a incast：均匀流量 vs 偏斜 σC
 * ============================================================ */
function a2aIncast() {
  const UID = 'g10g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'a2a incast：均匀流量入口恰线速 C；偏斜 σ 向热卡集中，入口 σC，σ>1 且持续才拥塞', { size: 12, color: 'var(--ink-soft)' }));

  // 均匀流量
  body.push(zone({ x: 36, y: 56, w: 324, h: 150, label: '均匀流量（σ=1）：入口恰线速' }));
  const rc = node({ id: 'rc', x: 240, y: 112, w: 100, h: 44, role: 'data', title: 'receiver', sub: '入口 = C', titleSize: 10.5, subSize: 8.5 });
  nodes.push(rc); body.push(rc.svg);
  [92, 132, 172].forEach((y, i) => {
    const s = node({ id: `s${i}`, x: 52, y, w: 80, h: 30, role: 'proj', title: 'sender', mono: true, titleSize: 9.5 });
    nodes.push(s); body.push(s.svg);
    const d = `M 132 ${y + 15} C 180 ${y + 15}, 190 134, 240 134`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: i * 0.3 }));
  });
  body.push(arrowHead(240, 134, 1, 0));
  body.push(cap(186, 100, '各 C/(n−1)', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(52, 222, '每 sender 出口 C 均分 n−1 份 → 入口 (n−1)·C/(n−1) = C，不累积', { size: 9 }));

  // 偏斜 incast
  body.push(zone({ x: 396, y: 56, w: 288, h: 150, tone: 'seal', label: '偏斜 σ：入口 σC > C' }));
  const hot = node({ id: 'hot', x: 560, y: 112, w: 108, h: 44, role: 'attn', title: '热卡入口 σC', sub: '超额 (σ−1)C 累积', titleSize: 10, subSize: 7.5 });
  nodes.push(hot); body.push(hot.svg);
  [92, 132, 172].forEach((y, i) => {
    const s = node({ id: `t${i}`, x: 412, y, w: 70, h: 30, role: 'proj', title: 'sender', mono: true, titleSize: 9.5 });
    nodes.push(s); body.push(s.svg);
    const d = `M 482 ${y + 15} C 520 ${y + 15}, 520 134, 560 134`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.1, delay: i * 0.25 }));
  });
  body.push(arrowHead(560, 134, 1, 0));
  body.push(cap(521, 100, '各 σC/(n−1)', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(412, 222, '队列以 (σ−1)C 累积 → ECN 标记 / PFC pause（9.3）', { size: 9 }));

  // 填队列时间表
  body.push(cap(36, 252, 'σ', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(150, 252, '入口 GB/s', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(260, 252, '超额 GB/s', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(380, 252, '填满 64 MB（教学缓冲）', { size: 9, color: 'var(--ink-faint)' }));
  const skews = [
    ['1.09（EPLB 残差）', '54.5', '4.5', '14.2 ms'],
    ['2', '100', '50', '1.28 ms'],
    ['4', '200', '150', '0.427 ms'],
  ];
  skews.forEach(([a, b, c, d], i) => {
    const y = 274 + i * 22;
    body.push(cap(36, y, a, { size: 9.5 }));
    body.push(cap(150, y, b, { mono: true, size: 9.5 }));
    body.push(cap(260, y, c, { mono: true, size: 9.5 }));
    body.push(cap(380, y, d, { mono: true, size: 10, color: i > 0 ? 'var(--seal-deep)' : undefined, weight: i > 0 ? '650' : undefined }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="480" y="${y - 11}" width="${parseFloat(d) * 8}" height="14" rx="3" fill="${i === 0 ? '#c9c4b8' : `url(#${UID}-seal)`}"/>`);
  });
  body.push(cap(36, 344, '读数：偏斜越大队列填得越快、ECN 标记越早触发 —— 拥塞全来自偏斜，不是 a2a 语义固有（σ=1 反例）', { size: 9.5 }));

  body.push(cap(36, 372, '拥塞差：ring all-reduce 邻居链路持续均匀负载、无 incast（每 rank 只收 2 邻居）；a2a 完全图 + 偏斜 → 突发 incast', { size: 10 }));
  body.push(cap(36, 390, '治理两手：模型侧 EPLB 压 σ（moe_lb 1.090 → 吞吐 91.7%）；网络侧 ECN/PFC 调参 + AR 散列（10.2 §6/§7）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 408, 'DCQCN 论文评估 16:1/32:1 incast —— 正是 a2a 热卡多对一的形态（9.3 已介绍）', { size: 9.5 }));

  return scene(720, 424, body, { label: 'a2a incast 对照：均匀流量每 sender 出口均分 n-1 份入口恰线速 C；偏斜使热卡入口 σC 超额 σ-1 倍 C 累积，σ=2 时 1.28 毫秒填满 64MB 队列，σ=4 时 0.427 毫秒；拥塞当且仅当 σ 大于 1 且持续，治理靠 EPLB 压偏斜加 ECN PFC 调参' }).svg();
}

/* ============================================================
 * 10.3 §8（afterHeading）— EP>32 递减：跨机占比 + 四成分（新增）
 * ============================================================ */
function epScaling() {
  const UID = 'g10t';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, 'EP 扩张把 a2a 流量从高带宽域搬到低带宽域：跨机占比 1−8/e 随 e 涨，四成分使 g(e) 单调不减', { size: 12, color: 'var(--ink-soft)' }));

  // 左：跨机占比条
  body.push(gradCard(UID, 'panel', 36, 48, 360, 190, '#cbb98d'));
  body.push(cap(52, 68, '跨机占比 1−8/e（均衡路由，本节点 8 卡）', { size: 10, weight: '650' }));
  const es = [[8, 0], [16, 50], [32, 75], [64, 87.5], [128, 93.75], [256, 96.88]];
  es.forEach(([e, pct], i) => {
    const y = 88 + i * 24;
    body.push(cap(52, y, `e=${e}`, { mono: true, size: 9 }));
    const w = Math.max(2, pct * 2.2);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="110" y="${y - 10}" width="${w}" height="12" rx="3" fill="${pct >= 75 ? `url(#${UID}-seal)` : '#cbb98d'}"/>`);
    body.push(cap(110 + w + 6, y, `${pct}%`, { mono: true, size: 8.5, color: pct >= 75 ? 'var(--seal-deep)' : undefined }));
  });

  // 右：带宽差
  body.push(gradCard(UID, 'cool', 412, 48, 272, 190, '#aebcd2'));
  body.push(cap(428, 68, '带宽差（搬域为什么疼）', { size: 10, weight: '650' }));
  body.push(cap(428, 96, 'H800：NVLink 160 / NIC 50 = 3.2×', { mono: true, size: 9.5 }));
  body.push(cap(428, 120, 'H100：450 / 50 = 9×', { mono: true, size: 9.5 }));
  body.push(cap(428, 148, 'README 实测：intranode EP8', { size: 9 }));
  body.push(cap(428, 164, '153/158 vs internode EP64 51/50', { mono: true, size: 9 }));
  body.push(cap(428, 184, '≈3×，与 3.2× 带宽差吻合', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(428, 212, 'EP256 LL dispatch 39 GB/s ≪ 线速 50', { size: 9 }));
  body.push(cap(428, 228, '（逐 peer 消息小、同步链长）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 四成分
  const comps = [
    ['① 跨机占比涨', '1−8/e，e=64 达 87.5%', 'g(e) 主成分'],
    ['② 逐 peer 缩小', 'M/n 随 n 缩、一对多同步链长', '延迟主导（EP256 39 GB/s）'],
    ['③ QP 与 SM', 'hybrid QP = sms×16+1', 'EP 占 SM 与计算争'],
    ['④ 偏斜变粗', 'CV ∝ √(e/E)', 'incast 更频繁（§7）'],
  ];
  comps.forEach(([t, s1, s2], i) => {
    const x = 36 + i * 162;
    body.push(gradCard(UID, i % 2 ? 'cool' : 'warm', x, 254, 150, 64, i % 2 ? '#aebcd2' : '#cbb98d', 8));
    body.push(`<text class="dia-title" x="${x + 12}" y="274" font-size="10">${t}</text>`);
    body.push(cap(x + 12, 290, s1, { size: 7.5 }));
    body.push(cap(x + 12, 304, s2, { size: 7.5, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 340, '节点去重（命题 1）压的是每 token 跨机副本数，压不掉「跨机占比随 e 涨」这个结构', { size: 9.5 }));
  body.push(cap(36, 358, '放置：e≤8 收节点内（全 NVLink，3.2×/9× 优势）；e>8 必跨机，靠两阶段去重 + rail 对齐（10.2 §3）+ EPLB 压偏斜把 g(e) 压低', { size: 9 }));

  return scene(720, 374, body, { label: 'EP 扩张跨机占比 1−8/e：e=8 全 NVLink 零跨机，e=16 五成，e=32 七成五，e=64 87.5%，e=256 96.88%；H800 NVLink 160 对 NIC 50 差 3.2 倍 H100 差 9 倍；四成分跨机占比涨、逐 peer 缩小延迟主导、QP 与 SM 占用、偏斜 CV 正比根号 e/E 使 g(e) 单调不减' }).svg();
}

/* ============================================================
 * 10.4 §3（afterHeading）— send/recv 配对 + group 融合 + transport（新增）
 * ============================================================ */
function sendRecvGroup() {
  const UID = 'g10u';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, '环轮转的底座：ncclSend/ncclRecv 配对（count/datatype 逐项一致），并发推进必须融成 group', { size: 12, color: 'var(--ink-soft)' }));

  const rm = node({ id: 'rm', x: 36, y: 52, w: 150, h: 52, role: 'data', title: 'rank r−1', sub: '持上一块 KV', titleSize: 11, subSize: 8 });
  const r0 = node({ id: 'r0', x: 270, y: 52, w: 150, h: 52, role: 'attn', title: 'rank r', sub: '算本地 Q × 当前 KV', titleSize: 11, subSize: 8 });
  const rp = node({ id: 'rp', x: 504, y: 52, w: 150, h: 52, role: 'data', title: 'rank r+1', sub: '持下一块 KV', titleSize: 11, subSize: 8 });
  nodes.push(rm, r0, rp); body.push(rm.svg, r0.svg, rp.svg);
  const ds = 'M 420 70 H 504';
  body.push(`<path class="dia-edge strong" d="${ds}"/>`);
  body.push(pathPulse(ds, { dur: 1.2, delay: 0 }));
  body.push(arrowHead(504, 70, 1, 0));
  body.push(cap(462, 62, 'send 当前块', { size: 8, anchor: 'middle' }));
  const dr = 'M 186 88 H 270';
  body.push(`<path class="dia-edge strong" d="${dr}"/>`);
  body.push(pathPulse(dr, { dur: 1.2, delay: 0.5 }));
  body.push(arrowHead(270, 88, 1, 0));
  body.push(cap(228, 104, 'recv 下一块', { size: 8, anchor: 'middle' }));

  body.push(sunkBand(36, 128, 648, 26, '一步 = 一个 group：ncclGroupStart() · ncclSend(...) · ncclRecv(...) · ncclGroupEnd() —— 并发推进'));
  body.push(cap(36, 176, 'count = 元素数非字节；peer = 对端 rank 号；本章算例 KV 块 256 MiB → bf16 count = 134217728；K/V 可打包一个连续缓冲一次发送', { size: 9.5 }));
  body.push(cap(36, 194, 'stream 语义：API 返回 = 入队完成，不是传输完成；「This operation is blocking for the GPU」指 GPU 侧 kernel 等传输，不是 CPU API 阻塞', { size: 9 }));

  // 死锁反例 vs 为什么不用集合
  body.push(gradCard(UID, 'bad', 36, 208, 316, 72, '#cf9d92'));
  body.push(cap(52, 228, '反例：不 group、各自先 send 后 recv', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 246, 'send 等对端 recv 入队、两边互等', { size: 9 }));
  body.push(cap(52, 262, '→ 死锁（doc：blocking for the GPU）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'cool', 368, 208, 316, 72, '#aebcd2'));
  body.push(cap(384, 228, '为什么不用集合', { size: 10, weight: '650' }));
  body.push(cap(384, 246, 'all-to-all 一次搬全部块，没有逐步 overlap 窗口；', { size: 9 }));
  body.push(cap(384, 262, 'send/recv group 给显式逐步控制（何时发/收/重叠）', { size: 9 }));

  // transport 两条路径
  body.push(gradCard(UID, 'warm', 36, 296, 316, 72, '#cbb98d'));
  body.push(cap(52, 316, '域内 p2p', { size: 10.5, weight: '650' }));
  body.push(cap(52, 334, 'p2pMap 把 peer HBM 映射进本进程（p2p.cc L358）', { size: 8.5 }));
  body.push(cap(52, 350, 'kernel 直接 load/store，不经 CPU 拷贝（7.3）', { size: 8.5 }));
  body.push(gradCard(UID, 'cool', 368, 296, 316, 72, '#aebcd2'));
  body.push(cap(384, 316, '跨机 net', { size: 10.5, weight: '650' }));
  body.push(cap(384, 334, 'proxy 线程替 GPU 提交 verbs 请求、轮询完成（8.4 §5）', { size: 8.5 }));
  body.push(cap(384, 350, 'GDR 让 NIC 直访 HBM、省 host bounce（9.2）', { size: 8.5 }));

  body.push(cap(36, 390, '流量模式：ring 轮转是邻居排列 —— 每 rank 只与 prev/next 两个邻居通信，邻居链路承载持续均匀负载', { size: 9 }));
  body.push(cap(36, 406, '这个均匀负载是 ring 能在大规模下稳定重叠的结构原因（§6）；对照 a2a 完全图突发与 incast（拥塞计算归 10.3）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 422, body, { label: 'ring 轮转 send/recv 底座：rank r 发当前块给 r+1、从 r−1 收下一块，count datatype 逐项配对；一步融成一个 ncclGroup 并发推进，不 group 各自先 send 后 recv 两边互等死锁；域内 p2p 映射 peer HBM 直接 load store，跨机 net 由 proxy 提交 verbs 加 GDR；邻居排列均匀负载' }).svg();
}

/* ============================================================
 * 10.4 §4（block 0）— Ring Attention 双缓冲 overlap 时序 + 阈值/总时间
 * ============================================================ */
function ringAttentionOverlap() {
  const UID = 'g10h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'Ring Attention 双缓冲轮转：t_comm ≤ t_compute 即完全藏住 —— overlap 条件是 roofline 把带宽换成互连', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 648, h: 150, label: '双缓冲轮转时序（rank r，缓冲 A/B 交替，非 causal 设定）' }));
  body.push(cap(52, 95, 'compute 流', { size: 9 }));
  body.push(cap(52, 143, 'comm 流', { size: 9 }));
  const ck = node({ id: 'ck', x: 150, y: 76, w: 240, h: 30, role: 'attn', title: 'attn(Q_r, A)', mono: true, titleSize: 10 });
  const ck1 = node({ id: 'ck1', x: 400, y: 76, w: 240, h: 30, role: 'attn', title: 'attn(Q_r, B)', mono: true, titleSize: 10 });
  const gk = node({ id: 'gk', x: 150, y: 124, w: 234, h: 30, role: 'proj', title: 'send A→r+1 | recv B←r−1', mono: true, titleSize: 8.5 });
  const gk1 = node({ id: 'gk1', x: 400, y: 124, w: 234, h: 30, role: 'proj', title: 'send B→r+1 | recv A←r−1', mono: true, titleSize: 8.5 });
  nodes.push(ck, ck1, gk, gk1); body.push(ck.svg, ck1.svg, gk.svg, gk1.svg);
  // 脉冲走 comm 卡下方通道（y162），不压卡内标题字带
  body.push(pathPulse('M 150 162 H 384', { dur: 1.6, delay: 0 }));
  body.push(pathPulse('M 400 162 H 634', { dur: 1.6, delay: 0.8 }));
  body.push(cap(267, 178, '一个 ncclGroup', { size: 8, anchor: 'middle' }));
  body.push(cap(517, 178, '一个 ncclGroup', { size: 8, anchor: 'middle' }));
  // 依赖：compute k+1 等 recv k；group k+1 等 compute k（WAR）
  body.push(`<path class="dia-edge dash" d="M 384 139 C 394 139, 394 91, 400 91"/>`);
  body.push(arrowHead(400, 91, 1, 0));
  body.push(cap(300, 192, '依赖：compute 等 recv 完成（虚线）；group 等上一步 compute 完成（WAR，见坑注）', { size: 8.5 }));
  body.push(cap(36, 216, 't_comm = 0.977·t_compute → comm 段被 compute 段完全覆盖，步时间 = t_compute（通信零成本，非流量为零）', { size: 9.5 }));

  // overlap 条件 + 阈值表
  body.push(cap(36, 242, '命题 1：T_blk ≥ bytes·F_eff/(2g·BW)（式 4）⟺ I_blk ≥ R_comm（式 5，roofline 同构：HBM 带宽换互连）', { size: 10 }));
  body.push(cap(36, 264, '环放置', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(250, 264, '最慢边 BW', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(360, 264, '阈值', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(470, 264, 'T_blk=8192 读法', { size: 9, color: 'var(--ink-faint)' }));
  const thr = [
    ['跨机 CX7（n=16）', '50', '8000 token', '比值 0.977 勉强藏住（余量 2.3%）'],
    ['NVLink 域（n=8）', '370.8', '1079 token', '比值 0.066 轻松藏住'],
    ['跨机 T_blk=4096（n=32）', '50', '8000 token', '比值 1.95 通信暴露约一半'],
  ];
  thr.forEach(([a, b, c, d], i) => {
    const y = 286 + i * 22;
    body.push(cap(36, y, a, { size: 9.5 }));
    body.push(cap(250, y, b, { mono: true, size: 9.5 }));
    body.push(cap(360, y, c, { mono: true, size: 9.5 }));
    body.push(cap(470, y, d, { size: 9, color: i === 2 ? 'var(--seal-deep)' : undefined }));
  });

  // 总时间对比
  body.push(cap(36, 360, '命题 2：t_ring = t_compute + (n−1)·max(t_comm, t_compute)（式 6）—— 本章算例 n=16', { size: 10 }));
  body.push(cap(170, 383, 'ring overlap', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="372" width="${87.96 * 2.6}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(417, 383, '87.96 ms = 16×5.498', { mono: true, size: 9.5 }));
  body.push(cap(626, 383, '省 47.8%', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(170, 407, '串行无重叠', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="396" width="${168.49 * 2.6}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(626, 407, '168.49 ms', { mono: true, size: 9.5 }));

  body.push(cap(36, 436, 'WAR 竞态：recv 覆写缓冲 A 须等 compute 流上一步 kernel 完成 event —— 否则读到半覆写 KV、静默错误（无 NaN 哨兵）', { size: 9.5 }));
  body.push(cap(36, 454, 'send/recv 不融进 ncclGroupStart/End → 死锁（两边互等）；全 mask 步零计算但 send/recv 不能跳（垮环同步节奏）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 470, body, { label: 'Ring Attention 双缓冲时序：compute 流 attn A 与 attn B 各 240 宽，comm 流 group 234 宽被完全覆盖，依赖为 compute 等 recv、group 等上一步 compute；跨机阈值 8000 token 比值 0.977，域内 1079 token 比值 0.066；ring 总时间 87.96 对串行 168.49 毫秒省 47.8%' }).svg();
}

/* ============================================================
 * 10.4 §5（afterHeading）— CP 三模式：量恒等 vs 1/n + 驻留时序（新增）
 * ============================================================ */
function cpThreeModes() {
  const UID = 'g10v';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['ag', '#eef1f4', '#e2e7ec'], ['ring', '#f7edde', '#f0e1c8'], ['uly', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 24, 'CP 三模式：ring 与 all-gather 量严格相等（饱和 ≈4BTh），Ulysses 随 1/n 下降 —— 差在驻留与时序', { size: 12, color: 'var(--ink-soft)' }));

  // 量对比条
  body.push(gradCard(UID, 'panel', 36, 48, 648, 124, '#cbb98d'));
  body.push(cap(52, 68, '每 rank 每层前向发送（bf16 MHA，T=131072、h=8192；反向对称翻倍）', { size: 9.5, weight: '650' }));
  body.push(`<rect x="430" y="60" width="10" height="10" rx="2" fill="#cbb98d"/>`);
  body.push(cap(446, 69, 'ring / all-gather', { size: 8.5 }));
  body.push(`<rect x="560" y="60" width="10" height="10" rx="2" fill="#a9bfa9"/>`);
  body.push(cap(576, 69, 'Ulysses a2a', { size: 8.5 }));
  const vols = [[8, 3.76, 0.94], [16, 4.03, 0.50], [32, 4.16, 0.26]];
  vols.forEach(([n, rv, uv], i) => {
    const y = 84 + i * 28;
    body.push(cap(52, y + 4, `n=${n}`, { mono: true, size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="110" y="${y - 6}" width="${rv * 55}" height="9" rx="2" fill="#cbb98d"/>`);
    body.push(cap(110 + rv * 55 + 6, y + 2, `${rv} GB`, { mono: true, size: 8 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2 + 0.1).toFixed(2)}" x="110" y="${y + 6}" width="${uv * 55}" height="9" rx="2" fill="#a9bfa9"/>`);
    body.push(cap(110 + uv * 55 + 6, y + 14, `${uv} GB`, { mono: true, size: 8 }));
  });

  body.push(cap(36, 190, 'ring/Ulysses 比值 = n/2（n=16 时 8）：ring 量系数饱和到 1、与 n 几乎无关；Ulysses 单对消息 ∝ 1/n²，小消息延迟地板接管', { size: 9.5 }));

  // 驻留与时序三卡
  const modes = [
    ['ag', 36, '#aebcd2', 'all-gather KV', ['驻留：全量 KV 4 GiB', '时序：attention 前阻塞集合', '可与 QKV 投影重叠、', '不能与 attention 本身重叠', '度数：无 head 约束']],
    ['ring', 260, '#cbb98d', 'ring pass', ['驻留：分片 + 双缓冲 768 MiB', '（常驻 1 + 工作 2）', '时序：逐块 P2P 流水', '可与计算完全重叠（§4）', '度数：无 head 约束；causal 需均衡']],
    ['uly', 484, '#a9bfa9', 'Ulysses a2a', ['驻留：全序列 × head 分片', '256 MiB', '时序：attention 前后 2× a2a', '度数：n ≤ H_q（GQA H_kv）', '消息 ∝ 1/n²，延迟地板']],
  ];
  modes.forEach(([g, x, stroke, title, lines]) => {
    body.push(gradCard(UID, g, x, 204, 200, 96, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="224" font-size="11">${title}</text>`);
    lines.forEach((t, i) => body.push(cap(x + 16, 242 + i * 13, t, { size: 7.5 })));
  });

  body.push(sunkBand(36, 316, 648, 26, '命题 3：C_AG = C_ring = (n−1)/n · M_KV（式 8）—— 自环留本地不发，计自环会多算 256 MiB'));
  body.push(cap(36, 364, 'all-gather 时序：15 步 × 0.268 GB 过跨机 50 GB/s ≈ 80.5 ms；attention 本体 87.96 ms（FLOPs 总量不变）', { size: 9.5 }));
  body.push(cap(36, 382, '两者串行 ≈ 168.5 ms —— 恰是 ring 的无重叠基线；ring overlap 压到 87.96 ms：ring pass 是时序优化，不是量优化', { size: 9.5 }));

  return scene(720, 398, body, { label: 'CP 三模式每 rank 每层前向发送：n=8 ring 与 all-gather 3.76GB 对 Ulysses 0.94GB，n=16 4.03 对 0.50，n=32 4.16 对 0.26，比值 n/2；驻留 all-gather 全量 4GiB、ring 分片加双缓冲 768MiB、Ulysses head 分片 256MiB；命题 3 量恒等自环不发；all-gather 串行 168.5 毫秒恰为 ring 无重叠基线' }).svg();
}

/* ============================================================
 * 10.4 §6（block 1）— 逻辑环 → 物理 fabric：rail 对齐反转 + 最慢边步拍
 * ============================================================ */
function ringPhysicalMapping() {
  const UID = 'g10i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, '逻辑环摆到物理 fabric：rail 对齐反转 node 1 遍历 —— 两条机间边都落同 rail GPU 对（1 跳 leaf）', { size: 12, color: 'var(--ink-soft)' }));

  // 朴素 rank 序
  body.push(zone({ x: 36, y: 56, w: 324, h: 150, label: '朴素 rank 序：机间边跨 rail' }));
  const n0 = node({ id: 'n0', x: 52, y: 92, w: 130, h: 44, role: 'data', title: 'node 0', sub: 'r0→r1→…→r7', mono: true, titleSize: 10.5, subSize: 8 });
  const n1 = node({ id: 'n1', x: 212, y: 92, w: 130, h: 44, role: 'data', title: 'node 1', sub: 'r8→r9→…→r15', mono: true, titleSize: 10.5, subSize: 8 });
  nodes.push(n0, n1); body.push(n0.svg, n1.svg);
  body.push(`<path class="dia-edge dash" d="M 182 114 H 212"/>`);
  body.push(arrowHead(212, 114, 1, 0));
  body.push(cap(197, 104, '跨 rail', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  const back1 = 'M 277 136 V 176 H 117 V 136';
  body.push(`<path class="dia-edge dash" d="${back1}"/>`);
  body.push(arrowHead(117, 136, 0, -1));
  body.push(cap(197, 170, 'r15→r0 跨 rail', { size: 8, anchor: 'middle' }));
  body.push(cap(52, 196, '机间边 r7→r8、r15→r0 跨 rail（经 spine，多跳）', { size: 8.5 }));

  // rail 对齐
  body.push(zone({ x: 396, y: 56, w: 288, h: 150, tone: 'seal', label: 'rail 对齐：同 rail 1 跳' }));
  const m0 = node({ id: 'm0', x: 412, y: 92, w: 110, h: 44, role: 'data', title: 'node 0', sub: 'r0→…→r7', mono: true, titleSize: 10.5, subSize: 8 });
  const m1 = node({ id: 'm1', x: 562, y: 92, w: 110, h: 44, role: 'attn', title: 'node 1（反转）', sub: 'r15→r14→…→r8', mono: true, titleSize: 9.5, subSize: 7.5 });
  nodes.push(m0, m1); body.push(m0.svg, m1.svg);
  const e1 = 'M 522 114 H 562';
  body.push(`<path class="dia-edge strong" d="${e1}"/>`);
  body.push(pathPulse(e1, { dur: 0.9, delay: 0 }));
  body.push(arrowHead(562, 114, 1, 0));
  body.push(cap(542, 104, 'rail 7', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  const back2 = 'M 617 136 V 176 H 467 V 136';
  body.push(`<path class="dia-edge strong" d="${back2}"/>`);
  body.push(pathPulse(back2, { dur: 1.6, delay: 0.5 }));
  body.push(arrowHead(467, 136, 0, -1));
  body.push(cap(542, 170, 'r8→r0（rail 0）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(412, 196, '机间边 r7→r15（rail 7）、r8→r0（rail 0）—— 同 rail 一跳 leaf', { size: 8.5 }));

  body.push(cap(36, 232, '步拍 = 最慢边 = 机间 M_blk/50 GB/s = 5.369 ms；节点内 14 跳 370.8 GB/s 只决定非瓶颈 rank 的余量', { size: 10 }));

  // 阈值表
  body.push(cap(36, 260, '环放置', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(250, 260, '最慢边 BW', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(360, 260, '阈值（bf16 MHA）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(480, 260, '本章算例 T_blk=8192 读法', { size: 9, color: 'var(--ink-faint)' }));
  const rows = [
    ['单节点 NVLink 域（n=8）', '370.8', '1079 token', '比值 0.066 轻松藏住'],
    ['跨机 CX7 NDR400（n=16）', '50', '8000 token', '比值 0.977 勉强藏住'],
    ['跨机 CX8 + Gen5（n=16）', '64（PCIe 限）', '6250 token', '比值 0.763 余量放宽'],
  ];
  rows.forEach(([a, b, c, d], i) => {
    const y = 282 + i * 22;
    body.push(cap(36, y, a, { size: 9.5 }));
    body.push(cap(250, y, b, { mono: true, size: 9.5 }));
    body.push(cap(360, y, c, { mono: true, size: 9.5 }));
    body.push(cap(480, y, d, { size: 9 }));
  });

  body.push(cap(36, 354, 'raw 9× 带宽差（450/50）在模型有效设定下是 7.4×（370.8/50）—— 阈值比同比例：8000/1079 ≈ 7.4', { size: 10 }));
  body.push(cap(36, 372, '三条工程路径：度数放置（CP 留 NVLink 域 / NVL72）/ 带宽升级（CX8）/ 多 NIC 聚合（rail）—— 阈值 BW 取环最慢边', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, 'causal 保守设定（zigzag 充分条件）跨机阈值翻倍 16000 token —— 本章算例几何低于线：causal 超长序列对跨机带宽更敏感', { size: 9.5 }));

  return scene(720, 406, body, { label: '逻辑环到物理 fabric：朴素 rank 序机间边跨 rail 经 spine 多跳，rail 对齐反转 node 1 使 r7 到 r15 与 r8 到 r0 同 rail 一跳；步拍取最慢边机间 5.369 毫秒，域内阈值 1079 对跨机 8000 token，CX8 受 PCIe 限 64 GB/s 阈值 6250，causal 保守翻倍 16000' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    replacesBlock: 0,
    title: '两级 leaf-spine 端口几何：NIC 总数 k²/2，k=144 接 10368 张（官方逐字吻合）',
    svg: fatTreeClos,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    afterHeading: /^## 3\. /,
    title: '收敛比与全二分：1:1 跨割线速，3:1 超售丢 2/3 二分带宽（可重排非严格）',
    svg: bisectionCut,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    replacesBlock: 1,
    title: 'rail-optimized：同号跨机 1 跳，8 rail 聚合 400 GB/s（带宽项 ÷8）',
    svg: railOptimized,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    afterHeading: /^## 5\. /,
    title: 'IB LID 查表 vs RoCE ECMP 哈希：8 流 8 路径全错开概率仅 0.0024',
    svg: routingPaths,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    afterHeading: /^## 6\. /,
    title: 'torus 二分随规模收缩 vs fat-tree 恒定；NVL72 把 fabric 边界推到 144 机架',
    svg: topoSupernode,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/01-fabric-architecture-topology',
    afterHeading: /^## 7\. /,
    title: 'rail 对齐三层一致：物理接线 + PCIe 亲和 + channel 映射，错位即打折',
    svg: railAlignment,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    replacesBlock: 0,
    title: '分层 ring 三相：每 NIC 218.75 MB vs 平环 1.969 GB（9.32 vs 39.4 ms）',
    svg: hierRing,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    afterHeading: /^## 4\. /,
    title: 'SHARP 网内聚合：每 rank 只发 M（→2× 上界），万卡延迟 286.7 ms → 392 μs',
    svg: sharpAggregation,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    afterHeading: /^## 5\. /,
    title: 'CollNet 集成：chain vs direct；同 rail NIC 须接同一台 leaf，否则 SAT 建不起来',
    svg: collnetIntegration,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    afterHeading: /^## 6\. /,
    title: '部署调优五层：拓扑/通道/算法协议/GDR 路由/可靠性（LL128 只在 NVLink）',
    svg: tuningStack,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    afterHeading: /^## 7\. /,
    title: '多作业隔离三手段：rail 分区 / SHARPv3 多聚合树 / 整超节点单 EP 组',
    svg: multiJobIsolation,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/02-topology-aware-collectives-sharp',
    afterHeading: /^## 8\. /,
    title: 'nccl-tests：busbw = algbw × 因子对硬件瓶颈；大消息趋 per-rail 50 GB/s',
    svg: busbwMeasure,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    afterHeading: /^## 3\. /,
    title: 'a2a 无归约语义 → SHARP 不适用；每 rank 0.984 GB、每 peer 15.625 MB（n=64）',
    svg: a2aSemantics,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    replacesBlock: 0,
    title: 'DeepEP normal 两阶段（v1.2.1）：RDMA 同序号 + NVLink 转发，节点去重省 2.22×',
    svg: deepepNormal,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    afterHeading: /^## 5\. /,
    title: 'DeepEP LL hook（v1.2.1）：SEND/RECV 相分离 + IBGDA（V2.5 后端已 Gin GDAKI）',
    svg: deepepLLHook,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    afterHeading: /^## 6\. /,
    title: 'V2.5 统一 EPBuffer：hybrid/direct 两模式 + NCCL Gin 后端，NVSHMEM 全移除',
    svg: v25Unification,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    afterHeading: /^## 7\. /,
    title: 'a2a incast：热卡入口 σC，σ>1 持续才拥塞（σ=2 填 64 MB 仅 1.28 ms）',
    svg: a2aIncast,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/03-ep-alltoall-implementation',
    afterHeading: /^## 8\. /,
    title: 'EP>32 递减四成分：跨机占比 1−8/e（e=64 达 87.5%）+ 逐 peer 缩小 + QP/SM + 偏斜',
    svg: epScaling,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/04-point-to-point-sequence-parallel',
    afterHeading: /^## 3\. /,
    title: 'send/recv 配对 + group 融合：不 group 两边互等死锁；域内 p2p / 跨机 net',
    svg: sendRecvGroup,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/04-point-to-point-sequence-parallel',
    replacesBlock: 0,
    title: 'Ring Attention 双缓冲 overlap：t_comm≤t_compute 全藏（87.96 vs 168.49 ms）',
    svg: ringAttentionOverlap,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/04-point-to-point-sequence-parallel',
    afterHeading: /^## 5\. /,
    title: 'CP 三模式：ring/all-gather 量相等（4.03 GB），Ulysses 0.50 GB —— 差在驻留与时序',
    svg: cpThreeModes,
  },
  {
    dim: 'gpu',
    slug: '10-fabric-and-scale-communication/04-point-to-point-sequence-parallel',
    replacesBlock: 1,
    title: '逻辑环放置：rail 对齐反转使机间边同 rail 1 跳，步拍 = 最慢边 5.369 ms',
    svg: ringPhysicalMapping,
  },
];