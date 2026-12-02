// gpu P2（02-memory-hierarchy）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 inference-part01.mjs / gpu-p01.mjs。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。
// census：2.1 block0 HBM 栈侧视+顶视；2.2 block0 层级路径 / block1 line/sector；
//         2.3 block0 register operand 供给教学模型；2.4 block0 三区判定流程 / block1 实测 roofline。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 inference 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

/* ============================================================
 * 2.1 §2（block 0）— HBM 栈几何 → 带宽四因子乘积
 * ============================================================ */
function hbmStack() {
  const UID = 'g2a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'HBM3 栈几何 → 3352 GB/s：5 栈 × 16 通道 × 5.238 Gbps × 64 bit ÷ 8 —— 宽总线换带宽', { size: 12, color: 'var(--ink-soft)' }));

  // 侧视：8-high DRAM + base logic die + TSV
  body.push(zone({ x: 36, y: 44, w: 250, h: 216, label: '侧视：8-high DRAM die + base logic die' }));
  for (let i = 0; i < 8; i++) {
    const y = 68 + i * 18;
    body.push(`<g class="dia-node dia-node-data"><rect x="52" y="${y}" width="160" height="14" rx="4"/></g>`);
    if (i === 0) body.push(cap(58, y + 11, 'DRAM die 7', { mono: true, size: 8 }));
    if (i === 7) body.push(cap(58, y + 11, 'DRAM die 0', { mono: true, size: 8 }));
  }
  body.push(cap(132, 140, '⋮', { size: 11, anchor: 'middle' }));
  body.push(`<g class="dia-node dia-node-op"><rect x="52" y="216" width="160" height="24" rx="6"/></g>`);
  body.push(cap(58, 232, 'base logic die（PHY/测试）', { size: 8.5 }));
  body.push(`<line class="dia-edge strong" x1="192" y1="68" x2="192" y2="240"/>`);
  body.push(pathPulse('M 192 68 V 240', { dur: 2.0, delay: 0.2 }));
  body.push(cap(238, 140, 'TSV', { mono: true, size: 9 }));
  body.push(cap(238, 154, '垂直互连', { size: 8.5 }));
  body.push(cap(161, 254, 'microbump → 硅中介层（CoWoS）', { size: 8.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 161 260 V 272"/>`);
  body.push(cap(161, 284, 'GPU die（MC×10，每栈 2 个）', { size: 9, anchor: 'middle' }));

  // 顶视：16 channel × 64 bit → 2 MC
  body.push(zone({ x: 320, y: 44, w: 364, h: 160, label: '顶视（每栈）：1024-bit = 16 channel × 64 bit' }));
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 8; c++) {
      const k = r * 8 + c;
      const x = 336 + c * 44, y = 76 + r * 36;
      body.push(`<g class="dia-node dia-node-cache"><rect x="${x}" y="${y}" width="40" height="30" rx="6"/></g>`);
      body.push(cap(x + 20, y + 19, `ch${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    }
  }
  body.push(cap(510, 160, 'ch0–7 → MC 0（512-bit）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(510, 176, 'ch8–15 → MC 1（512-bit）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(336, 194, '每 channel 再分 2 个 pseudo-channel（各 32 bit），全栈 32 个', { size: 8.5 }));

  // 带宽四因子乘积链
  const fac = [
    ['f0', 36, 110, '5 栈', 'n_stack（披露）'],
    ['f1', 166, 120, '16 ch/栈', 'n_ch（Micron 互证）'],
    ['f2', 306, 140, '5.238 Gbps/pin', '2619 MHz DDR ×2'],
    ['f3', 466, 110, '64 bit/ch', 'w_ch（每通道口径）'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 300, w, h: 56, role: 'proj', title, sub, mono: true, titleSize: 12, subSize: 8.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  const res = node({ id: 'res', x: 596, y: 300, w: 88, h: 56, role: 'attn', title: '3352', sub: 'GB/s（式 2）', mono: true, titleSize: 15, subSize: 8.5 });
  nodes.push(res); body.push(res.svg);
  for (let i = 0; i < 3; i++) {
    body.push(edge(fac[i], fac[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(fac[i + 1].left[0], fac[i + 1].left[1], 1, 0));
    body.push(cap((fac[i].right[0] + fac[i + 1].left[0]) / 2, 318, '×', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  body.push(edge(fac[3], res, { nodes, pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 'm3' }));
  body.push(arrowHead(res.left[0], res.left[1], 1, 0));
  body.push(cap(586, 318, '÷8', { size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(52, 380, '总线宽 5×16×64 = 5120-bit —— 与 Table 3「Memory Interface 5120-bit HBM3」逐字一致', { mono: true, size: 10 }));
  body.push(cap(52, 398, '等价每栈口径式 (3)：BW = n_stack·f_pin·1024/8 同值（1024 = n_ch·w_ch，两式不混代）', { mono: true, size: 10 }));
  body.push(cap(52, 416, '坑：1024 代入含 n_ch 的式 (1) 把通道数算两遍 ⇒ 高估 16×（53.6 TB/s 荒谬值是自检信号）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 434, 'vendor 互证：6.4 Gbps → 819.2 GB/s/栈（Samsung 逐字）；H200 6 栈 / 6.25 Gbps 反推 → 4.8 TB/s', { size: 10 }));

  return scene(720, 452, body, { label: 'HBM3 栈几何：侧视 8 层 DRAM die 经 TSV 到 base logic die，顶视 16 通道分属两个 MC；带宽等于 5 栈乘 16 通道乘 5.238 Gbps 乘 64 bit 除 8' }).svg();
}

/* ============================================================
 * 2.2 §2（block 0）— 内存层级金字塔：容量-延迟-带宽
 * ============================================================ */
function cacheHierarchy() {
  const UID = 'g2b';
  const body = [];
  const grad = (id, a, b) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`;
  body.push(`<defs>${grad('t0', '#f8ebe6', '#f1d8cf')}${grad('t1', '#f7edde', '#f0e1c8')}${grad('t2', '#f4f0e3', '#ece4d0')}${grad('t3', '#eef1f4', '#e2e7ec')}${grad('t4', '#e9edf2', '#d9e1ea')}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`);

  body.push(cap(36, 28, '内存层级金字塔 —— 每往下一层：容量大一档，延迟慢一档', { size: 12.5, color: 'var(--ink-soft)' }));

  // 层级卡：宽度∝容量、暖→冷渐变、左名/右延迟双栏扫读
  const tiers = [
    ['t0', 230, 52, '#cf9d92', 'register file', '256 KB/SM', 'operand 管线内', '4055 GB/s/SM 上界'],
    ['t1', 285, 118, '#cbb98d', 'shared', '228 KB/SM 最大档', '29.0 cycles', '128 B/cycle = 253 GB/s'],
    ['t2', 340, 184, '#c6c0af', 'L1', '256 KB 统一 − carveout', '40.7 cycles', '每周期带宽官方未披露'],
    ['t3', 400, 250, '#aebcd2', 'L2', '50 MB（两分区各 25 MB）', '263.0 cycles', '全芯片共享'],
    ['t4', 460, 316, '#9fb0c6', 'HBM3', '80 GB（5 栈 × 16 ch）', '478.8 cycles', '3352 GB/s（每 SM 份额 25.4）'],
  ];
  const CX = 372, H = 54;
  tiers.forEach(([id, w, y, stroke, name, capacity, lat, bw], i) => {
    const x = CX - w / 2;
    body.push(`<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${H}" rx="10" fill="url(#${UID}-${id})" stroke="${stroke}" stroke-width="1.1"/></g>`);
    body.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="10">${capacity}</text>`);
    const hot = i === 4;
    body.push(`<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12.5" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${lat}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9.5">${bw}</text>`);
  });

  // miss 下行轨：缓动（spline）脉冲光点，物理感
  const miss1 = 'M 202 211 C 160 224, 160 264, 172 277';
  const miss2 = 'M 172 277 C 132 290, 132 330, 142 343';
  body.push(`<path class="dia-edge strong" d="${miss1}"/>`);
  body.push(`<path class="dia-edge strong" d="${miss2}"/>`);
  const easePulse = (d, delay) => `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})"><animateMotion dur="1.8s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;
  body.push(easePulse(miss1, 0.3));
  body.push(easePulse(miss2, 1.2));
  body.push(arrowHead(172, 277, 0, 1));
  body.push(arrowHead(142, 343, 0, 1));
  body.push(cap(150, 240, 'L1 miss', { size: 9, anchor: 'end' }));
  body.push(cap(120, 306, 'L2 miss', { size: 9, anchor: 'end' }));

  // 作用域括弧
  body.push(`<path class="dia-edge" d="M 612 52 h 6 v 186 h -6"/>`);
  body.push(cap(626, 140, '每 SM 私有', { size: 9.5 }));
  body.push(cap(626, 156, '×132 份', { mono: true, size: 9.5 }));
  body.push(`<path class="dia-edge" d="M 612 250 h 6 v 120 h -6"/>`);
  body.push(cap(626, 305, '全芯片共享', { size: 9.5 }));
  body.push(cap(626, 321, '（一份）', { size: 9.5 }));

  // 底部设计化图例：比值条（sig-bar 生长）+ kernel 主线 callout + 归一化注
  body.push(cap(36, 394, '片上带宽比值（每 SM 口径）4055 : 253 : 25.4 ≈ 160 : 10 : 1；miss 按 sector 32 B 粒度向下取数', { size: 9.5, color: 'var(--ink-faint)' }));
  const ratio = [['register 160', 200, '#cf9d92'], ['shared 10', 50, '#cbb98d'], ['HBM 1', 16, '#9fb0c6']];
  let rx = 36;
  ratio.forEach(([lab, w, c], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${rx}" y="402" width="${w}" height="16" rx="4" fill="${c}" opacity="0.85"/>`);
    body.push(cap(rx + w / 2, 430, lab, { size: 9, anchor: 'middle', mono: true }));
    rx += w + 24;
  });
  body.push(`<rect x="36" y="438" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 455, 'kernel 优化主线：把工作集沿金字塔往上搬 —— tiling 搬进 shared/register（4.3）、persisting 留在 L2（§5）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 476, '归一化：私有层 ×132 = 芯片聚合（register ≈535 TB/s）；共享层 ÷132 = 每 SM 份额 —— 混比差 132×', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 484, body, { label: '内存层级金字塔：register、shared、L1、L2、HBM 五层容量递增延迟递增，miss 按 sector 粒度缓动下行，私有层与共享层作用域括弧，底部带宽比值条与 kernel 优化主线' }).svg();
}

/* ============================================================
 * 2.2 §2（afterHeading）— AMAT：三类互斥命中概率 × 全程延迟
 * ============================================================ */
function amat() {
  const UID = 'g2c';
  const body = [];
  const grad = (id, a, b) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`;
  body.push(`<defs>${grad('w', '#f7edde', '#f0e1c8')}${grad('b0', '#e8c9a8', '#d9b48c')}${grad('b1', '#c9c4b8', '#b3ada0')}${grad('b2', '#c4503f', '#a83228')}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`);

  body.push(cap(36, 28, 'AMAT = 三类互斥命中概率 × 各层全程延迟的凸组合（h₁ = h₂ = 0.5 示例；load-to-use 口径）', { size: 12, color: 'var(--ink-soft)' }));

  // 三条贡献行：权重芯片 + 公式 + 比例生长条 + 值
  const rows = [
    ['0.5', 'L1 hit：h₁ = 0.5 × t_L1 40.7', 20.35, 'b0', false],
    ['0.25', 'L2 hit：(1−h₁)h₂ = 0.25 × t_L2 263.0', 65.75, 'b1', false],
    ['0.25', '两级都 miss：(1−h₁)(1−h₂) = 0.25 × t_HBM 478.8', 119.7, 'b2', true],
  ];
  rows.forEach(([w, lab, contrib, g, hot], i) => {
    const y = 64 + i * 52;
    body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="${y}" width="64" height="30" rx="8" fill="url(#${UID}-w)" stroke="#cbb98d" stroke-width="1"/></g>`);
    body.push(cap(68, y + 19, `w=${w}`, { mono: true, size: 10, anchor: 'middle' }));
    body.push(cap(116, y + 12, lab, { size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="116" y="${y + 18}" width="${contrib * 2.2}" height="16" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(116 + contrib * 2.2 + 8, y + 30, `= ${contrib}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(`<rect x="36" y="224" width="648" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 241, 't_avg = 20.35 + 65.75 + 119.7 = 205.8 cycles ≈ 112.5 ns（@1.83 GHz）—— 三权重非负、和为 1', { mono: true, size: 10.5, weight: '650' }));

  body.push(cap(36, 274, 'h₁ 灵敏度（h₂ = 0.5 固定）：命中替代 miss，平均延迟单调下降', { size: 10 }));
  [['h₁ 0.5', 205.8, false], ['h₁ 0.8', 106.7, false], ['h₁ 0.9', 73.7, true]].forEach(([lab, v, hot], i) => {
    const y = 288 + i * 24;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.4 + i * 0.15).toFixed(2)}" x="160" y="${y}" width="${v * 1.6}" height="14" rx="3" fill="${hot ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(160 + v * 1.6 + 8, y + 11, `${v} cycles`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 372, '界：t_L1 ≤ t_avg ≤ t_HBM，对 h₁/h₂ 单调不增（命题 1）；h₁ 0.5→0.9 降 64% —— tiling 的延迟侧收益', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 390, '带宽侧：到达 HBM 的请求比例 = (1−h₁)(1−h₂)；h₁=0.8、h₂=0.5 → 仅 10%，HBM 带宽占用降到 1/10', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 402, body, { label: 'AMAT 凸组合：权重芯片 0.5/0.25/0.25 乘各层延迟 40.7/263/478.8 得 20.35/65.75/119.7，合计 205.8 cycles；h1 灵敏度条单调下降至 73.7' }).svg();
}

/* ============================================================
 * 2.2 §3（block 1）— line/sector 粒度与 coalesced/散乱流量账
 * ============================================================ */
function lineSector() {
  const UID = 'g2d';
  const body = [];
  const grad = (id, a, b) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`;
  body.push(`<defs>${grad('line', '#f4f0e3', '#ece4d0')}${grad('sec', '#f7edde', '#f0e1c8')}${grad('ok', '#ecf2ec', '#dfe9df')}${grad('bad', '#f8ebe6', '#f1d8cf')}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`);

  body.push(cap(36, 28, 'line 128 B = 4 × sector 32 B：line 管 tag「在哪」、sector 管搬运「搬多少」—— 流量按 distinct sector 计', { size: 12, color: 'var(--ink-soft)' }));

  // 一条 cache line 容器 + 4 个 sector 子卡（容器=tag，子卡=搬运粒度）
  body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="52" width="648" height="76" rx="10" fill="url(#${UID}-line)" stroke="#c6c0af" stroke-width="1.1"/></g>`);
  body.push(cap(52, 66, 'cache line · 128 B（tag 管「在哪」）', { size: 9.5, color: 'var(--ink-faint)' }));
  const ranges = ['[0,32) B', '[32,64) B', '[64,96) B', '[96,128) B'];
  for (let c = 0; c < 4; c++) {
    const x = 52 + c * 158;
    body.push(`<rect x="${x}" y="72" width="150" height="46" rx="8" fill="url(#${UID}-sec)" stroke="#cbb98d" stroke-width="1"/>`);
    body.push(cap(x + 75, 91, `sector ${c}`, { mono: true, size: 10.5, anchor: 'middle' }));
    body.push(cap(x + 75, 107, ranges[c], { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  body.push(cap(36, 146, 'miss 按需取 sector：warp load 只触及 1 个 sector 就只搬 32 B，不是 128 B', { size: 9.5 }));

  // coalesced vs 全散乱 对比面板
  body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="164" width="316" height="110" rx="10" fill="url(#${UID}-ok)" stroke="#a9bfa9" stroke-width="1.1"/></g>`);
  body.push(cap(52, 186, 'coalesced', { size: 11, weight: '650' }));
  body.push(cap(336, 186, 'η = 1', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(52, 204, '流量 128 B · 有用 128 B', { mono: true, size: 9 }));
  body.push(`<rect x="52" y="214" width="284" height="14" rx="3" fill="var(--ink)"/>`);
  for (let i = 0; i < 32; i++) body.push(`<line x1="${55 + i * 8.8}" y1="216" x2="${55 + i * 8.8}" y2="226" stroke="var(--paper-raised)" stroke-width="1"/>`);
  body.push(cap(52, 246, '32 线程 × 4 B 连续 → 覆盖 4 sector', { size: 9 }));
  body.push(cap(52, 262, 'η = 128/128 = 1（即 1.4 的 s_warp = 4）', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<g filter="url(#${UID}-sh)"><rect x="368" y="164" width="316" height="110" rx="10" fill="url(#${UID}-bad)" stroke="#cf9d92" stroke-width="1.1"/></g>`);
  body.push(cap(384, 186, '全散乱', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 186, 'η = 12.5%', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 204, '流量 1024 B · 有用 128 B', { mono: true, size: 9 }));
  for (let i = 0; i < 8; i++) {
    const x = 384 + i * 34;
    body.push(`<rect x="${x}" y="214" width="26" height="14" rx="3" fill="#c9c4b8"/>`);
    body.push(`<rect x="${x + 10}" y="217" width="5" height="8" rx="1" fill="var(--seal)"/>`);
  }
  body.push(cap(660, 224, '⋯', { size: 11 }));
  body.push(cap(384, 246, '每线程隔 128 B → 触及 32 sector', { size: 9 }));
  body.push(cap(384, 262, 'η = 128/1024；每 sector 仅 4 B 有用', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  // 有效带宽对比（生长条）
  body.push(cap(36, 300, '有效有用带宽 BW_eff = η · BW（式 3）：', { size: 10 }));
  body.push(cap(140, 321, '标称 3352', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="150" y="310" width="402" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(140, 345, '散乱 419', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="334" width="50.3" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(210, 345, '= 3352/8 —— 标称带宽没变，有用带宽掉到 1/8', { size: 9.5 }));

  body.push(`<rect x="36" y="362" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 379, '注意：按 line 数或地址跨度算会高估散乱流量 4×（只触及 1 个 sector 的 line 不搬整条）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 404, 'sector 粒度也解释 1.4 式 (2)：HBM 队列按 sector 服务（服务率 ÷ 32 B），不按 line、不按字节', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 416, body, { label: 'cache line 128 B 容器含 4 个 32 B sector 子卡；coalesced 面板覆盖 4 sector 全有用 η=1，散乱面板触及 32 sector 仅八分之一有用 η=12.5%；有效带宽 3352 对 419 GB/s' }).svg();
}

/* ============================================================
 * 2.3 §2（block 0）— register bank/operand collector 教学模型
 * ============================================================ */
function regOperand() {
  const UID = 'g2e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'register operand 供给（教学模型：假设 4 bank，官方 bank 数未披露）—— operand collector 把收集与发射解耦', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 104, label: 'register file 分区（每 processing block 64 KB）' }));
  for (let c = 0; c < 4; c++) {
    const x = 52 + c * 160;
    body.push(`<g class="dia-node dia-node-data"><rect x="${x}" y="76" width="150" height="56" rx="8"/></g>`);
    body.push(cap(x + 75, 96, `bank ${c}`, { mono: true, size: 10.5, anchor: 'middle' }));
    body.push(cap(x + 75, 116, `r${c},r${c + 4},r${c + 8},…`, { mono: true, size: 9, anchor: 'middle' }));
  }

  // 两个教学实例
  body.push(cap(52, 186, 'FMA 读 r1, r2, r3：', { mono: true, size: 10 }));
  [1, 2, 3].forEach((b, i) => {
    const n = node({ id: `na${i}`, x: 250 + i * 80, y: 170, w: 70, h: 26, role: 'norm', title: `bank ${b}`, mono: true, titleSize: 10 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(500, 186, '各一个 → 无冲突，operand 一拍取齐', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 226, '改读 r4, r8, r12：', { mono: true, size: 10 }));
  const hot = [0, 1, 2].map((i) => {
    const n = node({ id: `nb${i}`, x: 250 + i * 80, y: 210, w: 70, h: 26, role: 'attn', title: 'bank 0', mono: true, titleSize: 10 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(cap(500, 226, '全在 bank 0 → 3 路冲突，读出要 3 拍', { size: 9.5, color: 'var(--seal-deep)' }));

  const col = node({ id: 'col', x: 250, y: 252, w: 300, h: 48, role: 'op', title: 'operand collector（缓冲）', sub: '跨周期收集齐 3 源 operand', titleSize: 12, subSize: 9 });
  nodes.push(col); body.push(col.svg);
  hot.forEach((h, i) => {
    body.push(edge(h, col, { nodes, portFrom: h.bottom, portTo: col.top, pulse: true, dur: 1.2, delay: 0.3 + i * 0.3, uid: UID, eid: `c${i}` }));
  });
  body.push(arrowHead(col.top[0], col.top[1], 0, 1));
  body.push(cap(52, 272, '收集未完成 → 该指令等待；', { size: 9.5 }));
  body.push(cap(52, 288, '调度器先发别的就绪指令', { size: 9.5 }));

  const dp = node({ id: 'dp', x: 250, y: 320, w: 140, h: 36, role: 'op', title: 'dispatch', sub: 'operand 齐', mono: true, titleSize: 11, subSize: 8 });
  const ex = node({ id: 'ex', x: 430, y: 320, w: 150, h: 36, role: 'attn', title: '执行管线', titleSize: 11.5 });
  nodes.push(dp, ex); body.push(dp.svg, ex.svg);
  body.push(edge(col, dp, { nodes, portFrom: col.bottom, portTo: dp.top, pulse: true, dur: 1.1, delay: 1.6, uid: UID, eid: 'd' }));
  body.push(arrowHead(dp.top[0], dp.top[1], 0, 1));
  body.push(edge(dp, ex, { nodes, pulse: true, dur: 1.1, delay: 2.0, uid: UID, eid: 'x' }));
  body.push(arrowHead(ex.left[0], ex.left[1], 1, 0));

  body.push(cap(52, 376, '2048 B/cycle 是 4 条 FMA 满发射的 operand 需求上界（无冲突假设，1.2 式 2）；bank 冲突把有效供给压到其下', { size: 10 }));
  body.push(cap(52, 394, 'disclosed 减压路径：wgmma 的 B 操作数从 shared 经描述符直喂 Tensor Core、跳过 register 中转（1.3 §4）', { size: 10 }));

  return scene(720, 410, body, { label: 'register operand 供给教学模型：四个 bank 分区，读 r1 r2 r3 无冲突一拍取齐，读 r4 r8 r12 同 bank 三路冲突三拍；operand collector 缓冲收集后 dispatch' }).svg();
}

/* ============================================================
 * 2.3 §6（afterHeading）— register spill 带宽-延迟双代价账
 * ============================================================ */
function spillCost() {
  const UID = 'g2f';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'register spill 双代价：带宽账 × 延迟账（32 warps × 1000 迭代 × 每线程每迭代 spill 4 reg）', { size: 12, color: 'var(--ink-soft)' }));

  const reg = node({ id: 'reg', x: 36, y: 56, w: 150, h: 48, role: 'data', title: 'register', sub: '片上 · 4055 GB/s/SM', titleSize: 12, subSize: 8.5 });
  const loc = node({ id: 'loc', x: 250, y: 56, w: 180, h: 48, role: 'cache', title: 'local memory', sub: '逻辑线程私有 · 物理在 HBM', titleSize: 12, subSize: 8.5 });
  const hbm = node({ id: 'hbm', x: 494, y: 56, w: 190, h: 48, role: 'data', title: 'HBM backing', sub: '与 global 同延迟带宽', titleSize: 12, subSize: 8.5 });
  nodes.push(reg, loc, hbm); body.push(reg.svg, loc.svg, hbm.svg);
  body.push(edge(reg, loc, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(loc.left[0], loc.left[1], 1, 0));
  body.push(cap(218, 48, 'st.local', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge(loc, hbm, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'h' }));
  body.push(arrowHead(hbm.left[0], hbm.left[1], 1, 0));
  const back = 'M 589 104 V 122 H 340 V 104';
  body.push(`<path class="dia-edge dash" d="${back}"/>`);
  body.push(pathPulse(back, { dur: 2.0, delay: 0.9 }));
  body.push(arrowHead(340, 104, 0, -1));
  body.push(cap(465, 136, 'ld.local（读回）—— 本来零 HBM 流量的 register 数据，每次用都走一遍 L1/L2/HBM', { size: 9, anchor: 'middle' }));

  body.push(cap(52, 162, '流量：32 线程 × 4 reg × 4 B × 读写 2 = 1024 B/warp/迭代 → ×32 warp ×1000 迭代 = 32.768 MB', { mono: true, size: 10 }));
  body.push(cap(52, 180, 'spill 访存是 coalesced 的：连续 32-bit 字由连续 thread ID 访问，同相对地址完全合并（代价在流量本身）', { size: 9.5 }));

  body.push(cap(52, 208, '带宽账 t_BW = M_spill ÷ 份额（式 2）：', { size: 10 }));
  body.push(cap(240, 227, '32.768 MB ÷ 25.4 GB/s', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="250" y="216" width="${1.29 * 220}" height="16" rx="3"/>`);
  body.push(cap(250 + 1.29 * 220 + 8, 228, '≈ 1.29 ms', { mono: true, size: 10, weight: '650' }));
  body.push(cap(52, 254, '延迟账 t_lat = ⌈n_spill/MLP⌉ · t_HBM（式 1，全 miss 最坏）：', { size: 10 }));
  body.push(cap(240, 273, 'MLP 4：⌈4/4⌉ = 1 批', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="250" y="262" width="${0.262 * 220}" height="16" rx="3"/>`);
  body.push(cap(250 + 0.262 * 220 + 8, 274, '≈ 0.262 ms', { mono: true, size: 10 }));
  body.push(cap(240, 297, 'MLP 1：⌈4/1⌉ = 4 批', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="250" y="286" width="${1.05 * 220}" height="16" rx="3"/>`);
  body.push(cap(250 + 1.05 * 220 + 8, 298, '≈ 1.05 ms', { mono: true, size: 10 }));

  body.push(cap(52, 326, '两口径独立、实际耗时取其大者 —— MLP 1→4 延迟暴露降 4 倍（1.4 ILP 账在 spill 侧的直接应用）', { size: 10 }));
  body.push(cap(52, 344, '带宽侧从 register 4055 GB/s/SM 掉到 HBM 份额 25.4 GB/s/SM，约 160 倍落差（recap 1.2 §3）', { size: 10 }));
  body.push(cap(52, 362, '坑：压 R_th 提 occupancy 压到触发 spill 得不偿失 —— 检测看 PTX .local 与 Nsight local 流量，显著上升即回退', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 380, '每线程 local 上限 512 KB；L2 缓存 register spill、工作集小常命中 L1（40.7 cycles），实际暴露低于式 (1)', { size: 10 }));

  return scene(720, 396, body, { label: 'spill 双代价：register 值经 st.local 落到 HBM backing 再 ld.local 读回；32.768 MB 流量带宽账 1.29 ms，延迟账随 MLP 为 0.262 或 1.05 ms' }).svg();
}

/* ============================================================
 * 2.4 §5（block 0）— 三区判定流程：compute / memory / latency
 * ============================================================ */
function boundFlow() {
  const UID = 'g2g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '三区判定：compute / memory / latency-bound —— latency-bound 不是第三条 roof，是 roof 之下的区域', { size: 12, color: 'var(--ink-soft)' }));

  const inp = node({ id: 'inp', x: 36, y: 56, w: 220, h: 52, role: 'data', title: '实测 (I_ach, F_ach)', sub: '+ occupancy / 在飞并发 C', mono: true, titleSize: 12, subSize: 9 });
  const d1 = node({ id: 'd1', x: 36, y: 140, w: 220, h: 48, role: 'op', title: 'I_ach ≥ R（≈295）？', sub: 'ridge 左右', mono: true, titleSize: 12, subSize: 8.5 });
  const d2 = node({ id: 'd2', x: 36, y: 220, w: 220, h: 48, role: 'op', title: 'C ≥ L_req（≈208 sectors）？', sub: '并发够不够', mono: true, titleSize: 11, subSize: 8.5 });
  nodes.push(inp, d1, d2); body.push(inp.svg, d1.svg, d2.svg);
  body.push(edge(inp, d1, { nodes, portFrom: inp.bottom, portTo: d1.top, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'i' }));
  body.push(arrowHead(d1.top[0], d1.top[1], 0, 1));
  body.push(edge(d1, d2, { nodes, portFrom: d1.bottom, portTo: d2.top, pulse: true, dur: 1.1, delay: 0.5, uid: UID, eid: 'n' }));
  body.push(arrowHead(d2.top[0], d2.top[1], 0, 1));
  body.push(cap(156, 208, '否', { size: 9.5 }));

  const cb = node({ id: 'cb', x: 360, y: 56, w: 324, h: 52, role: 'norm', title: 'compute-bound 区', sub: '看 u_F：指令 mix / MMA 利用率（5.2 / 6.1）', titleSize: 12.5, subSize: 9 });
  const mb = node({ id: 'mb', x: 360, y: 140, w: 324, h: 52, role: 'cache', title: 'memory-bound 区', sub: '看 u_B：coalescing / 流量 / 融合（4.1 / 4.3 / 5.4）', titleSize: 12.5, subSize: 9 });
  const lb = node({ id: 'lb', x: 360, y: 220, w: 324, h: 52, role: 'attn', title: 'latency-bound 区', sub: '提 occupancy / ILP（3.4 / 1.4）或 tiling 降延迟（4.3）', titleSize: 12.5, subSize: 9 });
  nodes.push(cb, mb, lb); body.push(cb.svg, mb.svg, lb.svg);
  body.push(edge(d1, cb, { nodes, portFrom: d1.right, portTo: cb.left, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'y1' }));
  body.push(arrowHead(cb.left[0], cb.left[1], 1, 0));
  body.push(cap(300, 112, '是', { size: 9.5, anchor: 'middle' }));
  body.push(edge(d2, mb, { nodes, portFrom: d2.right, portTo: mb.left, pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'y2' }));
  body.push(arrowHead(mb.left[0], mb.left[1], 1, 0));
  body.push(cap(300, 192, '是', { size: 9.5, anchor: 'middle' }));
  const no2 = 'M 146 268 V 292 H 522 V 272';
  body.push(`<path class="dia-edge strong" d="${no2}"/>`);
  body.push(pathPulse(no2, { dur: 1.8, delay: 1.3 }));
  body.push(arrowHead(522, 272, 0, -1));
  body.push(cap(156, 286, '否', { size: 9.5 }));

  body.push(cap(52, 322, '式 (7)：F_ach = I·BW·min(1, C/L_req) —— C < L_req 点落斜线下方（latency-bound）；C ≥ L_req 被斜线封顶（memory-bound）', { mono: true, size: 10 }));
  body.push(cap(52, 340, 'Nsight 签名：long_scoreboard 主导且 not_selected ≈ 0，与 C < L_req 是同一件事的两个投影（recap 1.4 §7）', { size: 10 }));

  return scene(720, 356, body, { label: '三区判定流程：实测点先判强度对 ridge，再判在飞并发对所需并发，分别落 compute-bound、memory-bound、latency-bound 三区' }).svg();
}

/* ============================================================
 * 2.4 §7（block 1）— 实测 roofline：A/B/C 三点与利用率损失
 * ============================================================ */
function rooflineMeasured() {
  const UID = 'g2h';
  const body = [];

  body.push(cap(36, 24, '实测 roofline（log-log · 示意非按数值比例）：点到 roof 的垂直距离 = 利用率损失（三点教学假设口径）', { size: 12, color: 'var(--ink-soft)' }));

  // 坐标轴
  body.push(`<line class="dia-edge strong" x1="100" y1="330" x2="100" y2="60"/>`);
  body.push(`<line class="dia-edge strong" x1="100" y1="330" x2="680" y2="330"/>`);
  body.push(arrowHead(100, 60, 0, -1));
  body.push(arrowHead(680, 330, 1, 0));
  body.push(cap(100, 52, 'F_ach (TFLOPS, log)', { size: 9.5, anchor: 'middle' }));
  body.push(cap(680, 348, 'I_ach (FLOP/byte, log)', { size: 9.5, anchor: 'end' }));
  body.push(cap(92, 94, '989.5', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(92, 154, '700', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(92, 283, '8.375', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(100, 348, '1', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(170, 348, '2.5', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(540, 348, '400', { mono: true, size: 8.5, anchor: 'middle' }));

  // roof：斜线 + 平台 + ridge
  body.push(`<path class="dia-edge strong" d="M 100 330 L 430 90 L 680 90"/>`);
  body.push(`<line class="dia-edge dash" x1="430" y1="90" x2="430" y2="330"/>`);
  body.push(cap(430, 362, 'R ≈ 295', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(560, 84, 'F_peak = 989.5（compute 平台）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(560, 70, 'compute-bound 区', { size: 9.5, anchor: 'middle' }));
  body.push(cap(150, 150, '斜率 = BW = 3.35 TB/s', { mono: true, size: 9.5 }));
  body.push(cap(150, 166, 'memory-bound 斜线区', { size: 9.5 }));
  body.push(cap(440, 300, 'latency-bound = roof 之下的区域（非第三条 roof）', { size: 9.5 }));

  // A：compute-bound，loss 29.3%
  body.push(`<line class="dia-edge dash" x1="540" y1="150" x2="540" y2="90"/>`);
  body.push(`<circle cx="540" cy="150" r="5" fill="var(--seal)"/>`);
  body.push(cap(548, 124, 'loss 29.3%', { mono: true, size: 9 }));
  body.push(cap(548, 166, 'A (I=400, F=700)', { mono: true, size: 9 }));
  body.push(cap(548, 180, 'u_F = 70.7%', { mono: true, size: 9 }));

  // B / C：同强度 I=2.5，memory-bound 贴斜线 vs latency-bound 斜线下方
  body.push(`<line class="dia-edge dash" x1="170" y1="279" x2="170" y2="310"/>`);
  body.push(`<circle cx="170" cy="288" r="5" fill="var(--seal)"/>`);
  body.push(`<circle cx="170" cy="310" r="5" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(pathPulse('M 170 310 V 288', { dur: 1.6, delay: 1.0 }));
  body.push(cap(182, 284, 'B (I=2.5, F=7.125)', { mono: true, size: 9 }));
  body.push(cap(182, 298, 'u_B = 85.1%（memory-bound）', { mono: true, size: 9 }));
  body.push(cap(182, 316, 'C (I=2.5, F=4.19)', { mono: true, size: 9 }));
  body.push(cap(182, 328, 'u = 50%（latency-bound）', { mono: true, size: 9 }));

  body.push(cap(52, 380, '三点读法（式 11）：A loss 29.3% 在算力侧（指令 mix/MMA 间隙）；B loss 14.9% 在带宽侧（coalescing/调度间隙）；C loss 50% 在并发侧', { size: 10 }));
  body.push(cap(52, 398, '层级 roofline：同一 kernel 对 L1/L2/DRAM 各一条斜线；tiling 提复用把点移向更高 ceiling、算法强度不变（Nsight §2.9）', { size: 10 }));

  return scene(720, 414, body, { label: '实测 roofline 示意：A 点 compute-bound 距平台 loss 29.3%，B 点贴 memory 斜线 u_B 85.1%，C 点同强度并发减半落斜线下方 u 50%，提并发把 C 拉回 B' }).svg();
}

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 渐变 defs + 软阴影（沿 cacheHierarchy/amat/lineSector 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

/* ============================================================
 * 2.2 §4（afterHeading）— L2 两分区 + partitioned crossbar + camping
 * ============================================================ */
function l2Partitions() {
  const UID = 'g2i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['p0', '#eef1f4', '#e2e7ec'], ['p1', '#e9edf2', '#d9e1ea'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['gpc', '#ecf0f6', '#dfe6ef']]));

  body.push(cap(36, 28, 'L2 50 MB = 两分区各 25 MB：partitioned crossbar 把直连 GPC 访问 localize —— camping 让可用容量减半', { size: 12, color: 'var(--ink-soft)' }));

  // GPC 组（直连关系）→ 本地分区短路径
  const gpc0 = node({ id: 'gpc0', x: 111, y: 52, w: 140, h: 40, role: 'proj', title: 'GPC 0 · SM 组', sub: '直连分区 0', titleSize: 11, subSize: 8.5 });
  const gpc1 = node({ id: 'gpc1', x: 469, y: 52, w: 140, h: 40, role: 'proj', title: 'GPC 1 · SM 组', sub: '直连分区 1', titleSize: 11, subSize: 8.5 });
  nodes.push(gpc0, gpc1); body.push(gpc0.svg, gpc1.svg);

  // 两分区面板：左名/容量、右服务口径 双栏扫读
  [[36, 'p0', 'L2 分区 0', '25 MB', '服务直连 GPC 的 SM', 'localize · 缩短 crossbar 路径'],
   [394, 'p1', 'L2 分区 1', '25 MB', '服务直连 GPC 的 SM', 'localize · 缩短 crossbar 路径']].forEach(([x, g, name, capc, r1, r2]) => {
    body.push(gradCard(UID, g, x, 106, 290, 92, '#aebcd2'));
    body.push(`<text class="dia-title" x="${x + 16}" y="128" font-size="13.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="146" font-size="10">${capc}</text>`);
    body.push(`<text class="dia-mono" x="${x + 274}" y="128" text-anchor="end" font-size="10.5" fill="var(--ink-soft)">${r1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 274}" y="146" text-anchor="end" font-size="9.5">${r2}</text>`);
    body.push(cap(x + 16, 182, '本地分区：crossbar 路径短', { size: 9, color: 'var(--ink-faint)' }));
  });

  // 本地短路径（脉冲）+ 跨分区虚线（经互连，延迟更高）
  body.push(`<path class="dia-edge strong" d="M 181 92 V 106"/>`);
  body.push(`<path class="dia-edge strong" d="M 539 92 V 106"/>`);
  body.push(easePulse('M 181 92 V 106', 0, 1.2));
  body.push(easePulse('M 539 92 V 106', 0.3, 1.2));
  body.push(arrowHead(181, 106, 0, 1));
  body.push(arrowHead(539, 106, 0, 1));
  body.push(cap(190, 102, '本地', { size: 8.5 }));
  body.push(cap(548, 102, '本地', { size: 8.5 }));
  const cross = 'M 251 72 C 330 72, 400 78, 470 106';
  body.push(`<path class="dia-edge dash" d="${cross}"/>`);
  body.push(easePulse(cross, 0.8, 2.0));
  body.push(arrowHead(470, 106, 0, 1));
  body.push(cap(356, 64, '跨分区：经互连，延迟更高', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 分区间双向 crossbar（whitepaper Fig 6 双向箭头）
  body.push(`<line class="dia-edge strong" x1="330" y1="152" x2="390" y2="152"/>`);
  body.push(arrowHead(328, 152, -1, 0));
  body.push(arrowHead(392, 152, 1, 0));
  body.push(cap(360, 214, '分区间互连 = partitioned crossbar（whitepaper Fig 6 双向箭头）；本地路径短、跨分区更高', { size: 9.5, anchor: 'middle' }));

  // partition camping：30 MB 工作集集中映射单分区 → ≥5 MB 挤出 HBM
  body.push(cap(36, 240, 'partition camping：工作集 30 MB，总容量 50 MB 装得下；但集中映射到一个分区（25 MB）', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(`<rect class="dia-zone dia-zone-seal" x="36" y="254" width="200" height="32" rx="6"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="38" y="256" width="196" height="28" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(cap(136, 274, '25 MB 装进分区', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0.25" x="239" y="254" width="40" height="32" rx="6" fill="url(#${UID}-seal)"/>`);
  body.push(cap(259, 274, '≥5 MB', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  const hbm = node({ id: 'hbm', x: 340, y: 248, w: 200, h: 44, role: 'data', title: 'HBM', sub: '挤出：h₂↓、t_avg↑（式 1）', titleSize: 12, subSize: 8.5 });
  nodes.push(hbm); body.push(hbm.svg);
  body.push(edge([279, 270], hbm, { nodes, portTo: hbm.left, pulse: true, dur: 1.4, delay: 0.6, uid: UID, eid: 'x' }));
  body.push(arrowHead(340, 270, 1, 0));
  body.push(cap(36, 306, '地址 hash 闭源：最坏情形按 2.1 简化模型计算；camping 即 partition camping 在 L2 层的表现（2.1 §5）', { size: 9, color: 'var(--ink-faint)' }));

  // 世代增量：GB200 126 MB = 2.52×
  body.push(cap(36, 330, '世代增量：GB200 L2 126 MB —— 更大 L2 装下更大工作集，把 h₂ 推高、平均延迟压低', { size: 10 }));
  body.push(cap(150, 351, 'H100', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="160" y="340" width="100" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(268, 351, '50 MB', { mono: true, size: 9 }));
  body.push(cap(150, 373, 'GB200', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.55" x="160" y="362" width="252" height="14" rx="3" fill="#9fb0c6"/>`);
  body.push(cap(420, 373, '126 MB = 2.52×', { mono: true, size: 9.5, weight: '650', color: 'var(--ink-soft)' }));

  body.push(`<rect x="36" y="388" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 405, '跨分区精确 cycle 增量：官方与微基准均未给出精确值（Table IV 263 cycles 是未分区解析的 L2 命中实测）—— 本书不推定', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 430, 'Blackwell 双 die 的 L2 一致性经 NV-HBI 维持（§6）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 444, body, { label: 'L2 两分区各 25 MB，GPC 直连本地分区短路径、跨分区经互连延迟更高，分区间 partitioned crossbar 双向箭头；工作集 30 MB 集中单分区挤出至少 5 MB 到 HBM；GB200 126 MB 为 2.52 倍；跨分区精确增量不推定' }).svg();
}

/* ============================================================
 * 2.2 §5（afterHeading）— access policy window：set-aside 零和 + hitRatio
 * ============================================================ */
function persistWindow() {
  const UID = 'g2j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['sa', '#f7edde', '#f0e1c8'], ['nm', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'access policy window：set-aside 与 normal 零和切分 —— window × hitRatio 的期望足迹要装进 set-aside', { size: 12, color: 'var(--ink-soft)' }));

  // L2 50 MB 零和切分（教学例 25/25）
  body.push(gradCard(UID, 'sa', 36, 52, 322, 56, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="74" font-size="13.5">set-aside</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="92" font-size="9.5">25 MB（教学例：50 MB 的一半）</text>`);
  body.push(`<text class="dia-mono" x="342" y="74" text-anchor="end" font-size="11" fill="var(--ink-soft)">persisting</text>`);
  body.push(`<text class="dia-sub" x="342" y="92" text-anchor="end" font-size="9.5">专供 persisting 访问</text>`);
  body.push(gradCard(UID, 'nm', 362, 52, 322, 56, '#aebcd2'));
  body.push(`<text class="dia-title" x="378" y="74" font-size="13.5">normal</text>`);
  body.push(`<text class="dia-sub dia-mono" x="378" y="92" font-size="9.5">25 MB 剩余部分</text>`);
  body.push(`<text class="dia-mono" x="668" y="74" text-anchor="end" font-size="11" fill="var(--ink-soft)">streaming</text>`);
  body.push(`<text class="dia-sub" x="668" y="92" text-anchor="end" font-size="9.5">服务正常访问</text>`);
  body.push(cap(36, 124, '零和切分：set-aside 越大正常区越小（与 shared/L1 carveout 同构，1.2 §4）；上限以设备属性查询为准，本书不断言具体值', { size: 9.5, color: 'var(--ink-faint)' }));

  // 机制三参数链：window × hitRatio → 期望足迹
  const win = node({ id: 'win', x: 36, y: 150, w: 200, h: 52, role: 'cache', title: 'window', sub: 'base_ptr + num_bytes', mono: true, titleSize: 12, subSize: 9 });
  const hr = node({ id: 'hr', x: 280, y: 150, w: 150, h: 52, role: 'op', title: '× hitRatio', sub: '概率性标 persisting', mono: true, titleSize: 12, subSize: 8.5 });
  const fp = node({ id: 'fp', x: 474, y: 150, w: 210, h: 52, role: 'norm', title: '期望足迹', sub: 'num_bytes × hitRatio', mono: true, titleSize: 12, subSize: 9 });
  nodes.push(win, hr, fp); body.push(win.svg, hr.svg, fp.svg);
  body.push(edge(win, hr, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'w' }));
  body.push(arrowHead(hr.left[0], hr.left[1], 1, 0));
  body.push(edge(hr, fp, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'h' }));
  body.push(arrowHead(fp.left[0], fp.left[1], 1, 0));

  // 两个教学例面板：期望足迹 vs set-aside 25 MB（6 px/MB）
  body.push(gradCard(UID, 'ok', 36, 230, 316, 84, '#a9bfa9'));
  body.push(cap(52, 252, 'window 20 MB × hitRatio 0.5', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(336, 252, '10 MB ≤ 25 MB', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="52" y="262" width="150" height="16" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="54" y="264" width="60" height="12" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(122, 274, '期望 10 MB', { mono: true, size: 9 }));
  body.push(cap(210, 274, 'set-aside 25 MB', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 296, 'hitRatio 提到 1.0：足迹 20 MB 仍装得下', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'warm', 368, 230, 316, 84, '#cbb98d'));
  body.push(cap(384, 252, 'window 40 MB', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(668, 252, 'hitRatio ≤ 0.625', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="384" y="262" width="150" height="16" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="386" y="264" width="146" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(459, 274, '40 × 0.625 = 25 MB', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(542, 274, 'set-aside 25 MB', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 296, 'hitRatio 至多 25/40 = 0.625 才不超 set-aside', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 332, 'hitRatio 低于 1 让期望足迹装进 set-aside，避免「都想留、谁都留不住」的 thrashing；hitRatio 是选取概率，不是数据驻留比例', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<rect x="36" y="350" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 367, '注意：persistence 是驱逐优先级 hint，不是驻留保证 —— 硬件不承诺 window 数据永不驱逐', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, '哪些数据值得标 persisting（KV cache 热页、embedding 表）是 serving/kernel 侧决策，在 inference 维度与 4.x 展开', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'L2 50 MB 零和切分为 set-aside 25 MB persisting 与 normal 25 MB streaming；window base_ptr 加 num_bytes 乘 hitRatio 得期望足迹；20 MB 乘 0.5 得 10 MB 装进 25 MB，40 MB 时 hitRatio 至多 0.625；persistence 是驱逐优先级 hint 非驻留保证' }).svg();
}

/* ============================================================
 * 2.2 §6（afterHeading）— 一致性四层 + 自旋读 flag 坑
 * ============================================================ */
function coherenceLayers() {
  const UID = 'g2k';
  const body = [];
  body.push(gradDefs(UID, [['l1', '#f8ebe6', '#f1d8cf'], ['l2', '#eef1f4', '#e2e7ec'], ['xg', '#e9edf2', '#d9e1ea'], ['bw', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '一致性四层：L1 私有非一致 → L2 全芯片一致点 → 跨封装非一致 → Blackwell 封装内例外', { size: 12, color: 'var(--ink-soft)' }));

  // 四层卡：左层名/口径、右一致性判定 双栏
  const layers = [
    ['l1', 52, '#cf9d92', 'L1 · 每 SM 私有', '132 份 · 相互无硬件一致性协议', '非一致', true, '旧值不被别的 SM 写自动失效'],
    ['l2', 124, '#aebcd2', 'L2 · 全芯片一致点', '所有 SM global 访问汇聚（两分区统一地址空间）', '一致', false, '跨 SM 可见性收敛到这一层'],
    ['xg', 196, '#9fb0c6', '跨 GPU · 独立封装之间', 'P2P（NVLink load/store 或 copy）不自动失效对方缓存', '非一致', true, '可见性由程序员/框架管理'],
    ['bw', 268, '#a9bfa9', 'Blackwell 双 die · 封装内例外', '两 die 经 NV-HBI 10 TB/s 互连', '封装内一致', false, 'brief：one fully coherent chip'],
  ];
  layers.forEach(([g, y, stroke, name, sub, verdict, hot, rsub]) => {
    body.push(gradCard(UID, g, 36, y, 648, 56, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 22}" font-size="13.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 40}" font-size="9">${sub}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 22}" text-anchor="end" font-size="12.5" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}" font-weight="650">${verdict}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 40}" text-anchor="end" font-size="9.5">${rsub}</text>`);
  });

  // 层间：写汇聚 L2（脉冲）；跨封装无硬件协议（虚线）；例外（虚线+标）
  body.push(`<path class="dia-edge strong" d="M 360 108 V 124"/>`);
  body.push(easePulse('M 360 108 V 124', 0, 1.2));
  body.push(arrowHead(360, 124, 0, 1));
  body.push(`<path class="dia-edge dash" d="M 360 180 V 196"/>`);
  body.push(arrowHead(360, 196, 0, 1));
  body.push(`<path class="dia-edge dash" d="M 360 252 V 268"/>`);
  body.push(arrowHead(360, 268, 0, 1));
  body.push(cap(372, 264, '例外', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 344, '为什么：若 L1 跨 SM 一致，每次写都要失效其余 131 个 SM 的副本，一致性流量随 SM 数增长；', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 360, '把一致点放在 L2，L1 保持私有、快（40.7 cycles），跨 SM 可见性收敛到 L2 一层', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="372" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 388, '坑：SM 0 写 flag、SM 1 自旋读命中自己 L1 旧值，又没有 fence/atomic 语义 → 自旋可能永远读不到新值', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 404, 'volatile/atomic 访问绕过 L1 旧值；语义见 3.2', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 428, 'NV-HBI 是 die-to-die 互连，勿与 NVLink-C2C 的 Grace↔Blackwell CPU-GPU 互连混淆（CPU-GPU 一致性见 7.1）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 442, body, { label: '一致性四层：L1 每 SM 私有 132 份非一致，L2 全芯片一致点，跨 GPU 独立封装非一致，Blackwell 双 die 经 NV-HBI 10 TB/s 封装内一致为例外；自旋读 flag 命中 L1 旧值的坑与 volatile/atomic 绕过' }).svg();
}

/* ============================================================
 * 2.2 §7（afterHeading）— 两条旁路：常量 broadcast 与只读/纹理
 * ============================================================ */
function bypassPaths() {
  const UID = 'g2l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '两条旁路：常量缓存 broadcast 与只读缓存 —— 各管一类特殊访问模式，缓存结构与主路径不同', { size: 12, color: 'var(--ink-soft)' }));

  // 三泳道：主路径 / 常量 / 只读
  const lanes = [
    ['g', 52, 'global 访存', 'L1/L2 主路径', 'L1 → L2', '每 SM 私有 L1 + 全芯片 L2'],
    ['c', 116, 'constant memory', '64 KB', '每 SM 常量缓存', 'broadcast 优化'],
    ['t', 180, '只读数据', 'const __restrict__', '每 SM 只读缓存', '4 Tex · 2D 局部性 + 插值'],
  ];
  lanes.forEach(([id, y, st, ss, ct, cs], i) => {
    const s = node({ id: `s${id}`, x: 36, y, w: 180, h: 48, role: 'data', title: st, sub: ss, mono: true, titleSize: 11.5, subSize: 8.5 });
    const c = node({ id: `c${id}`, x: 260, y, w: 200, h: 48, role: i === 0 ? 'cache' : i === 1 ? 'proj' : 'norm', title: ct, sub: cs, titleSize: 11.5, subSize: 8.5 });
    nodes.push(s, c); body.push(s.svg, c.svg);
    body.push(edge(s, c, { nodes, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: id }));
    body.push(arrowHead(c.left[0], c.left[1], 1, 0));
  });
  body.push(cap(490, 72, '主路径：参与写一致性', { size: 9 }));
  body.push(cap(490, 88, 'L2 是全芯片一致点（§6）', { size: 9 }));
  body.push(cap(490, 136, 'broadcast：同址一次广播全 warp', { size: 8.5 }));
  body.push(cap(490, 152, '分歧：按 distinct 地址串行（最坏 32 次）', { size: 8.5 }));
  body.push(cap(490, 200, 'ld.global.nc / __ldg', { mono: true, size: 8.5 }));
  body.push(cap(490, 216, '不参与写一致性 → 只读可安全走', { size: 9 }));

  // broadcast vs 分歧 对比面板（1 次 vs 32 次 = 32×，8 px/次）
  body.push(gradCard(UID, 'ok', 36, 244, 316, 96, '#a9bfa9'));
  body.push(cap(52, 266, 'uniform：32 线程同址', { size: 10.5, weight: '650' }));
  body.push(cap(336, 266, '1 次', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="52" y="278" width="8" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(68, 289, '一次访问广播全 warp', { size: 9 }));
  body.push(cap(52, 318, '适合全 warp 共享只读：kernel 参数、超参表', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 244, 316, 96, '#cf9d92'));
  body.push(cap(384, 266, '分歧：32 个不同地址', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 266, '串行 32 次', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="384" y="278" width="256" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(648, 289, '32×', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 318, '与 uniform 读差 32 倍 —— 常量路径适合全 warp 共享', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="356" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 373, '只读路径不参与写一致性：只读可安全走；有写则须程序员保证读写不重叠（语义见 3.2）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 396, '编译器把标注只读的数据（const __restrict__）路由此路径；AI kernel 少用纹理采样，纹理缓存为 2D 空间局部性优化、带硬件插值', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: 'global 访存主路径 L1 到 L2 之外两条旁路：constant memory 64 KB 经每 SM 常量缓存，uniform 同址一次广播对分歧串行 32 次差 32 倍；只读数据经每 SM 只读缓存 4 Tex，ld.global.nc 与 __ldg 路由，不参与写一致性' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/01-hbm-and-memory-subsystem',
    replacesBlock: 0,
    title: 'HBM 栈几何 → 带宽：5 栈 × 16 ch × 5.238 Gbps × 64 bit ÷ 8',
    svg: hbmStack,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    replacesBlock: 0,
    title: '内存层级金字塔：容量递增 × 延迟递增（160 : 10 : 1）',
    svg: cacheHierarchy,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    afterHeading: /^## 2\. /,
    title: 'AMAT：三类互斥命中概率 × 全程延迟（205.8 cycles 示例）',
    svg: amat,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    replacesBlock: 1,
    title: 'line 128 B = 4 sector：coalesced η=1 vs 散乱 η=12.5%',
    svg: lineSector,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/03-onchip-storage-registers',
    replacesBlock: 0,
    title: 'register operand 供给：bank 冲突 × operand collector（教学模型）',
    svg: regOperand,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/03-onchip-storage-registers',
    afterHeading: /^## 6\. /,
    title: 'spill 双代价账：带宽 1.29 ms × 延迟 0.262–1.05 ms（MLP 4/1）',
    svg: spillCost,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/04-bandwidth-accounting-roofline',
    replacesBlock: 0,
    title: '三区判定：compute / memory / latency-bound 决策流',
    svg: boundFlow,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/04-bandwidth-accounting-roofline',
    replacesBlock: 1,
    title: '实测 roofline：A/B/C 三点 —— 点到 roof 距离 = 利用率损失',
    svg: rooflineMeasured,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    afterHeading: /^## 4\. /,
    title: 'L2 两分区 + partitioned crossbar：locality 与 camping（30 MB → ≥5 MB 挤出）',
    svg: l2Partitions,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    afterHeading: /^## 5\. /,
    title: 'access policy window：set-aside 零和切分 × hitRatio 期望足迹（25 MB 教学例）',
    svg: persistWindow,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    afterHeading: /^## 6\. /,
    title: '一致性四层：L1 非一致 → L2 一致点 → 跨封装非一致 → Blackwell 封装内例外',
    svg: coherenceLayers,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/02-cache-hierarchy',
    afterHeading: /^## 7\. /,
    title: '两条旁路：常量 broadcast 1 次 vs 分歧 32 次；只读缓存不参与写一致性',
    svg: bypassPaths,
  },
];
