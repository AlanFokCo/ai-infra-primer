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
  body.push(gradDefs(UID, [['die', '#f7edde', '#f0e1c8'], ['base', '#eef1f4', '#e2e7ec'], ['ch', '#e9edf2', '#d9e1ea'], ['fac', '#f4f0e3', '#ece4d0'], ['res', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'HBM3 栈几何 → 3352 GB/s：5 栈 × 16 通道 × 5.238 Gbps × 64 bit ÷ 8 —— 宽总线换带宽', { size: 12, color: 'var(--ink-soft)' }));

  // 侧视：8 层 DRAM die + base logic die + TSV（渐变卡 + 缓动脉冲）
  body.push(gradCard(UID, 'panel', 36, 48, 250, 214, '#cbb98d'));
  body.push(cap(52, 70, '侧视：8 层 DRAM die + 底部 logic die', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let i = 0; i < 8; i++) {
    const y = 80 + i * 16;
    body.push(`<rect x="52" y="${y}" width="150" height="12" rx="4" fill="url(#${UID}-die)" stroke="#cbb98d" stroke-width="0.8"/>`);
    if (i === 0) body.push(cap(58, y + 10, 'DRAM die 7', { mono: true, size: 8 }));
    if (i === 7) body.push(cap(58, y + 10, 'DRAM die 0', { mono: true, size: 8 }));
  }
  body.push(cap(127, 148, '⋮', { size: 11, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="210" y1="80" x2="210" y2="208"/>`);
  body.push(easePulse('M 210 80 V 208', 0.2, 2.0));
  body.push(cap(222, 140, 'TSV', { mono: true, size: 9 }));
  body.push(cap(222, 154, '垂直互连', { size: 8.5 }));
  body.push(gradCard(UID, 'base', 52, 214, 160, 26, '#aebcd2', 6));
  body.push(cap(60, 231, 'base logic die（PHY/测试）', { size: 8.5 }));
  body.push(cap(161, 254, 'microbump → 硅中介层（CoWoS）', { size: 8.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 161 258 V 270"/>`);
  body.push(cap(161, 282, 'GPU die（MC×10，每栈 2 个）', { size: 9, anchor: 'middle' }));

  // 顶视：16 channel × 64 bit → 2 MC（渐变子卡）
  body.push(gradCard(UID, 'panel', 320, 48, 364, 160, '#aebcd2'));
  body.push(cap(336, 70, '顶视（每栈）：1024-bit = 16 channel × 64 bit', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 8; c++) {
      const k = r * 8 + c;
      const x = 336 + c * 44, y = 80 + r * 36;
      body.push(`<rect x="${x}" y="${y}" width="40" height="30" rx="6" fill="url(#${UID}-ch)" stroke="#9fb0c6" stroke-width="0.9"/>`);
      body.push(cap(x + 20, y + 19, `ch${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    }
  }
  body.push(cap(510, 164, 'ch0–7 → MC 0（512-bit）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(510, 180, 'ch8–15 → MC 1（512-bit）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(336, 198, '每 channel 再分 2 个 pseudo-channel（各 32 bit），全栈 32 个', { size: 8.5 }));

  // 带宽四因子乘积链（渐变卡 + 左名右值 + 缓动脉冲）
  const fac = [
    [36, 110, '5 栈', '栈数（披露）'],
    [166, 120, '16 ch/栈', '每栈通道数（Micron 互证）'],
    [306, 140, '5.238 Gbps/pin', '2619 MHz DDR ×2'],
    [466, 110, '64 bit/ch', '每通道位宽'],
  ];
  fac.forEach(([x, w, title, sub]) => {
    body.push(gradCard(UID, 'fac', x, 300, w, 56, '#c6c0af'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="324" text-anchor="middle" font-size="12">${title}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + w / 2}" y="342" text-anchor="middle" font-size="8.5">${sub}</text>`);
  });
  body.push(gradCard(UID, 'res', 596, 300, 88, 56, '#a83228'));
  body.push(cap(640, 326, '3352', { mono: true, size: 15, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(640, 344, 'GB/s（式 2）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  const gaps = [[146, 166], [286, 306], [446, 466], [576, 596]];
  gaps.forEach(([a, b], i) => {
    body.push(edge([a, 328], [b, 328], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(b, 328, 1, 0));
    body.push(cap((a + b) / 2, 318, i === 3 ? '÷8' : '×', { size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  // 底部设计化 callout（取代 monospace dump）
  body.push(cap(52, 380, '总线宽 5×16×64 = 5120-bit —— 与 Table 3「Memory Interface 5120-bit HBM3」逐字一致', { size: 9.5 }));
  body.push(cap(52, 398, '等价每栈写法式 (3)：BW = n_stack·f_pin·1024/8 同值（1024 = n_ch·w_ch，两式不混代）', { size: 9.5 }));
  body.push(`<rect x="36" y="410" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 427, '坑：1024 代入含 n_ch 的式 (1) 把通道数算两遍 ⇒ 高估 16×（53.6 TB/s 荒谬值是自检信号）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 452, 'vendor 互证：6.4 Gbps → 819.2 GB/s/栈（Samsung 逐字）；H200 6 栈 / 6.25 Gbps 反推 → 4.8 TB/s', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 466, body, { label: 'HBM3 栈几何：侧视 8 层 DRAM die 经 TSV 到 base logic die，顶视 16 通道分属两个 MC；带宽等于 5 栈乘 16 通道乘 5.238 Gbps 乘 64 bit 除 8' }).svg();
}

/* ============================================================
 * 2.2 §2（block 0）— 内存层级金字塔：容量-延迟-带宽
 * ============================================================ */
function cacheHierarchy() {
  const UID = 'g2b';
  const body = [];
  const grad = (id, a, b) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`;
  body.push(`<defs>${grad('t0', '#f8ebe6', '#f1d8cf')}${grad('t1', '#f7edde', '#f0e1c8')}${grad('t2', '#f4f0e3', '#ece4d0')}${grad('t3', '#eef1f4', '#e2e7ec')}${grad('t4', '#e9edf2', '#d9e1ea')}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`);

  body.push(cap(36, 28, '内存层级金字塔 —— 越往下容量越大，但取一次数据越慢', { size: 12.5, color: 'var(--ink-soft)' }));

  // 层级卡：宽度∝容量、暖→冷渐变、左名/右延迟双栏扫读
  const tiers = [
    ['t0', 230, 52, '#cf9d92', 'register file', '256 KB/SM', '执行单元内直接读', '4055 GB/s/SM 上界'],
    ['t1', 285, 118, '#cbb98d', 'shared', '228 KB/SM 最大档', '29.0 cycles', '128 B/cycle = 253 GB/s'],
    ['t2', 340, 184, '#c6c0af', 'L1', '256 KB 统一 − shared 占用', '40.7 cycles', '每周期带宽官方未披露'],
    ['t3', 400, 250, '#aebcd2', 'L2', '50 MB（两分区各 25 MB）', '263.0 cycles', '全芯片共享'],
    ['t4', 460, 316, '#9fb0c6', 'HBM3', '80 GB（5 栈 × 16 通道）', '478.8 cycles', '3352 GB/s（每 SM 份额 25.4）'],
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
  body.push(cap(150, 240, 'L1 没找到', { size: 9, anchor: 'end' }));
  body.push(cap(120, 306, 'L2 没找到', { size: 9, anchor: 'end' }));

  // 作用域括弧
  body.push(`<path class="dia-edge" d="M 612 52 h 6 v 186 h -6"/>`);
  body.push(cap(626, 140, '每 SM 私有', { size: 9.5 }));
  body.push(cap(626, 156, '×132 份', { mono: true, size: 9.5 }));
  body.push(`<path class="dia-edge" d="M 612 250 h 6 v 120 h -6"/>`);
  body.push(cap(626, 305, '全芯片共享', { size: 9.5 }));
  body.push(cap(626, 321, '（一份）', { size: 9.5 }));

  // 底部设计化图例：比值条（sig-bar 生长）+ kernel 主线 callout + 归一化注
  body.push(cap(36, 394, '带宽比值（都按每个 SM 算）：4055 : 253 : 25.4 ≈ 160 : 10 : 1；未命中时按 32 B 一个 sector 往下取数', { size: 9.5, color: 'var(--ink-faint)' }));
  const ratio = [['register 160', 200, '#cf9d92'], ['shared 10', 50, '#cbb98d'], ['HBM 1', 16, '#9fb0c6']];
  let rx = 36;
  ratio.forEach(([lab, w, c], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${rx}" y="402" width="${w}" height="16" rx="4" fill="${c}" opacity="0.85"/>`);
    body.push(cap(rx + w / 2, 430, lab, { size: 9, anchor: 'middle', mono: true }));
    rx += w + 24;
  });
  body.push(`<rect x="36" y="438" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 455, 'kernel 优化主线：把工作集往金字塔上层搬 —— tiling 搬进 shared/register（4.3）、persisting 留在 L2（§5）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 476, '换算注意：私有层 ×132 才是全芯片合计（register ≈535 TB/s）；共享层 ÷132 才是每 SM 份额 —— 两种算法混比会差 132×', { size: 9, color: 'var(--ink-faint)' }));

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

  body.push(cap(36, 28, 'AMAT 平均延迟 = 各层延迟（从发射到数据返回）按命中概率加权求和，示例 h₁ = h₂ = 0.5', { size: 12, color: 'var(--ink-soft)' }));

  // 三条贡献行：权重芯片 + 公式 + 比例生长条 + 值
  const rows = [
    ['0.5', 'L1 命中：概率 0.5 × 延迟 40.7', 20.35, 'b0', false],
    ['0.25', 'L2 命中（L1 没找到后）：概率 0.25 × 延迟 263.0', 65.75, 'b1', false],
    ['0.25', '两级都没找到：概率 0.25 × 延迟 478.8（最慢）', 119.7, 'b2', true],
  ];
  rows.forEach(([w, lab, contrib, g, hot], i) => {
    const y = 64 + i * 52;
    body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="${y}" width="64" height="30" rx="8" fill="url(#${UID}-w)" stroke="#cbb98d" stroke-width="1"/></g>`);
    body.push(cap(68, y + 19, `权重 ${w}`, { mono: true, size: 10, anchor: 'middle' }));
    body.push(cap(116, y + 12, lab, { size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="116" y="${y + 18}" width="${contrib * 2.2}" height="16" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(116 + contrib * 2.2 + 8, y + 30, `= ${contrib}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(`<rect x="36" y="224" width="648" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 241, '平均延迟 = 20.35 + 65.75 + 119.7 = 205.8 cycles ≈ 112.5 ns（按 1.83 GHz 换算）；三个权重加起来正好是 1', { mono: true, size: 10.5, weight: '650' }));

  body.push(cap(36, 274, 'h₁ 提高（h₂ 固定 0.5）：更多访问在快层拿到，平均延迟随之下降', { size: 10 }));
  [['h₁ = 0.5', 205.8, false], ['h₁ = 0.8', 106.7, false], ['h₁ = 0.9', 73.7, true]].forEach(([lab, v, hot], i) => {
    const y = 288 + i * 24;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.4 + i * 0.15).toFixed(2)}" x="160" y="${y}" width="${v * 1.6}" height="14" rx="3" fill="${hot ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(160 + v * 1.6 + 8, y + 11, `${v} cycles`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 372, '平均延迟不会快过 L1、不会慢过 HBM；命中率越高延迟越低（命题 1）。h₁ 从 0.5 提到 0.9，延迟降 64% —— 这是 tiling 的收益', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 390, '带宽侧：h₁ = 0.8、h₂ = 0.5 时只有 10% 的请求落到 HBM，HBM 带宽占用降到 1/10', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 402, body, { label: 'AMAT 凸组合：权重芯片 0.5/0.25/0.25 乘各层延迟 40.7/263/478.8 得 20.35/65.75/119.7，合计 205.8 cycles；h1 灵敏度条单调下降至 73.7' }).svg();
}

/* ============================================================
 * 2.2 §3（block 1）— line/sector 粒度与 coalesced/散乱流量核算
 * ============================================================ */
function lineSector() {
  const UID = 'g2d';
  const body = [];
  const grad = (id, a, b) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`;
  body.push(`<defs>${grad('line', '#f4f0e3', '#ece4d0')}${grad('sec', '#f7edde', '#f0e1c8')}${grad('ok', '#ecf2ec', '#dfe9df')}${grad('bad', '#f8ebe6', '#f1d8cf')}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`);

  body.push(cap(36, 28, '一条 cache line 128 B，分成 4 个 32 B 的 sector：line 负责定位，sector 负责搬运；流量只按实际触及的 sector 数算', { size: 12, color: 'var(--ink-soft)' }));

  // 一条 cache line 容器 + 4 个 sector 子卡（容器=tag，子卡=搬运粒度）
  body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="52" width="648" height="76" rx="10" fill="url(#${UID}-line)" stroke="#c6c0af" stroke-width="1.1"/></g>`);
  body.push(cap(52, 66, 'cache line 128 B：按整条查「数据在哪」', { size: 9.5, color: 'var(--ink-faint)' }));
  const ranges = ['[0,32) B', '[32,64) B', '[64,96) B', '[96,128) B'];
  for (let c = 0; c < 4; c++) {
    const x = 52 + c * 158;
    body.push(`<rect x="${x}" y="72" width="150" height="46" rx="8" fill="url(#${UID}-sec)" stroke="#cbb98d" stroke-width="1"/>`);
    body.push(cap(x + 75, 91, `sector ${c}`, { mono: true, size: 10.5, anchor: 'middle' }));
    body.push(cap(x + 75, 107, ranges[c], { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  body.push(cap(36, 146, '未命中时按需取数：一条 warp load 只碰到 1 个 sector，就只搬 32 B，不搬整条 128 B', { size: 9.5 }));

  // coalesced vs 全散乱 对比面板
  body.push(`<g filter="url(#${UID}-sh)"><rect x="36" y="164" width="316" height="110" rx="10" fill="url(#${UID}-ok)" stroke="#a9bfa9" stroke-width="1.1"/></g>`);
  body.push(cap(52, 186, 'coalesced（地址连续）', { size: 11, weight: '650' }));
  body.push(cap(336, 186, '全部有用 η = 1', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(52, 204, '搬 128 B，全部 128 B 有用', { mono: true, size: 9 }));
  body.push(`<rect x="52" y="214" width="284" height="14" rx="3" fill="var(--ink)"/>`);
  for (let i = 0; i < 32; i++) body.push(`<line x1="${55 + i * 8.8}" y1="216" x2="${55 + i * 8.8}" y2="226" stroke="var(--paper-raised)" stroke-width="1"/>`);
  body.push(cap(52, 246, '32 个线程各读 4 B，地址连成一片 → 正好覆盖 4 个 sector', { size: 9 }));
  body.push(cap(52, 262, '搬 128 B 全部有用（η = 1）', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<g filter="url(#${UID}-sh)"><rect x="368" y="164" width="316" height="110" rx="10" fill="url(#${UID}-bad)" stroke="#cf9d92" stroke-width="1.1"/></g>`);
  body.push(cap(384, 186, '地址全散乱', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 186, '只有 12.5% 有用', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 204, '搬 1024 B，只有 128 B 有用', { mono: true, size: 9 }));
  for (let i = 0; i < 8; i++) {
    const x = 384 + i * 34;
    body.push(`<rect x="${x}" y="214" width="26" height="14" rx="3" fill="#c9c4b8"/>`);
    body.push(`<rect x="${x + 10}" y="217" width="5" height="8" rx="1" fill="var(--seal)"/>`);
  }
  body.push(cap(660, 224, '⋯', { size: 11 }));
  body.push(cap(384, 246, '每个线程隔 128 B 读一个数 → 碰到 32 个 sector', { size: 9 }));
  body.push(cap(384, 262, '搬 1024 B 只有 128 B 有用（12.5%）', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  // 有效带宽对比（生长条）
  body.push(cap(36, 300, '有效带宽 = 标称带宽 × 有用字节占比（式 3）：', { size: 10 }));
  body.push(cap(140, 321, '标称 3352', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="150" y="310" width="402" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(140, 345, '散乱 419', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="334" width="50.3" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(210, 345, '= 3352 ÷ 8：标称没变，真正有用的带宽只剩 1/8', { size: 9.5 }));

  body.push(`<rect x="36" y="362" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 379, '注意：按整条 line 或地址跨度算流量，会把散乱访存高估 4 倍——只碰到 1 个 sector 的 line 不会整条搬', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 404, 'HBM 按 sector 排队服务（每次 32 B），不按整条 line、也不按单个字节——这就是 1.4 式 (2) 服务率除以 32 B 的原因', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 416, body, { label: 'cache line 128 B 容器含 4 个 32 B sector 子卡；coalesced 面板覆盖 4 sector 全有用 η=1，散乱面板触及 32 sector 仅八分之一有用 η=12.5%；有效带宽 3352 对 419 GB/s' }).svg();
}

/* ============================================================
 * 2.3 §2（block 0）— register bank/operand collector 教学模型
 * ============================================================ */
function regOperand() {
  const UID = 'g2e';
  const body = [];
  body.push(gradDefs(UID, [['bank', '#f4f0e3', '#ece4d0'], ['okg', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['col', '#eef1f4', '#e2e7ec'], ['exec', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'register operand 供给（教学模型：假设 4 bank，官方 bank 数未披露）—— operand collector 把收集与发射解耦', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 648, 104, '#cbb98d'));
  body.push(cap(52, 70, 'register file 分区（每 processing block 64 KB）', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let c = 0; c < 4; c++) {
    const x = 52 + c * 160;
    body.push(gradCard(UID, 'bank', x, 80, 150, 56, '#c6c0af', 8));
    body.push(cap(x + 75, 102, `bank ${c}`, { mono: true, size: 10.5, anchor: 'middle' }));
    body.push(cap(x + 75, 122, `r${c},r${c + 4},r${c + 8},…`, { mono: true, size: 9, anchor: 'middle' }));
  }

  // 两个教学实例（无冲突绿 / 冲突朱砂）
  body.push(cap(52, 186, 'FMA 读 r1, r2, r3：', { mono: true, size: 10 }));
  [1, 2, 3].forEach((b, i) => {
    const x = 250 + i * 80;
    body.push(gradCard(UID, 'okg', x, 170, 70, 26, '#a9bfa9', 8));
    body.push(cap(x + 35, 187, `bank ${b}`, { mono: true, size: 10, anchor: 'middle' }));
  });
  body.push(cap(500, 186, '各一个 → 无冲突，operand 一拍取齐', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 226, '改读 r4, r8, r12：', { mono: true, size: 10 }));
  [0, 1, 2].forEach((i) => {
    const x = 250 + i * 80;
    body.push(gradCard(UID, 'bad', x, 210, 70, 26, '#cf9d92', 8));
    body.push(cap(x + 35, 227, 'bank 0', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(500, 226, '全在 bank 0 → 3 路冲突，读出要 3 拍', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'col', 250, 252, 300, 48, '#aebcd2'));
  body.push(`<text class="dia-title" x="400" y="272" text-anchor="middle" font-size="12">operand collector（缓冲）</text>`);
  body.push(`<text class="dia-sub" x="400" y="290" text-anchor="middle" font-size="9">跨周期收集齐 3 源 operand</text>`);
  [0, 1, 2].forEach((i) => {
    body.push(edge([285 + i * 80, 236], [400, 252], { pulse: true, dur: 1.2, delay: 0.3 + i * 0.3, uid: UID, eid: `c${i}` }));
  });
  body.push(arrowHead(400, 252, 0, 1));
  body.push(cap(52, 272, '收集未完成 → 该指令等待；', { size: 9.5 }));
  body.push(cap(52, 288, '调度器先发别的就绪指令', { size: 9.5 }));

  body.push(gradCard(UID, 'col', 250, 320, 140, 36, '#aebcd2', 8));
  body.push(`<text class="dia-title dia-mono" x="320" y="336" text-anchor="middle" font-size="11">dispatch</text>`);
  body.push(`<text class="dia-sub dia-mono" x="320" y="350" text-anchor="middle" font-size="8">operand 齐</text>`);
  body.push(gradCard(UID, 'exec', 430, 320, 150, 36, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="505" y="342" text-anchor="middle" font-size="11.5">执行管线</text>`);
  body.push(edge([400, 300], [320, 320], { pulse: true, dur: 1.1, delay: 1.6, uid: UID, eid: 'd' }));
  body.push(arrowHead(320, 320, 0, 1));
  body.push(edge([390, 338], [430, 338], { pulse: true, dur: 1.1, delay: 2.0, uid: UID, eid: 'x' }));
  body.push(arrowHead(430, 338, 1, 0));

  body.push(cap(52, 376, '2048 B/cycle 是 4 条 FMA 满发射的 operand 需求上界（无冲突假设，1.2 式 2）；bank 冲突把有效供给压到其下', { size: 10 }));
  body.push(cap(52, 394, '已披露的减压路径：wgmma 的 B 操作数从 shared 经描述符直喂 Tensor Core、跳过 register 中转（1.3 §4）', { size: 10 }));

  return scene(720, 410, body, { label: 'register operand 供给教学模型：四个 bank 分区，读 r1 r2 r3 无冲突一拍取齐，读 r4 r8 r12 同 bank 三路冲突三拍；operand collector 缓冲收集后 dispatch' }).svg();
}

/* ============================================================
 * 2.3 §6（afterHeading）— register spill 带宽-延迟双代价核算
 * ============================================================ */
function spillCost() {
  const UID = 'g2f';
  const body = [];
  body.push(gradDefs(UID, [['reg', '#f7edde', '#f0e1c8'], ['loc', '#eef1f4', '#e2e7ec'], ['hbm', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, 'register spill 双代价：带宽侧 × 延迟侧（32 warps × 1000 迭代 × 每线程每迭代 spill 4 reg）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'reg', 36, 56, 150, 48, '#cbb98d'));
  body.push(`<text class="dia-title" x="111" y="76" text-anchor="middle" font-size="12">register</text>`);
  body.push(`<text class="dia-sub dia-mono" x="111" y="94" text-anchor="middle" font-size="8.5">片上 · 4055 GB/s/SM</text>`);
  body.push(gradCard(UID, 'loc', 250, 56, 180, 48, '#aebcd2'));
  body.push(`<text class="dia-title" x="340" y="76" text-anchor="middle" font-size="12">local memory</text>`);
  body.push(`<text class="dia-sub" x="340" y="94" text-anchor="middle" font-size="8.5">逻辑线程私有 · 物理在 HBM</text>`);
  body.push(gradCard(UID, 'hbm', 494, 56, 190, 48, '#9fb0c6'));
  body.push(`<text class="dia-title" x="589" y="76" text-anchor="middle" font-size="12">HBM backing</text>`);
  body.push(`<text class="dia-sub" x="589" y="94" text-anchor="middle" font-size="8.5">与 global 同延迟带宽</text>`);
  body.push(edge([186, 80], [250, 80], { pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(250, 80, 1, 0));
  body.push(cap(218, 48, 'st.local', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge([430, 80], [494, 80], { pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'h' }));
  body.push(arrowHead(494, 80, 1, 0));
  const back = 'M 589 104 V 122 H 340 V 104';
  body.push(`<path class="dia-edge dash" d="${back}"/>`);
  body.push(easePulse(back, 0.9, 2.0));
  body.push(arrowHead(340, 104, 0, -1));
  body.push(cap(465, 136, 'ld.local（读回）—— 本来零 HBM 流量的 register 数据，每次用都走一遍 L1/L2/HBM', { size: 9, anchor: 'middle' }));

  body.push(cap(52, 162, '流量：32 线程 × 4 reg × 4 B × 读写 2 = 1024 B/warp/迭代 → ×32 warp ×1000 迭代 = 32.768 MB', { mono: true, size: 10 }));
  body.push(cap(52, 180, 'spill 访存是 coalesced 的：连续 32-bit 字由连续 thread ID 访问，同相对地址完全合并（代价在流量本身）', { size: 9.5 }));

  body.push(cap(52, 208, '带宽侧 t_BW = M_spill ÷ 份额（式 2）：', { size: 10 }));
  body.push(cap(240, 227, '32.768 MB ÷ 25.4 GB/s', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="250" y="216" width="${1.29 * 220}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(250 + 1.29 * 220 + 8, 228, '≈ 1.29 ms', { mono: true, size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 254, '延迟侧 t_lat = ⌈n_spill/MLP⌉ · t_HBM（式 1，全 miss 最坏）：', { size: 10 }));
  body.push(cap(240, 273, 'MLP 4：⌈4/4⌉ = 1 批', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="250" y="262" width="${0.262 * 220}" height="16" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(250 + 0.262 * 220 + 8, 274, '≈ 0.262 ms', { mono: true, size: 10 }));
  body.push(cap(240, 297, 'MLP 1：⌈4/1⌉ = 4 批', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="250" y="286" width="${1.05 * 220}" height="16" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(250 + 1.05 * 220 + 8, 298, '≈ 1.05 ms', { mono: true, size: 10 }));

  body.push(cap(52, 326, '两侧独立、实际耗时取其大者 —— MLP 1→4 延迟暴露降 4 倍（1.4 ILP 计算在 spill 侧的直接应用）', { size: 10 }));
  body.push(cap(52, 344, '带宽侧从 register 4055 GB/s/SM 掉到 HBM 份额 25.4 GB/s/SM，约 160 倍落差（1.2 §3 比值）', { size: 10 }));
  body.push(`<rect x="36" y="354" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 371, '坑：压 R_th 提 occupancy 压到触发 spill 得不偿失 —— 检测看 PTX .local 与 Nsight local 流量，显著上升即回退', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 394, '每线程 local 上限 512 KB；L2 缓存 register spill、工作集小常命中 L1（40.7 cycles），实际暴露低于式 (1)', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 408, body, { label: 'spill 双代价：register 值经 st.local 落到 HBM backing 再 ld.local 读回；32.768 MB 流量带宽侧 1.29 ms，延迟侧随 MLP 为 0.262 或 1.05 ms' }).svg();
}

/* ============================================================
 * 2.4 §5（block 0）— 三区判定流程：compute / memory / latency
 * ============================================================ */
function boundFlow() {
  const UID = 'g2g';
  const body = [];
  body.push(gradDefs(UID, [['inp', '#f7edde', '#f0e1c8'], ['dec', '#eef1f4', '#e2e7ec'], ['cb', '#ecf2ec', '#dfe9df'], ['mb', '#f7edde', '#f0e1c8'], ['lb', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '三区判定：compute / memory / latency-bound —— latency-bound 不是第三条 roof，是 roof 之下的区域', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize, mono, tcolor) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke));
    body.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + (sub ? h / 2 - 4 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}"${tcolor ? ` fill="${tcolor}"` : ''}>${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('inp', 36, 56, 220, 52, '#cbb98d', '实测 (I_ach, F_ach)', '+ occupancy / 在飞并发 C', 12, true);
  card('dec', 36, 140, 220, 48, '#aebcd2', 'I_ach ≥ R（≈295）？', 'ridge 左右', 12, true);
  card('dec', 36, 220, 220, 48, '#aebcd2', 'C ≥ L_req（≈208 sectors）？', '并发够不够', 11, true);
  body.push(edge([146, 108], [146, 140], { pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'i' }));
  body.push(arrowHead(146, 140, 0, 1));
  body.push(edge([146, 188], [146, 220], { pulse: true, dur: 1.1, delay: 0.5, uid: UID, eid: 'n' }));
  body.push(arrowHead(146, 220, 0, 1));
  body.push(cap(156, 208, '否', { size: 9.5 }));

  card('cb', 360, 56, 324, 52, '#a9bfa9', 'compute-bound 区', '看 u_F：指令 mix / MMA 利用率（5.2 / 6.1）', 12.5, false);
  card('mb', 360, 140, 324, 52, '#cbb98d', 'memory-bound 区', '看 u_B：coalescing / 流量 / 融合（4.1 / 4.3 / 5.4）', 12.5, false);
  card('lb', 360, 220, 324, 52, '#cf9d92', 'latency-bound 区', '提 occupancy / ILP（3.4 / 1.4）或 tiling 降延迟（4.3）', 12.5, false, 'var(--seal-deep)');
  body.push(edge([256, 164], [360, 82], { pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'y1' }));
  body.push(arrowHead(360, 82, 1, 0));
  body.push(cap(300, 112, '是', { size: 9.5, anchor: 'middle' }));
  body.push(edge([256, 244], [360, 166], { pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'y2' }));
  body.push(arrowHead(360, 166, 1, 0));
  body.push(cap(300, 192, '是', { size: 9.5, anchor: 'middle' }));
  const no2 = 'M 146 268 V 292 H 522 V 272';
  body.push(`<path class="dia-edge strong" d="${no2}"/>`);
  body.push(easePulse(no2, 1.3, 1.8));
  body.push(arrowHead(522, 272, 0, -1));
  body.push(cap(156, 286, '否', { size: 9.5 }));

  body.push(`<rect x="36" y="310" width="648" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 327, '式 (7)：F_ach = I·BW·min(1, C/L_req) —— C < L_req 点落斜线下方；C ≥ L_req 被斜线封顶', { mono: true, size: 10, weight: '650' }));
  body.push(cap(52, 352, 'Nsight 签名：long_scoreboard 主导且 not_selected ≈ 0，与 C < L_req 是同一件事的两个投影（1.4 §7）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 366, body, { label: '三区判定流程：实测点先判强度对 ridge，再判在飞并发对所需并发，分别落 compute-bound、memory-bound、latency-bound 三区' }).svg();
}

/* ============================================================
 * 2.4 §7（block 1）— 实测 roofline：A/B/C 三点与利用率损失
 * ============================================================ */
function rooflineMeasured() {
  const UID = 'g2h';
  const body = [];
  body.push(`<defs><linearGradient id="${UID}-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e9edf2"/><stop offset="1" stop-color="#f7edde"/></linearGradient><filter id="${UID}-sh" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="1" stdDeviation="1.6" flood-color="#181b20" flood-opacity="0.18"/></filter></defs>`);

  body.push(cap(36, 28, '实测 roofline（log-log · 示意非按数值比例）：点到 roof 的垂直距离 = 利用率损失（三点教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  // roof 之下区域淡渐变填充（视觉层级：roof 主链路最重）
  body.push(`<path d="M 100 330 L 430 90 L 680 90 L 680 330 Z" fill="url(#${UID}-area)" opacity="0.5"/>`);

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
  body.push(cap(560, 70, 'compute-bound 区', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(150, 150, '斜率 = BW = 3.35 TB/s', { mono: true, size: 9.5 }));
  body.push(cap(150, 166, 'memory-bound 斜线区', { size: 9.5 }));
  body.push(cap(440, 300, 'latency-bound = roof 之下的区域（非第三条 roof）', { size: 9.5, color: 'var(--seal-deep)' }));

  // A：compute-bound，loss 29.3%
  body.push(`<line class="dia-edge dash" x1="540" y1="150" x2="540" y2="90"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="540" cy="150" r="5" fill="var(--seal)"/></g>`);
  body.push(cap(548, 124, 'loss 29.3%', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(548, 166, 'A (I=400, F=700)', { mono: true, size: 9 }));
  body.push(cap(548, 180, 'u_F = 70.7%', { mono: true, size: 9 }));

  // B / C：同强度 I=2.5，memory-bound 贴斜线 vs latency-bound 斜线下方
  body.push(`<line class="dia-edge dash" x1="170" y1="279" x2="170" y2="310"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="170" cy="288" r="5" fill="var(--seal)"/></g>`);
  body.push(`<circle cx="170" cy="310" r="5" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(easePulse('M 170 310 V 288', 1.0, 1.6));
  body.push(cap(182, 284, 'B (I=2.5, F=7.125)', { mono: true, size: 9 }));
  body.push(cap(182, 298, 'u_B = 85.1%（memory-bound）', { mono: true, size: 9 }));
  body.push(cap(182, 316, 'C (I=2.5, F=4.19)', { mono: true, size: 9 }));
  body.push(cap(182, 328, 'u = 50%（latency-bound）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(`<rect x="36" y="372" width="648" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 389, '三点读法（式 11）：A loss 29.3% 在算力侧（指令 mix/MMA 间隙）；B loss 14.9% 在带宽侧（coalescing/调度间隙）；C loss 50% 在并发侧', { size: 10, weight: '650' }));
  body.push(cap(52, 412, '层级 roofline：同一 kernel 对 L1/L2/DRAM 各一条斜线；tiling 提复用把点移向更高 ceiling、算法强度不变（Nsight §2.9）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 424, body, { label: '实测 roofline 示意：A 点 compute-bound 距平台 loss 29.3%，B 点贴 memory 斜线 u_B 85.1%，C 点同强度并发减半落斜线下方 u 50%，提并发把 C 拉回 B' }).svg();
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

  body.push(cap(36, 28, 'L2 50 MB 分两个 25 MB 分区：各服务直连的 SM，路短访问快；数据集中到一个分区时可用容量减半', { size: 12, color: 'var(--ink-soft)' }));

  // GPC 组（直连关系）→ 本地分区短路径
  const gpc0 = node({ id: 'gpc0', x: 111, y: 52, w: 140, h: 40, role: 'proj', title: 'GPC 0 · SM 组', sub: '直连分区 0', titleSize: 11, subSize: 8.5 });
  const gpc1 = node({ id: 'gpc1', x: 469, y: 52, w: 140, h: 40, role: 'proj', title: 'GPC 1 · SM 组', sub: '直连分区 1', titleSize: 11, subSize: 8.5 });
  nodes.push(gpc0, gpc1); body.push(gpc0.svg, gpc1.svg);

  // 两分区面板：左名/容量、右服务规则 双栏扫读
  [[36, 'p0', 'L2 分区 0', '25 MB', '只服务离它近的 SM', '连线短、访问快'],
   [394, 'p1', 'L2 分区 1', '25 MB', '只服务离它近的 SM', '连线短、访问快']].forEach(([x, g, name, capc, r1, r2]) => {
    body.push(gradCard(UID, g, x, 106, 290, 92, '#aebcd2'));
    body.push(`<text class="dia-title" x="${x + 16}" y="128" font-size="13.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="146" font-size="10">${capc}</text>`);
    body.push(`<text class="dia-mono" x="${x + 274}" y="128" text-anchor="end" font-size="10.5" fill="var(--ink-soft)">${r1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 274}" y="146" text-anchor="end" font-size="9.5">${r2}</text>`);
    body.push(cap(x + 16, 182, '访问本地分区：走短线，延迟低', { size: 9, color: 'var(--ink-faint)' }));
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
  body.push(cap(356, 64, '跨分区：绕远路，延迟更高', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 分区间双向 crossbar（whitepaper Fig 6 双向箭头）
  body.push(`<line class="dia-edge strong" x1="330" y1="152" x2="390" y2="152"/>`);
  body.push(arrowHead(328, 152, -1, 0));
  body.push(arrowHead(392, 152, 1, 0));
  body.push(cap(360, 214, '两个分区之间的连线就是 partitioned crossbar（whitepaper Fig 6 的双向箭头）：本地路短，跨分区路长', { size: 9.5, anchor: 'middle' }));

  // partition camping：30 MB 工作集集中映射单分区 → ≥5 MB 挤出 HBM
  body.push(cap(36, 240, '数据挤在一个分区（partition camping）：工作集 30 MB，总容量 50 MB 本来装得下；但地址都映射到一个 25 MB 分区', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(`<rect class="dia-zone dia-zone-seal" x="36" y="254" width="200" height="32" rx="6"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="38" y="256" width="196" height="28" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(cap(136, 274, '25 MB 装进分区', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0.25" x="239" y="254" width="40" height="32" rx="6" fill="url(#${UID}-seal)"/>`);
  body.push(cap(259, 274, '≥5 MB', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  const hbm = node({ id: 'hbm', x: 340, y: 248, w: 200, h: 44, role: 'data', title: 'HBM', sub: '挤出后命中率降、延迟升（式 1）', titleSize: 12, subSize: 8.5 });
  nodes.push(hbm); body.push(hbm.svg);
  body.push(edge([279, 270], hbm, { nodes, portTo: hbm.left, pulse: true, dur: 1.4, delay: 0.6, uid: UID, eid: 'x' }));
  body.push(arrowHead(340, 270, 1, 0));
  body.push(cap(36, 306, '地址到分区的映射规则未公开：最坏情况按 2.1 的简化模型算；这就是 2.1 §5 的 camping 在 L2 层的表现', { size: 9, color: 'var(--ink-faint)' }));

  // 世代增量：GB200 126 MB = 2.52×
  body.push(cap(36, 330, '新一代 GB200：L2 126 MB，装得下更大工作集，L2 命中率更高、平均延迟更低', { size: 10 }));
  body.push(cap(150, 351, 'H100', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="160" y="340" width="100" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(268, 351, '50 MB', { mono: true, size: 9 }));
  body.push(cap(150, 373, 'GB200', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.55" x="160" y="362" width="252" height="14" rx="3" fill="#9fb0c6"/>`);
  body.push(cap(420, 373, '126 MB = 2.52×', { mono: true, size: 9.5, weight: '650', color: 'var(--ink-soft)' }));

  body.push(`<rect x="36" y="388" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 405, '跨分区到底慢多少：官方和微基准都没给出精确值（Table IV 的 263 cycles 是 L2 命中整体实测，没区分分区）——本书不猜测', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 430, 'Blackwell 一个封装里的两个 die，L2 一致性靠 NV-HBI 维持（§6）', { size: 9, color: 'var(--ink-faint)' }));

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

  body.push(cap(36, 28, 'access policy window：L2 划出专用区留热数据；window × hitRatio 算出的常驻量要装进专用区', { size: 12, color: 'var(--ink-soft)' }));

  // L2 50 MB 零和切分（教学例 25/25）
  body.push(gradCard(UID, 'sa', 36, 52, 322, 56, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="74" font-size="13.5">set-aside</text>`);
  body.push(`<text class="dia-sub dia-mono" x="52" y="92" font-size="9.5">25 MB（教学例：50 MB 的一半）</text>`);
  body.push(`<text class="dia-mono" x="342" y="74" text-anchor="end" font-size="11" fill="var(--ink-soft)">persisting</text>`);
  body.push(`<text class="dia-sub" x="342" y="92" text-anchor="end" font-size="9.5">热数据专用，不被流式挤走</text>`);
  body.push(gradCard(UID, 'nm', 362, 52, 322, 56, '#aebcd2'));
  body.push(`<text class="dia-title" x="378" y="74" font-size="13.5">normal</text>`);
  body.push(`<text class="dia-sub dia-mono" x="378" y="92" font-size="9.5">25 MB 剩余部分</text>`);
  body.push(`<text class="dia-mono" x="668" y="74" text-anchor="end" font-size="11" fill="var(--ink-soft)">streaming</text>`);
  body.push(`<text class="dia-sub" x="668" y="92" text-anchor="end" font-size="9.5">其余数据照常进出</text>`);
  body.push(cap(36, 124, '零和切分：专用区越大，普通区越小（同 shared/L1 carveout，1.2 §4）；上限以设备属性查询为准，本书不写死具体值', { size: 9.5, color: 'var(--ink-faint)' }));

  // 机制三参数链：window × hitRatio → 期望足迹
  const win = node({ id: 'win', x: 36, y: 150, w: 200, h: 52, role: 'cache', title: 'window', sub: 'base_ptr + num_bytes', mono: true, titleSize: 12, subSize: 9 });
  const hr = node({ id: 'hr', x: 280, y: 150, w: 150, h: 52, role: 'op', title: '× hitRatio', sub: '按概率挑一部分标成常驻', mono: true, titleSize: 12, subSize: 8.5 });
  const fp = node({ id: 'fp', x: 474, y: 150, w: 210, h: 52, role: 'norm', title: '预计常驻数据量', sub: 'num_bytes × hitRatio', mono: true, titleSize: 12, subSize: 9 });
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
  body.push(cap(122, 274, '常驻 10 MB', { mono: true, size: 9 }));
  body.push(cap(210, 274, '专用区 25 MB', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 296, 'hitRatio 提到 1.0：常驻 20 MB，仍装得下', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'warm', 368, 230, 316, 84, '#cbb98d'));
  body.push(cap(384, 252, 'window 40 MB', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(668, 252, 'hitRatio ≤ 0.625', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="384" y="262" width="150" height="16" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="386" y="264" width="146" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(459, 274, '40 × 0.625 = 25 MB', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(542, 274, '专用区 25 MB', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 296, 'hitRatio 至多 25/40 = 0.625，常驻量才不超专用区', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 332, 'hitRatio 低于 1，是让预计常驻量装进专用区，避免「都想留、谁都留不住」；它是被标常驻的概率，不是数据一定留下的比例', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<rect x="36" y="350" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 367, '注意：标成常驻只是「优先别挤走」的提示，不是保证——硬件不承诺 window 里的数据永远不被挤走', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, '哪些数据值得标常驻（KV cache 热页、embedding 表）由 serving/kernel 侧决定，见 inference 维度与 4.x', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'L2 50 MB 零和切分为 set-aside 25 MB persisting 与 normal 25 MB streaming；window base_ptr 加 num_bytes 乘 hitRatio 得期望足迹；20 MB 乘 0.5 得 10 MB 装进 25 MB，40 MB 时 hitRatio 至多 0.625；persistence 是驱逐优先级 hint 非驻留保证' }).svg();
}

/* ============================================================
 * 2.2 §6（afterHeading）— 一致性四层 + 自旋读 flag 坑
 * ============================================================ */
function coherenceLayers() {
  const UID = 'g2k';
  const body = [];
  body.push(gradDefs(UID, [['l1', '#f8ebe6', '#f1d8cf'], ['l2', '#eef1f4', '#e2e7ec'], ['xg', '#e9edf2', '#d9e1ea'], ['bw', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '一致性四层：L1 各自私有 → L2 全芯片统一 → 跨 GPU 不保证 → Blackwell 封装内例外', { size: 12, color: 'var(--ink-soft)' }));

  // 四层卡：左层名/行为、右一致性判定 双栏
  const layers = [
    ['l1', 52, '#cf9d92', 'L1 · 每 SM 私有', '132 份，互相之间没有硬件同步协议', '非一致', true, '别的 SM 写了新值，这边的旧值不会自动作废'],
    ['l2', 124, '#aebcd2', 'L2 · 全芯片一致点', '所有 SM 的 global 访问都到这里（两分区合成一个地址空间）', '一致', false, 'SM 之间要看新值，到这一层才作数'],
    ['xg', 196, '#9fb0c6', '跨 GPU · 独立封装之间', 'P2P 读写（NVLink load/store 或 copy）不会自动作废对方的缓存', '非一致', true, '什么时候能看到新值，由程序员/框架自己管'],
    ['bw', 268, '#a9bfa9', 'Blackwell 双 die · 封装内例外', '两 die 经 NV-HBI 10 TB/s 互连', '封装内一致', false, '官方 brief：one fully coherent chip'],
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

  body.push(cap(36, 344, '原因：如果 L1 也要跨 SM 保持一致，每次写都得通知其余 131 个 SM 作废旧副本，SM 越多通知流量越大；', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 360, '把统一汇合点放在 L2，L1 就能保持私有、快（40.7 cycles），SM 之间的可见性只在 L2 这一层解决', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="372" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 388, '坑：SM 0 写了 flag，SM 1 反复读却总命中自己 L1 里的旧值，又没用 fence/atomic → 可能永远读不到新值', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 404, '用 volatile/atomic 访问可绕过 L1 旧值；语义见 3.2', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 428, 'NV-HBI 是封装内两个 die 之间的互连，别和 NVLink-C2C（Grace↔Blackwell 的 CPU-GPU 互连）混淆；CPU-GPU 一致性见 7.1', { size: 9, color: 'var(--ink-faint)' }));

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

  body.push(cap(36, 28, 'L1/L2 主路径之外的两条旁路：常量缓存（同址一次广播）与只读缓存——各管一类特殊访问，结构也不同', { size: 12, color: 'var(--ink-soft)' }));

  // 三泳道：主路径 / 常量 / 只读
  const lanes = [
    ['g', 52, 'global 访存', 'L1/L2 主路径', 'L1 → L2', '每 SM 私有 L1 + 全芯片 L2'],
    ['c', 116, 'constant memory', '64 KB', '每 SM 常量缓存', '全 warp 同址时一次广播'],
    ['t', 180, '只读数据', 'const __restrict__', '每 SM 只读缓存', '4 Tex · 2D 邻近优化 + 硬件插值'],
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
  body.push(cap(490, 136, '全 warp 读同一地址：一次广播搞定', { size: 8.5 }));
  body.push(cap(490, 152, '地址各不同：逐个串行读，最坏 32 次', { size: 8.5 }));
  body.push(cap(490, 200, 'ld.global.nc / __ldg', { mono: true, size: 8.5 }));
  body.push(cap(490, 216, '不参与写一致性，只读数据可安全走', { size: 9 }));

  // broadcast vs 分歧 对比面板（1 次 vs 32 次 = 32×，8 px/次）
  body.push(gradCard(UID, 'ok', 36, 244, 316, 96, '#a9bfa9'));
  body.push(cap(52, 266, '32 线程读同一地址（uniform）', { size: 10.5, weight: '650' }));
  body.push(cap(336, 266, '1 次', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="52" y="278" width="8" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(68, 289, '一次访问，广播给全 warp', { size: 9 }));
  body.push(cap(52, 318, '适合全 warp 共享只读：kernel 参数、超参表', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 244, 316, 96, '#cf9d92'));
  body.push(cap(384, 266, '地址分歧：32 个线程各读各的', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 266, '串行 32 次', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="384" y="278" width="256" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(648, 289, '32×', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 318, '比同址广播慢 32 倍——常量路径只适合全 warp 共享的数据', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="356" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 373, '只读路径不参与写一致性：纯读可安全走；一旦有写，程序员必须保证读写不重叠（语义见 3.2）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 396, '编译器把标注只读的数据（const __restrict__）自动走这条路；AI kernel 很少用纹理采样，纹理缓存主要为 2D 邻近访问优化、带硬件插值', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: 'global 访存主路径 L1 到 L2 之外两条旁路：constant memory 64 KB 经每 SM 常量缓存，uniform 同址一次广播对分歧串行 32 次差 32 倍；只读数据经每 SM 只读缓存 4 Tex，ld.global.nc 与 __ldg 路由，不参与写一致性' }).svg();
}

/* ============================================================
 * 2.1 §4（afterHeading）— ECC：SECDED 存储开销 + Sideband vs Inline 总线
 * ============================================================ */
function eccSideband() {
  const UID = 'g2m';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['data', '#a9bfa9', '#8fae8f'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'ECC 校验位：存储开销固有 12.5%，但 Sideband 放置让数据总线不搬校验位 —— 3352 GB/s 不打折', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 60, 'SECDED 教学实例 d=64：最少 7 位校验 + 1 位总偶 = 8 位 → 存储开销 8/64 = 12.5%', { size: 10 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="70" width="256" height="16" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="295" y="70" width="32" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(164, 82, '64 数据 bit', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(311, 82, '8', { mono: true, size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(340, 82, '校验 bit（多存 12.5%）', { size: 9, color: 'var(--seal-deep)' }));

  // Sideband vs Inline 两面板
  body.push(gradCard(UID, 'ok', 36, 104, 316, 128, '#a9bfa9'));
  body.push(cap(52, 126, 'Sideband（H100 采用）', { size: 11, weight: '650' }));
  body.push(cap(336, 126, '100%', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(`<rect x="52" y="138" width="284" height="16" rx="3" fill="url(#${UID}-data)"/>`);
  body.push(cap(194, 150, '数据总线 64 bit 全搬数据', { size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(`<rect x="52" y="162" width="90" height="14" rx="3" fill="url(#${UID}-seal)" opacity="0.85"/>`);
  body.push(cap(150, 173, '校验位在独立区域，不占总线', { size: 9 }));
  body.push(cap(52, 200, '有效数据带宽 = 3352 GB/s（不打折）', { mono: true, size: 9.5 }));
  body.push(cap(52, 218, '代价：额外的存储区域与走线', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 104, 316, 128, '#cf9d92'));
  body.push(cap(384, 126, 'Inline（对照）', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 126, '88.9%', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect x="384" y="138" width="252" height="16" rx="3" fill="url(#${UID}-data)"/>`);
  body.push(`<rect x="636" y="138" width="32" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(510, 150, '72 bit 总线只有 64 bit 是数据', { size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(384, 173, '校验位与数据共用同一存储与总线', { size: 9 }));
  body.push(cap(384, 200, '有效数据带宽 = 3352 × 64/72 ≈ 88.9%', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 218, '11.1% 的总线搬运量花在检查位上', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="248" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 265, 'Sideband 省的是总线开销，不是存储开销——独立区域仍要存校验位；带宽开销取决于放置方式', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 292, '片上 L2/L1/register file 同受 SECDED 保护；Memory Row Remapping 坏行在 boot 时以预留好行替换（wp p.38）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 306, body, { label: 'ECC SECDED 教学实例 64 数据 bit 加 8 校验 bit 存储开销 12.5%；Sideband 校验位独立区域数据总线全搬数据 3352 不打折，Inline 72 bit 总线只有 64 bit 数据有效带宽 88.9%' }).svg();
}

/* ============================================================
 * 2.1 §5（afterHeading）— MC 库存 + interleaving 铺满 vs camping 单通道
 * ============================================================ */
function mcInterleave() {
  const UID = 'g2n';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['cool', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, '地址映射决定标称带宽能不能用满：interleaving 铺满 80 通道，camping 挤在一个通道', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 56, 'H100 SXM5：10 个 512-bit 内存控制器（每栈 2 个）；full GH100 为 12 个 / 6 栈', { size: 10 }));

  const strip = (x, y, mode) => {
    for (let i = 0; i < 16; i++) {
      const fill = mode === 'good' ? (i % 2 ? '#a9bfa9' : '#8fae8f') : (i === 3 ? `url(#${UID}-seal)` : '#d8d5cc');
      body.push(`<rect x="${x + i * 18}" y="${y}" width="16" height="16" rx="3" fill="${fill}"/>`);
    }
  };
  body.push(gradCard(UID, 'ok', 36, 76, 316, 116, '#a9bfa9'));
  body.push(cap(52, 98, '顺序流 + interleaving', { size: 11, weight: '650' }));
  strip(52, 110, 'good');
  body.push(cap(52, 146, '连续地址打散到 80 通道并行（示意 16 格）', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="158" width="284" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(52, 184, '有效带宽 ≈ 3352 GB/s（铺满）', { mono: true, size: 9.5 }));

  body.push(gradCard(UID, 'bad', 368, 76, 316, 116, '#cf9d92'));
  body.push(cap(384, 98, 'stride 20 KB → camping', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  strip(384, 110, 'bad');
  body.push(cap(384, 146, '全部访问落同一通道，其余空闲', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="384" y="158" width="3.6" height="14" rx="2" fill="url(#${UID}-seal)"/>`);
  body.push(cap(396, 169, '41.9 GB/s = 峰值 1/80', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 184, '单通道服务率 f_pin·w_ch/8 封顶', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="208" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 225, '简化线性模型（g=256 B）：stride = 80×256 = 20480 B = 20 KB 全落单通道；实际 hash 闭源，此为最坏上界', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 252, 'camping 也发生在 L2 分区层（2.2）；访问模式侧的 coalescing 判定归 4.1', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 266, body, { label: '10 个 512-bit MC；interleaving 把顺序流打散铺满 80 通道得 3352 GB/s，stride 20 KB camping 全落单通道仅 41.9 GB/s 为峰值 1/80' }).svg();
}

/* ============================================================
 * 2.1 §6（afterHeading）— 容量三数：raw / usable / nvidia-smi
 * ============================================================ */
function capacityGauges() {
  const UID = 'g2o';
  const body = [];
  body.push(gradDefs(UID, [['raw', '#e9edf2', '#d9e1ea'], ['use', '#f7edde', '#f0e1c8'], ['smi', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '容量三个数各有来历：raw 栈几何 ≠ usable 出货标称 ≠ nvidia-smi 二进制报值', { size: 12, color: 'var(--ink-soft)' }));

  const S = 1.6, X = 150;
  const rows = [
    ['H100 SXM5', 80, 80, null, 'raw = usable = 80'],
    ['H200 SXM', 144, 141, null, '差额 3 GB'],
    ['HGX B200', 192, 180, 192.2, '179 GiB ≈ 192.2 GB'],
  ];
  rows.forEach(([name, raw, use, smi, note], i) => {
    const y = 64 + i * 62;
    body.push(cap(36, y + 12, name, { size: 10, weight: '650' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${X}" y="${y}" width="${raw * S}" height="12" rx="3" fill="url(#${UID}-raw)"/>`);
    body.push(cap(X + raw * S + 6, y + 10, `raw ${raw}`, { mono: true, size: 8.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15 + 0.1).toFixed(2)}" x="${X}" y="${y + 16}" width="${use * S}" height="12" rx="3" fill="url(#${UID}-use)"/>`);
    body.push(cap(X + use * S + 6, y + 26, `usable ${use}`, { mono: true, size: 8.5 }));
    if (smi) {
      body.push(`<rect class="sig-bar" style="--i:${(i * 0.15 + 0.2).toFixed(2)}" x="${X}" y="${y + 32}" width="${smi * S}" height="12" rx="3" fill="url(#${UID}-smi)"/>`);
      body.push(cap(X + smi * S + 6, y + 42, `smi ${smi}`, { mono: true, size: 8.5 }));
    }
    body.push(cap(560, y + 26, note, { size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(`<rect x="36" y="252" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 269, 'nvidia-smi 按 GiB（2^30）报：179×2^30 ≈ 192.2 GB（十进制）≈ raw 192，不是 usable 180——跨章核对先统一单位', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '差额为出货预留容量（用途未披露）；容量装得下什么模型归 models 1.2 / 2.4', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 310, body, { label: '容量三数：H100 raw=usable=80；H200 raw144 usable141 差 3；HGX B200 raw192 usable180 nvidia-smi 179 GiB≈192.2 GB 接近 raw；GiB 二进制与 GB 十进制须统一' }).svg();
}

/* ============================================================
 * 2.3 §3（afterHeading）— shared 32 bank 几何 + 三模式有效带宽
 * ============================================================ */
function sharedBanks() {
  const UID = 'g2p';
  const body = [];
  body.push(gradDefs(UID, [['bank', '#f4f0e3', '#ece4d0'], ['ok', '#a9bfa9', '#8fae8f'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'shared 32 bank × 4 B = 128 B/cycle 峰值；访问模式决定拿到几成', { size: 12, color: 'var(--ink-soft)' }));
  for (let i = 0; i < 32; i++) {
    body.push(`<rect x="${36 + i * 20}" y="48" width="18" height="16" rx="3" fill="url(#${UID}-bank)" stroke="#c6c0af" stroke-width="0.6"/>`);
  }
  body.push(cap(36, 80, '32 个 bank：连续 32-bit 字映射到连续 bank，每 bank 每周期 32 bit', { size: 9, color: 'var(--ink-faint)' }));

  const modes = [
    ['stride-1（连续）', '32 线程落 32 个 bank', 128, 'ok', '128 B/cycle'],
    ['stride-2（隔一字）', '落 16 个 bank、每 bank 2 地址', 64, 'warm', '64 B/cycle'],
    ['stride-32（列访问）', '全落 bank 0 → 32 路冲突', 4, 'seal', '4 B/cycle'],
  ];
  modes.forEach(([name, desc, bw, g, val], i) => {
    const y = 100 + i * 56;
    body.push(cap(36, y + 12, name, { size: 10, weight: '650', color: g === 'seal' ? 'var(--seal-deep)' : undefined }));
    body.push(cap(36, y + 28, desc, { size: 9, color: 'var(--ink-faint)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="250" y="${y + 4}" width="${bw * 2.2}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(250 + bw * 2.2 + 8, y + 16, val, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 282, '全线程同一地址 → broadcast 一拍（例外，读广播 / 写由其一）', { size: 9.5 }));

  body.push(`<rect x="36" y="296" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 313, 'stride-32 全落 bank 0 → 4 B/cycle @1.83 GHz = 7.3 GB/s，低于 HBM 每 SM 份额 25.4——最坏 bank 冲突比 HBM 还慢', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 340, '完整判定（stride 饱和、64-bit、swizzle）归 4.2；计数器 l1tex__data_bank_conflicts_pipe_lsu.sum', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 354, body, { label: 'shared 32 bank 每 bank 4 B 峰值 128 B/cycle；stride-1 无冲突 128、stride-2 二路 64、stride-32 全落 bank 0 仅 4 B/cycle 合 7.3 GB/s 低于 HBM 份额 25.4；同地址 broadcast 一拍' }).svg();
}

/* ============================================================
 * 2.3 §4（afterHeading）— 常量 64 KB：uniform broadcast vs 分歧 + 判据
 * ============================================================ */
function constDecision() {
  const UID = 'g2q';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, '常量内存 64 KB（每 SM 常量缓存工作集 8 KB）：只适合小、只读、warp 内 uniform', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'ok', 36, 56, 316, 104, '#a9bfa9'));
  body.push(cap(52, 78, '全 warp 读同一地址（uniform）', { size: 10.5, weight: '650' }));
  body.push(cap(336, 78, '1 次', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="90" width="8" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(68, 101, '一次访问，broadcast 给 32 线程', { size: 9 }));
  body.push(cap(52, 130, '适合系数表、超参、kernel 配置', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 56, 316, 104, '#cf9d92'));
  body.push(cap(384, 78, '32 个不同地址（分歧）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 78, '串行 32 次', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="384" y="90" width="256" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(648, 101, '32×', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 130, 'per-thread 查找表是反例，不如 global coalesced', { size: 9, color: 'var(--ink-faint)' }));

  ['数据小 ≤64 KB', '只读', 'warp 内 uniform'].forEach((t, i) => {
    const x = 36 + i * 150;
    body.push(gradCard(UID, 'chip', x, 180, 140, 30, '#c6c0af', 8));
    body.push(cap(x + 70, 199, t, { size: 9.5, anchor: 'middle' }));
  });
  body.push(gradCard(UID, 'bad', 486, 180, 198, 30, '#cf9d92', 8));
  body.push(cap(585, 199, '缺一个 → 换路径', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(`<rect x="36" y="226" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 243, 'per-thread 数据走 global/L1，block 共享走 shared；常量路径在层级中的位置见 2.2 §7', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 266, body, { label: '常量内存 64 KB 每 SM 工作集 8 KB；uniform 同址一次 broadcast 对分歧 32 地址串行 32 次差 32 倍；判据数据小只读 warp 内 uniform，缺一个换路径' }).svg();
}

/* ============================================================
 * 2.3 §5（afterHeading）— 纹理：命中省带宽不省延迟 + 现代边界
 * ============================================================ */
function texPath() {
  const UID = 'g2r';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, '纹理缓存为 2D 空间局部性优化；命中省 DRAM 带宽、不省 fetch 延迟', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'ok', 36, 56, 316, 92, '#a9bfa9'));
  body.push(cap(52, 80, '命中省 DRAM 带宽 ✓', { size: 11, weight: '650' }));
  body.push(cap(52, 102, '命中减少 DRAM 带宽需求', { size: 9 }));
  body.push(cap(52, 122, '2D 邻近的 warp 线程性能最好', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 56, 316, 92, '#cf9d92'));
  body.push(cap(384, 80, '不省 fetch 延迟 ✗', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 102, 'constant-latency 设计，命中不降延迟', { size: 9 }));
  body.push(cap(384, 122, '与 L1 命中直接降延迟（40.7 cycles）不同', { size: 9, color: 'var(--ink-faint)' }));

  ['寻址 Border/Clamp/Wrap/Mirror', '过滤 Point/Linear 硬件插值', '对象 texture / surface 字节寻址'].forEach((t, i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'chip', x, 164, 206, 30, '#c6c0af', 8));
    body.push(cap(x + 103, 183, t, { size: 8.5, anchor: 'middle' }));
  });

  body.push(`<rect x="36" y="210" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 226, '现代边界：H100/Blackwell 上非纹理 load 用纹理指令无收益；只读数据走 __ldg / ld.global.nc', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 242, '旧代码「纹理加速」说法在 Hopper 不成立，迁移时按只读路径重写；真纹理/硬件插值场景仍适用', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 264, body, { label: '纹理缓存 2D 空间局部性，命中省 DRAM 带宽但不省 fetch 延迟（constant-latency），与 L1 降延迟不同；寻址过滤对象三件套；现代 GPU 非纹理 load 无收益只读走 __ldg' }).svg();
}

/* ============================================================
 * 2.4 §3（afterHeading）— ridge 分子分母两条乘法链
 * ============================================================ */
function ridgeChains() {
  const UID = 'g2s';
  const body = [];
  body.push(gradDefs(UID, [['num', '#f7edde', '#f0e1c8'], ['den', '#e9edf2', '#d9e1ea'], ['res', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'ridge ≈295 = 两条独立硬件乘法链的商，不是拟合参数', { size: 12, color: 'var(--ink-soft)' }));

  const chain = (g, y, items, result, rsub) => {
    let x = 36;
    items.forEach((t, i) => {
      const w = 120;
      body.push(gradCard(UID, g, x, y, w, 44, g === 'num' ? '#cbb98d' : '#9fb0c6', 8));
      body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + 26}" text-anchor="middle" font-size="11">${t}</text>`);
      if (i < items.length - 1) {
        body.push(cap(x + w + 10, y + 26, '×', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
      }
      x += w + 20;
    });
    body.push(edge([x - 20, y + 22], [x, y + 22], { pulse: true, dur: 1.2, delay: y === 70 ? 0 : 0.4, uid: UID, eid: `r${y}` }));
    body.push(arrowHead(x, y + 22, 1, 0));
    body.push(gradCard(UID, g, x, y, 150, 44, g === 'num' ? '#cbb98d' : '#9fb0c6', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 75}" y="${y + 20}" text-anchor="middle" font-size="12" font-weight="650">${result}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 75}" y="${y + 36}" text-anchor="middle" font-size="8.5">${rsub}</text>`);
  };
  body.push(cap(36, 62, '分子：BF16 dense 峰值算力', { size: 9.5, color: 'var(--ink-faint)' }));
  chain('num', 70, ['132 SM', '4096 FLOP/cyc', '1.83 GHz'], '989.43', 'TFLOPS → datasheet 989.5');
  body.push(cap(36, 142, '分母：HBM 带宽（2.1 式 (1)）', { size: 9.5, color: 'var(--ink-faint)' }));
  chain('den', 150, ['5 栈 ×16 ch', '5.238 Gbps', '64 bit ÷8'], '3352.32', 'GB/s → datasheet 3.35 TB/s');

  const convN = 'M 606 92 C 668 92, 668 248, 530 248';
  const convD = 'M 606 172 C 644 172, 644 248, 530 248';
  body.push(`<path class="dia-edge" d="${convN}"/>`);
  body.push(`<path class="dia-edge" d="${convD}"/>`);
  body.push(easePulse(convN, 0.8, 1.6));
  body.push(easePulse(convD, 1.0, 1.6));
  body.push(arrowHead(530, 248, -1, 0));
  body.push(gradCard(UID, 'res', 330, 224, 200, 48, '#a83228'));
  body.push(cap(430, 244, 'R = 989.5/3.35 ≈ 295', { mono: true, size: 13, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(430, 262, 'FLOP/byte（ridge）', { mono: true, size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));

  body.push(cap(36, 300, 'wp 989.4 / datasheet 989.5 为舍入路径漂移（真值 989.43）；换 SKU 时两条链各自重新代入，ridge 随之确定', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 314, body, { label: 'ridge 分子 132 SM 乘 4096 FLOP/cycle 乘 1.83 GHz 得 989.43 TFLOPS，分母 5 栈乘 16 通道乘 5.238 Gbps 乘 64 bit 除 8 得 3352.32 GB/s，商约 295 FLOP/byte' }).svg();
}

/* ============================================================
 * 2.4 §4（afterHeading）— 归一化方向相反 + 160:10:1 / 52:7:1
 * ============================================================ */
function normalizeScope() {
  const UID = 'g2t';
  const body = [];
  body.push(gradDefs(UID, [['priv', '#f7edde', '#f0e1c8'], ['shr', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '比较各层带宽先归一化：私有层 ×132 向上聚合，共享层 ÷132 向下摊份额', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'priv', 36, 56, 316, 76, '#cbb98d'));
  body.push(cap(52, 80, '私有层 register/shared/L1', { size: 11, weight: '650' }));
  body.push(cap(52, 100, '每 SM 带宽 × n_SM=132 → 芯片聚合', { size: 9.5 }));
  body.push(cap(52, 118, 'register 4055/SM → ≈535 TB/s', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 300 116 V 76"/>`);
  body.push(arrowHead(300, 76, 0, -1));
  body.push(gradCard(UID, 'shr', 368, 56, 316, 76, '#9fb0c6'));
  body.push(cap(384, 80, '共享层 L2/HBM', { size: 11, weight: '650' }));
  body.push(cap(384, 100, '芯片带宽 ÷ n_SM=132 → 每 SM 份额', { size: 9.5 }));
  body.push(cap(384, 118, 'HBM 3352 → 25.4 GB/s/SM', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 632 76 V 116"/>`);
  body.push(arrowHead(632, 116, 0, 1));

  body.push(cap(36, 156, '片上比值（按每 SM 同单位）：', { size: 10 }));
  [['register 160', 200, '#cf9d92'], ['shared 10', 50, '#cbb98d'], ['HBM 1', 16, '#9fb0c6']].forEach(([lab, w, c], i) => {
    const x = 36 + i * 220;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${x}" y="166" width="${w}" height="14" rx="3" fill="${c}" opacity="0.85"/>`);
    body.push(cap(x, 194, lab, { mono: true, size: 9 }));
  });
  body.push(cap(36, 216, '片外比值（按芯片级同单位）：HBM : NVLink 单向 : PCIe 单向 ≈ 52 : 7 : 1', { size: 10 }));

  body.push(`<rect x="36" y="230" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 246, '混比差 132×：register 4055/SM 直接对 HBM 3352 芯片级得「只快 1.2×」，正确比值 160:1', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 262, 'NVLink 900 GB/s 是双向，与 HBM 3352（单向）比须先统一到单向 450', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 284, body, { label: '归一化方向相反：私有层乘 132 得芯片聚合 register 535 TB/s，共享层除 132 得每 SM 份额 HBM 25.4；片上 160:10:1 片外 52:7:1；混比差 132 倍，NVLink 双向须统一单向' }).svg();
}

/* ============================================================
 * 2.4 §6（afterHeading）— 两工具两视角 + 两个换算坑
 * ============================================================ */
function measureTools() {
  const UID = 'g2u';
  const body = [];
  body.push(gradDefs(UID, [['nv', '#e9edf2', '#d9e1ea'], ['ns', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '两个工具两个视角：nvbandwidth 测拷贝天花板，Nsight Compute 测 kernel 达成值', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'nv', 36, 56, 316, 96, '#9fb0c6'));
  body.push(cap(52, 80, 'nvbandwidth · 硬件库存', { size: 11, weight: '650' }));
  body.push(cap(52, 100, 'CE 与 SM 两类拷贝引擎，两种都跑', { size: 9 }));
  body.push(cap(52, 116, '自旋 kernel 配 events 计时，排除入队开销', { size: 9 }));
  body.push(cap(52, 132, '默认采样 3 次取中位数，测顺序流上限', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'ns', 368, 56, 316, 96, '#cbb98d'));
  body.push(cap(384, 80, 'Nsight Compute · 负载侧', { size: 11, weight: '650' }));
  body.push(cap(384, 100, 'SpeedOfLight 读算力与带宽利用率', { size: 9 }));
  body.push(cap(384, 116, 'memory chart 分解带宽损失的去向', { size: 9 }));
  body.push(cap(384, 132, 'gpu__time_duration 测单个 kernel 时长', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 176, '顺序：先 nvbandwidth 拿天花板（分母可靠）→ 再 Nsight 拿达成值 → 式 (9) 算利用率 → §5 判区', { size: 9.5 }));

  body.push(`<rect x="36" y="192" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 209, 'D2D 同卡拷贝报 X：HBM 实搬读 M + 写 M = 2M，核对峰值须用 2X/3352，否则利用率低估一半', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<rect x="36" y="226" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 243, 'bidirectional 报值是并发反向下的每方向带宽、非双向总和：NVLink 900 双向须每方向 ×2 核对', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 266, body, { label: 'nvbandwidth 测拷贝天花板（CE/SM、spin+events、3 采样中位数），Nsight Compute 测 kernel 达成值（SpeedOfLight u_F/u_B、memory chart）；D2D 拷贝核对须乘 2 读+写，双向报值是每方向非总和' }).svg();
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
    title: 'spill 双代价：带宽 1.29 ms × 延迟 0.262–1.05 ms（MLP 4/1）',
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
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/01-hbm-and-memory-subsystem',
    afterHeading: /^## 4\. /,
    title: 'ECC：SECDED 存储开销 12.5%；Sideband 总线不打折 vs Inline 88.9%',
    svg: eccSideband,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/01-hbm-and-memory-subsystem',
    afterHeading: /^## 5\. /,
    title: '地址映射：interleaving 铺满 80 通道 vs camping 单通道 1/80',
    svg: mcInterleave,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/01-hbm-and-memory-subsystem',
    afterHeading: /^## 6\. /,
    title: '容量三数：raw 栈几何 / usable 出货标称 / nvidia-smi 二进制报值',
    svg: capacityGauges,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/03-onchip-storage-registers',
    afterHeading: /^## 3\. /,
    title: 'shared 32 bank：stride-1/2/32 有效带宽 128/64/4 B/cycle',
    svg: sharedBanks,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/03-onchip-storage-registers',
    afterHeading: /^## 4\. /,
    title: '常量 64 KB：uniform 1 次 broadcast vs 分歧 32 次；三判据',
    svg: constDecision,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/03-onchip-storage-registers',
    afterHeading: /^## 5\. /,
    title: '纹理：命中省带宽不省 fetch 延迟；现代非纹理 load 无收益',
    svg: texPath,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/04-bandwidth-accounting-roofline',
    afterHeading: /^## 3\. /,
    title: 'ridge ≈295：分子 989.5 与分母 3.35 两条硬件乘法链的商',
    svg: ridgeChains,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/04-bandwidth-accounting-roofline',
    afterHeading: /^## 4\. /,
    title: '归一化方向相反：私有 ×132 / 共享 ÷132；160:10:1 与 52:7:1',
    svg: normalizeScope,
  },
  {
    dim: 'gpu',
    slug: '02-memory-hierarchy/04-bandwidth-accounting-roofline',
    afterHeading: /^## 6\. /,
    title: '测量两工具：nvbandwidth 天花板 vs Nsight 达成值；×2 与每方向坑',
    svg: measureTools,
  },
];
