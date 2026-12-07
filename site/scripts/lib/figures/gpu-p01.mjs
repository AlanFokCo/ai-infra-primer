// gpu P1（01-gpu-microarchitecture）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（获奖级）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。
// census：1.1 block0 die 框图 / block1 CoWoS；1.2 block0 SM 框图；
//         1.3 block0 = PTX 语法（伪代码，不画）/ block1 mma.sync 路径 / block2 tcgen05 路径；
//         1.4 block0 流水线时序 / block1 warp 调度。
// R2 升级：渐变卡 + feDropShadow 软阴影、左名/右指标双栏、暖→冷 ramp、朱砂强调代价/陷阱、
//          sig-bar 生长条、缓动 SMIL 脉冲、设计化 callout 取代 monospace dump、图内文字讲人话。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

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
// 朱砂设计化 callout（取代密集 monospace dump）
const sealCallout = (x, y, w, h, lines, { size = 9.5 } = {}) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size, color: 'var(--seal-deep)' })));
  return out.join('');
};

/* ============================================================
 * 1.1 §2（block 0）— GPC/TPC/SM 三级分组 + 屏蔽坏块
 * ============================================================ */
function chipHierarchy() {
  const UID = 'g1a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'GH100 三级分组：8 GPC × 9 TPC × 2 SM = 144 SM（full die）—— 出货按 TPC 粒度屏蔽坏块', { size: 12, color: 'var(--ink-soft)' }));

  // 层级链：die → GPC → TPC → SM
  const chain = [
    ['die', 36, 150, 'GH100 full die', '144 SM · 814 mm² · 4N'],
    ['gpc', 216, 150, 'GPC ×8', '每 GPC 9 TPC = 18 SM'],
    ['tpc', 396, 150, 'TPC（出货 ×66）', 'full 72 / 出货 66 · 2 SM'],
    ['sm', 576, 108, 'SM ×132', 'block 驻留单位'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 44, w, h: 52, role: id === 'sm' ? 'attn' : 'proj', title, sub, titleSize: 12.5, subSize: 9 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `h${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 112, '物理分组与屏蔽粒度，不是编程模型层级 —— threadIdx/blockIdx 里不出现 GPC/TPC', { size: 9.5 }));

  // die 框图：8 GPC + 分区 crossbar + L2 两分区
  body.push(zone({ x: 36, y: 124, w: 648, h: 200, label: 'GH100 full die（whitepaper Fig 6 重绘）' }));
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 4; c++) {
      const k = r * 4 + c;
      const n = node({ id: `g${k}`, x: 52 + c * 154, y: 150 + r * 60, w: 146, h: 50, role: 'plain', title: `GPC ${k}`, sub: '9 TPC · 18 SM', mono: true, titleSize: 11.5, subSize: 8.5 });
      nodes.push(n); body.push(n.svg);
    }
  }
  body.push(`<line class="dia-edge strong" x1="52" y1="272" x2="668" y2="272"/>`);
  body.push(cap(360, 268, '分区 crossbar（partitioned）', { size: 9, anchor: 'middle' }));
  const l2a = node({ id: 'l2a', x: 120, y: 280, w: 180, h: 34, role: 'cache', title: 'L2 分区 0 · 25 MB', mono: true, titleSize: 11 });
  const l2b = node({ id: 'l2b', x: 420, y: 280, w: 180, h: 34, role: 'cache', title: 'L2 分区 1 · 25 MB', mono: true, titleSize: 11 });
  nodes.push(l2a, l2b); body.push(l2a.svg, l2b.svg);
  body.push(edge(l2a, l2b, { nodes, pulse: true, dur: 2.0, delay: 0.9, uid: UID, eid: 'l2' }));
  body.push(edge(l2b, l2a, { nodes, portFrom: l2b.left, portTo: l2a.right, dur: 2.0, uid: UID, eid: 'l2r', arrow: false }));
  body.push(cap(360, 318, '合计 50 MB', { size: 9, anchor: 'middle' }));

  // 屏蔽坏块（生长条）
  body.push(cap(52, 342, '屏蔽坏块（良率机制）：144 − 132 = 12 SM = 6 TPC 被屏蔽，剩下的照常出货', { size: 10.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="352" width="${132 * 3.6}" height="18" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="${52 + 132 * 3.6 + 3}" y="352" width="${12 * 3.6}" height="18" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(289.6, 384, 'H100 SXM5 出货 132 SM / 66 TPC（91.7%）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(551.8, 384, '屏蔽 6 TPC', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 406, '正例：66 TPC × 2 SM/TPC = 132 SM（Table 3 逐字）；H100 PCIe = 57 TPC / 114 SM', { mono: true, size: 9.5 }));
  body.push(sealCallout(36, 416, 648, 26, ['反例：把 full die 144 当出货 SM 数代入峰值式，BF16 高估 144/132 = 9.1%（1079 对 989.5 TFLOPS）']));
  body.push(cap(52, 456, 'MC×6（每控制器 512-bit）×2 侧 · full 12 控制器 / 6 HBM3 栈 · NVLink×18 links · PCIe Gen5 x16', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 470, body, { label: 'GH100 三级分组：die 到 GPC 到 TPC 到 SM 的层级链，8 GPC 框图与 L2 两分区，屏蔽 6 TPC 得 132 SM' }).svg();
}

/* ============================================================
 * 1.1 §3（afterHeading）— 峰值三因子乘积 + 三路互证 + clock 坑
 * ============================================================ */
function peakProduct() {
  const UID = 'g1m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['b0', '#e8c9a8', '#d9b48c'], ['b1', '#c9c4b8', '#b3ada0'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '峰值算力 = SM 数 × 每 SM 每周期 FLOPs × 该精度类频率 —— 三个因子相乘（式 1）', { size: 12, color: 'var(--ink-soft)' }));

  // 三因子乘积链（BF16 主基准）
  const fac = [
    ['f0', 36, 150, '132 SM', 'n_SM（出货数）'],
    ['f1', 226, 170, '4096 FLOPs', 'c_BF16（每 SM 每周期）'],
    ['f2', 436, 150, '1.83 GHz', 'f_TC（TC-boost）'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 52, w, h: 56, role: 'proj', title, sub, mono: true, titleSize: 13, subSize: 8.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  const res = node({ id: 'res', x: 612, y: 52, w: 72, h: 56, role: 'attn', title: '989.4', sub: 'TFLOPS', mono: true, titleSize: 14, subSize: 8.5 });
  nodes.push(res); body.push(res.svg);
  for (let i = 0; i < 2; i++) {
    body.push(edge(fac[i], fac[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(fac[i + 1].left[0], fac[i + 1].left[1], 1, 0));
    body.push(cap((fac[i].right[0] + fac[i + 1].left[0]) / 2, 70, '×', { size: 12, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  body.push(edge(fac[2], res, { nodes, pulse: true, dur: 1.1, delay: 0.6, uid: UID, eid: 'm2' }));
  body.push(arrowHead(res.left[0], res.left[1], 1, 0));
  body.push(cap(600, 70, '×', { size: 12, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 三路互证：披露值定标尺 → 反推值填微架构 → 单元计数交叉验证
  body.push(cap(36, 132, '反过来读就是反推式（式 2）：c = F_peak ÷ (n_SM × f)。三条独立路径互证同一个数：', { size: 10 }));
  const rows = [
    ['峰值反推', '989.4e12 ÷ (132 × 1.83e9)', 'c_BF16 = 4096', 'b0'],
    ['单元计数', '4 Tensor Core × 1024', '每 TC 1024 FLOPs', 'b1'],
    ['指令几何', 'mma m16n8k16 = 4096 FLOPs', '折 4 周期 / TC', 'cool'],
  ];
  rows.forEach(([lab, formula, val, g], i) => {
    const y = 146 + i * 40;
    body.push(gradCard(UID, g, 36, y, 648, 32, g === 'b0' ? '#cbb98d' : g === 'b1' ? '#b3ada0' : '#aebcd2', 8));
    body.push(cap(52, y + 21, lab, { size: 10.5, weight: '650' }));
    body.push(cap(160, y + 21, formula, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(668, y + 21, val, { mono: true, size: 10, anchor: 'end', color: 'var(--ink)' }));
  });
  body.push(cap(36, 282, 'FP32 同法：66.9e12 ÷ (132 × 1.98e9) = 256 = 128 lane × 2 FLOPs/FMA —— 与 §2 单元数逐字对上', { size: 9.5, color: 'var(--ink-faint)' }));

  // 15 倍差来源 + clock 坑
  body.push(cap(36, 306, '§1 的「15 倍差」来源：每周期吞吐差 4096/256 = 16，再叠频率差 1.83/1.98 = 0.924，合 14.8 倍', { size: 10 }));
  body.push(sealCallout(36, 320, 648, 42, [
    '坑：用 FP32 的 1980 MHz 算 Tensor Core 峰值。频率是逐精度类披露的，不是芯片单一常数：',
    'TC 类（FP8/FP16/BF16/TF32）取 1830 MHz，FP32/FP64 类取 1980 MHz。混用把 BF16 算成 1070，高估 8.2%。',
  ]));

  return scene(720, 376, body, { label: '峰值三因子乘积：132 SM 乘 4096 FLOPs 乘 1.83 GHz 得 989.4 TFLOPS；反推式三条独立路径互证 c_BF16=4096；频率逐精度类，混用高估 8.2%' }).svg();
}

/* ============================================================
 * 1.1 §4（afterHeading）— 世代对比：H200 动带宽 vs Blackwell 动分子
 * ============================================================ */
function genCompare() {
  const UID = 'g1n';
  const body = [];
  body.push(gradDefs(UID, [['h', '#f7edde', '#f0e1c8'], ['b', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '世代升级动的因子不同：H200 只动带宽（分母），Blackwell 动每 SM 吞吐与 SM 数（分子）', { size: 12, color: 'var(--ink-soft)' }));

  // 两张对比卡：左名/右指标双栏
  body.push(gradCard(UID, 'h', 36, 52, 316, 120, '#cbb98d'));
  body.push(cap(52, 74, 'H200 对 H100：纯带宽升级', { size: 11.5, weight: '650' }));
  body.push(cap(52, 96, '同 GH100 die、同 132 SM、同算力', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 114, '式 (1) 三个因子一个没动', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 138, 'HBM3 80 GB / 3.35 TB/s', { mono: true, size: 9.5 }));
  body.push(cap(52, 156, '→ HBM3e 141 GB / 4.8 TB/s', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'b', 368, 52, 316, 120, '#9fb0c6'));
  body.push(cap(384, 74, 'Blackwell 对 Hopper：分子升级', { size: 11.5, weight: '650' }));
  body.push(cap(384, 96, '第 5 代 TC：BF16 每 SM 每周期', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(384, 114, '4096 → 8192（翻倍，反推）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 138, '新增 FP4/FP6 + OCP MX 格式', { size: 9.5 }));
  body.push(cap(384, 156, 'HBM3e 7.7–8 TB/s · NVLink5 1.8 TB/s', { mono: true, size: 9 }));

  // BF16 dense 峰值生长条（四 SKU）
  body.push(cap(36, 196, 'BF16 dense 峰值（TFLOPS）：', { size: 10 }));
  const skus = [['H100 SXM5', 989.5, '#cbb98d'], ['H200 SXM', 989.5, '#cbb98d'], ['HGX B200', 2250, '#9fb0c6'], ['GB200', 2500, '#9fb0c6']];
  skus.forEach(([lab, v, c], i) => {
    const y = 208 + i * 24;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="160" y="${y}" width="${v * 0.18}" height="14" rx="3" fill="${c}"/>`);
    body.push(cap(160 + v * 0.18 + 8, y + 11, `${v}`, { mono: true, size: 9.5 }));
  });

  // 能效核算（每瓦 BF16）
  body.push(cap(36, 318, '每瓦 BF16 dense（TFLOPS/W）：峰值 ÷ TDP', { size: 10 }));
  const eff = [['H100', 1.41, false], ['HGX B200', 2.25, true], ['GB200', 2.08, false]];
  eff.forEach(([lab, v, hot], i) => {
    const y = 330 + i * 22;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.5 + i * 0.15).toFixed(2)}" x="160" y="${y}" width="${v * 130}" height="13" rx="3" fill="${hot ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(160 + v * 130 + 8, y + 11, `${v}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 404, 'Blackwell 每瓦算力较 Hopper 提升约 59%；但 GB200（2.08）低于 HGX B200（2.25）：更高 clock 与 TDP 换峰值，边际能效递减', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 418, 648, 26, ['SKU 勿混：HGX B200 180 GB/7.7 vs GB200 186 GB/8 vs raw 192 GB —— 三个数三个出处；NVLink 900 GB/s 是双向']));

  return scene(720, 458, body, { label: '世代对比：H200 纯带宽升级三因子不动，Blackwell 分子升级 BF16 每 SM 吞吐 4096 翻到 8192；BF16 峰值与每瓦算力生长条，GB200 边际能效递减' }).svg();
}

/* ============================================================
 * 1.1 §5（block 1）— CoWoS 2.5D 封装剖面 + B200 双 die
 * ============================================================ */
function cowosPackage() {
  const UID = 'g1b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, 'CoWoS 2.5D 封装：硅中介层撑 5120-bit 宽总线毫米级走线 —— B200 双 die 经 NV-HBI 成单一致芯片', { size: 11.5, color: 'var(--ink-soft)' }));

  // H100 剖面：GPU die + 5 HBM 栈 → 中介层 → 基板
  const die = node({ id: 'die', x: 52, y: 56, w: 150, h: 64, role: 'proj', title: 'GPU die', sub: '814 mm² · TSMC 4N', titleSize: 13, subSize: 9.5 });
  nodes.push(die); body.push(die.svg);
  const stacks = [0, 1, 2, 3, 4].map((i) => {
    const n = node({ id: `st${i}`, x: 232 + i * 90, y: 56, w: 80, h: 64, role: 'cache', title: `HBM3 栈${i}`, sub: '1024-bit · 16 GB', titleSize: 10.5, subSize: 8 });
    nodes.push(n); body.push(n.svg); return n;
  });
  body.push(cap(684, 52, '← 5 栈', { size: 9.5, anchor: 'end' }));
  body.push(`<line class="dia-edge strong" x1="52" y1="140" x2="668" y2="140"/>`);
  body.push(cap(360, 155, '硅中介层（silicon interposer）—— 5120-bit 内存接口走线（毫米级）+ NVLink / PCIe IO', { size: 9.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge" x1="52" y1="162" x2="668" y2="162"/>`);
  body.push(cap(360, 176, '封装基板（substrate）', { size: 9.5, anchor: 'middle' }));
  [die, ...stacks].forEach((n, i) => {
    body.push(edge(n, [n.x + n.w / 2, 140], { nodes, portFrom: n.bottom, pulse: i === 0, dur: 1.4, delay: i * 0.15, uid: UID, eid: `b${i}`, arrow: false }));
  });
  body.push(pathPulse('M 60 140 H 660', { dur: 2.6, delay: 0.6 }));
  body.push(cap(52, 196, 'H100 SXM5：5 栈 / 10 个 512-bit MC；full GH100 支持 6 栈 / 12 控制器 —— H200 补第 6 栈到 141 GB / 4.8 TB/s', { size: 9 }));

  // B200 双 die
  body.push(zone({ x: 36, y: 212, w: 648, h: 104, label: 'B200 双 die（Blackwell brief 重绘）' }));
  const d0 = node({ id: 'd0', x: 100, y: 244, w: 160, h: 52, role: 'proj', title: 'die 0（4NP）', sub: '做到曝光场上限', titleSize: 12.5, subSize: 9 });
  const d1 = node({ id: 'd1', x: 460, y: 244, w: 160, h: 52, role: 'proj', title: 'die 1（4NP）', sub: '做到曝光场上限', titleSize: 12.5, subSize: 9 });
  nodes.push(d0, d1); body.push(d0.svg, d1.svg);
  body.push(edge(d0, d1, { nodes, strong: true, pulse: true, dur: 1.8, delay: 1.2, uid: UID, eid: 'hbi' }));
  body.push(edge(d1, d0, { nodes, portFrom: d1.left, portTo: d0.right, strong: true, arrow: false, uid: UID, eid: 'hbi2' }));
  body.push(arrowHead(d1.left[0], d1.left[1], 1, 0));
  body.push(arrowHead(d0.right[0], d0.right[1], -1, 0));
  body.push(cap(360, 240, 'NV-HBI 10 TB/s', { mono: true, size: 11, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(360, 262, '拼成一颗逻辑上一致的芯片', { size: 9.5, anchor: 'middle' }));
  body.push(cap(52, 336, '两 die 合计 208B 晶体管 + 8 HBM3e 栈（raw 8×24 = 192 GB；HGX 出货 usable 180 GB）', { size: 9.5 }));
  body.push(cap(52, 354, 'NV-HBI 10 TB/s 高于 HGX B200 HBM 7.7 TB/s —— 跨 die 访问不先于本地 HBM 成为带宽瓶颈', { size: 9.5 }));
  body.push(sealCallout(36, 364, 648, 26, ['坑：NV-HBI（die↔die）≠ NVLink-C2C（GB200 Grace↔Blackwell）≠ NVLink5（GPU↔GPU）—— 三条互连三个层级']));

  return scene(720, 404, body, { label: 'CoWoS 剖面：GPU die 与 5 个 HBM3 栈经硅中介层到基板；B200 两个做到曝光场上限的 die 经 NV-HBI 10 TB/s 互连成单一致芯片' }).svg();
}

/* ============================================================
 * 1.2 §2（block 0）— SM 内部框图：4 processing block · 单发射
 * ============================================================ */
function smInternals() {
  const UID = 'g1c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Hopper SM（CC 9.0，Fig 7 重绘）：4 个 processing block，每 block 恰 1 调度器 + 1 派发 —— 单发射', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(zone({ x: 36, y: 40, w: 648, h: 330, label: 'SM 边界：一个 thread block 整体驻留一个 SM，不可跨 SM 拆分' }));

  // 4 个 processing block（2×2）
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 2; c++) {
      const k = r * 2 + c;
      const x = 52 + c * 316, y = 64 + r * 128;
      body.push(`<g class="dia-node dia-node-op"><rect x="${x}" y="${y}" width="300" height="118" rx="12"/></g>`);
      body.push(cap(x + 14, y + 18, `processing block ${k}`, { size: 11, weight: '650', color: 'var(--ink)' }));
      const sch = node({ id: `s${k}`, x: x + 14, y: y + 28, w: 138, h: 28, role: 'attn', title: 'Warp Scheduler ×1', mono: true, titleSize: 10 });
      const dis = node({ id: `d${k}`, x: x + 14, y: y + 64, w: 138, h: 28, role: 'op', title: 'Dispatch Unit ×1', mono: true, titleSize: 10 });
      nodes.push(sch, dis); body.push(sch.svg, dis.svg);
      body.push(edge(sch, dis, { nodes, portFrom: sch.bottom, portTo: dis.top, pulse: true, dur: 1.2, delay: k * 0.3, uid: UID, eid: `i${k}` }));
      body.push(arrowHead(dis.top[0], dis.top[1], 0, 1));
      body.push(cap(x + 14, y + 108, '32 thread/clk = 每周期 1 条 warp 指令', { size: 8.5 }));
      body.push(cap(x + 166, y + 40, 'L0 I-cache', { mono: true, size: 9 }));
      body.push(cap(x + 166, y + 56, 'RF 16384×32-bit = 64 KB', { mono: true, size: 9 }));
      body.push(cap(x + 166, y + 76, '32 FP32 · 16 INT32', { mono: true, size: 9 }));
      body.push(cap(x + 166, y + 92, '16 FP64 · 1 TC(4th)', { mono: true, size: 9 }));
      body.push(cap(x + 166, y + 108, '8 LD/ST · SFU', { mono: true, size: 9 }));
    }
  }
  // SM 级共享
  const tma = node({ id: 'tma', x: 52, y: 322, w: 150, h: 38, role: 'norm', title: 'TMA（Hopper 新增）', sub: 'global↔shared 异步批量拷贝', titleSize: 10.5, subSize: 8 });
  const l1 = node({ id: 'l1', x: 222, y: 322, w: 300, h: 38, role: 'cache', title: '256 KB L1 Data Cache / Shared Memory', sub: '统一物理 · carveout 可配（shared 最大档 228 KB）', titleSize: 10.5, subSize: 8 });
  const tex = node({ id: 'tex', x: 542, y: 322, w: 126, h: 38, role: 'plain', title: '4 Tex', sub: '纹理采样', titleSize: 10.5, subSize: 8 });
  nodes.push(tma, l1, tex); body.push(tma.svg, l1.svg, tex.svg);
  body.push(cap(52, 316, 'SM 级共享', { size: 9, weight: '650' }));

  body.push(cap(52, 392, 'register file 合计：4×16384 = 65536 个 32-bit = 256 KB/SM（全 GPU 132×256 KB ≈ 33 MB）', { mono: true, size: 9.5 }));
  body.push(cap(52, 410, '命题 1（单发射互证）：4 调度器 × 1 派发 × 32 lane = 128 FP32 results/cycle/SM（Fig 7 + Best Practices Table 5 两路同值）', { size: 9.5 }));
  body.push(cap(52, 428, '全数字链：128 × 2 FLOPs/FMA × 1.98 GHz × 132 SM = 66.9 TFLOPS —— 发射宽度错一倍，峰值就错一倍', { mono: true, size: 9.5 }));
  body.push(sealCallout(36, 438, 648, 26, ['坑：双发射是 Kepler 旧术语（每调度器 2 派发）；若成立吞吐应 256，与 Table 5 的 128 矛盾（133.8 对 66.9 TFLOPS）']));

  return scene(720, 478, body, { label: 'Hopper SM 框图：四个 processing block 各含一个 warp scheduler 与一个 dispatch unit 及寄存器分区，SM 级共享 TMA、256 KB L1/shared 与 4 Tex' }).svg();
}

/* ============================================================
 * 1.2 §3（afterHeading）— register 带宽：160 : 10 : 1
 * ============================================================ */
function regBandwidth() {
  const UID = 'g1o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['reg', '#f8ebe6', '#f1d8cf'], ['sh', '#f4f0e3', '#ece4d0'], ['hbm', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'register file 是 SM 上带宽最高的存储层：一条 warp FMA 读 3 写 1，喂饱满发射需 2048 B/cycle', { size: 12, color: 'var(--ink-soft)' }));

  // FMA operand 计数
  const fma = node({ id: 'fma', x: 36, y: 52, w: 300, h: 56, role: 'data', title: '一条 warp FMA：d = a*b + c', sub: '32 lane × (3 读 + 1 写) × 4 B = 512 B（式 1）', mono: true, titleSize: 11.5, subSize: 9 });
  const bw = node({ id: 'bw', x: 380, y: 52, w: 304, h: 56, role: 'attn', title: '× 4 条/周期 = 2048 B/cycle', sub: '× 1.98 GHz = 4.06 TB/s 每 SM（式 2，需求上界）', mono: true, titleSize: 11.5, subSize: 9 });
  nodes.push(fma, bw); body.push(fma.svg, bw.svg);
  body.push(edge(fma, bw, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'f' }));
  body.push(arrowHead(bw.left[0], bw.left[1], 1, 0));

  // 三层带宽比值生长条（160 : 10 : 1）
  body.push(cap(36, 132, '每 SM 带宽比值（GB/s）：register 4055 : shared 253 : HBM 份额 25.4 ≈ 160 : 10 : 1', { size: 10 }));
  const tiers = [['register', 4055, 200, 'reg'], ['shared', 253, 50, 'sh'], ['HBM 份额', 25.4, 16, 'hbm']];
  tiers.forEach(([lab, v, w, g], i) => {
    const y = 142 + i * 24;
    body.push(cap(150, y + 12, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${w}" height="15" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(160 + w + 8, y + 12, `${v} GB/s`, { size: 9.5, mono: true, color: 'var(--ink-soft)' }));
  });
  body.push(cap(36, 220, 'register 带宽是 HBM 每 SM 份额的约 160 倍、shared 的约 16 倍；全芯片 register 聚合 132×4.06 = 535 TB/s', { size: 9.5, color: 'var(--ink-faint)' }));

  // 两个后果
  body.push(gradCard(UID, 'w', 36, 236, 316, 76, '#cbb98d'));
  body.push(cap(52, 258, '为什么热数据放 register', { size: 10.5, weight: '650' }));
  body.push(cap(52, 278, 'tiling 的本质：把数据从 25.4 GB/s 的层', { size: 9 }));
  body.push(cap(52, 294, '搬到 4055 GB/s 的层（强度计算归 4.3）', { size: 9 }));
  body.push(gradCard(UID, 'reg', 368, 236, 316, 76, '#cf9d92'));
  body.push(cap(384, 258, '为什么 spill 代价高昂', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 278, 'spill 把 register 数据落到 local（HBM）', { size: 9 }));
  body.push(cap(384, 294, '带宽掉约 160 倍（精确代价归 2.3）', { size: 9 }));

  body.push(sealCallout(36, 326, 648, 42, [
    '式 (2) 是需求上界，不是硬件端口披露：假设 4 调度器每周期各发 1 条 3 源 1 目的 FMA（操作数最重）。',
    '真实 kernel 含 load/store、单源指令，需求低于此值。官方未披露端口数，bank 冲突与 operand collector 见 2.3。',
  ]));

  return scene(720, 382, body, { label: 'register 带宽：一条 warp FMA 512 B，乘 4 条每周期得 2048 B/cycle，乘 1.98 GHz 得 4.06 TB/s 每 SM；register shared HBM 份额比值 160 比 10 比 1' }).svg();
}

/* ============================================================
 * 1.2 §4（afterHeading）— shared/L1 零和切分 + 227/228/256
 * ============================================================ */
function carveout() {
  const UID = 'g1p';
  const body = [];
  body.push(gradDefs(UID, [['sh', '#f7edde', '#f0e1c8'], ['l1', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'L1 与 shared 共用一块 256 KB SRAM，按 carveout 档位零和切分：shared 最大 228 KB，L1 剩 28 KB', { size: 12, color: 'var(--ink-soft)' }));

  // 256 KB 零和切分条（最大档 228/28）
  body.push(cap(36, 56, 'carveout 最大档（KB）：', { size: 10 }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="36" y="64" width="648" height="30" rx="6"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="38" y="66" width="${228 * 2.5}" height="26" rx="4" fill="url(#${UID}-sh)"/>`);
  body.push(cap(38 + 228 * 2.5 / 2, 84, 'shared 228 KB', { mono: true, size: 10, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0.25" x="${38 + 228 * 2.5 + 2}" y="66" width="${28 * 2.5}" height="26" rx="4" fill="url(#${UID}-l1)"/>`);
  body.push(cap(38 + 228 * 2.5 + 2 + 28 * 2.5 / 2, 84, 'L1 28', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(36, 112, '零和：shared 切得大，单 block 的 tile 大，但 L1 剩得少、全局访存命中率低；反之亦然（最优选择归 3.4 / 4.3）', { size: 9.5, color: 'var(--ink-faint)' }));

  // 三个数三个出处
  body.push(cap(36, 140, '227 / 228 / 256 三个数，三个出处，勿混：', { size: 10.5 }));
  const nums = [
    ['256 KB', 'combined L1+shared 统一物理总量', 'l1', '#aebcd2'],
    ['228 KB', '每 SM shared 总量（carveout 最大档）', 'sh', '#cbb98d'],
    ['227 KB', '每 block 用户上限（CUDA 预留 1 KB）', 'ok', '#a9bfa9'],
  ];
  nums.forEach(([v, desc, g, stroke], i) => {
    const y = 152 + i * 40;
    body.push(gradCard(UID, g, 36, y, 648, 32, stroke, 8));
    body.push(cap(52, y + 21, v, { mono: true, size: 12, weight: '650' }));
    body.push(cap(160, y + 21, desc, { size: 10, color: 'var(--ink-soft)' }));
  });

  // 误代后果
  body.push(cap(36, 288, '误代后果：把 combined 256 当 shared 总量，S_sh = 48 KB 时 ⌊262144/49152⌋ = 5 对 ⌊233472/49152⌋ = 4，高估 25%', { size: 9.5 }));
  body.push(sealCallout(36, 302, 648, 42, [
    '坑：228 / 227 / 256 混用。把 256 当 shared 总量高估 12.3%；把每 SM 228 当每 block 上限，单 block 场景多算 1 KB。',
    '静态 shared 上限 48 KB，超过须动态 shared 并显式 opt-in。含 1 KB 预留与 128 B 粒度的精确 occupancy 归 3.4。',
  ]));

  return scene(720, 358, body, { label: 'shared L1 零和切分：256 KB 统一物理，carveout 最大档 shared 228 KB L1 剩 28 KB；227 每 block 上限 228 每 SM 总量 256 combined 三个数三个出处' }).svg();
}

/* ============================================================
 * 1.2 §5（afterHeading）— occupancy 四约束取 min（C1 逐步讲解）
 * ============================================================ */
function occupancyMin() {
  const UID = 'g1d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, 'occupancy 物理上界：四约束取 min（C1：256 线程/block · R_th = 64 · S_sh = 0）—— 四项皆 blocks/SM', { size: 11.5, color: 'var(--ink-soft)' }));

  const cons = [
    ['c0', 'block slot', 'n_b ≤ 32', '32', 'plain'],
    ['c1', 'warp slot', '⌊64/8⌋', '8', 'data'],
    ['c2', 'register', '⌊65536/(64×256)⌋', '4', 'attn'],
    ['c3', 'shared', 'S_sh = 0 → 不绑定', '∞', 'plain'],
  ].map(([id, name, formula, val, role], i) => {
    const n = node({ id, x: 36, y: 56 + i * 62, w: 252, h: 52, role, title: `${name}：${val} blocks`, sub: formula, mono: true, titleSize: 12, subSize: 9.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  body.push(cap(36, 316, '每 block 同时消耗四种资源，任一耗尽即装不下 —— 故取 min 不取 sum（木桶由最短的板决定）', { size: 9.5 }));

  const mn = node({ id: 'mn', x: 344, y: 148, w: 112, h: 64, role: 'attn', title: 'min = 4', sub: 'B_max（blocks/SM）', mono: true, titleSize: 14, subSize: 8.5 });
  nodes.push(mn); body.push(mn.svg);
  cons.forEach((c, i) => {
    body.push(edge(c, mn, { nodes, pulse: true, strong: i === 2, dur: 1.4, delay: i * 0.25, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(mn.left[0], mn.left[1], 1, 0));
  });
  body.push(cap(296, 116, 'register 项最紧 → 它说了算', { size: 9.5, color: 'var(--seal-deep)' }));

  const wa = node({ id: 'wa', x: 512, y: 96, w: 172, h: 52, role: 'proj', title: 'W_active = 4×8', sub: '= 32 warps（式 4）', mono: true, titleSize: 12.5, subSize: 9.5 });
  const oc = node({ id: 'oc', x: 512, y: 200, w: 172, h: 52, role: 'proj', title: 'O = 32/64 = 0.50', sub: 'occupancy 上界（式 5）', mono: true, titleSize: 12.5, subSize: 9.5 });
  nodes.push(wa, oc); body.push(wa.svg, oc.svg);
  body.push(edge(mn, wa, { nodes, portFrom: mn.right, portTo: wa.left, pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: 'w' }));
  body.push(arrowHead(wa.left[0], wa.left[1], 1, 0));
  body.push(edge(wa, oc, { nodes, portFrom: wa.bottom, portTo: oc.top, pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'o' }));
  body.push(arrowHead(oc.top[0], oc.top[1], 0, 1));

  body.push(cap(36, 344, '灵敏度：R_th 64→32 ⇒ reg 项 ⌊65536/8192⌋ = 8，B_max = 8、O = 1.0 —— register 压力减半换 occupancy 翻倍', { size: 9.5 }));
  body.push(sealCallout(36, 356, 648, 26, ['C5 反例（不可 launch）：255×1024 = 261120 > 65536（3.98 倍）⇒ reg 项 0 ⇒ B_max = 0，kernel 根本跑不起来']));
  body.push(cap(36, 396, '命题 3：实际分配 register warp 粒度取整 + shared 128 B 粒度 + 1 KB 预留 ⇒ 实际 resident blocks ≤ B_max（只减不增）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: 'occupancy 四约束取 min：block slot 32、warp 项 8、register 项 4、shared 无穷，min 得 4 blocks，乘 8 warps 得 32 active warps，occupancy 0.5' }).svg();
}

/* ============================================================
 * 1.3 §2（block 1）— mma.sync 操作数路径 + k 方向累加回环
 * ============================================================ */
function mmaSyncPath() {
  const UID = 'g1e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'mma.sync m16n8k16 操作数路径：A/B 须经寄存器中转，D = A×B + C（BF16 乘 · FP32 累加）', { size: 12, color: 'var(--ink-soft)' }));

  const hbm = node({ id: 'hbm', x: 36, y: 64, w: 104, h: 56, role: 'cache', title: 'HBM', sub: 'A/B tile', titleSize: 13, subSize: 9 });
  const shm = node({ id: 'shm', x: 184, y: 64, w: 136, h: 56, role: 'cache', title: 'shared memory', sub: '异步搬入（4.4）', titleSize: 12, subSize: 9 });
  const frg = node({ id: 'frg', x: 364, y: 64, w: 150, h: 56, role: 'data', title: '寄存器矩阵片段', sub: 'A 4 regs · B 2 · C 4（每线程）', mono: true, titleSize: 11.5, subSize: 8 });
  const tc = node({ id: 'tc', x: 558, y: 64, w: 126, h: 56, role: 'attn', title: 'Tensor Core', sub: '每 processing block 1 个', titleSize: 12, subSize: 8 });
  nodes.push(hbm, shm, frg, tc); body.push(hbm.svg, shm.svg, frg.svg, tc.svg);
  [[hbm, shm, 'cp.async/TMA'], [shm, frg, 'ldmatrix'], [frg, tc, '']].forEach(([a, b, lab], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.3, delay: i * 0.35, uid: UID, eid: `p${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    if (lab) body.push(cap((a.right[0] + b.left[0]) / 2, 56, lab, { mono: true, size: 8.5, anchor: 'middle' }));
  });

  const acc = node({ id: 'acc', x: 558, y: 180, w: 126, h: 56, role: 'proj', title: '累加器 D', sub: '4 regs FP32（每线程）', mono: true, titleSize: 11.5, subSize: 8 });
  nodes.push(acc); body.push(acc.svg);
  body.push(edge(tc, acc, { nodes, portFrom: tc.bottom, portTo: acc.top, pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: 'd' }));
  body.push(arrowHead(acc.top[0], acc.top[1], 0, 1));
  body.push(cap(612, 156, 'D = A×B + C', { mono: true, size: 9.5, anchor: 'end' }));

  // k 方向累加回环：D 当 C 读回
  const loop = 'M 558 208 H 439 V 126';
  body.push(`<path class="dia-edge strong" d="${loop}"/>`);
  body.push(easePulse(loop, 1.5, 2.2));
  body.push(arrowHead(439, 122, 0, -1));
  body.push(cap(445, 250, '下一条 mma.sync 把 D 当 C 读回（k 方向累加）', { size: 9.5, anchor: 'middle' }));

  const epi = node({ id: 'epi', x: 558, y: 292, w: 126, h: 40, role: 'plain', title: 'epilogue 写回', titleSize: 11.5 });
  nodes.push(epi); body.push(epi.svg);
  body.push(edge(acc, epi, { nodes, portFrom: acc.bottom, portTo: epi.top, pulse: true, dur: 1.2, delay: 2.1, uid: UID, eid: 'e' }));
  body.push(arrowHead(epi.top[0], epi.top[1], 0, 1));
  body.push(cap(630, 272, '循环 k 步后', { size: 9 }));

  // 指令几何（fragment 形状示意）
  body.push(matrix({ x: 52, y: 214, n: 16, m: 16, cell: 4, gap: 1, on: () => true, label: 'A [16,16] BF16' }));
  body.push(matrix({ x: 176, y: 214, n: 16, m: 8, cell: 4, gap: 1, on: () => true, label: 'B [16,8]' }));
  body.push(matrix({ x: 256, y: 214, n: 16, m: 8, cell: 4, gap: 1, on: () => true, warm: () => true, label: 'C/D [16,8] FP32' }));
  body.push(cap(52, 316, 'F_instr = 2×16×8×16 = 4096 FLOPs（式 1）；A 256 元素 = 512 B/warp = 每线程 8 个', { mono: true, size: 9.5 }));
  body.push(cap(52, 334, 't_issue = 4096/1024 = 4 cycles（每 TC 稳态发射间隔，c_TC = 1024 反推自 1.1）', { mono: true, size: 9.5 }));
  body.push(cap(52, 352, '4 block × 4096/4 = 4096 FLOPs/cycle/SM —— 与 1.1 反推 c_BF16 = 4096 闭环', { mono: true, size: 9.5 }));
  body.push(sealCallout(36, 362, 648, 26, ['片段 = 矩阵摊到 warp 32 线程，不是每线程复制全矩阵（误认会高估 32 倍寄存器占用）']));

  return scene(720, 402, body, { label: 'mma.sync 数据流：HBM 经 cp.async 到 shared，ldmatrix 到寄存器片段，Tensor Core 算 D 等于 A×B+C，累加器 D 当 C 读回形成 k 方向循环' }).svg();
}

/* ============================================================
 * 1.3 §3（afterHeading）— 稳态发射间隔 vs 单条延迟
 * ============================================================ */
function mmaThroughput() {
  const UID = 'g1q';
  const body = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '稳态发射间隔 ≠ 单条延迟：吞吐用几何反推，延迟用实测，异步流水把两者解耦（式 2）', { size: 12, color: 'var(--ink-soft)' }));

  // 两条指令的几何 → 间隔
  const rows = [
    ['mma.sync m16n8k16', '2×16×8×16 = 4096', '÷ 1024（单 TC）', '4 cycles', 'w'],
    ['wgmma m64n128k16', '2×64×128×16 = 262144', '÷ 4096（全 SM 4 TC）', '64 cycles', 'cool'],
  ];
  rows.forEach(([name, geo, div, val, g], i) => {
    const y = 52 + i * 44;
    body.push(gradCard(UID, g, 36, y, 648, 36, g === 'w' ? '#cbb98d' : '#aebcd2', 8));
    body.push(cap(52, y + 23, name, { mono: true, size: 10.5, weight: '650' }));
    body.push(cap(250, y + 23, geo, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(450, y + 23, div, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(668, y + 23, val, { mono: true, size: 11, anchor: 'end', color: 'var(--ink)' }));
  });

  // 延迟 vs 间隔对比（wgmma）
  body.push(cap(36, 156, 'wgmma m64n128k16 两个数（H800 微基准实测 [B]）：', { size: 10 }));
  body.push(cap(180, 177, '稳态发射间隔（反推）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="190" y="166" width="${64 * 3}" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(190 + 64 * 3 + 8, 178, '64 cycles', { mono: true, size: 9.5 }));
  body.push(cap(180, 201, '单条延迟（实测）', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="190" y="190" width="${128 * 3}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(190 + 128 * 3 + 8, 202, '128 cycles', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 224, '差 2× 正是流水线填充/排空的量级：异步让后续指令在前一条完成前就发射，稳态完成率 = 发射率 = 1/64', { size: 9.5, color: 'var(--ink-faint)' }));

  // sparse 净加速
  body.push(gradCard(UID, 'ok', 36, 240, 648, 40, '#a9bfa9', 8));
  body.push(cap(52, 265, '2:4 结构化稀疏：有效 FLOPs 翻倍，但实测延迟 144 对 dense 128（+12.5% metadata 开销）→ 净加速 2×128/144 = 1.78 倍，非理论 2 倍', { size: 9.5 }));

  body.push(sealCallout(36, 294, 648, 42, [
    '坑：把实测延迟 128 当稳态间隔代式 (2)，反推 c_SM = 262144/128 = 2048，芯片级 BF16 算成 494.7 TFLOPS，',
    '较官方 989.4 低估一半。延迟与吞吐是两个数：稳态吞吐用几何反推、延迟用实测，异步流水把两者解耦（§5）。',
  ]));

  return scene(720, 350, body, { label: 'MMA 稳态发射间隔：mma.sync 4096 除 1024 得 4 cycles，wgmma 262144 除 4096 得 64 cycles；实测延迟 128 差 2 倍流水线填充；sparse 净加速 1.78' }).svg();
}

/* ============================================================
 * 1.3 §4（afterHeading）— 操作数复用：16× FLOPs 不需 16× 端口
 * ============================================================ */
function operandReuse() {
  const UID = 'g1g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['mma', '#f8ebe6', '#f1d8cf'], ['fma', '#f3f1ea', '#e7e3d8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, '操作数复用：16× FLOPs 为什么不需要 16× 寄存器端口 —— A/B 读一次，阵列内复用多次', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(52, 44, '一条 mma.sync m16n8k16（BF16）的寄存器读写流量（§2 片段布局）', { size: 10.5 }));
  // 生长条构成
  const segs = [['读 A 512 B', 512, '#c9c4b8'], ['读 B 256 B', 256, '#cbb98d'], ['读 C 512 B', 512, '#c9c4b8'], ['写 D 512 B', 512, 'var(--seal)']];
  let sx = 52;
  segs.forEach(([lab, w, c], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${sx}" y="66" width="${w * 0.3}" height="20" rx="3" fill="${c}"/>`);
    body.push(cap(sx + w * 0.3 / 2, 60, lab, { size: 9, anchor: 'middle' }));
    sx += w * 0.3 + 3;
  });
  body.push(cap(52, 104, '合计 1792 B（读 1280 + 写 512）', { mono: true, size: 10 }));

  // MMA vs FMA 对比卡
  body.push(gradCard(UID, 'mma', 52, 118, 300, 60, '#cf9d92'));
  body.push(cap(68, 140, 'MMA：1792 B ÷ 4096 FLOPs', { mono: true, size: 11.5, weight: '650' }));
  body.push(cap(68, 160, '= 0.4375 B/FLOP（式 3）', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'fma', 420, 118, 264, 60, '#c6c0af'));
  body.push(cap(436, 140, '标量 warp FMA：512 B ÷ 64 FLOPs', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(436, 160, '= 8 B/FLOP（3 读 1 写不复用）', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(386, 152, 'vs', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(52, 198, '比值 8 / 0.4375 ≈ 18.3 —— MMA 每 FLOP 寄存器带宽需求只有标量 FMA 的约 1/18', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));

  // 每 block 每周期需求生长条
  body.push(cap(52, 224, '每 block 每周期操作数需求（命题 2）：', { size: 10.5 }));
  body.push(cap(180, 244, 'MMA 流（每 4 周期一条）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="188" y="234" width="${448 * 0.62}" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(188 + 448 * 0.62 + 8, 245, '1792/4 = 448 B/cycle', { mono: true, size: 9.5 }));
  body.push(cap(180, 268, '满 FMA 流（每周期一条）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.45" x="188" y="258" width="${512 * 0.62}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(188 + 512 * 0.62 + 8, 269, '512 B/cycle（1.2 式 1）', { mono: true, size: 9.5 }));
  body.push(cap(188, 290, '448 < 512 —— MMA 流反而比满 FMA 流更省操作数带宽', { size: 10, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(52, 312, '全 SM：4×448 = 1792 B/cycle < 满 FMA 上界 2048 B/cycle（1.2 式 2）—— 寄存器堆端口预算撑得住', { size: 9.5 }));
  body.push(cap(52, 330, '机制：A 的一行广播给 n 列、B 的一列广播给 m 行 —— 1792 B 寄存器读喂了 4096 个 FLOP', { size: 9.5 }));
  body.push(cap(52, 348, 'wgmma 把复用推到极致：B 走 shared 描述符跳过寄存器 —— 96 B/cycle = shared 峰值 128 的 75%，留 25% 余量', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: '操作数复用：MMA 一条指令寄存器流量 1792 B 除 4096 FLOPs 得 0.4375 B/FLOP，对比标量 FMA 8 B/FLOP；每周期需求 448 低于 512' }).svg();
}

/* ============================================================
 * 1.3 §5（afterHeading）— wgmma 异步：三管线重叠 + 累加器压力
 * ============================================================ */
function wgmmaAsync() {
  const UID = 'g1r';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['tc', '#f8ebe6', '#f1d8cf'], ['cc', '#ecf0f6', '#dfe6ef'], ['tma', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['w', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'wgmma 异步：发射后立即返回，Tensor Core 后台算，warp-group 继续干别的 —— 三条管线并行', { size: 12, color: 'var(--ink-soft)' }));

  // 三泳道重叠
  const lanes = [
    ['tc', 52, 'Tensor Core', 'MMA 后台计算', 'tc'],
    ['cc', 96, 'CUDA Core', 'softmax / 地址计算', 'cc'],
    ['tma', 140, 'TMA', '搬下一块数据', 'tma'],
  ];
  lanes.forEach(([id, y, name, sub, g], i) => {
    body.push(gradCard(UID, g, 36, y, 200, 36, g === 'tc' ? '#cf9d92' : g === 'cc' ? '#aebcd2' : '#a9bfa9', 8));
    body.push(cap(52, y + 23, name, { size: 11, weight: '650' }));
    body.push(cap(150, y + 23, sub, { size: 9, color: 'var(--ink-soft)' }));
    // 重叠时间条
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="250" y="${y + 8}" width="430" height="20" rx="4" fill="url(#${UID}-${g})" opacity="0.8"/>`);
  });
  body.push(cap(250, 192, '同一时间窗内三条管线并行（同步 mma.sync 做不到：warp 被 MMA 占住，CUDA Core 工作只能串行排在后面）', { size: 9, color: 'var(--ink-faint)' }));

  // 异步三件套
  body.push(cap(36, 216, '异步语义三件套（PTX）：', { size: 10.5 }));
  const ops = [
    ['wgmma.mma_async', '发射后立即返回，不等结果'],
    ['commit_group / wait_group N', '打包成 group，等到至多 N 个未完成'],
    ['fence.proxy.async', '读 shared 前保证写入对 async proxy 可见'],
  ];
  ops.forEach(([code, desc], i) => {
    const y = 228 + i * 26;
    body.push(cap(52, y + 11, code, { mono: true, size: 9.5, weight: '650' }));
    body.push(cap(330, y + 11, desc, { size: 9.5, color: 'var(--ink-soft)' }));
  });

  // 累加器寄存器压力 → occupancy
  body.push(cap(36, 318, '累加器压力（式 4）：R_acc = 64×N ÷ 128 = N/2 regs/thread，N 翻倍 occupancy 上界减半', { size: 10 }));
  const acc = [['N = 128', 64, 0.5, false], ['N = 256', 128, 0.25, true]];
  acc.forEach(([lab, regs, o, hot], i) => {
    const y = 330 + i * 24;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.4 + i * 0.2).toFixed(2)}" x="160" y="${y}" width="${regs * 2}" height="14" rx="3" fill="${hot ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(160 + regs * 2 + 8, y + 11, `${regs} regs → O = ${o}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 380, 'N=256 时累加器吃掉每线程上限 255 的一半，逼低 occupancy —— 这正是 Blackwell 把累加器搬出寄存器（TMEM，§6）的动机', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 394, 648, 26, ['操作数来源：A 可来自寄存器或 shared 描述符，B 只能来自 shared 描述符；累加器 D 在寄存器（FP32），摊到 128 线程']));

  return scene(720, 434, body, { label: 'wgmma 异步三管线重叠：Tensor Core CUDA Core TMA 并行；commit wait 同步点；累加器 N/2 regs，N=256 时 128 regs occupancy 上界 0.25' }).svg();
}

/* ============================================================
 * 1.3 §6（block 2）— tcgen05 与 TMEM：累加器搬出寄存器
 * ============================================================ */
function tcgen05Path() {
  const UID = 'g1f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, 'tcgen05（Blackwell sm_100a）：累加器搬出寄存器 —— TMEM 256 KB/CTA 恰等于一个 SM 的寄存器堆容量', { size: 11.5, color: 'var(--ink-soft)' }));

  const shm = node({ id: 'shm', x: 36, y: 64, w: 140, h: 56, role: 'cache', title: 'shared memory', sub: 'A/B 经描述符喂入', titleSize: 12, subSize: 9 });
  const tc = node({ id: 'tc', x: 250, y: 64, w: 160, h: 56, role: 'attn', title: 'Tensor Core（第 5 代）', sub: 'D = A×B + C · FP32 累加', titleSize: 11.5, subSize: 8.5 });
  const tmem = node({ id: 'tmem', x: 484, y: 60, w: 200, h: 64, role: 'cache', title: 'Tensor Memory（TMEM）', sub: '512 列 × 128 行 × 32-bit', titleSize: 12, subSize: 9.5 });
  nodes.push(shm, tc, tmem); body.push(shm.svg, tc.svg, tmem.svg);
  body.push(edge(shm, tc, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(tc.left[0], tc.left[1], 1, 0));
  body.push(cap(213, 56, '描述符', { size: 9, anchor: 'middle' }));
  body.push(edge(tc, tmem, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'b' }));
  body.push(arrowHead(tmem.left[0], tmem.left[1], 1, 0));
  body.push(cap(447, 56, 'D 驻 TMEM', { size: 9, anchor: 'middle' }));

  const reg = node({ id: 'reg', x: 484, y: 180, w: 200, h: 44, role: 'data', title: 'register', sub: 'tcgen05.ld（epilogue 搬回）', mono: true, titleSize: 12, subSize: 8.5 });
  const wb = node({ id: 'wb', x: 250, y: 180, w: 160, h: 44, role: 'plain', title: '写回 HBM', titleSize: 12 });
  nodes.push(reg, wb); body.push(reg.svg, wb.svg);
  body.push(edge(tmem, reg, { nodes, portFrom: tmem.bottom, portTo: reg.top, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'c' }));
  body.push(arrowHead(reg.top[0], reg.top[1], 0, 1));
  body.push(edge(reg, wb, { nodes, portFrom: reg.left, portTo: wb.right, pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'd' }));
  body.push(arrowHead(wb.right[0], wb.right[1], -1, 0));

  body.push(cap(52, 252, 'TMEM = 512×128×4 B = 262144 B = 256 KB/CTA（式 5）—— Blackwell 给累加器另配与寄存器堆等大的专属存储', { size: 9.5 }));
  body.push(cap(52, 270, '寄存器压力（命题 3）由此解除：大 N 不再逼低 occupancy；wgmma N=256 时累加器曾吃 128 regs/thread（上限 255 的一半）', { size: 9.5 }));
  body.push(cap(52, 288, 'cta_group::2：两个相邻 SM 的 CTA 协同执行一条 MMA，各持一半累加器在自己的 TMEM —— 有效 M 维翻倍', { size: 9.5 }));
  body.push(cap(52, 306, '对比 wgmma：累加器从 register 搬到 TMEM，寄存器腾出给 occupancy/ILP；A/B 仍走 shared 描述符（B 只能 shared）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 324, body, { label: 'tcgen05 数据流：shared 描述符喂 A/B 到第 5 代 Tensor Core，累加器 D 驻 TMEM，epilogue 经 tcgen05.ld 搬回寄存器写回 HBM' }).svg();
}

/* ============================================================
 * 1.4 §2（block 0）— 执行管线时序：延迟 ≠ 吞吐
 * ============================================================ */
function pipelineTiming() {
  const UID = 'g1h';
  const body = [];
  const nodes = [];
  const X = (c) => 150 + (c - 1) * 66;

  body.push(cap(36, 24, '延迟 ≠ 吞吐：FMA 延迟 ~4 cycles，吞吐仍每周期 1 条 —— 流水线把两者解耦（单调度器 · 单发射）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(140, 56, '周期', { size: 10, anchor: 'end' }));
  for (let c = 1; c <= 7; c++) body.push(cap(X(c) + 30, 56, String(c), { mono: true, size: 10, anchor: 'middle' }));

  // scheduler 行
  body.push(cap(140, 88, 'scheduler 0', { mono: true, size: 10, anchor: 'end' }));
  for (let c = 1; c <= 4; c++) {
    const n = node({ id: `i${c}`, x: X(c), y: 68, w: 60, h: 30, role: 'op', title: `FMA${c - 1}`, mono: true, titleSize: 10.5 });
    nodes.push(n); body.push(n.svg);
  }
  body.push(cap(X(5) + 30, 88, '…', { size: 12, anchor: 'middle' }));
  body.push(cap(684, 88, '← 每周期发射 1 条（吞吐）', { size: 8.5, anchor: 'end' }));

  // 三条 FMA 流水线
  const lanes = [['FMA0', 1, 106, '写回@4'], ['FMA1', 2, 146, '写回@5'], ['FMA2', 3, 186, '写回@6']];
  lanes.forEach(([name, start, y, wb], li) => {
    body.push(cap(140, y + 18, `${name} 流水线`, { mono: true, size: 10, anchor: 'end' }));
    for (let s = 0; s < 4; s++) {
      const n = node({ id: `${name}e${s}`, x: X(start + s), y, w: 60, h: 26, role: s === 3 ? 'attn' : 'proj', title: `E${s + 1}`, mono: true, titleSize: 10 });
      nodes.push(n); body.push(n.svg);
    }
    body.push(cap(X(start + 4) + 30, y + 18, wb, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(pathPulse(`M ${X(start)} ${y + 33} H ${X(start + 3) + 60}`, { dur: 1.6, delay: 0.2 + li * 0.4 }));
  });
  body.push(cap(150, 236, '← 4 周期延迟（发射到写回）；流水线每周期仍接受新指令', { size: 9.5 }));

  // 依赖链 vs 独立链
  body.push(cap(52, 248, '依赖链：FMA1 读 FMA0 结果 → 须等 @4 → 每 4 周期才 1 条（吞吐塌到 1/4）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(timeline({ x: 150, y: 270, w: 456, ticks: [1, 2, 3, 4, 5, 6, 7].map((c) => ({ x: X(c) + 30, label: String(c) })), spans: [{ x1: X(1) + 24, x2: X(1) + 36, tone: 'seal' }, { x1: X(5) + 24, x2: X(5) + 36, tone: 'seal' }] }));
  body.push(cap(52, 304, '独立链：FMA0..FMA3 互不依赖 → 每周期 1 条（吞吐满）', { size: 10 }));
  body.push(timeline({ x: 150, y: 326, w: 456, ticks: [1, 2, 3, 4, 5, 6, 7].map((c) => ({ x: X(c) + 30, label: String(c) })), spans: [1, 2, 3, 4].map((c) => ({ x1: X(c) + 24, x2: X(c) + 36, tone: 'ink' })) }));

  body.push(cap(52, 356, 'Little\'s law 热身：λ = 1 warp 指令/cycle × t_lat = 4 ⇒ L = 4 条在飞 —— 1 warp ILP 4 或 4 warp TLP 4（§4）', { size: 9.5 }));
  body.push(cap(52, 374, '延迟逐层涨 shared 29 → L2 263 → HBM 479 cycles [B]、吞吐逐层跌 —— 藏哪层延迟就按哪层备并发', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 390, body, { label: 'FMA 流水线时序：scheduler 每周期发射一条，FMA0 到 FMA2 各走四级流水线错开一拍；依赖链每四周期一条，独立链每周期一条' }).svg();
}

/* ============================================================
 * 1.4 §3（block 1）— warp 调度与 scoreboard 依赖追踪
 * ============================================================ */
function warpScheduler() {
  const UID = 'g1i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['w', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 24, 'warp 调度与 scoreboard：就绪可发射 = 源就绪 + 管线可用 + 同步过 —— 单发射每周期挑 1 个', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 180, h: 150, label: 'resident warps' }));
  const warps = [0, 1, 2].map((i) => {
    const n = node({ id: `w${i}`, x: 52, y: 74 + i * 38, w: 148, h: 30, role: 'data', title: `warp ${i}`, mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg); return n;
  });
  body.push(cap(126, 192, '⋯ 16 slots/scheduler（64/4 均分反推）', { size: 8.5, anchor: 'middle' }));

  body.push(zone({ x: 250, y: 48, w: 220, h: 150, label: '逐 warp 判就绪' }));
  body.push(cap(266, 86, '① 源寄存器就绪？', { size: 10.5 }));
  body.push(cap(280, 102, 'scoreboard：pending 写回已清除', { size: 8.5 }));
  body.push(cap(266, 126, '② 执行管线可用？', { size: 10.5 }));
  body.push(cap(280, 142, 'FP32 / TC / LSU / SFU 不忙', { size: 8.5 }));
  body.push(cap(266, 166, '③ 同步点已过？', { size: 10.5 }));
  body.push(cap(280, 182, 'barrier / fence / wait_group', { size: 8.5 }));

  const el = node({ id: 'el', x: 510, y: 56, w: 174, h: 44, role: 'norm', title: '就绪 warp', sub: '挑 1 个（单发射）', titleSize: 12, subSize: 8.5 });
  const dp = node({ id: 'dp', x: 510, y: 118, w: 174, h: 38, role: 'op', title: 'dispatch', mono: true, titleSize: 12 });
  const ex = node({ id: 'ex', x: 510, y: 174, w: 174, h: 40, role: 'attn', title: '执行管线', sub: 'FP32 / TC / LSU / SFU', titleSize: 12, subSize: 8.5 });
  nodes.push(el, dp, ex); body.push(el.svg, dp.svg, ex.svg);
  body.push(edge(warps[1], [250, 123], { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'j' }));
  body.push(arrowHead(250, 123, 1, 0));
  body.push(edge([470, 100], el, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'e' }));
  body.push(arrowHead(el.left[0], el.left[1], 1, 0));
  body.push(edge(el, dp, { nodes, portFrom: el.bottom, portTo: dp.top, pulse: true, dur: 1.1, delay: 1.0, uid: UID, eid: 'd' }));
  body.push(arrowHead(dp.top[0], dp.top[1], 0, 1));
  body.push(edge(dp, ex, { nodes, portFrom: dp.bottom, portTo: ex.top, pulse: true, dur: 1.1, delay: 1.4, uid: UID, eid: 'x' }));
  body.push(arrowHead(ex.top[0], ex.top[1], 0, 1));

  // stall 分支
  body.push(`<path class="dia-edge dash" d="M 360 198 V 226"/>`);
  body.push(cap(372, 222, '不就绪 → 卡住等待，按原因分类（Nsight ProfilingGuide §2.4.7）', { size: 9.5 }));
  const stalls = [
    ['long_scoreboard', '等显存数据回来 · 访存依赖', 'memory dependency', 'attn'],
    ['wait', '等前序指令写回 · FMA 4 周期链', 'execution dependency', 'op'],
    ['barrier', '等 __syncthreads / fence', 'sync', 'op'],
    ['not_selected', '就绪但没被挑中 · 健康信号', 'not selected', 'norm'],
  ];
  stalls.forEach(([name, sub, cls, role], i) => {
    const n = node({ id: `st${i}`, x: 36 + i * 172, y: 240, w: 156, h: 64, role, title: name, sub, mono: true, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(36 + i * 172 + 78, 318, cls, { mono: true, size: 8.5, anchor: 'middle' }));
  });

  body.push(cap(52, 330, 'not_selected 为什么是健康信号：warp 已就绪、只是这周期挑了别的 —— 可调度 warp 供过于求，发射槽不缺候选', { size: 9.5 }));
  body.push(sealCallout(36, 340, 648, 26, ['long_scoreboard 主导且 not_selected ≈ 0 = 延迟没藏住的典型签名 —— 在飞并发不足（§4 Little\'s law）']));
  body.push(cap(52, 380, 'wgmma 异步：同步点从逐寄存器 pending 变成逐 group 计数（wait_group N）；之前仍可发射地址计算/TMA/softmax', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 396, body, { label: 'warp 调度：resident warps 逐 warp 判三个就绪条件，就绪者挑一个经 dispatch 进执行管线；不就绪按四类 stall 原因分类' }).svg();
}

/* ============================================================
 * 1.4 §4（afterHeading）— Little's law：藏住 HBM 延迟的并发核算
 * ============================================================ */
function littlesLaw() {
  const UID = 'g1j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, 'Little\'s law：藏住 479 周期 HBM 延迟，每 SM 需 ≈208 个 sector 在飞 —— L = λ · t_lat', { size: 12, color: 'var(--ink-soft)' }));

  const lam = node({ id: 'lam', x: 36, y: 56, w: 250, h: 60, role: 'proj', title: 'λ_SM = 0.434 sectors/cycle', sub: '25.4 GB/s ÷ 32 B ÷ 1.83 GHz（式 2）', mono: true, titleSize: 12, subSize: 9 });
  const tlat = node({ id: 'tlat', x: 330, y: 56, w: 180, h: 60, role: 'data', title: 't_HBM = 478.8 cycles', sub: '实测 [B] · 合 261.6 ns', mono: true, titleSize: 11.5, subSize: 9 });
  const L = node({ id: 'L', x: 554, y: 56, w: 130, h: 60, role: 'attn', title: 'L_SM ≈ 208', sub: 'sectors ≈ 6.6 KB（式 3）', mono: true, titleSize: 13, subSize: 8 });
  nodes.push(lam, tlat, L); body.push(lam.svg, tlat.svg, L.svg);
  body.push(cap(308, 76, '×', { size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(lam, tlat, { nodes, pulse: true, dur: 1.5, delay: 0, uid: UID, eid: 'l' }));
  body.push(arrowHead(tlat.left[0], tlat.left[1], 1, 0));
  body.push(edge(tlat, L, { nodes, pulse: true, dur: 1.5, delay: 0.4, uid: UID, eid: 't' }));
  body.push(arrowHead(L.left[0], L.left[1], 1, 0));
  body.push(cap(36, 136, '服务率取瓶颈资源（HBM）的、且按每 SM 归一化 —— 3352/132 = 25.4 GB/s 份额', { size: 9.5 }));

  const s1 = node({ id: 's1', x: 554, y: 152, w: 130, h: 48, role: 'op', title: '÷ s_warp = 4', sub: 'coalesced fp32', mono: true, titleSize: 12, subSize: 8.5 });
  const s2 = node({ id: 's2', x: 330, y: 152, w: 180, h: 48, role: 'op', title: '= 52 条 warp load', sub: '在飞（ILP 1）', mono: true, titleSize: 12, subSize: 8.5 });
  const s3 = node({ id: 's3', x: 36, y: 152, w: 250, h: 48, role: 'attn', title: 'O = 52/64 = 0.81', sub: 'ILP 1 需 52 个 active warp', mono: true, titleSize: 13, subSize: 9 });
  nodes.push(s1, s2, s3); body.push(s1.svg, s2.svg, s3.svg);
  body.push(edge(L, s1, { nodes, portFrom: L.bottom, portTo: s1.top, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'c1' }));
  body.push(arrowHead(s1.top[0], s1.top[1], 0, 1));
  body.push(edge(s1, s2, { nodes, portFrom: s1.left, portTo: s2.right, pulse: true, dur: 1.2, delay: 1.4, uid: UID, eid: 'c2' }));
  body.push(arrowHead(s2.right[0], s2.right[1], -1, 0));
  body.push(edge(s2, s3, { nodes, portFrom: s2.left, portTo: s3.right, pulse: true, dur: 1.2, delay: 1.8, uid: UID, eid: 'c3' }));
  body.push(arrowHead(s3.right[0], s3.right[1], -1, 0));

  body.push(cap(52, 232, 'O_min = L_SM/(s_warp · ILP · 64)（式 5）—— ILP 翻倍，所需 occupancy 减半（命题 2：W_active·ILP ≥ 52）', { size: 10 }));
  const rows = [['ILP 1', 0.81, '52 warp'], ['ILP 2', 0.41, '26 warp'], ['ILP 4', 0.20, '13 warp']];
  rows.forEach(([lab, v, note], i) => {
    const y = 248 + i * 24;
    body.push(cap(140, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="150" y="${y}" width="${v * 400}" height="14" rx="3" fill="${i === 0 ? 'var(--seal)' : '#cbb98d'}"/>`);
    body.push(cap(150 + v * 400 + 8, y + 11, `O_min ${v}（${note}）`, { mono: true, size: 9.5 }));
  });

  body.push(cap(52, 336, '1.2 C1（32 warp）配 ILP 2：32×2 = 64 ≥ 52 藏住；C2（16 warp）须 ILP 4 —— occupancy 低未必藏不住，ILP 补上乘积', { size: 9.5 }));
  body.push(sealCallout(36, 346, 648, 26, ['坑：服务率误取 LSU 发射率（1 load/cycle）配 479 ⇒ 479 warp，远超 64 slots，高估 9.2× —— λ 与 t_lat 须指同一排队系统']));
  body.push(cap(52, 386, '全芯片带宽延迟积 ≈ 877 KB 在飞（3352 GB/s × 261.6 ns）；shared 只需 116 sectors（服务率 4/cycle × 29 cycles）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: 'Little\'s law 并发核算：HBM 服务率 0.434 sectors/cycle 乘延迟 478.8 得 208 sectors，折 52 条 warp load，ILP 1 需 occupancy 0.81；ILP 翻倍所需 occupancy 减半' }).svg();
}

/* ============================================================
 * 1.4 §5（afterHeading）— ILP-TLP 乘积替代 + 寄存器预算
 * ============================================================ */
function ilpTlp() {
  const UID = 'g1s';
  const body = [];
  body.push(gradDefs(UID, [['w', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '隐藏条件只依赖乘积 W_active × ILP ≥ 52：低 occupancy 高 ILP 与高 occupancy 低 ILP 可互相替代', { size: 12, color: 'var(--ink-soft)' }));

  // 双曲线替代示意（W_active 横轴 × ILP 纵轴，乘积=52 边界）
  const ox = 120, oy = 250, sx = 7.5, sy = 30; // W:0..64 → x, ILP:0..6 → y
  body.push(`<line class="dia-edge strong" x1="${ox}" y1="${oy}" x2="${ox + 64 * sx}" y2="${oy}"/>`);
  body.push(`<line class="dia-edge strong" x1="${ox}" y1="${oy}" x2="${ox}" y2="${oy - 6 * sy}"/>`);
  body.push(arrowHead(ox + 64 * sx, oy, 1, 0));
  body.push(arrowHead(ox, oy - 6 * sy, 0, -1));
  body.push(cap(ox + 64 * sx, oy + 32, 'W_active（active warps）', { size: 9, anchor: 'end' }));
  body.push(cap(ox - 8, oy - 6 * sy - 10, 'ILP', { size: 9, anchor: 'end' }));
  [16, 32, 52, 64].forEach((w) => body.push(cap(ox + w * sx, oy + 16, String(w), { mono: true, size: 8, anchor: 'middle' })));
  [1, 2, 4, 6].forEach((v) => body.push(cap(ox - 8, oy - v * sy + 3, String(v), { mono: true, size: 8, anchor: 'end' })));
  // 乘积=52 双曲线
  let d = '';
  for (let w = 9; w <= 64; w += 1) {
    const ilp = 52 / w;
    if (ilp > 6) continue;
    const x = ox + w * sx, y = oy - ilp * sy;
    d += (d ? ' L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1);
  }
  body.push(`<path class="dia-edge strong" d="${d}" stroke="var(--seal)" stroke-opacity="0.6"/>`);
  body.push(cap(ox + 56 * sx, oy - (52 / 56) * sy - 16, 'W × ILP = 52（藏住 HBM 的边界）', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  // C1 / C2 点
  const pts = [['C1', 32, 2, '32×2=64 ≥ 52', false], ['C2', 16, 4, '16×4=64 ≥ 52', true]];
  pts.forEach(([lab, w, ilp, note, hot]) => {
    const x = ox + w * sx, y = oy - ilp * sy;
    body.push(`<circle cx="${x}" cy="${y}" r="5" fill="${hot ? 'var(--seal)' : '#aebcd2'}"/>`);
    body.push(cap(x + 9, y - 6, `${lab}（${w}, ILP ${ilp}）`, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(ox, oy + 48, '两点都在边界上方（乘积 64 ≥ 52），都藏住 —— 替代不是免费的：ILP 提高要更多地址寄存器，R_th 上升反过来压低 W_active', { size: 9, color: 'var(--ink-faint)' }));

  // O_min 随 ILP 减半
  body.push(cap(36, 320, '所需最小 occupancy（式 5，W_slots = 64）：ILP 翻倍，O_min 减半', { size: 10 }));
  const rows = [['ILP 1', 0.81], ['ILP 2', 0.41], ['ILP 4', 0.20]];
  rows.forEach(([lab, v], i) => {
    const y = 332 + i * 22;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${v * 300}" height="13" rx="3" fill="${i === 0 ? 'var(--seal)' : '#cbb98d'}"/>`);
    body.push(cap(160 + v * 300 + 8, y + 11, `${v}`, { mono: true, size: 9.5 }));
  });
  body.push(cap(36, 402, '第三条轴：异步 MMA（wgmma）跨管线重叠，不占 load-ILP 也不直接占 occupancy，等效增加可用并发（1.3 §5 / FA3 归 6.3）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 416, 648, 26, ['ILP 与 TLP 竞争同一个 256 KB 寄存器堆：最优 R_th 取决于 kernel 的延迟结构与独立指令数，launch_bounds 控制归 3.4']));

  return scene(720, 456, body, { label: 'ILP TLP 乘积替代：W_active 乘 ILP 大于等于 52 的双曲线边界，C1 32 乘 2 与 C2 16 乘 4 都藏住；O_min 随 ILP 翻倍减半；异步 MMA 第三轴' }).svg();
}

/* ============================================================
 * 1.4 §7（afterHeading）— Nsight stall 签名诊断
 * ============================================================ */
function stallDiagnosis() {
  const UID = 'g1t';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['w', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Nsight 读法：哪个 stall reason 占比高，哪里就是主矛盾 —— 按 warp-cycle 加权统计', { size: 12, color: 'var(--ink-soft)' }));

  // 诊断面板：主导 stall → 诊断 → 动作
  const diag = [
    ['long_scoreboard 高 + not_selected 低', '延迟没藏住：在飞并发不足', '提 occupancy 或 ILP（式 4）/ tiling 换 shared（4.3）', 'bad', true],
    ['wait 高', '依赖链太串', '展开独立链提 ILP / 重排指令', 'w', false],
    ['barrier 高', '__syncthreads 等待 / 负载不均', '减少同步点 / 均衡 warp 工作量', 'cool', false],
    ['not_selected 高', '健康：可调度 warp 充足', '发射槽不缺候选，瓶颈在别处（看吞吐/带宽）', 'ok', false],
    ['mio_throttle / lg_throttle 高', '队列背压：shared/LSU 压力', 'bank conflict（4.2）/ 访存指令过密', 'cool', false],
  ];
  diag.forEach(([sig, dx, act, g, hot], i) => {
    const y = 52 + i * 52;
    body.push(gradCard(UID, g, 36, y, 648, 44, hot ? '#cf9d92' : g === 'w' ? '#cbb98d' : g === 'ok' ? '#a9bfa9' : '#aebcd2', 8));
    body.push(cap(52, y + 18, sig, { mono: true, size: 9.5, weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink)' }));
    body.push(cap(52, y + 35, dx, { size: 9, color: 'var(--ink-soft)' }));
    body.push(cap(668, y + 27, act, { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 328, '三态：eligible（依赖清、可发射）/ issued（这周期被挑中）/ stalled（卡住）；issue-slot 利用率 = 发射槽被用的比例', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 342, 648, 42, [
    '典型签名：long_scoreboard 主导且 not_selected ≈ 0 → 对照实测 occupancy 与式 (5) 的 O_min：低于 O_min 且 ILP 补不上 = 并发不足。',
    '若 occupancy 已高但仍 long_scoreboard 主导，可能是 coalescing 差（s_warp 浪费）或带宽本身打满（memory-bound，2.4 判定）。',
  ]));
  body.push(cap(36, 400, '完整 profiling 流程（Nsight Systems → Compute → roofline → drill-down）归 11.2；本章给 stall 语义与诊断映射', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 416, body, { label: 'Nsight stall 诊断：long_scoreboard 高 not_selected 低是延迟没藏住，wait 高依赖链串，barrier 高同步等待，not_selected 高健康；按签名给动作' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/01-chip-organization-and-generations',
    replacesBlock: 0,
    title: 'GPC/TPC/SM 三级分组：full die 144 SM → 屏蔽坏块 132 SM',
    svg: chipHierarchy,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/01-chip-organization-and-generations',
    afterHeading: /^## 3\. /,
    title: '峰值三因子乘积：132 × 4096 × 1.83 GHz = 989.4 TFLOPS（三路互证）',
    svg: peakProduct,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/01-chip-organization-and-generations',
    afterHeading: /^## 4\. /,
    title: '世代对比：H200 动带宽 vs Blackwell 动分子（每瓦算力边际递减）',
    svg: genCompare,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/01-chip-organization-and-generations',
    replacesBlock: 1,
    title: 'CoWoS 2.5D 封装与 B200 双 die：NV-HBI 10 TB/s 单一致芯片',
    svg: cowosPackage,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/02-sm-internals',
    replacesBlock: 0,
    title: 'SM 内部框图：4 processing block × 单发射 = 128 FP32/cycle',
    svg: smInternals,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/02-sm-internals',
    afterHeading: /^## 3\. /,
    title: 'register 带宽：160 : 10 : 1 —— 热数据放 register、spill 掉 160 倍',
    svg: regBandwidth,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/02-sm-internals',
    afterHeading: /^## 4\. /,
    title: 'shared/L1 零和切分：227 / 228 / 256 三个数三个出处',
    svg: carveout,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/02-sm-internals',
    afterHeading: /^## 5\. /,
    title: 'occupancy 物理上界：四约束取 min（C1 逐步讲解 → O = 0.5）',
    svg: occupancyMin,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/03-tensor-core-mma',
    replacesBlock: 1,
    title: 'mma.sync 数据流：片段 → Tensor Core → FP32 累加器（k 回环）',
    svg: mmaSyncPath,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/03-tensor-core-mma',
    afterHeading: /^## 3\. /,
    title: '稳态发射间隔 ≠ 单条延迟：wgmma 64 vs 128 cycles（sparse 净加速 1.78）',
    svg: mmaThroughput,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/03-tensor-core-mma',
    afterHeading: /^## 4\. /,
    title: '操作数复用：0.4375 对 8 B/FLOP —— 16× 吞吐不需 16× 端口',
    svg: operandReuse,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/03-tensor-core-mma',
    afterHeading: /^## 5\. /,
    title: 'wgmma 异步：三管线重叠 + 累加器 N/2 压力（N=256 → O 0.25）',
    svg: wgmmaAsync,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/03-tensor-core-mma',
    replacesBlock: 2,
    title: 'tcgen05 与 TMEM：累加器搬出寄存器（256 KB/CTA = RF 容量）',
    svg: tcgen05Path,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/04-instruction-pipeline-latency-hiding',
    replacesBlock: 0,
    title: '流水线时序：延迟 4 cycles ≠ 吞吐每周期 1 条（依赖链 vs 独立链）',
    svg: pipelineTiming,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/04-instruction-pipeline-latency-hiding',
    replacesBlock: 1,
    title: 'warp 调度与 scoreboard：就绪三条件 + stall 四分类',
    svg: warpScheduler,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/04-instruction-pipeline-latency-hiding',
    afterHeading: /^## 4\. /,
    title: 'Little\'s law：208 sectors = 52 warp load —— ILP 翻倍 O_min 减半',
    svg: littlesLaw,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/04-instruction-pipeline-latency-hiding',
    afterHeading: /^## 5\. /,
    title: 'ILP-TLP 乘积替代：W×ILP ≥ 52 双曲线（C1/C2 都藏住）',
    svg: ilpTlp,
  },
  {
    dim: 'gpu',
    slug: '01-gpu-microarchitecture/04-instruction-pipeline-latency-hiding',
    afterHeading: /^## 7\. /,
    title: 'Nsight stall 签名诊断：long_scoreboard 高 + not_selected 低 = 延迟没藏住',
    svg: stallDiagnosis,
  },
];